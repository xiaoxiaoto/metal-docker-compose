# SPDX-License-Identifier: Apache-2.0
"""Local HTTP server for Vidu-S3 Mini (Avatar & Editing) on Apple Silicon Metal.

Default runtime (``METAL_QUANTIZATION=off``) uses a resident native MLX FP16/lossless-W8
Backbone + LightVAE BF16 decoder with bounded LRU prompt/KV caching and zero per-request
model reloads. Uncached T5Gemma prompt encoding runs in a short-lived isolated subprocess
so macOS reclaims its memory pages immediately on exit. Plain single-sentence prompts are
normalized to the upstream SFT seven-section (Avatar) or six-section (Editing) S3 Markdown
contract. Provides both:
  - ``POST /v1/videos/sync``   : Complete MP4 response with latency telemetry headers
  - ``POST /v1/videos/stream`` : Chunk-level streaming fMP4 / FLV response as chunks finish

When ``METAL_QUANTIZATION=dynamic`` is explicitly configured with an approved 0600 profile,
the runner enforces the existing DynamicEngine contract via the PyTorch MPS path.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import replace
import gc
import hashlib
import json
import logging
import math
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from imageio_ffmpeg import get_ffmpeg_exe
import mlx.core as mx
import numpy as np
import psutil
import soundfile as sf
import torch
import uvicorn

from vidu_s3_metal.metal_ops import device_empty_cache, device_synchronize
from vidu_s3_metal.mlx_engine import (
    AVATAR_SCHEDULES,
    EDITING_SCHEDULES,
    ViduS3AvatarMLXBackbone,
    ViduS3EditingMLXBackbone,
    clear_mlx_cache,
)
from vidu_s3_metal.quantization import apply_dynamic_quantization, validate_optimizer_env

LOGGER = logging.getLogger("vidu_s3_metal.server")

_PROMPT_CACHE_MAX = 32
_PROMPT_DISK_CACHE_MAX = 64
_PROMPT_CACHE_DIR = Path.home() / "Library/Application Support/vidu-s3-shared/prompt-cache"
_MEDIA_CACHE_MAX = 8
_T5GEMMA_HEADROOM_BYTES = 22 * 1024**3
_REFINER_HEADROOM_BYTES = 22 * 1024**3
_STREAM_FORMATS = {
    "fmp4": "video/mp4",
    "flv": "video/x-flv",
}
_ALLOWED_RESOLUTIONS = frozenset({"192", "256", "384", "512"})
_MAX_SEED = 2**63 - 1


def _normalize_s3_segment_prompt(
    raw_text: str,
    *,
    task: str,
    num_reference_images: int = 0,
) -> str:
    """Wrap plain single-sentence prompts into the upstream S3 Markdown SFT contract."""
    text = raw_text.strip()
    if text.startswith("# Multimodal Input Description") or text.startswith("{"):
        return text
    clean_text = " ".join(text.split())
    if task == "avatar":
        return (
            "# Multimodal Input Description\n"
            "None\n"
            "# Visual Style\n"
            "Naturalistic live-action video matching the lighting, color palette, rendering style, and clean studio atmosphere of the first frame.\n"
            "# Static Description\n"
            "<Subject1>: The person shown in the first frame, preserving exact facial identity, hairstyle, skin tone, and attire.\n"
            "<Scene1>: The exact same clean background environment and lighting from the first frame, remaining stationary and unchanged.\n"
            "# Retention Analysis\n"
            "None\n"
            "# Shot Overview\n"
            "In <Scene1>, <Subject1> speaks naturally toward the camera.\n"
            "# Dynamic Description\n"
            "At 0.0-5.0 seconds, the camera stays fixed in the initial framing from the first frame against <Scene1>. "
            f"{clean_text} While speaking, <Subject1>'s mouth and jaw articulate naturally in sync with speech without exaggerated distortion, while the background <Scene1> remains completely steady and unchanged.\n"
            "# Frame Overlays\n"
            "No persistent subtitles, watermarks, on-screen text, UI elements, or overlays appear in the video."
        )
    if task == "editing":
        inputs = ["<Video1>: The reference source video."]
        retentions = []
        for idx in range(1, max(0, num_reference_images) + 1):
            inputs.append(
                f"<Image{idx}>: Reference image #{idx} supplying target visual attributes for the requested edit."
            )
            retentions.append(
                f"<Image{idx}>: Transfer only the referenced target attributes requested by the edit; exclude unrelated pose, background, or camera framing."
            )
        retentions.extend(
            [
                "<Subject1>: Apply only the requested edit while preserving unedited identity, attire, and motion.",
                "<Scene1>: Apply only the requested edit while preserving unedited environment layout and lighting.",
                "<Video1>: Preserve source positions, poses, motion, camera movement, framing, action order, and timing.",
            ]
        )
        return (
            "# Multimodal Input Description\n"
            + "\n".join(inputs)
            + "\n# Visual Style\n"
            f"{clean_text} Preserve the source video's overall visual style and scene lighting outside the declared edits.\n"
            "# Static Description\n"
            "<Subject1>: The main subject in <Video1>, updated only within the requested edit scope while preserving unedited appearance.\n"
            "<Scene1>: The background scene in <Video1>, updated only within the requested edit scope while preserving unedited layout.\n"
            "# Retention Analysis\n"
            + "\n".join(retentions)
            + "\n# Shot Overview\n"
            f"In <Scene1>, apply the requested edit to <Subject1> in <Video1>: {clean_text} Outside the explicitly edited attributes, preserve original identities, other appearance, scene, motion, camera and timing.\n"
            "# Frame Overlays\n"
            "Preserve existing screen overlays outside the declared edit scope, and add no unintended subtitles, watermarks, or UI elements."
        )
    raise ValueError(f"Unsupported task for prompt normalization: {task!r}")


def _run_encode_prompts_worker(text_encoder_dir: Path, prompts_json: Path, output_pt: Path) -> int:
    """Encode prompt list with T5Gemma on MPS in a short-lived process and exit to release pages."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("T5Gemma prompt encoder worker requires Apple Silicon MPS; CPU fallback is disabled")
    from engine.text_encoder import T5GemmaTextEncoder

    prompts = json.loads(prompts_json.read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) for p in prompts):
        raise ValueError("prompts_json must contain a non-empty JSON list of strings")
    encoder = T5GemmaTextEncoder(
        str(text_encoder_dir),
        device=torch.device("mps"),
        dtype="bf16",
        pipeline_parallel=False,
    )
    try:
        hidden, mask = encoder.encode(prompts[0] if len(prompts) == 1 else prompts, return_attention_mask=True)
        items: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx in range(len(prompts)):
            tokens = int(mask[idx].sum().item())
            items.append(
                (
                    hidden[idx : idx + 1, :tokens].cpu().contiguous().clone(),
                    mask[idx : idx + 1, :tokens].cpu().contiguous().clone(),
                )
            )
        torch.save(items, output_pt)
    finally:
        encoder.release()
        del encoder
        _cleanup_devices()
    return 0


def _device_memory_telemetry() -> tuple[float, float]:
    mlx_active_mib = mx.get_active_memory() / (1024**2)
    mps_alloc_mib = (
        torch.mps.current_allocated_memory() / (1024**2)
        if torch.backends.mps.is_available()
        else 0.0
    )
    return round(mlx_active_mib, 1), round(mps_alloc_mib, 1)


def _cleanup_devices() -> None:
    gc.collect()
    clear_mlx_cache()
    device_empty_cache("mps")
    device_synchronize("mps")


def _require_path(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing required {label}: {path}")
    return path


def _parse_bool(raw: str | bool | None, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    val = str(raw).strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"Invalid boolean parameter value: {raw!r}")


def _validate_request_options(
    task: str,
    *,
    resolution: str,
    seed: int,
    duration: float | None,
    num_steps: int | None,
    refiner: bool,
    teacache: bool,
) -> int:
    if resolution not in _ALLOWED_RESOLUTIONS:
        raise ValueError(f"resolution must be one of {sorted(_ALLOWED_RESOLUTIONS)}, got {resolution!r}")
    if seed < 0 or seed > _MAX_SEED:
        raise ValueError(f"seed must be in [0, {_MAX_SEED}], got {seed}")
    if task == "editing" and duration is not None:
        if not math.isfinite(duration) or duration <= 0.0 or duration > 60.0:
            raise ValueError(f"duration for editing must be finite and in (0.0, 60.0], got {duration!r}")
    allowed = AVATAR_SCHEDULES if task == "avatar" else EDITING_SCHEDULES
    default_steps = 3 if task == "avatar" else 2
    steps = default_steps if num_steps is None else int(num_steps)
    if steps not in allowed:
        raise ValueError(f"num_steps for {task} must be one of {sorted(allowed)}, got {steps}")
    if teacache and steps < 3:
        raise ValueError("teacache requires num_steps >= 3 (only supported on 3-step Avatar schedule)")
    return steps


def _mux_complete_mp4(
    frames_np: np.ndarray,
    output_path: Path,
    *,
    fps: int = 24,
    audio_tensor: torch.Tensor | None = None,
) -> None:
    """Encode RGB24 frames (and optional 48 kHz stereo lead-padded audio) into faststart MP4."""
    expected_frames, height, width = frames_np.shape[:3]
    with tempfile.TemporaryDirectory(prefix="vidu-mux-") as tmp:
        cmd = [
            get_ffmpeg_exe(),
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
        ]
        if audio_tensor is not None:
            wav_path = Path(tmp) / "audio.wav"
            audio_mux = torch.cat((audio_tensor.new_zeros(1, 2, 2000), audio_tensor), dim=-1)[
                ..., : expected_frames * 2000
            ]
            sf.write(wav_path, audio_mux[0].T.numpy(), 48000, subtype="PCM_16")
            cmd.extend(["-i", str(wav_path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac"])
        else:
            cmd.extend(["-an"])
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-t",
                str(expected_frames / float(fps)),
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            proc.stdin.write(frames_np.tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg MP4 mux failed ({rc}): {stderr}")


def _build_stream_ffmpeg_cmd(
    *,
    task: str,
    width: int,
    height: int,
    expected_frames: int,
    stream_format: str,
    audio_wav_path: Path | None,
    fps: int = 24,
) -> list[str]:
    gop = 12 if task == "avatar" else 4
    frag_us = 500000 if task == "avatar" else 166667
    cmd = [
        get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
    ]
    if audio_wav_path is not None:
        cmd.extend(["-i", str(audio_wav_path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "128k"])
    else:
        cmd.extend(["-an"])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-tune",
            "zerolatency",
            "-crf",
            "17",
            "-g",
            str(gop),
            "-keyint_min",
            str(gop),
            "-sc_threshold",
            "0",
            "-bf",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-t",
            str(expected_frames / float(fps)),
        ]
    )
    if stream_format == "fmp4":
        cmd.extend(
            [
                "-flush_packets",
                "1",
                "-movflags",
                "frag_keyframe+empty_moov+default_base_moof",
                "-frag_duration",
                str(frag_us),
                "-f",
                "mp4",
                "pipe:1",
            ]
        )
    elif stream_format == "flv":
        cmd.extend(["-flush_packets", "1", "-flvflags", "no_duration_filesize", "-f", "flv", "pipe:1"])
    else:
        raise ValueError(f"Unsupported stream_format: {stream_format!r}")
    return cmd


class ViduS3MetalRunner:
    """Resident MLX-accelerated Vidu-S3 Mini runner with chunk-level streaming support."""

    def __init__(
        self,
        *,
        task: str,
        model_id: str,
        vidu_root: Path,
        text_encoder_dir: Path,
        video_vae_path: Path,
        wav2vec_dir: Path | None,
        gemm_backend: str = "int8",
    ) -> None:
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unsupported task: {task!r}")
        if gemm_backend not in ("int8", "bf16"):
            raise ValueError(f"Unsupported gemm_backend: {gemm_backend!r}")
        self.task = task
        self.model_id = model_id
        self.vidu_root = vidu_root.resolve()
        self.text_encoder_dir = text_encoder_dir.resolve()
        self.video_vae_path = video_vae_path.resolve()
        self.wav2vec_dir = wav2vec_dir.resolve() if wav2vec_dir is not None else None
        self.gemm_backend = gemm_backend
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        if self.device.type != "mps":
            raise RuntimeError("Vidu-S3 Metal server requires Apple Silicon MPS; CPU fallback is disabled")

        self.optimizer_config = validate_optimizer_env()
        self.use_mlx = self.optimizer_config["mode"] == "off" and self.gemm_backend == "int8"
        self._lock = threading.Lock()
        self.created = int(time.time())

        # Resident MLX components (loaded lazily on first request, kept warm until service stops).
        self._mlx_backbone: ViduS3AvatarMLXBackbone | ViduS3EditingMLXBackbone | None = None
        self._light_vae = None
        self._dac_vae = None
        self._wav2vec = None
        self._prompt_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._audio_feat_cache: OrderedDict[tuple[str, float], tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._image_latent_cache: OrderedDict[tuple[str, int, int], torch.Tensor] = OrderedDict()
        self._video_latent_cache: OrderedDict[tuple[str, str, int | None], tuple[torch.Tensor, int, int, int]] = OrderedDict()
        _PROMPT_CACHE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._validate_layout()

    @property
    def backbone_dir(self) -> Path:
        sub = "quantized" if self.gemm_backend == "int8" else "bf16"
        return self.vidu_root / f"{self.task}-mini/backbone/{sub}"

    @property
    def refiner_dir(self) -> Path:
        return self.vidu_root / f"refiner/{self.task}/quantized"

    def _validate_layout(self) -> None:
        _require_path(self.backbone_dir / "config.json", "backbone config")
        _require_path(self.refiner_dir / "config.json", "refiner config")
        _require_path(self.vidu_root / "lightvae/decoder.safetensors", "lightvae decoder")
        _require_path(self.text_encoder_dir / "config.json", "T5Gemma text encoder")
        _require_path(self.video_vae_path, "Wan2.2 video VAE")
        if self.task == "avatar":
            if self.wav2vec_dir is None:
                raise ValueError("Avatar task requires wav2vec directory")
            _require_path(self.wav2vec_dir / "config.json", "wav2vec encoder")
            _require_path(self.vidu_root / "audio_vae/model.safetensors", "DAC audio VAE")

    def _ensure_mlx_backbone(self):
        if self._mlx_backbone is None:
            LOGGER.info("[%s] Loading resident MLX backbone from %s", self.model_id, self.backbone_dir)
            if self.task == "avatar":
                self._mlx_backbone = ViduS3AvatarMLXBackbone(self.backbone_dir)
            else:
                self._mlx_backbone = ViduS3EditingMLXBackbone(self.backbone_dir)
        return self._mlx_backbone

    def _unload_mlx_backbone(self) -> None:
        if self._mlx_backbone is not None:
            self._mlx_backbone.release()
            self._mlx_backbone = None
            _cleanup_devices()
        if self._dac_vae is not None:
            self._dac_vae.release()
            self._dac_vae = None
        if self._wav2vec is not None:
            self._wav2vec.release()
            self._wav2vec = None

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _load_prompt_from_disk(key: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        import os

        path = _PROMPT_CACHE_DIR / f"{key}.pt"
        if not path.is_file() or path.is_symlink():
            return None
        try:
            st = path.stat()
            if st.st_uid != os.getuid() or (st.st_mode & 0o077) != 0:
                return None
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if (
                isinstance(payload, (list, tuple))
                and len(payload) == 2
                and isinstance(payload[0], torch.Tensor)
                and isinstance(payload[1], torch.Tensor)
            ):
                os.utime(path, None)
                return payload[0], payload[1]
        except Exception:
            return None
        return None

    @staticmethod
    def _save_prompt_to_disk(key: str, hidden: torch.Tensor, mask: torch.Tensor) -> None:
        import os

        try:
            _PROMPT_CACHE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
            path = _PROMPT_CACHE_DIR / f"{key}.pt"
            with tempfile.NamedTemporaryFile(dir=_PROMPT_CACHE_DIR, prefix=".pc-", suffix=".tmp", delete=False) as tf:
                tmp = Path(tf.name)
            try:
                os.chmod(tmp, 0o600)
                torch.save((hidden.cpu().contiguous(), mask.cpu().contiguous()), tmp)
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
            files = sorted(
                (p for p in _PROMPT_CACHE_DIR.glob("*.pt") if p.is_file() and not p.is_symlink()),
                key=lambda p: p.stat().st_mtime,
            )
            while len(files) > _PROMPT_DISK_CACHE_MAX:
                victim = files.pop(0)
                victim.unlink(missing_ok=True)
        except Exception:
            pass

    def _ensure_avatar_audio_encoders(self):
        from engine.audio_vae import DacAudioVAE
        from engine.wav2vec import Wav2Vec2Encoder

        if self._dac_vae is None:
            self._dac_vae = DacAudioVAE.from_config(
                {"path": str(self.vidu_root / "audio_vae"), "device": "cpu", "dtype": "fp32"}
            )
        if self._wav2vec is None:
            # FP32 uses Apple Accelerate AMX instead of slow scalar CPU bf16 emulation.
            self._wav2vec = Wav2Vec2Encoder(str(self.wav2vec_dir), device="cpu", dtype="fp32")
        return self._dac_vae, self._wav2vec

    def _ensure_light_vae(self):
        if self._light_vae is None:
            from engine.video_vae.wvae.wvae_processor import WVAEProcessor

            LOGGER.info("[%s] Loading resident LightVAE (bf16) on MPS", self.model_id)
            vae = WVAEProcessor(
                str(self.video_vae_path),
                parallel=False,
                use_light_decoder=True,
                studentPath=str(self.vidu_root / "lightvae/decoder.safetensors"),
                pruning_rate=0.75,
                use_ema=True,
                decoder_only=False,
                dtype="bf16",
            )
            vae.initialize(device=self.device)
            self._light_vae = vae
        return self._light_vae

    def _unload_light_vae(self) -> None:
        if self._light_vae is not None:
            self._light_vae.release()
            self._light_vae = None
            _cleanup_devices()

    def _encode_prompts(
        self,
        prompt_text: str,
        duration: float,
        *,
        num_reference_images: int = 0,
    ) -> list[dict]:
        from engine.timeline import parse_prompt_timeline

        timeline = parse_prompt_timeline(prompt_text, duration=duration if self.task == "avatar" else None)
        if self.task == "editing" and len(timeline) != 1:
            raise ValueError("Editing uses one static prompt; multi-segment timelines are only for Avatar")

        normalized_segments: list[tuple[float, float, str, str]] = []
        missing: list[str] = []
        seen_missing: set[str] = set()
        for seg in timeline:
            norm_prompt = _normalize_s3_segment_prompt(
                seg.prompt,
                task=self.task,
                num_reference_images=num_reference_images,
            )
            key = prompt_text_cache_key(norm_prompt)
            normalized_segments.append((seg.start, seg.end, norm_prompt, key))
            if key in self._prompt_cache:
                self._prompt_cache.move_to_end(key)
            else:
                disk_hit = self._load_prompt_from_disk(key)
                if disk_hit is not None:
                    self._prompt_cache[key] = disk_hit
                    self._prompt_cache.move_to_end(key)
                    while len(self._prompt_cache) > _PROMPT_CACHE_MAX:
                        self._prompt_cache.popitem(last=False)
                elif key not in seen_missing:
                    seen_missing.add(key)
                    missing.append(norm_prompt)

        if not missing:
            LOGGER.info("[%s] Prompt cache hit (%d segment(s))", self.model_id, len(normalized_segments))
        else:
            avail = psutil.virtual_memory().available
            if (self._mlx_backbone is not None or self._light_vae is not None) and avail < _T5GEMMA_HEADROOM_BYTES:
                LOGGER.info(
                    "[%s] Available RAM %.1f GiB < 22 GiB; unloading resident models before T5Gemma subprocess",
                    self.model_id,
                    avail / 1024**3,
                )
                self._unload_mlx_backbone()
                self._unload_light_vae()

            LOGGER.info(
                "[%s] Stage 1: encoding %d uncached prompt(s) via isolated T5Gemma subprocess on MPS",
                self.model_id,
                len(missing),
            )
            with tempfile.TemporaryDirectory(prefix="vidu-te-") as te_tmp:
                te_dir = Path(te_tmp)
                in_json = te_dir / "prompts.json"
                out_pt = te_dir / "encoded.pt"
                in_json.write_text(json.dumps(missing, ensure_ascii=False), encoding="utf-8")
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-m",
                        "vidu_s3_metal.server",
                        "--encode-prompts-worker",
                        "--text-encoder-dir",
                        str(self.text_encoder_dir),
                        "--prompts-json",
                        str(in_json),
                        "--output-pt",
                        str(out_pt),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                if proc.returncode != 0:
                    stderr_tail = (proc.stderr or "").strip()[-2000:]
                    raise RuntimeError(f"T5Gemma subprocess failed (rc={proc.returncode}): {stderr_tail}")
                encoded_items = torch.load(out_pt, map_location="cpu", weights_only=True)
                if not isinstance(encoded_items, list) or len(encoded_items) != len(missing):
                    raise RuntimeError("T5Gemma subprocess returned unexpected payload")
                for norm_prompt, (seg_hidden, seg_mask) in zip(missing, encoded_items, strict=True):
                    key = prompt_text_cache_key(norm_prompt)
                    self._prompt_cache[key] = (seg_hidden, seg_mask)
                    self._prompt_cache.move_to_end(key)
                    self._save_prompt_to_disk(key, seg_hidden, seg_mask)
                while len(self._prompt_cache) > _PROMPT_CACHE_MAX:
                    self._prompt_cache.popitem(last=False)

        captions = []
        for start, end, _norm_prompt, key in normalized_segments:
            seg_hidden, seg_mask = self._prompt_cache[key]
            captions.append(
                {
                    "start": start,
                    "end": end,
                    "hidden": seg_hidden,
                    "mask": seg_mask,
                }
            )
        return captions

    def _run_refiner_stage(
        self,
        *,
        low_res: list[torch.Tensor],
        seed: int,
        audio_ref: torch.Tensor | None = None,
        hr_reference: torch.Tensor | None = None,
    ) -> np.ndarray:
        from engine.apps.media import frames_from_video
        from engine.transformer import (
            ViduS3AvatarRefinerRequest,
            ViduS3EditingRefinerRequest,
            build_vidu_s3_model,
        )

        avail = psutil.virtual_memory().available
        if self._mlx_backbone is not None and avail < _REFINER_HEADROOM_BYTES:
            LOGGER.info(
                "[%s] Available RAM %.1f GiB < 22 GiB; unloading backbone before Refiner",
                self.model_id,
                avail / 1024**3,
            )
            self._unload_mlx_backbone()

        vae = self._ensure_light_vae()
        refiner = build_vidu_s3_model(
            {
                "role": "refiner",
                "path": str(self.refiner_dir),
                "gemm_backend": "int8",
                "device": self.device,
                "dtype": "bf16",
                "cp_group": None,
            },
            task=self.task,
        )
        try:
            apply_dynamic_quantization(
                refiner,
                task=self.task,
                role="refiner",
                checkpoint_dir=self.refiner_dir,
                gemm_backend="int8",
            )
            windows = [torch.cat(low_res[:2], dim=2), *low_res[2:]] if self.task == "avatar" else low_res
            reference = hr_reference if self.task == "avatar" else None
            start = 0
            decoded = []
            for idx, window in enumerate(windows):
                if self.task == "avatar":
                    assert audio_ref is not None
                    audio_start = 8 + idx * 25
                    req = ViduS3AvatarRefinerRequest(
                        video_latent=window,
                        audio_ref=audio_ref[..., audio_start : audio_start + 25],
                        reference_latent=reference,
                        latent_start=start,
                        seed=seed,
                    )
                else:
                    req = ViduS3EditingRefinerRequest(window, reference, start, seed)
                refined = refiner.infer(req).video_latent
                frames = vae.streaming_decode_chunk(refined[0])
                if idx + 1 < len(windows):
                    reference = vae.encode_single_image(frames[-1:]).transpose(1, 2)
                decoded.append(frames.cpu())
                start += window.shape[2]
            vae.streaming_decode_finish()
        finally:
            refiner.release()
            del refiner
            _cleanup_devices()
        all_frames = torch.cat(decoded)
        return frames_from_video(all_frames.permute(1, 0, 2, 3).unsqueeze(0))

    def _prepare_avatar_inputs(
        self,
        *,
        image_path: Path,
        audio_path: Path,
        prompt: str,
        duration: float,
        resolution: str,
        need_hr_ref: bool,
    ) -> dict:
        from engine.apps.media import _build_avatar_audio, frames_for_duration, load_audio, load_image, resolve_resolution

        captions = self._encode_prompts(prompt, duration)
        height, width = resolve_resolution(resolution, image_path)
        audio = load_audio(audio_path)
        samples = round(48000 * duration)
        if audio.shape[-1] < samples:
            raise ValueError(f"Driving audio is shorter than requested duration={duration}s")
        audio = audio[..., :samples]

        audio_key = (self._file_sha256(audio_path), float(duration))
        cached_audio = self._audio_feat_cache.get(audio_key)
        if cached_audio is not None:
            self._audio_feat_cache.move_to_end(audio_key)
            audio_ref, speech_cond = cached_audio
        else:
            dac, speech = self._ensure_avatar_audio_encoders()
            features = _build_avatar_audio(audio, duration, dac, speech, torch.device("cpu"))
            audio_ref, speech_cond = features[:, :64], features[:, 64:]
            self._audio_feat_cache[audio_key] = (audio_ref, speech_cond)
            self._audio_feat_cache.move_to_end(audio_key)
            while len(self._audio_feat_cache) > _MEDIA_CACHE_MAX:
                self._audio_feat_cache.popitem(last=False)

        img_sha = self._file_sha256(image_path)
        src_key = (img_sha, int(height), int(width))
        hr_key = (img_sha, int(2 * height), int(2 * width))
        source_latent = self._image_latent_cache.get(src_key)
        hr_reference = self._image_latent_cache.get(hr_key) if need_hr_ref else None
        if source_latent is not None:
            self._image_latent_cache.move_to_end(src_key)
        if hr_reference is not None:
            self._image_latent_cache.move_to_end(hr_key)
        if source_latent is None or (need_hr_ref and hr_reference is None):
            vae = self._ensure_light_vae()
            if source_latent is None:
                pixels = load_image(image_path, height, width)
                source_latent = vae.encode_single_image(pixels.to(self.device, dtype=vae.dtype)).transpose(1, 2).cpu()
                del pixels
                self._image_latent_cache[src_key] = source_latent
                self._image_latent_cache.move_to_end(src_key)
            if need_hr_ref and hr_reference is None:
                hr_image = load_image(image_path, 2 * height, 2 * width)
                hr_reference = vae.encode_single_image(hr_image.to(self.device, dtype=vae.dtype)).transpose(1, 2).cpu()
                del hr_image
                self._image_latent_cache[hr_key] = hr_reference
                self._image_latent_cache.move_to_end(hr_key)
            while len(self._image_latent_cache) > _MEDIA_CACHE_MAX:
                self._image_latent_cache.popitem(last=False)

        return {
            "captions": captions,
            "audio": audio,
            "audio_ref": audio_ref,
            "speech_cond": speech_cond,
            "source_latent": source_latent,
            "hr_reference": hr_reference,
            "height": height,
            "width": width,
            "expected_frames": frames_for_duration(duration),
        }

    def _prepare_editing_inputs(
        self,
        *,
        video_path: Path,
        reference_paths: list[Path],
        prompt: str,
        duration: float | None,
        resolution: str,
    ) -> dict:
        from engine.apps.media import load_editing_reference
        from engine.apps.validate_transformers import load_editing_video

        frame_limit = max(1, round(duration * 24)) if duration is not None else None
        vid_key = (self._file_sha256(video_path), resolution, frame_limit)
        cached_vid = self._video_latent_cache.get(vid_key)
        if cached_vid is not None:
            self._video_latent_cache.move_to_end(vid_key)
            source_latent, expected_frames, height, width = cached_vid
            actual_duration = expected_frames / 24.0
            captions = self._encode_prompts(
                prompt,
                actual_duration,
                num_reference_images=len(reference_paths),
            )
        else:
            pixels = load_editing_video(video_path, resolution, frame_limit)
            expected_frames, height, width = pixels.shape[-3:]
            actual_duration = expected_frames / 24.0
            captions = self._encode_prompts(
                prompt,
                actual_duration,
                num_reference_images=len(reference_paths),
            )
            inference_frames = max(9, expected_frames)
            inference_frames += (1 - inference_frames) % 4
            if padding := inference_frames - expected_frames:
                last_frame = pixels[:, :, -1:].expand(-1, -1, padding, -1, -1)
                pixels = torch.cat((pixels, last_frame), dim=2)
            vae = self._ensure_light_vae()
            source_latent = vae.encode_only(pixels.to(self.device, dtype=vae.dtype)).transpose(1, 2).cpu()
            del pixels
            self._video_latent_cache[vid_key] = (source_latent, expected_frames, height, width)
            self._video_latent_cache.move_to_end(vid_key)
            while len(self._video_latent_cache) > _MEDIA_CACHE_MAX:
                self._video_latent_cache.popitem(last=False)

        ref_latents_list = []
        for ref_p in reference_paths:
            ref_key = (self._file_sha256(ref_p), -1, int(resolution))
            cached_ref = self._image_latent_cache.get(ref_key)
            if cached_ref is not None:
                self._image_latent_cache.move_to_end(ref_key)
                ref_latents_list.append(cached_ref)
            else:
                vae = self._ensure_light_vae()
                ref_px = load_editing_reference(ref_p, resolution)
                ref_lat = vae.encode_single_image(ref_px.to(self.device, dtype=vae.dtype)).transpose(1, 2).cpu()
                del ref_px
                self._image_latent_cache[ref_key] = ref_lat
                self._image_latent_cache.move_to_end(ref_key)
                while len(self._image_latent_cache) > _MEDIA_CACHE_MAX:
                    self._image_latent_cache.popitem(last=False)
                ref_latents_list.append(ref_lat)
        ref_latents = tuple(ref_latents_list)

        return {
            "captions": captions,
            "source_latent": source_latent,
            "ref_latents": ref_latents or (source_latent[:, :, :1],),
            "height": height,
            "width": width,
            "expected_frames": expected_frames,
        }

    def _iter_avatar_chunks(
        self,
        prep: dict,
        *,
        duration: float,
        seed: int,
        num_steps: int,
        teacache: bool,
        decode_frames: bool,
    ) -> Iterator[tuple[int, torch.Tensor | None, np.ndarray | None, float]]:
        from engine.apps.media import frames_from_video

        captions = prep["captions"]
        chunks = 1 + round(duration * 2)
        hw = (prep["height"], prep["width"])

        if self.use_mlx:
            backbone = self._ensure_mlx_backbone()
            assert isinstance(backbone, ViduS3AvatarMLXBackbone)
            vae = self._ensure_light_vae() if decode_frames else None
            if vae is not None:
                vae.model.streaming_decode_finish()
            cap_idx = 0
            cap_kv = backbone.get_caption_kv(captions[0]["hidden"])
            prefill_lat = None
            try:
                for idx in range(chunks):
                    prompt_time = max(0, idx - 1) * 0.5
                    while cap_idx + 1 < len(captions) and captions[cap_idx + 1]["start"] <= prompt_time:
                        cap_idx += 1
                        cap_kv = backbone.get_caption_kv(captions[cap_idx]["hidden"])
                    t0 = time.perf_counter()
                    lat = backbone.infer_chunk(
                        mode="prefill" if idx == 0 else "decode",
                        caption_kv=cap_kv,
                        cond_video_latent=prep["source_latent"] if idx == 0 else None,
                        audio_ref=prep["audio_ref"],
                        speech_cond=prep["speech_cond"],
                        hw=hw,
                        seed=seed,
                        num_steps=num_steps,
                        teacache=teacache,
                    )
                    if not decode_frames:
                        yield idx, lat, None, (time.perf_counter() - t0) * 1000.0
                        continue
                    assert vae is not None
                    if idx == 0:
                        prefill_lat = lat
                        yield idx, lat, None, (time.perf_counter() - t0) * 1000.0
                        continue
                    win = torch.cat((prefill_lat, lat), dim=2) if prefill_lat is not None else lat
                    prefill_lat = None
                    decoded = vae.streaming_decode_chunk(win[0].to(vae.dtype))
                    frames_np = frames_from_video(decoded.cpu().permute(1, 0, 2, 3).unsqueeze(0))
                    yield idx, lat, frames_np, (time.perf_counter() - t0) * 1000.0
            finally:
                backbone.reset()
                if vae is not None:
                    vae.streaming_decode_finish()
                _cleanup_devices()
            return

        # Dynamic-quantization PyTorch fallback path (strictly requires approved 0600 profile).
        from engine.transformer import ViduS3AvatarBackboneRequest, build_vidu_s3_model

        backbone = build_vidu_s3_model(
            {
                "role": "backbone",
                "variant": "mini",
                "path": str(self.backbone_dir),
                "device": self.device,
                "dtype": "bf16",
                "gemm_backend": self.gemm_backend,
                "cp_group": None,
            },
            task="avatar",
        )
        vae = self._ensure_light_vae() if decode_frames else None
        if vae is not None:
            vae.model.streaming_decode_finish()
        try:
            apply_dynamic_quantization(
                backbone,
                task="avatar",
                role="backbone",
                checkpoint_dir=self.backbone_dir,
                gemm_backend=self.gemm_backend,
            )
            request = ViduS3AvatarBackboneRequest(
                prompt=captions[0]["hidden"],
                prompt_mask=captions[0]["mask"],
                audio_ref=prep["audio_ref"],
                speech_cond=prep["speech_cond"],
                resolution=hw,
                duration=duration,
                seed=seed,
                cond_video_latent=prep["source_latent"],
                mode="prefill",
                cache_references=True,
            )
            cap_idx = 0
            prev_cap = None
            prefill_lat = None
            for idx in range(chunks):
                t0 = time.perf_counter()
                prompt_time = max(0, idx - 1) * 0.5
                while cap_idx + 1 < len(captions) and captions[cap_idx + 1]["start"] <= prompt_time:
                    cap_idx += 1
                cap = captions[cap_idx]
                if cap_idx == prev_cap:
                    request = replace(request, prompt=None, prompt_mask=None)
                else:
                    request = replace(request, prompt=cap["hidden"], prompt_mask=cap["mask"])
                    prev_cap = cap_idx
                lat = backbone.infer(request).video_latent.cpu()
                request = replace(request, mode="decode")
                if not decode_frames or idx == 0:
                    if idx == 0:
                        prefill_lat = lat
                    yield idx, lat, None, (time.perf_counter() - t0) * 1000.0
                    continue
                assert vae is not None
                win = torch.cat((prefill_lat, lat), dim=2) if prefill_lat is not None else lat
                prefill_lat = None
                decoded = vae.streaming_decode_chunk(win[0].to(vae.dtype))
                frames_np = frames_from_video(decoded.cpu().permute(1, 0, 2, 3).unsqueeze(0))
                yield idx, lat, frames_np, (time.perf_counter() - t0) * 1000.0
        finally:
            if vae is not None:
                vae.streaming_decode_finish()
            backbone.release()
            del backbone
            _cleanup_devices()

    def _iter_editing_chunks(
        self,
        prep: dict,
        *,
        seed: int,
        num_steps: int,
        teacache: bool,
        decode_frames: bool,
    ) -> Iterator[tuple[int, torch.Tensor | None, np.ndarray | None, float]]:
        from engine.apps.media import frames_from_video

        captions = prep["captions"]
        source_latent = prep["source_latent"]
        chunks = source_latent.shape[2]

        if self.use_mlx:
            backbone = self._ensure_mlx_backbone()
            assert isinstance(backbone, ViduS3EditingMLXBackbone)
            vae = self._ensure_light_vae() if decode_frames else None
            if vae is not None:
                vae.model.streaming_decode_finish()
            try:
                for idx in range(chunks):
                    t0 = time.perf_counter()
                    lat = backbone.infer_chunk(
                        mode="prefill" if idx == 0 else "decode",
                        source_latent=source_latent,
                        caption_hidden=captions[0]["hidden"] if idx == 0 else None,
                        reference_latents=prep["ref_latents"] if idx == 0 else None,
                        seed=seed,
                        num_steps=num_steps,
                        teacache=teacache,
                    )
                    if not decode_frames:
                        yield idx, lat, None, (time.perf_counter() - t0) * 1000.0
                        continue
                    assert vae is not None
                    decoded = vae.streaming_decode_chunk(lat[0].to(vae.dtype))
                    frames_np = frames_from_video(decoded.cpu().permute(1, 0, 2, 3).unsqueeze(0))
                    yield idx, lat, frames_np, (time.perf_counter() - t0) * 1000.0
            finally:
                backbone.reset()
                if vae is not None:
                    vae.streaming_decode_finish()
                _cleanup_devices()
            return

        # Dynamic-quantization PyTorch fallback path.
        from engine.transformer import ViduS3EditingBackboneRequest, build_vidu_s3_model

        backbone = build_vidu_s3_model(
            {
                "role": "backbone",
                "variant": "mini",
                "path": str(self.backbone_dir),
                "device": self.device,
                "dtype": "bf16",
                "gemm_backend": self.gemm_backend,
                "cp_group": None,
            },
            task="editing",
        )
        vae = self._ensure_light_vae() if decode_frames else None
        if vae is not None:
            vae.model.streaming_decode_finish()
        try:
            apply_dynamic_quantization(
                backbone,
                task="editing",
                role="backbone",
                checkpoint_dir=self.backbone_dir,
                gemm_backend=self.gemm_backend,
            )
            request = ViduS3EditingBackboneRequest(
                source_latent=source_latent,
                prompt=captions[0]["hidden"],
                prompt_mask=captions[0]["mask"],
                reference_latents=prep["ref_latents"],
                seed=seed,
                video_latent_size=(prep["height"] // 16, prep["width"] // 16),
                mode="prefill",
            )
            for idx in range(chunks):
                t0 = time.perf_counter()
                lat = backbone.infer(request).video_latent.cpu()
                request = replace(request, mode="decode")
                if not decode_frames:
                    yield idx, lat, None, (time.perf_counter() - t0) * 1000.0
                    continue
                assert vae is not None
                decoded = vae.streaming_decode_chunk(lat[0].to(vae.dtype))
                frames_np = frames_from_video(decoded.cpu().permute(1, 0, 2, 3).unsqueeze(0))
                yield idx, lat, frames_np, (time.perf_counter() - t0) * 1000.0
        finally:
            if vae is not None:
                vae.streaming_decode_finish()
            backbone.release()
            del backbone
            _cleanup_devices()

    def run_sync(
        self,
        *,
        prompt: str,
        resolution: str,
        seed: int,
        num_steps: int,
        refiner: bool,
        teacache: bool,
        output_path: Path,
        duration: float | None = None,
        image_path: Path | None = None,
        audio_path: Path | None = None,
        video_path: Path | None = None,
        reference_paths: list[Path] | None = None,
    ) -> dict[str, str]:
        with self._lock:
            t_req = time.perf_counter()
            if self.task == "avatar":
                assert image_path is not None and audio_path is not None and duration is not None
                prep = self._prepare_avatar_inputs(
                    image_path=image_path,
                    audio_path=audio_path,
                    prompt=prompt,
                    duration=duration,
                    resolution=resolution,
                    need_hr_ref=refiner,
                )
                chunk_iter = self._iter_avatar_chunks(
                    prep, duration=duration, seed=seed, num_steps=num_steps, teacache=teacache, decode_frames=not refiner
                )
                audio_mux = prep["audio"]
                chunk_seconds = 0.5
            else:
                assert video_path is not None
                prep = self._prepare_editing_inputs(
                    video_path=video_path,
                    reference_paths=reference_paths or [],
                    prompt=prompt,
                    duration=duration,
                    resolution=resolution,
                )
                chunk_iter = self._iter_editing_chunks(
                    prep, seed=seed, num_steps=num_steps, teacache=teacache, decode_frames=not refiner
                )
                audio_mux = None
                chunk_seconds = 4.0 / 24.0

            low_res: list[torch.Tensor] = []
            chunk_times: list[float] = []
            ttff_ms: float | None = None
            expected_frames = prep["expected_frames"]
            out_w, out_h = prep["width"], prep["height"]
            mux_proc: subprocess.Popen | None = None
            mux_tmp: tempfile.TemporaryDirectory | None = None
            emitted = 0

            def _start_mux_pipe() -> subprocess.Popen:
                nonlocal mux_tmp
                mux_tmp = tempfile.TemporaryDirectory(prefix="vidu-mux-")
                cmd = [
                    get_ffmpeg_exe(),
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{out_w}x{out_h}",
                    "-r",
                    "24",
                    "-i",
                    "pipe:0",
                ]
                if audio_mux is not None:
                    wav_path = Path(mux_tmp.name) / "audio.wav"
                    padded = torch.cat((audio_mux.new_zeros(1, 2, 2000), audio_mux), dim=-1)[
                        ..., : expected_frames * 2000
                    ]
                    sf.write(wav_path, padded[0].T.numpy(), 48000, subtype="PCM_16")
                    cmd.extend(["-i", str(wav_path), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac"])
                else:
                    cmd.extend(["-an"])
                cmd.extend(
                    [
                        "-c:v",
                        "libx264",
                        "-preset",
                        "fast",
                        "-crf",
                        "16",
                        "-pix_fmt",
                        "yuv420p",
                        "-t",
                        str(expected_frames / 24.0),
                        "-movflags",
                        "+faststart",
                        str(output_path),
                    ]
                )
                return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

            try:
                for idx, lat, frames_np, elapsed_ms in chunk_iter:
                    if lat is not None:
                        low_res.append(lat)
                    if frames_np is not None:
                        if ttff_ms is None:
                            ttff_ms = (time.perf_counter() - t_req) * 1000.0
                        if not refiner:
                            if mux_proc is None:
                                out_h, out_w = int(frames_np.shape[1]), int(frames_np.shape[2])
                                mux_proc = _start_mux_pipe()
                            remaining = expected_frames - emitted
                            if remaining > 0 and mux_proc.stdin is not None:
                                slice_np = frames_np[:remaining]
                                try:
                                    mux_proc.stdin.write(slice_np.tobytes())
                                except BrokenPipeError:
                                    pass
                                emitted += slice_np.shape[0]
                    if idx > 0:
                        chunk_times.append(elapsed_ms)

                if refiner:
                    all_frames = self._run_refiner_stage(
                        low_res=low_res,
                        seed=seed,
                        audio_ref=prep.get("audio_ref"),
                        hr_reference=prep.get("hr_reference"),
                    )[:expected_frames]
                    ttff_ms = (time.perf_counter() - t_req) * 1000.0
                    out_h, out_w = int(all_frames.shape[1]), int(all_frames.shape[2])
                    _mux_complete_mp4(all_frames, output_path, fps=24, audio_tensor=audio_mux)
                elif mux_proc is not None:
                    assert mux_proc.stdin is not None
                    try:
                        mux_proc.stdin.close()
                    except BrokenPipeError:
                        pass
                    stderr = mux_proc.stderr.read().decode("utf-8", errors="replace") if mux_proc.stderr else ""
                    rc = mux_proc.wait()
                    mux_proc = None
                    if rc != 0:
                        raise RuntimeError(f"ffmpeg MP4 mux failed ({rc}): {stderr}")
                else:
                    raise RuntimeError("No decoded video frames produced")
            finally:
                if mux_proc is not None:
                    try:
                        if mux_proc.stdin and not mux_proc.stdin.closed:
                            mux_proc.stdin.close()
                    except Exception:
                        pass
                    mux_proc.kill()
                    mux_proc.wait()
                if mux_tmp is not None:
                    mux_tmp.cleanup()

            med_ms = sorted(chunk_times)[len(chunk_times) // 2] if chunk_times else 0.0
            rtf = (med_ms / 1000.0) / chunk_seconds if med_ms > 0 else 0.0
            mlx_mib, mps_mib = _device_memory_telemetry()
            return {
                "X-Vidu-Engine": "mlx-fp16" if self.use_mlx else "torch-mps-dynamic",
                "X-Vidu-Resolution": f"{out_w}x{out_h}",
                "X-Vidu-Steps": str(num_steps),
                "X-Vidu-Refiner": "true" if refiner else "false",
                "X-Vidu-TeaCache": "true" if teacache else "false",
                "X-Vidu-Chunk-Ms-Median": f"{med_ms:.1f}",
                "X-Vidu-RTF": f"{rtf:.2f}",
                "X-Vidu-TTFF-Ms": f"{ttff_ms or 0.0:.1f}",
                "X-Vidu-MLX-Active-MiB": f"{mlx_mib:.1f}",
                "X-Vidu-MPS-Allocated-MiB": f"{mps_mib:.1f}",
            }

    def start_stream(
        self,
        *,
        prompt: str,
        resolution: str,
        seed: int,
        num_steps: int,
        teacache: bool,
        stream_format: str,
        tmp_dir: Path,
        duration: float | None = None,
        image_path: Path | None = None,
        audio_path: Path | None = None,
        video_path: Path | None = None,
        reference_paths: list[Path] | None = None,
    ) -> tuple[Iterator[bytes], dict[str, str]]:
        """Return a true chunk-level byte iterator backed by a live zero-latency ffmpeg pipe."""
        if stream_format not in _STREAM_FORMATS:
            raise ValueError(f"stream_format must be one of {sorted(_STREAM_FORMATS)}, got {stream_format!r}")

        # Acquire lock for full lifetime of streaming generation so GPU state stays strictly serialized.
        self._lock.acquire()
        try:
            if self.task == "avatar":
                assert image_path is not None and audio_path is not None and duration is not None
                prep = self._prepare_avatar_inputs(
                    image_path=image_path,
                    audio_path=audio_path,
                    prompt=prompt,
                    duration=duration,
                    resolution=resolution,
                    need_hr_ref=False,
                )
                wav_path: Path | None = tmp_dir / "stream_audio.wav"
                audio_mux = torch.cat((prep["audio"].new_zeros(1, 2, 2000), prep["audio"]), dim=-1)[
                    ..., : prep["expected_frames"] * 2000
                ]
                sf.write(wav_path, audio_mux[0].T.numpy(), 48000, subtype="PCM_16")
                chunk_iter = self._iter_avatar_chunks(
                    prep, duration=duration, seed=seed, num_steps=num_steps, teacache=teacache, decode_frames=True
                )
            else:
                assert video_path is not None
                prep = self._prepare_editing_inputs(
                    video_path=video_path,
                    reference_paths=reference_paths or [],
                    prompt=prompt,
                    duration=duration,
                    resolution=resolution,
                )
                wav_path = None
                chunk_iter = self._iter_editing_chunks(
                    prep, seed=seed, num_steps=num_steps, teacache=teacache, decode_frames=True
                )
            if self.use_mlx:
                backbone = self._ensure_mlx_backbone()
                self._ensure_light_vae()
                backbone.get_caption_kv(prep["captions"][0]["hidden"])
        except Exception:
            self._lock.release()
            raise

        cmd = _build_stream_ffmpeg_cmd(
            task=self.task,
            width=prep["width"],
            height=prep["height"],
            expected_frames=prep["expected_frames"],
            stream_format=stream_format,
            audio_wav_path=wav_path,
            fps=24,
        )
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

        out_q: queue.Queue[bytes | BaseException | None] = queue.Queue(maxsize=64)
        stop_ev = threading.Event()
        stderr_buf: list[bytes] = []

        def _reader() -> None:
            try:
                while not stop_ev.is_set():
                    data = proc.stdout.read1(32768)
                    if not data:
                        break
                    out_q.put(data)
            except BaseException as exc:
                out_q.put(exc)
            finally:
                out_q.put(None)

        def _err_reader() -> None:
            try:
                stderr_buf.append(proc.stderr.read())
            except Exception:
                pass

        def _producer() -> None:
            emitted = 0
            target = prep["expected_frames"]
            try:
                for _idx, _lat, frames_np, _elapsed in chunk_iter:
                    if stop_ev.is_set():
                        break
                    if frames_np is None:
                        continue
                    remaining = target - emitted
                    if remaining <= 0:
                        break
                    slice_np = frames_np[:remaining]
                    proc.stdin.write(slice_np.tobytes())
                    proc.stdin.flush()
                    emitted += slice_np.shape[0]
            except BrokenPipeError:
                pass
            except BaseException as exc:
                LOGGER.exception("[%s] Stream producer failed", self.model_id)
                out_q.put(exc)
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

        r_thread = threading.Thread(target=_reader, daemon=True)
        e_thread = threading.Thread(target=_err_reader, daemon=True)
        p_thread = threading.Thread(target=_producer, daemon=True)
        r_thread.start()
        e_thread.start()
        p_thread.start()

        def _byte_stream() -> Iterator[bytes]:
            try:
                while True:
                    item = out_q.get()
                    if item is None:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    yield item
                rc = proc.wait(timeout=15)
                if rc != 0 and not stop_ev.is_set():
                    msg = b"".join(stderr_buf).decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"ffmpeg stream failed ({rc}): {msg}")
            finally:
                stop_ev.set()
                try:
                    if proc.stdin and not proc.stdin.closed:
                        proc.stdin.close()
                except Exception:
                    pass
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
                p_thread.join(timeout=15)
                r_thread.join(timeout=5)
                e_thread.join(timeout=2)
                _cleanup_devices()
                self._lock.release()

        mlx_mib, mps_mib = _device_memory_telemetry()
        headers = {
            "X-Vidu-Engine": "mlx-fp16" if self.use_mlx else "torch-mps-dynamic",
            "X-Vidu-Resolution": f"{prep['width']}x{prep['height']}",
            "X-Vidu-Steps": str(num_steps),
            "X-Vidu-Refiner": "false",
            "X-Vidu-TeaCache": "true" if teacache else "false",
            "X-Vidu-MLX-Active-MiB": f"{mlx_mib:.1f}",
            "X-Vidu-MPS-Allocated-MiB": f"{mps_mib:.1f}",
            "X-Accel-Buffering": "no",
            "Cache-Control": "no-cache",
        }
        return _byte_stream(), headers


def prompt_text_cache_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def create_app(runner: ViduS3MetalRunner) -> FastAPI:
    app = FastAPI(title=f"Vidu-S3 Metal ({runner.model_id})")

    @app.get("/health")
    def health() -> dict:
        mlx_mib, mps_mib = _device_memory_telemetry()
        return {
            "status": "ok",
            "model": runner.model_id,
            "device": str(runner.device),
            "engine": "mlx-fp16" if runner.use_mlx else "torch-mps-dynamic",
            "backbone_loaded": runner._mlx_backbone is not None,
            "mlx_active_mib": mlx_mib,
            "mps_allocated_mib": mps_mib,
        }

    @app.get("/v1/models")
    def list_models() -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": runner.model_id,
                    "object": "model",
                    "created": runner.created,
                    "owned_by": "vidu-s3-metal",
                }
            ],
        }

    async def _save_uploads(
        tmp_dir: Path,
        *,
        image: UploadFile | None,
        audio: UploadFile | None,
        video: UploadFile | None,
        input_references: UploadFile | None,
        reference_image: list[UploadFile] | None,
        duration: float | None,
    ) -> dict:
        if runner.task == "avatar":
            if image is None or audio is None:
                raise HTTPException(status_code=400, detail="Avatar requires both 'image' and 'audio' uploads")
            img_path = tmp_dir / (Path(image.filename or "portrait.png").name)
            aud_path = tmp_dir / (Path(audio.filename or "speech.wav").name)
            img_path.write_bytes(await image.read())
            aud_path.write_bytes(await audio.read())
            dur = 4.0 if duration is None else float(duration)
            if dur < 1.0 or dur > 60.0 or round(dur * 2) != dur * 2:
                raise HTTPException(status_code=400, detail="duration must be in [1.0, 60.0] in 0.5s increments")
            return {"image_path": img_path, "audio_path": aud_path, "duration": dur}
        src_upload = video or input_references
        if src_upload is None:
            raise HTTPException(status_code=400, detail="Editing requires 'video' (or 'input_references') upload")
        vid_path = tmp_dir / (Path(src_upload.filename or "source.mp4").name)
        vid_path.write_bytes(await src_upload.read())
        refs = reference_image or []
        if len(refs) > 2:
            raise HTTPException(status_code=400, detail="Editing accepts at most 2 reference images")
        ref_paths = []
        for idx, ref in enumerate(refs):
            rp = tmp_dir / f"ref_{idx}_{Path(ref.filename or 'ref.png').name}"
            rp.write_bytes(await ref.read())
            ref_paths.append(rp)
        return {"video_path": vid_path, "reference_paths": ref_paths, "duration": duration}

    @app.post("/v1/videos/sync")
    async def generate_video(
        model: Annotated[str, Form(...)],
        prompt: Annotated[str, Form(...)],
        duration: Annotated[float | None, Form()] = None,
        resolution: Annotated[str, Form()] = "512",
        seed: Annotated[int, Form()] = 42,
        num_steps: Annotated[int | None, Form()] = None,
        refiner: Annotated[str | None, Form()] = None,
        teacache: Annotated[str | None, Form()] = None,
        image: UploadFile | None = File(default=None),
        audio: UploadFile | None = File(default=None),
        video: UploadFile | None = File(default=None),
        input_references: UploadFile | None = File(default=None),
        reference_image: list[UploadFile] | None = File(default=None),
    ) -> Response:
        if model != runner.model_id:
            raise HTTPException(status_code=404, detail=f"Unknown model: {model}")
        if not prompt.strip():
            raise HTTPException(status_code=400, detail="prompt must not be empty")
        try:
            use_refiner = _parse_bool(refiner, default=False)
            use_teacache = _parse_bool(teacache, default=False)
            steps = _validate_request_options(
                runner.task,
                resolution=resolution,
                seed=seed,
                duration=duration,
                num_steps=num_steps,
                refiner=use_refiner,
                teacache=use_teacache,
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc), "type": "invalid_request_error"}})

        with tempfile.TemporaryDirectory(prefix=f"{runner.model_id}-req-") as tmp:
            tmp_dir = Path(tmp)
            out_path = tmp_dir / "output.mp4"
            try:
                saved = await _save_uploads(
                    tmp_dir,
                    image=image,
                    audio=audio,
                    video=video,
                    input_references=input_references,
                    reference_image=reference_image,
                    duration=duration,
                )
                perf_headers = runner.run_sync(
                    prompt=prompt,
                    resolution=resolution,
                    seed=seed,
                    num_steps=steps,
                    refiner=use_refiner,
                    teacache=use_teacache,
                    output_path=out_path,
                    **saved,
                )
                return Response(content=out_path.read_bytes(), media_type="video/mp4", headers=perf_headers)
            except HTTPException:
                raise
            except ValueError as exc:
                return JSONResponse(status_code=400, content={"error": {"message": str(exc), "type": "invalid_request_error"}})
            except Exception as exc:
                LOGGER.exception("[%s] Inference failed", runner.model_id)
                return JSONResponse(status_code=500, content={"error": {"message": str(exc), "type": "server_error"}})

    @app.post("/v1/videos/stream")
    async def stream_video(
        model: Annotated[str, Form(...)],
        prompt: Annotated[str, Form(...)],
        duration: Annotated[float | None, Form()] = None,
        resolution: Annotated[str, Form()] = "512",
        seed: Annotated[int, Form()] = 42,
        num_steps: Annotated[int | None, Form()] = None,
        refiner: Annotated[str | None, Form()] = None,
        teacache: Annotated[str | None, Form()] = None,
        stream_format: Annotated[str, Form()] = "fmp4",
        image: UploadFile | None = File(default=None),
        audio: UploadFile | None = File(default=None),
        video: UploadFile | None = File(default=None),
        input_references: UploadFile | None = File(default=None),
        reference_image: list[UploadFile] | None = File(default=None),
    ) -> Response:
        if model != runner.model_id:
            raise HTTPException(status_code=404, detail=f"Unknown model: {model}")
        if not prompt.strip():
            raise HTTPException(status_code=400, detail="prompt must not be empty")
        fmt = stream_format.strip().lower()
        if fmt not in _STREAM_FORMATS:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": f"stream_format must be one of {sorted(_STREAM_FORMATS)}", "type": "invalid_request_error"}},
            )
        try:
            use_refiner = _parse_bool(refiner, default=False)
            if use_refiner:
                raise ValueError("/v1/videos/stream requires refiner=false; use /v1/videos/sync for refiner=true")
            use_teacache = _parse_bool(teacache, default=False)
            steps = _validate_request_options(
                runner.task,
                resolution=resolution,
                seed=seed,
                duration=duration,
                num_steps=num_steps,
                refiner=False,
                teacache=use_teacache,
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc), "type": "invalid_request_error"}})

        tmp_obj = tempfile.TemporaryDirectory(prefix=f"{runner.model_id}-stream-")
        tmp_dir = Path(tmp_obj.name)
        try:
            saved = await _save_uploads(
                tmp_dir,
                image=image,
                audio=audio,
                video=video,
                input_references=input_references,
                reference_image=reference_image,
                duration=duration,
            )
            byte_iter, headers = runner.start_stream(
                prompt=prompt,
                resolution=resolution,
                seed=seed,
                num_steps=steps,
                teacache=use_teacache,
                stream_format=fmt,
                tmp_dir=tmp_dir,
                **saved,
            )
        except HTTPException:
            tmp_obj.cleanup()
            raise
        except ValueError as exc:
            tmp_obj.cleanup()
            return JSONResponse(status_code=400, content={"error": {"message": str(exc), "type": "invalid_request_error"}})
        except Exception as exc:
            tmp_obj.cleanup()
            LOGGER.exception("[%s] Stream setup failed", runner.model_id)
            return JSONResponse(status_code=500, content={"error": {"message": str(exc), "type": "server_error"}})

        def _cleanup_iter() -> Iterator[bytes]:
            try:
                yield from byte_iter
            finally:
                tmp_obj.cleanup()

        return StreamingResponse(_cleanup_iter(), media_type=_STREAM_FORMATS[fmt], headers=headers)

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Vidu-S3 Mini Metal HTTP server")
    parser.add_argument("--encode-prompts-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--prompts-json", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--output-pt", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--task", choices=("avatar", "editing"), default=None)
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--vidu-root", type=Path, default=None)
    parser.add_argument("--text-encoder-dir", type=Path, required=True)
    parser.add_argument("--video-vae-path", type=Path, default=None)
    parser.add_argument("--wav2vec-dir", type=Path, default=None)
    parser.add_argument("--gemm-backend", choices=("int8", "bf16"), default="int8")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.encode_prompts_worker:
        if args.prompts_json is None or args.output_pt is None:
            parser.error("--encode-prompts-worker requires --prompts-json and --output-pt")
        return _run_encode_prompts_worker(args.text_encoder_dir, args.prompts_json, args.output_pt)

    for flag, val in (
        ("--task", args.task),
        ("--served-model-name", args.served_model_name),
        ("--vidu-root", args.vidu_root),
        ("--video-vae-path", args.video_vae_path),
        ("--port", args.port),
    ):
        if val is None:
            parser.error(f"{flag} is required in server mode")
    runner = ViduS3MetalRunner(
        task=args.task,
        model_id=args.served_model_name,
        vidu_root=args.vidu_root,
        text_encoder_dir=args.text_encoder_dir,
        video_vae_path=args.video_vae_path,
        wav2vec_dir=args.wav2vec_dir,
        gemm_backend=args.gemm_backend,
    )
    app = create_app(runner)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
