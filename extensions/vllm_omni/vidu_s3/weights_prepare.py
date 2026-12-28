# SPDX-License-Identifier: Apache-2.0
"""Model discovery, safe validation, and ModelScope download helper for Vidu-S3 Mini.

All four weight sources (GensPI/Vidu-S3, google/t5gemma-9b-9b-prefixlm-it,
Wan-AI/Wan2.2-TI2V-5B, facebook/wav2vec2-base-960h) are fetched from ModelScope
without requiring a gated Hugging Face token. For T5Gemma, only the encoder
shards (model-00001..00004-of-00009, ~18.5 GB) are downloaded and indexed,
saving ~22.2 GB of unused decoder weights.

Never executes cached Python code or deserializes untrusted pickle files.
Safetensors integrity is checked by reading only the JSON header and validating
tensor offsets against actual file size.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

sys.dont_write_bytecode = True

MODELSCOPE_VIDU_REPO = "GensPI/Vidu-S3"
MODELSCOPE_TEXT_ENCODER_REPO = "google/t5gemma-9b-9b-prefixlm-it"
MODELSCOPE_VIDEO_VAE_REPO = "Wan-AI/Wan2.2-TI2V-5B"
VIDEO_VAE_FILE = "Wan2.2_VAE.pth"
MODELSCOPE_WAV2VEC_REPO = "facebook/wav2vec2-base-960h"

# T5Gemma-9B-9B encoder weights live exclusively in shards 00001..00004.
T5GEMMA_ENCODER_SHARDS = (
    "model-00001-of-00009.safetensors",
    "model-00002-of-00009.safetensors",
    "model-00003-of-00009.safetensors",
    "model-00004-of-00009.safetensors",
)

MIN_FREE_DISK_BYTES = {
    "avatar": 70 * 1024**3,
    "editing": 52 * 1024**3,
}


def _modelscope_cache_root() -> Path:
    custom = os.environ.get("MODELSCOPE_CACHE", "").strip()
    if custom:
        return Path(custom).expanduser() / "hub/models"
    return Path.home() / ".cache/modelscope/hub/models"


def _hf_hub_cache_root() -> Path:
    for env_key, suffix in (("HF_HUB_CACHE", ""), ("HF_HOME", "hub"), ("XDG_CACHE_HOME", "huggingface/hub")):
        val = os.environ.get(env_key, "").strip()
        if val:
            base = Path(val).expanduser()
            return base / suffix if suffix else base
    return Path.home() / ".cache/huggingface/hub"


def _safe_within(path: Path, root: Path) -> Path:
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"Path escapes cache boundary: {path} (root={root})") from exc
    return resolved_path


def validate_safetensors_header(path: Path) -> None:
    """Validate safetensors header JSON and byte offsets without loading tensors."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing safetensors file: {path}")
    file_size = path.stat().st_size
    if file_size < 16:
        raise ValueError(f"Truncated safetensors file: {path}")
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        if header_len == 0 or header_len > 64 * 1024 * 1024 or 8 + header_len > file_size:
            raise ValueError(f"Invalid safetensors header length ({header_len}) in {path}")
        header = json.loads(f.read(header_len).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header object in {path}")
    data_size = file_size - 8 - header_len
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(v, int) for v in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > data_size
        ):
            raise ValueError(f"Corrupted tensor offset for {name!r} in {path}")


def validate_sharded_dir(directory: Path, root: Path, *, required_shards: tuple[str, ...] | None = None) -> None:
    _safe_within(directory, root)
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {directory}")
    json.loads(config_path.read_text(encoding="utf-8"))

    if required_shards is not None:
        for shard_name in required_shards:
            shard = _safe_within(directory / shard_name, directory)
            validate_safetensors_header(shard)
        return

    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid weight_map in {index_path}")
        for shard_name in sorted(set(weight_map.values())):
            shard = _safe_within(directory / shard_name, directory)
            validate_safetensors_header(shard)
    else:
        validate_safetensors_header(_safe_within(directory / "model.safetensors", directory))


def _find_hf_snapshot(repo_id: str, required_file: str) -> Path | None:
    repo_dir = _hf_hub_cache_root() / ("models--" + repo_id.replace("/", "--"))
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    for snap in sorted(snapshots_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if snap.is_dir() and (snap / required_file).is_file():
            return snap
    return None


def _run_modelscope_download(repo_id: str, includes: list[str]) -> None:
    if shutil.which("modelscope") is None:
        raise RuntimeError("缺少 modelscope CLI；请先安装 modelscope，再准备 Vidu-S3 权重")
    cmd = ["modelscope", "download", "--max-workers", "2", "--model", repo_id, "--include", *includes]
    subprocess.run(cmd, check=True, stdout=sys.stderr)


def _prepare_t5gemma_encoder_view(raw_dir: Path) -> Path:
    """Create a clean encoder-only symlink directory so transformers loads only shards 00001..00004."""
    index_path = raw_dir / "model.safetensors.index.json"
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index_data.get("weight_map", {})
    encoder_map = {k: v for k, v in weight_map.items() if v in T5GEMMA_ENCODER_SHARDS}
    if not encoder_map:
        raise ValueError(f"No encoder weights found in {index_path}")

    view_dir = Path.home() / "Library/Application Support/vidu-s3-shared/t5gemma-encoder-only"
    view_dir.mkdir(parents=True, exist_ok=True)
    for filename in (
        "config.json",
        "generation_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        *T5GEMMA_ENCODER_SHARDS,
    ):
        src = raw_dir / filename
        dst = view_dir / filename
        if src.is_file():
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            dst.symlink_to(src.resolve())

    filtered_index = {
        "metadata": index_data.get("metadata", {}),
        "weight_map": encoder_map,
    }
    (view_dir / "model.safetensors.index.json").write_text(
        json.dumps(filtered_index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return view_dir


def resolve_and_validate(
    *,
    task: str,
    model_id: str,
    gemm_backend: str = "int8",
    check_only: bool = False,
) -> tuple[str, Path, Path, Path, Path | None]:
    sub = "quantized" if gemm_backend == "int8" else "bf16"
    ms_root = _modelscope_cache_root()

    # 1. Vidu-S3 weights (ModelScope cache or VIDU_S3_MODEL_DIR override)
    override_vidu = os.environ.get("VIDU_S3_MODEL_DIR", "").strip()
    vidu_root = Path(override_vidu).expanduser().resolve() if override_vidu else (ms_root / MODELSCOPE_VIDU_REPO)

    backbone_dir = vidu_root / f"{task}-mini/backbone/{sub}"
    refiner_dir = vidu_root / f"refiner/{task}/quantized"
    lightvae_file = vidu_root / "lightvae/decoder.safetensors"

    need_vidu = not (backbone_dir.is_dir() and refiner_dir.is_dir() and lightvae_file.is_file())
    if task == "avatar" and not (vidu_root / "audio_vae/model.safetensors").is_file():
        need_vidu = True
    if need_vidu:
        if check_only:
            raise FileNotFoundError(
                f"缺少 Vidu-S3 {task}-mini 权重目录：{vidu_root}（请去掉 --check-only 自动下载或设置 VIDU_S3_MODEL_DIR）"
            )
        free_bytes = shutil.disk_usage(ms_root if ms_root.exists() else Path.home()).free
        if free_bytes < MIN_FREE_DISK_BYTES[task]:
            raise RuntimeError(
                f"磁盘可用空间不足：{free_bytes / 1024**3:.1f} GiB < 建议最低 {MIN_FREE_DISK_BYTES[task] / 1024**3:.0f} GiB"
            )
        includes = [
            f"{task}-mini/model_index.json",
            f"{task}-mini/backbone/{sub}/*",
            f"refiner/{task}/quantized/*",
            "lightvae/decoder.safetensors",
        ]
        if task == "avatar":
            includes.extend(["audio_vae/config.json", "audio_vae/model.safetensors"])
        _run_modelscope_download(MODELSCOPE_VIDU_REPO, includes)

    validate_sharded_dir(backbone_dir, vidu_root)
    validate_sharded_dir(refiner_dir, vidu_root)
    validate_safetensors_header(_safe_within(lightvae_file, vidu_root))
    if task == "avatar":
        validate_safetensors_header(_safe_within(vidu_root / "audio_vae/model.safetensors", vidu_root))

    # 2. Text encoder: google/t5gemma-9b-9b-prefixlm-it (encoder shards 00001..00004 only)
    override_te = os.environ.get("VIDU_S3_TEXT_ENCODER_DIR", "").strip()
    if override_te:
        text_encoder_dir = Path(override_te).expanduser().resolve()
        validate_sharded_dir(text_encoder_dir, text_encoder_dir)
    else:
        ms_te = ms_root / MODELSCOPE_TEXT_ENCODER_REPO
        hf_te = _find_hf_snapshot(MODELSCOPE_TEXT_ENCODER_REPO, "config.json")
        raw_te = ms_te if (ms_te / "config.json").is_file() else hf_te
        if raw_te is None or not all((raw_te / s).is_file() for s in T5GEMMA_ENCODER_SHARDS):
            if check_only:
                raise FileNotFoundError(
                    f"缺少共享文本编码器 {MODELSCOPE_TEXT_ENCODER_REPO}（encoder 分片 00001..00004）"
                )
            _run_modelscope_download(
                MODELSCOPE_TEXT_ENCODER_REPO,
                ["*.json", "*.model", *T5GEMMA_ENCODER_SHARDS],
            )
            raw_te = ms_te
        validate_sharded_dir(raw_te, raw_te, required_shards=T5GEMMA_ENCODER_SHARDS)
        text_encoder_dir = _prepare_t5gemma_encoder_view(raw_te)

    # 3. Video VAE: Wan-AI/Wan2.2-TI2V-5B / Wan2.2_VAE.pth
    override_vae = os.environ.get("VIDU_S3_VIDEO_VAE_PATH", "").strip()
    if override_vae:
        video_vae_path = Path(override_vae).expanduser().resolve()
    else:
        ms_vae = ms_root / MODELSCOPE_VIDEO_VAE_REPO / VIDEO_VAE_FILE
        hf_snap = _find_hf_snapshot(MODELSCOPE_VIDEO_VAE_REPO, VIDEO_VAE_FILE)
        if ms_vae.is_file():
            video_vae_path = ms_vae
        elif hf_snap is not None:
            video_vae_path = hf_snap / VIDEO_VAE_FILE
        elif check_only:
            raise FileNotFoundError(f"缺少共享视频 VAE：{MODELSCOPE_VIDEO_VAE_REPO}/{VIDEO_VAE_FILE}")
        else:
            _run_modelscope_download(MODELSCOPE_VIDEO_VAE_REPO, [VIDEO_VAE_FILE])
            video_vae_path = ms_vae
    if not video_vae_path.is_file() or video_vae_path.stat().st_size < 100 * 1024 * 1024:
        raise ValueError(f"视频 VAE 文件不完整：{video_vae_path}")

    # 4. Wav2Vec2 (Avatar only)
    wav2vec_dir: Path | None = None
    if task == "avatar":
        override_w2v = os.environ.get("VIDU_S3_WAV2VEC_DIR", "").strip()
        if override_w2v:
            wav2vec_dir = Path(override_w2v).expanduser().resolve()
        else:
            ms_w2v = ms_root / MODELSCOPE_WAV2VEC_REPO
            hf_w2v = _find_hf_snapshot(MODELSCOPE_WAV2VEC_REPO, "model.safetensors")
            if (ms_w2v / "model.safetensors").is_file():
                wav2vec_dir = ms_w2v
            elif hf_w2v is not None:
                wav2vec_dir = hf_w2v
            elif check_only:
                raise FileNotFoundError(f"缺少 Avatar 语音编码器：{MODELSCOPE_WAV2VEC_REPO}")
            else:
                _run_modelscope_download(
                    MODELSCOPE_WAV2VEC_REPO,
                    ["config.json", "preprocessor_config.json", "model.safetensors"],
                )
                wav2vec_dir = ms_w2v
        validate_sharded_dir(wav2vec_dir, wav2vec_dir)

    return model_id, vidu_root, text_encoder_dir, video_vae_path, wav2vec_dir


def cli_main(task: str, model_id: str) -> int:
    parser = argparse.ArgumentParser(description=f"Prepare and validate {model_id} weights")
    parser.add_argument("--check-only", action="store_true", help="Only validate existing cached weights without downloading")
    parser.add_argument(
        "--gemm-backend",
        choices=("int8", "bf16"),
        default=os.environ.get("VIDU_S3_GEMM_BACKEND", "int8"),
        help="Backbone weight format (default: int8)",
    )
    args = parser.parse_args()
    mid, vidu_root, text_dir, vae_path, w2v_dir = resolve_and_validate(
        task=task,
        model_id=model_id,
        gemm_backend=args.gemm_backend,
        check_only=args.check_only,
    )
    print(mid)
    print(vidu_root)
    print(text_dir)
    print(vae_path)
    if w2v_dir is not None:
        print(w2v_dir)
    return 0
