# SPDX-License-Identifier: Apache-2.0
"""Pre-gate normalization and reference-based quality gate for SeedVR2 7B FP16."""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np
from PIL import Image

MAX_FRAME_PIXELS = 407_040
SIZE_MULTIPLE = 16
_SIZE_RE = re.compile(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$")


@dataclass(frozen=True)
class SizeSpec:
    width: int
    height: int
    adjusted: bool

    @property
    def text(self) -> str:
        return f"{self.width}x{self.height}"


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    nb_frames: int
    duration_s: float
    is_vfr: bool
    has_audio: bool


@dataclass(frozen=True)
class GateReport:
    passed: bool
    score: float
    reasons: tuple[str, ...]
    metrics: dict[str, float]

    def header_summary(self) -> str:
        parts = [f"score={self.score:.2f}"]
        for key in (
            "width",
            "height",
            "psnr_db",
            "ssim",
            "color_drift",
            "sharpness",
            "frames",
            "black_ratio",
            "freeze_ratio",
            "flicker_ratio",
        ):
            if key in self.metrics:
                val = self.metrics[key]
                if key in ("width", "height", "frames"):
                    parts.append(f"{key}={int(val)}")
                elif key in ("ssim", "black_ratio", "freeze_ratio", "flicker_ratio"):
                    parts.append(f"{key}={val:.3f}")
                else:
                    parts.append(f"{key}={val:.2f}")
        return ";".join(parts)


def find_binary(name: str) -> str | None:
    for candidate in (
        shutil.which(name),
        f"/opt/homebrew/bin/{name}",
        f"/opt/homebrew/opt/ffmpeg@7/bin/{name}",
        f"/usr/local/bin/{name}",
    ):
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def parse_and_align_size(raw_size: str) -> SizeSpec:
    """Parse WxH, align to multiples of 16, and enforce SeedVR2 407,040 pixel cap."""
    match = _SIZE_RE.match(raw_size or "")
    if not match:
        raise ValueError(f"无效的 size 参数: {raw_size!r}，格式应为 WxH")
    orig_w, orig_h = int(match.group(1)), int(match.group(2))
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"size 宽高必须为正整数: {raw_size!r}")
    if orig_w * orig_h > MAX_FRAME_PIXELS:
        raise ValueError(
            f"目标尺寸 {orig_w}x{orig_h} ({orig_w * orig_h} 像素) 超过 SeedVR2 单帧上限 {MAX_FRAME_PIXELS} 像素"
        )
    w = max(SIZE_MULTIPLE, (orig_w // SIZE_MULTIPLE) * SIZE_MULTIPLE)
    h = max(SIZE_MULTIPLE, (orig_h // SIZE_MULTIPLE) * SIZE_MULTIPLE)
    if orig_w % SIZE_MULTIPLE != 0:
        w_up = w + SIZE_MULTIPLE
        if w_up * h <= MAX_FRAME_PIXELS and (w_up - orig_w) < (orig_w - w):
            w = w_up
    if orig_h % SIZE_MULTIPLE != 0:
        h_up = h + SIZE_MULTIPLE
        if w * h_up <= MAX_FRAME_PIXELS and (h_up - orig_h) < (orig_h - h):
            h = h_up
    if w * h > MAX_FRAME_PIXELS:
        raise ValueError(
            f"对齐 16 倍数后的尺寸 {w}x{h} 超过 SeedVR2 单帧上限 {MAX_FRAME_PIXELS} 像素"
        )
    return SizeSpec(width=w, height=h, adjusted=(w != orig_w or h != orig_h))


def decode_image_rgb(raw: bytes) -> Image.Image:
    with Image.open(io.BytesIO(raw)) as img:
        return img.convert("RGB")


def _ssim_luma(a: np.ndarray, b: np.ndarray) -> float:
    """Global/windowed luminance SSIM between two float32 RGB arrays in [0, 255]."""
    ya = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    yb = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    h, w = ya.shape
    bs = 16
    if h < bs or w < bs:
        mu_a, mu_b = float(np.mean(ya)), float(np.mean(yb))
        va, vb = float(np.var(ya)), float(np.var(yb))
        cov = float(np.mean((ya - mu_a) * (yb - mu_b)))
        return ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / (
            (mu_a * mu_a + mu_b * mu_b + c1) * (va + vb + c2) + 1e-12
        )
    nh, nw = h // bs, w // bs
    ya_b = ya[: nh * bs, : nw * bs].reshape(nh, bs, nw, bs).transpose(0, 2, 1, 3).reshape(-1, bs * bs)
    yb_b = yb[: nh * bs, : nw * bs].reshape(nh, bs, nw, bs).transpose(0, 2, 1, 3).reshape(-1, bs * bs)
    mu_a = np.mean(ya_b, axis=1)
    mu_b = np.mean(yb_b, axis=1)
    va = np.var(ya_b, axis=1)
    vb = np.var(yb_b, axis=1)
    cov = np.mean((ya_b - mu_a[:, None]) * (yb_b - mu_b[:, None]), axis=1)
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / (
        (mu_a * mu_a + mu_b * mu_b + c1) * (va + vb + c2) + 1e-12
    )
    return float(np.mean(ssim_map))


def _laplacian_sharpness(rgb: np.ndarray) -> float:
    gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def compare_frame_to_ref(out_img: Image.Image, ref_img: Image.Image) -> dict[str, float]:
    out_rgb = np.asarray(out_img.convert("RGB"), dtype=np.float32)
    ref_rgb = np.asarray(ref_img.convert("RGB"), dtype=np.float32)
    down_img = out_img.convert("RGB").resize(ref_img.size, Image.Resampling.BICUBIC)
    down_rgb = np.asarray(down_img, dtype=np.float32)
    mse = float(np.mean((down_rgb - ref_rgb) ** 2))
    psnr_db = 60.0 if mse < 1e-6 else 10.0 * math.log10((255.0 * 255.0) / mse)
    ssim = _ssim_luma(down_rgb, ref_rgb)
    mean_diff = np.abs(np.mean(down_rgb, axis=(0, 1)) - np.mean(ref_rgb, axis=(0, 1)))
    color_drift = float(np.max(mean_diff))
    return {
        "psnr_db": psnr_db,
        "ssim": ssim,
        "color_drift": color_drift,
        "sharpness": _laplacian_sharpness(out_rgb),
        "out_std": float(np.std(out_rgb)),
        "out_mean": float(np.mean(out_rgb)),
    }


def evaluate_image_output(
    out_bytes: bytes,
    ref_img: Image.Image,
    *,
    expected_size: tuple[int, int] | None = None,
    min_psnr_db: float = 16.0,
    min_ssim: float = 0.55,
    max_color_drift: float = 35.0,
) -> GateReport:
    reasons: list[str] = []
    metrics: dict[str, float] = {}
    try:
        out_img = decode_image_rgb(out_bytes)
    except Exception:
        return GateReport(passed=False, score=0.0, reasons=("undecodable_image",), metrics={})

    w, h = out_img.size
    metrics["width"] = float(w)
    metrics["height"] = float(h)
    if expected_size is not None and (w, h) != expected_size:
        reasons.append("size_mismatch")

    arr = np.asarray(out_img, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        return GateReport(passed=False, score=0.0, reasons=("non_finite",), metrics=metrics)

    cmp_metrics = compare_frame_to_ref(out_img, ref_img)
    metrics.update(cmp_metrics)
    ref_std = float(np.std(np.asarray(ref_img.convert("RGB"), dtype=np.float32)))

    if ref_std > 5.0 and cmp_metrics["out_std"] < 2.0:
        reasons.append("flat_or_collapsed")
    if cmp_metrics["out_mean"] < 2.0 or cmp_metrics["out_mean"] > 253.0:
        if ref_std > 5.0:
            reasons.append("black_or_white_collapse")
    if cmp_metrics["psnr_db"] < min_psnr_db:
        reasons.append("low_ref_psnr")
    if cmp_metrics["ssim"] < min_ssim:
        reasons.append("low_ref_ssim")
    if cmp_metrics["color_drift"] > max_color_drift:
        reasons.append("color_drift")

    hard = {"undecodable_image", "non_finite", "flat_or_collapsed", "black_or_white_collapse"}
    if any(r in hard for r in reasons):
        score = 0.05
    else:
        score = max(0.1, 1.0 - 0.2 * len(reasons) + min(0.05, cmp_metrics["ssim"] * 0.05))
        score = min(1.0, score)
    return GateReport(passed=not reasons, score=score, reasons=tuple(reasons), metrics=metrics)


def _parse_fraction(text: str | None) -> float:
    if not text:
        return 0.0
    if "/" in text:
        num, den = text.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def probe_video(video_path: Path) -> VideoProbe:
    ffprobe = find_binary("ffprobe")
    if not ffprobe:
        raise RuntimeError("缺少 ffprobe 命令")
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            "-count_frames",
            str(video_path),
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise ValueError(f"ffprobe 解析视频失败: {proc.stderr.strip()[:200]}")
    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise ValueError("输入文件不包含有效视频流")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    w = int(v_stream.get("width") or 0)
    h = int(v_stream.get("height") or 0)
    r_fps = _parse_fraction(v_stream.get("r_frame_rate"))
    avg_fps = _parse_fraction(v_stream.get("avg_frame_rate"))
    fps = avg_fps if avg_fps > 0 else (r_fps if r_fps > 0 else 24.0)
    is_vfr = r_fps > 0 and avg_fps > 0 and abs(r_fps - avg_fps) / max(r_fps, avg_fps) > 0.03
    nb_frames_raw = v_stream.get("nb_read_frames") or v_stream.get("nb_frames") or "0"
    try:
        nb_frames = int(nb_frames_raw)
    except ValueError:
        nb_frames = 0
    dur_raw = v_stream.get("duration") or (data.get("format") or {}).get("duration") or "0"
    try:
        duration_s = float(dur_raw)
    except ValueError:
        duration_s = (nb_frames / fps) if (nb_frames > 0 and fps > 0) else 0.0
    return VideoProbe(
        width=w,
        height=h,
        fps=fps,
        nb_frames=nb_frames,
        duration_s=duration_s,
        is_vfr=is_vfr,
        has_audio=has_audio,
    )


def normalize_video_cfr(video_bytes: bytes) -> tuple[bytes, VideoProbe, bool]:
    """Convert VFR input video to clean CFR MP4 if needed; return (bytes, probe, converted)."""
    ffmpeg = find_binary("ffmpeg")
    with tempfile.TemporaryDirectory(prefix="seedvr2-pre-") as tmp:
        src = Path(tmp) / "input.mp4"
        src.write_bytes(video_bytes)
        probe = probe_video(src)
        if not probe.is_vfr or not ffmpeg:
            return video_bytes, probe, False
        dst = Path(tmp) / "cfr.mp4"
        target_fps = max(1.0, min(60.0, round(probe.fps, 3)))
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-vsync",
                "cfr",
                "-r",
                f"{target_fps:g}",
                "-c:v",
                "libx264",
                "-crf",
                "14",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(dst),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
            return video_bytes, probe, False
        new_probe = probe_video(dst)
        return dst.read_bytes(), new_probe, True


def remux_source_audio(restored_mp4: bytes, source_mp4: bytes) -> tuple[bytes, bool]:
    """Preserve original audio track on restored MP4 when output has no audio stream."""
    ffmpeg = find_binary("ffmpeg")
    if not ffmpeg:
        return restored_mp4, False
    with tempfile.TemporaryDirectory(prefix="seedvr2-mux-") as tmp:
        src_p = Path(tmp) / "src.mp4"
        res_p = Path(tmp) / "res.mp4"
        out_p = Path(tmp) / "out.mp4"
        src_p.write_bytes(source_mp4)
        res_p.write_bytes(restored_mp4)
        try:
            src_probe = probe_video(src_p)
            res_probe = probe_video(res_p)
        except Exception:
            return restored_mp4, False
        if not src_probe.has_audio or res_probe.has_audio:
            return restored_mp4, False
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(res_p),
                "-i",
                str(src_p),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "copy",
                "-shortest",
                "-movflags",
                "+faststart",
                str(out_p),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0 or not out_p.is_file() or out_p.stat().st_size == 0:
            return restored_mp4, False
        return out_p.read_bytes(), True


def _extract_sampled_frames(video_path: Path, max_frames: int = 5) -> list[Image.Image]:
    ffmpeg = find_binary("ffmpeg")
    if not ffmpeg:
        return []
    with tempfile.TemporaryDirectory(prefix="seedvr2-frames-") as tmp:
        pattern = str(Path(tmp) / "f_%04d.png")
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(video_path), "-frames:v", str(max_frames), pattern],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            return []
        frames: list[Image.Image] = []
        for p in sorted(Path(tmp).glob("f_*.png")):
            with Image.open(p) as im:
                frames.append(im.convert("RGB").copy())
        return frames


def evaluate_video_output(
    out_bytes: bytes,
    src_bytes: bytes,
    *,
    expected_size: tuple[int, int] | None = None,
    min_psnr_db: float = 15.0,
    min_ssim: float = 0.50,
    max_color_drift: float = 35.0,
) -> GateReport:
    reasons: list[str] = []
    metrics: dict[str, float] = {}
    with tempfile.TemporaryDirectory(prefix="seedvr2-eval-") as tmp:
        out_p = Path(tmp) / "out.mp4"
        src_p = Path(tmp) / "src.mp4"
        out_p.write_bytes(out_bytes)
        src_p.write_bytes(src_bytes)
        try:
            out_probe = probe_video(out_p)
        except Exception:
            return GateReport(passed=False, score=0.0, reasons=("undecodable_video",), metrics={})

        metrics["width"] = float(out_probe.width)
        metrics["height"] = float(out_probe.height)
        metrics["frames"] = float(out_probe.nb_frames)
        if expected_size is not None and (out_probe.width, out_probe.height) != expected_size:
            reasons.append("size_mismatch")
        if out_probe.nb_frames <= 0:
            reasons.append("empty_video")
            return GateReport(passed=False, score=0.0, reasons=tuple(reasons), metrics=metrics)

        out_frames = _extract_sampled_frames(out_p, max_frames=8)
        src_frames = _extract_sampled_frames(src_p, max_frames=8)
        if not out_frames:
            return GateReport(passed=False, score=0.0, reasons=("no_decodable_frames",), metrics=metrics)

        black_count = 0
        luma_means: list[float] = []
        psnrs: list[float] = []
        ssims: list[float] = []
        drifts: list[float] = []
        sharps: list[float] = []
        n_cmp = min(len(out_frames), len(src_frames))
        for idx, frame in enumerate(out_frames):
            arr = np.asarray(frame, dtype=np.float32)
            mean_val = float(np.mean(arr))
            std_val = float(np.std(arr))
            luma_means.append(mean_val)
            if mean_val < 3.0 or std_val < 2.0:
                black_count += 1
            if idx < n_cmp:
                cmp_m = compare_frame_to_ref(frame, src_frames[idx])
                psnrs.append(cmp_m["psnr_db"])
                ssims.append(cmp_m["ssim"])
                drifts.append(cmp_m["color_drift"])
                sharps.append(cmp_m["sharpness"])

        black_ratio = black_count / float(len(out_frames))
        metrics["black_ratio"] = black_ratio
        if black_ratio > 0.4:
            reasons.append("black_or_flat_frames")

        # Detect severe inter-frame freeze or luminance flicker on sampled consecutive frames.
        freeze_pairs = 0
        flicker_pairs = 0
        if len(out_frames) >= 2:
            for i in range(1, len(out_frames)):
                a = np.asarray(out_frames[i - 1], dtype=np.float32)
                b = np.asarray(out_frames[i], dtype=np.float32)
                mad = float(np.mean(np.abs(a - b)))
                if mad < 0.05 and len(src_frames) > i:
                    sa = np.asarray(src_frames[i - 1], dtype=np.float32)
                    sb = np.asarray(src_frames[i], dtype=np.float32)
                    if float(np.mean(np.abs(sa - sb))) > 1.5:
                        freeze_pairs += 1
                if abs(luma_means[i] - luma_means[i - 1]) > 45.0:
                    flicker_pairs += 1
            denom = float(len(out_frames) - 1)
            metrics["freeze_ratio"] = freeze_pairs / denom
            metrics["flicker_ratio"] = flicker_pairs / denom
            if metrics["freeze_ratio"] > 0.5:
                reasons.append("frozen_frames")
            if metrics["flicker_ratio"] > 0.5:
                reasons.append("severe_flicker")

        if psnrs:
            metrics["psnr_db"] = float(np.min(psnrs))
            metrics["ssim"] = float(np.min(ssims))
            metrics["color_drift"] = float(np.max(drifts))
            metrics["sharpness"] = float(np.mean(sharps))
            if metrics["psnr_db"] < min_psnr_db:
                reasons.append("low_ref_psnr")
            if metrics["ssim"] < min_ssim:
                reasons.append("low_ref_ssim")
            if metrics["color_drift"] > max_color_drift:
                reasons.append("color_drift")

    hard = {"undecodable_video", "empty_video", "no_decodable_frames", "black_or_flat_frames"}
    if any(r in hard for r in reasons):
        score = 0.05
    else:
        score = max(0.1, 1.0 - 0.18 * len(reasons))
    return GateReport(passed=not reasons, score=score, reasons=tuple(reasons), metrics=metrics)
