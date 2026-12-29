# SPDX-License-Identifier: Apache-2.0
"""Pre-gate normalization, safe HTTPS URL checks, and zero-GPU image quality gate for Qwen-Image-2.1-Turbo."""

from __future__ import annotations

from dataclasses import dataclass
import base64
import io
import ipaddress
import json
import re
import socket
from typing import Any
from urllib.parse import urlparse

import numpy as np
from PIL import Image

MAX_IMAGE_PIXELS = 2048 * 2048
SIZE_MULTIPLE = 16
_SIZE_RE = re.compile(r"^\s*(\d+)\s*[xX]\s*(\d+)\s*$")
_ZERO_WIDTH_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u2060]")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class SizeSpec:
    width: int
    height: int
    adjusted: bool

    @property
    def text(self) -> str:
        return f"{self.width}x{self.height}"


@dataclass(frozen=True)
class PromptReport:
    prompt: str
    cleaned: bool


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
            "out_mean",
            "out_std",
            "sharpness",
            "sat_clip_ratio",
            "checkerboard",
            "alpha_visible",
            "vlm_alignment",
            "vlm_quality",
        ):
            if key in self.metrics:
                val = self.metrics[key]
                if key in ("width", "height", "vlm_alignment", "vlm_quality"):
                    parts.append(f"{key}={int(val)}")
                elif key in ("sat_clip_ratio", "alpha_visible"):
                    parts.append(f"{key}={val:.3f}")
                else:
                    parts.append(f"{key}={val:.2f}")
        return ";".join(parts)


def normalize_prompt(prompt: str) -> PromptReport:
    """Strip invisible/control characters and normalize whitespace without altering intent."""
    cleaned = _CTRL_RE.sub("", _ZERO_WIDTH_RE.sub("", prompt))
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\r\n?|\n{3,}", "\n\n", cleaned).strip()
    return PromptReport(prompt=cleaned, cleaned=(cleaned != prompt))


def parse_and_align_size(raw_size: str, *, max_pixels: int = MAX_IMAGE_PIXELS) -> SizeSpec:
    """Parse WxH, enforce pixel cap, and align dimensions to multiples of 16."""
    match = _SIZE_RE.match(raw_size or "")
    if not match:
        raise ValueError(f"无效的 size 参数: {raw_size!r}，格式应为 WxH")
    orig_w, orig_h = int(match.group(1)), int(match.group(2))
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError(f"size 宽高必须为正整数: {raw_size!r}")
    if orig_w * orig_h > max_pixels:
        raise ValueError(
            f"目标尺寸 {orig_w}x{orig_h} ({orig_w * orig_h} 像素) 超过安全上限 {max_pixels} 像素"
        )
    w = max(SIZE_MULTIPLE, (orig_w // SIZE_MULTIPLE) * SIZE_MULTIPLE)
    h = max(SIZE_MULTIPLE, (orig_h // SIZE_MULTIPLE) * SIZE_MULTIPLE)
    if orig_w % SIZE_MULTIPLE != 0:
        w_up = w + SIZE_MULTIPLE
        if w_up * h <= max_pixels and (w_up - orig_w) < (orig_w - w):
            w = w_up
    if orig_h % SIZE_MULTIPLE != 0:
        h_up = h + SIZE_MULTIPLE
        if w * h_up <= max_pixels and (h_up - orig_h) < (orig_h - h):
            h = h_up
    if w * h > max_pixels:
        raise ValueError(f"对齐 16 倍数后的尺寸 {w}x{h} 超过安全上限 {max_pixels} 像素")
    return SizeSpec(width=w, height=h, adjusted=(w != orig_w or h != orig_h))


def _is_blocked_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_https_url(url: str) -> str:
    """Validate that a remote image URL is public HTTPS and does not resolve to local/private IPs."""
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError("图片 url 必须为合法的 HTTPS 地址")
    host = parsed.hostname.lower().rstrip(".")
    if host in ("localhost", "ip6-localhost") or host.endswith((".local", ".internal", ".localhost")):
        raise ValueError(f"拒绝访问本机或内网域名: {host}")
    try:
        if _is_blocked_ip(host):
            raise ValueError(f"拒绝访问非公网 IP 地址: {host}")
        return raw
    except ValueError as exc:
        if "拒绝访问" in str(exc):
            raise
    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"无法解析图片域名 {host}: {exc}") from exc
    for info in infos:
        addr = info[4][0]
        if _is_blocked_ip(addr):
            raise ValueError(f"图片域名 {host} 解析到受限地址 {addr}")
    return raw


def _laplacian_sharpness(gray: np.ndarray) -> float:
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


def _checkerboard_score(gray: np.ndarray) -> float:
    """Measure 2x2 alternating checkerboard artifact energy relative to local gradient."""
    if gray.shape[0] < 4 or gray.shape[1] < 4:
        return 0.0
    cb = np.abs(gray[:-1, :-1] - gray[:-1, 1:] - gray[1:, :-1] + gray[1:, 1:])
    gx = np.abs(gray[:, 1:] - gray[:, :-1])
    gy = np.abs(gray[1:, :] - gray[:-1, :])
    grad = float(np.mean(gx) + np.mean(gy)) + 1.0
    return float(np.mean(cb)) / grad


def evaluate_image_output(
    out_bytes: bytes,
    *,
    expected_size: tuple[int, int] | None = None,
    min_std: float = 6.0,
    max_checkerboard: float = 3.5,
    min_sharpness: float = 8.0,
    max_color_cast: float = 140.0,
) -> GateReport:
    """Evaluate generated/edited PNG output using zero-GPU Pillow/numpy checks."""
    reasons: list[str] = []
    metrics: dict[str, float] = {}
    try:
        with Image.open(io.BytesIO(out_bytes)) as img:
            img.load()
            mode = img.mode
            w, h = img.size
            has_alpha = mode in ("RGBA", "LA")
            if has_alpha:
                rgba = np.asarray(img.convert("RGBA"), dtype=np.float32)
                rgb = rgba[:, :, :3]
                alpha = rgba[:, :, 3]
            else:
                rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
                alpha = None
    except Exception:
        return GateReport(passed=False, score=0.0, reasons=("undecodable_image",), metrics={})

    metrics["width"] = float(w)
    metrics["height"] = float(h)
    if expected_size is not None and (w, h) != expected_size:
        reasons.append("size_mismatch")
    if not np.all(np.isfinite(rgb)):
        return GateReport(passed=False, score=0.0, reasons=("non_finite",), metrics=metrics)

    if alpha is not None:
        if not np.all(np.isfinite(alpha)):
            return GateReport(passed=False, score=0.0, reasons=("non_finite",), metrics=metrics)
        visible_mask = alpha > 8.0
        alpha_visible = float(np.mean(visible_mask))
        metrics["alpha_visible"] = alpha_visible
        if alpha_visible < 0.02:
            reasons.append("empty_alpha")
        active_rgb = rgb[visible_mask] if np.any(visible_mask) else rgb.reshape(-1, 3)
    else:
        active_rgb = rgb.reshape(-1, 3)

    out_mean = float(np.mean(active_rgb))
    out_std = float(np.std(active_rgb))
    sat_clip = float(np.mean((active_rgb <= 1.0) | (active_rgb >= 254.0)))
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    sharpness = _laplacian_sharpness(gray)
    checkerboard = _checkerboard_score(gray)

    metrics["out_mean"] = out_mean
    metrics["out_std"] = out_std
    metrics["sat_clip_ratio"] = sat_clip
    metrics["sharpness"] = sharpness
    metrics["checkerboard"] = checkerboard

    if out_mean < 3.0 or out_mean > 252.0:
        reasons.append("black_or_white_collapse")
    if out_std < min_std:
        reasons.append("low_variance_fog")
    if sat_clip > 0.85:
        reasons.append("overexposed_or_clipped")
    if min_sharpness > 0.0 and sharpness < min_sharpness:
        reasons.append("severe_blur")
    if checkerboard > max_checkerboard and sharpness > 10.0:
        reasons.append("checkerboard_artifact")

    # Detect extreme single-channel VAE tint collapse (one channel pinned while another is dead).
    ch_means = [float(np.mean(active_rgb[:, c])) for c in range(3)]
    ch_stds = [float(np.std(active_rgb[:, c])) for c in range(3)]
    color_span = max(ch_means) - min(ch_means)
    metrics["color_span"] = color_span
    if max_color_cast > 0.0 and color_span > max_color_cast and min(ch_stds) < 2.0:
        reasons.append("color_channel_collapse")

    hard = {"undecodable_image", "non_finite", "empty_alpha", "black_or_white_collapse", "color_channel_collapse"}
    if any(r in hard for r in reasons):
        score = 0.05
    else:
        score = max(0.1, 1.0 - 0.2 * len(reasons))
    return GateReport(passed=not reasons, score=score, reasons=tuple(reasons), metrics=metrics)


def make_vlm_thumbnail_data_url(out_bytes: bytes, *, max_side: int = 512) -> str | None:
    """Encode a compact JPEG data URL for zero-local-VRAM external VLM alignment judging."""
    try:
        with Image.open(io.BytesIO(out_bytes)) as img:
            work = img.convert("RGB")
            work.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            work.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def parse_vlm_judge_verdict(
    raw_text: str,
    *,
    min_alignment: int = 3,
    min_quality: int = 3,
) -> tuple[bool, tuple[str, ...], dict[str, float]] | None:
    """Parse external VLM JSON rubric into (passed, reasons, metrics); return None if unparseable."""
    text = (raw_text or "").strip()
    if not text:
        return None
    if "```" in text:
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if m:
            text = m.group(1)
    else:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            text = m.group(0)
    try:
        obj = json.loads(text)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    align = obj.get("alignment")
    qual = obj.get("visual_quality")
    artifacts = obj.get("artifacts")
    if not isinstance(align, (int, float)) or not isinstance(qual, (int, float)):
        return None
    align_i = max(1, min(5, int(round(float(align)))))
    qual_i = max(1, min(5, int(round(float(qual)))))
    reasons: list[str] = []
    if align_i < min_alignment:
        reasons.append("vlm_misaligned")
    if qual_i < min_quality:
        reasons.append("vlm_low_quality")
    if artifacts is True:
        reasons.append("vlm_visual_artifacts")
    return (not reasons), tuple(reasons), {"vlm_alignment": float(align_i), "vlm_quality": float(qual_i)}


def merge_vlm_verdict(
    base: GateReport,
    verdict: tuple[bool, tuple[str, ...], dict[str, float]],
) -> GateReport:
    """Combine L0/L1 signal GateReport with L2 VLM alignment verdict."""
    vlm_ok, vlm_reasons, vlm_metrics = verdict
    merged_metrics = dict(base.metrics)
    merged_metrics.update(vlm_metrics)
    merged_reasons = tuple(dict.fromkeys(base.reasons + vlm_reasons))
    passed = base.passed and vlm_ok
    if passed:
        vlm_norm = (vlm_metrics["vlm_alignment"] + vlm_metrics["vlm_quality"]) / 10.0
        score = round(min(1.0, 0.5 * base.score + 0.5 * vlm_norm), 3)
    else:
        score = min(base.score, max(0.15, 0.6 - 0.15 * len(merged_reasons)))
    return GateReport(passed=passed, score=score, reasons=merged_reasons, metrics=merged_metrics)
