# SPDX-License-Identifier: Apache-2.0
"""Image EXIF/scale/tiling pre-gate and OCR structure/anti-repetition gate for PaddleOCR-VL-1.8."""

from __future__ import annotations

import base64
from collections import Counter
from dataclasses import dataclass
import io
import re
from typing import Any

import numpy as np
from PIL import Image, ImageOps

OFFICIAL_PROMPTS = (
    "OCR:",
    "Table Recognition:",
    "Formula Recognition:",
    "Chart Recognition:",
)
MAX_IMAGE_PIXELS = 2048 * 2048
_DATA_URL_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", re.DOTALL)
_HTML_TAG_RE = re.compile(r"<(/?)(table|tr|td|th)\b[^>]*>", re.IGNORECASE)


@dataclass(frozen=True)
class GateReport:
    passed: bool
    score: float
    reasons: tuple[str, ...]
    metrics: dict[str, float]

    def header_summary(self) -> str:
        parts = [f"score={self.score:.2f}"]
        for key in ("chars", "lines", "rep_ratio", "tag_imbalance", "brace_imbalance"):
            if key in self.metrics:
                val = self.metrics[key]
                if key in ("chars", "lines", "tag_imbalance", "brace_imbalance"):
                    parts.append(f"{key}={int(val)}")
                else:
                    parts.append(f"{key}={val:.2f}")
        return ";".join(parts)


def normalize_task_prompt(text: str) -> tuple[str, str, bool]:
    """Normalize prompt to one of the four official PaddleOCR-VL prefixes; return (prompt, task_key, changed)."""
    raw = (text or "").strip()
    if raw in OFFICIAL_PROMPTS:
        return raw, raw[:-1].lower(), False
    low = raw.lower()
    for official in OFFICIAL_PROMPTS:
        if low == official.lower() or low == official[:-1].lower():
            return official, official[:-1].lower(), (raw != official)
    if any(k in low for k in ("table", "表格")):
        return "Table Recognition:", "table recognition", True
    if any(k in low for k in ("formula", "latex", "公式")):
        return "Formula Recognition:", "formula recognition", True
    if any(k in low for k in ("chart", "图表", "柱状图", "折线图")):
        return "Chart Recognition:", "chart recognition", True
    if not raw or any(k in low for k in ("ocr", "识别文字", "提取文字", "转成文字", "extract text")):
        return "OCR:", "ocr", (raw != "OCR:")
    return raw, "custom", False


def decode_data_url_image(url: str) -> tuple[Image.Image, str] | None:
    match = _DATA_URL_RE.match((url or "").strip())
    if not match:
        return None
    mime, b64 = match.group(1).lower(), match.group(2)
    try:
        raw = base64.b64decode(b64, validate=False)
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            out = img.copy()
        return out, mime
    except Exception:
        return None


def encode_image_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def preprocess_image(
    img: Image.Image,
    *,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> tuple[Image.Image, list[str]]:
    """Apply EXIF orientation transpose and safe pixel-cap downscaling."""
    notes: list[str] = []
    transposed = ImageOps.exif_transpose(img)
    if transposed.size != img.size or transposed.tobytes() != img.tobytes():
        notes.append("exif-transposed")
    work = transposed.convert("RGB")
    w, h = work.size
    if w * h > max_pixels:
        scale = (max_pixels / float(w * h)) ** 0.5
        nw = max(32, int(round(w * scale)))
        nh = max(32, int(round(h * scale)))
        work = work.resize((nw, nh), Image.Resampling.LANCZOS)
        notes.append(f"resized={nw}x{nh}")
    return work, notes


def split_tall_image_strips(
    img: Image.Image,
    *,
    max_strip_height: int = 1600,
    min_aspect_ratio: float = 2.2,
    force_split: bool = False,
) -> list[Image.Image]:
    """Slice a tall document screenshot into horizontal strips at lowest-variance whitespace valleys."""
    w, h = img.size
    if not force_split and (h <= max_strip_height or (h / max(1.0, float(w))) < min_aspect_ratio):
        return [img]
    if h < 256:
        return [img]

    gray = np.asarray(img.convert("L"), dtype=np.float32)
    row_std = np.std(gray, axis=1)
    # Smooth row variance to prefer clean blank margins between lines.
    kernel = np.ones(7, dtype=np.float32) / 7.0
    smooth = np.convolve(row_std, kernel, mode="same")

    if force_split and h <= max_strip_height:
        lo = int(h * 0.35)
        hi = int(h * 0.65)
        cut = lo + int(np.argmin(smooth[lo:hi]))
        return [img.crop((0, 0, w, cut)), img.crop((0, cut, w, h))]

    strips: list[Image.Image] = []
    y = 0
    while y < h:
        rem = h - y
        if rem <= max_strip_height:
            strips.append(img.crop((0, y, w, h)))
            break
        lo = y + int(max_strip_height * 0.65)
        hi = min(h - 64, y + max_strip_height)
        cut = lo + int(np.argmin(smooth[lo:hi])) if hi > lo else min(h, y + max_strip_height)
        strips.append(img.crop((0, y, w, cut)))
        y = cut
    return strips


def repetition_loop_ratio(text: str) -> float:
    """Detect severe line-level or n-gram repetition loops in VLM OCR outputs."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 8]
    line_rep = 0.0
    if len(lines) >= 6:
        counts = Counter(lines)
        top_cnt = counts.most_common(1)[0][1]
        if top_cnt >= 4:
            line_rep = top_cnt / float(len(lines))

    compact = re.sub(r"\s+", "", text)
    ngram_rep = 0.0
    if len(compact) >= 60:
        for n in (8, 12, 20):
            if len(compact) < n * 4:
                continue
            grams = [compact[i : i + n] for i in range(0, len(compact) - n + 1)]
            top_cnt = Counter(grams).most_common(1)[0][1]
            if top_cnt >= 5:
                ngram_rep = max(ngram_rep, (top_cnt * n) / float(len(compact)))
    return min(1.0, max(line_rep, ngram_rep))


def evaluate_ocr_output(
    payload: dict[str, Any],
    *,
    task_key: str,
) -> GateReport:
    """Evaluate PaddleOCR-VL chat.completion response for truncation, loops, and structure."""
    reasons: list[str] = []
    metrics: dict[str, float] = {}

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return GateReport(passed=False, score=0.0, reasons=("missing_choices",), metrics=metrics)
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        return GateReport(passed=False, score=0.0, reasons=("missing_content",), metrics=metrics)

    stripped = content.strip()
    metrics["chars"] = float(len(stripped))
    metrics["lines"] = float(len(stripped.splitlines())) if stripped else 0.0

    if finish_reason != "stop":
        reasons.append(f"finish_{finish_reason or 'unknown'}")
    if not stripped:
        reasons.append("empty_output")

    rep = repetition_loop_ratio(stripped)
    metrics["rep_ratio"] = rep
    if rep >= 0.45:
        reasons.append("repetition_loop")

    if task_key == "table recognition" and "<table" in stripped.lower():
        opens: Counter[str] = Counter()
        closes: Counter[str] = Counter()
        for slash, tag in _HTML_TAG_RE.findall(stripped):
            t = tag.lower()
            if slash:
                closes[t] += 1
            else:
                opens[t] += 1
        imbalance = sum(abs(opens[t] - closes[t]) for t in ("table", "tr", "td", "th"))
        metrics["tag_imbalance"] = float(imbalance)
        if imbalance > 2:
            reasons.append("unbalanced_table_tags")

    if task_key == "formula recognition":
        unescaped_open = len(re.findall(r"(?<!\\)\{", stripped))
        unescaped_close = len(re.findall(r"(?<!\\)\}", stripped))
        imbalance = abs(unescaped_open - unescaped_close)
        metrics["brace_imbalance"] = float(imbalance)
        if imbalance > 2:
            reasons.append("unbalanced_formula_braces")

    hard = {"missing_choices", "missing_content", "empty_output", "repetition_loop", "finish_length"}
    if any(r in hard for r in reasons):
        score = 0.15
    else:
        score = max(0.2, 1.0 - 0.2 * len(reasons))
    return GateReport(passed=not reasons, score=score, reasons=tuple(reasons), metrics=metrics)
