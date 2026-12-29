# SPDX-License-Identifier: Apache-2.0
"""Pre-gate image normalization and post-gate geometry/mask quality checks for WeVisOne-VL-4B."""

from __future__ import annotations

import base64
from collections import Counter
from dataclasses import dataclass
import io
import math
import re
from typing import Any

import numpy as np
from PIL import Image, ImageOps

WEVISONE_TASKS = frozenset(
    {"detection", "referring", "pointing", "counting", "ocr", "segmentation", "matting"}
)
PIXEL_TASKS = frozenset({"segmentation", "matting"})
MAX_IMAGE_PIXELS = 4_194_304
_DATA_URL_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", re.DOTALL)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]")


@dataclass(frozen=True)
class GateReport:
    passed: bool
    score: float
    reasons: tuple[str, ...]
    metrics: dict[str, float]

    def header_summary(self) -> str:
        parts = [f"score={self.score:.2f}"]
        for key in ("objects", "artifacts", "min_mask_cov", "max_mask_cov", "alpha_cov", "rep_ratio"):
            if key in self.metrics:
                val = self.metrics[key]
                if key in ("objects", "artifacts"):
                    parts.append(f"{key}={int(val)}")
                else:
                    parts.append(f"{key}={val:.3f}")
        return ";".join(parts)


def clean_query_text(text: str) -> tuple[str, bool]:
    cleaned = _CONTROL_RE.sub("", text or "").strip()
    return cleaned, cleaned != (text or "")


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
    """Apply EXIF orientation transpose and clamp pixel count to WeVisOne's 4,194,304 px budget."""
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
        while nw * nh > max_pixels and nw > 32 and nh > 32:
            nw -= 1
            nh -= 1
        work = work.resize((nw, nh), Image.Resampling.LANCZOS)
        notes.append(f"resized={nw}x{nh}")
    return work, notes


def repetition_loop_ratio(text: str) -> float:
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 8]
    line_rep = 0.0
    if len(lines) >= 6:
        top_cnt = Counter(lines).most_common(1)[0][1]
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


def _expected_artifacts(task: str, objects: int) -> set[str]:
    if objects <= 0:
        return set()
    if task in PIXEL_TASKS:
        expected = {"overlay.png", "alpha.png", "cutout.png"}
        expected.update(f"masks/mask_{idx:03d}.png" for idx in range(objects))
        if task == "segmentation":
            expected.add("segmentation.png")
        return expected
    return {"overlay.png"}


def evaluate_wevisone_output(
    payload: dict[str, Any],
    *,
    requested_task: str | None,
    check_degenerate_box: bool = True,
) -> GateReport:
    """Validate WeVisOne chat.completion output (both structured wevisone_task and plain chat)."""
    reasons: list[str] = []
    metrics: dict[str, float] = {}

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return GateReport(passed=False, score=0.0, reasons=("missing_choices",), metrics=metrics)
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    message = choice.get("message")
    if not isinstance(message, dict):
        return GateReport(passed=False, score=0.0, reasons=("missing_message",), metrics=metrics)

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        reasons.append("empty_content")
    if finish_reason != "stop":
        reasons.append(f"finish_{finish_reason or 'unknown'}")

    # Plain chat mode (no wevisone_task requested)
    if not requested_task:
        text = content.strip() if isinstance(content, str) else ""
        rep = repetition_loop_ratio(text)
        metrics["rep_ratio"] = rep
        if rep >= 0.45:
            reasons.append("repetition_loop")
        score = 0.15 if reasons else 1.0
        return GateReport(passed=not reasons, score=score, reasons=tuple(reasons), metrics=metrics)

    pixel = message.get("pixel")
    if not isinstance(pixel, dict):
        reasons.append("missing_pixel")
        return GateReport(passed=False, score=0.1, reasons=tuple(reasons), metrics=metrics)

    task = pixel.get("task")
    size = pixel.get("image_size")
    objects = pixel.get("objects")
    predictions = pixel.get("predictions")
    artifacts = pixel.get("artifacts")

    if task != requested_task or task not in WEVISONE_TASKS:
        reasons.append("task_mismatch")
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(type(v) is not int or v < 1 for v in size)
    ):
        reasons.append("invalid_image_size")
        return GateReport(passed=False, score=0.1, reasons=tuple(reasons), metrics=metrics)
    img_w, img_h = int(size[0]), int(size[1])
    img_area = float(img_w * img_h)

    if type(objects) is not int or not (0 <= objects <= 16):
        reasons.append("invalid_objects_count")
        return GateReport(passed=False, score=0.1, reasons=tuple(reasons), metrics=metrics)
    metrics["objects"] = float(objects)

    if not isinstance(predictions, list) or len(predictions) != objects:
        reasons.append("predictions_count_mismatch")
    else:
        if task == "referring" and objects > 1:
            reasons.append("referring_multi_object")
        for pred in predictions:
            if not isinstance(pred, dict):
                reasons.append("invalid_prediction_item")
                break
            ptype = pred.get("type")
            coords = pred.get("coords")
            if ptype == "box":
                if (
                    not isinstance(coords, list)
                    or len(coords) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(float(v)) for v in coords)
                ):
                    reasons.append("invalid_box_coords")
                    break
                x1, y1, x2, y2 = (float(v) for v in coords)
                if x1 < -0.5 or y1 < -0.5 or x2 > img_w + 0.5 or y2 > img_h + 0.5 or x2 <= x1 or y2 <= y1:
                    reasons.append("box_oob_or_inverted")
                    break
                area = (x2 - x1) * (y2 - y1)
                if check_degenerate_box:
                    if area < 4.0:
                        reasons.append("tiny_degenerate_box")
                    elif task in ("detection", "referring", "counting") and (area / img_area) >= 0.98:
                        reasons.append("full_frame_degenerate_box")
            elif ptype == "point":
                if (
                    not isinstance(coords, list)
                    or len(coords) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(float(v)) for v in coords)
                ):
                    reasons.append("invalid_point_coords")
                    break
                px, py = float(coords[0]), float(coords[1])
                if px < -0.5 or py < -0.5 or px > img_w + 0.5 or py > img_h + 0.5:
                    reasons.append("point_oob")
                    break
            else:
                reasons.append("invalid_prediction_type")
                break

    if not isinstance(artifacts, dict):
        reasons.append("invalid_artifacts_type")
        return GateReport(passed=False, score=0.1, reasons=tuple(reasons), metrics=metrics)

    metrics["artifacts"] = float(len(artifacts))
    expected = _expected_artifacts(requested_task, objects)
    if set(artifacts.keys()) != expected:
        reasons.append("artifacts_keys_mismatch")
    else:
        mask_arrays: list[np.ndarray] = []
        mask_covs: list[float] = []
        for name, encoded in artifacts.items():
            if not isinstance(encoded, str) or not encoded:
                reasons.append(f"empty_artifact:{name}")
                continue
            try:
                raw = base64.b64decode(encoded, validate=True)
                with Image.open(io.BytesIO(raw)) as img:
                    img.load()
                    expected_mode = "RGBA" if name == "cutout.png" else "RGB" if name == "overlay.png" else "L"
                    if img.format != "PNG" or list(img.size) != size or img.mode != expected_mode:
                        reasons.append(f"invalid_png:{name}")
                        continue
                    arr = np.asarray(img)
            except Exception:
                reasons.append(f"corrupt_png:{name}")
                continue

            if name.startswith("masks/mask_"):
                cov = float(np.mean(arr >= 128))
                mask_covs.append(cov)
                mask_arrays.append(arr >= 128)
                if cov < 0.0005:
                    reasons.append("empty_mask")
                elif cov > 0.995:
                    reasons.append("full_mask_collapse")
            elif name == "alpha.png":
                alpha_cov = float(np.mean(arr > 10))
                metrics["alpha_cov"] = alpha_cov
                if alpha_cov < 0.0005:
                    reasons.append("empty_alpha")
            elif name == "cutout.png":
                cutout_alpha = float(np.mean(arr[:, :, 3] > 10))
                if cutout_alpha < 0.0005:
                    reasons.append("empty_cutout_alpha")

        if mask_covs:
            metrics["min_mask_cov"] = min(mask_covs)
            metrics["max_mask_cov"] = max(mask_covs)
        if len(mask_arrays) >= 2:
            # Flag collapsed identical masks when multiple objects were predicted.
            for i in range(len(mask_arrays)):
                for j in range(i + 1, len(mask_arrays)):
                    union = float(np.sum(mask_arrays[i] | mask_arrays[j]))
                    if union > 0:
                        iou = float(np.sum(mask_arrays[i] & mask_arrays[j])) / union
                        if iou >= 0.995:
                            reasons.append("duplicate_mask_collapse")
                            break
                if "duplicate_mask_collapse" in reasons:
                    break

    dedup_reasons = tuple(dict.fromkeys(reasons))
    hard = {
        "missing_choices",
        "missing_message",
        "empty_content",
        "finish_length",
        "missing_pixel",
        "task_mismatch",
        "invalid_image_size",
        "invalid_objects_count",
        "predictions_count_mismatch",
        "artifacts_keys_mismatch",
        "empty_mask",
        "empty_alpha",
        "empty_cutout_alpha",
    }
    if any(r in hard or r.startswith(("corrupt_png:", "invalid_png:")) for r in dedup_reasons):
        score = 0.15
    else:
        score = max(0.25, 1.0 - 0.2 * len(dedup_reasons))
    return GateReport(passed=not dedup_reasons, score=score, reasons=dedup_reasons, metrics=metrics)
