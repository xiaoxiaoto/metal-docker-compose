# SPDX-License-Identifier: Apache-2.0
"""Transparent unbounded-length text synthesis for Higgs Audio v3 TTS.

Supports:
  1. Request-level sampling overrides via ``extra_params`` (``temperature``,
     ``top_p``, ``top_k``, ``repetition_penalty``) without changing defaults
     when omitted.
  2. Light deterministic frontend normalization for error-prone decimals,
     percentages, version numbers, and frequency units (preserving Higgs
     ``<|category:tag|>`` control tags verbatim).
  3. Quote- and decimal-safe natural paragraph/sentence chunking for long
     inputs (> 85 chars).
  4. Anchor + Rolling-Tail voice-cloning continuation for both user-supplied
     ``ref_audio`` and plain-text long inputs (self-bootstrapping a lossless
     in-process WAV speaker anchor from Segment 0).
  5. Seamless acoustic stitching: conservative head/tail silence trimming,
     RMS loudness matching (+/-6 dB with 0.96 peak guard), 5ms raised-cosine
     edge fades, and low-level comfort noise pauses.
  6. Signal-integrity gate on every non-streaming wav/pcm output (empty,
     non-finite, silent, flat-top clipping -> retryable TTSGenerationError),
     peak-safe scaling instead of hard clipping, and honest truncation flag.

Short inputs (<= DEFAULT_MAX_CHARS) bypass normalization and chunking
completely so existing calibration and bit-exact tests remain unchanged.
"""

from __future__ import annotations

import base64
import copy
import io
import logging
import re
import wave
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from vllm_omni.entrypoints.openai.tts_adapters.base import TTSGenerationError
except ImportError:  # pragma: no cover - only outside the Omni runtime

    class TTSGenerationError(RuntimeError):
        def __init__(self, message: str, *, retryable: bool = False) -> None:
            super().__init__(message)
            self.retryable = retryable


logger = logging.getLogger(__name__)

# Audio signal-integrity gate (applies to every non-streaming wav/pcm output)
QC_SILENT_PEAK = 1e-3
QC_CLIP_LEVEL = 0.999
QC_MAX_CLIP_RATIO = 1e-3
QC_MAX_CLIP_RUN = 8
OUTPUT_PEAK_CEILING = 0.944  # -0.5 dBFS headroom; scale down instead of hard clipping

DEFAULT_MAX_CHARS = 85
CLONE_MAX_CHARS = 85
SELF_ANCHOR_MIN_CHARS = 18
SELF_ANCHOR_MAX_CHARS = 48
MAX_SELF_ANCHOR_SEC = 7.5
COMMA_PAUSE_MS = 55
SENTENCE_PAUSE_MS = 140
PARAGRAPH_PAUSE_MS = 280
EDGE_FADE_MS = 5
CROSSFADE_MS = 15
MAX_SEG_ATTEMPTS = 3

# Anchor + rolling-tail continuation guardrails
MAX_COMBINED_REF_SEC = 22.0
MIN_TAIL_SEC = 1.2
MAX_CONTINUATION_STREAK = 4
DEFAULT_CLONE_TEMPERATURE = 0.75
DEFAULT_CLONE_TOP_P = 0.90

# Reference audio/text automatic alignment guardrails
REF_ALIGN_TARGET_SR = 24000
REF_ALIGN_MIN_SEC = 3.0
REF_ALIGN_IDEAL_MIN_SEC = 4.5
REF_ALIGN_IDEAL_MAX_SEC = 10.5
REF_ALIGN_HARD_MAX_SEC = 13.5
REF_MIN_SPEECH_RATE = 1.2
REF_MAX_SPEECH_RATE = 7.8
REF_MIN_PAUSE_SEC = 0.14

_CN_DIGITS = "零一二三四五六七八九"
_CONTROL_TAG_RE = re.compile(r"(<\|[^|]+\|>)")
_CLOSING_DELIMITERS = frozenset("\"'”’»)]}』」）】")
_FULLWIDTH_SENT_ENDS = frozenset("。！？；")
_ASCII_SENT_ENDS = frozenset(".!?;")
_CLAUSE_ENDS = frozenset("，、：,:")
_ABBREVIATIONS = frozenset(
    {
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "sr",
        "jr",
        "st",
        "mt",
        "fig",
        "no",
        "vs",
        "etc",
        "approx",
        "dept",
        "inc",
        "ltd",
        "co",
        "e.g",
        "i.e",
        "u.s",
        "u.k",
        "a.m",
        "p.m",
    }
)


def _digits_to_cn(digits: str) -> str:
    return "".join(_CN_DIGITS[int(ch)] if ch.isdigit() else ch for ch in digits)


def normalize_tts_text(text: str) -> str:
    """Lightly normalize error-prone numeric/unit patterns while preserving control tags."""
    parts = _CONTROL_TAG_RE.split(text)
    out: list[str] = []
    for part in parts:
        if not part or (part.startswith("<|") and part.endswith("|>")):
            out.append(part)
            continue
        s = part
        # Percentages: 8.5% -> 百分之8点五, 85% -> 百分之85
        s = re.sub(
            r"(?<!\d)(\d+)\.(\d+)%",
            lambda m: f"百分之{m.group(1)}点{_digits_to_cn(m.group(2))}",
            s,
        )
        s = re.sub(r"(?<!\d)(\d+)%", r"百分之\1", s)
        # Version numbers: v3.2 / 版本号v3.2 -> v3点二 (avoid multi-part 1.2.3)
        s = re.sub(
            r"(?<![A-Za-z0-9])([vV])(\d+)\.(\d+)(?!\.\d)(?![A-Za-z0-9])",
            lambda m: f"{m.group(1)}{m.group(2)}点{_digits_to_cn(m.group(3))}",
            s,
        )
        # Standalone decimals: 0.42 -> 0点四二, 11.6 -> 11点六 (skip IP-like a.b.c)
        s = re.sub(
            r"(?<![\d.])(\d+)\.(\d+)(?![\d.])",
            lambda m: f"{m.group(1)}点{_digits_to_cn(m.group(2))}",
            s,
        )
        # Frequency units prone to mispronunciation in mixed ZH/EN text
        s = re.sub(r"(?i)(\d+)\s*kHz(?![A-Za-z0-9])", r"\1千赫兹", s)
        s = re.sub(r"(?i)(\d+)\s*Hz(?![A-Za-z0-9])", r"\1赫兹", s)
        s = re.sub(r"[ \t]+", " ", s)
        out.append(s)
    return "".join(out)


@dataclass(frozen=True)
class TextSegment:
    text: str
    pause_after_ms: int
    is_mid_sentence: bool = False
    starts_new_paragraph: bool = False


def apply_higgs_sampling_overrides(sampling_params_list: list, request: Any) -> list:
    """Apply ``max_new_tokens`` and optional ``extra_params`` sampling overrides."""
    from vllm_omni.entrypoints.openai.tts_adapters.base import apply_max_new_tokens

    result = apply_max_new_tokens(sampling_params_list, request)
    extra = getattr(request, "extra_params", None)
    if not isinstance(extra, dict) or not extra or not result:
        return result

    overrides = {}
    for key, cast_fn in (
        ("temperature", float),
        ("top_p", float),
        ("top_k", int),
        ("repetition_penalty", float),
    ):
        if key in extra and extra[key] is not None:
            overrides[key] = cast_fn(extra[key])

    if not overrides:
        return result

    result = copy.deepcopy(result)
    for key, val in overrides.items():
        if hasattr(result[0], key):
            setattr(result[0], key, val)
    return result


def split_long_text(
    text: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    *,
    short_first_segment: bool = False,
) -> list[TextSegment]:
    """Split arbitrarily long text into natural segments, preferring sentence boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n+", text.strip()) if p.strip()]
    if not paragraphs:
        return []

    result: list[TextSegment] = []
    for p_idx, para in enumerate(paragraphs):
        para_chunks = _split_paragraph(
            para,
            max_chars=max_chars,
            short_first=(short_first_segment and p_idx == 0),
        )
        for c_idx, (chunk, mid_sent) in enumerate(para_chunks):
            is_last_in_para = c_idx + 1 == len(para_chunks)
            is_last_overall = p_idx + 1 == len(paragraphs) and is_last_in_para
            if is_last_overall:
                pause = 0
            elif is_last_in_para:
                pause = PARAGRAPH_PAUSE_MS
            elif mid_sent:
                pause = COMMA_PAUSE_MS
            else:
                pause = SENTENCE_PAUSE_MS
            result.append(
                TextSegment(
                    text=chunk,
                    pause_after_ms=pause,
                    is_mid_sentence=mid_sent,
                    starts_new_paragraph=(c_idx == 0),
                )
            )
    return result


def _is_numeric_sep(text: str, idx: int) -> bool:
    ch = text[idx]
    if ch not in ".,":
        return False
    return idx > 0 and idx + 1 < len(text) and text[idx - 1].isdigit() and text[idx + 1].isdigit()


def _is_abbreviation_dot(text: str, idx: int) -> bool:
    if text[idx] != ".":
        return False
    start = idx
    limit = max(0, idx - 8)
    while start > limit and (text[start - 1].isalnum() or text[start - 1] == "."):
        start -= 1
    token = text[start:idx]
    if not token:
        return False
    if len(token) == 1 and token.isalpha():
        return True
    return token.lower().strip(".") in _ABBREVIATIONS


def _split_by_delimiters(text: str, fullwidth: frozenset[str], ascii_set: frozenset[str]) -> list[str]:
    """Split text on sentence/clause boundaries without breaking decimals, abbreviations, or closing quotes."""
    units: list[str] = []
    n = len(text)
    last = 0
    i = 0
    while i < n:
        ch = text[i]
        is_fw = ch in fullwidth
        is_asc = ch in ascii_set
        if not (is_fw or is_asc):
            i += 1
            continue
        if is_asc and (_is_numeric_sep(text, i) or _is_abbreviation_dot(text, i)):
            i += 1
            continue
        run_end = i + 1
        while run_end < n and (text[run_end] in fullwidth or text[run_end] in ascii_set or text[run_end] in _CLOSING_DELIMITERS):
            run_end += 1
        if is_asc and run_end < n and not text[run_end].isspace() and text[run_end] not in fullwidth:
            i = run_end
            continue
        piece = text[last:run_end].strip()
        if piece:
            units.append(piece)
        i = run_end
        while i < n and text[i].isspace():
            i += 1
        last = i
    tail = text[last:].strip()
    if tail:
        units.append(tail)
    return units


def _split_paragraph(
    para: str,
    max_chars: int,
    *,
    short_first: bool = False,
) -> list[tuple[str, bool]]:
    if len(para) <= max_chars:
        return [(para, False)]

    sentences = _split_by_delimiters(para, _FULLWIDTH_SENT_ENDS, _ASCII_SENT_ENDS)
    pieces: list[tuple[str, bool]] = []
    for sent in sentences:
        if len(sent) <= max_chars:
            pieces.append((sent, False))
            continue
        clauses = _split_by_delimiters(sent, frozenset("，、："), frozenset(",:"))
        for c_idx, clause in enumerate(clauses):
            is_last_clause = c_idx + 1 == len(clauses)
            if len(clause) <= max_chars:
                pieces.append((clause, not is_last_clause))
            else:
                for i in range(0, len(clause), max_chars):
                    sub = clause[i : i + max_chars]
                    is_last_sub = is_last_clause and (i + max_chars >= len(clause))
                    pieces.append((sub, not is_last_sub))

    merged: list[tuple[str, bool]] = []
    buf = ""
    buf_mid = False
    for piece, mid in pieces:
        if (
            short_first
            and not merged
            and buf
            and len(buf) >= SELF_ANCHOR_MIN_CHARS
            and len(buf) + len(piece) > SELF_ANCHOR_MAX_CHARS
        ):
            merged.append((buf.strip(), buf_mid))
            buf = piece
            buf_mid = mid
        elif buf and len(buf) + len(piece) > max_chars:
            merged.append((buf.strip(), buf_mid))
            buf = piece
            buf_mid = mid
        else:
            buf += piece
            buf_mid = mid
    if buf.strip():
        merged.append((buf.strip(), buf_mid))
    return merged


def _extract_float_from_wav(wav_bytes: bytes) -> tuple[np.ndarray, tuple[int, int, int], float]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as w:
        params = (w.getnchannels(), w.getsampwidth(), w.getframerate())
        nframes = w.getnframes()
        raw = w.readframes(nframes)
    if params[1] != 2:
        raise RuntimeError(f"Expected PCM16 WAV (sampwidth=2), got {params[1]}")
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if params[0] > 1:
        samples = samples.reshape(-1, params[0]).mean(axis=1)
        params = (1, 2, params[2])
    duration = len(samples) / params[2] if params[2] > 0 else 0.0
    return samples, params, duration


def _max_run(mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    padded = np.concatenate(([0], mask.astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(padded))
    return int((edges[1::2] - edges[::2]).max())


def assess_signal(samples: np.ndarray) -> list[str]:
    """Return fatal signal-integrity defects of a mono float waveform (empty list = pass)."""
    if samples.size == 0:
        return ["empty"]
    if not np.isfinite(samples).all():
        return ["non_finite"]
    mag = np.abs(samples)
    if float(mag.max()) < QC_SILENT_PEAK:
        return ["silent"]
    # Digital clipping is a flat top: consecutive identical samples at full scale.
    # A smooth crest that merely touches full scale is not clipping.
    flat = np.concatenate(([False], samples[1:] == samples[:-1]))
    at_ceiling = (mag >= QC_CLIP_LEVEL) & flat
    ratio = float(at_ceiling.mean())
    run = _max_run(at_ceiling)
    if ratio > QC_MAX_CLIP_RATIO or run >= QC_MAX_CLIP_RUN:
        return [f"clipped(ratio={ratio:.4f},run={run})"]
    return []


def _to_pcm16(samples: np.ndarray, ceiling: float = 1.0) -> bytes:
    """Encode float audio as PCM16, scaling down over-range peaks instead of hard clipping."""
    if not np.isfinite(samples).all():
        raise TTSGenerationError("HiggsLongText audio contains non-finite samples", retryable=True)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > ceiling:
        samples = samples * (ceiling / peak)
    return (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype(np.int16).tobytes()


def _wrap_float_as_wav(samples: np.ndarray, sr: int, ceiling: float = 1.0) -> bytes:
    pcm16 = _to_pcm16(samples, ceiling)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm16)
    return buf.getvalue()


def _resample_linear(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(samples) == 0:
        return samples.astype(np.float32, copy=False)
    dst_len = max(1, int(round(len(samples) * dst_sr / src_sr)))
    x_old = np.linspace(0.0, 1.0, len(samples), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, dst_len, dtype=np.float64)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def _trim_silence(
    samples: np.ndarray,
    sr: int,
    *,
    trim_head: bool,
    trim_tail: bool,
    keep_head_ms: int = 80,
    keep_tail_ms: int = 120,
) -> tuple[np.ndarray, float]:
    """Conservatively trim only excess leading/trailing silence without clipping soft consonants or tails."""
    if len(samples) < sr // 10:
        return samples, 1e-4

    win = max(1, int(sr * 0.01))
    n_win = len(samples) // win
    if n_win < 4:
        return samples, 1e-4

    frames = samples[: n_win * win].reshape(n_win, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_rms = float(np.percentile(rms, 95))
    noise_floor = float(np.percentile(rms, 10))
    thresh = max(peak_rms * 0.012, noise_floor * 1.8, 0.0012)

    active = np.flatnonzero(rms > thresh)
    if len(active) == 0:
        return samples, min(noise_floor, 0.001)

    start = 0
    end = len(samples)
    if trim_head:
        start = max(0, int(active[0] * win) - int(sr * keep_head_ms / 1000.0))
    if trim_tail:
        end = min(len(samples), int((active[-1] + 1) * win) + int(sr * keep_tail_ms / 1000.0))
    if end <= start:
        return samples, min(noise_floor, 0.001)
    return samples[start:end], min(max(noise_floor, 2e-4), 0.0012)


def _active_rms(samples: np.ndarray, sr: int) -> float:
    win = max(1, int(sr * 0.02))
    n_win = len(samples) // win
    if n_win < 2:
        return float(np.sqrt(np.mean(samples * samples) + 1e-12))
    frames = samples[: n_win * win].reshape(n_win, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    top = rms[rms >= np.percentile(rms, 50)]
    return float(np.median(top)) if len(top) else float(np.median(rms))


def _apply_edge_fades(samples: np.ndarray, sr: int, fade_ms: int = EDGE_FADE_MS) -> np.ndarray:
    fade_len = min(int(sr * fade_ms / 1000.0), len(samples) // 4)
    if fade_len <= 1:
        return samples
    out = samples.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_len, dtype=np.float32)))
    out[:fade_len] *= ramp
    out[-fade_len:] *= ramp[::-1]
    return out


def _build_wav_data_url(samples: np.ndarray, sr: int) -> str:
    wav_bytes = _wrap_float_as_wav(samples, sr)
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def _build_anchor_tail_data_url(
    anchor_samples: np.ndarray,
    tail_samples: np.ndarray,
    sr: int,
) -> str:
    """Concatenate fixed original anchor + 150ms clean silence + previous tail as a data URL."""
    clean_tail, _ = _trim_silence(
        tail_samples,
        sr,
        trim_head=True,
        trim_tail=True,
        keep_head_ms=60,
        keep_tail_ms=140,
    )
    clean_tail = _apply_edge_fades(clean_tail, sr, fade_ms=8)
    gap = np.zeros(int(sr * 0.15), dtype=np.float32)
    end_pad = np.zeros(int(sr * 0.16), dtype=np.float32)
    combined = np.concatenate([anchor_samples, gap, clean_tail, end_pad])
    return _build_wav_data_url(combined, sr)


def _stitch_segments(
    seg_audios: list[np.ndarray],
    segments: list[TextSegment],
    sr: int,
    seed: int,
) -> np.ndarray:
    """Seamlessly stitch segments with silence trim, RMS matching, fades, and comfort noise."""
    rng = np.random.default_rng(seed & 0xFFFFFFFF)
    ref_rms: float | None = None
    noise_levels: list[float] = []
    processed: list[np.ndarray] = []

    for i, raw in enumerate(seg_audios):
        trimmed, nf = _trim_silence(
            raw,
            sr,
            trim_head=(i > 0),
            trim_tail=(i + 1 < len(seg_audios)),
        )
        noise_levels.append(nf)
        cur_rms = _active_rms(trimmed, sr)
        if ref_rms is None:
            ref_rms = cur_rms
        elif cur_rms > 1e-4:
            gain = float(np.clip(ref_rms / cur_rms, 0.50, 2.00))
            trimmed = trimmed * gain
            peak = float(np.max(np.abs(trimmed)) + 1e-12)
            if peak > 0.96:
                trimmed = trimmed * (0.96 / peak)
        processed.append(_apply_edge_fades(trimmed, sr, fade_ms=EDGE_FADE_MS))

    comfort_rms = float(np.median(noise_levels)) * 0.5 if noise_levels else 3e-4
    comfort_rms = min(max(comfort_rms, 1.5e-4), 6e-4)

    result = processed[0]
    for i in range(len(processed) - 1):
        nxt = processed[i + 1]
        seg_meta = segments[i]
        pause_ms = seg_meta.pause_after_ms
        if seg_meta.is_mid_sentence and pause_ms <= COMMA_PAUSE_MS:
            xfade = min(int(sr * CROSSFADE_MS / 1000.0), len(result) // 4, len(nxt) // 4)
            if xfade > 1:
                t = np.linspace(0.0, np.pi / 2.0, xfade, dtype=np.float32)
                fade_out = np.cos(t)
                fade_in = np.sin(t)
                blended = result[-xfade:] * fade_out + nxt[:xfade] * fade_in
                result = np.concatenate([result[:-xfade], blended, nxt[xfade:]])
                continue
        pause_samples = int(sr * pause_ms / 1000.0)
        if pause_samples > 0:
            noise = rng.normal(0.0, comfort_rms, size=pause_samples).astype(np.float32)
            if pause_samples >= 4:
                noise = np.convolve(noise, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
            result = np.concatenate([result, noise, nxt])
        else:
            result = np.concatenate([result, nxt])
    return result


def _duration_bounds(text: str) -> tuple[float, float]:
    spoken = len(re.sub(r"[\s，。！？；：、,.!?;:\"'（）()\[\]【】—\-]", "", text))
    effective = max(1, spoken)
    min_dur = max(0.6, effective * 0.12)
    max_dur = effective * 0.48 + 7.5
    return min_dur, max_dur


def _estimate_spoken_units(text: str) -> float:
    """Estimate relative spoken syllable/character units for mixed ZH/EN text."""
    cleaned = _CONTROL_TAG_RE.sub("", text)
    units = 0.0
    i = 0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
            units += 1.0
            i += 1
        elif ch.isascii() and ch.isalpha():
            j = i
            while j < n and cleaned[j].isascii() and (cleaned[j].isalpha() or cleaned[j] == "'"):
                j += 1
            word = cleaned[i:j].replace("'", "")
            if word.isupper() and len(word) <= 4:
                units += float(len(word))
            else:
                vowels = re.findall(r"[aeiouy]+", word.lower())
                syllables = len(vowels)
                if word.lower().endswith("e") and syllables > 1 and not word.lower().endswith(("le", "ee")):
                    syllables -= 1
                units += max(1.0, float(syllables)) * 0.95
            i = j
        elif ch.isdigit():
            j = i
            while j < n and (cleaned[j].isdigit() or cleaned[j] == "."):
                j += 1
            digits = cleaned[i:j].replace(".", "")
            units += min(max(1.0, float(len(digits))), 6.0)
            i = j
        elif ch in _FULLWIDTH_SENT_ENDS or ch in _ASCII_SENT_ENDS:
            units += 1.8
            i += 1
        elif ch in _CLAUSE_ENDS:
            units += 0.8
            i += 1
        else:
            i += 1
    return units


def _detect_speech_bounds_and_pauses(
    samples: np.ndarray,
    sr: int,
    *,
    min_pause_sec: float = REF_MIN_PAUSE_SEC,
) -> tuple[float, float, list[tuple[float, float, float]]]:
    """Return (speech_start_s, speech_end_s, [(pause_start_s, pause_end_s, pause_dur_s), ...])."""
    total_dur = len(samples) / float(sr) if sr > 0 else 0.0
    if sr <= 0 or len(samples) < sr // 5:
        return 0.0, total_dur, []

    win = max(1, int(sr * 0.01))
    n_win = len(samples) // win
    if n_win < 10:
        return 0.0, total_dur, []

    frames = samples[: n_win * win].reshape(n_win, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p95 = float(np.percentile(rms, 95))
    noise_floor = float(np.percentile(rms, 5))
    if noise_floor >= p95 * 0.15:
        thresh = max(p95 * 0.05, 0.0025)
    else:
        thresh = min(p95 * 0.20, max(p95 * 0.03, noise_floor * 2.0, 0.0025))

    active = np.flatnonzero(rms >= thresh)
    if len(active) == 0:
        return 0.0, total_dur, []

    start_idx = int(active[0])
    end_idx = int(active[-1]) + 1
    speech_start_s = start_idx * 0.01
    speech_end_s = min(total_dur, end_idx * 0.01)

    pauses: list[tuple[float, float, float]] = []
    in_sil = False
    sil_start = start_idx
    for idx in range(start_idx, end_idx):
        if rms[idx] < thresh:
            if not in_sil:
                in_sil = True
                sil_start = idx
        else:
            if in_sil:
                dur = (idx - sil_start) * 0.01
                if dur >= min_pause_sec:
                    pauses.append((sil_start * 0.01, idx * 0.01, dur))
                in_sil = False
    return speech_start_s, speech_end_s, pauses


def _split_ref_text_units(ref_text: str) -> list[str]:
    """Split ref_text into sentence units; fall back to clause units if single long sentence."""
    sents = _split_by_delimiters(ref_text.strip(), _FULLWIDTH_SENT_ENDS, _ASCII_SENT_ENDS)
    if len(sents) >= 2:
        return sents
    clauses = _split_by_delimiters(ref_text.strip(), frozenset("，、："), frozenset(",:"))
    return clauses if len(clauses) >= 2 else sents


def _match_boundaries_to_pauses(
    expected_times: list[float],
    pauses: list[tuple[float, float, float]],
    active_span_s: float,
) -> list[tuple[float, float] | None]:
    """Monotonically match expected text boundary times to detected silence pauses via DP."""
    k = len(expected_times)
    m = len(pauses)
    if k == 0 or m == 0:
        return [None] * k

    max_dev = max(2.2, min(4.5, active_span_s * 0.18))
    # Pause mids and durations
    mids = [(s + e) * 0.5 for s, e, _ in pauses]
    durs = [d for _, _, d in pauses]
    skip_cost = max_dev * 1.35

    # dp[i][j] = min cost to match first i expected boundaries using pauses[:j]
    inf = 1e18
    dp = [[inf] * (m + 1) for _ in range(k + 1)]
    parent: list[list[tuple[int, int, bool] | None]] = [[None] * (m + 1) for _ in range(k + 1)]
    for j in range(m + 1):
        dp[0][j] = 0.0

    for i in range(1, k + 1):
        # Skip boundary i-1 with no pauses consumed
        dp[i][0] = dp[i - 1][0] + skip_cost
        parent[i][0] = (i - 1, 0, False)
        for j in range(1, m + 1):
            # Option 1: ignore pause j-1
            best_cost = dp[i][j - 1]
            best_prev: tuple[int, int, bool] = (i, j - 1, False)
            # Option 2: skip boundary i-1
            cand_skip = dp[i - 1][j] + skip_cost
            if cand_skip < best_cost:
                best_cost = cand_skip
                best_prev = (i - 1, j, False)
            # Option 3: match boundary i-1 to pause j-1
            dev = abs(mids[j - 1] - expected_times[i - 1])
            if dev <= max_dev:
                # Longer pauses are strongly preferred as sentence boundaries
                pause_bonus = min(durs[j - 1], 0.8) * 1.4
                cand_match = dp[i - 1][j - 1] + dev - pause_bonus
                if cand_match < best_cost:
                    best_cost = cand_match
                    best_prev = (i - 1, j - 1, True)
            dp[i][j] = best_cost
            parent[i][j] = best_prev

    result: list[tuple[float, float] | None] = [None] * k
    i, j = k, m
    while i > 0:
        prev = parent[i][j]
        if prev is None:
            break
        pi, pj, matched = prev
        if matched:
            result[pi] = (mids[pj], durs[pj])
        i, j = pi, pj
    return result


def align_ref_audio_and_text(
    samples: np.ndarray,
    sr: int,
    ref_text: str | None,
) -> tuple[np.ndarray, int, str | None, bool, str]:
    """Automatically align reference audio and ref_text for stable voice cloning.

    - When ref_text and ref_audio durations are severely mismatched (e.g. a
      truncated clip paired with a full transcript), drops the mismatched
      ref_text to prevent the model from reading the trailing ref_text instead
      of the target input.
    - When ref_audio is long (> REF_ALIGN_IDEAL_MAX_SEC) and matches ref_text,
      aligns sentence boundaries to silence pauses and crops both audio and
      ref_text at the best sentence pause within the ideal anchor window.
    - When ref_audio is short (<= REF_ALIGN_IDEAL_MAX_SEC) and matches ref_text,
      keeps both unchanged.
    """
    wav = np.asarray(samples, dtype=np.float32).reshape(-1)
    total_dur = len(wav) / float(sr) if sr > 0 else 0.0
    clean_text = (ref_text or "").strip() or None
    if sr <= 0 or len(wav) == 0:
        return wav, sr, clean_text, False, "empty"

    speech_start_s, speech_end_s, pauses = _detect_speech_bounds_and_pauses(wav, sr)
    active_span_s = max(0.2, speech_end_s - speech_start_s)

    def _crop_audio(start_s: float, end_s: float) -> tuple[np.ndarray, int]:
        s_idx = max(0, int(round(start_s * sr)))
        e_idx = min(len(wav), int(round(end_s * sr)))
        clip = wav[s_idx:e_idx]
        if sr != REF_ALIGN_TARGET_SR:
            clip = _resample_linear(clip, sr, REF_ALIGN_TARGET_SR)
            out_sr = REF_ALIGN_TARGET_SR
        else:
            out_sr = sr
        clip = _apply_edge_fades(clip, out_sr, fade_ms=8)
        return clip, out_sr

    def _crop_audio_only(reason_prefix: str) -> tuple[np.ndarray, int, str | None, bool, str]:
        if total_dur <= REF_ALIGN_IDEAL_MAX_SEC:
            return wav, sr, None, (clean_text is not None), reason_prefix
        # Prefer a pause within [REF_ALIGN_IDEAL_MIN_SEC, REF_ALIGN_IDEAL_MAX_SEC]
        start_s = max(0.0, speech_start_s - 0.08)
        target_end = start_s + 8.5
        best_end: float | None = None
        best_score = -1e9
        for ps, pe, pd in pauses:
            mid = (ps + pe) * 0.5
            clip_dur = mid - start_s
            if REF_ALIGN_MIN_SEC <= clip_dur <= REF_ALIGN_IDEAL_MAX_SEC:
                score = pd * 2.0 - abs(mid - target_end) * 0.25
                if score > best_score:
                    best_score = score
                    best_end = mid
        if best_end is None:
            best_end = min(total_dur, start_s + 9.5)
        clip, out_sr = _crop_audio(start_s, best_end)
        return clip, out_sr, None, True, f"{reason_prefix}_cropped_{len(clip)/out_sr:.2f}s"

    # Case 1: No ref_text provided
    if clean_text is None:
        if total_dur <= REF_ALIGN_IDEAL_MAX_SEC:
            return wav, sr, None, False, "no_ref_text_ok"
        return _crop_audio_only("no_ref_text_long")

    # Case 2: Check speech-rate consistency between ref_audio and ref_text
    total_units = _estimate_spoken_units(clean_text)
    speech_rate = total_units / active_span_s
    if speech_rate > REF_MAX_SPEECH_RATE or speech_rate < REF_MIN_SPEECH_RATE:
        return _crop_audio_only(
            f"rate_mismatch(dur={total_dur:.2f}s,units={total_units:.1f},rate={speech_rate:.2f})"
        )

    # Case 3: Duration already within ideal anchor window and rate matches -> keep verbatim
    if total_dur <= REF_ALIGN_IDEAL_MAX_SEC:
        return wav, sr, clean_text, False, f"matched_ok(rate={speech_rate:.2f})"

    # Case 4: Long ref_audio with consistent ref_text -> align sentence boundaries to pauses
    units_list = _split_ref_text_units(clean_text)
    if len(units_list) >= 2 and pauses:
        weights = [max(0.5, _estimate_spoken_units(u)) for u in units_list]
        sum_w = sum(weights)
        cum_w = 0.0
        expected_times: list[float] = []
        for w in weights[:-1]:
            cum_w += w
            expected_times.append(speech_start_s + (cum_w / sum_w) * active_span_s)

        matched = _match_boundaries_to_pauses(expected_times, pauses, active_span_s)
        start_s = max(0.0, speech_start_s - 0.08)

        # Pick best aligned prefix whose cropped duration fits the ideal window
        best_choice: tuple[int, float, float] | None = None  # (prefix_count, cut_s, score)
        for idx, match in enumerate(matched):
            if match is None:
                continue
            cut_s, pause_dur = match
            clip_dur = cut_s - start_s
            if REF_ALIGN_IDEAL_MIN_SEC <= clip_dur <= REF_ALIGN_IDEAL_MAX_SEC:
                # Prefer longer pauses and durations near 8.0s
                score = pause_dur * 2.5 - abs(clip_dur - 8.0) * 0.2
                if best_choice is None or score > best_choice[2]:
                    best_choice = (idx + 1, cut_s, score)

        # Relax window slightly if nothing landed in ideal window
        if best_choice is None:
            for idx, match in enumerate(matched):
                if match is None:
                    continue
                cut_s, pause_dur = match
                clip_dur = cut_s - start_s
                if REF_ALIGN_MIN_SEC <= clip_dur <= REF_ALIGN_HARD_MAX_SEC:
                    score = pause_dur * 2.5 - abs(clip_dur - 8.0) * 0.25
                    if best_choice is None or score > best_choice[2]:
                        best_choice = (idx + 1, cut_s, score)

        if best_choice is not None:
            prefix_count, cut_s, _ = best_choice
            parts = units_list[:prefix_count]
            aligned_text = parts[0]
            for nxt in parts[1:]:
                if aligned_text and nxt and aligned_text[-1].isascii() and nxt[0].isascii():
                    aligned_text = f"{aligned_text} {nxt}"
                else:
                    aligned_text = f"{aligned_text}{nxt}"
            aligned_text = aligned_text.strip()
            # Re-verify cropped speech rate for safety
            cropped_units = _estimate_spoken_units(aligned_text)
            cropped_active = max(0.2, cut_s - speech_start_s)
            cropped_rate = cropped_units / cropped_active
            if REF_MIN_SPEECH_RATE <= cropped_rate <= REF_MAX_SPEECH_RATE:
                clip, out_sr = _crop_audio(start_s, cut_s)
                return (
                    clip,
                    out_sr,
                    aligned_text,
                    True,
                    f"aligned_prefix({prefix_count}/{len(units_list)},dur={len(clip)/out_sr:.2f}s,rate={cropped_rate:.2f})",
                )

    # If original audio is moderately short (<= HARD_MAX_SEC), keep it intact rather than dropping ref_text
    if total_dur <= REF_ALIGN_HARD_MAX_SEC:
        return wav, sr, clean_text, False, f"kept_moderate(dur={total_dur:.2f}s)"

    # Fallback for very long audio without safe sentence alignment: crop audio and drop ref_text
    return _crop_audio_only(f"no_safe_boundary(dur={total_dur:.2f}s)")


async def _load_raw_ref_audio(server: Any, ref_audio_str: str) -> tuple[np.ndarray, int]:
    """Decode ref_audio without enforcing the 30s upstream cap for inline data URLs."""
    if ref_audio_str.startswith("data:") and "," in ref_audio_str:
        _, b64_part = ref_audio_str.split(",", 1)
        raw_bytes = base64.b64decode(b64_part)
        try:
            import soundfile as sf

            wav_np, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            wav_np = np.asarray(wav_np, dtype=np.float32)
            if wav_np.ndim > 1:
                wav_np = np.mean(wav_np, axis=-1)
            return wav_np.reshape(-1), int(sr)
        except Exception:
            samples, params, _ = _extract_float_from_wav(raw_bytes)
            return samples, params[2]
    if hasattr(server, "_resolve_ref_audio_array"):
        raw_wav, raw_sr, _ = await server._resolve_ref_audio_array(ref_audio_str)
        return np.asarray(raw_wav, dtype=np.float32).reshape(-1).copy(), int(raw_sr)
    raise RuntimeError("No ref_audio loader available")


async def _prepare_aligned_ref(
    server: Any,
    request: Any,
    *,
    request_id: str,
) -> tuple[Any, np.ndarray | None, int | None, float]:
    """Align request.ref_audio and request.ref_text when voice cloning is requested.

    Returns (updated_request, anchor_samples, anchor_sr, anchor_dur).
    """
    ref_audio = getattr(request, "ref_audio", None)
    if not ref_audio or not isinstance(ref_audio, str):
        return request, None, None, 0.0

    extra = getattr(request, "extra_params", None) or {}
    allow_align = bool(extra.get("align_ref", True)) if isinstance(extra, dict) else True

    try:
        raw_samples, raw_sr = await _load_raw_ref_audio(server, ref_audio)
    except Exception as exc:
        logger.warning("[HiggsRefAlign] %s preload skipped (%s); keeping original ref", request_id, exc)
        return request, None, None, 0.0

    if not allow_align:
        dur = len(raw_samples) / float(raw_sr) if raw_sr > 0 else 0.0
        return request, raw_samples, raw_sr, dur

    aligned_samples, aligned_sr, aligned_text, changed, reason = align_ref_audio_and_text(
        raw_samples,
        raw_sr,
        getattr(request, "ref_text", None),
    )
    aligned_dur = len(aligned_samples) / float(aligned_sr) if aligned_sr > 0 else 0.0
    if changed:
        aligned_url = _build_wav_data_url(aligned_samples, aligned_sr)
        updated_req = request.model_copy(
            update={
                "ref_audio": aligned_url,
                "ref_text": aligned_text,
            }
        )
        logger.info(
            "[HiggsRefAlign] %s aligned ref_audio/ref_text: reason=%s orig_dur=%.2fs -> aligned_dur=%.2fs ref_text_kept=%s",
            request_id,
            reason,
            len(raw_samples) / float(raw_sr) if raw_sr > 0 else 0.0,
            aligned_dur,
            bool(aligned_text),
        )
        return updated_req, aligned_samples, aligned_sr, aligned_dur

    return request, aligned_samples, aligned_sr, aligned_dur


def _gate_passthrough(audio: Any, request: Any, request_id: str) -> None:
    """Read-only signal gate for unchunked wav/pcm output; never modifies the bytes."""
    fmt = (getattr(request, "response_format", None) or "wav").lower()
    if not isinstance(audio, (bytes, bytearray)):
        return
    if fmt == "wav":
        try:
            samples, _, _ = _extract_float_from_wav(bytes(audio))
        except (wave.Error, EOFError, RuntimeError) as error:
            raise TTSGenerationError(f"Higgs output is not decodable PCM16 WAV: {error}") from error
    elif fmt == "pcm":
        samples = np.frombuffer(bytes(audio)[: len(audio) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
    else:
        return
    defects = assess_signal(samples)
    if defects:
        logger.error("[HiggsAudioGate] request_id=%s rejected: %s", request_id, defects)
        raise TTSGenerationError(f"Higgs audio failed signal gate: {defects}", retryable=True)


def _should_chunk(server: Any, request: Any) -> bool:
    adapter = server._get_tts_adapter() if hasattr(server, "_get_tts_adapter") else None
    if adapter is None or getattr(adapter, "name", None) != "higgs_audio_v3":
        return False
    fmt = (getattr(request, "response_format", None) or "wav").lower()
    if fmt not in ("wav", "pcm"):
        return False
    text = (getattr(request, "input", None) or "").strip()
    has_ref = bool(getattr(request, "ref_audio", None))
    threshold = CLONE_MAX_CHARS if has_ref else DEFAULT_MAX_CHARS
    return len(text) > threshold


async def generate_audio_bytes(
    server: Any,
    request: Any,
    *,
    request_id: str,
    usage_out: list[Any],
    collect: dict[str, Any],
    request_arrival_ts: float,
) -> tuple[bytes, str]:
    """Drop-in wrapper around OpenAIServingSpeech._generate_audio_bytes."""
    adapter = server._get_tts_adapter() if hasattr(server, "_get_tts_adapter") else None
    is_higgs = adapter is not None and getattr(adapter, "name", None) == "higgs_audio_v3"

    anchor_samples: np.ndarray | None = None
    anchor_sr: int | None = None
    anchor_dur = 0.0
    if is_higgs and getattr(request, "ref_audio", None):
        request, anchor_samples, anchor_sr, anchor_dur = await _prepare_aligned_ref(
            server,
            request,
            request_id=request_id,
        )

    if not _should_chunk(server, request):
        audio, media = await server._generate_audio_bytes(
            request,
            request_id=request_id,
            usage_out=usage_out,
            collect=collect,
            request_arrival_ts=request_arrival_ts,
        )
        if is_higgs:
            _gate_passthrough(audio, request, request_id)
        return audio, media

    target_fmt = (getattr(request, "response_format", None) or "wav").lower()
    has_ref = bool(getattr(request, "ref_audio", None))
    base_extra = dict(getattr(request, "extra_params", None) or {})
    allow_normalize = bool(base_extra.get("normalize_text", True))
    allow_auto_anchor = bool(base_extra.get("auto_anchor", True))
    allow_continuation = bool(base_extra.get("continuation", True))

    input_text = normalize_tts_text(request.input) if allow_normalize else request.input
    max_chars = CLONE_MAX_CHARS if has_ref else DEFAULT_MAX_CHARS
    segments = split_long_text(
        input_text,
        max_chars=max_chars,
        short_first_segment=(not has_ref and allow_auto_anchor),
    )
    if len(segments) <= 1:
        audio, media = await server._generate_audio_bytes(
            request,
            request_id=request_id,
            usage_out=usage_out,
            collect=collect,
            request_arrival_ts=request_arrival_ts,
        )
        _gate_passthrough(audio, request, request_id)
        return audio, media

    anchor_text = (getattr(request, "ref_text", None) or "").strip()
    static_ref_audio: Any = request.ref_audio
    static_ref_text: str | None = request.ref_text

    # Apply stable long-text sampling defaults for both voice-clone and plain-text long inputs
    base_extra.setdefault("temperature", DEFAULT_CLONE_TEMPERATURE)
    base_extra.setdefault("top_p", DEFAULT_CLONE_TOP_P)

    logger.info(
        "[HiggsLongText] request_id=%s chars=%d segments=%d voice_clone=%s auto_anchor=%s anchor_dur=%.2fs continuation=%s",
        request_id,
        len(input_text),
        len(segments),
        has_ref,
        (not has_ref and allow_auto_anchor),
        anchor_dur,
        allow_continuation,
    )

    base_seed = request.seed if request.seed is not None else 42
    seg_audios: list[np.ndarray] = []
    sample_rate: int | None = None
    last_media_type = "audio/wav" if target_fmt == "wav" else "audio/pcm"
    total_input_tokens = 0
    total_output_tokens = 0
    usage_cls = None
    last_audio_format: dict[str, Any] | None = None

    prev_clean_samples: np.ndarray | None = None
    prev_clean_text: str | None = None
    continuation_streak = 0
    any_truncated = False

    for seg_idx, seg in enumerate(segments):
        seg_max_tokens = min(1792, max(384, int(len(seg.text) * 7.0) + 180))
        min_dur, max_dur = _duration_bounds(seg.text)

        # Reset rolling tail on new paragraph or streak limit
        if seg.starts_new_paragraph or continuation_streak >= MAX_CONTINUATION_STREAK:
            prev_clean_samples = None
            prev_clean_text = None
            continuation_streak = 0

        # Build Anchor + Rolling-Tail reference when eligible (works for both user ref and self-bootstrapped anchor)
        use_ref_audio = static_ref_audio
        use_ref_text = static_ref_text
        used_continuation = False
        if (
            allow_continuation
            and anchor_samples is not None
            and anchor_sr is not None
            and prev_clean_samples is not None
            and prev_clean_text
            and sample_rate is not None
            and (has_ref or seg_idx >= 2)
        ):
            prev_dur = len(prev_clean_samples) / sample_rate
            if prev_dur >= MIN_TAIL_SEC and (anchor_dur + prev_dur) <= MAX_COMBINED_REF_SEC:
                anchor_at_sr = _resample_linear(anchor_samples, anchor_sr, sample_rate)
                use_ref_audio = _build_anchor_tail_data_url(anchor_at_sr, prev_clean_samples, sample_rate)
                use_ref_text = f"{anchor_text}{prev_clean_text}" if anchor_text else prev_clean_text
                used_continuation = True

        chosen_samples: np.ndarray | None = None
        chosen_sr: int | None = None
        chosen_usage: Any = None
        chosen_format: dict[str, Any] | None = None
        clean_pass = False

        for attempt in range(MAX_SEG_ATTEMPTS):
            seg_seed = base_seed if attempt == 0 else base_seed + seg_idx * 17 + attempt * 997
            # On retry after failure, fall back to pure static anchor for safety
            cur_ref_audio = use_ref_audio if attempt == 0 else static_ref_audio
            cur_ref_text = use_ref_text if attempt == 0 else static_ref_text
            seg_req = request.model_copy(
                update={
                    "input": seg.text,
                    "response_format": "wav",
                    "max_new_tokens": seg_max_tokens,
                    "seed": seg_seed,
                    "ref_audio": cur_ref_audio,
                    "ref_text": cur_ref_text,
                    "extra_params": base_extra or None,
                }
            )
            seg_usage_box: list[Any] = []
            seg_collect: dict[str, Any] = {}
            seg_req_id = f"{request_id}-seg{seg_idx:03d}-a{attempt}"
            seg_wav, _ = await server._generate_audio_bytes(
                seg_req,
                request_id=seg_req_id,
                usage_out=seg_usage_box,
                collect=seg_collect,
                request_arrival_ts=request_arrival_ts,
            )
            samples, params, dur = _extract_float_from_wav(seg_wav)
            truncated = bool(seg_collect.get("audio_truncated"))
            bad_dur = dur < min_dur or dur > max_dur
            signal_defects = assess_signal(samples)

            chosen_samples = samples
            chosen_sr = params[2]
            chosen_usage = seg_usage_box[0] if seg_usage_box else None
            chosen_format = seg_collect.get("audio_format")
            chosen_truncated = truncated
            chosen_defects = signal_defects

            if not truncated and not bad_dur and not signal_defects:
                clean_pass = True
                break
            if attempt + 1 < MAX_SEG_ATTEMPTS:
                logger.warning(
                    "[HiggsLongText] %s seg %d/%d retry=%d dur=%.2fs (expect %.2f~%.2fs, truncated=%s, signal=%s)",
                    request_id,
                    seg_idx + 1,
                    len(segments),
                    attempt + 1,
                    dur,
                    min_dur,
                    max_dur,
                    truncated,
                    signal_defects or "ok",
                )

        assert chosen_samples is not None and chosen_sr is not None
        if chosen_defects:
            raise TTSGenerationError(
                f"HiggsLongText seg {seg_idx + 1}/{len(segments)} failed audio gate after "
                f"{MAX_SEG_ATTEMPTS} attempts: {chosen_defects}",
                retryable=True,
            )
        any_truncated = any_truncated or chosen_truncated
        if sample_rate is None:
            sample_rate = chosen_sr
        elif chosen_sr != sample_rate:
            raise RuntimeError(f"HiggsLongText sample rate mismatch: {chosen_sr} != {sample_rate}")

        seg_audios.append(chosen_samples)
        # Self-bootstrap speaker anchor from Segment 0 for plain-text long TTS
        if not has_ref and allow_auto_anchor and anchor_samples is None and seg_idx == 0 and clean_pass:
            trimmed_anchor, _ = _trim_silence(
                chosen_samples,
                chosen_sr,
                trim_head=True,
                trim_tail=True,
                keep_head_ms=60,
                keep_tail_ms=100,
            )
            trimmed_anchor = _apply_edge_fades(trimmed_anchor, chosen_sr, fade_ms=8)
            max_anchor_samples = int(MAX_SELF_ANCHOR_SEC * chosen_sr)
            if len(trimmed_anchor) <= max_anchor_samples:
                anchor_samples = trimmed_anchor
                anchor_text = seg.text
            else:
                anchor_samples = trimmed_anchor[:max_anchor_samples]
                anchor_text = ""
            anchor_sr = chosen_sr
            anchor_dur = len(anchor_samples) / float(chosen_sr)
            static_ref_audio = _build_wav_data_url(anchor_samples, chosen_sr)
            static_ref_text = anchor_text or None
            logger.info(
                "[HiggsLongText] %s self-bootstrapped speaker anchor from seg 0 (dur=%.2fs, paired_text=%s)",
                request_id,
                anchor_dur,
                bool(static_ref_text),
            )
        if clean_pass:
            prev_clean_samples = chosen_samples
            prev_clean_text = seg.text
            continuation_streak = continuation_streak + 1 if used_continuation else 1
        else:
            prev_clean_samples = None
            prev_clean_text = None
            continuation_streak = 0

        if chosen_usage is not None:
            usage_cls = type(chosen_usage)
            total_input_tokens += int(getattr(chosen_usage, "input_tokens", 0) or 0)
            total_output_tokens += int(getattr(chosen_usage, "output_tokens", 0) or 0)
        if chosen_format is not None:
            last_audio_format = chosen_format

    assert sample_rate is not None
    stitched = _stitch_segments(seg_audios, segments, sample_rate, seed=base_seed)
    peak = float(np.max(np.abs(stitched))) if stitched.size else 0.0
    if np.isfinite(peak) and peak > OUTPUT_PEAK_CEILING:
        stitched = stitched * (OUTPUT_PEAK_CEILING / peak)
    final_defects = assess_signal(stitched)
    if final_defects:
        raise TTSGenerationError(f"HiggsLongText stitched audio failed gate: {final_defects}", retryable=True)

    if usage_cls is not None:
        try:
            usage_out.append(
                usage_cls(
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    total_tokens=total_input_tokens + total_output_tokens,
                )
            )
        except Exception:
            pass
    collect["audio_truncated"] = any_truncated
    if last_audio_format is not None:
        collect["audio_format"] = last_audio_format

    if target_fmt == "pcm":
        return _to_pcm16(stitched), "audio/pcm"
    return _wrap_float_as_wav(stitched, sample_rate), last_media_type
