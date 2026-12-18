# SPDX-License-Identifier: Apache-2.0
"""Transparent unbounded-length text synthesis for Higgs Audio v3 TTS.

Supports:
  1. Request-level sampling overrides via ``extra_params`` (``temperature``,
     ``top_p``, ``top_k``, ``repetition_penalty``) without changing defaults
     when omitted.
  2. Automatic natural paragraph/sentence chunking for long inputs (> 100 chars).
  3. Anchor + Rolling-Tail voice-cloning continuation: for voice-clone long text,
     each subsequent segment in the same paragraph conditions on
     ``[original clean anchor audio] + [previous segment audio]`` with exact
     concatenated transcript, locking speaker identity while carrying over
     prosody, pacing, and intonation across segment boundaries.
  4. Seamless acoustic stitching: conservative head/tail silence trimming,
     RMS loudness matching (+/-3 dB), 5ms raised-cosine edge fades, and
     low-level comfort noise pauses.

Short inputs (<= DEFAULT_MAX_CHARS) bypass chunking completely so existing
calibration and bit-exact tests remain unchanged.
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

logger = logging.getLogger(__name__)

DEFAULT_MAX_CHARS = 100
CLONE_MAX_CHARS = 85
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


def split_long_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[TextSegment]:
    """Split arbitrarily long text into natural segments, preferring sentence boundaries."""
    paragraphs = [p.strip() for p in re.split(r"\n+", text.strip()) if p.strip()]
    if not paragraphs:
        return []

    result: list[TextSegment] = []
    for p_idx, para in enumerate(paragraphs):
        para_chunks = _split_paragraph(para, max_chars=max_chars)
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


def _split_paragraph(para: str, max_chars: int) -> list[tuple[str, bool]]:
    if len(para) <= max_chars:
        return [(para, False)]

    sentences = [s for s in re.split(r"(?<=[。！？；.!?;])", para) if s.strip()]
    pieces: list[tuple[str, bool]] = []
    for sent in sentences:
        if len(sent) <= max_chars:
            pieces.append((sent, False))
            continue
        clauses = [c for c in re.split(r"(?<=[，、：,:])", sent) if c.strip()]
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
        if buf and len(buf) + len(piece) > max_chars:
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


def _wrap_float_as_wav(samples: np.ndarray, sr: int) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).round().astype(np.int16).tobytes()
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
    wav_bytes = _wrap_float_as_wav(combined, sr)
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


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
            gain = float(np.clip(ref_rms / cur_rms, 0.71, 1.41))
            trimmed = trimmed * gain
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
    if not _should_chunk(server, request):
        return await server._generate_audio_bytes(
            request,
            request_id=request_id,
            usage_out=usage_out,
            collect=collect,
            request_arrival_ts=request_arrival_ts,
        )

    target_fmt = (getattr(request, "response_format", None) or "wav").lower()
    has_ref = bool(getattr(request, "ref_audio", None))
    max_chars = CLONE_MAX_CHARS if has_ref else DEFAULT_MAX_CHARS
    segments = split_long_text(request.input, max_chars=max_chars)
    if len(segments) <= 1:
        return await server._generate_audio_bytes(
            request,
            request_id=request_id,
            usage_out=usage_out,
            collect=collect,
            request_arrival_ts=request_arrival_ts,
        )

    # Resolve original anchor reference audio once for Anchor + Rolling-Tail continuation
    anchor_samples: np.ndarray | None = None
    anchor_sr: int | None = None
    anchor_dur = 0.0
    anchor_text = (getattr(request, "ref_text", None) or "").strip()
    if has_ref and isinstance(request.ref_audio, str) and hasattr(server, "_resolve_ref_audio_array"):
        try:
            raw_anchor, raw_sr, _ = await server._resolve_ref_audio_array(request.ref_audio)
            anchor_samples = np.asarray(raw_anchor, dtype=np.float32).reshape(-1).copy()
            anchor_sr = int(raw_sr)
            anchor_dur = len(anchor_samples) / anchor_sr if anchor_sr > 0 else 0.0
        except Exception as exc:
            logger.warning("[HiggsLongText] anchor preload skipped (%s); falling back to static ref", exc)

    # Prepare default stable sampling overrides for voice-clone long text
    base_extra = dict(getattr(request, "extra_params", None) or {})
    if has_ref:
        base_extra.setdefault("temperature", DEFAULT_CLONE_TEMPERATURE)
        base_extra.setdefault("top_p", DEFAULT_CLONE_TOP_P)
    allow_continuation = bool(base_extra.get("continuation", True))

    logger.info(
        "[HiggsLongText] request_id=%s chars=%d segments=%d voice_clone=%s anchor_dur=%.2fs continuation=%s",
        request_id,
        len(request.input),
        len(segments),
        has_ref,
        anchor_dur,
        allow_continuation and anchor_samples is not None,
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

    for seg_idx, seg in enumerate(segments):
        seg_max_tokens = min(1792, max(384, int(len(seg.text) * 7.0) + 180))
        min_dur, max_dur = _duration_bounds(seg.text)

        # Reset rolling tail on new paragraph or streak limit
        if seg.starts_new_paragraph or continuation_streak >= MAX_CONTINUATION_STREAK:
            prev_clean_samples = None
            prev_clean_text = None
            continuation_streak = 0

        # Build Anchor + Rolling-Tail reference when eligible
        use_ref_audio = request.ref_audio
        use_ref_text = request.ref_text
        used_continuation = False
        if (
            allow_continuation
            and has_ref
            and anchor_samples is not None
            and anchor_sr is not None
            and prev_clean_samples is not None
            and prev_clean_text
            and sample_rate is not None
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
            # On retry after failure, fall back to pure original anchor for safety
            cur_ref_audio = use_ref_audio if attempt == 0 else request.ref_audio
            cur_ref_text = use_ref_text if attempt == 0 else request.ref_text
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

            chosen_samples = samples
            chosen_sr = params[2]
            chosen_usage = seg_usage_box[0] if seg_usage_box else None
            chosen_format = seg_collect.get("audio_format")

            if not truncated and not bad_dur:
                clean_pass = True
                break
            if attempt + 1 < MAX_SEG_ATTEMPTS:
                logger.warning(
                    "[HiggsLongText] %s seg %d/%d retry=%d dur=%.2fs (expect %.2f~%.2fs, truncated=%s)",
                    request_id,
                    seg_idx + 1,
                    len(segments),
                    attempt + 1,
                    dur,
                    min_dur,
                    max_dur,
                    truncated,
                )

        assert chosen_samples is not None and chosen_sr is not None
        if sample_rate is None:
            sample_rate = chosen_sr
        elif chosen_sr != sample_rate:
            raise RuntimeError(f"HiggsLongText sample rate mismatch: {chosen_sr} != {sample_rate}")

        seg_audios.append(chosen_samples)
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
    collect["audio_truncated"] = False
    if last_audio_format is not None:
        collect["audio_format"] = last_audio_format

    if target_fmt == "pcm":
        pcm16 = (np.clip(stitched, -1.0, 1.0) * 32767.0).round().astype(np.int16).tobytes()
        return pcm16, "audio/pcm"
    return _wrap_float_as_wav(stitched, sample_rate), last_media_type
