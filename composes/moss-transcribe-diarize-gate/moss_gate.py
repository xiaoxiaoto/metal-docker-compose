# SPDX-License-Identifier: Apache-2.0
"""Audio standardization, silence-valley chunking, and transcription/diarization quality gate for MOSS."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import io
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any
import wave

import numpy as np

TARGET_SR = 16000
TARGET_CHANNELS = 1
_NON_WORD_RE = re.compile(r"[\s\W_]+", re.UNICODE)


@dataclass(frozen=True)
class AudioChunk:
    offset_s: float
    duration_s: float
    wav_bytes: bytes


@dataclass(frozen=True)
class PreparedAudio:
    wav_bytes: bytes
    duration_s: float
    active_ratio: float
    transcoded: bool


@dataclass(frozen=True)
class GateReport:
    passed: bool
    score: float
    reasons: tuple[str, ...]
    metrics: dict[str, float]

    def header_summary(self) -> str:
        parts = [f"score={self.score:.2f}"]
        for key in ("dur", "chars", "cps", "rep_ratio", "segments", "oob_segs", "non_mono"):
            if key in self.metrics:
                val = self.metrics[key]
                if key in ("chars", "segments", "oob_segs", "non_mono"):
                    parts.append(f"{key}={int(val)}")
                else:
                    parts.append(f"{key}={val:.2f}")
        return ";".join(parts)


def _decode_pcm16_wav(raw: bytes) -> tuple[np.ndarray, int, int] | None:
    try:
        with wave.open(io.BytesIO(raw), "rb") as w:
            ch = w.getnchannels()
            sw = w.getsampwidth()
            sr = w.getframerate()
            n = w.getnframes()
            frames = w.readframes(n)
    except Exception:
        return None
    if sw != 2 or sr <= 0 or ch <= 0:
        return None
    pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm[: len(pcm) - len(pcm) % ch].reshape(-1, ch).mean(axis=1)
    return pcm, sr, ch


def _encode_pcm16_wav(pcm: np.ndarray, sr: int = TARGET_SR) -> bytes:
    clipped = np.clip(pcm, -1.0, 1.0)
    i16 = (clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(i16.tobytes())
    return buf.getvalue()


def _active_speech_ratio(pcm: np.ndarray, sr: int) -> float:
    if len(pcm) == 0 or sr <= 0:
        return 0.0
    hop = max(1, int(sr * 0.02))
    n = len(pcm) // hop
    if n == 0:
        return 1.0 if float(np.sqrt(np.mean(pcm * pcm))) >= 0.01 else 0.0
    frames = pcm[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    return float(np.mean(rms >= 0.01))


def standardize_audio(raw: bytes, filename: str = "audio.wav") -> PreparedAudio:
    """Convert any audio payload into 16 kHz mono PCM16 WAV; keep already-compliant WAV untouched."""
    decoded = _decode_pcm16_wav(raw)
    if decoded is not None:
        pcm, sr, ch = decoded
        if sr == TARGET_SR and ch == TARGET_CHANNELS:
            dur = len(pcm) / float(sr)
            return PreparedAudio(
                wav_bytes=raw,
                duration_s=dur,
                active_ratio=_active_speech_ratio(pcm, sr),
                transcoded=False,
            )

    suffix = Path(filename).suffix or ".bin"
    with tempfile.TemporaryDirectory(prefix="moss-gate-std-") as tmp:
        src = Path(tmp) / f"in{suffix}"
        dst = Path(tmp) / "out.wav"
        src.write_bytes(raw)
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-ac",
            str(TARGET_CHANNELS),
            "-ar",
            str(TARGET_SR),
            "-c:a",
            "pcm_s16le",
            str(dst),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, check=False)
        if proc.returncode != 0 or not dst.is_file():
            raise ValueError(f"无法将音频规整为 16 kHz 单声道 WAV: {proc.stderr.decode('utf-8', 'replace')[:200]}")
        out_bytes = dst.read_bytes()
    dec2 = _decode_pcm16_wav(out_bytes)
    if dec2 is None:
        raise ValueError("规整后的 WAV 无法解码")
    pcm2, sr2, _ = dec2
    return PreparedAudio(
        wav_bytes=out_bytes,
        duration_s=len(pcm2) / float(sr2),
        active_ratio=_active_speech_ratio(pcm2, sr2),
        transcoded=True,
    )


def split_audio_at_valleys(
    wav_bytes: bytes,
    *,
    target_chunk_s: float = 60.0,
    max_chunk_s: float = 90.0,
    min_chunk_s: float = 15.0,
) -> list[AudioChunk]:
    """Split a 16 kHz mono WAV into bounded chunks at lowest-energy silence valleys."""
    decoded = _decode_pcm16_wav(wav_bytes)
    if decoded is None:
        return [AudioChunk(offset_s=0.0, duration_s=0.0, wav_bytes=wav_bytes)]
    pcm, sr, _ = decoded
    total_s = len(pcm) / float(sr)
    if total_s <= max_chunk_s:
        return [AudioChunk(offset_s=0.0, duration_s=total_s, wav_bytes=wav_bytes)]

    hop = max(1, int(sr * 0.05))  # 50 ms frame energy
    n_frames = max(1, len(pcm) // hop)
    frames = pcm[: n_frames * hop].reshape(n_frames, hop)
    energy = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)

    chunks: list[AudioChunk] = []
    start_sample = 0
    total_samples = len(pcm)
    while start_sample < total_samples:
        rem_s = (total_samples - start_sample) / float(sr)
        if rem_s <= max_chunk_s:
            seg = pcm[start_sample:]
            chunks.append(
                AudioChunk(
                    offset_s=start_sample / float(sr),
                    duration_s=len(seg) / float(sr),
                    wav_bytes=_encode_pcm16_wav(seg, sr),
                )
            )
            break
        lo_s = start_sample / float(sr) + max(min_chunk_s, target_chunk_s * 0.65)
        hi_s = min(total_s - 2.0, start_sample / float(sr) + max_chunk_s)
        lo_f = min(n_frames - 1, max(0, int(lo_s / 0.05)))
        hi_f = min(n_frames, max(lo_f + 1, int(hi_s / 0.05)))
        valley_f = lo_f + int(np.argmin(energy[lo_f:hi_f]))
        end_sample = min(total_samples, max(start_sample + int(min_chunk_s * sr), valley_f * hop))
        seg = pcm[start_sample:end_sample]
        chunks.append(
            AudioChunk(
                offset_s=start_sample / float(sr),
                duration_s=len(seg) / float(sr),
                wav_bytes=_encode_pcm16_wav(seg, sr),
            )
        )
        start_sample = end_sample
    return chunks


def repetition_loop_ratio(text: str) -> float:
    """Detect severe Whisper-style n-gram repetition loops in transcription text."""
    compact = _NON_WORD_RE.sub("", text.lower())
    if len(compact) < 24:
        return 0.0
    worst = 0.0
    for n in (4, 6, 8):
        if len(compact) < n * 3:
            continue
        grams = [compact[i : i + n] for i in range(0, len(compact) - n + 1)]
        counts = Counter(grams)
        top_cnt = counts.most_common(1)[0][1]
        if top_cnt >= 4:
            worst = max(worst, (top_cnt * n) / float(len(compact)))
    return min(1.0, worst)


def evaluate_transcription(
    payload: dict[str, Any],
    *,
    duration_s: float,
    active_ratio: float,
    expect_diarized: bool,
) -> GateReport:
    """Evaluate MOSS transcription / diarization JSON for hallucination loops and timestamp sanity."""
    reasons: list[str] = []
    metrics: dict[str, float] = {"dur": duration_s}

    text = payload.get("text")
    if not isinstance(text, str):
        return GateReport(passed=False, score=0.0, reasons=("missing_text",), metrics=metrics)

    stripped = text.strip()
    n_chars = len(_NON_WORD_RE.sub("", stripped))
    metrics["chars"] = float(n_chars)
    cps = n_chars / max(duration_s, 0.5)
    metrics["cps"] = cps

    if n_chars == 0 and duration_s >= 1.5 and active_ratio >= 0.25:
        reasons.append("empty_speech")
    if duration_s >= 2.0 and cps > 22.0 and n_chars >= 40:
        reasons.append("hallucination_rate")

    rep = repetition_loop_ratio(stripped)
    metrics["rep_ratio"] = rep
    if rep >= 0.45:
        reasons.append("repetition_loop")

    raw_segs = payload.get("segments")
    if expect_diarized:
        if not isinstance(raw_segs, list):
            reasons.append("missing_segments")
        else:
            metrics["segments"] = float(len(raw_segs))
            oob = 0
            non_mono = 0
            prev_start = -1.0
            for seg in raw_segs:
                if not isinstance(seg, dict):
                    oob += 1
                    continue
                st = seg.get("start")
                ed = seg.get("end")
                if not isinstance(st, (int, float)) or not isinstance(ed, (int, float)):
                    oob += 1
                    continue
                if st < -0.5 or ed < st - 0.1 or ed > duration_s + 2.5:
                    oob += 1
                if st < prev_start - 0.5:
                    non_mono += 1
                prev_start = max(prev_start, float(st))
            metrics["oob_segs"] = float(oob)
            metrics["non_mono"] = float(non_mono)
            if oob > 0:
                reasons.append("timestamp_oob")
            if non_mono > 0:
                reasons.append("non_monotonic_segments")

    hard = {"missing_text", "repetition_loop", "hallucination_rate", "empty_speech"}
    if any(r in hard for r in reasons):
        score = 0.15
    else:
        score = max(0.2, 1.0 - 0.2 * len(reasons))
    return GateReport(passed=not reasons, score=score, reasons=tuple(reasons), metrics=metrics)


def merge_chunk_responses(
    chunk_results: list[tuple[AudioChunk, dict[str, Any]]],
    *,
    total_duration_s: float,
) -> dict[str, Any]:
    """Merge per-chunk MOSS responses into a single response with shifted timestamps."""
    texts: list[str] = []
    merged_segments: list[dict[str, Any]] = []
    has_segments = False
    for chunk, data in chunk_results:
        t = str(data.get("text") or "").strip()
        if t:
            texts.append(t)
        segs = data.get("segments")
        if isinstance(segs, list):
            has_segments = True
            for seg in segs:
                if not isinstance(seg, dict):
                    continue
                item = dict(seg)
                if isinstance(item.get("start"), (int, float)):
                    item["start"] = round(float(item["start"]) + chunk.offset_s, 3)
                if isinstance(item.get("end"), (int, float)):
                    item["end"] = round(min(total_duration_s, float(item["end"]) + chunk.offset_s), 3)
                merged_segments.append(item)
    base = dict(chunk_results[0][1]) if chunk_results else {}
    base["text"] = " ".join(texts)
    if "duration" in base or has_segments:
        base["duration"] = round(total_duration_s, 3)
    if has_segments:
        base["segments"] = merged_segments
    return base
