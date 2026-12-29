# SPDX-License-Identifier: Apache-2.0
"""Lyrics/style preprocessing and 48 kHz stereo music quality gate for YuE2-3B."""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
import re
import wave

import numpy as np

EXPECTED_SAMPLE_RATE = 48000
EXPECTED_CHANNELS = 2

_SECTION_TAG_RE = re.compile(r"^\s*\[([A-Za-z][A-Za-z0-9 _-]*)\]\s*$")
_CN_SECTION_MAP = {
    "前奏": "Intro",
    "引子": "Intro",
    "主歌": "Verse",
    "主歌1": "Verse",
    "主歌2": "Verse",
    "预副歌": "Pre-Chorus",
    "导歌": "Pre-Chorus",
    "副歌": "Chorus",
    "高潮": "Chorus",
    "桥段": "Bridge",
    "过渡": "Bridge",
    "间奏": "Inst",
    "器乐": "Inst",
    "尾奏": "Outro",
    "尾声": "Outro",
}
_CN_TAG_LINE_RE = re.compile(r"^\s*[\[【(（]\s*([^\]】)）]{1,16})\s*[\]】)）]\s*$")
_ZERO_WIDTH_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u2060]")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class PreprocessReport:
    lyrics: str
    instructions: str | None
    tags_normalized: int
    tag_prepended: bool

    def header_summary(self) -> str:
        return (
            f"ok;tags_norm={self.tags_normalized};"
            f"tag_prepended={int(self.tag_prepended)}"
        )


@dataclass(frozen=True)
class GateReport:
    passed: bool
    score: float
    reasons: tuple[str, ...]
    metrics: dict[str, float]
    asr: str = "off"

    def header_summary(self) -> str:
        parts = [f"score={self.score:.2f}", f"asr={self.asr}"]
        for key in (
            "duration_s",
            "sr",
            "channels",
            "lufs",
            "true_peak_dbtp",
            "rms_db",
            "stereo_corr",
            "active_ratio",
            "tail_silence_s",
            "clip_ratio",
            "lyric_cov",
        ):
            if key in self.metrics:
                val = self.metrics[key]
                if key in ("sr", "channels"):
                    parts.append(f"{key}={int(val)}")
                elif key == "clip_ratio":
                    parts.append(f"{key}={val:.4f}")
                else:
                    parts.append(f"{key}={val:.2f}")
        return ";".join(parts)


def preprocess_inputs(lyrics: str, instructions: str | None = None) -> PreprocessReport:
    """Normalize YuE2 lyrics section tags and strip invisible/control characters."""
    cleaned = _ZERO_WIDTH_RE.sub("", lyrics)
    cleaned = _CTRL_RE.sub("", cleaned).replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = [line.strip() for line in cleaned.split("\n")]

    out_lines: list[str] = []
    tags_normalized = 0
    has_section_tag = False
    blank_run = 0

    for line in raw_lines:
        if not line:
            blank_run += 1
            if blank_run <= 1 and out_lines:
                out_lines.append("")
            continue
        blank_run = 0
        if _SECTION_TAG_RE.match(line):
            has_section_tag = True
            out_lines.append(line)
            continue
        cn_match = _CN_TAG_LINE_RE.match(line)
        if cn_match:
            key = cn_match.group(1).strip()
            mapped = _CN_SECTION_MAP.get(key)
            if mapped is not None:
                tags_normalized += 1
                has_section_tag = True
                out_lines.append(f"[{mapped}]")
                continue
        out_lines.append(line)

    while out_lines and not out_lines[-1]:
        out_lines.pop()

    tag_prepended = False
    if out_lines and not has_section_tag:
        out_lines.insert(0, "[Verse]")
        tag_prepended = True

    norm_lyrics = "\n".join(out_lines)
    norm_inst: str | None = None
    if isinstance(instructions, str):
        norm_inst = re.sub(r"\s+", " ", _CTRL_RE.sub("", _ZERO_WIDTH_RE.sub("", instructions))).strip()

    return PreprocessReport(
        lyrics=norm_lyrics,
        instructions=norm_inst,
        tags_normalized=tags_normalized,
        tag_prepended=tag_prepended,
    )


def strip_section_tags(lyrics: str) -> str:
    lines = [ln.strip() for ln in lyrics.splitlines() if ln.strip() and not _SECTION_TAG_RE.match(ln)]
    return " ".join(lines)


def decode_wav_stereo(raw: bytes) -> tuple[np.ndarray, int, int, int]:
    """Decode WAV bytes to float32 array of shape (n_frames, n_channels) in [-1, 1]."""
    with wave.open(io.BytesIO(raw), "rb") as wav:
        sr = wav.getframerate()
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        n_frames = wav.getnframes()
        frames = wav.readframes(n_frames)
    if width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        raw_u8 = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float32) / 8388608.0
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported wav sample width: {width}")
    if channels <= 0 or data.size % channels != 0:
        raise ValueError("malformed wav channel layout")
    return data.reshape(-1, channels), sr, channels, width


def _biquad_filter(x: np.ndarray, b: tuple[float, float, float], a: tuple[float, float, float]) -> np.ndarray:
    b0, b1, b2 = b
    a0, a1, a2 = a
    b0, b1, b2 = b0 / a0, b1 / a0, b2 / a0
    a1, a2 = a1 / a0, a2 / a0
    try:
        from scipy.signal import lfilter

        return lfilter([b0, b1, b2], [1.0, a1, a2], x).astype(np.float32)
    except Exception:
        y = np.zeros_like(x, dtype=np.float64)
        z1 = 0.0
        z2 = 0.0
        for i, v in enumerate(x.astype(np.float64)):
            out = b0 * v + z1
            z1 = b1 * v - a1 * out + z2
            z2 = b2 * v - a2 * out
            y[i] = out
        return y.astype(np.float32)


def _k_weight(x: np.ndarray, sr: int) -> np.ndarray:
    # ITU-R BS.1770-4 standard coefficients for 48 kHz (and bilinear fallback for other rates).
    if sr == 48000:
        b1 = (1.53512485958697, -2.69169618940638, 1.19839281085285)
        a1 = (1.0, -1.69065929318241, 0.73248077421585)
        b2 = (1.0, -2.0, 1.0)
        a2 = (1.0, -1.99004745483398, 0.99007225036621)
    else:
        # Pre-filter high-shelf + RLB high-pass bilinear approximation.
        k = math.tan(math.pi * 1681.974450955533 / sr)
        vh = 10.0 ** (3.999843853973347 / 20.0)
        vb = vh ** 0.4996667741545416
        q = 0.7071752369554196
        a0 = 1.0 + k / q + k * k
        b1 = ((vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0)
        a1 = (1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0)
        k2 = math.tan(math.pi * 38.13547087602444 / sr)
        q2 = 0.5003270373238773
        a20 = 1.0 + k2 / q2 + k2 * k2
        b2 = (1.0 / a20, -2.0 / a20, 1.0 / a20)
        a2 = (1.0, 2.0 * (k2 * k2 - 1.0) / a20, (1.0 - k2 / q2 + k2 * k2) / a20)
    return _biquad_filter(_biquad_filter(x, b1, a1), b2, a2)


def integrated_lufs_stereo(pcm: np.ndarray, sr: int) -> float:
    """ITU-R BS.1770-4 gated integrated loudness for 1..N channels."""
    weighted = np.stack([_k_weight(pcm[:, ch], sr) for ch in range(pcm.shape[1])], axis=1)
    block = max(1, int(round(sr * 0.400)))
    hop = max(1, int(round(sr * 0.100)))
    if len(weighted) < block:
        energy = float(np.sum(np.mean(weighted.astype(np.float64) ** 2, axis=0)))
        return -0.691 + 10.0 * math.log10(energy + 1e-12)
    energies: list[float] = []
    for start in range(0, len(weighted) - block + 1, hop):
        seg = weighted[start : start + block].astype(np.float64)
        energies.append(float(np.sum(np.mean(seg * seg, axis=0))))
    arr = np.asarray(energies, dtype=np.float64)
    loudness = -0.691 + 10.0 * np.log10(arr + 1e-12)
    abs_mask = loudness > -70.0
    if not np.any(abs_mask):
        return -70.0
    gamma_a = -0.691 + 10.0 * math.log10(float(np.mean(arr[abs_mask])) + 1e-12)
    rel_mask = abs_mask & (loudness > (gamma_a - 10.0))
    final_energy = float(np.mean(arr[rel_mask])) if np.any(rel_mask) else float(np.mean(arr[abs_mask]))
    return -0.691 + 10.0 * math.log10(final_energy + 1e-12)


def true_peak_dbtp(pcm: np.ndarray, oversample: int = 4) -> float:
    """Windowed 4x FFT oversampled true peak across all channels."""
    peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
    win = 2048
    hop = 1024
    for ch in range(pcm.shape[1]):
        x = pcm[:, ch]
        if len(x) < win:
            spec = np.fft.rfft(x)
            up = np.fft.irfft(spec, n=len(x) * oversample) * oversample
            peak = max(peak, float(np.max(np.abs(up))))
            continue
        for start in range(0, len(x) - win + 1, hop):
            seg = x[start : start + win]
            if float(np.max(np.abs(seg))) < peak * 0.5:
                continue
            spec = np.fft.rfft(seg)
            up = np.fft.irfft(spec, n=win * oversample) * oversample
            peak = max(peak, float(np.max(np.abs(up))))
    return 20.0 * math.log10(peak + 1e-12)


def _detect_tail_loop(mono: np.ndarray, sr: int) -> bool:
    """Detect sustained stuck-loop repetition in the final 40% of tracks >= 12s."""
    dur = len(mono) / float(sr)
    if dur < 12.0:
        return False
    win = max(1, int(sr * 0.5))
    n_blocks = len(mono) // win
    if n_blocks < 24:
        return False
    tail_start = int(n_blocks * 0.6)
    feats = []
    n_fft = 1024
    window = np.hanning(n_fft).astype(np.float32)
    edges = np.geomspace(1, n_fft // 2, 17).astype(int)
    for idx in range(tail_start, n_blocks):
        seg = mono[idx * win : (idx + 1) * win]
        if float(np.sqrt(np.mean(seg * seg))) < 1e-3:
            feats.append(np.zeros(16, dtype=np.float32))
            continue
        spec = np.abs(np.fft.rfft(seg[:n_fft] * window)) ** 2
        bands = np.array([np.mean(spec[edges[i] : max(edges[i] + 1, edges[i + 1])]) for i in range(16)], dtype=np.float32)
        vec = np.log1p(bands * 1e4)
        norm = float(np.linalg.norm(vec))
        feats.append(vec / norm if norm > 1e-8 else vec)
    mat = np.stack(feats, axis=0)
    # Check lags of 1..4 seconds (2..8 blocks of 0.5s).
    for lag in range(2, min(9, len(mat) // 2)):
        sims = np.sum(mat[:-lag] * mat[lag:], axis=1)
        norms_ok = (np.linalg.norm(mat[:-lag], axis=1) > 0.5) & (np.linalg.norm(mat[lag:], axis=1) > 0.5)
        high = (sims > 0.995) & norms_ok
        run = 0
        for flag in high:
            run = run + 1 if flag else 0
            if run >= 8:  # >= 4.0 seconds of near-identical repeating loop
                return True
    return False


def compute_lyric_coverage(lyrics: str, asr_text: str) -> float:
    """Simple normalized character/word recall of lyrics in ASR output."""
    ref = re.sub(r"[^\w\u4e00-\u9fff]", "", strip_section_tags(lyrics).lower())
    hyp = re.sub(r"[^\w\u4e00-\u9fff]", "", asr_text.lower())
    if not ref:
        return 1.0
    if not hyp:
        return 0.0
    # Count bag-of-character overlap capped by reference multiplicity.
    ref_counts: dict[str, int] = {}
    for ch in ref:
        ref_counts[ch] = ref_counts.get(ch, 0) + 1
    matched = 0
    for ch in hyp:
        rem = ref_counts.get(ch, 0)
        if rem > 0:
            matched += 1
            ref_counts[ch] = rem - 1
    return matched / float(len(ref))


def evaluate_yue2_wav(
    raw: bytes,
    *,
    truncated: bool = False,
    check_truncated: bool = True,
    lyrics: str = "",
    asr_text: str | None = None,
    min_lyric_cov: float = 0.20,
) -> GateReport:
    reasons: list[str] = []
    metrics: dict[str, float] = {}
    try:
        pcm, sr, channels, _width = decode_wav_stereo(raw)
    except Exception:
        return GateReport(passed=False, score=0.0, reasons=("undecodable_wav",), metrics={})

    metrics["sr"] = float(sr)
    metrics["channels"] = float(channels)
    duration_s = len(pcm) / float(max(1, sr))
    metrics["duration_s"] = duration_s

    if sr != EXPECTED_SAMPLE_RATE:
        reasons.append("bad_sample_rate")
    if channels != EXPECTED_CHANNELS:
        reasons.append("bad_channels")
    if not np.all(np.isfinite(pcm)):
        reasons.append("non_finite")
        return GateReport(passed=False, score=0.0, reasons=tuple(reasons), metrics=metrics)
    if duration_s < 1.0:
        reasons.append("too_short")

    mono = np.mean(pcm, axis=1) if channels > 1 else pcm[:, 0]
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) if mono.size else 0.0
    rms_db = 20.0 * math.log10(rms + 1e-12)
    metrics["rms_db"] = rms_db
    if rms_db < -45.0:
        reasons.append("silent")

    hop = max(1, int(sr * 0.05))
    n_win = max(1, len(mono) // hop)
    frame_rms = np.array(
        [float(np.sqrt(np.mean(mono[i * hop : (i + 1) * hop] ** 2))) for i in range(n_win)],
        dtype=np.float64,
    )
    frame_db = 20.0 * np.log10(frame_rms + 1e-12)
    active_mask = frame_db > -45.0
    active_ratio = float(np.mean(active_mask)) if frame_db.size else 0.0
    metrics["active_ratio"] = active_ratio
    if active_ratio < 0.25 and "silent" not in reasons:
        reasons.append("mostly_silent")

    tail_silent_frames = 0
    for is_act in reversed(active_mask.tolist()):
        if is_act:
            break
        tail_silent_frames += 1
    tail_silence_s = tail_silent_frames * 0.05
    metrics["tail_silence_s"] = tail_silence_s
    if duration_s >= 10.0 and tail_silence_s > 6.0:
        reasons.append("excessive_tail_silence")

    clip_ratio = float(np.mean(np.abs(pcm) >= 0.999)) if pcm.size else 0.0
    metrics["clip_ratio"] = clip_ratio
    tp = true_peak_dbtp(pcm)
    metrics["true_peak_dbtp"] = tp
    if clip_ratio > 0.01 or tp > 0.5:
        reasons.append("severe_clipping")

    lufs = integrated_lufs_stereo(pcm, sr)
    metrics["lufs"] = lufs
    if lufs < -35.0 and "silent" not in reasons:
        reasons.append("too_quiet")
    elif lufs > -5.0:
        reasons.append("too_loud")

    if channels == 2:
        left = pcm[:, 0].astype(np.float64)
        right = pcm[:, 1].astype(np.float64)
        denom = float(np.linalg.norm(left) * np.linalg.norm(right))
        stereo_corr = float(np.dot(left, right) / denom) if denom > 1e-9 else 1.0
        metrics["stereo_corr"] = stereo_corr
        if stereo_corr < -0.5:
            reasons.append("phase_inverted")

    if _detect_tail_loop(mono, sr):
        reasons.append("tail_loop_collapse")

    if truncated and check_truncated:
        reasons.append("audio_truncated")

    asr_state = "off"
    if asr_text is not None:
        asr_state = "on"
        cov = compute_lyric_coverage(lyrics, asr_text)
        metrics["lyric_cov"] = cov
        if duration_s >= 8.0 and cov < min_lyric_cov:
            reasons.append("low_lyric_coverage")

    hard = {"undecodable_wav", "non_finite", "silent", "too_short", "bad_sample_rate", "bad_channels"}
    if any(r in hard for r in reasons):
        score = 0.05
    else:
        score = max(0.1, 1.0 - 0.18 * len(reasons))
    return GateReport(
        passed=not reasons,
        score=score,
        reasons=tuple(reasons),
        metrics=metrics,
        asr=asr_state,
    )
