# SPDX-License-Identifier: Apache-2.0
"""Internalized Higgs TTS output gate (signal + optional ASR content checks).

Signal checks port the podcast-tts-production hard gates that need no neural models:
format/decodability, non-silence, clipping, stalled start, internal dead air, high-band
buzz and syllable-rate sanity (skipping / babbling). Content checks reuse the skill's
TN/ITN-normalized phonetic CER, deletion rate and max consecutive deletion against the
readable (pre-glossary) text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import gc
import io
import os
from pathlib import Path
import re
import threading
import wave

import numpy as np

try:
    import onnxruntime as ort

    HAS_ORT = True
except ImportError:  # pragma: no cover
    HAS_ORT = False

try:
    from pypinyin import Style, lazy_pinyin, pinyin as all_pinyin

    HAS_PYPINYIN = True
except ImportError:  # pragma: no cover - container always installs pypinyin
    HAS_PYPINYIN = False

try:
    import jieba

    jieba.setLogLevel(20)
    HAS_JIEBA = True
except ImportError:  # pragma: no cover - container always installs jieba
    HAS_JIEBA = False

GATES = {
    "sample_rate": 24000,
    "channels": 1,
    "min_duration_s": 0.3,
    "min_rms_dbfs": -45.0,
    "min_lufs": -40.0,
    "max_lufs": -8.0,
    "max_true_peak_dbtp": 1.0,
    "max_clip_pct": 0.05,
    "max_click_step": 0.55,
    "min_rolloff95_hz": 2400.0,
    "max_lead_sil_s": 0.65,
    "max_sil_plain_s": 1.15,
    "max_sil_pause_s": 1.35,
    "max_sil_long_pause_s": 1.85,
    "max_dead_air_pct": 25.0,
    "max_dc_offset": 0.02,
    "max_sub75_pct": 25.0,
    "max_local_buzz_pct": 25.0,
    "max_sustained_hf_ms": 500.0,
    "max_head_rms_jump_db": 5.5,
    "min_intra_timbre_sim": 0.86,
    "max_intra_f0_drift_st": 6.5,
    "min_ref_spk_sim": 0.96,
    "min_wavlm_sim_o": 0.91,
    "min_utmos": float(os.environ.get("HIGGS_PODCAST_MIN_UTMOS", "2.8") or "2.8"),
    "max_ref_f0_shift_st": 6.0,
    "min_syl_per_s": 1.6,
    "max_syl_per_s": 9.0,
    "rate_min_syllables": 8,
    "max_cer": 0.12,
    "max_del_rate": 0.14,
    "max_ins_rate": 0.18,
    "max_consec_del": 4,
    "max_word_split_breaks": 0,
    "max_mis_phrasing": 1,
}

_REV_DIGIT = dict(zip("0123456789", "零一二三四五六七八九"))


@dataclass
class GateReport:
    passed: bool
    score: float
    reasons: tuple[str, ...]
    metrics: dict[str, float] = field(default_factory=dict)
    asr: str = "off"

    def header_summary(self) -> str:
        keys = (
            "dur", "rms_db", "lufs", "tp_db", "clip_pct", "click", "rolloff_hz",
            "lead_sil", "max_sil", "dead_air_pct", "buzz_pct",
            "head_jump", "timbre_sim", "sim_o", "spk_sim", "utmos", "f0_st",
            "syl_rate", "cer", "del_rate", "ins_rate", "asr_rep", "word_splits", "mis_phrasing",
        )
        parts = [f"score={self.score:.3f}", f"asr={self.asr}"]
        parts += [f"{k}={self.metrics[k]:.3g}" for k in keys if k in self.metrics]
        return ";".join(parts)


def count_syllables(text: str) -> int:
    zh = len(re.findall(r"[\u4e00-\u9fff]", text))
    en = 0
    for token in re.findall(r"[A-Za-z]+|\d+", text):
        if token.isdigit():
            en += len(token)
        elif token.isupper() and len(token) <= 5:
            en += len(token)
        else:
            en += max(1, min(len(re.findall(r"[aeiouyAEIOUY]+", token)), 4))
    return zh + en


def decode_wav(raw: bytes) -> tuple[np.ndarray, int, int, int]:
    with wave.open(io.BytesIO(raw), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if width != 2:
        raise ValueError(f"sample_width={width}")
    pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm[: len(pcm) - len(pcm) % channels].reshape(-1, channels).mean(axis=1)
    return pcm, rate, channels, width


def _frame_db(x: np.ndarray, sr: int, frame_ms: float = 20.0) -> np.ndarray:
    hop = max(1, int(sr * frame_ms / 1000))
    n = len(x) // hop
    if n == 0:
        return np.full(1, -120.0)
    frames = x[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    return 20.0 * np.log10(rms + 1e-12)


def _k_weight_biquads(sr: float) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Compute ITU-R BS.1770-4 Stage 1 (high-shelf) and Stage 2 (RLB high-pass) biquads for ``sr``."""
    # Stage 1: pre-filter high-shelf
    db_gain = 3.999843853973347
    f0 = 1681.974450955533
    q = 0.7071752369554196
    k = np.tan(np.pi * f0 / sr)
    vh = 10.0 ** (db_gain / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    b1 = np.array([(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0])
    a1 = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0])

    # Stage 2: RLB high-pass
    f0_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k_hp = np.tan(np.pi * f0_hp / sr)
    a0_hp = 1.0 + k_hp / q_hp + k_hp * k_hp
    b2 = np.array([1.0, -2.0, 1.0]) / a0_hp
    a2 = np.array([1.0, 2.0 * (k_hp * k_hp - 1.0) / a0_hp, (1.0 - k_hp / q_hp + k_hp * k_hp) / a0_hp])
    return (b1, a1), (b2, a2)


def integrated_lufs(x: np.ndarray, sr: int) -> float:
    """Compute ITU-R BS.1770-4 K-weighted gated integrated loudness (LUFS) in pure numpy."""
    if len(x) == 0 or sr <= 0:
        return -70.0
    (b1, a1), (b2, a2) = _k_weight_biquads(float(sr))
    pad = min(4096, max(512, int(sr * 0.15)))
    n_fft = 1 << int(np.ceil(np.log2(len(x) + pad)))
    w = 2.0 * np.pi * np.fft.rfftfreq(n_fft, d=1.0)
    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    h1 = (b1[0] + b1[1] * z1 + b1[2] * z2) / (a1[0] + a1[1] * z1 + a1[2] * z2)
    h2 = (b2[0] + b2[1] * z1 + b2[2] * z2) / (a2[0] + a2[1] * z1 + a2[2] * z2)
    y = np.fft.irfft(np.fft.rfft(x.astype(np.float64), n=n_fft) * h1 * h2, n=n_fft)[: len(x)]

    block = int(round(0.4 * sr))
    step = max(1, int(round(0.1 * sr)))
    if len(y) < block:
        mean_sq = float(np.mean(y * y))
        return -0.691 + 10.0 * float(np.log10(mean_sq + 1e-12))

    starts = range(0, len(y) - block + 1, step)
    energies = np.array([float(np.mean(y[s:s + block] ** 2)) for s in starts], dtype=np.float64)
    block_lufs = -0.691 + 10.0 * np.log10(energies + 1e-12)
    abs_mask = block_lufs > -70.0
    if not np.any(abs_mask):
        return -70.0
    rel_thresh = -0.691 + 10.0 * float(np.log10(float(np.mean(energies[abs_mask])) + 1e-12)) - 10.0
    rel_mask = abs_mask & (block_lufs > rel_thresh)
    final_energy = float(np.mean(energies[rel_mask])) if np.any(rel_mask) else float(np.mean(energies[abs_mask]))
    return -0.691 + 10.0 * float(np.log10(final_energy + 1e-12))


def true_peak_dbtp(x: np.ndarray, oversample: int = 4) -> float:
    """Estimate inter-sample true peak (dBTP) via windowed 4x FFT oversampling."""
    if len(x) == 0:
        return -120.0
    peak = float(np.max(np.abs(x)))
    if len(x) < 16:
        return 20.0 * float(np.log10(peak + 1e-12))
    block = 4096
    hop = 3584
    margin = (block - hop) // 2
    n = len(x)
    pos = 0
    while pos < n:
        seg = x[pos:pos + block].astype(np.float64)
        m = len(seg)
        if m < 16:
            peak = max(peak, float(np.max(np.abs(seg))))
            break
        up = np.fft.irfft(np.fft.rfft(seg), n=m * oversample) * oversample
        lo = 0 if pos == 0 else margin * oversample
        hi = len(up) if pos + m >= n else len(up) - margin * oversample
        if hi > lo:
            peak = max(peak, float(np.max(np.abs(up[lo:hi]))))
        if pos + block >= n:
            break
        pos += hop
    return 20.0 * float(np.log10(peak + 1e-12))


def detect_click_discontinuity(x: np.ndarray, sr: int) -> float:
    """Return the largest isolated sample-to-sample discontinuity step (click/pop artifact)."""
    if len(x) < max(64, int(sr * 0.04)):
        return 0.0
    diff = np.abs(np.diff(x.astype(np.float64)))
    idx = int(np.argmax(diff))
    max_step = float(diff[idx])
    if max_step <= 0.25:
        return max_step
    half = int(sr * 0.01)
    lo, hi = max(0, idx - half), min(len(diff), idx + half)
    local_med = float(np.median(diff[lo:hi])) if hi > lo else 0.0
    # Only flag isolated discontinuities (huge jump over a quiet/smooth local neighborhood).
    return max_step if (local_med < 0.05 and max_step > local_med * 10.0) else 0.0


def spectral_rolloff_hz(x: np.ndarray, sr: int, pct: float = 0.95) -> float | None:
    """90th-percentile 95%-energy spectral rolloff over active frames (captures true speech bandwidth)."""
    win = int(sr * 0.032)
    hop = int(sr * 0.016)
    if len(x) < win * 4 or sr <= 8000:
        return None
    window = np.hanning(win).astype(np.float64)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    rolloffs: list[float] = []
    for start in range(0, len(x) - win + 1, hop):
        seg = x[start:start + win].astype(np.float64)
        if float(np.sqrt(np.mean(seg * seg))) < 0.015:
            continue
        power = np.abs(np.fft.rfft(seg * window)) ** 2
        total = float(power.sum())
        if total <= 1e-12:
            continue
        cdf = np.cumsum(power) / total
        k = int(np.searchsorted(cdf, pct))
        rolloffs.append(float(freqs[min(k, len(freqs) - 1)]))
    return float(np.percentile(rolloffs, 90)) if len(rolloffs) >= 4 else None


def highpass_filter(x: np.ndarray, sr: int, cutoff_hz: float = 75.0) -> np.ndarray:
    """Apply a 2nd-order Butterworth high-pass filter (default 75 Hz) in pure numpy to remove rumble/DC."""
    if len(x) < 16 or sr <= 0 or cutoff_hz <= 0.0 or cutoff_hz >= sr * 0.45:
        return x.astype(np.float32, copy=True)
    k = np.tan(np.pi * cutoff_hz / float(sr))
    q = np.sqrt(0.5)  # 2nd-order Butterworth
    a0 = 1.0 + k / q + k * k
    b = np.array([1.0, -2.0, 1.0], dtype=np.float64) / a0
    a = np.array([1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0], dtype=np.float64)
    pad = min(4096, max(512, int(sr * 0.1)))
    n_fft = 1 << int(np.ceil(np.log2(len(x) + pad)))
    w = 2.0 * np.pi * np.fft.rfftfreq(n_fft, d=1.0)
    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    h = (b[0] + b[1] * z1 + b[2] * z2) / (a[0] + a[1] * z1 + a[2] * z2)
    y = np.fft.irfft(np.fft.rfft(x.astype(np.float64), n=n_fft) * h, n=n_fft)[: len(x)]
    return y.astype(np.float32)


def _sub_band_energy_pct(x: np.ndarray, sr: int, cutoff_hz: float = 75.0) -> float:
    """Return percentage of total signal energy below ``cutoff_hz`` (rumble/DC check)."""
    if len(x) < 64 or sr <= 0:
        return 0.0
    x0 = x.astype(np.float64) - float(np.mean(x))
    n_fft = min(65536, 1 << int(np.ceil(np.log2(len(x0)))))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    power = np.abs(np.fft.rfft(x0[:n_fft], n=n_fft)) ** 2
    total = float(power.sum())
    if total <= 1e-12:
        return 0.0
    return 100.0 * float(power[freqs < cutoff_hz].sum()) / total


try:
    import av

    HAS_AV = True
except ImportError:  # pragma: no cover
    HAS_AV = False


def apply_atempo(samples: np.ndarray, sr: int, tempo: float) -> np.ndarray:
    """Pitch-preserving time-stretch via in-process PyAV ``atempo`` filter (0.8..1.5)."""
    if not HAS_AV or len(samples) < 64 or abs(tempo - 1.0) < 1e-3:
        return samples
    clamped = float(min(1.5, max(0.8, tempo)))
    graph = av.filter.Graph()
    src = graph.add_abuffer(sample_rate=sr, format="fltp", layout="mono")
    flt = graph.add("atempo", f"{clamped:.4f}")
    sink = graph.add("abuffersink")
    src.link_to(flt)
    flt.link_to(sink)
    graph.configure()
    frame = av.AudioFrame.from_ndarray(
        np.ascontiguousarray(samples, dtype=np.float32)[None, :],
        format="fltp",
        layout="mono",
    )
    frame.sample_rate = sr
    frame.pts = 0
    src.push(frame)
    src.push(None)
    chunks: list[np.ndarray] = []
    while True:
        try:
            chunks.append(sink.pull().to_ndarray()[0])
        except av.error.EOFError:
            break
    if not chunks:
        return samples
    return np.concatenate(chunks).astype(np.float32, copy=False)


def apply_deesser(x: np.ndarray, sr: int, *, low_hz: float = 6000.0, high_hz: float = 9000.0, thresh_db: float = -12.0, ratio: float = 2.0) -> np.ndarray:
    """Subtle 6-9 kHz dynamic de-esser in pure numpy (only tames harsh sibilant spikes; preserves air)."""
    if len(x) < 64 or sr <= 18000:
        return x.astype(np.float32, copy=True)
    xf = x.astype(np.float64)
    n_fft = 1 << int(np.ceil(np.log2(len(xf))))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    # Smooth cosine-tapered bandpass mask for 5-8.5 kHz sibilance band
    mask = np.zeros_like(freqs)
    in_band = (freqs >= low_hz) & (freqs <= high_hz)
    mask[in_band] = 1.0
    taper = 400.0
    lo_ramp = (freqs >= low_hz - taper) & (freqs < low_hz)
    hi_ramp = (freqs > high_hz) & (freqs <= high_hz + taper)
    mask[lo_ramp] = 0.5 * (1.0 - np.cos(np.pi * (freqs[lo_ramp] - (low_hz - taper)) / taper))
    mask[hi_ramp] = 0.5 * (1.0 + np.cos(np.pi * (freqs[hi_ramp] - high_hz) / taper))

    sib = np.fft.irfft(np.fft.rfft(xf, n=n_fft) * mask, n=n_fft)[: len(xf)]
    # 10ms sliding RMS envelope of sibilance band
    win = max(1, int(sr * 0.010))
    sq = sib * sib
    csum = np.concatenate(([0.0], np.cumsum(sq)))
    env = np.sqrt(np.maximum(0.0, (csum[win:] - csum[:-win]) / win) + 1e-12)
    env = np.pad(env, (win // 2, len(xf) - len(env) - win // 2), mode="edge")
    env_db = 20.0 * np.log10(env + 1e-12)
    over_db = np.maximum(0.0, env_db - thresh_db)
    # Cap attenuation at 3.5 dB so natural consonants and air stay crisp
    atten_db = np.minimum(3.5, over_db * (1.0 - 1.0 / max(ratio, 1.0)))
    gain = 10.0 ** (-atten_db / 20.0)
    out = xf - sib * (1.0 - gain)
    return out.astype(np.float32)


def polish_audio(
    raw: bytes,
    text: str,
    *,
    max_pause_s: float = 0.20,
    keep_edge_s: float = 0.10,
    xfade_ms: float = 15.0,
    highpass_hz: float = 75.0,
    tempo: float = 1.07,
    deesser: bool = False,
) -> tuple[bytes, dict[str, float], list[tuple[float, float, float]]]:
    """Deterministic post-gate audio polish: 75 Hz high-pass + gentle de-esser + 0.20s breath-preserving pause trim + 1.07x atempo.

    For every internal silence gap exceeding ``max_pause_s`` (default 0.20s), preserves
    ``keep_edge_s`` (0.10s) of natural tail/breath on both sides and splices the cut with a
    centered ``xfade_ms`` (15ms) equal-power cosine crossfade so the kept pause stays exactly
    ``2 * keep_edge_s`` with zero click/phase-jump artifacts. Optionally applies pitch-preserving
    PyAV ``atempo`` (default 1.07x; skipped for ``<|style:singing|>``).
    """
    try:
        x, sr, channels, _ = decode_wav(raw)
    except (wave.Error, EOFError, ValueError):
        return raw, {"trimmed_s": 0.0, "cuts": 0.0, "hp_hz": 0.0, "tempo": 1.0}, []
    if sr != GATES["sample_rate"] or channels != GATES["channels"] or len(x) < int(sr * 0.4) or not np.isfinite(x).all():
        return raw, {"trimmed_s": 0.0, "cuts": 0.0, "hp_hz": 0.0, "tempo": 1.0}, []

    y = highpass_filter(x, sr, cutoff_hz=highpass_hz) if highpass_hz > 0.0 else x.copy()
    if deesser and "<|style:singing|>" not in text:
        y = apply_deesser(y, sr)
    cut_map: list[tuple[float, float, float]] = []

    skip_trim = "<|style:singing|>" in text or "<|prosody:long_pause|>" in text
    eff_max_pause = 0.45 if "<|prosody:pause|>" in text else max_pause_s
    if not skip_trim and eff_max_pause >= 2.0 * keep_edge_s - 1e-6:
        hop_s = 0.02
        db = _frame_db(y, sr, frame_ms=20.0)
        threshold = max(-50.0, float(np.percentile(db, 95)) - 35.0)
        voiced = db > threshold
        idx = np.flatnonzero(voiced)
        if len(idx) > 1:
            hop = max(1, int(sr * hop_s))
            keep_n = int(round(keep_edge_s * sr))
            xfade_n = max(2, int(round(xfade_ms * sr / 1000.0)))
            half_xf = xfade_n // 2
            rest_xf = xfade_n - half_xf
            pieces: list[np.ndarray] = []
            cursor = 0
            # Locate internal silence runs strictly between voiced speech frames.
            for g_i in range(len(idx) - 1):
                gap_frames = int(idx[g_i + 1] - idx[g_i] - 1)
                gap_s = gap_frames * hop_s
                if gap_s <= eff_max_pause:
                    continue
                sil_start = int((idx[g_i] + 1) * hop)
                sil_end = int(idx[g_i + 1] * hop)
                cut_start = sil_start + keep_n
                cut_end = sil_end - keep_n
                if cut_end <= cut_start:
                    continue
                # Center the 15ms crossfade around the splice boundary so total kept pause == 0.20s
                # and removed duration matches (cut_end - cut_start) / sr to the exact sample.
                left_end = min(len(y), cut_start + half_xf)
                right_start = max(0, cut_end - rest_xf)
                if left_end <= cursor or right_start <= left_end - xfade_n:
                    continue
                pieces.append(y[cursor:left_end])
                removed_s = (cut_end - cut_start) / float(sr)
                cut_map.append((cut_start / float(sr), cut_end / float(sr), removed_s))
                cursor = right_start
            if cut_map:
                pieces.append(y[cursor:])
                # Stitch pieces with equal-power cosine/sine crossfade at each cut boundary.
                stitched = pieces[0]
                for nxt in pieces[1:]:
                    xf = min(xfade_n, len(stitched) // 4, len(nxt) // 4)
                    if xf > 1:
                        t = np.linspace(0.0, np.pi / 2.0, xf, dtype=np.float32)
                        blended = stitched[-xf:] * np.cos(t) + nxt[:xf] * np.sin(t)
                        stitched = np.concatenate([stitched[:-xf], blended, nxt[xf:]])
                    else:
                        stitched = np.concatenate([stitched, nxt])
                y = stitched

    applied_tempo = 1.0
    if abs(tempo - 1.0) >= 1e-3 and "<|style:singing|>" not in text and HAS_AV:
        y = apply_atempo(y, sr, tempo)
        applied_tempo = float(min(1.5, max(0.8, tempo)))

    # Headroom guard (-0.5 dBFS) and safety check: never introduce a click artifact.
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 0.944:
        y = y * (0.944 / peak)
    if not np.isfinite(y).all() or detect_click_discontinuity(y, sr) > GATES["max_click_step"]:
        return raw, {"trimmed_s": 0.0, "cuts": 0.0, "hp_hz": 0.0, "tempo": 1.0}, []

    trimmed_s = sum(r for _, _, r in cut_map)
    return encode_wav_mono16(y, sr), {
        "trimmed_s": trimmed_s,
        "cuts": float(len(cut_map)),
        "hp_hz": highpass_hz,
        "tempo": applied_tempo,
    }, cut_map


def remap_timestamps(
    word_timestamps: object,
    cut_map: list[tuple[float, float, float]],
    *,
    offset_s: float = 0.0,
    tempo: float = 1.0,
) -> object:
    """Piecewise monotonic timestamp remapping after warmup trim and pause compression (<10ms drift)."""
    if not isinstance(word_timestamps, list) or (not cut_map and offset_s == 0.0 and tempo == 1.0):
        return word_timestamps
    inv_tempo = 1.0 / max(tempo, 1e-6)

    def _map_t(t_val: float) -> float:
        t = max(0.0, t_val - offset_s)
        removed = 0.0
        for c_start, c_end, c_rem in cut_map:
            if t >= c_end:
                removed += c_rem
            elif t > c_start:
                removed += (t - c_start)
                break
            else:
                break
        return round(max(0.0, (t - removed) * inv_tempo), 4)

    out: list[object] = []
    for item in word_timestamps:
        if not isinstance(item, dict):
            out.append(item)
            continue
        entry = dict(item)
        if isinstance(entry.get("start"), (int, float)) and not isinstance(entry.get("start"), bool):
            entry["start"] = _map_t(float(entry["start"]))
        if isinstance(entry.get("end"), (int, float)) and not isinstance(entry.get("end"), bool):
            entry["end"] = _map_t(float(entry["end"]))
            if isinstance(entry.get("start"), float) and entry["end"] < entry["start"]:
                entry["end"] = entry["start"]
        out.append(entry)
    return out


def _buzz_metrics(x: np.ndarray, sr: int) -> tuple[float, float]:
    """Measure sustained HF distortion without tripping on normal unvoiced Mandarin sibilants.

    Returns ``(voiced_hi_p95_pct, max_sustained_hf_ms)``:
      - ``voiced_hi_p95_pct``: 95th percentile of >6 kHz energy ratio strictly on periodic
        voiced vowel frames (autocorrelation peak >= 0.45 and ZCR < 0.18).
      - ``max_sustained_hf_ms``: longest contiguous span of active speech frames where >6 kHz
        exceeds 65% (normal sibilants last ~100-220 ms; sustained metallic buzz lasts >>500 ms).
    """
    win = int(sr * 0.04)
    hop = int(sr * 0.02)
    if len(x) < win * 4 or sr <= 12000:
        return 0.0, 0.0
    lag_min = max(1, int(sr / 420.0))
    lag_max = min(win - 1, int(sr / 70.0))
    window = np.hanning(win).astype(np.float64)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    hi = freqs > 6000.0

    voiced_hi: list[float] = []
    consec_hi = 0
    max_consec_hi = 0
    for start in range(0, len(x) - win + 1, hop):
        seg = x[start:start + win].astype(np.float64)
        if float(np.sqrt(np.mean(seg ** 2))) < 0.015:
            consec_hi = 0
            continue
        seg0 = seg - seg.mean()
        e0 = float(np.dot(seg0, seg0)) + 1e-12
        spec = np.abs(np.fft.rfft(seg0 * window)) ** 2
        hi_pct = 100.0 * float(spec[hi].sum()) / (float(spec.sum()) + 1e-12)
        if hi_pct > 35.0:
            consec_hi += 1
            if consec_hi > max_consec_hi:
                max_consec_hi = consec_hi
        else:
            consec_hi = 0

        ac = np.correlate(seg0, seg0, mode="full")[win - 1:]
        ac_peak = float(np.max(ac[lag_min:lag_max]) / e0) if lag_max > lag_min else 0.0
        zcr = float(np.mean(seg0[:-1] * seg0[1:] < 0))
        if ac_peak >= 0.45 and zcr < 0.18:
            voiced_hi.append(hi_pct)

    voiced_p95 = float(np.percentile(voiced_hi, 95)) if voiced_hi else 0.0
    return voiced_p95, float(max_consec_hi * 20.0)


def _log_mel_profile(x: np.ndarray, sr: int, n_bands: int = 24) -> np.ndarray | None:
    """Extract a lightweight L2-normalized log-mel spectral envelope vector over voiced frames."""
    win = int(sr * 0.032)
    hop = int(sr * 0.016)
    if len(x) < win * 4:
        return None
    n_frames = 1 + (len(x) - win) // hop
    window = np.hanning(win).astype(np.float64)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    mel_lo = 2595.0 * np.log10(1.0 + 80.0 / 700.0)
    mel_hi = 2595.0 * np.log10(1.0 + min(7600.0, sr * 0.48) / 700.0)
    mels = np.linspace(mel_lo, mel_hi, n_bands + 2)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    fb = np.zeros((n_bands, len(freqs)), dtype=np.float64)
    for b in range(n_bands):
        left, center, right = hz[b], hz[b + 1], hz[b + 2]
        up = (freqs - left) / max(center - left, 1e-6)
        down = (right - freqs) / max(right - center, 1e-6)
        fb[b] = np.maximum(0.0, np.minimum(up, down))

    rows: list[np.ndarray] = []
    for i in range(n_frames):
        seg = x[i * hop:i * hop + win].astype(np.float64)
        if np.sqrt(np.mean(seg ** 2)) < 0.015:
            continue
        power = np.abs(np.fft.rfft(seg * window)) ** 2
        rows.append(np.log(fb @ power + 1e-10))
    if len(rows) < 4:
        return None
    mat = np.vstack(rows)
    # Normalize per-frame mean to factor out overall gain differences while keeping formant shape.
    mat = mat - mat.mean(axis=1, keepdims=True)
    feat = np.concatenate([mat.mean(axis=0), mat.std(axis=0)])
    norm = float(np.linalg.norm(feat))
    return feat / norm if norm > 1e-9 else None


def _median_f0_hz(x: np.ndarray, sr: int) -> float | None:
    """Estimate median voiced fundamental frequency (70-420 Hz) via normalized autocorrelation."""
    win = int(sr * 0.04)
    hop = int(sr * 0.02)
    lag_min = max(1, int(sr / 420.0))
    lag_max = min(win - 1, int(sr / 70.0))
    if len(x) < win * 4 or lag_max <= lag_min:
        return None
    f0s: list[float] = []
    for start in range(0, len(x) - win + 1, hop):
        seg = x[start:start + win].astype(np.float64)
        seg = seg - seg.mean()
        e0 = float(np.dot(seg, seg))
        if e0 < 1e-4 * win:
            continue
        ac = np.correlate(seg, seg, mode="full")[win - 1:]
        sub = ac[lag_min:lag_max] / (e0 + 1e-12)
        pk = int(np.argmax(sub))
        if sub[pk] >= 0.45:
            f0s.append(sr / float(lag_min + pk))
    if len(f0s) < 4:
        return None
    return float(np.median(f0s))


def _resample_linear(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(x) == 0:
        return x
    n_out = max(1, int(round(len(x) * target_sr / float(orig_sr))))
    xp = np.linspace(0.0, 1.0, len(x), endpoint=False)
    xq = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


_DEFAULT_MODELS_DIR = Path.home() / "Library" / "Application Support" / "higgs-tts-3-podcast" / "models"


def _ort_provider_mode() -> str:
    raw = os.environ.get("HIGGS_PODCAST_ORT_PROVIDER", "cpu").strip().lower()
    return raw if raw in ("coreml", "cpu") else "cpu"


def _build_ort_session(path: Path):
    """Create an ONNX Runtime session using CoreML (Metal GPU + ANE) on macOS with CPU fallback."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    mode = _ort_provider_mode()
    avail = set(ort.get_available_providers()) if HAS_ORT else set()
    if mode == "coreml" and "CoreMLExecutionProvider" in avail:
        try:
            # NeuralNetwork format supports dynamic audio sequence lengths on Apple Silicon
            # without E5RT static-shape failures; CPUAndGPU dispatches directly to Metal GPU.
            providers = [
                ("CoreMLExecutionProvider", {"ModelFormat": "NeuralNetwork", "MLComputeUnits": "CPUAndGPU"}),
                "CPUExecutionProvider",
            ]
            return ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        except Exception:
            pass
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


_WAVLM_LOCK = threading.Lock()
_WAVLM_SESSION: object | None = None
_WAVLM_TRIED = False

_UTMOS_LOCK = threading.Lock()
_UTMOS_SESSION: object | None = None
_UTMOS_TRIED = False


def _wavlm_path() -> Path:
    env = os.environ.get("HIGGS_PODCAST_WAVLM_ONNX", "").strip()
    if env:
        return Path(env).expanduser()
    docker_path = Path("/models/wavlm_sv.onnx")
    return docker_path if docker_path.is_file() else _DEFAULT_MODELS_DIR / "wavlm_sv.onnx"


def _utmos_path() -> Path:
    env = os.environ.get("HIGGS_PODCAST_UTMOS_ONNX", "").strip()
    if env:
        return Path(env).expanduser()
    docker_path = Path("/models/utmos22.onnx")
    return docker_path if docker_path.is_file() else _DEFAULT_MODELS_DIR / "utmos22.onnx"


def wavlm_available() -> bool:
    return HAS_ORT and _wavlm_path().is_file()


def utmos_available() -> bool:
    return HAS_ORT and _utmos_path().is_file()


def _get_wavlm_session():
    global _WAVLM_SESSION, _WAVLM_TRIED
    if _WAVLM_TRIED:
        return _WAVLM_SESSION
    with _WAVLM_LOCK:
        if _WAVLM_TRIED:
            return _WAVLM_SESSION
        _WAVLM_TRIED = True
        path = _wavlm_path()
        if HAS_ORT and path.is_file():
            _WAVLM_SESSION = _build_ort_session(path)
        return _WAVLM_SESSION


def _get_utmos_session():
    global _UTMOS_SESSION, _UTMOS_TRIED
    if _UTMOS_TRIED:
        return _UTMOS_SESSION
    with _UTMOS_LOCK:
        if _UTMOS_TRIED:
            return _UTMOS_SESSION
        _UTMOS_TRIED = True
        path = _utmos_path()
        if HAS_ORT and path.is_file():
            _UTMOS_SESSION = _build_ort_session(path)
        return _UTMOS_SESSION


def release_wavlm() -> None:
    """Release the WavLM ONNX Runtime session immediately after a request to minimize RSS."""
    global _WAVLM_SESSION, _WAVLM_TRIED
    with _WAVLM_LOCK:
        if _WAVLM_SESSION is not None:
            _WAVLM_SESSION = None
            _WAVLM_TRIED = False
            gc.collect()


def release_utmos() -> None:
    """Release the UTMOS ONNX Runtime session immediately after a request to minimize RSS."""
    global _UTMOS_SESSION, _UTMOS_TRIED
    with _UTMOS_LOCK:
        if _UTMOS_SESSION is not None:
            _UTMOS_SESSION = None
            _UTMOS_TRIED = False
            gc.collect()


def _utmos_score_window(x: np.ndarray, sr: int) -> float | None:
    sess = _get_utmos_session()
    if sess is None:
        return None
    x16 = _resample_linear(x, sr, 16000).astype(np.float32)
    if len(x16) < 3200:
        return None
    out = sess.run(["mos"], {"input_values": x16[None, :]})[0]
    val = float(out.flat[0])
    return val if np.isfinite(val) else None


def utmos_metrics(gen_wav: bytes, text: str) -> tuple[dict[str, float], list[str]]:
    """Compute no-reference neural naturalness MOS (UTMOS22Strong ONNX).

    Evaluates head/middle/tail 12s windows on >18s audio and reports the worst-case MOS.
    Skips hard gating on singing/whispering styles where UTMOS is uncalibrated.
    """
    if not utmos_available():
        return {}, []
    try:
        gx, gsr, _, _ = decode_wav(gen_wav)
    except (wave.Error, EOFError, ValueError):
        return {}, []
    windows = _sample_windows(gx, gsr)
    scores = [s for seg in windows if (s := _utmos_score_window(seg, gsr)) is not None]
    if not scores:
        return {}, []
    mos = min(scores)
    metrics = {"utmos": mos}
    reasons: list[str] = []
    is_special_style = "<|style:singing|>" in text or "<|style:whispering|>" in text
    if not is_special_style and mos < GATES["min_utmos"]:
        reasons.append("low_utmos")
    return metrics, reasons


def _wavlm_embedding(x: np.ndarray, sr: int) -> np.ndarray | None:
    sess = _get_wavlm_session()
    if sess is None:
        return None
    x16 = _resample_linear(x[: sr * 15], sr, 16000).astype(np.float32)
    if len(x16) < 3200:
        return None
    # Match HuggingFace Wav2Vec2FeatureExtractor (zero-mean unit-variance).
    mean = float(np.mean(x16))
    var = float(np.var(x16))
    normed = ((x16 - mean) / np.sqrt(var + 1e-7)).astype(np.float32)
    out = sess.run(["embedding"], {"input_values": normed[None, :]})[0][0]
    norm = float(np.linalg.norm(out))
    return out / norm if norm > 1e-9 else None


def _sample_windows(x: np.ndarray, sr: int, win_s: float = 12.0, short_limit_s: float = 18.0) -> list[np.ndarray]:
    """Return [full] for <=18s audio, or [head, middle, tail] 12s windows for long utterances."""
    if len(x) <= int(sr * short_limit_s):
        return [x]
    w = int(sr * win_s)
    mid = max(0, (len(x) - w) // 2)
    return [x[:w], x[mid:mid + w], x[-w:]]


def speaker_similarity_metrics(gen_wav: bytes, ref_wav: bytes) -> tuple[dict[str, float], list[str]]:
    """Speaker similarity: prefers WavLM-Base-Plus-SV ONNX (SIM-o), falls back to log-mel envelope.

    For long audio (>18s), evaluates head/middle/tail windows and reports the worst-case similarity
    so mid/late speaker drift in long-form TTS cannot hide behind a matching opening.
    """
    try:
        gx, gsr, _, _ = decode_wav(gen_wav)
        rx, rsr, _, _ = decode_wav(ref_wav)
    except (wave.Error, EOFError, ValueError):
        return {}, []

    metrics: dict[str, float] = {}
    reasons: list[str] = []
    windows = _sample_windows(gx, gsr)

    r_emb = _wavlm_embedding(rx, rsr)
    if r_emb is not None:
        sims = [float(np.dot(emb, r_emb)) for seg in windows if (emb := _wavlm_embedding(seg, gsr)) is not None]
        if sims:
            sim_o = min(sims)
            metrics["sim_o"] = sim_o
            if sim_o < GATES["min_wavlm_sim_o"]:
                reasons.append("speaker_drift")
    else:
        rx_aligned = _resample_linear(rx, rsr, gsr) if rsr != gsr else rx
        r_vec = _log_mel_profile(rx_aligned[: gsr * 15], gsr)
        if r_vec is None:
            return {}, []
        sims = [float(np.dot(g_vec, r_vec)) for seg in windows if (g_vec := _log_mel_profile(seg, gsr)) is not None]
        if not sims:
            return {}, []
        sim = min(sims)
        metrics["spk_sim"] = sim
        if sim < GATES["min_ref_spk_sim"]:
            reasons.append("speaker_drift")

    rx_f0 = _resample_linear(rx, rsr, gsr) if rsr != gsr else rx
    gf0 = _median_f0_hz(gx[: gsr * 15], gsr)
    rf0 = _median_f0_hz(rx_f0[: gsr * 15], gsr)
    if gf0 and rf0 and gf0 > 0 and rf0 > 0:
        shift_st = abs(12.0 * float(np.log2(gf0 / rf0)))
        metrics["f0_st"] = shift_st
        if shift_st > GATES["max_ref_f0_shift_st"]:
            reasons.append("speaker_f0_shift")
    return metrics, reasons


def signal_metrics(raw: bytes, text: str) -> tuple[dict[str, float], list[str]]:
    reasons: list[str] = []
    try:
        x, sr, channels, _ = decode_wav(raw)
    except (wave.Error, EOFError, ValueError) as exc:
        return {}, [f"undecodable_wav:{type(exc).__name__}"]
    metrics: dict[str, float] = {"sr": float(sr), "channels": float(channels)}
    if sr != GATES["sample_rate"]:
        reasons.append(f"sample_rate_{sr}")
    if channels != GATES["channels"]:
        reasons.append(f"channels_{channels}")
    duration = len(x) / float(sr or 1)
    metrics["dur"] = duration
    if duration < GATES["min_duration_s"] or not np.isfinite(x).all():
        reasons.append("too_short_or_invalid")
        return metrics, reasons
    rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-12)
    metrics["rms_db"] = rms_db
    if rms_db < GATES["min_rms_dbfs"]:
        reasons.append("silent")
        return metrics, reasons
    lufs = integrated_lufs(x, sr)
    metrics["lufs"] = lufs
    tp_db = true_peak_dbtp(x)
    metrics["tp_db"] = tp_db
    clip_pct = 100.0 * float(np.mean(np.abs(x) >= 0.999))
    metrics["clip_pct"] = clip_pct
    if clip_pct > GATES["max_clip_pct"]:
        reasons.append("clipping")
    if tp_db > GATES["max_true_peak_dbtp"]:
        reasons.append("true_peak_over")
    click = detect_click_discontinuity(x, sr)
    if click > 0.0:
        metrics["click"] = click
        if click > GATES["max_click_step"]:
            reasons.append("click_discontinuity")

    is_special_style = "<|style:singing|>" in text or "<|style:whispering|>" in text
    is_slow = "<|prosody:speed_very_slow|>" in text or "<|prosody:speed_slow|>" in text
    is_fast = "<|prosody:speed_very_fast|>" in text or "<|prosody:speed_fast|>" in text

    if not is_special_style:
        if lufs < GATES["min_lufs"]:
            reasons.append("lufs_too_low")
        elif lufs > GATES["max_lufs"]:
            reasons.append("lufs_too_high")
        dc_offset = abs(float(np.mean(x)))
        sub75_pct = _sub_band_energy_pct(x, sr, 75.0)
        if dc_offset > GATES["max_dc_offset"] or sub75_pct > GATES["max_sub75_pct"]:
            reasons.append("low_freq_rumble")
        rolloff = spectral_rolloff_hz(x, sr)
        if rolloff is not None:
            metrics["rolloff_hz"] = rolloff
            if rolloff < GATES["min_rolloff95_hz"]:
                reasons.append("narrow_band")

    db = _frame_db(x, sr)
    threshold = max(-50.0, float(np.percentile(db, 95)) - 35.0)
    voiced = db > threshold
    lead = int(np.argmax(voiced)) if voiced.any() else len(voiced)
    metrics["lead_sil"] = lead * 0.02
    lead_limit = GATES["max_lead_sil_s"] * (1.8 if (is_special_style or is_slow) else 1.0)
    if metrics["lead_sil"] > lead_limit:
        reasons.append("stalled_start")
    idx = np.flatnonzero(voiced)
    max_sil = 0.0
    excess_dead_s = 0.0
    if len(idx) > 1:
        gaps = np.diff(idx) - 1
        max_sil = float(gaps.max()) * 0.02
        # Total dead-air ratio across all internal pauses exceeding 0.25s (excess above 0.20s breath).
        gap_secs = gaps.astype(np.float64) * 0.02
        excess_dead_s = float(np.sum(np.maximum(0.0, gap_secs[gap_secs > 0.25] - 0.20)))
    metrics["max_sil"] = max_sil
    dead_air_pct = 100.0 * excess_dead_s / max(duration, 0.1)
    metrics["dead_air_pct"] = dead_air_pct
    if (
        not is_special_style
        and not is_slow
        and "<|prosody:long_pause|>" not in text
        and duration >= 4.0
        and dead_air_pct > GATES["max_dead_air_pct"]
    ):
        reasons.append("excess_dead_air")
    limit = GATES["max_sil_plain_s"]
    if "<|prosody:long_pause|>" in text:
        limit = GATES["max_sil_long_pause_s"]
    elif "<|prosody:pause|>" in text:
        limit = GATES["max_sil_pause_s"]
    if is_special_style or is_slow:
        limit = max(limit, GATES["max_sil_long_pause_s"])
    if max_sil > limit:
        reasons.append("dead_air")

    voiced_buzz, sustained_hf_ms = _buzz_metrics(x, sr)
    metrics["buzz_pct"] = voiced_buzz
    if voiced_buzz > GATES["max_local_buzz_pct"] or sustained_hf_ms >= GATES["max_sustained_hf_ms"]:
        reasons.append("hf_buzz")

    syllables = count_syllables(re.sub(r"<\|[^|]+\|>", "", text))
    # EOS drag guard (runaway tail generation)
    max_dur_allowed = max(6.0, syllables * (0.85 if (is_special_style or is_slow) else 0.55) + 3.5)
    if syllables >= 4 and duration > max_dur_allowed:
        reasons.append("eos_drag")

    # Opening loudness jump guard (cold-start pop / sudden drop after opening 1.2s)
    if duration >= 2.5 and not is_special_style:
        split_i = int(1.2 * sr)
        head_frames = db[: max(1, split_i // max(1, int(sr * 0.02)))]
        body_frames = db[max(1, split_i // max(1, int(sr * 0.02))):]
        hv = head_frames[head_frames > threshold]
        bv = body_frames[body_frames > threshold]
        if len(hv) >= 5 and len(bv) >= 5:
            head_jump = abs(float(np.mean(hv)) - float(np.mean(bv)))
            metrics["head_jump"] = head_jump
            if head_jump > GATES["max_head_rms_jump_db"]:
                reasons.append("head_rms_jump")

    # Intra-utterance timbre / pitch stability (first half vs second half)
    if duration >= 3.0 and not is_special_style:
        mid = len(x) // 2
        v1 = _log_mel_profile(x[:mid], sr)
        v2 = _log_mel_profile(x[mid:], sr)
        if v1 is not None and v2 is not None:
            tsim = float(np.dot(v1, v2))
            metrics["timbre_sim"] = tsim
            if tsim < GATES["min_intra_timbre_sim"]:
                reasons.append("timbre_drift")
        f1 = _median_f0_hz(x[:mid], sr)
        f2 = _median_f0_hz(x[mid:], sr)
        if f1 and f2 and f1 > 0 and f2 > 0:
            f0_drift_st = abs(12.0 * float(np.log2(f1 / f2)))
            if f0_drift_st > GATES["max_intra_f0_drift_st"]:
                reasons.append("f0_drift")

    voiced_s = float(voiced.sum()) * 0.02
    if not is_special_style and syllables >= GATES["rate_min_syllables"] and voiced_s > 0:
        rate = syllables / max(voiced_s, 0.05)
        metrics["syl_rate"] = rate
        min_rate = 0.8 if is_slow else GATES["min_syl_per_s"]
        max_rate = 12.0 if is_fast else GATES["max_syl_per_s"]
        if rate > max_rate:
            reasons.append("too_fast_or_skipping")
        elif rate < min_rate:
            reasons.append("too_slow_or_babbling")
    return metrics, reasons


def _int_to_cn(n_str: str) -> str:
    n = int(n_str)
    if n < 10:
        return _REV_DIGIT[str(n)]
    if n < 20:
        return "十" + ("" if n == 10 else _REV_DIGIT[str(n % 10)])
    if n < 100:
        return _REV_DIGIT[str(n // 10)] + "十" + ("" if n % 10 == 0 else _REV_DIGIT[str(n % 10)])
    if n < 1000:
        h, rem = divmod(n, 100)
        if rem == 0:
            return _REV_DIGIT[str(h)] + "百"
        if rem < 10:
            return _REV_DIGIT[str(h)] + "百零" + _REV_DIGIT[str(rem)]
        return _REV_DIGIT[str(h)] + "百" + _REV_DIGIT[str(rem // 10)] + "十" + ("" if rem % 10 == 0 else _REV_DIGIT[str(rem % 10)])
    return "".join(_REV_DIGIT[c] for c in n_str)


def normalize_tn_itn(s: str, asr_equiv: list[tuple[str, str]]) -> str:
    s = re.sub(r"<\|[^|]+\|>", "", s).lower()
    for a, b in asr_equiv:
        s = s.replace(a, b)
    s = re.sub(r"(\d+)\.(\d+)", lambda m: "".join(_REV_DIGIT[c] for c in m.group(1)) + "点" + "".join(_REV_DIGIT[c] for c in m.group(2)), s)
    s = s.replace("%", "").replace("％", "")
    s = re.sub(r"\d+", lambda m: _int_to_cn(m.group(0)), s)
    s = s.replace("两", "二").replace("百分之", "")
    return re.sub(r"[，。、？！；：《》“”\"'.,!?;:\-\s·…—()（）]", "", s)


def _to_syls(s: str) -> list[str]:
    toks: list[str] = []
    for part in re.findall(r"[\u4e00-\u9fff]+|[a-z]+", s):
        if re.match(r"[\u4e00-\u9fff]", part):
            toks.extend(lazy_pinyin(part, style=Style.NORMAL) if HAS_PYPINYIN else list(part))
        else:
            toks.append(part)
    return toks


def analyze_alignment(ref_text: str, asr_text: str, asr_equiv: list[tuple[str, str]]) -> dict[str, float]:
    ra = _to_syls(normalize_tn_itn(ref_text, asr_equiv))
    aa = _to_syls(normalize_tn_itn(asr_text, asr_equiv))
    del_cnt = ins_cnt = sub_cnt = max_consec_del = 0
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, ra, aa, autojunk=False).get_opcodes():
        if tag == "delete":
            del_cnt += i2 - i1
            max_consec_del = max(max_consec_del, i2 - i1)
        elif tag == "insert":
            ins_cnt += j2 - j1
        elif tag == "replace":
            lr, la = i2 - i1, j2 - j1
            sub_cnt += min(lr, la)
            if lr > la:
                del_cnt += lr - la
                max_consec_del = max(max_consec_del, lr - la)
            else:
                ins_cnt += la - lr
    n = max(1, len(ra))
    return {
        "cer": (del_cnt + ins_cnt + sub_cnt) / n,
        "del_rate": del_cnt / n,
        "ins_rate": ins_cnt / n,
        "max_consec_del": float(max_consec_del),
    }


def detect_asr_repetition(ref_text: str, asr_text: str, asr_equiv: list[tuple[str, str]]) -> int:
    """Count excess consecutive n-gram repetitions in ASR output that do not exist in ``ref_text``."""
    ra = _to_syls(normalize_tn_itn(ref_text, asr_equiv))
    aa = _to_syls(normalize_tn_itn(asr_text, asr_equiv))
    if len(aa) < 8:
        return 0

    def _adjacent_repeats(seq: list[str], ngram: int) -> set[tuple[str, ...]]:
        found: set[tuple[str, ...]] = set()
        for i in range(0, len(seq) - 2 * ngram + 1):
            unit = tuple(seq[i:i + ngram])
            if unit == tuple(seq[i + ngram:i + 2 * ngram]):
                found.add(unit)
        return found

    ref_rep4 = _adjacent_repeats(ra, 4)
    asr_rep4 = _adjacent_repeats(aa, 4)
    excess = len(asr_rep4 - ref_rep4)

    # Also catch 3x consecutive 3-gram loops (e.g. stutter / ref-text echo) not present in ref.
    def _triple_repeats(seq: list[str], ngram: int) -> set[tuple[str, ...]]:
        found: set[tuple[str, ...]] = set()
        for i in range(0, len(seq) - 3 * ngram + 1):
            unit = tuple(seq[i:i + ngram])
            if unit == tuple(seq[i + ngram:i + 2 * ngram]) == tuple(seq[i + 2 * ngram:i + 3 * ngram]):
                found.add(unit)
        return found

    excess += len(_triple_repeats(aa, 3) - _triple_repeats(ra, 3))
    return excess


def detect_word_split_breaks(ref_text: str, asr_text: str) -> list[str]:
    """Flag ASR punctuation inserted strictly inside a multi-char Chinese word or isolating a single char."""
    clean_ref = re.sub(r"<\|[^|]+\|>", "", ref_text)
    clean_asr = re.sub(r"<\|[^|]+\|>", "", asr_text)
    hits: list[str] = []
    seen: set[str] = set()
    if HAS_JIEBA:
        for clause in re.split(r"[，。？！；：、,\?!;:]", clean_ref):
            for tok in jieba.cut(clause.strip(), HMM=False):
                if len(tok) >= 2 and re.fullmatch(r"[\u4e00-\u9fff]+", tok) and tok not in seen:
                    seen.add(tok)
                    for k in range(1, len(tok)):
                        left, right = re.escape(tok[:k]), re.escape(tok[k:])
                        if re.search(rf"{left}\s*[，。？！；：,?!;:]\s*{right}", clean_asr):
                            hits.append(f"{tok[:k]}|{tok[k:]}")
                            break
    def _char_readings(ch: str) -> set[str]:
        if HAS_PYPINYIN:
            return set(all_pinyin(ch, style=Style.NORMAL, heteronym=True)[0])
        return {ch}

    ref_orphan_readings: set[str] = set()
    for m in re.finditer(r"[，。？！；：,?!;:]([\u4e00-\u9fff])[，。？！；：,?!;:]", clean_ref):
        ref_orphan_readings |= _char_readings(m.group(1))
    for match in re.finditer(r"[，。？！；：,?!;:]([\u4e00-\u9fff])[，。？！；：,?!;:]", clean_asr):
        ch = match.group(1)
        if ch in "对嗯唉哦啊哈":
            continue
        if not (_char_readings(ch) & ref_orphan_readings):
            hits.append(f"orphan:{ch}")
    return hits


def count_severe_mis_phrasing(ref_text: str, asr_text: str) -> int:
    """Count severe ASR major-punctuation stops falling >=3 chars away from any target punctuation."""
    def _stop_pos(s: str) -> tuple[set[tuple[int, str]], int]:
        s = re.sub(r"<\|[^|]+\|>", "", s)
        pos: set[tuple[int, str]] = set()
        idx = 0
        for ch in s:
            if ch in "。？！；：?!;:":
                if idx > 0:
                    pos.add((idx, "major"))
            elif ch in "，,":
                if idx > 0:
                    pos.add((idx, "minor"))
            elif not ch.isspace() and ch not in "《》“”\"'、·…—()（）":
                idx += 1
        return pos, idx

    p_ref, n_ref = _stop_pos(ref_text)
    p_asr, n_asr = _stop_pos(asr_text)
    if n_ref < 14 or not p_asr:
        return 0
    ref_all = {i for i, _ in p_ref}
    return sum(1 for i, kind in p_asr if kind == "major" and i < n_asr - 2 and all(abs(i - r) >= 3 for r in ref_all))


def content_reasons(metrics: dict[str, float]) -> list[str]:
    reasons = []
    if metrics["cer"] > GATES["max_cer"]:
        reasons.append("asr_cer")
    if metrics["del_rate"] > GATES["max_del_rate"]:
        reasons.append("asr_deletion")
    if metrics.get("ins_rate", 0.0) > GATES["max_ins_rate"]:
        reasons.append("asr_insertion")
    if metrics.get("asr_rep", 0.0) > 0:
        reasons.append("asr_repetition")
    if metrics["max_consec_del"] >= GATES["max_consec_del"]:
        reasons.append("asr_skipping")
    if metrics.get("word_splits", 0.0) > GATES["max_word_split_breaks"]:
        reasons.append("asr_word_split")
    if metrics.get("mis_phrasing", 0.0) > GATES["max_mis_phrasing"]:
        reasons.append("asr_mis_phrasing")
    return reasons


def encode_wav_mono16(pcm: np.ndarray, sr: int) -> bytes:
    pcm16 = np.clip(np.round(pcm * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(pcm16.tobytes())
    return buf.getvalue()


def trim_warmup_wav(
    raw: bytes,
    segments: list[dict],
    warmup_plain: str,
    readable_body: str,
    asr_equiv: list[tuple[str, str]],
) -> tuple[bytes, dict[str, float]] | None:
    """Locate and precisely strip the prepended warmup phrase using ASR timestamps + silence valley.

    Safety contract:
      - Requires at least 2 ASR segments so the warmup phrase is cleanly separated from body speech.
      - Verifies BOTH that prefix segments phonetically match ``warmup_plain`` AND that remaining
        segments start with ``readable_body`` (preventing accidental trimming of real body opening).
      - Cuts inside the lowest-energy 20ms silence valley between warmup_end and next_start,
        keeping a 45ms leading margin and applying an 8ms zero-crossing cosine fade-in.
      - Returns ``None`` on any ambiguity so the caller can fall back to standard synthesis.
    """
    if len(segments) < 2:
        return None
    try:
        x, sr, channels, _ = decode_wav(raw)
    except (wave.Error, EOFError, ValueError):
        return None
    if sr != GATES["sample_rate"] or channels != GATES["channels"] or not np.isfinite(x).all():
        return None

    w_syls = _to_syls(normalize_tn_itn(warmup_plain, asr_equiv))
    b_syls = _to_syls(normalize_tn_itn(readable_body, asr_equiv))
    if not w_syls or not b_syls:
        return None

    best_cut: tuple[float, float, float] | None = None  # (cer, warmup_end, next_start)
    for split_idx in range(1, min(3, len(segments))):
        prefix_segs = segments[:split_idx]
        rest_segs = segments[split_idx:]
        try:
            warmup_end = float(prefix_segs[-1]["end"])
            next_start = float(rest_segs[0]["start"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (0.1 <= warmup_end <= 3.5) or next_start < warmup_end - 0.05:
            continue

        prefix_text = "".join(str(s.get("text") or "") for s in prefix_segs)
        p_syls = _to_syls(normalize_tn_itn(prefix_text, asr_equiv))
        if not (max(1, len(w_syls) - 2) <= len(p_syls) <= len(w_syls) + 2):
            continue
        p_cer = analyze_alignment(warmup_plain, prefix_text, asr_equiv)["cer"]
        if p_cer > 0.35:
            continue

        rest_text = "".join(str(s.get("text") or "") for s in rest_segs)
        r_syls = _to_syls(normalize_tn_itn(rest_text, asr_equiv))
        if len(r_syls) < max(1, int(len(b_syls) * 0.5)):
            continue
        if len(b_syls) >= 2:
            check_n = min(4, len(b_syls))
            matcher = SequenceMatcher(None, b_syls[:check_n], r_syls[:check_n + 2], autojunk=False)
            matched = sum(block.size for block in matcher.get_matching_blocks())
            if matched < max(1, (check_n + 1) // 2):
                continue

        if best_cut is None or p_cer < best_cut[0]:
            best_cut = (p_cer, warmup_end, next_start)

    if best_cut is None:
        return None

    _, warmup_end, next_start = best_cut
    lo_i = max(0, int((warmup_end - 0.03) * sr))
    hi_i = min(len(x), int(max(next_start + 0.02, warmup_end + 0.14) * sr))
    win = int(0.02 * sr)
    step = max(1, int(0.005 * sr))
    cut_i = int(warmup_end * sr)
    if hi_i - lo_i > win:
        best_e = float("inf")
        for pos in range(lo_i, hi_i - win, step):
            energy = float(np.mean(x[pos:pos + win].astype(np.float64) ** 2))
            if energy < best_e:
                best_e = energy
                cut_i = pos + win // 2

    start_i = max(0, min(cut_i, int(next_start * sr) - int(0.045 * sr)))
    trimmed = x[start_i:].copy()
    if len(trimmed) < int(GATES["min_duration_s"] * sr):
        return None
    fi = min(int(0.008 * sr), len(trimmed) // 4)
    if fi > 0:
        trimmed[:fi] *= (0.5 * (1.0 - np.cos(np.pi * np.arange(fi) / fi))).astype(np.float32)
    trimmed[0] = 0.0
    return encode_wav_mono16(trimmed, sr), {
        "cut_s": start_i / float(sr),
        "warmup_end_s": warmup_end,
        "next_start_s": next_start,
    }


def build_report(metrics: dict[str, float], reasons: list[str], asr: str) -> GateReport:
    hard = {"undecodable_wav", "too_short_or_invalid", "silent"}
    truncation = {"audio_truncated"}
    content_severe = {"asr_cer", "asr_skipping", "asr_deletion", "asr_insertion", "asr_repetition"}
    speaker_severe = {"speaker_drift", "speaker_f0_shift", "low_utmos"}
    score = 1.0
    for reason in reasons:
        key = reason.split(":", 1)[0]
        if key in hard:
            score -= 1.0
        elif key in truncation:
            score -= 0.60
        elif key in content_severe:
            score -= 0.50
        elif key in speaker_severe:
            score -= 0.35
        else:
            score -= 0.20
    if "cer" in metrics:
        score -= min(0.5, metrics["cer"])
    return GateReport(passed=not reasons, score=score, reasons=tuple(reasons), metrics=metrics, asr=asr)
