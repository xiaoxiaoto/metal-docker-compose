# SPDX-License-Identifier: Apache-2.0
"""Internalized video quality gate for Vidu-S3 Director sidecar.

Evaluates generated MP4 bytes using ffprobe + ffmpeg + Pillow (no GPU required):
  1. Container & stream integrity (valid MP4, video stream, expected duration,
     and required audio stream for Avatar).
  2. Visual frame health (rejects solid/black/white collapsed frames).
  3. Motion liveness (rejects completely frozen static videos) and, for Avatar,
     abrupt temporal jumps/flicker between sampled frames.
  4. Avatar subject consistency: luminance drift of every sampled frame against
     the source portrait (first frame reported separately).
  5. Full-stream broadcast QC via ffmpeg blackdetect / freezedetect and, for
     Avatar, silencedetect on the audio track.
"""

from __future__ import annotations

import re

from dataclasses import dataclass, replace
import base64
import io
import json
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageChops, ImageStat


@dataclass(frozen=True)
class QualityReport:
    passed: bool
    score: float
    reasons: tuple[str, ...]
    duration: float | None
    has_video: bool
    has_audio: bool
    frame_count: int
    min_stddev: float
    max_motion_diff: float
    first_frame_luma_diff: float | None
    max_subject_diff: float | None = None
    black_seconds: float = 0.0
    max_freeze_seconds: float = 0.0
    silence_ratio: float | None = None

    def header_summary(self) -> str:
        parts = [
            f"score={self.score:.2f}",
            f"frames={self.frame_count}",
            f"min_std={self.min_stddev:.1f}",
            f"motion={self.max_motion_diff:.2f}",
        ]
        if self.duration is not None:
            parts.append(f"dur={self.duration:.2f}s")
        if self.first_frame_luma_diff is not None:
            parts.append(f"f0_diff={self.first_frame_luma_diff:.1f}")
        if self.max_subject_diff is not None:
            parts.append(f"subj_diff={self.max_subject_diff:.1f}")
        parts.append(f"black={self.black_seconds:.2f}s")
        parts.append(f"freeze={self.max_freeze_seconds:.2f}s")
        if self.silence_ratio is not None:
            parts.append(f"silence={self.silence_ratio:.2f}")
        return "; ".join(parts)


def _ffprobe_info(video_path: Path) -> dict | None:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration,size,format_name",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,sample_rate,channels",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        proc = subprocess.run(cmd, check=True, timeout=15, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        data = json.loads(proc.stdout.decode("utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


_BLACK_RE = re.compile(r"black_duration:\s*([0-9.]+)")
_FREEZE_START_RE = re.compile(r"lavfi\.freezedetect\.freeze_start:\s*([0-9.]+)")
_FREEZE_RE = re.compile(r"lavfi\.freezedetect\.freeze_duration:\s*([0-9.]+)")
_SILENCE_RE = re.compile(r"silence_duration:\s*([0-9.]+)")
_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
_YAVG_RE = re.compile(r"lavfi\.signalstats\.YAVG=([0-9.]+)")


def luma_spike(yavg: list[float], min_jump: float) -> float:
    """Largest isolated per-frame luma pop: a jump that reverses within 2 frames."""
    worst = 0.0
    for i in range(1, len(yavg)):
        jump = yavg[i] - yavg[i - 1]
        if abs(jump) < min_jump:
            continue
        for j in (i + 1, i + 2):
            if j < len(yavg):
                back = yavg[j] - yavg[j - 1]
                if back * jump < 0 and abs(back) >= 0.5 * min_jump:
                    worst = max(worst, abs(jump))
                    break
    return worst


def parse_broadcast_qc(
    log: str, duration: float | None = None, flicker_min_jump: float = 25.0
) -> tuple[float, float, float, float]:
    """Return (black seconds, longest freeze seconds, silence seconds, max luma spike).

    freezedetect/silencedetect do not report a duration for a segment that lasts until
    EOF, so an unterminated trailing start is closed at the container duration.
    """
    black = sum(float(m) for m in _BLACK_RE.findall(log))
    freezes = [float(m) for m in _FREEZE_RE.findall(log)]
    silences = [float(m) for m in _SILENCE_RE.findall(log)]
    if duration:
        freeze_starts = [float(m) for m in _FREEZE_START_RE.findall(log)]
        if len(freeze_starts) > len(freezes):
            freezes.append(max(0.0, duration - freeze_starts[-1]))
        silence_starts = [float(m) for m in _SILENCE_START_RE.findall(log)]
        if len(silence_starts) > len(silences):
            silences.append(max(0.0, duration - silence_starts[-1]))
    spike = luma_spike([float(m) for m in _YAVG_RE.findall(log)], flicker_min_jump)
    return black, (max(freezes) if freezes else 0.0), sum(silences), spike


def _broadcast_qc(
    video_path: Path, *, with_audio: bool, duration: float | None
) -> tuple[float, float, float, float] | None:
    """Scan every frame (not samples) with ffmpeg black/freeze/silence detectors."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-loglevel",
        "info",
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-vf",
        "blackdetect=d=0.3:pic_th=0.98,freezedetect=n=0.001:d=1.0,signalstats,"
        "metadata=mode=print:key=lavfi.signalstats.YAVG",
    ]
    if with_audio:
        cmd += ["-map", "0:a:0", "-af", "silencedetect=noise=-50dB:d=0.5"]
    cmd += ["-f", "null", "-"]
    try:
        proc = subprocess.run(cmd, check=True, timeout=60, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except Exception:
        return None
    log = proc.stderr.decode("utf-8", "replace") + "\n" + proc.stdout.decode("utf-8", "replace")
    return parse_broadcast_qc(log, duration)


def _extract_sample_frames(video_path: Path, max_frames: int = 6) -> list[Image.Image]:
    """Decode sampled RGB24 frames via ffmpeg pipe in memory without PNG disk I/O."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        "fps=2,scale='min(256,iw)':-2",
        "-frames:v",
        str(max_frames),
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, check=True, timeout=20, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except Exception:
        return []
    data = proc.stdout
    images: list[Image.Image] = []
    pos = 0
    total = len(data)
    while pos < total and len(images) < max_frames:
        # Parse binary PPM (P6 <w> <h> <maxval>\n<rgb bytes>)
        if data[pos : pos + 2] != b"P6":
            break
        nl_count = 0
        header_end = pos
        tokens: list[bytes] = []
        cur = bytearray()
        while header_end < total:
            b = data[header_end]
            header_end += 1
            if b == ord("#"):
                while header_end < total and data[header_end] != 10:
                    header_end += 1
                continue
            if b in (9, 10, 13, 32):
                if cur:
                    tokens.append(bytes(cur))
                    cur.clear()
                    if len(tokens) == 4:
                        nl_count = 1
                        break
            else:
                cur.append(b)
        if nl_count != 1 or len(tokens) != 4:
            break
        try:
            w, h, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
        except ValueError:
            break
        if w <= 0 or h <= 0 or maxval != 255:
            break
        frame_bytes = w * h * 3
        if header_end + frame_bytes > total:
            break
        raw = data[header_end : header_end + frame_bytes]
        images.append(Image.frombytes("RGB", (w, h), raw))
        pos = header_end + frame_bytes
    return images


def evaluate_video_quality(
    video_bytes: bytes,
    *,
    task: str,
    expected_duration: float | None = None,
    portrait_bytes: bytes | None = None,
    min_frame_stddev: float = 6.0,
    min_motion_diff: float = 0.25,
    max_first_frame_diff: float = 95.0,
    max_black_seconds: float = 0.5,
    max_freeze_ratio: float = 0.4,
    min_freeze_seconds: float = 1.5,
    max_silence_ratio: float = 0.8,
    flicker_min_jump: float = 25.0,
) -> QualityReport:
    """Run deterministic container, audio, visual, and temporal quality gates."""
    if not video_bytes or len(video_bytes) < 1024:
        return QualityReport(
            passed=False,
            score=0.0,
            reasons=("empty_or_truncated_output",),
            duration=None,
            has_video=False,
            has_audio=False,
            frame_count=0,
            min_stddev=0.0,
            max_motion_diff=0.0,
            first_frame_luma_diff=None,
        )

    reasons: list[str] = []
    with tempfile.TemporaryDirectory(prefix="vidu-qgate-") as tmp:
        tmp_dir = Path(tmp)
        vid_path = tmp_dir / "candidate.mp4"
        vid_path.write_bytes(video_bytes)

        info = _ffprobe_info(vid_path)
        if info is None:
            return QualityReport(
                passed=False,
                score=0.0,
                reasons=("undecodable_mp4",),
                duration=None,
                has_video=False,
                has_audio=False,
                frame_count=0,
                min_stddev=0.0,
                max_motion_diff=0.0,
                first_frame_luma_diff=None,
            )

        streams = info.get("streams", [])
        fmt = info.get("format", {})
        video_streams = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"]
        audio_streams = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"]
        has_video = bool(video_streams)
        has_audio = bool(audio_streams)

        duration: float | None = None
        try:
            if fmt.get("duration") is not None:
                duration = float(fmt["duration"])
        except (TypeError, ValueError):
            duration = None

        if not has_video:
            reasons.append("missing_video_stream")
        else:
            w = int(video_streams[0].get("width") or 0)
            h = int(video_streams[0].get("height") or 0)
            if w < 64 or h < 64:
                reasons.append("invalid_video_dimensions")

        if task == "avatar" and not has_audio:
            reasons.append("missing_audio_stream")

        if duration is None or duration <= 0.2:
            reasons.append("invalid_duration")
        elif expected_duration is not None and expected_duration > 0:
            if duration < expected_duration * 0.7 or duration > expected_duration * 1.5 + 0.6:
                reasons.append(f"duration_mismatch({duration:.2f}s_vs_{expected_duration:.2f}s)")

        frames = _extract_sample_frames(vid_path, max_frames=6) if has_video else []
        if not frames:
            reasons.append("no_decodable_frames")
            return QualityReport(
                passed=False,
                score=0.05,
                reasons=tuple(reasons),
                duration=duration,
                has_video=has_video,
                has_audio=has_audio,
                frame_count=0,
                min_stddev=0.0,
                max_motion_diff=0.0,
                first_frame_luma_diff=None,
            )

        stddevs: list[float] = []
        means: list[float] = []
        for frame in frames:
            gray = frame.convert("L")
            stat = ImageStat.Stat(gray)
            stddevs.append(float(stat.stddev[0]))
            means.append(float(stat.mean[0]))

        min_std = min(stddevs)
        max_std = max(stddevs)
        if min_std < min_frame_stddev:
            reasons.append(f"collapsed_frame(min_std={min_std:.1f})")
        if min(means) < 4.0 or max(means) > 251.0:
            reasons.append("extreme_brightness_clipping")
        if max_std > 12.0 and min_std < max_std * 0.18:
            reasons.append("mid_video_collapse")

        motion_diffs: list[float] = []
        for idx in range(len(frames) - 1):
            diff_img = ImageChops.difference(frames[idx].convert("L"), frames[idx + 1].convert("L"))
            motion_diffs.append(float(ImageStat.Stat(diff_img).mean[0]))
        max_motion = max(motion_diffs) if motion_diffs else 0.0
        if len(frames) >= 2 and max_motion < min_motion_diff:
            reasons.append(f"frozen_video(max_diff={max_motion:.2f})")

        first_frame_luma_diff: float | None = None
        max_subject_diff: float | None = None
        if task == "avatar" and portrait_bytes:
            try:
                with Image.open(io.BytesIO(portrait_bytes)) as src_img:
                    src_gray = src_img.convert("RGB").resize(frames[0].size, Image.Resampling.BILINEAR).convert("L")
                subject_diffs = [
                    float(ImageStat.Stat(ImageChops.difference(src_gray, f.convert("L"))).mean[0])
                    for f in frames
                    if f.size == src_gray.size
                ]
                if subject_diffs:
                    first_frame_luma_diff = subject_diffs[0]
                    max_subject_diff = max(subject_diffs)
                    if first_frame_luma_diff > max_first_frame_diff:
                        reasons.append(f"first_frame_drift(diff={first_frame_luma_diff:.1f})")
                    elif max_subject_diff > max_first_frame_diff:
                        reasons.append(f"subject_drift(max_diff={max_subject_diff:.1f})")
            except Exception:
                pass

        black_seconds = 0.0
        max_freeze = 0.0
        silence_ratio: float | None = None
        qc = _broadcast_qc(vid_path, with_audio=task == "avatar" and has_audio, duration=duration)
        if qc is None:
            reasons.append("broadcast_qc_failed")
        else:
            black_seconds, max_freeze, silence_seconds, luma_pop = qc
            # Avatar is one continuous shot; a per-frame luma pop that immediately reverts is
            # flicker. Editing may keep source cuts/flashes, so it is excluded.
            if task == "avatar" and luma_pop >= flicker_min_jump:
                reasons.append(f"temporal_flicker(luma_jump={luma_pop:.1f})")
            if black_seconds >= max_black_seconds:
                reasons.append(f"black_segment({black_seconds:.2f}s)")
            if duration and max_freeze >= max(min_freeze_seconds, max_freeze_ratio * duration):
                reasons.append(f"frozen_segment({max_freeze:.2f}s)")
            if task == "avatar" and has_audio and duration:
                silence_ratio = min(1.0, silence_seconds / duration)
                if silence_ratio >= max_silence_ratio:
                    reasons.append(f"silent_audio(ratio={silence_ratio:.2f})")

    # Compute a continuous [0.0, 1.0] quality score for best-effort selection
    score = 1.0
    score -= 0.25 * len(reasons)
    if min_std < min_frame_stddev:
        score -= 0.2
    if len(frames) >= 2 and max_motion < min_motion_diff:
        score -= 0.2
    score = max(0.0, min(1.0, score))

    return QualityReport(
        passed=len(reasons) == 0,
        score=score,
        reasons=tuple(reasons),
        duration=duration,
        has_video=has_video,
        has_audio=has_audio,
        frame_count=len(frames),
        min_stddev=min_std,
        max_motion_diff=max_motion,
        first_frame_luma_diff=first_frame_luma_diff,
        max_subject_diff=max_subject_diff,
        black_seconds=black_seconds,
        max_freeze_seconds=max_freeze,
        silence_ratio=silence_ratio,
    )


def extract_vlm_keyframes(
    video_bytes: bytes,
    *,
    duration: float | None = None,
    max_side: int = 512,
) -> list[str]:
    """Extract up to 3 representative keyframes (start/mid/end) as compact JPEG data URLs."""
    if not video_bytes:
        return []
    dur = float(duration) if duration and duration > 0.2 else 3.0
    timestamps = [0.1, max(0.2, dur * 0.5), max(0.3, dur - 0.2)]
    urls: list[str] = []
    with tempfile.TemporaryDirectory(prefix="vidu-vlm-kf-") as tmpdir:
        vid_path = Path(tmpdir) / "cand.mp4"
        vid_path.write_bytes(video_bytes)
        for idx, ts in enumerate(timestamps):
            out_path = Path(tmpdir) / f"kf_{idx}.jpg"
            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(vid_path),
                "-frames:v",
                "1",
                "-q:v",
                "4",
                str(out_path),
            ]
            try:
                subprocess.run(cmd, check=True, timeout=15, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if out_path.is_file():
                    with Image.open(out_path) as img:
                        rgb = img.convert("RGB")
                        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                        buf = io.BytesIO()
                        rgb.save(buf, format="JPEG", quality=82)
                    urls.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"))
            except Exception:
                continue
    return urls


def parse_vlm_video_verdict(
    raw_text: str,
    *,
    min_score: int = 3,
) -> tuple[bool, tuple[str, ...], dict[str, int]] | None:
    """Parse external VLM video rubric JSON into (passed, reasons, scores)."""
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
    align = obj.get("prompt_alignment")
    subj = obj.get("subject_consistency")
    coher = obj.get("temporal_coherence")
    distort = obj.get("severe_distortion")
    if not all(isinstance(v, (int, float)) for v in (align, subj, coher)):
        return None
    align_i = max(1, min(5, int(round(float(align)))))
    subj_i = max(1, min(5, int(round(float(subj)))))
    coher_i = max(1, min(5, int(round(float(coher)))))
    reasons: list[str] = []
    if align_i < min_score:
        reasons.append(f"vlm_prompt_misaligned({align_i})")
    if subj_i < min_score:
        reasons.append(f"vlm_subject_drift({subj_i})")
    if coher_i < min_score:
        reasons.append(f"vlm_temporal_break({coher_i})")
    if distort is True:
        reasons.append("vlm_severe_distortion")
    return (
        not reasons,
        tuple(reasons),
        {"prompt_alignment": align_i, "subject_consistency": subj_i, "temporal_coherence": coher_i},
    )


def merge_vlm_video_verdict(
    base: QualityReport,
    verdict: tuple[bool, tuple[str, ...], dict[str, int]],
) -> QualityReport:
    """Merge L2 VLM video verdict into L0/L1 QualityReport."""
    vlm_ok, vlm_reasons, scores = verdict
    merged_reasons = tuple(dict.fromkeys(base.reasons + vlm_reasons))
    passed = base.passed and vlm_ok
    if passed:
        vlm_norm = (scores["prompt_alignment"] + scores["subject_consistency"] + scores["temporal_coherence"]) / 15.0
        score = round(min(1.0, 0.5 * base.score + 0.5 * vlm_norm), 3)
    else:
        score = min(base.score, max(0.15, 0.6 - 0.15 * len(merged_reasons)))
    return replace(base, passed=passed, score=score, reasons=merged_reasons)
