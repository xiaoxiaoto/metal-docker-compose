# SPDX-License-Identifier: Apache-2.0
"""Internalized video quality gate for Vidu-S3 Director sidecar.

Evaluates generated MP4 bytes using ffprobe + ffmpeg + Pillow (no GPU required):
  1. Container & stream integrity (valid MP4, video stream, expected duration,
     and required audio stream for Avatar).
  2. Visual frame health (rejects solid/black/white collapsed frames).
  3. Motion liveness (rejects completely frozen static videos).
  4. Avatar first-frame color/luminance consistency against the source portrait.
"""

from __future__ import annotations

from dataclasses import dataclass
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


def _extract_sample_frames(video_path: Path, out_dir: Path, max_frames: int = 6) -> list[Image.Image]:
    out_pattern = str(out_dir / "q_%02d.png")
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
        out_pattern,
    ]
    try:
        subprocess.run(cmd, check=True, timeout=20, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except Exception:
        return []
    images: list[Image.Image] = []
    for path in sorted(out_dir.glob("q_*.png"))[:max_frames]:
        try:
            with Image.open(path) as img:
                images.append(img.convert("RGB").copy())
        except Exception:
            continue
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

        frames = _extract_sample_frames(vid_path, tmp_dir, max_frames=6) if has_video else []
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
        if task == "avatar" and portrait_bytes:
            try:
                with Image.open(io.BytesIO(portrait_bytes)) as src_img:
                    src_resized = src_img.convert("RGB").resize(frames[0].size, Image.Resampling.BILINEAR)
                    diff0 = ImageChops.difference(src_resized.convert("L"), frames[0].convert("L"))
                    first_frame_luma_diff = float(ImageStat.Stat(diff0).mean[0])
                    if first_frame_luma_diff > max_first_frame_diff:
                        reasons.append(f"first_frame_drift(diff={first_frame_luma_diff:.1f})")
            except Exception:
                pass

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
    )
