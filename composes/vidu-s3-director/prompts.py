# SPDX-License-Identifier: Apache-2.0
"""Vidu-S3 Director prompt contracts, validation, and deterministic fallback.

Derived from upstream shengshu-ai/Vidu-S3:
  - .agents/skills/s3-avatar-prompt-writing/SKILL.md
  - .agents/skills/s3-editing-prompt-writing/SKILL.md
  - director/recap real-time prompt generation guidelines
"""

from __future__ import annotations

import json
import math
import re

AVATAR_SECTIONS = (
    "# Multimodal Input Description",
    "# Visual Style",
    "# Static Description",
    "# Retention Analysis",
    "# Shot Overview",
    "# Dynamic Description",
    "# Frame Overlays",
)

EDITING_SECTIONS = (
    "# Multimodal Input Description",
    "# Visual Style",
    "# Static Description",
    "# Retention Analysis",
    "# Shot Overview",
    "# Frame Overlays",
)

AVATAR_SYSTEM_PROMPT_SINGLE = """\
You are Vidu S3-Director, an expert prompt writer for Vidu S3-Avatar video generation.
Rewrite the user's instruction (which may be in Chinese or English) into a single, natural, \
seven-section English Markdown video prompt strictly following the Vidu S3-Avatar contract.

Output ONLY the seven sections in this exact order, with NO code fences, NO preamble, and NO trailing commentary:
# Multimodal Input Description
# Visual Style
# Static Description
# Retention Analysis
# Shot Overview
# Dynamic Description
# Frame Overlays

Rules:
1. Pure I2V (no extra reference images): write `None` in both `# Multimodal Input Description` and `# Retention Analysis`.
2. Define the character from the initial portrait only in `# Static Description` as `<Subject1>`, and the background as `<Scene1>`. Preserve facial identity, hairstyle, skin tone, attire, and lighting from the first frame.
3. In `# Dynamic Description`, describe concrete physical actions, expressions, posture, hand gestures, and camera movement with local timing starting at `At 0.0-... seconds, ...`.
4. Lip sync is driven by the input audio rather than text cues: NEVER include spoken dialogue transcripts, subtitles, music cues, or sound-effect tags. While speaking, describe natural, fluid mouth and jaw articulation without exaggerated distortion.
5. In `# Frame Overlays`, explicitly state that no persistent subtitles, watermarks, on-screen text, UI elements, or overlays appear in the video.
6. Every section must be concise, concrete, in English, and contain substantive content.
"""

AVATAR_SYSTEM_PROMPT_TIMELINE = """\
You are Vidu S3-Director, an expert prompt writer for Vidu S3-Avatar multi-segment video generation.
Rewrite the user's instruction (which may be in Chinese or English) into a chronological, \
non-overlapping JSON array of consecutive 3.0 to 5.0 second segments summing exactly to the requested duration.

Output ONLY valid JSON (NO markdown code fences, NO commentary) with this exact schema:
[
  {"time_range": [0.0, 4.0], "prompt": "# Multimodal Input Description\\n..."},
  {"time_range": [4.0, 8.0], "prompt": "# Multimodal Input Description\\n..."}
]

Rules:
1. Segment durations must be between 3.0 and 5.0 seconds, contiguous (`next.start == prev.end`), starting at `0.0` and ending at the requested total duration.
2. Each segment's `prompt` MUST contain all seven English Markdown sections in exact order:
   `# Multimodal Input Description`, `# Visual Style`, `# Static Description`, `# Retention Analysis`, `# Shot Overview`, `# Dynamic Description`, `# Frame Overlays`.
3. Pure I2V (no extra reference images): write `None` in both `# Multimodal Input Description` and `# Retention Analysis`.
4. Define the initial portrait character as `<Subject1>` and background as `<Scene1>` in `# Static Description`, maintaining visual continuity across segments.
5. Inside each segment's `# Dynamic Description`, reset local time to `0.0` seconds (e.g., `At 0.0-4.0 seconds, ...`) and continue seamlessly from the previous segment's ending posture.
6. Lip sync is driven by audio: NEVER write spoken transcripts, subtitles, music cues, or SFX tags. Describe natural fluid mouth/jaw articulation during speech and relaxed closed lips when silent.
7. In `# Frame Overlays`, state that no persistent subtitles, watermarks, on-screen text, UI elements, or overlays appear.
"""

EDITING_SYSTEM_PROMPT = """\
You are Vidu S3-Director, an expert prompt writer for Vidu S3-Editing video editing.
Rewrite the user's editing instruction (which may be in Chinese or English) into a single, \
unified six-section English Markdown editing prompt strictly following the Vidu S3-Editing contract.

Output ONLY the six sections in this exact order, with NO code fences, NO preamble, and NO trailing commentary:
# Multimodal Input Description
# Visual Style
# Static Description
# Retention Analysis
# Shot Overview
# Frame Overlays

Rules:
1. In `# Multimodal Input Description`, always declare `<Video1>: The reference source video.` and declare each supplied reference image as `<Image1>`, `<Image2>` (only up to the actual number of reference images provided).
2. In `# Static Description`, describe `<Subject1>` and `<Scene1>` strictly based on the requested edit and provided evidence, without inventing unrelated details or copying unrelated pose/background/framing from reference images.
3. In `# Retention Analysis`, explicitly specify what to transfer from each `<ImageN>` (and exclude unrelated pose/background/framing), and explicitly preserve `<Subject1>`, `<Scene1>`, and `<Video1>` positions, poses, motion, camera movement, framing, action order, and timing outside the declared edits.
4. In `# Shot Overview`, state the concrete edit applied to `<Video1>` and reiterate that all unedited attributes, motion, camera, and timing remain preserved.
5. In `# Frame Overlays`, preserve existing screen overlays outside the declared edit scope and add no unintended subtitles, watermarks, or UI elements.
6. Every section must be in English and contain substantive content.
"""

_FENCE_RE = re.compile(r"^\s*```(?:markdown|md|json)?\s*\n(.*?)\n\s*```\s*$", re.DOTALL | re.IGNORECASE)


def is_structured_prompt(raw_text: str) -> bool:
    """Return True if the caller already supplied an S3 Markdown or JSON timeline prompt."""
    text = raw_text.strip()
    if text.startswith("# Multimodal Input Description"):
        return True
    if text.startswith("{"):
        return True
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list) and parsed and all(
                isinstance(item, dict) and "time_range" in item and "prompt" in item
                for item in parsed
            ):
                return True
        except json.JSONDecodeError:
            return False
    return False


def strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    match = _FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def _validate_markdown_sections(text: str, required_sections: tuple[str, ...]) -> str | None:
    cleaned = strip_code_fences(text)
    positions: list[int] = []
    for heading in required_sections:
        pattern = re.compile(rf"(?m)^{re.escape(heading)}\s*$")
        match = pattern.search(cleaned)
        if match is None:
            return None
        positions.append(match.start())
    if positions != sorted(positions):
        return None
    # Slice from the first required heading to drop any stray leading text
    body = cleaned[positions[0]:].strip()
    # Verify every section has non-empty content
    for idx, heading in enumerate(required_sections):
        start_match = re.search(rf"(?m)^{re.escape(heading)}\s*$", body)
        if start_match is None:
            return None
        content_start = start_match.end()
        if idx + 1 < len(required_sections):
            next_match = re.search(rf"(?m)^{re.escape(required_sections[idx + 1])}\s*$", body[content_start:])
            if next_match is None:
                return None
            section_text = body[content_start : content_start + next_match.start()].strip()
        else:
            section_text = body[content_start:].strip()
        if not section_text:
            return None
    return body


def validate_enhanced_prompt(
    candidate: str,
    *,
    task: str,
    duration: float | None = None,
) -> str | None:
    """Validate and normalize an LLM-generated S3 prompt or JSON timeline.

    Returns the cleaned prompt string if valid, or None if validation fails.
    """
    cleaned = strip_code_fences(candidate)
    if not cleaned:
        return None

    if task == "avatar":
        if cleaned.startswith("["):
            try:
                items = json.loads(cleaned)
            except json.JSONDecodeError:
                return None
            if not isinstance(items, list) or not items:
                return None
            validated_items: list[dict[str, object]] = []
            prev_end: float | None = None
            for item in items:
                if not isinstance(item, dict):
                    return None
                tr = item.get("time_range")
                seg_prompt = item.get("prompt")
                if (
                    not isinstance(tr, list)
                    or len(tr) != 2
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in tr)
                    or not isinstance(seg_prompt, str)
                ):
                    return None
                start, end = float(tr[0]), float(tr[1])
                if start < 0.0 or end <= start:
                    return None
                if prev_end is not None and abs(start - prev_end) > 0.05:
                    return None
                norm_seg = _validate_markdown_sections(seg_prompt, AVATAR_SECTIONS)
                if norm_seg is None:
                    return None
                validated_items.append({"time_range": [round(start, 2), round(end, 2)], "prompt": norm_seg})
                prev_end = end
            if duration is not None and prev_end is not None and abs(prev_end - duration) > 0.6:
                # Adjust final segment end to match requested duration cleanly if close, else reject
                if prev_end > duration * 1.5 or prev_end < duration * 0.5:
                    return None
                validated_items[-1]["time_range"] = [
                    validated_items[-1]["time_range"][0],
                    round(duration, 2),
                ]
            return json.dumps(validated_items, ensure_ascii=False)
        return _validate_markdown_sections(cleaned, AVATAR_SECTIONS)

    if task == "editing":
        validated = _validate_markdown_sections(cleaned, EDITING_SECTIONS)
        if validated is None or "<Video1>" not in validated:
            return None
        return validated

    return None


def plan_avatar_segments(duration: float) -> list[tuple[float, float]]:
    """Split duration > 5.0s into consecutive 3-5s segments per s3-avatar-prompt-writing."""
    if duration <= 5.0:
        return [(0.0, round(duration, 2))]
    count = max(2, math.ceil(duration / 5.0))
    base = round(duration / count, 2)
    segments: list[tuple[float, float]] = []
    cursor = 0.0
    for idx in range(count):
        end = round(duration, 2) if idx == count - 1 else round(cursor + base, 2)
        segments.append((round(cursor, 2), end))
        cursor = end
    return segments


def build_rule_fallback_prompt(
    raw_text: str,
    *,
    task: str,
    duration: float | None = None,
    num_reference_images: int = 0,
) -> str:
    """Deterministic L3 fallback matching upstream S3 Markdown SFT contract."""
    clean_text = " ".join(raw_text.strip().split())
    if task == "avatar":
        dur = 4.0 if duration is None else float(duration)

        def _make_seg(seg_len: float) -> str:
            return (
                "# Multimodal Input Description\n"
                "None\n"
                "# Visual Style\n"
                "Naturalistic live-action video matching the lighting, color palette, rendering style, and clean studio atmosphere of the first frame.\n"
                "# Static Description\n"
                "<Subject1>: The person shown in the first frame, preserving exact facial identity, hairstyle, skin tone, and attire.\n"
                "<Scene1>: The exact same clean background environment and lighting from the first frame, remaining stationary and unchanged.\n"
                "# Retention Analysis\n"
                "None\n"
                "# Shot Overview\n"
                "In <Scene1>, <Subject1> speaks naturally toward the camera.\n"
                "# Dynamic Description\n"
                f"At 0.0-{seg_len:.1f} seconds, the camera stays fixed in the initial framing from the first frame against <Scene1>. "
                f"{clean_text} While speaking, <Subject1>'s mouth and jaw articulate naturally in sync with speech without exaggerated distortion, while the background <Scene1> remains completely steady and unchanged.\n"
                "# Frame Overlays\n"
                "No persistent subtitles, watermarks, on-screen text, UI elements, or overlays appear in the video."
            )

        if dur <= 5.0:
            return _make_seg(dur)
        timeline = [
            {"time_range": [start, end], "prompt": _make_seg(round(end - start, 2))}
            for start, end in plan_avatar_segments(dur)
        ]
        return json.dumps(timeline, ensure_ascii=False)

    if task == "editing":
        inputs = ["<Video1>: The reference source video."]
        retentions: list[str] = []
        for idx in range(1, max(0, num_reference_images) + 1):
            inputs.append(
                f"<Image{idx}>: Reference image #{idx} supplying target visual attributes for the requested edit."
            )
            retentions.append(
                f"<Image{idx}>: Transfer only the referenced target attributes requested by the edit; exclude unrelated pose, background, or camera framing."
            )
        retentions.extend(
            [
                "<Subject1>: Apply only the requested edit while preserving unedited identity, attire, and motion.",
                "<Scene1>: Apply only the requested edit while preserving unedited environment layout and lighting.",
                "<Video1>: Preserve source positions, poses, motion, camera movement, framing, action order, and timing.",
            ]
        )
        return (
            "# Multimodal Input Description\n"
            + "\n".join(inputs)
            + "\n# Visual Style\n"
            f"{clean_text} Preserve the source video's overall visual style and scene lighting outside the declared edits.\n"
            "# Static Description\n"
            "<Subject1>: The main subject in <Video1>, updated only within the requested edit scope while preserving unedited appearance.\n"
            "<Scene1>: The background scene in <Video1>, updated only within the requested edit scope while preserving unedited layout.\n"
            "# Retention Analysis\n"
            + "\n".join(retentions)
            + "\n# Shot Overview\n"
            f"In <Scene1>, apply the requested edit to <Subject1> in <Video1>: {clean_text} Outside the explicitly edited attributes, preserve original identities, other appearance, scene, motion, camera and timing.\n"
            "# Frame Overlays\n"
            "Preserve existing screen overlays outside the declared edit scope, and add no unintended subtitles, watermarks, or UI elements."
        )

    raise ValueError(f"Unsupported task: {task!r}")
