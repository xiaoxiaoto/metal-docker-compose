# SPDX-License-Identifier: Apache-2.0
"""Pre-gate input hygiene and post-gate reasoning/tool-call/JSON/anti-repetition checks for MiniCPM5-15B-A2.5B."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import re
from typing import Any

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]")


@dataclass(frozen=True)
class GateReport:
    passed: bool
    score: float
    reasons: tuple[str, ...]
    metrics: dict[str, float]

    def header_summary(self) -> str:
        parts = [f"score={self.score:.2f}"]
        for key in ("chars", "reasoning_chars", "tool_calls", "rep_ratio"):
            if key in self.metrics:
                val = self.metrics[key]
                if key in ("chars", "reasoning_chars", "tool_calls"):
                    parts.append(f"{key}={int(val)}")
                else:
                    parts.append(f"{key}={val:.2f}")
        return ";".join(parts)


def clean_text(text: str) -> tuple[str, bool]:
    cleaned = _CONTROL_RE.sub("", text or "")
    return cleaned, cleaned != (text or "")


def repetition_loop_ratio(text: str) -> float:
    """Detect severe line-level or n-gram repetition loops in LLM completions."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 10]
    line_rep = 0.0
    if len(lines) >= 6:
        top_cnt = Counter(lines).most_common(1)[0][1]
        if top_cnt >= 4:
            line_rep = top_cnt / float(len(lines))

    compact = re.sub(r"\s+", "", text)
    ngram_rep = 0.0
    if len(compact) >= 80:
        for n in (10, 16, 24):
            if len(compact) < n * 4:
                continue
            grams = [compact[i : i + n] for i in range(0, len(compact) - n + 1)]
            top_cnt = Counter(grams).most_common(1)[0][1]
            if top_cnt >= 5:
                ngram_rep = max(ngram_rep, (top_cnt * n) / float(len(compact)))
    return min(1.0, max(line_rep, ngram_rep))


def _allowed_tool_names(request_payload: dict[str, Any]) -> set[str] | None:
    tools = request_payload.get("tools")
    if not isinstance(tools, list) or not tools:
        return None
    names: set[str] = set()
    for item in tools:
        if isinstance(item, dict):
            fn = item.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
                names.add(fn["name"].strip())
    return names or None


def _expected_json_contract(request_payload: dict[str, Any]) -> tuple[bool, set[str]]:
    rf = request_payload.get("response_format")
    if not isinstance(rf, dict):
        return False, set()
    rtype = rf.get("type")
    if rtype == "json_object":
        return True, set()
    if rtype == "json_schema":
        js = rf.get("json_schema")
        schema = js.get("schema") if isinstance(js, dict) else None
        req = schema.get("required") if isinstance(schema, dict) else None
        required_keys = {k for k in req if isinstance(k, str)} if isinstance(req, list) else set()
        return True, required_keys
    return False, set()


def evaluate_minicpm5_output(
    payload: dict[str, Any],
    *,
    request_payload: dict[str, Any],
    is_completions: bool = False,
    allow_length_truncation: bool = False,
) -> GateReport:
    """Validate MiniCPM5 chat.completion or text_completion output."""
    reasons: list[str] = []
    metrics: dict[str, float] = {}

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return GateReport(passed=False, score=0.0, reasons=("missing_choices",), metrics=metrics)
    choice = choices[0]
    finish_reason = choice.get("finish_reason")

    if is_completions:
        text = choice.get("text")
        if not isinstance(text, str):
            return GateReport(passed=False, score=0.0, reasons=("missing_text",), metrics=metrics)
        stripped = text.strip()
        metrics["chars"] = float(len(stripped))
        if finish_reason != "stop" and not (allow_length_truncation and finish_reason == "length"):
            reasons.append(f"finish_{finish_reason or 'unknown'}")
        if not stripped:
            reasons.append("empty_output")
        rep = repetition_loop_ratio(stripped)
        metrics["rep_ratio"] = rep
        if rep >= 0.45:
            reasons.append("repetition_loop")
        score = 0.15 if reasons else 1.0
        return GateReport(passed=not reasons, score=score, reasons=tuple(reasons), metrics=metrics)

    message = choice.get("message")
    if not isinstance(message, dict):
        return GateReport(passed=False, score=0.0, reasons=("missing_message",), metrics=metrics)

    content = message.get("content")
    reasoning = message.get("reasoning_content")
    tool_calls = message.get("tool_calls")

    content_str = content.strip() if isinstance(content, str) else ""
    reasoning_str = reasoning.strip() if isinstance(reasoning, str) else ""
    metrics["chars"] = float(len(content_str))
    metrics["reasoning_chars"] = float(len(reasoning_str))
    metrics["tool_calls"] = float(len(tool_calls)) if isinstance(tool_calls, list) else 0.0

    valid_finishes = {"stop", "tool_calls"}
    if allow_length_truncation:
        valid_finishes.add("length")
    if finish_reason not in valid_finishes:
        reasons.append(f"finish_{finish_reason or 'unknown'}")

    has_tools = isinstance(tool_calls, list) and len(tool_calls) > 0
    if not content_str and not has_tools:
        if reasoning_str:
            reasons.append("reasoning_exhausted")
        else:
            reasons.append("empty_output")

    # Detect leaked unclosed <think> tags in final answer content.
    if content_str and ("<think>" in content_str and "</think>" not in content_str):
        reasons.append("unclosed_think_tag")

    # Validate tool_calls schema & whitelist.
    if has_tools:
        allowed_tools = _allowed_tool_names(request_payload)
        for tc in tool_calls:
            if not isinstance(tc, dict):
                reasons.append("invalid_tool_call")
                break
            fn = tc.get("function")
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
                reasons.append("invalid_tool_call")
                break
            if allowed_tools is not None and fn["name"].strip() not in allowed_tools:
                reasons.append("unknown_tool_name")
                break
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args)
                    if not isinstance(parsed_args, dict):
                        reasons.append("invalid_tool_arguments")
                        break
                except Exception:
                    reasons.append("invalid_tool_arguments")
                    break
            elif not isinstance(raw_args, dict):
                reasons.append("invalid_tool_arguments")
                break

    # Validate JSON / json_schema contract when requested.
    need_json, required_keys = _expected_json_contract(request_payload)
    if need_json and content_str:
        try:
            parsed = json.loads(content_str)
            if not isinstance(parsed, dict):
                reasons.append("invalid_json_object")
            elif required_keys and not required_keys.issubset(parsed.keys()):
                reasons.append("missing_required_schema_keys")
        except Exception:
            reasons.append("invalid_json_output")

    rep_target = content_str if len(content_str) >= 80 else reasoning_str
    rep = repetition_loop_ratio(rep_target)
    metrics["rep_ratio"] = rep
    if rep >= 0.45:
        reasons.append("repetition_loop")

    dedup = tuple(dict.fromkeys(reasons))
    hard = {
        "missing_choices",
        "missing_message",
        "empty_output",
        "reasoning_exhausted",
        "repetition_loop",
        "invalid_tool_call",
        "unknown_tool_name",
        "invalid_tool_arguments",
        "invalid_json_output",
        "invalid_json_object",
        "missing_required_schema_keys",
    }
    if any(r in hard for r in dedup):
        score = 0.15
    else:
        score = max(0.25, 1.0 - 0.25 * len(dedup))
    return GateReport(passed=not dedup, score=score, reasons=dedup, metrics=metrics)
