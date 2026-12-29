# SPDX-License-Identifier: Apache-2.0
"""Output quality gate for H2O Lightning 4B (/v1/systemone, /v1/decisions, BOX, chat & completions)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any

EXPECTED_MODEL = "h2o-lightning-4b"
PROB_SUM_TOL = 0.025


@dataclass(frozen=True)
class GateReport:
    passed: bool
    score: float
    reasons: tuple[str, ...]
    metrics: dict[str, float]
    retryable: bool = True

    def header_summary(self) -> str:
        parts = [f"score={self.score:.2f}"]
        for key in ("questions", "answers", "boxes", "chars", "rep_ratio"):
            if key in self.metrics:
                val = self.metrics[key]
                if key in ("questions", "answers", "boxes", "chars"):
                    parts.append(f"{key}={int(val)}")
                else:
                    parts.append(f"{key}={val:.2f}")
        return ";".join(parts)


def _is_prob(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val)) and -1e-6 <= float(val) <= 1.0 + 1e-6


def _check_prob_dist(values: list[Any], reasons: list[str], label: str) -> None:
    if not values:
        reasons.append(f"empty_probs:{label}")
        return
    nums: list[float] = []
    for v in values:
        if not _is_prob(v):
            reasons.append(f"invalid_prob:{label}")
            return
        nums.append(float(v))
    if abs(sum(nums) - 1.0) > PROB_SUM_TOL:
        reasons.append(f"unnormalized_probs:{label}")


def _check_box_answer(ans: dict[str, Any], reasons: list[str], label: str) -> None:
    conf = ans.get("confidence")
    present = ans.get("present")
    if not _is_prob(conf):
        reasons.append(f"invalid_box_confidence:{label}")
        return
    conf_f = float(conf)
    box = ans.get("box")
    if present is False:
        return
    if not isinstance(box, dict):
        reasons.append(f"missing_box:{label}")
        return
    coords = [box.get(k) for k in ("left", "top", "right", "bottom")]
    if any(type(v) not in (int, float) or not math.isfinite(float(v)) for v in coords):
        reasons.append(f"invalid_box_coords:{label}")
        return
    left, top, right, bottom = (float(v) for v in coords)
    if left < -1e-4 or top < -1e-4 or right > 1.0 + 1e-4 or bottom > 1.0 + 1e-4 or right <= left or bottom <= top:
        reasons.append(f"box_oob_or_inverted:{label}")
        return
    area = (right - left) * (bottom - top)
    if area >= 0.99 and conf_f < 0.05:
        reasons.append(f"degenerate_full_box:{label}")
    elif area < 1e-4:
        reasons.append(f"tiny_degenerate_box:{label}")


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


def evaluate_systemone_output(
    payload: dict[str, Any],
    *,
    request_payload: dict[str, Any],
) -> GateReport:
    """Validate /v1/systemone response (choice/noul/score probabilities & BOX geometry)."""
    reasons: list[str] = []
    metrics: dict[str, float] = {}
    has_box = False

    if payload.get("model") != EXPECTED_MODEL:
        reasons.append("model_mismatch")
    if not isinstance(payload.get("usage"), dict):
        reasons.append("missing_usage")

    req_questions = request_payload.get("questions")
    answers = payload.get("answers")
    if not isinstance(answers, dict):
        return GateReport(passed=False, score=0.1, reasons=("missing_answers",), metrics=metrics, retryable=False)

    if isinstance(req_questions, dict):
        metrics["questions"] = float(len(req_questions))
    metrics["answers"] = float(len(answers))

    box_count = 0
    if isinstance(req_questions, dict):
        for qname, qspec in req_questions.items():
            if qname not in answers or not isinstance(answers[qname], dict):
                reasons.append(f"missing_answer:{qname}")
                continue
            ans = answers[qname]
            qtype = qspec.get("type") if isinstance(qspec, dict) else None
            if qtype == "box" or ans.get("type") == "box":
                has_box = True
                box_count += 1
                _check_box_answer(ans, reasons, qname)
            elif qtype == "noul":
                if not _is_prob(ans.get("noul")):
                    reasons.append(f"invalid_noul:{qname}")
            elif qtype == "choice":
                if not isinstance(ans.get("choice"), str) or not ans["choice"]:
                    reasons.append(f"missing_choice:{qname}")
                probs = ans.get("probabilities")
                if isinstance(probs, dict):
                    _check_prob_dist(list(probs.values()), reasons, qname)
                elif isinstance(probs, list):
                    _check_prob_dist(probs, reasons, qname)
            elif qtype == "score":
                sc = ans.get("score")
                criteria = qspec.get("criteria") if isinstance(qspec, dict) else None
                hi = float(len(criteria) - 1) if isinstance(criteria, list) and len(criteria) >= 2 else 10.0
                if type(sc) not in (int, float) or not math.isfinite(float(sc)) or not (-1e-4 <= float(sc) <= hi + 1e-4):
                    reasons.append(f"invalid_score:{qname}")
                probs = ans.get("probabilities")
                if isinstance(probs, dict):
                    _check_prob_dist(list(probs.values()), reasons, qname)
                elif isinstance(probs, list):
                    _check_prob_dist(probs, reasons, qname)
    if box_count:
        metrics["boxes"] = float(box_count)

    dedup = tuple(dict.fromkeys(reasons))
    score = 1.0 if not dedup else max(0.15, 1.0 - 0.25 * len(dedup))
    return GateReport(passed=not dedup, score=score, reasons=dedup, metrics=metrics, retryable=has_box)


def evaluate_decisions_output(
    payload: dict[str, Any],
    *,
    request_payload: dict[str, Any],
) -> GateReport:
    """Validate /v1/decisions response (array-form answers with predicate/choice/score)."""
    reasons: list[str] = []
    metrics: dict[str, float] = {}

    if payload.get("model") != EXPECTED_MODEL:
        reasons.append("model_mismatch")
    if not isinstance(payload.get("usage"), dict):
        reasons.append("missing_usage")

    req_questions = request_payload.get("questions")
    answers = payload.get("answers")
    if not isinstance(answers, list):
        return GateReport(passed=False, score=0.1, reasons=("answers_not_list",), metrics=metrics, retryable=False)

    metrics["answers"] = float(len(answers))
    by_name = {a.get("name"): a for a in answers if isinstance(a, dict) and isinstance(a.get("name"), str)}
    if isinstance(req_questions, list):
        metrics["questions"] = float(len(req_questions))
        for q in req_questions:
            if not isinstance(q, dict):
                continue
            qname = q.get("name")
            qtype = q.get("type")
            if not isinstance(qname, str) or qname not in by_name:
                reasons.append(f"missing_answer:{qname}")
                continue
            ans = by_name[qname]
            if qtype == "predicate":
                if not _is_prob(ans.get("probability")):
                    reasons.append(f"invalid_predicate_prob:{qname}")
            elif qtype == "choice":
                if not isinstance(ans.get("choice"), str) or not ans["choice"]:
                    reasons.append(f"missing_choice:{qname}")
                probs = ans.get("probabilities")
                if isinstance(probs, list):
                    _check_prob_dist(probs, reasons, qname)
                elif isinstance(probs, dict):
                    _check_prob_dist(list(probs.values()), reasons, qname)
            elif qtype == "score":
                sc = ans.get("score")
                levels = q.get("levels")
                hi = float(len(levels) - 1) if isinstance(levels, list) and len(levels) >= 2 else 10.0
                if type(sc) not in (int, float) or not math.isfinite(float(sc)) or not (-1e-4 <= float(sc) <= hi + 1e-4):
                    reasons.append(f"invalid_score:{qname}")
                probs = ans.get("probabilities")
                if isinstance(probs, list):
                    _check_prob_dist(probs, reasons, qname)
                elif isinstance(probs, dict):
                    _check_prob_dist(list(probs.values()), reasons, qname)

    dedup = tuple(dict.fromkeys(reasons))
    score = 1.0 if not dedup else max(0.15, 1.0 - 0.25 * len(dedup))
    return GateReport(passed=not dedup, score=score, reasons=dedup, metrics=metrics, retryable=False)


def evaluate_text_output(
    payload: dict[str, Any],
    *,
    is_completions: bool,
) -> GateReport:
    """Validate H2O /v1/chat/completions or /v1/completions response."""
    reasons: list[str] = []
    metrics: dict[str, float] = {}

    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return GateReport(passed=False, score=0.0, reasons=("missing_choices",), metrics=metrics, retryable=True)
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    if finish_reason != "stop":
        reasons.append(f"finish_{finish_reason or 'unknown'}")

    if is_completions:
        content = choice.get("text")
    else:
        msg = choice.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
    if not isinstance(content, str) or not content.strip():
        reasons.append("empty_output")
        stripped = ""
    else:
        stripped = content.strip()
    metrics["chars"] = float(len(stripped))

    rep = repetition_loop_ratio(stripped)
    metrics["rep_ratio"] = rep
    if rep >= 0.45:
        reasons.append("repetition_loop")

    dedup = tuple(dict.fromkeys(reasons))
    score = 1.0 if not dedup else 0.15
    return GateReport(passed=not dedup, score=score, reasons=dedup, metrics=metrics, retryable=True)
