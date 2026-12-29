#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline Conformal Risk Control (CRC) threshold calibrator for quality gate sidecars.

Implements finite-sample distribution-free Conformal Risk Control
(Angelopoulos et al., ICLR 2024, arXiv:2208.02814) over human-labeled golden
calibration datasets (JSONL) to select a gate threshold lambda_hat such that
expected escaped-defect risk E[L_{n+1}(lambda_hat)] <= alpha, while maximizing
coverage (pass rate).

Input JSONL format (one JSON object per line):
  {"score": 0.92, "defect": 0}
  {"metrics": {"utmos": 3.41, "cer": 0.04}, "defect": 0}
  {"metrics": {"utmos": 2.15, "cer": 0.28}, "defect": 1}

Usage:
  python3 -I runtime_mgmt/gate_calibrate.py \
    --input /path/to/golden.jsonl --metric utmos --direction ge --alpha 0.05
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any


def load_samples(path: Path, metric: str) -> list[tuple[float, float]]:
    """Load (metric_value, defect_loss) pairs from JSONL; defect in [0.0, 1.0]."""
    samples: list[tuple[float, float]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"第 {lineno} 行不是有效 JSON：{exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"第 {lineno} 行必须为 JSON 对象")

            val = obj.get(metric)
            if val is None and isinstance(obj.get("metrics"), dict):
                val = obj["metrics"].get(metric)
            if type(val) not in (int, float) or not math.isfinite(float(val)):
                raise ValueError(f"第 {lineno} 行缺少有限数值指标 '{metric}'")

            defect_raw = obj.get("defect")
            if isinstance(defect_raw, bool):
                defect = 1.0 if defect_raw else 0.0
            elif type(defect_raw) in (int, float) and 0.0 <= float(defect_raw) <= 1.0:
                defect = float(defect_raw)
            else:
                raise ValueError(f"第 {lineno} 行 'defect' 必须为布尔值或 [0, 1] 数值")
            samples.append((float(val), defect))
    if not samples:
        raise ValueError("校准集为空")
    return samples


def _passes(value: float, threshold: float, direction: str) -> bool:
    return value >= threshold if direction == "ge" else value <= threshold


def _evaluate_threshold(
    samples: list[tuple[float, float]],
    threshold: float,
    direction: str,
) -> dict[str, Any]:
    n = len(samples)
    accepted = 0
    escaped_loss_sum = 0.0
    good_total = 0
    good_rejected = 0
    defect_total = 0
    defect_caught = 0

    for val, defect in samples:
        ok = _passes(val, threshold, direction)
        if ok:
            accepted += 1
            escaped_loss_sum += defect
        if defect == 0.0:
            good_total += 1
            if not ok:
                good_rejected += 1
        elif defect > 0.0:
            defect_total += 1
            if not ok:
                defect_caught += 1

    # Angelopoulos et al. (2024) Theorem 1: R_hat_plus = (sum L_i(lambda) + B) / (n + 1), B = 1.
    crc_upper_risk = (escaped_loss_sum + 1.0) / float(n + 1)
    empirical_risk = escaped_loss_sum / float(n)
    coverage = accepted / float(n)
    conditional_defect_rate = (escaped_loss_sum / float(accepted)) if accepted > 0 else 0.0
    false_reject_rate = (good_rejected / float(good_total)) if good_total > 0 else 0.0
    defect_recall = (defect_caught / float(defect_total)) if defect_total > 0 else 1.0

    return {
        "threshold": threshold,
        "crc_upper_risk": round(crc_upper_risk, 6),
        "empirical_escaped_risk": round(empirical_risk, 6),
        "conditional_defect_rate": round(conditional_defect_rate, 6),
        "coverage": round(coverage, 4),
        "abstain_rate": round(1.0 - coverage, 4),
        "false_reject_rate": round(false_reject_rate, 4),
        "defect_recall": round(defect_recall, 4),
        "accepted": accepted,
        "total": n,
    }


def calibrate_crc(
    samples: list[tuple[float, float]],
    *,
    direction: str,
    alpha: float,
    curve_points: int = 9,
) -> dict[str, Any]:
    """Solve for the most permissive threshold satisfying CRC bound <= alpha."""
    if direction not in ("ge", "le"):
        raise ValueError("direction 必须为 'ge'（越大越好）或 'le'（越小越好）")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha 必须在 (0, 1) 范围内")

    n = len(samples)
    min_possible_bound = 1.0 / float(n + 1)
    unique_vals = sorted({val for val, _ in samples})

    # Candidate grid ordered from most permissive to strictest:
    # - direction='ge': lower threshold is more permissive; +inf rejects all.
    # - direction='le': higher threshold is more permissive; -inf rejects all.
    if direction == "ge":
        candidates = list(unique_vals) + [math.inf]
    else:
        candidates = list(reversed(unique_vals)) + [-math.inf]

    chosen: dict[str, Any] | None = None
    feasible = True
    if min_possible_bound > alpha:
        feasible = False
    else:
        for cand in candidates:
            stats = _evaluate_threshold(samples, cand, direction)
            if stats["crc_upper_risk"] <= alpha:
                chosen = stats
                break

    # Build a compact Risk-Coverage curve across quantiles of observed metric values.
    curve: list[dict[str, Any]] = []
    if unique_vals:
        idxs = sorted(
            {
                min(len(unique_vals) - 1, int(round(i * (len(unique_vals) - 1) / max(1, curve_points - 1))))
                for i in range(min(curve_points, len(unique_vals)))
            }
        )
        for idx in idxs:
            curve.append(_evaluate_threshold(samples, unique_vals[idx], direction))

    min_samples_needed = int(math.ceil((1.0 / alpha) - 1.0))
    return {
        "object": "conformal_risk_control_calibration",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "direction": direction,
        "target_alpha": alpha,
        "sample_count": n,
        "min_samples_for_alpha": min_samples_needed,
        "feasible": feasible and chosen is not None and math.isfinite(chosen["threshold"]),
        "recommended": (
            chosen
            if (chosen is not None and math.isfinite(chosen["threshold"]))
            else None
        ),
        "note": (
            "样本量不足以证明目标 alpha 风险界，请至少收集 min_samples_for_alpha 条独立人工标注样本。"
            if not feasible
            else (
                "在当前指标下无法以有限阈值满足目标 alpha，仅全拒答可行；说明该代理指标区分度不足，需补充更强 Verifier。"
                if chosen is None or not math.isfinite(chosen["threshold"])
                else "有限样本下保证新样本期望逃逸缺陷风险 E[L] <= target_alpha（前提：测试与校准样本可交换）。"
            )
        ),
        "risk_coverage_curve": curve,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="人工标注 JSONL 校准集路径")
    parser.add_argument("--metric", default="score", help="待标定指标名（默认 score）")
    parser.add_argument(
        "--direction",
        choices=("ge", "le"),
        default="ge",
        help="合格方向：ge 表示 >= 阈值通过（如 UTMOS/SSIM/score），le 表示 <= 阈值通过（如 CER/color_drift）",
    )
    parser.add_argument("--alpha", type=float, default=0.05, help="目标最大期望逃逸缺陷率 (0, 1)，默认 0.05")
    parser.add_argument("--model", default="", help="可选：标注所属模型 ID")
    parser.add_argument("--env-var", default="", help="可选：对应的门禁环境变量名（如 HIGGS_PODCAST_MIN_UTMOS）")
    parser.add_argument("--output", default="", help="可选：将标定报告写入 JSON 文件")
    args = parser.parse_args()

    try:
        samples = load_samples(Path(args.input).expanduser(), args.metric)
        result = calibrate_crc(samples, direction=args.direction, alpha=args.alpha)
        result["metric"] = args.metric
        if args.model:
            result["model"] = args.model
        if args.env_var and result["recommended"] is not None:
            result["env_override"] = f'{args.env_var}={result["recommended"]["threshold"]}'
        rendered = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            out_path = Path(args.output).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0 if result["feasible"] else 2
    except (OSError, ValueError) as exc:
        print(f"校准失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
