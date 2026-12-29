# SPDX-License-Identifier: Apache-2.0
"""Transparent server-side MiniCPM5-15B-A2.5B pre-gate & reasoning/tool/JSON quality gate sidecar.

Flow:
  Nginx (@minicpm5) -> lifecycle proxy (127.0.0.1:9000)
    -> path_upstreams[/v1/chat/completions, /v1/completions] -> this sidecar (127.0.0.1:9021)
    -> MiniCPM5-15B-A2.5B main service (127.0.0.1:9010).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import logging
import os
import threading
import time
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
import httpx

import minicpm5_gate

logging.basicConfig(
    level=os.environ.get("MINICPM5_GATE_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [minicpm5-gate] %(message)s",
)
LOGGER = logging.getLogger("minicpm5_gate")

SELECTOR_HEADER = "X-Model-Lifecycle-Service"
MINICPM5_SERVICE = "minicpm5-15b-a2.5b"
HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
        "host",
    }
)
OPTION_KEYS = frozenset({"preprocess", "gate", "allow_length_truncation", "max_retries", "strict"})


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return default if not raw else raw in ("1", "true", "yes", "on")


def _env_float(name: str, default: float, minimum: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, min(maximum, int(raw)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    upstream_url: str
    preprocess: bool
    gate: bool
    allow_length_truncation: bool
    max_retries: int
    strict: bool
    retry_budget: float
    upstream_timeout: float

    @classmethod
    def from_env(cls) -> "Config":
        return cls(
            upstream_url=os.environ.get("MINICPM5_GATE_UPSTREAM_URL", "http://127.0.0.1:9010").rstrip("/"),
            preprocess=_env_bool("MINICPM5_GATE_PREPROCESS", True),
            gate=_env_bool("MINICPM5_GATE_QUALITY_GATE", True),
            allow_length_truncation=_env_bool("MINICPM5_GATE_ALLOW_LENGTH_TRUNCATION", False),
            max_retries=_env_int("MINICPM5_GATE_MAX_RETRIES", 2, 0, 4),
            strict=_env_bool("MINICPM5_GATE_STRICT", False),
            retry_budget=_env_float("MINICPM5_GATE_RETRY_BUDGET", 600.0, 30.0),
            upstream_timeout=_env_float("MINICPM5_GATE_UPSTREAM_TIMEOUT", 1740.0, 30.0),
        )


CFG = Config.from_env()
app = FastAPI(title="MiniCPM5-15B-A2.5B Quality Gate Sidecar")
_METRICS_LOCK = threading.Lock()
_METRICS: dict[str, Any] = {
    "total_requests": 0,
    "first_pass": 0,
    "healed": 0,
    "degraded": 0,
    "rejected": 0,
    "bypassed_stream": 0,
    "bypassed_disabled": 0,
    "reason_counts": Counter(),
    "gate_ms_total": 0.0,
}


def _record_metric(outcome: str, reasons: tuple[str, ...] = (), gate_ms: float = 0.0) -> None:
    with _METRICS_LOCK:
        _METRICS["total_requests"] += 1
        if outcome in _METRICS:
            _METRICS[outcome] += 1
        for r in reasons:
            _METRICS["reason_counts"][r] += 1
        _METRICS["gate_ms_total"] += gate_ms


def _clean_response_headers(headers: httpx.Headers) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_HEADERS}


def _parse_gate_options(raw_gate: Any) -> dict[str, Any]:
    opts = {
        "preprocess": CFG.preprocess,
        "gate": CFG.gate,
        "allow_length_truncation": CFG.allow_length_truncation,
        "max_retries": CFG.max_retries,
        "strict": CFG.strict,
    }
    if not isinstance(raw_gate, dict):
        return opts
    for key in OPTION_KEYS:
        if key not in raw_gate:
            continue
        val = raw_gate[key]
        if key in ("preprocess", "gate", "allow_length_truncation", "strict") and isinstance(val, bool):
            opts[key] = val
        elif key == "max_retries" and isinstance(val, int) and 0 <= val <= 4:
            opts[key] = val
    return opts


def _preprocess_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    notes: list[str] = []
    out = json.loads(json.dumps(payload))
    if isinstance(out.get("prompt"), str):
        cleaned, changed = minicpm5_gate.clean_text(out["prompt"])
        if changed:
            out["prompt"] = cleaned
            notes.append("prompt-cleaned")
    messages = out.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                cleaned, changed = minicpm5_gate.clean_text(content)
                if changed:
                    msg["content"] = cleaned
                    notes.append("message-cleaned")
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        cleaned, changed = minicpm5_gate.clean_text(part["text"])
                        if changed:
                            part["text"] = cleaned
                            notes.append("message-cleaned")
    return out, notes


def _apply_quality_headers(
    headers: dict[str, str],
    *,
    frontend_tag: str,
    gate_status: str,
    provenance: str,
    attempts: int,
    report: minicpm5_gate.GateReport | None,
) -> None:
    headers["X-MiniCPM5-Frontend"] = frontend_tag
    headers["X-MiniCPM5-Quality-Gate"] = gate_status
    headers["X-MiniCPM5-Quality-Attempts"] = str(attempts)
    headers["X-Quality-Gate"] = gate_status
    headers["X-Quality-Provenance"] = provenance
    headers["X-Quality-Attempts"] = str(attempts)
    if report is not None:
        headers["X-MiniCPM5-Quality-Score"] = report.header_summary()
        headers["X-Quality-Score"] = f"{report.score:.2f}"
        if report.reasons:
            reason_str = ",".join(report.reasons)
            headers["X-MiniCPM5-Quality-Reason"] = reason_str
            headers["X-Quality-Reason"] = reason_str


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "scope": "minicpm5-15b-a2.5b-gate",
        "upstream": CFG.upstream_url,
        "preprocess": CFG.preprocess,
        "quality_gate": CFG.gate,
        "default_strict": CFG.strict,
        "max_retries": CFG.max_retries,
    }


@app.get("/metrics")
async def metrics() -> dict[str, Any]:
    with _METRICS_LOCK:
        total = _METRICS["total_requests"]
        return {
            "object": "gate_metrics",
            "service": MINICPM5_SERVICE,
            "default_strict": CFG.strict,
            "total_requests": total,
            "first_pass": _METRICS["first_pass"],
            "healed": _METRICS["healed"],
            "degraded": _METRICS["degraded"],
            "rejected": _METRICS["rejected"],
            "bypassed_stream": _METRICS["bypassed_stream"],
            "bypassed_disabled": _METRICS["bypassed_disabled"],
            "first_pass_rate": round(_METRICS["first_pass"] / total, 4) if total else None,
            "avg_gate_ms": round(_METRICS["gate_ms_total"] / total, 2) if total else None,
            "reason_counts": dict(_METRICS["reason_counts"]),
        }


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy(full_path: str, request: Request) -> Response:
    path = f"/{full_path}"
    query = request.url.query
    forward_headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in HOP_HEADERS and k.lower() != SELECTOR_HEADER.lower()
    }

    if request.method != "POST" or path not in ("/v1/chat/completions", "/v1/completions"):
        body = await request.body()
        target = f"{CFG.upstream_url}{path}" + (f"?{query}" if query else "")
        async with httpx.AsyncClient(timeout=httpx.Timeout(CFG.upstream_timeout, connect=10.0)) as client:
            upstream_resp = await client.request(
                request.method, target, content=body, headers=forward_headers
            )
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            headers=_clean_response_headers(upstream_resp.headers),
        )

    raw_body = await request.body()
    try:
        payload = json.loads(raw_body)
    except Exception:
        return JSONResponse(status_code=400, content={"error": "请求体不是有效 JSON"})
    if not isinstance(payload, dict):
        return JSONResponse(status_code=400, content={"error": "请求体必须为 JSON 对象"})

    opts = _parse_gate_options(payload.pop("gate", None))
    frontend_notes: list[str] = []
    if opts["preprocess"]:
        payload, frontend_notes = _preprocess_payload(payload)
    frontend_tag = ",".join(dict.fromkeys(frontend_notes)) if frontend_notes else "passthrough"
    forward_headers["content-type"] = "application/json"

    # Zero-buffer pass-through for streaming SSE (preserves TTFT/TPOT benchmarks).
    if bool(payload.get("stream")):
        _record_metric("bypassed_stream")
        target = f"{CFG.upstream_url}{path}" + (f"?{query}" if query else "")
        client = httpx.AsyncClient(timeout=httpx.Timeout(CFG.upstream_timeout, connect=10.0))
        req = client.build_request("POST", target, content=json.dumps(payload).encode("utf-8"), headers=forward_headers)
        upstream_resp = await client.send(req, stream=True)
        resp_headers = _clean_response_headers(upstream_resp.headers)
        _apply_quality_headers(
            resp_headers,
            frontend_tag=frontend_tag,
            gate_status="bypassed-stream",
            provenance="unverified",
            attempts=1,
            report=None,
        )

        async def _iter_stream():
            try:
                async for chunk in upstream_resp.aiter_raw():
                    yield chunk
            finally:
                await upstream_resp.aclose()
                await client.aclose()

        return StreamingResponse(
            _iter_stream(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
        )

    is_completions = path == "/v1/completions"
    t_start = time.monotonic()
    max_attempts = 1 + (opts["max_retries"] if opts["gate"] else 0)
    best_resp: httpx.Response | None = None
    best_report: minicpm5_gate.GateReport | None = None
    last_reasons: tuple[str, ...] = ()
    attempts_done = 0
    gate_elapsed_ms = 0.0

    target = f"{CFG.upstream_url}{path}" + (f"?{query}" if query else "")
    async with httpx.AsyncClient(timeout=httpx.Timeout(CFG.upstream_timeout, connect=10.0)) as client:
        for attempt in range(max_attempts):
            if attempt > 0 and (time.monotonic() - t_start) >= CFG.retry_budget:
                break
            attempts_done = attempt + 1
            req_payload = json.loads(json.dumps(payload))
            if attempt > 0:
                base_temp = float(payload.get("temperature", 0.0) or 0.0)
                req_payload["temperature"] = min(0.7, round(base_temp + 0.15 * attempt, 2))
                base_rp = float(payload.get("repetition_penalty", 1.0) or 1.0)
                req_payload["repetition_penalty"] = min(1.3, round(base_rp + 0.08 * attempt, 2))
                if "reasoning_exhausted" in last_reasons or "finish_length" in last_reasons:
                    for tok_key in ("max_completion_tokens", "max_tokens"):
                        if isinstance(req_payload.get(tok_key), int) and req_payload[tok_key] < 4096:
                            req_payload[tok_key] = min(4096, int(round(req_payload[tok_key] * 1.5)))
                    if attempt == max_attempts - 1 and not is_completions:
                        kwargs = dict(req_payload.get("chat_template_kwargs") or {})
                        kwargs.setdefault("enable_thinking", False)
                        req_payload["chat_template_kwargs"] = kwargs

            upstream_resp = await client.post(
                target, content=json.dumps(req_payload).encode("utf-8"), headers=forward_headers
            )
            if upstream_resp.status_code != 200 or not opts["gate"]:
                if not opts["gate"]:
                    _record_metric("bypassed_disabled")
                resp_headers = _clean_response_headers(upstream_resp.headers)
                _apply_quality_headers(
                    resp_headers,
                    frontend_tag=frontend_tag,
                    gate_status="bypassed-disabled" if not opts["gate"] else "upstream-error",
                    provenance="unverified",
                    attempts=attempts_done,
                    report=None,
                )
                return Response(
                    content=upstream_resp.content,
                    status_code=upstream_resp.status_code,
                    headers=resp_headers,
                )

            t_gate0 = time.monotonic()
            try:
                body_json = upstream_resp.json()
                report = minicpm5_gate.evaluate_minicpm5_output(
                    body_json,
                    request_payload=req_payload,
                    is_completions=is_completions,
                    allow_length_truncation=opts["allow_length_truncation"],
                )
            except Exception as exc:
                LOGGER.warning("Failed to parse/evaluate MiniCPM5 response: %s", exc)
                report = minicpm5_gate.GateReport(
                    passed=False, score=0.0, reasons=("invalid_json_response",), metrics={}
                )
            gate_elapsed_ms += (time.monotonic() - t_gate0) * 1000.0
            last_reasons = report.reasons

            if best_report is None or report.score > best_report.score:
                best_resp = upstream_resp
                best_report = report

            if report.passed:
                status_tag = "pass" if attempts_done == 1 else "healed"
                _record_metric("first_pass" if attempts_done == 1 else "healed", gate_ms=gate_elapsed_ms)
                resp_headers = _clean_response_headers(upstream_resp.headers)
                _apply_quality_headers(
                    resp_headers,
                    frontend_tag=frontend_tag,
                    gate_status=status_tag,
                    provenance="verified-full",
                    attempts=attempts_done,
                    report=report,
                )
                return Response(content=upstream_resp.content, status_code=200, headers=resp_headers)

            LOGGER.info(
                "MiniCPM5 gate attempt %d/%d failed: reasons=%s score=%.2f",
                attempts_done,
                max_attempts,
                ",".join(report.reasons),
                report.score,
            )

    assert best_resp is not None and best_report is not None
    if opts["strict"]:
        _record_metric("rejected", reasons=best_report.reasons, gate_ms=gate_elapsed_ms)
        err_headers: dict[str, str] = {}
        _apply_quality_headers(
            err_headers,
            frontend_tag=frontend_tag,
            gate_status="rejected-strict",
            provenance="rejected",
            attempts=attempts_done,
            report=best_report,
        )
        return JSONResponse(
            status_code=502,
            headers=err_headers,
            content={
                "error": "MiniCPM5 输出未通过质量门禁（strict 模式拒绝返回）",
                "reasons": list(best_report.reasons),
                "score": best_report.score,
                "attempts": attempts_done,
                "metrics": best_report.metrics,
            },
        )

    _record_metric("degraded", reasons=best_report.reasons, gate_ms=gate_elapsed_ms)
    resp_headers = _clean_response_headers(best_resp.headers)
    _apply_quality_headers(
        resp_headers,
        frontend_tag=frontend_tag,
        gate_status="fail-best-effort",
        provenance="verified-degraded",
        attempts=attempts_done,
        report=best_report,
    )
    return Response(content=best_resp.content, status_code=best_resp.status_code, headers=resp_headers)
