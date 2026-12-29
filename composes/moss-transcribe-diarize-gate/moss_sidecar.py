# SPDX-License-Identifier: Apache-2.0
"""Transparent server-side MOSS-Transcribe-Diarize pre-gate, chunking & output quality gate sidecar.

Flow:
  Nginx (@moss) -> lifecycle proxy (127.0.0.1:9000)
    -> path_upstreams[/v1/audio/transcriptions] -> this sidecar (127.0.0.1:9018)
    -> MOSS main service (127.0.0.1:9005).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import os
import time
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
import httpx

import moss_gate

logging.basicConfig(
    level=os.environ.get("MOSS_GATE_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [moss-gate] %(message)s",
)
LOGGER = logging.getLogger("moss_gate")

SELECTOR_HEADER = "X-Model-Lifecycle-Service"
MOSS_SERVICE = "moss-transcribe-diarize"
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
OPTION_KEYS = frozenset({"preprocess", "gate", "chunk", "chunk_threshold_s", "max_retries", "strict"})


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
    chunk_enabled: bool
    chunk_threshold_s: float
    target_chunk_s: float
    max_retries: int
    strict: bool
    retry_budget: float
    upstream_timeout: float

    @classmethod
    def from_env(cls) -> Config:
        return cls(
            upstream_url=os.environ.get("MOSS_GATE_UPSTREAM_URL", "http://127.0.0.1:9005").rstrip("/"),
            preprocess=_env_bool("MOSS_GATE_PREPROCESS", True),
            gate=_env_bool("MOSS_GATE_QUALITY_GATE", True),
            chunk_enabled=_env_bool("MOSS_GATE_CHUNK", True),
            chunk_threshold_s=_env_float("MOSS_GATE_CHUNK_THRESHOLD_S", 90.0, 20.0),
            target_chunk_s=_env_float("MOSS_GATE_TARGET_CHUNK_S", 60.0, 15.0),
            max_retries=_env_int("MOSS_GATE_MAX_RETRIES", 2, 0, 4),
            strict=_env_bool("MOSS_GATE_STRICT", False),
            retry_budget=_env_float("MOSS_GATE_RETRY_BUDGET", 600.0, 30.0),
            upstream_timeout=_env_float("MOSS_GATE_UPSTREAM_TIMEOUT", 1740.0, 30.0),
        )


CONFIG = Config.from_env()
app = FastAPI(title="MOSS-Transcribe-Diarize Gate Sidecar", docs_url=None, redoc_url=None)


def _filter_headers(headers: Any) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_HEADERS}


def _error(status: int, message: str, kind: str = "invalid_request_error", **extra: Any) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, **extra}})


def _parse_options(raw: Any) -> dict[str, Any]:
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"gate 参数必须为合法 JSON 对象: {exc}") from exc
    if not isinstance(raw, dict) or set(raw) - OPTION_KEYS:
        raise ValueError(f"gate 选项必须是对象，且只能包含：{', '.join(sorted(OPTION_KEYS))}")
    for key in ("preprocess", "gate", "chunk", "strict"):
        if key in raw and not isinstance(raw[key], bool):
            raise ValueError(f"gate.{key} 必须是布尔值")
    if "max_retries" in raw and (type(raw["max_retries"]) is not int or not 0 <= raw["max_retries"] <= 4):
        raise ValueError("gate.max_retries 必须是 0..4 的整数")
    if "chunk_threshold_s" in raw:
        val = raw["chunk_threshold_s"]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) < 20.0:
            raise ValueError("gate.chunk_threshold_s 必须为 >= 20 的数值")
        raw["chunk_threshold_s"] = float(val)
    return raw


async def _proxy_raw(request: Request, body: bytes | None = None) -> Response:
    url = f"{CONFIG.upstream_url}{request.url.path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"
    client = httpx.AsyncClient(timeout=CONFIG.upstream_timeout)
    try:
        upstream = await client.send(
            client.build_request(
                request.method,
                url,
                headers=_filter_headers(request.headers),
                content=body if body is not None else await request.body(),
            ),
            stream=True,
        )
    except Exception as exc:
        await client.aclose()
        return _error(502, f"Upstream MOSS unreachable: {exc}", "proxy_error")

    async def _stream() -> Any:
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()

    return StreamingResponse(
        _stream(),
        status_code=upstream.status_code,
        headers=_filter_headers(upstream.headers),
        media_type=upstream.headers.get("content-type"),
    )


def _with_temperature(fields: list[tuple[str, str]], attempt: int) -> list[tuple[str, str]]:
    if attempt == 1:
        return fields
    base_temp = 0.0
    for k, v in fields:
        if k == "temperature":
            try:
                base_temp = float(v)
            except ValueError:
                base_temp = 0.0
            break
    new_temp = f"{min(0.5, base_temp + 0.2 * (attempt - 1)):.2f}"
    has_temp = any(k == "temperature" for k, _ in fields)
    out = [(k, new_temp if k == "temperature" else v) for k, v in fields]
    if not has_temp:
        out.append(("temperature", new_temp))
    return out


async def _transcribe_single_chunk(
    client: httpx.AsyncClient,
    url: str,
    fields: list[tuple[str, str]],
    wav_bytes: bytes,
    duration_s: float,
    active_ratio: float,
    expect_diarized: bool,
    *,
    gate_on: bool,
    max_attempts: int,
    started: float,
) -> tuple[int, bytes, dict[str, str], str | None, moss_gate.GateReport | None, int]:
    best: tuple[moss_gate.GateReport, bytes, dict[str, str], str | None, int] | None = None
    attempts = 0
    for attempt in range(1, max_attempts + 1):
        if attempt > 1 and time.monotonic() - started > CONFIG.retry_budget:
            break
        attempts = attempt
        attempt_fields = _with_temperature(fields, attempt)
        parts: list[tuple[str, Any]] = [(k, (None, v)) for k, v in attempt_fields]
        parts.append(("file", ("audio.wav", wav_bytes, "audio/wav")))
        upstream = await client.post(url, files=parts)
        resp_headers = _filter_headers(upstream.headers)
        ctype = upstream.headers.get("content-type")
        if upstream.status_code != 200:
            if best is not None:
                break
            return upstream.status_code, upstream.content, resp_headers, ctype, None, attempts
        if not gate_on:
            return 200, upstream.content, resp_headers, ctype, None, attempts
        try:
            data = json.loads(upstream.content)
        except Exception:
            report = moss_gate.GateReport(passed=False, score=0.0, reasons=("invalid_json",), metrics={"dur": duration_s})
        else:
            report = moss_gate.evaluate_transcription(
                data,
                duration_s=duration_s,
                active_ratio=active_ratio,
                expect_diarized=expect_diarized,
            )
        if best is None or report.score > best[0].score:
            best = (report, upstream.content, resp_headers, ctype, attempt)
        if report.passed:
            break
        LOGGER.warning(
            "chunk quality_gate=fail attempt=%d/%d reasons=%s %s",
            attempt,
            max_attempts,
            ",".join(report.reasons),
            report.header_summary(),
        )
    assert best is not None
    report, body, resp_headers, ctype, _ = best
    return 200, body, resp_headers, ctype, report, attempts


from collections import Counter as _TelemetryCounter
import threading as _telemetry_threading

_TELEMETRY_LOCK = _telemetry_threading.Lock()
_TELEMETRY: dict[str, Any] = {
    "total_requests": 0,
    "first_pass": 0,
    "healed": 0,
    "degraded": 0,
    "rejected": 0,
    "bypassed_stream": 0,
    "bypassed_disabled": 0,
    "reason_counts": _TelemetryCounter(),
}


def _classify_provenance(gate_val: str, status_code: int) -> tuple[str, str]:
    low = (gate_val or "").strip().lower()
    if low == "pass":
        return "verified-full", "first_pass"
    if low == "healed":
        return "verified-full", "healed"
    if low in ("fail-best-effort", "degraded"):
        return "verified-degraded", "degraded"
    if low.startswith("rejected") or status_code == 502:
        return "rejected", "rejected"
    if "stream" in low:
        return "unverified", "bypassed_stream"
    return "unverified", "bypassed_disabled"


@app.middleware("http")
async def _unified_quality_telemetry(request: Request, call_next):
    response = await call_next(request)
    if request.url.path in ("/health", "/metrics"):
        return response
    gate_val = response.headers.get("X-MOSS-Quality-Gate")
    if not gate_val:
        return response
    provenance, bucket = _classify_provenance(gate_val, response.status_code)
    response.headers.setdefault("X-Quality-Gate", gate_val)
    response.headers.setdefault("X-Quality-Provenance", provenance)
    for src, dst in (
        ("X-MOSS-Quality-Attempts", "X-Quality-Attempts"),
        ("X-MOSS-Quality-Score", "X-Quality-Score"),
        ("X-MOSS-Quality-Reason", "X-Quality-Reason"),
    ):
        val = response.headers.get(src)
        if val:
            response.headers.setdefault(dst, val)
    reason_raw = response.headers.get("X-MOSS-Quality-Reason", "")
    reasons = [r.strip() for r in reason_raw.split(",") if r.strip()]
    with _TELEMETRY_LOCK:
        _TELEMETRY["total_requests"] += 1
        _TELEMETRY[bucket] += 1
        for r in reasons:
            _TELEMETRY["reason_counts"][r] += 1
    return response


@app.get("/metrics")
async def metrics() -> dict[str, Any]:
    with _TELEMETRY_LOCK:
        total = _TELEMETRY["total_requests"]
        return {
            "object": "gate_metrics",
            "service": MOSS_SERVICE,
            "default_strict": CONFIG.strict,
            "total_requests": total,
            "first_pass": _TELEMETRY["first_pass"],
            "healed": _TELEMETRY["healed"],
            "degraded": _TELEMETRY["degraded"],
            "rejected": _TELEMETRY["rejected"],
            "bypassed_stream": _TELEMETRY["bypassed_stream"],
            "bypassed_disabled": _TELEMETRY["bypassed_disabled"],
            "first_pass_rate": round(_TELEMETRY["first_pass"] / total, 4) if total else None,
            "reason_counts": dict(_TELEMETRY["reason_counts"]),
        }


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "scope": "moss-transcribe-diarize-gate",
        "preprocess": CONFIG.preprocess,
        "quality_gate": CONFIG.gate,
        "chunk_enabled": CONFIG.chunk_enabled,
        "chunk_threshold_s": CONFIG.chunk_threshold_s,
        "max_retries": CONFIG.max_retries,
        "strict": CONFIG.strict,
    }


@app.post("/v1/audio/transcriptions")
async def transcriptions(request: Request) -> Response:
    selector = request.headers.get(SELECTOR_HEADER, "").strip()
    if selector and selector != MOSS_SERVICE:
        return await _proxy_raw(request)
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type.lower():
        return await _proxy_raw(request)

    form = await request.form()
    fields: list[tuple[str, str]] = []
    audio_bytes: bytes | None = None
    audio_name = "audio.wav"
    audio_ctype = "audio/wav"
    raw_gate: Any = None
    other_files: list[tuple[str, tuple[str, bytes, str]]] = []
    for key, value in form.multi_items():
        if hasattr(value, "read"):
            raw = await value.read()
            fname = getattr(value, "filename", None) or f"{key}.wav"
            ctype = getattr(value, "content_type", None) or "application/octet-stream"
            if key == "file" and audio_bytes is None:
                audio_bytes = raw
                audio_name = fname
                audio_ctype = ctype
            else:
                other_files.append((key, (fname, raw, ctype)))
        elif key == "gate":
            raw_gate = str(value)
        else:
            fields.append((key, str(value)))

    if audio_bytes is None or other_files:
        return await _proxy_raw(request)

    try:
        opts = _parse_options(raw_gate)
    except ValueError as exc:
        return _error(400, str(exc))

    resp_fmt = "json"
    for k, v in fields:
        if k == "response_format":
            resp_fmt = v.strip().lower() or "json"
            break
    json_output = resp_fmt in ("json", "diarized_json", "verbose_json")
    expect_diarized = resp_fmt == "diarized_json"

    do_preprocess = opts.get("preprocess", CONFIG.preprocess)
    frontend_notes: list[str] = []
    if do_preprocess:
        try:
            prepared = await asyncio.to_thread(moss_gate.standardize_audio, audio_bytes, audio_name)
        except ValueError as exc:
            return _error(400, str(exc))
        wav_bytes = prepared.wav_bytes
        duration_s = prepared.duration_s
        active_ratio = prepared.active_ratio
        frontend_notes.append("transcoded-16k" if prepared.transcoded else "native-16k")
    else:
        wav_bytes = audio_bytes
        duration_s = 0.0
        active_ratio = 0.0
        frontend_notes.append("disabled")

    gate_on = opts.get("gate", CONFIG.gate) and json_output
    chunk_on = opts.get("chunk", CONFIG.chunk_enabled) and do_preprocess and json_output
    chunk_thresh = opts.get("chunk_threshold_s", CONFIG.chunk_threshold_s)
    max_attempts = 1 + opts.get("max_retries", CONFIG.max_retries)
    strict = opts.get("strict", CONFIG.strict)

    url = f"{CONFIG.upstream_url}/v1/audio/transcriptions"
    started = time.monotonic()

    if chunk_on and duration_s > chunk_thresh:
        chunks = await asyncio.to_thread(
            moss_gate.split_audio_at_valleys,
            wav_bytes,
            target_chunk_s=CONFIG.target_chunk_s,
            max_chunk_s=chunk_thresh,
        )
    else:
        chunks = [moss_gate.AudioChunk(offset_s=0.0, duration_s=duration_s, wav_bytes=wav_bytes)]

    if len(chunks) > 1:
        frontend_notes.append(f"chunks={len(chunks)}")
    frontend_header = ";".join(frontend_notes)

    total_attempts = 0
    chunk_results: list[tuple[moss_gate.AudioChunk, dict[str, Any]]] = []
    all_passed = True
    last_headers: dict[str, str] = {}
    last_ctype: str | None = "application/json"
    worst_report: moss_gate.GateReport | None = None

    async with httpx.AsyncClient(timeout=CONFIG.upstream_timeout) as client:
        for ch in chunks:
            ch_active = active_ratio
            if len(chunks) > 1:
                dec = moss_gate._decode_pcm16_wav(ch.wav_bytes)
                if dec is not None:
                    ch_active = moss_gate._active_speech_ratio(dec[0], dec[1])
            try:
                status_code, body, resp_headers, ctype, report, attempts = await _transcribe_single_chunk(
                    client,
                    url,
                    fields,
                    ch.wav_bytes,
                    ch.duration_s,
                    ch_active,
                    expect_diarized,
                    gate_on=gate_on,
                    max_attempts=max_attempts if gate_on else 1,
                    started=started,
                )
            except Exception as exc:
                return _error(502, f"Upstream MOSS unreachable: {exc}", "proxy_error")

            total_attempts += attempts
            last_headers = resp_headers
            last_ctype = ctype
            if status_code != 200:
                resp_headers["X-MOSS-Frontend"] = frontend_header
                resp_headers["X-MOSS-Quality-Gate"] = "skipped-upstream-error"
                resp_headers["X-MOSS-Chunks"] = str(len(chunks))
                return Response(body, status_code=status_code, headers=resp_headers, media_type=ctype)

            if not gate_on and len(chunks) == 1:
                resp_headers["X-MOSS-Frontend"] = frontend_header
                resp_headers["X-MOSS-Quality-Gate"] = "disabled" if not opts.get("gate", CONFIG.gate) else "bypassed-format"
                resp_headers["X-MOSS-Chunks"] = "1"
                return Response(body, status_code=200, headers=resp_headers, media_type=ctype)

            if report is not None:
                if not report.passed:
                    all_passed = False
                if worst_report is None or report.score < worst_report.score:
                    worst_report = report

            if len(chunks) == 1:
                final_bytes = body
            else:
                try:
                    chunk_results.append((ch, json.loads(body)))
                except Exception:
                    return _error(502, "MOSS 分片返回了非 JSON 内容", "upstream_error")

    if len(chunks) > 1:
        merged = moss_gate.merge_chunk_responses(chunk_results, total_duration_s=duration_s)
        final_bytes = json.dumps(merged, ensure_ascii=False).encode("utf-8")
        last_ctype = "application/json"

    if not gate_on:
        status = "disabled"
    elif all_passed:
        status = "pass" if total_attempts == len(chunks) else "healed"
    else:
        status = "fail-best-effort"
        if strict and worst_report is not None:
            return _error(
                502,
                "MOSS transcription failed quality gate after retries",
                "quality_gate_error",
                attempts=total_attempts,
                reasons=list(worst_report.reasons),
                summary=worst_report.header_summary(),
            )
        if worst_report is not None:
            last_headers["X-MOSS-Quality-Reason"] = ",".join(worst_report.reasons)

    last_headers.update(
        {
            "X-MOSS-Frontend": frontend_header,
            "X-MOSS-Quality-Gate": status,
            "X-MOSS-Quality-Attempts": str(total_attempts),
            "X-MOSS-Chunks": str(len(chunks)),
        }
    )
    if worst_report is not None:
        last_headers["X-MOSS-Quality-Score"] = worst_report.header_summary()
    LOGGER.info(
        "transcriptions quality_gate=%s chunks=%d attempts=%d %s",
        status,
        len(chunks),
        total_attempts,
        worst_report.header_summary() if worst_report else "",
    )
    return Response(final_bytes, status_code=200, headers=last_headers, media_type=last_ctype)


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
async def passthrough(full_path: str, request: Request) -> Response:
    return await _proxy_raw(request)
