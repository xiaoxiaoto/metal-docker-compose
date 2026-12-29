# SPDX-License-Identifier: Apache-2.0
"""Transparent server-side PaddleOCR-VL-1.8 pre-gate, strip tiling & anti-repetition gate sidecar.

Flow:
  Nginx (@paddleocr) -> lifecycle proxy (127.0.0.1:9000)
    -> path_upstreams[/v1/chat/completions] -> this sidecar (127.0.0.1:9019)
    -> PaddleOCR-VL-1.8 main service (127.0.0.1:9006).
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
from PIL import Image

import paddleocr_gate

logging.basicConfig(
    level=os.environ.get("PADDLEOCR_GATE_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [paddleocr-gate] %(message)s",
)
LOGGER = logging.getLogger("paddleocr_gate")

SELECTOR_HEADER = "X-Model-Lifecycle-Service"
PADDLE_SERVICE = "paddleocr-vl-1.8"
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
OPTION_KEYS = frozenset({"preprocess", "gate", "auto_tile", "max_retries", "strict"})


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
    auto_tile: bool
    max_pixels: int
    max_strip_height: int
    max_retries: int
    strict: bool
    retry_budget: float
    upstream_timeout: float

    @classmethod
    def from_env(cls) -> Config:
        return cls(
            upstream_url=os.environ.get("PADDLEOCR_GATE_UPSTREAM_URL", "http://127.0.0.1:9006").rstrip("/"),
            preprocess=_env_bool("PADDLEOCR_GATE_PREPROCESS", True),
            gate=_env_bool("PADDLEOCR_GATE_QUALITY_GATE", True),
            auto_tile=_env_bool("PADDLEOCR_GATE_AUTO_TILE", True),
            max_pixels=_env_int("PADDLEOCR_GATE_MAX_PIXELS", paddleocr_gate.MAX_IMAGE_PIXELS, 65536, 8388608),
            max_strip_height=_env_int("PADDLEOCR_GATE_MAX_STRIP_HEIGHT", 1600, 512, 4096),
            max_retries=_env_int("PADDLEOCR_GATE_MAX_RETRIES", 2, 0, 4),
            strict=_env_bool("PADDLEOCR_GATE_STRICT", False),
            retry_budget=_env_float("PADDLEOCR_GATE_RETRY_BUDGET", 600.0, 30.0),
            upstream_timeout=_env_float("PADDLEOCR_GATE_UPSTREAM_TIMEOUT", 1740.0, 30.0),
        )


CONFIG = Config.from_env()
app = FastAPI(title="PaddleOCR-VL-1.8 Gate Sidecar", docs_url=None, redoc_url=None)


def _filter_headers(headers: Any) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_HEADERS}


def _error(status: int, message: str, kind: str = "invalid_request_error", **extra: Any) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, **extra}})


def _parse_options(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict) or set(raw) - OPTION_KEYS:
        raise ValueError(f"gate 选项必须是对象，且只能包含：{', '.join(sorted(OPTION_KEYS))}")
    for key in ("preprocess", "gate", "auto_tile", "strict"):
        if key in raw and not isinstance(raw[key], bool):
            raise ValueError(f"gate.{key} 必须是布尔值")
    if "max_retries" in raw and (type(raw["max_retries"]) is not int or not 0 <= raw["max_retries"] <= 4):
        raise ValueError("gate.max_retries 必须是 0..4 的整数")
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
        return _error(502, f"Upstream PaddleOCR unreachable: {exc}", "proxy_error")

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


def _locate_user_parts(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return (image_part, text_part) inside the last user message list content, if present."""
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return None, None
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            return None, None
        img_part = None
        txt_part = None
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "image_url" and isinstance(item.get("image_url"), dict) and img_part is None:
                img_part = item
            elif item.get("type") == "text" and isinstance(item.get("text"), str) and txt_part is None:
                txt_part = item
        return img_part, txt_part
    return None, None


def _replace_data_url(payload: dict[str, Any], new_data_url: str) -> dict[str, Any]:
    cloned = json.loads(json.dumps(payload))
    img_part, _ = _locate_user_parts(cloned)
    if img_part is not None and isinstance(img_part.get("image_url"), dict):
        img_part["image_url"]["url"] = new_data_url
    return cloned


def _with_retry_sampling(payload: dict[str, Any], attempt: int) -> dict[str, Any]:
    if attempt == 1:
        return payload
    out = json.loads(json.dumps(payload))
    base_rep = float(out.get("repetition_penalty") or 1.0)
    out["repetition_penalty"] = round(min(1.25, max(base_rep, 1.0) + 0.08 * (attempt - 1)), 3)
    base_temp = float(out.get("temperature") or 0.0)
    out["temperature"] = round(min(0.3, base_temp + 0.1 * (attempt - 1)), 3)
    return out


async def _run_single_tile(
    client: httpx.AsyncClient,
    url: str,
    tile_payload: dict[str, Any],
    task_key: str,
    *,
    gate_on: bool,
    max_attempts: int,
    started: float,
) -> tuple[int, bytes, dict[str, str], str | None, paddleocr_gate.GateReport | None, int]:
    best: tuple[paddleocr_gate.GateReport, bytes, dict[str, str], str | None, int] | None = None
    attempts = 0
    for attempt in range(1, max_attempts + 1):
        if attempt > 1 and time.monotonic() - started > CONFIG.retry_budget:
            break
        attempts = attempt
        body_bytes = json.dumps(_with_retry_sampling(tile_payload, attempt), ensure_ascii=False).encode("utf-8")
        upstream = await client.post(url, headers={"Content-Type": "application/json"}, content=body_bytes)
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
            report = paddleocr_gate.GateReport(passed=False, score=0.0, reasons=("invalid_json",), metrics={})
        else:
            report = paddleocr_gate.evaluate_ocr_output(data, task_key=task_key)
        if best is None or report.score > best[0].score:
            best = (report, upstream.content, resp_headers, ctype, attempt)
        if report.passed:
            break
        LOGGER.warning(
            "tile quality_gate=fail attempt=%d/%d reasons=%s %s",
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
    gate_val = response.headers.get("X-PaddleOCR-Quality-Gate")
    if not gate_val:
        return response
    provenance, bucket = _classify_provenance(gate_val, response.status_code)
    response.headers.setdefault("X-Quality-Gate", gate_val)
    response.headers.setdefault("X-Quality-Provenance", provenance)
    for src, dst in (
        ("X-PaddleOCR-Quality-Attempts", "X-Quality-Attempts"),
        ("X-PaddleOCR-Quality-Score", "X-Quality-Score"),
        ("X-PaddleOCR-Quality-Reason", "X-Quality-Reason"),
    ):
        val = response.headers.get(src)
        if val:
            response.headers.setdefault(dst, val)
    reason_raw = response.headers.get("X-PaddleOCR-Quality-Reason", "")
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
            "service": PADDLE_SERVICE,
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
        "scope": "paddleocr-vl-gate",
        "preprocess": CONFIG.preprocess,
        "quality_gate": CONFIG.gate,
        "auto_tile": CONFIG.auto_tile,
        "max_pixels": CONFIG.max_pixels,
        "max_strip_height": CONFIG.max_strip_height,
        "max_retries": CONFIG.max_retries,
        "strict": CONFIG.strict,
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    body = await request.body()
    selector = request.headers.get(SELECTOR_HEADER, "").strip()
    if selector and selector != PADDLE_SERVICE:
        return await _proxy_raw(request, body)
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return await _proxy_raw(request, body)
    if not isinstance(payload, dict):
        return await _proxy_raw(request, body)

    try:
        opts = _parse_options(payload.pop("gate", None))
    except ValueError as exc:
        return _error(400, str(exc))

    do_preprocess = opts.get("preprocess", CONFIG.preprocess)
    auto_tile = opts.get("auto_tile", CONFIG.auto_tile)
    frontend_notes: list[str] = []
    task_key = "ocr"
    local_image: Image.Image | None = None

    img_part, txt_part = _locate_user_parts(payload)
    if do_preprocess:
        if txt_part is not None:
            norm_prompt, task_key, changed = paddleocr_gate.normalize_task_prompt(txt_part["text"])
            txt_part["text"] = norm_prompt
            if changed:
                frontend_notes.append(f"prompt={norm_prompt[:-1]}")
        if img_part is not None:
            img_url = img_part["image_url"].get("url")
            if isinstance(img_url, str) and img_url.strip().startswith("data:"):
                decoded = await asyncio.to_thread(paddleocr_gate.decode_data_url_image, img_url)
                if decoded is not None:
                    img_obj, _ = decoded
                    img_obj, img_notes = await asyncio.to_thread(
                        paddleocr_gate.preprocess_image, img_obj, max_pixels=CONFIG.max_pixels
                    )
                    local_image = img_obj
                    frontend_notes.extend(img_notes)
                    if img_notes:
                        img_part["image_url"]["url"] = await asyncio.to_thread(
                            paddleocr_gate.encode_image_data_url, img_obj
                        )
    else:
        frontend_notes.append("disabled")
        if txt_part is not None:
            _, task_key, _ = paddleocr_gate.normalize_task_prompt(txt_part["text"])

    url = f"{CONFIG.upstream_url}/v1/chat/completions"
    stream_mode = payload.get("stream") is True
    gate_on = opts.get("gate", CONFIG.gate) and not stream_mode

    if stream_mode:
        frontend_header = ";".join(frontend_notes) if frontend_notes else "clean"
        client = httpx.AsyncClient(timeout=CONFIG.upstream_timeout)
        try:
            upstream = await client.send(
                client.build_request(
                    "POST",
                    url,
                    headers={"Content-Type": "application/json"},
                    content=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                ),
                stream=True,
            )
        except Exception as exc:
            await client.aclose()
            return _error(502, f"Upstream PaddleOCR unreachable: {exc}", "proxy_error")
        resp_headers = _filter_headers(upstream.headers)
        resp_headers["X-PaddleOCR-Frontend"] = frontend_header
        resp_headers["X-PaddleOCR-Quality-Gate"] = "bypassed-stream"
        resp_headers["X-PaddleOCR-Tiles"] = "1"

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
            headers=resp_headers,
            media_type=upstream.headers.get("content-type"),
        )

    strips: list[Image.Image] = []
    if local_image is not None and auto_tile:
        strips = await asyncio.to_thread(
            paddleocr_gate.split_tall_image_strips,
            local_image,
            max_strip_height=CONFIG.max_strip_height,
        )
    tile_payloads: list[dict[str, Any]]
    if len(strips) > 1:
        frontend_notes.append(f"tiles={len(strips)}")
        tile_payloads = [
            _replace_data_url(payload, await asyncio.to_thread(paddleocr_gate.encode_image_data_url, s))
            for s in strips
        ]
    else:
        tile_payloads = [payload]

    frontend_header = ";".join(frontend_notes) if frontend_notes else "clean"
    max_attempts = 1 + opts.get("max_retries", CONFIG.max_retries)
    strict = opts.get("strict", CONFIG.strict)
    started = time.monotonic()

    async with httpx.AsyncClient(timeout=CONFIG.upstream_timeout) as client:
        # Single-tile fast path (with optional fallback split on truncation/repetition when local_image exists)
        if len(tile_payloads) == 1:
            try:
                status_code, resp_body, resp_headers, ctype, report, attempts = await _run_single_tile(
                    client,
                    url,
                    tile_payloads[0],
                    task_key,
                    gate_on=gate_on,
                    max_attempts=max_attempts if gate_on else 1,
                    started=started,
                )
            except Exception as exc:
                return _error(502, f"Upstream PaddleOCR unreachable: {exc}", "proxy_error")
            if status_code != 200:
                resp_headers["X-PaddleOCR-Frontend"] = frontend_header
                resp_headers["X-PaddleOCR-Quality-Gate"] = "skipped-upstream-error"
                resp_headers["X-PaddleOCR-Tiles"] = "1"
                return Response(resp_body, status_code=status_code, headers=resp_headers, media_type=ctype)
            if not gate_on:
                resp_headers["X-PaddleOCR-Frontend"] = frontend_header
                resp_headers["X-PaddleOCR-Quality-Gate"] = "disabled"
                resp_headers["X-PaddleOCR-Tiles"] = "1"
                return Response(resp_body, status_code=200, headers=resp_headers, media_type=ctype)

            assert report is not None
            # If single tile failed with truncation or repetition and we have a local image, try 2-way split rescue.
            if (
                not report.passed
                and local_image is not None
                and auto_tile
                and any(r in ("finish_length", "repetition_loop") for r in report.reasons)
                and time.monotonic() - started < CONFIG.retry_budget
            ):
                halves = await asyncio.to_thread(
                    paddleocr_gate.split_tall_image_strips,
                    local_image,
                    max_strip_height=CONFIG.max_strip_height,
                    force_split=True,
                )
                if len(halves) > 1:
                    half_payloads = [
                        _replace_data_url(payload, await asyncio.to_thread(paddleocr_gate.encode_image_data_url, h))
                        for h in halves
                    ]
                    tile_payloads = half_payloads
                    frontend_header = f"{frontend_header};rescue-split={len(halves)}"
                else:
                    halves = []
            else:
                halves = []

            if len(tile_payloads) == 1:
                status = ("pass" if attempts == 1 else "healed") if report.passed else "fail-best-effort"
                if not report.passed and strict:
                    return _error(
                        502,
                        "PaddleOCR output failed quality gate after retries",
                        "quality_gate_error",
                        attempts=attempts,
                        reasons=list(report.reasons),
                        summary=report.header_summary(),
                    )
                if not report.passed:
                    resp_headers["X-PaddleOCR-Quality-Reason"] = ",".join(report.reasons)
                resp_headers.update(
                    {
                        "X-PaddleOCR-Frontend": frontend_header,
                        "X-PaddleOCR-Quality-Gate": status,
                        "X-PaddleOCR-Quality-Attempts": str(attempts),
                        "X-PaddleOCR-Quality-Score": report.header_summary(),
                        "X-PaddleOCR-Tiles": "1",
                    }
                )
                LOGGER.info("ocr quality_gate=%s tiles=1 attempts=%d %s", status, attempts, report.header_summary())
                return Response(resp_body, status_code=200, headers=resp_headers, media_type=ctype)

        # Multi-tile execution & stitch
        total_attempts = 0
        texts: list[str] = []
        base_obj: dict[str, Any] | None = None
        last_headers: dict[str, str] = {}
        worst_report: paddleocr_gate.GateReport | None = None
        all_passed = True
        for tp in tile_payloads:
            try:
                status_code, resp_body, resp_headers, ctype, report, attempts = await _run_single_tile(
                    client,
                    url,
                    tp,
                    task_key,
                    gate_on=gate_on,
                    max_attempts=max_attempts if gate_on else 1,
                    started=started,
                )
            except Exception as exc:
                return _error(502, f"Upstream PaddleOCR unreachable: {exc}", "proxy_error")
            total_attempts += attempts
            last_headers = resp_headers
            if status_code != 200:
                resp_headers["X-PaddleOCR-Frontend"] = frontend_header
                resp_headers["X-PaddleOCR-Quality-Gate"] = "skipped-upstream-error"
                resp_headers["X-PaddleOCR-Tiles"] = str(len(tile_payloads))
                return Response(resp_body, status_code=status_code, headers=resp_headers, media_type=ctype)
            if report is not None:
                if not report.passed:
                    all_passed = False
                if worst_report is None or report.score < worst_report.score:
                    worst_report = report
            data = json.loads(resp_body)
            if base_obj is None:
                base_obj = data
            else:
                # Accumulate token usage across tiles.
                u0 = base_obj.get("usage")
                u1 = data.get("usage")
                if isinstance(u0, dict) and isinstance(u1, dict):
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        if isinstance(u0.get(k), int) and isinstance(u1.get(k), int):
                            u0[k] += u1[k]
            ch = (data.get("choices") or [{}])[0]
            txt = (ch.get("message") or {}).get("content") or ""
            if isinstance(txt, str) and txt.strip():
                texts.append(txt.strip())

        assert base_obj is not None
        base_obj["choices"][0]["message"]["content"] = "\n".join(texts)
        base_obj["choices"][0]["finish_reason"] = "stop" if all_passed else base_obj["choices"][0].get("finish_reason", "stop")
        status = ("pass" if total_attempts == len(tile_payloads) and "rescue-split" not in frontend_header else "healed") if all_passed else "fail-best-effort"
        if not all_passed and strict and worst_report is not None:
            return _error(
                502,
                "Tiled PaddleOCR output failed quality gate",
                "quality_gate_error",
                attempts=total_attempts,
                reasons=list(worst_report.reasons),
                summary=worst_report.header_summary(),
            )
        if not all_passed and worst_report is not None:
            last_headers["X-PaddleOCR-Quality-Reason"] = ",".join(worst_report.reasons)
        last_headers.update(
            {
                "X-PaddleOCR-Frontend": frontend_header,
                "X-PaddleOCR-Quality-Gate": status if gate_on else "disabled",
                "X-PaddleOCR-Quality-Attempts": str(total_attempts),
                "X-PaddleOCR-Tiles": str(len(tile_payloads)),
            }
        )
        if worst_report is not None:
            last_headers["X-PaddleOCR-Quality-Score"] = worst_report.header_summary()
        LOGGER.info(
            "ocr quality_gate=%s tiles=%d attempts=%d %s",
            status,
            len(tile_payloads),
            total_attempts,
            worst_report.header_summary() if worst_report else "",
        )
        return Response(
            json.dumps(base_obj, ensure_ascii=False).encode("utf-8"),
            status_code=200,
            headers=last_headers,
            media_type="application/json",
        )


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
async def passthrough(full_path: str, request: Request) -> Response:
    return await _proxy_raw(request)
