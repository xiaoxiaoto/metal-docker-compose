# SPDX-License-Identifier: Apache-2.0
"""Transparent server-side Qwen-Image-2.1-Turbo pre-gate & image quality gate sidecar.

Flow:
  Nginx (@qwenimage) -> lifecycle proxy (127.0.0.1:9000)
    -> path_upstreams[/v1/images/generations, /v1/images/edits] -> this sidecar (127.0.0.1:9017)
    -> Qwen-Image-2.1-Turbo main service (127.0.0.1:9007).
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import json
import logging
import os
import time
from typing import Any
from urllib.parse import urljoin

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
import httpx

import qwen_image_gate

logging.basicConfig(
    level=os.environ.get("QWEN_IMAGE_GATE_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [qwen-image-gate] %(message)s",
)
LOGGER = logging.getLogger("qwen_image_gate")

SELECTOR_HEADER = "X-Model-Lifecycle-Service"
QWEN_SERVICE = "qwen-image-2.1-turbo"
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
OPTION_KEYS = frozenset(
    {
        "preprocess",
        "enhance",
        "gate",
        "vlm_judge",
        "max_retries",
        "strict",
        "min_std",
        "min_sharpness",
        "max_checkerboard",
    }
)
DEFAULT_SEED = 42
MAX_REDIRECTS = 5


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
    resolve_redirects: bool
    max_pixels: int
    min_std: float
    min_sharpness: float
    max_checkerboard: float
    max_retries: int
    strict: bool
    retry_budget: float
    upstream_timeout: float
    api_base: str
    api_key: str
    api_model: str
    vlm_judge: bool
    vlm_model: str
    vlm_min_alignment: int
    vlm_min_quality: int
    external_timeout: float

    @property
    def external_configured(self) -> bool:
        return bool(self.api_base and self.api_key)

    @classmethod
    def from_env(cls) -> Config:
        return cls(
            upstream_url=os.environ.get("QWEN_IMAGE_GATE_UPSTREAM_URL", "http://127.0.0.1:9007").rstrip("/"),
            preprocess=_env_bool("QWEN_IMAGE_GATE_PREPROCESS", True),
            gate=_env_bool("QWEN_IMAGE_GATE_QUALITY_GATE", True),
            resolve_redirects=_env_bool("QWEN_IMAGE_GATE_RESOLVE_REDIRECTS", True),
            max_pixels=_env_int("QWEN_IMAGE_GATE_MAX_PIXELS", qwen_image_gate.MAX_IMAGE_PIXELS, 65536, 4194304),
            min_std=_env_float("QWEN_IMAGE_GATE_MIN_STD", 6.0, 0.0),
            min_sharpness=_env_float("QWEN_IMAGE_GATE_MIN_SHARPNESS", 8.0, 0.0),
            max_checkerboard=_env_float("QWEN_IMAGE_GATE_MAX_CHECKERBOARD", 3.5, 0.1),
            max_retries=_env_int("QWEN_IMAGE_GATE_MAX_RETRIES", 2, 0, 5),
            strict=_env_bool("QWEN_IMAGE_GATE_STRICT", False),
            retry_budget=_env_float("QWEN_IMAGE_GATE_RETRY_BUDGET", 900.0, 30.0),
            upstream_timeout=_env_float("QWEN_IMAGE_GATE_UPSTREAM_TIMEOUT", 1740.0, 30.0),
            api_base=os.environ.get("QWEN_IMAGE_GATE_API_BASE", "").strip().rstrip("/"),
            api_key=os.environ.get("QWEN_IMAGE_GATE_API_KEY", "").strip(),
            api_model=os.environ.get("QWEN_IMAGE_GATE_API_MODEL", "qwen-plus").strip() or "qwen-plus",
            vlm_judge=_env_bool("QWEN_IMAGE_GATE_VLM_JUDGE", False),
            vlm_model=os.environ.get("QWEN_IMAGE_GATE_VLM_MODEL", "qwen-vl-max").strip() or "qwen-vl-max",
            vlm_min_alignment=_env_int("QWEN_IMAGE_GATE_VLM_MIN_ALIGNMENT", 3, 1, 5),
            vlm_min_quality=_env_int("QWEN_IMAGE_GATE_VLM_MIN_QUALITY", 3, 1, 5),
            external_timeout=_env_float("QWEN_IMAGE_GATE_EXTERNAL_TIMEOUT", 30.0, 5.0),
        )


CONFIG = Config.from_env()
app = FastAPI(title="Qwen-Image-2.1-Turbo Gate Sidecar", docs_url=None, redoc_url=None)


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
    for key in ("preprocess", "enhance", "gate", "vlm_judge", "strict"):
        if key in raw and not isinstance(raw[key], bool):
            raise ValueError(f"gate.{key} 必须是布尔值")
    if "max_retries" in raw and (type(raw["max_retries"]) is not int or not 0 <= raw["max_retries"] <= 5):
        raise ValueError("gate.max_retries 必须是 0..5 的整数")
    for key in ("min_std", "min_sharpness", "max_checkerboard"):
        if key in raw:
            val = raw[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) < 0:
                raise ValueError(f"gate.{key} 必须为非负数值")
            raw[key] = float(val)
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
        return _error(502, f"Upstream Qwen-Image unreachable: {exc}", "proxy_error")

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


async def _resolve_https_redirects(client: httpx.AsyncClient, url: str) -> tuple[str, bool]:
    """Safely resolve public HTTPS redirects hop-by-hop so upstream receives a direct URL."""
    current = await asyncio.to_thread(qwen_image_gate.validate_public_https_url, url)
    resolved = False
    for _ in range(MAX_REDIRECTS):
        try:
            resp = await client.head(current, follow_redirects=False, timeout=20.0)
        except Exception as exc:
            LOGGER.warning("HEAD redirect check skipped for url: %s", exc)
            return current, resolved
        if resp.status_code in (301, 302, 303, 307, 308):
            location = resp.headers.get("location")
            if not location:
                break
            next_url = urljoin(current, location)
            current = await asyncio.to_thread(qwen_image_gate.validate_public_https_url, next_url)
            resolved = True
            continue
        break
    return current, resolved


async def _enhance_prompt_external(client: httpx.AsyncClient, prompt: str, *, mode: str) -> tuple[str, str]:
    """Optional zero-local-RAM external OpenAI-compatible prompt refinement."""
    if not CONFIG.external_configured:
        return prompt, "off"
    sys_prompt = (
        "You refine image generation prompts for Qwen-Image-2.1-Turbo. "
        "Preserve the user's original language, subjects, layout, and intent verbatim; "
        "add concise visual clarity (lighting, texture, composition) without inventing contradictory elements. "
        "Return ONLY the refined prompt text."
        if mode == "generate"
        else "You refine image editing instructions for Qwen-Image-2.1-Turbo. "
        "Preserve the user's original language and exact edit intent, explicitly stating what stays unchanged. "
        "Return ONLY the refined prompt text."
    )
    try:
        resp = await client.post(
            f"{CONFIG.api_base}/chat/completions",
            headers={"Authorization": f"Bearer {CONFIG.api_key}", "Content-Type": "application/json"},
            json={
                "model": CONFIG.api_model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.2,
                "max_tokens": 512,
            },
            timeout=CONFIG.external_timeout,
        )
        resp.raise_for_status()
        choices = resp.json().get("choices") or []
        content = choices[0].get("message", {}).get("content", "") if choices else ""
        if isinstance(content, str) and content.strip():
            return content.strip(), "external"
    except Exception as exc:
        LOGGER.warning("external prompt enhance skipped: %s", exc)
    return prompt, "external-fallback"


def _extract_first_image_bytes(body: bytes, content_type: str) -> bytes | None:
    ctype = (content_type or "").lower()
    if "image/" in ctype:
        return body
    try:
        payload = json.loads(body)
        data = payload.get("data")
        if isinstance(data, list) and data and isinstance(data[0], dict):
            b64 = data[0].get("b64_json")
            if isinstance(b64, str) and b64:
                return base64.b64decode(b64, validate=True)
    except Exception:
        return None
    return None


async def _run_vlm_alignment_judge(
    client: httpx.AsyncClient,
    *,
    prompt: str,
    body: bytes,
    content_type: str,
    base_report: qwen_image_gate.GateReport,
) -> qwen_image_gate.GateReport:
    """L2 Verifier Cascade: external VLM semantic alignment & visual artifact check (zero local VRAM)."""
    if not base_report.passed or not CONFIG.external_configured:
        return base_report
    img_bytes = await asyncio.to_thread(_extract_first_image_bytes, body, content_type)
    if not img_bytes:
        return base_report
    thumb_url = await asyncio.to_thread(qwen_image_gate.make_vlm_thumbnail_data_url, img_bytes)
    if not thumb_url:
        return base_report
    rubric = (
        "You are a strict visual quality gate judge. Evaluate whether the image accurately matches the prompt "
        "and is free of severe visual distortion (deformed anatomy, garbled text, broken geometry). "
        'Reply ONLY with JSON: {"alignment": 1-5, "visual_quality": 1-5, "artifacts": true/false, "reason": "short"}'
    )
    try:
        resp = await client.post(
            f"{CONFIG.api_base}/chat/completions",
            headers={"Authorization": f"Bearer {CONFIG.api_key}", "Content-Type": "application/json"},
            json={
                "model": CONFIG.vlm_model,
                "messages": [
                    {"role": "system", "content": rubric},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"Prompt: {prompt[:800]}"},
                            {"type": "image_url", "image_url": {"url": thumb_url}},
                        ],
                    },
                ],
                "temperature": 0,
                "max_tokens": 160,
            },
            timeout=CONFIG.external_timeout,
        )
        if resp.status_code == 200:
            content = resp.json()["choices"][0]["message"]["content"]
            verdict = qwen_image_gate.parse_vlm_judge_verdict(
                content,
                min_alignment=CONFIG.vlm_min_alignment,
                min_quality=CONFIG.vlm_min_quality,
            )
            if verdict is not None:
                return qwen_image_gate.merge_vlm_verdict(base_report, verdict)
    except Exception as exc:
        LOGGER.warning("external VLM alignment judge skipped: %s", exc)
    return base_report


def _evaluate_response_images(
    body: bytes,
    content_type: str,
    *,
    expected_size: tuple[int, int] | None,
    min_std: float,
    min_sharpness: float,
    max_checkerboard: float,
) -> qwen_image_gate.GateReport:
    ctype = (content_type or "").lower()
    if "image/" in ctype:
        return qwen_image_gate.evaluate_image_output(
            body,
            expected_size=expected_size,
            min_std=min_std,
            min_sharpness=min_sharpness,
            max_checkerboard=max_checkerboard,
        )
    if "application/json" in ctype or body.lstrip().startswith(b"{"):
        try:
            payload = json.loads(body)
        except Exception:
            return qwen_image_gate.GateReport(passed=False, score=0.0, reasons=("invalid_json_response",), metrics={})
        data = payload.get("data")
        if not isinstance(data, list) or not data:
            return qwen_image_gate.GateReport(passed=False, score=0.0, reasons=("missing_image_data",), metrics={})
        worst: qwen_image_gate.GateReport | None = None
        for item in data:
            b64 = item.get("b64_json") if isinstance(item, dict) else None
            if not isinstance(b64, str) or not b64:
                return qwen_image_gate.GateReport(passed=False, score=0.0, reasons=("missing_b64_json",), metrics={})
            try:
                raw_img = base64.b64decode(b64, validate=True)
            except Exception:
                return qwen_image_gate.GateReport(passed=False, score=0.0, reasons=("invalid_b64_json",), metrics={})
            rep = qwen_image_gate.evaluate_image_output(
                raw_img,
                expected_size=expected_size,
                min_std=min_std,
                min_sharpness=min_sharpness,
                max_checkerboard=max_checkerboard,
            )
            if worst is None or rep.score < worst.score or (not rep.passed and worst.passed):
                worst = rep
        assert worst is not None
        return worst
    return qwen_image_gate.GateReport(passed=False, score=0.0, reasons=("unsupported_response_type",), metrics={})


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
    gate_val = response.headers.get("X-QwenImage-Quality-Gate")
    if not gate_val:
        return response
    provenance, bucket = _classify_provenance(gate_val, response.status_code)
    response.headers.setdefault("X-Quality-Gate", gate_val)
    response.headers.setdefault("X-Quality-Provenance", provenance)
    for src, dst in (
        ("X-QwenImage-Quality-Attempts", "X-Quality-Attempts"),
        ("X-QwenImage-Quality-Score", "X-Quality-Score"),
        ("X-QwenImage-Quality-Reason", "X-Quality-Reason"),
    ):
        val = response.headers.get(src)
        if val:
            response.headers.setdefault(dst, val)
    reason_raw = response.headers.get("X-QwenImage-Quality-Reason", "")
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
            "service": "qwen-image-2.1-turbo",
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
        "scope": "qwen-image-2.1-turbo-gate",
        "preprocess": CONFIG.preprocess,
        "quality_gate": CONFIG.gate,
        "resolve_redirects": CONFIG.resolve_redirects,
        "external_enhance": CONFIG.external_configured,
        "vlm_judge": CONFIG.vlm_judge and CONFIG.external_configured,
        "min_sharpness": CONFIG.min_sharpness,
        "max_pixels": CONFIG.max_pixels,
        "max_retries": CONFIG.max_retries,
        "strict": CONFIG.strict,
    }


@app.post("/v1/images/generations")
async def images_generations(request: Request) -> Response:
    body = await request.body()
    selector = request.headers.get(SELECTOR_HEADER, "").strip()
    if selector and selector != QWEN_SERVICE:
        return await _proxy_raw(request, body)
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return await _proxy_raw(request, body)
    if not isinstance(payload, dict) or not isinstance(payload.get("prompt"), str):
        return await _proxy_raw(request, body)

    try:
        opts = _parse_options(payload.pop("gate", None))
    except ValueError as exc:
        return _error(400, str(exc))

    frontend_notes: list[str] = []
    expected_size: tuple[int, int] | None = None
    do_preprocess = opts.get("preprocess", CONFIG.preprocess)
    if do_preprocess:
        prep = qwen_image_gate.normalize_prompt(payload["prompt"])
        if not prep.prompt:
            return _error(400, "prompt 经预处理后为空")
        payload["prompt"] = prep.prompt
        if prep.cleaned:
            frontend_notes.append("prompt-cleaned")
        if isinstance(payload.get("size"), str) and payload["size"].strip():
            try:
                spec = qwen_image_gate.parse_and_align_size(payload["size"], max_pixels=CONFIG.max_pixels)
            except ValueError as exc:
                return _error(400, str(exc))
            expected_size = (spec.width, spec.height)
            if spec.adjusted:
                payload["size"] = spec.text
                frontend_notes.append(f"size={spec.text}")
    else:
        frontend_notes.append("disabled")

    want_enhance = opts.get("enhance", CONFIG.external_configured)
    async with httpx.AsyncClient(timeout=CONFIG.upstream_timeout) as client:
        if want_enhance and CONFIG.external_configured:
            enhanced, enh_tag = await _enhance_prompt_external(client, payload["prompt"], mode="generate")
            payload["prompt"] = enhanced
            frontend_notes.append(f"enhance={enh_tag}")

        frontend_header = ";".join(frontend_notes) if frontend_notes else "clean"
        url = f"{CONFIG.upstream_url}/v1/images/generations"
        gate_on = opts.get("gate", CONFIG.gate)

        if not gate_on:
            try:
                upstream = await client.post(
                    url,
                    headers={"Content-Type": "application/json"},
                    content=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                )
            except Exception as exc:
                return _error(502, f"Upstream Qwen-Image unreachable: {exc}", "proxy_error")
            resp_headers = _filter_headers(upstream.headers)
            resp_headers["X-QwenImage-Frontend"] = frontend_header
            resp_headers["X-QwenImage-Quality-Gate"] = "disabled"
            return Response(
                upstream.content,
                status_code=upstream.status_code,
                headers=resp_headers,
                media_type=upstream.headers.get("content-type"),
            )

        max_attempts = 1 + opts.get("max_retries", CONFIG.max_retries)
        strict = opts.get("strict", CONFIG.strict)
        min_std = opts.get("min_std", CONFIG.min_std)
        min_sharp = opts.get("min_sharpness", CONFIG.min_sharpness)
        max_cb = opts.get("max_checkerboard", CONFIG.max_checkerboard)
        want_vlm_judge = opts.get("vlm_judge", CONFIG.vlm_judge)
        base_seed = payload.get("seed") if type(payload.get("seed")) is int else DEFAULT_SEED
        started = time.monotonic()
        best: tuple[qwen_image_gate.GateReport, bytes, dict[str, str], str | None, int] | None = None
        attempts = 0

        for attempt in range(1, max_attempts + 1):
            if attempt > 1 and time.monotonic() - started > CONFIG.retry_budget:
                LOGGER.warning("retry budget %.0fs exhausted after %d attempts", CONFIG.retry_budget, attempts)
                break
            attempts = attempt
            attempt_payload = dict(payload)
            if attempt > 1:
                attempt_payload["seed"] = (base_seed + (attempt - 1) * 1009) & 0x7FFFFFFF
            try:
                upstream = await client.post(
                    url,
                    headers={"Content-Type": "application/json"},
                    content=json.dumps(attempt_payload, ensure_ascii=False).encode("utf-8"),
                )
            except Exception as exc:
                if best is not None:
                    break
                return _error(502, f"Upstream Qwen-Image unreachable: {exc}", "proxy_error")
            resp_headers = _filter_headers(upstream.headers)
            ctype = upstream.headers.get("content-type")
            if upstream.status_code != 200:
                if best is not None:
                    break
                resp_headers["X-QwenImage-Frontend"] = frontend_header
                resp_headers["X-QwenImage-Quality-Gate"] = "skipped-upstream-error"
                return Response(upstream.content, status_code=upstream.status_code, headers=resp_headers, media_type=ctype)

            report = await asyncio.to_thread(
                _evaluate_response_images,
                upstream.content,
                ctype or "",
                expected_size=expected_size,
                min_std=min_std,
                min_sharpness=min_sharp,
                max_checkerboard=max_cb,
            )
            if report.passed and want_vlm_judge:
                report = await _run_vlm_alignment_judge(
                    client,
                    prompt=payload["prompt"],
                    body=upstream.content,
                    content_type=ctype or "",
                    base_report=report,
                )
            if best is None or report.score > best[0].score:
                best = (report, upstream.content, resp_headers, ctype, attempt)
            if report.passed:
                break
            LOGGER.warning(
                "generations quality_gate=fail attempt=%d/%d reasons=%s %s",
                attempt,
                max_attempts,
                ",".join(report.reasons),
                report.header_summary(),
            )

    assert best is not None
    report, content, resp_headers, ctype, best_attempt = best
    if report.passed:
        status = "pass" if best_attempt == 1 else "healed"
    else:
        status = "fail-best-effort"
        if strict:
            return _error(
                502,
                "Generated image failed quality gate after retries",
                "quality_gate_error",
                attempts=attempts,
                reasons=list(report.reasons),
                summary=report.header_summary(),
            )
        resp_headers["X-QwenImage-Quality-Reason"] = ",".join(report.reasons)
    resp_headers.update(
        {
            "X-QwenImage-Frontend": frontend_header,
            "X-QwenImage-Quality-Gate": status,
            "X-QwenImage-Quality-Attempts": str(attempts),
            "X-QwenImage-Quality-Score": report.header_summary(),
        }
    )
    LOGGER.info("generations quality_gate=%s attempt=%d/%d %s", status, best_attempt, attempts, report.header_summary())
    return Response(content, status_code=200, headers=resp_headers, media_type=ctype)


@app.post("/v1/images/edits")
async def images_edits(request: Request) -> Response:
    selector = request.headers.get(SELECTOR_HEADER, "").strip()
    if selector and selector != QWEN_SERVICE:
        return await _proxy_raw(request)
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type.lower():
        return await _proxy_raw(request)

    form = await request.form()
    fields: list[tuple[str, str]] = []
    files: list[tuple[str, tuple[str, bytes, str]]] = []
    raw_gate: Any = None
    for key, value in form.multi_items():
        if hasattr(value, "read"):
            raw = await value.read()
            fname = getattr(value, "filename", None) or f"{key}.bin"
            ctype = getattr(value, "content_type", None) or "application/octet-stream"
            files.append((key, (fname, raw, ctype)))
        elif key == "gate":
            raw_gate = str(value)
        else:
            fields.append((key, str(value)))

    try:
        opts = _parse_options(raw_gate)
    except ValueError as exc:
        return _error(400, str(exc))

    frontend_notes: list[str] = []
    expected_size: tuple[int, int] | None = None
    do_preprocess = opts.get("preprocess", CONFIG.preprocess)
    async with httpx.AsyncClient(timeout=CONFIG.upstream_timeout) as client:
        new_fields: list[tuple[str, str]] = []
        for k, v in fields:
            if do_preprocess and k == "prompt":
                prep = qwen_image_gate.normalize_prompt(v)
                if not prep.prompt:
                    return _error(400, "prompt 经预处理后为空")
                v = prep.prompt
                if prep.cleaned:
                    frontend_notes.append("prompt-cleaned")
                if opts.get("enhance", CONFIG.external_configured) and CONFIG.external_configured:
                    v, enh_tag = await _enhance_prompt_external(client, v, mode="edit")
                    frontend_notes.append(f"enhance={enh_tag}")
            elif do_preprocess and k == "size" and v.strip():
                try:
                    spec = qwen_image_gate.parse_and_align_size(v, max_pixels=CONFIG.max_pixels)
                except ValueError as exc:
                    return _error(400, str(exc))
                expected_size = (spec.width, spec.height)
                if spec.adjusted:
                    v = spec.text
                    frontend_notes.append(f"size={spec.text}")
            elif do_preprocess and k == "url" and v.strip():
                try:
                    if CONFIG.resolve_redirects:
                        v, resolved = await _resolve_https_redirects(client, v)
                        if resolved:
                            frontend_notes.append("url-redirect-resolved")
                    else:
                        v = await asyncio.to_thread(qwen_image_gate.validate_public_https_url, v)
                except ValueError as exc:
                    return _error(400, str(exc))
            new_fields.append((k, v))

        if not do_preprocess:
            frontend_notes.append("disabled")
        frontend_header = ";".join(frontend_notes) if frontend_notes else "clean"
        url = f"{CONFIG.upstream_url}/v1/images/edits"
        gate_on = opts.get("gate", CONFIG.gate)

        def _build_parts(attempt_fields: list[tuple[str, str]]) -> list[tuple[str, Any]]:
            parts: list[tuple[str, Any]] = [(k, (None, v)) for k, v in attempt_fields]
            for k, ft in files:
                parts.append((k, ft))
            return parts

        if not gate_on:
            try:
                upstream = await client.post(url, files=_build_parts(new_fields))
            except Exception as exc:
                return _error(502, f"Upstream Qwen-Image unreachable: {exc}", "proxy_error")
            resp_headers = _filter_headers(upstream.headers)
            resp_headers["X-QwenImage-Frontend"] = frontend_header
            resp_headers["X-QwenImage-Quality-Gate"] = "disabled"
            return Response(
                upstream.content,
                status_code=upstream.status_code,
                headers=resp_headers,
                media_type=upstream.headers.get("content-type"),
            )

        max_attempts = 1 + opts.get("max_retries", CONFIG.max_retries)
        strict = opts.get("strict", CONFIG.strict)
        min_std = opts.get("min_std", CONFIG.min_std)
        min_sharp = opts.get("min_sharpness", CONFIG.min_sharpness)
        max_cb = opts.get("max_checkerboard", CONFIG.max_checkerboard)
        want_vlm_judge = opts.get("vlm_judge", CONFIG.vlm_judge)
        edit_prompt = next((v for k, v in new_fields if k == "prompt"), "")
        base_seed = DEFAULT_SEED
        for k, v in new_fields:
            if k == "seed":
                try:
                    base_seed = int(v)
                except ValueError:
                    base_seed = DEFAULT_SEED
                break

        started = time.monotonic()
        best: tuple[qwen_image_gate.GateReport, bytes, dict[str, str], str | None, int] | None = None
        attempts = 0
        for attempt in range(1, max_attempts + 1):
            if attempt > 1 and time.monotonic() - started > CONFIG.retry_budget:
                LOGGER.warning("edits retry budget %.0fs exhausted after %d attempts", CONFIG.retry_budget, attempts)
                break
            attempts = attempt
            if attempt == 1:
                attempt_fields = new_fields
            else:
                new_seed = str((base_seed + (attempt - 1) * 1009) & 0x7FFFFFFF)
                has_seed = any(k == "seed" for k, _ in new_fields)
                attempt_fields = [(k, new_seed if k == "seed" else v) for k, v in new_fields]
                if not has_seed:
                    attempt_fields.append(("seed", new_seed))
            try:
                upstream = await client.post(url, files=_build_parts(attempt_fields))
            except Exception as exc:
                if best is not None:
                    break
                return _error(502, f"Upstream Qwen-Image unreachable: {exc}", "proxy_error")
            resp_headers = _filter_headers(upstream.headers)
            ctype = upstream.headers.get("content-type")
            if upstream.status_code != 200:
                if best is not None:
                    break
                resp_headers["X-QwenImage-Frontend"] = frontend_header
                resp_headers["X-QwenImage-Quality-Gate"] = "skipped-upstream-error"
                return Response(upstream.content, status_code=upstream.status_code, headers=resp_headers, media_type=ctype)

            report = await asyncio.to_thread(
                _evaluate_response_images,
                upstream.content,
                ctype or "",
                expected_size=expected_size,
                min_std=min_std,
                min_sharpness=min_sharp,
                max_checkerboard=max_cb,
            )
            if report.passed and want_vlm_judge and edit_prompt:
                report = await _run_vlm_alignment_judge(
                    client,
                    prompt=edit_prompt,
                    body=upstream.content,
                    content_type=ctype or "",
                    base_report=report,
                )
            if best is None or report.score > best[0].score:
                best = (report, upstream.content, resp_headers, ctype, attempt)
            if report.passed:
                break
            LOGGER.warning(
                "edits quality_gate=fail attempt=%d/%d reasons=%s %s",
                attempt,
                max_attempts,
                ",".join(report.reasons),
                report.header_summary(),
            )

    assert best is not None
    report, content, resp_headers, ctype, best_attempt = best
    if report.passed:
        status = "pass" if best_attempt == 1 else "healed"
    else:
        status = "fail-best-effort"
        if strict:
            return _error(
                502,
                "Edited image failed quality gate after retries",
                "quality_gate_error",
                attempts=attempts,
                reasons=list(report.reasons),
                summary=report.header_summary(),
            )
        resp_headers["X-QwenImage-Quality-Reason"] = ",".join(report.reasons)
    resp_headers.update(
        {
            "X-QwenImage-Frontend": frontend_header,
            "X-QwenImage-Quality-Gate": status,
            "X-QwenImage-Quality-Attempts": str(attempts),
            "X-QwenImage-Quality-Score": report.header_summary(),
        }
    )
    LOGGER.info("edits quality_gate=%s attempt=%d/%d %s", status, best_attempt, attempts, report.header_summary())
    return Response(content, status_code=200, headers=resp_headers, media_type=ctype)


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
async def passthrough(full_path: str, request: Request) -> Response:
    return await _proxy_raw(request)
