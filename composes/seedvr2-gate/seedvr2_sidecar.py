# SPDX-License-Identifier: Apache-2.0
"""Transparent server-side SeedVR2 7B FP16 pre-gate & reference quality gate sidecar.

Flow:
  Nginx (@seedvr2) -> lifecycle proxy (127.0.0.1:9000)
    -> path_upstreams[/v1/images/edits, /v1/videos/sync] -> this sidecar (127.0.0.1:9016)
    -> SeedVR2 main service (127.0.0.1:9008).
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

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
import httpx

import seedvr2_gate

logging.basicConfig(
    level=os.environ.get("SEEDVR2_GATE_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [seedvr2-gate] %(message)s",
)
LOGGER = logging.getLogger("seedvr2_gate")

SELECTOR_HEADER = "X-Model-Lifecycle-Service"
SEEDVR2_SERVICE = "seedvr2"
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
        "gate",
        "max_retries",
        "strict",
        "remux_audio",
        "min_psnr_db",
        "min_ssim",
        "max_color_drift",
    }
)
DEFAULT_SEED = 7723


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
    remux_audio: bool
    max_retries: int
    strict: bool
    min_image_psnr_db: float
    min_image_ssim: float
    min_video_psnr_db: float
    min_video_ssim: float
    max_color_drift: float
    retry_budget: float
    upstream_timeout: float

    @classmethod
    def from_env(cls) -> Config:
        return cls(
            upstream_url=os.environ.get("SEEDVR2_GATE_UPSTREAM_URL", "http://127.0.0.1:9008").rstrip("/"),
            preprocess=_env_bool("SEEDVR2_GATE_PREPROCESS", True),
            gate=_env_bool("SEEDVR2_GATE_QUALITY_GATE", True),
            remux_audio=_env_bool("SEEDVR2_GATE_REMUX_AUDIO", True),
            max_retries=_env_int("SEEDVR2_GATE_MAX_RETRIES", 2, 0, 5),
            strict=_env_bool("SEEDVR2_GATE_STRICT", False),
            min_image_psnr_db=_env_float("SEEDVR2_GATE_MIN_IMAGE_PSNR", 16.0, 0.0),
            min_image_ssim=_env_float("SEEDVR2_GATE_MIN_IMAGE_SSIM", 0.55, 0.0),
            min_video_psnr_db=_env_float("SEEDVR2_GATE_MIN_VIDEO_PSNR", 15.0, 0.0),
            min_video_ssim=_env_float("SEEDVR2_GATE_MIN_VIDEO_SSIM", 0.50, 0.0),
            max_color_drift=_env_float("SEEDVR2_GATE_MAX_COLOR_DRIFT", 35.0, 1.0),
            retry_budget=_env_float("SEEDVR2_GATE_RETRY_BUDGET", 900.0, 30.0),
            upstream_timeout=_env_float("SEEDVR2_GATE_UPSTREAM_TIMEOUT", 1740.0, 30.0),
        )


CONFIG = Config.from_env()
app = FastAPI(title="SeedVR2 Quality Gate Sidecar", docs_url=None, redoc_url=None)


def _filter_headers(headers: Any) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_HEADERS}


def _error(status: int, message: str, kind: str = "invalid_request_error", **extra: Any) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, **extra}})


def _parse_options(raw_val: str | None) -> dict[str, Any]:
    if not raw_val:
        return {}
    try:
        parsed = json.loads(raw_val)
    except json.JSONDecodeError as exc:
        raise ValueError(f"gate 字段必须是合法 JSON 对象: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("gate 必须是 JSON 对象")
    unknown = set(parsed.keys()) - OPTION_KEYS
    if unknown:
        raise ValueError(f"gate 包含不支持的字段: {', '.join(sorted(unknown))}")
    for key in ("preprocess", "gate", "strict", "remux_audio"):
        if key in parsed and not isinstance(parsed[key], bool):
            raise ValueError(f"gate.{key} 必须是布尔值")
    if "max_retries" in parsed:
        val = parsed["max_retries"]
        if type(val) is not int or not 0 <= val <= 5:
            raise ValueError("gate.max_retries 必须是 0..5 的整数")
    for key in ("min_psnr_db", "min_ssim", "max_color_drift"):
        if key in parsed:
            val = parsed[key]
            if type(val) not in (int, float) or float(val) < 0:
                raise ValueError(f"gate.{key} 必须是非负数值")
    return parsed


async def _proxy_raw(request: Request, body: bytes | None = None) -> Response:
    url = f"{CONFIG.upstream_url}{request.url.path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"
    payload = await request.body() if body is None else body
    headers = _filter_headers(request.headers)
    client = httpx.AsyncClient(timeout=CONFIG.upstream_timeout)
    try:
        upstream = await client.send(
            client.build_request(request.method, url, headers=headers, content=payload),
            stream=True,
        )
    except Exception as exc:
        await client.aclose()
        return _error(502, f"Upstream SeedVR2 service unreachable: {exc}", "proxy_error")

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
    )


async def _read_multipart(request: Request) -> tuple[list[tuple[str, str]], list[tuple[str, tuple[str, bytes, str]]]]:
    form = await request.form()
    fields: list[tuple[str, str]] = []
    files: list[tuple[str, tuple[str, bytes, str]]] = []
    for key, val in form.multi_items():
        if hasattr(val, "read"):
            data = await val.read()
            filename = getattr(val, "filename", None) or "upload.bin"
            ctype = getattr(val, "content_type", None) or "application/octet-stream"
            files.append((key, (filename, data, ctype)))
        else:
            fields.append((key, str(val)))
    return fields, files


def _get_field(fields: list[tuple[str, str]], key: str) -> str | None:
    for k, v in fields:
        if k == key:
            return v
    return None


def _set_field(fields: list[tuple[str, str]], key: str, value: str) -> list[tuple[str, str]]:
    out = [(k, v) for k, v in fields if k != key]
    out.append((key, value))
    return out


def _remove_field(fields: list[tuple[str, str]], key: str) -> list[tuple[str, str]]:
    return [(k, v) for k, v in fields if k != key]


def _attempt_fields(fields: list[tuple[str, str]], attempt: int, max_attempts: int) -> list[tuple[str, str]]:
    if attempt <= 1:
        return list(fields)
    out = list(fields)
    raw_seed = _get_field(out, "seed")
    try:
        base_seed = int(raw_seed) if raw_seed is not None else DEFAULT_SEED
    except ValueError:
        base_seed = DEFAULT_SEED
    new_seed = (base_seed + (attempt - 1) * 1009) & 0x7FFFFFFF
    out = _set_field(out, "seed", str(new_seed))
    if attempt == max_attempts and max_attempts >= 2:
        out = _set_field(out, "generator_device", "cpu")
    return out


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
    gate_val = response.headers.get("X-SeedVR2-Quality-Gate")
    if not gate_val:
        return response
    provenance, bucket = _classify_provenance(gate_val, response.status_code)
    response.headers.setdefault("X-Quality-Gate", gate_val)
    response.headers.setdefault("X-Quality-Provenance", provenance)
    for src, dst in (
        ("X-SeedVR2-Quality-Attempts", "X-Quality-Attempts"),
        ("X-SeedVR2-Quality-Score", "X-Quality-Score"),
        ("X-SeedVR2-Quality-Reason", "X-Quality-Reason"),
    ):
        val = response.headers.get(src)
        if val:
            response.headers.setdefault(dst, val)
    reason_raw = response.headers.get("X-SeedVR2-Quality-Reason", "")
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
            "service": "seedvr2",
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
        "scope": "seedvr2-gate",
        "preprocess": CONFIG.preprocess,
        "quality_gate": CONFIG.gate,
        "remux_audio": CONFIG.remux_audio,
        "max_retries": CONFIG.max_retries,
        "strict": CONFIG.strict,
        "ffmpeg": bool(seedvr2_gate.find_binary("ffmpeg")),
        "ffprobe": bool(seedvr2_gate.find_binary("ffprobe")),
    }


@app.post("/v1/images/edits")
async def images_edits(request: Request) -> Response:
    selector = request.headers.get(SELECTOR_HEADER, "").strip()
    if selector and selector != SEEDVR2_SERVICE:
        return await _proxy_raw(request)
    ctype = request.headers.get("content-type", "").lower()
    if "multipart/form-data" not in ctype:
        return await _proxy_raw(request)

    fields, files = await _read_multipart(request)
    try:
        opts = _parse_options(_get_field(fields, "gate"))
    except ValueError as exc:
        return _error(400, str(exc))
    fields = _remove_field(fields, "gate")

    img_entry = next((item for item in files if item[0] == "image"), None)
    if img_entry is None:
        return _error(400, "缺少 image 文件字段")
    _, (_, img_bytes, _) = img_entry

    try:
        ref_img = await asyncio.to_thread(seedvr2_gate.decode_image_rgb, img_bytes)
    except Exception as exc:
        return _error(400, f"无法解码输入图片: {exc}")

    if ref_img.width * ref_img.height > seedvr2_gate.MAX_FRAME_PIXELS:
        return _error(
            400,
            f"输入图片 {ref_img.width}x{ref_img.height} ({ref_img.width * ref_img.height} 像素) "
            f"超过 SeedVR2 单帧上限 {seedvr2_gate.MAX_FRAME_PIXELS} 像素",
        )

    frontend_notes: list[str] = []
    expected_size: tuple[int, int] | None = None
    if opts.get("preprocess", CONFIG.preprocess):
        raw_prompt = _get_field(fields, "prompt")
        if raw_prompt != " ":
            fields = _set_field(fields, "prompt", " ")
            frontend_notes.append("prompt_fixed=1")
        raw_size = _get_field(fields, "size")
        if raw_size:
            try:
                spec = seedvr2_gate.parse_and_align_size(raw_size)
            except ValueError as exc:
                return _error(400, str(exc))
            expected_size = (spec.width, spec.height)
            if spec.adjusted:
                fields = _set_field(fields, "size", spec.text)
                frontend_notes.append(f"size_aligned={spec.text}")
        frontend_header = "ok" if not frontend_notes else "ok;" + ";".join(frontend_notes)
    else:
        frontend_header = "disabled"
        raw_size = _get_field(fields, "size")
        if raw_size:
            try:
                spec = seedvr2_gate.parse_and_align_size(raw_size)
                expected_size = (spec.width, spec.height)
            except ValueError:
                pass

    url = f"{CONFIG.upstream_url}/v1/images/edits"
    gate_on = opts.get("gate", CONFIG.gate)
    strict = opts.get("strict", CONFIG.strict)
    max_attempts = 1 + (int(opts.get("max_retries", CONFIG.max_retries)) if gate_on else 0)
    min_psnr = float(opts.get("min_psnr_db", CONFIG.min_image_psnr_db))
    min_ssim = float(opts.get("min_ssim", CONFIG.min_image_ssim))
    max_drift = float(opts.get("max_color_drift", CONFIG.max_color_drift))

    started = time.monotonic()
    best: tuple[seedvr2_gate.GateReport, bytes, dict[str, str], int] | None = None
    attempts = 0

    async with httpx.AsyncClient(timeout=CONFIG.upstream_timeout) as client:
        for attempt in range(1, max_attempts + 1):
            if attempt > 1 and time.monotonic() - started > CONFIG.retry_budget:
                LOGGER.warning("image retry budget %.0fs exhausted after %d attempts", CONFIG.retry_budget, attempts)
                break
            attempts = attempt
            cur_fields = _attempt_fields(fields, attempt, max_attempts)
            try:
                multipart_parts: list[tuple[str, Any]] = [(k, (None, v)) for k, v in cur_fields]
                multipart_parts.extend(files)
                upstream = await client.post(url, files=multipart_parts)
            except Exception as exc:
                if best is not None:
                    break
                return _error(502, f"Upstream SeedVR2 service unreachable: {exc}", "proxy_error")

            resp_headers = _filter_headers(upstream.headers)
            if upstream.status_code != 200:
                if best is not None:
                    break
                resp_headers["X-SeedVR2-Frontend"] = frontend_header
                resp_headers["X-SeedVR2-Quality-Gate"] = "skipped-upstream-error"
                return Response(upstream.content, status_code=upstream.status_code, headers=resp_headers)

            if not gate_on:
                resp_headers["X-SeedVR2-Frontend"] = frontend_header
                resp_headers["X-SeedVR2-Quality-Gate"] = "disabled"
                return Response(upstream.content, status_code=200, headers=resp_headers)

            try:
                body_json = upstream.json()
                b64_img = body_json["data"][0]["b64_json"]
                out_img_bytes = base64.b64decode(b64_img, validate=True)
            except Exception:
                report = seedvr2_gate.GateReport(passed=False, score=0.0, reasons=("invalid_json_or_b64",), metrics={})
            else:
                report = await asyncio.to_thread(
                    seedvr2_gate.evaluate_image_output,
                    out_img_bytes,
                    ref_img,
                    expected_size=expected_size,
                    min_psnr_db=min_psnr,
                    min_ssim=min_ssim,
                    max_color_drift=max_drift,
                )

            if best is None or report.score > best[0].score:
                best = (report, upstream.content, resp_headers, attempt)
            if report.passed:
                break
            LOGGER.warning(
                "image quality_gate=fail attempt=%d/%d reasons=%s %s",
                attempt,
                max_attempts,
                ",".join(report.reasons),
                report.header_summary(),
            )

    assert best is not None
    report, raw_resp, resp_headers, best_attempt = best
    if report.passed:
        status = "pass" if best_attempt == 1 else "healed"
    else:
        status = "fail-best-effort"
        if strict:
            return _error(
                502,
                "SeedVR2 image output failed quality gate after self-healing retries",
                "quality_gate_error",
                attempts=attempts,
                reasons=list(report.reasons),
                summary=report.header_summary(),
            )
        resp_headers["X-SeedVR2-Quality-Reason"] = ",".join(report.reasons)
    LOGGER.info("image quality_gate=%s attempt=%d/%d %s", status, best_attempt, attempts, report.header_summary())
    resp_headers.update(
        {
            "X-SeedVR2-Frontend": frontend_header,
            "X-SeedVR2-Quality-Gate": status,
            "X-SeedVR2-Quality-Attempts": str(attempts),
            "X-SeedVR2-Quality-Score": report.header_summary(),
        }
    )
    return Response(raw_resp, status_code=200, headers=resp_headers)


@app.post("/v1/videos/sync")
async def videos_sync(request: Request) -> Response:
    selector = request.headers.get(SELECTOR_HEADER, "").strip()
    if selector and selector != SEEDVR2_SERVICE:
        return await _proxy_raw(request)
    ctype = request.headers.get("content-type", "").lower()
    if "multipart/form-data" not in ctype:
        return await _proxy_raw(request)

    fields, files = await _read_multipart(request)
    try:
        opts = _parse_options(_get_field(fields, "gate"))
    except ValueError as exc:
        return _error(400, str(exc))
    fields = _remove_field(fields, "gate")

    vid_idx = next((i for i, item in enumerate(files) if item[0] == "input_references"), None)
    if vid_idx is None:
        return _error(400, "缺少 input_references 视频文件字段")
    vid_key, (vid_name, raw_src_bytes, vid_ctype) = files[vid_idx]

    frontend_notes: list[str] = []
    expected_size: tuple[int, int] | None = None
    cfr_bytes = raw_src_bytes
    src_has_audio = False

    if opts.get("preprocess", CONFIG.preprocess):
        raw_prompt = _get_field(fields, "prompt")
        if raw_prompt != " ":
            fields = _set_field(fields, "prompt", " ")
            frontend_notes.append("prompt_fixed=1")
        raw_size = _get_field(fields, "size")
        if raw_size:
            try:
                spec = seedvr2_gate.parse_and_align_size(raw_size)
            except ValueError as exc:
                return _error(400, str(exc))
            expected_size = (spec.width, spec.height)
            if spec.adjusted:
                fields = _set_field(fields, "size", spec.text)
                frontend_notes.append(f"size_aligned={spec.text}")
        try:
            cfr_bytes, probe, converted = await asyncio.to_thread(seedvr2_gate.normalize_video_cfr, raw_src_bytes)
        except Exception as exc:
            return _error(400, f"无法解析输入视频: {exc}")
        src_has_audio = probe.has_audio
        if probe.width * probe.height > seedvr2_gate.MAX_FRAME_PIXELS:
            return _error(
                400,
                f"输入视频 {probe.width}x{probe.height} ({probe.width * probe.height} 像素) "
                f"超过 SeedVR2 单帧上限 {seedvr2_gate.MAX_FRAME_PIXELS} 像素",
            )
        if converted:
            files[vid_idx] = (vid_key, (vid_name, cfr_bytes, "video/mp4"))
            frontend_notes.append("vfr_to_cfr=1")
        frontend_header = "ok" if not frontend_notes else "ok;" + ";".join(frontend_notes)
    else:
        frontend_header = "disabled"
        raw_size = _get_field(fields, "size")
        if raw_size:
            try:
                spec = seedvr2_gate.parse_and_align_size(raw_size)
                expected_size = (spec.width, spec.height)
            except ValueError:
                pass

    url = f"{CONFIG.upstream_url}/v1/videos/sync"
    gate_on = opts.get("gate", CONFIG.gate)
    strict = opts.get("strict", CONFIG.strict)
    remux_audio = opts.get("remux_audio", CONFIG.remux_audio)
    max_attempts = 1 + (int(opts.get("max_retries", CONFIG.max_retries)) if gate_on else 0)
    min_psnr = float(opts.get("min_psnr_db", CONFIG.min_video_psnr_db))
    min_ssim = float(opts.get("min_ssim", CONFIG.min_video_ssim))
    max_drift = float(opts.get("max_color_drift", CONFIG.max_color_drift))

    started = time.monotonic()
    best: tuple[seedvr2_gate.GateReport, bytes, dict[str, str], int] | None = None
    attempts = 0

    async with httpx.AsyncClient(timeout=CONFIG.upstream_timeout) as client:
        for attempt in range(1, max_attempts + 1):
            if attempt > 1 and time.monotonic() - started > CONFIG.retry_budget:
                LOGGER.warning("video retry budget %.0fs exhausted after %d attempts", CONFIG.retry_budget, attempts)
                break
            attempts = attempt
            cur_fields = _attempt_fields(fields, attempt, max_attempts)
            try:
                multipart_parts: list[tuple[str, Any]] = [(k, (None, v)) for k, v in cur_fields]
                multipart_parts.extend(files)
                upstream = await client.post(url, files=multipart_parts)
            except Exception as exc:
                if best is not None:
                    break
                return _error(502, f"Upstream SeedVR2 service unreachable: {exc}", "proxy_error")

            resp_headers = _filter_headers(upstream.headers)
            if upstream.status_code != 200:
                if best is not None:
                    break
                resp_headers["X-SeedVR2-Frontend"] = frontend_header
                resp_headers["X-SeedVR2-Quality-Gate"] = "skipped-upstream-error"
                return Response(upstream.content, status_code=upstream.status_code, headers=resp_headers)

            out_bytes = upstream.content
            if not gate_on:
                remuxed = False
                if remux_audio and src_has_audio:
                    out_bytes, remuxed = await asyncio.to_thread(
                        seedvr2_gate.remux_source_audio, out_bytes, raw_src_bytes
                    )
                resp_headers["X-SeedVR2-Frontend"] = frontend_header
                resp_headers["X-SeedVR2-Quality-Gate"] = "disabled"
                resp_headers["X-SeedVR2-Audio-Remux"] = "remuxed" if remuxed else "none"
                return Response(out_bytes, status_code=200, headers=resp_headers)

            report = await asyncio.to_thread(
                seedvr2_gate.evaluate_video_output,
                out_bytes,
                cfr_bytes,
                expected_size=expected_size,
                min_psnr_db=min_psnr,
                min_ssim=min_ssim,
                max_color_drift=max_drift,
            )
            if best is None or report.score > best[0].score:
                best = (report, out_bytes, resp_headers, attempt)
            if report.passed:
                break
            LOGGER.warning(
                "video quality_gate=fail attempt=%d/%d reasons=%s %s",
                attempt,
                max_attempts,
                ",".join(report.reasons),
                report.header_summary(),
            )

    assert best is not None
    report, out_bytes, resp_headers, best_attempt = best
    if report.passed:
        status = "pass" if best_attempt == 1 else "healed"
    else:
        status = "fail-best-effort"
        if strict:
            return _error(
                502,
                "SeedVR2 video output failed quality gate after self-healing retries",
                "quality_gate_error",
                attempts=attempts,
                reasons=list(report.reasons),
                summary=report.header_summary(),
            )
        resp_headers["X-SeedVR2-Quality-Reason"] = ",".join(report.reasons)

    remuxed = False
    if remux_audio and src_has_audio:
        out_bytes, remuxed = await asyncio.to_thread(seedvr2_gate.remux_source_audio, out_bytes, raw_src_bytes)

    LOGGER.info(
        "video quality_gate=%s attempt=%d/%d remux=%s %s",
        status,
        best_attempt,
        attempts,
        remuxed,
        report.header_summary(),
    )
    resp_headers.update(
        {
            "X-SeedVR2-Frontend": frontend_header,
            "X-SeedVR2-Quality-Gate": status,
            "X-SeedVR2-Quality-Attempts": str(attempts),
            "X-SeedVR2-Quality-Score": report.header_summary(),
            "X-SeedVR2-Audio-Remux": "remuxed" if remuxed else "none",
        }
    )
    return Response(out_bytes, status_code=200, headers=resp_headers)


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
async def passthrough(full_path: str, request: Request) -> Response:
    return await _proxy_raw(request)
