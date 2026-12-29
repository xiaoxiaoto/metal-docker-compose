# SPDX-License-Identifier: Apache-2.0
"""Transparent server-side YuE2-3B quality gate & auto-ABC planning sidecar.

Flow:
  Nginx (@yue2) -> lifecycle proxy (127.0.0.1:9000)
    -> path_upstreams[/v1/audio/speech] -> this sidecar (127.0.0.1:9015)
    -> YuE2 main service (127.0.0.1:9004) for /v1/completions (ABC) & /v1/audio/speech.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
import httpx

import yue2_gate

logging.basicConfig(
    level=os.environ.get("YUE2_GATE_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [yue2-gate] %(message)s",
)
LOGGER = logging.getLogger("yue2_3b_gate")

SELECTOR_HEADER = "X-Model-Lifecycle-Service"
YUE2_SERVICE = "yue2-3b"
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
        "auto_abc",
        "gate",
        "asr",
        "max_retries",
        "abc_max_retries",
        "strict",
        "check_truncated",
        "min_lyric_cov",
    }
)
AUTO_UNLOAD_MODES = frozenset({"auto", "true", "false"})
DEFAULT_SEED = 42
SHORT_BUDGET_THRESHOLD = 500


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


def _env_unload_mode(name: str, default: str = "auto") -> str:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in AUTO_UNLOAD_MODES:
        return raw
    raise ValueError(f"{name} 必须是 auto / true / false 之一")


def _default_model_dir() -> str:
    return str(Path.home() / ".cache" / "modelscope" / "hub" / "models" / "m-a-p" / "YuE2-3B")


def _default_planning_dir() -> str:
    return str((Path(__file__).resolve().parent.parent / "yue2-3b").resolve())


@dataclass(frozen=True)
class Config:
    upstream_url: str
    lifecycle_url: str
    model_dir: str
    planning_dir: str
    preprocess: bool
    auto_abc: bool
    gate: bool
    check_truncated: bool
    asr: bool
    asr_model: str
    asr_timeout: float
    asr_min_free_gib: float
    asr_auto_unload: str
    min_lyric_cov: float
    max_retries: int
    abc_max_retries: int
    strict: bool
    retry_budget: float
    upstream_timeout: float
    low_mem_gib: float
    host_low_mem_gib: float

    @classmethod
    def from_env(cls) -> Config:
        return cls(
            upstream_url=os.environ.get("YUE2_GATE_UPSTREAM_URL", "http://127.0.0.1:9004").rstrip("/"),
            lifecycle_url=os.environ.get("YUE2_GATE_LIFECYCLE_URL", "http://127.0.0.1:9000").rstrip("/"),
            model_dir=os.environ.get("YUE2_GATE_MODEL_DIR", _default_model_dir()).strip(),
            planning_dir=os.environ.get("YUE2_GATE_PLANNING_DIR", _default_planning_dir()).strip(),
            preprocess=_env_bool("YUE2_GATE_PREPROCESS", True),
            auto_abc=_env_bool("YUE2_GATE_AUTO_ABC", True),
            gate=_env_bool("YUE2_GATE_QUALITY_GATE", True),
            check_truncated=_env_bool("YUE2_GATE_CHECK_TRUNCATED", True),
            asr=_env_bool("YUE2_GATE_ASR_GATE", False),
            asr_model=os.environ.get("YUE2_GATE_ASR_MODEL", "moss-transcribe-diarize").strip(),
            asr_timeout=_env_float("YUE2_GATE_ASR_TIMEOUT", 300.0, 10.0),
            asr_min_free_gib=_env_float("YUE2_GATE_ASR_MIN_FREE_GIB", 12.0, 2.0),
            asr_auto_unload=_env_unload_mode("YUE2_GATE_ASR_AUTO_UNLOAD", "auto"),
            min_lyric_cov=_env_float("YUE2_GATE_MIN_LYRIC_COV", 0.20, 0.0),
            max_retries=_env_int("YUE2_GATE_MAX_RETRIES", 2, 0, 5),
            abc_max_retries=_env_int("YUE2_GATE_ABC_MAX_RETRIES", 2, 0, 5),
            strict=_env_bool("YUE2_GATE_STRICT", False),
            retry_budget=_env_float("YUE2_GATE_RETRY_BUDGET", 900.0, 30.0),
            upstream_timeout=_env_float("YUE2_GATE_UPSTREAM_TIMEOUT", 1740.0, 30.0),
            low_mem_gib=_env_float("YUE2_GATE_LOW_MEM_GIB", 4.0, 1.0),
            host_low_mem_gib=_env_float("YUE2_GATE_HOST_LOW_MEM_GIB", 16.0, 4.0),
        )


CONFIG = Config.from_env()
app = FastAPI(title="YuE2-3B Quality Gate Sidecar", docs_url=None, redoc_url=None)


def _load_planning_module() -> Any:
    if CONFIG.planning_dir and CONFIG.planning_dir not in sys.path:
        sys.path.insert(0, CONFIG.planning_dir)
    import yue2_planning

    return yue2_planning


def _model_tiktoken_ready() -> bool:
    path = Path(CONFIG.model_dir).expanduser() / "qwen.tiktoken"
    return path.is_file() and path.stat().st_size > 0


def _filter_headers(headers: Any) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_HEADERS}


def _error(status: int, message: str, kind: str = "invalid_request_error", **extra: Any) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, **extra}})


def _header_truncated(headers: dict[str, str]) -> bool:
    for k, v in headers.items():
        if k.lower() == "x-audio-truncated":
            return v.strip().lower() in ("1", "true", "yes")
    return False


def _options(payload: dict[str, Any]) -> dict[str, Any]:
    raw = payload.pop("gate", None)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("gate 必须是 JSON 对象")
    unknown = set(raw.keys()) - OPTION_KEYS
    if unknown:
        raise ValueError(f"gate 包含不支持的字段: {', '.join(sorted(unknown))}")
    for key in ("preprocess", "auto_abc", "gate", "asr", "strict", "check_truncated"):
        if key in raw and not isinstance(raw[key], bool):
            raise ValueError(f"gate.{key} 必须是布尔值")
    for key in ("max_retries", "abc_max_retries"):
        if key in raw:
            val = raw[key]
            if type(val) is not int or not 0 <= val <= 5:
                raise ValueError(f"gate.{key} 必须是 0..5 的整数")
    if "min_lyric_cov" in raw:
        val = raw["min_lyric_cov"]
        if type(val) not in (int, float) or not 0.0 <= float(val) <= 1.0:
            raise ValueError("gate.min_lyric_cov 必须是 0..1 的数值")
    return raw


def _attempt_payload(payload: dict[str, Any], attempt: int) -> dict[str, Any]:
    out = json.loads(json.dumps(payload))
    if attempt <= 1:
        return out
    base_seed = out.get("seed")
    if type(base_seed) is not int:
        base_seed = DEFAULT_SEED
    out["seed"] = (base_seed + (attempt - 1) * 1009) & 0x7FFFFFFF
    return out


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
        return _error(502, f"Upstream YuE2 service unreachable: {exc}", "proxy_error")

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


async def _host_free_gib(client: httpx.AsyncClient) -> float | None:
    try:
        resp = await client.get(f"{CONFIG.lifecycle_url}/_lifecycle/status", timeout=5.0)
        if resp.status_code == 200:
            data = resp.json()
            val = data.get("host_free_gib")
            if isinstance(val, (int, float)):
                return float(val)
    except Exception:
        pass
    return None


def _mem_available_gib() -> float | None:
    try:
        import psutil

        return psutil.virtual_memory().available / (1024.0**3)
    except Exception:
        return None


def _should_unload(mode: str, host_free_gib: float | None) -> bool:
    if mode == "true":
        return True
    if mode == "false":
        return False
    if host_free_gib is not None and host_free_gib < CONFIG.host_low_mem_gib:
        return True
    avail = _mem_available_gib()
    return avail is not None and avail < CONFIG.low_mem_gib


async def _unload_asr(client: httpx.AsyncClient) -> None:
    try:
        await client.post(
            f"{CONFIG.lifecycle_url}/_lifecycle/unload",
            json={"service": CONFIG.asr_model},
            timeout=30.0,
        )
    except Exception as exc:
        LOGGER.warning("ASR auto-unload skipped: %s", exc)


async def _transcribe_wav(client: httpx.AsyncClient, wav: bytes) -> str | None:
    host_free = await _host_free_gib(client)
    if host_free is not None and host_free < CONFIG.asr_min_free_gib:
        LOGGER.info("skipping ASR lyric check: host_free_gib=%.2f < %.2f", host_free, CONFIG.asr_min_free_gib)
        return None
    resp = await client.post(
        f"{CONFIG.lifecycle_url}/v1/audio/transcriptions",
        headers={SELECTOR_HEADER: CONFIG.asr_model},
        data={
            "model": CONFIG.asr_model,
            "response_format": "json",
            "temperature": "0",
            "max_completion_tokens": "2048",
        },
        files={"file": ("yue2.wav", wav, "audio/wav")},
        timeout=CONFIG.asr_timeout,
    )
    if resp.status_code != 200:
        LOGGER.warning("ASR lyric check returned HTTP %d", resp.status_code)
        return None
    data = resp.json()
    text = data.get("text")
    return text if isinstance(text, str) else None


async def _plan_abc(
    client: httpx.AsyncClient,
    *,
    model_name: str,
    style: str,
    lyrics: str,
    cot: str,
    base_seed: int,
    max_attempts: int,
) -> tuple[str, int, int]:
    """Run native /v1/completions ABC planning and require natural ABC_END termination."""
    if not _model_tiktoken_ready():
        raise RuntimeError(f"YuE2 model_dir 缺少 qwen.tiktoken: {CONFIG.model_dir}")
    planning = _load_planning_module()
    last_err = "unknown"
    for attempt in range(1, max_attempts + 1):
        seed = base_seed if attempt == 1 else ((base_seed + (attempt - 1) * 7919) & 0x7FFFFFFF)
        req_body = await asyncio.to_thread(
            planning.build_abc_request,
            CONFIG.model_dir,
            {"style": style, "lyrics": lyrics, "cot": cot, "seed": seed},
            model_name=model_name,
        )
        resp = await client.post(
            f"{CONFIG.upstream_url}/v1/completions",
            headers={"Content-Type": "application/json"},
            content=json.dumps(req_body, ensure_ascii=False).encode(),
        )
        if resp.status_code != 200:
            last_err = f"HTTP {resp.status_code}"
            LOGGER.warning("ABC planning attempt=%d/%d failed: %s", attempt, max_attempts, last_err)
            continue
        try:
            extracted = await asyncio.to_thread(planning.extract_abc, resp.json(), CONFIG.model_dir)
            return extracted["abc"], attempt, len(extracted["abc_token_ids"])
        except Exception as exc:
            last_err = str(exc)
            LOGGER.warning("ABC planning attempt=%d/%d rejected: %s", attempt, max_attempts, last_err)
    raise RuntimeError(f"ABC 规划在 {max_attempts} 次尝试内均未自然结束: {last_err}")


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
    gate_val = response.headers.get("X-Yue2-Quality-Gate")
    if not gate_val:
        return response
    provenance, bucket = _classify_provenance(gate_val, response.status_code)
    response.headers.setdefault("X-Quality-Gate", gate_val)
    response.headers.setdefault("X-Quality-Provenance", provenance)
    for src, dst in (
        ("X-Yue2-Quality-Attempts", "X-Quality-Attempts"),
        ("X-Yue2-Quality-Score", "X-Quality-Score"),
        ("X-Yue2-Quality-Reason", "X-Quality-Reason"),
    ):
        val = response.headers.get(src)
        if val:
            response.headers.setdefault(dst, val)
    reason_raw = response.headers.get("X-Yue2-Quality-Reason", "")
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
            "service": "yue2-3b",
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
        "scope": "yue2-3b-gate",
        "preprocess": CONFIG.preprocess,
        "auto_abc": CONFIG.auto_abc,
        "model_tiktoken_ready": _model_tiktoken_ready(),
        "quality_gate": CONFIG.gate,
        "check_truncated": CONFIG.check_truncated,
        "asr_gate": CONFIG.asr,
        "asr_model": CONFIG.asr_model,
        "max_retries": CONFIG.max_retries,
        "abc_max_retries": CONFIG.abc_max_retries,
        "strict": CONFIG.strict,
    }


@app.post("/v1/audio/speech")
async def speech(request: Request) -> Response:
    body = await request.body()
    selector = request.headers.get(SELECTOR_HEADER, "").strip()
    if selector and selector != YUE2_SERVICE:
        return await _proxy_raw(request, body)
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return await _proxy_raw(request, body)
    if not isinstance(payload, dict) or not isinstance(payload.get("input"), str):
        return await _proxy_raw(request, body)

    try:
        opts = _options(payload)
    except ValueError as exc:
        return _error(400, str(exc))

    if opts.get("preprocess", CONFIG.preprocess):
        prep = yue2_gate.preprocess_inputs(payload["input"], payload.get("instructions"))
        if not yue2_gate.strip_section_tags(prep.lyrics):
            return _error(400, "input 经歌词预处理后为空")
        payload["input"] = prep.lyrics
        if prep.instructions is not None:
            payload["instructions"] = prep.instructions
        frontend_header = prep.header_summary()
    else:
        frontend_header = "disabled"

    extra = payload.get("extra_params")
    cot = extra.get("cot", "off") if isinstance(extra, dict) else "off"
    need_abc = (
        opts.get("auto_abc", CONFIG.auto_abc)
        and cot in ("full", "melody")
        and isinstance(extra, dict)
        and not (isinstance(extra.get("abc"), str) and extra["abc"].strip())
    )
    abc_header = "off"
    if cot in ("full", "melody") and not need_abc:
        abc_header = "client-supplied"

    fmt = str(payload.get("response_format") or "wav").lower()
    gate_on = opts.get("gate", CONFIG.gate) and fmt == "wav" and payload.get("stream") is not True
    use_asr = opts.get("asr", CONFIG.asr)
    strict = opts.get("strict", CONFIG.strict)
    min_lyric_cov = float(opts.get("min_lyric_cov", CONFIG.min_lyric_cov))

    max_new_tokens = payload.get("max_new_tokens")
    if "check_truncated" in opts:
        check_truncated = bool(opts["check_truncated"])
    else:
        check_truncated = CONFIG.check_truncated and (
            type(max_new_tokens) is not int or max_new_tokens >= SHORT_BUDGET_THRESHOLD
        )

    base_seed = payload.get("seed") if type(payload.get("seed")) is int else DEFAULT_SEED
    url = f"{CONFIG.upstream_url}/v1/audio/speech"
    req_headers = {"Content-Type": "application/json"}

    async with httpx.AsyncClient(timeout=CONFIG.upstream_timeout) as client:
        if need_abc:
            instructions = payload.get("instructions")
            if not isinstance(instructions, str) or not instructions.strip():
                return _error(400, "自动 ABC 规划需要非空 instructions 风格描述")
            abc_max = 1 + int(opts.get("abc_max_retries", CONFIG.abc_max_retries))
            try:
                abc_text, abc_attempt, abc_tokens = await _plan_abc(
                    client,
                    model_name=str(payload.get("model") or YUE2_SERVICE),
                    style=instructions,
                    lyrics=payload["input"],
                    cot=cot,
                    base_seed=base_seed,
                    max_attempts=abc_max,
                )
            except Exception as exc:
                return _error(502, str(exc), "abc_planning_error")
            extra["abc"] = abc_text
            abc_header = f"planned;attempt={abc_attempt};tokens={abc_tokens}"
            LOGGER.info("auto ABC planning succeeded: %s", abc_header)

        if not gate_on:
            stream_client = httpx.AsyncClient(timeout=CONFIG.upstream_timeout)
            try:
                upstream = await stream_client.send(
                    stream_client.build_request(
                        "POST",
                        url,
                        headers=req_headers,
                        content=json.dumps(payload, ensure_ascii=False).encode(),
                    ),
                    stream=True,
                )
            except Exception as exc:
                await stream_client.aclose()
                return _error(502, f"Upstream YuE2 service unreachable: {exc}", "proxy_error")
            resp_headers = _filter_headers(upstream.headers)
            resp_headers["X-Yue2-Frontend"] = frontend_header
            resp_headers["X-Yue2-ABC"] = abc_header
            resp_headers["X-Yue2-Quality-Gate"] = (
                "disabled" if not opts.get("gate", CONFIG.gate) else "bypassed-stream-or-format"
            )

            async def _stream() -> Any:
                try:
                    async for chunk in upstream.aiter_raw():
                        yield chunk
                finally:
                    await upstream.aclose()
                    await stream_client.aclose()

            return StreamingResponse(_stream(), status_code=upstream.status_code, headers=resp_headers)

        max_attempts = 1 + int(opts.get("max_retries", CONFIG.max_retries))
        started = time.monotonic()
        best: tuple[yue2_gate.GateReport, bytes, dict[str, str], int] | None = None
        attempts = 0
        asr_used = False
        try:
            for attempt in range(1, max_attempts + 1):
                if attempt > 1 and time.monotonic() - started > CONFIG.retry_budget:
                    LOGGER.warning("retry budget %.0fs exhausted after %d attempts", CONFIG.retry_budget, attempts)
                    break
                attempts = attempt
                attempt_body = _attempt_payload(payload, attempt)
                try:
                    upstream = await client.post(
                        url,
                        headers=req_headers,
                        content=json.dumps(attempt_body, ensure_ascii=False).encode(),
                    )
                except Exception as exc:
                    if best is not None:
                        break
                    return _error(502, f"Upstream YuE2 service unreachable: {exc}", "proxy_error")
                resp_headers = _filter_headers(upstream.headers)
                if upstream.status_code != 200:
                    if best is not None:
                        break
                    resp_headers["X-Yue2-Frontend"] = frontend_header
                    resp_headers["X-Yue2-ABC"] = abc_header
                    resp_headers["X-Yue2-Quality-Gate"] = "skipped-upstream-error"
                    return Response(upstream.content, status_code=upstream.status_code, headers=resp_headers)

                wav_bytes = upstream.content
                asr_text: str | None = None
                if use_asr:
                    try:
                        asr_text = await _transcribe_wav(client, wav_bytes)
                        if asr_text is not None:
                            asr_used = True
                    except Exception as exc:
                        LOGGER.warning("ASR lyric check failed on attempt=%d: %s", attempt, exc)

                report = await asyncio.to_thread(
                    yue2_gate.evaluate_yue2_wav,
                    wav_bytes,
                    truncated=_header_truncated(resp_headers),
                    check_truncated=check_truncated,
                    lyrics=payload["input"],
                    asr_text=asr_text,
                    min_lyric_cov=min_lyric_cov,
                )
                if best is None or report.score > best[0].score:
                    best = (report, wav_bytes, resp_headers, attempt)
                if report.passed:
                    break
                LOGGER.warning(
                    "quality_gate=fail attempt=%d/%d reasons=%s %s",
                    attempt,
                    max_attempts,
                    ",".join(report.reasons),
                    report.header_summary(),
                )
        finally:
            if asr_used:
                host_free = await _host_free_gib(client) if CONFIG.asr_auto_unload == "auto" else None
                if _should_unload(CONFIG.asr_auto_unload, host_free):
                    await _unload_asr(client)

    assert best is not None
    report, wav, resp_headers, best_attempt = best
    if report.passed:
        status = "pass" if best_attempt == 1 else "healed"
    else:
        status = "fail-best-effort"
        if strict:
            return _error(
                502,
                "Generated YuE2 audio failed quality gate after self-healing retries",
                "quality_gate_error",
                attempts=attempts,
                reasons=list(report.reasons),
                summary=report.header_summary(),
            )
        resp_headers["X-Yue2-Quality-Reason"] = ",".join(report.reasons)
    LOGGER.info(
        "quality_gate=%s attempt=%d/%d abc=%s %s",
        status,
        best_attempt,
        attempts,
        abc_header,
        report.header_summary(),
    )
    resp_headers.update(
        {
            "X-Yue2-Frontend": frontend_header,
            "X-Yue2-ABC": abc_header,
            "X-Yue2-Quality-Gate": status,
            "X-Yue2-Quality-Attempts": str(attempts),
            "X-Yue2-Quality-Score": report.header_summary(),
        }
    )
    return Response(wav, status_code=200, headers=resp_headers)


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
async def passthrough(full_path: str, request: Request) -> Response:
    return await _proxy_raw(request)
