# SPDX-License-Identifier: Apache-2.0
"""Transparent server-side Higgs TTS podcast sidecar.

Sits between Nginx (@higgs) and model_lifecycle.py (9000):
  - Non-speech requests (GET /v1/models?model=...) are proxied verbatim without waking Higgs.
  - POST /v1/audio/speech: deterministic podcast-tts-production text frontend (symbol cleanup,
    official control-token rules, layered polyphone / proper-noun glossary) BEFORE waking Higgs.
  - Non-streaming WAV responses pass an internalized output gate (signal + optional ASR
    content check through moss-transcribe-diarize) with bounded seed/temperature self-healing.
  - Streaming or non-WAV responses are preprocessed only and streamed back unbuffered.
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

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import httpx

import audio_gate
import text_frontend

logging.basicConfig(
    level=os.environ.get("HIGGS_PODCAST_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("higgs_tts_3_podcast")

SELECTOR_HEADER = "X-Model-Lifecycle-Service"
TTS_SERVICE = "higgs-audio-v3-tts-4b"
HOP_HEADERS = frozenset(
    {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
     "transfer-encoding", "upgrade", "host", "content-length"}
)
OPTION_KEYS = frozenset({
    "preprocess", "smooth_periods", "neutral_style", "stability",
    "gate", "asr", "utmos", "polish", "deesser", "tempo", "best_of_n", "max_retries", "strict", "warmup",
})
WARMUP_MODES = frozenset({"off", "auto", "always"})


AUTO_UNLOAD_MODES = frozenset({"auto", "true", "false"})


def _env_unload_mode(name: str, default: str = "auto") -> str:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return "true"
    if raw in ("0", "false", "no", "off"):
        return "false"
    if raw == "auto":
        return "auto"
    raise ValueError(f"{name} 必须是 auto / true / false 之一")


def _mem_available_gib() -> float | None:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except OSError:
        pass
    try:
        import psutil
        return float(psutil.virtual_memory().available) / (1024.0 ** 3)
    except Exception:
        return None


def _should_unload(mode: str, low_mem_gib: float, host_low_mem_gib: float, host_free_gib: float | None) -> bool:
    if mode == "true":
        return True
    if mode == "false":
        return False
    if host_free_gib is not None and host_free_gib < host_low_mem_gib:
        return True
    avail = _mem_available_gib()
    return avail is not None and avail < low_mem_gib


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return default if not raw else raw in ("1", "true", "yes", "on")


def _env_float(name: str, default: float, minimum: float) -> float:
    try:
        return max(minimum, float(os.environ.get(name, "") or default))
    except ValueError:
        return default


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        return max(minimum, min(maximum, int(os.environ.get(name, "") or default)))
    except ValueError:
        return default


def _env_optional_stability(name: str, default: float | None = 0.68) -> float | None:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("off", "none", "false"):
        return None
    val = float(raw)
    if not 0.0 <= val <= 1.0:
        raise ValueError(f"{name} 必须在 0.0..1.0 之间或为 off")
    return val


def _apply_stability_defaults(payload: dict[str, Any], stability: float | None) -> None:
    """Map stability (0.0..1.0, default 0.68 -> temp=0.71, top_p=0.90) into extra_params if unset."""
    if stability is None:
        return
    extra = payload.get("extra_params")
    if extra is None:
        extra = {}
        payload["extra_params"] = extra
    if not isinstance(extra, dict):
        return
    if "temperature" not in extra:
        extra["temperature"] = round(1.05 - 0.50 * stability, 3)
    if "top_p" not in extra:
        extra["top_p"] = round(0.97 - 0.10 * stability, 3)


@dataclass(frozen=True)
class Config:
    upstream_url: str
    lifecycle_url: str
    preprocess: bool
    smooth_periods: bool
    neutral_style: bool
    stability: float | None
    gate: bool
    asr: bool
    asr_model: str
    asr_timeout: float
    asr_auto_unload: str
    wavlm_auto_unload: str
    utmos: bool
    utmos_auto_unload: str
    polish: bool
    deesser: bool
    tempo: float
    best_of_n: int
    target_utmos: float
    low_mem_gib: float
    host_low_mem_gib: float
    max_retries: int
    strict: bool
    warmup: str
    upstream_timeout: float
    retry_budget: float

    @classmethod
    def from_env(cls) -> "Config":
        warmup = os.environ.get("HIGGS_PODCAST_WARMUP", "auto").strip().lower() or "auto"
        if warmup not in WARMUP_MODES:
            raise ValueError(f"HIGGS_PODCAST_WARMUP 必须是 {', '.join(sorted(WARMUP_MODES))} 之一")
        lifecycle_url = os.environ.get("HIGGS_PODCAST_LIFECYCLE_URL", "http://127.0.0.1:9000").rstrip("/")
        upstream_url = os.environ.get("HIGGS_PODCAST_UPSTREAM_URL", "http://127.0.0.1:9003").rstrip("/")
        return cls(
            upstream_url=upstream_url,
            lifecycle_url=lifecycle_url,
            preprocess=_env_bool("HIGGS_PODCAST_PREPROCESS", True),
            smooth_periods=_env_bool("HIGGS_PODCAST_SMOOTH_PERIODS", True),
            neutral_style=_env_bool("HIGGS_PODCAST_NEUTRAL_STYLE", False),
            stability=_env_optional_stability("HIGGS_PODCAST_STABILITY", 0.68),
            gate=_env_bool("HIGGS_PODCAST_QUALITY_GATE", True),
            asr=_env_bool("HIGGS_PODCAST_ASR_GATE", True),
            asr_model=os.environ.get("HIGGS_PODCAST_ASR_MODEL", "moss-transcribe-diarize").strip(),
            asr_timeout=_env_float("HIGGS_PODCAST_ASR_TIMEOUT", 300.0, 10.0),
            asr_auto_unload=_env_unload_mode("HIGGS_PODCAST_ASR_AUTO_UNLOAD", "auto"),
            wavlm_auto_unload=_env_unload_mode("HIGGS_PODCAST_WAVLM_AUTO_UNLOAD", "auto"),
            utmos=_env_bool("HIGGS_PODCAST_UTMOS_GATE", True),
            utmos_auto_unload=_env_unload_mode("HIGGS_PODCAST_UTMOS_AUTO_UNLOAD", "auto"),
            polish=_env_bool("HIGGS_PODCAST_POLISH", True),
            deesser=_env_bool("HIGGS_PODCAST_DEESSER", False),
            tempo=min(1.5, _env_float("HIGGS_PODCAST_TEMPO", 1.07, 0.8)),
            best_of_n=_env_int("HIGGS_PODCAST_BEST_OF_N", 1, 1, 3),
            target_utmos=_env_float("HIGGS_PODCAST_TARGET_UTMOS", 3.6, 2.5),
            low_mem_gib=_env_float("HIGGS_PODCAST_LOW_MEM_GIB", 4.0, 0.5),
            host_low_mem_gib=_env_float("HIGGS_PODCAST_HOST_LOW_MEM_GIB", 16.0, 1.0),
            max_retries=_env_int("HIGGS_PODCAST_QUALITY_MAX_RETRIES", 2, 0, 4),
            strict=_env_bool("HIGGS_PODCAST_QUALITY_STRICT", False),
            warmup=warmup,
            upstream_timeout=_env_float("HIGGS_PODCAST_UPSTREAM_TIMEOUT", 1260.0, 30.0),
            retry_budget=_env_float("HIGGS_PODCAST_RETRY_BUDGET", 540.0, 0.0),
        )


CONFIG = Config.from_env()
app = FastAPI(title="Higgs TTS 3 Podcast Sidecar")


def _filter_headers(headers: Any) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_HEADERS}


def _error(status: int, message: str, kind: str = "invalid_request_error", **extra: Any) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, **extra}})


async def _proxy_raw(request: Request, body: bytes | None = None) -> Response:
    url = f"{CONFIG.upstream_url}{request.url.path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"
    client = httpx.AsyncClient(timeout=CONFIG.upstream_timeout)
    try:
        upstream = await client.send(
            client.build_request(
                request.method, url, headers=_filter_headers(request.headers),
                content=body if body is not None else await request.body(),
            ),
            stream=True,
        )
    except Exception as exc:
        await client.aclose()
        return _error(502, f"Upstream lifecycle proxy unreachable: {exc}", "proxy_error")

    async def _stream() -> Any:
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()
            await client.aclose()

    return StreamingResponse(_stream(), status_code=upstream.status_code, headers=_filter_headers(upstream.headers))


async def _host_free_gib(client: httpx.AsyncClient) -> float | None:
    try:
        resp = await client.get(f"{CONFIG.lifecycle_url}/_lifecycle/status", timeout=5.0)
        if resp.status_code == 200:
            val = resp.json().get("host_free_gib")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
    except Exception:
        return None
    return None


async def _unload_asr(client: httpx.AsyncClient) -> None:
    try:
        resp = await client.post(
            f"{CONFIG.lifecycle_url}/_lifecycle/unload",
            headers={SELECTOR_HEADER: CONFIG.asr_model},
            timeout=65.0,
        )
        if resp.status_code == 200:
            LOGGER.info("auto-unloaded ASR service=%s to preserve unified memory", CONFIG.asr_model)
        else:
            LOGGER.warning("ASR auto-unload returned HTTP %d: %s", resp.status_code, resp.text[:200])
    except Exception as exc:
        LOGGER.warning("ASR auto-unload skipped: %s", exc)


async def _transcribe(client: httpx.AsyncClient, wav: bytes) -> tuple[str, list[dict[str, Any]]]:
    resp = await client.post(
        f"{CONFIG.lifecycle_url}/v1/audio/transcriptions",
        headers={SELECTOR_HEADER: CONFIG.asr_model},
        data={"model": CONFIG.asr_model, "response_format": "diarized_json", "temperature": "0"},
        files={"file": ("tts.wav", wav, "audio/wav")},
        timeout=CONFIG.asr_timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    text = data.get("text")
    if not isinstance(text, str):
        raise ValueError("ASR response missing text")
    raw_segs = data.get("segments")
    segments = [s for s in raw_segs if isinstance(s, dict)] if isinstance(raw_segs, list) else []
    return text, segments


def _extract_ref_wav(payload: dict[str, Any]) -> bytes | None:
    raw = payload.get("ref_audio")
    if not isinstance(raw, str) or not raw.strip():
        return None
    s = raw.strip()
    if s.startswith("data:"):
        if "," not in s:
            return None
        header, b64 = s.split(",", 1)
        if "wav" not in header.lower() and "audio" not in header.lower():
            return None
        s = b64
    elif s.startswith(("http://", "https://", "/")):
        return None
    try:
        decoded = base64.b64decode(s, validate=False)
    except Exception:
        return None
    return decoded if decoded[:4] == b"RIFF" else None


def _header_truncated(headers: dict[str, str]) -> bool:
    for k, v in headers.items():
        if k.lower() == "x-audio-truncated":
            return v.strip().lower() == "true"
    return False


async def _evaluate(client: httpx.AsyncClient, wav: bytes, tts_text: str, readable: str,
                    asr_equiv: list[tuple[str, str]], use_asr: bool,
                    ref_wav: bytes | None = None,
                    truncated: bool = False,
                    use_utmos: bool = True) -> audio_gate.GateReport:
    metrics, reasons = await asyncio.to_thread(audio_gate.signal_metrics, wav, tts_text)
    if truncated:
        reasons.append("audio_truncated")
    asr_state = "off"
    # L0 fast early-exit: skip expensive neural/ASR gates on undecodable/silent/runaway-tail/truncated/severe-clipping audio.
    fatal = (
        truncated
        or any(r.startswith(("undecodable_wav", "too_short", "silent", "eos_drag")) for r in reasons)
        or metrics.get("clip_pct", 0.0) > 1.0
    )
    if ref_wav is not None and not fatal:
        spk_metrics, spk_reasons = await asyncio.to_thread(audio_gate.speaker_similarity_metrics, wav, ref_wav)
        metrics.update(spk_metrics)
        reasons += spk_reasons
    if use_utmos and not fatal:
        utmos_m, utmos_r = await asyncio.to_thread(audio_gate.utmos_metrics, wav, tts_text)
        metrics.update(utmos_m)
        reasons += utmos_r
    if use_asr and not fatal and audio_gate.count_syllables(readable) >= 2:
        if len(wav) > 24 * 1024 * 1024:
            asr_state = "skipped-too-large"
        else:
            try:
                asr_text, _ = await _transcribe(client, wav)
                metrics.update(audio_gate.analyze_alignment(readable, asr_text, asr_equiv))
                metrics["asr_rep"] = float(audio_gate.detect_asr_repetition(readable, asr_text, asr_equiv))
                metrics["word_splits"] = float(len(audio_gate.detect_word_split_breaks(readable, asr_text)))
                metrics["mis_phrasing"] = float(audio_gate.count_severe_mis_phrasing(readable, asr_text))
                reasons += audio_gate.content_reasons(metrics)
                asr_state = "on"
            except Exception as exc:  # ASR availability must not block TTS delivery.
                LOGGER.warning("ASR gate skipped: %s", exc)
                asr_state = "skipped-error"
    return audio_gate.build_report(metrics, reasons, asr_state)


def _options(payload: dict[str, Any]) -> dict[str, Any]:
    raw = payload.pop("podcast", None)
    if raw is None:
        return {}
    if not isinstance(raw, dict) or set(raw) - OPTION_KEYS:
        raise ValueError(f"podcast 选项必须是对象，且只能包含：{', '.join(sorted(OPTION_KEYS))}")
    for key in ("preprocess", "smooth_periods", "neutral_style", "gate", "asr", "utmos", "polish", "deesser", "strict"):
        if key in raw and not isinstance(raw[key], bool):
            raise ValueError(f"podcast.{key} 必须是布尔值")
    if "best_of_n" in raw and (type(raw["best_of_n"]) is not int or not 1 <= raw["best_of_n"] <= 3):
        raise ValueError("podcast.best_of_n 必须是 1..3 的整数")
    if "stability" in raw and raw["stability"] is not None:
        v = raw["stability"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
            raise ValueError("podcast.stability 必须是 0.0..1.0 的数值或 null")
        raw["stability"] = float(v)
    if "tempo" in raw:
        v = raw["tempo"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.8 <= float(v) <= 1.5:
            raise ValueError("podcast.tempo 必须是 0.8..1.5 的数值")
        raw["tempo"] = float(v)
    if "max_retries" in raw and (type(raw["max_retries"]) is not int or not 0 <= raw["max_retries"] <= 4):
        raise ValueError("podcast.max_retries 必须是 0..4 的整数")
    if "warmup" in raw:
        if not isinstance(raw["warmup"], str) or raw["warmup"].strip().lower() not in WARMUP_MODES:
            raise ValueError(f"podcast.warmup 必须是 {', '.join(sorted(WARMUP_MODES))} 之一")
        raw["warmup"] = raw["warmup"].strip().lower()
    return raw


def _attempt_payload(payload: dict[str, Any], attempt: int) -> dict[str, Any]:
    if attempt == 1:
        return payload
    out = json.loads(json.dumps(payload))
    if isinstance(out.get("input"), str):
        out["input"] = text_frontend.stabilize_for_retry(out["input"])
    base_seed = out.get("seed") if type(out.get("seed")) is int else 42
    out["seed"] = (base_seed + (attempt - 1) * 1009) & 0x7FFFFFFF
    extra = out.get("extra_params") if isinstance(out.get("extra_params"), dict) else {}
    base_temp = extra.get("temperature")
    base_temp = float(base_temp) if isinstance(base_temp, (int, float)) and not isinstance(base_temp, bool) else 0.75
    extra["temperature"] = round(max(0.55, base_temp - 0.07 * (attempt - 1)), 3)
    out["extra_params"] = extra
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
    gate_val = response.headers.get("X-Higgs-Quality-Gate")
    if not gate_val:
        return response
    provenance, bucket = _classify_provenance(gate_val, response.status_code)
    response.headers.setdefault("X-Quality-Gate", gate_val)
    response.headers.setdefault("X-Quality-Provenance", provenance)
    for src, dst in (
        ("X-Higgs-Quality-Attempts", "X-Quality-Attempts"),
        ("X-Higgs-Quality-Score", "X-Quality-Score"),
        ("X-Higgs-Quality-Reason", "X-Quality-Reason"),
    ):
        val = response.headers.get(src)
        if val:
            response.headers.setdefault(dst, val)
    reason_raw = response.headers.get("X-Higgs-Quality-Reason", "")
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
            "service": "higgs-audio-v3-tts-4b",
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
        "scope": "higgs-tts-3-podcast",
        "preprocess": CONFIG.preprocess,
        "smooth_periods": CONFIG.smooth_periods,
        "neutral_style": CONFIG.neutral_style,
        "stability": CONFIG.stability,
        "quality_gate": CONFIG.gate,
        "asr_gate": CONFIG.asr,
        "asr_model": CONFIG.asr_model,
        "asr_auto_unload": CONFIG.asr_auto_unload,
        "max_retries": CONFIG.max_retries,
        "strict": CONFIG.strict,
        "warmup": CONFIG.warmup,
        "wavlm_sv": audio_gate.wavlm_available(),
        "wavlm_auto_unload": CONFIG.wavlm_auto_unload,
        "utmos_gate": CONFIG.utmos,
        "utmos_available": audio_gate.utmos_available(),
        "utmos_auto_unload": CONFIG.utmos_auto_unload,
        "polish": CONFIG.polish,
        "deesser": CONFIG.deesser,
        "tempo": CONFIG.tempo,
        "best_of_n": CONFIG.best_of_n,
        "target_utmos": CONFIG.target_utmos,
        "ort_provider": audio_gate._ort_provider_mode(),
        "low_mem_gib": CONFIG.low_mem_gib,
        "host_low_mem_gib": CONFIG.host_low_mem_gib,
    }


@app.post("/v1/audio/speech")
async def speech(request: Request) -> Response:
    body = await request.body()
    selector = request.headers.get(SELECTOR_HEADER, "").strip()
    if selector and selector != TTS_SERVICE:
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

    asr_equiv = list(text_frontend.DEFAULT_ASR_EQUIV)
    raw_input = payload["input"]
    if opts.get("preprocess", CONFIG.preprocess):
        frontend = text_frontend.preprocess(
            raw_input,
            smooth_periods=opts.get("smooth_periods", CONFIG.smooth_periods),
            neutral_style=opts.get("neutral_style", CONFIG.neutral_style),
        )
        if not text_frontend.strip_tokens(frontend.tts_text):
            return _error(400, "input 经文本预处理后为空")
        payload["input"] = frontend.tts_text
        frontend_header = frontend.header_summary()
        readable = frontend.readable_text
        LOGGER.info("frontend %s raw_len=%d tts_len=%d", frontend_header, len(raw_input), len(frontend.tts_text))
    else:
        frontend_header = "disabled"
        readable = text_frontend.strip_tokens(raw_input)

    stability = opts["stability"] if "stability" in opts else CONFIG.stability
    _apply_stability_defaults(payload, stability)

    url = f"{CONFIG.upstream_url}/v1/audio/speech"
    headers = {"Content-Type": "application/json"}
    fmt = str(payload.get("response_format") or "wav").lower()
    gate_on = opts.get("gate", CONFIG.gate) and fmt == "wav" and payload.get("stream") is not True

    if not gate_on:
        client = httpx.AsyncClient(timeout=CONFIG.upstream_timeout)
        try:
            upstream = await client.send(
                client.build_request("POST", url, headers=headers, content=json.dumps(payload, ensure_ascii=False).encode()),
                stream=True,
            )
        except Exception as exc:
            await client.aclose()
            return _error(502, f"Upstream lifecycle proxy unreachable: {exc}", "proxy_error")
        resp_headers = _filter_headers(upstream.headers)
        resp_headers["X-Higgs-Frontend"] = frontend_header
        resp_headers["X-Higgs-Quality-Gate"] = "disabled" if not opts.get("gate", CONFIG.gate) else "bypassed-stream-or-format"

        async def _stream() -> Any:
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()
                await client.aclose()

        return StreamingResponse(_stream(), status_code=upstream.status_code, headers=resp_headers)

    use_asr = opts.get("asr", CONFIG.asr)
    use_utmos = opts.get("utmos", CONFIG.utmos)
    use_polish = opts.get("polish", CONFIG.polish)
    use_deesser = opts.get("deesser", CONFIG.deesser)
    target_tempo = opts.get("tempo", CONFIG.tempo)
    best_of_n = opts.get("best_of_n", CONFIG.best_of_n)
    strict = opts.get("strict", CONFIG.strict)
    warmup_mode = opts.get("warmup", CONFIG.warmup)
    ref_wav = _extract_ref_wav(payload)
    max_attempts = max(1 + opts.get("max_retries", CONFIG.max_retries), best_of_n)
    started = time.monotonic()
    best: tuple[audio_gate.GateReport, bytes, dict[str, str], int, str, float] | None = None
    attempts = 0
    asr_used = False
    last_attempt_failed = False
    async with httpx.AsyncClient(timeout=CONFIG.upstream_timeout) as client:
        try:
            for attempt in range(1, max_attempts + 1):
                if attempt > 1 and time.monotonic() - started > CONFIG.retry_budget:
                    LOGGER.warning("retry budget %.0fs exhausted after %d attempts", CONFIG.retry_budget, attempts)
                    break
                attempts = attempt
                attempt_body = _attempt_payload(payload, attempt)
                # Only trigger warmup prefix/trim on failure-recovery retries, never on best-of-N sampling.
                want_warmup = warmup_mode == "always" or (warmup_mode == "auto" and last_attempt_failed)
                warmup_state = "off"
                warmup_cut_s = 0.0
                wav_candidate: bytes | None = None
                resp_headers: dict[str, str] = {}

                if want_warmup:
                    if not use_asr:
                        warmup_state = "bypassed-no-asr"
                    else:
                        chosen = text_frontend.choose_warmup_prefix(readable)
                        if chosen is None:
                            warmup_state = "skipped-collision"
                        else:
                            prefix_tag, warmup_plain = chosen
                            cand_idx = next(
                                (i + 1 for i, (_, p) in enumerate(text_frontend.WARMUP_CANDIDATES) if p == warmup_plain), 0
                            )
                            warmup_body = json.loads(json.dumps(attempt_body))
                            warmup_body["input"] = text_frontend.apply_warmup_prefix(warmup_body["input"], prefix_tag)
                            if type(warmup_body.get("max_new_tokens")) is int:
                                warmup_body["max_new_tokens"] = warmup_body["max_new_tokens"] + 96
                            try:
                                upstream = await client.post(
                                    url, headers=headers,
                                    content=json.dumps(warmup_body, ensure_ascii=False).encode(),
                                )
                            except Exception as exc:
                                if best is not None:
                                    break
                                return _error(502, f"Upstream Higgs service unreachable: {exc}", "proxy_error")
                            resp_headers = _filter_headers(upstream.headers)
                            if upstream.status_code != 200:
                                if best is not None:
                                    break
                                resp_headers["X-Higgs-Frontend"] = frontend_header
                                resp_headers["X-Higgs-Quality-Gate"] = "skipped-upstream-error"
                                resp_headers["X-Higgs-Warmup"] = "skipped-upstream-error"
                                return Response(upstream.content, status_code=upstream.status_code, headers=resp_headers)
                            try:
                                asr_used = True
                                _, segs = await _transcribe(client, upstream.content)
                                trimmed = await asyncio.to_thread(
                                    audio_gate.trim_warmup_wav,
                                    upstream.content, segs, warmup_plain, readable, asr_equiv,
                                )
                            except Exception as exc:
                                LOGGER.warning("warmup trim ASR failed on attempt=%d: %s", attempt, exc)
                                trimmed = None
                            if trimmed is not None:
                                wav_candidate, trim_meta = trimmed
                                warmup_cut_s = float(trim_meta.get("cut_s", 0.0))
                                warmup_state = f"trimmed;idx={cand_idx};cut_s={warmup_cut_s:.2f}"
                                LOGGER.info("warmup trimmed phrase=%s idx=%d cut_s=%.2f warmup_end=%.2f next_start=%.2f",
                                            warmup_plain, cand_idx, trim_meta["cut_s"],
                                            trim_meta["warmup_end_s"], trim_meta["next_start_s"])
                            else:
                                LOGGER.warning("warmup trim ambiguous on attempt=%d (phrase=%s); falling back to plain synthesis",
                                               attempt, warmup_plain)
                                warmup_state = "fallback"

                if wav_candidate is None:
                    try:
                        upstream = await client.post(
                            url, headers=headers,
                            content=json.dumps(attempt_body, ensure_ascii=False).encode(),
                        )
                    except Exception as exc:
                        if best is not None:
                            break
                        return _error(502, f"Upstream Higgs service unreachable: {exc}", "proxy_error")
                    resp_headers = _filter_headers(upstream.headers)
                    if upstream.status_code != 200:
                        if best is not None:
                            break
                        resp_headers["X-Higgs-Frontend"] = frontend_header
                        resp_headers["X-Higgs-Quality-Gate"] = "skipped-upstream-error"
                        resp_headers["X-Higgs-Warmup"] = warmup_state
                        return Response(upstream.content, status_code=upstream.status_code, headers=resp_headers)
                    wav_candidate = upstream.content

                report = await _evaluate(
                    client, wav_candidate, payload["input"], readable, asr_equiv, use_asr,
                    ref_wav=ref_wav, truncated=_header_truncated(resp_headers),
                    use_utmos=use_utmos,
                )
                if report.asr == "on":
                    asr_used = True
                def _rank_key(rep: audio_gate.GateReport) -> tuple[int, float, float]:
                    return (1 if rep.passed else 0, rep.score, rep.metrics.get("utmos", 0.0))

                if best is None or _rank_key(report) > _rank_key(best[0]):
                    best = (report, wav_candidate, resp_headers, attempt, warmup_state, warmup_cut_s)
                if report.passed:
                    last_attempt_failed = False
                    cur_utmos = report.metrics.get("utmos")
                    want_more_bon = (
                        attempt < best_of_n
                        and use_utmos
                        and cur_utmos is not None
                        and cur_utmos < CONFIG.target_utmos
                    )
                    if not want_more_bon:
                        break
                    LOGGER.info(
                        "best_of_n attempt=%d/%d passed but utmos=%.2f < target=%.2f; sampling another candidate",
                        attempt, best_of_n, cur_utmos, CONFIG.target_utmos,
                    )
                    continue
                last_attempt_failed = True
                LOGGER.warning("quality_gate=fail attempt=%d/%d warmup=%s reasons=%s %s", attempt, max_attempts,
                               warmup_state, ",".join(report.reasons), report.header_summary())
        finally:
            utmos_used = use_utmos and audio_gate.utmos_available()
            need_host_probe = (
                (asr_used and CONFIG.asr_auto_unload == "auto")
                or (ref_wav is not None and CONFIG.wavlm_auto_unload == "auto")
                or (utmos_used and CONFIG.utmos_auto_unload == "auto")
            )
            host_free = await _host_free_gib(client) if need_host_probe else None
            if asr_used and _should_unload(CONFIG.asr_auto_unload, CONFIG.low_mem_gib, CONFIG.host_low_mem_gib, host_free):
                await _unload_asr(client)
            if ref_wav is not None and _should_unload(CONFIG.wavlm_auto_unload, CONFIG.low_mem_gib, CONFIG.host_low_mem_gib, host_free):
                await asyncio.to_thread(audio_gate.release_wavlm)
                LOGGER.info("auto-released WavLM ONNX session (mode=%s host_free_gib=%s)",
                            CONFIG.wavlm_auto_unload, host_free)
            if utmos_used and _should_unload(CONFIG.utmos_auto_unload, CONFIG.low_mem_gib, CONFIG.host_low_mem_gib, host_free):
                await asyncio.to_thread(audio_gate.release_utmos)
                LOGGER.info("auto-released UTMOS ONNX session (mode=%s host_free_gib=%s)",
                            CONFIG.utmos_auto_unload, host_free)

    assert best is not None
    report, wav, resp_headers, best_attempt, best_warmup, best_warmup_cut_s = best
    if report.passed:
        status = "pass" if best_attempt == 1 else "healed"
    else:
        status = "fail-best-effort"
        if strict:
            return _error(502, "Generated speech failed internalized quality gate after self-healing retries",
                          "quality_gate_error", attempts=attempts, reasons=list(report.reasons),
                          summary=report.header_summary(), warmup=best_warmup)
        resp_headers["X-Higgs-Quality-Reason"] = ",".join(report.reasons)

    cut_map: list[tuple[float, float, float]] = []
    applied_tempo = 1.0
    polish_header = "off"
    if use_polish and not any(r.startswith("undecodable_wav") for r in report.reasons):
        raw_before_polish = wav
        wav, p_meta, cut_map = await asyncio.to_thread(
            audio_gate.polish_audio, raw_before_polish, payload["input"], tempo=target_tempo, deesser=use_deesser,
        )
        applied_tempo = float(p_meta.get("tempo", 1.0))
        tempo_downgraded = False
        # Guard aggressive tempo (>1.12x) against WSOLA naturalness drop: re-check UTMOS and fall back to 1.07x if degraded.
        if (
            use_utmos
            and applied_tempo > 1.12
            and audio_gate.utmos_available()
            and "low_utmos" not in report.reasons
        ):
            _, post_u_reasons = await asyncio.to_thread(audio_gate.utmos_metrics, wav, payload["input"])
            if "low_utmos" in post_u_reasons:
                LOGGER.warning("post-polish UTMOS dropped below floor at tempo=%.2fx; downgrading to 1.07x", applied_tempo)
                wav, p_meta, cut_map = await asyncio.to_thread(
                    audio_gate.polish_audio, raw_before_polish, payload["input"], tempo=1.07, deesser=use_deesser,
                )
                applied_tempo = float(p_meta.get("tempo", 1.0))
                tempo_downgraded = True
        if p_meta["hp_hz"] == 0.0 and p_meta["cuts"] == 0.0 and abs(applied_tempo - 1.0) < 1e-3:
            polish_header = "fallback"
        else:
            polish_header = f"applied;hp={int(p_meta['hp_hz'])}Hz;cuts={int(p_meta['cuts'])};trimmed_s={p_meta['trimmed_s']:.2f}"
            if abs(applied_tempo - 1.0) >= 1e-3:
                polish_header += f";tempo={applied_tempo:.2f}x" + ("(fallback)" if tempo_downgraded else "")

    # Sync X-Audio-Duration-Seconds and X-Word-Timestamps to the exact final WAV after warmup/polish/atempo.
    if best_warmup_cut_s > 0.0 or cut_map or abs(applied_tempo - 1.0) >= 1e-3:
        try:
            final_x, final_sr, _, _ = audio_gate.decode_wav(wav)
            final_dur_s = len(final_x) / float(final_sr or 1)
            for hdr_key in list(resp_headers):
                if hdr_key.lower() == "x-audio-duration-seconds":
                    resp_headers[hdr_key] = f"{final_dur_s:.3f}"
                    break
        except Exception:
            pass
        for hdr_key in list(resp_headers):
            if hdr_key.lower() == "x-word-timestamps":
                try:
                    parsed_ts = json.loads(resp_headers[hdr_key])
                    remapped = audio_gate.remap_timestamps(
                        parsed_ts, cut_map, offset_s=best_warmup_cut_s, tempo=applied_tempo,
                    )
                    encoded_ts = json.dumps(remapped)
                    if len(encoded_ts) <= 4096:
                        resp_headers[hdr_key] = encoded_ts
                except Exception as exc:
                    LOGGER.warning("word timestamp remap skipped: %s", exc)
                break

    LOGGER.info("quality_gate=%s attempt=%d/%d warmup=%s polish=%s %s", status, best_attempt, attempts,
                best_warmup, polish_header, report.header_summary())
    resp_headers.update({
        "X-Higgs-Frontend": frontend_header,
        "X-Higgs-Quality-Gate": status,
        "X-Higgs-Quality-Attempts": str(attempts),
        "X-Higgs-Quality-Score": report.header_summary(),
        "X-Higgs-Warmup": best_warmup,
        "X-Higgs-Audio-Polish": polish_header,
    })
    return Response(wav, status_code=200, headers=resp_headers)


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
async def passthrough(full_path: str, request: Request) -> Response:
    return await _proxy_raw(request)
