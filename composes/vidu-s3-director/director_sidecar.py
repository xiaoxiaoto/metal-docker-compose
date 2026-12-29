# SPDX-License-Identifier: Apache-2.0
"""Transparent server-side Vidu-S3 Director sidecar.

Sits between Nginx (@viduavatar / @viduediting) and model_lifecycle.py (9000):
  - Non-video requests (e.g. GET /v1/models?model=...) are proxied verbatim to 9000
    without waking the heavy Metal video backends.
  - POST /v1/videos/sync and POST /v1/videos/stream automatically enhance plain
    natural-language prompts into upstream 7-section Avatar (or JSON timeline) /
    6-section Editing Markdown prompts BEFORE waking 9011 / 9012:
      L1: External OpenAI-compatible / DashScope VLM API (multimodal, zero local RAM)
      L2: Local gateway vLLM (default minicpm5-15b-a2.5b, with automatic /_lifecycle/unload)
      L3: Deterministic S3 Markdown rule fallback
  - Responses (including chunked fMP4/FLV streams) are streamed back with zero buffering
    and tagged with X-Vidu-Director.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import io
import json
import logging
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import httpx
from PIL import Image

from prompts import (
    AVATAR_SYSTEM_PROMPT_SINGLE,
    AVATAR_SYSTEM_PROMPT_TIMELINE,
    EDITING_SYSTEM_PROMPT,
    build_rule_fallback_prompt,
    is_structured_prompt,
    plan_avatar_segments,
    validate_enhanced_prompt,
)
from quality_gate import (
    QualityReport,
    evaluate_video_quality,
    extract_vlm_keyframes,
    merge_vlm_video_verdict,
    parse_vlm_video_verdict,
)

logging.basicConfig(
    level=os.environ.get("VIDU_DIRECTOR_LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
LOGGER = logging.getLogger("vidu_s3_director")

SELECTOR_HEADER = "X-Model-Lifecycle-Service"
SERVICE_TO_TASK = {
    "vidu-s3-avatar-mini": "avatar",
    "vidu-s3-editing-mini": "editing",
}
HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float, minimum: float = 1.0) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(minimum, value)


def _env_int(name: str, default: int, minimum: int = 0, maximum: int = 10) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


@dataclass(frozen=True)
class DirectorConfig:
    lifecycle_url: str
    avatar_upstream_url: str
    editing_upstream_url: str
    api_base: str
    api_key: str
    api_model: str
    external_timeout: float
    external_vision: bool
    local_enabled: bool
    local_model: str
    local_timeout: float
    local_auto_unload: bool
    local_swap: bool
    local_skip_on_error: bool
    local_unload_wait: float
    quality_gate_enabled: bool
    quality_max_retries: int
    quality_strict: bool
    quality_vlm_judge: bool
    quality_vlm_min_score: int
    upstream_timeout: float

    @property
    def external_configured(self) -> bool:
        return bool(self.api_base and self.api_key)

    @classmethod
    def from_env(cls) -> DirectorConfig:
        return cls(
            lifecycle_url=os.environ.get("VIDU_LIFECYCLE_URL", "http://host.docker.internal:9000").rstrip("/"),
            avatar_upstream_url=os.environ.get("VIDU_AVATAR_UPSTREAM_URL", "http://host.docker.internal:9011").rstrip("/"),
            editing_upstream_url=os.environ.get("VIDU_EDITING_UPSTREAM_URL", "http://host.docker.internal:9012").rstrip("/"),
            api_base=os.environ.get("VIDU_DIRECTOR_API_BASE", "").strip().rstrip("/"),
            api_key=os.environ.get("VIDU_DIRECTOR_API_KEY", "").strip(),
            api_model=os.environ.get("VIDU_DIRECTOR_MODEL", "qwen-vl-max").strip() or "qwen-vl-max",
            external_timeout=_env_float("VIDU_DIRECTOR_EXTERNAL_TIMEOUT", 60.0),
            external_vision=_env_bool("VIDU_DIRECTOR_VISION", True),
            local_enabled=_env_bool("VIDU_DIRECTOR_LOCAL_ENABLED", False),
            local_model=os.environ.get("VIDU_DIRECTOR_LOCAL_MODEL", "minicpm5-15b-a2.5b").strip()
            or "minicpm5-15b-a2.5b",
            local_timeout=_env_float("VIDU_DIRECTOR_LOCAL_TIMEOUT", 180.0),
            local_auto_unload=_env_bool("VIDU_DIRECTOR_LOCAL_AUTO_UNLOAD", True),
            local_swap=_env_bool("VIDU_DIRECTOR_LOCAL_SWAP", False),
            local_skip_on_error=_env_bool("VIDU_DIRECTOR_LOCAL_SKIP_ON_ERROR", True),
            local_unload_wait=_env_float("VIDU_DIRECTOR_LOCAL_UNLOAD_WAIT", 20.0),
            quality_gate_enabled=_env_bool("VIDU_DIRECTOR_QUALITY_GATE", True),
            quality_max_retries=_env_int("VIDU_DIRECTOR_QUALITY_MAX_RETRIES", 2, minimum=0, maximum=4),
            quality_strict=_env_bool("VIDU_DIRECTOR_QUALITY_STRICT", False),
            quality_vlm_judge=_env_bool("VIDU_DIRECTOR_VLM_JUDGE", False),
            quality_vlm_min_score=_env_int("VIDU_DIRECTOR_VLM_MIN_SCORE", 3, minimum=1, maximum=5),
            upstream_timeout=_env_float("VIDU_DIRECTOR_UPSTREAM_TIMEOUT", 4200.0),
        )


CONFIG = DirectorConfig.from_env()
_LOCAL_L2_LOCK = asyncio.Lock()
app = FastAPI(title="Vidu-S3 Director Sidecar", docs_url=None, redoc_url=None)


def _image_bytes_to_data_url(raw: bytes, max_side: int = 768) -> str | None:
    try:
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=82)
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception as exc:
        LOGGER.warning("Failed to encode image for VLM context: %s", exc)
        return None


def _extract_video_keyframes(raw_video: bytes, max_frames: int = 2) -> list[str]:
    """Extract evenly spaced JPEG keyframes from source video using ffmpeg."""
    if not raw_video:
        return []
    with tempfile.TemporaryDirectory(prefix="vidu-director-vid-") as tmp:
        tmp_dir = Path(tmp)
        src = tmp_dir / "source.mp4"
        src.write_bytes(raw_video)
        out_pattern = str(tmp_dir / "frame_%02d.jpg")
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-vf",
            "fps=1,scale='min(640,iw)':-2",
            "-frames:v",
            str(max_frames),
            "-q:v",
            "5",
            out_pattern,
        ]
        try:
            subprocess.run(cmd, check=True, timeout=15, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        except Exception as exc:
            LOGGER.warning("Keyframe extraction skipped: %s", exc)
            return []
        urls: list[str] = []
        for frame_path in sorted(tmp_dir.glob("frame_*.jpg"))[:max_frames]:
            url = _image_bytes_to_data_url(frame_path.read_bytes(), max_side=640)
            if url:
                urls.append(url)
        return urls


def _build_user_text(
    raw_prompt: str,
    *,
    task: str,
    duration: float | None,
    num_reference_images: int,
) -> str:
    if task == "avatar":
        dur = 4.0 if duration is None else float(duration)
        if dur > 5.0:
            segs = plan_avatar_segments(dur)
            seg_desc = ", ".join(f"[{s:.1f}, {e:.1f}]" for s, e in segs)
            return (
                f"Task: Vidu S3-Avatar multi-segment I2V.\n"
                f"Total duration: {dur:.1f} seconds.\n"
                f"Recommended segment boundaries: {seg_desc}.\n"
                f"Extra reference images: {num_reference_images}.\n"
                f"User instruction: {raw_prompt.strip()}\n"
                "Return ONLY the JSON timeline array."
            )
        return (
            f"Task: Vidu S3-Avatar single-segment I2V.\n"
            f"Duration: {dur:.1f} seconds.\n"
            f"Extra reference images: {num_reference_images}.\n"
            f"User instruction: {raw_prompt.strip()}\n"
            "Return ONLY the seven-section English Markdown prompt."
        )
    ref_line = (
        f"Reference images attached: {num_reference_images} (<Image1>"
        + (", <Image2>" if num_reference_images >= 2 else "")
        + ")."
        if num_reference_images > 0
        else "Reference images attached: 0 (text-guided TV2V edit)."
    )
    return (
        f"Task: Vidu S3-Editing.\n"
        f"{ref_line}\n"
        f"User edit instruction: {raw_prompt.strip()}\n"
        "Return ONLY the six-section English Markdown editing prompt."
    )


def _system_prompt_for(task: str, duration: float | None) -> str:
    if task == "avatar":
        dur = 4.0 if duration is None else float(duration)
        return AVATAR_SYSTEM_PROMPT_TIMELINE if dur > 5.0 else AVATAR_SYSTEM_PROMPT_SINGLE
    return EDITING_SYSTEM_PROMPT


def _extract_chat_content(payload: dict[str, Any]) -> str | None:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    return None


async def _call_external_vlm(
    raw_prompt: str,
    *,
    task: str,
    duration: float | None,
    image_urls: list[str],
    num_reference_images: int,
) -> str | None:
    if not CONFIG.external_configured:
        return None
    system_prompt = _system_prompt_for(task, duration)
    user_text = _build_user_text(
        raw_prompt,
        task=task,
        duration=duration,
        num_reference_images=num_reference_images,
    )
    if CONFIG.external_vision and image_urls:
        user_content: Any = [{"type": "text", "text": user_text}] + [
            {"type": "image_url", "image_url": {"url": url}} for url in image_urls
        ]
    else:
        user_content = user_text

    body = {
        "model": CONFIG.api_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.2,
        "max_tokens": 2048,
        "stream": False,
    }
    url = f"{CONFIG.api_base}/chat/completions"
    headers = {
        "Authorization": f"Bearer {CONFIG.api_key}",
        "Content-Type": "application/json",
    }
    try:
        async with httpx.AsyncClient(timeout=CONFIG.external_timeout) as client:
            resp = await client.post(url, json=body, headers=headers)
            resp.raise_for_status()
            content = _extract_chat_content(resp.json())
    except Exception as exc:
        LOGGER.warning("L1 external VLM call failed: %s", exc)
        return None

    if not content:
        LOGGER.warning("L1 external VLM returned empty content")
        return None
    validated = validate_enhanced_prompt(content, task=task, duration=duration)
    if validated is None:
        LOGGER.warning("L1 external VLM output failed S3 contract validation")
        return None
    return validated


async def _lifecycle_status(client: httpx.AsyncClient) -> dict[str, Any] | None:
    try:
        resp = await client.get(f"{CONFIG.lifecycle_url}/_lifecycle/status", timeout=5.0)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict):
                return data
    except Exception as exc:
        LOGGER.warning("Failed to query lifecycle status: %s", exc)
    return None


async def _lifecycle_unload(client: httpx.AsyncClient, service_name: str) -> bool:
    try:
        resp = await client.post(
            f"{CONFIG.lifecycle_url}/_lifecycle/unload",
            headers={SELECTOR_HEADER: service_name},
            timeout=65.0,
        )
        if resp.status_code == 200:
            LOGGER.info("Safely unloaded idle local service %s", service_name)
            return True
        LOGGER.info("Lifecycle unload for %s returned HTTP %s: %s", service_name, resp.status_code, resp.text[:200])
    except Exception as exc:
        LOGGER.warning("Lifecycle unload for %s failed: %s", service_name, exc)
    return False


async def _wait_service_cold(client: httpx.AsyncClient, service_name: str, timeout: float) -> bool:
    """Wait until lifecycle manager confirms a service has returned to cold state."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        status = await _lifecycle_status(client)
        services = status.get("services", {}) if isinstance(status, dict) else {}
        info = services.get(service_name, {}) if isinstance(services, dict) else {}
        if isinstance(info, dict) and info.get("state") == "cold":
            return True
        await asyncio.sleep(0.5)
    LOGGER.warning("Timed out waiting for %s to return to cold state", service_name)
    return False


async def _call_local_vllm(
    raw_prompt: str,
    *,
    task: str,
    target_service: str,
    duration: float | None,
    num_reference_images: int,
) -> str | None:
    if not CONFIG.local_enabled or not CONFIG.local_model:
        return None

    async with _LOCAL_L2_LOCK:
        async with httpx.AsyncClient(timeout=CONFIG.local_timeout) as client:
            status = await _lifecycle_status(client)
            services = status.get("services", {}) if isinstance(status, dict) else {}
            local_info = services.get(CONFIG.local_model) if isinstance(services, dict) else None
            if not isinstance(local_info, dict):
                LOGGER.info(
                    "Local director model %s is not registered in lifecycle manager; skipping L2",
                    CONFIG.local_model,
                )
                return None

            # Gate 1: Skip unhealthy / busy / stuck-starting / pinned local director model immediately
            local_state = local_info.get("state")
            if CONFIG.local_skip_on_error and local_state == "error":
                LOGGER.warning(
                    "Local director model %s is in error state (%s); skipping L2 immediately",
                    CONFIG.local_model,
                    local_info.get("last_error"),
                )
                return None
            if local_state in ("starting", "stopping") or local_info.get("inflight", 0) > 0:
                LOGGER.warning(
                    "Local director model %s is busy (%s, inflight=%s); skipping L2 immediately",
                    CONFIG.local_model,
                    local_state,
                    local_info.get("inflight"),
                )
                return None
            if local_info.get("pinned"):
                LOGGER.warning("Local director model %s is pinned; skipping L2", CONFIG.local_model)
                return None

            # Gate 2: Check all other active services to protect unified memory headroom
            for svc_name, svc_info in services.items():
                if not isinstance(svc_info, dict) or svc_name == CONFIG.local_model:
                    continue
                svc_state = svc_info.get("state")
                if svc_state not in ("ready", "starting", "stopping"):
                    continue
                if svc_name == target_service:
                    if svc_state == "ready" and CONFIG.local_swap and svc_info.get("inflight", 0) == 0:
                        if await _lifecycle_unload(client, target_service) and await _wait_service_cold(
                            client, target_service, CONFIG.local_unload_wait
                        ):
                            continue
                    LOGGER.info(
                        "Target %s is already %s; skipping local %s to preserve unified memory headroom",
                        target_service,
                        svc_state,
                        CONFIG.local_model,
                    )
                    return None
                LOGGER.info(
                    "Another model %s is %s; skipping local %s to avoid unified memory contention",
                    svc_name,
                    svc_state,
                    CONFIG.local_model,
                )
                return None

            system_prompt = _system_prompt_for(task, duration)
            user_text = _build_user_text(
                raw_prompt,
                task=task,
                duration=duration,
                num_reference_images=num_reference_images,
            )
            body: dict[str, Any] = {
                "model": CONFIG.local_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text},
                ],
                "temperature": 0.2,
                "max_tokens": 2048,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }

            content: str | None = None
            try:
                resp = await client.post(
                    f"{CONFIG.lifecycle_url}/v1/chat/completions",
                    json=body,
                    headers={
                        "Content-Type": "application/json",
                        SELECTOR_HEADER: CONFIG.local_model,
                    },
                )
                resp.raise_for_status()
                content = _extract_chat_content(resp.json())
            except Exception as exc:
                LOGGER.warning("L2 local vLLM (%s) call failed: %s", CONFIG.local_model, exc)
                return None
            finally:
                # Gate 3: Auto-unload local director model and confirm cold state before waking Vidu-S3
                if CONFIG.local_auto_unload:
                    if await _lifecycle_unload(client, CONFIG.local_model):
                        await _wait_service_cold(client, CONFIG.local_model, CONFIG.local_unload_wait)

    if not content:
        LOGGER.warning("L2 local vLLM (%s) returned empty content", CONFIG.local_model)
        return None
    validated = validate_enhanced_prompt(content, task=task, duration=duration)
    if validated is None:
        LOGGER.warning("L2 local vLLM (%s) output failed S3 contract validation", CONFIG.local_model)
        return None
    return validated


async def _enhance_prompt(
    raw_prompt: str,
    *,
    task: str,
    target_service: str,
    duration: float | None,
    image_urls: list[str],
    num_reference_images: int,
) -> tuple[str, str]:
    if is_structured_prompt(raw_prompt):
        return raw_prompt, "passthrough"

    if CONFIG.external_configured:
        enhanced = await _call_external_vlm(
            raw_prompt,
            task=task,
            duration=duration,
            image_urls=image_urls,
            num_reference_images=num_reference_images,
        )
        if enhanced is not None:
            return enhanced, "external-vlm"

    if CONFIG.local_enabled:
        enhanced = await _call_local_vllm(
            raw_prompt,
            task=task,
            target_service=target_service,
            duration=duration,
            num_reference_images=num_reference_images,
        )
        if enhanced is not None:
            return enhanced, f"local-{CONFIG.local_model}"

    fallback = build_rule_fallback_prompt(
        raw_prompt,
        task=task,
        duration=duration,
        num_reference_images=num_reference_images,
    )
    return fallback, "rule-fallback"


def _filter_headers(headers: Any) -> dict[str, str]:
    return {
        k: v
        for k, v in headers.items()
        if k.lower() not in HOP_HEADERS
    }


def _upstream_for_service(service_name: str) -> str:
    if service_name == "vidu-s3-avatar-mini":
        return CONFIG.avatar_upstream_url
    if service_name == "vidu-s3-editing-mini":
        return CONFIG.editing_upstream_url
    return CONFIG.lifecycle_url


async def _proxy_raw_request(request: Request, target_path: str, target_service: str = "") -> Response:
    body = await request.body()
    resolved = (
        target_service
        or request.headers.get(SELECTOR_HEADER, "")
        or request.query_params.get("model", "")
    ).strip()
    if not resolved and body and "application/json" in request.headers.get("content-type", "").lower():
        try:
            payload = json.loads(body)
        except Exception:
            payload = None
        if isinstance(payload, dict) and payload.get("model"):
            resolved = str(payload["model"]).strip()
    upstream_base = _upstream_for_service(resolved)
    url = f"{upstream_base}{target_path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"
    headers = _filter_headers(request.headers)
    if upstream_base == CONFIG.lifecycle_url and resolved:
        headers[SELECTOR_HEADER] = resolved
    client = httpx.AsyncClient(timeout=CONFIG.upstream_timeout)
    try:
        upstream_req = client.build_request(request.method, url, headers=headers, content=body)
        upstream_resp = await client.send(upstream_req, stream=True)
    except Exception as exc:
        await client.aclose()
        return JSONResponse(
            status_code=502,
            content={"error": {"message": f"Upstream lifecycle proxy unreachable: {exc}", "type": "proxy_error"}},
        )

    resp_headers = _filter_headers(upstream_resp.headers)

    async def _stream() -> Any:
        try:
            async for chunk in upstream_resp.aiter_bytes():
                yield chunk
        finally:
            await upstream_resp.aclose()
            await client.aclose()

    return StreamingResponse(
        _stream(),
        status_code=upstream_resp.status_code,
        headers=resp_headers,
        media_type=upstream_resp.headers.get("content-type"),
    )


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
    gate_val = response.headers.get("X-Vidu-Quality-Gate")
    if not gate_val:
        return response
    provenance, bucket = _classify_provenance(gate_val, response.status_code)
    response.headers.setdefault("X-Quality-Gate", gate_val)
    response.headers.setdefault("X-Quality-Provenance", provenance)
    for src, dst in (
        ("X-Vidu-Quality-Attempts", "X-Quality-Attempts"),
        ("X-Vidu-Quality-Score", "X-Quality-Score"),
        ("X-Vidu-Quality-Reason", "X-Quality-Reason"),
    ):
        val = response.headers.get(src)
        if val:
            response.headers.setdefault(dst, val)
    reason_raw = response.headers.get("X-Vidu-Quality-Reason", "")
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
            "service": "vidu-s3-director",
            "default_strict": getattr(CONFIG, "quality_strict", False),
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
        "scope": "vidu-s3-director",
        "external_configured": CONFIG.external_configured,
        "external_model": CONFIG.api_model if CONFIG.external_configured else None,
        "local_enabled": CONFIG.local_enabled,
        "local_model": CONFIG.local_model if CONFIG.local_enabled else None,
        "local_auto_unload": CONFIG.local_auto_unload,
        "quality_gate_enabled": CONFIG.quality_gate_enabled,
        "quality_max_retries": CONFIG.quality_max_retries,
        "quality_vlm_judge": CONFIG.quality_vlm_judge and CONFIG.external_configured,
    }


async def _run_vlm_video_judge(
    *,
    task: str,
    prompt: str,
    video_bytes: bytes,
    portrait_bytes: bytes | None,
    base_report: QualityReport,
) -> QualityReport:
    """L2 Verifier Cascade: external VLM semantic alignment & subject consistency check (zero local VRAM)."""
    if not base_report.passed or not CONFIG.quality_vlm_judge or not CONFIG.external_configured:
        return base_report
    kf_urls = await asyncio.to_thread(extract_vlm_keyframes, video_bytes, duration=base_report.duration)
    if not kf_urls:
        return base_report
    content_parts: list[dict[str, Any]] = [
        {"type": "text", "text": f"Task: {task}\nPrompt: {prompt[:800]}\nEvaluate the generated video keyframes below."}
    ]
    if portrait_bytes:
        ref_url = await asyncio.to_thread(_image_bytes_to_data_url, portrait_bytes, 512)
        if ref_url:
            content_parts.append({"type": "text", "text": "Reference portrait:"})
            content_parts.append({"type": "image_url", "image_url": {"url": ref_url}})
    content_parts.append({"type": "text", "text": "Generated keyframes (start, middle, end):"})
    for url in kf_urls:
        content_parts.append({"type": "image_url", "image_url": {"url": url}})
    rubric = (
        "You are a strict video quality gate judge. Score prompt_alignment (1-5), subject_consistency (1-5), "
        "temporal_coherence (1-5), and whether severe_distortion (deformed face/hands, broken physics) exists. "
        'Reply ONLY with JSON: {"prompt_alignment": 1-5, "subject_consistency": 1-5, '
        '"temporal_coherence": 1-5, "severe_distortion": true/false, "reason": "short"}'
    )
    try:
        async with httpx.AsyncClient(timeout=CONFIG.external_timeout) as client:
            resp = await client.post(
                f"{CONFIG.api_base}/chat/completions",
                headers={"Authorization": f"Bearer {CONFIG.api_key}", "Content-Type": "application/json"},
                json={
                    "model": CONFIG.api_model,
                    "messages": [
                        {"role": "system", "content": rubric},
                        {"role": "user", "content": content_parts},
                    ],
                    "temperature": 0,
                    "max_tokens": 180,
                },
            )
        if resp.status_code == 200:
            raw = resp.json()["choices"][0]["message"]["content"]
            verdict = parse_vlm_video_verdict(raw, min_score=CONFIG.quality_vlm_min_score)
            if verdict is not None:
                return merge_vlm_video_verdict(base_report, verdict)
    except Exception as exc:
        LOGGER.warning("external VLM video judge skipped: %s", exc)
    return base_report


@app.post("/v1/videos/sync")
@app.post("/v1/videos/stream")
async def intercept_video_request(request: Request) -> Response:
    content_type = request.headers.get("content-type", "")
    if "multipart/form-data" not in content_type.lower():
        return await _proxy_raw_request(request, request.url.path)

    # Buffer raw body before form() so Starlette caches it if fallback proxying is needed.
    await request.body()
    form = await request.form()
    items = list(form.multi_items())

    target_service = (
        request.headers.get(SELECTOR_HEADER, "")
        or request.query_params.get("model", "")
    ).strip()
    if not target_service:
        for key, value in items:
            if key == "model" and not hasattr(value, "read"):
                target_service = str(value).strip()
                if target_service:
                    break
    task = SERVICE_TO_TASK.get(target_service)
    if task is None:
        return await _proxy_raw_request(request, request.url.path, target_service=target_service)

    raw_prompt: str | None = None
    duration: float | None = None
    portrait_bytes: bytes | None = None
    video_bytes: bytes | None = None
    ref_images_bytes: list[bytes] = []

    fields_data: list[tuple[str, str]] = []
    files_data: list[tuple[str, tuple[str, bytes, str]]] = []

    for key, value in items:
        if hasattr(value, "read"):
            raw_bytes = await value.read()
            filename = getattr(value, "filename", None) or f"{key}.bin"
            ctype = getattr(value, "content_type", None) or "application/octet-stream"
            files_data.append((key, (filename, raw_bytes, ctype)))
            if key == "image" and portrait_bytes is None:
                portrait_bytes = raw_bytes
            elif key in ("video", "input_references") and video_bytes is None:
                video_bytes = raw_bytes
            elif key == "reference_image":
                ref_images_bytes.append(raw_bytes)
        else:
            text_val = str(value)
            if key == "prompt" and raw_prompt is None:
                raw_prompt = text_val
            else:
                fields_data.append((key, text_val))
            if key == "duration":
                try:
                    duration = float(text_val)
                except ValueError:
                    duration = None

    if raw_prompt is None or not raw_prompt.strip():
        # Preserve original validation error from downstream server
        final_prompt = raw_prompt or ""
        director_mode = "passthrough"
    else:
        image_urls: list[str] = []
        if CONFIG.external_configured and CONFIG.external_vision and not is_structured_prompt(raw_prompt):
            if task == "avatar" and portrait_bytes:
                url = await asyncio.to_thread(_image_bytes_to_data_url, portrait_bytes)
                if url:
                    image_urls.append(url)
            elif task == "editing":
                if video_bytes:
                    image_urls.extend(await asyncio.to_thread(_extract_video_keyframes, video_bytes, 2))
                for ref_raw in ref_images_bytes[:2]:
                    url = await asyncio.to_thread(_image_bytes_to_data_url, ref_raw)
                    if url:
                        image_urls.append(url)

        final_prompt, director_mode = await _enhance_prompt(
            raw_prompt,
            task=task,
            target_service=target_service,
            duration=duration,
            image_urls=image_urls,
            num_reference_images=len(ref_images_bytes),
        )
        LOGGER.info(
            "[%s] %s director=%s raw_len=%d final_len=%d",
            target_service,
            request.url.path,
            director_mode,
            len(raw_prompt),
            len(final_prompt),
        )

    forward_url = f"{_upstream_for_service(target_service)}{request.url.path}"
    if request.url.query:
        forward_url = f"{forward_url}?{request.url.query}"
    forward_headers: dict[str, str] = {}

    def _build_multipart(attempt_fields: list[tuple[str, str]], attempt_prompt: str) -> list[tuple[str, Any]]:
        parts: list[tuple[str, Any]] = [(k, (None, v)) for k, v in attempt_fields]
        parts.append(("prompt", (None, attempt_prompt)))
        for k, file_tuple in files_data:
            parts.append((k, file_tuple))
        return parts

    def _healed_fields_and_prompt(attempt: int, prev_reasons: tuple[str, ...]) -> tuple[list[tuple[str, str]], str]:
        base_seed = 42
        for k, v in fields_data:
            if k == "seed":
                try:
                    base_seed = int(v)
                except ValueError:
                    base_seed = 42
                break
        new_seed = (base_seed + (attempt - 1) * 1009) & 0x7FFFFFFF
        safe_steps = "3" if task == "avatar" else "2"
        updated: list[tuple[str, str]] = []
        seen_keys: set[str] = set()
        for k, v in fields_data:
            if k == "seed":
                updated.append((k, str(new_seed)))
                seen_keys.add(k)
            elif k == "teacache":
                updated.append((k, "false"))
                seen_keys.add(k)
            elif k == "num_steps":
                updated.append((k, safe_steps))
                seen_keys.add(k)
            else:
                updated.append((k, v))
                seen_keys.add(k)
        if "seed" not in seen_keys:
            updated.append(("seed", str(new_seed)))
        if "teacache" not in seen_keys:
            updated.append(("teacache", "false"))
        if "num_steps" not in seen_keys:
            updated.append(("num_steps", safe_steps))

        healed_prompt = final_prompt
        if raw_prompt and raw_prompt.strip() and director_mode != "passthrough":
            hint = ""
            if any("frozen" in r or "silent_audio" in r for r in prev_reasons):
                hint = " Maintain clear, natural head turns, expressive eye blinks, and fluid speaking motion."
            elif any(
                key in r
                for r in prev_reasons
                for key in ("first_frame_drift", "subject_drift", "collapsed", "black_segment", "temporal_flicker")
            ):
                hint = " Strictly preserve the first-frame lighting, facial identity, and clean stationary background."
            healed_prompt = build_rule_fallback_prompt(
                f"{raw_prompt.strip()}{hint}",
                task=task,
                duration=duration,
                num_reference_images=len(ref_images_bytes),
            )
        return updated, healed_prompt

    # Streaming endpoint stays zero-buffered; quality gate & self-healing run on /v1/videos/sync.
    if request.url.path != "/v1/videos/sync" or not CONFIG.quality_gate_enabled:
        multipart_parts = _build_multipart(fields_data, final_prompt)
        client = httpx.AsyncClient(timeout=CONFIG.upstream_timeout)
        try:
            upstream_req = client.build_request("POST", forward_url, headers=forward_headers, files=multipart_parts)
            upstream_resp = await client.send(upstream_req, stream=True)
        except Exception as exc:
            await client.aclose()
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"Upstream lifecycle proxy unreachable: {exc}", "type": "proxy_error"}},
            )

        resp_headers = _filter_headers(upstream_resp.headers)
        resp_headers["X-Vidu-Director"] = director_mode
        resp_headers["X-Vidu-Quality-Gate"] = (
            "bypassed-stream" if request.url.path == "/v1/videos/stream" else "disabled"
        )

        async def _stream() -> Any:
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    yield chunk
            finally:
                await upstream_resp.aclose()
                await client.aclose()

        return StreamingResponse(
            _stream(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type=upstream_resp.headers.get("content-type"),
        )

    max_attempts = 1 + CONFIG.quality_max_retries
    best_candidate: tuple[QualityReport, bytes, dict[str, str], str | None, int] | None = None
    attempt_fields = fields_data
    attempt_prompt = final_prompt

    for attempt in range(1, max_attempts + 1):
        multipart_parts = _build_multipart(attempt_fields, attempt_prompt)
        try:
            async with httpx.AsyncClient(timeout=CONFIG.upstream_timeout) as client:
                upstream_req = client.build_request("POST", forward_url, headers=forward_headers, files=multipart_parts)
                upstream_resp = await client.send(upstream_req, stream=False)
                body_bytes = upstream_resp.content
                status_code = upstream_resp.status_code
                resp_headers = _filter_headers(upstream_resp.headers)
                media_type = upstream_resp.headers.get("content-type")
        except Exception as exc:
            return JSONResponse(
                status_code=502,
                content={"error": {"message": f"Upstream lifecycle proxy unreachable: {exc}", "type": "proxy_error"}},
            )

        if status_code != 200:
            resp_headers["X-Vidu-Director"] = director_mode
            resp_headers["X-Vidu-Quality-Gate"] = "skipped-upstream-error"
            return Response(content=body_bytes, status_code=status_code, headers=resp_headers, media_type=media_type)

        report = await asyncio.to_thread(
            evaluate_video_quality,
            body_bytes,
            task=task,
            expected_duration=duration,
            portrait_bytes=portrait_bytes,
        )
        if report.passed and CONFIG.quality_vlm_judge and CONFIG.external_configured:
            report = await _run_vlm_video_judge(
                task=task,
                prompt=attempt_prompt,
                video_bytes=body_bytes,
                portrait_bytes=portrait_bytes,
                base_report=report,
            )
        if best_candidate is None or report.score > best_candidate[0].score:
            best_candidate = (report, body_bytes, resp_headers, media_type, attempt)

        if report.passed:
            gate_status = "pass" if attempt == 1 else "healed"
            LOGGER.info(
                "[%s] quality_gate=%s attempt=%d/%d %s",
                target_service,
                gate_status,
                attempt,
                max_attempts,
                report.header_summary(),
            )
            resp_headers["X-Vidu-Director"] = director_mode
            resp_headers["X-Vidu-Quality-Gate"] = gate_status
            resp_headers["X-Vidu-Quality-Attempts"] = str(attempt)
            resp_headers["X-Vidu-Quality-Score"] = report.header_summary()
            return Response(content=body_bytes, status_code=200, headers=resp_headers, media_type=media_type)

        LOGGER.warning(
            "[%s] quality_gate=fail attempt=%d/%d reasons=%s %s",
            target_service,
            attempt,
            max_attempts,
            ",".join(report.reasons),
            report.header_summary(),
        )
        if attempt < max_attempts:
            attempt_fields, attempt_prompt = _healed_fields_and_prompt(attempt + 1, report.reasons)

    assert best_candidate is not None
    best_report, best_bytes, best_headers, best_media, best_attempt = best_candidate
    if CONFIG.quality_strict:
        return JSONResponse(
            status_code=502,
            content={
                "error": {
                    "message": "Generated video failed internalized quality gate after self-healing retries",
                    "type": "quality_gate_error",
                    "attempts": max_attempts,
                    "reasons": list(best_report.reasons),
                    "summary": best_report.header_summary(),
                }
            },
        )
    best_headers["X-Vidu-Director"] = director_mode
    best_headers["X-Vidu-Quality-Gate"] = "fail-best-effort"
    best_headers["X-Vidu-Quality-Attempts"] = str(max_attempts)
    best_headers["X-Vidu-Quality-Reason"] = ",".join(best_report.reasons)
    best_headers["X-Vidu-Quality-Score"] = best_report.header_summary()
    return Response(content=best_bytes, status_code=200, headers=best_headers, media_type=best_media)


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
async def passthrough_all(full_path: str, request: Request) -> Response:
    return await _proxy_raw_request(request, f"/{full_path}")
