# SPDX-License-Identifier: Apache-2.0
"""Public METAL_* dynamic quantization contract for Vidu-S3 Mini on Apple Silicon."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

ADAPTER_VERSION = "vidu-s3-dynamic-v1"
ALLOWED_PROVIDERS = frozenset({"dynamic_quantization"})


def validate_optimizer_env(env: dict[str, str] | None = None) -> dict[str, Any]:
    """Validate public METAL_* variables and reject unsupported optimizer combinations."""
    source = os.environ if env is None else env
    mode = source.get("METAL_QUANTIZATION", "off").strip()
    if mode not in ("off", "dynamic"):
        raise ValueError(f"METAL_QUANTIZATION must be 'off' or 'dynamic', got {mode!r}")

    selected_raw = source.get("METAL_MODEL_OPTIMIZERS", "").strip()
    providers = [item for item in selected_raw.split(",") if item] if selected_raw else []
    if any(item != item.strip() for item in providers) or len(providers) != len(set(providers)):
        raise ValueError("METAL_MODEL_OPTIMIZERS must be unique comma-separated provider names")

    unsupported = set(providers) - ALLOWED_PROVIDERS
    if unsupported:
        raise NotImplementedError(
            f"Vidu-S3 Metal executor only supports 'dynamic_quantization'; unsupported: {sorted(unsupported)}"
        )

    for forbidden_env in ("METAL_ANE_PROFILE", "METAL_STREAMING_PROFILE"):
        if source.get(forbidden_env, "").strip():
            raise NotImplementedError(f"{forbidden_env} is not supported by Vidu-S3 Metal executor")

    profile_path = source.get("METAL_QUANTIZATION_PROFILE", "").strip()
    if mode == "dynamic":
        if "dynamic_quantization" not in providers:
            raise ValueError("METAL_QUANTIZATION=dynamic requires METAL_MODEL_OPTIMIZERS=dynamic_quantization")
        if not profile_path:
            raise ValueError("METAL_QUANTIZATION=dynamic requires METAL_QUANTIZATION_PROFILE")
        if not Path(profile_path).is_absolute():
            raise ValueError("METAL_QUANTIZATION_PROFILE must be an absolute path")
    else:
        if "dynamic_quantization" in providers:
            raise ValueError("METAL_MODEL_OPTIMIZERS=dynamic_quantization requires METAL_QUANTIZATION=dynamic")
        if profile_path:
            raise ValueError("METAL_QUANTIZATION_PROFILE must not be set when METAL_QUANTIZATION=off")

    return {
        "mode": mode,
        "providers": tuple(providers),
        "profile_path": profile_path or None,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def component_scope(
    *,
    task: str,
    role: str,
    checkpoint_dir: Path,
    gemm_backend: str,
    dtype: str = "bf16",
) -> str:
    """Compute a deterministic calibration scope bound to model, config, and adapter source."""
    checkpoint_dir = Path(checkpoint_dir).expanduser().resolve()
    config_file = checkpoint_dir / "config.json"
    if not config_file.is_file():
        raise FileNotFoundError(f"Missing checkpoint config.json: {config_file}")

    index_file = checkpoint_dir / "model.safetensors.index.json"
    manifest_file = checkpoint_dir / "export_manifest.json"
    source_root = Path(__file__).resolve().parent
    source_hashes = {
        p.name: _file_sha256(p)
        for p in sorted(source_root.glob("*.py"))
    }
    payload = {
        "adapter": ADAPTER_VERSION,
        "task": task,
        "role": role,
        "gemm_backend": gemm_backend,
        "dtype": dtype,
        "checkpoint_dir": str(checkpoint_dir),
        "config_sha256": _file_sha256(config_file),
        "index_sha256": _file_sha256(index_file) if index_file.is_file() else None,
        "manifest_sha256": _file_sha256(manifest_file) if manifest_file.is_file() else None,
        "source": source_hashes,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"{ADAPTER_VERSION}:{task}:{role}:{hashlib.sha256(encoded).hexdigest()}"


def _load_approved_profile(profile_path: str, scope: str) -> dict[str, Any]:
    """Load and validate an owned-0600 approved profile using shared vllm_omni_metal admission."""
    from vllm_omni_metal.quantization import runtime as admission

    profile = admission.load_profile(profile_path, scope=scope)
    admission._approved(profile)
    return profile


def apply_dynamic_quantization(
    model: nn.Module,
    *,
    task: str,
    role: str,
    checkpoint_dir: Path,
    gemm_backend: str,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Apply an approved DynamicEngine profile to a loaded Vidu-S3 component.

    When METAL_QUANTIZATION=off, returns immediately without modifying the model.
    When METAL_QUANTIZATION=dynamic:
      - Validates owned 0600, non-symlink, <=4MiB profile and exact scope match
      - Requires full-task approval (approved=True)
      - Installs approved projections on ordinary nn.Linear modules via DenseModelAdapter
        (keeping FP16/BF16 source dtype and FP32 identity contract)
      - Rejects unapproved search outputs or mismatched module types
    """
    cfg = validate_optimizer_env(env)
    if cfg["mode"] == "off":
        return {"mode": "off", "approved": False, "role": role, "task": task}

    if getattr(model, "_vidu_s3_dynamic_quantization", None) is not None:
        raise ValueError("Dynamic quantization is already installed on this component")

    scope = component_scope(
        task=task,
        role=role,
        checkpoint_dir=checkpoint_dir,
        gemm_backend=gemm_backend,
    )
    profile = _load_approved_profile(cfg["profile_path"], scope)

    if gemm_backend == "int8":
        # Pre-quantized W8A8 checkpoints only accept explicit identity profiles unless
        # an approved BF16 source is provided for DynamicEngine W4/W8 conversion.
        selected = profile.get("selected", [])
        descriptors = profile.get("modules", {})
        for name in selected:
            desc = descriptors.get(name, {})
            if desc.get("mode") != "identity":
                raise ValueError(
                    f"Pre-quantized int8 checkpoint {task}/{role} only supports identity descriptors "
                    f"for {name!r}; use bf16 weights for DynamicEngine W4/W8 quantization"
                )
        metadata = {
            "mode": "dynamic",
            "approved": True,
            "role": role,
            "task": task,
            "scope": scope,
            "profile_path": cfg["profile_path"],
            "profile_sha256": profile.get("sha256"),
            "selected": list(selected),
        }
        object.__setattr__(model, "_vidu_s3_dynamic_quantization", metadata)
        return metadata

    from vllm_omni_metal.quantization.adapter import DenseModelAdapter

    applied = DenseModelAdapter(model).apply(profile, scope=scope)
    if set(applied) != set(profile["selected"]):
        raise RuntimeError("Dynamic quantization did not install every approved projection")

    metadata = {
        "mode": "dynamic",
        "approved": True,
        "role": role,
        "task": task,
        "scope": scope,
        "profile_path": cfg["profile_path"],
        "profile_sha256": profile.get("sha256"),
        "selected": list(applied),
    }
    object.__setattr__(model, "_vidu_s3_dynamic_quantization", metadata)
    return metadata
