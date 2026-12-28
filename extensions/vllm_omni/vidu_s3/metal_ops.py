# SPDX-License-Identifier: Apache-2.0
"""Pure PyTorch Metal (MPS / CPU) operators for Vidu-S3 Mini inference.

Replaces CUDA-only SageAttention, FlashAttention, and Triton kernels with
mathematically equivalent PyTorch operations that run natively on Apple Silicon
MPS while keeping INT8 weights resident in compressed form.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
import math
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F


class RotaryPhases(NamedTuple):
    cos: Tensor
    sin: Tensor
    widths: tuple[int, ...]


def device_synchronize(device: torch.device | str | None = None) -> None:
    dev = torch.device(device) if device is not None else None
    dev_type = dev.type if dev is not None else ("mps" if torch.backends.mps.is_available() else "cpu")
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
    elif dev_type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()


def device_empty_cache(device: torch.device | str | None = None) -> None:
    dev = torch.device(device) if device is not None else None
    dev_type = dev.type if dev is not None else ("mps" if torch.backends.mps.is_available() else "cpu")
    if dev_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif dev_type == "mps" and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def autocast_ctx(device: torch.device | str, dtype: torch.dtype | None = None, *, enabled: bool = True):
    dev = torch.device(device)
    if not enabled:
        if dev.type in ("cuda", "cpu", "mps"):
            return torch.amp.autocast(device_type=dev.type, enabled=False)
        return nullcontext()
    if dev.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=dtype or torch.bfloat16)
    if dev.type == "mps":
        return torch.amp.autocast(device_type="mps", dtype=dtype or torch.bfloat16)
    return nullcontext()


def mps_attention(q: Tensor, k: Tensor, v: Tensor, *, tensor_layout: str = "NHD") -> Tensor:
    """Non-causal SDPA drop-in replacement for sage_attention and flash_attn_func."""
    if tensor_layout == "NHD":
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=False,
        )
        return out.transpose(1, 2).contiguous()
    if tensor_layout == "HND":
        return F.scaled_dot_product_attention(q, k, v, is_causal=False).contiguous()
    raise ValueError(f"Invalid attention tensor layout: {tensor_layout}")


def _validate_int8_weight_layout(
    weight: Tensor, weight_scale: Tensor, width: int, device: torch.device,
) -> tuple[int, int]:
    if weight.ndim != 2 or weight_scale.ndim != 2:
        raise ValueError("INT8 weights and scales must be two-dimensional")
    n, k = weight.shape
    groups = weight_scale.shape[1]
    if min(n, k, groups) < 1 or weight_scale.shape[0] != n or k % groups or width != k:
        raise ValueError("INT8 weight/scale shapes must match the input and divide K into whole groups")
    for tensor, dtype in ((weight, torch.int8), (weight_scale, torch.float32)):
        if tensor.device != device or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError("INT8 weights/scales must have their declared dtype, be contiguous and share x's device")
    return n, groups


def int8_quantize_groups(x: Tensor, group_size: int) -> tuple[Tensor, Tensor]:
    """Quantize flattened rows symmetrically per K-group into INT8 + FP32 scales."""
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("INT8 linear requires FP16, BF16 or FP32 activations")
    if x.ndim < 1 or min(group_size, x.shape[-1]) < 1 or x.shape[-1] % group_size:
        raise ValueError("INT8 activation width must divide into whole groups")
    k = x.shape[-1]
    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    groups = k // group_size
    if m == 0:
        return (
            torch.empty((0, k), device=x.device, dtype=torch.int8),
            torch.empty((0, groups), device=x.device, dtype=torch.float32),
        )
    grouped = flat.float().view(m, groups, group_size)
    amax = grouped.abs().amax(dim=-1)
    # Propagate NaNs identically to maximum_with_nan in the Triton kernel.
    nan_mask = torch.isnan(grouped).any(dim=-1)
    scale = torch.where(nan_mask, torch.full_like(amax, float("nan")), torch.clamp(amax, min=1.0e-6)) * (1.0 / 127.0)
    quantized = torch.round(grouped / scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).reshape(m, k)
    return quantized.contiguous(), scale.contiguous()


def _dequantize_int8_weight(weight: Tensor, weight_scale: Tensor, dtype: torch.dtype) -> Tensor:
    n, k = weight.shape
    groups = weight_scale.shape[1]
    group_size = k // groups
    return (
        weight.view(n, groups, group_size).to(dtype) * weight_scale.unsqueeze(-1).to(dtype)
    ).reshape(n, k)


def int8_linear_prequantized(
    quantized: Tensor,
    scales: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    *,
    dtype: torch.dtype,
) -> Tensor:
    """Project contiguous INT8 rows with FP32 group scales on MPS / CPU."""
    if (
        quantized.ndim != 2
        or quantized.dtype != torch.int8
        or not quantized.is_contiguous()
        or dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError("INT8 projection requires contiguous INT8 rows and a floating-point output dtype")
    m, k = quantized.shape
    n, groups = _validate_int8_weight_layout(weight, weight_scale, k, quantized.device)
    if (
        scales.shape != (m, groups)
        or scales.dtype != torch.float32
        or scales.device != quantized.device
        or not scales.is_contiguous()
    ):
        raise ValueError("INT8 activation scales must be contiguous FP32 [M,K/G] on the rows' device")
    if m == 0:
        return torch.empty((0, n), device=quantized.device, dtype=dtype)
    group_size = k // groups
    act = (
        quantized.view(m, groups, group_size).to(dtype) * scales.unsqueeze(-1).to(dtype)
    ).reshape(m, k)
    w_deq = _dequantize_int8_weight(weight, weight_scale, dtype)
    out = F.linear(act, w_deq)
    return out.to(dtype)


def int8_linear(x: Tensor, weight: Tensor, weight_scale: Tensor) -> Tensor:
    """Apply [N,K] INT8 weights with FP32 [N,K/G] scales on MPS / CPU.

    Weights remain stored in INT8; only a single layer's weight matrix is
    materialized transiently in `x.dtype` per call, keeping peak memory bounded
    to the compressed INT8 footprint on 48 GiB Apple Silicon.
    """
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("INT8 linear requires FP16, BF16 or FP32 activations")
    if x.ndim < 1:
        raise ValueError("INT8 input must have at least one dimension")
    k = x.shape[-1]
    n, _groups = _validate_int8_weight_layout(weight, weight_scale, k, x.device)
    flat = x.reshape(-1, k)
    m = flat.shape[0]
    if m == 0:
        return torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
    w_deq = _dequantize_int8_weight(weight, weight_scale, x.dtype)
    out = F.linear(flat, w_deq)
    return out.reshape(*x.shape[:-1], n)


def _compute_frequencies(indices: Tensor, width: int, mode: str) -> Tensor:
    inv_width = 1.0 / float(width)
    if mode == "exp2":
        return torch.exp2((-16.0 * indices) * inv_width)
    if mode == "pow":
        return 1.0 / torch.pow(256.0, (2.0 * indices) * inv_width)
    if mode == "exp":
        return torch.exp(((-2.0 * indices) * inv_width) * math.log(256.0))
    raise ValueError(f"Unsupported RoPE mode: {mode!r}")


def video_rotary(
    grids: Sequence[tuple[int, int, int]],
    start: int,
    head_dim: int,
    device: torch.device,
    *,
    mode: str,
    pinned: bool = False,
) -> RotaryPhases:
    """Build T/H/W RoPE tables in frame/row/column raster order on any device."""
    if head_dim <= 0 or head_dim % 16:
        raise ValueError("Video RoPE requires a positive head dimension divisible by 16")
    grids = tuple(tuple(grid) for grid in grids)
    widths = (head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8)
    tokens = sum(frames * height * width for frames, height, width in grids)
    if tokens == 0:
        empty = torch.empty((0, head_dim // 2), device=device, dtype=torch.float32)
        return RotaryPhases(empty, empty.clone(), widths)

    t_parts, y_parts, x_parts = [], [], []
    frame_start = int(start)
    for frames, height, width in grids:
        n = frames * height * width
        if n == 0:
            frame_start += frames
            continue
        local = torch.arange(n, device=device, dtype=torch.int64)
        if pinned:
            t_pos = torch.zeros(n, device=device, dtype=torch.float32)
        else:
            t_pos = (local // (height * width) + frame_start).to(torch.float32)
        y_pos = ((local // width) % height).to(torch.float32)
        x_pos = (local % width).to(torch.float32)
        t_parts.append(t_pos)
        y_parts.append(y_pos)
        x_parts.append(x_pos)
        frame_start += frames

    pos_t = torch.cat(t_parts)
    pos_y = torch.cat(y_parts)
    pos_x = torch.cat(x_parts)

    freq_t = _compute_frequencies(torch.arange(widths[0] // 2, device=device, dtype=torch.float32), widths[0], mode)
    freq_y = _compute_frequencies(torch.arange(widths[1] // 2, device=device, dtype=torch.float32), widths[1], mode)
    freq_x = _compute_frequencies(torch.arange(widths[2] // 2, device=device, dtype=torch.float32), widths[2], mode)

    angles = torch.cat((pos_t[:, None] * freq_t[None, :], pos_y[:, None] * freq_y[None, :], pos_x[:, None] * freq_x[None, :]), dim=1)
    return RotaryPhases(torch.cos(angles), torch.sin(angles), widths)


def temporal_rotary(
    start: int,
    length: int,
    dim: int,
    device: torch.device,
    *,
    mode: str,
    interpolation: float = 1.0,
    dtype: torch.dtype = torch.float32,
) -> RotaryPhases:
    """Build an audio interval or one-row segment RoPE table on any device."""
    if dim <= 0 or dim % 2:
        raise ValueError("Temporal RoPE requires a positive even width")
    if length == 0:
        empty = torch.empty((0, dim // 2), device=device, dtype=dtype)
        return RotaryPhases(empty, empty.clone(), (dim,))
    positions = (torch.arange(length, device=device, dtype=torch.int64) + int(start)).to(torch.float32) * (1.0 / float(interpolation))
    freqs = _compute_frequencies(torch.arange(dim // 2, device=device, dtype=torch.float32), dim, mode)
    angles = positions[:, None] * freqs[None, :]
    return RotaryPhases(torch.cos(angles).to(dtype), torch.sin(angles).to(dtype), (dim,))


def apply_rotary(
    x: Tensor,
    phases: RotaryPhases,
    *,
    fused: bool = False,
    low_precision: bool = False,
    output_dtype: torch.dtype | None = None,
) -> Tensor:
    """Rotate [T,H,D] or [B,H,T,D] with arbitrary tail channels on MPS / CPU."""
    if x.ndim not in (3, 4):
        raise ValueError("RoPE requires a tensor shaped [T,H,D] or [B,H,T,D]")
    tokens = x.shape[0] if x.ndim == 3 else x.shape[2]
    cosine, sine, widths = phases
    rotary_width = sum(widths)
    if (
        cosine.ndim != 2
        or cosine.shape != sine.shape
        or cosine.shape[0] not in (1, tokens)
        or cosine.shape[1] != rotary_width // 2
        or rotary_width > x.shape[-1]
    ):
        raise ValueError("RoPE table shape does not match the token and head dimensions")
    if cosine.device != x.device or sine.device != x.device:
        raise ValueError("RoPE tables and input must share a device")

    target_dtype = output_dtype or x.dtype
    if x.numel() == 0:
        return torch.empty(x.shape, device=x.device, dtype=target_dtype)

    # Reshape cos/sin for broadcasting against [T, H, D] or [B, H, T, D].
    if x.ndim == 3:
        cos_b = cosine.float().unsqueeze(1)  # [1 or T, 1, R/2]
        sin_b = sine.float().unsqueeze(1)
    else:
        cos_b = cosine.float().unsqueeze(0).unsqueeze(0)  # [1, 1, 1 or T, R/2]
        sin_b = sine.float().unsqueeze(0).unsqueeze(0)

    x_fp = x.float()
    parts = []
    ch_offset = 0
    tab_offset = 0
    for width in widths:
        half = width // 2
        x1 = x_fp[..., ch_offset : ch_offset + half]
        x2 = x_fp[..., ch_offset + half : ch_offset + width]
        c = cos_b[..., tab_offset : tab_offset + half]
        s = sin_b[..., tab_offset : tab_offset + half]
        if low_precision and x.dtype != torch.float32:
            r1 = ((x1 * c).to(x.dtype).float() + (-x2 * s).to(x.dtype).float()).to(x.dtype).float()
            r2 = ((x2 * c).to(x.dtype).float() + (x1 * s).to(x.dtype).float()).to(x.dtype).float()
        else:
            r1 = x1 * c - x2 * s
            r2 = x2 * c + x1 * s
        parts.append(r1)
        parts.append(r2)
        ch_offset += width
        tab_offset += half

    if rotary_width < x.shape[-1]:
        parts.append(x_fp[..., rotary_width:])
    return torch.cat(parts, dim=-1).to(target_dtype)


def refiner_affine(
    x: Tensor,
    modulation: Tensor,
    residual: Tensor | None = None,
    *,
    selector: Tensor | None = None,
) -> Tensor:
    """Modulate BF16 [B,Tlocal,H] rows using FP32 modulation on MPS / CPU."""
    if x.numel() == 0:
        return torch.empty_like(x)
    value = x.float()
    inverse = torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + 1e-6)
    normalized = value * inverse
    if selector is not None:
        mod = modulation.index_select(0, selector.long()).unsqueeze(0)
    else:
        mod = modulation.view(1, 1, -1)
    delta = (normalized * mod.float()).to(torch.bfloat16)
    if residual is not None:
        delta = (residual.float() + delta.float()).to(torch.bfloat16)
    return delta


def refiner_swiglu(x: Tensor, mlp) -> Tensor:
    """Execute BF16 SwiGLU + FC2 projection for an INT8 or BF16 GatedMLP on MPS / CPU."""
    packed = mlp.linear_fc1(x)
    gate, up = packed.chunk(2, dim=-1)
    hidden = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
    return mlp.linear_fc2(hidden)
