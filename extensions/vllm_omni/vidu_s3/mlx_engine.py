# SPDX-License-Identifier: Apache-2.0
"""Resident native MLX acceleration engine for Vidu-S3 Mini (Avatar & Editing) on Apple Silicon.

Design principles (aligned with AGENTS.md and real M4 Pro silicon measurements):
  - Precomputes AdaLN modulations on CPU at load time and drops all ``adamod`` weights (~9.7 GB).
  - Pre-dequantizes INT8 ``video_x`` linear weights once to FP16 for dense ``mx.matmul``
    (compute-bound tokens M >= 432 run 1.5x-2.3x faster than W8/W4 quantized_matmul).
  - Keeps Avatar ``audio_a`` weights (M=25 bandwidth-bound) in mathematically lossless MLX affine
    8-bit format (single-layer cosine >= 0.999999 vs PyTorch int8_linear; group_size inferred
    per layer because fc1 uses 128 and qkv/proj/fc2 use 64).
  - Streams static ``c_*`` text-branch weights from safetensors on CPU only when a new prompt
    arrives, caches bounded LRU caption/reference KV on GPU/CPU, and never keeps ``c_*`` resident.
  - Pre-rotates history video keys once per chunk and reuses them across Euler steps.
  - Explicitly calls ``mx.clear_cache()`` after chunks/requests to prevent unified-memory bloat.
  - Supports controlled optional ``teacache`` cross-step residual reuse on early transformer blocks.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
import gc
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import psutil
from safetensors import safe_open
import torch
from torch.nn import functional as F

HEAD_AUDIO = 8
BODY_AUDIO = 25
BODY_FRAMES = 3

AVATAR_TIMESTEPS = (0.0, 0.75, 0.953125, 1.0)
EDITING_TIMESTEPS = (0.0, 0.75, 1.0)

AVATAR_SCHEDULES: dict[int, tuple[tuple[int, float, float], ...]] = {
    3: ((3, 0.953125, 1.0), (2, 0.75, 0.953125), (1, 0.0, 0.75)),
    2: ((3, 0.75, 1.0), (1, 0.0, 0.75)),
    1: ((3, 0.0, 1.0),),
}
EDITING_SCHEDULES: dict[int, tuple[tuple[int, float, float], ...]] = {
    2: ((2, 0.75, 1.0), (1, 0.0, 0.75)),
    1: ((2, 0.0, 1.0),),
}

DEFAULT_TEACACHE_LAYERS = 6


def _ensure_mlx_gpu() -> None:
    if mx.default_device() != mx.gpu:
        raise RuntimeError(f"Vidu-S3 MLX engine requires Metal GPU device, got {mx.default_device()}")


def clear_mlx_cache() -> None:
    mx.clear_cache()


def _load_shard_map(model_dir: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        return cfg, {k: model_dir / v for k, v in wmap.items()}
    single = model_dir / "model.safetensors"
    with safe_open(str(single), framework="pt", device="cpu") as f:
        keys = list(f.keys())
    return cfg, {k: single for k in keys}


class _ShardReader:
    """Lazy safetensors shard opener with bounded handle count and explicit close()."""

    def __init__(self, wmap: dict[str, Path], max_handles: int = 8) -> None:
        self._wmap = wmap
        self._max_handles = max_handles
        self._handles: OrderedDict[Path, Any] = OrderedDict()

    def get(self, name: str) -> torch.Tensor:
        path = self._wmap[name]
        handle = self._handles.get(path)
        if handle is None:
            while len(self._handles) >= self._max_handles:
                self._handles.popitem(last=False)
            handle = safe_open(str(path), framework="pt", device="cpu")
            self._handles[path] = handle
        else:
            self._handles.move_to_end(path)
        return handle.get_tensor(name)

    def has(self, name: str) -> bool:
        return name in self._wmap

    def close(self) -> None:
        self._handles.clear()


def _dequant_i8_cpu(w_i8: torch.Tensor, scale_f32: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    n, k = w_i8.shape
    groups = scale_f32.shape[1]
    gs = k // groups
    return (w_i8.view(n, groups, gs).float() * scale_f32.unsqueeze(-1)).reshape(n, k).to(out_dtype).contiguous()


def _i8_to_mx_fp16(w_i8: torch.Tensor, scale_f32: torch.Tensor) -> mx.array:
    return mx.array(_dequant_i8_cpu(w_i8, scale_f32, torch.float16).numpy())


def _i8_to_mx_q8_lossless(
    w_i8: torch.Tensor,
    scale_f32: torch.Tensor,
    act_dtype: mx.Dtype = mx.float16,
) -> tuple[mx.array, mx.array, mx.array, int, int]:
    """Lossless signed INT8 -> MLX affine 8-bit uint32-packed mapping."""
    n, k = w_i8.shape
    groups = scale_f32.shape[1]
    gs = k // groups
    u8 = (w_i8.numpy().astype(np.int16) + 128).astype(np.uint8)
    packed_u32 = np.ascontiguousarray(u8).view(np.uint32)
    sc_np = scale_f32.numpy()
    bi_np = -128.0 * sc_np
    return (
        mx.array(packed_u32),
        mx.array(sc_np).astype(act_dtype),
        mx.array(bi_np).astype(act_dtype),
        gs,
        8,
    )


def _linear(x: mx.array, weight: mx.array | tuple[mx.array, mx.array, mx.array, int, int]) -> mx.array:
    if isinstance(weight, tuple):
        wq, sc, bi, gs, bits = weight
        return mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=gs, bits=bits, mode="affine")
    return mx.matmul(x, weight.T)


def _rms_norm_pt(x: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float() if weight is not None else None, eps=1e-6).to(x.dtype)


def _timestep_embedding_cpu(time_val: float, hidden: int, reader: _ShardReader, *, fp32_silu: bool) -> torch.Tensor:
    index = torch.arange(128, dtype=torch.float32)
    freq = torch.exp(-math.log(10000.0) * index / 128.0)
    phase = (torch.tensor([time_val], dtype=torch.float32) * 1000.0)[:, None] * freq
    feat = torch.cat((phase.cos(), phase.sin()), dim=-1).to(torch.bfloat16)
    h = F.linear(feat, reader.get("timestep_embed.linear1.weight"), reader.get("timestep_embed.linear1.bias"))
    h = F.silu(h.float()).to(torch.bfloat16) if fp32_silu else F.silu(h)
    return F.linear(h, reader.get("timestep_embed.linear2.weight"), reader.get("timestep_embed.linear2.bias"))


def _calc_adamod_cpu(prefix: str, t_emb: torch.Tensor, reader: _ShardReader, *, fp32_silu: bool):
    t_in = F.silu(t_emb.float()).to(torch.bfloat16) if fp32_silu else F.silu(t_emb)
    out = F.linear(t_in, reader.get(f"{prefix}.modulate_proj.weight"), reader.get(f"{prefix}.modulate_proj.bias"))
    sc, gt, msc, mgt = out.chunk(4, dim=-1)
    return (1 + sc, gt.tanh(), 1 + msc, mgt.tanh())


def _compute_frequencies_np(indices: np.ndarray, width: int, mode: str) -> np.ndarray:
    inv_width = 1.0 / float(width)
    if mode == "exp2":
        return np.exp2((-16.0 * indices) * inv_width).astype(np.float32)
    if mode == "pow":
        return (1.0 / np.power(256.0, (2.0 * indices) * inv_width)).astype(np.float32)
    if mode == "exp":
        return np.exp(((-2.0 * indices) * inv_width) * math.log(256.0)).astype(np.float32)
    raise ValueError(f"Unsupported RoPE mode: {mode!r}")


def _make_video_rope(
    grids: Sequence[tuple[int, int, int]],
    start: int,
    head_dim: int,
    *,
    mode: str,
    pinned: bool = False,
) -> tuple[mx.array, mx.array, tuple[int, int, int]]:
    w0, w1, w2 = head_dim // 4, 3 * head_dim // 8, 3 * head_dim // 8
    t_parts, y_parts, x_parts = [], [], []
    frame_start = int(start)
    for fr, h, wd in grids:
        n = fr * h * wd
        if n == 0:
            frame_start += fr
            continue
        loc = np.arange(n, dtype=np.int64)
        if pinned:
            t_parts.append(np.zeros(n, dtype=np.float32))
        else:
            t_parts.append((loc // (h * wd) + frame_start).astype(np.float32))
        y_parts.append(((loc // wd) % h).astype(np.float32))
        x_parts.append((loc % wd).astype(np.float32))
        frame_start += fr
    pt = np.concatenate(t_parts)
    py = np.concatenate(y_parts)
    px = np.concatenate(x_parts)
    ft = _compute_frequencies_np(np.arange(w0 // 2, dtype=np.float32), w0, mode)
    fy = _compute_frequencies_np(np.arange(w1 // 2, dtype=np.float32), w1, mode)
    fx = _compute_frequencies_np(np.arange(w2 // 2, dtype=np.float32), w2, mode)
    ang = np.concatenate((pt[:, None] * ft[None, :], py[:, None] * fy[None, :], px[:, None] * fx[None, :]), axis=1)
    return mx.array(np.cos(ang).astype(np.float32)), mx.array(np.sin(ang).astype(np.float32)), (w0, w1, w2)


def _make_temp_rope(
    start: int,
    length: int,
    dim: int,
    *,
    mode: str,
    interpolation: float = 1.0,
    dtype: mx.Dtype = mx.float32,
) -> tuple[mx.array, mx.array, int]:
    pos = (np.arange(length, dtype=np.float32) + float(start)) * (1.0 / float(interpolation))
    fr = _compute_frequencies_np(np.arange(dim // 2, dtype=np.float32), dim, mode)
    ang = pos[:, None] * fr[None, :]
    return mx.array(np.cos(ang).astype(np.float32)).astype(dtype), mx.array(np.sin(ang).astype(np.float32)).astype(dtype), dim


@mx.compile
def _rms_norm_no_w(x: mx.array) -> mx.array:
    return mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6).astype(x.dtype)


@mx.compile
def _rms_scale(x: mx.array, s: mx.array) -> mx.array:
    return mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6).astype(x.dtype) * s


@mx.compile
def _res_rms_gate(x: mx.array, branch: mx.array, g: mx.array) -> mx.array:
    return x + mx.fast.rms_norm(branch.astype(mx.float32), None, 1e-6).astype(branch.dtype) * g


@mx.compile
def _rms_norm_w(x: mx.array, w: mx.array) -> mx.array:
    return mx.fast.rms_norm(x.astype(mx.float32), w.astype(mx.float32), 1e-6).astype(x.dtype)


@mx.compile
def _rms_w_rope3d_128(x: mx.array, w: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    x = mx.fast.rms_norm(x.astype(mx.float32), w.astype(mx.float32), 1e-6).astype(x.dtype)
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    xf = x.astype(mx.float32)
    r0_1, r0_2 = xf[..., :16], xf[..., 16:32]
    r1_1, r1_2 = xf[..., 32:56], xf[..., 56:80]
    r2_1, r2_2 = xf[..., 80:104], xf[..., 104:128]
    c0, c1, c2 = c[..., :16], c[..., 16:40], c[..., 40:]
    s0, s1, s2 = s[..., :16], s[..., 16:40], s[..., 40:]
    return mx.concatenate(
        [
            r0_1 * c0 - r0_2 * s0,
            r0_2 * c0 + r0_1 * s0,
            r1_1 * c1 - r1_2 * s1,
            r1_2 * c1 + r1_1 * s1,
            r2_1 * c2 - r2_2 * s2,
            r2_2 * c2 + r2_1 * s2,
        ],
        axis=-1,
    ).astype(x.dtype)


@mx.compile
def _rms_w_rope3d_128_batched(x: mx.array, w: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    x = mx.fast.rms_norm(x.astype(mx.float32), w.astype(mx.float32), 1e-6).astype(x.dtype)
    c = cos[:, None, :, :]
    s = sin[:, None, :, :]
    xf = x.astype(mx.float32)
    r0_1, r0_2 = xf[..., :16], xf[..., 16:32]
    r1_1, r1_2 = xf[..., 32:56], xf[..., 56:80]
    r2_1, r2_2 = xf[..., 80:104], xf[..., 104:128]
    c0, c1, c2 = c[..., :16], c[..., 16:40], c[..., 40:]
    s0, s1, s2 = s[..., :16], s[..., 16:40], s[..., 40:]
    return mx.concatenate(
        [
            r0_1 * c0 - r0_2 * s0,
            r0_2 * c0 + r0_1 * s0,
            r1_1 * c1 - r1_2 * s1,
            r1_2 * c1 + r1_1 * s1,
            r2_1 * c2 - r2_2 * s2,
            r2_2 * c2 + r2_1 * s2,
        ],
        axis=-1,
    ).astype(x.dtype)


@mx.compile
def _rope1d_full_lp(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    c = cos.astype(mx.float32)[None, None, :, :]
    s = sin.astype(mx.float32)[None, None, :, :]
    xf = x.astype(mx.float32)
    x1, x2 = xf[..., :half], xf[..., half:]
    r1 = ((x1 * c).astype(x.dtype).astype(mx.float32) + (-x2 * s).astype(x.dtype).astype(mx.float32)).astype(x.dtype).astype(mx.float32)
    r2 = ((x2 * c).astype(x.dtype).astype(mx.float32) + (x1 * s).astype(x.dtype).astype(mx.float32)).astype(x.dtype).astype(mx.float32)
    return mx.concatenate([r1, r2], axis=-1).astype(x.dtype)


@mx.compile
def _swiglu(packed: mx.array) -> mx.array:
    g, u = mx.split(packed, 2, axis=-1)
    gf = g.astype(mx.float32)
    uf = u.astype(mx.float32)
    return (gf * mx.sigmoid(gf) * uf).astype(packed.dtype)


def _apply_rope_3d_hnd(x: mx.array, cos: mx.array, sin: mx.array, widths: tuple[int, int, int]) -> mx.array:
    w0, w1, w2 = widths
    h0, h1, h2 = w0 // 2, w1 // 2, w2 // 2
    o1, o2 = w0, w0 + w1
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    xf = x.astype(mx.float32)
    r0_1, r0_2 = xf[..., :h0], xf[..., h0:w0]
    r1_1, r1_2 = xf[..., o1 : o1 + h1], xf[..., o1 + h1 : o2]
    r2_1, r2_2 = xf[..., o2 : o2 + h2], xf[..., o2 + h2 : o2 + w2]
    c0, c1, c2 = c[..., :h0], c[..., h0 : h0 + h1], c[..., h0 + h1 :]
    s0, s1, s2 = s[..., :h0], s[..., h0 : h0 + h1], s[..., h0 + h1 :]
    return mx.concatenate(
        [
            r0_1 * c0 - r0_2 * s0,
            r0_2 * c0 + r0_1 * s0,
            r1_1 * c1 - r1_2 * s1,
            r1_2 * c1 + r1_1 * s1,
            r2_1 * c2 - r2_2 * s2,
            r2_2 * c2 + r2_1 * s2,
        ],
        axis=-1,
    ).astype(x.dtype)


def _apply_rope_1d_hnd(
    x: mx.array,
    cos: mx.array,
    sin: mx.array,
    width: int,
    *,
    low_precision: bool = False,
) -> mx.array:
    half = width // 2
    c = cos.astype(mx.float32)[None, None, :, :]
    s = sin.astype(mx.float32)[None, None, :, :]
    xf = x.astype(mx.float32)
    x1, x2 = xf[..., :half], xf[..., half:width]
    if low_precision and x.dtype != mx.float32:
        r1 = ((x1 * c).astype(x.dtype).astype(mx.float32) + (-x2 * s).astype(x.dtype).astype(mx.float32)).astype(x.dtype).astype(mx.float32)
        r2 = ((x2 * c).astype(x.dtype).astype(mx.float32) + (x1 * s).astype(x.dtype).astype(mx.float32)).astype(x.dtype).astype(mx.float32)
    else:
        r1 = x1 * c - x2 * s
        r2 = x2 * c + x1 * s
    if width < x.shape[-1]:
        return mx.concatenate([r1, r2, xf[..., width:]], axis=-1).astype(x.dtype)
    return mx.concatenate([r1, r2], axis=-1).astype(x.dtype)


def _apply_rope_3d_pt_nhd(x: torch.Tensor, cos: mx.array, sin: mx.array, widths: tuple[int, int, int]) -> torch.Tensor:
    """Apply 3D RoPE on CPU PyTorch NHD [T, H, D] using precomputed cos/sin (for editing prefill)."""
    c = torch.from_numpy(np.array(cos)).unsqueeze(1)
    s = torch.from_numpy(np.array(sin)).unsqueeze(1)
    xf = x.float()
    parts = []
    ch = 0
    tb = 0
    for width in widths:
        half = width // 2
        x1, x2 = xf[..., ch : ch + half], xf[..., ch + half : ch + width]
        cc, ss = c[..., tb : tb + half], s[..., tb : tb + half]
        parts.append(x1 * cc - x2 * ss)
        parts.append(x2 * cc + x1 * ss)
        ch += width
        tb += half
    return torch.cat(parts, dim=-1).to(x.dtype)


def _linear_fp32_to_bf16(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Execute CPU linear via FP32 Accelerate AMX (~3.8x faster than CPU BF16 F.linear)."""
    b = bias.float() if bias is not None else None
    return F.linear(x.float(), weight.float(), b).to(torch.bfloat16)


def _compute_caption_kv_streamed(
    *,
    wmap: dict[str, Path],
    c_mods_cpu: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    caption_hidden: torch.Tensor,
    heads: int,
    head_dim: int,
    depth: int,
    dtype: mx.Dtype,
) -> list[tuple[mx.array, mx.array]]:
    """Stream static c_* weights on CPU via FP32 AMX to produce 24-layer MLX caption KV without keeping c_* resident."""
    reader = _ShardReader(wmap)
    kvs: list[tuple[mx.array, mx.array]] = []
    try:
        with torch.no_grad():
            h = caption_hidden[0].to(torch.bfloat16) if caption_hidden.ndim == 3 else caption_hidden.to(torch.bfloat16)
            cap = _linear_fp32_to_bf16(h, reader.get("c_embed.y_proj.weight"), reader.get("c_embed.y_proj.bias"))
            for i in range(depth):
                p = f"vidu_blocks.{i}"
                is_last = i == depth - 1
                cs, cg, cms, cmg = c_mods_cpu[i]
                c_in = _rms_norm_pt(cap) * cs
                cq, ck, cv = (
                    _linear_fp32_to_bf16(c_in, reader.get(f"{p}.self_attention.c_qkv.weight"))
                    .unflatten(-1, (heads, 3, head_dim))
                    .unbind(-2)
                )
                cq = _rms_norm_pt(cq, reader.get(f"{p}.self_attention.c_q_layernorm.weight"))
                ck = _rms_norm_pt(ck, reader.get(f"{p}.self_attention.c_k_layernorm.weight"))
                cv = cv.contiguous()
                if not is_last:
                    c_att = (
                        F.scaled_dot_product_attention(
                            cq.transpose(0, 1).unsqueeze(0),
                            ck.transpose(0, 1).unsqueeze(0),
                            cv.transpose(0, 1).unsqueeze(0),
                            is_causal=False,
                        )[0]
                        .transpose(0, 1)
                        .flatten(1)
                    )
                    cx = _linear_fp32_to_bf16(c_att, reader.get(f"{p}.self_attention.c_proj.weight"))
                    cap = cap + _rms_norm_pt(cx) * cg
                    w1 = _dequant_i8_cpu(
                        reader.get(f"{p}.c_mlp.linear_fc1.weight"),
                        reader.get(f"{p}.c_mlp.linear_fc1.weight_scale"),
                        torch.float32,
                    )
                    w2 = _dequant_i8_cpu(
                        reader.get(f"{p}.c_mlp.linear_fc2.weight"),
                        reader.get(f"{p}.c_mlp.linear_fc2.weight_scale"),
                        torch.float32,
                    )
                    g, u = F.linear((_rms_norm_pt(cap) * cms).float(), w1).chunk(2, dim=-1)
                    mlp_mid = (F.silu(g) * u).to(torch.bfloat16).float()
                    mlp_out = F.linear(mlp_mid, w2).to(torch.bfloat16)
                    cap = cap + _rms_norm_pt(mlp_out) * cmg
                    del w1, w2
                ck_mx = mx.array(ck.transpose(0, 1).unsqueeze(0).contiguous().float().numpy()).astype(dtype)
                cv_mx = mx.array(cv.transpose(0, 1).unsqueeze(0).contiguous().float().numpy()).astype(dtype)
                mx.eval(ck_mx, cv_mx)
                kvs.append((ck_mx, cv_mx))
    finally:
        reader.close()
    return kvs


def _prompt_key(hidden: torch.Tensor) -> str:
    h = hashlib.sha256()
    raw = hidden.detach().cpu().contiguous().to(torch.float32).numpy().tobytes()
    h.update(str(tuple(hidden.shape)).encode("ascii"))
    h.update(raw)
    return h.hexdigest()


class ViduS3AvatarMLXBackbone:
    """Resident MLX Avatar Mini Backbone (FP16 video_x + lossless W8 audio_a + streamed c_* KV)."""

    def __init__(
        self,
        model_dir: Path,
        *,
        sink_chunks: int = 2,
        window_chunks: int = 5,
        prompt_kv_cache_size: int = 16,
    ) -> None:
        _ensure_mlx_gpu()
        self.model_dir = Path(model_dir).resolve()
        self.dtype = mx.float16
        self.sink_chunks = sink_chunks
        self.window_chunks = window_chunks
        self.prompt_kv_cache_size = prompt_kv_cache_size

        self.config, self.wmap = _load_shard_map(self.model_dir)
        self.hidden = int(self.config["hidden_size"])
        self.heads = int(self.config["num_attention_heads"])
        self.head_dim = self.hidden // self.heads
        self.depth = int(self.config["num_layers"])
        self.video_ch = int(self.config["video_channels"])
        self.rope_interp = float(self.config["rope_interpolate_factor"])
        self.sdpa_scale = 1.0 / math.sqrt(self.head_dim)
        self._caption_kv_cache: OrderedDict[str, list[tuple[mx.array, mx.array]]] = OrderedDict()
        self._static_cond_cache: OrderedDict[tuple[str, ...], list[tuple[mx.array, mx.array, mx.array, mx.array]]] = OrderedDict()
        self._src_kv_cache: tuple[str, list[tuple[mx.array, mx.array]]] | None = None

        reader = _ShardReader(self.wmap)
        try:
            with torch.no_grad():
                t_embs = [_timestep_embedding_cpu(t, self.hidden, reader, fp32_silu=True) for t in AVATAR_TIMESTEPS]
                self._c_t_emb = t_embs[0].clone()
                self._c_mods_cpu = [
                    _calc_adamod_cpu(f"vidu_blocks.{i}.c_adamod", self._c_t_emb, reader, fp32_silu=True)
                    for i in range(self.depth)
                ]

                to_mx = lambda t: mx.array(t.float().numpy()).astype(self.dtype)
                self.patch_w = to_mx(reader.get("patch_embed.0.weight"))
                self.patch_b = to_mx(reader.get("patch_embed.0.bias"))
                self.patch_norm = to_mx(reader.get("patch_embed.1.weight"))
                self.a_embed_w = to_mx(reader.get("a_embed.0.weight"))
                self.a_embed_b = to_mx(reader.get("a_embed.0.bias"))
                self.a_embed_norm = to_mx(reader.get("a_embed.1.weight"))

                fl_w = reader.get("final_layer.adaln_modulation.1.weight")
                fl_b = reader.get("final_layer.adaln_modulation.1.bias")
                self.final_scales = [to_mx(1 + F.linear(F.silu(te), fl_w, fl_b)) for te in t_embs]
                self.final_w = to_mx(reader.get("final_layer.linear.weight"))
                self.final_b = to_mx(reader.get("final_layer.linear.bias"))

                self.blocks: list[dict[str, Any]] = []
                for i in range(self.depth):
                    p = f"vidu_blocks.{i}"
                    x_mods = [
                        tuple(to_mx(z) for z in _calc_adamod_cpu(f"{p}.x_adamod", te, reader, fp32_silu=True))
                        for te in t_embs
                    ]
                    a_mod = tuple(to_mx(z) for z in _calc_adamod_cpu(f"{p}.a_adamod", t_embs[0], reader, fp32_silu=True))

                    def load_x(name: str) -> mx.array:
                        return _i8_to_mx_fp16(reader.get(f"{name}.weight"), reader.get(f"{name}.weight_scale"))

                    def load_a(name: str):
                        return _i8_to_mx_q8_lossless(reader.get(f"{name}.weight"), reader.get(f"{name}.weight_scale"), self.dtype)

                    blk = {
                        "x_mods": x_mods,
                        "a_mod": a_mod,
                        "x_qkv": load_x(f"{p}.self_attention.x_qkv"),
                        "x_proj": load_x(f"{p}.self_attention.x_proj"),
                        "x_fc1": load_x(f"{p}.x_mlp.linear_fc1"),
                        "x_fc2": load_x(f"{p}.x_mlp.linear_fc2"),
                        "a_qkv": load_a(f"{p}.self_attention.a_qkv"),
                        "a_proj": load_a(f"{p}.self_attention.a_proj"),
                        "a_fc1": load_a(f"{p}.a_mlp.linear_fc1"),
                        "a_fc2": load_a(f"{p}.a_mlp.linear_fc2"),
                        "q_norm": to_mx(reader.get(f"{p}.self_attention.q_layernorm.weight")),
                        "k_norm": to_mx(reader.get(f"{p}.self_attention.k_layernorm.weight")),
                        "a_q_norm": to_mx(reader.get(f"{p}.self_attention.a_q_layernorm.weight")),
                        "a_k_norm": to_mx(reader.get(f"{p}.self_attention.a_k_layernorm.weight")),
                        "r0": to_mx(reader.get(f"{p}.self_attention.r_embed.weight")[0]).reshape(1, 1, 1, self.head_dim),
                    }
                    mx.eval(blk)
                    self.blocks.append(blk)
                    if (i + 1) % 6 == 0:
                        gc.collect()
                        mx.clear_cache()
        finally:
            reader.close()

        gc.collect()
        mx.clear_cache()
        mx.set_cache_limit(1024 * 1024 * 1024)
        mx.synchronize()
        self.reset()

    def reset(self) -> None:
        self.video_cache: list[tuple[list[mx.array], list[mx.array]]] = []
        self.audio_cache: list[tuple[list[mx.array], list[mx.array]]] = []
        self.chunk_index = 0
        self.generator: torch.Generator | None = None
        self.grid: tuple[int, int] | None = None

    def get_caption_kv(self, caption_hidden: torch.Tensor) -> list[tuple[mx.array, mx.array]]:
        """Compute (or hit LRU cache for) 24-layer static caption KV without keeping c_* resident."""
        key = _prompt_key(caption_hidden)
        cached = self._caption_kv_cache.get(key)
        if cached is not None:
            self._caption_kv_cache.move_to_end(key)
            return cached

        kvs = _compute_caption_kv_streamed(
            wmap=self.wmap,
            c_mods_cpu=self._c_mods_cpu,
            caption_hidden=caption_hidden,
            heads=self.heads,
            head_dim=self.head_dim,
            depth=self.depth,
            dtype=self.dtype,
        )
        self._caption_kv_cache[key] = kvs
        while len(self._caption_kv_cache) > self.prompt_kv_cache_size:
            self._caption_kv_cache.popitem(last=False)
        return kvs

    def infer_chunk(
        self,
        *,
        mode: str,
        caption_kv: list[tuple[mx.array, mx.array]],
        cond_video_latent: torch.Tensor | None,
        audio_ref: torch.Tensor,
        speech_cond: torch.Tensor,
        hw: tuple[int, int],
        seed: int,
        num_steps: int = 3,
        teacache: bool = False,
        teacache_layers: int = DEFAULT_TEACACHE_LAYERS,
    ) -> torch.Tensor:
        if num_steps not in AVATAR_SCHEDULES:
            raise ValueError(f"Avatar num_steps must be one of {sorted(AVATAR_SCHEDULES)}, got {num_steps}")
        if teacache and num_steps < 3:
            raise ValueError("Avatar teacache requires num_steps >= 3; 2-step schedules have no intermediate non-noise step")
        schedule = AVATAR_SCHEDULES[num_steps]
        prefill = mode == "prefill"
        if prefill:
            grid = (hw[0] // 16, hw[1] // 16)
            self.grid = grid
            self.generator = torch.Generator(device="cpu").manual_seed(seed)
            self.video_cache = []
            self.audio_cache = []
            self.chunk_index = 0
            chunk, frames = 0, 1
        else:
            if self.grid is None or self.generator is None:
                raise RuntimeError("Avatar MLX backbone requires prefill before decode")
            grid = self.grid
            chunk, frames = self.chunk_index, BODY_FRAMES

        h, w = grid
        f_tok = h * w
        n_v = frames * f_tok
        start_a = 0 if chunk == 0 else HEAD_AUDIO + (chunk - 1) * BODY_AUDIO
        cnt_a = HEAD_AUDIO if chunk == 0 else BODY_AUDIO
        dac = audio_ref[0, :, start_a : start_a + cnt_a].T.float().numpy()
        sp = speech_cond[0, :, start_a : start_a + cnt_a].T.float().numpy()
        a_in_raw = mx.array(np.concatenate((dac, sp), axis=-1)).astype(self.dtype)
        a_tok = _rms_norm_no_w(mx.matmul(a_in_raw, self.a_embed_w.T) + self.a_embed_b) * self.a_embed_norm

        hist_frames = sum(ck[0][0].shape[2] for ck in self.video_cache) // f_tok if self.video_cache else 0
        hist_audio = sum(ck[0][0].shape[2] for ck in self.audio_cache) if self.audio_cache else 0

        v_cos, v_sin, v_widths = _make_video_rope([(frames, h, w)], hist_frames, self.head_dim, mode="exp2")
        h_rope = _make_video_rope([(hist_frames, h, w)], 0, self.head_dim, mode="exp2") if hist_frames else None
        a_cos, a_sin, a_dim = _make_temp_rope(hist_audio, cnt_a, self.head_dim // 4, mode="exp2", interpolation=self.rope_interp)
        ah_rope = _make_temp_rope(0, hist_audio, self.head_dim // 4, mode="exp2", interpolation=self.rope_interp) if hist_audio else None

        new_ak_list, new_av_list = [], []
        static_k_pre: list[mx.array | None] = []
        static_v_pre: list[mx.array | None] = []
        static_k_post: list[mx.array] = []
        static_v_post: list[mx.array] = []

        for i, b in enumerate(self.blocks):
            cap_k, cap_v = caption_kv[i]
            aas, ag, ams, amg = b["a_mod"]
            aqkv = _linear(_rms_scale(a_tok, aas), b["a_qkv"]).reshape(cnt_a, self.heads, 3, self.head_dim)
            aqkv = mx.transpose(aqkv, (2, 1, 0, 3))
            aq, ak, av = aqkv[0:1], aqkv[1:2], mx.contiguous(aqkv[2:3])
            aq = _rms_norm_w(aq, b["a_q_norm"])
            ak = _rms_norm_w(ak, b["a_k_norm"])
            new_ak_list.append(ak)
            new_av_list.append(av)
            aq = _apply_rope_1d_hnd(aq, a_cos, a_sin, a_dim)
            ak_rot = _apply_rope_1d_hnd(ak, a_cos, a_sin, a_dim)
            if hist_audio and ah_rope is not None:
                hak = mx.concatenate([ck[0][i] for ck in self.audio_cache], axis=2)
                hav = mx.concatenate([ck[1][i] for ck in self.audio_cache], axis=2)
                hak_rot = _apply_rope_1d_hnd(hak, ah_rope[0], ah_rope[1], ah_rope[2])
                ak_all = mx.concatenate([hak_rot, ak_rot, cap_k], axis=2)
                av_all = mx.concatenate([hav, av, cap_v], axis=2)
            else:
                ak_all = mx.concatenate([ak_rot, cap_k], axis=2)
                av_all = mx.concatenate([av, cap_v], axis=2)
            a_att = mx.fast.scaled_dot_product_attention(aq, ak_all, av_all, scale=self.sdpa_scale)
            a_out = _linear(mx.transpose(a_att[0], (1, 0, 2)).reshape(cnt_a, self.hidden), b["a_proj"])
            a_tok = _res_rms_gate(a_tok, a_out, ag)
            a_m = _swiglu(_linear(_rms_scale(a_tok, ams), b["a_fc1"]))
            a_tok = _res_rms_gate(a_tok, _linear(a_m, b["a_fc2"]), amg)

            if hist_frames and h_rope is not None:
                hvk = mx.concatenate([ck[0][i] for ck in self.video_cache], axis=2)
                hvv = mx.concatenate([ck[1][i] for ck in self.video_cache], axis=2)
                static_k_pre.append(_apply_rope_3d_hnd(hvk, h_rope[0], h_rope[1], h_rope[2]) + b["r0"])
                static_v_pre.append(hvv)
            else:
                static_k_pre.append(None)
                static_v_pre.append(None)
            static_k_post.append(mx.concatenate([ak_rot, cap_k], axis=2))
            static_v_post.append(mx.concatenate([av, cap_v], axis=2))

        mx.eval(a_tok, new_ak_list, new_av_list, static_k_post, static_v_post)
        if hist_frames:
            mx.eval(static_k_pre, static_v_pre)

        prev_deltas: list[mx.array | None] = [None] * self.depth

        def run_fwd(vid_in: mx.array, step_idx: int, *, write: bool, use_teacache: bool):
            v = _rms_norm_no_w(mx.matmul(vid_in, self.patch_w.T) + self.patch_b) * self.patch_norm
            saved_k, saved_v = [], []
            for i, b in enumerate(self.blocks):
                if use_teacache and i < teacache_layers and prev_deltas[i] is not None:
                    v = v + prev_deltas[i]
                    continue
                v_start = v
                sc, gt, msc, mgt = b["x_mods"][step_idx]
                qkv = _linear(_rms_scale(v, sc), b["x_qkv"]).reshape(n_v, self.heads, 3, self.head_dim)
                qkv = mx.transpose(qkv, (2, 1, 0, 3))
                q, k, val = qkv[0:1], qkv[1:2], mx.contiguous(qkv[2:3])
                if self.head_dim == 128 and v_widths == (32, 48, 48):
                    if write:
                        k_norm = _rms_norm_w(k, b["k_norm"])
                        saved_k.append(k_norm)
                        saved_v.append(val)
                        k = _apply_rope_3d_hnd(k_norm, v_cos, v_sin, v_widths) + b["r0"]
                    else:
                        k = _rms_w_rope3d_128(k, b["k_norm"], v_cos, v_sin) + b["r0"]
                    q = _rms_w_rope3d_128(q, b["q_norm"], v_cos, v_sin) + b["r0"]
                else:
                    q = _rms_norm_w(q, b["q_norm"])
                    k = _rms_norm_w(k, b["k_norm"])
                    if write:
                        saved_k.append(k)
                        saved_v.append(val)
                    q = _apply_rope_3d_hnd(q, v_cos, v_sin, v_widths) + b["r0"]
                    k = _apply_rope_3d_hnd(k, v_cos, v_sin, v_widths) + b["r0"]
                if static_k_pre[i] is not None:
                    all_k = mx.concatenate([static_k_pre[i], k, static_k_post[i]], axis=2)
                    all_v = mx.concatenate([static_v_pre[i], val, static_v_post[i]], axis=2)
                else:
                    all_k = mx.concatenate([k, static_k_post[i]], axis=2)
                    all_v = mx.concatenate([val, static_v_post[i]], axis=2)
                att = mx.fast.scaled_dot_product_attention(q, all_k, all_v, scale=self.sdpa_scale)
                out = _linear(mx.transpose(att[0], (1, 0, 2)).reshape(n_v, self.hidden), b["x_proj"])
                v = _res_rms_gate(v, out, gt)
                m = _swiglu(_linear(_rms_scale(v, msc), b["x_fc1"]))
                v = _res_rms_gate(v, _linear(m, b["x_fc2"]), mgt)
                if teacache and i < teacache_layers and not use_teacache:
                    prev_deltas[i] = v - v_start
            out_v = mx.matmul(_rms_norm_no_w(v) * self.final_scales[step_idx], self.final_w.T) + self.final_b
            return out_v, saved_k, saved_v

        if prefill:
            if cond_video_latent is None:
                raise ValueError("Avatar prefill requires cond_video_latent")
            head_tok = mx.array(cond_video_latent[0, :, 0].flatten(1).T.float().numpy()).astype(self.dtype)
            _, new_vk, new_vv = run_fwd(head_tok, 0, write=True, use_teacache=False)
            mx.eval(new_vk, new_vv)
            video = head_tok
        else:
            vid_t = torch.randn((n_v, self.video_ch), generator=self.generator, device="cpu", dtype=torch.float32)
            video_f32 = mx.array(vid_t.numpy())
            clean_sink = (chunk < self.sink_chunks) and (num_steps == 3)
            for pos_i, (step_i, s, t) in enumerate(schedule):
                is_last = pos_i == len(schedule) - 1
                # TeaCache is strictly limited to the middle step of 3-step schedules (write=False),
                # so final-step and clean-sink KV cache entries always run all 24 blocks.
                reuse_now = teacache and (num_steps == 3) and (pos_i == 1)
                vel, new_vk, new_vv = run_fwd(
                    video_f32.astype(self.dtype),
                    step_i,
                    write=(not clean_sink and is_last),
                    use_teacache=reuse_now,
                )
                video_f32 = video_f32 + vel.astype(mx.float32) * (s - t)
                if new_vk:
                    mx.eval(video_f32, new_vk, new_vv)
                else:
                    mx.eval(video_f32)
            video = video_f32.astype(self.dtype)
            if clean_sink:
                _, new_vk, new_vv = run_fwd(video, 0, write=True, use_teacache=False)
                mx.eval(new_vk, new_vv)

        self.video_cache.append((new_vk, new_vv))
        self.audio_cache.append((new_ak_list, new_av_list))
        max_chunks = self.sink_chunks + self.window_chunks
        if len(self.video_cache) > max_chunks:
            self.video_cache = self.video_cache[: self.sink_chunks] + self.video_cache[-self.window_chunks :]
            self.audio_cache = self.audio_cache[: self.sink_chunks] + self.audio_cache[-self.window_chunks :]
        self.chunk_index = chunk + 1

        out_np = np.array(video.astype(mx.float32)).reshape(frames, h, w, self.video_ch).transpose(3, 0, 1, 2)[None]
        return torch.from_numpy(out_np.copy())

    def release(self) -> None:
        self.blocks.clear()
        self._caption_kv_cache.clear()
        self.reset()
        gc.collect()
        mx.clear_cache()


class ViduS3EditingMLXBackbone:
    """Resident MLX Editing Mini Backbone (FP16 video_x only; dormant audio branch ignored)."""

    def __init__(
        self,
        model_dir: Path,
        *,
        sink_chunks: int = 1,
        window_chunks: int = 6,
        prompt_kv_cache_size: int = 16,
    ) -> None:
        _ensure_mlx_gpu()
        self.model_dir = Path(model_dir).resolve()
        self.dtype = mx.float16
        self.sink_chunks = sink_chunks
        self.window_chunks = window_chunks
        self.prompt_kv_cache_size = prompt_kv_cache_size

        self.config, self.wmap = _load_shard_map(self.model_dir)
        self.hidden = int(self.config["hidden_size"])
        self.heads = int(self.config["num_attention_heads"])
        self.head_dim = self.hidden // self.heads
        self.depth = int(self.config["num_layers"])
        self.video_ch = int(self.config["video_channels"])
        self.sdpa_scale = 1.0 / math.sqrt(self.head_dim)
        self._caption_kv_cache: OrderedDict[str, list[tuple[mx.array, mx.array]]] = OrderedDict()
        self._static_cond_cache: OrderedDict[tuple[str, ...], list[tuple[mx.array, mx.array, mx.array, mx.array]]] = OrderedDict()
        self._src_kv_cache: tuple[str, list[tuple[mx.array, mx.array]]] | None = None

        reader = _ShardReader(self.wmap)
        try:
            with torch.no_grad():
                t_embs = [_timestep_embedding_cpu(t, self.hidden, reader, fp32_silu=False) for t in EDITING_TIMESTEPS]
                self._c_t_emb = t_embs[0].clone()
                self._x_t0_mod_cpu = [
                    _calc_adamod_cpu(f"vidu_blocks.{i}.x_adamod", t_embs[0], reader, fp32_silu=False)
                    for i in range(self.depth)
                ]
                self._c_mods_cpu = [
                    _calc_adamod_cpu(f"vidu_blocks.{i}.c_adamod", t_embs[0], reader, fp32_silu=False)
                    for i in range(self.depth)
                ]

                to_mx = lambda t: mx.array(t.float().numpy()).astype(self.dtype)
                self.patch_w = to_mx(reader.get("patch_embed.0.weight"))
                self.patch_b = to_mx(reader.get("patch_embed.0.bias"))
                self.patch_norm = to_mx(reader.get("patch_embed.1.weight"))

                fl_w = reader.get("final_layer.adaln_modulation.1.weight")
                fl_b = reader.get("final_layer.adaln_modulation.1.bias")
                self.final_scales = [to_mx(1 + F.linear(F.silu(te), fl_w, fl_b)) for te in t_embs]
                self.final_w = to_mx(reader.get("final_layer.linear.weight"))
                self.final_b = to_mx(reader.get("final_layer.linear.bias"))

                self.blocks: list[dict[str, Any]] = []
                for i in range(self.depth):
                    p = f"vidu_blocks.{i}"
                    x_mods = [
                        tuple(to_mx(z) for z in _calc_adamod_cpu(f"{p}.x_adamod", te, reader, fp32_silu=False))
                        for te in t_embs
                    ]

                    def load_x(name: str) -> mx.array:
                        return _i8_to_mx_fp16(reader.get(f"{name}.weight"), reader.get(f"{name}.weight_scale"))

                    blk = {
                        "x_mods": x_mods,
                        "x_qkv": load_x(f"{p}.self_attention.x_qkv"),
                        "x_proj": load_x(f"{p}.self_attention.x_proj"),
                        "x_fc1": load_x(f"{p}.x_mlp.linear_fc1"),
                        "x_fc2": load_x(f"{p}.x_mlp.linear_fc2"),
                        "q_norm": to_mx(reader.get(f"{p}.self_attention.q_layernorm.weight")),
                        "k_norm": to_mx(reader.get(f"{p}.self_attention.k_layernorm.weight")),
                    }
                    mx.eval(blk)
                    self.blocks.append(blk)
                    if (i + 1) % 6 == 0:
                        gc.collect()
                        mx.clear_cache()
        finally:
            reader.close()

        gc.collect()
        mx.clear_cache()
        mx.set_cache_limit(1024 * 1024 * 1024)
        mx.synchronize()
        self.reset()

    def reset(self) -> None:
        self.editing_cache: list[list[tuple[mx.array, mx.array]]] = []
        self.static_conditions: list[tuple[mx.array, mx.array, mx.array, mx.array]] = []
        self.chunk_index = 0
        self.grid: tuple[int, int] | None = None
        self.generator: torch.Generator | None = None

    def get_caption_kv(self, caption_hidden: torch.Tensor) -> list[tuple[mx.array, mx.array]]:
        """Compute (or hit LRU cache for) 24-layer static caption KV without keeping c_* resident."""
        key = _prompt_key(caption_hidden)
        cached = self._caption_kv_cache.get(key)
        if cached is not None:
            self._caption_kv_cache.move_to_end(key)
            return cached

        kvs = _compute_caption_kv_streamed(
            wmap=self.wmap,
            c_mods_cpu=self._c_mods_cpu,
            caption_hidden=caption_hidden,
            heads=self.heads,
            head_dim=self.head_dim,
            depth=self.depth,
            dtype=self.dtype,
        )
        self._caption_kv_cache[key] = kvs
        while len(self._caption_kv_cache) > self.prompt_kv_cache_size:
            self._caption_kv_cache.popitem(last=False)
        return kvs

    def _prefill_static(
        self,
        references: Sequence[torch.Tensor],
        caption_hidden: torch.Tensor,
    ) -> list[tuple[mx.array, mx.array, mx.array, mx.array]]:
        """Run exact Editing static prefill using bounded LRU cache for repeated prompt+ref pairs."""
        cond_key = (_prompt_key(caption_hidden), *(_prompt_key(r) for r in references))
        cached_cond = self._static_cond_cache.get(cond_key)
        if cached_cond is not None:
            self._static_cond_cache.move_to_end(cond_key)
            return cached_cond

        caption_kv = self.get_caption_kv(caption_hidden)
        ref_grids = [tuple(r.shape[2:]) for r in references]
        ref_rope = _make_video_rope(ref_grids, 0, self.head_dim, mode="pow", pinned=len(references) > 1)
        ref_seg = _make_temp_rope(2, 1, self.head_dim, mode="pow", dtype=self.dtype)

        ref_tok = torch.cat([r[0, :, 0].flatten(1).T for r in references], dim=0).to(torch.float32)
        ref_mx = mx.array(ref_tok.numpy()).astype(self.dtype)
        ref_mx = _rms_norm_no_w(mx.matmul(ref_mx, self.patch_w.T) + self.patch_b) * self.patch_norm
        mx.eval(ref_mx)

        conditions: list[tuple[mx.array, mx.array, mx.array, mx.array]] = []
        for i, b in enumerate(self.blocks):
            ck_mx, cv_mx = caption_kv[i]
            rs, rg, rms, rmg = b["x_mods"][0]
            n_ref = ref_mx.shape[0]
            rqkv = _linear(_rms_scale(ref_mx, rs), b["x_qkv"]).reshape(n_ref, self.heads, 3, self.head_dim)
            rqkv = mx.transpose(rqkv, (2, 1, 0, 3))
            rq, rk, rv = rqkv[0:1], rqkv[1:2], mx.contiguous(rqkv[2:3])
            if self.head_dim == 128 and ref_rope[2] == (32, 48, 48):
                rq = _rope1d_full_lp(_rms_w_rope3d_128(rq, b["q_norm"], ref_rope[0], ref_rope[1]), ref_seg[0], ref_seg[1])
                rk = _rope1d_full_lp(_rms_w_rope3d_128(rk, b["k_norm"], ref_rope[0], ref_rope[1]), ref_seg[0], ref_seg[1])
            else:
                rq = _apply_rope_3d_hnd(_rms_norm_w(rq, b["q_norm"]), ref_rope[0], ref_rope[1], ref_rope[2])
                rk = _apply_rope_3d_hnd(_rms_norm_w(rk, b["k_norm"]), ref_rope[0], ref_rope[1], ref_rope[2])
                rq = _apply_rope_1d_hnd(rq, ref_seg[0], ref_seg[1], ref_seg[2], low_precision=True)
                rk = _apply_rope_1d_hnd(rk, ref_seg[0], ref_seg[1], ref_seg[2], low_precision=True)

            all_k = mx.concatenate([rk, ck_mx], axis=2)
            all_v = mx.concatenate([rv, cv_mx], axis=2)
            r_att = mx.fast.scaled_dot_product_attention(rq, all_k, all_v, scale=self.sdpa_scale)
            r_out = _linear(mx.transpose(r_att[0], (1, 0, 2)).reshape(n_ref, self.hidden), b["x_proj"])
            ref_mx = _res_rms_gate(ref_mx, r_out, rg)
            r_m = _swiglu(_linear(_rms_scale(ref_mx, rms), b["x_fc1"]))
            ref_mx = _res_rms_gate(ref_mx, _linear(r_m, b["x_fc2"]), rmg)
            mx.eval(ref_mx, rk, rv)
            conditions.append((rk, rv, ck_mx, cv_mx))

        self._static_cond_cache[cond_key] = conditions
        while len(self._static_cond_cache) > 2:
            self._static_cond_cache.popitem(last=False)
        return conditions

    def precompute_source_kv(self, source_latent: torch.Tensor) -> list[tuple[mx.array, mx.array]]:
        """Batch-compute 24-layer source-stream (nk, nv) for short Editing clips (C <= 16)."""
        src_frames, height, width = source_latent.shape[2:]
        n_v = height * width
        max_len = self.sink_chunks + self.window_chunks
        cos_list, sin_list = [], []
        for c in range(src_frames):
            cs, sn, widths = _make_video_rope([(1, height, width)], min(c, max_len), self.head_dim, mode="pow")
            cos_list.append(cs)
            sin_list.append(sn)
        cos_all = mx.stack(cos_list, axis=0)
        sin_all = mx.stack(sin_list, axis=0)
        src_seg = _make_temp_rope(1, 1, self.head_dim, mode="pow", dtype=self.dtype)

        chunks_np = [source_latent[0, :, c].flatten(1).T.float().numpy() for c in range(src_frames)]
        src_all = mx.array(np.concatenate(chunks_np, axis=0)).astype(self.dtype)
        src_all = _rms_norm_no_w(mx.matmul(src_all, self.patch_w.T) + self.patch_b) * self.patch_norm
        mx.eval(src_all, cos_all, sin_all)

        layers_kv: list[tuple[mx.array, mx.array]] = []
        for b in self.blocks:
            ns, ng, nms, nmg = b["x_mods"][0]
            nqkv = _linear(_rms_scale(src_all, ns), b["x_qkv"]).reshape(src_frames, n_v, self.heads, 3, self.head_dim)
            nqkv = mx.transpose(nqkv, (3, 0, 2, 1, 4))
            nq, nk, nv = nqkv[0], nqkv[1], mx.contiguous(nqkv[2])
            if self.head_dim == 128 and widths == (32, 48, 48):
                nq = _rms_w_rope3d_128_batched(nq, b["q_norm"], cos_all, sin_all)
                nk = _rms_w_rope3d_128_batched(nk, b["k_norm"], cos_all, sin_all)
                nq = _rope1d_full_lp(nq, src_seg[0], src_seg[1])
                nk = _rope1d_full_lp(nk, src_seg[0], src_seg[1])
            else:
                nq = mx.concatenate(
                    [_apply_rope_1d_hnd(_apply_rope_3d_hnd(_rms_norm_w(nq[c:c+1], b["q_norm"]), cos_all[c], sin_all[c], widths), src_seg[0], src_seg[1], src_seg[2], low_precision=True) for c in range(src_frames)],
                    axis=0,
                )
                nk = mx.concatenate(
                    [_apply_rope_1d_hnd(_apply_rope_3d_hnd(_rms_norm_w(nk[c:c+1], b["k_norm"]), cos_all[c], sin_all[c], widths), src_seg[0], src_seg[1], src_seg[2], low_precision=True) for c in range(src_frames)],
                    axis=0,
                )
            s_att = mx.fast.scaled_dot_product_attention(nq, nk, nv, scale=self.sdpa_scale)
            s_out = _linear(mx.transpose(s_att, (0, 2, 1, 3)).reshape(src_frames * n_v, self.hidden), b["x_proj"])
            src_all = _res_rms_gate(src_all, s_out, ng)
            s_mlp = _linear(_swiglu(_linear(_rms_scale(src_all, nms), b["x_fc1"])), b["x_fc2"])
            src_all = _res_rms_gate(src_all, s_mlp, nmg)
            mx.eval(src_all, nk, nv)
            layers_kv.append((nk, nv))
        return layers_kv

    def infer_chunk(
        self,
        *,
        mode: str,
        source_latent: torch.Tensor,
        caption_hidden: torch.Tensor | None = None,
        reference_latents: Sequence[torch.Tensor] | None = None,
        seed: int = 42,
        num_steps: int = 2,
        teacache: bool = False,
        teacache_layers: int = DEFAULT_TEACACHE_LAYERS,
    ) -> torch.Tensor:
        if num_steps not in EDITING_SCHEDULES:
            raise ValueError(f"Editing num_steps must be one of {sorted(EDITING_SCHEDULES)}, got {num_steps}")
        if teacache:
            raise ValueError("Editing uses a 2-step schedule and does not support teacache")
        schedule = EDITING_SCHEDULES[num_steps]
        prefill = mode == "prefill"
        chunk = 0 if prefill else self.chunk_index
        src_frames, height, width = source_latent.shape[2:]
        grid = (height, width)
        n_v = height * width
        idx_src = 0 if src_frames == 1 else chunk
        src_tok = mx.array(source_latent[0, :, idx_src].flatten(1).T.float().numpy()).astype(self.dtype)

        if prefill:
            if caption_hidden is None or not reference_latents:
                raise ValueError("Editing prefill requires caption_hidden and reference_latents")
            self.reset()
            self.generator = torch.Generator(device="cpu").manual_seed(seed)
            self.grid = grid
            self.static_conditions = self._prefill_static(reference_latents, caption_hidden)
            if 1 <= src_frames <= 16 and psutil.virtual_memory().available >= 12 * 1024**3:
                src_key = _prompt_key(source_latent)
                if self._src_kv_cache is None or self._src_kv_cache[0] != src_key:
                    self._src_kv_cache = (src_key, self.precompute_source_kv(source_latent))
        else:
            if self.generator is None or grid != self.grid:
                raise RuntimeError("Editing MLX backbone requires prefill with matching spatial size")

        cache = self.editing_cache
        sink_count = min(self.sink_chunks, len(cache))
        pos_video = _make_video_rope([(1, height, width)], len(cache), self.head_dim, mode="pow")
        pos_win = (
            _make_video_rope([(len(cache) - sink_count, height, width)], sink_count, self.head_dim, mode="pow")
            if len(cache) > sink_count
            else None
        )
        src_seg = _make_temp_rope(1, 1, self.head_dim, mode="pow", dtype=self.dtype)
        use_cached_src = (
            self._src_kv_cache is not None
            and idx_src < self._src_kv_cache[1][0][0].shape[0]
            and len(cache) == min(chunk, self.sink_chunks + self.window_chunks)
        )
        cached_src_layers = self._src_kv_cache[1] if use_cached_src else None

        # Precompute history + static reference/caption KV ONCE per chunk.
        static_k: list[mx.array] = []
        static_v: list[mx.array] = []
        for i in range(self.depth):
            rk, rv, ck, cv = self.static_conditions[i]
            ks = [part[i][0] for part in cache[:sink_count]]
            vs = [part[i][1] for part in cache[:sink_count]]
            if pos_win is not None and len(cache) > sink_count:
                wk = mx.concatenate([part[i][0] for part in cache[sink_count:]], axis=2)
                wv = mx.concatenate([part[i][1] for part in cache[sink_count:]], axis=2)
                ks.append(_apply_rope_3d_hnd(wk, pos_win[0], pos_win[1], pos_win[2]))
                vs.append(wv)
            ks.extend((rk, ck))
            vs.extend((rv, cv))
            static_k.append(mx.concatenate(ks, axis=2))
            static_v.append(mx.concatenate(vs, axis=2))
        mx.eval(static_k, static_v)

        src_emb = None if cached_src_layers is not None else (
            _rms_norm_no_w(mx.matmul(src_tok, self.patch_w.T) + self.patch_b) * self.patch_norm
        )
        vid_t = torch.randn((n_v, self.video_ch), generator=self.generator, device="cpu", dtype=torch.float32)
        video_f32 = mx.array(vid_t.numpy())
        cache_sink = chunk < self.sink_chunks

        current_kv: list[tuple[mx.array, mx.array]] = []
        # Exact src-stream caching across Euler steps: nk, nv are invariant to tgt/step_i.
        src_step_kv: list[tuple[mx.array, mx.array]] = []
        use_fast_128 = self.head_dim == 128 and pos_video[2] == (32, 48, 48)

        for pos_i, (step_i, s, t) in enumerate(schedule):
            is_last = pos_i == len(schedule) - 1
            write = is_last

            tgt = _rms_norm_no_w(mx.matmul(video_f32.astype(self.dtype), self.patch_w.T) + self.patch_b) * self.patch_norm
            src = src_emb if pos_i == 0 else None
            saved: list[tuple[mx.array, mx.array]] = []
            for i, b in enumerate(self.blocks):
                xs, xg, xms, xmg = b["x_mods"][step_i]
                ns, ng, nms, nmg = b["x_mods"][0]
                if cached_src_layers is not None:
                    nk = cached_src_layers[i][0][idx_src : idx_src + 1]
                    nv = cached_src_layers[i][1][idx_src : idx_src + 1]
                    xqkv = _linear(_rms_scale(tgt, xs), b["x_qkv"]).reshape(n_v, self.heads, 3, self.head_dim)
                    xqkv = mx.transpose(xqkv, (2, 1, 0, 3))
                    xq, xk_raw, xv = xqkv[0:1], xqkv[1:2], mx.contiguous(xqkv[2:3])
                    if use_fast_128:
                        xq = _rms_w_rope3d_128(xq, b["q_norm"], pos_video[0], pos_video[1])
                        xk_norm = _rms_norm_w(xk_raw, b["k_norm"])
                        xk_rot = _apply_rope_3d_hnd(xk_norm, pos_video[0], pos_video[1], pos_video[2])
                    else:
                        xq = _apply_rope_3d_hnd(_rms_norm_w(xq, b["q_norm"]), pos_video[0], pos_video[1], pos_video[2])
                        xk_norm = _rms_norm_w(xk_raw, b["k_norm"])
                        xk_rot = _apply_rope_3d_hnd(xk_norm, pos_video[0], pos_video[1], pos_video[2])
                    if write:
                        saved.append((xk_rot, xv) if cache_sink else (xk_norm, xv))
                    all_k = mx.concatenate([static_k[i], xk_rot, nk], axis=2)
                    all_v = mx.concatenate([static_v[i], xv, nv], axis=2)
                    t_att = mx.fast.scaled_dot_product_attention(xq, all_k, all_v, scale=self.sdpa_scale)
                    t_out = _linear(mx.transpose(t_att[0], (1, 0, 2)).reshape(n_v, self.hidden), b["x_proj"])
                    tgt = _res_rms_gate(tgt, t_out, xg)
                    t_mlp = _linear(_swiglu(_linear(_rms_scale(tgt, xms), b["x_fc1"])), b["x_fc2"])
                    tgt = _res_rms_gate(tgt, t_mlp, xmg)
                elif pos_i == 0:
                    assert src is not None
                    # Batch tgt + src projections on step 0 and cache src (nk, nv) for step 1.
                    comb_qkv_in = mx.concatenate([_rms_scale(tgt, xs), _rms_scale(src, ns)], axis=0)
                    qkv_both = _linear(comb_qkv_in, b["x_qkv"])
                    xqkv = mx.transpose(qkv_both[:n_v].reshape(n_v, self.heads, 3, self.head_dim), (2, 1, 0, 3))
                    nqkv = mx.transpose(qkv_both[n_v:].reshape(n_v, self.heads, 3, self.head_dim), (2, 1, 0, 3))
                    xq, xk_raw, xv = xqkv[0:1], xqkv[1:2], mx.contiguous(xqkv[2:3])
                    nq, nk, nv = nqkv[0:1], nqkv[1:2], mx.contiguous(nqkv[2:3])
                    if use_fast_128:
                        xq = _rms_w_rope3d_128(xq, b["q_norm"], pos_video[0], pos_video[1])
                        xk_norm = _rms_norm_w(xk_raw, b["k_norm"])
                        xk_rot = _apply_rope_3d_hnd(xk_norm, pos_video[0], pos_video[1], pos_video[2])
                        nq = _rope1d_full_lp(_rms_w_rope3d_128(nq, b["q_norm"], pos_video[0], pos_video[1]), src_seg[0], src_seg[1])
                        nk = _rope1d_full_lp(_rms_w_rope3d_128(nk, b["k_norm"], pos_video[0], pos_video[1]), src_seg[0], src_seg[1])
                    else:
                        xq = _apply_rope_3d_hnd(_rms_norm_w(xq, b["q_norm"]), pos_video[0], pos_video[1], pos_video[2])
                        xk_norm = _rms_norm_w(xk_raw, b["k_norm"])
                        xk_rot = _apply_rope_3d_hnd(xk_norm, pos_video[0], pos_video[1], pos_video[2])
                        nq = _apply_rope_1d_hnd(_apply_rope_3d_hnd(_rms_norm_w(nq, b["q_norm"]), pos_video[0], pos_video[1], pos_video[2]), src_seg[0], src_seg[1], src_seg[2], low_precision=True)
                        nk = _apply_rope_1d_hnd(_apply_rope_3d_hnd(_rms_norm_w(nk, b["k_norm"]), pos_video[0], pos_video[1], pos_video[2]), src_seg[0], src_seg[1], src_seg[2], low_precision=True)
                    src_step_kv.append((nk, nv))
                    if write:
                        saved.append((xk_rot, xv) if cache_sink else (xk_norm, xv))

                    all_k = mx.concatenate([static_k[i], xk_rot, nk], axis=2)
                    all_v = mx.concatenate([static_v[i], xv, nv], axis=2)
                    t_att = mx.fast.scaled_dot_product_attention(xq, all_k, all_v, scale=self.sdpa_scale)
                    s_att = mx.fast.scaled_dot_product_attention(nq, nk, nv, scale=self.sdpa_scale)
                    att_both = mx.concatenate(
                        [
                            mx.transpose(t_att[0], (1, 0, 2)).reshape(n_v, self.hidden),
                            mx.transpose(s_att[0], (1, 0, 2)).reshape(n_v, self.hidden),
                        ],
                        axis=0,
                    )
                    out_both = _linear(att_both, b["x_proj"])
                    tgt = _res_rms_gate(tgt, out_both[:n_v], xg)
                    src = _res_rms_gate(src, out_both[n_v:], ng)
                    if i < self.depth - 1:
                        comb = mx.concatenate([_rms_scale(tgt, xms), _rms_scale(src, nms)], axis=0)
                        mlp_out = _linear(_swiglu(_linear(comb, b["x_fc1"])), b["x_fc2"])
                        tgt = _res_rms_gate(tgt, mlp_out[:n_v], xmg)
                        src = _res_rms_gate(src, mlp_out[n_v:], nmg)
                    else:
                        t_mlp = _linear(_swiglu(_linear(_rms_scale(tgt, xms), b["x_fc1"])), b["x_fc2"])
                        tgt = _res_rms_gate(tgt, t_mlp, xmg)
                else:
                    nk, nv = src_step_kv[i]
                    xqkv = _linear(_rms_scale(tgt, xs), b["x_qkv"]).reshape(n_v, self.heads, 3, self.head_dim)
                    xqkv = mx.transpose(xqkv, (2, 1, 0, 3))
                    xq, xk_raw, xv = xqkv[0:1], xqkv[1:2], mx.contiguous(xqkv[2:3])
                    if use_fast_128:
                        xq = _rms_w_rope3d_128(xq, b["q_norm"], pos_video[0], pos_video[1])
                        xk_norm = _rms_norm_w(xk_raw, b["k_norm"])
                        xk_rot = _apply_rope_3d_hnd(xk_norm, pos_video[0], pos_video[1], pos_video[2])
                    else:
                        xq = _apply_rope_3d_hnd(_rms_norm_w(xq, b["q_norm"]), pos_video[0], pos_video[1], pos_video[2])
                        xk_norm = _rms_norm_w(xk_raw, b["k_norm"])
                        xk_rot = _apply_rope_3d_hnd(xk_norm, pos_video[0], pos_video[1], pos_video[2])
                    if write:
                        saved.append((xk_rot, xv) if cache_sink else (xk_norm, xv))
                    all_k = mx.concatenate([static_k[i], xk_rot, nk], axis=2)
                    all_v = mx.concatenate([static_v[i], xv, nv], axis=2)
                    t_att = mx.fast.scaled_dot_product_attention(xq, all_k, all_v, scale=self.sdpa_scale)
                    t_out = _linear(mx.transpose(t_att[0], (1, 0, 2)).reshape(n_v, self.hidden), b["x_proj"])
                    tgt = _res_rms_gate(tgt, t_out, xg)
                    t_mlp = _linear(_swiglu(_linear(_rms_scale(tgt, xms), b["x_fc1"])), b["x_fc2"])
                    tgt = _res_rms_gate(tgt, t_mlp, xmg)

            vel = mx.matmul(_rms_norm_no_w(tgt) * self.final_scales[step_i], self.final_w.T) + self.final_b
            video_f32 = video_f32 + vel.astype(mx.float32) * (s - t)
            if write:
                current_kv = saved
                mx.eval(video_f32, current_kv)
            else:
                mx.eval(video_f32)

        self.editing_cache.append(current_kv)
        max_chunks = self.sink_chunks + self.window_chunks
        if len(self.editing_cache) > max_chunks:
            self.editing_cache = self.editing_cache[: self.sink_chunks] + self.editing_cache[-self.window_chunks :]
        self.chunk_index = chunk + 1

        out_np = np.array(video_f32).T.reshape(1, self.video_ch, 1, height, width)
        return torch.from_numpy(out_np.copy())

    def release(self) -> None:
        self.blocks.clear()
        self._caption_kv_cache.clear()
        self._static_cond_cache.clear()
        self._src_kv_cache = None
        self.reset()
        gc.collect()
        mx.clear_cache()
