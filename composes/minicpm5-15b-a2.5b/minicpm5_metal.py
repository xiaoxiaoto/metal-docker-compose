# SPDX-License-Identifier: Apache-2.0
"""MiniCPM5-15B-A2.5B MoE + DSpark adapter for vLLM Metal 0.34.0."""

from __future__ import annotations

import json
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, cast

import mlx.core as mx
import mlx.nn as nn
import torch
from mlx.utils import tree_flatten
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import BaseModelArgs, create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache
from mlx_lm.models.switch_layers import SwitchGLU
from safetensors import safe_open
from transformers import CONFIG_MAPPING, PretrainedConfig

MODEL_TYPE = "minicpm5_moe"
ARCHITECTURE = "MiniCPM5MoEForCausalLM"
SHARED_DRAFT_HEAD_KEYS = frozenset({"embed_tokens.weight", "lm_head.weight"})
_registered = False


class MiniCPM5MoEConfig(PretrainedConfig):
    model_type = MODEL_TYPE

    def __init__(
        self,
        vocab_size: int = 130560,
        hidden_size: int = 2048,
        intermediate_size: int = 8192,
        moe_intermediate_size: int = 512,
        num_hidden_layers: int = 28,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 2,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 524288,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        bos_token_id: int = 0,
        eos_token_id: Any = None,
        pad_token_id: int = 1,
        tie_word_embeddings: bool = False,
        rope_theta: float = 5000000.0,
        rope_scaling: Optional[dict[str, Any]] = None,
        rope_parameters: Optional[dict[str, Any]] = None,
        n_routed_experts: int = 160,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = 16,
        first_k_dense_replace: int = 1,
        routed_scaling_factor: float = 3.66,
        n_group: int = 1,
        topk_group: int = 1,
        norm_topk_prob: bool = True,
        attention_bias: bool = False,
        mlp_bias: bool = False,
        use_gated_attention: bool = True,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.rope_parameters = rope_parameters
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.first_k_dense_replace = first_k_dense_replace
        self.routed_scaling_factor = routed_scaling_factor
        self.n_group = n_group
        self.topk_group = topk_group
        self.norm_topk_prob = norm_topk_prob
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        self.use_gated_attention = use_gated_attention
        if eos_token_id is None:
            eos_token_id = [1, 130073]
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class MiniCPM5MoEForCausalLM(torch.nn.Module):
    """Metadata stub for vLLM 0.34.0; actual execution runs in MLX via vllm-metal."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        raise RuntimeError("MiniCPM5MoEForCausalLM runs only on the vLLM Metal MLX backend")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
        raise NotImplementedError


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    vocab_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    first_k_dense_replace: int
    routed_scaling_factor: float = 1.0
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_parameters: Optional[dict[str, Any]] = None
    rope_scaling: Optional[dict[str, Any]] = None
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    attention_bias: bool = False
    mlp_bias: bool = False
    use_gated_attention: bool = False
    tie_word_embeddings: bool = False
    hidden_act: str = "silu"
    max_position_embeddings: int = 524288


def _make_rope(args: ModelArgs) -> nn.RoPE:
    parameters = args.rope_parameters or args.rope_scaling or {}
    if parameters.get("rope_type", parameters.get("type", "default")) != "default":
        raise ValueError("MiniCPM5 MoE requires full-head RoPE without scaling")
    return nn.RoPE(
        args.head_dim,
        traditional=False,
        base=parameters.get("rope_theta", args.rope_theta),
    )


class MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = False) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)
        object.__setattr__(self, "_compiled_fn", None)

    def _forward(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))

    def __call__(self, x: mx.array) -> mx.array:
        tokens = x.shape[0] if x.ndim == 2 else (x.shape[0] * x.shape[1] if x.ndim == 3 else 0)
        if _COMPILED_MLP_ENABLED and not self.training and 0 < tokens <= 16:
            fn = self._compiled_fn
            if fn is None:
                fn = mx.compile(self._forward)
                object.__setattr__(self, "_compiled_fn", fn)
            return fn(x)
        return self._forward(x)


@mx.compile
def _gated_attn_out(out: mx.array, gate: mx.array) -> mx.array:
    return out.transpose(0, 2, 1, 3) * mx.sigmoid(gate)


_COMPILED_MLP_ENABLED = os.environ.get("VLLM_METAL_COMPILED_MLP", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)


class Router(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = args
        self.weight = mx.zeros((args.n_routed_experts, args.hidden_size))
        self.e_score_correction_bias = mx.zeros((args.n_routed_experts,))

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        args = self.args
        w = self.weight if self.weight.dtype == mx.float32 else self.weight.astype(mx.float32)
        logits = x.astype(mx.float32) @ w.T
        scores = mx.sigmoid(logits)
        ranking = scores + self.e_score_correction_bias
        if args.topk_group < args.n_group:
            groups = mx.unflatten(ranking, -1, (args.n_group, -1))
            group_scores = mx.topk(groups, 2, axis=-1).sum(-1)
            kept = mx.argpartition(-group_scores, args.topk_group - 1, axis=-1)[
                ..., : args.topk_group
            ]
            mask = mx.put_along_axis(
                mx.zeros(group_scores.shape, dtype=mx.bool_),
                kept,
                mx.array(True),
                axis=-1,
            )
            ranking = mx.where(mask[..., None], groups, -mx.inf).flatten(-2)
        k = args.num_experts_per_tok
        indices = mx.argpartition(-ranking, k - 1, axis=-1)[..., :k]
        indices = mx.stop_gradient(indices)
        weights = mx.take_along_axis(scores, indices, axis=-1)
        if args.norm_topk_prob:
            weights = weights / (weights.sum(-1, keepdims=True) + 1e-20)
        return indices, weights


class MoE(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.gate = Router(args)
        self.switch_mlp = SwitchGLU(
            args.hidden_size,
            args.moe_intermediate_size,
            args.n_routed_experts,
            bias=args.mlp_bias,
        )
        self.shared_experts = (
            MLP(
                args.hidden_size,
                args.moe_intermediate_size * args.n_shared_experts,
                args.mlp_bias,
            )
            if args.n_shared_experts
            else None
        )
        self.routed_scaling_factor = args.routed_scaling_factor

    def _forward(self, x: mx.array) -> mx.array:
        indices, scores = self.gate(x)
        experts = self.switch_mlp(x, indices)
        routed = (experts * scores[..., None]).sum(-2) * self.routed_scaling_factor
        routed = routed.astype(x.dtype)
        if self.shared_experts is not None:
            routed = routed + self.shared_experts(x)
        return routed

    def __call__(self, x: mx.array) -> mx.array:
        # Avoid wrapping SwitchGLU/argpartition and nested shared_experts MLP compile in an outer mx.compile.
        return self._forward(x)


class Attention(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        self.gated = args.use_gated_attention
        self.scale = self.head_dim**-0.5
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(
            args.hidden_size, q_dim * (2 if self.gated else 1), bias=args.attention_bias
        )
        self.k_proj = nn.Linear(args.hidden_size, kv_dim, bias=args.attention_bias)
        self.v_proj = nn.Linear(args.hidden_size, kv_dim, bias=args.attention_bias)
        self.o_proj = nn.Linear(q_dim, args.hidden_size, bias=args.attention_bias)
        self.rope = _make_rope(args)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None, cache: Any = None) -> mx.array:
        batch, length, _ = x.shape
        q = self.q_proj(x).reshape(batch, length, self.n_heads, -1)
        gate = None
        if self.gated:
            q, gate = mx.split(q, 2, axis=-1)
        k = self.k_proj(x).reshape(batch, length, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch, length, self.n_kv_heads, self.head_dim)
        offset = cache.offset if cache is not None else 0
        q = self.rope(q.transpose(0, 2, 1, 3), offset=offset)
        k = self.rope(k.transpose(0, 2, 1, 3), offset=offset)
        v = v.transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        if gate is not None:
            out = _gated_attn_out(out, gate)
        else:
            out = out.transpose(0, 2, 1, 3)
        return self.o_proj(out.reshape(batch, length, -1))


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, attention: Attention, mlp: nn.Module) -> None:
        super().__init__()
        self.self_attn = attention
        self.mlp = mlp
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x: mx.array, mask: Optional[mx.array] = None, cache: Any = None) -> mx.array:
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class MiniCPM5Model(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            DecoderLayer(
                args,
                Attention(args),
                (
                    MLP(args.hidden_size, args.intermediate_size, args.mlp_bias)
                    if index < args.first_k_dense_replace
                    else MoE(args)
                ),
            )
            for index in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(
        self,
        inputs: mx.array,
        cache: Any = None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(h, cache[0])
        for layer, entry in zip(self.layers, cache):
            h = layer(h, mask, entry)
        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        if args.hidden_act != "silu":
            raise ValueError("MiniCPM5 MoE requires SwiGLU")
        self.args = args
        self.model_type = args.model_type
        self.model = MiniCPM5Model(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(
        self,
        inputs: mx.array,
        cache: Any = None,
        input_embeddings: Optional[mx.array] = None,
    ) -> mx.array:
        out = self.model(inputs, cache=cache, input_embeddings=input_embeddings)
        if self.args.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        return self.lm_head(out)

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        weights = dict(weights)
        for i in range(self.args.first_k_dense_replace, self.args.num_hidden_layers):
            prefix = f"model.layers.{i}.mlp"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                first = f"{prefix}.experts.0.{proj}.weight"
                if first not in weights:
                    continue
                stacked = mx.stack(
                    [
                        weights.pop(f"{prefix}.experts.{e}.{proj}.weight")
                        for e in range(self.args.n_routed_experts)
                    ],
                    axis=0,
                )
                weights[f"{prefix}.switch_mlp.{proj}.weight"] = stacked
        return weights

    @property
    def cast_predicate(self):
        # Router correction biases (~200) and router gate weights stay float32 to avoid precision loss and per-step casts.
        def predicate(key: str) -> bool:
            return "e_score_correction_bias" not in key and not key.endswith(".mlp.gate.weight")

        return predicate

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        return [KVCache() for _ in self.layers]


def _install_mlx_lm_module() -> None:
    module_name = f"mlx_lm.models.{MODEL_TYPE}"
    if module_name in sys.modules:
        return
    module = types.ModuleType(module_name)
    module.Model = Model  # type: ignore[attr-defined]
    module.ModelArgs = ModelArgs  # type: ignore[attr-defined]
    module.DecoderLayer = DecoderLayer  # type: ignore[attr-defined]
    sys.modules[module_name] = module


def _load_shared_head_dspark(
    path: str | Path,
    *,
    target_config: dict[str, Any],
    target_model: nn.Module,
    draft_quantization: str | None = None,
) -> Any:
    from vllm_metal.config import (
        DSPARK_DRAFT_QUANTIZATION_KEY,
        DSPARK_DRAFT_QUANTIZATION_Q4,
    )
    from vllm_metal.v1.dspark import DSparkConfig, DSparkModel

    path = Path(path)

    if (
        draft_quantization is not None
        and draft_quantization != DSPARK_DRAFT_QUANTIZATION_Q4
    ):
        raise ValueError(
            f"{DSPARK_DRAFT_QUANTIZATION_KEY} must be "
            f"{DSPARK_DRAFT_QUANTIZATION_Q4!r}, got {draft_quantization!r}"
        )
    config = DSparkConfig.from_dict(
        json.loads((path / "config.json").read_text()), target_config=target_config
    )
    config.backbone.validate_target(target_config)
    if draft_quantization == DSPARK_DRAFT_QUANTIZATION_Q4:
        config.validate_q4_dimensions()
    model = DSparkModel(config)

    files = sorted(path.glob("*.safetensors"))
    if len(files) != 1 or (path / "model.safetensors.index.json").exists():
        raise ValueError("DSpark qualification requires one unsharded safetensors file")

    with safe_open(files[0], framework="numpy") as stream:
        checkpoint_keys = set(stream.keys())

    shared_heads = not (checkpoint_keys & SHARED_DRAFT_HEAD_KEYS)
    if shared_heads:
        # Bind frozen target embed_tokens and lm_head before loading so lazy draft placeholders are never materialized.
        model.embed_tokens = target_model.model.embed_tokens
        model.lm_head = target_model.lm_head

    parameters = cast(list[tuple[str, mx.array]], tree_flatten(model.parameters()))
    names = {name.removeprefix("backbone."): name for name, _ in parameters}
    if len(names) != len(parameters):
        raise ValueError("DSpark checkpoint tensor names collide after renaming")
    expected = {
        name.removeprefix("backbone."): tuple(tensor.shape)
        for name, tensor in parameters
        if not (shared_heads and name in SHARED_DRAFT_HEAD_KEYS)
    }

    with safe_open(files[0], framework="numpy") as stream:
        if set(stream.keys()) != expected.keys():
            raise ValueError("DSpark checkpoint tensor names do not match the model")
        dtypes = set()
        for name, shape in expected.items():
            tensor = stream.get_slice(name)
            dtypes.add(tensor.get_dtype())
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() not in {
                "F16",
                "BF16",
                "F32",
            }:
                raise ValueError(f"Invalid DSpark tensor shape or dtype: {name}")
        if len(dtypes) != 1:
            raise ValueError("DSpark qualification requires uniform checkpoint precision")

    weights = cast(dict[str, mx.array], mx.load(files[0]))
    model.load_weights(
        [(names[name], value) for name, value in weights.items()],
        strict=not shared_heads,
    )
    model.eval()
    draft_only = [
        tensor
        for name, tensor in cast(list[tuple[str, mx.array]], tree_flatten(model.parameters()))
        if not (shared_heads and name in SHARED_DRAFT_HEAD_KEYS)
    ]
    mx.eval(draft_only)
    if not all(bool(mx.all(mx.isfinite(tensor))) for tensor in draft_only):
        raise ValueError("DSpark checkpoint contains non-finite weights")
    if shared_heads and (
        model.embed_tokens.weight.dtype != model.backbone.fc.weight.dtype
        or model.lm_head.weight.dtype != model.backbone.fc.weight.dtype
    ):
        raise ValueError("DSpark shared target embed_tokens/lm_head must match draft precision")
    if draft_quantization == DSPARK_DRAFT_QUANTIZATION_Q4:
        model.quantize_draft_linears()
    return model


def _install_dspark_hooks() -> None:
    from vllm_metal.attention.patching import find_layers
    from vllm_metal.patches import aux_hidden_states
    from vllm_metal.v1 import dflash, dspark_proposer

    orig_aux_init = aux_hidden_states.AuxHiddenStateCapture.__init__

    def patched_aux_init(self, model: nn.Module, layer_ids: tuple[int, ...]) -> None:
        layers = find_layers(model)
        if layers and all(isinstance(layer, DecoderLayer) for layer in layers):
            if not layer_ids or any(
                type(i) is not int or i < 0 or i > len(layers) for i in layer_ids
            ):
                raise ValueError(f"Invalid auxiliary layer IDs: {layer_ids}")
            self.layer_ids = layer_ids
            self._layers = layers
            self._extractors = {
                index: aux_hidden_states._tensor_output
                for index in sorted({max(i - 1, 0) for i in layer_ids})
            }
            return
        orig_aux_init(self, model, layer_ids)

    aux_hidden_states.AuxHiddenStateCapture.__init__ = patched_aux_init

    orig_validate_target = dflash.DFlashConfig.validate_target

    def patched_validate_target(self, target) -> None:
        if target.get("model_type") == MODEL_TYPE:
            expected = {
                "hidden_size": self.hidden_size,
                "vocab_size": self.vocab_size,
                "num_hidden_layers": self.num_target_layers,
            }
            for name, value in expected.items():
                if target.get(name) != value:
                    raise ValueError(f"DFlash target {name} must be {value!r}")
            return
        orig_validate_target(self, target)

    dflash.DFlashConfig.validate_target = patched_validate_target

    orig_build = dspark_proposer.DSparkProposer.build.__func__

    def patched_build(cls, runner):
        if getattr(runner.model_config.hf_config, "model_type", None) != MODEL_TYPE:
            return orig_build(cls, runner)

        from vllm_metal.config import (
            DSPARK_DRAFT_QUANTIZATION_KEY,
            DSPARK_DRAFT_QUANTIZATION_Q4,
            DSPARK_Q4_GROUP_SIZE,
        )
        from vllm_metal.v1.dspark import DSparkModel

        spec = runner.vllm_config.speculative_config
        assert spec is not None and spec.draft_model_config is not None
        if (
            spec.enable_adaptive_verification
            or spec.draft_sample_method != "greedy"
            or spec.rejection_sample_method != "standard"
        ):
            raise NotImplementedError(
                "DSpark on Metal requires greedy drafting and standard verification "
                "without adaptive verification"
            )
        hf_config = spec.draft_model_config.hf_config
        draft_topk = spec.dspark_draft_topk
        if draft_topk is None:
            draft_topk = getattr(hf_config, "dspark_draft_topk", None)
        if draft_topk is not None:
            DSparkModel.validate_draft_topk(draft_topk, hf_config.vocab_size)
        if (
            spec.quantization is not None
            or spec.draft_model_config.quantization is not None
        ):
            raise NotImplementedError(
                "DSpark on Metal requires an unquantized draft checkpoint"
            )
        if spec.kv_cache_dtype not in (None, "auto"):
            requested_dtype = {
                "float16": mx.float16,
                "bfloat16": mx.bfloat16,
            }.get(spec.kv_cache_dtype)
            if requested_dtype is None or requested_dtype != runner.kv_cache_dtype:
                raise NotImplementedError(
                    "DSpark on Metal requires draft KV in the target activation precision"
                )
        path = cls._checkpoint_path(runner)
        additional = runner.vllm_config.additional_config
        draft_quantization = (
            additional.get(DSPARK_DRAFT_QUANTIZATION_KEY)
            if isinstance(additional, dict)
            else None
        )
        model = _load_shared_head_dspark(
            path,
            target_config=runner.model_config.hf_config.to_dict(),
            target_model=runner._forward_model,
            draft_quantization=draft_quantization,
        )
        if model.backbone.fc.weight.dtype != runner.kv_cache_dtype:
            raise NotImplementedError(
                "DSpark on Metal requires matching target and draft activation precision"
            )
        if draft_quantization == DSPARK_DRAFT_QUANTIZATION_Q4:
            dspark_proposer.logger.info(
                "DSpark draft linears use affine Q4 (group_size=%d); "
                "activations and KV remain %s",
                DSPARK_Q4_GROUP_SIZE,
                model.embed_tokens.weight.dtype,
            )
        proposer = cls(
            model,
            num_draft_tokens=spec.num_speculative_tokens,
            controller=runner._spec_decode_controller,
            draft_topk=draft_topk,
            enable_prefix_caching=runner.vllm_config.cache_config.enable_prefix_caching,
        )
        proposer.max_model_len = min(
            proposer.max_model_len, spec.draft_model_config.max_model_len
        )
        return proposer

    dspark_proposer.DSparkProposer.build = classmethod(patched_build)


def register() -> None:
    """Process-local plugin; never mutate shared backend package files."""
    global _registered
    if _registered:
        return

    CONFIG_MAPPING.register(MODEL_TYPE, MiniCPM5MoEConfig, exist_ok=True)

    from vllm.model_executor.models.registry import ModelRegistry

    ModelRegistry.register_model(ARCHITECTURE, MiniCPM5MoEForCausalLM)

    from vllm.tool_parsers import ToolParserManager
    from minicpm5_tool_parser import MiniCPM5XMLToolParser

    ToolParserManager.register_module("minicpm5", force=True, module=MiniCPM5XMLToolParser)

    _install_mlx_lm_module()
    _install_dspark_hooks()
    _registered = True
