"""Reuse mlx-audio MOSS in vLLM Metal's existing one-shot STT runner."""

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import torch
from mlx_audio.stt.models.moss_transcribe_diarize import Model
from mlx_audio.stt.models.moss_transcribe_diarize.config import ModelConfig
from transformers import AutoTokenizer
from vllm_metal.stt.runtime import STTRuntimeAdapter
from vllm_metal.stt.serve import STTRequestInput, VLLMSTTRequestAdapter


MODEL_TYPE = "moss_transcribe_diarize"
_registered = False


def to_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().float().numpy()
    return np.asarray(value)


_WHISPER_COMPILED_CLASSES = {}


def _install_compiled_whisper_ffn(model):
    encoder = getattr(getattr(model, "model", None), "whisper_encoder", None)
    layers = getattr(encoder, "layers", None)
    if not layers:
        return
    for layer in layers:
        if not (hasattr(layer, "self_attn") and hasattr(layer, "self_attn_layer_norm")
                and hasattr(layer, "final_layer_norm") and hasattr(layer, "fc1") and hasattr(layer, "fc2")):
            continue
        base_cls = type(layer)
        if getattr(base_cls, "_moss_compiled_ffn", False):
            continue
        compiled_cls = _WHISPER_COMPILED_CLASSES.get(base_cls)
        if compiled_cls is None:
            class _CompiledWhisperEncoderLayer(base_cls):
                _moss_compiled_ffn = True

                def _ffn_block(self, h):
                    return h + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(h))))

                def __call__(self, hidden_states):
                    h = hidden_states + self.self_attn(self.self_attn_layer_norm(hidden_states))
                    fn = getattr(self, "_moss_ffn_fn", None)
                    if fn is None:
                        fn = mx.compile(self._ffn_block)
                        object.__setattr__(self, "_moss_ffn_fn", fn)
                    return fn(h)

            compiled_cls = _CompiledWhisperEncoderLayer
            _WHISPER_COMPILED_CLASSES[base_cls] = compiled_cls
        layer.__class__ = compiled_cls


class MossModel(Model):
    def __init__(self, config, dtype):
        if config.get("quantization") or config.get("quantization_config"):
            raise ValueError("MOSS Metal adapter requires unquantized weights")
        if config.get("audio_merge_size", 4) != 4:
            raise ValueError("mlx-audio MOSS currently requires audio_merge_size=4")
        super().__init__(ModelConfig.from_dict(config))
        self.serving_dtype = dtype

    def load_weights(self, weights, strict=True):
        # The shared STT loader requests strict=False; never accept missing MOSS weights.
        cast = [(name, value.astype(self.serving_dtype)) for name, value in weights]
        result = super().load_weights(cast, strict=True)
        from vllm_metal import envs as metal_envs

        if metal_envs.VLLM_METAL_COMPILED_MLP:
            from vllm_metal.compiled_mlp import CompiledMLPBlocks

            CompiledMLPBlocks.install(self)
            _install_compiled_whisper_ffn(self)
        return result

    def create_runtime_adapter(self, model_path):
        return MossAdapter(self, model_path)


class MossAdapter(STTRuntimeAdapter):
    def __init__(self, model, model_path):
        super().__init__(model, model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        self._eot = tokenizer.eos_token_id
        if not isinstance(self._eot, int):
            raise ValueError("MOSS tokenizer must have an EOS token")

    @property
    def transcriber(self):
        return self

    @property
    def eot_token(self):
        return self._eot

    def extract_audio_features(self, input_features):
        mel = to_numpy(input_features["input_features"])
        lengths = to_numpy(input_features["audio_feature_lengths"]).reshape(-1)
        counts = to_numpy(input_features["audio_chunk_counts"]).reshape(-1)
        if (mel.ndim != 3 or mel.shape[1] != self.model.config.audio_config.num_mel_bins
                or not 0 < mel.shape[2] <= 2 * self.model.config.audio_config.max_source_positions):
            raise ValueError("MOSS expects (chunks, mel_bins, frames) within Whisper's context")
        if (len(counts) != 1 or counts[0] != mel.shape[0] or mel.shape[0] == 0
                or len(lengths) != mel.shape[0]):
            raise ValueError("MOSS requires one audio and one length per chunk")
        max_tokens = min((mel.shape[2] + 1) // 2,
                         self.model.config.audio_config.max_source_positions) // 4
        if (not np.isfinite(mel).all() or not np.isfinite(lengths).all()
                or np.any(lengths != np.floor(lengths))
                or np.any(lengths <= 0) or np.any(lengths > max_tokens)):
            raise ValueError("Invalid MOSS mel values or chunk lengths")
        features = []
        # Batch up to 4 equal-shape Whisper chunks per encode to amortize launch overhead without spiking RAM.
        batch_size = 4
        for start in range(0, len(mel), batch_size):
            end = min(start + batch_size, len(mel))
            chunk_batch = np.transpose(mel[start:end], (0, 2, 1))
            len_batch = lengths[start:end].astype(np.int32)
            map_batch = np.arange(end - start, dtype=np.int32)
            encoded_list = self.model.model.get_audio_features(
                mx.array(chunk_batch, dtype=self.model.serving_dtype),
                mx.array(len_batch, dtype=mx.int32),
                mx.array(map_batch, dtype=mx.int32),
            )
            mx.eval(*encoded_list)
            features.extend(encoded_list)
        if len(features) == 1:
            result = features[0]
            features.clear()
        else:
            result = mx.concatenate(features, axis=1)
            features.clear()
            mx.eval(result)
        if not bool(mx.all(mx.isfinite(result)).item()):
            raise ValueError("MOSS encoder emitted non-finite features")
        return result

    def warm_up(self):
        self.extract_audio_features({
            "input_features": np.zeros((1, self.model.config.audio_config.num_mel_bins, 16)),
            "audio_feature_lengths": np.array([2]),
            "audio_chunk_counts": np.array([1]),
        })

    def _forward_logits(self, tokens, *, input_embeddings=None, cache=None, last_only=False):
        hidden = self.model.model(
            input_ids=tokens,
            inputs_embeds=input_embeddings,
            cache=cache,
        )
        if last_only:
            hidden = hidden[:, -1:, :]
        if self.model.lm_head is None:
            return self.model.model.language_model.embed_tokens.as_linear(hidden)
        return self.model.lm_head(hidden)

    @staticmethod
    def _propose_ngram(history, max_k):
        if max_k <= 0 or len(history) < 3:
            return []
        end = len(history)
        for n in (5, 4, 3, 2):
            if end <= n:
                continue
            pattern = history[end - n : end]
            first = pattern[0]
            limit = end - n - 1
            for i in range(limit, -1, -1):
                if history[i] == first and history[i : i + n] == pattern:
                    return history[i + n : min(i + n + max_k, end)]
        return []

    def decode_tokens(self, audio_features, prompt_token_ids, sampling):
        if not prompt_token_ids:
            raise ValueError("MOSS requires prompt_token_ids")
        mask = np.asarray(prompt_token_ids) == self.model.config.audio_token_id
        if int(mask.sum()) != audio_features.shape[1]:
            raise ValueError("MOSS audio placeholder count does not match encoded features")
        context_limit = self.model.config.text_config.max_position_embeddings
        budget = sampling.decode_budget(context_limit - len(prompt_token_ids))
        if budget <= 0:
            raise ValueError("MOSS request has no remaining decode budget")
        tokens = embeds = cache = logits = finite_ok = None
        try:
            tokens = mx.array([prompt_token_ids], dtype=mx.int32)
            embeds = self.model.model.language_model.embed_tokens(tokens)
            embeds[:, mx.array(np.flatnonzero(mask), dtype=mx.int32), :] = audio_features.astype(embeds.dtype)
            cache = self.model.make_cache()
            sp = sampling.sampling_params
            stop_ids = set(sp.stop_token_ids or ())
            can_ngram = (
                sp.temperature == 0.0
                and not getattr(sp, "logit_bias", None)
                and not getattr(sp, "bad_words_token_ids", None)
                and not getattr(sp, "allowed_token_ids", None)
                and getattr(sp, "repetition_penalty", 1.0) in (None, 1.0)
                and getattr(sp, "presence_penalty", 0.0) in (None, 0.0)
                and getattr(sp, "frequency_penalty", 0.0) in (None, 0.0)
                and getattr(sp, "min_tokens", 0) <= 0
                and not getattr(sp, "stop", None)
                and getattr(sp, "logprobs", None) is None
                and all(type(entry).__name__ == "KVCache" and hasattr(entry, "offset") for entry in cache)
            )
            generated = []
            # Prefill projects only the final position through lm_head.
            logits = self._forward_logits(tokens, input_embeddings=embeds, cache=cache, last_only=True)
            step_logits = logits[:, -1, :]
            finite_ok = mx.all(mx.isfinite(step_logits))
            if can_ngram:
                token = int(mx.argmax(step_logits, axis=-1).item())
            else:
                mx.eval(step_logits)
                token = sampling.next_token(prompt_token_ids, generated, step_logits)
            generated.append(token)
            if token in stop_ids or (token == self.eot_token and not sp.ignore_eos):
                if not bool(finite_ok.item()):
                    raise ValueError("MOSS decoder emitted non-finite logits")
                return generated
            history = list(prompt_token_ids) + generated if can_ngram else None
            while len(generated) < budget:
                remaining = budget - len(generated)
                draft = self._propose_ngram(history, min(12, remaining - 1)) if (can_ngram and remaining > 1) else []
                if draft:
                    k = len(draft)
                    feed = [generated[-1], *draft]
                    logits = self._forward_logits(mx.array([feed], dtype=mx.int32), cache=cache, last_only=False)
                    finite_ok = finite_ok & mx.all(mx.isfinite(logits))
                    pred_list = mx.argmax(logits[0], axis=-1).tolist()
                    accepted = 0
                    stopped = False
                    for j in range(k + 1):
                        tok = int(pred_list[j])
                        generated.append(tok)
                        history.append(tok)
                        accepted += 1
                        if len(generated) >= budget or tok in stop_ids or (tok == self.eot_token and not sp.ignore_eos):
                            stopped = True
                            break
                        if j < k and tok != draft[j]:
                            break
                    rollback = (1 + k) - accepted
                    if rollback > 0 and not stopped:
                        for entry in cache:
                            entry.offset -= rollback
                    if stopped:
                        break
                    continue
                logits = self._forward_logits(mx.array([[generated[-1]]], dtype=mx.int32), cache=cache, last_only=True)
                step_logits = logits[:, -1, :]
                finite_ok = finite_ok & mx.all(mx.isfinite(step_logits))
                if can_ngram:
                    token = int(mx.argmax(step_logits, axis=-1).item())
                    generated.append(token)
                    history.append(token)
                else:
                    mx.eval(step_logits)
                    token = sampling.next_token(prompt_token_ids, generated, step_logits)
                    generated.append(token)
                if token in stop_ids or (token == self.eot_token and not sp.ignore_eos):
                    break
            if not bool(finite_ok.item()):
                raise ValueError("MOSS decoder emitted non-finite logits")
            # Do not fabricate EOS on budget exhaustion: vLLM must report length truncation.
            return generated
        finally:
            audio_features = tokens = embeds = cache = logits = finite_ok = None


def register():
    """Process-local extension; never mutate shared Homebrew package files."""
    global _registered
    if _registered:
        return
    from vllm_metal.stt import detection, registry

    detection._STT_MODEL_TYPES = detection._STT_MODEL_TYPES | {MODEL_TYPE}
    registry._STT_MODEL_CONSTRUCTORS[MODEL_TYPE] = MossModel
    original = VLLMSTTRequestAdapter.from_vllm_request

    def from_request(cls, request):
        features = request.mm_features
        payload = features[0].data if features else None
        if payload is None or "audio_feature_lengths" not in payload:
            return original(request)
        if len(features) != 1 or features[0].modality != "audio":
            raise ValueError("MOSS STT accepts exactly one audio per request")
        values = {}
        for key in ("input_features", "audio_feature_lengths", "audio_chunk_counts"):
            field = payload.get(key)
            if field is None or field.data is None:
                raise ValueError(f"MOSS STT request is missing {key}")
            values[key] = field.data
        return STTRequestInput(
            request.req_id, tuple(request.prompt_token_ids or ()), values,
            request.sampling_params,
        )

    VLLMSTTRequestAdapter.from_vllm_request = classmethod(from_request)
    _registered = True
