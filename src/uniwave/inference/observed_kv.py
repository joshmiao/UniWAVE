"""Query-local observed-prefix Transformer K/V reuse for shared inference.

The first denoising step evaluates every original token. Later steps reuse O's
post-RoPE K/V, GELU activations and final hidden. G is recomputed; the second
FFN projection keeps its native full matrix shape unless the explicit
G-only option is selected. No cache crosses queries.
"""

from contextlib import contextmanager
import threading

import torch
from fastwam.models.wan22.wan_video_dit import flash_attention, rope_apply
from uniwave.models.sequence import SequenceLayout, OBSERVED_PREFIX_ATTENTION
from uniwave.models.pointmap_sequence import PointMapSequenceLayout
from uniwave.models.memory_sequence import MemorySequenceLayout


def execution_options(value=None):
    """Compatibility validator; explicit mappings retain their old meaning."""
    from uniwave.inference.inference_execution import execution_options as validate
    return validate(value)


def inference_execution(model, options=None):
    """Compatibility scope: None selects automatic KV, {} explicitly selects native."""
    from uniwave.inference.inference_execution import inference_execution as execution
    return execution(model, options)


def __getattr__(name):
    if name == "InferenceExecution":
        from uniwave.inference.inference_execution import InferenceExecution
        return InferenceExecution
    raise AttributeError(name)


def observed_kv_support(model):
    """Positive structural capability check; never catches execution failures."""
    dit = getattr(model, "dit", None)
    checks = (
        (getattr(model, "memory_frames", 0) in (0, 1, 2), "memory_frames"),
        (getattr(model, "attention_contract", None) == OBSERVED_PREFIX_ATTENTION, "attention_contract"),
        (getattr(model, 'conditional_attention_contract', None) is None, 'conditional_attention_contract'),
        (getattr(model, "framewise_adaln", False) is True, "framewise_adaln"),
        (getattr(dit, "patch_size", None) in ((1, 2, 2), [1, 2, 2]), "patch_size"),
        (getattr(dit, "seperated_timestep", False) is True, "seperated_timestep"),
        (getattr(dit, "action_conditioned", True) is False, "action_conditioned"),
    )
    failed = [name for passed, name in checks if not passed]
    return not failed, ", ".join(failed) if failed else "compatible observed prefix"


def _block(block, x, context, frame_mod, freqs, context_mask, attention, prefix=None):
    """Native AdaLN operations with optional O K/V and observed GELU rows."""
    b, n, c = x.shape
    frames = frame_mod.shape[1]
    spatial = n // frames
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
        block.modulation.to(frame_mod) + frame_mod
    ).chunk(6, dim=2)

    def modulate(value, shift, scale):
        return (value.reshape(b, frames, spatial, c) * (1 + scale) + shift).reshape(
            b, n, c
        )

    def gate(value, gain, residual):
        return (
            value.reshape(b, frames, spatial, c)
            + gain * residual.reshape(b, frames, spatial, c)
        ).reshape(b, n, c)

    z = modulate(block.norm1(x), shift_msa, scale_msa)
    attn = block.self_attn
    q = rope_apply(attn.norm_q(attn.q(z)), freqs, attn.num_heads)
    k = rope_apply(attn.norm_k(attn.k(z)), freqs, attn.num_heads)
    v = attn.v(z)
    if prefix is not None:
        k, v = torch.cat((prefix[0], k), dim=1), torch.cat((prefix[1], v), dim=1)
    residual = attn.o(flash_attention(q, k, v, attn.num_heads, ctx_mask=attention))
    x = gate(x, gate_msa, residual)
    if context_mask is not None and context_mask.ndim == 3:
        context_mask = context_mask.unsqueeze(1)
    x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)
    mlp_input = modulate(block.norm2(x), shift_mlp, scale_mlp)
    if prefix is not None and len(prefix) == 3:
        # Preserve the native second projection's matrix shape: BF16 kernels
        # can round differently when only G rows are passed to this Linear.
        gelu = block.ffn[1](block.ffn[0](mlp_input))
        observed_gelu = prefix[2]
        residual = block.ffn[2](torch.cat((observed_gelu, gelu), dim=1))[
            :, observed_gelu.shape[1] :
        ]
    else:
        residual = block.ffn(mlp_input)
    x = gate(x, gate_mlp, residual)
    return x, k, v


def _context_rows(mask, start):
    if mask is None:
        return None
    if mask.ndim == 3:
        return mask[:, start:]
    if mask.ndim == 4:
        return mask[:, :, start:]
    raise ValueError("Expected native query-expanded cross-attention mask")


class ObservedKV:
    """One serial scoped optimizer; each infer_latents call owns a fresh cache."""

    def __init__(self, model, *, compile_generated=False, generated_ffn2_only=False):
        if type(compile_generated) is not bool or type(generated_ffn2_only) is not bool:
            raise ValueError("ObservedKV execution switches must be boolean")
        if generated_ffn2_only and not compile_generated:
            raise ValueError("G-only FFN2 requires compiled KV")
        supported, reason = observed_kv_support(model)
        if not supported:
            raise ValueError("KV requires framewise observed-prefix DiT Memory0/1/2: " + reason)
        self.model = model
        self.lock = threading.Lock()
        self.state = None
        self.last_query = None
        # No precision/backend option is changed by compilation. One callable per
        # block is retained across queries; tensor contents remain normal inputs.
        self.generated = [self._generated(block, generated_ffn2_only)
                          for block in model.dit.blocks]
        if compile_generated:
            self.generated = [
                torch.compile(fn, fullgraph=True, dynamic=False)
                for fn in self.generated
            ]

    @staticmethod
    def _generated(block, generated_ffn2_only=False):
        def run(x, context, modulation, freqs, mask, attention, k, v, observed_gelu):
            return _block(
                block,
                x,
                context,
                modulation,
                freqs,
                mask,
                attention,
                (k, v) if generated_ffn2_only else (k, v, observed_gelu),
            )[0]

        return run

    def predict(self, latents, timestep, context, context_mask, layout):
        model, state = self.model, self.state
        if (
            state is None
            or model.training
            or model.dit.training
            or torch.is_grad_enabled()
        ):
            raise ValueError("KV requires a scoped eval/no-grad infer_latents query")
        main = layout.main if type(layout) is MemorySequenceLayout else layout
        memory_frames = (
            layout.memory_frames if type(layout) is MemorySequenceLayout else 0
        )
        if (
            type(main) not in (SequenceLayout, PointMapSequenceLayout)
            or main.attention_contract != OBSERVED_PREFIX_ATTENTION
            or main.conditional_attention_contract is not None
        ):
            raise ValueError(
                "Only the explicit observed-prefix RGB/Action/(PM) layout is supported"
            )
        pre = model.dit.pre_dit(
            latents,
            timestep,
            context,
            context_mask=context_mask,
            fuse_vae_embedding_in_latents=True,
            frame_timesteps=layout.frame_timesteps(timestep),
            temporal_positions=layout.time_indices(),
            compact_frame_modulation=True,
        )
        spatial = pre["meta"]["tokens_per_frame"]
        observed_frames = memory_frames + 2  # Memory roles then R0/A0; P0 stays in G.
        observed = observed_frames * spatial
        modalities = layout.modality_indices(latents.device).repeat_interleave(spatial)
        tokens = pre["tokens"] + model.dit.modality_embedding(modalities)[None]
        if not state["layers"]:
            attention = layout.attention_mask(spatial, latents.device)
            for block in model.dit.blocks:
                captured = []

                def capture_gelu(module, args, value):
                    captured.append(value[:, :observed].clone())

                handle = block.ffn[1].register_forward_hook(capture_gelu)
                try:
                    tokens, k, v = _block(
                        block,
                        tokens,
                        pre["context"],
                        pre["t_mod"],
                        pre["freqs"],
                        pre["context_mask"],
                        attention,
                    )
                finally:
                    handle.remove()
                if len(captured) != 1:
                    raise ValueError(
                        "Expected exactly one native first-step GELU per block"
                    )
                state["layers"].append(
                    (k[:, :observed].clone(), v[:, :observed].clone(), captured[0])
                )
            state["hidden"] = tokens[:, :observed].clone()
            state["g_attention"] = attention[..., observed:, :]
            state["signature"] = (
                id(layout),
                tuple(latents.shape),
                latents.dtype,
                latents.device,
                context.data_ptr(),
                context_mask.data_ptr() if context_mask is not None else None,
            )
        else:
            signature = (
                id(layout),
                tuple(latents.shape),
                latents.dtype,
                latents.device,
                context.data_ptr(),
                context_mask.data_ptr() if context_mask is not None else None,
            )
            if signature != state["signature"]:
                raise ValueError(
                    "Query layout/context/batch/device/dtype changed during denoising"
                )
            tokens = tokens[:, observed:]
            for run, (k, v, observed_gelu) in zip(self.generated, state["layers"]):
                tokens = run(
                    tokens,
                    pre["context"],
                    pre["t_mod"][:, observed_frames:],
                    pre["freqs"][observed:],
                    _context_rows(pre["context_mask"], observed),
                    state["g_attention"],
                    k,
                    v,
                    observed_gelu,
                )
            tokens = torch.cat((state["hidden"], tokens), dim=1)
        state["steps"] += 1
        return model.dit.post_dit(tokens, pre)

    @contextmanager
    def installed(self):
        """Restore both methods on every exit; no persistent per-query cache."""
        model = self.model
        if (
            getattr(model, "_observed_kv_optimizer", None) is not None
            or getattr(model, "_native_compile_optimizer", None) is not None
        ):
            raise RuntimeError(
                "An observed-prefix optimizer is already installed on this model"
            )
        original_predict, original_infer = model._predict, model.infer_latents

        def infer(*args, **kwargs):
            if not self.lock.acquire(blocking=False):
                raise RuntimeError(
                    "Concurrent inference on one KV optimizer is unsupported"
                )
            self.state = dict(layers=[], steps=0)
            try:
                return original_infer(*args, **kwargs)
            finally:
                self.last_query = dict(
                    steps=self.state["steps"],
                    cached_layers=len(self.state["layers"]),
                    observed_gelu_cache_bytes=sum(
                        layer[2].numel() * layer[2].element_size()
                        for layer in self.state["layers"]
                    ),
                    cache_rebuilt=True,
                    cross_query_self_kv_reused=False,
                )
                self.state = None
                self.lock.release()

        model._observed_kv_optimizer = self
        model._predict, model.infer_latents = self.predict, infer
        try:
            yield self
        finally:
            model._predict, model.infer_latents = original_predict, original_infer
            del model._observed_kv_optimizer
