"""Explicit native-shape inference compilation, shared by all callers."""

from contextlib import contextmanager
from functools import partial
import threading
import torch
from uniwave.models.framewise_adaln import framewise_block


class NativeCompiledBlocks:
    """Compile the original framewise block, preserving token order and masks.

    Default Inductor fusion can change floating-point rounding. This execution
    option changes neither the model contract nor the requested solver steps.
    """

    def __init__(self, model):
        if not model.framewise_adaln or not hasattr(model, "_run_blocks"):
            raise ValueError(
                "Native block compilation requires the shared framewise block entry"
            )
        if torch._dynamo.config.suppress_errors:
            raise ValueError(
                "Disable compiler suppress_errors; compile failures must be explicit"
            )
        self.model = model
        self.blocks = tuple(model.dit.blocks)
        self.functions = [
            torch.compile(
                partial(framewise_block, block),
                fullgraph=True,
                dynamic=False,
                mode="default",
            )
            for block in self.blocks
        ]
        self.lock = threading.Lock()
        self.last_query = dict(observed_gelu_cache_bytes=0)
        self.executed_steps = 0

    def run(self, tokens, context, modulation, freqs, context_mask, attention):
        if (
            torch.is_grad_enabled()
            or self.model.training
            or self.model.dit.training
            or not self.model.framewise_adaln
        ):
            raise ValueError(
                "Native block compilation is restricted to eval/no-grad inference"
            )
        if tuple(self.model.dit.blocks) != self.blocks:
            raise ValueError("DiT blocks changed; rebuild the executor")
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Concurrent native compiled block call")
        try:
            for call in self.functions:
                tokens = call(
                    tokens,
                    context,
                    modulation,
                    freqs,
                    context_mask=context_mask,
                    self_attn_mask=attention,
                )
            self.executed_steps += 1
            return tokens
        finally:
            self.lock.release()

    @contextmanager
    def installed(self):
        model = self.model
        if (
            getattr(model, "_native_compile_optimizer", None) is not None
            or getattr(model, "_observed_kv_optimizer", None) is not None
        ):
            raise ValueError(
                "Native compilation and observed-prefix KV execution must be selected separately"
            )
        if getattr(model, "_inference_block_executor", None) is not None:
            raise ValueError("An inference block executor is already installed")
        model._native_compile_optimizer = self
        model._inference_block_executor = self
        try:
            yield self
        finally:
            del model._inference_block_executor
            del model._native_compile_optimizer
