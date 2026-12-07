"""Explicit, optional FFN FP8 weights for shared inference callers.

BF16 remains the default. Install precision before constructing a KV/compiler
executor and close that executor before leaving the precision scope. Keep one
FP8FFNWeights instance to reuse its prepared weights across serial scopes.
"""

import copy
from contextlib import contextmanager, nullcontext
import importlib.metadata
import threading

import torch


_INSTALL_LOCK = threading.Lock()


def _configuration():
    import torch._inductor.config as config

    matmul = torch.backends.cuda.matmul
    return dict(
        float32_precision=torch.get_float32_matmul_precision(),
        matmul={name: getattr(matmul, name, None) for name in (
            "allow_tf32", "allow_bf16_reduced_precision_reduction",
            "allow_fp16_reduced_precision_reduction", "allow_fp16_accumulation",
        )},
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        max_autotune=config.max_autotune,
        cudagraphs=config.triton.cudagraphs,
        compile_threads=config.compile_threads,
        gemm_backends=config.max_autotune_gemm_backends,
    )


def _torchao_quantizer():
    """Optional imports occur only when this precision is explicitly installed."""
    try:
        version = importlib.metadata.version("torchao")
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError("FFN FP8 requires optional torchao 0.17.0+cu128") from error
    if torch.__version__ != "2.11.0+cu128" or version != "0.17.0+cu128":
        raise RuntimeError("FFN FP8 requires torch 2.11.0+cu128 and torchao 0.17.0+cu128")
    from torchao.quantization import (
        quantize_, PerRow, Float8MMConfig, Float8DynamicActivationFloat8WeightConfig,
    )
    from torchao.quantization.quantize_.common import KernelPreference

    config = Float8DynamicActivationFloat8WeightConfig(
        version=2,
        activation_dtype=torch.float8_e4m3fn,
        weight_dtype=torch.float8_e4m3fn,
        granularity=PerRow(),
        mm_config=Float8MMConfig(
            emulate=False, use_fast_accum=False, pad_inner_dim=False,
        ),
        kernel_preference=KernelPreference.TORCH,
        set_inductor_config=False,
    )
    return quantize_, config


def _linears(model):
    blocks = tuple(model.dit.blocks)
    if len(blocks) != 30:
        raise ValueError("FFN FP8 currently supports the 30-block Wan 5B DiT")
    selected = []
    for index, block in enumerate(blocks):
        for layer, shape in ((0, (14336, 3072)), (2, (3072, 14336))):
            module = block.ffn[layer]
            if not isinstance(module, torch.nn.Linear) or tuple(module.weight.shape) != shape:
                raise ValueError("FFN FP8 requires the original two Wan FFN Linear layers")
            if module.weight.dtype != torch.bfloat16:
                raise ValueError("Prepare FFN FP8 from the original BF16 weights")
            selected.append((f"dit.blocks.{index}.ffn.{layer}", module))
    return blocks, selected


def _original_state(weight):
    # Quantized tensors may be created under inference_mode. Their versions are
    # never read. The original model parameters need counters for stale detection.
    if torch.is_inference(weight):
        raise ValueError("Load original model parameters outside inference_mode before preparing FP8")
    return (tuple(weight.shape), weight.dtype, weight.device, weight.data_ptr(), weight._version)


def _executor_active(model):
    return any(getattr(model, name, None) is not None for name in (
        "_observed_kv_optimizer", "_native_compile_optimizer", "_inference_block_executor",
    ))


class FP8FFNWeights:
    """Prepare only 60 Linear weights, retaining all original Parameter objects.

    This lossy option permits native FP8/FP32 accumulation on the SM89/SM120
    backend paths. This campaign has measured only SM120; SM89 support does not
    establish RTX4090 latency or quality. It changes no masks, solver, token
    layout or non-FFN parameters. Original and FP8 FFN weights coexist in memory.

    Do not train, reload, move or modify model/quantized weights while installed.
    Rebuild this object after changing model weights. No global execution flag is
    changed, no dependency is installed, and no float/emulation fallback is used.
    """

    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()
        self.blocks = None
        self.entries = None
        self.details = None

    @torch.no_grad()
    def _prepare(self):
        blocks, selected = _linears(self.model)
        devices = {module.weight.device for _, module in selected}
        if len(devices) != 1 or next(iter(devices)).type != "cuda":
            raise ValueError("FFN FP8 requires all selected weights on one supported CUDA device")
        device = next(iter(devices))
        capability = torch.cuda.get_device_capability(device)
        if tuple(capability) not in ((8, 9), (12, 0)):
            raise ValueError("FFN FP8 currently supports CUDA SM89/SM120; Ampere is unsupported")
        quantize, config = _torchao_quantizer()
        entries = []
        for name, module in selected:
            original = module.weight
            state = _original_state(original)
            # Clone one Linear at a time, not the full model or DiT block.
            temporary = copy.deepcopy(module).eval()
            quantize(temporary, config, filter_fn=lambda mod, name: isinstance(mod, torch.nn.Linear))
            quantized = temporary.weight
            if (quantized.qdata.dtype != torch.float8_e4m3fn
                    or quantized.qdata.device != original.device
                    or quantized.act_quant_kwargs is None
                    or str(quantized.act_quant_kwargs.granularity) != "PerRow(dim=-1)"
                    or quantized.mm_config.emulate or quantized.mm_config.use_fast_accum):
                raise RuntimeError("Expected official dynamic PerRow native FP8 weights with fast accumulation disabled")
            entries.append((name, module, original, quantized, state))
            del temporary
        self.blocks, self.entries = blocks, entries
        self.details = dict(
            config=repr(config), linear_count=len(entries), torch=torch.__version__,
            torchao="0.17.0+cu128", capability=list(capability),
            original_weights_retained=True, non_ffn_parameters_and_bias_unchanged=True,
        )

    def _validate(self):
        if tuple(self.model.dit.blocks) != self.blocks:
            raise ValueError("DiT blocks changed; rebuild FP8 weights")
        for name, module, original, _, state in self.entries:
            try:
                current = self.model.get_submodule(name)
            except AttributeError as error:
                raise ValueError("FFN layer changed; rebuild FP8 weights: " + name) from error
            if current is not module:
                raise ValueError("FFN layer changed; rebuild FP8 weights: " + name)
            if module.weight is not original or _original_state(original) != state:
                raise ValueError("Original weight changed; rebuild FP8 weights: " + name)

    @contextmanager
    def installed(self):
        model = self.model
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Concurrent or nested FP8 precision scope")
        owned = []
        marked = False
        flags = None
        try:
            if (model.training or model.dit.training):
                raise ValueError("FFN FP8 is restricted to eval inference")
            # Only the marker claim is global/atomic, not preparation or inference.
            with _INSTALL_LOCK:
                if getattr(model, "_inference_precision_optimizer", None) is not None:
                    raise RuntimeError("A precision scope is already installed on this model")
                if _executor_active(model):
                    raise RuntimeError("Install precision before constructing/installing the inference executor")
                model._inference_precision_optimizer = self
                marked = True
            flags = _configuration()
            if self.entries is None:
                self._prepare()
            self._validate()
            if _configuration() != flags:
                raise RuntimeError("FP8 preparation changed global execution flags")
            for entry in self.entries:
                # Include partially successful assignments in exception cleanup.
                owned.append(entry)
                entry[1].weight = entry[3]
            yield self
        finally:
            replaced = []
            for name, module, original, quantized, _ in reversed(owned):
                if module.weight is quantized:
                    module.weight = original
                elif module.weight is not original:
                    # Never overwrite an external reload with an old Parameter.
                    replaced.append(name)
            with _INSTALL_LOCK:
                if marked and getattr(model, "_inference_precision_optimizer", None) is self:
                    del model._inference_precision_optimizer
            self.lock.release()
            if replaced:
                raise RuntimeError("Weights replaced during FP8 scope; external replacements preserved: " + ", ".join(replaced))
            if flags is not None and _configuration() != flags:
                raise RuntimeError("Global execution flags changed during FP8 scope")

    def metadata(self):
        return dict(prepared=self.entries is not None, precision="fp8_ffn_perrow_e4m3_fast_false", details=self.details)


def inference_precision(model, *, fp8_ffn=False):
    """Default BF16 is a no-op; explicit FP8 returns one scoped weight owner."""
    if type(fp8_ffn) is not bool:
        raise ValueError("fp8_ffn must be boolean")
    return FP8FFNWeights(model).installed() if fp8_ffn else nullcontext()
