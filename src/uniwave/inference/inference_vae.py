"""Opt-in complete native VAE decode compilation for serial shared inference.

The original outer decode retains CPU staging, its sample loop and stack. The
original single_decode retains transfer and clamp; only the bound complete
VideoVAE38_.decode body is compiled, including its scale and causal chunks.
"""

from contextlib import contextmanager
import threading

import torch
from fastwam.models.wan22.wan_video_vae import VideoVAE38_, WanVideoVAE38, WanVideoVAE


_INSTALL_LOCK = threading.Lock()


def _tensor_identity(value):
    if torch.is_inference(value):
        raise ValueError("VAE weights/scale must have version counters")
    return (id(value), value.data_ptr(), value._version, tuple(value.shape),
            tuple(value.stride()), value.dtype, value.device)


def _settings():
    return (torch.is_inference_mode_enabled(),
            torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"),
            torch.is_autocast_cache_enabled(), torch.backends.cudnn.enabled,
            torch.backends.cudnn.benchmark, torch.backends.cudnn.benchmark_limit,
            torch.backends.cudnn.deterministic, torch.backends.cudnn.allow_tf32,
            torch.backends.cuda.matmul.allow_tf32,
            torch.get_float32_matmul_precision(),
            torch.are_deterministic_algorithms_enabled())


def _clean(model):
    return (all(value is None for value in model._feat_map)
            and all(value is None for value in model._enc_feat_map)
            and model._conv_idx == [0] and model._enc_conv_idx == [0])


class CompiledVAEDecode:
    """One persistent compiler for the verified BF16 B1/T3 latent layout.

    Weights, CPU scale tensors, settings and staged input layout are bound at
    first use. Changes fail explicitly. Encode/decode share one serial lock and
    one caller CUDA stream for supported compiled inputs. Other shapes/dtypes or
    tiled calls select the original decoder before execution. Errors never retry.
    """

    def __init__(self, vae):
        if (type(vae) is not WanVideoVAE38
                or getattr(vae.model.decode, "__func__", None) is not VideoVAE38_.decode
                or getattr(vae.decode, "__func__", None) is not WanVideoVAE.decode
                or getattr(vae.single_decode, "__func__", None) is not WanVideoVAE.single_decode
                or getattr(vae.encode, "__func__", None) is not WanVideoVAE.encode):
            raise ValueError("VAE compile requires original complete WanVideoVAE38 methods")
        if torch._dynamo.config.suppress_errors:
            raise ValueError("VAE compile requires suppress_errors=False")
        self.vae = vae
        self.model = vae.model
        self.original_decode = vae.decode
        self.original_encode = vae.encode
        self.original_single = vae.single_decode
        self.original_model_decode = vae.model.decode
        # Native encode/decode normally initialize these at their first call.
        # A fresh loaded VAE must have the same clean boundary before our guard.
        cache_fields = ("_feat_map", "_enc_feat_map", "_conv_idx", "_enc_conv_idx")
        if not any(hasattr(self.model, name) for name in cache_fields):
            self.model.clear_cache()
        self.expected_shape = (1, 48, 3, 24, 20)
        self.compiled = torch.compile(self.original_model_decode, mode="default",
                                      fullgraph=True, dynamic=False)
        self.lock = threading.Lock()
        self.binding = self.input_layout = self.target = self.stream = None
        self.decode_thread = self.decode_route = None
        self.compiled_decode_calls = self.native_decode_calls = 0
        self.last_decode = None
        self.decode_calls = self.encode_calls = 0

    def _identity(self):
        tensors = tuple((prefix + name, _tensor_identity(value))
                        for prefix, values in (("parameter:", self.model.named_parameters()),
                                               ("buffer:", self.model.named_buffers()))
                        for name, value in values)
        scale = self.vae.scale
        if (not isinstance(scale, list) or len(scale) != 2
                or any(not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                       or tuple(value.shape) != (self.expected_shape[1],) for value in scale)):
            raise ValueError("VAE compile requires the original two CPU scale tensors")
        return (tensors, id(scale),
                tuple((_tensor_identity(value), tuple(value.tolist())) for value in scale),
                _settings())

    def _guard(self):
        if (torch.is_grad_enabled() or self.vae.training or self.model.training
                or self.vae.model is not self.model):
            raise ValueError("VAE compile requires the same eval/no-grad model")
        if torch._dynamo.config.suppress_errors:
            raise ValueError("VAE compile requires suppress_errors=False")
        value = self._identity()
        if self.binding is None:
            self.binding = value
            self.target = next(self.model.parameters()).device
            if self.target.type == "cuda":
                self.stream = torch.cuda.current_stream(self.target).cuda_stream
        elif value != self.binding:
            raise ValueError("VAE weights/buffers/scale/settings changed; rebuild the executor")
        self._stream_guard()
        if not _clean(self.model):
            raise ValueError("VAE causal caches must be clear at call boundaries")

    def _stream_guard(self):
        if self.target.type != "cuda":
            raise ValueError("Compiled VAE inference requires CUDA")
        if torch.cuda.current_stream(self.target).cuda_stream != self.stream:
            raise ValueError("Compiled VAE inference requires the same caller CUDA stream")

    def _model_decode(self, value, scale):
        # Called by the untouched original single_decode after its device move.
        if self.decode_thread != threading.get_ident() or scale is not self.vae.scale:
            raise RuntimeError("Use the scoped public VAE decode entry point")
        if self.decode_route == "native":
            return self.original_model_decode(value, scale)
        layout = (tuple(value.shape), tuple(value.stride()), value.dtype, value.device,
                  torch.is_inference(value), value.requires_grad)
        if value.device != self.target:
            raise ValueError("Staged VAE input device differs from its bound weights")
        if self.input_layout is None:
            self.input_layout = layout
        elif layout != self.input_layout:
            raise ValueError("Staged VAE input layout changed; rebuild the executor")
        result = self.compiled(value, scale)
        if not _clean(self.model):
            raise ValueError("Complete compiled VAE decode left causal cache state")
        return result

    def _decode_selection(self, hidden_states, tiled):
        tensor = isinstance(hidden_states, torch.Tensor)
        shape = tuple(hidden_states.shape) if tensor else None
        dtype = hidden_states.dtype if tensor else None
        supported = (tensor and shape == self.expected_shape
                     and dtype == torch.bfloat16 and not tiled)
        return dict(component="compiled" if supported else "native",
                    reason="verified BF16 B1/48/T3/24x20 untiled layout" if supported
                           else "input outside compiled shape/dtype/tiled contract",
                    shape=shape, dtype=str(dtype), tiled=bool(tiled), completed=False)

    def decode(self, hidden_states, device, tiled=False,
               tile_size=(34, 34), tile_stride=(18, 16)):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Concurrent same-VAE encode/decode is unsupported")
        try:
            # Select before execution; a supported input's guard/compile error
            # propagates, without a second execution on the original decoder.
            self.last_decode = self._decode_selection(hidden_states, tiled)
            self.decode_route = self.last_decode["component"]
            if self.decode_route == "compiled":
                self._guard()
            self.decode_thread = threading.get_ident()
            result = self.original_decode(hidden_states, device, tiled=tiled,
                                          tile_size=tile_size, tile_stride=tile_stride)
            self.decode_calls += 1
            if self.decode_route == "compiled":
                self.compiled_decode_calls += 1
            else:
                self.native_decode_calls += 1
            self.last_decode["completed"] = True
            return result
        finally:
            self.decode_thread = self.decode_route = None
            self.model.clear_cache()
            self.lock.release()

    def encode(self, *args, **kwargs):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Concurrent same-VAE encode/decode is unsupported")
        try:
            self._guard()
            result = self.original_encode(*args, **kwargs)
            if not _clean(self.model):
                raise ValueError("Original VAE encode left causal cache state")
            self.encode_calls += 1
            return result
        finally:
            self.model.clear_cache()
            self.lock.release()

    @contextmanager
    def installed(self):
        vae = self.vae
        marked = False
        saved = []
        try:
            with _INSTALL_LOCK:
                if getattr(vae, "_inference_vae_optimizer", None) is not None:
                    raise RuntimeError("A VAE compiler scope is already installed")
                if (vae.model is not self.model or vae.decode != self.original_decode
                        or vae.encode != self.original_encode
                        or vae.single_decode != self.original_single
                        or self.model.decode != self.original_model_decode):
                    raise ValueError("VAE model/methods changed; rebuild the executor")
                vae._inference_vae_optimizer = self
                marked = True
                for owner, name, method in ((vae, "decode", self.decode),
                                            (vae, "encode", self.encode),
                                            (self.model, "decode", self._model_decode)):
                    saved.append((owner, name, name in owner.__dict__, owner.__dict__.get(name)))
                    setattr(owner, name, method)
            yield self
        finally:
            if marked:
                for owner, name, existed, original in reversed(saved):
                    if existed:
                        setattr(owner, name, original)
                    else:
                        delattr(owner, name)
                self.model.clear_cache()
                with _INSTALL_LOCK:
                    if getattr(vae, "_inference_vae_optimizer", None) is self:
                        del vae._inference_vae_optimizer

    def metadata(self):
        return dict(compile_kwargs=dict(mode="default", fullgraph=True, dynamic=False),
                    decode_calls=self.decode_calls, encode_calls=self.encode_calls,
                    compiled_decode_calls=self.compiled_decode_calls,
                    native_decode_calls=self.native_decode_calls,
                    last_decode=dict(self.last_decode) if self.last_decode is not None else None,
                    staged_input_layout=self.input_layout,
                    original_outer_staging_sample_loop_clamp_stack=True,
                    causal_cache_clean=_clean(self.model))
