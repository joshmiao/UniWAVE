"""Shared execution scope ownership; profiles live in inference_profiles."""
from contextlib import contextmanager, ExitStack
import threading
from uniwave.inference import observed_kv

def execution_options(value=None):
    """Shared simulation/real execution switches, separate from model science."""
    try:
        value = {} if value is None else dict(value)
    except (TypeError, ValueError) as error:
        raise ValueError("execution_options must be a mapping of boolean switches") from error
    defaults = dict(observed_kv=False, compile_generated=False, compile_native=False,
                    fp8_ffn=False, generated_ffn2_only=False, vae_decode_compile=False)
    if set(value) - set(defaults) or any(
        type(v) is not bool for v in value.values()
    ):
        raise ValueError(
            "Only boolean " + ", ".join(defaults) + " execution options are supported"
        )
    result = defaults
    result.update(value)
    if result["compile_native"] and result["observed_kv"]:
        raise ValueError("Select native compilation or observed-prefix KV separately")
    if result["compile_generated"] and not result["observed_kv"]:
        raise ValueError("compile_generated requires observed_kv")
    if result["fp8_ffn"] and not (result["observed_kv"] and result["compile_generated"]):
        raise ValueError("fp8_ffn requires observed_kv and compile_generated")
    if result["generated_ffn2_only"] and not result["compile_generated"]:
        raise ValueError("generated_ffn2_only requires compiled KV")
    return result


def inference_execution(model, options=None):
    """Use around serial calls; retain this context for the service lifetime.

    For repeated scopes, retain one InferenceExecution instead of rebuilding it.
    """
    return InferenceExecution(model, options).installed()


_EXECUTION_INSTALL_LOCK = threading.Lock()


class InferenceExecution:
    """One fixed model/options owner, with persistent serial inference executors.

    FP8 is lossy and explicitly selected. Neither steps nor scheduler settings
    are changed. Rebuild this owner after replacing/moving model weights.
    """

    def __init__(self, model, options=None):
        self.model = model
        self.requested_options = options
        if options is None:
            # Resolve lazily: one default recipe, without module-load cycles.
            from uniwave.inference.profiles.default import resolve
            options = resolve(model)["execution_options"]
        self.options = execution_options(options)
        self.precision = self.executor = self.vae = None
        self.lock = threading.Lock()

    @contextmanager
    def installed(self):
        options, model = self.options, self.model
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Concurrent or nested inference execution scope")
        marked = False
        try:
            with _EXECUTION_INSTALL_LOCK:
                if getattr(model, "_shared_inference_execution", None) is not None:
                    if options["compile_native"] and getattr(model, "_native_compile_optimizer", None) is not None:
                        raise ValueError("A native compilation optimizer is already installed")
                    raise RuntimeError("An inference execution scope is already installed")
                model._shared_inference_execution = self
                marked = True
            with ExitStack() as stack:
                if options["fp8_ffn"]:
                    from uniwave.inference.inference_precision import FP8FFNWeights

                    if self.precision is None:
                        self.precision = FP8FFNWeights(model)
                    stack.enter_context(self.precision.installed())
                # Construct only after precision installation; retain compiled
                # functions across scopes and rebuild query K/V on every call.
                if self.executor is None:
                    if options["compile_native"]:
                        from uniwave.inference.native_compile import NativeCompiledBlocks

                        self.executor = NativeCompiledBlocks(model)
                    elif options["observed_kv"]:
                        self.executor = observed_kv.ObservedKV(
                            model, compile_generated=options["compile_generated"],
                            generated_ffn2_only=options["generated_ffn2_only"])
                if self.executor is not None:
                    stack.enter_context(self.executor.installed())
                if options["vae_decode_compile"]:
                    from uniwave.inference.inference_vae import CompiledVAEDecode

                    if self.vae is None:
                        self.vae = CompiledVAEDecode(model.vae)
                    stack.enter_context(self.vae.installed())
                # Preserve the existing context result for profiling callers.
                yield self.executor
        finally:
            with _EXECUTION_INSTALL_LOCK:
                if marked and getattr(model, "_shared_inference_execution", None) is self:
                    del model._shared_inference_execution
            self.lock.release()
