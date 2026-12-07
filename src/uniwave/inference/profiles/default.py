"""Pure observed-prefix KV by default, with native compatibility selection."""
from functools import wraps
import threading
import torch
from uniwave.inference.observed_kv import observed_kv_support


def resolve(model):
    from uniwave.inference.inference_execution import execution_options
    supported, reason = observed_kv_support(model)
    return dict(profile="default", execution_options=execution_options(dict(observed_kv=supported)),
                selection_reason=reason, steps_changed=False)


def install_inference_dispatch(model, profile_owner=None):
    """Wrap loaded inference instances only; model/loss class source stays intact."""
    original = getattr(model, "infer_latents", None)
    function = getattr(original, "__func__", None)
    known = {("uniwave.models.model", "UniWAVE.infer_latents"),
             ("uniwave.models.pointmap_model", "PointMapUniWAVE.infer_latents"),
             ("uniwave.models.campaign_model", "CampaignMixin.infer_latents")}
    if (getattr(function, "__module__", None), getattr(function, "__qualname__", None)) not in known:
        return
    if getattr(model, "_inference_dispatch_installed", False):
        raise RuntimeError("Inference dispatch is already installed")
    lock = threading.RLock()
    automatic_owner = None
    automatic_blocks = None
    markers = ("_shared_inference_execution", "_observed_kv_optimizer",
               "_native_compile_optimizer", "_inference_precision_optimizer")

    def wrap(bound, name):
        @wraps(bound)
        @torch.no_grad()
        def dispatch(*args, **kwargs):
            nonlocal automatic_owner, automatic_blocks
            if not lock.acquire(blocking=False):
                raise RuntimeError("Concurrent inference on one loaded model is unsupported")
            try:
                # Match the original no_grad semantics, including ambient grad=True.
                if model.training or model.dit.training or any(getattr(model, marker, None) is not None for marker in markers):
                    return bound(*args, **kwargs)
                if profile_owner is None:
                    # Alternate per-modality times require the native full
                    # forward; unknown sampling still reaches its own validator.
                    if name == "infer_latents" and kwargs.get("sampling", "sync") != "sync":
                        return bound(*args, **kwargs)
                    if not observed_kv_support(model)[0]:
                        return bound(*args, **kwargs)
                    from uniwave.inference.inference_execution import InferenceExecution
                    blocks = tuple(model.dit.blocks)
                    if automatic_owner is None or blocks != automatic_blocks:
                        automatic_owner = InferenceExecution(model, resolve(model)["execution_options"])
                        automatic_blocks = blocks
                    owner = automatic_owner
                    model._default_inference_execution = owner
                else:
                    owner = profile_owner
                with owner.installed():
                    # KV's installed method initializes query state before it
                    # reenters dispatch and calls the original bound method.
                    if name == "infer_latents":
                        result = model.infer_latents(*args, **kwargs)
                    else:
                        result = bound(*args, **kwargs)
                executor = owner.executor
                if executor is not None:
                    model._default_inference_last_query = executor.last_query
                return result
            finally:
                lock.release()
        return dispatch

    model.infer_latents = wrap(original, "infer_latents")
    # Every profile scopes the complete action call, including VAE encode/decode.
    model.infer_action = wrap(model.infer_action, "infer_action")
    model._inference_dispatch_installed = True
