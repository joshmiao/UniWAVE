"""One public profile selector; steps remain the caller's sampling setting."""
from importlib import import_module

PROFILE_NAMES = ("default", "compiled", "low_precision")


def resolve_profile(model, profile=None):
    name = "default" if profile is None else profile
    if not isinstance(name, str) or name not in PROFILE_NAMES:
        raise ValueError("profile must be default, compiled or low_precision")
    return import_module("." + name, __name__).resolve(model)


class InferenceExecution:
    """Retain one owner across serial scopes to reuse precision and compilers."""
    def __init__(self, model, profile=None):
        from uniwave.inference.inference_execution import InferenceExecution as Scope
        self.profile = resolve_profile(model, profile)
        self.scope = Scope(model, self.profile["execution_options"])

    def installed(self):
        return self.scope.installed()

    @property
    def executor(self):
        return self.scope.executor

    @property
    def precision(self):
        return self.scope.precision

    @property
    def vae(self):
        return self.scope.vae


def inference_execution(model, profile=None):
    return InferenceExecution(model, profile).installed()


def install_model_inference(model, profile=None):
    from uniwave.inference.profiles.default import install_inference_dispatch
    owner = None if profile in (None, "default") else InferenceExecution(model, profile)
    install_inference_dispatch(model, owner)
    return model
