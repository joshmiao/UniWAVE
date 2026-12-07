"""Explicit online Policy/conditioned-IDM selection; ACWM uses infer_latents."""
from uniwave.models.sequence import canonical_stage

INFERENCE_MODES = ("policy", "idm")


def validate_inference_mode(value):
    if value not in (None, *INFERENCE_MODES):
        raise ValueError(f"inference_mode must be one of {INFERENCE_MODES}")
    return value


def inference_mode_metadata(policy):
    mode = validate_inference_mode(getattr(policy, "inference_mode", None))
    return dict(inference_mode=mode, num_inference_steps=policy.num_inference_steps,
                inference_steps_per_stage=[policy.num_inference_steps])


def resolve_mode_arguments(model, arguments):
    result = dict(arguments)
    mode = validate_inference_mode(result.get("inference_mode"))
    if mode is None:
        return result
    stage = "idm" if mode == "idm" else "joint"
    if result.get("stage") is not None and canonical_stage(result["stage"]) != stage:
        raise ValueError("inference_mode conflicts with the explicit stage")
    result["stage"] = stage
    if mode != "idm" and any(result.get(key) is not None for key in ("future_video", "future_video_latents")):
        raise ValueError("Explicit future RGB conditions require inference_mode='idm'")
    return result
