"""Classify the actual update schedule without changing checkpoint contracts."""
from collections.abc import Mapping, Sequence
import math


def pure_method(model):
    """Return policy/acwm/idm, rejecting mixed objectives and prior models.

    Historical configurations can call a pure scheduler ``mixed`` and use a
    joint constructor. Classification follows the updates, not those labels.
    This function leaves all serialized fields unchanged.
    """
    if not isinstance(model, Mapping):
        raise ValueError("model must be a configuration mapping")
    attention = model.get("attention_contract")
    if attention not in (None, "observed_prefix_bidirectional_v1"):
        raise ValueError("This release supports pure methods with their native attention, not prior models")
    if model.get("conditional_attention_contract") is not None:
        raise ValueError("Historical condition-closure experiments are not public pure-method recipes")
    schedule = model.get("training_schedule")
    if schedule is not None:
        weights = schedule.get("probabilities")
        names = ("policy", "policy", "acwm", "idm")
        prefix = schedule.get("prefix_updates", 0)
    elif model.get("training_regime", "plain") == "mixed":
        weights = model.get("mode_probabilities")
        names = ("policy", "acwm", "idm")
        prefix = 0
    else:
        stage = model.get("stage", "joint")
        if stage not in ("joint", "policy", "acwm", "idm"):
            raise ValueError(f"Unsupported pure stage: {stage}")
        method = "policy" if stage == "joint" else stage
        if method == "idm" and model.get("idm_condition_noise_contract") is not None:
            raise ValueError("Pure IDM requires clean RGB conditions")
        return method
    if not isinstance(weights, Sequence) or isinstance(weights, (str, bytes)) or len(weights) != len(names):
        raise ValueError("A scheduled pure method requires explicit branch probabilities")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in weights):
        raise ValueError("Branch probabilities must be finite nonnegative numbers")
    active = {name for name, weight in zip(names, weights) if weight > 0}
    if isinstance(prefix, bool) or not isinstance(prefix, int) or prefix < 0:
        raise ValueError("prefix_updates must be a nonnegative integer")
    if prefix:
        active.add("acwm")
    if len(active) != 1:
        raise ValueError("The release supports one pure objective per training run")
    method = active.pop()
    if method == "idm" and model.get("idm_condition_noise_contract") is not None:
        raise ValueError("Pure IDM requires clean RGB conditions")
    return method
