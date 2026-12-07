"""Same execution components as compiled; explicit official FFN FP8 precision."""


def resolve(model):
    from uniwave.inference.profiles.compiled import resolve as compiled
    value = compiled(model)
    value.update(profile="low_precision", selection_reason="compiled execution with explicit official FFN FP8")
    value["execution_options"]["fp8_ffn"] = True
    return value
