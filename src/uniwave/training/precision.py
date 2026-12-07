"""Model dtype selection without numeric-action model factories."""
def mixed_precision_dtype(value):
    import torch
    if not isinstance(value, str) or value.strip().lower() not in {"no", "fp16", "bf16"}:
        raise ValueError("mixed_precision must be no, fp16 or bf16")
    return {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[value.strip().lower()]
