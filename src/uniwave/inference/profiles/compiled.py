"""Explicit BF16 compiled execution; later accepted components change here only."""
from uniwave.inference.observed_kv import observed_kv_support


def resolve(model):
    from uniwave.inference.inference_execution import execution_options
    supported, reason = observed_kv_support(model)
    if not supported:
        raise ValueError("compiled profile requires observed-prefix KV support: " + reason)
    return dict(profile="compiled", execution_options=execution_options(
                    dict(observed_kv=True, compile_generated=True,
                         generated_ffn2_only=True, vae_decode_compile=True)),
                selection_reason="explicit BF16 KV, G-only generated-block and eligible VAE compilation", steps_changed=False)
