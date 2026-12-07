"""Framewise AdaLN execution; no parameters or changes to attention."""
def framewise_block(block, x, context, frame_mod, freqs, context_mask=None, self_attn_mask=None):
    if frame_mod.ndim != 4 or frame_mod.shape[2] != 6:
        raise ValueError("Expected frame modulation [B,F,6,C]")
    b, n, c = x.shape
    if frame_mod.shape[0] != b or frame_mod.shape[-1] != c or n % frame_mod.shape[1]:
        raise ValueError("Frame modulation does not match tokens")
    f = frame_mod.shape[1]
    spatial = n // f
    if context_mask is not None and context_mask.dim() == 3:
        context_mask = context_mask.unsqueeze(1)
    modulation = block.modulation.to(dtype=frame_mod.dtype, device=frame_mod.device)
    shifts = (modulation + frame_mod).chunk(6, dim=2)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = shifts
    def modulate(value, shift, scale):
        return (value.reshape(b,f,spatial,c) * (1 + scale) + shift).reshape(b,n,c)
    def gate(value, gain, residual):
        return (value.reshape(b,f,spatial,c) + gain * residual.reshape(b,f,spatial,c)).reshape(b,n,c)
    input_x = modulate(block.norm1(x), shift_msa, scale_msa)
    x = gate(x, gate_msa, block.self_attn(input_x, freqs, self_attn_mask=self_attn_mask))
    x = x + block.cross_attn(block.norm3(x), context, ctx_mask=context_mask)
    input_x = modulate(block.norm2(x), shift_mlp, scale_mlp)
    return gate(x, gate_mlp, block.ffn(input_x))
