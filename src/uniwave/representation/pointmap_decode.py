"""Point Map decoding with native finite clipping and visible numerical failures.

This is an untiled inference/output helper. Encoding and training latents are
unchanged. Finite pixels match WanVideoVAE.decode; raw NaN/Inf survive so the
Point Map evaluator can reject the entire affected window.
"""
import torch


POINTMAP_DECODE_CONTRACT = {
    'schema': 'uniwave-pointmap-decode-v1',
    'decoder': 'Wan VAE model.decode with wrapper scale, untiled, one sample at a time',
    'finite_output': 'native-compatible clamp to [-1,1] in the original decoder dtype',
    'nonfinite_output': 'preserve raw NaN and positive/negative infinity before clipping; reject affected evaluation window',
    'metric_transform': 'affine XYZ inverse; no additional metric clipping or scale alignment',
}


def decode_pointmap(vae, latents, *, device):
    """Return [B,3,T,H,W], preserving nonfinite pixels before native clipping."""
    if not isinstance(latents, torch.Tensor) or latents.ndim != 5 or latents.shape[0] == 0:
        raise ValueError('Point Map decoding requires nonempty [B,C,T,H,W] latents')
    # Match the native wrapper's sample batching, transfers, scale and dtype.
    hidden_states = [hidden_state.to('cpu') for hidden_state in latents]
    videos = []
    for hidden_state in hidden_states:
        raw = vae.model.decode(hidden_state.unsqueeze(0).to(device), vae.scale)
        if raw.ndim != 5 or raw.shape[0] != 1 or raw.shape[1] != 3:
            raise ValueError('Point Map VAE must decode one [1,3,T,H,W] sample')
        finite = torch.isfinite(raw)
        video = torch.where(finite, raw.clamp(-1, 1), raw)
        videos.append(video.squeeze(0))
    return torch.stack(videos)
