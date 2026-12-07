"""Named orthographic decoder preparation configurations."""
from uniwave.representation.action_codec import ActionImageCodec
from uniwave.representation.action_timing import ActionTiming

def configuration(name, *, sigma_pixels=3.0):
    if name not in ('O4', 'ortho_pack4'):
        raise ValueError('Use ortho_pack4, or an explicit source-bound renderer')
    return ActionImageCodec(pack_size=4, sigma_pixels=sigma_pixels), ActionTiming(horizon=32, stride=1)
