"""Proposed deterministic offline RGB-only jitter; no media writer or scheduler."""
import hashlib
import numpy as np
from PIL import Image, ImageEnhance


def parameters(campaign, episode_id, variant, *, brightness=.3, contrast=.3,
               saturation=.3, hue=.05):
    if variant < 0 or not 0 <= hue <= .5:
        raise ValueError('Invalid augmentation variant or hue')
    seed = int.from_bytes(hashlib.sha256(f'{campaign}\0{episode_id}\0{variant}'.encode()).digest()[:8], 'big')
    rng = np.random.default_rng(seed)
    amounts = {'brightness': brightness, 'contrast': contrast, 'saturation': saturation}
    if any(not 0 <= v <= 1 for v in amounts.values()):
        raise ValueError('Invalid color jitter amount')
    factors = {key: float(rng.uniform(1-value, 1+value)) for key, value in amounts.items()}
    factors['hue'] = float(rng.uniform(-hue, hue))
    order = [str(key) for key in rng.permutation(list(factors))]
    return {'seed': seed, 'variant': variant, 'factors': factors, 'order': order,
            'scope': 'same parameters across all frames and three cameras of one episode'}


def apply(rgb, recipe):
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError('Expected native uint8 HWC RGB')
    value = Image.fromarray(rgb, 'RGB')
    functions = {'brightness': ImageEnhance.Brightness, 'contrast': ImageEnhance.Contrast,
                 'saturation': ImageEnhance.Color}
    for key in recipe['order']:
        factor = recipe['factors'][key]
        if key == 'hue':
            hsv = np.asarray(value.convert('HSV')).copy()
            hsv[..., 0] = (hsv[..., 0].astype(np.int16) + int(round(factor*255))) % 256
            value = Image.fromarray(hsv, 'HSV').convert('RGB')
        else:
            value = functions[key](value).enhance(factor)
    return np.asarray(value)
