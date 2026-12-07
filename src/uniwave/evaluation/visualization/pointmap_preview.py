"""Shared evaluation input/visualization helper."""
import numpy as np
from uniwave.representation.pointmap_geometry import domain_arrays, decode_normalized_xyz

def render_preview(path, prediction, xyz, valid, domain, title):
    """Nine-time montage of GT/predicted XYZ, depth error and validity masks."""
    from PIL import Image, ImageDraw
    low, high = domain_arrays(domain)
    target = 2 * (np.clip(xyz, low[:, None], high[:, None]) - low[:, None]) / (high - low)[:, None] - 1
    decoded = decode_normalized_xyz(prediction.transpose(1, 0, 2, 3), domain).transpose(1, 0, 2, 3)
    clipped = ((xyz < low[:, None]) | (xyz > high[:, None])).any(0) & valid
    width, height = 160, 192
    canvas = Image.new('RGB', (9 * width, 30 + 4 * (height + 20)), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), title[:180], fill='black')
    for t in range(9):
        gt = (target[:, t].transpose(1, 2, 0) + 1) / 2
        pred = (prediction[:, t].transpose(1, 2, 0) + 1) / 2
        error = np.abs(decoded[2, t] - xyz[2, t]) / .1
        heat = np.stack((np.clip(error, 0, 1), np.zeros_like(error), 1 - np.clip(error, 0, 1)), -1)
        heat[~valid[t]] = .3
        heat[~np.isfinite(decoded[:, t]).all(0)] = [1, 0, 1]
        masks = np.full((*valid[t].shape, 3), .6)
        masks[valid[t]] = [0, .7, 0]
        masks[clipped[t]] = [1, .5, 0]
        values = (gt, pred, heat, masks)
        labels = ('GT XYZ (display-clipped)', 'Generated XYZ', '|Z error| blue0-red100mm', 'GT greenvalid/orangeclip')
        for r, (value, label) in enumerate(zip(values, labels)):
            pixels = np.uint8(np.round(np.clip(np.nan_to_num(value, nan=1., posinf=1., neginf=0.), 0, 1) * 255))
            image = Image.fromarray(pixels).resize((width, height), resample=Image.Resampling.NEAREST)
            y = 30 + r * (height + 20)
            draw.text((t * width + 2, y), f't+{t*4} {label}', fill='black')
            canvas.paste(image, (t * width, y + 20))
    canvas.save(path)
