"""One fixed codec dispatch for renderer kwargs and exact saved metadata.

Legacy canonical configuration and serialization keep their original shape.
Projection identity is explicit; bounds never select a projection implicitly.
"""
from collections.abc import Mapping
from dataclasses import asdict, fields
import json
import math
from omegaconf import OmegaConf
from uniwave.representation.action_codec import ActionImageCodec, ActionImageConfig


def _plain_config(value):
    """Resolve nested Hydra containers; keep ordinary tuple kwargs intact."""
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Mapping):
        return {key: _plain_config(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_plain_config(item) for item in value]
        return tuple(items) if isinstance(value, tuple) else items
    return value


def make_action_codec(values=None, *, pack_size=None, require_metadata=False):
    if values is None:
        values = {}
    if not isinstance(values, Mapping):
        raise ValueError('renderer configuration/metadata must be an object')
    values = _plain_config(values)
    keys = {field.name for field in fields(ActionImageConfig)}
    if pack_size is not None:
        if values.get('pack_size', pack_size) != pack_size:
            raise ValueError('Renderer/time packing differs')
        if not require_metadata:
            values['pack_size'] = pack_size
    variant = values.get('projection_variant', 'canonical')
    config = ActionImageConfig(**{key: values[key] for key in keys if key in values})
    bounds = (config.bounds_min, config.bounds_max)
    try:
        valid_bounds = all(len(bound) == 2 and all(len(arm) == 3 for arm in bound) for bound in bounds)
        finite = all(math.isfinite(value) for bound in bounds for arm in bound for value in arm)
        finite = finite and all(math.isfinite(value) for value in
            (config.marker_length, config.sigma_pixels, config.gripper_background))
    except (TypeError, ValueError):
        valid_bounds = finite = False
    if not valid_bounds or not finite:
        raise ValueError('Renderer requires finite two-arm XYZ bounds and marker parameters')
    if variant == 'canonical':
        codec = ActionImageCodec(config)
    elif variant in ('cyclic_equal', 'cyclic_weighted'):
        from uniwave.representation.action_codec_variants import CyclicActionImageCodec
        codec = CyclicActionImageCodec(config, fusion=variant.removeprefix('cyclic_'))
    else:
        raise ValueError('unsupported action image projection variant')
    expected = codec.metadata()
    unknown = set(values) - set(expected) - {'projection_variant'}
    if unknown:
        raise ValueError(f'Unknown renderer fields: {sorted(unknown)}')
    if 'version' in values and (type(values['version']) is not int or values['version'] != 1):
        raise ValueError('Unsupported renderer version')
    normalize = lambda value: json.loads(json.dumps(value, allow_nan=False))
    for key in set(values) - keys:
        if key == 'projection_variant' and variant == 'canonical' and not require_metadata:
            continue
        if key not in expected or normalize(values[key]) != normalize(expected[key]):
            raise ValueError(f'Renderer metadata differs from supported codec: {key}')
    if require_metadata and normalize(values) != normalize(expected):
        raise ValueError('renderer geometry metadata does not match the supported codec')
    return codec


def codec_renderer_config(codec):
    """Checkpoint kwargs: canonical stays legacy; variants retain dispatch."""
    config = asdict(codec.config)
    variant = codec.metadata().get('projection_variant')
    if variant is not None:
        config['projection_variant'] = variant
    return config
