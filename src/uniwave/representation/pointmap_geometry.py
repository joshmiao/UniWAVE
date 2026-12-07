"""Camera-space XYZ images with an explicit, versioned numeric domain.

Pixel sampling matches flex-pi's native unprojection followed by torch nearest
resize. Intrinsics are never converted to world coordinates or rescaled.
"""
from __future__ import annotations

from collections.abc import Mapping
import json

import numpy as np

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
SLOT_SHAPES = ((256, 320), (128, 160), (128, 160))
SOURCE_SHAPE = (480, 640)
SCHEMA = 'uniwave-v2-pointmap-domain-v1'


def make_pointmap_contract(norm_bounds, *, max_depth_m=2.0):
    """Construct a candidate domain; choosing it for training is a separate gate."""
    value = {
        'schema': SCHEMA,
        'coordinate_frame': 'opencv_camera_xyz_m',
        'axes': ['right', 'down', 'forward'],
        'depth_source': 'vision/{camera}/approximate_depths',
        'depth_storage': 'uint16_millimeters_camera_z',
        'cameras': list(CAMERAS),
        'source_shape_hw': list(SOURCE_SHAPE),
        'intrinsics': 'stored_hdf5_intrinsic_matrix_at_native_resolution',
        'extrinsics': 'unused_per_camera_local_coordinates',
        'valid_depth_m_exclusive': [0.01, float(max_depth_m)],
        'norm_bounds': norm_bounds,
        'normalization': 'clip_xyz_then_affine_to_minus1_plus1',
        'invalid_xyz_m': [0.0, 0.0, 0.0],
        'resample': 'native_xyz_then_nearest_floor',
        'slot_shapes_hw': [list(x) for x in SLOT_SHAPES],
        'composite_shape_hw': [384, 320],
        'video_offsets': list(range(0, 33, 4)),
        'raw_frames': 9,
        'latent_frames': 3,
        'pointmap_initial_frame': 'predicted_target',
    }
    return validate_pointmap_contract(value)


def validate_pointmap_contract(value):
    if not isinstance(value, Mapping):
        raise ValueError('Point Map requires an explicit domain mapping')
    value = json.loads(json.dumps(dict(value), sort_keys=True, allow_nan=False))
    expected = {
        'schema': SCHEMA, 'coordinate_frame': 'opencv_camera_xyz_m',
        'axes': ['right', 'down', 'forward'], 'cameras': list(CAMERAS),
        'source_shape_hw': list(SOURCE_SHAPE), 'raw_frames': 9, 'latent_frames': 3,
        'depth_source': 'vision/{camera}/approximate_depths',
        'depth_storage': 'uint16_millimeters_camera_z',
        'intrinsics': 'stored_hdf5_intrinsic_matrix_at_native_resolution',
        'extrinsics': 'unused_per_camera_local_coordinates',
        'normalization': 'clip_xyz_then_affine_to_minus1_plus1',
        'invalid_xyz_m': [0.0, 0.0, 0.0],
        'resample': 'native_xyz_then_nearest_floor',
        'slot_shapes_hw': [list(x) for x in SLOT_SHAPES],
        'composite_shape_hw': [384, 320], 'video_offsets': list(range(0, 33, 4)),
        'pointmap_initial_frame': 'predicted_target',
    }
    for key, wanted in expected.items():
        if value.get(key) != wanted:
            raise ValueError(f'Unsupported Point Map domain field {key}: {value.get(key)!r}')
    bounds = value.get('norm_bounds', {})
    if set(bounds) != {'x', 'y', 'z'}:
        raise ValueError('Point Map bounds require x, y, z')
    for axis in ('x', 'y', 'z'):
        limits = np.asarray(bounds[axis], dtype=np.float64)
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError(f'Invalid Point Map {axis} bounds')
        if not limits[0] <= 0 <= limits[1]:
            raise ValueError('Point Map bounds must contain the invalid XYZ zero value')
    valid = np.asarray(value.get('valid_depth_m_exclusive'), dtype=np.float64)
    if valid.shape != (2,) or not np.isfinite(valid).all() or valid[0] < 0 or valid[0] >= valid[1]:
        raise ValueError('Invalid Point Map depth validity interval')
    return value


def domain_arrays(contract):
    low = np.array([contract['norm_bounds'][a][0] for a in ('x', 'y', 'z')], np.float32)
    high = np.array([contract['norm_bounds'][a][1] for a in ('x', 'y', 'z')], np.float32)
    return low[:, None, None], high[:, None, None]


def sampled_camera_xyz(depth_mm, intrinsics, slot_shape, contract):
    """One native uint16 depth frame -> metric [3,H,W] and valid [H,W]."""
    if depth_mm.dtype != np.uint16 or depth_mm.shape != SOURCE_SHAPE:
        raise ValueError(f'Expected uint16 depth {SOURCE_SHAPE}, got {depth_mm.dtype} {depth_mm.shape}')
    return sampled_camera_xyz_m(depth_mm.astype(np.float32) / np.float32(1000),
                                intrinsics, slot_shape, contract)


def sampled_camera_xyz_m(depth_m, intrinsics, slot_shape, contract):
    """Native float camera Z meters -> unclipped XYZ and model-depth validity.

    Raw sensor validity (positive finite) remains a separate caller-owned mask.
    This numeric helper does not certify units, calibration or synchronization.
    """
    depth_m = np.asarray(depth_m)
    if not np.issubdtype(depth_m.dtype, np.floating) or depth_m.shape != SOURCE_SHAPE:
        raise ValueError(f'Expected floating camera Z meters {SOURCE_SHAPE}')
    k = np.asarray(intrinsics, np.float32)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.array_equal(k[2], [0, 0, 1]) or k[0, 1] != 0 or k[1, 0] != 0):
        raise ValueError('Expected finite zero-skew pinhole intrinsics')
    h, w = slot_shape
    ys = np.floor(np.arange(h) * SOURCE_SHAPE[0] / h).astype(np.int64)
    xs = np.floor(np.arange(w) * SOURCE_SHAPE[1] / w).astype(np.int64)
    z = depth_m[ys[:, None], xs[None, :]].astype(np.float32)
    x = (xs.astype(np.float32)[None, :] - k[0, 2]) / k[0, 0] * z
    y = (ys.astype(np.float32)[:, None] - k[1, 2]) / k[1, 1] * z
    near, far = contract['valid_depth_m_exclusive']
    valid = np.isfinite(z) & (z > near) & (z < far)
    return np.stack((x, y, z)), valid


def compose_pointmap(depths, intrinsics, contract):
    """Three native depth frames -> float32 [3,384,320], flex-pi equivalent."""
    samples = [sampled_camera_xyz(depths[camera], intrinsics[camera], shape, contract)
               for camera, shape in zip(CAMERAS, SLOT_SHAPES)]
    return compose_camera_xyz(samples, contract)


def compose_camera_xyz(samples, contract):
    """Normalize and compose the shared Head/LeftWrist/RightWrist XYZ slots."""
    samples = list(samples)
    if len(samples) != len(CAMERAS):
        raise ValueError('Expected three camera XYZ slots')
    low, high = domain_arrays(contract)
    slots = []
    for (xyz, valid), shape in zip(samples, SLOT_SHAPES):
        if xyz.shape != (3, *shape) or valid.shape != shape or valid.dtype != np.bool_:
            raise ValueError('Unexpected camera XYZ slot shape or validity mask')
        xyz = np.where(valid[None], xyz, np.float32(0))
        slots.append(np.float32(2) * (np.clip(xyz, low, high) - low) / (high - low) - np.float32(1))
    return np.ascontiguousarray(np.concatenate((slots[0], np.concatenate(slots[1:], axis=2)), axis=1))


def decode_normalized_xyz(value, contract):
    low, high = domain_arrays(contract)
    return (np.asarray(value, dtype=np.float32) + 1) * (high - low) / 2 + low
