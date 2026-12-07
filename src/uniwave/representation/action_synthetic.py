"""Deterministic numeric CNN inversion corpus. Never a policy trajectory source."""
import hashlib, json, math
import numpy as np
import torch
from uniwave.representation.action_codec import quaternion_to_matrix
from uniwave.representation.action_codec_factory import make_action_codec
VERSION = 'uniwave-synthetic-action-windows-v1'

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def codec_from_metadata(metadata):
    if not isinstance(metadata, dict):
        raise ValueError('renderer metadata must be an object')
    # Older callers may omit only the version/layout envelope.
    metadata = {'version': 1, 'layout': 'xyz,wxyz,g; left,right', **metadata}
    return make_action_codec(metadata, require_metadata=True)

def default_recipe():
    return {'version': VERSION, 'max_rotation_deg': 30.0, 'max_displacement_m': 0.05, 'static_fraction': 0.25, 'pixel_clearance_sigma': [0.0, 0.5, 1.0, 2.0, 3.0], 'pixel_jitter_sigma': 0.05, 'construction_guard_fp32_ulps': 8}

def generate_windows(codec_metadata, window_count, seed, recipe, *, split):
    if recipe.get('version') != VERSION or split not in ('train', 'diagnostic') or (not isinstance(seed, int)) or (seed < 0) or (window_count < 1):
        raise ValueError('invalid synthetic recipe/split/count/seed')
    if set(recipe) != set(default_recipe()):
        raise ValueError('unknown/missing synthetic recipe fields')
    if recipe['construction_guard_fp32_ulps'] != 8:
        raise ValueError('unsupported explicit float32 construction guard')
    if not 0 <= recipe['max_rotation_deg'] <= 30 or not 0 <= recipe['max_displacement_m'] <= 0.05 or recipe['static_fraction'] != 0.25 or (recipe['pixel_clearance_sigma'] != [0.0, 0.5, 1.0, 2.0, 3.0]) or (not 0 <= recipe['pixel_jitter_sigma'] <= 0.1):
        raise ValueError('unsupported synthesis distribution')
    codec = codec_from_metadata(codec_metadata)
    if codec.pack_size != 4 or getattr(codec, 'marker_count', 3) != 3:
        raise ValueError('synthetic recipe requires explicit three-marker pack4 codec')
    rng = np.random.default_rng(seed)
    poses = np.empty((window_count, 33, 2, 8), np.float32)
    rows = []
    u = np.linspace(0, 1, 33)
    smooth = u * u * (3 - 2 * u)
    lo = np.asarray(codec.config.bounds_min, dtype=np.float32).astype(np.float64)
    hi = np.asarray(codec.config.bounds_max, dtype=np.float32).astype(np.float64)
    pixel_spans = (codec.tile_width - 1, codec.tile_height - 1)
    intervals = np.array([min(pixel_spans[dimension]
        for projection in codec.projections for dimension, axis in enumerate(projection)
        if axis == physical_axis) for physical_axis in range(3)])
    phase_digest = digest({'codec': codec.metadata(), 'recipe': recipe, 'seed': seed, 'split': split, 'count': window_count})
    strata = ['face'] * math.ceil(window_count * 0.5) + ['edge_corner'] * math.ceil(window_count * 0.25)
    strata = (strata + ['interior'] * window_count)[:window_count]
    face_assignments = {}
    for category in ('face', 'edge_corner', 'interior'):
        ids = [j for j, c in enumerate(strata) if c == category]
        for arm in range(2):
            choices = rng.permutation(np.resize(np.arange(6), len(ids)))
            face_assignments.update({(index, arm): int(face) for index, face in zip(ids, choices)})
    for i, category in enumerate(strata):
        records = []
        for arm in range(2):
            q0 = rng.normal(size=4)
            q0 /= np.linalg.norm(q0)
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            theta = rng.uniform(0, np.deg2rad(recipe['max_rotation_deg'])) if (i // 2) % 2 else 0.0
            delta = np.r_[np.cos(theta / 2), axis * np.sin(theta / 2)]
            w, x, y, z = q0
            a, b, c, d = delta
            q1 = np.array([w * a - x * b - y * c - z * d, w * b + x * a + y * d - z * c, w * c - x * d + y * a + z * b, w * d + x * c - y * b + z * a])
            dot = float(q0 @ q1)
            if dot < 0:
                q1 = -q1
                dot = -dot
            angle = np.arccos(np.clip(dot, -1, 1))
            q = np.broadcast_to(q0, (33, 4)).copy() if angle < 1e-10 else (np.sin((1 - smooth) * angle)[:, None] * q0 + np.sin(smooth * angle)[:, None] * q1) / np.sin(angle)
            q /= np.linalg.norm(q, axis=-1, keepdims=True)
            rot = quaternion_to_matrix(torch.from_numpy(q.astype(np.float32))).numpy()
            offsets = np.stack((np.zeros((33, 3)), codec.config.marker_length * rot[:, :, 0], codec.config.marker_length * rot[:, :, 1]), axis=1)
            lower = lo[arm] - offsets.min(1)
            upper = hi[arm] - offsets.max(1)
            L = lower.max(0)
            U = upper.min(0)
            numerical_margin = recipe['construction_guard_fp32_ulps'] * np.finfo(np.float32).eps * np.maximum(np.maximum(np.abs(L), np.abs(U)), 1)
            L = L + numerical_margin
            U = U - numerical_margin
            if np.any(L >= U):
                raise ValueError('sampler/geometry incompatibility: all-time feasible intersection empty')
            boundary = category != 'interior' and (i % 2 == 0 or arm == i // 2 % 2)
            axes = []
            if boundary:
                first = face_assignments[i, arm] // 2
                axes = [first] if category == 'face' else [first, (first + 1) % 3] if i // 2 % 2 == 0 else [0, 1, 2]
            centre = rng.uniform(L, U)
            clearance = recipe['pixel_clearance_sigma'][i % 5] * codec.config.sigma_pixels
            if clearance:
                clearance += rng.uniform(0, recipe['pixel_jitter_sigma'] * codec.config.sigma_pixels)
            requested_faces = []
            for ax in axes:
                side = face_assignments[i, arm] % 2 if ax == axes[0] else int(rng.integers(2))
                world = clearance * (hi[arm, ax] - lo[arm, ax]) / intervals[ax]
                if world > U[ax] - L[ax]:
                    raise ValueError('clearance incompatible with geometry')
                requested_faces.append({'axis': int(ax), 'side': 'low' if side == 0 else 'high'})
                centre[ax] = L[ax] + world if side == 0 else U[ax] - world
                if not clearance:
                    centre[ax] = np.nextafter(np.float32(centre[ax]), np.float32(U[ax] if side == 0 else L[ax]), dtype=np.float32)
            direction = rng.normal(size=3)
            direction[axes] = 0
            norm = np.linalg.norm(direction)
            direction = direction / norm if norm else direction
            length = rng.uniform(0, recipe['max_displacement_m']) if i % 4 else 0
            end = centre + direction * length
            available = min([(U[a] - centre[a]) / direction[a] if direction[a] > 0 else (L[a] - centre[a]) / direction[a] for a in range(3) if direction[a] != 0] + [recipe['max_displacement_m']])
            length = rng.uniform(0, min(length, available)) if length else 0.0
            end = centre + direction * length
            position = centre + (end - centre) * smooth[:, None]
            if i % 2 == 0:
                grip = np.full(33, [0.0, 1.0, float(rng.uniform())][(i // 2 + arm) % 3])
            else:
                g0, g1 = rng.uniform(size=2)
                grip = g0 + (g1 - g0) * smooth
            poses[i, :, arm, :3] = position
            poses[i, :, arm, 3:7] = q
            poses[i, :, arm, 7] = grip
            records.append({'arm': arm, 'boundary': boundary, 'requested_axes': axes, 'requested_faces': requested_faces, 'requested_clearance_pixels': clearance, 'static_position': bool(np.all(end == centre)), 'static_orientation': theta == 0, 'float32_construction_margin_m': numerical_margin.tolist()})
        points = codec.points_from_actions(torch.from_numpy(poses[i].reshape(33, 16))).numpy()
        bad = (points < lo[:, None, :]) | (points > hi[:, None, :])
        if bad.any():
            raise ValueError('constructed synthetic pose violates full marker domain; no retry/clipping')
        distances = np.minimum(points - lo[:, None, :], hi[:, None, :] - points) * intervals / (hi - lo)[:, None, :]
        flat = np.unravel_index(np.argmin(distances), distances.shape)
        steps = np.linalg.norm(np.diff(poses[i, :, :, :3], axis=0), axis=-1)
        dots = np.abs(np.sum(poses[i, 1:, :, 3:7] * poses[i, :-1, :, 3:7], axis=-1))
        rows.append({'id': f'synthetic:{split}:{phase_digest}:{i:08d}', 'sampling_stratum': category, 'category': ('edge' if i // 2 % 2 == 0 else 'corner') if category == 'edge_corner' else category, 'gripper_mode': 'constant' if i % 2 == 0 else 'transition', 'actual_clearance_by_arm_pixels': distances.min(axis=(0, 2, 3)).tolist(), 'arms': records, 'actual_min_clearance_pixels': float(distances.min()), 'limiting_time_arm_marker_axis': list(map(int, flat)), 'max_step_displacement_m': float(steps.max()), 'max_step_rotation_deg': float(np.rad2deg(2 * np.arccos(np.minimum(dots, 1))).max())})
    allposes = poses.reshape(window_count, 33, 16)
    if not np.isfinite(allposes).all() or not np.allclose(np.linalg.norm(poses[:, :, :, 3:7], axis=-1), 1, atol=1e-06):
        raise ValueError('invalid synthetic numeric sequence')
    return {'initial': allposes[:, 0].copy(), 'future': allposes[:, 1:].copy(), 'sample_ids': [r['id'] for r in rows], 'metadata': rows, 'identity': {'schema': VERSION, 'codec': codec.metadata(), 'seed': seed, 'recipe': recipe, 'split': split, 'count': window_count, 'corpus_id': phase_digest, 'numeric_sha256': hashlib.sha256(allposes.tobytes()).hexdigest()}}
