"""Depth and camera-XYZ accuracy from generated normalized Point Maps.

Inputs use the fixed FastWAM three-view layout. Ground truth is *unclipped*
camera XYZ in meters, with a source-derived boolean validity mask. The main
in-domain panel and the all-valid-raw panel both compare against that raw GT.

Depth definitions follow Eigen et al., NIPS 2014, section 5 (no scale fitting):
https://proceedings.neurips.cc/paper_files/paper/2014/file/91c56ce4a249fae5419b90cba831e303-Paper.pdf
Delta accuracy uses the strict inequality max(pred/GT, GT/pred) < 1.25**k.
"""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from uniwave.representation.pointmap_geometry import (CAMERAS, decode_normalized_xyz, domain_arrays,
                                )
from uniwave.evaluation.admission.evaluation_pointmap_contract import validate_pointmap_contract


SLICES = ((slice(0, 256), slice(0, 320)), (slice(256, 384), slice(0, 160)),
          (slice(256, 384), slice(160, 320)))
DOMAINS = ('representable_gt', 'all_valid_raw_gt')
CONTINUOUS = ('abs_rel', 'sq_rel_m', 'depth_rmse_m', 'depth_rmse_mm', 'depth_log_rmse',
              'xyz_epe_m', 'xyz_epe_mm', 'xyz_rmse_m', 'xyz_rmse_mm', 'xyz_coordinate_rmse_m')
ACCURACIES = ('delta1', 'delta2', 'delta3')
METRICS = CONTINUOUS + ACCURACIES
SCHEMA = 'uniwave-pointmap-accuracy-v1'


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu()
        if str(value.dtype) == 'torch.bfloat16':
            value = value.float()
        value = value.numpy()
    return np.asarray(value)


def depth_xyz_metrics(pred_xyz_m, gt_xyz_m, valid, *, epsilon_m=1e-6, reject_window=False):
    """One image's sufficient counts and scalar metrics, accepting [3,...].

GT-invalid pixels are excluded. A finite predicted Z<=0 is a failed prediction:
use epsilon only for its depth errors, force all delta indicators to zero, and
keep its original XYZ for geometry errors. Any nonfinite prediction rejects the
whole supplied image; evaluate_pointmap expands this to the whole window.
"""
    p, g, mask = _array(pred_xyz_m), _array(gt_xyz_m), _array(valid)
    if (p.shape != g.shape or p.ndim < 2 or p.shape[0] != 3 or mask.shape != p.shape[1:]
            or mask.dtype != np.bool_ or not np.issubdtype(p.dtype, np.floating)
            or not np.issubdtype(g.dtype, np.floating)):
        raise ValueError('Expected matching floating XYZ [3,...] and boolean valid [...]')
    if not math.isfinite(epsilon_m) or epsilon_m <= 0:
        raise ValueError('epsilon_m must be finite and positive')
    if not np.isfinite(g[:, mask]).all() or (g[2, mask] <= 0).any():
        raise ValueError('GT validity mask marks nonfinite or nonpositive XYZ as valid')
    n = int(mask.sum())
    rejected = bool(reject_window or not np.isfinite(p).all())
    row = {'gt_valid_pixels': n, 'total_pixels': int(mask.size),
           'rejected': rejected, 'metrics': {k: None for k in METRICS}}
    bad = int((p[2, mask] <= 0).sum()) if not rejected else n
    row.update(pred_invalid_pixels=bad,
               pred_invalid_fraction=bad / n if n else None,
               status='REJECTED_NONFINITE_WINDOW' if rejected else ('OK' if n else 'NO_VALID_GT'))
    if not n:
        return row
    if rejected:
        row['metrics'].update({k: 0. for k in ACCURACIES})
        return row
    p, g = p[:, mask].astype(np.float64), g[:, mask].astype(np.float64)
    good = p[2] > 0
    depth = np.where(good, p[2], epsilon_m)
    error = depth - g[2]
    depth_rmse = float(np.sqrt(np.square(error).mean()))
    xyz_squared = np.square(p - g).sum(0)
    xyz_epe = float(np.sqrt(xyz_squared).mean())
    xyz_rmse = float(np.sqrt(xyz_squared.mean()))
    ratio = np.maximum(depth / g[2], g[2] / depth)
    row['metrics'] = {
        'abs_rel': float((np.abs(error) / g[2]).mean()),
        'sq_rel_m': float((np.square(error) / g[2]).mean()),
        'depth_rmse_m': depth_rmse, 'depth_rmse_mm': depth_rmse * 1000,
        'depth_log_rmse': float(np.sqrt(np.square(np.log(depth) - np.log(g[2])).mean())),
        'xyz_epe_m': xyz_epe, 'xyz_epe_mm': xyz_epe * 1000,
        'xyz_rmse_m': xyz_rmse, 'xyz_rmse_mm': xyz_rmse * 1000,
        'xyz_coordinate_rmse_m': xyz_rmse / math.sqrt(3),
        **{f'delta{k}': float((good & (ratio < 1.25 ** k)).mean()) for k in (1, 2, 3)},
    }
    if not all(math.isfinite(x) for x in row['metrics'].values()):
        raise ValueError('Finite Point Map values overflowed metric arithmetic')
    return row


def _average(rows):
    """Equal-unit mean, preserving failures and counts at every hierarchy level."""
    rows = list(rows)
    eligible = [r for r in rows if r['gt_valid_pixels'] > 0]
    rejected = any(r['rejected'] for r in rows)
    n = sum(r['gt_valid_pixels'] for r in rows)
    bad = sum(r['pred_invalid_pixels'] for r in rows)
    values = {}
    for key in METRICS:
        scores = [r['metrics'][key] for r in eligible]
        values[key] = float(np.mean(scores)) if scores and all(x is not None for x in scores) else None
    # Continuous scores stay undefined if a rejection touched GT-valid pixels.
    # This separate diagnostic is explicitly conditional, never the headline.
    finite = [r for r in eligible if not r['rejected']]
    conditional = {k: float(np.mean([r['metrics'][k] for r in finite])) if finite else None
                   for k in CONTINUOUS}
    return {'num_units': len(rows), 'num_eligible_units': len(eligible),
            'num_rejected_units': sum(r['rejected'] for r in rows),
            'gt_valid_pixels': n, 'total_pixels': sum(r['total_pixels'] for r in rows),
            'pred_invalid_pixels': bad, 'pred_invalid_fraction': bad / n if n else None,
            'rejected': rejected, 'metrics': values,
            'finite_units_only_metrics': conditional if rejected else None}


def pointmap_metric_protocol(contract, epsilon_m=1e-6):
    return {
        'schema': SCHEMA, 'domain_contract': validate_pointmap_contract(contract), 'epsilon_m': epsilon_m,
        'depth_definition': 'camera-forward Z in meters, not Euclidean XYZ range',
        'inverse': 'pointmap_geometry.decode_normalized_xyz; no additional metric clipping or scale alignment of supplied pixels; upstream decoder clipping is specified separately by decoder_contract',
        'gt': 'original unnormalized, unclipped XYZ meters with source boolean mask',
        'representable_gt': 'source-valid pixels whose original X,Y,Z are all inside inclusive norm_bounds',
        'all_valid_raw_gt': 'all source-valid raw GT pixels; includes normalization clipping error',
        'nonpositive_prediction': 'Z<=0 counts invalid; substitute fixed epsilon only in depth errors; delta always fails; XYZ errors use original finite prediction',
        'nonfinite_prediction': 'any nonfinite generated value rejects entire window, even at GT-invalid pixels; all GT-valid delta indicators fail; continuous window metrics null and failure rate retained',
        'empty_gt': 'null metrics and explicit zero eligible units; no fabricated zero error or perfect accuracy',
        'depth_errors': 'AbsRel=mean(abs(Zp-Zg)/Zg); SqRel=mean((Zp-Zg)^2/Zg) in meters; RMSE=sqrt(mean((Zp-Zg)^2)); logRMSE uses natural logs',
        'delta': 'mean(max(Zp/Zg,Zg/Zp)<1.25**k AND original Zp>0), k=1,2,3',
        'xyz_errors': 'EPE=mean(norm(XYZp-XYZg)); XYZ_RMSE=sqrt(mean(norm(error)^2)); coordinate_RMSE=XYZ_RMSE/sqrt(3)',
        'aggregation': 'pixels within frame; equal nonempty frames within window; equal nonempty windows within episode; equal nonempty episodes; camera macro gives each of 3 views one third and is null if any camera has no GT. RMSE values are averaged after per-frame square root, never relabelled pooled RMSE.',
        'initial_frame': 'Point Map frame0 is a predicted target; report all9, initial, and future8 separately',
        'paper': 'https://proceedings.neurips.cc/paper_files/paper/2014/file/91c56ce4a249fae5419b90cba831e303-Paper.pdf',
    }


def evaluate_pointmap(pred_normalized, source_xyz_m, valid, contract, *,
                      epsilon_m=1e-6, episode_index=None, start_frame=None):
    """Score one [3,T,384,320] window against raw GT, without mutating inputs.

For generation T=9, frame0 belongs to the predicted Point Map stream and is
reported separately from frames1:9. The matching source loader supplies all GT;
decoded normalized GT cannot reconstruct clipping loss and is not accepted as
a substitute by this interface.
"""
    contract = validate_pointmap_contract(contract)
    camera_names=tuple(contract['cameras'])
    p, gt, mask = _array(pred_normalized), _array(source_xyz_m), _array(valid)
    if (p.ndim != 4 or p.shape[0] != 3 or p.shape[-2:] != (384, 320) or p.shape[1] < 1
            or p.shape[1] > 9 or gt.shape != p.shape or mask.shape != p.shape[1:]
            or mask.dtype != np.bool_ or not np.issubdtype(p.dtype, np.floating)
            or not np.issubdtype(gt.dtype, np.floating)):
        raise ValueError('Expected matching float [3,T,384,320], T=1..9, and bool [T,384,320]')
    if not math.isfinite(epsilon_m) or epsilon_m <= 0:
        raise ValueError('epsilon_m must be finite and positive')
    near, far = contract['valid_depth_m_exclusive']
    if not np.isfinite(gt[:, mask]).all() or ((gt[2, mask] <= near) | (gt[2, mask] >= far)).any():
        raise ValueError('GT source mask is inconsistent with domain depth validity')
    low, high = domain_arrays(contract)
    representable = mask & ((gt >= low[:, None]) & (gt <= high[:, None])).all(axis=0)
    with np.errstate(over='ignore', invalid='ignore'):
        xyz = decode_normalized_xyz(p.transpose(1, 0, 2, 3), contract).transpose(1, 0, 2, 3)
    rejected = not np.isfinite(p).all() or not np.isfinite(xyz).all()
    frames = []
    for t in range(p.shape[1]):
        cameras = {}
        for camera, (ys, xs) in zip(camera_names, SLICES):
            cameras[camera] = {domain: depth_xyz_metrics(xyz[:, t, ys, xs], gt[:, t, ys, xs],
                m[t, ys, xs], epsilon_m=epsilon_m, reject_window=rejected)
                for domain, m in zip(DOMAINS, (representable, mask))}
        frames.append({'frame_index': t, 'source_offset': contract['video_offsets'][t], 'cameras': cameras})
    scopes = {}
    for scope, indices in (('all_frames', range(len(frames))), ('initial_frame', (0,)),
                           ('future_frames', range(1, len(frames)))):
        scopes[scope] = {domain: {camera: _average(frames[t]['cameras'][camera][domain] for t in indices)
                                 for camera in camera_names} for domain in DOMAINS}
    return {'schema': SCHEMA, 'protocol': pointmap_metric_protocol(contract, epsilon_m),
            'episode_index': episode_index, 'start_frame': start_frame,
            'status': 'REJECTED_NONFINITE_WINDOW' if rejected else 'COMPLETE',
            'window_failed': bool(rejected), 'num_frames': len(frames),
            'source_valid_pixels': int(mask.sum()), 'source_invalid_pixels': int((~mask).sum()),
            'clipped_valid_pixels': int((mask & ~representable).sum()),
            'clipped_valid_fraction': float((mask & ~representable).sum() / mask.sum()) if mask.any() else None,
            'normalized_out_of_range_fraction': float((np.abs(p) > 1).mean()),
            'frames': frames, 'scopes': scopes}


def aggregate_pointmap_windows(windows):
    """Aggregate distinct identified windows equally within each episode."""
    windows = list(windows)
    if not windows:
        raise ValueError('No Point Map windows to aggregate')
    groups, seen = defaultdict(list), set()
    protocol = windows[0]['protocol']
    camera_names=tuple(protocol['domain_contract']['cameras'])
    for row in windows:
        key = row.get('episode_index'), row.get('start_frame')
        if (row.get('schema') != SCHEMA or row['protocol'] != protocol or None in key
                or key in seen):
            raise ValueError('Need unique episode/frame windows with one exact Point Map protocol')
        seen.add(key)
        groups[key[0]].append(row)
    episodes = []
    for episode, rows in sorted(groups.items()):
        scopes = {scope: {domain: {camera: _average(r['scopes'][scope][domain][camera] for r in rows)
                                  for camera in camera_names} for domain in DOMAINS}
                  for scope in windows[0]['scopes']}
        episodes.append({'episode_index': episode, 'num_windows': len(rows), 'scopes': scopes})
    summary = {}
    for scope in windows[0]['scopes']:
        summary[scope] = {}
        for domain in DOMAINS:
            cameras = {camera: _average(e['scopes'][scope][domain][camera] for e in episodes) for camera in camera_names}
            macro = _average(cameras.values())
            macro['complete_camera_coverage'] = all(c['gt_valid_pixels'] > 0 for c in cameras.values())
            if not macro['complete_camera_coverage']:
                macro['metrics'] = {k: None for k in METRICS}
            summary[scope][domain] = {'cameras': cameras, 'camera_macro': macro}
    return {'schema': SCHEMA, 'protocol': protocol, 'num_windows': len(windows),
            'num_episodes': len(episodes), 'failed_window_count': sum(w['window_failed'] for w in windows),
            'failed_window_fraction': sum(w['window_failed'] for w in windows) / len(windows),
            'episodes': episodes, 'summary': summary}
