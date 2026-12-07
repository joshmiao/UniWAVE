#!/usr/bin/env python3
"""Audit every corrected RoboDojo depth episode and publish a resumable index.

Full EEF arrays are compared against canonical v3.0 rows after float32 casting.
Depth bytes are probed at first/middle/last frames; the multi-TB depth corpus is
bound by path/size/mtime plus these probes, not claimed to be fully byte-hashed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

import h5py
import numpy as np
import pyarrow.parquet as pq

CODE = Path(__file__).resolve().resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from uniwave.representation.pointmap_geometry import CAMERAS, SOURCE_SHAPE

PUBLIC = Path('datasets')
OWNED = Path('artifacts')
SCHEMA = 'uniwave-v2-pointmap-source-index-v1'
FIX = 'shift_drop_first_drop_last+rgb_jpeg'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.partial.' + uuid.uuid4().hex)
    with temporary.open('x') as out:
        json.dump(value, out, sort_keys=True, indent=2)
        out.write('\n'); out.flush(); os.fsync(out.fileno())
    os.replace(temporary, path)


def stat_identity(path):
    value = path.stat()
    return {'bytes': value.st_size, 'mtime_ns': value.st_mtime_ns}


def audit_episode(job):
    episode, path, expected_action, expected_state, output, metadata_sha, raw_path = job
    path, output = Path(path), Path(output)
    raw_path = Path(raw_path) if raw_path else None
    raw_snapshot = stat_identity(raw_path) if raw_path else None
    snapshot = stat_identity(path)
    receipt = output / f'episode-{episode["episode_index"]:06d}.json'
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if (old.get('source_path') == str(path) and old.get('source_stat') == snapshot
                and old.get('metadata_sha256') == metadata_sha
                and old.get('raw_rgb_source_path') == (str(raw_path) if raw_path else None)
                and old.get('raw_rgb_source_stat') == raw_snapshot):
            return old
    length = int(episode['length'])
    with h5py.File(path, 'r') as h:
        if h.attrs.get('fix_obs_shift_rgb') != FIX:
            raise ValueError(f'{path}: corrected frame alignment attribute missing')
        instruction = h['instruction'][()].decode()
        if instruction != episode['tasks'][0] or int(h['additional_info/frequency'][()]) != 25:
            raise ValueError(f'{path}: task/frequency mapping mismatch')
        numeric = {}
        for label, expected in (('action', expected_action), ('state', expected_state)):
            value = np.concatenate([h[f'{label}/{side}_{field}'][:] for side in ('left', 'right')
                                    for field in ('ee_poses', 'ee_joint_states')], axis=1).astype(np.float32)
            if not np.array_equal(value, expected):
                raise ValueError(f'{path}: full {label} EEF arrays differ from canonical v3.0')
            numeric[label] = hashlib.sha256(value.tobytes()).hexdigest()
        intrinsics, probes, rgb_checks = {}, {}, {}
        for camera in CAMERAS:
            g = h['vision/' + camera]
            depth = g['approximate_depths']
            if depth.shape != (length, *SOURCE_SHAPE) or depth.dtype != np.uint16:
                raise ValueError(f'{path}: bad {camera} depth shape/dtype')
            if g['colors'].shape[0] != length or g['extrinsic_matrix'].shape != (length, 4, 4):
                raise ValueError(f'{path}: bad {camera} temporal alignment')
            k = np.asarray(g['intrinsic_matrix'][:], np.float64)
            if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
                    or not np.array_equal(k[2], [0, 0, 1]) or k[0, 1] != 0 or k[1, 0] != 0):
                raise ValueError(f'{path}: invalid {camera} K')
            intrinsics[camera] = k.tolist()
            indices = sorted(set((0, length // 2, length - 1)))
            frames = depth[indices]
            probes[camera] = {'indices': indices, 'sha256': hashlib.sha256(frames.tobytes()).hexdigest(),
                              'zero_pixels': int((frames == 0).sum()),
                              'saturated_pixels': int((frames == 65535).sum()),
                              'pixels': int(frames.size)}
        if raw_path:
            with h5py.File(raw_path, 'r') as raw:
                if (raw.attrs.get('fix_obs_shift_rgb') != FIX
                        or raw['instruction'][()].decode() != instruction
                        or int(raw['additional_info/frequency'][()]) != 25):
                    raise ValueError(f'{raw_path}: corrected raw RGB contract mismatch')
                # The depth source also preserves cam_third_view RGB; the raw
                # EEF/video source and the PM model share these three cameras.
                for camera in CAMERAS:
                    images = h[f'vision/{camera}/colors']
                    reference = raw[f'vision/{camera}/colors']
                    indices = sorted(set((0, length // 2, length - 1)))
                    if len(images) != length or len(reference) != length or any(
                            images[t] != reference[t] for t in indices):
                        raise ValueError(f'{path}: {camera} RGB probes differ from corrected raw source')
                    rgb_checks[camera] = {'indices': indices, 'jpeg_bytes_equal': True}
    if stat_identity(path) != snapshot:
        raise ValueError(f'Source changed during audit: {path}')
    if raw_path and stat_identity(raw_path) != raw_snapshot:
        raise ValueError(f'Raw RGB source changed during audit: {raw_path}')
    value = {'episode_index': episode['episode_index'], 'length': length, 'task': instruction,
             'source_path': str(path), 'source_stat': snapshot, 'fix_obs_shift_rgb': FIX,
             'intrinsics': intrinsics, 'numeric_sha256': numeric, 'depth_probes': probes,
             'metadata_sha256': metadata_sha}
    if raw_path:
        value.update(raw_rgb_source_path=str(raw_path), raw_rgb_source_stat=raw_snapshot,
                     raw_rgb_alignment_probes=rgb_checks)
    atomic_json(receipt, value)
    return value


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--depth-root', type=Path, required=True)
    p.add_argument('--raw-root', type=Path, help='Corrected raw RoboDojo tree for same-index RGB JPEG probes')
    p.add_argument('--expected-episodes', type=int)
    p.add_argument('--require-owned-sources', type=Path)
    p.add_argument('--source-identity', type=Path,
                   help='Published canonical source identity, validated by the shared dataset identity checker')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    if args.workers < 1 or (args.expected_episodes is not None and args.expected_episodes < 1):
        p.error('workers and expected-episodes must be positive')
    args.dataset_root = args.dataset_root.resolve()
    args.depth_root = args.depth_root.resolve()
    args.raw_root = args.raw_root.resolve() if args.raw_root else None
    if args.require_owned_sources:
        owned_root = args.require_owned_sources.resolve()
        if not args.raw_root or any(not root.is_relative_to(owned_root)
                                   for root in (args.dataset_root, args.depth_root, args.raw_root)):
            raise ValueError('Repaired Point Map audit requires owned canonical, depth and raw RGB roots')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    receipts = output / 'episodes'; receipts.mkdir(exist_ok=True)
    info = json.loads((args.dataset_root / 'meta/info.json').read_text())
    ep_paths = sorted((args.dataset_root / 'meta/episodes').rglob('*.parquet'))
    episodes = [e for path in ep_paths for e in pq.read_table(path).to_pylist()]
    episodes.sort(key=lambda x: x['episode_index'])
    paths = sorted(args.depth_root.glob('*/arx_x5/data/episode_*.hdf5'))
    if len(paths) != len(episodes) or len(episodes) != info['total_episodes']:
        raise ValueError('Depth and canonical episode counts differ')
    if (info.get('codebase_version') != 'v3.0' or info.get('fps') != 25
            or [e['episode_index'] for e in episodes] != list(range(len(episodes)))
            or (args.expected_episodes is not None and len(episodes) != args.expected_episodes)):
        raise ValueError('Expected all canonical v3.0 episodes in contiguous order at 25 Hz')
    if args.expected_episodes is not None:
        end = 0
        for e in episodes:
            if e['dataset_from_index'] != end or e['dataset_to_index'] - end != e['length']:
                raise ValueError('Canonical episode numeric row coverage is inconsistent')
            end = e['dataset_to_index']
            for camera in ('cam_high', 'cam_left_wrist', 'cam_right_wrist'):
                key = 'videos/observation.images.' + camera
                if abs((e[key + '/to_timestamp'] - e[key + '/from_timestamp']) * 25 - e['length']) > 1e-4:
                    raise ValueError('Repaired canonical metadata still has an inconsistent video boundary')
        if end != info['total_frames']:
            raise ValueError('Canonical frame count does not match episode coverage')
    metadata_identity = {str(path.relative_to(args.dataset_root)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in [args.dataset_root / 'meta/info.json', args.dataset_root / 'meta/tasks.parquet', *ep_paths]}
    published_numeric_hashes = None
    if args.source_identity:
        from uniwave.data.robodojo.dataset import source_identity
        published_numeric_hashes = source_identity(args.dataset_root, metadata_identity,
                                                   args.source_identity)['source_parquet_sha256']
    numeric_tables, numeric_hashes = {}, {}
    for path in sorted((args.dataset_root / 'data').rglob('*.parquet')):
        t = pq.read_table(path, columns=['index', 'action', 'observation.state'])
        first = int(t['index'][0].as_py())
        numeric_tables[str(path)] = (first, np.asarray(t['action'].combine_chunks().values).reshape(-1, 16),
                                    np.asarray(t['observation.state'].combine_chunks().values).reshape(-1, 16))
        relative = str(path.relative_to(args.dataset_root))
        numeric_hashes[relative] = (published_numeric_hashes[relative] if published_numeric_hashes is not None
                                    else hashlib.sha256(path.read_bytes()).hexdigest())
    metadata_sha = digest({'metadata': metadata_identity, 'numeric': numeric_hashes})
    def jobs():
        for e, path in zip(episodes, paths):
            tablepath = args.dataset_root / info['data_path'].format(chunk_index=e['data/chunk_index'], file_index=e['data/file_index'])
            first, action, state = numeric_tables[str(tablepath)]
            start = e['dataset_from_index'] - first
            raw_path = args.raw_root / path.relative_to(args.depth_root) if args.raw_root else None
            if args.require_owned_sources and any(not q.resolve().is_relative_to(owned_root)
                                                  for q in (path, raw_path)):
                raise ValueError('Repaired Point Map source resolves outside owned storage')
            yield (e, str(path), action[start:start + e['length']], state[start:start + e['length']],
                   str(receipts), metadata_sha, str(raw_path) if raw_path else None)
    started = time.monotonic(); records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for record in pool.map(audit_episode, jobs(), chunksize=1):
            records.append(record)
            if len(records) % 100 == 0:
                print(json.dumps({'audited': len(records), 'total': len(episodes), 'seconds': time.monotonic() - started}), flush=True)
    identity = {'schema': SCHEMA, 'dataset_root': str(args.dataset_root.resolve()),
                'depth_root': str(args.depth_root.resolve()), 'metadata_identity': metadata_identity,
                'numeric_identity': numeric_hashes, 'episodes': records,
                'depth_identity_policy': 'file_size_mtime_ns_plus_first_middle_last_frame_sha256',
                'canonical_eef_alignment': 'all_action_and_state_rows_float32_exact',
                'rgb_alignment': ('all_episodes_same_index_raw_depth_jpeg_first_middle_last_exact'
                                  if args.raw_root else 'corrected_source_attribute_only')}
    if args.raw_root:
        identity['raw_rgb_root'] = str(args.raw_root)
    value = {**identity, 'complete': True, 'source_fingerprint': digest(identity)}
    atomic_json(output / 'index.json', value)
    print(json.dumps({'complete': True, 'episodes': len(records), 'source_fingerprint': value['source_fingerprint'],
                      'output': str(output / 'index.json'), 'seconds': time.monotonic() - started}), flush=True)


if __name__ == '__main__':
    main()
