"""Prepare all-command CNN inputs and frozen Wan VAE RGB reconstruction shards.

This is an action-only codec dataset. Every episode and every original command is
covered; it deliberately permits the last L-32 window without a future RGB/state.
Workers are independent by shard ordinal, so no distributed framework is needed.
"""
from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _Path
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
_path_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "src"))

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from uniwave.representation.action_codec import ActionImageCodec, action_metrics
from uniwave.representation.configuration import configuration
from uniwave.representation.action_timing import ActionTiming
from uniwave.data.latent_cache import publish_json, sync_directory

D = Path('artifacts')
DEFAULT_SOURCE = 'datasets/robodojo'
DEFAULT_VAE = str(Path(os.environ.get('UNIWAVE_MODEL_ROOT', 'models')) / 'DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors')
SAMPLE_SHAPE = [8, 3, 384, 320]


def inspect_reconstruction_shard(root, receipt):
    """Pixel cache identity/header contract; no redundant full-file hash pass.

    This differs from the training latent-cache receipt schema. Keep its checks
    local rather than weakening the latent loader or inventing a checksum.
    """
    name = receipt['path']; path = Path(root)/name
    if Path(name).name != name or path.is_symlink():
        raise ValueError('invalid reconstruction shard path')
    stat = path.stat(); shape = [receipt['stop']-receipt['start'], *SAMPLE_SHAPE]
    if (stat.st_size != receipt['bytes'] or stat.st_mtime_ns != receipt['mtime_ns']
            or stat.st_ctime_ns != receipt['ctime_ns'] or receipt['shape'] != shape or shape[0] <= 0):
        raise ValueError('reconstruction shard changed or has a wrong shape')
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    if (not isinstance(array, np.memmap) or list(array.shape) != shape or array.dtype != np.uint16
            or not array.flags.c_contiguous or array.offset+array.nbytes != stat.st_size):
        raise ValueError('reconstruction NPY header/payload length mismatch')
    return array


def signature(path):
    path = Path(path).resolve(); stat = path.stat()
    return {'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}


def load_numerics(source):
    if Path(source).suffix == ".json":
        from scripts.representation.cnn_source_provider import numeric_episodes
        return numeric_episodes(source)
    return load_eef_parquet(source)

def load_eef_parquet(source):
    """Only ~240 MB of action/state columns; no video or raw HDF5 reads."""
    parts = {}
    for path in sorted((Path(source) / 'data').glob('*/*.parquet')):
        table = pq.read_table(path, columns=['episode_index', 'frame_index', 'task_index', 'action', 'observation.state'])
        ep = table['episode_index'].to_numpy(); frame = table['frame_index'].to_numpy()
        task = table['task_index'].to_numpy()
        action = table['action'].combine_chunks().values.to_numpy().reshape(-1, 16)
        state = table['observation.state'].combine_chunks().values.to_numpy().reshape(-1, 16)
        for eid in np.unique(ep):
            selected = ep == eid
            parts.setdefault(int(eid), []).append((frame[selected], action[selected].copy(), state[selected].copy(), task[selected]))
    data = {}
    for eid, segments in parts.items():
        arrays = [np.concatenate([row[i] for row in segments]) for i in range(4)]
        order = np.argsort(arrays[0]); frame, action, state, tasks = [a[order] for a in arrays]
        if not np.array_equal(frame, np.arange(len(frame))) or len(set(map(int, tasks))) != 1:
            raise ValueError(f'episode {eid}: discontinuous frame IDs or multiple tasks')
        if not np.isfinite(action).all() or not np.isfinite(state).all():
            raise ValueError(f'episode {eid}: nonfinite actions/state')
        data[eid] = {'action': torch.from_numpy(action), 'state': torch.from_numpy(state), 'task': int(tasks[0])}
    return data


def command_starts(length, horizon=32):
    if length < horizon:
        raise ValueError('short episode cannot be silently excluded or padded')
    starts = sorted(set([*range(0, length-horizon+1, horizon), length-horizon]))
    end = 0
    for start in starts:
        if start > end:
            raise ValueError('command coverage gap')
        end = max(end, start+horizon)
    if starts[0] != 0 or end != length:
        raise ValueError('incomplete command coverage')
    return starts


def plan_digest(plan):
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def prepare(args):
    if Path(args.source).suffix == ".json":
        from scripts.representation.cnn_source_provider import require_geometry
        require_geometry(args.configuration, args.sigma, args.source)
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'plan.json').exists():
        raise ValueError('plan already exists; reuse it explicitly instead of overwriting')
    if Path(args.source).suffix == '.json':
        from scripts.representation.cnn_source_provider import prepare_numeric_metadata
        data = prepare_numeric_metadata(args.source)
    else:
        data = load_numerics(args.source)
    if len(data) != args.expected_episodes:
        raise ValueError(f'expected {args.expected_episodes} episodes, found {len(data)}')
    windows, episodes = [], []
    for eid, values in sorted(data.items()):
        length = len(values['action']); starts = command_starts(length)
        windows.extend([[eid, start] for start in starts])
        episodes.append({'episode': eid, 'task': values['task'], 'commands': length, 'windows': len(starts),
                         'unique_commands_covered': length, 'command_occurrences': len(starts)*32})
    if Path(args.source).suffix == '.json':
        from scripts.representation.cnn_source_provider import bound_codec, source_signatures
        codec, timing = bound_codec(args.source)
        files = source_signatures(args.source)
    else:
        codec, timing = configuration(args.configuration,sigma_pixels=args.sigma)
        files = [signature(p) for p in sorted((Path(args.source)/'data').glob('*/*.parquet'))]
    renderer_override=getattr(args,'renderer',None)
    if renderer_override:
        from uniwave.representation.action_synthetic import codec_from_metadata
        declared=codec_from_metadata(json.loads(Path(renderer_override).read_text()))
        if Path(args.source).suffix=='.json' and json.loads(json.dumps(declared.metadata()))!=json.loads(json.dumps(codec.metadata())):raise ValueError('source and explicit renderer disagree')
        codec=declared;timing=ActionTiming(32,4//codec.pack_size);files.append(signature(renderer_override))
    plan = {'schema': 'uniwave-cnn-all-commands-v1', 'source': str(Path(args.source).resolve()),
            'source_files': files,
            'codec': codec.metadata(), 'configuration':{'O4':'ortho_pack4'}.get(args.configuration,args.configuration), 'action_keyframe_stride':timing.stride, 'vae': signature(args.vae), 'episodes': episodes, 'windows': windows,
            'horizon': 32, 'raw_frames': 9, 'latent_frames': 3, 'sample_shape': SAMPLE_SHAPE,
            'images': 'BF16 actual frozen VAE decoded future frames in [-1,1], initial excluded',
            'labels': 'initial observation.state[start]; future action[start:start+32], not future state',
            'split': 'all episodes and all command records train; no real holdout',
            'shard_windows': args.shard_windows, 'window_count': len(windows),
            'encoding_workers': args.workers,
            'unique_commands': sum(e['commands'] for e in episodes), 'command_occurrences': len(windows)*32,
            'patch_count': len(windows)*48*codec.pack_size, 'dtype': 'bfloat16_uint16'}
    if renderer_override:plan['renderer_override']=signature(renderer_override)
    from scripts.representation.cnn_source_provider import kind as json_source_kind
    if Path(args.source).suffix == '.json' and json_source_kind(args.source)=='synthetic':
        plan['source_kind']='synthetic';plan['split']='synthetic CNN inversion only; explicit train or diagnostic corpus, never Policy training'
    if Path(args.source).suffix == '.json' and json_source_kind(args.source)=='robotwin':
        from scripts.representation.robotwin_cnn_source import inventory
        binding, source_inventory = inventory(args.source)
        plan['dataset_root'] = source_inventory['dataset_root']
        plan['source_identity'] = binding['source_identity']
        source_root = Path(plan['dataset_root'])
        source_info = json.loads((source_root/'meta/info.json').read_text())
        task_map = json.loads((source_root/'task_episode_map.json').read_text())
        plan['source_population'] = {'numeric_files': len(source_inventory['episodes']), 'videos': source_info['total_videos'], 'tasks': len(task_map['tasks'])}
    if args.action_latent_cache:
        from scripts.representation.cnn_action_latent_source import complete_action_latents
        complete_action_latents(args.source, args.action_latent_cache, args.vae,
            codec_metadata=plan['codec'], source_identity=args.source_identity,
            expected_episodes=args.expected_episodes)
        if args.source_identity:
            plan['action_source_identity'] = signature(args.source_identity)
            plan['source_files'].append(plan['action_source_identity'])
        plan['action_latent_cache'] = str(Path(args.action_latent_cache).resolve())
        plan['action_latent_manifest'] = signature(Path(args.action_latent_cache)/'manifest.json')
    plan['command_overlap_occurrences'] = plan['command_occurrences'] - plan['unique_commands']
    publish_json(root/'plan.json', plan)
    (root/'shards').mkdir(); (root/'receipts').mkdir()
    print(json.dumps({k: plan[k] for k in ('window_count', 'unique_commands', 'command_occurrences', 'patch_count')}), flush=True)


def read_plan(root):
    root = Path(root).resolve()
    plan = json.loads((root/'plan.json').read_text())
    if plan['schema'] != 'uniwave-cnn-all-commands-v1' or plan['sample_shape'] != SAMPLE_SHAPE:
        raise ValueError('unsupported CNN input plan')
    if [signature(row['path']) for row in plan['source_files']] != plan['source_files']:
        raise ValueError('numeric source changed after planning')
    if signature(plan['vae']['path']) != plan['vae']:
        raise ValueError('VAE changed after planning')
    if Path(plan['source']).suffix == '.json':
        from scripts.representation.cnn_source_provider import bound_codec, require_geometry
        require_geometry(plan['configuration'], plan['codec']['sigma_pixels'],plan['source'])
        codec, timing = bound_codec(plan['source'])
    else:
        codec, timing = configuration(plan.get('configuration','O4'),sigma_pixels=plan['codec']['sigma_pixels'])
    if plan.get('renderer_override'):
        from uniwave.representation.action_synthetic import codec_from_metadata
        codec=codec_from_metadata(json.loads(Path(plan['renderer_override']['path']).read_text()))
    if json.loads(json.dumps(codec.metadata())) != plan['codec']:
        raise ValueError('renderer geometry changed after planning')
    if plan.get('action_latent_cache') and signature(Path(plan['action_latent_cache'])/'manifest.json') != plan['action_latent_manifest']:
        raise ValueError('Bound complete Action manifest changed')
    return root, plan, codec


def verify_receipt(root, plan, ordinal, *, expected_plan_digest=None):
    receipt = json.loads((root/'receipts'/f'{ordinal:06d}.json').read_text())
    start = ordinal*plan['shard_windows']; stop = min(start+plan['shard_windows'], len(plan['windows']))
    if (receipt['start'], receipt['stop'], receipt['plan_digest']) != (start, stop, plan_digest(plan) if expected_plan_digest is None else expected_plan_digest):
        raise ValueError('CNN shard recipe/range mismatch')
    inspect_reconstruction_shard(root/'shards', receipt)
    return receipt


def encode(args):
    root, plan, codec = read_plan(args.cache)
    if not 0 <= args.rank < args.world_size:
        raise ValueError('rank must be within world size')
    if args.world_size != plan['encoding_workers']:
        raise ValueError('worker count must match the prepared nonoverlapping shard partition')
    # Rank lock is retained for this process; no concurrent writer shares an ordinal.
    with (root/f'rank_{args.rank:02d}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = load_numerics(plan['source'])
        latent_source = None
        if plan.get('action_latent_cache'):
            from scripts.representation.cnn_action_latent_source import complete_action_latents
            latent_source, latent_offsets = complete_action_latents(plan['source'], plan['action_latent_cache'], plan['vae']['path'],
                codec_metadata=plan['codec'],
                source_identity=plan.get('action_source_identity', {}).get('path'),
                expected_episodes=len(plan['episodes']))
        from fastwam.models.wan22.helpers.loader import _load_registered_model
        vae = _load_registered_model(plan['vae']['path'], 'wan_video_vae', torch_dtype=torch.bfloat16,
            device='cuda', model_kwargs_override={'encode_batch_size': 1}).eval().requires_grad_(False)
        begun = time.monotonic(); processed = 0; done = []
        shard_count = (len(plan['windows'])+plan['shard_windows']-1)//plan['shard_windows']
        for ordinal in range(args.rank, shard_count, args.world_size):
            if (root/'receipts'/f'{ordinal:06d}.json').exists():
                verify_receipt(root, plan, ordinal); done.append(ordinal); continue
            start = ordinal*plan['shard_windows']; stop = min(start+plan['shard_windows'], len(plan['windows']))
            final = root/'shards'/f'{ordinal:06d}.npy'; temporary = final.with_suffix('.partial.npy')
            if final.exists() or temporary.exists():
                raise ValueError(f'unpublished shard requires explicit recovery review: {final}')
            array = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint16, shape=(stop-start, *SAMPLE_SHAPE))
            first_check = None
            with torch.no_grad():
                for index in range(start, stop):
                    eid, offset = plan['windows'][index]; episode = data[eid]
                    target = episode['action'][offset:offset+32][None].cuda()
                    initial = episode['state'][offset][None].cuda()
                    timing=ActionTiming(32,plan.get('action_keyframe_stride',1))
                    if latent_source is None:
                        raw = codec.encode_video(initial, timing.select_keyframes(target))
                        z = vae.encode(raw.bfloat16(), device='cuda')
                    else:
                        z = latent_source[latent_offsets[eid]+offset][None].cuda()
                    image = vae.model.decode(z, vae.scale).clamp(-1, 1)
                    if list(z.shape) != [1, 48, 3, 24, 20] or not bool(torch.isfinite(image).all()):
                        raise ValueError('unexpected VAE shape/nonfinite reconstruction')
                    future = image[0, :, 1:].movedim(0, 1).to(torch.bfloat16).contiguous().cpu()
                    if not torch.equal(future.float(), image[0, :, 1:].movedim(0, 1).float().cpu()):
                        raise ValueError('BF16 cache would change native VAE decoded pixels')
                    array[index-start] = future.view(torch.uint16).numpy()
                    if first_check is None:
                        sparse = codec.decode_video(image.float())
                        pred = timing.expand(sparse, initial)
                        first_check = {'window': [eid, offset], 'latent_shape': list(z.shape),
                                       'rule_eef': action_metrics(pred, target), 'same_bf16_pixels': True}
            array.flush(); del array
            with temporary.open('rb') as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, final); sync_directory(final.parent)
            stat = final.stat()
            receipt = {'path': final.name, 'start': start, 'stop': stop, 'shape': [stop-start, *SAMPLE_SHAPE],
                'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'ctime_ns': stat.st_ctime_ns,
                'plan_digest': plan_digest(plan), 'rank': args.rank, 'first_window_check': first_check}
            publish_json(root/'receipts'/f'{ordinal:06d}.json', receipt)
            verify_receipt(root, plan, ordinal); done.append(ordinal); processed += 1
            print(json.dumps({'rank': args.rank, 'shard': ordinal, 'windows_new': processed*plan['shard_windows'],
                              'seconds': time.monotonic()-begun}), flush=True)
            if args.maximum_shards and processed >= args.maximum_shards:
                break
        publish_json(root/f'rank_{args.rank:02d}_status.json', {'rank': args.rank, 'world_size': args.world_size,
            'limited_gate': bool(args.maximum_shards), 'ordinals_checked_or_encoded': done,
            'seconds': time.monotonic()-begun, 'plan_digest': plan_digest(plan)})


def finalize(args):
    root, plan, codec = read_plan(args.cache)
    expected_plan_digest = plan_digest(plan)
    shards = [verify_receipt(root, plan, i, expected_plan_digest=expected_plan_digest) for i in range((len(plan['windows'])+plan['shard_windows']-1)//plan['shard_windows'])]
    if sum(s['stop']-s['start'] for s in shards) != plan['window_count']:
        raise ValueError('incomplete all-command coverage')
    publish_json(root/'manifest.json', {'schema': plan['schema'], 'complete': True, 'plan_digest': expected_plan_digest,
        'window_count': plan['window_count'], 'sample_shape': SAMPLE_SHAPE, 'dtype': plan['dtype'],
        'episodes': len(plan['episodes']), 'unique_commands': plan['unique_commands'],
        'command_occurrences': plan['command_occurrences'], 'patch_count': plan['patch_count'],
        'bytes': sum(s['bytes'] for s in shards), 'shards': shards})
    print(json.dumps({'status': 'COMPLETE', 'shards': len(shards), 'windows': plan['window_count']}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='mode', required=True)
    a = sub.add_parser('prepare'); a.add_argument('--source', required=True); a.add_argument('--output', required=True)
    a.add_argument('--vae', default=DEFAULT_VAE); a.add_argument('--sigma', type=float, default=3)
    a.add_argument('--expected-episodes', type=int, default=3500); a.add_argument('--shard-windows', type=int, default=96)
    a.add_argument('--configuration',choices=['synthetic_ortho_pack4','ortho_pack4','O4'],default='O4')
    a.add_argument('--renderer',help='Explicit versioned ActionImageConfig JSON; binds new representation/cache identity')
    a.add_argument('--workers', type=int, default=8)
    a.add_argument('--source-identity', help='Explicit Dojo source identity for strict complete Action reuse')
    a.add_argument('--action-latent-cache', help='Complete exact Action stream only; no unfinished shard reads')
    b = sub.add_parser('encode'); b.add_argument('--cache', required=True); b.add_argument('--rank', type=int, default=0)
    b.add_argument('--world-size', type=int, default=1); b.add_argument('--maximum-shards', type=int, default=0)
    c = sub.add_parser('finalize'); c.add_argument('--cache', required=True)
    args = p.parse_args(); torch.set_num_threads(4)
    {'prepare': prepare, 'encode': encode, 'finalize': finalize}[args.mode](args)


if __name__ == '__main__':
    main()
