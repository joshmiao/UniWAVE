#!/usr/bin/env python3
"""Resumable independent RGB/action Wan VAE shards; text uses precompute_text_embeds.py."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().resolve().parents[2] / 'src'))
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from uniwave.data.robodojo.dataset import SOURCE_ROOT, DATA_ROOT, TEXT_CACHE, PROMPT, RoboDojoActionImageDataset, RoboDojoEncodingDataset, read_metadata, owned_output, file_sha256, digest_json, source_identity, TAIL_POLICY
from uniwave.data.latent_cache import stream_contract, inspect_shard, make_encoding_loader, publish_json, sync_directory, cached_file_digest

BASE = Path(os.environ.get('UNIWAVE_MODEL_ROOT', 'models'))
VAE = BASE / 'DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors'


def read_renderer_config(value):
    path = Path(value)
    return json.loads(path.read_text() if not value.lstrip().startswith('{') and path.is_file() else value)


def build_dataset(args):
    if args.window_observation_config:
        recipe = json.loads(Path(args.window_observation_config).read_text())
        if recipe.get('schema') == 'uniwave-dojo-window-hue-v1':
            from uniwave.data.robodojo.robodojo_hue import build_encoding_dataset
            return build_encoding_dataset(args)
    if getattr(args, 'robotwin_appearance_config', None):
        recipe=json.loads(Path(args.robotwin_appearance_config).read_text())
        if recipe.get('schema') == 'uniwave-robotwin-window-appearance-v4-rand-geometry-v1':
            from uniwave.data.augmentation.robotwin_rand_geometry import build_encoding_dataset
        else:
            from uniwave.data.augmentation.robotwin_appearance import build_encoding_dataset
        return build_encoding_dataset(args)
    if args.window_memory:
        if not args.window_observation_config or args.stream != "rgb" or args.horizon != 0 or args.dataset_format != "robodojo-v3":
            raise ValueError("Memory requires Dojo RGB, explicit window recipe and horizon0")
        import copy
        from uniwave.data.augmentation.window_observation import build_encoding_dataset
        from uniwave.data.robodojo.window_memory import RoboDojoWindowMemoryEncodingDataset
        future_args=copy.copy(args);future_args.horizon=32
        return RoboDojoWindowMemoryEncodingDataset(build_encoding_dataset(future_args))
    if args.window_observation_config:
        from uniwave.data.augmentation.window_observation import build_encoding_dataset
        return build_encoding_dataset(args)
    if args.rgb_window_color_config and (
        args.stream != 'rgb' or args.rgb_color_config
    ):
        raise ValueError('Explicit window color requires RGB-only and no legacy color recipe')
    if args.robotwin_spatial_recipe and (args.dataset_format != 'lerobot-v21' or args.stream not in ('rgb', 'pointmap')):
        raise ValueError('RoboTwin spatial recipe requires RGB or PM LeRobot stream')
    if args.rgb_color_config and (args.dataset_format != 'robodojo-v3' or args.stream != 'rgb'):
        raise ValueError('Offline Dojo color recipe requires robodojo-v3 RGB-only encoding')
    if args.dataset_format == 'lerobot-v21':
        from uniwave.data.robotwin.robotwin_streams import RoboTwinStreamDataset
        if args.split != 'all' or args.horizon != 32 or args.ratio != 4 or not args.source_identity:
            raise ValueError('LeRobot source requires all split, 32/4 timing and explicit identity')
        if args.stream == 'action':
            from uniwave.data.robotwin.robotwin_action_targets import RoboTwinActionStreamDataset
            dataset=RoboTwinActionStreamDataset(args.dataset_root,args.source_identity,args.action_target_protocol,args.renderer_config,max_samples=args.max_samples,sample_stride=args.sample_stride,tail_policy=args.tail_policy)
            if args.expected_episodes and len(dataset.episode_ids)!=args.expected_episodes:raise ValueError('Explicit episode count differs')
            return dataset
        domain = json.loads(args.pointmap_contract.read_text()) if args.pointmap_contract else None
        dataset_class = RoboTwinStreamDataset
        spatial_kwargs = {}
        if args.robotwin_spatial_recipe:
            from uniwave.data.augmentation.robotwin_clean_spatial import RoboTwinCleanSpatialStreamDataset
            dataset_class = RoboTwinCleanSpatialStreamDataset
            spatial_kwargs['spatial_recipe'] = json.loads(args.robotwin_spatial_recipe.read_text())
        if args.rgb_window_color_config:
            from uniwave.data.augmentation.window_rgb_color import RoboTwinWindowColorDataset, RoboTwinWindowColorSpatialDataset
            dataset_class = (RoboTwinWindowColorSpatialDataset if args.robotwin_spatial_recipe
                             else RoboTwinWindowColorDataset)
            spatial_kwargs['rgb_window_color_config'] = args.rgb_window_color_config
        dataset = dataset_class(args.dataset_root, args.source_identity, args.stream,
            variant=args.color_variant, pointmap_contract=domain, max_samples=args.max_samples, **spatial_kwargs,
            sample_stride=args.sample_stride, tail_policy=args.tail_policy)
        if args.expected_episodes and len(dataset.episode_ids) != args.expected_episodes:
            raise ValueError('Explicit expected episode count differs')
        return dataset
    dataset_class = RoboDojoActionImageDataset
    color_kwargs = {}
    if args.rgb_color_config:
        from uniwave.data.robodojo.robodojo_rgb_color import RoboDojoColorDataset
        dataset_class = RoboDojoColorDataset
        color_kwargs['rgb_color_config'] = args.rgb_color_config
    if args.rgb_window_color_config:
        from uniwave.data.augmentation.window_rgb_color import RoboDojoWindowColorDataset
        dataset_class = RoboDojoWindowColorDataset
        color_kwargs['rgb_window_color_config'] = args.rgb_window_color_config
    return dataset_class(dataset_root=args.dataset_root, split=args.split, **color_kwargs,
        val_set_proportion=args.val_set_proportion, split_seed=args.split_seed,
        boundary_policy=args.boundary_policy, expected_episodes=(3500 if args.expected_episodes is None else args.expected_episodes or None),
        horizon=args.horizon, action_video_freq_ratio=args.ratio, sample_stride=args.sample_stride,
        action_keyframe_stride=args.action_keyframe_stride, episode_ids=args.episodes,
        max_samples=args.max_samples, text_embedding_cache_dir=args.text_cache,
        require_text=False, renderer_config=args.renderer_config, rgb_frame_cache_size=args.rgb_frame_cache_size,
        source_identity_path=args.source_identity, tail_policy=args.tail_policy)


def cache_identity(args):
    if args.dataset_format == 'lerobot-v21':
        from uniwave.data.robotwin.robotwin_streams import create_identity
        output = owned_output(args.output)
        output.mkdir(parents=True, exist_ok=True)
        path = output/'source_identity.json'
        if path.exists():
            raise ValueError('Source identity already exists; reuse its explicit path')
        create_identity(args.dataset_root, path, args.stream, args.episodes)
        print(json.dumps({'source_identity':str(path)}), flush=True)
        return
    root=Path(args.dataset_root).resolve()
    _,_,_,issues,metadata=read_metadata(root)
    if issues:raise ValueError('Repair all video boundaries before publishing source identity')
    output=owned_output(args.output)
    output.mkdir(parents=True,exist_ok=True)
    path=output/'source_identity.json'
    if path.exists():
        source_identity(root,metadata,path)
    else:publish_json(path,source_identity(root,metadata))
    print(json.dumps({'source_identity':str(path),'dataset_root':str(root)}),flush=True)


def encode_shard(args, dataset, vae, device, root, start, stop, name, contract, loader):
    shape = contract['sample_shape']
    temporary = root / (name + f'.partial.{uuid.uuid4().hex}')
    array = np.lib.format.open_memmap(temporary, mode='w+', dtype='<u2', shape=(stop-start, *shape))
    digest = hashlib.sha256()
    with temporary.open('rb') as handle:
        digest.update(handle.read(array.offset))
    loader.sampler.set_range(start, stop)
    cursor = 0
    timing = {'data_wait_seconds': 0.0, 'encode_cpu_return_seconds': 0.0,
              'payload_write_seconds': 0.0, 'payload_publish_seconds': 0.0}
    previous = time.monotonic()
    keys = ('video', 'action_video') if args.stream == 'both' else (('video',) if args.stream == 'rgb' else (('pointmap_video',) if args.stream == 'pointmap' else ('action_video',)))
    try:
        with torch.inference_mode():
            for batch in loader:
                ready = time.monotonic()
                timing['data_wait_seconds'] += ready - previous
                indices = torch.as_tensor(batch['idx']).tolist()
                count = len(indices)
                if indices != list(range(start+cursor, start+cursor+count)):
                    raise ValueError('Dataset index ordering/coverage mismatch')
                streams = []
                for key in keys:
                    video = batch[key]
                    expected = (count, 3, 1+args.horizon//args.ratio, 384, 320)
                    if (tuple(video.shape) != expected or not torch.isfinite(video).all()
                            or video.min() < -1.00001 or video.max() > 1.00001):
                        raise ValueError(f'Invalid independent input clip: {key}')
                    latent = vae.encode(video.to(device, dtype=torch.bfloat16, non_blocking=True), device=device)
                    if not torch.isfinite(latent).all():
                        raise ValueError('Nonfinite VAE output')
                    streams.append(latent.cpu().bfloat16().contiguous().view(torch.uint16).numpy())
                values = np.stack(streams, axis=1) if args.stream == 'both' else streams[0]
                values = np.asarray(values, dtype='<u2', order='C')
                if values.shape != (count, *shape):
                    raise ValueError('Invalid VAE output shape')
                encoded = time.monotonic()
                # The existing latent.cpu() above completes the GPU work. No
                # extra CUDA synchronization is introduced for these wall times.
                timing['encode_cpu_return_seconds'] += encoded - ready
                digest.update(memoryview(values).cast('B'))
                array[cursor:cursor+count] = values
                cursor += count
                previous = time.monotonic()
                timing['payload_write_seconds'] += previous - encoded
        if cursor != stop-start:
            raise ValueError('Shard sample coverage mismatch')
        publishing = time.monotonic()
        array.flush()
    finally:
        del array
    with temporary.open('rb') as handle:
        os.fsync(handle.fileno())
    destination = root / name
    if destination.exists():
        raise FileExistsError(f'Unreceipted payload retained for review: {destination}')
    os.replace(temporary, destination)
    sync_directory(root)
    stat = destination.stat()
    timing['payload_publish_seconds'] = time.monotonic() - publishing
    return {'path': name, 'start': start, 'stop': stop, 'shape': [stop-start, *shape],
            'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'ctime_ns': stat.st_ctime_ns,
            'sha256': digest.hexdigest(), 'dataset_fingerprint': dataset.fingerprint,
            'stream_fingerprint': contract.get('stream_fingerprint'), 'timing': timing}


def preserve_incomplete_shard(root, name, receipt_path, reason):
    """Retain failed publication bytes, then allow only this shard to be rebuilt."""
    recovery=root/'recovery'/f'{Path(name).stem}-{time.time_ns()}-{uuid.uuid4().hex[:8]}'
    recovery.mkdir(parents=True)
    moves=[]
    for path in (root/name, receipt_path):
        if path.is_symlink():raise ValueError(f'Refusing symlink recovery: {path}')
        if path.exists():
            stat=path.stat()
            moves.append({'source':str(path),'target':str(recovery/path.name),'bytes':stat.st_size})
    publish_json(recovery/'moves.json',{'status':'planned','reason':str(reason),'moves':moves,'deleted':False})
    # Invalidate any previously complete manifest before changing payload names.
    with (root/'.manifest.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=root/'manifest.json'
        if path.exists():
            manifest=json.loads(path.read_text())
            manifest['complete']=False
            manifest.setdefault('recovery',[]).append(str(recovery.relative_to(root)))
            publish_json(path,manifest)
    for move in moves:os.rename(move['source'],move['target'])
    sync_directory(root)
    publish_json(recovery/'moves.json',{'status':'preserved','reason':str(reason),'moves':moves,'deleted':False})


def resume_shard(root, name, receipt_path, start, stop, contract, verify_hash=False):
    if receipt_path.is_symlink() or (root/name).is_symlink():
        raise ValueError('Refusing symlink at shard publication path')
    if receipt_path.exists():
        try:
            receipt=json.loads(receipt_path.read_text())
            if not isinstance(receipt,dict):raise ValueError('Shard receipt must be an object')
        except (ValueError,OSError) as error:
            preserve_incomplete_shard(root,name,receipt_path,error)
            return False
        if (receipt.get('dataset_fingerprint') != contract['dataset_fingerprint'] or
                receipt.get('stream_fingerprint') != contract.get('stream_fingerprint')):
            raise ValueError('Foreign shard receipt; refusing to replace another cache domain')
        try:
            if receipt['start']!=start or receipt['stop']!=stop:
                raise ValueError('Shard range mismatch')
            inspect_shard(root,receipt,contract['sample_shape'],verify_hash=verify_hash)
        except (ValueError,OSError,KeyError,EOFError) as error:
            preserve_incomplete_shard(root,name,receipt_path,error)
            return False
        return True
    if (root/name).exists():
        preserve_incomplete_shard(root,name,receipt_path,'Payload published before receipt; interrupted commit')
    return False


def cache_vae(args, dataset=None):
    from fastwam.models.wan22.helpers.loader import _load_registered_model
    root = owned_output(args.output)
    root.mkdir(parents=True, exist_ok=True)
    dataset = build_dataset(args) if dataset is None else dataset
    samples = len(dataset)
    shape = [48, 1+args.horizon//(4*args.ratio), 24, 20]
    if args.stream == 'both':
        shape = [2, *shape]
    estimate = samples*int(np.prod(shape))*2
    print(json.dumps({'samples': samples, 'stream': args.stream, 'latent_bytes': estimate,
                      'GiB': estimate/(1<<30), 'episodes': len(dataset.episode_ids),
                      'excluded_episodes': dataset.excluded_episode_ids,
                      'dataset_fingerprint': dataset.fingerprint}), flush=True)
    if args.estimate_only:
        return
    # Reuse one immutable VAE digest across ranks instead of reading its bytes per rank.
    vae_digest = cached_file_digest(args.vae, root, args.verify_sha256)
    contract = {'schema': 'uniwave-v2-latents-v1', 'dataset_fingerprint': dataset.fingerprint,
                'dataset_contract': dataset.contract, 'samples': samples, 'sample_shape': shape,
                'dtype': 'bfloat16_uint16', 'vae_path': str(args.vae.resolve()),
                'vae_sha256': vae_digest, 'shard_size': args.shard_size}
    if args.stream != 'both':
        contract.update(schema='uniwave-v2-stream-latents-v1', stream=args.stream,
                        stream_contract=stream_contract(dataset, args.stream))
        contract['stream_fingerprint'] = digest_json(contract['stream_contract'])
    with (root/'.manifest.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root/'contract.json'
        if path.exists():
            if digest_json(json.loads(path.read_text())) != digest_json(contract):
                raise ValueError('Existing precompute contract mismatch')
        else:
            publish_json(path, contract)
        # The normal RoboTwin window reader resolves its raw inventory here.
        source_path = contract['dataset_contract'].get('source_identity')
        if source_path:
            identity_bytes = Path(source_path).read_bytes()
            identity_path = root / 'source_identity.json'
            if identity_path.exists():
                if identity_path.read_bytes() != identity_bytes:
                    raise ValueError('Existing cache source identity mismatch')
            else:
                temporary = root / f'.source_identity.{uuid.uuid4().hex}.tmp'
                try:
                    with temporary.open('xb') as handle:
                        handle.write(identity_bytes)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.link(temporary, identity_path)
                    sync_directory(root)
                finally:
                    temporary.unlink(missing_ok=True)
    rank = int(os.environ.get('RANK', args.rank))
    world = int(os.environ.get('WORLD_SIZE', args.world_size))
    if world < 1 or not 0 <= rank < world:
        raise ValueError('Invalid rank/world size')
    device = f"cuda:{os.environ['LOCAL_RANK']}" if 'LOCAL_RANK' in os.environ else args.device
    shards = list(range(0, samples, args.shard_size))
    vae = loader = None
    started, processed = time.monotonic(), 0
    encoded_shards = 0
    if args.maximum_shards is not None and (args.maximum_shards < 1 or not args.defer_finalize):
        raise ValueError("maximum-shards requires a positive count and defer-finalize")
    for shard_index, start in enumerate(shards):
        if shard_index % world != rank:
            continue
        stop = min(samples, start+args.shard_size)
        name = f'shard-{shard_index:06d}.npy'
        receipt_path = root/f'shard-{shard_index:06d}.json'
        with (root/f'.shard-{shard_index:06d}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if resume_shard(root,name,receipt_path,start,stop,contract,args.verify_sha256):
                continue
            if vae is None:
                vae = _load_registered_model(str(args.vae), 'wan_video_vae', torch_dtype=torch.bfloat16,
                    device=device, model_kwargs_override={'encode_batch_size': args.batch_size}).eval().requires_grad_(False)
                loader = make_encoding_loader(dataset if args.dataset_format == 'lerobot-v21' else RoboDojoEncodingDataset(dataset, args.stream), args.batch_size,
                    args.workers, device, args.prefetch_factor, args.worker_threads)
            try:
                receipt = encode_shard(args, dataset, vae, device, root, start, stop, name, contract, loader)
            except BaseException as error:
                publish_json(root/f'shard-{shard_index:06d}.failure.json', {
                    'rank': rank, 'start': start, 'stop': stop, 'error': repr(error),
                    'dataset_fingerprint': dataset.fingerprint, 'partial_files_preserved': True})
                raise
            publishing = time.monotonic()
            publish_json(receipt_path, receipt)
            receipt_publish_seconds = time.monotonic() - publishing
            processed += stop-start
            elapsed = time.monotonic()-started
            print(json.dumps({'rank': rank, 'shard': name, 'processed': processed, 'seconds': elapsed,
                              'samples_per_second': processed/elapsed, **receipt['timing'],
                              'receipt_publish_seconds': receipt_publish_seconds}), flush=True)
            encoded_shards += 1
            if args.maximum_shards is not None and encoded_shards >= args.maximum_shards:
                break
    if args.defer_finalize:
        print(f'rank={rank} finished; explicit verify publishes the manifest', flush=True)
        return
    publish_cache_manifest(root, contract, verify_hash=args.verify_sha256)


def publish_cache_manifest(root, contract, verify_hash=False):
    samples, size = contract['samples'], contract['shard_size']
    starts = list(range(0, samples, size))
    with (root/'.manifest.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipts = [root/f'shard-{i:06d}.json' for i in range(len(starts))]
        if not all(path.exists() for path in receipts):
            print('Incomplete cache: waiting for unpublished shards', flush=True)
            return False
        entries = [json.loads(path.read_text()) for path in receipts]
        for index, entry in enumerate(entries):
            if (entry['dataset_fingerprint'] != contract['dataset_fingerprint'] or entry['start'] != starts[index]
                    or entry['stop'] != min(samples, starts[index]+size)
                    or entry.get('stream_fingerprint') != contract.get('stream_fingerprint')):
                raise ValueError('Foreign shard receipt or invalid coverage')
            inspect_shard(root, entry, contract['sample_shape'], verify_hash=verify_hash)
        publish_json(root/'manifest.json', {**contract, 'complete': True, 'shards': entries})
        print(f'COMPLETE {root}', flush=True)
        return True


def verify_cache(args):
    root = owned_output(args.output)
    contract = json.loads((root/'contract.json').read_text())
    c = contract['dataset_contract']
    preprocess=c.get('rgb_preprocess', {})
    if c.get('source_format') == 'lerobot-v21':
        preprocess=c['stream_source'].get('spatial_transform') or c['stream_source'].get('rgb_preprocess') or {}
    if isinstance(preprocess, dict) and preprocess.get('schema') == 'uniwave-dojo-window-hue-v1':
        from uniwave.data.robodojo.robodojo_hue import reconstruct_cache_dataset
        dataset = reconstruct_cache_dataset(c, args.source_identity)
    elif isinstance(preprocess, dict) and preprocess.get('schema') == 'uniwave-robotwin-window-appearance-v4-rand-geometry-v1':
        from uniwave.data.augmentation.robotwin_rand_geometry import reconstruct_cache_dataset
        dataset=reconstruct_cache_dataset(c,args.source_identity)
    elif isinstance(preprocess, dict) and preprocess.get('schema') == 'uniwave-robotwin-window-appearance-v4':
        from uniwave.data.augmentation.robotwin_appearance import reconstruct_cache_dataset
        dataset=reconstruct_cache_dataset(c,args.source_identity)
    elif isinstance(preprocess, dict) and preprocess.get('schema') == 'uniwave-window-observation-v2':
        from uniwave.data.augmentation.window_observation import reconstruct_cache_dataset
        dataset=reconstruct_cache_dataset(c,args.source_identity)
    elif c.get('source_format') == 'lerobot-v21':
        from uniwave.data.robotwin.robotwin_streams import RoboTwinStreamDataset
        if c['stream']=='action':
            from uniwave.data.robotwin.robotwin_action_targets import RoboTwinActionStreamDataset
            dataset=RoboTwinActionStreamDataset(c['dataset_root'],args.source_identity or c['source_identity'],c['action_target_protocol'],c['renderer_config'],max_samples=c['max_samples'],sample_stride=c['sample_stride'],tail_policy=c['tail_policy'])
        else:
            dataset_class = RoboTwinStreamDataset
            spatial_kwargs = {}
            if c.get('spatial_recipe'):
                from uniwave.data.augmentation.robotwin_clean_spatial import RoboTwinCleanSpatialStreamDataset
                dataset_class = RoboTwinCleanSpatialStreamDataset
                spatial_kwargs['spatial_recipe'] = c['spatial_recipe']
            window = c['stream_source'].get('rgb_preprocess', {}).get('color_recipe') if c['stream'] == 'rgb' else None
            if window and window.get('schema') == 'uniwave-robotwin-window-color-v1':
                from uniwave.data.augmentation.window_rgb_color import RoboTwinWindowColorDataset, RoboTwinWindowColorSpatialDataset
                dataset_class = (RoboTwinWindowColorSpatialDataset if c.get('spatial_recipe')
                                 else RoboTwinWindowColorDataset)
                spatial_kwargs['rgb_window_color_config'] = window
            dataset = dataset_class(c['dataset_root'], args.source_identity or c['source_identity'],
                c['stream'], variant=c['variant'], pointmap_contract=c['pointmap_contract'], **spatial_kwargs,
                max_samples=c['max_samples'], sample_stride=c['sample_stride'], tail_policy=c['tail_policy'])
    else:
        renderer = dict(c['renderer_config'])
        renderer = renderer.get('config', renderer)
        from uniwave.representation.action_codec_factory import make_action_codec, codec_renderer_config
        renderer = codec_renderer_config(make_action_codec(renderer, require_metadata=True))
        renderer.pop('pack_size', None)
        dataset_class = RoboDojoActionImageDataset
        color_kwargs = {}
        preprocess = c.get('rgb_preprocess')
        if isinstance(preprocess, dict) and preprocess.get('color_recipe'):
            from uniwave.data.robodojo.robodojo_rgb_color import RoboDojoColorDataset
            dataset_class = RoboDojoColorDataset
            if preprocess['color_recipe'].get('schema') == 'uniwave-dojo-window-color-v1':
                from uniwave.data.augmentation.window_rgb_color import RoboDojoWindowColorDataset
                dataset_class = RoboDojoWindowColorDataset
                color_kwargs['rgb_window_color_config'] = preprocess['color_recipe']
            else:
                color_kwargs['rgb_color_config'] = preprocess['color_recipe']
        dataset = dataset_class(dataset_root=c['dataset_root'], split=c['split'], **color_kwargs,
            val_set_proportion=c['val_set_proportion'], split_seed=c['split_seed'], horizon=c['horizon'],
            action_video_freq_ratio=c['ratio'], sample_stride=c['sample_stride'],
            action_keyframe_stride=c['action_keyframe_stride'], episode_ids=c['episodes'], max_samples=c['max_samples'],
            renderer_config=renderer, require_text=False, expected_episodes=None,
            boundary_policy='error' if not c['excluded_episode_ids'] else 'exclude',
            source_identity_path=args.source_identity, tail_policy=c['tail_policy'])
    if (digest_json(dataset.contract) != digest_json(c) or dataset.fingerprint != contract['dataset_fingerprint']
            or len(dataset) != contract['samples']):
        raise ValueError('Current runtime source identity differs from encoded cache')
    if contract.get('stream'):
        current=stream_contract(dataset,contract['stream'])
        if current!=contract.get('stream_contract') or digest_json(current)!=contract.get('stream_fingerprint'):
            raise ValueError('Current stream domain differs from encoded cache')
    if not publish_cache_manifest(root, contract, verify_hash=args.verify_sha256):
        raise SystemExit(3)

def benchmark(args):
    """Random windows across tasks; keep each clip's native causal VAE reset."""
    from fastwam.models.wan22.helpers.loader import _load_registered_model
    output=owned_output(args.output)
    output.mkdir(parents=True,exist_ok=True)
    dataset=build_dataset(args)
    rng=np.random.default_rng(20261001)
    by_task={}
    for ordinal,episode in enumerate(dataset.episode_ids):
        by_task.setdefault(dataset.episodes[episode]['tasks'][0],[]).append(ordinal)
    tasks=sorted(by_task);indices=[];selection=[]
    for i in range(args.benchmark_samples):
        ordinal=int(rng.choice(by_task[tasks[i%len(tasks)]]))
        prior=int(dataset.ends[ordinal-1]) if ordinal else 0
        index=prior+int(rng.integers(dataset.counts[ordinal]));indices.append(index)
        episode,start=dataset.locate(index);selection.append({'index':index,'episode':episode,'start':start})
    publish_json(output/'selection.json',{'dataset_fingerprint':dataset.fingerprint,'samples':selection})
    vae=_load_registered_model(str(args.vae),'wan_video_vae',torch_dtype=torch.bfloat16,device=args.device,
                    model_kwargs_override={'encode_batch_size':args.batch_size}).eval().requires_grad_(False)
    timings=[];gpu_max=[];begin=time.monotonic()
    loader=DataLoader(Subset(RoboDojoEncodingDataset(dataset,args.stream),indices),batch_size=args.batch_size,num_workers=args.workers,pin_memory=True)
    cursor=0;last=time.monotonic()
    with torch.no_grad():
        for batch in loader:
            ready=time.monotonic();read_seconds=ready-last
            torch.cuda.synchronize();tick=time.monotonic()
            keys=('video','action_video') if args.stream=='both' else (('video',) if args.stream=='rgb' else ('action_video',))
            for key in keys:
                value=vae.encode(batch[key].to(args.device,dtype=torch.bfloat16),device=args.device)
                if not torch.isfinite(value).all():raise ValueError('Nonfinite benchmark latent')
                gpu_max.append(float(value.abs().max()))
            torch.cuda.synchronize();stop=time.monotonic();b=len(batch['idx']);cursor+=b
            timings.append({'samples':b,'data_seconds':read_seconds,'encode_seconds':stop-tick})
            last=time.monotonic()
            if cursor%64==0:print(json.dumps({'samples':cursor,'seconds':stop-begin,'samples_per_second':cursor/(stop-begin)}),flush=True)
    seconds=time.monotonic()-begin;payload={
        'schema':'uniwave-v2-vae-benchmark-v1','samples':cursor,'tasks':len(tasks),'ratio':args.ratio,
        'batch_size':args.batch_size,'workers':args.workers,'seconds':seconds,'samples_per_second':cursor/seconds,
        'device':torch.cuda.get_device_name(),'max_allocated_bytes':torch.cuda.max_memory_allocated(),
        'encode_seconds':sum(t['encode_seconds'] for t in timings),'data_seconds':sum(t['data_seconds'] for t in timings),
        'max_abs_latent':max(gpu_max),'dataset_fingerprint':dataset.fingerprint,'timings':timings,
        'note':'Native independent clip encoding; no episode-encode slicing. Random task I/O, single measured GPU; multiGPU scaling not measured.'}
    publish_json(output/'benchmark.json',payload)
    print(json.dumps({k:v for k,v in payload.items() if k!='timings'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['vae','benchmark','identity','verify'])
    p.add_argument('--dataset-root',type=Path,required=True);p.add_argument('--text-cache',type=Path,default=TEXT_CACHE)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--vae',type=Path,default=VAE)
    p.add_argument('--split',default='all',choices=['train','val','all']);p.add_argument('--horizon',type=int,default=32)
    p.add_argument('--val-set-proportion',type=float,default=0);p.add_argument('--split-seed',type=int,default=42)
    p.add_argument('--boundary-policy',choices=['error','exclude'],default='error')
    p.add_argument('--tail-policy', choices=[TAIL_POLICY], default=TAIL_POLICY)
    p.add_argument('--expected-episodes',type=int,default=None,help='Explicit episode count gate; RoboDojo default3500, LeRobot uses manifest counts; 0 allows diagnostic subsets')
    p.add_argument('--dataset-format',choices=['robodojo-v3','lerobot-v21'],default='robodojo-v3')
    p.add_argument('--rgb-window-color-config', type=Path, help='New explicit window-color identity; RGB-only')
    p.add_argument('--color-variant',type=int,default=0)
    p.add_argument('--robotwin-spatial-recipe', type=Path, help='Explicit paired Clean head-camera geometry recipe')
    p.add_argument('--rgb-color-config',type=Path,help='Explicit deterministic Dojo RGB-only recipe JSON')
    p.add_argument('--pointmap-contract',type=Path)
    p.add_argument('--action-target-protocol',type=Path)
    p.add_argument('--stream',choices=['both','rgb','action','pointmap'],default='both')
    p.add_argument('--rgb-frame-cache-size',type=int,default=64)
    p.add_argument('--prefetch-factor',type=int,default=2);p.add_argument('--worker-threads',type=int,default=1)
    p.add_argument('--verify-sha256',action='store_true')
    p.add_argument('--source-identity',type=Path)
    p.add_argument('--defer-finalize',action='store_true')
    p.add_argument('--maximum-shards',type=int,help='Bound newly encoded shards; requires defer-finalize, same full contract')
    p.add_argument('--window-observation-config',type=Path)
    p.add_argument('--robotwin-appearance-config',type=Path)
    p.add_argument('--window-memory',action='store_true')
    p.add_argument('--ratio',type=int,default=4,choices=[1,4]);p.add_argument('--sample-stride',type=int,default=1)
    p.add_argument('--action-keyframe-stride',type=int,default=1)
    p.add_argument('--episodes',type=int,nargs='+');p.add_argument('--max-samples',type=int)
    p.add_argument('--batch-size',type=int,default=1);p.add_argument('--workers',type=int,default=0)
    p.add_argument('--shard-size',type=int,default=256);p.add_argument('--device',default='cuda')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--world-size',type=int,default=1)
    p.add_argument('--estimate-only',action='store_true')
    p.add_argument('--renderer-config',type=read_renderer_config,default={'sigma_pixels':3.0},help='JSON ActionImageConfig keyword arguments')
    p.add_argument('--benchmark-samples',type=int,default=512)
    args=p.parse_args();torch.set_num_threads(4)
    {'vae':cache_vae,'benchmark':benchmark,'identity':cache_identity,'verify':verify_cache}[args.mode](args)
