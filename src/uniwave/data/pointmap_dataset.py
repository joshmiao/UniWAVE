"""Optional Point Map sidecars without changing the frozen RGB/action dataset."""
from __future__ import annotations
from uniwave.data.source_layout import source_path

from collections import OrderedDict
import json
import hashlib
from pathlib import Path

import h5py
import numpy as np
import torch

from uniwave.data.robodojo.dataset import RoboDojoActionImageDataset, digest_json, file_sha256, episode_frame_indices
from uniwave.representation.pointmap_geometry import (CAMERAS, SOURCE_SHAPE, compose_pointmap,
                                        validate_pointmap_contract)

INDEX_SCHEMA = 'uniwave-v2-pointmap-source-index-v1'
CACHE_SCHEMA = 'uniwave-v2-pointmap-latents-v1'
LATENT_SHAPE = [48, 3, 24, 20]


def _file_stat(path):
    value = Path(path).stat()
    return {'bytes': value.st_size, 'mtime_ns': value.st_mtime_ns}


def sampling_contract(base):
    """Geometry cache identity excludes the independently encoded action renderer."""
    keys = ('dataset_root', 'metadata_sha256', 'split', 'split_seed', 'val_set_proportion',
            'episodes', 'excluded_episode_ids', 'horizon', 'ratio', 'sample_stride',
            'max_samples', 'source_parquet_sha256', 'source_videos', 'no_padding',
            'tail_policy', 'padding_mask_basis', 'implementation_sha256')
    return {key: base.contract[key] for key in keys}


class PointmapFrames:
    def __init__(self, base, source_index, domain, frame_cache_size=64,
                 expected_episodes=None, require_owned_sources=False):
        self.domain = validate_pointmap_contract(domain)
        if base.horizon != 32 or base.ratio != 4:
            raise ValueError('Point Map currently requires horizon32, ratio4, nine raw frames')
        if int(frame_cache_size) < 0:
            raise ValueError('Point Map frame cache size must be nonnegative')
        self.frame_cache_size = int(frame_cache_size)
        self.index_path = Path(source_index).resolve()
        index = json.loads(self.index_path.read_text())
        if index.get('schema') != INDEX_SCHEMA or index.get('complete') is not True:
            raise ValueError('Point Map source index is incomplete or unsupported')
        identity = {k: v for k, v in index.items() if k not in ('complete', 'source_fingerprint')}
        if digest_json(identity) != index.get('source_fingerprint'):
            raise ValueError('Point Map source index fingerprint mismatch')
        if str(base.root) != index['dataset_root']:
            raise ValueError('Point Map index belongs to a different canonical dataset')
        for name, sha in index['metadata_identity'].items():
            if base.contract['metadata_sha256'].get(name) != sha:
                raise ValueError(f'Point Map index canonical metadata mismatch: {name}')
        if base.contract['source_parquet_sha256'] != index['numeric_identity']:
            raise ValueError('Point Map index canonical EEF parquet identity mismatch')
        records = index['episodes']
        if [r['episode_index'] for r in records] != list(range(len(base.episodes))):
            raise ValueError('Point Map source index must cover all canonical episodes once')
        if expected_episodes is not None:
            expected = int(expected_episodes)
            if (expected < 1 or base.contract['split'] != 'all'
                    or base.contract['val_set_proportion'] != 0
                    or base.episode_ids != list(range(expected))
                    or len(base.episodes) != expected or base.excluded_episode_ids
                    or base.max_samples is not None or np.any(base.counts <= 0)):
                raise ValueError('Point Map full coverage requires split=all, val=0, all expected episodes, '
                                 'no exclusions/sample cap, and at least one frame in every episode')
        if require_owned_sources:
            if isinstance(require_owned_sources, bool):
                raise ValueError('require_owned_sources must be an explicit allowed root path')
            owned = Path(require_owned_sources).expanduser().resolve()
            paths = [base.root, Path(index['depth_root']), *(Path(r['source_path']) for r in records)]
            if any(not path.resolve().is_relative_to(owned) for path in paths):
                raise ValueError('Point Map repaired inputs must resolve to owned sources')
        self.records = records
        for episode in base.episode_ids:
            record, expected = records[episode], base.episodes[episode]
            if record['length'] != expected['length'] or record['task'] != expected['tasks'][0]:
                raise ValueError('Point Map source episode mapping mismatch')
        self.sampling_contract = sampling_contract(base)
        self.sampling_fingerprint = digest_json(self.sampling_contract)
        self.contract = {
            'schema': 'uniwave-v2-pointmap-dataset-v1',
            'sampling_contract': self.sampling_contract,
            'sampling_fingerprint': self.sampling_fingerprint,
            'source_fingerprint': index['source_fingerprint'],
            'pointmap_contract': self.domain,
            'geometry_sha256': file_sha256(source_path('pointmap_geometry')),
            'loader_sha256': file_sha256(__file__),
        }
        self.fingerprint = digest_json(self.contract)
        self._frames = OrderedDict()
        self._handles = OrderedDict()

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_frames'], state['_handles'] = OrderedDict(), OrderedDict()
        return state

    def _handle(self, episode):
        if episode not in self._handles:
            record = self.records[episode]
            path = Path(record['source_path'])
            if _file_stat(path) != record['source_stat']:
                raise ValueError(f'Point Map depth source changed since audit: {path}')
            handle = h5py.File(path, 'r')
            try:
                if handle.attrs.get('fix_obs_shift_rgb') != record['fix_obs_shift_rgb']:
                    raise ValueError('Point Map source frame correction changed')
                for camera in CAMERAS:
                    g = handle['vision/' + camera]
                    if (g['approximate_depths'].shape != (record['length'], *SOURCE_SHAPE)
                            or g['approximate_depths'].dtype != np.uint16
                            or not np.array_equal(g['intrinsic_matrix'][:], record['intrinsics'][camera])):
                        raise ValueError('Point Map source geometry changed')
            except BaseException:
                handle.close()
                raise
            self._handles[episode] = handle
            while len(self._handles) > 2:
                _, evicted = self._handles.popitem(last=False)
                evicted.close()
        self._handles.move_to_end(episode)
        return self._handles[episode]

    def frame(self, episode, frame):
        key = (int(episode), int(frame))
        if key not in self._frames:
            record = self.records[episode]
            if frame < 0 or frame >= record['length']:
                raise IndexError('Point Map frame crosses an episode boundary')
            handle = self._handle(episode)
            depth = {camera: handle[f'vision/{camera}/approximate_depths'][frame] for camera in CAMERAS}
            value = compose_pointmap(depth, record['intrinsics'], self.domain)
            if self.frame_cache_size:
                self._frames[key] = value
                while len(self._frames) > self.frame_cache_size:
                    self._frames.popitem(last=False)
            return value
        self._frames.move_to_end(key)
        return self._frames[key]

    def clip(self, episode, start):
        indices, _ = episode_frame_indices(self.records[episode]['length'], start, self.domain['video_offsets'])
        frames = [self.frame(episode, int(index)) for index in indices]
        return torch.from_numpy(np.stack(frames, axis=1))

    def close(self):
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
        self._frames.clear()

    def __del__(self):
        if hasattr(self, '_handles'):
            try:
                self.close()
            except Exception:
                # h5py globals may already be torn down at interpreter exit.
                pass


class PointmapOnlyDataset(torch.utils.data.Dataset):
    """Geometry-only precompute view; it never decodes RGB or action images."""
    def __init__(self, base_dataset_kwargs, pointmap_source_index, pointmap_contract,
                 pointmap_frame_cache_size=64, pointmap_expected_episodes=None,
                 pointmap_require_owned_sources=False):
        kwargs = dict(base_dataset_kwargs)
        # Independent PM encoding only needs the canonical sampling metadata.
        kwargs.pop('rgb_cache_dir', None)
        kwargs.pop('action_cache_dir', None)
        kwargs.setdefault('expected_episodes', pointmap_expected_episodes)
        kwargs.update(require_text=False, cache_dir=None, cache_required=False)
        self.base = RoboDojoActionImageDataset(**kwargs)
        self.frames = PointmapFrames(self.base, pointmap_source_index, pointmap_contract,
                                     pointmap_frame_cache_size, pointmap_expected_episodes,
                                     pointmap_require_owned_sources)
        self.contract, self.fingerprint = self.frames.contract, self.frames.fingerprint
        self.domain_contract = self.frames.domain
        self.sampling_fingerprint = self.frames.sampling_fingerprint
        self.excluded_episode_ids = self.base.excluded_episode_ids

    def __len__(self):
        return len(self.base)

    def locate(self, index):
        return self.base.locate(index)

    def __getitem__(self, index):
        episode, start = self.base.locate(index)
        return {'idx': int(index), 'episode_index': episode, 'start_frame': start,
                'pointmap_video': self.frames.clip(episode, start)}


class PointmapLatentCache:
    def __init__(self, root, frames, samples, *, expected_vae_sha256, max_open_shards=4):
        self.root = Path(root).resolve()
        manifest_bytes = (self.root / 'manifest.json').read_bytes()
        self.manifest = json.loads(manifest_bytes)
        from uniwave.data.structural_relocation import relocation_context, admit_cache_relocation
        relocation = relocation_context()
        self.structural_admission = None
        m = self.manifest
        if (m.get('schema') != CACHE_SCHEMA or m.get('complete') is not True
                or m.get('dtype') != 'bfloat16_uint16' or m.get('sample_shape') != LATENT_SHAPE):
            raise ValueError('Invalid or incomplete Point Map latent cache')
        same_source = (m.get('pointmap_fingerprint') == frames.fingerprint
                       and m.get('sampling_fingerprint') == frames.sampling_fingerprint)
        if relocation is not None and (not same_source or any(
                e['manifest']['path'] == str(self.root / 'manifest.json') for e in relocation['entries'])):
            self.structural_admission = admit_cache_relocation(
                relocation, self.root, m, hashlib.sha256(manifest_bytes).hexdigest(),
                frames.contract, kind='pointmap', source=frames)
            same_source = True
        elif not same_source:
            from uniwave.data.structural_relocation import require_structural_front
            require_structural_front()
        self.consumer_contract = frames.contract
        self.producer_contract = m.get('dataset_contract')
        if m.get('samples') != samples or not same_source:
            raise ValueError('Point Map cache source/sampling/geometry fingerprint mismatch')
        if m.get('pointmap_contract') != frames.domain:
            raise ValueError('Point Map cache domain mismatch')
        if not expected_vae_sha256 or m.get('vae_sha256') != expected_vae_sha256:
            raise ValueError('Point Map cache VAE fingerprint mismatch')
        self.shards = m['shards']; stop = 0
        for shard in self.shards:
            count = shard['stop'] - shard['start']
            if (shard['start'] != stop or count <= 0 or shard['shape'] != [count, *LATENT_SHAPE]
                    or Path(shard['path']).name != shard['path'] or len(shard['sha256']) != 64):
                raise ValueError('Point Map cache shard range/shape/path/hash mismatch')
            stop = shard['stop']
        if stop != samples:
            raise ValueError('Point Map cache sample coverage mismatch')
        self.ends = np.array([s['stop'] for s in self.shards])
        self._open = OrderedDict()
        self.max_open = int(max_open_shards)
        if self.max_open < 1:
            raise ValueError('Point Map cache max_open_shards must be positive')
        from uniwave.data.structural_relocation import record_verified_cache
        record_verified_cache(self.structural_admission)

    def __getitem__(self, index):
        if index < 0 or index >= self.ends[-1]:
            raise IndexError(index)
        ordinal = int(np.searchsorted(self.ends, index, side='right'))
        shard = self.shards[ordinal]
        if ordinal not in self._open:
            path = self.root / shard['path']
            stat = path.stat()
            if (path.is_symlink() or stat.st_size != shard['bytes']
                    or ('mtime_ns' in shard and stat.st_mtime_ns != shard['mtime_ns'])):
                raise ValueError(f'Point Map shard changed: {path}')
            array = np.load(path, mmap_mode='r', allow_pickle=False)
            if array.dtype != np.uint16 or list(array.shape) != shard['shape']:
                raise ValueError('Point Map cache shard header mismatch')
            self._open[ordinal] = array
            while len(self._open) > self.max_open:
                self._open.popitem(last=False)
        self._open.move_to_end(ordinal)
        value = torch.from_numpy(self._open[ordinal][index - shard['start']].copy()).view(torch.bfloat16)
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite Point Map cached latent')
        return value


class RoboDojoPointmapDataset(RoboDojoActionImageDataset):
    """Training adapter that preserves the base RGB/action cache contract."""
    def __init__(self, *, pointmap_source_index, pointmap_contract, pointmap_cache_dir=None,
                 pointmap_cache_required=False, pointmap_vae_sha256=None,
                 pointmap_frame_cache_size=64, pointmap_expected_episodes=None,
                 pointmap_require_owned_sources=False, **base_kwargs):
        super().__init__(**base_kwargs)
        base_contract, base_fingerprint = self.contract, self.fingerprint
        self.pointmap_frames = PointmapFrames(self, pointmap_source_index, pointmap_contract,
                                              pointmap_frame_cache_size, pointmap_expected_episodes,
                                              pointmap_require_owned_sources)
        self.pointmap_contract = self.pointmap_frames.domain
        self.pointmap_cache = None
        if pointmap_cache_dir:
            manifest = Path(pointmap_cache_dir) / 'manifest.json'
            if manifest.exists():
                manifests = (self.cache_manifest, getattr(self, 'rgb_cache_manifest', None),
                             getattr(self, 'action_cache_manifest', None))
                if any(m and m.get('vae_sha256') != pointmap_vae_sha256 for m in manifests):
                    raise ValueError('RGB/action and Point Map caches use different VAE weights')
                self.pointmap_cache = PointmapLatentCache(pointmap_cache_dir, self.pointmap_frames, len(self),
                                                         expected_vae_sha256=pointmap_vae_sha256)
            elif pointmap_cache_required:
                raise FileNotFoundError(manifest)
        elif pointmap_cache_required:
            raise ValueError('pointmap_cache_required needs pointmap_cache_dir')
        self.contract = {'schema': 'uniwave-v2-pointmap-joint-dataset-v1', 'base_contract': base_contract,
                         'base_fingerprint': base_fingerprint, 'pointmap_contract': self.pointmap_frames.contract,
                         'pointmap_vae_sha256': pointmap_vae_sha256}
        self.fingerprint = digest_json(self.contract)

    def __getitem__(self, index):
        result = super().__getitem__(index)
        if self.pointmap_cache is not None:
            result['pointmap_latents'] = self.pointmap_cache[int(index)]
        else:
            result['pointmap_video'] = self.pointmap_frames.clip(result['episode_index'], result['frame_index'])
        result['pointmap_is_pad'] = result['image_is_pad'].clone()
        return result
