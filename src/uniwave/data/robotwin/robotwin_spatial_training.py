"""Strict compact Clean RGB/PM overrides joined to unchanged All numeric targets."""
import copy
from pathlib import Path

import numpy as np
import torch

from uniwave.data.robodojo.dataset import digest_json
from uniwave.data.latent_cache import StreamLatentCache
from uniwave.data.augmentation.robotwin_clean_spatial import RoboTwinCleanSpatialStreamDataset
from uniwave.data.robotwin.robotwin_selection import load_selection, prefix_index
from uniwave.data.robotwin.robotwin_training import RoboTwinLatentDataset, file_digest


class RoboTwinSpatialLatentDataset(torch.utils.data.Dataset):
    def __init__(self, *, selection_path, rgb_variant_cache_dirs,
                 view, pointmap_variant_cache_dirs=None, variant_count=5, **parent_kwargs):
        if view not in ('all', 'clean'):
            raise ValueError('Explicit all or clean view required')
        if parent_kwargs.get('max_samples') is not None or parent_kwargs.get('sample_stride', 1) != 1:
            raise ValueError('Spatial join requires intact All parent')
        self.base = RoboTwinLatentDataset(**parent_kwargs)
        self.rows, self.selection = load_selection(selection_path, parent_kwargs['source_identity_path'])
        self.view = view
        self.parent_offsets, _ = prefix_index(self.base.rows)
        self.offsets, self.starts_per_variant = prefix_index(self.rows)
        self.ends = np.cumsum([row['length'] for row in self.rows])
        self.caches = {}
        bindings = {}
        if type(variant_count) is not int or variant_count < 1:
            raise ValueError('Positive integer variant count required')
        self.variant_count = variant_count
        expected_variants = {'0'} if view == 'all' else set(map(str, range(variant_count)))
        if set(rgb_variant_cache_dirs) != expected_variants:
            raise ValueError('RGB cache variants differ from declared view')
        use_pointmap = 'pointmap' in self.base.caches
        if use_pointmap and (pointmap_variant_cache_dirs is None or set(pointmap_variant_cache_dirs) != expected_variants):
            raise ValueError('PM cache variants differ from declared view')
        if not use_pointmap and pointmap_variant_cache_dirs is not None:
            raise ValueError('Ordinary mode cannot declare PM overrides')
        parent_vae = {cache.manifest['vae_sha256'] for cache in self.base.caches.values()}
        if len(parent_vae) != 1:
            raise ValueError('Parent stream VAE identities differ')
        for variant in sorted(map(int, expected_variants)):
            pair = {}
            pair_binding = {}
            geometry = None
            streams = [('rgb', rgb_variant_cache_dirs)]
            if use_pointmap:
                streams.append(('pointmap', pointmap_variant_cache_dirs))
            for stream, paths in streams:
                root = Path(paths[str(variant)]).resolve()
                dataset = self._spatial_source(
                    root, stream, variant, parent_kwargs.get('pointmap_contract'))
                if dataset.rows != self.rows:
                    raise ValueError('Spatial selected episode/start coverage differs')
                parent_files = self.base.sources[stream].source_files
                if any(parent_files.get(key) != identity for key, identity in dataset.source_files.items()):
                    raise ValueError('Spatial native source differs from original parent')
                identity = dataset.contract['stream_source']['spatial_transform']
                if geometry is not None and geometry != identity:
                    raise ValueError('RGB and PM spatial geometry differs')
                geometry = identity
                cache = StreamLatentCache(root, dataset, stream, parent_kwargs.get('max_open_shards', 4))
                if cache.manifest['vae_sha256'] not in parent_vae:
                    raise ValueError('Spatial stream VAE differs from parent')
                pair[stream] = cache
                pair_binding[stream] = {name: file_digest(root / name)
                                        for name in ('manifest.json', 'contract.json', 'source_identity.json')}
            self.caches[variant] = pair
            bindings[str(variant)] = pair_binding
        self.episode_ids = self.base.episode_ids if view == 'all' else self.selection['episode_ids']
        self.excluded_episode_ids = []
        self.contract = {**self.base.contract, 'parent': self.base.contract, 'selection': self.selection,
                         'view': view, 'spatial_cache_bindings': bindings,
                         'parent_cache_bindings': {stream: {name: file_digest(cache.root / name)
                          for name in ('manifest.json', 'contract.json')} for stream, cache in self.base.caches.items()},
                         'samples': len(self), 'override': 'paired_rgb_pm_clean_variant0_in_all'}
        self.fingerprint = digest_json(self.contract)
        for name in ('horizon', 'ratio', 'action_video_freq_ratio', 'action_keyframe_stride',
                     'sample_stride', 'tail_policy', 'codec'):
            setattr(self, name, getattr(self.base, name))

    def _spatial_source(self, root, stream, variant, pointmap_contract):
        return RoboTwinCleanSpatialStreamDataset(
            self.base.root, root / 'source_identity.json', stream,
            variant=variant, pointmap_contract=pointmap_contract)

    def __len__(self):
        return len(self.base) if self.view == 'all' else self.variant_count * self.starts_per_variant

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.view == 'all':
            row, start = self.base.locate(index)
            episode = row['episode_index']
            if episode not in self.offsets:
                result = self.base[index]
                result['rgb_variant'] = self.base.sources['rgb'].variant
                return result
            variant = 0
            parent_index = index
        else:
            variant, local = divmod(index, self.starts_per_variant)
            ordinal = int(np.searchsorted(self.ends, local, side='right'))
            row = self.rows[ordinal]
            episode = row['episode_index']
            start = int(local - (self.ends[ordinal - 1] if ordinal else 0))
            parent_index = self.parent_offsets[episode] + start
        compact_index = self.offsets[episode] + start
        pair = self.caches[variant]
        overrides = {'rgb_cache': pair['rgb'], 'rgb_index': compact_index}
        if 'pointmap' in pair:
            overrides.update(pointmap_cache=pair['pointmap'], pointmap_index=compact_index)
        result = self.base.get_item(parent_index, **overrides)
        result['idx'] = int(index)
        result['rgb_variant'] = variant
        return result

    def __getstate__(self):
        state = self.__dict__.copy()
        state['caches'] = {variant: {stream: copy.copy(cache) for stream, cache in pair.items()}
                           for variant, pair in self.caches.items()}
        from collections import OrderedDict
        for pair in state['caches'].values():
            for cache in pair.values():
                cache.open = OrderedDict()
        return state
