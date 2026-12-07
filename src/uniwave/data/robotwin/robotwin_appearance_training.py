"""Strict new-color RGB overrides; retain existing Action/PM/T5 reader checks."""
from pathlib import Path

import json
import numpy as np

from uniwave.data.robodojo.dataset import digest_json
from uniwave.data.latent_cache import StreamLatentCache
from uniwave.data.robotwin.robotwin_selection import prefix_index
from uniwave.data.robotwin.robotwin_spatial_training import RoboTwinSpatialLatentDataset
from uniwave.data.robotwin.robotwin_training import file_digest
from uniwave.data.augmentation.robotwin_appearance import (
    RoboTwinAppearanceDataset,
    RoboTwinAppearanceSpatialDataset,
    read_recipe,
)


class RoboTwinAppearanceLatentDataset(RoboTwinSpatialLatentDataset):
    """Clean ten-variant or All Clean0+explicit Rand RGB override reader."""
    def __init__(self, *, appearance_config, rgb_source_identity_path,
                 rand_rgb_cache_dir=None, **kwargs):
        self.window_recipe = read_recipe(appearance_config)
        if self.window_recipe['domain'] != 'robotwin_clean' or self.window_recipe['variant'] != 0:
            raise ValueError('Training join requires canonical Clean variant0 recipe')
        if (kwargs.get("view") == "all") != bool(rand_rgb_cache_dir):
            raise ValueError("All view requires explicit new Rand RGB cache; Clean must omit it")
        if kwargs.get('require_rgb_override') is not None:
            raise ValueError('Window reader sets required RGB override mode explicitly')
        super().__init__(variant_count=10, require_rgb_override=True,
                         rgb_source_identity_path=rgb_source_identity_path, **kwargs)
        self.rand_cache = None
        if rand_rgb_cache_dir:
            root = Path(rand_rgb_cache_dir).resolve()
            source = RoboTwinAppearanceDataset(
                self.base.root, root / "source_identity.json", "rgb",
                variant=0, appearance_config={**self.window_recipe, "domain": "robotwin_rand", "variant": 0},
                sample_stride=1, tail_policy=self.base.tail_policy,
            )
            clean = set(self.offsets)
            expected = [row for row in self.base.rows if row["episode_index"] not in clean]
            if source.rows != expected:
                raise ValueError("Rand cache must exactly cover original All minus selected Clean")
            parent_files = self.base.sources["rgb"].source_files
            if any(parent_files.get(key) != value for key, value in source.source_files.items()):
                raise ValueError("Rand RGB raw source differs from original All")
            self.rand_offsets, _ = prefix_index(source.rows)
            self.rand_cache = StreamLatentCache(root, source, "rgb", kwargs.get("max_open_shards", 4))
            parent_vae = {cache.manifest["vae_sha256"] for cache in self.base.caches.values()}
            if {self.rand_cache.manifest.get("vae_sha256")} != parent_vae:
                raise ValueError("Rand RGB VAE differs from parent Action/PM")
            self.contract["rand_rgb_cache_binding"] = {
                name: file_digest(root / name)
                for name in ("manifest.json", "contract.json", "source_identity.json")
            }
        self.contract["rgb_appearance_recipe"] = self.window_recipe
        self.contract["override"] = "v4_10clean_variants_or_all_clean0_rand0; independent_same_window_geometry_rgb_pm"
        self.fingerprint = digest_json(self.contract)

    def _spatial_source(self, root, stream, variant, pointmap_contract):
        return RoboTwinAppearanceSpatialDataset(
            self.base.root, root / "source_identity.json", stream,
            variant=variant, pointmap_contract=pointmap_contract,
            appearance_config={**self.window_recipe, "variant": variant},
        )

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.view == "all":
            row, start = self.base.locate(index)
            episode = row["episode_index"]
            if episode not in self.offsets:
                result = self.base.get_item(
                    index, rgb_cache=self.rand_cache,
                    rgb_index=self.rand_offsets[episode] + start,
                )
                result["idx"] = int(index)
                result["rgb_variant"] = 0
                return result
        return super().__getitem__(index)

    def __getstate__(self):
        state = super().__getstate__()
        if self.rand_cache is not None:
            import copy
            from collections import OrderedDict
            state["rand_cache"] = copy.copy(self.rand_cache)
            state["rand_cache"].open = OrderedDict()
        return state
