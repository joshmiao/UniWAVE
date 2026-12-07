"""Join window color variants to shared Action/Point Map labels and memory roles."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from fastwam.utils.samplers import ResumableEpochSampler
from uniwave.data.robodojo.dataset import digest_json
from uniwave.data.latent_cache import StreamLatentCache
from uniwave.data.robodojo.window_memory import RoboDojoWindowMemoryDataset
from uniwave.data.augmentation.window_observation import observation_parameters

SAMPLER_SCHEMA = "uniwave-window-variant-cycle-v1"


class RoboDojoWindowVariantDataset(torch.utils.data.Dataset):
    """Variant-major indices retain the original window index for every label."""

    def __init__(self, *, dataset, rgb_variant_cache_dirs, memory_variant_cache_dirs):
        if not isinstance(dataset, RoboDojoWindowMemoryDataset):
            raise ValueError("Window variants require the original strict memory dataset")
        rgb_roots = list(rgb_variant_cache_dirs)
        memory_roots = list(memory_variant_cache_dirs)
        if not rgb_roots or len(rgb_roots) != len(memory_roots):
            raise ValueError("Every RGB variant requires its matching memory cache")
        if len(set(map(str, rgb_roots))) != len(rgb_roots) or len(set(map(str, memory_roots))) != len(memory_roots):
            raise ValueError("Variant cache roots must be distinct")
        future = dataset.dataset
        if future.window_recipe["variant"] != 0:
            raise ValueError("The shared source must be variant zero")
        if Path(rgb_roots[0]).resolve() != future.rgb_cache.root or Path(memory_roots[0]).resolve() != dataset.memory.root:
            raise ValueError("Variant zero must use the already admitted RGB and memory roots")
        self.dataset = dataset
        self.base_window_count = len(dataset)
        self.variant_count = len(rgb_roots)
        self.variants = [dataset]
        for variant in range(1, self.variant_count):
            # Sharing the numeric/text/Action/PM readers avoids loading six full
            # copies of their manifests and source inventories in every worker.
            source = copy.copy(future)
            source.window_recipe = {**future.window_recipe, "variant": variant}
            source.contract = copy.deepcopy(future.contract)
            outer = source.contract
            base = outer.get("base_contract", outer)
            base["rgb_preprocess"]["recipe"] = source.window_recipe
            if "base_contract" in outer:
                outer["base_fingerprint"] = digest_json(base)
            source.fingerprint = digest_json(outer)
            source.contract = base
            try:
                source.rgb_cache = StreamLatentCache(rgb_roots[variant], source, "rgb", source.max_open_shards)
            finally:
                source.contract = outer
            source.rgb_cache_manifest = source.rgb_cache.manifest
            if source.rgb_cache_manifest["vae_sha256"] != source.action_cache_manifest["vae_sha256"]:
                raise ValueError("Variant RGB and shared Action VAE identities differ")
            self.variants.append(type(dataset)(
                dataset=source, memory_cache_dir=memory_roots[variant]))
        self.contract = {
            "schema": "uniwave-dojo-window-variants-v1",
            "base_window_count": self.base_window_count,
            "variant_count": self.variant_count,
            "index": "variant*base_window_count+base_window_index",
            "shared_source_contract": dataset.contract,
            "variants": [{"variant": i, "rgb_root": str(v.dataset.rgb_cache.root),
                          "rgb_fingerprint": v.dataset.rgb_cache.manifest["stream_fingerprint"],
                          "memory_root": str(v.memory.root),
                          "memory_fingerprint": v.memory.manifest["stream_fingerprint"]}
                         for i, v in enumerate(self.variants)],
        }
        self.fingerprint = digest_json(self.contract)

    def __len__(self):
        return self.base_window_count * self.variant_count

    def resolve_index(self, index):
        if not 0 <= int(index) < len(self):
            raise IndexError(index)
        return divmod(int(index), self.base_window_count)

    def locate(self, index):
        _, base_index = self.resolve_index(index)
        return self.dataset.locate(base_index)

    def __getitem__(self, index):
        variant, base_index = self.resolve_index(index)
        source = self.variants[variant]
        result = dict(source[base_index])
        episode, tick = source.locate(base_index)
        parameter_function = getattr(source.dataset, "observation_parameters", observation_parameters)
        enabled = parameter_function(source.dataset.window_recipe, episode, int(tick), variant)["enabled"]
        result.update(idx=int(index), base_window_index=base_index,
                      augmentation_variant=variant, rgb_augmentation_enabled=enabled)
        return result

    def __getattr__(self, name):
        if name == "dataset":
            raise AttributeError(name)
        return getattr(self.dataset, name)


class WindowVariantCycleSampler(ResumableEpochSampler):
    """Shuffle every variant together, then visit one original-sized segment."""

    def __init__(self, dataset, seed, batch_size, num_processes):
        super().__init__(dataset, seed, batch_size, num_processes)
        self.base_windows = int(dataset.base_window_count)
        self.variants = int(dataset.variant_count)
        if self.base_windows < 1 or self.variants < 1 or len(dataset) != self.base_windows * self.variants:
            raise ValueError("Expanded window sampler population differs")
        self.contract = {"schema": SAMPLER_SCHEMA, "base_windows": self.base_windows,
                         "variants": self.variants, "seed": self.seed,
                         "permutation": "torch.randperm(all_variants,seed+cycle)",
                         "tail": "original_accelerate_even_batches"}

    def __iter__(self):
        effective_epoch = self.epoch + self.epoch_offset
        cycle, segment = divmod(effective_epoch, self.variants)
        generator = torch.Generator(device="cpu").manual_seed(self.seed + cycle)
        permutation = torch.randperm(len(self.dataset), generator=generator)
        begin = segment * self.base_windows
        stop = begin + self.base_windows
        segment_indices = permutation[begin:stop]
        if self.epoch == 0 and self.resume_batch_offset > 0:
            global_batch = self.batch_size * self.num_processes
            padding = (-self.base_windows) % global_batch if self.num_processes > 1 else 0
            if padding:
                # Match Accelerate's original segment prefix, not its resumed
                # suffix (nor the start of the entire variant permutation).
                prefix = segment_indices[:padding]
                repeats = (padding + len(prefix) - 1) // len(prefix)
                segment_indices = torch.cat((segment_indices, prefix.repeat(repeats)[:padding]))
            segment_indices = segment_indices[self.resume_batch_offset * global_batch:]
        # Convert only the selected segment, after skipping restored batches.
        return iter(segment_indices.tolist())

    def __len__(self):
        return self.base_windows
