"""Window color recipe with explicit RGB hue, shared by future and raw1 memory."""
from __future__ import annotations
from uniwave.data.source_layout import source_path

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.transforms import functional as TF

from uniwave.data.robodojo.dataset import RoboDojoActionImageDataset, digest_json, file_sha256
from uniwave.data.latent_cache import StreamLatentCache
from uniwave.data.pointmap_dataset import RoboDojoPointmapDataset
from uniwave.data.robodojo.robodojo_rgb_color import apply_color
from uniwave.data.robodojo.window_memory import RoboDojoWindowMemoryDataset, memory_sources, stream_contract_view
from uniwave.data.augmentation.window_observation import read_recipe as read_legacy_recipe, observation_parameters as legacy_parameters

SCHEMA = "uniwave-dojo-window-hue-v1"


def read_recipe(value, domain=None):
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    value = json.loads(json.dumps(value, allow_nan=False))
    if value.get("schema") != SCHEMA or "hue" not in value:
        raise ValueError("Explicit Dojo hue recipe required")
    hue = value["hue"]
    if isinstance(hue, bool) or not isinstance(hue, (int, float)) or not 0 <= hue <= .05:
        raise ValueError("Dojo hue amplitude must be finite in [0,.05]")
    legacy = {k: v for k, v in value.items() if k != "hue"}
    read_legacy_recipe({**legacy, "schema": "uniwave-window-observation-v2"}, "dojo")
    return value


def observation_parameters(recipe, episode, start, variant):
    recipe = read_recipe(recipe)
    legacy = {k: v for k, v in recipe.items() if k != "hue"}
    parameters = legacy_parameters({**legacy, "schema": "uniwave-window-observation-v2"}, episode, start, variant)
    identity = json.dumps([SCHEMA, recipe["seed"], str(episode), int(start), int(variant), "hue"], separators=(",", ":"))
    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big")
    parameters["color"]["hue"] = (float(np.random.default_rng(seed).uniform(-recipe["hue"], recipe["hue"]))
                                      if parameters["enabled"] else 0.0)
    return parameters


def apply_hue_color(video, factors):
    """Keep the existing float B/C/S/gamma arithmetic, then rotate RGB hue."""
    result = apply_color(video.float(), factors)
    hue = float(factors["hue"])
    if hue:
        result = TF.adjust_hue(result, hue)
    return result.clamp(0, 1)


def binding(recipe):
    modules = ("dataset", "window_observation", "window_rgb_color", "robodojo_rgb_color", "window_memory")
    import sys
    return {"schema": SCHEMA, "recipe": recipe,
            "dependency_sha256": {name: file_sha256(source_path(name)) for name in modules},
            "implementation_sha256": file_sha256(__file__),
            "scope": "episode_id,window_control_tick,variant; shared all frames/cameras/memory",
            "operation": "original B-C-S-gamma; clamp[0,1]; torchvision.adjust_hue FP32; clamp[0,1]; normalize[-1,1]",
            "cache": "raw unaugmented frames only; prepared observations window-local"}


class _HueObservation:
    observation_parameters = staticmethod(observation_parameters)

    def __init__(self, *, rgb_window_color_config, **kwargs):
        self.window_recipe = read_recipe(rgb_window_color_config)
        rgb_root = kwargs.pop("rgb_cache_dir", None)
        action_root = kwargs.pop("action_cache_dir", None)
        required = kwargs.pop("cache_required", False)
        if kwargs.get("cache_dir") or bool(rgb_root) != bool(action_root) or required and not rgb_root:
            raise ValueError("Hue observations require paired independent RGB/Action caches")
        super().__init__(cache_required=False, **kwargs)
        outer = self.contract
        base = outer.get("base_contract", outer)
        base["rgb_preprocess"] = {"composition": "fastwam-robotwin-384x320-v1", **binding(self.window_recipe)}
        if "base_contract" in outer:
            outer["base_fingerprint"] = digest_json(base)
        self.fingerprint = digest_json(outer)
        if rgb_root:
            self.contract = base
            try:
                self.rgb_cache = StreamLatentCache(rgb_root, self, "rgb", self.max_open_shards)
                self.action_cache = StreamLatentCache(action_root, self, "action", self.max_open_shards)
            finally:
                self.contract = outer
            self.rgb_cache_manifest = self.rgb_cache.manifest
            self.action_cache_manifest = self.action_cache.manifest
            vae = self.rgb_cache_manifest["vae_sha256"]
            if vae != self.action_cache_manifest["vae_sha256"]:
                raise ValueError("Hue RGB/Action VAE weights differ")
            if getattr(self, "pointmap_cache", None) is not None:
                if vae != self.pointmap_cache.manifest["vae_sha256"]:
                    raise ValueError("Hue RGB/Point Map VAE weights differ")

    def _rgb(self, episode, start):
        raw = super()._rgb(episode, start)
        p = observation_parameters(self.window_recipe, episode, int(start), self.window_recipe["variant"])
        if not p["enabled"]:
            return raw.clone()
        video = ((raw + 1) * .5).permute(1, 0, 2, 3)
        return apply_hue_color(video, p["color"]).permute(1, 0, 2, 3) * 2 - 1


class RoboDojoHueObservationDataset(_HueObservation, RoboDojoActionImageDataset):
    pass


class RoboDojoHueObservationPointmapDataset(_HueObservation, RoboDojoPointmapDataset):
    pass


class RoboDojoHueMemoryEncodingDataset(torch.utils.data.Dataset):
    def __init__(self, future):
        self.future = future
        self.window_recipe = read_recipe(future.window_recipe)
        self.raw = copy.copy(future)
        self.raw.video_sample_indices = [0]
        self.horizon, self.ratio = 0, future.ratio
        self.episode_ids, self.excluded_episode_ids = future.episode_ids, future.excluded_episode_ids
        outer = future.contract
        self.contract = copy.deepcopy(outer.get("base_contract", outer))
        self.contract["horizon"] = 0
        self.contract["rgb_preprocess"] = {**binding(self.window_recipe), "memory": {
            "schema": "uniwave-dojo-window-hue-memory-v1", "implementation_sha256": file_sha256(__file__),
            "future_stream_fingerprint": digest_json(stream_contract_view(future)),
            "future_window_contract": {key: self.contract[key] for key in ("horizon", "ratio", "sample_stride", "tail_policy")},
            "roles": ["episode_anchor_0", "recent_max_control_T_minus_32_0"],
            "valid": "anchor=True;recent=T>=32", "index": "2*future_index+role",
            "vae_input": "each role independent raw1; never future clip temporal latent"}}
        self.contract["rgb_preprocess"]["memory"]["future_window_contract"]["horizon"] = future.horizon
        self.fingerprint = digest_json(self.contract)

    def __len__(self):
        return 2 * len(self.future)

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode, tick = self.future.locate(index // 2)
        return episode, 2 * int(tick) + index % 2

    def _rgb(self, episode, packed_start):
        tick, role = divmod(int(packed_start), 2)
        sources, _ = memory_sources(tick)
        raw = RoboDojoActionImageDataset._rgb(self.raw, episode, sources[role])
        p = observation_parameters(self.window_recipe, episode, tick, self.window_recipe["variant"])
        if not p["enabled"]:
            return raw.clone()
        return apply_hue_color(((raw + 1) * .5).permute(1, 0, 2, 3), p["color"]).permute(1, 0, 2, 3) * 2 - 1


class RoboDojoHueWindowMemoryDataset(RoboDojoWindowMemoryDataset):
    def __init__(self, *, dataset, memory_cache_dir, max_open_shards=4):
        self.dataset = dataset
        self.source = RoboDojoHueMemoryEncodingDataset(dataset)
        self.memory = StreamLatentCache(memory_cache_dir, self.source, "rgb", max_open_shards)
        if self.memory.manifest["vae_sha256"] != dataset.rgb_cache.manifest["vae_sha256"]:
            raise ValueError("Hue Memory/future RGB VAE identities differ")
        self.contract = {**dataset.contract, "memory_cache": {
            "stream_contract": self.memory.manifest["stream_contract"],
            "vae_sha256": self.memory.manifest["vae_sha256"], "root": str(self.memory.root)}}
        self.fingerprint = digest_json(self.contract)


def build_encoding_dataset(args):
    recipe = read_recipe(args.window_observation_config)
    if args.dataset_format != "robodojo-v3" or args.stream != "rgb":
        raise ValueError("Hue preparation is RoboDojo RGB only")
    if args.rgb_color_config or args.rgb_window_color_config or args.robotwin_spatial_recipe:
        raise ValueError("Hue recipe must not mix other augmentation options")
    if args.window_memory and args.horizon != 0 or not args.window_memory and args.horizon != 32:
        raise ValueError("Hue future/memory requires horizon32/horizon0 respectively")
    future = RoboDojoHueObservationDataset(
        dataset_root=args.dataset_root, split=args.split, rgb_window_color_config=recipe,
        val_set_proportion=args.val_set_proportion, split_seed=args.split_seed,
        boundary_policy=args.boundary_policy, expected_episodes=args.expected_episodes or None,
        horizon=32, action_video_freq_ratio=args.ratio, sample_stride=args.sample_stride,
        action_keyframe_stride=args.action_keyframe_stride, episode_ids=args.episodes, max_samples=args.max_samples,
        text_embedding_cache_dir=args.text_cache, require_text=False, renderer_config=args.renderer_config,
        rgb_frame_cache_size=args.rgb_frame_cache_size, source_identity_path=args.source_identity, tail_policy=args.tail_policy)
    return RoboDojoHueMemoryEncodingDataset(future) if args.window_memory else future


def reconstruct_cache_dataset(contract, source_identity=None):
    from uniwave.representation.action_codec_factory import make_action_codec, codec_renderer_config

    memory = bool(contract["rgb_preprocess"].get("memory"))
    renderer = codec_renderer_config(make_action_codec(contract["renderer_config"], require_metadata=True))
    future = RoboDojoHueObservationDataset(
        dataset_root=contract["dataset_root"], split=contract["split"],
        rgb_window_color_config=contract["rgb_preprocess"]["recipe"],
        val_set_proportion=contract["val_set_proportion"], split_seed=contract["split_seed"],
        horizon=32 if memory else contract["horizon"], action_video_freq_ratio=contract["ratio"],
        sample_stride=contract["sample_stride"], action_keyframe_stride=contract["action_keyframe_stride"],
        episode_ids=contract["episodes"], max_samples=contract["max_samples"], renderer_config=renderer,
        require_text=False, expected_episodes=None,
        boundary_policy="error" if not contract["excluded_episode_ids"] else "exclude",
        source_identity_path=source_identity, tail_policy=contract["tail_policy"])
    return RoboDojoHueMemoryEncodingDataset(future) if memory else future
