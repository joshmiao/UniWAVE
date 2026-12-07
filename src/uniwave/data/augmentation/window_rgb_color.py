"""Explicit window-color RGB producers; legacy recipes and geometry stay intact."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from uniwave.data.robodojo.dataset import RoboDojoActionImageDataset, compose_rgb_frames, digest_json, episode_frame_indices
from uniwave.data.robodojo.robodojo_rgb_color import apply_color, episode_parameters, read_color_recipe
from uniwave.data.augmentation.robotwin_color_jitter import apply, parameters
from uniwave.data.augmentation.robotwin_clean_spatial import RoboTwinCleanSpatialStreamDataset, compose_float_rgb, spatial_parameters, transform_native
from uniwave.data.robotwin.robotwin_streams import RoboTwinStreamDataset
from uniwave.data.robotwin.robotwin_adapter import CAMERAS

DOJO_SCHEMA = "uniwave-dojo-window-color-v1"
RT_SCHEMA = "uniwave-robotwin-window-color-v1"
SCOPE = "episode_id,window_start,variant; shared all frames and cameras"


def read_recipe(value, domain):
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    recipe = json.loads(json.dumps(value, allow_nan=False))
    if domain == "dojo":
        if recipe.get("schema") != DOJO_SCHEMA:
            raise ValueError("Explicit new Dojo window schema required")
        read_color_recipe({**recipe, "schema": "uniwave-dojo-offline-color-v1"})
    else:
        if set(recipe) != {"schema", "seed", "brightness", "contrast", "saturation", "hue"} or recipe["schema"] != RT_SCHEMA:
            raise ValueError("Explicit new RoboTwin window recipe required")
        if type(recipe["seed"]) is not int:
            raise ValueError("Integer recipe seed required")
        parameters("validate", 0, 0, **{key: recipe[key] for key in ("brightness", "contrast", "saturation", "hue")})
    return recipe


def window_parameters(recipe, episode, start, variant):
    if type(start) is not int or start < 0 or type(variant) is not int or variant < 0:
        raise ValueError("Original nonnegative window start and variant required")
    if recipe["schema"] == DOJO_SCHEMA:
        # Reuse the exact original Torch sampling and B/C/S/gamma distributions.
        legacy = {**recipe, "schema": "uniwave-dojo-offline-color-v1", "variant": variant}
        result = episode_parameters(legacy, f"{DOJO_SCHEMA}\0{episode}\0{start}")
        result["scope"] = "window"
        return result
    campaign = f"{RT_SCHEMA}\0{recipe['seed']}\0{start}"
    result = parameters(campaign, episode, variant, **{
        key: recipe[key] for key in ("brightness", "contrast", "saturation", "hue")
    })
    result["scope"] = "window"
    return result


def color_binding(recipe):
    return {
        "schema": recipe["schema"], "color_recipe": recipe, "scope": SCOPE,
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cache": "raw or deterministic composed frames only; never colored ticks",
    }


class _DojoWindowColor:
    _read_recipe = staticmethod(read_recipe)
    _color_binding = staticmethod(color_binding)
    _window_parameters = staticmethod(window_parameters)

    def __init__(self, *, rgb_window_color_config, **kwargs):
        from uniwave.data.latent_cache import StreamLatentCache
        self.window_recipe = self._read_recipe(rgb_window_color_config, "dojo")
        rgb_cache = kwargs.pop("rgb_cache_dir", None)
        action_cache = kwargs.pop("action_cache_dir", None)
        required = kwargs.pop("cache_required", False)
        if kwargs.get("cache_dir") or bool(rgb_cache) != bool(action_cache):
            raise ValueError("Use matched independent RGB and Action streams")
        if required and not rgb_cache:
            raise ValueError("Complete RGB and Action caches required")
        super().__init__(cache_required=False, **kwargs)
        outer = self.contract
        base = outer.get("base_contract", outer)
        base["rgb_preprocess"] = {
            "composition": "fastwam-robotwin-384x320-v1",
            **self._color_binding(self.window_recipe),
            "operation": "deterministic composition; B-C-S-gamma; normalize[-1,1]",
        }
        if "base_contract" in outer:
            outer["base_fingerprint"] = digest_json(base)
        self.fingerprint = digest_json(outer)
        if rgb_cache:
            self.contract = base
            try:
                self.rgb_cache = StreamLatentCache(rgb_cache, self, "rgb", self.max_open_shards)
                self.action_cache = StreamLatentCache(action_cache, self, "action", self.max_open_shards)
            finally:
                self.contract = outer
            self.rgb_cache_manifest = self.rgb_cache.manifest
            self.action_cache_manifest = self.action_cache.manifest
            vae = self.rgb_cache_manifest.get("vae_sha256")
            if not vae or vae != self.action_cache_manifest.get("vae_sha256"):
                raise ValueError("RGB and Action VAE weights differ")
            if getattr(self, "pointmap_cache", None) is not None:
                if vae != self.pointmap_cache.manifest.get("vae_sha256"):
                    raise ValueError("RGB/Action and PM VAE weights differ")

    def _rgb(self, episode, start):
        raw = super()._rgb(episode, start)
        factors = self._window_parameters(self.window_recipe, episode, int(start), self.window_recipe["variant"])
        if factors.get("enabled") is False or all(value == 1.0 for value in factors.values()):
            return raw.clone()
        video = ((raw + 1) * 0.5).permute(1, 0, 2, 3)
        return apply_color(video, factors).permute(1, 0, 2, 3) * 2 - 1


class RoboDojoWindowColorDataset(_DojoWindowColor, RoboDojoActionImageDataset):
    """New RGB identity joined to unchanged strict Action cache admission."""


from uniwave.data.pointmap_dataset import RoboDojoPointmapDataset


class RoboDojoWindowColorPointmapDataset(_DojoWindowColor, RoboDojoPointmapDataset):
    """New RGB identity with original Action and PM reader contracts."""


class _RoboTwinWindowColor:
    def __init__(self, *args, rgb_window_color_config, **kwargs):
        self.window_recipe = read_recipe(rgb_window_color_config, "robotwin")
        super().__init__(*args, **kwargs)
        if self.stream != "rgb":
            raise ValueError("Only RGB uses new window color; reuse original PM producer/cache")
        self.contract["stream_source"]["rgb_preprocess"] = {
            "composition": "normal compose_rgb_frames384x320",
            **color_binding(self.window_recipe),
        }
        self.fingerprint = digest_json(self.contract)

    def __getitem__(self, index):
        row, start = self.locate(index)
        episode = self.rows[row]["episode_index"]
        indices, pad = episode_frame_indices(self.rows[row]["length"], start, range(0, 33, 4))
        ticks = list(dict.fromkeys(map(int, indices)))
        # NativeDecoder reuses raw uint8 frames; colored output is window-local.
        raw = {camera: self.frames(episode, camera, ticks) for camera in CAMERAS}
        color = window_parameters(self.window_recipe, episode, int(start), self.variant)
        geometry = spatial_parameters(episode, self.variant, self.spatial_recipe) if hasattr(self, "spatial_recipe") else None
        positions = {tick: ordinal for ordinal, tick in enumerate(ticks)}
        views = []
        for camera in CAMERAS:
            frames = []
            for tick in indices:
                image = torch.from_numpy(apply(raw[camera][positions[int(tick)]], color).copy()).permute(2, 0, 1)
                if geometry is not None and camera == "cam_high":
                    image = transform_native(image, geometry).clamp(0, 255)
                frames.append(image)
            views.append(torch.stack(frames))
        stacked = torch.stack(views)
        video = compose_float_rgb(stacked.float()) if geometry and geometry["enabled"] else compose_rgb_frames(stacked.to(torch.uint8))
        return {"idx": int(index), "episode_index": episode, "frame_index": start,
                "image_is_pad": torch.from_numpy(pad), "video": video}


class RoboTwinWindowColorDataset(_RoboTwinWindowColor, RoboTwinStreamDataset):
    """Non-spatial RGB source (including Rand); unchanged real starts and padding."""


class RoboTwinWindowColorSpatialDataset(_RoboTwinWindowColor, RoboTwinCleanSpatialStreamDataset):
    """Clean RGB window color with original episode×variant spatial transform."""
