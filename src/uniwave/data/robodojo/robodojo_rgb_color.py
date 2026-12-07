"""Deterministic RGB-only source variant; original Action/PM contracts stay intact."""
import json
import hashlib
from pathlib import Path

import torch

from uniwave.data.robodojo.dataset import (
    CAMERAS,
    RoboDojoActionImageDataset,
    compose_rgb_frames,
    digest_json,
    file_sha256,
)
from uniwave.data.pointmap_dataset import RoboDojoPointmapDataset


def read_color_recipe(value):
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    recipe = dict(value)
    expected = {'schema', 'seed', 'variant', 'brightness', 'contrast', 'saturation', 'gamma'}
    if set(recipe) != expected or recipe['schema'] != 'uniwave-dojo-offline-color-v1':
        raise ValueError('Explicit RGB color schema/fields required')
    if type(recipe['seed']) is not int or type(recipe['variant']) is not int or recipe['variant'] < 0:
        raise ValueError('Integer seed and nonnegative variant required')
    for key in ('brightness', 'contrast', 'saturation', 'gamma'):
        if not 0 <= recipe[key] < 1:
            raise ValueError('Color amplitudes must be finite in [0,1)')
    return json.loads(json.dumps(recipe, allow_nan=False))


def episode_parameters(recipe, episode):
    identity = f"uniwave-dojo-offline-color-v1\0{recipe['seed']}\0{recipe['variant']}\0{episode}"
    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], 'big')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    return {
        key: float(torch.empty(()).uniform_(1-recipe[key], 1+recipe[key], generator=generator).item())
        for key in ('brightness', 'contrast', 'saturation', 'gamma')
    }


def apply_color(video, factors):
    """Exact InternDojo fixed B/C/S/gamma arithmetic on float [T,3,H,W]."""
    if video.ndim != 4 or video.shape[1] != 3 or not torch.is_floating_point(video):
        raise ValueError('Expected float [T,3,H,W] RGB')
    flat = video.clone()
    if factors['brightness'] != 1.0:
        flat.mul_(float(factors['brightness']))
    if factors['contrast'] != 1.0:
        mean = flat.mean(dim=(-3, -2, -1), keepdim=True)
        flat.sub_(mean).mul_(float(factors['contrast'])).add_(mean)
    if factors['saturation'] != 1.0:
        weights = flat.new_tensor([0.2989, 0.5870, 0.1140]).view(1, 3, 1, 1)
        gray = (flat * weights).sum(dim=1, keepdim=True)
        flat.sub_(gray).mul_(float(factors['saturation'])).add_(gray)
    if factors['gamma'] != 1.0:
        flat.clamp_(0.0, 1.0).pow_(float(factors['gamma']))
    return flat.clamp_(0.0, 1.0)


def compose_color_frames(frames, factors):
    from fastwam.datasets.dataset_utils import CenterCrop, ResizeSmallestSideAspectPreserving
    from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
    from torchvision.transforms import functional as TF

    if frames.ndim != 5 or frames.shape[0] != 3 or frames.shape[2] != 3 or frames.dtype != torch.uint8:
        raise ValueError('Expected native uint8 [3,T,3,H,W]')
    frames = torch.stack([TF.resize(view.float()/255, [240, 320], antialias=True) for view in frames])
    composition = object.__new__(RobotVideoDataset)
    composition.video_annotation_config = None
    composition.video_sample_indices = list(range(frames.shape[1]))
    composition.concat_multi_camera = 'robotwin'
    composition.resize_transform = ResizeSmallestSideAspectPreserving({'img_h':384, 'img_w':320})
    composition.crop_transform = CenterCrop({'img_h':384, 'img_w':320})
    composition.normalize_transform = torch.nn.Identity()
    canvas = composition._prepare_video({'pixel_values':frames}, torch.zeros(frames.shape[1], dtype=torch.bool))
    return apply_color(canvas.permute(1,0,2,3), factors).permute(1,0,2,3)*2-1


class _RGBColorMixin:
    def __init__(self, *, rgb_color_config=None, **kwargs):
        if rgb_color_config is None:
            self.rgb_color_recipe = None
            super().__init__(**kwargs)
            return
        self.rgb_color_recipe = read_color_recipe(rgb_color_config)
        self._color_parameters = {}
        rgb_cache = kwargs.pop('rgb_cache_dir', None)
        action_cache = kwargs.pop('action_cache_dir', None)
        required = kwargs.pop('cache_required', False)
        if kwargs.get('cache_dir'):
            raise ValueError('RGB variant requires independent stream caches')
        if bool(rgb_cache) != bool(action_cache):
            raise ValueError('Supply both RGB and Action cache paths')
        if required and not rgb_cache:
            raise ValueError('RGB variant requires both complete stream caches')
        # Parent source validation and (for PM) complete PM cache admission remain normal.
        super().__init__(cache_required=False, **kwargs)
        outer_contract = self.contract
        base_contract = outer_contract.get('base_contract', outer_contract)
        base_contract['rgb_preprocess'] = {
            'composition': 'fastwam-robotwin-384x320-v1',
            'color_recipe': self.rgb_color_recipe,
            'scope': 'episode; identical factors/order across all frames and three cameras',
            'operation': 'compose/resize float[0,1] then B-C-S-gamma; normalize[-1,1]',
            'implementation_sha256': file_sha256(__file__),

        }
        if 'base_contract' in outer_contract:
            outer_contract['base_fingerprint'] = digest_json(base_contract)
        self.fingerprint = digest_json(outer_contract)
        if rgb_cache:
            from uniwave.data.latent_cache import StreamLatentCache

            # Only the normal RGB/Action stream admission needs the flat base contract.
            self.contract = base_contract
            try:
                self.rgb_cache = StreamLatentCache(
                    rgb_cache, self, 'rgb', self.max_open_shards
                )
                self.action_cache = StreamLatentCache(
                    action_cache, self, 'action', self.max_open_shards
                )
            finally:
                self.contract = outer_contract
            self.rgb_cache_manifest = self.rgb_cache.manifest
            self.action_cache_manifest = self.action_cache.manifest
            rgb_vae = self.rgb_cache_manifest.get('vae_sha256')
            if not rgb_vae or rgb_vae != self.action_cache_manifest.get('vae_sha256'):
                raise ValueError('RGB and Action VAE weights must be identical')
            if getattr(self, 'pointmap_cache', None) is not None:
                if rgb_vae != self.pointmap_cache.manifest.get('vae_sha256'):
                    raise ValueError('RGB/Action and Point Map VAE weights differ')

    def _rgb(self, episode, start):
        if self.rgb_color_recipe is None:
            return super()._rgb(episode, start)
        from torchcodec.decoders import VideoDecoder

        meta = self.episodes[episode]
        requested = self.window_indices(
            episode, start, self.video_sample_indices
        )[0].tolist()
        missing = list(dict.fromkeys(
            index for index in requested if (episode, index) not in self._rgb_frames
        ))
        if not self.rgb_frame_cache_size:
            missing = requested
        if missing:
            recipe = self.rgb_color_recipe
            factors = self._color_parameters.setdefault(episode, episode_parameters(recipe, episode))
            views = []
            for camera in CAMERAS:
                key = f'videos/observation.images.{camera}'
                path = self.root / self.info['video_path'].format(
                    video_key=f'observation.images.{camera}',
                    chunk_index=meta[key + '/chunk_index'],
                    file_index=meta[key + '/file_index'],
                )
                if str(path) not in self._decoders:
                    self._decoders[str(path)] = VideoDecoder(
                        str(path), num_ffmpeg_threads=1
                    )
                    if len(self._decoders) > 6:
                        self._decoders.popitem(last=False)
                self._decoders.move_to_end(str(path))
                offset = meta[key + '/from_timestamp'] * self.info['fps']
                if abs(round(offset) - offset) > 1e-4:
                    raise ValueError('Video start timestamp is not frame aligned')
                frames = self._decoders[str(path)].get_frames_at(
                    indices=[round(offset) + index for index in missing]
                ).data
                views.append(frames)
            composed = compose_color_frames(torch.stack(views), factors)
            if not self.rgb_frame_cache_size:
                return composed
            for position, frame in enumerate(missing):
                self._rgb_frames[(episode, frame)] = composed[:, position].clone()
        result = torch.stack([
            self._rgb_frames[(episode, frame)] for frame in requested
        ], dim=1)
        for frame in requested:
            self._rgb_frames.move_to_end((episode, frame))
        while len(self._rgb_frames) > self.rgb_frame_cache_size:
            self._rgb_frames.popitem(last=False)
        return result


class RoboDojoColorDataset(_RGBColorMixin, RoboDojoActionImageDataset):
    """All-window RGB color variant plus unchanged original Action labels."""


class RoboDojoColorPointmapDataset(_RGBColorMixin, RoboDojoPointmapDataset):
    """The same RGB variant, joined to unchanged Action and camera-local PM."""
