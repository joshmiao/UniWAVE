"""Paired head-camera observation transforms; original camera XYZ axes remain fixed."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from uniwave.data.robodojo.dataset import compose_rgb_frames, digest_json, episode_frame_indices
from uniwave.representation.pointmap_geometry import SLOT_SHAPES, compose_camera_xyz
from uniwave.data.robotwin.robotwin_adapter import CAMERAS, camera_xyz
from uniwave.data.augmentation.robotwin_color_jitter import apply, parameters
from uniwave.data.robotwin.robotwin_streams import RoboTwinStreamDataset

RECIPE = {
    'schema': 'uniwave-robotwin-clean-spatial-v1',
    'campaign': 'uniwave_robotwin_clean_spatial_v1',
    'seed': 20261008,
    'probability': 0.5,
    'crop_side_scale': [0.95, 1.0],
    'rotation_degrees': [-5.0, 5.0],
    'crop_integer_rounding': 'round_size_and_offset_times_remaining_extent',
    'camera': 'cam_high',
    'order': 'existing_color_then_crop_resize_rotate_no_expand',
    'rgb_interpolation': 'bilinear_align_false_antialias_resize',
    'xyz_mask_interpolation': 'nearest_same_geometry',
    'xyz_components': 'unchanged_original_camera_coordinates',
    'rotation_border': 'rgb_fixed_127.5_of_255_pm_invalid_xyz',
}


def spatial_parameters(episode, variant, recipe=RECIPE):
    if recipe != RECIPE or variant not in range(5):
        raise ValueError('Unsupported spatial recipe or variant')
    identity = f"{recipe['campaign']}\0{recipe['seed']}\0{episode}\0{variant}"
    seed = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], 'big')
    rng = np.random.default_rng(seed)
    enabled = bool(rng.uniform() < recipe['probability'])
    scale = float(rng.uniform(*recipe['crop_side_scale']))
    offset_y, offset_x = map(float, rng.uniform(size=2))
    angle = float(rng.uniform(*recipe['rotation_degrees']))
    height, width = 240, 320
    crop_h, crop_w = max(1, round(height * scale)), max(1, round(width * scale))
    top = round(offset_y * (height - crop_h))
    left = round(offset_x * (width - crop_w))
    return {'seed': seed, 'enabled': enabled, 'variant': variant,
            'crop': [top, left, crop_h, crop_w] if enabled else [0, 0, height, width],
            'angle_degrees': angle if enabled else 0.0}


def transform_native(value, params, *, nearest=False):
    """CHW native image -> same shape; positive angle is visual CCW."""
    value = torch.as_tensor(value, dtype=torch.float32)
    if value.ndim != 3 or tuple(value.shape[-2:]) != (240, 320):
        raise ValueError('Expected CHW native 240x320')
    if not params['enabled']:
        return value.clone()
    height, width = value.shape[-2:]
    top, left, crop_h, crop_w = params['crop']
    mode = 'nearest' if nearest else 'bilinear'

    def resize(image):
        kwargs = {} if nearest else {'align_corners': False, 'antialias': True}
        return F.interpolate(image.unsqueeze(0), size=(height, width), mode=mode,
                             **kwargs)[0]

    result = resize(value[:, top:top + crop_h, left:left + crop_w])
    angle = math.radians(params['angle_degrees'])
    if angle:
        # Inverse pixel lookup. Rotate only positions, never XYZ vector components.
        y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing='ij')
        dx, dy = x.float() - (width - 1) / 2, y.float() - (height - 1) / 2
        source_x = math.cos(angle) * dx - math.sin(angle) * dy + (width - 1) / 2
        source_y = math.sin(angle) * dx + math.cos(angle) * dy + (height - 1) / 2
        grid = torch.stack((2 * (source_x + .5) / width - 1,
                            2 * (source_y + .5) / height - 1), dim=-1)
        fill = 0.0 if nearest else 127.5
        result = F.grid_sample((result - fill).unsqueeze(0), grid.unsqueeze(0),
                               mode=mode, padding_mode='zeros',
                               align_corners=False)[0] + fill
    return result


def compose_float_rgb(frames):
    """The existing composition with float spatial pixels retained."""
    from fastwam.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving
    from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
    import torchvision.transforms.functional as TF
    frames = torch.stack([TF.resize(view / 255, [240, 320], antialias=True)
                          for view in frames])
    composition = object.__new__(RobotVideoDataset)
    composition.video_annotation_config = None
    composition.video_sample_indices = list(range(frames.shape[1]))
    composition.concat_multi_camera = 'robotwin'
    composition.resize_transform = ResizeSmallestSideAspectPreserving({'img_h': 384, 'img_w': 320})
    composition.crop_transform = CenterCrop({'img_h': 384, 'img_w': 320})
    composition.normalize_transform = Normalize({'mean': .5, 'std': .5})
    return composition._prepare_video({'pixel_values': frames},
                                     torch.zeros(frames.shape[1], dtype=torch.bool))


class RoboTwinCleanSpatialStreamDataset(RoboTwinStreamDataset):
    """Compact selected source; independent normal RGB/PM cache contracts."""
    def __init__(self, *args, spatial_recipe=None, **kwargs):
        super().__init__(*args, **kwargs)
        from uniwave.data.robotwin.robotwin_selection import load_selection
        inventory = json.loads(self.identity_path.read_text())
        selection_ref = inventory['selected_episode_source']
        selection_path = Path(selection_ref['path'])
        if hashlib.sha256(selection_path.read_bytes()).hexdigest() != selection_ref['sha256']:
            raise ValueError('Spatial selection source changed')
        selection = json.loads(selection_path.read_text())
        selected_rows, selected_binding = load_selection(selection_path, selection['parent_source']['path'])
        if selected_rows != self.rows or selected_binding != inventory['selected_episode_binding']:
            raise ValueError('Spatial source population or selection binding differs')
        self.spatial_recipe = RECIPE if spatial_recipe is None else spatial_recipe
        if self.spatial_recipe != RECIPE:
            raise ValueError('Unsupported spatial recipe')
        binding = {'recipe': self.spatial_recipe, 'variant': self.variant,
                   'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   'scope': 'head_only_episode_variant_shared_all_ticks',
                   'selection': selected_binding}
        self.contract['spatial_recipe'] = self.spatial_recipe
        self.contract['stream_source']['spatial_transform'] = binding
        self.fingerprint = digest_json(self.contract)

    def __getitem__(self, index):
        row, start = self.locate(index)
        episode = self.rows[row]['episode_index']
        indices, pad = episode_frame_indices(self.rows[row]['length'], start, range(0, 33, 4))
        missing = [int(t) for t in dict.fromkeys(indices) if (episode, int(t)) not in self.prepared_frames]
        if missing:
            frames = {camera: self.frames(episode, camera, missing) for camera in CAMERAS}
            color = self.recipe_cache.setdefault(episode, parameters('uniwave_robotwin_v1', episode, self.variant))
            geometry = spatial_parameters(episode, self.variant, self.spatial_recipe)
            for ordinal, tick in enumerate(missing):
                if self.stream == 'rgb':
                    views = []
                    for camera in CAMERAS:
                        image = torch.from_numpy(apply(frames[camera][ordinal], color).copy()).permute(2, 0, 1).float()
                        if camera == 'cam_high':
                            image = transform_native(image, geometry).clamp(0, 255)
                        views.append(image.unsqueeze(0))
                    stacked = torch.stack(views)
                    if not geometry['enabled']:
                        prepared = compose_rgb_frames(stacked.to(torch.uint8))[:, 0].contiguous()
                    else:
                        prepared = compose_float_rgb(stacked)[:, 0].contiguous()
                else:
                    near, far = self.domain['valid_depth_m_exclusive']
                    slots = []
                    for camera, (height, width) in zip(CAMERAS, SLOT_SHAPES):
                        xyz, _ = camera_xyz(frames[camera][ordinal], self.intrinsics[camera])
                        valid = np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] > near) & (xyz[..., 2] < far)
                        xyz = xyz.transpose(2, 0, 1)
                        if camera == 'cam_high':
                            xyz = transform_native(xyz, geometry, nearest=True).numpy()
                            valid = transform_native(valid[None], geometry, nearest=True)[0].numpy() > .5
                        xyz = np.where(valid[None], xyz, 0).astype(np.float32)
                        ys = np.floor(np.arange(height) * 240 / height).astype(int)
                        xs = np.floor(np.arange(width) * 320 / width).astype(int)
                        slots.append((xyz[:, ys[:, None], xs[None, :]], valid[ys[:, None], xs[None, :]]))
                    prepared = torch.from_numpy(compose_camera_xyz(slots, self.domain))
                self.prepared_frames[(episode, tick)] = prepared
        clips = [self.prepared_frames[(episode, int(tick))] for tick in indices]
        for tick in indices:
            self.prepared_frames.move_to_end((episode, int(tick)))
        while len(self.prepared_frames) > 128:
            self.prepared_frames.popitem(last=False)
        return {'idx': int(index), 'episode_index': episode, 'frame_index': start,
                'image_is_pad': torch.from_numpy(pad),
                'video' if self.stream == 'rgb' else 'pointmap_video': torch.stack(clips, dim=1)}
