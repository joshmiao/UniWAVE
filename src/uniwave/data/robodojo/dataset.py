"""Read-only RoboDojo EEF v3.0 windows and independent RGB/action VAE caches.

The initial action image represents observed state. Future slots use corrected
action[t] EEF labels, close to the next achieved state[t+1] in RoboDojo. Video
offsets belong to each camera independently. Formal data must contain all 3500
episodes with valid boundaries; no episode is silently excluded.
"""
from __future__ import annotations
from uniwave.data.source_layout import source_path

from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torchvision.transforms.functional as TF

SOURCE_ROOT = Path('datasets/robodojo')
DATA_ROOT = Path('artifacts')
TEXT_CACHE = DATA_ROOT / 'text'
CAMERAS = ('cam_high', 'cam_left_wrist', 'cam_right_wrist')
EEF_NAMES = [f'{side}_{name}' for side in ('l', 'r') for name in ('x', 'y', 'z', 'w', 'wx', 'wy', 'wz', 'g')]
PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"
TAIL_POLICY = 'fastwam_repeat_last'
PADDING_MASK_BASIS = 'requested_frame_index_outside_episode'


def episode_frame_indices(length, start, offsets):
    """FastWAM tail padding: clamp reads, retain the original-index pad mask."""
    length, start = int(length), int(start)
    if length < 1 or not 0 <= start < length:
        raise ValueError('Window start crosses an episode boundary')
    offsets = np.asarray(offsets, dtype=np.int64)
    if offsets.ndim != 1 or np.any(offsets < 0):
        raise ValueError('Frame offsets must be a nonnegative one-dimensional sequence')
    requested = start + offsets
    return np.minimum(requested, length - 1), requested >= length


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def source_identity(root, metadata_identity, receipt_path=None):
    """Reuse an explicitly published numeric digest after exact file-stat checks."""
    root = Path(root).resolve()
    parquets = sorted((root / 'data').rglob('*.parquet'))
    videos = sorted((root / 'videos').rglob('*.mp4'))
    def stats(paths):
        return {str(path.relative_to(root)): {'bytes': path.stat().st_size,
                'mtime_ns': path.stat().st_mtime_ns} for path in paths}
    numeric_stats, video_stats = stats(parquets), stats(videos)
    if receipt_path:
        receipt = json.loads(Path(receipt_path).read_text())
        if (receipt.get('schema') != 'uniwave-v2-source-identity-v1'
                or receipt.get('dataset_root') != str(root)
                or receipt.get('metadata_sha256') != metadata_identity
                or receipt.get('numeric_files') != numeric_stats or receipt.get('source_videos') != video_stats
                or set(receipt.get('source_parquet_sha256', {})) != set(numeric_stats)):
            raise ValueError('Source identity receipt does not match current dataset files')
        digests = receipt['source_parquet_sha256']
        if any(len(value) != 64 or any(c not in '0123456789abcdef' for c in value) for value in digests.values()):
            raise ValueError('Invalid numeric source identity digest')
    else:
        digests = {str(path.relative_to(root)): file_sha256(path) for path in parquets}
        if stats(parquets) != numeric_stats:
            raise ValueError('Numeric source changed during identity publication')
    return {'schema': 'uniwave-v2-source-identity-v1', 'dataset_root': str(root),
            'metadata_sha256': metadata_identity, 'numeric_files': numeric_stats,
            'source_parquet_sha256': digests, 'source_videos': video_stats}


def owned_output(path):
    path = Path(path).expanduser().resolve()
    return path


def read_metadata(root=SOURCE_ROOT):
    root = Path(root)
    info = json.loads((root / 'meta/info.json').read_text())
    if info['codebase_version'] != 'v3.0' or info['fps'] != 25:
        raise ValueError('Expected RoboDojo LeRobot v3.0 at 25 Hz')
    for key in ('action', 'observation.state'):
        feature = info['features'][key]
        names = feature['names']
        if names and isinstance(names[0], list):
            names = names[0]
        if feature['shape'] != [16] or names != EEF_NAMES:
            raise ValueError(f'{key}: expected absolute EEF16 xyz,wxyz,gripper ordering')
    paths = sorted((root / 'meta/episodes').rglob('*.parquet'))
    if not paths:
        raise FileNotFoundError(root / 'meta/episodes')
    episodes = [row for path in paths for row in pq.read_table(path).to_pylist()]
    episodes.sort(key=lambda row: row['episode_index'])
    if [e['episode_index'] for e in episodes] != list(range(info['total_episodes'])):
        raise ValueError('Episode IDs must be contiguous and unique')
    end = 0
    issues = []
    for episode in episodes:
        if episode['dataset_from_index'] != end or episode['dataset_to_index'] - end != episode['length']:
            raise ValueError('Noncontiguous episode row offsets')
        end = episode['dataset_to_index']
        for camera in CAMERAS:
            key = f'videos/observation.images.{camera}'
            start, stop = episode[key + '/from_timestamp'], episode[key + '/to_timestamp']
            frames = (stop - start) * info['fps']
            if abs(frames - episode['length']) > 1e-4:
                issues.append({'episode_index': episode['episode_index'], 'camera': camera,
                               'expected_frames': episode['length'], 'metadata_frames': round(frames, 6)})
    if end != info['total_frames']:
        raise ValueError('Frame count does not match metadata')
    rows = pq.read_table(root / 'meta/tasks.parquet').to_pylist()
    tasks = {int(row['task_index']): str(row.get('task', row.get('__index_level_0__'))) for row in rows}
    identity = {str(path.relative_to(root)): file_sha256(path)
                for path in [root / 'meta/info.json', root / 'meta/tasks.parquet', *paths]}
    return info, episodes, tasks, issues, identity


def compose_rgb_frames(frames):
    """FastWAM preprocessing: uint8 [camera,T,C,H,W] -> [-1,1] [C,T,384,320]."""
    from fastwam.datasets.dataset_utils import CenterCrop, Normalize, ResizeSmallestSideAspectPreserving
    from fastwam.datasets.lerobot.robot_video_dataset import RobotVideoDataset
    if frames.ndim != 5 or frames.shape[0] != 3 or frames.shape[2] != 3 or frames.dtype != torch.uint8:
        raise ValueError('Expected uint8 [3,T,3,H,W] camera frames')
    # Match FastWAMProcessor's ToTensor + Resize before its three-camera layout.
    frames = torch.stack([TF.resize(view.float() / 255, [240, 320], antialias=True) for view in frames])
    composition = object.__new__(RobotVideoDataset)
    composition.video_annotation_config = None
    composition.video_sample_indices = list(range(frames.shape[1]))
    composition.concat_multi_camera = 'robotwin'
    composition.resize_transform = ResizeSmallestSideAspectPreserving({'img_h': 384, 'img_w': 320})
    composition.crop_transform = CenterCrop({'img_h': 384, 'img_w': 320})
    composition.normalize_transform = Normalize({'mean': .5, 'std': .5})
    return composition._prepare_video({'pixel_values': frames}, torch.zeros(frames.shape[1], dtype=torch.bool))


class RoboDojoActionImageDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_root=SOURCE_ROOT, split='all', val_set_proportion=0,
                 split_seed=42, horizon=32, action_video_freq_ratio=4, sample_stride=1,
                 action_keyframe_stride=1,
                 text_embedding_cache_dir=TEXT_CACHE, cache_dir=None, cache_required=False,
                 boundary_policy='error', episode_ids=None, num_frames=None,
                 renderer_config=None, require_text=True, max_open_shards=4, max_samples=None,
                 rgb_cache_dir=None, action_cache_dir=None, expected_episodes=3500,
                 rgb_frame_cache_size=0, source_identity_path=None, tail_policy=TAIL_POLICY):
        if num_frames is not None:
            horizon = int(num_frames) - 1
        self.root = Path(dataset_root).resolve()
        self.horizon, self.ratio = int(horizon), int(action_video_freq_ratio)
        self.sample_stride = int(sample_stride)
        self.action_keyframe_stride = int(action_keyframe_stride)
        if tail_policy != TAIL_POLICY:
            raise ValueError(f'tail_policy must be {TAIL_POLICY}')
        self.tail_policy = tail_policy
        if self.ratio not in (1, 4) or self.horizon <= 0 or self.horizon % (4 * self.ratio):
            raise ValueError('Horizon must be divisible by 4*ratio, ratio must be 1 or 4')
        if self.action_keyframe_stride < 1 or self.ratio % self.action_keyframe_stride:
            raise ValueError('action_keyframe_stride must be a positive divisor of the RGB ratio')
        from uniwave.representation.action_timing import ActionTiming
        self.action_timing = ActionTiming(horizon=self.horizon, stride=self.action_keyframe_stride)
        if self.sample_stride < 1 or split not in ('train', 'val', 'all'):
            raise ValueError('Invalid split or sample stride')
        if not 0 <= val_set_proportion < 1:
            raise ValueError('val_set_proportion must lie in [0,1)')
        self.info, self.episodes, self.tasks, self.boundary_issues, metadata_identity = read_metadata(self.root)
        bad = {issue['episode_index'] for issue in self.boundary_issues}
        if boundary_policy not in ('exclude', 'error'):
            raise ValueError('boundary_policy must be exclude or error')
        if bad and boundary_policy == 'error':
            raise ValueError(f'{len(bad)} episodes have inconsistent video boundaries: {sorted(bad)}')
        order = np.random.default_rng(split_seed).permutation(len(self.episodes))
        ntrain = int(len(order) * (1 - val_set_proportion))
        selected = order[:ntrain] if split == 'train' else order[ntrain:] if split == 'val' else order
        if episode_ids is not None:
            requested = set(map(int, episode_ids))
            if not requested.issubset(set(selected.tolist())):
                raise ValueError('Explicit episode_ids must belong to the configured split')
            selected = [i for i in selected if i in requested]
        self.excluded_episode_ids = sorted(set(map(int, selected)) & bad)
        self.episode_ids = sorted(int(i) for i in selected if i not in bad)
        self.counts = np.array([max(0, (self.episodes[i]['length'] - 1) // self.sample_stride + 1)
                                for i in self.episode_ids], dtype=np.int64)
        self.ends = np.cumsum(self.counts)
        self.max_samples = int(max_samples) if max_samples is not None else None
        if self.max_samples is not None and self.max_samples < 1:
            raise ValueError('max_samples must be positive')
        if expected_episodes is not None:
            if (split != 'all' or val_set_proportion != 0 or boundary_policy != 'error'
                    or episode_ids is not None or max_samples is not None
                    or self.episode_ids != list(range(int(expected_episodes)))
                    or self.excluded_episode_ids or np.any(self.counts <= 0)):
                raise ValueError('Full coverage requires all episodes, val=0, boundary=error, no filters and nonempty windows')
        self.video_sample_indices = list(range(0, self.horizon + 1, self.ratio))
        self.text_cache = Path(text_embedding_cache_dir)
        self.require_text = bool(require_text)
        self.renderer_config = dict(renderer_config or {})
        from uniwave.representation.action_codec_factory import make_action_codec
        self.codec = make_action_codec(self.renderer_config, pack_size=self.ratio // self.action_keyframe_stride)
        identity = source_identity(self.root, metadata_identity, source_identity_path)
        video_identity, parquet_identity = identity['source_videos'], identity['source_parquet_sha256']
        self.contract = {'schema': 'uniwave-v2-dataset-v1', 'dataset_root': str(self.root),
                         'metadata_sha256': metadata_identity, 'split': split, 'split_seed': int(split_seed),
                         'val_set_proportion': float(val_set_proportion), 'episodes': self.episode_ids,
                         'excluded_episode_ids': self.excluded_episode_ids, 'horizon': self.horizon,
                         'ratio': self.ratio, 'sample_stride': self.sample_stride,
                         'action_keyframe_stride': self.action_keyframe_stride,
                         'action_keyframe_command_indices': list(self.action_timing.command_indices),
                         'action_timing_sha256': file_sha256(source_path('action_timing')),
                         'max_samples': self.max_samples,
                         'renderer_config': self.codec.metadata(), 'rgb_preprocess': 'fastwam-robotwin-384x320-v1',
                         'source_parquet_sha256': parquet_identity, 'source_videos': video_identity,
                         'prompt_template': PROMPT, 'context_len': 128,
                         'tail_policy': self.tail_policy, 'padding_mask_basis': PADDING_MASK_BASIS,
                         'no_padding': False, 'eef_order': EEF_NAMES,
                         'implementation_sha256': file_sha256(__file__)}
        codec_path = source_path('action_codec')
        if codec_path.exists():
            codec_sources = [codec_path, source_path('action_codec_factory')]
            if self.codec.metadata().get('projection_variant') in ('cyclic_equal', 'cyclic_weighted'):
                codec_sources.append(source_path('action_codec_variants'))
            self.contract['codec_sha256'] = hashlib.sha256(b''.join(p.read_bytes() for p in codec_sources)).hexdigest()
        self.fingerprint = digest_json(self.contract)
        self._numeric = OrderedDict()
        self._decoders = OrderedDict()
        self._rgb_frames = OrderedDict()
        self.rgb_frame_cache_size = int(rgb_frame_cache_size)
        if self.rgb_frame_cache_size < 0:
            raise ValueError('rgb_frame_cache_size must be nonnegative')
        self._texts = {}
        self._shards = OrderedDict()
        self.max_open_shards = int(max_open_shards)
        self.cache_root = Path(cache_dir).resolve() if cache_dir else None
        self.cache_manifest = None
        self.rgb_cache_manifest = self.action_cache_manifest = None
        self.rgb_cache = self.action_cache = None
        if bool(rgb_cache_dir) != bool(action_cache_dir):
            raise ValueError('Supply both rgb_cache_dir and action_cache_dir')
        if rgb_cache_dir:
            if cache_dir:
                raise ValueError('Choose legacy combined cache or independent stream caches')
            from uniwave.data.latent_cache import StreamLatentCache
            self.rgb_cache = StreamLatentCache(rgb_cache_dir, self, 'rgb', self.max_open_shards)
            self.action_cache = StreamLatentCache(action_cache_dir, self, 'action', self.max_open_shards)
            self.rgb_cache_manifest, self.action_cache_manifest = self.rgb_cache.manifest, self.action_cache.manifest
            if (not self.rgb_cache_manifest.get('vae_sha256') or
                    self.rgb_cache_manifest['vae_sha256'] != self.action_cache_manifest.get('vae_sha256')):
                raise ValueError('RGB/action VAE weights must be identical')
        if self.cache_root:
            manifest_path = self.cache_root / 'manifest.json'
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text())
                if manifest['dataset_fingerprint'] != self.fingerprint:
                    raise ValueError('Cache dataset fingerprint mismatch')
                if manifest['samples'] != len(self) or not manifest.get('complete'):
                    raise ValueError('Cache is incomplete or has the wrong sample count')
                self.cache_manifest = manifest
                self.cache_ends = np.array([shard['stop'] for shard in manifest['shards']])
                last = 0
                for shard in manifest['shards']:
                    if shard['start'] != last or shard['stop'] <= last:
                        raise ValueError('Cache shards are not contiguous')
                    last = shard['stop']
                if last != len(self):
                    raise ValueError('Cache coverage mismatch')
            elif cache_required:
                raise FileNotFoundError(manifest_path)
        elif cache_required and not self.rgb_cache:
            raise ValueError('cache_required needs cache_dir')

    def __getstate__(self):
        state = self.__dict__.copy()
        for key in ('_numeric', '_decoders', '_rgb_frames', '_shards'):
            state[key] = OrderedDict()
        return state

    def __len__(self):
        count = int(self.ends[-1]) if len(self.ends) else 0
        return min(count, self.max_samples) if self.max_samples is not None else count

    def locate(self, index):
        index = int(index)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        ordinal = int(np.searchsorted(self.ends, index, side='right'))
        prior = int(self.ends[ordinal - 1]) if ordinal else 0
        return self.episode_ids[ordinal], (index - prior) * self.sample_stride

    def numeric_window(self, episode, start, require_terminal_state=True):
        meta = self.episodes[episode]
        key = (meta['data/chunk_index'], meta['data/file_index'])
        if key not in self._numeric:
            path = self.root / self.info['data_path'].format(chunk_index=key[0], file_index=key[1])
            table = pq.read_table(path, columns=['action', 'observation.state', 'index', 'episode_index'])
            rows = np.asarray(table['index'])
            if not np.array_equal(rows, np.arange(rows[0], rows[0] + len(rows))):
                raise ValueError(f'Noncontiguous data rows: {path}')
            action = np.asarray(table['action'].combine_chunks().values).reshape(-1, 16)
            state = np.asarray(table['observation.state'].combine_chunks().values).reshape(-1, 16)
            self._numeric[key] = (int(rows[0]), action, state, np.asarray(table['episode_index']))
            if len(self._numeric) > 3:
                self._numeric.popitem(last=False)
        first, action, state, ids = self._numeric[key]
        origin = meta['dataset_from_index'] - first
        state_count = self.horizon + int(require_terminal_state)
        action_rows = origin + self.window_indices(episode, start, range(self.horizon))[0]
        state_rows = origin + self.window_indices(episode, start, range(state_count))[0]
        if (action_rows.min() < 0 or state_rows.max() >= len(ids)
                or not np.all(ids[action_rows] == episode) or not np.all(ids[state_rows] == episode)):
            raise ValueError('Numeric window crosses an episode boundary')
        a = torch.from_numpy(action[action_rows].copy())
        s = torch.from_numpy(state[state_rows].copy())
        if not torch.isfinite(a).all() or not torch.isfinite(s).all():
            raise ValueError('Nonfinite EEF label')
        for value in (a, s):
            for offset in (3, 11):
                if torch.max(torch.abs(torch.linalg.vector_norm(value[:, offset:offset+4], dim=-1) - 1)) > 1e-3:
                    raise ValueError('EEF quaternion is not unit length')
        return a, s

    def window_indices(self, episode, start, offsets):
        return episode_frame_indices(self.episodes[episode]['length'], start, offsets)

    def _rgb(self, episode, start):
        from torchcodec.decoders import VideoDecoder
        meta = self.episodes[episode]
        requested = self.window_indices(episode, start, self.video_sample_indices)[0].tolist()
        missing = list(dict.fromkeys(i for i in requested if (episode, i) not in self._rgb_frames))
        if not self.rgb_frame_cache_size:
            missing = requested
        views = []
        for camera in CAMERAS:
            if not missing:
                break
            key = f'videos/observation.images.{camera}'
            path = self.root / self.info['video_path'].format(video_key=f'observation.images.{camera}',
                        chunk_index=meta[key + '/chunk_index'], file_index=meta[key + '/file_index'])
            if str(path) not in self._decoders:
                self._decoders[str(path)] = VideoDecoder(str(path), num_ffmpeg_threads=1)
                if len(self._decoders) > 6:
                    self._decoders.popitem(last=False)
            decoder = self._decoders[str(path)]
            self._decoders.move_to_end(str(path))
            offset = meta[key + '/from_timestamp'] * self.info['fps']
            if abs(round(offset) - offset) > 1e-4:
                raise ValueError('Video start timestamp is not frame aligned')
            indices = [round(offset) + i for i in missing]
            views.append(decoder.get_frames_at(indices=indices).data)
        if not self.rgb_frame_cache_size:
            return compose_rgb_frames(torch.stack(views))
        if missing:
            composed = compose_rgb_frames(torch.stack(views))
            for offset, frame in enumerate(missing):
                self._rgb_frames[(episode, frame)] = composed[:, offset].clone()
        result = torch.stack([self._rgb_frames[(episode, frame)] for frame in requested], dim=1)
        for frame in requested:
            self._rgb_frames.move_to_end((episode, frame))
        while len(self._rgb_frames) > self.rgb_frame_cache_size:
            self._rgb_frames.popitem(last=False)
        return result

    def _context(self, episode):
        task = self.episodes[episode]['tasks'][0]
        prompt = PROMPT.format(task=task)
        digest = hashlib.sha256(prompt.encode()).hexdigest()
        if digest not in self._texts:
            path = self.text_cache / f'{digest}.t5_len128.wan22ti2v5b.pt'
            data = torch.load(path, map_location='cpu', weights_only=True)
            context, mask = data['context'], data['mask'].bool()
            if context.shape != (128, 4096) or mask.shape != (128,) or not torch.isfinite(context).all():
                raise ValueError(f'Invalid T5 cache: {path}')
            self._texts[digest] = (context, mask)
        context, mask = self._texts[digest]
        return context.clone(), mask.clone()

    def _latent(self, index):
        ordinal = int(np.searchsorted(self.cache_ends, index, side='right'))
        shard = self.cache_manifest['shards'][ordinal]
        if ordinal not in self._shards:
            path = self.cache_root / shard['path']
            if path.stat().st_size != shard['bytes']:
                raise ValueError(f'Cache size mismatch: {path}')
            array = np.load(path, mmap_mode='r', allow_pickle=False)
            expected_dtype = np.uint16 if self.cache_manifest['dtype'] == 'bfloat16_uint16' else np.float16
            if list(array.shape) != shard['shape'] or array.dtype != expected_dtype:
                raise ValueError(f'Cache shape/dtype mismatch: {path}')
            self._shards[ordinal] = array
            if len(self._shards) > self.max_open_shards:
                self._shards.popitem(last=False)
        value = self._shards[ordinal][index - shard['start']].copy()
        rgb, action = torch.from_numpy(value[0]), torch.from_numpy(value[1])
        if value.dtype == np.uint16:
            rgb, action = rgb.view(torch.bfloat16), action.view(torch.bfloat16)
        return rgb, action

    def __getitem__(self, index):
        episode, start = self.locate(index)
        action, state = self.numeric_window(episode, start)
        result = {'idx': int(index), 'episode_index': episode, 'frame_index': start,
                  'action': action, 'proprio': state,
                  'action_is_pad': torch.from_numpy(self.window_indices(episode, start, range(self.horizon))[1]),
                  'image_is_pad': torch.from_numpy(self.window_indices(episode, start, self.video_sample_indices)[1]),
                  'proprio_is_pad': torch.from_numpy(self.window_indices(episode, start, range(self.horizon + 1))[1])}
        if self.require_text:
            result['context'], result['context_mask'] = self._context(episode)
        if self.rgb_cache:
            result['video_latents'] = self.rgb_cache[int(index)]
            result['action_image_latents'] = self.action_cache[int(index)]
        elif self.cache_manifest:
            result['video_latents'], result['action_image_latents'] = self._latent(int(index))
        else:
            result['video'] = self._rgb(episode, start)
            keyframes = self.action_timing.select_keyframes(action)
            result['action_video'] = self.codec.encode_video(state[0].unsqueeze(0), keyframes.unsqueeze(0))[0]
        return result


class RoboDojoEncodingDataset(torch.utils.data.Dataset):
    """Materialize only the requested stream; never decode RGB for action-only encoding."""
    def __init__(self, base, stream='both'):
        if stream not in ('both', 'rgb', 'action'):
            raise ValueError('Invalid encoding stream')
        self.base, self.stream = base, stream

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        episode, start = self.base.locate(index)
        result = {'idx': int(index)}
        if self.stream in ('both', 'rgb'):
            result['video'] = self.base._rgb(episode, start)
        if self.stream in ('both', 'action'):
            action, state = self.base.numeric_window(episode, start)
            keyframes = self.base.action_timing.select_keyframes(action)
            result['action_video'] = self.base.codec.encode_video(state[:1], keyframes.unsqueeze(0))[0]
        return result
