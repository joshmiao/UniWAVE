import hashlib
import os
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Optional
import time
import numpy as np
import torch
import torchvision.transforms.functional as transforms_F
from contextlib import contextmanager

from omegaconf import DictConfig, OmegaConf

from hydra.utils import instantiate
from .base_lerobot_dataset import BaseLerobotDataset
from .vae_latent_cache import (
    VaeLatentCache,
    VaeLatentCacheError,
    VaeLatentCacheUnavailable,
    build_dataset_contract,
    canonical_json_sha256,
)
from .utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from ..dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from fastwam.utils.logging_config import get_logger
from fastwam.utils import misc, pytorch_utils
from accelerate import PartialState
logger = get_logger(__name__)


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


@lru_cache(maxsize=128)
def _load_text_embedding(cache_path: str):
    payload = torch.load(cache_path, map_location="cpu")
    return payload["context"], payload["mask"].bool()


class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[384, 640],
        camera_key=None,
        processor=None,
        text_embedding_cache_dir=None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.05,
        is_training_set=False,
        global_sample_stride=1,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal", # "horizontal", "vertical", "robotwin", or None
        override_instruction: Optional[str] = None, # whether to hardcode a specific instruction for all samples, for debugging
        split_seed: int = 42,
        vae_latent_cache_dir: Optional[str] = None,
        vae_latent_cache_vae_sha256: Optional[str] = None,
        vae_latent_cache_required: bool = False,
        vae_latent_cache_max_open_shards: int = 32,
    ):
        if OmegaConf.is_config(shape_meta):
            shape_meta_container = OmegaConf.to_container(shape_meta, resolve=True)
        else:
            shape_meta_container = deepcopy(shape_meta)
        image_shape_meta = {"images": deepcopy(shape_meta_container["images"])}

        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio
        self.split_seed = int(split_seed)

        assert (num_frames - 1) % self.action_video_freq_ratio == 0,\
            f"num_frames-1 must be divisible by action_video_freq_ratio, got {num_frames - 1} and {self.action_video_freq_ratio}"
        assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0,\
            f"video frames must be divisible by 4 for tokenization, got {(num_frames - 1) // self.action_video_freq_ratio}"
        self.video_sample_indices = list(range(0, num_frames, self.action_video_freq_ratio))

        self.lerobot_dataset = BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            shape_meta=deepcopy(shape_meta_container),
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            seed=self.split_seed,
            global_sample_stride=global_sample_stride,
            image_obs_indices=self.video_sample_indices,
        )

        self.camera_key = camera_key
        self.lerobot_dataset._set_return_images(True)

        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        if self.text_embedding_cache_dir is not None:
            os.makedirs(self.text_embedding_cache_dir, exist_ok=True)
        self.context_len = context_len
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction
        self._vae_latent_cache = None
        self._vae_latent_cache_skips_video = False

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(
            args={"mean": 0.5, "std": 0.5},
        )
        if processor is not None:
            if isinstance(processor, DictConfig):
                processor = instantiate(
                    processor,
                    num_image_steps=len(self.video_sample_indices),
                )
            elif hasattr(processor, "num_image_steps"):
                # Hydra normally instantiates nested targets before this dataset.
                processor.num_image_steps = len(self.video_sample_indices)
            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them.")
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    work_dir = misc.get_work_dir()
                    save_dataset_stats_to_json(dataset_stats, os.path.join(work_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)

        if processor is not None and hasattr(processor, "image_preprocess_contract"):
            processor_image_preprocessing = processor.image_preprocess_contract()
        elif processor is None:
            processor_image_preprocessing = None
        else:
            processor_image_preprocessing = {
                "processor_class": (
                    f"{processor.__class__.__module__}."
                    f"{processor.__class__.__qualname__}"
                ),
                "repr": repr(processor),
            }
        decoder_backends = [
            str(dataset.video_backend)
            for dataset in self.lerobot_dataset.multi_dataset._datasets
        ]
        processor_image_preprocessing = {
            "processor": processor_image_preprocessing,
            "decoder_backends": decoder_backends,
            "robot_video_composition_version": 1,
        }
        self.vae_latent_cache_contract = build_dataset_contract(
            dataset_dirs=dataset_dirs,
            shape_meta=image_shape_meta,
            num_frames=num_frames,
            video_sample_indices=self.video_sample_indices,
            video_size=video_size,
            concat_multi_camera=concat_multi_camera,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            global_sample_stride=global_sample_stride,
            split_seed=self.split_seed,
            processor_image_preprocessing=processor_image_preprocessing,
            preprocessing_sources=[
                Path(__file__).resolve(),
                Path(__file__).resolve().parent / "base_lerobot_dataset.py",
                Path(__file__).resolve().parent
                / "processors"
                / "fastwam_processor.py",
                Path(__file__).resolve().parent
                / "transforms"
                / "image.py",
                Path(__file__).resolve().parent
                / "lerobot"
                / "lerobot_dataset.py",
                Path(__file__).resolve().parents[1] / "dataset_utils.py",
                Path(__file__).resolve().parents[2]
                / "models"
                / "wan22"
                / "wan_video_vae.py"
            ],
        )
        self.vae_latent_cache_contract_sha256 = canonical_json_sha256(
            self.vae_latent_cache_contract
        )

        cache_requested = (
            vae_latent_cache_dir is not None
            and str(vae_latent_cache_dir).strip() != ""
        )
        if cache_requested and any(int(size) % 16 != 0 for size in video_size):
            raise ValueError(
                "Wan VAE cache requires video_size dimensions divisible by 16, "
                f"got {video_size}"
            )
        if vae_latent_cache_required and not cache_requested:
            raise ValueError(
                "vae_latent_cache_required=true requires vae_latent_cache_dir"
            )
        if cache_requested:
            vae_sha256 = str(vae_latent_cache_vae_sha256 or "").lower()
            if (
                len(vae_sha256) != 64
                or any(char not in "0123456789abcdef" for char in vae_sha256)
            ):
                raise ValueError(
                    "vae_latent_cache_vae_sha256 must be a 64-character "
                    "lowercase hexadecimal SHA-256 when a cache is configured"
                )
            try:
                self._vae_latent_cache = VaeLatentCache(
                    vae_latent_cache_dir,
                    expected_num_samples=len(self.lerobot_dataset),
                    expected_dataset_contract_sha256=(
                        self.vae_latent_cache_contract_sha256
                    ),
                    expected_vae_sha256=vae_sha256,
                    expected_sample_shape=(
                        48,
                        1 + (len(self.video_sample_indices) - 1) // 4,
                        int(video_size[0]) // 16,
                        int(video_size[1]) // 16,
                    ),
                    max_open_shards=vae_latent_cache_max_open_shards,
                )
            except VaeLatentCacheUnavailable:
                if vae_latent_cache_required:
                    raise
                logger.warning(
                    "Complete VAE latent cache is unavailable at %s; "
                    "falling back to online video decoding and VAE encoding.",
                    vae_latent_cache_dir,
                )
            except VaeLatentCacheError:
                # A published-but-incompatible or corrupt cache is never
                # silently ignored, even when cache use itself is optional.
                raise
            else:
                # Evaluation consumes the ground-truth video for metrics and
                # visualizations, so only the training split skips decoding.
                if is_training_set:
                    self.lerobot_dataset._set_return_images(False)
                    self._vae_latent_cache_skips_video = True
                logger.info(
                    "Using validated VAE latent cache: %s "
                    "(dataset_contract_sha256=%s)",
                    vae_latent_cache_dir,
                    self.vae_latent_cache_contract_sha256,
                )

    def __len__(self):
        return len(self.lerobot_dataset)

    def _prepare_video(self, sample, image_is_pad):
        video = sample["pixel_values"]
        num_cameras = 1
        if video.ndim == 5:
            num_cameras, T_video, C, H, W = video.shape
        else:
            if video.ndim != 4:
                raise ValueError(
                    "Expected video to have shape [T, C, H, W] or "
                    f"[N, T, C, H, W], got {tuple(video.shape)}"
                )
            T_video, C, H, W = video.shape
        expected_video_frames = len(self.video_sample_indices)
        if (
            T_video != expected_video_frames
            or image_is_pad.shape[0] != expected_video_frames
        ):
            raise ValueError(
                "Sparse video query returned an unexpected temporal length: "
                f"video={T_video}, image_is_pad={image_is_pad.shape[0]}, "
                f"expected={expected_video_frames}."
            )

        video = video.view(num_cameras, T_video, C, H, W)
        if self.concat_multi_camera == "robotwin":
            if num_cameras != 3:
                raise ValueError(
                    "`concat_multi_camera='robotwin'` requires exactly 3 "
                    f"cameras, got {num_cameras}"
                )
            cam_top = transforms_F.resize(
                video[0],
                size=[256, 320],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            cam_left = transforms_F.resize(
                video[1],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            cam_right = transforms_F.resize(
                video[2],
                size=[128, 160],
                interpolation=transforms_F.InterpolationMode.BILINEAR,
                antialias=True,
            )
            bottom = torch.cat([cam_left, cam_right], dim=-1)
            video = torch.cat([cam_top, bottom], dim=-2)
        elif num_cameras > 1:
            if self.concat_multi_camera == "horizontal":
                video = torch.cat(
                    [video[index] for index in range(num_cameras)], dim=-1
                )
            elif self.concat_multi_camera == "vertical":
                video = torch.cat(
                    [video[index] for index in range(num_cameras)], dim=-2
                )
            else:
                raise ValueError(
                    f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                    "Expected one of: horizontal, vertical, robotwin."
                )
        else:
            video = video.squeeze(0)

        video = self.resize_transform(video)
        video = self.crop_transform(video)
        video = self.normalize_transform(video)
        return video.permute(1, 0, 2, 3)

    def _get(self, idx):
        sample_idx = idx
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            sample = self.lerobot_dataset[sample_idx]

            if not self.skip_padding_as_possible:
                break

            action_is_pad = sample["action_is_pad"]
            image_is_pad = sample["image_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"]
            has_pad = False
            if bool(action_is_pad.any().item()):
                has_pad = True
            if bool(image_is_pad.any().item()):
                has_pad = True
            if bool(proprio_is_pad.any().item()):
                has_pad = True

            if not has_pad or attempt >= self.max_padding_retry:
                break

            sample_idx = np.random.randint(len(self.lerobot_dataset))

        actual_sample_idx = sample["idx"]
        if isinstance(actual_sample_idx, torch.Tensor):
            actual_sample_idx = actual_sample_idx.item()
        actual_sample_idx = int(actual_sample_idx)
        if actual_sample_idx != int(sample_idx):
            raise RuntimeError(
                "LeRobot sample index changed unexpectedly: "
                f"requested={sample_idx} returned={actual_sample_idx}"
            )

        image_is_pad = sample["image_is_pad"]
        expected_video_frames = len(self.video_sample_indices)
        if image_is_pad.shape[0] != expected_video_frames:
            raise ValueError(
                "Sparse video padding mask returned an unexpected temporal "
                f"length: actual={image_is_pad.shape[0]} "
                f"expected={expected_video_frames}."
            )
        if not self._vae_latent_cache_skips_video:
            video = self._prepare_video(sample, image_is_pad)
        else:
            if "pixel_values" in sample:
                raise RuntimeError(
                    "validated VAE cache path unexpectedly decoded video"
                )
            video = None
        if self._vae_latent_cache is None:
            video_latents = None
        else:
            # Use the actual index selected after the optional padding retry.
            video_latents = self._vae_latent_cache[actual_sample_idx]

        # Proxy (from lerobot):
        #   action: [num_frames-1, action_dim] # start from t0, except the last frame
        #   proprio: [num_frames, proprio_dim] # start from t0 to the last frame, aligned with video frames
        action = sample["action"] # [T-1, action_dim]
        proprio = sample["proprio"][:-1, :] # [T-1, state_dim]， to align with action
        if expected_video_frames <= 1:
            raise ValueError(
                f"`video` must have at least 2 frames, got {expected_video_frames}"
            )
        if action.shape[0] % (expected_video_frames - 1) != 0:
            raise ValueError(
                "`action` horizon must be divisible by `video` transitions, "
                f"got {action.shape[0]} and {expected_video_frames - 1}"
            )

        task = sample["instruction"]

        # FIXME
        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)

        context, context_mask = self._get_cached_text_context(instruction)
        # NOTE: to keep consistent with wan2.2's behavior
        context[~context_mask] = 0.0
        context_mask = torch.ones_like(context_mask)

        data = {
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            "context": context,
            "context_mask": context_mask,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
        }
        if video is not None:
            data["video"] = video
        if video_latents is not None:
            data["video_latents"] = video_latents
        return data

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(cache_dir, f"{hashed}.t5_len{self.context_len}.wan22ti2v5b.pt")
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run scripts/precompute_text_embeds.py first."
            )
        context, context_mask = _load_text_embedding(cache_path)
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        # The caller masks the context in place, so cached tensors must not be
        # returned directly.
        return context.clone(), context_mask.clone()

    def __getitem__(self, idx):
        return self._get(idx)
