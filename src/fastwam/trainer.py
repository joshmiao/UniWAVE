import atexit
import base64
import binascii
import copy
import ctypes
import errno
import hashlib
import inspect
import json
import logging
import os
import random
import re
import shutil
import stat
import sys
import time
from contextlib import contextmanager
from math import ceil, isfinite
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedType, gather_object
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .models.wan22.lora import normalize_lora_config
from .utils.checkpoint_paths import training_state_subdir
from .utils.fs import ensure_dir
from .utils.logging_config import get_logger, setup_logging
from .utils.pytorch_utils import set_global_seed
from .utils.samplers import ResumableEpochSampler
from .utils.video_io import save_mp4
from .utils.video_metrics import pil_frames_to_video_tensor, video_psnr, video_ssim

logger = get_logger(__name__)

_TRAINER_STATE_SCHEMA_VERSION = 2
_TRAINER_STATE_FILE = "trainer_state.json"
_TRAINER_STATE_COMPLETE_FILE = "_FASTWAM_STATE_COMPLETE.json"
_CHECKPOINT_PRUNE_SCHEMA_VERSION = 1
_CHECKPOINT_PRUNE_MARKER_RE = re.compile(r"\.prune_(step_[0-9]+)\.json")
_CHECKPOINT_PRUNE_TEMP_RE = re.compile(
    r"\.prune_(step_[0-9]+)\.json\.incomplete"
)
_CHECKPOINT_STEP_RE = re.compile(r"step_([0-9]+)")


def _gradient_clip_value(value) -> float:
    if isinstance(value, bool):
        raise ValueError("max_grad_norm must be a finite nonnegative number")
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("max_grad_norm must be a finite nonnegative number") from error
    if not isfinite(value) or value < 0:
        raise ValueError("max_grad_norm must be a finite nonnegative number")
    return value


def _configure_deepspeed_clipping(accelerator, max_grad_norm) -> None:
    if accelerator.distributed_type != DistributedType.DEEPSPEED:
        return
    plugin = accelerator.state.deepspeed_plugin
    value = _gradient_clip_value(max_grad_norm)
    # Accelerator.backward calls engine.step before clip_grad_norm_; the latter
    # only reports the norm under DeepSpeed. Configure clipping before prepare.
    plugin.gradient_clipping = value
    plugin.deepspeed_config["gradient_clipping"] = value
    plugin.hf_ds_config.config["gradient_clipping"] = value


def _verify_deepspeed_clipping(accelerator, engine, max_grad_norm):
    if accelerator.distributed_type != DistributedType.DEEPSPEED:
        return None
    expected = _gradient_clip_value(max_grad_norm)
    engine_value = engine.gradient_clipping()
    optimizer_value = getattr(engine.optimizer, "clip_grad", None)
    if engine_value != expected or optimizer_value != expected:
        raise RuntimeError(
            "DeepSpeed gradient clipping differs from max_grad_norm: "
            f"configured={expected}, engine={engine_value}, optimizer={optimizer_value}"
        )
    return expected


def _rename_directory_noreplace(source: str, target: str) -> None:
    """Atomically publish a state directory without replacing any target."""
    try:
        renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError as exc:
        raise RuntimeError(
            "Atomic no-clobber FastWAM state publication requires renameat2"
        ) from exc
    renameat2.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    renameat2.restype = ctypes.c_int
    result = renameat2(
        -100,
        os.fsencode(source),
        -100,
        os.fsencode(target),
        1,
    )
    if result == 0:
        return

    error_number = ctypes.get_errno()
    if error_number not in {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}:
        raise OSError(error_number, os.strerror(error_number), target)

    # CephFS can reject RENAME_NOREPLACE for directories even though its
    # ordinary rename remains atomic. FastWAM launchers hold an exclusive
    # per-run lock, so a second destination check makes the portable fallback
    # safe from another supported writer.
    if os.path.lexists(target):
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), target)
    os.rename(source, target)


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    flags |= getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class TrainingStageProfiler:
    """Sampled low-overhead timers for training-stage attribution."""

    CUDA_STAGE_NAMES = (
        "build_inputs_cuda",
        "vae_encode_cuda",
        "forward_loss_cuda",
        "backward_cuda",
        "clip_optimizer_cuda",
    )
    HOST_STAGE_NAMES = (
        "data_wait_host",
        "train_step_wall",
    )

    def __init__(self, cfg, *, device: torch.device):
        cfg = cfg or {}
        if isinstance(cfg, DictConfig):
            cfg = OmegaConf.to_container(cfg, resolve=True)
        if not isinstance(cfg, dict):
            raise TypeError("`stage_profile` must resolve to a mapping.")
        self.enabled = bool(cfg.get("enabled", False))
        self.log_every = int(cfg.get("log_every", 10))
        self.warmup_steps = int(cfg.get("warmup_steps", 5))
        self.nvtx = bool(cfg.get("nvtx", False))
        self.output = str(cfg.get("output", "tensorboard")).strip().lower()
        if self.log_every < 1:
            raise ValueError("`stage_profile.log_every` must be a positive integer.")
        if self.warmup_steps < 0:
            raise ValueError("`stage_profile.warmup_steps` must be non-negative.")
        if self.output not in {"log", "tensorboard", "both"}:
            raise ValueError(
                "`stage_profile.output` must be one of "
                f"['log', 'tensorboard', 'both'], got {self.output!r}."
            )

        self.device = torch.device(device)
        self._collecting = False
        self._cuda_events: dict[
            str, list[tuple[torch.cuda.Event, torch.cuda.Event]]
        ] = {}
        self._cpu_cuda_ms: dict[str, float] = {}
        self._host_ms: dict[str, float] = {}
        self._step_wall_start: float | None = None

    @property
    def collecting(self) -> bool:
        return self._collecting

    def begin_step(self, relative_optimizer_step: int) -> None:
        if self._collecting:
            return
        relative_optimizer_step = int(relative_optimizer_step)
        should_collect = (
            self.enabled
            and relative_optimizer_step >= self.warmup_steps
            and (
                (relative_optimizer_step - self.warmup_steps)
                % self.log_every
                == 0
            )
        )
        if not should_collect:
            return
        self._collecting = True
        self._cuda_events = {name: [] for name in self.CUDA_STAGE_NAMES}
        self._cpu_cuda_ms = {name: 0.0 for name in self.CUDA_STAGE_NAMES}
        self._host_ms = {name: 0.0 for name in self.HOST_STAGE_NAMES}
        self._step_wall_start = time.perf_counter()

    def add_host_seconds(self, name: str, seconds: float) -> None:
        if not self._collecting:
            return
        if name not in self._host_ms:
            raise KeyError(f"Unknown FastWAM host profiling stage: {name}")
        self._host_ms[name] += max(float(seconds), 0.0) * 1000.0

    @contextmanager
    def cuda_stage(self, name: str):
        if not self._collecting:
            yield
            return
        if name not in self._cuda_events:
            raise KeyError(f"Unknown FastWAM CUDA profiling stage: {name}")

        use_cuda_events = self.device.type == "cuda" and torch.cuda.is_available()
        if not use_cuda_events:
            started = time.perf_counter()
            try:
                yield
            finally:
                self._cpu_cuda_ms[name] += (
                    time.perf_counter() - started
                ) * 1000.0
            return

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        if self.nvtx:
            torch.cuda.nvtx.range_push(f"fastwam/{name}")
        start.record()
        try:
            yield
        finally:
            end.record()
            if self.nvtx:
                torch.cuda.nvtx.range_pop()
            self._cuda_events[name].append((start, end))

    def finish_step(self) -> dict[str, float] | None:
        if not self._collecting:
            return None
        if self._step_wall_start is None:
            raise RuntimeError("FastWAM stage profiler has no active step start.")
        if self.device.type == "cuda" and torch.cuda.is_available():
            # Resolve all event pairs with one synchronization after the optimizer.
            torch.cuda.synchronize(self.device)

        self._host_ms["train_step_wall"] += (
            time.perf_counter() - self._step_wall_start
        ) * 1000.0

        metrics = dict(self._host_ms)
        for name in self.CUDA_STAGE_NAMES:
            elapsed_ms = self._cpu_cuda_ms[name]
            elapsed_ms += sum(
                float(start.elapsed_time(end))
                for start, end in self._cuda_events[name]
            )
            metrics[name] = elapsed_ms

        self._collecting = False
        self._step_wall_start = None
        self._cuda_events = {}
        self._cpu_cuda_ms = {}
        self._host_ms = {}
        return metrics


class Wan22Trainer:
    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.save_every_seconds = float(
            OmegaConf.select(cfg, "save_every_seconds", default=0)
        )
        if self.save_every_seconds < 0:
            raise ValueError("save_every_seconds must be non-negative")
        self._last_checkpoint_time = time.monotonic()
        max_checkpoints = OmegaConf.select(cfg, "max_checkpoints", default=None)
        self.max_checkpoints = (
            int(max_checkpoints) if max_checkpoints is not None else None
        )
        if self.max_checkpoints is not None and self.max_checkpoints < 1:
            raise ValueError("max_checkpoints must be null or a positive integer")
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = _gradient_clip_value(cfg.max_grad_norm)
        self.seed = int(cfg.seed)
        self.trainable_scope = str(
            OmegaConf.select(cfg, "trainable_scope", default="dit")
        ).strip().lower()
        if self.trainable_scope not in {"dit", "action_io", "lora"}:
            raise ValueError(
                "`trainable_scope` must be one of ['dit', 'action_io', 'lora'], got "
                f"{self.trainable_scope!r}."
            )
        lora_config = OmegaConf.select(cfg, "lora", default=None)
        if isinstance(lora_config, DictConfig):
            lora_config = OmegaConf.to_container(lora_config, resolve=True)
        self.lora_config = normalize_lora_config(lora_config)
        if self.trainable_scope == "lora" and self.lora_config is None:
            raise ValueError(
                "`trainable_scope=lora` requires an explicit enabled `lora` config."
            )
        if self.trainable_scope != "lora" and self.lora_config is not None:
            raise ValueError(
                "An enabled `lora` config requires `trainable_scope=lora`."
            )

        initialization_provenance = OmegaConf.select(
            cfg,
            "initialization_provenance",
            default=None,
        )
        initialization_provenance_b64 = OmegaConf.select(
            cfg,
            "initialization_provenance_b64",
            default=None,
        )
        if (
            initialization_provenance is not None
            and initialization_provenance_b64 is not None
        ):
            raise ValueError(
                "Set at most one of `initialization_provenance` and "
                "`initialization_provenance_b64`."
            )
        if initialization_provenance_b64 is not None:
            if not isinstance(initialization_provenance_b64, str):
                raise TypeError(
                    "`initialization_provenance_b64` must be null or a string."
                )
            try:
                encoded = initialization_provenance_b64.encode("ascii")
                encoded += b"=" * (-len(encoded) % 4)
                decoded = base64.urlsafe_b64decode(encoded).decode("utf-8")
                initialization_provenance = json.loads(decoded)
            except (
                binascii.Error,
                UnicodeEncodeError,
                UnicodeDecodeError,
                ValueError,
                json.JSONDecodeError,
            ) as exc:
                raise ValueError(
                    "`initialization_provenance_b64` is not valid URL-safe "
                    "base64-encoded JSON."
                ) from exc
        if isinstance(initialization_provenance, DictConfig):
            initialization_provenance = OmegaConf.to_container(
                initialization_provenance,
                resolve=True,
            )
        if initialization_provenance is not None and not isinstance(
            initialization_provenance,
            dict,
        ):
            raise TypeError(
                "`initialization_provenance` must be null or resolve to a mapping."
            )
        self.initialization_provenance = copy.deepcopy(
            initialization_provenance
        )
        # Validate that provenance can be persisted in trainer/checkpoint JSON.
        json.dumps(
            self.initialization_provenance,
            ensure_ascii=True,
            sort_keys=True,
        )

        self.resume = cfg.resume
        self.weight_checkpoint_init_scope = str(
            OmegaConf.select(
                cfg,
                "weight_checkpoint_init_scope",
                default="all",
            )
        ).strip().lower()
        if self.weight_checkpoint_init_scope not in {"all", "video"}:
            raise ValueError(
                "`weight_checkpoint_init_scope` must be one of "
                "['all', 'video'], got "
                f"{self.weight_checkpoint_init_scope!r}."
            )
        if self.weight_checkpoint_init_scope == "video" and not self.resume:
            raise ValueError(
                "`weight_checkpoint_init_scope=video` requires a weights "
                "checkpoint or a full-state resume directory."
            )
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)
        self.tensorboard_enabled = bool(
            OmegaConf.select(cfg, "tensorboard.enabled", default=False)
        )
        self.tensorboard_dir = OmegaConf.select(
            cfg, "tensorboard.dir", default=None
        )

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )
        _configure_deepspeed_clipping(self.accelerator, self.max_grad_norm)
        self.stage_profiler = TrainingStageProfiler(
            OmegaConf.select(cfg, "stage_profile", default={}),
            device=self.accelerator.device,
        )

        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            getattr(self.accelerator.state.deepspeed_plugin, "deepspeed_config", {}).get("zero_optimization", {}).get("stage", "none"),
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)
        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")

        self.model.initialization_provenance = copy.deepcopy(
            self.initialization_provenance
        )

        # A weights-only checkpoint must be loaded before DeepSpeed constructs
        # the optimizer. Otherwise its FP32 master parameters still contain the
        # pre-checkpoint initialization and can overwrite the loaded weights on
        # the first optimizer step. Full Accelerate state directories remain a
        # post-prepare restore.
        self._weight_checkpoint_loaded_before_prepare = False
        self._load_weight_checkpoint_before_prepare()

        if (
            bool(getattr(self.model, "lora_enabled", False))
            and self.lora_config is None
        ):
            raise RuntimeError(
                "A LoRA weights checkpoint requires an explicit matching `lora` "
                "training config and `trainable_scope=lora`; refusing to silently "
                "switch to dense or action_io training."
            )

        # Weight-only warm starts are loaded first so a dense phase-1
        # checkpoint retains its strict legacy path.  Full-state resumes have
        # no .pt load here, so this explicit config still reconstructs the
        # exact LoRA topology before DeepSpeed creates model/master weights.
        if self.lora_config is not None:
            configure_lora = getattr(self.model, "configure_lora", None)
            if configure_lora is None:
                raise RuntimeError(
                    "The selected model does not implement FastWAM LoRA."
                )
            configure_lora(**self.lora_config, init_seed=self.seed)

        # Freeze non-trainable modules before optimizer/deepspeed initialization.
        # DeepSpeed must see the final parameter set when it builds optimizer state.
        self._apply_dit_only_train_mode(
            self.model,
            trainable_scope=self.trainable_scope,
        )
        trainable_named_params = [
            (name, parameter)
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        ]
        trainable_params = [parameter for _, parameter in trainable_named_params]
        if not trainable_params:
            raise RuntimeError(
                f"FastWAM trainable scope {self.trainable_scope!r} selected no parameters."
            )
        if len({id(parameter) for parameter in trainable_params}) != len(
            trainable_params
        ):
            raise RuntimeError("FastWAM optimizer parameter selection contains aliases.")
        trainable_names = [name for name, _ in trainable_named_params]
        trainable_name_summary = (
            trainable_names
            if len(trainable_names) <= 16
            else [*trainable_names[:8], f"... ({len(trainable_names) - 8} more)"]
        )
        logger.info(
            "FastWAM trainable scope=%s tensors=%d parameters=%d names=%s",
            self.trainable_scope,
            len(trainable_params),
            sum(parameter.numel() for parameter in trainable_params),
            trainable_name_summary,
        )
        self.optimizer = torch.optim.AdamW(
            (self.model.optimizer_parameter_groups(trainable_named_params)
             if hasattr(self.model, "optimizer_parameter_groups") else trainable_params),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )

        if hasattr(self.model, "optimizer_step_pre_hook"):
            self.optimizer.register_step_pre_hook(self.model.optimizer_step_pre_hook)

        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        warmup_steps = int(total_train_steps * 0.05)
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=total_train_steps,
            warmup_steps=warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        from fastwam.utils.checkpoint_paths import validate_native_layout
        self.state_dir = str(validate_native_layout(self.output_dir, cfg))
        self.eval_dir = os.path.join(self.output_dir, "eval")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.eval_dir)

        self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
            self.model, self.optimizer, self.train_loader, self.scheduler
        )
        self.effective_gradient_clipping = _verify_deepspeed_clipping(
            self.accelerator, self.model, self.max_grad_norm
        )
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self.tensorboard_writer = None
        self._tensorboard_eio_seen = False
        self._tensorboard_rebuild_attempted = False
        self._tensorboard_disabled = False
        self.progress_bar = None
        self._init_wandb()
        self._resume_or_load_checkpoint()
        # Restoring ZeRO optimizer state can restore its clip value too.
        _verify_deepspeed_clipping(self.accelerator, self.model, self.max_grad_norm)
        logger.info("Effective DeepSpeed gradient clipping: %s", self.effective_gradient_clipping)
        self._run_checked_phase(
            "enforce checkpoint retention",
            self._prune_old_checkpoints,
            main_process_only=True,
        )
        self._init_tensorboard()
        atexit.register(self._finish_loggers)

        val_size = len(self.val_dataset) if self.val_dataset is not None else len(self.train_dataset)
        logger.info("Train/val dataset size: %d/%d", len(self.train_dataset), val_size)

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        try:
            import wandb
        except ImportError as e:
            raise ImportError(
                "wandb logging is enabled in config (`wandb.enabled=true`) but wandb is not installed."
            ) from e

        self.wandb_run = wandb.init(
            entity=self.cfg.wandb.workspace,
            project=self.cfg.wandb.project,
            name=self.cfg.wandb.name,
            group=None if self.cfg.wandb.group in (None, "null", "") else str(self.cfg.wandb.group),
            mode=self.cfg.wandb.mode,
            dir=self.output_dir,
        )
        logger.info(
            "Initialized wandb run: workspace=%s project=%s name=%s",
            self.cfg.wandb.workspace,
            self.cfg.wandb.project,
            self.cfg.wandb.name,
        )

    def _wandb_log(self, payload: dict):
        if self.wandb_run is None:
            return
        self.wandb_run.log(payload, step=self.global_step)

    def _init_tensorboard(self, *, recovery=False):
        if not self.tensorboard_enabled or not self.accelerator.is_main_process:
            return
        if self.tensorboard_dir in (None, ""):
            raise ValueError(
                "TensorBoard logging is enabled but `tensorboard.dir` is empty."
            )
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            raise ImportError(
                "TensorBoard logging is enabled but the `tensorboard` package "
                "is not installed."
            ) from exc
        purge_step = self.global_step + 1 if self.global_step > 0 else 0
        try:
            # Recovery starts a new event file without purging valid prior events.
            kwargs = {} if recovery else {"purge_step": purge_step}
            self.tensorboard_writer = SummaryWriter(
                log_dir=str(self.tensorboard_dir), **kwargs
            )
        except OSError as exc:
            if exc.errno != errno.EIO:
                raise
            self._tensorboard_io_failed("create", exc)
            return
        logger.info(
            "Initialized TensorBoard writer: dir=%s purge_step=%s",
            self.tensorboard_dir,
            None if recovery else purge_step,
        )

    def _tensorboard_io_failed(self, operation, exc):
        writer, self.tensorboard_writer = self.tensorboard_writer, None
        self._tensorboard_eio_seen = True
        self._tensorboard_disabled = self._tensorboard_rebuild_attempted
        logger.warning(
            "TensorBoard EIO: step=%s path=%s op=%s errno=%s; %s; "
            "telemetry may be incomplete, partial payload will not be replayed",
            self.global_step, self.tensorboard_dir, operation, exc.errno,
            "disabled until process restart" if self._tensorboard_disabled
            else "writer detached; one rebuild allowed at next logging point",
        )
        if writer is not None:
            try:
                writer.close()
            except OSError as close_exc:
                if close_exc.errno != errno.EIO:
                    raise
                logger.warning(
                    "TensorBoard EIO: step=%s path=%s op=close-detached errno=%s",
                    self.global_step, self.tensorboard_dir, close_exc.errno,
                )

    def _tensorboard_log(self, payload: dict):
        if self._tensorboard_disabled:
            return
        if self.tensorboard_writer is None and self._tensorboard_eio_seen:
            self._tensorboard_rebuild_attempted = True
            self._init_tensorboard(recovery=True)
        if self.tensorboard_writer is None:
            return
        for name, value in payload.items():
            try:
                self.tensorboard_writer.add_scalar(name, value, self.global_step)
            except OSError as exc:
                if exc.errno != errno.EIO:
                    raise
                self._tensorboard_io_failed("add_scalar", exc)
                return

    def _log_metrics(self, payload: dict):
        self._wandb_log(payload)
        self._tensorboard_log(payload)

    def _record_stage_profile(self, payload: dict[str, float]) -> None:
        if not payload or not self.accelerator.is_main_process:
            return
        output = self.stage_profiler.output
        if output in {"log", "both"}:
            values = " ".join(
                f"{name}={float(value):.3f}"
                for name, value in sorted(payload.items())
            )
            logger.info("[profile] step=%d %s", self.global_step, values)
        if output in {"tensorboard", "both"}:
            self._log_metrics(payload)

    def _aggregate_stage_profile(
        self,
        local_metrics_ms: dict[str, float] | None,
    ) -> dict[str, float]:
        if not local_metrics_ms:
            return {}
        names = tuple(sorted(local_metrics_ms))
        values = []
        for name in names:
            value = float(local_metrics_ms[name])
            if not np.isfinite(value) or value < 0:
                raise RuntimeError(
                    f"Invalid FastWAM stage profile value {name}={value!r}."
                )
            values.append(value)
        local = torch.tensor(
            values,
            device=self.accelerator.device,
            dtype=torch.float32,
        ).reshape(1, -1)
        gathered = self.accelerator.gather(local).reshape(-1, len(names))
        means = gathered.mean(dim=0).tolist()
        maxima = gathered.max(dim=0).values.tolist()
        payload = {}
        for name, mean_value, max_value in zip(names, means, maxima):
            payload[f"profile/{name}_ms_mean"] = float(mean_value)
            payload[f"profile/{name}_ms_max"] = float(max_value)
        return payload

    def _profile_wall_start(self) -> float | None:
        if not self.stage_profiler.enabled:
            return None
        if self.accelerator.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.accelerator.device)
        return time.perf_counter()

    def _profile_wall_elapsed_ms(self, started: float | None) -> float | None:
        if started is None:
            return None
        if self.accelerator.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.accelerator.device)
        return (time.perf_counter() - started) * 1000.0

    def _finish_wandb(self):
        if self.wandb_run is None:
            return
        self.wandb_run.finish()
        self.wandb_run = None

    def _finish_loggers(self):
        active_exception = sys.exc_info()[0] is not None
        self._finish_wandb()
        if self.tensorboard_writer is not None:
            writer, self.tensorboard_writer = self.tensorboard_writer, None
            try:
                writer.close()
            except OSError as exc:
                if exc.errno == errno.EIO:
                    self._tensorboard_io_failed("close", exc)
                elif active_exception:
                    logger.warning("TensorBoard close failed during existing exception", exc_info=True)
                else:
                    raise
            except Exception:
                if not active_exception:
                    raise
                logger.warning("TensorBoard close failed during existing exception", exc_info=True)
        if getattr(self, "progress_bar", None) is not None:
            self.progress_bar.close()
            self.progress_bar = None

    def _build_loader(self, dataset, worker_init_fn=None):
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
        )

    def _assert_dataset_length_consistent(self, dataset, dataset_name: str):
        if not hasattr(dataset, "__len__"):
            raise TypeError(f"`{dataset_name}` must implement __len__ for rank consistency checks.")

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:")
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _estimate_total_train_steps(self) -> int:
        if self.max_steps is not None:
            return max(int(self.max_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError("`train_dataset` must implement __len__ when `max_steps` is None.")

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_epochs, 1)

    def _build_scheduler(self, scheduler_type, total_train_steps: int, warmup_steps: int = 0):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)

        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=self.learning_rate * 0.01,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining_steps)
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected one of: ['cosine', 'constant']."
            )

        if warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )

    def _estimate_eta(self):
        elapsed = max(time.perf_counter() - self.run_start_time, 1e-6)
        done_steps = max(self.global_step - self.run_start_step, 1)
        steps_per_sec = done_steps / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def _load_weight_checkpoint_before_prepare(self):
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            return
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        component_scope = getattr(
            self,
            "weight_checkpoint_init_scope",
            "all",
        )
        logger.info(
            "Loading weight checkpoint before optimizer setup: %s "
            "(component_scope=%s)",
            resume,
            component_scope,
        )
        if component_scope == "all":
            self.model.load_checkpoint(str(resume_path), optimizer=None)
        else:
            self.model.load_checkpoint(
                str(resume_path),
                optimizer=None,
                component_scope=component_scope,
            )
        model_provenance = getattr(
            self.model,
            "initialization_provenance",
            None,
        )
        if self.initialization_provenance is None and model_provenance is not None:
            if not isinstance(model_provenance, dict):
                raise TypeError(
                    "Checkpoint initialization provenance must resolve to a mapping."
                )
            self.initialization_provenance = copy.deepcopy(model_provenance)
        self._weight_checkpoint_loaded_before_prepare = True

    def _resume_or_load_checkpoint(self):
        resume = self.resume
        if not resume:
            return
        resume_path = Path(str(resume))
        if resume_path.is_dir():
            logger.info("Resuming full training state from directory: %s", resume)
            self.load_training_state(str(resume_path))
            return
        if not self._weight_checkpoint_loaded_before_prepare:
            raise RuntimeError(
                "Weights-only checkpoint was not loaded before DeepSpeed optimizer setup: "
                f"{resume}"
            )
        logger.warning(
            "Loaded .pt weights before DeepSpeed optimizer setup; "
            "optimizer/scheduler/step were not restored from the checkpoint."
        )

    def _set_dit_only_train_mode(self):
        logger.info(
            "Applying FastWAM trainable scope=%s and freezing all other components.",
            self.trainable_scope,
        )
        model = self.accelerator.unwrap_model(self.model)
        self._apply_dit_only_train_mode(
            model,
            trainable_scope=self.trainable_scope,
        )

    @staticmethod
    def _apply_dit_only_train_mode(model, trainable_scope: str = "dit"):
        model.eval()
        model.requires_grad_(False)
        configure = getattr(model, "configure_trainable_modules", None)
        if configure is not None:
            configure(trainable_scope=trainable_scope)
            return
        proprio_encoder = getattr(model, "proprio_encoder", None)

        if trainable_scope == "dit":
            model.dit.train()
            model.dit.requires_grad_(True)
            if proprio_encoder is not None:
                proprio_encoder.train()
                proprio_encoder.requires_grad_(True)
            return

        if trainable_scope == "action_io":
            action_expert = getattr(model, "action_expert", None)
            if action_expert is None:
                raise RuntimeError(
                    "FastWAM action_io scope requires `model.action_expert`."
                )
            action_encoder = getattr(action_expert, "action_encoder", None)
            action_head = getattr(action_expert, "head", None)
            if (
                action_encoder is None
                or action_head is None
                or proprio_encoder is None
            ):
                raise RuntimeError(
                    "FastWAM action_io scope requires action_encoder, action head, "
                    "and proprio_encoder modules."
                )
            action_encoder.train()
            action_encoder.requires_grad_(True)
            action_head.train()
            action_head.requires_grad_(True)
            proprio_encoder.train()
            proprio_encoder.requires_grad_(True)
            return

        if trainable_scope == "lora":
            if not bool(getattr(model, "lora_enabled", False)):
                raise RuntimeError(
                    "FastWAM lora scope requires LoRA to be configured before "
                    "optimizer/DeepSpeed initialization."
                )
            model.dit.train()
            lora_parameters = list(model.lora_parameters())
            if not lora_parameters:
                raise RuntimeError("FastWAM LoRA selected no adapter parameters.")
            for parameter in lora_parameters:
                parameter.requires_grad_(True)
            action_expert = getattr(model, "action_expert", None)
            if action_expert is None:
                raise RuntimeError(
                    "FastWAM lora scope requires `model.action_expert`."
                )
            # The small task-specific action I/O adapter stays dense in every
            # LoRA mode; only the selected DiT Linear modules are low-rank.
            for action_io_module in (
                getattr(action_expert, "action_encoder", None),
                getattr(action_expert, "head", None),
            ):
                if action_io_module is None:
                    raise RuntimeError(
                        "FastWAM lora scope requires action_encoder and action head."
                    )
                action_io_module.train()
                action_io_module.requires_grad_(True)
            if proprio_encoder is not None:
                proprio_encoder.train()
                proprio_encoder.requires_grad_(True)
            return

        raise ValueError(
            "`trainable_scope` must be one of ['dit', 'action_io', 'lora'], got "
            f"{trainable_scope!r}."
        )

    @staticmethod
    def _to_batched_eval_sample(sample):
        video = sample["video"]
        prompt = sample["prompt"]
        action = sample.get("action", None)
        proprio = sample.get("proprio", None)
        context = sample.get("context", None)
        context_mask = sample.get("context_mask", None)

        if not isinstance(video, torch.Tensor):
            raise TypeError(
                f"Expected tensor video for evaluation, got {type(video)}. "
                "Evaluation now expects `video` with shape [3,T,H,W] or [B,3,T,H,W]."
            )
        if video.ndim == 4:
            video = video.unsqueeze(0)
        if video.ndim != 5:
            raise ValueError(f"Expected video shape [3,T,H,W] or [B,3,T,H,W], got {tuple(video.shape)}")
        num_video_frames = video.shape[2]
        if num_video_frames <= 1:
            raise ValueError(f"`sample['video']` must have at least 2 frames for action evaluation, got {num_video_frames}")

        if isinstance(prompt, str):
            prompt = [prompt]
        elif isinstance(prompt, tuple):
            prompt = list(prompt)
        elif not isinstance(prompt, list):
            raise TypeError(f"Expected prompt type str/list[str], got {type(prompt)}")
        if len(prompt) != video.shape[0]:
            raise ValueError(f"Prompt batch mismatch: len(prompt)={len(prompt)} vs video batch={video.shape[0]}")

        action_horizon = None
        action = None
        if "action" in sample:
            action = sample["action"]
            if not isinstance(action, torch.Tensor):
                raise TypeError(
                    f"`sample['action']` must be a torch.Tensor, got {type(action)}"
                )
            if action.ndim == 2:
                action = action.unsqueeze(0)
            if action.ndim != 3:
                raise ValueError(f"`sample['action']` must be 3D [B, T, a_dim], got shape {tuple(action.shape)}")
            if action.shape[1] % (num_video_frames - 1) != 0:
                raise ValueError(f"`sample['action']` temporal dimension must be divisible by video frames-1={num_video_frames - 1}, got {action.shape[1]}")
            action_horizon = int(action.shape[1])

        proprio = None
        if "proprio" in sample:
            proprio = sample["proprio"]
            if not isinstance(proprio, torch.Tensor):
                raise TypeError(f"`sample['proprio']` must be a torch.Tensor, got {type(proprio)}")
            if proprio.ndim == 2:
                proprio = proprio.unsqueeze(0)
            if proprio.ndim != 3:
                raise ValueError(f"`sample['proprio']` must be 3D [B, T, d], got shape {tuple(proprio.shape)}")

        if context is not None or context_mask is not None:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must both exist in eval sample.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            if context.ndim != 3 or context_mask.ndim != 2:
                raise ValueError(
                    f"`context/context_mask` must be [B,L,D]/[B,L], got {tuple(context.shape)} and {tuple(context_mask.shape)}"
                )

        return {
            "video": video,
            "prompt": prompt,
            "action": action,
            "proprio": proprio,
            "context": context,
            "context_mask": context_mask,
            "action_horizon": action_horizon,
        }

    @torch.no_grad()
    def evaluate(self):
        if self.val_dataset is None:
            return None

        model = self.accelerator.unwrap_model(self.model)
        model.eval()

        # eval_index = (self.global_step + self.accelerator.process_index) % len(self.val_dataset)
        rng = torch.Generator(device="cpu").manual_seed(self.global_step + self.accelerator.process_index)
        eval_index = torch.randint(0, len(self.val_dataset), (1,), generator=rng).item()
        sample = self._to_batched_eval_sample(self.val_dataset[eval_index])

        # 1. training loss
        with self.accelerator.autocast():
            val_loss, _ = model.training_loss(sample)
            val_loss = val_loss.float().item()

        prompt = sample["prompt"][0]
        video0 = sample["video"][0] # Tensor [3, T, H, W] in (-1, 1)
        action = sample["action"][0] if "action" in sample and sample["action"] is not None else None
        proprio = sample["proprio"][0, 0] if "proprio" in sample and sample["proprio"] is not None else None # from [1, T, d] to [d]
        input_image = video0[:, 0].unsqueeze(0)
        _, num_frames, _, _ = video0.shape

        # 2. inference and video saving
        infer_kwargs = {
            "input_image": input_image,
            "num_frames": num_frames,
            "action": action,
            "action_horizon": sample['action_horizon'],
            "proprio": proprio,
            "text_cfg_scale": 1.0,
            "action_cfg_scale": 1.0,
            "num_inference_steps": self.eval_num_inference_steps,
            "seed": 42,
            "tiled": False,
        }
        if sample["context"] is not None:
            infer_kwargs["prompt"] = None
            infer_kwargs["context"] = sample["context"][0]
            infer_kwargs["context_mask"] = sample["context_mask"][0]
        else:
            infer_kwargs["prompt"] = prompt

        pred = model.infer(
            **infer_kwargs,
        )

        pred_video = pred["video"]
        pred_action = pred.get("action", None)

        # 3. inference metrics against GT video
        pred_video_tensor = pil_frames_to_video_tensor(pred_video)
        gt_video_tensor = ((video0.detach().float().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).contiguous()

        assert pred_video_tensor.shape == gt_video_tensor.shape, (
            "Eval infer prediction/GT shape mismatch: "
            f"pred={tuple(pred_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        psnr_rollout_vs_gt = video_psnr(pred=pred_video_tensor, target=gt_video_tensor)
        ssim_rollout_vs_gt = video_ssim(pred=pred_video_tensor, target=gt_video_tensor)

        action_l1 = None
        action_l2 = None
        if action is not None and pred_action is not None:
            if sample["proprio"] is None:
                raise ValueError("Eval sample must contain `proprio` for action denormalization.")
            proprio = sample["proprio"].detach().to(device="cpu", dtype=torch.float32)

            processor = self.val_dataset.lerobot_dataset.processor

            denorm_actions = {}
            action_meta = processor.shape_meta["action"]
            state_meta = processor.shape_meta["state"]
            for action_name, raw_action in (("pred", pred_action), ("gt", action)):
                if not isinstance(raw_action, torch.Tensor):
                    raise TypeError(f"{action_name} action must be a torch.Tensor, got {type(raw_action)}")
                if raw_action.ndim == 2:
                    action_btd = raw_action.unsqueeze(0)
                elif raw_action.ndim == 3 and raw_action.shape[0] == 1:
                    action_btd = raw_action
                else:
                    raise ValueError(
                        f"{action_name} action must have shape [T, D] or [1, T, D], got {tuple(raw_action.shape)}"
                    )
                action_btd = action_btd.detach().to(device="cpu", dtype=torch.float32)

                batch = {
                    "action": action_btd,
                    "state": proprio,
                }
                batch = processor.action_state_merger.backward(batch)
                batch = processor.normalizer.backward(batch)
                merged_batch = {
                    "action": {meta["key"]: batch["action"][meta["key"]].squeeze(0) for meta in action_meta},
                    "state": {meta["key"]: batch["state"][meta["key"]].squeeze(0) for meta in state_meta},
                }
                merged_batch = processor.action_state_merger.forward(merged_batch)
                denorm_action = merged_batch["action"].unsqueeze(0)
                if denorm_action.ndim != 3 or denorm_action.shape[0] != 1:
                    raise ValueError(
                        f"Denormalized {action_name} action must have shape [1, T, D], got {tuple(denorm_action.shape)}"
                    )
                denorm_actions[action_name] = denorm_action

            pred_action_denorm = denorm_actions["pred"]
            gt_action_denorm = denorm_actions["gt"]

            if pred_action_denorm.shape != gt_action_denorm.shape:
                raise ValueError(
                    "Predicted action/GT action shape mismatch after denormalization: "
                    f"pred={tuple(pred_action_denorm.shape)} vs gt={tuple(gt_action_denorm.shape)}"
                )
            action_diff = pred_action_denorm - gt_action_denorm
            action_l1 = action_diff.abs().mean().item()
            action_l2 = action_diff.pow(2).mean().item()

        # 4. VAE reconstruction metrics against GT video
        gt_video_batch = video0.unsqueeze(0).to(device=model.device, dtype=model.torch_dtype)
        vae_latents = model._encode_video_latents(gt_video_batch, tiled=False)
        vae_recon_video = model._decode_latents(vae_latents, tiled=False)
        vae_video_tensor = pil_frames_to_video_tensor(vae_recon_video)

        assert vae_video_tensor.shape == gt_video_tensor.shape, (
            "Eval VAE reconstruction/GT shape mismatch: "
            f"vae={tuple(vae_video_tensor.shape)} vs gt={tuple(gt_video_tensor.shape)}"
        )

        psnr_decode_vs_gt = video_psnr(pred=vae_video_tensor, target=gt_video_tensor)
        ssim_decode_vs_gt = video_ssim(pred=vae_video_tensor, target=gt_video_tensor)

        psnr_rollout_vs_decode = video_psnr(pred=pred_video_tensor, target=vae_video_tensor)
        ssim_rollout_vs_decode = video_ssim(pred=pred_video_tensor, target=vae_video_tensor)

        stitched_video_tensor = torch.cat(
            [pred_video_tensor, vae_video_tensor, gt_video_tensor],
            dim=2,
        ).contiguous()
        stitched_frames = []
        for t in range(stitched_video_tensor.shape[1]):
            frame = (stitched_video_tensor[:, t].permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)
            stitched_frames.append(Image.fromarray(frame))

        video_path = os.path.join(
            self.eval_dir,
            f"step_{self.global_step:06d}_rank_{self.accelerator.process_index:03d}.mp4",
        )
        save_mp4(stitched_frames, video_path, fps=8)

        local_metrics = torch.tensor(
            [
                float(val_loss),
                float(psnr_rollout_vs_gt),
                float(ssim_rollout_vs_gt),
                float(psnr_rollout_vs_decode),
                float(ssim_rollout_vs_decode),
                float(psnr_decode_vs_gt),
                float(ssim_decode_vs_gt),
                float(action_l2) if action_l2 is not None else -1.0,
                float(action_l1) if action_l1 is not None else -1.0,
            ],
            device=self.accelerator.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        gathered_metrics = self.accelerator.gather_for_metrics(local_metrics)
        mean_metrics = gathered_metrics[:, :7].mean(dim=0)
        action_l2_mean = gathered_metrics[:, 7].mean().item() if action_l2 is not None else None
        action_l1_mean = gathered_metrics[:, 8].mean().item() if action_l1 is not None else None

        self._set_dit_only_train_mode()

        result = {
            "val_loss": float(mean_metrics[0].item()),
            "psnr_rg": float(mean_metrics[1].item()),
            "ssim_rg": float(mean_metrics[2].item()),
            "psnr_rd": float(mean_metrics[3].item()),
            "ssim_rd": float(mean_metrics[4].item()),
            "psnr_dg": float(mean_metrics[5].item()),
            "ssim_dg": float(mean_metrics[6].item()),
            "video_path": video_path,
        }
        if action_l2_mean is not None:
            result["action_l2"] = float(action_l2_mean)
        if action_l1_mean is not None:
            result["action_l1"] = float(action_l1_mean)
        return result

    def _save_weights_checkpoint(self, step_tag: str):
        model = self.accelerator.unwrap_model(self.model)
        ckpt_path = os.path.join(self.weights_dir, f"{step_tag}.pt")
        incomplete_path = os.path.join(self.weights_dir, f".{step_tag}.pt.incomplete")
        if os.path.lexists(ckpt_path) or os.path.lexists(incomplete_path):
            raise FileExistsError(
                f"Refusing to overwrite an existing FastWAM weight checkpoint: {ckpt_path}"
            )
        model.save_checkpoint(incomplete_path, optimizer=None, step=self.global_step)
        # Visibility is published only after the payload reaches the filesystem.
        # In particular, a successful torch.save/close is not a durability fence.
        self._fsync_checkpoint_file(Path(incomplete_path))
        # link(2) is the no-clobber publication point.  The source and target
        # are in the same directory, so this cannot cross filesystems.
        os.link(incomplete_path, ckpt_path)
        os.unlink(incomplete_path)
        _fsync_directory(self.weights_dir)
        return ckpt_path

    def _trainer_state_payload(self) -> dict[str, object]:
        epoch, batch_in_epoch = self._checkpoint_training_progress()
        distributed_type = str(self.accelerator.distributed_type)
        deepspeed_plugin = getattr(self.accelerator.state, "deepspeed_plugin", None)
        deepspeed_zero_stage = None
        if deepspeed_plugin is not None:
            deepspeed_zero_stage = deepspeed_plugin.deepspeed_config.get(
                "zero_optimization", {}
            ).get("stage")
        return {
            "schema_version": _TRAINER_STATE_SCHEMA_VERSION,
            "global_step": int(self.global_step),
            "epoch": epoch,
            "batch_in_epoch": batch_in_epoch,
            "dataset_length": int(len(self.train_dataset)),
            "batch_size_per_process": int(self.batch_size),
            "gradient_accumulation_steps": int(self.gradient_accumulation_steps),
            "num_processes": int(self.accelerator.num_processes),
            "num_workers_per_process": int(self.num_workers),
            "seed": int(self.seed),
            "max_steps": int(self.max_steps),
            "mixed_precision": str(self.mixed_precision),
            "distributed_type": distributed_type,
            "deepspeed_zero_stage": deepspeed_zero_stage,
            "effective_gradient_clipping": getattr(self, "effective_gradient_clipping", None),
            "training_config_sha256": self._training_config_sha256(),
            "training_state_subdir": training_state_subdir(self.cfg),
            "initialization_provenance": copy.deepcopy(
                self.initialization_provenance
            ),
            "sampler": "ResumableEpochSampler/v1",
        }

    def _checkpoint_training_progress(self) -> tuple[int, int]:
        """Return the next unread batch, canonicalizing an exhausted epoch."""
        epoch = int(self.epoch)
        batch_in_epoch = int(self.batch_in_epoch)
        loader_batches = len(self.train_loader)
        if epoch < 0 or loader_batches < 1 or not 0 <= batch_in_epoch <= loader_batches:
            raise RuntimeError(
                "Cannot checkpoint invalid FastWAM dataloader progress: "
                f"epoch={epoch} batch_in_epoch={batch_in_epoch} loader_batches={loader_batches}"
            )
        if batch_in_epoch == loader_batches:
            return epoch + 1, 0
        return epoch, batch_in_epoch

    def _training_config_sha256(self) -> str | None:
        """Fingerprint training semantics while allowing a new output/resume path."""
        if not hasattr(self, "cfg"):
            return None
        payload = OmegaConf.to_container(self.cfg, resolve=True)
        if not isinstance(payload, dict):
            raise TypeError("FastWAM training config must resolve to a mapping")
        payload = copy.deepcopy(payload)
        for key in (
            "output_dir",
            "resume",
            "tensorboard",
            "stage_profile",
            "max_checkpoints",
            "max_training_states",
            "save_every_seconds",
            "training_state_subdir",
            "validation_stop_after_step",
        ):
            payload.pop(key, None)
        model_cfg = payload.get("model")
        if isinstance(model_cfg, dict):
            # Full state replaces model initialization, so these two fields may
            # intentionally differ between the original and resumed launch.
            model_cfg.pop("action_dit_pretrained_path", None)
            model_cfg.pop("skip_dit_load_from_pretrain", None)
        encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()

    @staticmethod
    def _write_json_file_exclusive(path: Path, payload: dict[str, object]) -> bytes:
        encoded = (json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags, 0o644)
        try:
            view = memoryview(encoded)
            while view:
                written = os.write(fd, view)
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        return encoded

    @staticmethod
    def _payload_manifest(state_path: Path) -> list[dict[str, object]]:
        """Describe every non-metadata Accelerate/DeepSpeed payload file."""
        manifest = []

        def raise_walk_error(error: OSError) -> None:
            raise error

        for raw_root, dir_names, file_names in os.walk(
            state_path, topdown=True, onerror=raise_walk_error, followlinks=False
        ):
            root = Path(raw_root)
            for name in dir_names:
                directory = root / name
                mode = os.lstat(directory).st_mode
                if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
                    raise RuntimeError(
                        f"FastWAM state payload contains a non-directory or symlink: {directory}"
                    )
            for name in file_names:
                path = root / name
                relative = path.relative_to(state_path).as_posix()
                if relative in {_TRAINER_STATE_FILE, _TRAINER_STATE_COMPLETE_FILE}:
                    continue
                file_stat = os.lstat(path)
                if stat.S_ISLNK(file_stat.st_mode) or not stat.S_ISREG(file_stat.st_mode):
                    raise RuntimeError(
                        f"FastWAM state payload is not a regular non-symlink file: {path}"
                    )
                if file_stat.st_size <= 0:
                    raise RuntimeError(f"FastWAM state payload is empty: {path}")
                manifest.append({"path": relative, "size": int(file_stat.st_size)})
        manifest.sort(key=lambda item: item["path"])
        if not manifest:
            raise RuntimeError(f"FastWAM state has no Accelerate/DeepSpeed payload: {state_path}")
        return manifest

    @staticmethod
    def _fsync_checkpoint_file(path: Path, expected_size: int | None = None) -> None:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
                raise RuntimeError(f"Checkpoint payload is not a nonempty regular file: {path}")
            if expected_size is not None and info.st_size != expected_size:
                raise RuntimeError(f"Checkpoint payload changed before publication: {path}")
            os.fsync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _validate_payload_manifest(
        raw_manifest: object, state_path: Path
    ) -> list[dict[str, object]]:
        if not isinstance(raw_manifest, list) or not raw_manifest:
            raise RuntimeError(f"FastWAM completion marker has no payload manifest: {state_path}")
        manifest = []
        seen = set()
        for entry in raw_manifest:
            if not isinstance(entry, dict) or set(entry) != {"path", "size"}:
                raise RuntimeError(f"Invalid FastWAM payload-manifest entry under {state_path}")
            relative = entry["path"]
            size = entry["size"]
            if (
                not isinstance(relative, str)
                or not relative
                or relative.startswith("/")
                or "\\" in relative
                or any(part in {"", ".", ".."} for part in relative.split("/"))
                or relative in {_TRAINER_STATE_FILE, _TRAINER_STATE_COMPLETE_FILE}
            ):
                raise RuntimeError(
                    f"Unsafe FastWAM payload-manifest path {relative!r} under {state_path}"
                )
            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                raise RuntimeError(
                    f"Invalid FastWAM payload-manifest size for {relative!r} under {state_path}"
                )
            if relative in seen:
                raise RuntimeError(
                    f"Duplicate FastWAM payload-manifest path {relative!r} under {state_path}"
                )
            seen.add(relative)
            manifest.append({"path": relative, "size": size})
        canonical = sorted(manifest, key=lambda item: item["path"])
        if manifest != canonical:
            raise RuntimeError(f"FastWAM payload manifest is not canonically sorted: {state_path}")
        return manifest

    @staticmethod
    def _read_regular_bytes(path: Path, description: str) -> bytes:
        try:
            file_stat = os.lstat(path)
        except FileNotFoundError as exc:
            raise RuntimeError(f"FastWAM {description} is missing: {path}") from exc
        if stat.S_ISLNK(file_stat.st_mode) or not stat.S_ISREG(file_stat.st_mode):
            raise RuntimeError(f"FastWAM {description} is not a regular non-symlink file: {path}")
        if file_stat.st_size <= 0:
            raise RuntimeError(f"FastWAM {description} is empty: {path}")
        return path.read_bytes()

    def _save_trainer_state(self, state_path: str):
        state_dir = Path(state_path)
        payload_manifest = self._payload_manifest(state_dir)
        # All ranks have finished save_state before this main-rank phase.
        # Persist every optimizer/model/RNG payload and its directory entries
        # before writing the completion marker that permits old-state pruning.
        directories = {state_dir}
        for entry in payload_manifest:
            path = state_dir / entry["path"]
            self._fsync_checkpoint_file(path, entry["size"])
            directories.update(parent for parent in path.parents if parent.is_relative_to(state_dir))
        for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
            _fsync_directory(directory)
        state_file = state_dir / _TRAINER_STATE_FILE
        payload = {
            **self._trainer_state_payload(),
        }
        encoded = self._write_json_file_exclusive(state_file, payload)
        complete_file = state_dir / _TRAINER_STATE_COMPLETE_FILE
        self._write_json_file_exclusive(
            complete_file,
            {
                "schema_version": _TRAINER_STATE_SCHEMA_VERSION,
                "global_step": int(self.global_step),
                "trainer_state_sha256": hashlib.sha256(encoded).hexdigest(),
                "payload_manifest": payload_manifest,
            },
        )
        _fsync_directory(state_dir)

    def _load_and_validate_trainer_state(self, state_dir: str) -> dict[str, object]:
        state_path = Path(state_dir)
        state_file = state_path / _TRAINER_STATE_FILE
        complete_file = state_path / _TRAINER_STATE_COMPLETE_FILE
        try:
            encoded = self._read_regular_bytes(state_file, "trainer-state metadata")
            complete_encoded = self._read_regular_bytes(
                complete_file, "trainer-state completion marker"
            )
        except RuntimeError as exc:
            raise RuntimeError(
                "FastWAM full-state resume requires a completed state directory containing "
                f"regular {_TRAINER_STATE_FILE} and {_TRAINER_STATE_COMPLETE_FILE} files: "
                f"{state_path}"
            ) from exc
        try:
            payload = json.loads(encoded)
            complete = json.loads(complete_encoded)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Invalid FastWAM trainer-state metadata under {state_path}: {exc}") from exc
        if not isinstance(payload, dict) or not isinstance(complete, dict):
            raise RuntimeError(f"Invalid FastWAM trainer-state metadata under {state_path}")
        if payload.get("schema_version") != _TRAINER_STATE_SCHEMA_VERSION:
            raise RuntimeError(
                "Unsupported FastWAM trainer-state schema: "
                f"{payload.get('schema_version')!r}"
            )
        if complete.get("schema_version") != _TRAINER_STATE_SCHEMA_VERSION:
            raise RuntimeError(
                "Unsupported FastWAM completion-marker schema: "
                f"{complete.get('schema_version')!r}"
            )
        from fastwam.utils.checkpoint_paths import training_state_subdir
        if training_state_subdir(payload) != training_state_subdir(self.cfg):
            raise RuntimeError("Native training-state layout differs from bound configuration")
        expected_sha = hashlib.sha256(encoded).hexdigest()
        if complete.get("trainer_state_sha256") != expected_sha:
            raise RuntimeError(
                f"FastWAM trainer-state completion checksum does not match: {state_path}"
            )
        expected_manifest = self._validate_payload_manifest(
            complete.get("payload_manifest"), state_path
        )
        actual_manifest = self._payload_manifest(state_path)
        if actual_manifest != expected_manifest:
            raise RuntimeError(
                "FastWAM Accelerate/DeepSpeed payload manifest does not match completion "
                f"metadata: {state_path}"
            )

        saved_provenance = payload.get("initialization_provenance")
        if self.initialization_provenance is None and saved_provenance is not None:
            if not isinstance(saved_provenance, dict):
                raise RuntimeError(
                    "FastWAM trainer-state initialization provenance must be a mapping."
                )
            self.initialization_provenance = copy.deepcopy(saved_provenance)
            self.accelerator.unwrap_model(
                self.model
            ).initialization_provenance = copy.deepcopy(saved_provenance)

        expected = self._trainer_state_payload()
        contract_keys = (
            "dataset_length",
            "batch_size_per_process",
            "gradient_accumulation_steps",
            "num_processes",
            "num_workers_per_process",
            "seed",
            "max_steps",
            "mixed_precision",
            "distributed_type",
            "deepspeed_zero_stage",
            "effective_gradient_clipping",
            "training_config_sha256",
            "initialization_provenance",
            "sampler",
        )
        mismatches = [
            f"{key}: saved={payload.get(key)!r} current={expected[key]!r}"
            for key in contract_keys
            if payload.get(key) != expected[key]
        ]
        if mismatches:
            raise RuntimeError(
                "FastWAM full-state resume contract mismatch; use a weights-only warm start "
                "for a changed training contract: " + "; ".join(mismatches)
            )

        try:
            global_step = int(payload["global_step"])
            epoch = int(payload["epoch"])
            batch_in_epoch = int(payload["batch_in_epoch"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid FastWAM training progress under {state_path}") from exc
        if global_step < 0 or global_step > self.max_steps:
            raise RuntimeError(
                f"Invalid global_step={global_step} for max_steps={self.max_steps}: {state_path}"
            )
        if epoch < 0 or batch_in_epoch < 0 or batch_in_epoch >= len(self.train_loader):
            raise RuntimeError(
                "Invalid FastWAM dataloader progress: "
                f"epoch={epoch} batch_in_epoch={batch_in_epoch} "
                f"loader_batches={len(self.train_loader)}"
            )
        if complete.get("global_step") != global_step:
            raise RuntimeError(f"FastWAM completion marker step mismatch under {state_path}")

        required_rng_keys = {"random_state", "numpy_random_seed", "torch_manual_seed"}
        if torch.cuda.is_available():
            required_rng_keys.add("torch_cuda_manual_seed")
        for rank in range(int(self.accelerator.num_processes)):
            rng_file = state_path / f"random_states_{rank}.pkl"
            if not rng_file.is_file():
                raise RuntimeError(f"FastWAM RNG state is missing for rank {rank}: {rng_file}")
            try:
                rng_payload = torch.load(rng_file, map_location="cpu", weights_only=False)
            except Exception as exc:
                raise RuntimeError(f"FastWAM RNG state is unreadable for rank {rank}: {rng_file}") from exc
            if not isinstance(rng_payload, dict) or not required_rng_keys.issubset(rng_payload):
                raise RuntimeError(f"FastWAM RNG state is incomplete for rank {rank}: {rng_file}")
        return payload

    def _run_checked_phase(self, name: str, callback, *, main_process_only: bool = False):
        """Make ordinary Python failures visible to every rank before the next phase."""
        result = None
        local_error = None
        try:
            if not main_process_only or self.accelerator.is_main_process:
                result = callback()
            status = {
                "rank": int(self.accelerator.process_index),
                "error_type": None,
                "error": None,
            }
        except Exception as exc:
            local_error = exc
            status = {
                "rank": int(self.accelerator.process_index),
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        statuses = gather_object([status])
        failures = [item for item in statuses if item["error_type"] is not None]
        if failures:
            if local_error is not None:
                raise local_error
            first = failures[0]
            raise RuntimeError(
                f"FastWAM distributed phase {name!r} failed on rank {first['rank']}: "
                f"{first['error_type']}: {first['error']}"
            )
        return result

    def _load_accelerator_state_strict(self, state_dir: str) -> None:
        if self.accelerator.distributed_type != DistributedType.DEEPSPEED:
            self.accelerator.load_state(input_dir=state_dir)
            return

        patched = []
        try:
            for model_index, model in enumerate(self.accelerator._models):
                original = model.load_checkpoint
                instance_values = vars(model)
                had_instance_value = "load_checkpoint" in instance_values
                original_instance_value = instance_values.get("load_checkpoint")

                def checked_load_checkpoint(
                    *args, _original=original, _model_index=model_index, **kwargs
                ):
                    result = _original(*args, **kwargs)
                    loaded_path = result[0] if isinstance(result, (tuple, list)) and result else None
                    if not isinstance(loaded_path, (str, os.PathLike)) or not os.fspath(
                        loaded_path
                    ):
                        raise RuntimeError(
                            "DeepSpeed load_checkpoint returned an invalid loaded checkpoint path "
                            f"for model {_model_index}"
                        )
                    return result

                setattr(model, "load_checkpoint", checked_load_checkpoint)
                patched.append(
                    (model, had_instance_value, original_instance_value, original)
                )
            self.accelerator.load_state(input_dir=state_dir)
        finally:
            for model, had_instance_value, original_instance_value, original in reversed(patched):
                if had_instance_value:
                    setattr(model, "load_checkpoint", original_instance_value)
                else:
                    try:
                        delattr(model, "load_checkpoint")
                    except AttributeError:
                        setattr(model, "load_checkpoint", original)

    def _restore_rng_state_strict(self, state_dir: str) -> None:
        rng_file = Path(state_dir) / f"random_states_{self.accelerator.process_index}.pkl"
        try:
            states = torch.load(rng_file, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise RuntimeError(f"FastWAM RNG state is unreadable for this rank: {rng_file}") from exc
        required = {"random_state", "numpy_random_seed", "torch_manual_seed"}
        if not isinstance(states, dict) or not required.issubset(states):
            raise RuntimeError(f"FastWAM RNG state is incomplete for this rank: {rng_file}")
        random.setstate(states["random_state"])
        np.random.set_state(states["numpy_random_seed"])
        torch.set_rng_state(states["torch_manual_seed"])
        if torch.cuda.is_available():
            cuda_states = states.get("torch_cuda_manual_seed")
            device_count = torch.cuda.device_count()
            if not isinstance(cuda_states, (list, tuple)) or len(cuda_states) != device_count:
                raise RuntimeError(
                    "FastWAM CUDA RNG state count does not match visible devices: "
                    f"saved={len(cuda_states) if isinstance(cuda_states, (list, tuple)) else None} "
                    f"visible={device_count} file={rng_file}"
                )
            torch.cuda.set_rng_state_all(cuda_states)

    def save_checkpoint(self):
        step_tag = f"step_{self.global_step:06d}"

        ckpt_path = self._run_checked_phase(
            "save weights checkpoint",
            lambda: self._save_weights_checkpoint(step_tag=step_tag),
            main_process_only=True,
        )

        state_path = os.path.join(self.state_dir, step_tag)
        incomplete_state_path = os.path.join(self.state_dir, f".{step_tag}.incomplete")

        def prepare_state_directory():
            if os.path.lexists(state_path) or os.path.lexists(incomplete_state_path):
                raise FileExistsError(
                    f"Refusing to overwrite an existing FastWAM training state: {state_path}"
                )
            os.mkdir(incomplete_state_path, mode=0o755)

        self._run_checked_phase(
            "prepare state directory", prepare_state_directory, main_process_only=True
        )
        self._run_checked_phase(
            "save Accelerator/DeepSpeed state",
            lambda: self.accelerator.save_state(output_dir=incomplete_state_path),
        )

        def finalize_state_directory():
            self._save_trainer_state(incomplete_state_path)
            if os.path.lexists(state_path):
                raise FileExistsError(
                    f"Refusing to overwrite an existing FastWAM training state: {state_path}"
                )
            _rename_directory_noreplace(incomplete_state_path, state_path)
            _fsync_directory(self.state_dir)

        self._run_checked_phase(
            "finalize state checkpoint", finalize_state_directory, main_process_only=True
        )
        self._run_checked_phase(
            "prune old checkpoints",
            self._prune_old_checkpoints,
            main_process_only=True,
        )

        self._last_checkpoint_time = time.monotonic()
        return {"weights_path": ckpt_path, "state_path": state_path}

    def _checkpoint_due(self) -> bool:
        if self.save_every > 0 and self.global_step % self.save_every == 0:
            return True
        if self.save_every_seconds <= 0:
            return False
        # All ranks must enter the collective save together, even if clocks or
        # optimizer durations differ. This also works in a single-process run.
        due = time.monotonic() - self._last_checkpoint_time >= self.save_every_seconds
        flag = torch.tensor(int(due), device=self.accelerator.device)
        return bool(self.accelerator.reduce(flag, reduction="sum").item())

    def _training_limit_reached(self) -> bool:
        return self.global_step >= self.max_steps

    def _prune_old_checkpoints(self) -> None:
        limit = getattr(self, "max_checkpoints", None)
        checkpoint_root = Path(self.checkpoint_root)
        weights_root = Path(self.weights_dir)
        state_root = Path(self.state_dir)
        for root in (checkpoint_root, weights_root, state_root):
            root_stat = os.lstat(root)
            if stat.S_ISLNK(root_stat.st_mode) or not stat.S_ISDIR(root_stat.st_mode):
                raise RuntimeError(f"FastWAM checkpoint root must be a real directory: {root}")

        def read_prune_marker(marker_path: Path) -> str:
            marker_stat = os.lstat(marker_path)
            match = _CHECKPOINT_PRUNE_MARKER_RE.fullmatch(marker_path.name)
            if (
                match is None
                or stat.S_ISLNK(marker_stat.st_mode)
                or not stat.S_ISREG(marker_stat.st_mode)
            ):
                raise RuntimeError(
                    f"FastWAM checkpoint prune marker must be a regular file: {marker_path}"
                )
            step = int(match.group(1).removeprefix("step_"))
            if marker_path.name != f".prune_step_{step:06d}.json":
                raise RuntimeError(
                    f"Non-canonical FastWAM checkpoint prune marker: {marker_path}"
                )
            try:
                payload = json.loads(marker_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    f"Invalid FastWAM checkpoint prune marker: {marker_path}"
                ) from exc
            expected = {
                "schema_version": _CHECKPOINT_PRUNE_SCHEMA_VERSION,
                "step_tag": match.group(1),
            }
            if payload != expected:
                raise RuntimeError(
                    f"Invalid FastWAM checkpoint prune marker payload: {marker_path}"
                )
            return match.group(1)

        def finish_prune(marker_path: Path, step_tag: str) -> None:
            weight_path = weights_root / f"{step_tag}.pt"
            state_path = state_root / step_tag
            if os.path.lexists(weight_path):
                weight_stat = os.lstat(weight_path)
                if (
                    stat.S_ISLNK(weight_stat.st_mode)
                    or not stat.S_ISREG(weight_stat.st_mode)
                ):
                    raise RuntimeError(
                        f"FastWAM checkpoint weight must be a regular file: {weight_path}"
                    )
                weight_path.unlink()
            if os.path.lexists(state_path):
                state_stat = os.lstat(state_path)
                if stat.S_ISLNK(state_stat.st_mode) or not stat.S_ISDIR(
                    state_stat.st_mode
                ):
                    raise RuntimeError(
                        f"FastWAM checkpoint state must be a real directory: {state_path}"
                    )
                shutil.rmtree(state_path)
            _fsync_directory(weights_root)
            _fsync_directory(state_root)
            marker_path.unlink()
            _fsync_directory(checkpoint_root)

        for marker_path in sorted(checkpoint_root.iterdir()):
            if _CHECKPOINT_PRUNE_TEMP_RE.fullmatch(marker_path.name):
                marker_stat = os.lstat(marker_path)
                if stat.S_ISLNK(marker_stat.st_mode) or not stat.S_ISREG(
                    marker_stat.st_mode
                ):
                    raise RuntimeError(
                        f"FastWAM checkpoint prune temp must be a regular file: "
                        f"{marker_path}"
                    )
                marker_path.unlink()

        for marker_path in sorted(checkpoint_root.iterdir()):
            if _CHECKPOINT_PRUNE_MARKER_RE.fullmatch(marker_path.name):
                finish_prune(marker_path, read_prune_marker(marker_path))

        if limit is None:
            return

        completed = []
        for state_path in state_root.iterdir():
            match = _CHECKPOINT_STEP_RE.fullmatch(state_path.name)
            if match is None:
                continue
            step = int(match.group(1))
            if state_path.name != f"step_{step:06d}":
                raise RuntimeError(
                    f"Non-canonical FastWAM checkpoint state name: {state_path}"
                )
            state_stat = os.lstat(state_path)
            if stat.S_ISLNK(state_stat.st_mode) or not stat.S_ISDIR(state_stat.st_mode):
                raise RuntimeError(
                    f"FastWAM checkpoint state must be a real directory: {state_path}"
                )
            complete_marker = state_path / _TRAINER_STATE_COMPLETE_FILE
            marker_stat = os.lstat(complete_marker)
            if stat.S_ISLNK(marker_stat.st_mode) or not stat.S_ISREG(marker_stat.st_mode):
                raise RuntimeError(
                    f"FastWAM checkpoint completion marker must be a regular file: "
                    f"{complete_marker}"
                )
            weight_path = weights_root / f"{state_path.name}.pt"
            weight_stat = os.lstat(weight_path)
            if (
                stat.S_ISLNK(weight_stat.st_mode)
                or not stat.S_ISREG(weight_stat.st_mode)
                or weight_stat.st_size <= 0
            ):
                raise RuntimeError(
                    f"FastWAM checkpoint weight must be a non-empty regular file: "
                    f"{weight_path}"
                )
            completed.append((step, state_path))

        completed.sort(key=lambda item: item[0])
        for _, state_path in completed[:-limit]:
            marker_path = checkpoint_root / f".prune_{state_path.name}.json"
            incomplete_marker_path = marker_path.with_name(
                f"{marker_path.name}.incomplete"
            )
            self._write_json_file_exclusive(
                incomplete_marker_path,
                {
                    "schema_version": _CHECKPOINT_PRUNE_SCHEMA_VERSION,
                    "step_tag": state_path.name,
                },
            )
            os.link(incomplete_marker_path, marker_path)
            incomplete_marker_path.unlink()
            _fsync_directory(checkpoint_root)
            finish_prune(marker_path, state_path.name)

    def load_training_state(self, state_dir: str):
        payload = self._run_checked_phase(
            "validate training state",
            lambda: self._load_and_validate_trainer_state(state_dir),
        )
        self._run_checked_phase(
            "load Accelerator/DeepSpeed state",
            lambda: self._load_accelerator_state_strict(state_dir),
        )
        self._run_checked_phase(
            "restore process RNG state",
            lambda: self._restore_rng_state_strict(state_dir),
        )

        def restore_progress():
            self.global_step = int(payload["global_step"])
            self.epoch = int(payload["epoch"])
            self.batch_in_epoch = int(payload["batch_in_epoch"])
            self.train_sampler.set_epoch_offset(self.epoch)
            self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
            logger.info(
                "Restored full training state: step=%d epoch=%d batch_in_epoch=%d sample_offset=%d",
                self.global_step,
                self.epoch,
                self.batch_in_epoch,
                self.batch_in_epoch * self.batch_size * self.accelerator.num_processes,
            )

        self._run_checked_phase("restore trainer progress", restore_progress)

    def _training_forward(self, sample, supports_stage_profiler):
        # The prepared module owns DDP reducer setup and DeepSpeed forward hooks.
        # Calling its unwrapped training_loss bypasses those distributed hooks.
        if self.stage_profiler.collecting and supports_stage_profiler:
            return self.model(sample, stage_profiler=self.stage_profiler)
        if self.stage_profiler.collecting:
            with self.stage_profiler.cuda_stage("forward_loss_cuda"):
                return self.model(sample)
        return self.model(sample)

    def train(self):
        self._set_dit_only_train_mode()

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        training_loss_parameters = inspect.signature(
            unwrapped_model.training_loss
        ).parameters
        training_loss_supports_stage_profiler = (
            "stage_profiler" in training_loss_parameters
            or any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in training_loss_parameters.values()
            )
        )

        if self.max_steps is None:
            raise ValueError("`max_steps` must be set before entering the while-step training loop.")

        logger.info("Starting training with max_steps=%d.", self.max_steps)
        self.progress_bar = tqdm(
            total=self.max_steps,
            initial=self.global_step,
            desc=f"epoch {self.epoch}",
            unit="step",
            dynamic_ncols=True,
            disable=not self.accelerator.is_main_process,
        )
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.run_start_time = time.perf_counter()

        while self.global_step < self.max_steps:
            self.stage_profiler.begin_step(
                self.global_step - self.run_start_step
            )
            data_wait_started = (
                time.perf_counter()
                if self.stage_profiler.collecting
                else None
            )
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                if data_wait_started is not None:
                    self.stage_profiler.add_host_seconds(
                        "data_wait_host",
                        time.perf_counter() - data_wait_started,
                    )
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                if self.accelerator.is_main_process:
                    self.progress_bar.set_description(f"epoch {self.epoch}")
                iterator_reset_started = (
                    time.perf_counter()
                    if self.stage_profiler.collecting
                    else None
                )
                data_iter = iter(self.train_loader)
                if iterator_reset_started is not None:
                    self.stage_profiler.add_host_seconds(
                        "data_wait_host",
                        time.perf_counter() - iterator_reset_started,
                    )
                continue
            if data_wait_started is not None:
                self.stage_profiler.add_host_seconds(
                    "data_wait_host",
                    time.perf_counter() - data_wait_started,
                )

            with self.accelerator.accumulate(self.model):
                if hasattr(unwrapped_model, "prepare_training_sample"):
                    sample = unwrapped_model.prepare_training_sample(
                        sample, self.global_step, self.accelerator)
                with self.accelerator.autocast():
                    loss, loss_dict = self._training_forward(
                        sample, training_loss_supports_stage_profiler
                    )
                with self.stage_profiler.cuda_stage("backward_cuda"):
                    self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    with self.stage_profiler.cuda_stage(
                        "clip_optimizer_cuda"
                    ):
                        grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                        self.optimizer.step()
                        if not self.accelerator.optimizer_step_was_skipped:
                            self.scheduler.step()
                        self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    profile_payload = self._aggregate_stage_profile(
                        self.stage_profiler.finish_step()
                    )

                    loss_metric_names = tuple(loss_dict)
                    local_metrics = torch.stack(
                        [
                            loss.detach().float(),
                            *[
                                torch.as_tensor(
                                    loss_dict[name],
                                    device=loss.device,
                                    dtype=torch.float32,
                                )
                                for name in loss_metric_names
                            ],
                            torch.as_tensor(
                                grad_norm,
                                device=loss.device,
                                dtype=torch.float32,
                            ),
                        ]
                    ).reshape(1, -1)
                    global_metrics = (
                        self.accelerator.gather(local_metrics).mean(dim=0).tolist()
                    )
                    global_loss = float(global_metrics[0])
                    global_loss_metrics = {
                        name: float(value)
                        for name, value in zip(loss_metric_names, global_metrics[1:-1])
                    }
                    global_grad_norm = float(global_metrics[-1])

                    current_lr = float(self.optimizer.param_groups[0]["lr"])
                    self._record_stage_profile(profile_payload)

                    if self.accelerator.is_main_process:
                        eta_str, steps_per_sec = self._estimate_eta()
                        samples_per_sec = (
                            steps_per_sec
                            * self.batch_size
                            * self.accelerator.num_processes
                            * self.gradient_accumulation_steps
                        )
                        progress_metrics = {
                            "loss": f"{global_loss:.4f}",
                            **{
                                key: f"{value:.4f}"
                                for key, value in sorted(global_loss_metrics.items())
                            },
                            "lr": f"{current_lr:.2e}",
                            "step/s": f"{steps_per_sec:.3f}",
                            "sample/s": f"{samples_per_sec:.2f}",
                            "eta": eta_str,
                        }
                        self.progress_bar.set_postfix(progress_metrics, refresh=False)
                        self.progress_bar.update(1)

                    if self.log_every > 0 and self.global_step % self.log_every == 0 and self.accelerator.is_main_process:
                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "train/lr": current_lr,
                            "performance/steps_per_sec": steps_per_sec,
                            "performance/samples_per_sec": samples_per_sec,
                        }
                        for key, value in global_loss_metrics.items():
                            wandb_payload[f"train/{key}"] = value
                        self._log_metrics(wandb_payload)

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        eval_started = self._profile_wall_start()
                        metrics = self.evaluate()
                        self.accelerator.wait_for_everyone()
                        eval_elapsed_ms = self._profile_wall_elapsed_ms(
                            eval_started
                        )
                        eval_profile_payload = self._aggregate_stage_profile(
                            {"eval_wall": eval_elapsed_ms}
                            if eval_elapsed_ms is not None
                            else None
                        )
                        self._record_stage_profile(eval_profile_payload)
                        if metrics is not None and self.accelerator.is_main_process:
                            description = "[eval] step=%d val_loss=%.4f infer_psnr=%.4f infer_ssim=%.4f" % (
                                self.global_step,
                                metrics["val_loss"],
                                metrics["psnr_rd"],
                                metrics["ssim_rd"],
                            )
                            if "action_l2" in metrics:
                                description += " action_l2=%.4f" % metrics["action_l2"]
                            if "action_l1" in metrics:
                                description += " action_l1=%.4f" % metrics["action_l1"]
                            logger.info(description)
                            eval_payload = {
                                "eval/val_loss": float(metrics["val_loss"]),
                                "eval/psnr_rg": float(metrics["psnr_rg"]),
                                "eval/ssim_rg": float(metrics["ssim_rg"]),
                                "eval/psnr_rd": float(metrics["psnr_rd"]),
                                "eval/ssim_rd": float(metrics["ssim_rd"]),
                                "eval/psnr_dg": float(metrics["psnr_dg"]),
                                "eval/ssim_dg": float(metrics["ssim_dg"]),
                            }
                            if "action_l2" in metrics:
                                eval_payload["eval/action_l2"] = float(metrics["action_l2"])
                            if "action_l1" in metrics:
                                eval_payload["eval/action_l1"] = float(metrics["action_l1"])
                            self._log_metrics(eval_payload)

                    saved_this_step = False
                    if self._checkpoint_due():
                        checkpoint_started = self._profile_wall_start()
                        ckpt_info = self.save_checkpoint()
                        checkpoint_elapsed_ms = self._profile_wall_elapsed_ms(
                            checkpoint_started
                        )
                        checkpoint_profile_payload = self._aggregate_stage_profile(
                            {"checkpoint_wall": checkpoint_elapsed_ms}
                            if checkpoint_elapsed_ms is not None
                            else None
                        )
                        self._record_stage_profile(
                            checkpoint_profile_payload
                        )
                        saved_this_step = True
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if self._training_limit_reached():
                        if not saved_this_step:
                            checkpoint_started = self._profile_wall_start()
                            ckpt_info = self.save_checkpoint()
                            checkpoint_elapsed_ms = (
                                self._profile_wall_elapsed_ms(
                                    checkpoint_started
                                )
                            )
                            checkpoint_profile_payload = self._aggregate_stage_profile(
                                {"checkpoint_wall": checkpoint_elapsed_ms}
                                if checkpoint_elapsed_ms is not None
                                else None
                            )
                            self._record_stage_profile(
                                checkpoint_profile_payload
                            )
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[done] training stopped step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )
                        self._finish_loggers()
                        return

        checkpoint_started = self._profile_wall_start()
        ckpt_info = self.save_checkpoint()
        checkpoint_elapsed_ms = self._profile_wall_elapsed_ms(
            checkpoint_started
        )
        checkpoint_profile_payload = self._aggregate_stage_profile(
            {"checkpoint_wall": checkpoint_elapsed_ms}
            if checkpoint_elapsed_ms is not None
            else None
        )
        self._record_stage_profile(checkpoint_profile_payload)
        if self.accelerator.is_main_process:
            logger.info(
                "[done] training finished step=%d weights=%s state=%s",
                self.global_step,
                ckpt_info["weights_path"],
                ckpt_info["state_path"],
            )
        self._finish_loggers()
