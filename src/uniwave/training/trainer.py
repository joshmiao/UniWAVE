"""FastWAM training mechanics with UniWAVE output ownership and retention."""
from __future__ import annotations

import fcntl
import json
import logging
from math import ceil
import os
from pathlib import Path
import shutil
import socket
import time

from accelerate import Accelerator
from accelerate.utils import gather_object
from hydra.utils import instantiate
from omegaconf import OmegaConf, open_dict
import torch

from uniwave.training.precision import mixed_precision_dtype as _mixed_precision_to_model_dtype
from fastwam.trainer import Wan22Trainer, _fsync_directory
from fastwam.utils import misc
from fastwam.utils.logging_config import setup_logging
from fastwam.utils.pytorch_utils import set_global_seed
from uniwave.training.checkpoints import (STEP, epoch_evaluation_kinds, latest_state, owned_path,
                          read_completed_state, regular, retain_epoch_checkpoint, state_root)
from uniwave.training.training_schedule import SCHEDULE_SCHEMA, QUOTA_SCHEMA

logger = logging.getLogger(__name__)


def load_training_decoder(checkpoint, action_video_freq_ratio, renderer_config=None,
                          action_keyframe_stride=1):
    from uniwave.representation.action_codec_factory import make_action_codec
    from uniwave.representation.action_decoder import load_action_decoder
    ratio, stride = int(action_video_freq_ratio), int(action_keyframe_stride)
    if ratio != action_video_freq_ratio or stride != action_keyframe_stride or ratio < 1 or stride < 1 or ratio % stride:
        raise ValueError("action_keyframe_stride must be a positive integer divisor of action_video_freq_ratio")
    pack_size = ratio // stride
    geometry = dict(renderer_config or {})
    if geometry.get("pack_size", pack_size) != pack_size:
        raise ValueError("Decoder renderer packing must match action_video_freq_ratio/action_keyframe_stride")
    geometry["pack_size"] = pack_size
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(f"Calibrated action decoder is required: {checkpoint}")
    return load_action_decoder(checkpoint, codec=make_action_codec(geometry))


def _probe_fp32_master(parameter):
    """Read an actual DS master collectively; call in the same order on every rank."""
    from deepspeed.utils import safe_get_full_fp32_param
    value = safe_get_full_fp32_param(parameter)
    if value is None or value.dtype != torch.float32 or value.shape != parameter.shape:
        raise RuntimeError("Gradient probe requires the actual matching DeepSpeed FP32 master")
    return value.detach().cpu().clone()


def _gradient_probe_admitted(value):
    return (value.get("finite") is True and value.get("hook_calls", 0) > 0
            and value.get("nonzero_hook_calls", 0) > 0
            and value.get("fp32_master_before_finite") is True
            and value.get("fp32_master_after_finite") is True
            and value.get("parameter_update_fp32_l2", 0) > 0)


def _attach_gradient_probe(model):
    """Accumulate representative gradients and compare like-for-like FP32 masters."""
    parameters = dict(model.named_parameters())
    result, snapshots, master_snapshots, handles = {}, {}, {}, []
    for name in ("dit.modality_embedding.weight", "action_decoder.head.2.weight"):
        parameter = parameters.get(name)
        if parameter is None or not parameter.requires_grad:
            continue
        snapshots[name] = parameter.detach().float().cpu().clone()
        master_snapshots[name] = _probe_fp32_master(parameter)
        result[name] = {"schema": 2, "finite": True, "hook_calls": 0,
                        "nonzero_hook_calls": 0, "gradient_l2": 0.0,
                        "gradient_l2_sum": 0.0, "gradient_nonzero": 0}

        def record(gradient, name=name):
            value = gradient.detach().float()
            finite = bool(torch.isfinite(value).all().item())
            norm = float(value.norm().item())
            nonzero = int(torch.count_nonzero(value).item())
            entry = result[name]
            entry["finite"] = entry["finite"] and finite
            entry["hook_calls"] += 1
            entry["nonzero_hook_calls"] += int(finite and nonzero > 0)
            entry["gradient_l2"] = max(entry["gradient_l2"], norm) if finite else entry["gradient_l2"]
            entry["gradient_l2_sum"] += norm if finite else 0.0
            entry["gradient_nonzero"] = max(entry["gradient_nonzero"], nonzero)
            entry["last_gradient_l2"] = norm
            entry["last_gradient_nonzero"] = nonzero
        handles.append(parameter.register_hook(record))
    if not snapshots:
        raise RuntimeError("Gradient probe found no trainable representative parameters")

    def collect():
        for handle in handles:
            handle.remove()
        for name, before in snapshots.items():
            master_before = master_snapshots[name]
            master_after = _probe_fp32_master(parameters[name])
            result[name]["fp32_master_before_finite"] = bool(torch.isfinite(master_before).all().item())
            result[name]["fp32_master_after_finite"] = bool(torch.isfinite(master_after).all().item())
            result[name]["parameter_update_fp32_l2"] = float((master_after - master_before).norm().item())
            # Retain the legacy visible-weight metric; acceptance uses actual masters.
            result[name]["parameter_update_l2"] = float((parameters[name].detach().float().cpu() - before).norm().item())
            result[name]["parameter_update_basis"] = "actual_deepspeed_fp32_master_initial_and_final"
        result["vae_frozen"] = all(not p.requires_grad and p.grad is None for p in model.vae.parameters())
        return result
    return collect


def configure_runtime_paths(root):
    """Keep compiled kernels and incidental library files in the owned tree."""
    root = owned_path(root)
    paths = {
        "XDG_CACHE_HOME": "cache", "HF_HOME": "huggingface", "TORCH_HOME": "torch",
        "TMPDIR": "tmp", "TORCH_EXTENSIONS_DIR": "torch_extensions",
        "CUDA_CACHE_PATH": "cuda_cache",
        "TRITON_CACHE_DIR": f"triton/{os.environ.get('NODE_RANK', '0')}",
    }
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for key, directory in paths.items():
        path = root / directory
        path.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(key, str(path))


class UniWAVETrainer(Wan22Trainer):

    def _build_loader(self, dataset, worker_init_fn=None):
        sampling = OmegaConf.select(self.cfg, "window_variant_sampling", default=None)
        if sampling is None:
            return super()._build_loader(dataset, worker_init_fn)
        from uniwave.data.robodojo.robodojo_variants import SAMPLER_SCHEMA, WindowVariantCycleSampler

        expected = {"schema": SAMPLER_SCHEMA, "variants": dataset.variant_count,
                    "base_windows": dataset.base_window_count}
        if OmegaConf.to_container(sampling, resolve=True) != expected:
            raise ValueError("Explicit window variant sampling contract differs from dataset")
        self.train_sampler = WindowVariantCycleSampler(
            dataset, self.seed, self.batch_size, self.accelerator.num_processes)
        return torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=False, sampler=self.train_sampler,
            num_workers=self.num_workers, pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn)

    def _estimate_total_train_steps(self):
        sampling = (OmegaConf.select(self.cfg, "window_variant_sampling", default=None)
                    if getattr(self, "cfg", None) is not None else None)
        if sampling is not None and self.max_steps is None:
            global_batch = max(int(self.batch_size) * self.accelerator.num_processes, 1)
            micro_steps = ceil(len(self.train_sampler) / global_batch)
            total = max(ceil(micro_steps / self.gradient_accumulation_steps) * self.num_epochs, 1)
        else:
            total = super()._estimate_total_train_steps()
        schedule = getattr(self.accelerator.unwrap_model(self.model), "training_schedule", None)
        if schedule is not None and total != schedule["total_updates"]:
            raise ValueError("Four-branch schedule total_updates must match the single trainer budget")
        return total

    def _trainer_state_payload(self):
        payload = super()._trainer_state_payload()
        if getattr(self, "cfg", None) is not None and OmegaConf.select(self.cfg, "window_variant_sampling", default=None) is not None:
            payload["sampler"] = dict(self.train_sampler.contract)
            cycle, segment = divmod(payload["epoch"], self.train_sampler.variants)
            payload["window_variant_progress"] = {"cycle": cycle, "segment": segment}
        model = self.accelerator.unwrap_model(self.model)
        if hasattr(model, "validate_training_progress"):
            model.validate_training_progress(payload["global_step"])
        if hasattr(model, "campaign_training_state"):
            payload["campaign_training_state"] = model.campaign_training_state()
        return payload

    def _load_and_validate_trainer_state(self, state_dir):
        payload = super()._load_and_validate_trainer_state(state_dir)
        if getattr(self, "cfg", None) is not None and OmegaConf.select(self.cfg, "window_variant_sampling", default=None) is not None:
            cycle, segment = divmod(payload["epoch"], self.train_sampler.variants)
            if payload.get("window_variant_progress") != {"cycle": cycle, "segment": segment}:
                raise RuntimeError("Restored window variant cycle/segment differs from epoch")
        model = self.accelerator.unwrap_model(self.model)
        if hasattr(model, "restore_campaign_training_state"):
            state = payload.get("campaign_training_state")
            if not isinstance(state, dict):
                raise RuntimeError("New campaign full state requires mode/memory state")
            model.restore_campaign_training_state(state)
            if hasattr(model, "validate_training_progress"):
                model.validate_training_progress(payload["global_step"])
        elif "campaign_training_state" in payload:
            raise RuntimeError("Campaign state cannot resume into a legacy fixed-stage model")
        return payload

    def _epoch_evaluation_kinds(self, epoch):
        # Missing settings preserve old resolved configs. New runs opt in via
        # the shared UniWAVE defaults; bounded optimizer checks never enqueue.
        enabled = OmegaConf.select(self.cfg, "evaluation_checkpoints.enabled", default=False)
        if type(enabled) is not bool:
            raise ValueError("evaluation_checkpoints.enabled must be a boolean")
        if not enabled or OmegaConf.select(self.cfg, "profile_only", default=False):
            return []
        include_final = OmegaConf.select(self.cfg, "evaluation_checkpoints.include_stage_final", default=True)
        if type(include_final) is not bool:
            raise ValueError("evaluation_checkpoints.include_stage_final must be a boolean")
        return epoch_evaluation_kinds(
            epoch, str(self.cfg.model.stage),
            open_every=OmegaConf.select(self.cfg, "evaluation_checkpoints.open_loop_every_epochs", default=2),
            closed_every=OmegaConf.select(self.cfg, "evaluation_checkpoints.closed_loop_every_epochs", default=5),
            final_epoch=int(self.cfg.num_epochs) if include_final else None,
        )

    def _checkpoint_due(self):
        epoch, batch = self._checkpoint_training_progress()
        # The inherited loop calls this after a synchronized optimizer update.
        # Canonical progress identifies the last batch without another iterator.
        if (OmegaConf.select(self.cfg, "model.training_schedule.schema", default=None) in (SCHEDULE_SCHEMA, QUOTA_SCHEMA)
                and self.global_step == OmegaConf.select(self.cfg, "model.training_schedule.prefix_updates")):
            return True
        if batch == 0 and self._epoch_evaluation_kinds(epoch):
            return True
        return super()._checkpoint_due()

    def _log_metrics(self, payload):
        if ("train/loss" in payload and self.accelerator.is_main_process
                and self.accelerator.device.type == "cuda"):
            device = self.accelerator.device
            # Rank-0 peaks since the existing pre-train reset; no reset or synchronization here.
            payload = dict(payload, **{
                "memory/rank0_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                "memory/rank0_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
                "memory/rank0_total_gib": torch.cuda.get_device_properties(device).total_memory / 2**30,
            })
        super()._log_metrics(payload)
        if "train/loss" in payload and self.accelerator.is_main_process:
            _atomic_text(Path(self.output_dir) / "progress.json", json.dumps({
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "global_step": self.global_step, "max_steps": self.max_steps,
                "epoch": self.epoch, "batch_in_epoch": self.batch_in_epoch,
                "metrics": payload,
            }, indent=2) + "\n")

    def save_checkpoint(self):
        if OmegaConf.select(self.cfg, "profile_only", default=False):
            logger.info("Profiling run: checkpoint saving disabled; no resume state produced.")
            return {"weights_path": None, "state_path": None}
        return super().save_checkpoint()

    def _training_limit_reached(self):
        stop = OmegaConf.select(self.cfg, "validation_stop_after_step", default=None)
        return super()._training_limit_reached() or (stop is not None and self.global_step >= int(stop))

    def train(self):
        if self.global_step >= self.max_steps:
            logger.info("Stage already complete at step %s; verified full state.", self.global_step)
            self._finish_loggers()
            return
        super().train()

    def _prune_old_checkpoints(self):
        """Publish replacement first, inventory exact paths, then prune separately."""
        self._epoch_evaluation_kinds(0)  # Validate new-run settings before any optimizer update.
        root = owned_path(self.checkpoint_root)
        weights_root, state_root = Path(self.weights_dir), Path(self.state_dir)
        for path in (root, weights_root, state_root):
            regular(path, directory=True)
        max_states = int(OmegaConf.select(self.cfg, "max_training_states", default=1))
        if max_states < 1:
            raise ValueError("Keep at least one complete training state")
        states = sorted(
            (p for p in state_root.iterdir() if STEP.fullmatch(p.name)),
            key=lambda p: int(p.name.split("_")[1]),
        )
        for state in states:
            payload = read_completed_state(state)
            regular(weights_root / f"{state.name}.pt")
            if payload.get("batch_in_epoch") == 0:
                kinds = self._epoch_evaluation_kinds(payload.get("epoch"))
                if kinds:
                    # This runs only after COMPLETE is durable, including at
                    # startup after a crash between completion and queueing.
                    # Retain weights before deleting either rolling generation.
                    retain_epoch_checkpoint(
                        root.parent, state, config=self.cfg,
                        steps_per_epoch=ceil(len(self.train_loader) / self.gradient_accumulation_steps),
                        evaluation_kinds=kinds,
                        stage_name=str(OmegaConf.select(self.cfg, "stage_name", default=self.cfg.model.stage)),
                    )
        if not states:
            return
        weights = sorted(
            (p for p in weights_root.iterdir() if p.suffix == ".pt" and STEP.fullmatch(p.stem)),
            key=lambda p: int(p.stem.split("_")[1]),
        )
        for weight in weights:
            regular(weight)
        keep_weights = set(weights[-self.max_checkpoints:]) if self.max_checkpoints else set(weights)
        keep_states = set(states[-max_states:])
        keep_weights.update(weights_root / f"{p.name}.pt" for p in keep_states)
        old_weights = [p for p in weights if p not in keep_weights]
        old_states = [p for p in states if p not in keep_states]
        # A crash during deletion can only leave an already-retired state.
        retired = [p for p in state_root.iterdir() if p.name.startswith(".pruning_") and STEP.fullmatch(p.name.removeprefix(".pruning_"))]
        for path in retired:
            regular(path, directory=True)
        inventory = [str(p) for p in [*old_weights, *old_states, *retired]]
        if not inventory:
            return
        receipt = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "dry_run": inventory, "replacement_state": str(states[-1])}
        logger.info("Checkpoint retention dry run: %s", json.dumps(receipt))
        # Persist the dry run before deleting anything. No wildcard deletion.
        receipt_path = root / "retention.jsonl"
        if receipt_path.exists():
            regular(receipt_path)
        with receipt_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(receipt, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        for path in old_states:
            target = state_root / f".pruning_{path.name}"
            if target.exists():
                raise FileExistsError(target)
            os.rename(path, target)
            _fsync_directory(state_root)
            retired.append(target)
        for path in retired:
            shutil.rmtree(path)
        for path in old_weights:
            path.unlink()
        _fsync_directory(weights_root)
        _fsync_directory(state_root)


def _main_phase(accelerator, operation):
    error = None
    if accelerator.is_main_process:
        try:
            operation()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
    errors = gather_object([error])
    if any(errors):
        raise RuntimeError(next(e for e in errors if e))
    accelerator.wait_for_everyone()


def _atomic_text(target, text):
    temporary = target.with_name(f".{target.name}.incomplete")
    if target.exists():
        regular(target)
    descriptor = os.open(temporary, os.O_CREAT | os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW, 0o644)
    with os.fdopen(descriptor, "w") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, target)
    _fsync_directory(target.parent)


def _save_resolved_config(cfg, output):
    _atomic_text(output / "config.yaml", OmegaConf.to_yaml(cfg, resolve=True))


def run_training(cfg):
    from .numerics import install_training_norm_guard
    if OmegaConf.select(cfg, "usage", default=None) == "inference_only":
        raise ValueError("This is an inference asset configuration; select an explicit configs/train recipe")
    setup_logging(log_level=logging.INFO)
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    output = owned_path(cfg.output_dir)
    configure_runtime_paths(OmegaConf.select(cfg, "runtime.cache_root", default=str(output / ".runtime")))
    from uniwave.training.contracts import pure_method
    pure_method(OmegaConf.to_container(cfg.model, resolve=True))
    if int(cfg.eval_every):
        raise ValueError("FastWAM's numeric-action evaluator does not accept action images; use UniWAVE inference validation")
    if cfg.model.load_text_encoder:
        raise ValueError("Training requires precomputed T5 context")
    profile_only = bool(OmegaConf.select(cfg, "profile_only", default=False))
    if profile_only and (cfg.max_steps is None or not 1 <= int(cfg.max_steps) <= 20):
        raise ValueError("profile_only is restricted to bounded runs of at most 20 optimizer steps")
    accelerator = Accelerator(
        gradient_accumulation_steps=int(cfg.gradient_accumulation_steps),
        mixed_precision=str(cfg.mixed_precision),
        step_scheduler_with_optimizer=False,
    )
    actual_batch = int(cfg.batch_size) * int(cfg.gradient_accumulation_steps) * accelerator.num_processes
    if actual_batch != int(cfg.global_batch_size):
        raise ValueError(f"Effective batch is {actual_batch}, requested {cfg.global_batch_size}")
    lock = None

    def acquire_lock():
        nonlocal lock
        output.mkdir(parents=True, exist_ok=True)
        lock_path = output / ".training.lock"
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o644)
        lock = os.fdopen(fd, "r+")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    try:
        state_root(output, cfg, strict=True)
        _main_phase(accelerator, acquire_lock)
        state_root(output, cfg, strict=True)
        if os.environ.get("UNIWAVE_GC_CHANGE_SPEC") or os.environ.get("UNIWAVE_TOPOLOGY_MIGRATION_SPEC"):
            raise ValueError("Release resume requires the original training topology and execution contract")
        if cfg.resume == "auto":
            state = latest_state(output, cfg)
            if state is None and (output / "checkpoints" / "weights").exists() and any((output / "checkpoints" / "weights").iterdir()):
                raise RuntimeError("Weights exist without a complete state; inspect the interrupted save before resuming")
            cfg.resume = str(state) if state else None
        if cfg.resume and not Path(str(cfg.resume)).is_dir():
            raise ValueError("resume must name a full-state directory; use initial_weights for a stage transition")
        if cfg.resume:
            native_path = Path(str(cfg.resume)).absolute()
            if native_path.is_dir() and (native_path.parent != state_root(output, cfg, strict=True)
                                         or not STEP.fullmatch(native_path.name)):
                raise ValueError('Native resume requires the configured own-output state directory')
            if read_completed_state(Path(str(cfg.resume))).get('gc_execution_change') is not None:
                raise ValueError('GC-native state requires its explicit GC change binding')
        if OmegaConf.select(cfg, 'initial_weights_import', default=None) is not None:
            raise ValueError("Historical multi-stage initialization is not a pure-method release route")
        if not cfg.resume and cfg.initial_weights:
            weight = Path(str(cfg.initial_weights))
            regular(weight)
            cfg.resume = str(weight)
        if cfg.resume:
            cfg.model.skip_dit_load_from_pretrain = True
        from uniwave.assets import configure_model_assets
        configure_model_assets(OmegaConf.to_container(cfg, resolve=True))
        misc.register_work_dir(str(output))
        train_ds = instantiate(cfg.data.train)
        if profile_only and len(train_ds) < actual_batch:
            raise ValueError("Profiling needs at least one full global batch of distinct cached samples")
        identity = getattr(train_ds, "fingerprint", None)
        if identity is None:
            raise RuntimeError("Dataset must expose a fingerprint for strict full-state resume")
        with open_dict(cfg):
            cfg.dataset_identity = identity
        set_global_seed(int(cfg.seed))
        model = instantiate(cfg.model, model_dtype=_mixed_precision_to_model_dtype(str(cfg.mixed_precision)), device=str(accelerator.device))
        trainer = UniWAVETrainer(model, train_ds, cfg=cfg)
        install_training_norm_guard(trainer)
        # Keep the last known-good launch config if strict state validation
        # rejects a changed resume contract.
        _main_phase(accelerator, lambda: _save_resolved_config(cfg, output))
        ranks = gather_object([{"rank": accelerator.process_index,
                                "local_rank": accelerator.local_process_index,
                                "hostname": socket.gethostname(), "pid": os.getpid()}])
        _main_phase(accelerator, lambda: _atomic_text(output / "training_started.json", json.dumps({
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "world_size": accelerator.num_processes, "global_batch_size": actual_batch,
            "batch_size_per_process": int(cfg.batch_size),
            "gradient_accumulation_steps": int(cfg.gradient_accumulation_steps),
            "stage": str(cfg.model.stage), "resumed_step": trainer.global_step,
            "dataset_fingerprint": identity, "dataset_samples": len(train_ds), "ranks": ranks,
        }, indent=2) + "\n"))
        collect_gradients = _attach_gradient_probe(accelerator.unwrap_model(trainer.model)) if OmegaConf.select(cfg, "validation_gradient_probe", default=False) else None
        started, start_step = time.monotonic(), trainer.global_step
        if accelerator.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(accelerator.device)
        trainer.train()
        if collect_gradients is not None:
            gradients = gather_object([{"rank": accelerator.process_index, "gradients": collect_gradients()}])

            def save_and_check_gradients():
                (output / "gradient_probe.json").write_text(json.dumps(gradients, indent=2) + "\n")
                for entry in gradients:
                    values = entry["gradients"]
                    if not values["vae_frozen"]:
                        raise RuntimeError("The VAE must stay frozen during end-to-end training")
                    for name, value in values.items():
                        if name != "vae_frozen" and not _gradient_probe_admitted(value):
                            raise RuntimeError(f"End-to-end gradient/update acceptance failed: {entry}")
            _main_phase(accelerator, save_and_check_gradients)
        summaries = gather_object([{
            "rank": accelerator.process_index, "start_step": start_step,
            "end_step": trainer.global_step, "target_steps": trainer.max_steps,
            "profile_only": profile_only,
            "train_and_save_seconds": time.monotonic() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(accelerator.device) if accelerator.device.type == "cuda" else 0,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(accelerator.device) if accelerator.device.type == "cuda" else 0,
        }])
        _main_phase(accelerator, lambda: _atomic_text(output / "training_summary.json", json.dumps(summaries, indent=2) + "\n"))
        accelerator.wait_for_everyone()
    finally:
        if lock is not None:
            lock.close()
