"""Joint flow with bounded EEF supervision through the decoded action image.

The VAE is frozen. The CNN either stays fixed, trains jointly with the DiT, or
trains on detached DiT predictions. BatchNorm statistics stay fixed in all modes.
The full batch receives the original RGB/action flow losses in every mode.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch

from uniwave.representation.action_decoder import action_decoder_loss, decode_vae_differentiably
from uniwave.representation.action_timing import ActionTiming
from uniwave.models.model import UniWAVE
from uniwave.models.sequence import deinterleave


class DecoderAuxUniWAVE(UniWAVE):
    """Select where EEF-loss gradients flow without changing the flow objective.

    ``joint`` updates DiT and CNN; ``cnn_only`` detaches before VAE decoding and
    updates only the CNN from EEF loss; ``frozen`` updates only the DiT. The DiT
    always receives the ordinary flow loss, including in ``cnn_only`` mode.

    ``aux_decode_batch_size=1`` decodes one complete trajectory at a time. This
    bounds temporary workspaces; both selected trajectories' graphs remain live
    until backward. The sample cap, not chunking, bounds saved activations.
    """

    auxiliary_stages = {"joint"}
    allow_legacy_frozen_checkpoint = False

    def __init__(self, *args, aux_decoder_mode="joint", aux_max_samples_per_rank=2,
                 aux_decode_batch_size=1, **kwargs):
        super().__init__(*args, **kwargs)
        self._initialize_auxiliary(aux_decoder_mode, aux_max_samples_per_rank, aux_decode_batch_size)

    def _initialize_auxiliary(self, aux_decoder_mode, aux_max_samples_per_rank, aux_decode_batch_size):
        if aux_decoder_mode not in {"joint", "cnn_only", "frozen"}:
            raise ValueError("aux_decoder_mode must be joint, cnn_only, or frozen")
        if self.stage not in self.auxiliary_stages:
            raise ValueError("The decoder auxiliary loss is a joint policy experiment")
        if self.action_decoder is None:
            raise ValueError("A calibrated action_decoder is required")
        if not math.isfinite(self.decoder_loss_weight) or self.decoder_loss_weight < 0:
            raise ValueError("decoder_loss_weight must be finite and nonnegative")
        if (isinstance(aux_max_samples_per_rank, bool)
                or not isinstance(aux_max_samples_per_rank, int)
                or aux_max_samples_per_rank < 1):
            raise ValueError("aux_max_samples_per_rank must be a positive integer")
        if isinstance(aux_decode_batch_size, bool) or aux_decode_batch_size != 1:
            raise ValueError("This ablation decodes one trajectory at a time")
        self.aux_max_samples_per_rank = aux_max_samples_per_rank
        self.aux_decode_batch_size = 1
        self.aux_decoder_mode = aux_decoder_mode
        self._configure_decoders()

    def _configure_decoders(self):
        self.vae.eval().requires_grad_(False)
        self.action_decoder.eval().requires_grad_(
            self.aux_decoder_mode != "frozen" and self.decoder_loss_weight > 0
        )

    def train(self, mode=True):
        super().train(mode)
        # eval() fixes BatchNorm statistics, but does not freeze CNN weights or
        # stop gradients through its input. Both trainable modes use this rule.
        self.vae.eval()
        if self.action_decoder is not None:
            self.action_decoder.eval()
        if self.text_encoder is not None:
            self.text_encoder.eval()
        return self

    def configure_trainable_modules(self, trainable_scope="dit"):
        if trainable_scope != "dit":
            raise ValueError("Decoder auxiliary training requires trainable_scope='dit'")
        self.eval().requires_grad_(False)
        self.dit.train().requires_grad_(True)
        self._configure_decoders()

    def _auxiliary_contract(self):
        return {
            "schema": 1, "mode": self.aux_decoder_mode,
            "batch_norm": "fixed_running_statistics", "vae_trainable": False,
            "decoder_loss_weight": self.decoder_loss_weight,
            "decoder_max_sigma": self.decoder_max_sigma,
            "max_samples_per_rank": self.aux_max_samples_per_rank,
            "decode_batch_size": self.aux_decode_batch_size,
            "loss_lambda_video": self.loss_lambda_video,
            "loss_lambda_action": self.loss_lambda_action,
        }

    def save_checkpoint(self, path, optimizer=None, step=None):
        # Same native schema/payload as UniWAVE, plus the auxiliary objective.
        # Build it once: rewriting a saved 5B checkpoint just to add metadata
        # would copy another 10 GB at every save.
        payload = {
            "uniwave_schema": self.checkpoint_schema, "dit": self.dit.state_dict(),
            "stage": self.stage, "action_video_freq_ratio": self.action_video_freq_ratio,
            "action_keyframe_stride": self.action_keyframe_stride,
            "renderer_config": self.renderer_config, "step": step,
            "initialization_provenance": self.initialization_provenance,
            "action_decoder": self.action_decoder.state_dict(),
            "auxiliary_contract": self._auxiliary_contract(),
        }
        if self.attention_contract is not None:
            payload["attention_contract"] = self.attention_contract
        if self.conditional_attention_contract is not None:
            payload['conditional_attention_contract'] = self.conditional_attention_contract
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def _checkpoint_auxiliary_matches(self, payload, optimizer):
        return payload.get("auxiliary_contract") == self._auxiliary_contract()

    def load_checkpoint(self, path, optimizer=None, *, component_scope="all"):
        payload = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
        if component_scope == "all" and "uniwave_schema" in payload:
            contract = payload.get("auxiliary_contract")
            legacy = (contract is None and self.allow_legacy_frozen_checkpoint
                      and self.aux_decoder_mode == "frozen" and optimizer is None)
            if not legacy and not self._checkpoint_auxiliary_matches(payload, optimizer):
                raise ValueError("Checkpoint auxiliary objective differs from the current model")
        # Validate before loading any parameters or optimizer state. A deliberate
        # component_scope='video' weights-only import remains a backbone warm start.
        del payload
        result = super().load_checkpoint(path, optimizer=optimizer, component_scope=component_scope)
        self._configure_decoders()
        return result

    def _select_aux_indices(self, eligible):
        indices = eligible.nonzero(as_tuple=False).flatten()
        if indices.numel() > self.aux_max_samples_per_rank:
            # The ordinary per-rank torch RNG is saved/restored by Accelerate.
            order = torch.randperm(indices.numel(), device=indices.device)
            indices = indices[order[:self.aux_max_samples_per_rank]]
        return indices

    def _action_stream(self, value):
        return deinterleave(value)[1]

    def _auxiliary_loss(self, *, noisy, pred, clean, timestep, condition, sample):
        sigma = timestep.float() / self.train_scheduler.num_train_timesteps
        target = sample["action"].to(device=pred.device, dtype=torch.float32)
        timing = ActionTiming(horizon=target.shape[1], stride=self.action_keyframe_stride)
        target = timing.select_keyframes(target)
        padding = sample.get("action_is_pad")
        valid = (torch.ones(target.shape[:2], dtype=torch.bool, device=pred.device)
                 if padding is None else ~timing.select_padding(padding.to(pred.device)).bool())
        counts = valid.sum(1)
        eligible = (sigma <= self.decoder_max_sigma) & (counts > 0)
        indices = self._select_aux_indices(eligible)
        eligible_count = eligible.sum()
        selected_count = indices.numel()
        metrics = {
            "aux_eligible_samples": eligible_count.detach().float(),
            "aux_selected_samples": pred.new_tensor(selected_count, dtype=torch.float32),
        }
        if not selected_count:
            loss = pred.sum() * 0
            # Another rank may have eligible windows. Keep every local trainable
            # CNN parameter in the graph even when this rank decodes nothing.
            for parameter in self.action_decoder.parameters():
                if parameter.requires_grad:
                    loss = loss + parameter.sum() * 0
        else:
            action_noisy, action_pred, action_clean = (
                self._action_stream(value) for value in (noisy, pred, clean)
            )
            action_condition = self._action_stream(condition)
            numerator = pred.new_zeros((), dtype=torch.float32)
            for index in indices.split(self.aux_decode_batch_size):
                estimate = action_noisy[index] - sigma[index].to(pred.dtype)[:, None, None, None, None] * action_pred[index]
                estimate = torch.where(action_condition, action_clean[index], estimate)
                if self.aux_decoder_mode == "cnn_only":
                    with torch.no_grad():
                        pixels = decode_vae_differentiably(self.vae, estimate.detach())
                else:
                    pixels = decode_vae_differentiably(self.vae, estimate)
                decoded = self.action_decoder.decode_video(pixels)
                if decoded.shape != target[index].shape:
                    raise ValueError("Auxiliary decoder output must match the complete future command sequence")
                mean_loss = action_decoder_loss(decoded, target[index], valid_mask=valid[index])
                numerator = numerator + mean_loss * counts[index].sum()
            # Uniform sampling without replacement gives each eligible window
            # inclusion probability k/N. The denominator includes ALL eligible
            # valid commands, so this remains unbiased with unequal padding.
            denominator = counts[eligible].sum().clamp_min(1)
            loss = numerator * (eligible_count / selected_count) / denominator
        metrics["loss_decoder"] = loss.detach()
        return loss, metrics

    def training_loss(self, sample, tiled=False, stage_profiler=None):
        # Deliberate copy of the short base flow section: one timestep sample,
        # one noise sample and one DiT prediction, with unchanged masks/weights.
        inputs = self.build_inputs(sample, tiled=tiled, stage_profiler=stage_profiler)
        clean, layout = inputs["latents"], inputs["layout"]
        timestep = self.train_scheduler.sample_training_t(clean.shape[0], self.device, self.torch_dtype)
        noise = torch.randn_like(clean)
        noisy = self.train_scheduler.add_noise(clean, noise, timestep)
        condition = layout.condition_frames(self.device)[None, None, :, None, None]
        noisy = torch.where(condition, clean, noisy)
        pred = self._predict(noisy, timestep, inputs["context"], inputs["context_mask"],
                             layout)
        error = (pred.float() - (noise - clean).float()).square().mean((1, 3, 4))
        target = inputs["valid"] & ~layout.condition_frames(self.device)[None]
        modality = layout.modality_indices(self.device)
        weight = self.train_scheduler.training_weight(timestep)
        video_loss = self._masked_loss(error, target & (modality == 0), weight)
        action_loss = self._masked_loss(error, target & (modality == 1), weight)
        total = self.loss_lambda_video * video_loss + self.loss_lambda_action * action_loss
        metrics = {"loss_video": video_loss.detach(), "loss_action": action_loss.detach()}
        if self.decoder_loss_weight:
            self._configure_decoders()
            auxiliary, auxiliary_metrics = self._auxiliary_loss(
                noisy=noisy, pred=pred, clean=clean, timestep=timestep,
                condition=condition, sample=sample,
            )
            total = total + self.decoder_loss_weight * auxiliary
            metrics.update(auxiliary_metrics)
        return total, metrics


class FrozenDecoderAuxUniWAVE(DecoderAuxUniWAVE):
    """Compatibility factory for the original fixed-CNN auxiliary experiment."""

    allow_legacy_frozen_checkpoint = True

    def __init__(self, *args, aux_decoder_mode="frozen", **kwargs):
        if aux_decoder_mode != "frozen":
            raise ValueError("Use DecoderAuxUniWAVE for a trainable CNN")
        super().__init__(*args, aux_decoder_mode=aux_decoder_mode, **kwargs)
