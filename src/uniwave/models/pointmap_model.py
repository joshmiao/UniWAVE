"""Optional third video stream; the existing RGB/action implementation stays intact.

Point Maps are targets at every time, including P0. Inference receives the
same RGB/action conditions as UniWAVE and never receives ground-truth P.
"""
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import math
import re
from pathlib import Path

import torch
from torch import nn

from uniwave.models.model import UniWAVE
from uniwave.representation.pointmap_decode import decode_pointmap, POINTMAP_DECODE_CONTRACT
from uniwave.models.pointmap_sequence import PointMapSequenceLayout, interleave_pointmap, deinterleave_pointmap
from uniwave.models.sequence import deinterleave, latent_validity


class PointMapUniWAVE(UniWAVE):
    supports_decoder_auxiliary = False
    def __init__(self, *args, enable_pointmap=False, pointmap_contract=None, pointmap_vae_sha256=None,
                 loss_lambda_pointmap=1.0, allow_two_stream_warmstart=False, **kwargs):
        super().__init__(*args, **kwargs)
        if type(enable_pointmap) is not bool or type(allow_two_stream_warmstart) is not bool:
            raise ValueError("Point Map enable/warmstart flags must be booleans")
        self.enable_pointmap = enable_pointmap
        self.allow_two_stream_warmstart = allow_two_stream_warmstart
        self.loss_lambda_pointmap = float(loss_lambda_pointmap)
        if not math.isfinite(self.loss_lambda_pointmap) or self.loss_lambda_pointmap < 0:
            raise ValueError("loss_lambda_pointmap must be finite and non-negative")
        self.pointmap_contract = None
        self.pointmap_contract_sha256 = None
        self.pointmap_vae_sha256 = None
        if not enable_pointmap:
            if self.dit.modality_embedding.num_embeddings != 2:
                raise ValueError("Disabled Point Map requires the original two-modality backbone")
            return
        if self.decoder_loss_weight != 0 and not self.supports_decoder_auxiliary:
            raise ValueError("Point Map currently requires decoder_loss_weight=0; "
                             "its CNN auxiliary loss needs a separate bounded, frozen-decoder implementation")
        if not isinstance(pointmap_vae_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", pointmap_vae_sha256) is None:
            raise ValueError("Enabled Point Map requires the matching pointmap_vae_sha256 (64 lowercase hex digits)")
        self.pointmap_vae_sha256 = pointmap_vae_sha256
        from omegaconf import OmegaConf
        if OmegaConf.is_config(pointmap_contract):
            pointmap_contract = OmegaConf.to_container(pointmap_contract, resolve=True)
        if (not isinstance(pointmap_contract, dict) or not pointmap_contract
                or not isinstance(pointmap_contract.get("schema"), str)
                or not pointmap_contract["schema"]):
            raise ValueError("Enabled Point Map requires an audited, versioned pointmap_contract")
        encoded = json.dumps(pointmap_contract, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.pointmap_contract = json.loads(encoded)
        self.pointmap_contract_sha256 = hashlib.sha256(encoded.encode()).hexdigest()
        self.checkpoint_schema = 3
        old = self.dit.modality_embedding
        if old.num_embeddings != 2:
            raise ValueError("Construct Point Map from a two-modality backbone, then load its checkpoint")
        expanded = nn.Embedding(3, old.embedding_dim).to(device=self.device, dtype=self.torch_dtype)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:2].copy_(old.weight)
        self.dit.modality_embedding = expanded

    def build_inputs(self, sample, tiled=False, stage_profiler=None):
        inputs = super().build_inputs(sample, tiled=tiled, stage_profiler=stage_profiler)
        if not self.enable_pointmap:
            return inputs
        profile = stage_profiler.cuda_stage("vae_encode_cuda") if stage_profiler else nullcontext()
        with profile:
            pointmap = self._stream_latents(sample, "pointmap_latents", "pointmap_video")
        video, action = deinterleave(inputs["latents"])
        sequence = interleave_pointmap(video, action, pointmap)
        if not bool(torch.isfinite(pointmap).all()):
            raise ValueError("Non-finite Point Map latents")
        batch, _, frames, _, _ = video.shape
        valid_pointmap = torch.ones((batch, frames), device=self.device, dtype=torch.bool)
        padding = sample.get("pointmap_is_pad", sample.get("image_is_pad"))
        if padding is not None:
            padding = padding.to(device=self.device, dtype=torch.bool)
            if padding.shape != (batch, 1 + 4 * (frames - 1)):
                raise ValueError("pointmap_is_pad does not match the VAE temporal geometry")
            valid_pointmap[:, 0] = ~padding[:, 0]
            valid_pointmap[:, 1:] = latent_validity(padding[:, 1:], 4)
        base_valid = inputs["valid"].reshape(batch, frames, 2)
        inputs.update(latents=sequence, layout=PointMapSequenceLayout(frames, self._sequence_stage(sample), self.attention_contract,
                      self.conditional_attention_contract),
                      valid=torch.cat((base_valid, valid_pointmap[..., None]), dim=2).flatten(1, 2))
        return inputs

    def training_loss(self, sample, tiled=False, stage_profiler=None):
        if not self.enable_pointmap:
            return super().training_loss(sample, tiled=tiled, stage_profiler=stage_profiler)
        inputs = self.build_inputs(sample, tiled=tiled, stage_profiler=stage_profiler)
        clean, layout = inputs["latents"], inputs["layout"]
        timestep = self.train_scheduler.sample_training_t(clean.shape[0], self.device, self.torch_dtype)
        noise = torch.randn_like(clean)
        condition = layout.condition_frames(self.device)[None, None, :, None, None]
        noisy = torch.where(condition, clean, self.train_scheduler.add_noise(clean, noise, timestep))
        prediction = self._predict(noisy, timestep, inputs["context"], inputs["context_mask"],
                                   layout)
        error = (prediction.float() - (noise - clean).float()).square().mean((1, 3, 4))
        target = inputs["valid"] & ~layout.condition_frames(self.device)[None]
        modality = layout.modality_indices(self.device)
        weight = self.train_scheduler.training_weight(timestep)
        losses = [self._masked_loss(error, target & (modality == index), weight) for index in range(3)]
        total = sum(scale * loss for scale, loss in zip(
            (self.loss_lambda_video, self.loss_lambda_action, self.loss_lambda_pointmap), losses))
        metrics = {name: value.detach() for name, value in zip(
            ("loss_video", "loss_action", "loss_pointmap"), losses)}
        if self.supports_decoder_auxiliary:
            total, metrics = self._add_decoder_auxiliary(total, metrics, noisy=noisy,
                pred=prediction, clean=clean, timestep=timestep, condition=condition, sample=sample)
        return total, metrics

    @torch.no_grad()
    def infer_latents(self, *, condition_video_latents, condition_action_latents,
                     context, context_mask, num_latent_frames, stage=None,
                     num_inference_steps=20, sigma_shift=None, seed=None, rand_device="cpu", noise_generators=None):
        arguments = dict(condition_video_latents=condition_video_latents,
                         condition_action_latents=condition_action_latents, context=context,
                         context_mask=context_mask, num_latent_frames=num_latent_frames, stage=stage,
                         num_inference_steps=num_inference_steps, sigma_shift=sigma_shift,
                         seed=seed, rand_device=rand_device, noise_generators=noise_generators)
        if not self.enable_pointmap:
            return super().infer_latents(**arguments)
        self.eval()
        layout = PointMapSequenceLayout(num_latent_frames, stage or getattr(self, "inference_stage", self.stage), self.attention_contract,
                                        self.conditional_attention_contract)
        video = condition_video_latents.to(device=self.device, dtype=self.torch_dtype)
        action = condition_action_latents.to(device=self.device, dtype=self.torch_dtype)
        for stream in (video, action):
            if stream.ndim != 5 or stream.shape[1] != self.vae.z_dim or not bool(torch.isfinite(stream).all()):
                raise ValueError("Conditions must be finite [B,C,T,H,W] latents")
        if video.shape[:2] + video.shape[3:] != action.shape[:2] + action.shape[3:]:
            raise ValueError("Condition stream batch/spatial dimensions differ")
        expected_video = num_latent_frames if layout.stage == "idm" else 1
        expected_action = num_latent_frames if layout.stage == "acwm" else 1
        if video.shape[2] != expected_video or action.shape[2] != expected_action:
            raise ValueError(f"{layout.stage} requires {expected_video} RGB and {expected_action} action conditions")
        context, context_mask = self._context(context=context, context_mask=context_mask, batch_size=video.shape[0])
        shape = (video.shape[0], video.shape[1], 3 * num_latent_frames, *video.shape[3:])
        if noise_generators is None:
            generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
            sequence = torch.randn(shape, device=rand_device, generator=generator, dtype=torch.float32).to(video)
        else:
            if seed is not None or len(noise_generators) != shape[0]:
                raise ValueError("One persistent generator per member, with no simultaneous seed, is required")
            if any(not isinstance(g, torch.Generator) or str(g.device) != str(torch.device(rand_device))
                   for g in noise_generators):
                raise ValueError("Persistent noise generators must match rand_device")
            sequence = torch.cat([torch.randn((1, *shape[1:]), device=rand_device,
                generator=g, dtype=torch.float32) for g in noise_generators], dim=0).to(video)
        clean = torch.zeros_like(sequence)
        clean[:, :, 0:3 * expected_video:3] = video
        clean[:, :, 1:3 * expected_action:3] = action
        condition = layout.condition_frames(self.device)[None, None, :, None, None]
        sequence = torch.where(condition, clean, sequence)
        timesteps, deltas = self.infer_scheduler.build_inference_schedule(
            num_inference_steps, self.device, self.torch_dtype, shift_override=sigma_shift)
        for timestep, delta in zip(timesteps, deltas):
            prediction = self._predict(sequence, timestep.expand(video.shape[0]), context, context_mask, layout)
            sequence = self.infer_scheduler.step(prediction, delta, sequence)
            sequence = torch.where(condition, clean, sequence)
        video, action, pointmap = deinterleave_pointmap(sequence)
        return dict(video_latents=video, action_image_latents=action, pointmap_latents=pointmap)

    @torch.no_grad()
    def infer_action(self, *, return_pointmap=False, **kwargs):
        if return_pointmap and not self.enable_pointmap:
            raise ValueError("Point Map output was requested while disabled")
        result = super().infer_action(**kwargs)
        if return_pointmap:
            result["pointmap_video"] = decode_pointmap(self.vae, result["pointmap_latents"], device=self.device)
            result["pointmap_decode_contract"] = dict(POINTMAP_DECODE_CONTRACT)
        return result

    def save_checkpoint(self, path, optimizer=None, step=None):
        if not self.enable_pointmap:
            return super().save_checkpoint(path, optimizer=optimizer, step=step)
        payload = dict(uniwave_schema=3, dit=self.dit.state_dict(), stage=self.stage, step=step,
                       action_video_freq_ratio=self.action_video_freq_ratio,
                       action_keyframe_stride=self.action_keyframe_stride, renderer_config=self.renderer_config,
                       modalities=["video", "action", "pointmap"], pointmap_conditioning="predict_all_v1",
                       pointmap_contract=deepcopy(self.pointmap_contract),
                       pointmap_contract_sha256=self.pointmap_contract_sha256,
                       pointmap_vae_sha256=self.pointmap_vae_sha256,
                       initialization_provenance=self.initialization_provenance)
        if self.attention_contract is not None:
            payload["attention_contract"] = self.attention_contract
        if self.conditional_attention_contract is not None:
            payload['conditional_attention_contract'] = self.conditional_attention_contract
        if self.action_decoder is not None:
            payload["action_decoder"] = self.action_decoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if self.supports_decoder_auxiliary:
            payload["auxiliary_contract"] = self._auxiliary_contract()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None, *, component_scope="all"):
        if not self.enable_pointmap:
            return super().load_checkpoint(path, optimizer=optimizer, component_scope=component_scope)
        if component_scope not in {"all", "video"}:
            raise ValueError("component_scope must be 'all' or 'video'")
        payload = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
        schema = payload.get("uniwave_schema")
        if schema is not None and component_scope == "all" and payload.get("attention_contract") != self.attention_contract:
            raise ValueError("Checkpoint attention contract differs from this model")
        if schema is not None and component_scope == 'all' and payload.get('conditional_attention_contract') != self.conditional_attention_contract:
            raise ValueError('Checkpoint conditional attention contract differs from this model')
        if self.supports_decoder_auxiliary and schema is not None and component_scope == "all":
            if payload.get("auxiliary_contract") != self._auxiliary_contract():
                raise ValueError("Checkpoint auxiliary objective differs from this model")
        if schema is None:
            # Original Wan/converted ActionImages backbone initialization.
            return super().load_checkpoint(path, optimizer=optimizer, component_scope=component_scope)
        if schema not in (2, 3):
            raise ValueError("Unsupported Point Map checkpoint schema")
        if schema == 2 and (not self.allow_two_stream_warmstart or optimizer is not None):
            raise ValueError("Two-stream weights require explicit allow_two_stream_warmstart and a fresh optimizer")
        if (payload.get("action_video_freq_ratio") != self.action_video_freq_ratio
                or payload.get("action_keyframe_stride") != self.action_keyframe_stride
                or payload.get("renderer_config") != self.renderer_config):
            raise ValueError("Checkpoint action timing/renderer differs from this model")
        if schema == 3 and (
                payload.get("modalities") != ["video", "action", "pointmap"]
                or payload.get("pointmap_conditioning") != "predict_all_v1"
                or payload.get("pointmap_contract") != self.pointmap_contract
                or payload.get("pointmap_contract_sha256") != self.pointmap_contract_sha256
                or payload.get("pointmap_vae_sha256") != self.pointmap_vae_sha256):
            raise ValueError("Checkpoint Point Map domain/conditioning differs from this model")
        weights = dict(payload["dit"])
        if schema == 2:
            old = weights["modality_embedding.weight"]
            if old.shape != (2, self.dit.hidden_dim):
                raise ValueError("Two-stream checkpoint has an invalid modality table")
            weights["modality_embedding.weight"] = torch.cat((old, torch.zeros_like(old[:1])), dim=0)
        if component_scope == "all" and (("action_decoder" in payload) != (self.action_decoder is not None)):
            raise ValueError("Checkpoint and model CNN decoder configuration differ")
        if optimizer is not None and (component_scope != "all" or "optimizer" not in payload):
            raise ValueError("Optimizer restore requires a complete matching Point Map checkpoint")
        self.dit.load_state_dict(weights, strict=True)
        if component_scope == "all" and self.action_decoder is not None:
            self.action_decoder.load_state_dict(payload["action_decoder"], strict=True)
        if optimizer is not None:
            optimizer.load_state_dict(payload["optimizer"])
        if payload.get("initialization_provenance") is not None:
            self.initialization_provenance = deepcopy(payload["initialization_provenance"])
        return payload
