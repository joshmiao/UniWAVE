"""UniWAVE: one pretrained Wan DiT for RGB and rendered EEF commands.

The VAE always sees two independent videos. Only the resulting latent frames
are interleaved; treating alternating RGB/action raw frames as one VAE video
would mix modalities inside its causal temporal compression.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from fastwam.models.wan22.helpers.gradient import gradient_checkpoint_forward
from fastwam.models.wan22.helpers.loader import load_wan22_ti2v_5b_components
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from uniwave.models.sequence import (SequenceLayout, canonical_stage, deinterleave, interleave,
                       latent_validity, validate_attention_contract, validate_conditional_attention_contract)
from uniwave.representation.action_timing import ActionTiming


class UniWAVE(nn.Module):
    supports_batch_inference = True
    checkpoint_schema = 2

    def __init__(
        self, dit, vae, text_encoder=None, tokenizer=None, *, stage="joint",
        action_video_freq_ratio=4, train_shift=5.0, infer_shift=5.0,
        num_train_timesteps=1000, loss_lambda_video=1.0, loss_lambda_action=1.0,
        action_decoder=None, decoder_loss_weight=0.0, decoder_max_sigma=0.5,
        renderer_config=None, action_keyframe_stride=1, checkpoint_blocks=None,
        framewise_adaln=False, compile_rmsnorm=False, attention_contract=None,
        conditional_attention_contract=None,
    ):
        super().__init__()
        if dit.action_conditioned:
            raise ValueError("UniWAVE has no numeric action-conditioning branch")
        if tuple(dit.patch_size)[0] != 1:
            raise ValueError("UniWAVE requires temporal DiT patch size 1")
        if action_video_freq_ratio not in (1, 4):
            raise ValueError("action_video_freq_ratio must be 1 or 4")
        if action_keyframe_stride not in (1, 4) or action_video_freq_ratio % action_keyframe_stride:
            raise ValueError("action_keyframe_stride must be 1 or 4 and divide action_video_freq_ratio")
        if checkpoint_blocks is not None and (
            isinstance(checkpoint_blocks, bool) or not isinstance(checkpoint_blocks, int)
            or not 0 <= checkpoint_blocks <= len(dit.blocks)
        ):
            raise ValueError("checkpoint_blocks must be None or an integer from zero to the DiT block count")
        if not isinstance(framewise_adaln, bool):
            raise ValueError("framewise_adaln must be bool")
        if not isinstance(compile_rmsnorm, bool):
            raise ValueError("compile_rmsnorm must be bool")
        self.compile_rmsnorm = compile_rmsnorm
        if compile_rmsnorm:
            from uniwave.models.compiled_rmsnorm import configure_compiled_rmsnorm
            configure_compiled_rmsnorm(dit)
        self.framewise_adaln = framewise_adaln
        self.attention_contract = validate_attention_contract(attention_contract)
        self.conditional_attention_contract = validate_conditional_attention_contract(conditional_attention_contract)
        self.dit, self.vae = dit, vae
        self.text_encoder, self.tokenizer = text_encoder, tokenizer
        self.stage = canonical_stage(stage)
        self.action_video_freq_ratio = int(action_video_freq_ratio)
        self.action_keyframe_stride = int(action_keyframe_stride)
        self.checkpoint_blocks = len(dit.blocks) if checkpoint_blocks is None else checkpoint_blocks
        pack_size = self.action_video_freq_ratio // self.action_keyframe_stride
        from uniwave.representation.action_codec_factory import make_action_codec, codec_renderer_config
        renderer_config = dict(renderer_config or {})
        if int(renderer_config.get("pack_size", pack_size)) != pack_size:
            raise ValueError("Renderer packing must match action_video_freq_ratio/action_keyframe_stride")
        renderer_config["pack_size"] = pack_size
        self.renderer_config = codec_renderer_config(make_action_codec(renderer_config))
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)
        self.action_decoder = action_decoder
        if self.action_decoder is not None:
            self.action_decoder.to(device=self.device, dtype=self.torch_dtype)
        self.decoder_loss_weight = float(decoder_loss_weight)
        self.decoder_max_sigma = float(decoder_max_sigma)
        if self.decoder_loss_weight and action_decoder is None:
            raise ValueError("decoder_loss_weight requires an action_decoder")
        if not 0 < self.decoder_max_sigma <= 1:
            raise ValueError("decoder_max_sigma must lie in (0,1]")
        self.train_scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps, train_shift)
        self.infer_scheduler = WanContinuousFlowMatchScheduler(num_train_timesteps, infer_shift)
        if not hasattr(dit, "modality_embedding"):
            # Zero initialization leaves every reused Wan parameter untouched.
            dit.modality_embedding = nn.Embedding(2, dit.hidden_dim).to(
                device=self.device, dtype=self.torch_dtype
            )
            nn.init.zeros_(dit.modality_embedding.weight)
        self.vae.requires_grad_(False).eval()
        if self.text_encoder is not None:
            self.text_encoder.requires_grad_(False).eval()
        self.initialization_provenance = None

    @property
    def device(self):
        return next(self.dit.parameters()).device

    @property
    def torch_dtype(self):
        return next(self.dit.parameters()).dtype

    @classmethod
    def from_wan22_pretrained(
        cls, *, dit_config, device="cuda", model_dtype=torch.bfloat16,
        torch_dtype=None, model_id="Wan-AI/Wan2.2-TI2V-5B",
        tokenizer_model_id="Wan-AI/Wan2.1-T2V-1.3B", tokenizer_max_len=128,
        load_text_encoder=False, redirect_common_files=True,
        skip_dit_load_from_pretrain=False, vae_encode_batch_size=1, **kwargs,
    ):
        if torch_dtype is not None:
            model_dtype = torch_dtype
        components = load_wan22_ti2v_5b_components(
            device=device, torch_dtype=model_dtype, model_id=model_id,
            tokenizer_model_id=tokenizer_model_id, tokenizer_max_len=tokenizer_max_len,
            load_text_encoder=load_text_encoder, redirect_common_files=redirect_common_files,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            vae_encode_batch_size=vae_encode_batch_size, dit_config=dict(dit_config),
        )
        model = cls(components.dit, components.vae, components.text_encoder,
                    components.tokenizer, **kwargs)
        model.model_paths = {key: getattr(components, key + "_path")
                             for key in ("dit", "vae", "text_encoder", "tokenizer")}
        return model

    def configure_trainable_modules(self, trainable_scope="dit"):
        if trainable_scope != "dit":
            raise ValueError("UniWAVE currently supports only trainable_scope='dit'")
        self.eval().requires_grad_(False)
        self.dit.train().requires_grad_(True)
        if self.action_decoder is not None and self.decoder_loss_weight > 0 and self.stage != "acwm":
            self.action_decoder.train().requires_grad_(True)

    @torch.no_grad()
    def encode_prompt(self, prompt):
        if self.text_encoder is None or self.tokenizer is None:
            raise ValueError("Text encoder is unloaded; supply cached context/context_mask")
        ids, mask = self.tokenizer(prompt, return_mask=True, add_special_tokens=True)
        mask = mask.to(self.device, dtype=torch.bool)
        return self.text_encoder(ids.to(self.device), mask), mask

    @torch.no_grad()
    def _encode(self, video):
        if video.ndim != 5 or video.shape[1] != 3 or video.shape[2] % 4 != 1:
            raise ValueError("VAE video must be [B,3,4*k+1,H,W]")
        return self.vae.encode(video.to(device=self.device, dtype=self.torch_dtype), device=self.device)

    def _context(self, *, prompt=None, context=None, context_mask=None, batch_size=None):
        if prompt is not None:
            if context is not None or context_mask is not None:
                raise ValueError("Use prompt or cached context, not both")
            context, context_mask = self.encode_prompt(prompt)
        if context is None or context_mask is None:
            raise ValueError("Provide prompt or both context and context_mask")
        if context.ndim == 2:
            context = context.unsqueeze(0)
        if context_mask.ndim == 1:
            context_mask = context_mask.unsqueeze(0)
        if context.ndim != 3 or context_mask.shape != context.shape[:2]:
            raise ValueError("context/context_mask must match [B,L,D]/[B,L]")
        if batch_size is not None and context.shape[0] != batch_size:
            raise ValueError("Text context batch must match latent batch")
        return (context.to(device=self.device, dtype=self.torch_dtype),
                context_mask.to(device=self.device, dtype=torch.bool))

    def _stream_latents(self, sample, latent_key, raw_key):
        latent = sample.get(latent_key)
        if latent is None:
            if sample.get(raw_key) is None:
                raise ValueError(f"Supply {latent_key!r} or {raw_key!r}")
            latent = self._encode(sample[raw_key])
        if latent.ndim != 5 or latent.shape[1] != self.vae.z_dim:
            raise ValueError(f"{latent_key} must have shape [B,{self.vae.z_dim},T,H,W]")
        return latent.to(device=self.device, dtype=self.torch_dtype, non_blocking=True)

    def _sequence_stage(self, sample):
        return self.stage

    def build_inputs(self, sample, tiled=False, stage_profiler=None):
        if tiled:
            raise ValueError("UniWAVE preencoding uses the native untiled causal VAE")
        profile = stage_profiler.cuda_stage("vae_encode_cuda") if stage_profiler else nullcontext()
        with profile:
            video = self._stream_latents(sample, "video_latents", "video")
            action = self._stream_latents(sample, "action_image_latents", "action_video")
        sequence = interleave(video, action)
        if not bool(torch.isfinite(sequence).all()):
            raise ValueError("Non-finite RGB/action latent values")
        context, context_mask = self._context(
            context=sample.get("context"), context_mask=sample.get("context_mask"),
            batch_size=video.shape[0],
        )
        batch, _, frames, _, _ = video.shape
        video_valid = torch.ones((batch, frames), device=self.device, dtype=torch.bool)
        action_valid = video_valid.clone()
        if sample.get("image_is_pad") is not None:
            pad = sample["image_is_pad"].to(self.device)
            if pad.shape != (batch, 1 + 4 * (frames - 1)):
                raise ValueError("image_is_pad does not match the VAE temporal geometry")
            video_valid[:, 1:] = latent_validity(pad[:, 1:], 4)
        if sample.get("action_is_pad") is not None:
            pad = sample["action_is_pad"].to(self.device)
            group = 4 * self.action_video_freq_ratio
            if pad.shape != (batch, (frames - 1) * group):
                raise ValueError("action_is_pad does not match packed action/VAE geometry")
            timing = ActionTiming(horizon=pad.shape[1], stride=self.action_keyframe_stride)
            selected_pad = timing.select_padding(pad)
            action_valid[:, 1:] = latent_validity(selected_pad, group // self.action_keyframe_stride)
        valid = torch.stack((video_valid, action_valid), dim=2).flatten(1, 2)
        return {"latents": sequence, "context": context, "context_mask": context_mask,
                "valid": valid, "layout": SequenceLayout(frames, self._sequence_stage(sample), self.attention_contract,
                    self.conditional_attention_contract)}

    def _predict(self, latents, timestep, context, context_mask, layout):
        pre = self.dit.pre_dit(
            latents, timestep, context, context_mask=context_mask,
            fuse_vae_embedding_in_latents=True,
            frame_timesteps=layout.frame_timesteps(timestep),
            temporal_positions=layout.time_indices(),
            compact_frame_modulation=self.framewise_adaln,
        )
        tokens_per_frame = pre["meta"]["tokens_per_frame"]
        modalities = layout.modality_indices(latents.device).repeat_interleave(tokens_per_frame)
        tokens = pre["tokens"] + self.dit.modality_embedding(modalities)[None]
        # Source padding controls supervision only. Episode-end flags are not
        # available in deployment; use the same structural mask in both paths.
        attention = layout.attention_mask(tokens_per_frame, latents.device)
        tokens = self._run_blocks(tokens, pre["context"], pre["t_mod"], pre["freqs"], pre["context_mask"], attention)
        return self.dit.post_dit(tokens, pre)

    def _run_blocks(self, tokens, context, modulation, freqs, context_mask, attention, *, _native=False):
        """Original loop, with an explicit inference-only executor when selected."""
        executor = None if _native else getattr(self, "_inference_block_executor", None)
        if executor is not None:
            return executor.run(tokens, context, modulation, freqs, context_mask, attention)
        for index, block in enumerate(self.dit.blocks):
            if self.framewise_adaln:
                from uniwave.models.framewise_adaln import framewise_block
                from functools import partial
                execute_block = partial(framewise_block, block)
            else:
                execute_block = block
            tokens = gradient_checkpoint_forward(
                execute_block, self.dit.use_gradient_checkpointing and self.dit.training and index < self.checkpoint_blocks,
                tokens, context, modulation, freqs,
                context_mask=context_mask, self_attn_mask=attention,
            )
        return tokens

    @staticmethod
    def _masked_loss(error, selected, sample_weight):
        selected = selected.to(error.dtype)
        denominator = selected.sum(1)
        per_sample = (error * selected).sum(1) / denominator.clamp_min(1)
        # Match FastWAM: empty-target samples contribute zero and remain in the
        # full batch denominator. The forward/gradient graph stays rank-uniform.
        return (per_sample * sample_weight).mean()

    def training_loss(self, sample, tiled=False, stage_profiler=None):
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
        if self.decoder_loss_weight and layout.stage != "acwm":
            from uniwave.representation.action_decoder import action_decoder_loss, decode_vae_differentiably
            sigma = timestep.float() / self.train_scheduler.num_train_timesteps
            selected = sigma <= self.decoder_max_sigma
            if bool(selected.any()):
                estimate = noisy - sigma.to(noisy.dtype)[:, None, None, None, None] * pred
                estimate = torch.where(condition, clean, estimate)
                action_estimate = deinterleave(estimate)[1][selected]
                # Do not use FastWAM's PIL helper: it detaches and quantizes.
                # Frozen VAE parameters still pass gradients to the DiT output.
                pixels = decode_vae_differentiably(self.vae, action_estimate)
                decoded = self.action_decoder.decode_video(pixels)
                target_action = sample["action"][selected.to(sample["action"].device)].to(decoded)
                timing = ActionTiming(horizon=target_action.shape[1], stride=self.action_keyframe_stride)
                target_action = timing.select_keyframes(target_action)
                pad = sample.get("action_is_pad")
                if pad is not None:
                    pad = pad[selected.to(pad.device)].to(decoded.device)
                    pad = timing.select_padding(pad)
                decoder_loss = action_decoder_loss(decoded, target_action, valid_mask=None if pad is None else ~pad.bool())
                total = total + self.decoder_loss_weight * decoder_loss
                metrics["loss_decoder"] = decoder_loss.detach()
            else:
                # Preserve a fixed metrics schema on every distributed rank.
                total = total + sum(parameter.sum() * 0 for parameter in self.action_decoder.parameters())
                metrics["loss_decoder"] = total.detach() * 0
        return total, metrics

    def forward(self, sample, **kwargs):
        return self.training_loss(sample, **kwargs)

    @torch.no_grad()
    def infer_latents(
        self, *, condition_video_latents, condition_action_latents,
        context, context_mask, num_latent_frames, stage=None,
        num_inference_steps=20, sigma_shift=None, seed=None, rand_device="cpu", noise_generators=None,
        future_action_initial_latents=None, action_initial_noise_std=0.02,
    ):
        self.eval()
        layout = SequenceLayout(num_latent_frames, stage or getattr(self, "inference_stage", self.stage), self.attention_contract,
                                self.conditional_attention_contract)
        video = condition_video_latents.to(device=self.device, dtype=self.torch_dtype)
        action = condition_action_latents.to(device=self.device, dtype=self.torch_dtype)
        for stream, name in ((video, "video"), (action, "action")):
            if stream.ndim != 5 or stream.shape[1] != self.vae.z_dim:
                raise ValueError(f"Condition {name} latent must be [B,C,T,H,W]")
        if video.shape[:2] + video.shape[3:] != action.shape[:2] + action.shape[3:]:
            raise ValueError("Condition RGB/action latent spatial/batch dimensions must match")
        expected_video = num_latent_frames if layout.stage == "idm" else 1
        expected_action = num_latent_frames if layout.stage == "acwm" else 1
        if video.shape[2] != expected_video or action.shape[2] != expected_action:
            raise ValueError(
                f"{layout.stage} requires {expected_video} RGB and {expected_action} action "
                "condition latent frames; supply future conditions explicitly"
            )
        context, context_mask = self._context(context=context, context_mask=context_mask, batch_size=video.shape[0])
        shape = (video.shape[0], video.shape[1], 2 * num_latent_frames, *video.shape[3:])
        if noise_generators is None:
            # Preserve historical single/global-generator behavior exactly.
            generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
            noise_fp32 = torch.randn(shape, device=rand_device, generator=generator, dtype=torch.float32)
            sequence = noise_fp32.to(video)
        else:
            if seed is not None:
                raise ValueError("Use a seed or explicit persistent generators, not both")
            if len(noise_generators) != shape[0]:
                raise ValueError("One persistent noise generator is required per batch member")
            if any(not isinstance(g, torch.Generator) or str(g.device) != str(torch.device(rand_device))
                   for g in noise_generators):
                raise ValueError("Persistent noise generators must match rand_device")
            # Draw the same singleton shape as a serial episode; never use batch position as a seed.
            noise_fp32 = torch.cat([torch.randn((1, *shape[1:]), device=rand_device,
                generator=g, dtype=torch.float32) for g in noise_generators], dim=0)
            sequence = noise_fp32.to(video)
        if future_action_initial_latents is not None:
            if layout.stage != canonical_stage("policy"):
                raise ValueError("Action warmstart requires joint/policy inference")
            expected = (shape[0],shape[1],num_latent_frames-1,*shape[3:])
            if tuple(future_action_initial_latents.shape) != expected:
                raise ValueError("Warmstart future latent shape differs")
            if action_initial_noise_std != 0.02:
                raise ValueError("This protocol fixes Action latent noise std0.02")
            # Reuse the original singleton noise draw. RGB draws remain exact.
            epsilon = noise_fp32[:,:,3::2].to(sequence.device)
            sequence[:,:,3::2] = (future_action_initial_latents.to(sequence.device).float()
                + action_initial_noise_std * epsilon).to(sequence.dtype)
        clean = torch.zeros_like(sequence)
        clean[:, :, 0:2 * expected_video:2] = video
        clean[:, :, 1:2 * expected_action:2] = action
        condition = layout.condition_frames(self.device)[None, None, :, None, None]
        sequence = torch.where(condition, clean, sequence)
        timesteps, deltas = self.infer_scheduler.build_inference_schedule(
            num_inference_steps, self.device, self.torch_dtype, shift_override=sigma_shift)
        for timestep, delta in zip(timesteps, deltas):
            t = timestep.expand(video.shape[0])
            pred = self._predict(sequence, t, context, context_mask, layout)
            sequence = self.infer_scheduler.step(pred, delta, sequence)
            sequence = torch.where(condition, clean, sequence)
        video, action = deinterleave(sequence)
        return {"video_latents": video, "action_image_latents": action}

    @torch.no_grad()
    def infer_action(
        self, *, input_image, proprio=None, initial_action_image=None, action_horizon=32,
        num_video_frames=9, prompt=None, context=None, context_mask=None,
        num_inference_steps=20, sigma_shift=None, seed=None, rand_device="cpu", noise_generators=None,
        decoder="rule", return_video=False, return_action_pixels_only=False, stage=None, future_video=None,
        future_video_latents=None, action_video=None, action_image_latents=None,
        text_cfg_scale=1.0, tiled=False, return_analysis_conditions=False, memory_video_latents=None, memory_valid=None,
        memory_source_ticks=None, window_control_tick=None,
        action_warmstart=False, previous_action_tail=None, future_action_initial_latents=None,
        inference_mode=None,
    ):
        from uniwave.representation.action_codec_factory import make_action_codec
        from uniwave.inference.deployment_modes import resolve_mode_arguments

        selected = resolve_mode_arguments(self, dict(inference_mode=inference_mode, stage=stage,
            return_video=return_video, return_analysis_conditions=return_analysis_conditions,
            future_video=future_video, future_video_latents=future_video_latents,
            action_warmstart=action_warmstart, previous_action_tail=previous_action_tail,
            future_action_initial_latents=future_action_initial_latents))
        stage = selected.get('stage')

        if text_cfg_scale != 1:
            raise ValueError("UniWAVE currently uses text_cfg_scale=1")
        if tiled:
            raise ValueError("UniWAVE inference currently uses untiled VAE decoding")
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        if input_image.ndim != 4 or input_image.shape[1] != 3:
            raise ValueError("input_image must be [B,3,H,W]")
        batch, _, height, width = input_image.shape
        if height % 32 or width % 32:
            raise ValueError("Image H/W must be multiples of VAE16 × DiT patch2")
        if num_video_frames % 4 != 1 or action_horizon != (num_video_frames - 1) * self.action_video_freq_ratio:
            raise ValueError("action_horizon must equal (num_video_frames-1)*action_video_freq_ratio")
        timing = ActionTiming(horizon=action_horizon, stride=self.action_keyframe_stride)
        codec = make_action_codec(self.renderer_config)
        if (height, width) != (codec.height, codec.width):
            raise ValueError("Inference image geometry differs from the checkpoint renderer configuration")
        if proprio is not None:
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            if proprio.shape != (batch, 16):
                raise ValueError("proprio must be physical dual-arm EEF [B,16]")
        if self.action_keyframe_stride > 1 and proprio is None:
            raise ValueError("Keyframe interpolation requires the current physical EEF state in proprio")
        if initial_action_image is None:
            if proprio is None:
                raise ValueError("Provide current physical EEF state or its initial action image")
            initial_action_image = codec.render(proprio[:, None].expand(-1, codec.pack_size, -1)) * 2 - 1
        if initial_action_image.ndim == 3:
            initial_action_image = initial_action_image.unsqueeze(0)
        if initial_action_image.shape != input_image.shape:
            raise ValueError("Initial action image must match input RGB image shape")
        selected_stage = canonical_stage(stage or getattr(self, "inference_stage", self.stage))
        video_condition = self._encode(input_image.unsqueeze(2))
        action_condition = self._encode(initial_action_image.unsqueeze(2))
        if selected_stage == "idm":
            if future_video_latents is not None and future_video is not None:
                raise ValueError("Supply future_video or future_video_latents, not both")
            if future_video_latents is not None:
                expected = (batch, self.vae.z_dim, (num_video_frames - 1) // 4 + 1,
                            *video_condition.shape[3:])
                if tuple(future_video_latents.shape) != expected or not bool(torch.isfinite(future_video_latents).all()):
                    raise ValueError("IDM requires finite full RGB latents [B,C,1+future,H,W]")
                if not torch.allclose(future_video_latents[:, :, :1].to(video_condition), video_condition, atol=1e-5, rtol=1e-5):
                    raise ValueError("IDM RGB latent R0 must match the current input_image")
                video_condition = future_video_latents
            elif future_video is not None:
                if tuple(future_video.shape) != (batch, 3, num_video_frames, height, width) or not bool(torch.isfinite(future_video).all()):
                    raise ValueError("IDM requires finite full RGB video [B,3,1+future,H,W]")
                if not torch.equal(future_video[:, :, 0].to(input_image), input_image):
                    raise ValueError("IDM full RGB video must start with the current input_image R0")
                video_condition = self._encode(future_video)
            else:
                raise ValueError("IDM requires an explicit full future RGB video")
        if selected_stage == "acwm":
            if action_image_latents is not None and action_video is not None:
                raise ValueError("Supply action_video or action_image_latents, not both")
            if action_image_latents is not None:
                expected = (batch, self.vae.z_dim, (num_video_frames - 1) // 4 + 1,
                            *action_condition.shape[3:])
                if tuple(action_image_latents.shape) != expected or not bool(torch.isfinite(action_image_latents).all()):
                    raise ValueError("ACWM requires finite full Action Image latents [B,C,1+future,H,W]")
                if not torch.allclose(action_image_latents[:, :, :1].to(action_condition), action_condition, atol=1e-5, rtol=1e-5):
                    raise ValueError("ACWM Action Image latent A0 must match the current initial_action_image")
                action_condition = action_image_latents
            elif action_video is not None:
                if tuple(action_video.shape) != (batch, 3, num_video_frames, height, width) or not bool(torch.isfinite(action_video).all()):
                    raise ValueError("ACWM requires finite full Action Image video [B,3,1+future,H,W]")
                if not torch.equal(action_video[:, :, 0].to(initial_action_image), initial_action_image):
                    raise ValueError("ACWM full Action Image video must start with the current initial_action_image A0")
                action_condition = self._encode(action_video)
            else:
                raise ValueError("ACWM requires explicit full action-image video conditions")
        warmstart_arguments = {}
        if future_action_initial_latents is not None:
            if action_warmstart or previous_action_tail is not None or selected_stage != canonical_stage("policy"):
                raise ValueError("Preencoded warmstart requires policy and no pixel history arguments")
            warmstart_arguments['future_action_initial_latents'] = future_action_initial_latents
        if action_warmstart:
            if selected_stage != canonical_stage("policy") or action_horizon != 32 or num_video_frames != 9 or self.action_keyframe_stride != 1:
                raise ValueError("Action warmstart requires v1 policy32/9/stride1")
            from uniwave.inference.action_warmstart import aligned_action_video
            warm_video = aligned_action_video(initial_action_image, previous_action_tail, codec)
            aligned = self._encode(warm_video)
            if aligned.shape[2] != 3:
                raise ValueError("Nine Action Image frames must encode to three latent frames")
            warmstart_arguments['future_action_initial_latents'] = aligned[:,:,1:]
        elif previous_action_tail is not None:
            raise ValueError("Previous Action Image history requires explicit warmstart")
        context, context_mask = self._context(prompt=prompt, context=context, context_mask=context_mask, batch_size=batch)
        memory_arguments = {}
        if memory_video_latents is not None:
            memory_arguments = dict(memory_video_latents=memory_video_latents, memory_valid=memory_valid,
                memory_source_ticks=memory_source_ticks, window_control_tick=window_control_tick)
        result = self.infer_latents(
            condition_video_latents=video_condition, condition_action_latents=action_condition,
            context=context, context_mask=context_mask, num_latent_frames=(num_video_frames - 1) // 4 + 1,
            stage=selected_stage, num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift, seed=seed, rand_device=rand_device, noise_generators=noise_generators,
            **memory_arguments, **warmstart_arguments,
        )
        if return_analysis_conditions:
            if selected_stage != canonical_stage("policy"):
                raise ValueError("Execution capture requires Policy stage")
            result.update(analysis_rgb_anchor=video_condition.detach().clone(),
                          analysis_action_anchor=action_condition.detach().clone(),
                          analysis_context=context.detach().clone(),
                          analysis_context_mask=context_mask.detach().clone(),
                          analysis_initial_action_image=initial_action_image.detach().clone())
            result.update({key: value.detach().clone() for key, value in memory_arguments.items()})
        action_pixels = self.vae.decode(result["action_image_latents"], device=self.device)
        if return_action_pixels_only:
            result["action_video"] = action_pixels
            if return_video:
                result["video_tensor"] = self.vae.decode(result["video_latents"], device=self.device)
            return result
        keyframes = self.decode_action_video(action_pixels, decoder=decoder)
        if keyframes.shape != (batch, action_horizon // self.action_keyframe_stride, 16):
            raise ValueError("Decoded action keyframes disagree with the requested control horizon")
        actions = keyframes if self.action_keyframe_stride == 1 else timing.expand(keyframes, proprio.to(keyframes))
        result.update(action=actions, action_keyframes=keyframes, action_video=action_pixels)
        if return_video:
            result["video_tensor"] = self.vae.decode(result["video_latents"], device=self.device)
        return result

    @torch.no_grad()
    def infer_action_batch_isolated(self, *, input_image, proprio, prompt,
                                    noise_generators, decoder="rule", action_horizon=32,
                                    num_video_frames=9, num_inference_steps=20,
                                    return_video=False, return_pointmap=False,
                                    memory_video_latents=None, memory_valid=None,
                                    memory_source_ticks=None, window_control_tick=None,
                                    inference_mode=None):
        """Batch denoising with independent condition/decoder rejection per sample.

        Only RGB/state/text conditions are accepted. No invalid command placeholder
        is returned. Errors describe the original exception and the affected member.
        Common model/GPU failures propagate normally and remain unresolved.
        """
        from uniwave.representation.action_codec_factory import make_action_codec
        from uniwave.inference.deploy import validate_eef
        batch = input_image.shape[0]
        if (input_image.ndim != 4 or proprio.shape != (batch, 16)
                or len(prompt) != batch or len(noise_generators) != batch):
            raise ValueError("Batch conditions and persistent RNG streams must match")
        memory_arguments = {}
        memory_fields = dict(memory_video_latents=memory_video_latents, memory_valid=memory_valid,
                             memory_source_ticks=memory_source_ticks, window_control_tick=window_control_tick)
        if any(value is not None for value in memory_fields.values()):
            if any(value is None for value in memory_fields.values()):
                raise ValueError("All four memory fields are required together")
            if any(value.shape[0] != batch for value in memory_fields.values()):
                raise ValueError("Memory batch must match conditions")
            memory_arguments = memory_fields
        codec = make_action_codec(self.renderer_config)
        results, errors, diagnostics, initial_images, good = [None]*batch, [None]*batch, [None]*batch, [], []
        for index in range(batch):
            try:
                image = codec.render(proprio[index:index+1, None].expand(-1, codec.pack_size, -1)) * 2 - 1
                initial_images.append(image[0]);good.append(index)
            except Exception as error:
                errors[index] = dict(error_type=type(error).__name__, message=str(error), phase="initial_condition")
        if good:
            output = self.infer_action(input_image=input_image[good], proprio=proprio[good],
                initial_action_image=torch.stack(initial_images), prompt=[prompt[i] for i in good],
                noise_generators=[noise_generators[i] for i in good], decoder=decoder,
                action_horizon=action_horizon, num_video_frames=num_video_frames,
                num_inference_steps=num_inference_steps, return_video=return_video,
                **({'inference_mode': inference_mode} if inference_mode is not None else {}),
                return_action_pixels_only=True, return_analysis_conditions=return_video,
                **({"return_pointmap": True} if return_pointmap else {}),
                **{key: value[good] for key, value in memory_arguments.items()})
            for position, index in enumerate(good):
                item = {key: (dict(value) if key == "pointmap_decode_contract" else value[position:position+1])
                        for key, value in output.items()}
                try:
                    keyframes = self.decode_action_video(item["action_video"], decoder=decoder)
                    if keyframes.shape != (1, action_horizon // self.action_keyframe_stride, 16):
                        raise ValueError("Decoded action keyframes disagree with the requested control horizon")
                    actions = keyframes if self.action_keyframe_stride == 1 else ActionTiming(
                        horizon=action_horizon, stride=self.action_keyframe_stride).expand(
                            keyframes, proprio[index:index+1].to(keyframes))
                    # Same deployment validation as the existing predict_batch path.
                    validate_eef(actions.detach().float().cpu().numpy())
                    item.update(action=actions, action_keyframes=keyframes)
                    results[index] = item
                except Exception as error:
                    errors[index] = dict(error_type=type(error).__name__, message=str(error), phase="action_decoder")
                    diagnostics[index] = (item if return_video else {"action_video": item["action_video"]})
        return dict(results=results, errors=errors, diagnostics=diagnostics)

    @torch.no_grad()
    def decode_action_video(self, action_pixels, *, decoder="rule"):
        """Decode future EEF keyframes; infer_action expands them to control steps."""
        from uniwave.representation.action_codec_factory import make_action_codec
        codec = make_action_codec(self.renderer_config)
        if decoder == "rule":
            return codec.decode_video(action_pixels)
        if decoder != "cnn" or self.action_decoder is None:
            raise ValueError("decoder must be 'rule', or 'cnn' with a loaded action decoder")
        # A CNN can return a finite pose even for a blank image. Check the
        # generated glyphs before treating its prediction as an EEF command.
        _, diagnostics = codec.decode(action_pixels[:, :, 1:].movedim(1, 2),
                                      normalized=True, return_diagnostics=True)
        if not bool(diagnostics["valid_arm"].all()):
            raise ValueError("invalid action glyph: absent/nonfinite/degenerate markers")
        self.action_decoder.eval()
        return self.action_decoder.decode_video(action_pixels)

    @torch.no_grad()
    def infer(self, *, num_frames=None, action=None, action_cfg_scale=1.0, **kwargs):
        # Existing FastWAM evaluator passes future numeric action labels. They
        # are deliberately not an input to the joint policy.
        if action_cfg_scale != 1.0:
            raise ValueError("UniWAVE has no numeric action CFG")
        if num_frames is not None:
            kwargs["num_video_frames"] = num_frames
        kwargs["return_video"] = True
        result = self.infer_action(**kwargs)
        if result["video_tensor"].shape[0] == 1:
            from PIL import Image
            pixels = ((result["video_tensor"][0].float().clamp(-1, 1) + 1) * 127.5).to(torch.uint8).cpu()
            result["video"] = [Image.fromarray(frame.permute(1, 2, 0).numpy()) for frame in pixels.unbind(1)]
        return result

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {"uniwave_schema": self.checkpoint_schema, "dit": self.dit.state_dict(),
                   "stage": self.stage, "action_video_freq_ratio": self.action_video_freq_ratio,
                   "action_keyframe_stride": self.action_keyframe_stride,
                   "renderer_config": self.renderer_config,
                   "step": step, "initialization_provenance": self.initialization_provenance}
        if self.attention_contract is not None:
            payload["attention_contract"] = self.attention_contract
        if self.conditional_attention_contract is not None:
            payload['conditional_attention_contract'] = self.conditional_attention_contract
        if self.action_decoder is not None:
            payload["action_decoder"] = self.action_decoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None, *, component_scope="all"):
        if component_scope not in {"all", "video"}:
            raise ValueError("component_scope must be 'all' or 'video'")
        payload = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
        if "uniwave_schema" in payload:
            if component_scope == "all" and payload.get("attention_contract") != self.attention_contract:
                raise ValueError("Checkpoint attention contract differs from the current model")
            if component_scope == 'all' and payload.get('conditional_attention_contract') != self.conditional_attention_contract:
                raise ValueError('Checkpoint conditional attention contract differs from the current model')
            if payload["uniwave_schema"] not in (1, self.checkpoint_schema):
                raise ValueError("Unsupported UniWAVE checkpoint schema")
            if payload["action_video_freq_ratio"] != self.action_video_freq_ratio:
                raise ValueError("Checkpoint action packing differs from the current model")
            if payload["uniwave_schema"] == self.checkpoint_schema and "action_keyframe_stride" not in payload:
                raise ValueError("Checkpoint is missing its action keyframe stride")
            if payload.get("action_keyframe_stride", 1) != self.action_keyframe_stride:
                raise ValueError("Checkpoint action keyframe stride differs from the current model")
            if payload.get("renderer_config") != self.renderer_config:
                raise ValueError("Checkpoint action renderer configuration differs from the current model")
            self.dit.load_state_dict(payload["dit"], strict=True)
            if component_scope == "all":
                if ("action_decoder" in payload) != (self.action_decoder is not None):
                    raise ValueError("Checkpoint and model CNN decoder configuration differ")
                if self.action_decoder is not None:
                    self.action_decoder.load_state_dict(payload["action_decoder"], strict=True)
        else:
            if optimizer is not None:
                raise ValueError("Imported backbone checkpoints are weights-only warm starts")
            if "mot" in payload:
                prefix = "mixtures.video."
                weights = {key[len(prefix):]: value for key, value in payload["mot"].items() if key.startswith(prefix)}
            else:
                weights = payload.get("dit", payload)
            incompatible = self.dit.load_state_dict(weights, strict=False)
            if set(incompatible.missing_keys) != {"modality_embedding.weight"} or incompatible.unexpected_keys:
                raise ValueError(f"Backbone checkpoint mismatch: {incompatible}")
        if optimizer is not None:
            if component_scope != "all" or "optimizer" not in payload:
                raise ValueError("Optimizer restore requires a complete matching UniWAVE checkpoint")
            optimizer.load_state_dict(payload["optimizer"])
        if payload.get("initialization_provenance") is not None:
            self.initialization_provenance = payload["initialization_provenance"]
        return payload
