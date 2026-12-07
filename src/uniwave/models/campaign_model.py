"""Shared pure-task scheduling, RGB memory and globally normalized EEF."""
import copy
import torch
import torch.distributed as dist
from uniwave.models.auxiliary import DecoderAuxUniWAVE
from uniwave.models.pointmap_auxiliary import PointMapDecoderAuxUniWAVE
from uniwave.models.sequence import SequenceLayout, canonical_stage, deinterleave
from uniwave.models.pointmap_sequence import PointMapSequenceLayout, deinterleave_pointmap
from uniwave.models.memory_sequence import MemorySequenceLayout, validate_memory
from uniwave.training.campaign_modes import MODES, MODE_SCHEMA, mode_for_update, normalize_probabilities
from uniwave.representation.action_decoder import action_decoder_loss, decode_vae_differentiably
from uniwave.representation.action_timing import ActionTiming
from uniwave.training.training_schedule import (BRANCHES, DRAW_SCHEMA, normalize_schedule,
    schedule_contract, branch_for_update, next_phase, validate_progress, async_joint_loss)
from uniwave.training.training_schedule import validate_async_noise_contract

class CampaignMixin:
    def __init__(self, *args, training_regime='plain', mode_probabilities=None,
                 mode_seed=0, memory_frames=0, aux_global_sample_cap=32,
                 mode_prompt_contract=None, mode_prompt_cache=None,
                 training_schedule=None, async_noise_contract=None,
                 idm_condition_noise_contract=None, **kwargs):
        from uniwave.training.contracts import pure_method
        pure_method(dict(kwargs, training_regime=training_regime,
                         mode_probabilities=mode_probabilities, training_schedule=training_schedule,
                         idm_condition_noise_contract=idm_condition_noise_contract))
        if training_regime not in ('plain', 'mixed') or type(memory_frames) is not int or memory_frames not in (0, 1, 2):
            raise ValueError('Unsupported campaign regime or memory_frames')
        if type(mode_seed) is not int or type(aux_global_sample_cap) is not int or aux_global_sample_cap < 1:
            raise ValueError('Explicit integer mode seed and positive global auxiliary cap required')
        if training_regime == 'mixed' and mode_probabilities is None and training_schedule is None:
            raise ValueError('Mixed training requires explicit mode probabilities')
        if training_schedule is not None and (training_regime != 'mixed' or mode_probabilities is not None):
            raise ValueError('Four-branch schedule requires mixed regime and no legacy three-mode probabilities')
        self.training_schedule = None if training_schedule is None else normalize_schedule(training_schedule)
        self.async_noise_contract = validate_async_noise_contract(async_noise_contract)
        self.idm_condition_noise_contract = None
        if idm_condition_noise_contract is not None:
            from uniwave.models.idm_condition_noise import validate_noise_contract
            self.idm_condition_noise_contract = validate_noise_contract(idm_condition_noise_contract)
        self.training_regime = training_regime
        self.mode_probabilities = normalize_probabilities(mode_probabilities or (1, 0, 0))
        self.mode_seed = mode_seed
        self.memory_frames = memory_frames
        self.aux_global_sample_cap = aux_global_sample_cap
        self.mode_prompt_contract = None
        self.mode_prompt_cache = None
        self._generic_mode_contexts = None
        if mode_prompt_contract is not None or mode_prompt_cache is not None:
            from uniwave.data.mode_prompts import validate_contract, cache_identity, load_generic_contexts
            if training_regime != 'mixed':
                raise ValueError('Generic mode prompts require an explicit scheduled task')
            self.mode_prompt_contract = validate_contract(mode_prompt_contract)
            self.mode_prompt_cache = cache_identity(mode_prompt_cache)
            self._generic_mode_contexts = load_generic_contexts(mode_prompt_cache)
        self._active_update_mode = 'joint'
        self._last_mode_update = None
        self.mode_update_counts = {k: 0 for k in MODES}
        self.cnn_skipped_optimizer_calls = 0
        self.four_branch_counts = {k: 0 for k in BRANCHES}
        self._last_training_branch = None
        self._last_branch_index = None
        self._zero1_master_hook_expected = False
        super().__init__(*args, **kwargs)
        if self.stage != 'joint' or self.aux_decoder_mode != 'joint':
            raise ValueError('New campaign uses joint constructor and joint EEF gradients')
        if self.training_schedule is not None and (self.train_scheduler.shift != 5.0 or self.train_scheduler.num_train_timesteps != 1000):
            raise ValueError('Four-branch schedule requires the original shift5/T1000')

    def _branch_mode(self, branch):
        if branch in BRANCHES[:2]:
            return 'joint'
        return branch

    def _sequence_stage(self, sample):
        if self.training_regime == 'mixed' and '_training_mode' not in sample:
            raise ValueError('Mixed training requires trainer update-level mode binding')
        mode = canonical_stage(sample.get('_training_mode', 'joint'))
        if getattr(self, 'training_schedule', None) is not None:
            branch = sample.get('_training_branch')
            update = sample.get('_training_update')
            expected = branch_for_update(self.mode_seed, update, self.training_schedule)
            if (branch != expected or sample.get('_training_async_joint') is not (branch == 'async_joint')
                    or mode != self._branch_mode(branch)):
                raise ValueError('Sample lacks the correct update-bound four-branch mode/async flag')
        return mode

    def campaign_contract(self):
        contract = dict(schema='uniwave-new-campaign-v1', regime=self.training_regime,
            probabilities=list(self.mode_probabilities), mode_seed=self.mode_seed,
            draw_schema=MODE_SCHEMA, memory_frames=self.memory_frames,
            memory_contract=({0: None, 1: 'rgb_anchor_only_single_frame_slot_v1',
                              2: 'rgb_anchor_recent32_single_frame_slot_v1'}[self.memory_frames]),
            auxiliary_global_sample_cap=self.aux_global_sample_cap,
            auxiliary_denominator='all_eligible_valid_commands_global_v1',
            acwm_cnn_optimizer='adamw_role_master_pre_hook_skip_v1')
        if getattr(self, 'mode_prompt_contract', None) is not None:
            contract['mode_prompt_contract'] = self.mode_prompt_contract
            contract['mode_prompt_cache'] = self.mode_prompt_cache
        if getattr(self, 'training_schedule', None) is not None:
            contract['schema'] = 'uniwave-v5-mode-noise-curriculum-v1'
            contract['draw_schema'] = schedule_contract(self.training_schedule)['draw_schema']
            contract.pop('probabilities')
            contract['training_schedule'] = schedule_contract(self.training_schedule, getattr(self, 'async_noise_contract', None))
        attention = getattr(self, 'attention_contract', None)
        noise = getattr(self, 'async_noise_contract', None)
        if attention is not None or noise is not None:
            contract.update(schema='uniwave-v6-mode-noise-curriculum-v1',
                attention_contract=attention, async_noise_contract=noise)
        noise = getattr(self, 'idm_condition_noise_contract', None)
        if noise is not None:
            from uniwave.models.idm_condition_noise import noise_contract_metadata
            contract.update(idm_condition_noise_contract=noise,
                            idm_condition_noise=noise_contract_metadata())
        return contract

    def _auxiliary_contract(self):
        contract = super()._auxiliary_contract()
        contract['campaign'] = self.campaign_contract()
        return contract

    def optimizer_parameter_groups(self, named):
        groups = {'dit': [], 'cnn': []}
        for name, parameter in named:
            if name.startswith('dit.'):
                groups['dit'].append(parameter)
            elif name.startswith('action_decoder.'):
                groups['cnn'].append(parameter)
            else:
                raise ValueError(f'Unexpected new-campaign trainable parameter: {name}')
        if not all(groups.values()):
            raise ValueError('Both fixed DiT and CNN optimizer groups are required')
        return [{'params': values, 'uniwave_role': role} for role, values in groups.items()]

    def optimizer_step_pre_hook(self, optimizer, args, kwargs):
        if not isinstance(optimizer, torch.optim.AdamW):
            raise RuntimeError('CNN skip hook requires native torch AdamW')
        for group in optimizer.param_groups:
            if group.get('uniwave_role') not in ('dit', 'cnn'):
                raise RuntimeError('AdamW lost explicit DiT/CNN role grouping')
            if self._zero1_master_hook_expected and (len(group['params']) != 1 or group['params'][0].dtype != torch.float32):
                raise RuntimeError('ZeRO1 AdamW hook must target its group-local FP32 flat master')
            if self._active_update_mode == 'acwm' and group['uniwave_role'] == 'cnn':
                # ZeRO1 calls this on its group-local FP32 flat master before AdamW.
                for parameter in group['params']:
                    parameter.grad = None
                self.cnn_skipped_optimizer_calls += 1

    def prepare_training_sample(self, sample, update, accelerator):
        if getattr(accelerator, 'gradient_accumulation_steps', 1) != 1:
            raise ValueError('New campaign auxiliary cap/denominator requires accumulation=1')
        plugin = getattr(accelerator.state, 'deepspeed_plugin', None)
        if plugin is not None:
            zero = plugin.deepspeed_config.get('zero_optimization', {})
            offload = zero.get('offload_optimizer') or {}
            if zero.get('stage') != 1 or offload.get('device', 'none') != 'none':
                raise RuntimeError('Campaign CNN skip requires ZeRO1 without optimizer offload')
        self._zero1_master_hook_expected = plugin is not None
        world = accelerator.num_processes
        paired_auxiliary = world == 2 * self.aux_global_sample_cap and self.aux_max_samples_per_rank == 1
        if not paired_auxiliary and (self.aux_global_sample_cap % world or self.aux_max_samples_per_rank != self.aux_global_sample_cap // world):
            raise ValueError('Auxiliary cap requires global cap / world, or one sample per adjacent rank pair')
        schedule = getattr(self, 'training_schedule', None)
        if schedule is None:
            choices = MODES
            expected = mode_for_update(self.mode_seed, update, self.mode_probabilities) if self.training_regime == 'mixed' else ('joint')
        else:
            choices = BRANCHES
            expected = branch_for_update(self.mode_seed, update, schedule)
            if self._last_mode_update not in (None, update - 1, update) or (self._last_mode_update is None and update != 0):
                raise RuntimeError('Four-branch updates require a continuous or fully restored cursor')
        index = torch.tensor(choices.index(expected) if accelerator.is_main_process else 0, device=self.device)
        if world > 1:
            if not dist.is_initialized() or dist.get_world_size() != world:
                raise RuntimeError('Shared mode requires initialized world-size-matched process group')
            dist.broadcast(index, src=0)
        selected = choices[int(index)]
        if selected != expected:
            raise RuntimeError('Rank configuration disagrees with broadcast update mode')
        mode = self._branch_mode(selected) if schedule is not None else selected
        self._active_update_mode = mode  # Set before Accelerate backward/engine.step.
        if self._last_mode_update != update:
            self.mode_update_counts[mode] += 1
            self._last_mode_update = update
            if schedule is not None:
                self.four_branch_counts[selected] += 1
                self._last_training_branch = selected
                self._last_branch_index = update - schedule['prefix_updates'] if update >= schedule['prefix_updates'] else None
        if schedule is not None:
            sample = dict(sample, _training_branch=selected, _training_update=update,
                          _training_async_joint=selected == 'async_joint')
        return self._mode_conditioned_sample(dict(sample, _training_mode=mode), mode)

    def _mode_conditioned_sample(self, sample, mode):
        if self.mode_prompt_contract is None or mode == 'joint':
            return sample
        from uniwave.data.mode_prompts import context_pair
        if sample['context'].ndim != 3 or sample['context_mask'].shape != sample['context'].shape[:2]:
            raise ValueError('Mode prompts require the original batched Policy text pair')
        context, mask = context_pair(self._generic_mode_contexts, mode, sample['context'].shape[0])
        return dict(sample, context=context, context_mask=mask)

    def campaign_training_state(self):
        state = dict(contract=self.campaign_contract(), counts=dict(self.mode_update_counts),
            last_update=self._last_mode_update, cnn_skipped_optimizer_calls=self.cnn_skipped_optimizer_calls)
        if getattr(self, 'training_schedule', None) is not None:
            completed = sum(self.four_branch_counts.values())
            state.update(four_branch_counts=dict(self.four_branch_counts),
                         last_branch=self._last_training_branch, last_branch_index=self._last_branch_index,
                         next_phase=next_phase(completed, self.training_schedule))
        return state

    def validate_training_progress(self, global_step):
        if getattr(self, 'training_schedule', None) is not None:
            validate_progress(self.campaign_training_state(), self.training_schedule, global_step)

    def restore_campaign_training_state(self, state):
        if state.get('contract') != self.campaign_contract():
            raise RuntimeError('Full-state campaign mode/memory contract mismatch')
        counts = state.get('counts')
        if not isinstance(counts, dict) or set(counts) != set(self.mode_update_counts) or any(type(v) is not int or v < 0 for v in counts.values()):
            raise RuntimeError('Invalid saved mode update counts')
        if getattr(self, 'training_schedule', None) is not None:
            validate_progress(state, self.training_schedule, sum(counts.values()))
            self.four_branch_counts = dict(state['four_branch_counts'])
            self._last_training_branch = state['last_branch']
            self._last_branch_index = state['last_branch_index']
        self.mode_update_counts = dict(counts)
        self._last_mode_update = state['last_update']
        self.cnn_skipped_optimizer_calls = state['cnn_skipped_optimizer_calls']

    def build_inputs(self, sample, tiled=False, stage_profiler=None):
        if self.mode_prompt_contract is not None:
            sample = self._mode_conditioned_sample(sample, self._sequence_stage(sample))
        inputs = super().build_inputs(sample, tiled=tiled, stage_profiler=stage_profiler)
        if self.memory_frames:
            memory, valid = validate_memory(sample, inputs['latents'], self.device, self.torch_dtype, self.memory_frames)
            inputs['latents'] = torch.cat((memory, inputs['latents']), dim=2)
            inputs['valid'] = torch.cat((torch.zeros_like(valid), inputs['valid']), dim=1)
            inputs['layout'] = MemorySequenceLayout(inputs['layout'], valid, self.memory_frames)
        return inputs

    def _action_stream(self, value):
        if self.memory_frames:
            value = MemorySequenceLayout.strip_memory(value, self.memory_frames)
        return (deinterleave_pointmap(value) if getattr(self, 'enable_pointmap', False) else deinterleave(value))[1]

    def _add_decoder_auxiliary(self, total, metrics, **values):
        auxiliary, extra = self._auxiliary_loss(**values)
        return total + self.decoder_loss_weight * auxiliary, dict(metrics, **extra)

    def _auxiliary_loss(self, *, noisy, pred, clean, timestep, condition, sample):
        mode = self._sequence_stage(sample)
        if mode == 'acwm':
            # Keep reducer parameter participation, then skip the CNN master group.
            zero = pred.sum() * 0
            for parameter in self.action_decoder.parameters():
                zero = zero + parameter.sum() * 0
            return zero, dict(loss_decoder=zero.detach(), aux_eligible_samples=zero.detach(),
                aux_selected_samples=zero.detach(), aux_applicable=zero.detach())
        sigma = timestep.float() / self.train_scheduler.num_train_timesteps
        target = sample['action'].to(device=pred.device, dtype=torch.float32)
        timing = ActionTiming(horizon=target.shape[1], stride=self.action_keyframe_stride)
        target = timing.select_keyframes(target)
        padding = sample.get('action_is_pad')
        valid = torch.ones(target.shape[:2], dtype=torch.bool, device=pred.device) if padding is None else ~timing.select_padding(padding.to(pred.device)).bool()
        counts = valid.sum(1)
        eligible = (sigma <= self.decoder_max_sigma) & (counts > 0)
        world = dist.get_world_size() if dist.is_initialized() else 1
        paired_auxiliary = world == 2 * self.aux_global_sample_cap and self.aux_max_samples_per_rank == 1
        if paired_auxiliary:
            from uniwave.models.auxiliary_sampling import paired_auxiliary_indices
            local_count = eligible.sum().reshape(1)
            gathered = [torch.empty_like(local_count) for _ in range(world)]
            dist.all_gather(gathered, local_count)
            indices, importance = paired_auxiliary_indices(
                eligible, [value.item() for value in gathered], rank=dist.get_rank(),
                mode_seed=self.mode_seed, update=sample.get('_training_update', self._last_mode_update))
        else:
            # Keep historical selection and default RNG consumption exactly intact.
            indices = self._select_aux_indices(eligible)
        eligible_count, selected_count = eligible.sum(), indices.numel()
        totals = torch.stack((counts[eligible].sum().float(), eligible_count.float(),
            pred.new_tensor(selected_count, dtype=torch.float32)))
        world = dist.get_world_size() if dist.is_initialized() else 1
        if dist.is_initialized():
            dist.all_reduce(totals)
        denominator = totals[0]
        numerator = pred.sum() * 0
        if not selected_count:
            for parameter in self.action_decoder.parameters():
                numerator = numerator + parameter.sum() * 0
        else:
            action_noisy, action_pred, action_clean = (self._action_stream(value) for value in (noisy, pred, clean))
            action_condition = self._action_stream(condition)
            for index in indices.split(self.aux_decode_batch_size):
                estimate = action_noisy[index] - sigma[index].to(pred.dtype)[:, None, None, None, None] * action_pred[index]
                estimate = torch.where(action_condition, action_clean[index], estimate)
                pixels = decode_vae_differentiably(self.vae, estimate)
                decoded = self.action_decoder.decode_video(pixels)
                if decoded.shape != target[index].shape:
                    raise ValueError('EEF decode must match complete future command sequence')
                numerator = numerator + action_decoder_loss(decoded, target[index], valid_mask=valid[index]) * counts[index].sum()
            numerator = numerator * (importance if paired_auxiliary else eligible_count / selected_count)
        loss = numerator * world / denominator.clamp_min(1)
        # Metrics use detached global numerators; they are not the backward scaling.
        # Empty-selection ranks can retain BF16; collectives need one dtype.
        report = numerator.detach().float().clone()
        if dist.is_initialized():
            dist.all_reduce(report)
        report = report / denominator.clamp_min(1)
        return loss, dict(loss_decoder=report, aux_eligible_samples=eligible_count.detach().float(),
            aux_selected_samples=pred.new_tensor(selected_count), aux_applicable=pred.new_tensor(1),
            aux_global_valid_commands=denominator.detach(),
            aux_global_eligible_samples=totals[1].detach(), aux_global_selected_samples=totals[2].detach())

    def training_loss(self, sample, **kwargs):
        mode = self._sequence_stage(sample)
        if mode == 'idm' and self.idm_condition_noise_contract is not None:
            from uniwave.models.idm_condition_noise import idm_condition_training_loss
            loss, metrics = idm_condition_training_loss(self, sample, **kwargs)
        elif getattr(self, 'training_schedule', None) is not None and sample['_training_async_joint']:
            loss, metrics = async_joint_loss(self, sample, **kwargs)
        else:
            loss, metrics = super().training_loss(sample, **kwargs)
        metrics.update({f'mode_{name}': loss.detach().new_tensor(int(mode == name)) for name in self.mode_update_counts})
        if getattr(self, 'training_schedule', None) is not None:
            metrics.update({f'branch_{name}': loss.detach().new_tensor(int(sample['_training_branch'] == name)) for name in BRANCHES})
        return loss, metrics

    def _resolve_inference_steps(self, mode, value):
        return 20 if value is None else value

    @torch.no_grad()
    def infer_action(self, **kwargs):
        from uniwave.inference.deployment_modes import resolve_mode_arguments
        kwargs = resolve_mode_arguments(self, kwargs)
        mode = canonical_stage(kwargs.get('stage') or getattr(self, 'inference_stage', self.stage))
        kwargs = dict(kwargs, num_inference_steps=self._resolve_inference_steps(mode, kwargs.get('num_inference_steps')))
        if self.mode_prompt_contract is not None and mode != 'joint':
            from uniwave.data.mode_prompts import context_pair
            image = kwargs['input_image']
            batch = 1 if image.ndim == 3 else image.shape[0]
            context, mask = context_pair(self._generic_mode_contexts, mode, batch)
            kwargs = dict(kwargs, prompt=None, context=context, context_mask=mask)
        return super().infer_action(**kwargs)

    @torch.no_grad()
    def infer_action_batch_isolated(self, *, num_inference_steps=None, **kwargs):
        steps = self._resolve_inference_steps('joint', num_inference_steps)
        return super().infer_action_batch_isolated(num_inference_steps=steps, **kwargs)

    @torch.no_grad()
    def infer_latents(self, *, condition_video_latents, condition_action_latents, context,
                     context_mask, num_latent_frames, stage=None, num_inference_steps=None,
                     sigma_shift=None, seed=None, rand_device='cpu', noise_generators=None,
                     memory_video_latents=None, memory_valid=None, memory_source_ticks=None,
                     window_control_tick=None, sampling='sync', inference_mode=None, solver='euler'):
        stage = stage or getattr(self, 'inference_stage', self.stage)
        if solver not in ('euler', 'heun'):
            raise ValueError('Explicit solver must be euler or heun')
        if solver == 'heun' and (sampling != 'sync' or inference_mode is not None
                or canonical_stage(stage or 'joint') not in ('acwm', 'idm')
                or not self.memory_frames or self.attention_contract != 'observed_prefix_bidirectional_v1'):
            raise ValueError('Heun is supported only for explicit native Memory ACWM/IDM')
        from uniwave.inference.deployment_modes import validate_inference_mode
        validate_inference_mode(inference_mode)
        if sampling != 'sync':
            raise ValueError('Pure-method inference uses synchronous full-sequence sampling')
        num_inference_steps = self._resolve_inference_steps(stage, num_inference_steps)
        mode = canonical_stage(stage or ('joint'))
        if self.mode_prompt_contract is not None and mode != 'joint':
            from uniwave.data.mode_prompts import context_pair
            context, context_mask = context_pair(
                self._generic_mode_contexts, mode, condition_video_latents.shape[0])
        arguments = dict(condition_video_latents=condition_video_latents,
            condition_action_latents=condition_action_latents, context=context, context_mask=context_mask,
            num_latent_frames=num_latent_frames, stage=mode, num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift, seed=seed, rand_device=rand_device, noise_generators=noise_generators)
        if not self.memory_frames:
            if memory_video_latents is not None:
                raise ValueError('Memory inputs supplied to a model with memory disabled')
            return super().infer_latents(**arguments)
        self.eval()
        video = condition_video_latents.to(device=self.device, dtype=self.torch_dtype)
        action = condition_action_latents.to(video)
        pm = getattr(self, 'enable_pointmap', False)
        streams = 3 if pm else 2
        main_layout = (PointMapSequenceLayout if pm else SequenceLayout)(num_latent_frames, mode, self.attention_contract,
            self.conditional_attention_contract)
        expected_video = num_latent_frames if mode == 'idm' else 1
        expected_action = num_latent_frames if mode == 'acwm' else 1
        if video.ndim != 5 or action.ndim != 5 or video.shape[1] != self.vae.z_dim or video.shape[2] != expected_video or action.shape[2] != expected_action or video.shape[:2] + video.shape[3:] != action.shape[:2] + action.shape[3:]:
            raise ValueError('Explicit mode condition streams have incorrect geometry')
        if not bool(torch.isfinite(video).all() and torch.isfinite(action).all()):
            raise ValueError('Condition latents must be finite')
        layout = main_layout
        if self.memory_frames:
            memory, valid = validate_memory(dict(memory_video_latents=memory_video_latents,
                memory_valid=memory_valid, memory_source_ticks=memory_source_ticks,
                window_control_tick=window_control_tick), video, self.device, self.torch_dtype, self.memory_frames)
            layout = MemorySequenceLayout(main_layout, valid, self.memory_frames)
        elif any(value is not None for value in (memory_video_latents, memory_valid, memory_source_ticks, window_control_tick)):
            raise ValueError('Memory inputs supplied to a model with memory disabled')
        context, context_mask = self._context(context=context, context_mask=context_mask, batch_size=video.shape[0])
        shape = (video.shape[0], video.shape[1], streams * num_latent_frames, *video.shape[3:])
        if noise_generators is None:
            generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
            main = torch.randn(shape, device=rand_device, generator=generator, dtype=torch.float32).to(video)
        else:
            if seed is not None or len(noise_generators) != shape[0] or any(str(g.device) != str(torch.device(rand_device)) for g in noise_generators):
                raise ValueError('One persistent generator/member, no seed, matching rand_device required')
            main = torch.cat([torch.randn((1, *shape[1:]), device=rand_device, generator=g, dtype=torch.float32) for g in noise_generators]).to(video)
        clean = torch.zeros_like(main)
        clean[:, :, 0:streams * expected_video:streams] = video
        clean[:, :, 1:streams * expected_action:streams] = action
        if self.memory_frames:
            clean = torch.cat((memory, clean), dim=2)
            sequence = torch.cat((memory, main), dim=2)
        else:
            sequence = main
        condition = layout.condition_frames(self.device)[None, None, :, None, None]
        sequence = torch.where(condition, clean, sequence)
        timesteps, deltas = self.infer_scheduler.build_inference_schedule(num_inference_steps, self.device, self.torch_dtype, shift_override=sigma_shift)
        if solver == 'heun':
            from uniwave.inference.native_heun import integrate_heun
            sequence = integrate_heun(sequence, timesteps, deltas,
                predict=lambda value, time: self._predict(value, time.expand(video.shape[0]), context, context_mask, layout),
                step=self.infer_scheduler.step, condition=condition, clean=clean)
        else:
            for timestep, delta in zip(timesteps, deltas):
                prediction = self._predict(sequence, timestep.expand(video.shape[0]), context, context_mask, layout)
                sequence = self.infer_scheduler.step(prediction, delta, sequence)
                sequence = torch.where(condition, clean, sequence)
        main = MemorySequenceLayout.strip_memory(sequence, self.memory_frames) if self.memory_frames else sequence
        outputs = deinterleave_pointmap(main) if pm else deinterleave(main)
        return dict(zip(('video_latents', 'action_image_latents', 'pointmap_latents')[:streams], outputs))

class CampaignDecoderAuxUniWAVE(CampaignMixin, DecoderAuxUniWAVE):
    pass

class CampaignPointMapDecoderAuxUniWAVE(CampaignMixin, PointMapDecoderAuxUniWAVE):
    pass
