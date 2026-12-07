"""Opt-in ACWM prefix and four-branch training; no inference changes."""
import hashlib
import json
import math
import random
from fractions import Fraction
from collections.abc import Mapping
from functools import lru_cache

import torch

BRANCHES = ('sync_joint', 'async_joint', 'acwm', 'idm')
SCHEDULE_SCHEMA = 'uniwave-acwm-prefix-four-branch-v1'
QUOTA_SCHEMA = 'uniwave-acwm-prefix-four-branch-quota-v2'
QUOTA_DRAW_SCHEMA = 'uniwave-four-branch-shuffled-ten-update-v1'
DRAW_SCHEMA = 'uniwave-four-branch-update-sha256-v1'
ASYNC_NOISE_CONTRACT = 'half_circle_independent_ra_pm_follower_v1'
INDEPENDENT_ASYNC_NOISE_CONTRACT = 'independent_ra_pm_follower_v1'
ASYNC_RNG_SCHEMA = 'uniwave-async-time-step-rank-sha256-v1'


def validate_async_noise_contract(value):
    if value not in (None, ASYNC_NOISE_CONTRACT, INDEPENDENT_ASYNC_NOISE_CONTRACT):
        raise ValueError(f'Unsupported asynchronous noise contract: {value!r}')
    return value


def normalize_schedule(value):
    required = {'schema', 'prefix_updates', 'total_updates', 'probabilities'}
    if not isinstance(value, Mapping) or set(value) != required or value['schema'] not in (SCHEDULE_SCHEMA, QUOTA_SCHEMA):
        raise ValueError('Explicit four-branch schedule schema/fields required')
    prefix, total = value['prefix_updates'], value['total_updates']
    if type(prefix) is not int or type(total) is not int or not 0 <= prefix < total:
        raise ValueError('Schedule requires integer 0 <= prefix_updates < total_updates')
    weights = value['probabilities']
    if len(weights) != 4 or any(isinstance(x, bool) or not math.isfinite(float(x)) or float(x) < 0 for x in weights):
        raise ValueError('Four finite nonnegative branch weights are required')
    total_weight = sum(float(x) for x in weights)
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise ValueError('Four-branch weights require a finite positive total')
    return dict(schema=value['schema'], prefix_updates=prefix, total_updates=total,
                probabilities=[float(x) / total_weight for x in weights])


def schedule_contract(schedule, async_noise_contract=None):
    contract = dict(schedule, branch_order=list(BRANCHES), draw_schema=DRAW_SCHEMA,
                mixed_update_index='global_update-minus-prefix_updates',
                uniform_sampling='independent_fp32_per_sample', shift=5.0,
                action_uniform_offset=0.5,
                time_coupling='rgb_pm=S5(u);action=S5((u+0.5)%1)',
                timestep_quantization='original_scheduler_training_dtype',
                inference='unchanged_synchronous_solver')
    if validate_async_noise_contract(async_noise_contract) is not None:
        contract.update(time_coupling=ASYNC_NOISE_CONTRACT, half_circle_probability=0.5,
            pointmap_sigma='independent_per_sample_fair_coin_follow_rgb_or_action',
            gaussian_noise='independent_per_stream_from_original_global_torch_rng',
            uniform_rng=ASYNC_RNG_SCHEMA,
            uniform_rng_seed_fields=['schema', 'mode_seed', 'global_update', 'distributed_rank'],
            uniform_rng_advances_global=False)
        contract['half_circle_action_uniform_offset'] = contract.pop('action_uniform_offset')
        if async_noise_contract == INDEPENDENT_ASYNC_NOISE_CONTRACT:
            contract['time_coupling'] = INDEPENDENT_ASYNC_NOISE_CONTRACT
            contract.pop('half_circle_probability')
            contract.pop('half_circle_action_uniform_offset')
    if schedule['schema'] == QUOTA_SCHEMA:
        contract.update(draw_schema=QUOTA_DRAW_SCHEMA, block_updates=10,
            block_allocation='largest_remainder_stable_branch_order',
            block_shuffle='private_python_random_sha256_seed',
            tail_allocation='largest_remainder_stable_branch_order')
    return contract


def branch_for_update(seed, update, schedule):
    if type(seed) is not int or type(update) is not int or not 0 <= update < schedule['total_updates']:
        raise ValueError('Invalid four-branch seed/update or exhausted total budget')
    if update < schedule['prefix_updates']:
        return 'acwm'
    index = update - schedule['prefix_updates']
    if schedule.get('schema') == QUOTA_SCHEMA:
        block = index // 10
        size = min(10, schedule['total_updates'] - schedule['prefix_updates'] - block * 10)
        return _quota_block(seed, block, size, tuple(schedule['probabilities']))[index % 10]
    key = json.dumps([DRAW_SCHEMA, seed, index], separators=(',', ':')).encode()
    value = (int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') >> 11) / 2**53
    cumulative = 0.0
    for branch, probability in zip(BRANCHES, schedule['probabilities']):
        cumulative += probability
        if value < cumulative:
            return branch
    return BRANCHES[-1]


@lru_cache(maxsize=128)
def _quota_block(seed, block, size, probabilities):
    weights = [Fraction(str(p)) for p in probabilities]
    exact = [size * p / sum(weights) for p in weights]
    counts = [int(p) for p in exact]
    order = sorted(range(4), key=lambda i: (-(exact[i] - counts[i]), i))
    for i in order[:size - sum(counts)]:
        counts[i] += 1
    branches = [branch for branch, count in zip(BRANCHES, counts) for _ in range(count)]
    key = json.dumps([QUOTA_DRAW_SCHEMA, seed, block], separators=(',', ':')).encode()
    random.Random(int.from_bytes(hashlib.sha256(key).digest(), 'big')).shuffle(branches)
    return tuple(branches)


def next_phase(completed, schedule):
    if completed < schedule['prefix_updates']:
        return 'acwm_prefix'
    return 'mixed' if completed < schedule['total_updates'] else 'complete'


@lru_cache(maxsize=64)
def _expected_counts(seed, prefix, total, probabilities, completed, schema=SCHEDULE_SCHEMA):
    """Replay metadata draws at save/restore only; no flow/noise RNG use."""
    counts = dict.fromkeys(BRANCHES, 0)
    counts['acwm'] = min(prefix, completed)
    schedule = dict(schema=schema, prefix_updates=prefix, total_updates=total, probabilities=probabilities)
    for update in range(prefix, completed):
        counts[branch_for_update(seed, update, schedule)] += 1
    return tuple(counts[branch] for branch in BRANCHES)


def validate_progress(state, schedule, completed):
    """Validate completed optimizer updates, not an in-flight selected sample."""
    if type(completed) is not int or not 0 <= completed <= schedule['total_updates']:
        raise RuntimeError('Invalid four-branch completed update count')
    counts = state.get('four_branch_counts')
    if (not isinstance(counts, dict) or set(counts) != set(BRANCHES)
            or any(type(n) is not int or n < 0 for n in counts.values())
            or sum(counts.values()) != completed):
        raise RuntimeError('Four-branch counts do not match completed global_step')
    aggregate = {'joint': counts['sync_joint'] + counts['async_joint'],
                 'acwm': counts['acwm'], 'idm': counts['idm']}
    if state.get('counts') != aggregate or state.get('last_update') != (completed - 1 if completed else None):
        raise RuntimeError('Four-branch aggregate counts/last update mismatch')
    prefix = schedule['prefix_updates']
    if counts['acwm'] < min(prefix, completed) or (completed <= prefix and counts['acwm'] != completed):
        raise RuntimeError('ACWM prefix contains non-ACWM updates')
    expected_counts = _expected_counts(state['contract']['mode_seed'], prefix,
        schedule['total_updates'], tuple(schedule['probabilities']), completed, schedule.get('schema', SCHEDULE_SCHEMA))
    if tuple(counts[branch] for branch in BRANCHES) != expected_counts:
        raise RuntimeError('Saved four-branch counts differ from deterministic draw history')
    last = branch_for_update(state['contract']['mode_seed'], completed - 1, schedule) if completed else None
    index = completed - 1 - prefix if completed > prefix else None
    if (state.get('last_branch') != last or state.get('last_branch_index') != index
            or state.get('next_phase') != next_phase(completed, schedule)):
        raise RuntimeError('Four-branch phase/cursor mismatch')
    skips = counts['acwm']
    if type(state.get('cnn_skipped_optimizer_calls')) is not int or state['cnn_skipped_optimizer_calls'] != skips:
        raise RuntimeError('CNN optimizer skip count mismatch')


def async_modality_timesteps(scheduler, batch_size, device, dtype):
    """Draw the original one FP32 u per sample; shift each derived u once."""
    if scheduler.shift != 5.0 or scheduler.num_train_timesteps != 1000:
        raise ValueError('Four-branch training requires original shift5/T1000')
    u = torch.rand((batch_size,), device=device, dtype=torch.float32)
    rgb = (scheduler._phi(u, scheduler.shift) * scheduler.num_train_timesteps).to(dtype)
    action_u = torch.remainder(u + 0.5, 1.0)
    action = (scheduler._phi(action_u, scheduler.shift) * scheduler.num_train_timesteps).to(dtype)
    return rgb, action


def async_time_generator(seed, update, rank, device):
    """Stateless update/rank stream; replay needs only the existing mode cursor.

    This private generator never advances global noise or mode randomness.
    The original global torch RNG still supplies Gaussian epsilon and EEF draws.
    """
    if (type(seed) is not int or type(update) is not int or update < 0
            or type(rank) is not int or rank < 0):
        raise ValueError('Async time RNG needs integer seed, update and rank')
    key = json.dumps([ASYNC_RNG_SCHEMA, seed, update, rank], separators=(',', ':')).encode()
    derived = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') % (2**63)
    return torch.Generator(device=device).manual_seed(derived)


def mixed_async_modality_timesteps(scheduler, batch_size, device, dtype, *, generator,
                                  pointmap=False, contract=ASYNC_NOISE_CONTRACT):
    """Sample the declared R/A time coupling; P fairly follows R or A.

    Every choice is made in unshifted FP32 u. Each resulting modality is shifted
    once, then quantized by the native training dtype. Epsilon is drawn elsewhere.
    The original contract retains its exact draws. Independent R/A uses those
    same two independent columns without applying the half-circle replacement.
    """
    if scheduler.shift != 5.0 or scheduler.num_train_timesteps != 1000:
        raise ValueError('Asynchronous noise requires original shift5/T1000')
    if generator is None:
        raise ValueError('A private async time generator is required')
    if validate_async_noise_contract(contract) is None:
        raise ValueError('Explicit independent or half-circle time contract required')
    draws = torch.rand((batch_size, 4), device=device, dtype=torch.float32, generator=generator)
    rgb_u, independent_action, half_coin, pm_coin = draws.unbind(1)
    action_u = (independent_action if contract == INDEPENDENT_ASYNC_NOISE_CONTRACT else
                torch.where(half_coin < 0.5, torch.remainder(rgb_u + 0.5, 1.0), independent_action))
    uniforms = (rgb_u, action_u)
    if pointmap:
        uniforms += (torch.where(pm_coin < 0.5, rgb_u, action_u),)
    return tuple((scheduler._phi(u, scheduler.shift) * scheduler.num_train_timesteps).to(dtype) for u in uniforms)


class ModalityTimeLayout:
    """Delegate semantic RoPE/attention; only diffusion frame times differ."""
    def __init__(self, original, timesteps):
        if len(timesteps) not in (2, 3) or any(t.ndim != 1 or t.shape != timesteps[0].shape for t in timesteps):
            raise ValueError('Expected RGB/Action[/PM] [B] timesteps')
        self.original = original
        self.timesteps = timesteps

    def __getattr__(self, name):
        return getattr(self.original, name)

    def frame_timesteps(self, unused):
        device = self.timesteps[0].device
        modalities = self.original.modality_indices(device)
        values = torch.stack(self.timesteps, dim=1)[:, modalities]
        return values * (~self.original.condition_frames(device))[None]


def async_joint_loss(model, sample, *, tiled=False, stage_profiler=None):
    inputs = model.build_inputs(sample, tiled=tiled, stage_profiler=stage_profiler)
    clean, layout = inputs['latents'], inputs['layout']
    if layout.stage != 'joint':
        raise ValueError('Asynchronous noise is a Joint training branch only')
    pointmap = getattr(model, 'enable_pointmap', False)
    if getattr(model, 'async_noise_contract', None) is None:
        rgb, action = async_modality_timesteps(model.train_scheduler, clean.shape[0], model.device, model.torch_dtype)
        times = (rgb, action, rgb) if pointmap else (rgb, action)
    else:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        generator = async_time_generator(model.mode_seed, sample['_training_update'], rank, model.device)
        times = mixed_async_modality_timesteps(model.train_scheduler, clean.shape[0], model.device,
            model.torch_dtype, generator=generator, pointmap=pointmap,
            contract=model.async_noise_contract)
        rgb, action = times[:2]
    noise = torch.randn_like(clean)
    modalities = layout.modality_indices(model.device)
    condition = layout.condition_frames(model.device)[None, None, :, None, None]
    noisy = torch.empty_like(clean)
    for index, timestep in enumerate(times):
        mask = modalities == index
        noisy[:, :, mask] = model.train_scheduler.add_noise(clean[:, :, mask], noise[:, :, mask], timestep)
    noisy = torch.where(condition, clean, noisy)
    prediction = model._predict(noisy, action, inputs['context'], inputs['context_mask'],
                                ModalityTimeLayout(layout, times))
    error = (prediction.float() - (noise - clean).float()).square().mean((1, 3, 4))
    target = inputs['valid'] & ~layout.condition_frames(model.device)[None]
    losses = [model._masked_loss(error, target & (modalities == index), model.train_scheduler.training_weight(timestep))
              for index, timestep in enumerate(times)]
    scales = (model.loss_lambda_video, model.loss_lambda_action)
    names = ('loss_video', 'loss_action')
    if pointmap:
        scales += (model.loss_lambda_pointmap,)
        names += ('loss_pointmap',)
    total = sum(scale * loss for scale, loss in zip(scales, losses))
    metrics = {name: loss.detach() for name, loss in zip(names, losses)}
    if pointmap or model.decoder_loss_weight:
        # Preserve the campaign EEF denominator, cap, zero graph and grad path.
        total, metrics = model._add_decoder_auxiliary(total, metrics, noisy=noisy,
            pred=prediction, clean=clean, timestep=action, condition=condition, sample=sample)
    return total, metrics
