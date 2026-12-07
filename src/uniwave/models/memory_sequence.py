"""Explicit one/two RGB condition roles around the unchanged main layout."""
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class MemorySequenceLayout:
    main: object
    memory_valid: torch.Tensor
    memory_frames: int = 2

    def __post_init__(self):
        valid = self.memory_valid
        if type(self.memory_frames) is not int or self.memory_frames not in (1, 2):
            raise ValueError('Memory layout requires explicit one or two roles')
        if valid.ndim != 2 or valid.shape[1] != self.memory_frames or valid.dtype != torch.bool or not bool(valid[:, 0].all()):
            raise ValueError('Memory validity requires [B,expected_roles] bool and valid anchor')

    @property
    def stage(self):
        return self.main.stage

    def time_indices(self, device=None):
        # Role order, not physical elapsed time. Native DiT FP64 RoPE unchanged.
        return torch.cat((torch.arange(self.memory_frames, device=device), self.main.time_indices(device) + 2))

    def modality_indices(self, device=None):
        return torch.cat((torch.zeros(self.memory_frames, device=device, dtype=torch.long), self.main.modality_indices(device)))

    def condition_frames(self, device=None):
        return torch.cat((torch.ones(self.memory_frames, device=device, dtype=torch.bool), self.main.condition_frames(device)))

    def frame_timesteps(self, timestep):
        return timestep[:, None] * (~self.condition_frames(timestep.device))[None]

    def frame_attention_mask(self, device=None):
        main = self.main.frame_attention_mask(device)
        batch = self.memory_valid.shape[0]
        count = self.memory_frames
        frames = main.shape[0] + count
        allowed = torch.zeros((batch, frames, frames), dtype=torch.bool, device=device)
        allowed[:, count:, count:] = main
        valid = self.memory_valid.to(device)
        allowed[:, count:, :count] = valid[:, None, :]
        allowed[:, 0, 0] = True
        if count == 2:
            allowed[:, 1, :2] = valid
        # Invalid recent query still reads anchor; invalid recent is never a key.
        return allowed

    def attention_mask(self, tokens_per_frame, device=None):
        if tokens_per_frame < 1:
            raise ValueError('tokens_per_frame must be positive')
        return self.frame_attention_mask(device).repeat_interleave(tokens_per_frame, -2).repeat_interleave(tokens_per_frame, -1)[:, None]

    @staticmethod
    def strip_memory(sequence, memory_frames=2):
        if type(memory_frames) is not int or memory_frames not in (1, 2):
            raise ValueError('Explicit one or two roles required when stripping')
        if sequence.ndim != 5 or sequence.shape[2] < memory_frames + 4:
            raise ValueError('Expected memory prefix and main video/action frames')
        return sequence[:, :, memory_frames:]


def validate_memory(sample, main, device, dtype, memory_frames=2):
    if type(memory_frames) is not int or memory_frames not in (1, 2):
        raise ValueError('Expected memory role count must be one or two')
    required = ('memory_video_latents', 'memory_valid', 'memory_source_ticks', 'window_control_tick')
    if any(sample.get(k) is None for k in required):
        raise ValueError('Memory model requires latents, valid flags, source ticks and current control tick')
    memory = sample['memory_video_latents'].to(device=device, dtype=dtype)
    valid = sample['memory_valid'].to(device=device)
    source = sample['memory_source_ticks'].to(device=device)
    current = sample['window_control_tick'].to(device=device)
    if memory.shape != (main.shape[0], main.shape[1], memory_frames, *main.shape[3:]) or not bool(torch.isfinite(memory).all()):
        raise ValueError('Independent memory latents must be finite [B,C,expected_roles,H,W] matching main stream')
    if valid.dtype != torch.bool or valid.shape != (main.shape[0], memory_frames):
        raise ValueError('memory_valid must be [B,expected_roles] bool')
    if source.dtype != torch.int64 or source.shape != valid.shape or current.dtype != torch.int64 or current.shape != (main.shape[0],):
        raise ValueError('Source ticks [B,expected_roles] and current tick [B] must be int64')
    if bool((current < 0).any()) or not bool(valid[:, 0].all()) or bool((source[:, 0] != 0).any()):
        raise ValueError('Anchor must be valid episode tick0 and current tick nonnegative')
    if memory_frames == 2 and (not torch.equal(valid[:, 1], current >= 32) or not torch.equal(source[:, 1], (current - 32).clamp_min(0))):
        raise ValueError('Recent memory must be exact T−32; early fallback tick0 is invalid')
    return memory, valid
