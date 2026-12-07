"""RGB/action/Point Map layout shared by training and sampling."""
from dataclasses import dataclass

import torch

from uniwave.models.sequence import (canonical_stage, validate_attention_contract,
    OBSERVED_PREFIX_ATTENTION, validate_conditional_attention_contract)


@dataclass(frozen=True)
class PointMapSequenceLayout:
    """Store V0,A0,P0,V1,A1,P1,...; every Point Map frame is a target.

    The default preserves the original stage-specific condition closure and
    initial-block rule. The observed-prefix contract instead protects R0/A0
    while allowing all generated frames, including P0, to read the full main
    sequence. Clean diffusion conditions remain stage-specific in both cases.
    """

    latent_frames: int
    stage: str = "joint"
    attention_contract: str | None = None
    conditional_attention_contract: str | None = None

    def __post_init__(self):
        if self.latent_frames < 2:
            raise ValueError("A sequence requires an anchor and a future latent frame")
        object.__setattr__(self, "stage", canonical_stage(self.stage))
        validate_attention_contract(self.attention_contract)
        validate_conditional_attention_contract(self.conditional_attention_contract)

    def time_indices(self, device=None):
        return torch.arange(self.latent_frames, device=device).repeat_interleave(3)

    def modality_indices(self, device=None):
        return torch.arange(3, device=device).repeat(self.latent_frames)

    def condition_frames(self, device=None):
        time, modality = self.time_indices(device), self.modality_indices(device)
        condition = (time == 0) & (modality != 2)
        if self.stage == "acwm":
            condition |= modality == 1
        elif self.stage == "idm":
            condition |= modality == 0
        return condition

    def frame_attention_mask(self, device=None):
        time = self.time_indices(device)
        if self.attention_contract == OBSERVED_PREFIX_ATTENTION:
            observed = (time == 0) & (self.modality_indices(device) != 2)
            return ~observed[:, None] | observed[None, :]
        condition = self.condition_frames(device)
        allowed = ~condition[:, None] | condition[None, :]
        allowed &= (time[:, None] != 0) | (time[None, :] == 0)
        if self.stage == "acwm":
            allowed &= time[None, :] <= time[:, None]
        return allowed

    def attention_mask(self, tokens_per_frame, device=None):
        if tokens_per_frame < 1:
            raise ValueError("tokens_per_frame must be positive")
        return self.frame_attention_mask(device).repeat_interleave(
            tokens_per_frame, dim=0
        ).repeat_interleave(tokens_per_frame, dim=1)

    def frame_timesteps(self, timestep):
        if timestep.ndim != 1:
            raise ValueError("timestep must have shape [B]")
        return timestep[:, None] * (~self.condition_frames(timestep.device))[None]


def interleave_pointmap(video, action, pointmap):
    if video.ndim != 5 or video.shape != action.shape or video.shape != pointmap.shape:
        raise ValueError("RGB/action/Point Map latents must share [B,C,T,H,W]")
    return torch.stack((video, action, pointmap), dim=3).flatten(2, 3)


def deinterleave_pointmap(sequence):
    if sequence.ndim != 5 or sequence.shape[2] % 3:
        raise ValueError("Point Map sequences require [B,C,3*T,H,W]")
    return tuple(sequence[:, :, index::3] for index in range(3))
