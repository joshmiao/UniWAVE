"""Shared train/inference layout for separately encoded RGB and action videos."""
from dataclasses import dataclass

import torch

OBSERVED_PREFIX_ATTENTION = "observed_prefix_bidirectional_v1"


def validate_conditional_attention_contract(value):
    if value is not None:
        raise ValueError(f'Unsupported conditional attention contract: {value!r}')
    return value










def validate_attention_contract(value):
    if value not in (None, OBSERVED_PREFIX_ATTENTION):
        raise ValueError(f"Unsupported attention contract: {value!r}")
    return value


def canonical_stage(stage: str) -> str:
    aliases = {"policy": "joint"}
    stage = aliases.get(stage, stage)
    if stage not in {"joint", "acwm", "idm"}:
        raise ValueError(f"Unsupported UniWAVE stage: {stage!r}")
    return stage


@dataclass(frozen=True)
class SequenceLayout:
    """One pair of latent frames per physical time group, including the anchor.

    Storage order is always R0,A0,R1,A1,... . Default ACWM attention uses
    semantic time. An explicit attention contract can change visibility
    without changing storage, positions or stage-specific clean conditions.
    """

    latent_frames: int
    stage: str = "joint"
    attention_contract: str | None = None
    conditional_attention_contract: str | None = None

    def __post_init__(self):
        if self.latent_frames < 2:
            raise ValueError("A sequence requires an anchor and a future latent frame.")
        object.__setattr__(self, "stage", canonical_stage(self.stage))
        validate_attention_contract(self.attention_contract)
        validate_conditional_attention_contract(self.conditional_attention_contract)

    def time_indices(self, device=None) -> torch.Tensor:
        return torch.arange(self.latent_frames, device=device).repeat_interleave(2)

    def modality_indices(self, device=None) -> torch.Tensor:
        return torch.arange(2, device=device).repeat(self.latent_frames)

    def condition_frames(self, device=None) -> torch.Tensor:
        time = self.time_indices(device)
        modality = self.modality_indices(device)
        condition = time == 0
        if self.stage == "acwm":
            condition |= modality == 1
        elif self.stage == "idm":
            condition |= modality == 0
        return condition

    def frame_attention_mask(self, device=None) -> torch.Tensor:
        time = self.time_indices(device)
        if self.attention_contract == OBSERVED_PREFIX_ATTENTION:
            observed = time == 0
            return ~observed[:, None] | observed[None, :]
        condition = self.condition_frames(device)
        # Clean conditions never read denoising targets. This closure matters:
        # otherwise a condition token could relay a forbidden future token.
        allowed = ~condition[:, None] | condition[None, :]
        if self.stage == "acwm":
            allowed &= time[None, :] <= time[:, None]
        return allowed

    def attention_mask(self, tokens_per_frame: int, device=None) -> torch.Tensor:
        if tokens_per_frame < 1:
            raise ValueError("tokens_per_frame must be positive")
        return self.frame_attention_mask(device).repeat_interleave(
            tokens_per_frame, dim=0
        ).repeat_interleave(tokens_per_frame, dim=1)

    def frame_timesteps(self, timestep: torch.Tensor) -> torch.Tensor:
        if timestep.ndim != 1:
            raise ValueError("timestep must have shape [B]")
        return timestep[:, None] * (~self.condition_frames(timestep.device))[None, :]




def interleave(video: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    if video.ndim != 5 or video.shape != action.shape:
        raise ValueError("RGB/action latents must have identical [B,C,T,H,W] shapes")
    return torch.stack((video, action), dim=3).flatten(2, 3)


def deinterleave(sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if sequence.ndim != 5 or sequence.shape[2] % 2:
        raise ValueError("Interleaved latents require [B,C,2*T,H,W]")
    return sequence[:, :, 0::2], sequence[:, :, 1::2]


def latent_validity(padding: torch.Tensor, raw_per_latent: int) -> torch.Tensor:
    """FastWAM loss validity: exclude only an entirely padded VAE group.

    A mixed group retains its whole latent loss because causal VAE compression
    mixes real and repeated frames. Per-command decoder supervision masks raw
    padding separately. This validity never changes transformer attention.
    """
    if raw_per_latent < 1 or padding.ndim != 2 or padding.shape[1] % raw_per_latent:
        raise ValueError("Padding length must be divisible by raw_per_latent")
    return ~padding.bool().reshape(padding.shape[0], -1, raw_per_latent).all(-1)
