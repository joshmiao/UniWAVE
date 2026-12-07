"""Expand sparse absolute EEF keyframes into the robot's command clock.

With horizon=32 and stride=4, state[s] is the t=0 anchor. Keyframe k
(one based) is command[s + 4*k - 1], paired with RGB observation[s + 4*k].
The returned commands cover t=1..32; the initial anchor is never returned.
EEF layout is [left xyz, wxyz, gripper, right xyz, wxyz, gripper].
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F


def _validate_poses(poses: Tensor, name: str) -> None:
    if not poses.is_floating_point():
        raise ValueError(f"{name} must be a floating point tensor")
    if not bool(torch.isfinite(poses).all()):
        raise ValueError(f"{name} contains nonfinite EEF values")
    q = poses.reshape(*poses.shape[:-1], 2, 8)[..., 3:7]
    norms = torch.linalg.vector_norm(q.float() if q.dtype != torch.float64 else q, dim=-1)
    if bool((norms < 1e-6).any()):
        raise ValueError(f"{name} contains a zero or near-zero quaternion")
    # Permit low-precision roundoff while preserving unit-quaternion endpoints.
    if bool(((norms - 1).abs() > 0.01).any()):
        raise ValueError(f"{name} quaternions must have unit norm (within 0.01)")


def _slerp(start: Tensor, end: Tensor, fraction: Tensor) -> Tensor:
    """Shortest-path wxyz SLERP, stable at equal and antipodal quaternions."""
    start, end = F.normalize(start, dim=-1), F.normalize(end, dim=-1)
    dot = (start * end).sum(-1, keepdim=True)
    end = torch.where(dot < 0, -end, end)
    dot = dot.abs().clamp(max=1)
    # Keep the unused spherical branch finite too: torch.where evaluates both.
    angle = torch.acos(dot.clamp(max=1 - 1e-7))
    spherical = (torch.sin((1 - fraction) * angle) * start
                 + torch.sin(fraction * angle) * end) / torch.sin(angle)
    linear = torch.lerp(start, end, fraction)
    return F.normalize(torch.where(dot > 0.9995, linear, spherical), dim=-1)


@dataclass(frozen=True)
class ActionTiming:
    horizon: int = 32
    stride: int = 4

    def __post_init__(self) -> None:
        if any(type(value) is not int or value <= 0 for value in (self.horizon, self.stride)):
            raise ValueError("horizon and stride must be positive integers")
        if self.horizon % self.stride:
            raise ValueError("horizon must be divisible by stride")

    @property
    def num_keyframes(self) -> int:
        return self.horizon // self.stride

    @property
    def command_indices(self) -> tuple[int, ...]:
        return tuple(range(self.stride - 1, self.horizon, self.stride))

    def select_keyframes(self, commands: Tensor) -> Tensor:
        """Select command endpoints from [..., horizon, 16], without interpolation."""
        if commands.shape[-2:] != (self.horizon, 16):
            raise ValueError(f"commands must have shape [..., {self.horizon}, 16]")
        return commands[..., self.stride - 1::self.stride, :]

    def select_padding(self, padding: Tensor) -> Tensor:
        """Select [..., horizon] endpoint padding; True continues to mean invalid."""
        if padding.ndim < 1 or padding.shape[-1] != self.horizon or padding.dtype != torch.bool:
            raise ValueError(f"padding must be bool with shape [..., {self.horizon}]")
        return padding[..., self.stride - 1::self.stride]

    def expand(self, keyframes: Tensor, initial_state: Tensor, *, gripper_mode: str = "linear") -> Tensor:
        """Return differentiable commands [..., horizon, 16] from sparse keyframes.

        XYZ and gripper are linear, orientation follows shortest-path SLERP.
        gripper_mode='hold' instead holds the preceding gripper until the next
        keyframe's execution tick. Pose interpolation is unchanged in this ablation.
        Every stride-th command copies its keyframe exactly, including quaternion
        sign. Intermediate quaternion signs may differ; q and -q are the same pose.
        Input quaternions must be finite, nonzero and approximately unit length.
        Leading batch shapes, dtype and device must match. Invalid predictions
        raise: callers must retain a separate validity mask when evaluating them.
        """
        if keyframes.shape[-2:] != (self.num_keyframes, 16):
            raise ValueError(f"keyframes must have shape [..., {self.num_keyframes}, 16]")
        if initial_state.shape != keyframes.shape[:-2] + (16,):
            raise ValueError("initial_state must match keyframes' batch shape and end in 16")
        if initial_state.device != keyframes.device or initial_state.dtype != keyframes.dtype:
            raise ValueError("keyframes and initial_state must share dtype and device")
        if gripper_mode not in ("linear", "hold"):
            raise ValueError("gripper_mode must be 'linear' or 'hold'")
        _validate_poses(keyframes, "keyframes")
        _validate_poses(initial_state, "initial_state")
        if self.stride == 1:
            return keyframes

        # Keep geometric arithmetic in FP32 or FP64 even under mixed precision.
        dtype = torch.float64 if keyframes.dtype == torch.float64 else torch.float32
        end = keyframes.to(dtype)
        anchors = torch.cat((initial_state.to(dtype).unsqueeze(-2), end), dim=-2)
        shape = (*keyframes.shape[:-2], self.num_keyframes, 1, 2, 8)
        start, end = anchors[..., :-1, :].reshape(shape), end.reshape(shape)
        fraction = torch.arange(1, self.stride + 1, device=end.device, dtype=dtype)
        fraction = (fraction / self.stride).reshape(self.stride, 1, 1)
        xyz = torch.lerp(start[..., :3], end[..., :3], fraction)
        quaternion = _slerp(start[..., 3:7], end[..., 3:7], fraction)
        gripper = torch.lerp(start[..., 7:], end[..., 7:], fraction)
        if gripper_mode == "hold":
            gripper = start[..., 7:].expand_as(gripper)
        interpolated = torch.cat((xyz, quaternion, gripper), dim=-1)
        interpolated = torch.where(fraction == 1, end, interpolated)
        return interpolated.reshape(*keyframes.shape[:-2], self.horizon, 16).to(keyframes.dtype)

    def expand_validity(self, valid_keyframes: Tensor, initial_valid: Tensor | None = None) -> Tensor:
        """Propagate per-arm validity [..., K, 2] to [..., horizon, 2].

        Interior commands require both anchors; each endpoint requires only its
        own keyframe. The measured initial state defaults to valid for both arms.
        True means valid, unlike select_padding's True-means-padding convention.
        """
        if valid_keyframes.shape[-2:] != (self.num_keyframes, 2) or valid_keyframes.dtype != torch.bool:
            raise ValueError(f"valid_keyframes must be bool with shape [..., {self.num_keyframes}, 2]")
        initial_shape = valid_keyframes.shape[:-2] + (2,)
        if initial_valid is None:
            initial_valid = torch.ones(initial_shape, device=valid_keyframes.device, dtype=torch.bool)
        if initial_valid.shape != initial_shape or initial_valid.dtype != torch.bool:
            raise ValueError("initial_valid must be bool and match the initial per-arm shape")
        if initial_valid.device != valid_keyframes.device:
            raise ValueError("valid_keyframes and initial_valid must share device")
        previous = torch.cat((initial_valid.unsqueeze(-2), valid_keyframes[..., :-1, :]), dim=-2)
        interior = (previous & valid_keyframes).unsqueeze(-2)
        endpoint = torch.arange(self.stride, device=valid_keyframes.device) == self.stride - 1
        valid = torch.where(endpoint[:, None], valid_keyframes.unsqueeze(-2), interior)
        return valid.reshape(*valid_keyframes.shape[:-2], self.horizon, 2)
