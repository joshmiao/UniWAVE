"""Minimal configurable LoRA support for the two FastWAM DiT experts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


LORA_SCHEMA_VERSION = 1
LORA_TARGET_EXPERTS = ("video", "action")
LORA_DEFAULT_MODE = "video_action_dit"
LORA_MODES = {
    "all_lora",
    "video_action_dit",
    "video_dit",
    "action_dit",
}


def normalize_lora_config(config: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Validate the opt-in training config without adding defaults to old runs."""
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise TypeError(f"`lora` must resolve to a mapping, got {type(config).__name__}.")
    unknown = set(config) - {
        "enabled",
        "rank",
        "alpha",
        "dropout",
        "mode",
    }
    if unknown:
        raise ValueError(f"Unknown FastWAM LoRA config keys: {sorted(unknown)}")
    enabled = config.get("enabled", False)
    if not isinstance(enabled, bool):
        raise TypeError("`lora.enabled` must be a boolean.")
    if not enabled:
        return None

    rank = config.get("rank", 32)
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError("`lora.rank` must be a positive integer.")
    alpha = config.get("alpha", 32.0)
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError("`lora.alpha` must be a finite positive number.")
    alpha = float(alpha)
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("`lora.alpha` must be a finite positive number.")
    dropout = config.get("dropout", 0.0)
    if isinstance(dropout, bool) or not isinstance(dropout, Real):
        raise TypeError("`lora.dropout` must be a finite number in [0, 1).")
    dropout = float(dropout)
    if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
        raise ValueError("`lora.dropout` must be a finite number in [0, 1).")
    mode = config.get("mode", LORA_DEFAULT_MODE)
    if not isinstance(mode, str) or mode not in LORA_MODES:
        raise ValueError(
            "`lora.mode` must be one of "
            f"{sorted(LORA_MODES)}, got {mode!r}."
        )

    return {
        "rank": rank,
        "alpha": alpha,
        "dropout": dropout,
        "mode": mode,
    }


class LoRALinear(nn.Linear):
    """A Linear subclass that preserves the base ``weight``/``bias`` keys."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int,
        alpha: float,
        dropout: float,
        generator: torch.Generator,
    ) -> None:
        # Avoid nn.Linear.__init__: allocating another copy of a 5B model's
        # dense weights can exhaust device memory.  The original Parameter
        # objects are intentionally retained under their original names.
        nn.Module.__init__(self)
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.weight = base.weight
        self.bias = base.bias
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.lora_dropout = nn.Dropout(float(dropout))
        factory_kwargs = {
            "device": self.weight.device,
            "dtype": self.weight.dtype,
        }
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, self.in_features), **factory_kwargs)
        )
        self.lora_B = nn.Parameter(
            torch.empty((self.out_features, self.rank), **factory_kwargs)
        )
        self.reset_lora_parameters(generator=generator)

    def reset_lora_parameters(self, *, generator: torch.Generator) -> None:
        nn.init.kaiming_uniform_(
            self.lora_A,
            a=math.sqrt(5),
            generator=generator,
        )
        nn.init.zeros_(self.lora_B)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        base = F.linear(input, self.weight, self.bias)
        update = F.linear(
            F.linear(self.lora_dropout(input), self.lora_A),
            self.lora_B,
        )
        return base + update * self.scaling


def _collect_linear_targets(
    module: nn.Module,
    *,
    prefix: str,
) -> list[tuple[nn.Module, str, nn.Linear, str]]:
    targets: list[tuple[nn.Module, str, nn.Linear, str]] = []
    seen: dict[int, str] = {}

    def visit(parent: nn.Module, path: str) -> None:
        for name, child in parent._modules.items():
            if child is None:
                continue
            child_path = f"{path}.{name}" if path else name
            if isinstance(child, LoRALinear):
                raise RuntimeError(
                    "Found an existing LoRA layer without matching model metadata: "
                    f"{prefix}.{child_path}"
                )
            if isinstance(child, nn.Linear):
                previous = seen.setdefault(id(child), child_path)
                if previous != child_path:
                    raise RuntimeError(
                        "Shared Linear aliases inside a FastWAM expert are not "
                        f"supported: {prefix}.{previous} and {prefix}.{child_path}"
                    )
                targets.append((parent, name, child, f"{prefix}.{child_path}"))
            else:
                visit(child, child_path)

    visit(module, "")
    return targets


def inject_all_linear_lora(
    video_expert: nn.Module,
    action_expert: nn.Module,
    *,
    rank: int,
    alpha: float,
    dropout: float,
    mode: str,
    init_seed: int,
    expected_module_names: list[str] | None = None,
) -> list[str]:
    """Replace the selected Linear modules in each canonical expert once."""
    all_targets = [
        *_collect_linear_targets(video_expert, prefix="video"),
        *_collect_linear_targets(action_expert, prefix="action"),
    ]

    def selected(module_name: str) -> bool:
        if mode == "all_lora":
            return module_name not in {
                "action.action_encoder",
                "action.head",
            }
        if mode == "video_action_dit":
            return module_name.startswith(("video.blocks.", "action.blocks."))
        if mode == "video_dit":
            return module_name.startswith("video.blocks.")
        if mode == "action_dit":
            return module_name.startswith("action.blocks.")
        raise AssertionError(f"Unvalidated FastWAM LoRA mode: {mode}")

    targets = [target for target in all_targets if selected(target[3])]
    module_names = [target[3] for target in targets]
    if not module_names:
        raise RuntimeError("FastWAM LoRA found no Linear modules to wrap.")
    if len(module_names) != len(set(module_names)):
        raise RuntimeError("FastWAM LoRA target manifest contains duplicate paths.")
    if expected_module_names is not None and module_names != expected_module_names:
        raise RuntimeError(
            "FastWAM LoRA checkpoint target manifest differs from the current "
            "video/action DiT topology."
        )

    generators: dict[str, torch.Generator] = {}
    for parent, name, base, _ in targets:
        device = base.weight.device
        device_key = str(device)
        generator = generators.get(device_key)
        if generator is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(int(init_seed))
            generators[device_key] = generator
        replacement = LoRALinear(
            base,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            generator=generator,
        )
        replacement.train(base.training)
        parent._modules[name] = replacement
    return module_names


def iter_lora_modules(module: nn.Module):
    for child in module.modules():
        if isinstance(child, LoRALinear):
            yield child
