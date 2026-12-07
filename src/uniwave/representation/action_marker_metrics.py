"""Explicit UniWAVE three-marker metrics; not an ActionImages reproduction.

Score decoded, executable future commands after any temporal interpolation.
The fixed reference projection makes pack4 and interp8 directly comparable.
"""
from __future__ import annotations

import torch

from uniwave.representation.action_codec import ActionImageCodec


def marker_metric_protocol():
    reference = ActionImageCodec(pack_size=4)
    return {
        "schema": "uniwave-action-marker-metrics-v1",
        "definition_owner": "UniWAVE; ActionImages does not publish a complete metric definition",
        "reproduces_actionimages_metric": False,
        "inputs": "32 future decoded EEF16 commands; interpolation already applied; initial condition excluded",
        "markers": ["p", "p + 0.14 R[:,0]", "p + 0.14 R[:,1]"],
        "marker_length_m": reference.config.marker_length,
        "coordinate_frame": "ee_link world position minus scene.env_origins; world-axis wxyz rotation",
        "marker_3d_mm": "Euclidean distance between corresponding predicted and GT 3D markers, multiplied by 1000",
        "marker_2d_reference_px": "Euclidean distance between projections of decoded pose markers; not raw heatmap-centroid error",
        "reference_projection": {
            "views": ["xy", "xz", "yz"], "tile_size_wh": [106, 48],
            "pixel_scale_xy": [105, 47], "bounds_min": reference.config.bounds_min,
            "bounds_max": reference.config.bounds_max,
            "normalization": "(coordinate - axis_min) / (axis_max - axis_min), then pixel scale; no clipping",
            "all_variants_use_same_reference": True,
        },
        "validity": "Supplied bool arm mask AND finite/unit-quaternion/gripper-range checks; both arms must be valid to score a command. Invalid commands are excluded from errors and explicitly counted, never repaired for scoring.",
        "gt_gripper_tolerance": "1e-4, matching the action renderer; accommodates source floating-point roundoff without changing labels.",
        "derived_prediction_gripper_tolerance": "1e-4; permits roundoff inherited from the observed initial state during interpolation. No clipping or value changes; marker geometry does not depend on gripper.",
        "supplied_validity": "Preserve the upstream strict [0,1] decoded-keyframe arm mask, propagated through interpolation. The intrinsic tolerance cannot make a supplied-invalid arm valid.",
        "aggregation": "Pool individual matched markers (and views for 2D) for mean/P95. Per-arm and per-horizon use the same complete-command mask. Macro episode averages valid episode means equally; it does not average P95s.",
        "scope": "UniWAVE internal comparison only; original EEF/rotation/gripper metrics remain separate",
    }


def _pose_valid(arms, gripper_tolerance=0.):
    return (torch.isfinite(arms).all(-1)
            & ((arms[..., 3:7].norm(dim=-1) - 1).abs() < 1e-3)
            & (arms[..., 7] >= -gripper_tolerance) & (arms[..., 7] <= 1 + gripper_tolerance))


def action_marker_errors(prediction, target, valid_arm):
    """Return CPU float64 errors and masks for [32,16] or [window,32,16]."""
    if (not isinstance(prediction, torch.Tensor) or not isinstance(target, torch.Tensor)
            or prediction.shape != target.shape or prediction.ndim not in (2, 3)
            or prediction.shape[-2:] != (32, 16) or prediction.numel() == 0):
        raise ValueError("Marker metrics require matching [32,16] or [window,32,16] future commands")
    if (not isinstance(valid_arm, torch.Tensor) or valid_arm.dtype != torch.bool
            or valid_arm.shape != prediction.shape[:-1] + (2,)):
        raise ValueError("Marker validity must be a bool tensor matching [...,32,2]")
    p, t = (value.detach().to(device="cpu", dtype=torch.float64) for value in (prediction, target))
    pa, ta = (value.reshape(*value.shape[:-1], 2, 8) for value in (p, t))
    if not bool(_pose_valid(ta, gripper_tolerance=1e-4).all()):
        raise ValueError("GT must be finite with unit wxyz quaternions and renderer-compatible gripper range")
    supplied = valid_arm.detach().cpu()
    intrinsic = _pose_valid(pa, gripper_tolerance=1e-4)
    effective = supplied & intrinsic
    # Internal finite arithmetic only; this substitution never makes an invalid
    # arm/command enter a numeric error subset.
    safe = torch.where(effective[..., None], pa, ta).reshape_as(p)
    reference = ActionImageCodec(pack_size=4)
    points = reference.points_from_actions(safe) - reference.points_from_actions(t)
    projected = reference.project(safe) - reference.project(t)
    return {"marker_3d_mm": points.norm(dim=-1) * 1000,
            "marker_2d_reference_px": projected.norm(dim=-1),
            "valid_arm": effective, "supplied_valid_arm": supplied,
            "intrinsic_valid_arm": intrinsic}


def _distribution(value):
    value = value.flatten()
    if not value.numel():
        return None
    if not bool(torch.isfinite(value).all()):
        raise ValueError("Nonfinite marker error in a valid subset")
    return {"mean": float(value.mean()), "p95": float(value.quantile(.95)),
            "max": float(value.max()), "num_matched_points": value.numel()}


def _summarize(errors):
    valid_arm = errors["valid_arm"].reshape(-1, 2)
    valid = valid_arm.all(-1)
    count, valid_count = len(valid), int(valid.sum())
    result = {
        "num_commands": count, "num_valid_commands": valid_count,
        "invalid_command_count": count - valid_count,
        "invalid_command_fraction": (count - valid_count) / count,
        "invalid_arm_count": int((~valid_arm).sum()),
        "invalid_arm_fraction": float((~valid_arm).double().mean()),
        "supplied_invalid_arm_count": int((~errors["supplied_valid_arm"]).sum()),
        "intrinsic_invalid_arm_count": int((~errors["intrinsic_valid_arm"]).sum()),
        "num_arm_poses_excluded_by_complete_command_mask": 2 * (count - valid_count),
        "per_arm": {"left": {}, "right": {}},
    }
    for name, shape in (("marker_3d_mm", (2, 3)), ("marker_2d_reference_px", (2, 3, 3))):
        values = errors[name].reshape(-1, *shape)
        result[name] = _distribution(values[valid])
        for arm, label in enumerate(("left", "right")):
            result["per_arm"][label][name] = _distribution(values[valid, arm])
    return result


def summarize_action_markers(prediction, target, valid_arm):
    """Pooled marker errors; errors exclude every command with an invalid arm."""
    return _summarize(action_marker_errors(prediction, target, valid_arm))


def aggregate_action_markers(prediction, target, valid_arm, episode_ids):
    """Pool full-window errors, then compute true episode/horizon distributions."""
    if prediction.ndim != 3 or len(episode_ids) != len(prediction):
        raise ValueError("Aggregation requires [window,32,16] and one episode ID per window")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in episode_ids):
        raise ValueError("Episode IDs must be integers")
    errors = action_marker_errors(prediction, target, valid_arm)
    result = _summarize(errors)
    episodes = []
    for episode in sorted(set(episode_ids)):
        selected = torch.tensor([value == episode for value in episode_ids], dtype=torch.bool)
        episodes.append({"episode_index": episode, "num_windows": int(selected.sum()),
                         **_summarize({key: value[selected] for key, value in errors.items()})})
    result["per_episode"] = episodes
    result["per_horizon"] = [{"execution_tick": tick + 1,
        **_summarize({key: value[:, tick] for key, value in errors.items()})} for tick in range(32)]
    valid_episodes = [row for row in episodes if row["num_valid_commands"]]
    result["macro_episode_valid_count"] = len(valid_episodes)
    result["macro_episode_excluded_count"] = len(episodes) - len(valid_episodes)
    result["macro_episode"] = {name: sum(row[name]["mean"] for row in valid_episodes) / len(valid_episodes)
        for name in ("marker_3d_mm", "marker_2d_reference_px")} if valid_episodes else None
    return result
