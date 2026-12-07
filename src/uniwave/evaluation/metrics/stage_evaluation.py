"""CPU contracts and aggregation for conditional world/inverse-dynamics evaluation."""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from uniwave.representation.action_codec import action_metrics
from uniwave.models.sequence import OBSERVED_PREFIX_ATTENTION, SequenceLayout

FUTURE_RGB_TICKS = tuple(range(4, 33, 4))
REPRESENTATIVE_INDICES = (0, 46, 93, 139)
VIEWS = ("head", "left_wrist", "right_wrist")


def stage_contract(stage, *, horizon=32, ratio=4, pointmap=False, score_pointmap=False,
                   attention_contract=None, conditional_attention_contract=None):
    """Describe the configured main sequence; separate memory tokens are omitted."""
    if stage not in {"joint", "acwm", "idm"}:
        raise ValueError("Expected joint (open-loop Policy), acwm or idm")
    if score_pointmap and not pointmap:raise ValueError('PM scoring requires an enabled PM stream')
    from uniwave.models.pointmap_sequence import PointMapSequenceLayout
    layout = (PointMapSequenceLayout if pointmap else SequenceLayout)(
        1+horizon//(4*ratio), stage, attention_contract, conditional_attention_contract)
    result = {
        "stage": stage,
        "condition_inputs": (["current_rgb", "current_eef16", "future_action_commands", "task_text"]
                             if stage == "acwm" else
                             ["current_rgb", "current_eef16", "future_rgb", "task_text"] if stage == "idm" else
                             ["current_rgb", "current_eef16", "task_text"]),
        "prediction_target": "future_rgb" if stage == "acwm" else "future_action_commands" if stage == "idm" else "future_rgb_and_action_commands",
        "condition_frames_interleaved": layout.condition_frames().tolist(),
        "attention_contract": layout.attention_contract,
        "frame_attention_mask": layout.frame_attention_mask().tolist(),
        "time_indices": layout.time_indices().tolist(),
        "storage_order": ",".join(f"{name}{tick}" for tick in range(layout.latent_frames) for name in (("R","A","P") if pointmap else ("R","A"))),
        "model_modalities": ["video","action","pointmap"] if pointmap else ["video","action"],
        "scored_modalities": (["video"] if stage=="acwm" else ["action"] if stage=="idm" else ["video","action"])+(["pointmap"] if score_pointmap else []),
        "condition_timesteps": 0,
        "attention_semantics": (
            "R0/A0 attend only R0/A0. All other main frames, including P0 when enabled, "
            "attend the full main sequence bidirectionally; clean diffusion conditions remain stage-specific."
            if layout.attention_contract == OBSERVED_PREFIX_ATTENTION else
            "Causal between latent time groups; one future group contains 16 commands/four sampled RGB frames. This is not raw-command autoregression."
            if stage == "acwm" else
            "Each action target can attend all supplied RGB conditions; clean conditions cannot attend denoising targets."),
        "rgb_future_ticks": list(range(ratio,horizon+1,ratio)),
        "action_target": f"action[s:s+{horizon}]; initial state=observation.state[s]",
        "target_is_future_observation_state": False,
        "benchmark_success_rate": None,
        "closed_loop_policy_performance_validated": False,
    }
    if conditional_attention_contract is not None:
        result['conditional_attention_contract'] = conditional_attention_contract
    return result


def validate_stage_checkpoint(config, payload, stage, renderer):
    """Validate the selected native stage; completion is a separate opt-in gate."""
    from uniwave.inference.loader import validate_native
    stage_contract(stage)
    from uniwave.training.contracts import pure_method
    if pure_method(config['model']) != ('policy' if stage == 'joint' else stage):
        raise ValueError('Requested method differs from the pure training objective')
    validate_native(config,payload)
    if payload.get('renderer_config') != renderer:
        raise ValueError('Checkpoint renderer differs from evaluation codec')


def stage_conditions(stage, rgb, action):
    """Slice only the permitted conditions from separately encoded streams."""
    stage_contract(stage)
    for value in (rgb, action):
        if value.ndim != 5 or value.shape[2] not in (1, 3):
            raise ValueError("Expected [B,C,1|3,H,W] separately encoded conditions")
    if rgb.shape[:2] + rgb.shape[3:] != action.shape[:2] + action.shape[3:]:
        raise ValueError("RGB/action latent geometry differs")
    if stage == "joint":
        return rgb[:, :, :1], action[:, :, :1]
    if stage == "acwm":
        if action.shape[2] != 3:
            raise ValueError("ACWM requires all action latent frames")
        return rgb[:, :, :1], action
    if rgb.shape[2] != 3:
        raise ValueError("IDM requires all observed RGB latent frames")
    return rgb, action[:, :, :1]


def encode_stage_conditions(model, stage, rgb, action):
    """Encode only authorized raw inputs, including an independent anchor VAE pass."""
    stage_contract(stage)
    if rgb.ndim != 5 or rgb.shape[1:3] != (3, 9) or action.shape != rgb.shape:
        raise ValueError("Expected matching RGB/action raw videos [B,3,9,H,W]")
    if stage == "joint":
        return stage_conditions(stage, model._encode(rgb[:, :, :1]), model._encode(action[:, :, :1]))
    if stage == "acwm":
        return stage_conditions(stage, model._encode(rgb[:, :, :1]), model._encode(action))
    return stage_conditions(stage, model._encode(rgb), model._encode(action[:, :, :1]))


def assert_conditions_preserved(outputs, rgb, action):
    for key, condition in (("video_latents", rgb), ("action_image_latents", action)):
        output = outputs[key]
        if output.shape[2] != 3 or not torch.equal(output[:, :, :condition.shape[2]], condition):
            raise ValueError(f"Sampling changed a clean condition: {key}")
        if not torch.isfinite(output).all():
            raise ValueError(f"Nonfinite generated latent: {key}")


def eef_errors(prediction, target):
    if prediction.shape != target.shape or prediction.shape[-1] != 16:
        raise ValueError("EEF prediction/target shapes must match [...,16]")
    p, t = prediction.float().reshape(*prediction.shape[:-1], 2, 8), target.float().reshape(*target.shape[:-1], 2, 8)
    dot = (F.normalize(p[..., 3:7], dim=-1) * F.normalize(t[..., 3:7], dim=-1)).sum(-1).abs().clamp(0, 1)
    return {
        "translation_mm": (p[..., :3] - t[..., :3]).norm(dim=-1) * 1000,
        "rotation_deg": 2 * torch.acos(dot) * (180 / math.pi),
        "gripper_abs": (p[..., 7] - t[..., 7]).abs(),
        "gripper_binary_correct": (p[..., 7] > .5) == (t[..., 7] > .5),
    }


def _distribution(value):
    value = value.float().flatten()
    if not len(value):
        return None
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite values in the complete metric population")
    return {"mean": float(value.mean()), "p95": float(value.quantile(.95)), "max": float(value.max())}


def summarize_eef(prediction, target, valid_arm=None):
    """Score every raw decoded arm. Validity is diagnostic, never a selection mask.

    Nonfinite or zero-quaternion predictions make the complete metric undefined;
    callers retain the failed window and do not publish a successful subset.
    """
    prediction, target = prediction.detach().float().cpu().reshape(-1, 16), target.detach().float().cpu().reshape(-1, 16)
    if prediction.shape != target.shape or not len(prediction):
        raise ValueError("Nonempty matching EEF predictions and targets required")
    for name, value in (("prediction", prediction), ("target", target)):
        norms=value.reshape(-1,2,8)[...,3:7].norm(dim=-1)
        if not torch.isfinite(value).all() or not torch.isfinite(norms).all() or (norms==0).any():
            raise ValueError(f"Undefined full-population EEF metric: {name} has nonfinite values or zero quaternion")
    # Exact all-command scoring postprocess: retain XYZ, normalize prediction
    # quaternions in CPU FP32, clamp prediction opening ratios. GT is untouched.
    raw_errors = eef_errors(prediction, target)
    processed = prediction.clone().reshape(-1,2,8)
    norms = processed[...,3:7].norm(dim=-1)
    if not torch.isfinite(norms).all() or (norms==0).any():
        raise ValueError("Nonfinite or zero prediction quaternion norm")
    processed[...,3:7] = processed[...,3:7] / norms[...,None]
    processed[...,7] = processed[...,7].clamp(0,1)
    errors = eef_errors(processed.reshape(-1,16), target)
    numeric = {k:v for k,v in errors.items() if k != "gripper_binary_correct"}
    result = {"num_commands":len(prediction), "num_arm_poses":2*len(prediction),
        "estimator":"all commands and both arms after prediction quaternion normalization and gripper clamp; no validity filtering or pose replacement",
        "metrics":{k:_distribution(v) for k,v in numeric.items()},
        "per_arm":{arm:{k:_distribution(v[:,i]) for k,v in numeric.items()} for i,arm in enumerate(("left","right"))},
        "gripper_binary_accuracy":float(errors["gripper_binary_correct"].float().mean()),
        "per_command_per_arm_errors":errors,"raw_per_command_per_arm_errors":raw_errors,
        "prediction_postprocess":"CPU FP32 quaternion unit normalization, gripper clamp [0,1], XYZ unchanged; GT unchanged"}
    if valid_arm is not None:
        valid_arm=valid_arm.reshape(-1,2).bool()
        if valid_arm.shape != (len(prediction),2):raise ValueError("Validity shape differs")
        result["diagnostics"]={"invalid_arm_count":int((~valid_arm).sum()),
            "invalid_command_count":int((~valid_arm.all(-1)).sum()),"valid_arm":valid_arm}
    return result


def aggregate_idm(predictions, targets, validity, episode_ids, *, decoders=("rule","cnn")):
    if targets.ndim!=3 or targets.shape[1:]!=(32,16) or len(episode_ids)!=len(targets):
        raise ValueError("Action aggregation needs [window,32,16] and episode IDs")
    if not decoders or len(set(decoders))!=len(decoders) or any(d not in predictions or d not in validity for d in decoders):
        raise ValueError('Unique decoder names must exist in predictions and validity')
    result={}
    for decoder in decoders:
        prediction,valid=predictions[decoder],validity[decoder]
        value=summarize_eef(prediction,targets,valid)
        value.pop("per_command_per_arm_errors");value.pop("raw_per_command_per_arm_errors")
        value["diagnostics"].pop("valid_arm")
        value["per_episode"]=[]
        for episode in sorted(set(episode_ids)):
            selected=torch.tensor([i for i,e in enumerate(episode_ids) if e==episode])
            row=summarize_eef(prediction[selected],targets[selected],valid[selected])
            row.pop("per_command_per_arm_errors");row.pop("raw_per_command_per_arm_errors");row["diagnostics"].pop("valid_arm")
            value["per_episode"].append(dict(episode_index=episode,**row))
        value["macro_episode"]={key:sum(row["metrics"][key]["mean"] for row in value["per_episode"])/len(value["per_episode"])
            for key in ("translation_mm","rotation_deg","gripper_abs")}
        result[decoder]=value
    return result


def future_rgb_metrics(metric, prediction, target):
    from uniwave.evaluation.metrics.stage_metrics import split_camera_views
    # VAE wrapper clips decoded RGB to [-1,1]. No extra metric-side clipping,
    # interpolation, resize, initial-frame scoring, or frame/channel flattening.
    predicted = split_camera_views(prediction[0, :, 1:].movedim(0, 1).float())
    truth = split_camera_views(target[0, :, 1:].movedim(0, 1).float())
    return {view: {name: values.cpu().tolist() for name, values in metric.evaluate(predicted[view], truth[view]).items()}
            for view in truth}



def aggregate_rgb(rows, *, sources=("prediction", "gt_vae_roundtrip", "hold_current_rgb")):
    """Average per-image scores, then give each episode and each camera equal weight."""
    if not rows:
        raise ValueError("RGB aggregation requires at least one window")
    if not sources or len(set(sources)) != len(sources) or any(s not in ("prediction", "gt_vae_roundtrip", "hold_current_rgb") for s in sources):
        raise ValueError("Explicit unique RGB sources required")
    groups = defaultdict(list)
    for row in rows:
        for source in sources:
            for view in VIEWS:
                for metric in ("mse", "psnr_db", "ssim", "lpips"):
                    values = row["rgb_metrics"][source][view][metric]
                    if len(values) != 8 or any(math.isnan(float(value)) for value in values):
                        raise ValueError("Expected eight defined future-frame scores per metric/view")
        groups[row["episode_index"]].append(row)
    result = {}
    for source in sources:
        per_episode = []
        for episode, windows in sorted(groups.items()):
            views = {view: {metric: sum(value for row in windows for value in row["rgb_metrics"][source][view][metric])
                            / (8 * len(windows)) for metric in ("mse", "psnr_db", "ssim", "lpips")}
                     for view in VIEWS}
            per_episode.append({"episode_index": episode, "num_windows": len(windows), "views": views})
        macro = {view: {metric: sum(row["views"][view][metric] for row in per_episode) / len(per_episode)
                       for metric in ("mse", "psnr_db", "ssim", "lpips")} for view in VIEWS}
        horizons = [{"source_tick": tick, "views": {
            view: {metric: sum(row["rgb_metrics"][source][view][metric][i] for row in rows) / len(rows)
                   for metric in ("mse", "psnr_db", "ssim", "lpips")} for view in VIEWS}}
                    for i, tick in enumerate(FUTURE_RGB_TICKS)]
        result[source] = {"per_episode": per_episode, "macro_episode_per_view": macro,
                          "equal_view_macro": {metric: sum(macro[view][metric] for view in VIEWS) / 3
                                               for metric in ("mse", "psnr_db", "ssim", "lpips")},
                          "per_horizon": horizons}
    return result


def select_visual_indices(scores, representative=REPRESENTATIVE_INDICES, worst_count=2):
    """Predeclared fixed windows plus deterministic worst cases; never select the best."""
    if not scores:
        return []
    worst = sorted(range(len(scores)), key=lambda i: (*scores[i], -i), reverse=True)[:worst_count]
    return sorted(set(i for i in representative if i < len(scores)) | set(worst))


def json_ready(value):
    """Strict JSON: retain mathematically infinite PSNR explicitly as a string."""
    if isinstance(value, torch.Tensor):
        return json_ready(value.detach().cpu().tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(item) for item in value]
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError("NaN is not a published stage metric")
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
    return value
