"""XPolicyLab boundary for the installed UniWAVE online Policy API."""
from __future__ import annotations

import copy
from pathlib import Path
import uuid

import numpy as np
import yaml

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import (
    get_robot_action_dim_info, get_robot_state_schema, pack_robot_state,
    unpack_robot_state,
)

POLICY_DIR = Path(__file__).resolve().parent


def _index(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError("env_idx must be a nonnegative integer")
    return int(value)


class PolicyActionError(ValueError):
    """A generated action was rejected; this is an accepted episode failure."""
    policy_failure = True


def _is_prediction_rejection(error):
    if not isinstance(error, dict) or error.get("phase") != "action_decoder" or error.get("error_type") != "ValueError":
        return False
    message = error.get("message", "")
    return any(message.startswith(prefix) for prefix in (
        "invalid action glyph:", "Expected finite dual-arm EEF", "EEF quaternion must be nonzero",
        "Decoded action keyframes disagree with the requested control horizon",
    ))


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        model_cfg = dict(model_cfg)
        if model_cfg.get("model_id"):
            model_id = Path(str(model_cfg["model_id"]))
            if not model_id.parts or model_id.is_absolute() or ".." in model_id.parts:
                raise ValueError("model_id must be a relative published model identifier")
            expected_robot = {"robodojo": "arx_x5", "robotwin": "aloha_agilex"}.get(model_id.parts[0])
            if expected_robot is None or model_cfg.get("env_cfg_type") != expected_robot:
                raise ValueError("model_id domain does not match env_cfg_type")
            root = model_cfg.get("asset_root")
            if not root:
                raise ValueError("model_id requires asset_root containing downloaded models/")
            bundle = Path(root).expanduser().resolve() / "models" / model_id
            if not any(model_cfg.get(key) for key in ("model_path", "checkpoint_path", "ckpt_path", "model_dir", "pretrained_path")):
                model_cfg["checkpoint_path"] = str(bundle / "model.pt")
            if not model_cfg.get("model_config_path"):
                model_cfg["model_config_path"] = str(bundle / "config.yaml")
        self.model_cfg = dict(model_cfg)
        if model_cfg.get("action_type") != "ee":
            raise ValueError("UniWAVE requires action_type=ee")
        self.env_cfg_type = model_cfg.get("env_cfg_type")
        if self.env_cfg_type not in {"arx_x5", "aloha_agilex"}:
            raise ValueError("Supported embodiments: arx_x5 and aloha_agilex")
        self.noise_mode = model_cfg.get("noise_mode") or "auto"
        if self.noise_mode == "auto":
            self.noise_mode = "fixed_query" if self.env_cfg_type == "aloha_agilex" else "episode_stream"
        if self.noise_mode not in {"fixed_query", "episode_stream"}:
            raise ValueError("noise_mode must be auto, fixed_query or episode_stream")
        noise_seed = model_cfg.get("noise_seed")
        if noise_seed is None:
            noise_seed = 42 if self.env_cfg_type == "aloha_agilex" else int(model_cfg.get("seed") or 0)
        if isinstance(noise_seed, bool) or not isinstance(noise_seed, (int, np.integer)):
            raise ValueError("noise_seed must be an integer")
        self.noise_seed = int(noise_seed)
        self._robotwin = None
        self.robot_action_dim_info = get_robot_action_dim_info(model_cfg["env_cfg_type"])
        self.schema = get_robot_state_schema("ee", self.robot_action_dim_info)
        if list(self.schema) != ["left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state"] or list(self.schema.values()) != [7, 1, 7, 1]:
            raise ValueError("Checkpoint requires two EE poses and one normalized gripper per arm")
        self.action_dim = sum(self.schema.values())
        checkpoint = resolve_checkpoint_root(model_cfg, POLICY_DIR / "checkpoints", policy_dir=POLICY_DIR)
        if checkpoint.is_dir():
            checkpoint = checkpoint / str(model_cfg.get("checkpoint_file") or "model.pt")
        checkpoint = checkpoint.resolve(strict=True)
        config_path = model_cfg.get("model_config_path")
        config = Path(config_path).expanduser() if config_path else checkpoint.parent / "config.yaml"
        if not config.is_absolute():
            config = POLICY_DIR / config
        config = config.resolve(strict=True)
        resolved = yaml.safe_load(config.read_text())
        from uniwave.training.contracts import pure_method
        if not isinstance(resolved, dict) or pure_method(resolved.get("model")) != "policy":
            raise ValueError("Online deployment requires a Policy config; ACWM/IDM require explicit future conditions")
        from uniwave.evaluation.datasets.evaluation_config import evaluation_domain
        domain = evaluation_domain(resolved)
        expected_domain = "robodojo" if self.env_cfg_type == "arx_x5" else "robotwin"
        if domain != expected_domain:
            raise ValueError(f"Checkpoint config domain {domain} does not match {self.env_cfg_type}")
        benchmark_domain = {"RoboDojo": "robodojo", "RoboTwin": "robotwin"}.get(model_cfg.get("bench_name"))
        if benchmark_domain is not None and domain != benchmark_domain:
            raise ValueError(f"Checkpoint config domain {domain} does not match benchmark {model_cfg['bench_name']}")
        if self.env_cfg_type == "aloha_agilex":
            from XPolicyLab.policy.UniWAVE.robotwin import RobotWinObservation
            self._robotwin = RobotWinObservation(model_cfg.get("robotwin_protocol_path"))
        from uniwave.inference.deploy import UniWAVEPolicy
        self.model = UniWAVEPolicy.from_config(str(config), str(checkpoint), **{
            key: model_cfg[key] for key in (
                "device", "replan_steps", "num_inference_steps", "decoder",
                "decoder_checkpoint", "allow_decoder_override", "model_root", "default_instruction",
            ) if model_cfg.get(key) is not None
        })
        self.memory_frames = int(getattr(self.model.model, "memory_frames", 0))
        if self._robotwin and self.memory_frames:
            raise ValueError("Published RoboTwin online Policy uses no Memory")
        if self.memory_frames not in (0, 2):
            raise ValueError("RoboDojo online deployment supports zero or two Memory frames")
        self.identity = str(checkpoint)
        self.seed = int(model_cfg.get("seed") or 0)
        self.reset()
        print(f"[UniWAVE] noise_mode={self.noise_mode}, noise_seed={self.noise_seed}")

    def reset(self):
        self._observations = {}
        self._single_index = None
        self._episodes = {}
        self._generators = {}
        from uniwave.inference.memory_serving import PolicyAdapter
        self._history = PolicyAdapter(self.identity, memory=bool(self.memory_frames), offset=32)
        self.model.reset()

    def _validate_observation(self, obs):
        state = pack_robot_state(obs, "ee", self.robot_action_dim_info)
        if state.shape != (self.action_dim,) or not np.isfinite(state).all():
            raise ValueError("Observation must have finite, unbatched EE state")
        for key in self.schema:
            values = np.asarray(obs["state"][key])
            if key.endswith("ee_pose") and np.linalg.norm(values[3:]) < 1e-6:
                raise ValueError("EE quaternion must be nonzero, in wxyz order")
            if key.endswith("ee_joint_state") and np.any((values < 0) | (values > 1)):
                raise ValueError("Grippers must be normalized to [0,1]")
        for name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            rgb = np.asarray(obs["vision"][name]["color"])
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError(f"{name} must already be decoded uint8 HWC RGB")

    def update_obs(self, obs):
        row = dict(obs, env_idx=_index(obs.get("env_idx", 0)))
        self.update_obs_batch([row])
        self._single_index = row["env_idx"]

    def update_obs_batch(self, obs_list):
        if not obs_list:
            raise ValueError("Observation batch must be nonempty")
        indices = [_index(obs["env_idx"]) for obs in obs_list]
        if len(set(indices)) != len(indices):
            raise ValueError("Observation batch needs distinct env_idx values")
        obs_list = [self._robotwin.prepare(obs) for obs in obs_list] if self._robotwin else obs_list
        for obs in obs_list:
            self._validate_observation(obs)
            if self.memory_frames:
                tick = obs.get("control_tick")
                if type(tick) is not int or tick < 0:
                    raise ValueError("Memory observations require an actual nonnegative control_tick")
        for index, obs in zip(indices, obs_list):
            row = copy.deepcopy(obs)
            if self.memory_frames:
                if index not in self._episodes:
                    self._episodes[index] = self._history.reset(index)
                self._history.observe(row, env_id=index, episode_id=self._episodes[index], tick=row["control_tick"])
            self._observations[index] = row
        self._active_indices = indices

    def get_action(self):
        if self._single_index is None:
            raise ValueError("Call update_obs before get_action")
        return self.get_action_batch([self._single_index])[0]

    def get_action_result(self):
        """Typed native-client result over generic CALL; transport errors propagate."""
        try:
            return {"actions": self.get_action(), "error_kind": None, "error": None}
        except PolicyActionError as error:
            return {"actions": None, "error_kind": "policy_action", "error": str(error)}

    def get_action_batch(self, env_idx_list=None):
        indices = list(self._active_indices) if env_idx_list is None and self._observations else env_idx_list
        if not indices:
            raise ValueError("Call update_obs_batch before get_action_batch")
        indices = [_index(index) for index in indices]
        if len(set(indices)) != len(indices):
            raise ValueError("Action query needs distinct env_idx values")
        observations = [self._observations[index] for index in indices]
        import torch
        if self.noise_mode == "fixed_query":
            # Match native RoboTwin: recreate one equally seeded CPU RNG per
            # request, independent of prior replans and batch membership.
            generators = [torch.Generator(device="cpu").manual_seed(self.noise_seed) for _ in indices]
        else:
            for index in indices:
                if index not in self._generators:
                    self._generators[index] = torch.Generator(device="cpu").manual_seed(self.noise_seed)
            generators = [self._generators[index] for index in indices]
        requests, memory_inputs = [], None
        if self.memory_frames:
            from uniwave.inference.memory_serving import memory_model_inputs
            requests = [self._history.get_action(
                env_id=index, episode_id=self._episodes[index], request_id=uuid.uuid4().hex,
                noise_protocol={"mode": "per_query_seeded_singleton" if self.noise_mode == "fixed_query" else "episode_seeded_stream", "seed": self.noise_seed},
            ) for index in indices]
            memory_inputs = memory_model_inputs(requests, self.model.model, model_identity=self.identity)
        result = self.model.predict_batch_isolated(observations,
            generators, memory_inputs=memory_inputs)
        if len(result["actions"]) != len(indices) or len(result["errors"]) != len(indices):
            raise ValueError("UniWAVE returned a mismatched batch")
        errors = [error for error in result["errors"] if error is not None]
        if errors:
            if all(_is_prediction_rejection(error) for error in errors):
                raise PolicyActionError(f"UniWAVE rejected generated actions: {errors}")
            raise RuntimeError(f"UniWAVE inference failed: {errors}")
        from uniwave.inference.deploy import validate_eef
        chunks = []
        for values in result["actions"]:
            try:
                values = np.asarray(values, dtype=np.float32)
            except (TypeError, ValueError) as error:
                raise PolicyActionError("UniWAVE returned nonnumeric EE predictions") from error
            if values.ndim != 2 or not len(values) or values.shape[1] != self.action_dim or not np.isfinite(values).all():
                raise PolicyActionError("UniWAVE returned an invalid EE action chunk")
            if np.any((values[:, [7, 15]] < 0) | (values[:, [7, 15]] > 1)):
                raise PolicyActionError("Predicted grippers are outside [0,1]")
            try:
                values = validate_eef(values)
            except ValueError as error:
                raise PolicyActionError(str(error)) from error
            chunks.append(unpack_robot_state(values, "ee", self.robot_action_dim_info))
        if len({len(chunk) for chunk in chunks}) != 1:
            raise PolicyActionError("Action chunks must have equal lengths")
        for request in requests:
            self._history.accept_reply(dict(request, result=None))
        return chunks
