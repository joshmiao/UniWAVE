"""RGB/action-image policy wrapper using the model's native EEF representation.

The RoboDojo helpers use environment-local world axes and normalized grippers.
Other hardware requires explicit conversion from its own frame and gripper units.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


CAMERA_NAMES = ("cam_head", "cam_left_wrist", "cam_right_wrist")
EEF_KEYS = ("left_ee_pose", "right_ee_pose")
GRIPPER_KEYS = ("left_ee_joint_state", "right_ee_joint_state")

# Keep runtime options separate from the resolved run's deployment declarations.
_POLICY_OPTIONS = frozenset({
    "action_horizon", "num_video_frames", "replan_steps", "num_inference_steps",
    "decoder", "default_instruction", "analysis_capture_predictions", "inference_profile",
    "inference_mode",
})
_DEPLOYMENT_METADATA = frozenset({
    "memory_contract", "anchor_latent_cache", "recent_memory", "sample_timebase",
    "container_fps", "container_fps_status", "physical_servo_frequency_hz",
})
_MODEL_LOAD_OPTIONS = frozenset({
    "device", "load_text_encoder", "decoder_checkpoint", "allow_decoder_override", "model_root",
})


def validate_eef(values: Any) -> np.ndarray:
    """Return finite [..,16] EEF actions with unit wxyz and bounded grippers.

    Positions use metres in RoboDojo's environment-local world frame (world
    axes, simulator environment translation removed), never robot-base axes.
    Each arm is xyz, qw qx qy qz, normalized gripper command clipped to [0,1].
    Physical real-robot gripper widths must pass through the explicit frame and gripper
    adapter rather than this normalized-gripper helper.
    """
    result = np.array(values, dtype=np.float32, copy=True)
    if result.ndim < 1 or result.shape[-1] != 16 or not np.isfinite(result).all():
        raise ValueError(f"Expected finite dual-arm EEF [...,16], got {result.shape}")
    for start in (0, 8):
        quat = result[..., start + 3 : start + 7]
        norm = np.linalg.norm(quat, axis=-1, keepdims=True)
        if np.any(norm < 1e-6):
            raise ValueError("EEF quaternion must be nonzero (wxyz convention)")
        quat /= norm
        result[..., start + 7] = np.clip(result[..., start + 7], 0.0, 1.0)
    return result


def pack_observation_state(observation: Mapping[str, Any]) -> np.ndarray:
    """Read current EEF state; require the same gripper proxy as the dataset."""
    state = observation["state"]
    parts = []
    for pose_key, grip_key in zip(EEF_KEYS, GRIPPER_KEYS):
        if pose_key not in state or grip_key not in state:
            raise KeyError(f"Observation needs state[{pose_key!r}] and state[{grip_key!r}]")
        pose = np.asarray(state[pose_key], dtype=np.float32)
        grip = np.asarray(state[grip_key], dtype=np.float32)
        if pose.shape != (7,) or grip.shape != (1,):
            raise ValueError(f"Expected {pose_key} [7] and {grip_key} [1], got {pose.shape}, {grip.shape}")
        parts.extend((pose, grip))
    return validate_eef(np.concatenate(parts))


def unpack_eef_actions(actions: Any) -> list[dict[str, np.ndarray]]:
    """Map raw EEF commands to RoboDojo's IK control keys, excluding joints."""
    actions = validate_eef(actions)
    if actions.ndim != 2 or len(actions) == 0:
        raise ValueError(f"Expected nonempty EEF action chunk [T,16], got {actions.shape}")
    return [
        {
            "left_ee_pose": action[:7].copy(),
            "left_ee_joint_state": action[7:8].copy(),
            "right_ee_pose": action[8:15].copy(),
            "right_ee_joint_state": action[15:16].copy(),
        }
        for action in actions
    ]


def observation_cameras(observation: Mapping[str, Any]) -> np.ndarray:
    cameras = [np.asarray(observation["vision"][name]["color"]) for name in CAMERA_NAMES]
    for name, camera in zip(CAMERA_NAMES, cameras):
        if camera.dtype != np.uint8 or camera.ndim != 3 or camera.shape[-1] != 3:
            raise ValueError(f"{name} must contain uint8 HWC RGB, got {camera.dtype} {camera.shape}")
    if len({camera.shape for camera in cameras}) != 1:
        raise ValueError("The three RoboDojo cameras must have the same raw shape")
    return np.stack(cameras)


def observation_instruction(observation: Mapping[str, Any], fallback: str) -> str:
    value = observation.get("task_instruction", observation.get("instruction", observation.get("instructions")))
    if isinstance(value, (tuple, list)):
        value = value[0] if value else None
    if value is None:
        return fallback
    return str(value).strip() or fallback


class UniWAVEPolicy:
    """Small policy wrapper shared by XPolicyLab and local inference checks.

    ``infer_action`` removes the initial image and expands decoded keyframes to
    model-native EEF commands using the current model-native EEF state. Real
    hardware needs the explicit frame/gripper adapter. This wrapper
    only truncates the execution horizon; it never interpolates or drops an
    initial step again.
    """

    supports_batch_inference = True

    def __init__(self, model: Any, *, action_horizon: int = 32, num_video_frames: int = 9,
                 replan_steps: int = 24, num_inference_steps: int = 20,
                 decoder: str = "rule", default_instruction: str = "follow the instruction",
                 analysis_capture_predictions: bool = False, inference_profile=None, inference_mode=None):
        from uniwave.inference.deployment_modes import resolve_mode_arguments
        resolve_mode_arguments(model, dict(inference_mode=inference_mode,
            return_analysis_conditions=analysis_capture_predictions, num_inference_steps=num_inference_steps))
        if min(action_horizon, num_video_frames, replan_steps, num_inference_steps) < 1:
            raise ValueError("Horizons, frame count and inference steps must be positive")
        if decoder not in {"rule", "cnn"}:
            raise ValueError("decoder must be 'rule' or 'cnn'")
        if type(analysis_capture_predictions) is not bool:
            raise ValueError("analysis_capture_predictions must be boolean")
        self.analysis_capture_predictions = analysis_capture_predictions
        self.inference_profile = "default" if inference_profile is None else inference_profile
        self.inference_mode = inference_mode
        self.model = model
        self.action_horizon = int(action_horizon)
        self.num_video_frames = int(num_video_frames)
        self.replan_steps = min(int(replan_steps), self.action_horizon)
        self.num_inference_steps = int(num_inference_steps)
        self.decoder = decoder
        self.default_instruction = default_instruction
        self.deployment_metadata: dict[str, Any] = {}

    @classmethod
    def from_config(cls, config_path: str, checkpoint_path: str, **overrides: Any):
        import yaml

        config_file = Path(config_path).expanduser().resolve(strict=True)
        checkpoint = Path(checkpoint_path).expanduser().resolve(strict=True)
        if not checkpoint.is_file():
            raise ValueError(f"checkpoint_path must select one weight file: {checkpoint}")
        with config_file.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        if not isinstance(config, dict) or not isinstance(config.get("model"), dict):
            raise ValueError("Deployment config requires the training model mapping")
        if "defaults" in config or "${" in config_file.read_text(encoding="utf-8"):
            raise ValueError("Use the run's resolved config.yaml, not a Hydra defaults/override file")
        deployment = config.get("deployment", {})
        if not isinstance(deployment, dict):
            raise ValueError("deployment must be a mapping of policy options and deployment metadata")
        unknown = set(deployment) - _POLICY_OPTIONS - _DEPLOYMENT_METADATA
        if unknown:
            raise ValueError(f"Unknown deployment keys: {sorted(unknown, key=str)}")
        unknown = set(overrides) - _POLICY_OPTIONS - _MODEL_LOAD_OPTIONS
        if unknown:
            raise ValueError(f"Unknown policy overrides: {sorted(unknown, key=str)}")

        from uniwave.inference.loader import load_model, timing, read_config
        config = read_config(config_file)
        if config['model'].get('stage','joint') not in ('joint','policy'):
            raise ValueError('Closed-loop deployment requires a joint/policy checkpoint')
        domain=timing(config);horizon=domain['horizon'];ratio=domain['action_video_freq_ratio']
        policy_config = {"action_horizon": horizon, "num_video_frames": 1 + horizon // ratio}
        policy_config.update({key: value for key, value in deployment.items() if key in _POLICY_OPTIONS})
        policy_config.update({key: value for key, value in overrides.items()
                              if key in _POLICY_OPTIONS and value is not None})
        from uniwave.training.contracts import pure_method
        trained_method = pure_method(config['model'])
        requested_method = 'idm' if policy_config.get('inference_mode') == 'idm' else 'policy'
        if trained_method != requested_method:
            raise ValueError(f'This wrapper requires a {requested_method} checkpoint; selected {trained_method}. '
                             'Use load_model and infer_latents for explicit conditioned analysis.')
        model=load_model(config,checkpoint,device=overrides.pop('device','cuda'),load_text_encoder=overrides.pop('load_text_encoder',trained_method == 'policy'),
            external_decoder=overrides.pop('decoder_checkpoint',None),
            allow_decoder_override=overrides.pop('allow_decoder_override',False),
            model_root=overrides.pop('model_root', None),
            **({'inference_profile': policy_config['inference_profile']}
               if policy_config.get('inference_profile') is not None else {}))
        if policy_config.get('decoder')=='cnn' and model.action_decoder is None:
            raise ValueError('CNN decoding requires the run CNN or an explicit trained external decoder')
        policy = cls(model, **policy_config)
        policy.deployment_metadata = {key: value for key, value in deployment.items()
                                      if key in _DEPLOYMENT_METADATA}
        return policy

    def predict_batch(self, observations: Sequence[Mapping[str, Any]], *,
                      future_video=None, future_video_latents=None) -> np.ndarray:
        import torch
        from uniwave.data.robodojo.dataset import PROMPT as DEFAULT_PROMPT
        from uniwave.data.robodojo.dataset import compose_rgb_frames

        if not observations:
            raise ValueError("predict_batch requires at least one observation")
        images, states, prompts = [], [], []
        for observation in observations:
            # [camera,H,W,C] -> [camera,T=1,C,H,W], same function as precaching.
            cameras = torch.from_numpy(observation_cameras(observation)).permute(0, 3, 1, 2).unsqueeze(1)
            images.append(compose_rgb_frames(cameras)[:, 0])
            states.append(pack_observation_state(observation))
            instruction = observation_instruction(observation, self.default_instruction)
            prompts.append(DEFAULT_PROMPT.format(task=instruction))
        with torch.inference_mode():
            output = self.model.infer_action(
                input_image=torch.stack(images),
                proprio=torch.from_numpy(np.stack(states)),
                prompt=prompts,
                action_horizon=self.action_horizon,
                num_video_frames=self.num_video_frames,
                num_inference_steps=self.num_inference_steps,
                decoder=self.decoder,
                return_video=False,
                **self.inference_arguments(future_video=future_video, future_video_latents=future_video_latents),
            )
        actions = output["action"]
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().float().cpu().numpy()
        actions = validate_eef(actions)
        if actions.shape != (len(observations), self.action_horizon, 16):
            raise ValueError(f"Model must return [B,{self.action_horizon},16], got {actions.shape}")
        return actions[:, :self.replan_steps]

    def inference_arguments(self, *, future_video=None, future_video_latents=None):
        """Adapters supply only model-ready RGB; camera/frame conversion stays local."""
        arguments = {}
        if self.inference_mode is not None:
            arguments['inference_mode'] = self.inference_mode
        for key, value in (('future_video', future_video), ('future_video_latents', future_video_latents)):
            if value is not None:
                import torch
                arguments[key] = torch.as_tensor(value)
        return arguments

    def predict_batch_isolated(self, observations, noise_generators, *, memory_inputs=None):
        """Opt-in native batch envelope; invalid members contain no executable actions."""
        import torch
        from uniwave.data.robodojo.dataset import PROMPT as DEFAULT_PROMPT
        from uniwave.data.robodojo.dataset import compose_rgb_frames
        if not observations or len(observations) != len(noise_generators):
            raise ValueError("Every batch observation requires its persistent episode RNG")
        batch = len(observations)
        actions, results, errors, states, diagnostics = [None]*batch, [None]*batch, [None]*batch, [None]*batch, [None]*batch
        good, images, good_states, prompts = [], [], [], []
        for index, observation in enumerate(observations):
            try:
                cameras = torch.from_numpy(observation_cameras(observation)).permute(0, 3, 1, 2).unsqueeze(1)
                image = compose_rgb_frames(cameras)[:, 0]
                state = pack_observation_state(observation)
                instruction = observation_instruction(observation, self.default_instruction)
                images.append(image);good_states.append(state);prompts.append(DEFAULT_PROMPT.format(task=instruction))
                states[index] = state;good.append(index)
            except Exception as error:
                errors[index] = dict(error_type=type(error).__name__, message=str(error), phase="observation")
        if good:
            with torch.inference_mode():
                output = self.model.infer_action_batch_isolated(input_image=torch.stack(images),
                    proprio=torch.from_numpy(np.stack(good_states)), prompt=prompts,
                    noise_generators=[noise_generators[i] for i in good],
                    action_horizon=self.action_horizon, num_video_frames=self.num_video_frames,
                    num_inference_steps=self.num_inference_steps, decoder=self.decoder,
                    **self.inference_arguments(),
                    **(dict(return_video=True, return_pointmap=bool(getattr(self.model, "enable_pointmap", False)))
                       if getattr(self, "analysis_capture_predictions", False) else {}),
                    **({key: value[good] for key, value in memory_inputs.items()} if memory_inputs else {}))
            for position, index in enumerate(good):
                results[index], errors[index] = output['results'][position], output['errors'][position]
                diagnostics[index] = output['diagnostics'][position]
                if getattr(self, "analysis_capture_predictions", False):
                    captured = results[index] if results[index] is not None else diagnostics[index]
                    if captured is not None:
                        captured['analysis_input_rgb'] = images[position].unsqueeze(0)
                        captured['analysis_prompt'] = prompts[position]
                        captured['analysis_model_identity'] = dict(stage=self.model.stage,
                            renderer_config=self.model.renderer_config, model_paths=dict(self.model.model_paths))
                        captured['analysis_initial_eef'] = states[index]
                        captured['analysis_replan_steps'] = self.replan_steps
                if results[index] is not None:
                    value = results[index]['action'].detach().float().cpu().numpy()
                    value = validate_eef(value)
                    if value.shape != (1, self.action_horizon, 16):
                        raise ValueError("Model returned a mismatched singleton action envelope")
                    actions[index] = value[0, :self.replan_steps]
        return dict(actions=actions, results=results, errors=errors, initial_eef=states, diagnostics=diagnostics)

    def reset(self) -> None:
        # The image policy conditions on the current observation at every replan.
        pass
