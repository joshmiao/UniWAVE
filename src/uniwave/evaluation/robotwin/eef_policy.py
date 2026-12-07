"""RoboTwin EEF boundary; predictor owns RGB/PM/codec/model semantics."""

from collections import deque
import numpy as np
from uniwave.data.robotwin.robotwin_adapter import URDFKinematics, joint14_to_eef16, read_target_protocol


class EEFPolicy:
    def __init__(self, predictor, target_protocol, replan_steps=24, horizon=32):
        self.protocol = read_target_protocol(target_protocol)
        self.fk = URDFKinematics(self.protocol["reference_files"][1]["path"])
        self.predictor = predictor
        if horizon != 32 or not 1 <= replan_steps <= horizon:
            raise ValueError("Expected32 horizon and valid prefix")
        self.replan_steps = replan_steps
        self.horizon = horizon
        self.pending_actions = deque()

    def reset(self):
        self.pending_actions.clear()
        reset = getattr(self.predictor, "reset", None)
        if reset is not None:
            reset()

    def should_request_observation(self):
        return not self.pending_actions

    def state(self, observation):
        # Observation is the complete official get_obs object, like baseline.
        raw = np.asarray(observation["joint_action"]["vector"], dtype=np.float64)
        if raw.shape != (14,):
            raise ValueError("Expected one drive-target14 state")
        return joint14_to_eef16(raw, self.fk, self.protocol["arms"])

    @staticmethod
    def validate_chunk(chunk):
        chunk = np.asarray(chunk, dtype=np.float32)
        if chunk.shape != (32, 16) or not np.isfinite(chunk).all():
            raise ValueError("Expected finite32x16 EEF target chunk")
        if np.any((chunk[:, [7, 15]] < 0) | (chunk[:, [7, 15]] > 1)):
            raise ValueError("Gripper ratio outside0..1")
        if not np.allclose(
            np.linalg.norm(chunk.reshape(32, 2, 8)[..., 3:7], axis=-1),
            1,
            atol=1e-4,
            rtol=0,
        ):
            raise ValueError("Expected unit wxyz")
        return chunk

    def step(self, task_env, observation):
        if not self.pending_actions:
            if observation is None:
                raise ValueError("Observation required at replan")
            chunk = self.validate_chunk(
                self.predictor(
                    observation=observation,
                    state=self.state(observation),
                    instruction=task_env.get_instruction(),
                )
            )
            self.pending_actions.extend(
                row.copy() for row in chunk[: self.replan_steps]
            )
        # Official ee API wraps ONE16-vector; it owns IK/path and physics steps.
        task_env.take_action(self.pending_actions.popleft(), action_type="ee")
