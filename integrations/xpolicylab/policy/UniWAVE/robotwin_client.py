"""Official RoboTwin policy plugin backed by a UniWAVE XPolicyLab WS server."""
from collections import deque
from uuid import uuid4

import numpy as np
from client_server.ws import WsModelClient
from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state


class PolicyActionError(ValueError):
    """Signal a rejected prediction to the native evaluator's episode accounting."""
    policy_failure = True


class RemotePolicy:
    def __init__(self, args):
        self.client = WsModelClient(url=args["policy_server_url"],
            evaluation_id=args.get("evaluation_id") or uuid4().hex,
            trial_id=args.get("trial_id", "robotwin"),
            request_timeout_s=float(args.get("request_timeout_s", 1200)))
        self.dimensions = get_robot_action_dim_info("aloha_agilex")
        self.pending = deque()
        self.tick = 0
        self.replan_steps = int(args.get("replan_steps", 24))
        if self.replan_steps < 1:
            raise ValueError("replan_steps must be positive")

    def reset(self):
        self.client.call(func_name="reset")
        self.pending.clear()
        self.tick = 0

    def should_request_observation(self):
        return not self.pending

    def step(self, task_env, observation):
        if not self.pending:
            if observation is None:
                raise ValueError("A fresh native RoboTwin observation is required at replan")
            # Send only the actual policy inputs, not unrelated simulator objects.
            source = observation["observation"]
            row = dict(env_idx=0, control_tick=self.tick,
                instruction=task_env.get_instruction(),
                joint_action={"vector": np.asarray(observation["joint_action"]["vector"])},
                vision={name: {"color": source[native]["rgb"]} for name, native in (
                    ("cam_head", "head_camera"), ("cam_left_wrist", "left_camera"),
                    ("cam_right_wrist", "right_camera"),
                )})
            self.client.call(func_name="update_obs", obs=row)
            result = self.client.call(func_name="get_action_result")
            if not isinstance(result, dict) or set(result) != {"actions", "error_kind", "error"}:
                raise RuntimeError("Policy returned an invalid result envelope")
            if result["error_kind"] == "policy_action" and result["actions"] is None:
                raise PolicyActionError(str(result["error"]))
            if result["error_kind"] is not None or result["error"] is not None:
                raise RuntimeError(f"Unknown policy result failure: {result['error_kind']}")
            chunk = result["actions"]
            if not isinstance(chunk, (list, tuple)) or not chunk:
                raise PolicyActionError("Policy returned an empty action chunk")
            for action in chunk[:self.replan_steps]:
                try:
                    values = pack_robot_state({"state": action}, "ee", self.dimensions)
                except (KeyError, TypeError, ValueError, IndexError) as error:
                    raise PolicyActionError("Policy returned malformed dual-arm EEF commands") from error
                if values.shape != (16,) or not np.isfinite(values).all():
                    raise PolicyActionError("Policy returned invalid dual-arm EEF commands")
                if (np.any((values[[7, 15]] < 0) | (values[[7, 15]] > 1))
                        or not np.allclose(np.linalg.norm(values.reshape(2, 8)[:, 3:7], axis=-1), 1, atol=1e-4, rtol=0)):
                    raise PolicyActionError("Predicted grippers or wxyz quaternions are invalid")
                self.pending.append(values)
        task_env.take_action(self.pending.popleft(), action_type="ee")
        self.tick += 1

    def close(self):
        self.client.close()


def get_model(args):
    return RemotePolicy(args)


def reset_model(model):
    model.reset()


def eval(task_env, model, observation):
    model.step(task_env, observation)
