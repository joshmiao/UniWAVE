"""RoboTwin input bridge preserving native drive-target FK state semantics."""
from pathlib import Path


class RobotWinObservation:
    def __init__(self, protocol_path):
        if not protocol_path:
            raise ValueError("aloha_agilex requires robotwin_protocol_path with verified embodiment assets")
        from uniwave.evaluation.robotwin.eef_policy import EEFPolicy
        self.boundary = EEFPolicy(None, Path(protocol_path).expanduser().resolve(strict=True))

    def prepare(self, observation):
        # EEFPolicy hashes the bound configuration and URDF; state() uses the
        # official drive-target vector. Measured XPL joints are never substituted.
        values = self.boundary.state(observation)
        row = dict(observation)
        row["state"] = {
            "left_ee_pose": values[:7], "left_ee_joint_state": values[7:8],
            "right_ee_pose": values[8:15], "right_ee_joint_state": values[15:16],
        }
        if "vision" not in row:
            source = row["observation"]
            row["vision"] = {name: {"color": source[native]["rgb"]} for name, native in (
                ("cam_head", "head_camera"), ("cam_left_wrist", "left_camera"),
                ("cam_right_wrist", "right_camera"),
            )}
        return row
