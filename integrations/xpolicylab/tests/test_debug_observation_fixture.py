"""CPU coverage for the debug client's optional observation state fixture."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from XPolicyLab.utils import debug_env_client, process_data


class DebugObservationFixtureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        workspace = Path(temp.name)
        self.fixture = workspace / "state.json"
        self.cfg = {
            "env_cfg_type": "dual",
            "action_type": "ee",
            "protocol": "ws",
            "policy_server_url": "ws://localhost:9000",
            "evaluation_id": "fixture-test",
            "trial_id": "debug-trial",
            "action_case_id": None,
            "repeat_index": None,
        }
        self.metadata = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
        self.state = {
            "left_ee_pose": [0.31, 0.15, 0.21, 1, 0, 0, 0],
            "left_ee_joint_state": [0.25],
            "right_ee_pose": [0.32, -0.15, 0.22, 1, 0, 0, 0],
            "right_ee_joint_state": [0.75],
        }
        metadata = patch.object(
            debug_env_client, "get_robot_action_dim_info", return_value=self.metadata
        )
        metadata.start()
        self.addCleanup(metadata.stop)
        connection = patch("client_server.ws.WsModelClient")
        self.connect = connection.start()
        self.addCleanup(connection.stop)

    def test_default_synthetic_state_is_unchanged(self):
        obs = debug_env_client.TestEnv(self.cfg).get_obs()
        for arm in ("left", "right"):
            np.testing.assert_array_equal(obs["state"][f"{arm}_ee_pose"], np.ones(7))
            np.testing.assert_array_equal(obs["state"][f"{arm}_ee_joint_state"], np.zeros(1))

    def test_fixture_in_plain_and_encoded_batches(self):
        self.fixture.write_text(json.dumps(self.state), encoding="utf-8")
        for encoded in (False, True):
            with self.subTest(encoded=encoded):
                env = debug_env_client.TestEnv(dict(
                    self.cfg, obs_state_fixture=self.fixture, obs_encoded=encoded,
                ))
                batch = env.get_obs_batch([2, 0])
                self.assertEqual([obs["env_idx"] for obs in batch], [2, 0])
                for obs in batch:
                    color = obs["vision"]["cam_head"]["color"]
                    self.assertEqual(color.ndim, 1 if encoded else 3)
                    if encoded:
                        self.assertIsInstance(obs["vision"]["cam_left_wrist"]["color"], bytes)
                process_data.decode_obs_images(batch)
                for obs in batch:
                    image = obs["vision"]["cam_head"]["color"]
                    self.assertEqual(image.shape, (480, 640, 3))
                    self.assertFalse(image.any())
                    for key, value in self.state.items():
                        self.assertEqual(obs["state"][key].dtype, np.float32)
                        np.testing.assert_allclose(obs["state"][key], value)
                    np.testing.assert_array_equal(obs["state"]["left_arm_joint_state"], np.zeros(6))

                batch[0]["state"]["left_ee_pose"][0] = -1
                self.assertAlmostEqual(batch[1]["state"]["left_ee_pose"][0], 0.31)
                self.assertAlmostEqual(env.get_obs()["state"]["left_ee_pose"][0], 0.31)

    def test_invalid_state_fails_before_connecting(self):
        invalid = {
            "wrong shape": dict(self.state, left_ee_pose=[[0] * 7]),
            "wrong size": dict(self.state, left_ee_pose=[0] * 6),
            "nonfinite": dict(self.state, left_ee_joint_state=[float("nan")]),
            "overflow": dict(self.state, left_ee_joint_state=[1e100]),
            "missing": {key: value for key, value in self.state.items() if key != "left_ee_pose"},
            "extra": dict(self.state, invalid_key=[0]),
        }
        for label, state in invalid.items():
            with self.subTest(label=label):
                self.fixture.write_text(json.dumps(state), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Invalid debug observation state fixture"):
                    debug_env_client.TestEnv(dict(self.cfg, obs_state_fixture=self.fixture))
        self.connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
