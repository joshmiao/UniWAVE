"""CPU contracts with a fake neural model and real history/schema/WebSocket code."""
from __future__ import annotations
import asyncio
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from XPolicyLab.policy.UniWAVE import model as adapter
from XPolicyLab.policy.UniWAVE import deploy
from XPolicyLab.utils.process_data import encode_image_bit
from uniwave.inference import deploy as upstream
from uniwave.inference import memory_serving

DIMS = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
DOJO_TARGET = "uniwave.data.robodojo.dataset.RoboDojoActionImageDataset"
TWIN_TARGET = "uniwave.data.robotwin.robotwin_training.RoboTwinLatentDataset"
DOJO_CONFIG = json.dumps({"model": {"stage": "joint"}, "data": {"train": {"_target_": DOJO_TARGET}}})


def observation(index=0, tick=0, encoded=False):
    color = np.full((8, 8, 3), [220, 30, 10], np.uint8)
    if encoded:
        color = encode_image_bit(color)
    return dict(env_idx=index, control_tick=tick, instruction="move the object", state={
        "left_ee_pose": np.array([index, 0, 0, 1, 0, 0, 0], np.float32),
        "left_ee_joint_state": np.array([0.5], np.float32),
        "right_ee_pose": np.array([0, 0, 0, 1, 0, 0, 0], np.float32),
        "right_ee_joint_state": np.array([0.5], np.float32),
    }, vision={name: {"color": copy.deepcopy(color)} for name in
               ("cam_head", "cam_left_wrist", "cam_right_wrist")})


class FakePolicy:
    def __init__(self):
        self.model = type("NeuralModel", (), {"memory_frames": 2})()
        self.calls = []
        self.noise_draws = []

    def reset(self):
        pass

    def predict_batch_isolated(self, observations, generators, memory_inputs=None):
        import torch
        self.noise_draws.append([torch.rand(4, generator=g).numpy() for g in generators])
        self.calls.append((copy.deepcopy(observations), memory_inputs, list(generators)))
        chunks = []
        for row in observations:
            values = np.zeros((24, 16), np.float32)
            values[:, 0] = row["env_idx"]
            values[:, 3] = values[:, 11] = 1
            values[:, 7] = values[:, 15] = 0.5
            chunks.append(values)
        return dict(actions=chunks, errors=[None] * len(chunks))


class Fixtures:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "model.pt").touch()
        (root / "config.yaml").write_text(DOJO_CONFIG)
        self.cfg = dict(action_type="ee", env_cfg_type="arx_x5", seed=3,
                        checkpoint_path=str(root / "model.pt"))
        self.fake = FakePolicy()
        self.requests = []
        def memory_inputs(requests, model, *, model_identity):
            for request in requests:
                memory_serving.validate_request(request, model_identity=model_identity)
            self.requests.extend(copy.deepcopy(requests))
            return {"memory_valid": [r["memory"]["valid"] for r in requests]}
        self.patches = [patch.object(adapter, "get_robot_action_dim_info", return_value=DIMS),
            patch.object(upstream.UniWAVEPolicy, "from_config", return_value=self.fake),
            patch.object(memory_serving, "memory_model_inputs", side_effect=memory_inputs)]
        for item in self.patches:
            item.start()
        self.policy = adapter.Model(self.cfg)

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.tmp.cleanup()


class AdapterTests(Fixtures, unittest.TestCase):
    def test_tick_history_batch_order_rng_and_reset(self):
        for tick in range(49):
            self.policy.update_obs_batch([observation(4, tick), observation(2, tick)])
            if tick in (0, 24, 48):
                actions = self.policy.get_action_batch([2, 4])
                self.assertEqual([chunk[0]["left_ee_pose"][0] for chunk in actions], [2, 4])
        self.assertEqual([r["memory"]["source_ticks"] for r in self.requests[-2:]], [[0, 16]] * 2)
        self.assertEqual(self.fake.calls[-1][1]["memory_valid"], [[True, True]] * 2)
        self.assertIs(self.fake.calls[0][2][0], self.fake.calls[1][2][0])
        self.assertFalse(np.array_equal(self.fake.noise_draws[0][0], self.fake.noise_draws[1][0]))
        self.policy.reset()
        self.assertEqual(self.policy._history._envs, {})
        self.assertEqual(self.policy._generators, {})
        with self.assertRaises(ValueError):
            self.policy.get_action_batch()

    def test_missing_tick_and_duplicate_index_fail(self):
        obs = observation()
        del obs["control_tick"]
        with self.assertRaises(ValueError):
            self.policy.update_obs(obs)
        with self.assertRaises(ValueError):
            self.policy.update_obs_batch([observation(), observation()])
        self.policy.update_obs(observation(0, 0))
        self.policy.update_obs(observation(0, 40))
        with self.assertRaisesRegex(ValueError, "recent control tick"):
            self.policy.get_action()

    def test_explicit_missing_checkpoint_never_falls_back(self):
        cfg = dict(self.cfg, checkpoint_path=str(Path(self.tmp.name) / "missing.pt"))
        with self.assertRaises(FileNotFoundError):
            adapter.Model(cfg)

    def test_model_id_selects_bundle_and_missing_explicit_path_stays_exclusive(self):
        root = Path(self.tmp.name)
        bundle = root / "models" / "robodojo" / "policy"
        bundle.mkdir(parents=True)
        (bundle / "model.pt").touch()
        (bundle / "config.yaml").write_text(DOJO_CONFIG)
        cfg = dict(self.cfg, model_id="robodojo/policy", asset_root=str(root))
        del cfg["checkpoint_path"]
        model = adapter.Model(cfg)
        self.assertEqual(model.identity, str(bundle / "model.pt"))
        cfg["checkpoint_path"] = str(root / "absent.pt")
        with self.assertRaises(FileNotFoundError):
            adapter.Model(cfg)

    def test_robotwin_uses_drive_target_fk_and_native_rgb(self):
        try:
            import scipy
        except ImportError:
            self.skipTest("RoboTwin FK test requires the declared scipy dependency")
        root = Path(self.tmp.name)
        urdf = root / "robot.urdf"
        links = ''.join(f'<link name="l{i}"/>' for i in range(7))
        joints = ''.join(f'<joint name="j{i}" type="revolute"><parent link="l{i}"/><child link="l{i+1}"/><axis xyz="0 0 1"/></joint>' for i in range(6))
        urdf.write_text(f'<robot name="test">{links}{joints}</robot>')
        config = root / "robot.yml"
        config.write_text("test embodiment")
        endpoint = np.eye(4)
        endpoint[0, 3] = 0.1
        arms = []
        for x in (0.5, -0.5):
            base = np.eye(4)
            base[0, 3] = x
            arms.append(dict(joint_names=[f"j{i}" for i in range(6)], endpoint_link="l6",
                base_transform=base.tolist(), endpoint_transform=endpoint.tolist()))
        protocol = root / "protocol.json"
        protocol.write_text(json.dumps(dict(arms=arms, reference_files=[
            dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in (config, urdf)])))
        self.fake.model.memory_frames = 0
        Path(self.tmp.name, "config.yaml").write_text(json.dumps({"model": {"stage": "joint"}, "data": {"train": {"_target_": TWIN_TARGET}}}))
        policy = adapter.Model(dict(self.cfg, env_cfg_type="aloha_agilex", robotwin_protocol_path=str(protocol)))
        raw = np.zeros(14)
        raw[[0, 7]] = np.pi / 2
        raw[[6, 13]] = [0.3, 0.8]
        native = dict(env_idx=0, instruction="place", joint_action={"vector": raw},
            observation={name: {"rgb": np.full((8, 8, 3), [220, 30, 10], np.uint8)}
                         for name in ("head_camera", "left_camera", "right_camera")})
        self.assertEqual((policy.noise_mode, policy.noise_seed), ("fixed_query", 42))
        policy.update_obs(native)
        policy.get_action()
        first_noise = self.fake.noise_draws[-1][0].copy()
        policy.update_obs(native)
        policy.get_action()
        np.testing.assert_array_equal(first_noise, self.fake.noise_draws[-1][0])
        self.assertEqual(policy._generators, {})
        row = self.fake.calls[-1][0][0]
        np.testing.assert_allclose(row["state"]["left_ee_pose"][:3], [0.5, 0.1, 0], atol=1e-6)
        np.testing.assert_allclose(row["state"]["right_ee_pose"][:3], [-0.5, 0.1, 0], atol=1e-6)
        np.testing.assert_allclose(row["state"]["left_ee_joint_state"], [0.3])
        self.assertIsNone(self.fake.calls[-1][1])
        del native["joint_action"]
        with self.assertRaises(KeyError):
            policy.update_obs(native)
        urdf.write_text("changed")
        with self.assertRaisesRegex(ValueError, "embodiment"):
            adapter.Model(dict(self.cfg, env_cfg_type="aloha_agilex", robotwin_protocol_path=str(protocol)))

    def test_explicit_fixed_query_noise_is_invariant_to_batch_order(self):
        policy = adapter.Model(dict(self.cfg, noise_mode="fixed_query", noise_seed=91))
        policy.update_obs_batch([observation(4), observation(2)])
        policy.get_action_batch([4, 2])
        first = self.fake.noise_draws[-1]
        policy.get_action_batch([2, 4])
        second = self.fake.noise_draws[-1]
        np.testing.assert_array_equal(first[0], first[1])
        np.testing.assert_array_equal(first[0], second[0])
        self.assertIsNot(self.fake.calls[-1][2][0], self.fake.calls[-2][2][0])
        self.assertEqual(policy._generators, {})
        with self.assertRaisesRegex(ValueError, "noise_mode"):
            adapter.Model(dict(self.cfg, noise_mode="invalid"))

    def test_native_client_replans_and_sends_real_drive_targets(self):
        from XPolicyLab.policy.UniWAVE import robotwin_client
        chunk = [{"left_ee_pose": np.array([1, 2, 3, 1, 0, 0, 0], np.float32),
            "left_ee_joint_state": np.array([0.3], np.float32),
            "right_ee_pose": np.array([4, 5, 6, 1, 0, 0, 0], np.float32),
            "right_ee_joint_state": np.array([0.8], np.float32)} for _ in range(24)]
        class Client:
            def __init__(self): self.calls = []
            def call(self, **kwargs):
                self.calls.append(kwargs)
                if kwargs["func_name"] == "get_action_result": return {"actions": chunk, "error_kind": None, "error": None}
            def close(self): pass
        class Task:
            def __init__(self): self.actions = []
            def get_instruction(self): return "place the object"
            def take_action(self, action, *, action_type):
                self.actions.append((action, action_type))
        client, task = Client(), Task()
        with patch.object(robotwin_client, "WsModelClient", return_value=client), patch.object(robotwin_client, "get_robot_action_dim_info", return_value=DIMS):
            remote = robotwin_client.get_model({"policy_server_url": "ws://test"})
        raw = np.arange(14, dtype=np.float32)
        native = dict(joint_action={"vector": raw}, observation={name: {"rgb": np.full((8,8,3), [220,30,10], np.uint8)} for name in ("head_camera", "left_camera", "right_camera")})
        robotwin_client.reset_model(remote)
        for tick in range(49):
            robotwin_client.eval(task, remote, native if remote.should_request_observation() else None)
        updates = [call["obs"] for call in client.calls if call["func_name"] == "update_obs"]
        self.assertEqual([row["control_tick"] for row in updates], [0, 24, 48])
        np.testing.assert_array_equal(updates[0]["joint_action"]["vector"], raw)
        self.assertEqual(len(task.actions), 49)
        np.testing.assert_allclose(task.actions[0][0], [1,2,3,1,0,0,0,.3,4,5,6,1,0,0,0,.8])
        self.assertTrue(all(kind == "ee" for _, kind in task.actions))
        robotwin_client.reset_model(remote)
        self.assertTrue(remote.should_request_observation())
        self.assertEqual(remote.tick, 0)

    def test_prediction_failures_are_typed_but_input_and_gpu_failures_are_not(self):
        self.policy.update_obs(observation())
        invalid = dict(actions=[None], errors=[dict(phase="action_decoder", error_type="ValueError", message="invalid action glyph: absent/nonfinite/degenerate markers")])
        with patch.object(self.fake, "predict_batch_isolated", return_value=invalid):
            result = self.policy.get_action_result()
        self.assertEqual(result["error_kind"], "policy_action")
        self.assertIsNone(result["actions"])
        for phase, error_type, message in (("observation", "ValueError", "invalid camera"),
                ("initial_condition", "ValueError", "invalid state"),
                ("action_decoder", "OutOfMemoryError", "CUDA out of memory")):
            self.policy.reset()
            self.policy.update_obs(observation())
            invalid["errors"] = [dict(phase=phase, error_type=error_type, message=message)]
            with patch.object(self.fake, "predict_batch_isolated", return_value=invalid):
                with self.assertRaises(RuntimeError) as raised:
                    self.policy.get_action_result()
                self.assertFalse(getattr(raised.exception, "policy_failure", False))
        self.policy.reset()
        self.policy.update_obs(observation())
        with patch.object(self.fake, "predict_batch_isolated", side_effect=RuntimeError("CUDA transport")):
            with self.assertRaises(RuntimeError):
                self.policy.get_action_result()

    def test_native_client_only_marks_prediction_errors_as_policy_failures(self):
        from XPolicyLab.policy.UniWAVE import robotwin_client
        from unittest.mock import MagicMock
        client = MagicMock()
        with patch.object(robotwin_client, "WsModelClient", return_value=client), patch.object(robotwin_client, "get_robot_action_dim_info", return_value=DIMS):
            remote = robotwin_client.get_model({"policy_server_url": "ws://test"})
        task = MagicMock()
        task.get_instruction.return_value = "move"
        native = dict(joint_action={"vector": np.zeros(14)}, observation={name: {"rgb": np.zeros((8,8,3), np.uint8)} for name in ("head_camera", "left_camera", "right_camera")})
        client.call.side_effect = [None, {"actions": None, "error_kind": "policy_action", "error": "invalid action glyph"}]
        with self.assertRaises(robotwin_client.PolicyActionError) as raised:
            remote.step(task, native)
        self.assertTrue(raised.exception.policy_failure)
        task.take_action.assert_not_called()
        client.call.side_effect = [None, RuntimeError("transport unavailable")]
        with self.assertRaises(RuntimeError) as raised:
            remote.step(task, native)
        self.assertFalse(getattr(raised.exception, "policy_failure", False))
        task.take_action.assert_not_called()

    def test_explicit_config_domain_matches_robot_after_unwrapping(self):
        config = Path(self.tmp.name, "config.yaml")
        config.write_text(json.dumps({"model": {"stage": "joint"}, "data": {"train": {"_target_": TWIN_TARGET}}}))
        with self.assertRaisesRegex(ValueError, "domain robotwin does not match arx_x5"):
            adapter.Model(self.cfg)
        config.write_text(DOJO_CONFIG)
        with self.assertRaisesRegex(ValueError, "does not match benchmark RoboTwin"):
            adapter.Model(dict(self.cfg, bench_name="RoboTwin"))
        with self.assertRaisesRegex(ValueError, "domain robodojo does not match aloha_agilex"):
            adapter.Model(dict(self.cfg, env_cfg_type="aloha_agilex"))
        for target in (DOJO_TARGET, "uniwave_v2.dataset.RoboDojoActionImageDataset"):
            config.write_text(json.dumps({"model": {"stage": "joint"}, "data": {"train": {
                "_target_": "uniwave.data.robodojo.window_memory.RoboDojoWindowMemoryDataset",
                "memory_cache_dir": "fixture", "dataset": {"_target_": target}}}}))
            adapter.Model(self.cfg)
        config.write_text(json.dumps({"model": {"stage": "joint"}, "data": {"train": {"_target_": "unknown.Dataset"}}}))
        with self.assertRaisesRegex(ValueError, "Unknown evaluation dataset factory"):
            adapter.Model(self.cfg)

    def test_pure_acwm_rejected_even_with_joint_stage(self):
        Path(self.tmp.name, "config.yaml").write_text(
            "model:\n  stage: joint\n  training_schedule:\n    probabilities: [0, 0, 1, 0]\n")
        with self.assertRaisesRegex(ValueError, "Online deployment"):
            adapter.Model(self.cfg)


class TrainingLauncherTests(unittest.TestCase):
    def test_default_zero1_config_and_working_directory(self):
        from XPolicyLab.policy.UniWAVE import train
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "policy.yaml"
            config.write_text(DOJO_CONFIG)
            zero = root / "configs/accelerate/zero1.yaml"
            zero.parent.mkdir(parents=True)
            zero.touch()
            environment = {"UNIWAVE_ROOT": str(root), "UNIWAVE_TRAIN_CONFIG": str(config), "UNIWAVE_TRAIN_PROCESSES": "8"}
            with patch.dict(train.os.environ, environment, clear=True), patch.object(train.sys, "argv", ["train.py", "RoboDojo", "run", "arx_x5", "ee", "42", "0,1,2,3,4,5,6,7"]), patch.object(train.subprocess, "run") as run:
                train.main()
                command = run.call_args.args[0]
                self.assertEqual(command[command.index("--config_file") + 1], str(zero))
                self.assertEqual(run.call_args.kwargs["cwd"], root)
                self.assertNotIn("--multi_gpu", command)
                self.assertIn("seed=42", command)
                train.os.environ["UNIWAVE_DISTRIBUTED_BACKEND"] = "ddp"
                train.main()
                self.assertIn("--multi_gpu", run.call_args.args[0])
                custom = root / "custom.yaml"
                custom.touch()
                train.os.environ["UNIWAVE_ACCELERATE_CONFIG"] = str(custom)
                train.main()
                command = run.call_args.args[0]
                self.assertEqual(command[command.index("--config_file") + 1], str(custom))
                self.assertNotIn("--multi_gpu", command)


class Env:
    def __init__(self, encoded, batch):
        self.encoded, self.batch = encoded, batch
        self.ticks = {0: 0, 1: 0} if batch else {0: 0}
        self.limits = {0: 55, 1: 35}
        self.captures = []

    def get_running_env_idx_list(self):
        return [index for index, tick in self.ticks.items() if tick < self.limits[index]]

    def is_episode_end(self):
        return not self.get_running_env_idx_list()

    def get_obs(self):
        return self.get_obs_batch([0])[0]

    def get_obs_batch(self, indices):
        self.captures.extend((i, self.ticks[i]) for i in indices)
        return [observation(i, self.ticks[i], self.encoded) for i in indices]

    def take_action(self, action):
        self.take_action_batch([action], [0])

    def take_action_batch(self, actions, indices):
        for action, index in zip(actions, indices):
            assert action["left_ee_pose"].shape == (7,)
            assert action["left_ee_pose"][0] == index
            self.ticks[index] += 1


class WebSocketTests(Fixtures, unittest.IsolatedAsyncioTestCase):
    async def test_typed_prediction_result_uses_real_generic_call(self):
        from client_server.ws.model_server import PolicyServer, PolicyServerConfig
        from client_server.ws import WsModelClient
        server = PolicyServer(self.policy, PolicyServerConfig(host="127.0.0.1", port=0))
        await server.start()
        def run():
            client = WsModelClient(url=server.url, evaluation_id=uuid4().hex, trial_id="typed-error", request_timeout_s=10)
            try:
                client.call(func_name="update_obs", obs=observation())
                value = client.call(func_name="get_action_result")
                self.assertIsNone(value["error_kind"])
                self.assertEqual(len(value["actions"]), 24)
                invalid = dict(actions=[None], errors=[dict(phase="action_decoder", error_type="ValueError", message="invalid action glyph: absent/nonfinite/degenerate markers")])
                with patch.object(self.fake, "predict_batch_isolated", return_value=invalid):
                    value = client.call(func_name="get_action_result")
                self.assertEqual(value["error_kind"], "policy_action")
                self.assertIsNone(value["actions"])
            finally:
                client.close()
        try:
            await asyncio.wait_for(asyncio.to_thread(run), 30)
        finally:
            await server.stop()

    async def test_plain_encoded_single_batch_real_generic_call(self):
        from client_server.ws.model_server import PolicyServer, PolicyServerConfig
        from client_server.ws import WsModelClient
        for encoded in (False, True):
            for batch in (False, True):
                with self.subTest(encoded=encoded, batch=batch):
                    server = PolicyServer(self.policy, PolicyServerConfig(host="127.0.0.1", port=0))
                    await server.start()
                    def run():
                        env = Env(encoded, batch)
                        client = WsModelClient(url=server.url, evaluation_id=uuid4().hex, trial_id="test",
                            max_connect_attempts=1, request_timeout_s=10)
                        try:
                            (deploy.eval_one_episode_batch if batch else deploy.eval_one_episode)(env, client)
                        finally:
                            client.close()
                        self.assertEqual(env.ticks[0], 55)
                        if batch:
                            self.assertEqual(env.ticks[1], 35)
                        self.assertEqual(len(env.captures), len(set(env.captures)))
                    try:
                        await asyncio.wait_for(asyncio.to_thread(run), 30)
                    finally:
                        await server.stop()
                    for rows, _, _ in self.fake.calls:
                        for row in rows:
                            np.testing.assert_allclose(row["vision"]["cam_head"]["color"][0, 0], [220, 30, 10], atol=3)


if __name__ == "__main__":
    unittest.main()
