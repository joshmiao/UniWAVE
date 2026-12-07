"""RoboDojo control loop: one observation per actual executed control target."""
from __future__ import annotations

import numpy as np


def with_current_eef(task_env, observations):
    """Use world axes with the environment origin removed, and normalized grips."""
    if observations and all("joint_action" in obs for obs in observations):
        return [dict(obs) for obs in observations]
    rows = [dict(obs, state=dict(obs["state"])) for obs in observations]
    for arm in ("left", "right"):
        pose_key, grip_key = f"{arm}_ee_pose", f"{arm}_ee_joint_state"
        for row in rows:
            if grip_key not in row["state"]:
                raise KeyError(f"Enable joint-state observations: missing {grip_key}")
        missing = [int(row.get("env_idx", 0)) for row in rows if pose_key not in row["state"]]
        if missing:
            manager = task_env.robot_manager
            robots = [robot for robot in manager.robot_list
                      if robot.type == "target" and robot.arm_name.split("_")[0] == arm]
            if len(robots) != 1:
                raise ValueError(f"Expected one {arm} target arm")
            poses = manager.get_real_endpose(robots[0], env_idx_list=missing, is_relative=True)
            for row in rows:
                index = int(row.get("env_idx", 0))
                if index in missing:
                    row["state"][pose_key] = np.asarray(poses[index], dtype=np.float32)
    return rows


def _capture(task_env, indices, ticks, batch):
    raw = task_env.get_obs_batch(indices) if batch else [task_env.get_obs()]
    rows = with_current_eef(task_env, raw)
    for index, row in zip(indices, rows):
        if int(row.get("env_idx", index)) != index:
            raise ValueError("Environment observations changed batch ordering")
        row.update(env_idx=index, control_tick=ticks[index])
    return rows


def _run(task_env, client, *, batch):
    client.call(func_name="reset")
    if task_env.is_episode_end():
        return
    indices = list(task_env.get_running_env_idx_list()) if batch else [0]
    ticks = dict.fromkeys(indices, 0)
    rows = _capture(task_env, indices, ticks, batch)
    while indices:
        client.call(func_name="update_obs_batch" if batch else "update_obs", obs=rows if batch else rows[0])
        chunks = client.call(func_name="get_action_batch", obs=indices) if batch else [client.call(func_name="get_action")]
        if len(chunks) != len(indices) or not chunks or not chunks[0] or len({len(c) for c in chunks}) != 1:
            raise ValueError("Expected a nonempty equally sized action chunk per active environment")
        positions = dict(zip(indices, range(len(indices))))
        for step in range(len(chunks[0])):
            actions = [chunks[positions[index]][step] for index in indices]
            if batch:
                task_env.take_action_batch(actions, indices)
            else:
                task_env.take_action(actions[0])
            for index in indices:
                ticks[index] += 1
            if task_env.is_episode_end():
                return  # Native environment captures terminal frames.
            running = list(task_env.get_running_env_idx_list()) if batch else indices
            if len(set(running)) != len(running) or not set(running).issubset(indices):
                raise ValueError("Environment membership changed within an episode")
            indices = running
            if not indices:
                return
            rows = _capture(task_env, indices, ticks, batch)
            if step + 1 < len(chunks[0]):
                client.call(func_name="update_obs_batch" if batch else "update_obs", obs=rows if batch else rows[0])
        # Reuse this capture at the next query; never double-increment a tick.


def eval_one_episode(TASK_ENV, model_client):
    return _run(TASK_ENV, model_client, batch=False)


def eval_one_episode_batch(TASK_ENV, model_client):
    return _run(TASK_ENV, model_client, batch=True)
