"""Align the complete depth snapshot with corrected RGB/state HDF5 episodes."""
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import h5py
import numpy as np

from .prepare import CAMERAS, SOURCE_FIX, _numeric


def _align_episode(job):
    raw_path, depth_path, output = map(Path, job)
    identity = json.dumps([{ "path": str(p), "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in (raw_path, depth_path)], sort_keys=True)
    if output.exists():
        with h5py.File(output, "r") as existing:
            if existing.attrs.get("uniwave_alignment_sources") == identity:
                return str(output)
        raise ValueError(f"Output belongs to different sources: {output}")
    with h5py.File(raw_path, "r") as raw, h5py.File(depth_path, "r") as depth:
        if raw.attrs.get("fix_obs_shift_rgb") != SOURCE_FIX:
            raise ValueError(f"RGB source must already be corrected: {raw_path}")
        length = len(raw["action/left_ee_poses"])
        marker = depth.attrs.get("fix_obs_shift_rgb")
        if marker not in (None, SOURCE_FIX):
            raise ValueError(f"Unknown depth alignment: {depth_path}")
        offset = 0 if marker == SOURCE_FIX else 1
        for label in ("state", "action"):
            reference, original = _numeric(raw, label), _numeric(depth, label)
            if len(original) != length + offset or not np.array_equal(original[:length], reference):
                raise ValueError(f"Depth and RGB {label} sequences differ: {depth_path}")
        for camera in CAMERAS.values():
            group, raw_group = depth["vision/" + camera], raw["vision/" + camera]
            values = group["approximate_depths"]
            if values.dtype != np.uint16 or values.ndim != 3 or len(values) != length + offset:
                raise ValueError(f"Invalid depth stream: {depth_path}, {camera}")
            if not np.array_equal(group["intrinsic_matrix"][:], raw_group["intrinsic_matrix"][:]):
                raise ValueError(f"Camera calibration differs: {depth_path}, {camera}")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".partial.hdf5")
        with h5py.File(temporary, "w") as result:
            for name in raw:
                raw.copy(name, result)
            for name, value in raw.attrs.items():
                result.attrs[name] = value
            for camera in CAMERAS.values():
                values = depth[f"vision/{camera}/approximate_depths"]
                group = result["vision/" + camera]
                if "approximate_depths" in group:
                    del group["approximate_depths"]
                target = group.create_dataset("approximate_depths", shape=(length, *values.shape[1:]), dtype=np.uint16, chunks=(1, *values.shape[1:]), compression="lzf")
                for start in range(0, length, 16):
                    stop = min(length, start + 16)
                    target[start:stop] = values[start + offset:stop + offset]
            result.attrs["uniwave_alignment_sources"] = identity
        os.replace(temporary, output)
    return str(output)


def prepare_depth(raw_root, depth_root, output_root, workers=8, expected_episodes=3500):
    raw_root, depth_root, output = map(lambda p: Path(p).resolve(), (raw_root, depth_root, output_root))
    if workers < 1 or any(output == p or output.is_relative_to(p) for p in (raw_root, depth_root)):
        raise ValueError("Use positive workers and an output outside the input trees")
    paths = sorted(raw_root.glob("*/arx_x5/data/episode_*.hdf5"))
    if len(paths) != expected_episodes:
        raise ValueError(f"Expected {expected_episodes} RGB episodes, found {len(paths)}")
    jobs = [(p, depth_root / p.relative_to(raw_root), output / p.relative_to(raw_root)) for p in paths]
    if any(not p.is_file() for _, p, _ in jobs):
        raise FileNotFoundError("Every RGB episode needs its corresponding source depth episode")
    if workers == 1:
        results = list(map(_align_episode, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_align_episode, jobs))
    return {"episodes": len(results), "output": str(output)}
