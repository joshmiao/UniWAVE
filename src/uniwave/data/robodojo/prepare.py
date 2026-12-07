"""Convert corrected RoboDojo HDF5 episodes to frame-aligned EEF LeRobot v3.

Each camera has one video per episode with explicit 25 Hz timestamps. Numerical
labels retain their source indices; the upstream observation shift is not repeated.
"""
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import io
import json
import os
from pathlib import Path

import av
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

CAMERAS = {"cam_high": "cam_head", "cam_left_wrist": "cam_left_wrist", "cam_right_wrist": "cam_right_wrist"}
EEF_NAMES = [f"{side}_{name}" for side in ("l", "r") for name in ("x", "y", "z", "w", "wx", "wy", "wz", "g")]
SOURCE_FIX = "shift_drop_first_drop_last+rgb_jpeg"
FPS = 25


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(temporary, path)


def _numeric(source, label):
    result = np.concatenate([source[f"{label}/{side}_{field}"][:] for side in ("left", "right") for field in ("ee_poses", "ee_joint_states")], axis=1).astype(np.float32)
    if result.ndim != 2 or result.shape[1] != 16 or not np.isfinite(result).all():
        raise ValueError(f"Invalid {label} EEF16 array")
    return result


def _rgb(value):
    payload = value.tobytes() if isinstance(value, np.ndarray) else bytes(value)
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image.convert("RGB"))


def _video(frames, path, length):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial.mp4")
    first = _rgb(frames[0])
    height, width = first.shape[:2]
    with av.open(str(temporary), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"crf": "18", "preset": "fast", "threads": "2"}
        stream.time_base = Fraction(1, FPS)
        for index in range(length):
            array = first if index == 0 else _rgb(frames[index])
            if array.shape != first.shape:
                raise ValueError("Camera resolution changed within an episode")
            frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(temporary)) as container:
        count = 0
        for frame in container.decode(video=0):
            if frame.pts is None or abs(float(frame.pts * frame.time_base) - count / FPS) > 1e-6:
                raise ValueError(f"Nonuniform video timestamps: {temporary}")
            count += 1
        if count != length:
            raise ValueError(f"Video frame count {count} differs from {length}")
    os.replace(temporary, path)
    return height, width


def _convert_episode(job):
    source_path, output, index, first_index, task_index, task, length = job
    source_path, output = Path(source_path), Path(output)
    stat = source_path.stat()
    identity = {"source": str(source_path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "episode": index, "first_index": first_index, "task_index": task_index, "task": task, "length": length, "recipe": "corrected-eef-h264-crf18-v1"}
    receipt = output / "meta/conversion" / f"episode-{index:06d}.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["identity"] != identity:
            raise ValueError(f"Changed source or conversion recipe: {source_path}")
        if all((output / name).is_file() and (output / name).stat().st_size == size for name, size in saved["files"].items()):
            return saved["episode"], saved["shapes"]
    chunk, file_index = divmod(index, 1000)
    row = {"episode_index": index, "tasks": [task], "length": length, "data/chunk_index": chunk, "data/file_index": file_index, "dataset_from_index": first_index, "dataset_to_index": first_index + length, "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0}
    files, shapes = [], {}
    with h5py.File(source_path, "r") as source:
        if source.attrs.get("fix_obs_shift_rgb") != SOURCE_FIX:
            raise ValueError(f"Expected already-corrected HDF5: {source_path}")
        state, action = _numeric(source, "state"), _numeric(source, "action")
        if len(state) != length or len(action) != length:
            raise ValueError(f"State/action length mismatch: {source_path}")
        data = {
            "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(state.ravel()), 16),
            "action": pa.FixedSizeListArray.from_arrays(pa.array(action.ravel()), 16),
            "timestamp": pa.array(np.arange(length, dtype=np.float32) / FPS),
            "frame_index": pa.array(np.arange(length, dtype=np.int64)),
            "episode_index": pa.array(np.full(length, index, dtype=np.int64)),
            "index": pa.array(np.arange(first_index, first_index + length, dtype=np.int64)),
            "task_index": pa.array(np.full(length, task_index, dtype=np.int64)),
        }
        numeric = output / f"data/chunk-{chunk:03d}/file-{file_index:03d}.parquet"
        numeric.parent.mkdir(parents=True, exist_ok=True)
        temporary = numeric.with_suffix(".partial.parquet")
        pq.write_table(pa.table(data), temporary)
        os.replace(temporary, numeric)
        files.append(numeric)
        for camera, raw_camera in CAMERAS.items():
            frames = source[f"vision/{raw_camera}/colors"]
            if len(frames) != length:
                raise ValueError(f"RGB/state length mismatch: {source_path}, {camera}")
            video = output / f"videos/observation.images.{camera}/chunk-{chunk:03d}/file-{file_index:03d}.mp4"
            shapes[camera] = list(_video(frames, video, length))
            files.append(video)
            prefix = "videos/observation.images." + camera
            row.update({prefix + "/chunk_index": chunk, prefix + "/file_index": file_index, prefix + "/from_timestamp": 0.0, prefix + "/to_timestamp": length / FPS})
    if source_path.stat().st_size != stat.st_size or source_path.stat().st_mtime_ns != stat.st_mtime_ns:
        raise ValueError(f"Source changed while converting: {source_path}")
    _json(receipt, {"identity": identity, "episode": row, "shapes": shapes, "files": {str(p.relative_to(output)): p.stat().st_size for p in files}})
    return row, shapes


def prepare(source_root, output_root, workers=8, expected_episodes=3500):
    source_root, output = Path(source_root).resolve(), Path(output_root).resolve()
    if output == source_root or output.is_relative_to(source_root):
        raise ValueError("Keep converted data outside the read-only HDF5 source")
    if workers < 1:
        raise ValueError("workers must be positive")
    paths = sorted(source_root.glob("*/arx_x5/data/episode_*.hdf5"))
    if len(paths) != expected_episodes:
        raise ValueError(f"Expected {expected_episodes} episodes, found {len(paths)}")
    tasks, jobs, total = {}, [], 0
    for index, path in enumerate(paths):
        with h5py.File(path, "r") as source:
            if source.attrs.get("fix_obs_shift_rgb") != SOURCE_FIX or int(source["additional_info/frequency"][()]) != FPS:
                raise ValueError(f"Expected corrected 25 Hz source: {path}")
            task = source["instruction"][()].decode()
            length = len(source["action/left_ee_poses"])
        if length < 1:
            raise ValueError(f"Empty episode: {path}")
        task_index = tasks.setdefault(task, len(tasks))
        jobs.append((str(path), str(output), index, total, task_index, task, length))
        total += length
    output.mkdir(parents=True, exist_ok=True)
    if (output / "meta/info.json").exists() and not (output / "meta/conversion").is_dir():
        raise ValueError("Output is an existing dataset from a different producer")
    if workers == 1:
        results = list(map(_convert_episode, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_convert_episode, jobs))
    shapes = results[0][1]
    if any(s != shapes for _, s in results):
        raise ValueError("Camera resolution differs between episodes")
    metadata = output / "meta/episodes/chunk-000/file-000.parquet"
    metadata.parent.mkdir(parents=True, exist_ok=True)
    temporary = metadata.with_suffix(".partial.parquet")
    pq.write_table(pa.Table.from_pylist([row for row, _ in results]), temporary)
    os.replace(temporary, metadata)
    pq.write_table(pa.Table.from_pylist([{"task_index": index, "task": text} for text, index in tasks.items()]), output / "meta/tasks.parquet")
    features = {key: {"dtype": "float32", "shape": [16], "names": [EEF_NAMES]} for key in ("observation.state", "action")}
    for key in ("frame_index", "episode_index", "index", "task_index", "timestamp"):
        features[key] = {"dtype": "float32" if key == "timestamp" else "int64", "shape": [1], "names": None}
    for camera, (height, width) in shapes.items():
        features["observation.images." + camera] = {"dtype": "video", "shape": [3, height, width], "names": ["channels", "height", "width"], "info": {"video.fps": FPS, "video.height": height, "video.width": width, "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "video.channels": 3, "has_audio": False}}
    info = {"codebase_version": "v3.0", "robot_type": "unified_robot", "fps": FPS, "total_episodes": len(paths), "total_frames": total, "total_tasks": len(tasks), "total_videos": len(paths) * 3, "chunks_size": 1000, "total_chunks": (len(paths) + 999) // 1000, "data_files_size_in_mb": 100, "video_files_size_in_mb": 200, "splits": {"train": f"0:{len(paths)}"}, "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4", "features": features}
    _json(output / "meta/info.json", info)
    return {"episodes": len(paths), "frames": total, "output": str(output)}
