import io
from pathlib import Path
import shutil

import av
import h5py
import numpy as np
import pyarrow.parquet as pq
import pytest
from PIL import Image

from uniwave.data.robodojo.prepare import CAMERAS, SOURCE_FIX, prepare


def source_episode(root, length=7):
    path = root / "stack_bowls/arx_x5/data/episode_0000000.hdf5"
    path.parent.mkdir(parents=True)
    values = np.arange(length * 8, dtype=np.float32).reshape(length, 8) / 1000
    with h5py.File(path, "w") as f:
        f.attrs["fix_obs_shift_rgb"] = SOURCE_FIX
        f.create_dataset("instruction", data=b"Stack the bowls.")
        f.create_dataset("additional_info/frequency", data=25)
        for label, delta in [("state", 0), ("action", 0.1)]:
            for side in ("left", "right"):
                f.create_dataset(f"{label}/{side}_ee_poses", data=(values + delta)[:, :7])
                f.create_dataset(f"{label}/{side}_ee_joint_states", data=(values + delta)[:, 7:])
        for camera in CAMERAS.values():
            frames = f.create_dataset(f"vision/{camera}/colors", (length,), dtype=h5py.vlen_dtype(np.dtype("uint8")))
            for t in range(length):
                image = np.full((32, 48, 3), 20 + t * 25, dtype=np.uint8)
                buffer = io.BytesIO()
                Image.fromarray(image).save(buffer, format="JPEG", quality=95)
                frames[t] = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
    return path, values


def test_conversion_preserves_labels_rgb_order_and_timestamps(tmp_path):
    source, values = source_episode(tmp_path / "raw")
    output = tmp_path / "converted"
    result = prepare(tmp_path / "raw", output, workers=1, expected_episodes=1)
    assert result["frames"] == 7
    table = pq.read_table(output / "data/chunk-000/file-000.parquet")
    np.testing.assert_array_equal(np.asarray(table["observation.state"].to_pylist()), np.concatenate([values, values], axis=1))
    np.testing.assert_array_equal(np.asarray(table["action"].to_pylist()), np.concatenate([values + 0.1, values + 0.1], axis=1))
    videos = sorted((output / "videos").rglob("*.mp4"))
    assert len(videos) == 3
    for video in videos:
        with av.open(str(video)) as container:
            frames = list(container.decode(video=0))
        assert len(frames) == 7
        np.testing.assert_allclose([float(frame.pts * frame.time_base) for frame in frames], np.arange(7) / 25, atol=1e-8)
        np.testing.assert_allclose([frame.to_ndarray(format="rgb24").mean() for frame in frames], 20 + np.arange(7) * 25, atol=3)
    # Dataset reader acceptance: all boundaries match the numerical population.
    from uniwave.data.robodojo.dataset import read_metadata
    info, episodes, tasks, issues, _ = read_metadata(output)
    assert not issues and info["total_frames"] == 7
    assert episodes[0]["length"] == 7 and tasks[0] == "Stack the bowls."
    before = {p: p.stat().st_mtime_ns for p in videos}
    prepare(tmp_path / "raw", output, workers=1, expected_episodes=1)
    assert {p: p.stat().st_mtime_ns for p in videos} == before


def test_uncorrected_source_is_rejected(tmp_path):
    path, _ = source_episode(tmp_path / "raw")
    with h5py.File(path, "a") as f:
        del f.attrs["fix_obs_shift_rgb"]
    with pytest.raises(ValueError, match="corrected 25 Hz"):
        prepare(tmp_path / "raw", tmp_path / "converted", workers=1, expected_episodes=1)


def test_missing_frames_are_not_padded_by_conversion(tmp_path):
    path, _ = source_episode(tmp_path / "raw")
    with h5py.File(path, "a") as f:
        del f["vision/cam_head/colors"]
        f.create_dataset("vision/cam_head/colors", (6,), dtype=h5py.vlen_dtype(np.dtype("uint8")))
    with pytest.raises(ValueError, match="RGB/state length mismatch"):
        prepare(tmp_path / "raw", tmp_path / "converted", workers=1, expected_episodes=1)


def test_source_population_is_not_silently_filtered(tmp_path):
    source_episode(tmp_path / "raw")
    with pytest.raises(ValueError, match="Expected 3500 episodes, found 1"):
        prepare(tmp_path / "raw", tmp_path / "converted", workers=1)


def test_depth_alignment_shifts_depth_once_and_preserves_corrected_rgb(tmp_path):
    from uniwave.data.robodojo.prepare_depth import prepare_depth
    raw, _ = source_episode(tmp_path / "raw")
    with h5py.File(raw, "a") as f:
        for camera in CAMERAS.values():
            f.create_dataset(f"vision/{camera}/intrinsic_matrix", data=np.eye(3))
    depth = tmp_path / "old_depth" / raw.relative_to(tmp_path / "raw")
    depth.parent.mkdir(parents=True)
    shutil.copy2(raw, depth)
    with h5py.File(depth, "a") as f:
        del f.attrs["fix_obs_shift_rgb"]
        for label in ("state", "action"):
            for name in list(f[label]):
                data = f[label][name][:]
                del f[label][name]
                f[label].create_dataset(name, data=np.concatenate([data, data[-1:]], axis=0))
        for camera in CAMERAS.values():
            f.create_dataset(f"vision/{camera}/approximate_depths", data=np.broadcast_to(np.arange(8, dtype=np.uint16)[:, None, None], (8, 32, 48)))
    output = tmp_path / "aligned"
    prepare_depth(tmp_path / "raw", tmp_path / "old_depth", output, workers=1, expected_episodes=1)
    result = output / raw.relative_to(tmp_path / "raw")
    with h5py.File(result, "r") as f, h5py.File(raw, "r") as original:
        assert f.attrs["fix_obs_shift_rgb"] == SOURCE_FIX
        np.testing.assert_array_equal(f["action/left_ee_poses"][:], original["action/left_ee_poses"][:])
        for camera in CAMERAS.values():
            np.testing.assert_array_equal(f[f"vision/{camera}/approximate_depths"][:, 0, 0], np.arange(1, 8))
            assert bytes(f[f"vision/{camera}/colors"][0]) == bytes(original[f"vision/{camera}/colors"][0])
    # Passing an already aligned source must not drop another frame.
    second = tmp_path / "aligned_again"
    prepare_depth(tmp_path / "raw", output, second, workers=1, expected_episodes=1)
    with h5py.File(second / raw.relative_to(tmp_path / "raw"), "r") as f:
        np.testing.assert_array_equal(f["vision/cam_head/approximate_depths"][:, 0, 0], np.arange(1, 8))
