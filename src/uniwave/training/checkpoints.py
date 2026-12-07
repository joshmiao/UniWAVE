"""Small filesystem helpers shared by the trainer and stage launcher."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat

EPOCH_SCHEMA = "uniwave-epoch-checkpoint-v1"

STEP = re.compile(r"step_([0-9]{6,})")
COMPLETE = "_FASTWAM_STATE_COMPLETE.json"


def owned_path(path: str | Path) -> Path:
    result = Path(path).expanduser().absolute()
    if result == Path(result.anchor):
        raise ValueError("An artifact path cannot be the filesystem root")
    configured_root = os.environ.get("UNIWAVE_ARTIFACT_ROOT")
    if configured_root and not result.resolve().is_relative_to(Path(configured_root).expanduser().resolve()):
        raise ValueError(f"Artifact path escapes UNIWAVE_ARTIFACT_ROOT: {result}")
    return result


def regular(path: Path, *, directory: bool = False):
    mode = path.lstat().st_mode
    valid = stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)
    if stat.S_ISLNK(mode) or not valid:
        raise RuntimeError(f"Expected a real {'directory' if directory else 'file'}: {path}")


def read_completed_state(path: Path) -> dict:
    """Cheap preflight; the inherited Trainer additionally checks all RNG/DS state."""
    regular(path, directory=True)
    regular(path / "trainer_state.json")
    regular(path / COMPLETE)
    encoded = (path / "trainer_state.json").read_bytes()
    payload = json.loads(encoded)
    marker = json.loads((path / COMPLETE).read_text())
    if payload.get("schema_version") != 2 or marker.get("schema_version") != 2:
        raise RuntimeError(f"Unsupported trainer state schema: {path}")
    if marker.get("trainer_state_sha256") != hashlib.sha256(encoded).hexdigest():
        raise RuntimeError(f"Incomplete or corrupt trainer metadata: {path}")
    if marker.get("global_step") != payload.get("global_step"):
        raise RuntimeError(f"Step mismatch in completed state: {path}")
    manifest = marker.get("payload_manifest")
    if not isinstance(manifest, list) or not manifest:
        raise RuntimeError(f"Missing optimizer/scheduler/RNG payload manifest: {path}")
    for item in manifest:
        if not isinstance(item, dict) or set(item) != {"path", "size"}:
            raise RuntimeError(f"Invalid payload manifest: {path}")
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"Invalid checkpoint manifest path: {relative}")
        target = path / relative
        regular(target)
        if target.stat().st_size != item["size"]:
            raise RuntimeError(f"Checkpoint payload size mismatch: {target}")
    return payload


def state_root(output_dir: str | Path, config=None, *, strict=False) -> Path:
    """Resolve this run's layout; historical readers do not get native FS gates."""
    from fastwam.utils.checkpoint_paths import training_state_root, training_state_subdir, validate_native_layout
    from omegaconf import OmegaConf
    output = owned_path(output_dir) if strict else Path(output_dir).absolute()
    stored = None
    path = output / 'config.yaml'
    if os.path.lexists(path):
        if strict:
            regular(path)
        stored = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        if not isinstance(stored, dict):
            raise ValueError(f'Training configuration must be a mapping: {path}')
    for value in (config, stored):
        if value is None:
            continue
        training_state_subdir(value)
        declared = value.get('output_dir')
        if strict and declared is not None and Path(str(declared)).resolve() != output.resolve():
            raise ValueError(f'Training configuration belongs to another output: {declared} != {output}')
    if strict and config is not None and stored is not None and training_state_subdir(config) != training_state_subdir(stored):
        raise ValueError('Bound and persisted training-state layouts differ')
    selected = config if config is not None else stored
    return validate_native_layout(output, selected) if strict else training_state_root(output, selected)


def latest_state(output_dir: str | Path, config=None, *, strict=True) -> Path | None:
    root = state_root(output_dir, config, strict=strict)
    if not root.exists():
        return None
    regular(root, directory=True)
    candidates = sorted(
        (p for p in root.iterdir() if STEP.fullmatch(p.name)),
        key=lambda p: int(p.name.split("_")[1]), reverse=True,
    )
    if not candidates:
        return None
    # Never silently fall back past a corrupt published state.
    payload = read_completed_state(candidates[0])
    if strict:
        from fastwam.utils.checkpoint_paths import training_state_subdir
        if training_state_subdir(payload) != root.name:
            raise ValueError('Native state metadata layout differs from selected directory')
    return candidates[0]


def completed_weights(output_dir: str | Path, config=None) -> Path:
    state = latest_state(output_dir, config, strict=False)
    if state is None:
        raise RuntimeError(f"Previous stage has no complete training state: {output_dir}")
    payload = read_completed_state(state)
    if payload["global_step"] != payload["max_steps"]:
        raise RuntimeError(f"Previous stage is unfinished: {state}")
    weight = state.parent.parent / "weights" / f"{state.name}.pt"
    regular(weight)
    if not weight.stat().st_size:
        raise RuntimeError(f"Empty stage weights: {weight}")
    return weight


def epoch_evaluation_kinds(epoch: int, stage: str, *, open_every: int,
                           closed_every: int, final_epoch: int | None = None) -> list[str]:
    """Stage-local schedules; the final stage weight can share its open-loop task."""
    for name, value in (("epoch", epoch), ("open_every", open_every),
                        ("closed_every", closed_every)):
        if type(value) is not int or value < (0 if name == "epoch" else 1):
            raise ValueError(f"{name} must be a {'nonnegative' if name == 'epoch' else 'positive'} integer")
    if stage not in {"joint", "policy", "acwm", "idm"}:
        raise ValueError(f"Unsupported evaluation stage: {stage}")
    if final_epoch is not None and (type(final_epoch) is not int or final_epoch < 1):
        raise ValueError("final_epoch must be a positive integer or null")
    if epoch == 0:
        return []
    kinds = ["open_loop"] if epoch % open_every == 0 or epoch == final_epoch else []
    if stage in {"joint", "policy"} and epoch % closed_every == 0:
        kinds.append("closed_loop")
    return kinds


def _sync_directory(path: Path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_small_file(path: Path, raw: bytes):
    """Resume an interrupted private publication; never replace published bytes."""
    if os.path.lexists(path):
        regular(path)
        if path.read_bytes() != raw:
            raise RuntimeError(f"Retained checkpoint metadata changed: {path}")
        return
    temporary = path.with_name(f".{path.name}.incomplete")
    if os.path.lexists(temporary):
        regular(temporary)
    fd = os.open(temporary, os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def retain_epoch_checkpoint(output_dir: str | Path, state: Path, *, steps_per_epoch: int,
                            evaluation_kinds: list[str], stage_name: str, config=None) -> Path:
    """Publish the existing milestones.py epoch contract before rolling retention.

    The training output lock is the sole writer lock. Evaluation only reads the
    final directory; its immutable receipt declares pending tasks, while their
    execution status remains in the existing milestones queue.
    """
    output = owned_path(output_dir)
    root = output / "checkpoints"
    state = Path(state)
    selected_root = state_root(output, config)
    for directory in (output, root, root / "weights", selected_root):
        regular(directory, directory=True)
    if state.parent != selected_root or not STEP.fullmatch(state.name):
        raise ValueError("Epoch publication requires this output's completed state")
    payload = read_completed_state(state)
    step, epoch = payload["global_step"], payload.get("epoch")
    if (type(steps_per_epoch) is not int or steps_per_epoch < 1
            or type(epoch) is not int or epoch < 1 or payload.get("batch_in_epoch") != 0
            or type(step) is not int or step != epoch * steps_per_epoch
            or state.name != f"step_{step:06d}"):
        raise ValueError("Epoch publication must be at an exact completed dataloader boundary")
    if (not evaluation_kinds or evaluation_kinds != sorted(set(evaluation_kinds), reverse=True)
            or not set(evaluation_kinds) <= {"open_loop", "closed_loop"}):
        raise ValueError("Expected unique ordered open_loop/closed_loop requests")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", stage_name):
        raise ValueError("Invalid training stage ID")
    training_sha = payload.get("training_config_sha256", "")
    if not re.fullmatch(r"[a-f0-9]{64}", str(training_sha)):
        raise ValueError("Completed state must bind its training configuration")
    weight = root / "weights" / f"{state.name}.pt"
    regular(weight)
    stat_value = weight.stat()
    if stat_value.st_size < 1:
        raise ValueError("Cannot retain empty weights")
    identity = dict(device=stat_value.st_dev, inode=stat_value.st_ino,
                    size=stat_value.st_size, mtime_ns=stat_value.st_mtime_ns)
    complete_bytes = (state / COMPLETE).read_bytes()
    trainer_bytes = (state / "trainer_state.json").read_bytes()
    expected = dict(schema=EPOCH_SCHEMA, global_step=step, epoch=epoch,
                    steps_per_epoch=steps_per_epoch, source_output_dir=str(output),
                    source_weights_path=str(weight), source_state_path=str(state),
                    training_config_sha256=training_sha,
                    state_complete_sha256=hashlib.sha256(complete_bytes).hexdigest(),
                    weights_bytes=stat_value.st_size, weights_identity=identity,
                    stage_name=stage_name, evaluation_kinds=evaluation_kinds,
                    queue_status="PENDING_EVALUATION")
    epochs = root / "epochs"
    epochs.mkdir(exist_ok=True)
    regular(epochs, directory=True)
    _sync_directory(root)
    target = epochs / state.name

    def validate_published():
        regular(target, directory=True)
        for name in ("weights.pt", "config.yaml", "receipt.json", "trainer_state.json", COMPLETE):
            regular(target / name)
        receipt = json.loads((target / "receipt.json").read_text())
        actual = dict(receipt)
        actual.pop("config_sha256", None)
        # st_dev identifies this mount; it can change after container migration.
        recorded_identity = actual.get("weights_identity", {})
        if (set(recorded_identity) == set(identity)
                and type(recorded_identity.get("device")) is int
                and recorded_identity["device"] >= 0):
            actual["weights_identity"] = dict(recorded_identity, device=identity["device"])
        if (actual != expected or not os.path.samefile(weight, target / "weights.pt")
                or receipt.get("config_sha256") != hashlib.sha256((target / "config.yaml").read_bytes()).hexdigest()
                or (target / "trainer_state.json").read_bytes() != trainer_bytes
                or (target / COMPLETE).read_bytes() != complete_bytes):
            raise RuntimeError(f"Published epoch checkpoint changed: {target}")
        _sync_directory(epochs)

    if os.path.lexists(target):
        validate_published()
        return target
    pending = epochs / f".{state.name}.incomplete"
    pending.mkdir(exist_ok=True)
    regular(pending, directory=True)
    pinned = pending / "weights.pt"
    if os.path.lexists(pinned):
        regular(pinned)
        if not os.path.samefile(weight, pinned):
            raise RuntimeError(f"Incomplete epoch pin identifies different weights: {pinned}")
    else:
        os.link(weight, pinned)
    config = output / "config.yaml"
    regular(config)
    config_bytes = config.read_bytes()
    _publish_small_file(pending / "config.yaml", config_bytes)
    _publish_small_file(pending / "trainer_state.json", trainer_bytes)
    _publish_small_file(pending / COMPLETE, complete_bytes)
    receipt = dict(expected, config_sha256=hashlib.sha256(config_bytes).hexdigest())
    _publish_small_file(pending / "receipt.json", (json.dumps(receipt, indent=2) + "\n").encode())
    _sync_directory(pending)
    # The training output is exclusively locked; no competing supported writer
    # can publish this stage/step. Completed directories are never replaced.
    if os.path.lexists(target):
        raise FileExistsError(target)
    os.rename(pending, target)
    _sync_directory(epochs)
    validate_published()
    return target
