"""Validate and link a prepared dataset without relabeling joint trajectories."""
import argparse
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--format", choices=("robodojo-v3", "lerobot-v21"), required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset_root.expanduser().resolve(strict=True)
    if args.format == "robodojo-v3":
        from uniwave.data.robodojo.dataset import read_metadata
        info, episodes, tasks, issues, _ = read_metadata(root)
        if issues:
            raise ValueError(f"Camera timestamps violate the EEF dataset contract: {issues[:3]}")
        if not episodes or not tasks:
            raise ValueError("Prepared dataset must contain episodes and task instructions")
        count, frames = info["total_episodes"], info["total_frames"]
    else:
        from uniwave.data.robotwin.robotwin_streams import create_identity
        with tempfile.TemporaryDirectory(prefix="uniwave-data-check-") as temporary:
            identity = create_identity(root, Path(temporary) / "identity.json", "rgb")
        count, frames = identity["declared_total_episodes"], identity["declared_total_frames"]
    destination = args.destination.expanduser().absolute()
    if destination.exists() or destination.is_symlink():
        if destination.resolve() != root:
            raise FileExistsError(f"Refusing to replace {destination}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(root, target_is_directory=True)
    print(f"Validated {count} episodes, {frames} frames: {destination}")


if __name__ == "__main__":
    main()
