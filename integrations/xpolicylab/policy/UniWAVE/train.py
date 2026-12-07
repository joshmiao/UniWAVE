"""Delegate training to UniWAVE with the shared run-directory convention."""
import os
from pathlib import Path
import subprocess
import sys

from XPolicyLab.utils.checkpoint_resolver import build_run_dir_name


def main():
    bench, ckpt, robot, action, seed, _gpu, *overrides = sys.argv[1:]
    config = Path(os.environ["UNIWAVE_TRAIN_CONFIG"]).expanduser().resolve(strict=True)
    root = Path(os.environ["UNIWAVE_ROOT"]).expanduser().resolve(strict=True)
    name = build_run_dir_name(dict(bench_name=bench, ckpt_name=ckpt,
        env_cfg_type=robot, action_type=action, seed=seed))
    output = Path(__file__).resolve().parent / "checkpoints" / name
    processes = int(os.environ["UNIWAVE_TRAIN_PROCESSES"])
    if processes < 1:
        raise ValueError("UNIWAVE_TRAIN_PROCESSES must be positive")
    launch = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", str(processes)]
    if os.environ.get("UNIWAVE_ACCELERATE_CONFIG"):
        launch += ["--config_file", str(Path(os.environ["UNIWAVE_ACCELERATE_CONFIG"]).expanduser().resolve(strict=True))]
    else:
        backend = os.environ.get("UNIWAVE_DISTRIBUTED_BACKEND", "zero1")
        if backend == "zero1":
            accelerate_config = (root / "configs/accelerate/zero1.yaml").resolve(strict=True)
            launch += ["--config_file", str(accelerate_config)]
        elif backend == "ddp" and processes > 1:
            launch += ["--multi_gpu"]
        else:
            raise ValueError("Use zero1 or explicit multi-process ddp for UNIWAVE_DISTRIBUTED_BACKEND")
    subprocess.run([*launch, str(root / "scripts/training/train.py"),
        "--config-path", str(config.parent), "--config-name", config.stem,
        f"output_dir={output}", f"seed={int(seed)}", *overrides], check=True, cwd=root)


if __name__ == "__main__":
    main()
