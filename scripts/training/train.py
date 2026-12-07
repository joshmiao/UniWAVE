"""Train a pure UniWAVE method from an explicitly selected Hydra recipe."""
import sys
import hydra
from omegaconf import DictConfig


@hydra.main(config_path="../../configs", config_name=None, version_base="1.3")
def main(cfg: DictConfig):
    from uniwave.training.trainer import run_training
    run_training(cfg)


if __name__ == "__main__":
    if not any(a == "--config-name" or a.startswith("--config-name=") or a == "-cn" for a in sys.argv[1:]) and not any(a in ("-h", "--help", "--hydra-help", "--version") for a in sys.argv[1:]):
        raise SystemExit("Usage: train.py --config-path CONFIG_DIR --config-name CONFIG_NAME [overrides]")
    main()
