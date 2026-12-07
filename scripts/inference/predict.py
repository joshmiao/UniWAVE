"""Predict one recorded observation with a RoboTwin Policy checkpoint."""
import argparse
from pathlib import Path

import numpy as np


def read_observation(path):
    """Load RGB cameras and their aligned EEF state, without pickle objects."""
    with np.load(path, allow_pickle=False) as data:
        cameras = data["cameras"]
        state = data["state"]
        instruction = str(data["instruction"].item())
    if cameras.dtype != np.uint8 or cameras.ndim != 4 or cameras.shape[0] != 3 or cameras.shape[-1] != 3:
        raise ValueError("cameras must be uint8 [3,H,W,3], ordered head, left wrist, right wrist")
    if state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError("state must contain 16 finite EEF values")
    if not instruction.strip():
        raise ValueError("instruction must be a nonempty scalar string")
    for start in (0, 8):
        if not np.isclose(np.linalg.norm(state[start + 3:start + 7]), 1, atol=1e-3):
            raise ValueError("state orientations must be unit wxyz quaternions")
        if not 0 <= state[start + 7] <= 1:
            raise ValueError("state gripper opening must be normalized to [0,1]")
    return cameras, state.astype(np.float32), instruction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Directory containing model.pt and config.yaml")
    parser.add_argument("--input", type=Path, required=True, help="Recorded cameras, state and instruction in NPZ format")
    parser.add_argument("--output", type=Path, required=True, help="Prediction NPZ file")
    parser.add_argument("--model-root", type=Path, help="Directory containing shared Wan model components")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--decoder", choices=("cnn", "rule"), default="cnn")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    cameras, state, instruction = read_observation(args.input)

    import torch
    from uniwave.data.robodojo.dataset import compose_rgb_frames, PROMPT
    from uniwave.inference.loader import load_model, read_config
    from uniwave.training.contracts import pure_method

    config = read_config(args.model / "config.yaml")
    if pure_method(config["model"]) != "policy":
        parser.error("Select a Policy checkpoint; conditional ACWM/IDM examples are in scripts/README.md#inference")
    if int(config["model"].get("memory_frames", 0)):
        parser.error("This single-observation example uses a model without Memory; select a RoboTwin Policy")
    model = load_model(config, args.model / "model.pt", device="cuda",
                       load_text_encoder=True, model_root=args.model_root)
    frames = torch.from_numpy(cameras).permute(0, 3, 1, 2).unsqueeze(1)
    rgb0 = compose_rgb_frames(frames)[:, 0].unsqueeze(0)
    pointmap = bool(config["model"].get("enable_pointmap", False))
    with torch.inference_mode():
        result = model.infer_action(
            input_image=rgb0, proprio=torch.from_numpy(state).unsqueeze(0),
            prompt=[PROMPT.format(task=instruction)], stage="joint",
            action_horizon=32, num_video_frames=9, num_inference_steps=args.steps,
            decoder=args.decoder, return_video=True, return_pointmap=pointmap,
            seed=args.seed,
        )
    arrays = {
        "actions": result["action"][0].detach().float().cpu().numpy(),
        "rgb": result["video_tensor"][0].detach().float().cpu().numpy(),
    }
    if pointmap:
        arrays["pointmap"] = result["pointmap_video"][0].detach().float().cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays, instruction=instruction, seed=args.seed, steps=args.steps)
    print(f"Saved {args.output}: " + ", ".join(f"{name} {value.shape}" for name, value in arrays.items()))


if __name__ == "__main__":
    main()
