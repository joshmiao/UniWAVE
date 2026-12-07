"""Online RoboTwin views using the exact training composition functions."""

import numpy as np
import torch
from uniwave.data.robodojo.dataset import compose_rgb_frames, PROMPT
from uniwave.evaluation.robotwin.errors import PolicyActionError

SIM_CAMERAS = ("head_camera", "left_camera", "right_camera")


def rgb_frame(observation):
    views = []
    for name in SIM_CAMERAS:
        value = np.asarray(observation["observation"][name]["rgb"])
        if value.dtype != np.uint8 or value.shape != (240, 320, 3):
            raise ValueError("Expected native240x320 uint8 RGB " + name)
        views.append(torch.from_numpy(value.copy()).permute(2, 0, 1).unsqueeze(0))
    # Evaluation identity color: train augmentation changes pixels only, not range/order.
    return compose_rgb_frames(torch.stack(views))[:, 0]


class OnlinePredictor:
    def __init__(self, policy, seed=42):
        if getattr(policy.model, "memory_frames", 0):
            raise ValueError("Native RoboTwin adapter requires its zero-Memory checkpoint")
        self.policy = policy
        self.seed = int(seed)

    @classmethod
    def from_config(
        cls,
        config,
        checkpoint,
        *,
        decoder,
        decoder_checkpoint=None,
        steps=10,
        seed=42,
        device="cuda",
        inference_mode=None,
    ):
        from uniwave.inference.deploy import UniWAVEPolicy

        return cls(
            UniWAVEPolicy.from_config(
                config,
                checkpoint,
                decoder=decoder,
                decoder_checkpoint=decoder_checkpoint,
                num_inference_steps=steps,
                replan_steps=32,
                device=device,
                inference_mode=inference_mode,
            ),
            seed,
        )

    def reset(self):
        # Zero-Memory inference is stateless; every replan recreates its fixed RNG.
        return None

    def __call__(self, *, observation, state, instruction):
        return self.predict_batch(
            [observation],
            [state],
            [instruction],
            [torch.Generator(device="cpu").manual_seed(self.seed)],
        )[0]

    def predict_batch(self, observations, states, instructions, generators, *,
                      future_video=None, future_video_latents=None):
        if not observations or not (
            len(observations) == len(states) == len(instructions) == len(generators)
        ):
            raise ValueError("One state/instruction/episode RNG per request")
        # PM predict_all_v1 remains a predicted target, never an online condition.
        with torch.inference_mode():
            try:
                result = self.policy.model.infer_action(
                    input_image=torch.stack([rgb_frame(o) for o in observations]),
                    proprio=torch.from_numpy(np.stack(states)),
                    prompt=[PROMPT.format(task=i) for i in instructions],
                    action_horizon=32,
                    num_video_frames=9,
                    num_inference_steps=self.policy.num_inference_steps,
                    decoder=self.policy.decoder,
                    noise_generators=generators,
                    return_video=False,
                    **self.policy.inference_arguments(future_video=future_video, future_video_latents=future_video_latents),
                )
            except ValueError as error:
                if str(error) == "invalid action glyph: absent/nonfinite/degenerate markers":
                    raise PolicyActionError(str(error)) from error
                raise
        if not isinstance(result, dict) or not isinstance(
            result.get("action"), torch.Tensor
        ):
            raise PolicyActionError("infer_action must return action Tensor mapping")
        actions = result["action"].detach().float().cpu().numpy()
        if actions.shape != (len(observations), 32, 16):
            raise PolicyActionError("Expected Bx32x16 physical targets")
        from uniwave.evaluation.robotwin.eef_policy import EEFPolicy
        for chunk in actions:
            try:EEFPolicy.validate_chunk(chunk)
            except ValueError as error:raise PolicyActionError(str(error)) from error
        return actions

    def predict_batch_isolated(self,observations,states,instructions,generators):
        """One denoising pass with per-member decoder errors; no rejection resampling."""
        from uniwave.evaluation.robotwin.errors import generated_action_error
        from uniwave.evaluation.robotwin.eef_policy import EEFPolicy
        if not observations or not (len(observations)==len(states)==len(instructions)==len(generators)):
            raise ValueError('One state/instruction/RNG per request required')
        with torch.inference_mode():
            output=self.policy.model.infer_action_batch_isolated(
                input_image=torch.stack([rgb_frame(o) for o in observations]),
                proprio=torch.from_numpy(np.stack(states)),prompt=[PROMPT.format(task=i) for i in instructions],
                action_horizon=32,num_video_frames=9,num_inference_steps=self.policy.num_inference_steps,
                decoder=self.policy.decoder,noise_generators=generators,return_video=False,
                **self.policy.inference_arguments())
        chunks=[]
        for result,error in zip(output['results'],output['errors'],strict=True):
            if error is not None:
                kind=PolicyActionError if generated_action_error(error) else RuntimeError
                chunks.append(kind(f"{error.get('phase')}: {error.get('error_type')}: {error.get('message')}"))
                continue
            try:
                value=result['action'].detach().float().cpu().numpy()
                if value.shape!=(1,32,16):raise ValueError('Expected singleton32x16 physical targets')
                EEFPolicy.validate_chunk(value[0]);chunks.append(value[0])
            except (ValueError,TypeError,KeyError,AttributeError) as error:
                chunks.append(PolicyActionError(str(error)))
        return chunks
