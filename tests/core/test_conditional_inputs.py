"""Pixel and latent conditions must describe one consistent initial state."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from uniwave.models.model import UniWAVE


def _model():
    model = UniWAVE.__new__(UniWAVE)
    torch.nn.Module.__init__(model)
    model.dit = torch.nn.Linear(1, 1)
    model.vae = SimpleNamespace(z_dim=4, decode=lambda value, device: value)
    model.stage = "joint"
    model.inference_stage = "acwm"
    model.action_video_freq_ratio = 4
    model.action_keyframe_stride = 1
    model.renderer_config = {}
    model._encode = lambda video: video[:, :1, ::4, ::16, ::16].expand(-1, 4, -1, -1, -1).clone()
    model._context = lambda **kwargs: (torch.zeros(1, 2, 4), torch.ones(1, 2, dtype=torch.bool))
    model.infer_latents = Mock(side_effect=lambda **kwargs: {
        "action_image_latents": kwargs["condition_action_latents"],
        "video_latents": kwargs["condition_video_latents"],
    })
    return model


def _run(model, **conditions):
    codec = SimpleNamespace(height=32, width=32, pack_size=4)
    with patch("uniwave.representation.action_codec_factory.make_action_codec", return_value=codec):
        return model.infer_action(input_image=torch.zeros(1, 3, 32, 32),
                                  initial_action_image=torch.zeros(1, 3, 32, 32),
                                  return_action_pixels_only=True, **conditions)


def test_acwm_accepts_matching_pixel_and_latent_conditions_without_modification():
    video = torch.zeros(1, 3, 9, 32, 32)
    video[:, :, 1:] = 0.5
    model = _model()
    _run(model, action_video=video)
    torch.testing.assert_close(model.infer_latents.call_args.kwargs["condition_action_latents"], model._encode(video))
    latent = model._encode(video)
    _run(model, action_image_latents=latent)
    assert model.infer_latents.call_args.kwargs["condition_action_latents"] is latent


def test_acwm_rejects_ambiguous_conditions():
    with pytest.raises(ValueError, match="not both"):
        _run(_model(), action_video=torch.zeros(1, 3, 9, 32, 32),
             action_image_latents=torch.zeros(1, 4, 3, 2, 2))


@pytest.mark.parametrize("kind", ["pixel", "latent"])
@pytest.mark.parametrize("fault", ["anchor", "shape", "nonfinite"])
def test_acwm_rejects_invalid_full_condition(kind, fault):
    value = torch.zeros((1, 3, 9, 32, 32) if kind == "pixel" else (1, 4, 3, 2, 2))
    if fault == "anchor":
        value[:, :, 0] = 1
    elif fault == "shape":
        value = value[:, :, :1]
    else:
        value[:, :, -1] = float("nan")
    model = _model()
    with pytest.raises(ValueError, match="A0|finite full"):
        _run(model, **{("action_video" if kind == "pixel" else "action_image_latents"): value})
    model.infer_latents.assert_not_called()
