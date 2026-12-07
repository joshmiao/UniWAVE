"""Runtime defaults reflect the pure objective without changing native metadata."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from uniwave.inference.loader import load_model, FACTORY_IMPORT_PATHS, CAMPAIGN_TARGET
from uniwave.models.campaign_model import CampaignDecoderAuxUniWAVE
from fastwam.models.wan22.wan_video_dit import WanVideoDiT


@pytest.mark.parametrize("method,probabilities,stage", [
    ("policy", [1, 0, 0], "joint"), ("acwm", [0, 1, 0], "acwm"), ("idm", [0, 0, 1], "idm")])
def test_loader_preserves_native_stage_and_sets_pure_inference_default(method, probabilities, stage):
    model = nn.Linear(1, 1)
    model.stage = "joint"
    model.load_checkpoint = Mock()
    config = {"model": {"_target_": FACTORY_IMPORT_PATHS[CAMPAIGN_TARGET], "stage": "joint",
                         "training_regime": "mixed", "mode_probabilities": probabilities}}
    factory = Mock(return_value=model)
    module = SimpleNamespace(CampaignDecoderAuxUniWAVE=SimpleNamespace(from_wan22_pretrained=factory))
    with patch("uniwave.assets.configure_model_assets"), patch("torch.load", return_value={}), \
         patch("uniwave.inference.loader.validate_native", return_value=(None, {})), \
         patch("uniwave.inference.profiles.install_model_inference"), \
         patch("uniwave.inference.text_cache.install_default_text_cache"), \
         patch("uniwave.inference.loader.importlib.import_module", return_value=module):
        result = load_model(config, "weights.pt", device="cpu")
    assert result.inference_stage == stage
    assert result.stage == factory.call_args.kwargs["stage"] == config["model"]["stage"] == "joint"


@pytest.mark.parametrize("method", ["acwm", "idm"])
def test_campaign_default_equals_explicit_stage_and_allows_override(method):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    dit = WanVideoDiT(hidden_dim=24, in_dim=4, ffn_dim=48, out_dim=4,
                     text_dim=16, freq_dim=16, eps=1e-6, patch_size=(1, 2, 2),
                     num_heads=2, attn_head_dim=12, num_layers=1,
                     has_image_input=False, seperated_timestep=True, action_conditioned=False)
    vae = nn.Module()
    vae.z_dim = 4
    vae.temporal_downsample_factor = 4
    vae.upsampling_factor = 16
    model = CampaignDecoderAuxUniWAVE(dit, vae, action_decoder=nn.Linear(1, 1))
    model.inference_stage = method
    rgb, action = torch.randn(1, 4, 3, 4, 4), torch.randn(1, 4, 3, 4, 4)
    arguments = dict(condition_video_latents=rgb if method == "idm" else rgb[:, :, :1],
                     condition_action_latents=action if method == "acwm" else action[:, :, :1],
                     context=torch.randn(1, 3, 16), context_mask=torch.ones(1, 3, dtype=torch.bool),
                     num_latent_frames=3, num_inference_steps=1, seed=73)
    implicit = model.infer_latents(**arguments)
    explicit = model.infer_latents(**arguments, stage=method)
    for key in explicit:
        torch.testing.assert_close(implicit[key], explicit[key], rtol=0, atol=0)
    override = model.infer_latents(**dict(arguments, condition_video_latents=rgb[:, :, :1],
                                         condition_action_latents=action[:, :, :1]), stage="joint")
    assert override["video_latents"].shape == rgb.shape
    assert model.stage == "joint"
