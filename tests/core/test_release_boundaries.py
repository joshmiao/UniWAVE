"""CPU checks for public naming, immutable assets and scientific boundaries."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from omegaconf import OmegaConf

from uniwave.assets import acquire_asset, resolve_asset_references
from uniwave.inference.loader import FACTORY_IMPORT_PATHS, _legacy_factory_target
from uniwave.models.campaign_model import CampaignDecoderAuxUniWAVE, CampaignPointMapDecoderAuxUniWAVE
from uniwave.models.sequence import OBSERVED_PREFIX_ATTENTION
from uniwave.training.contracts import pure_method
from uniwave.training.checkpoints import read_completed_state, COMPLETE
from fastwam.models.wan22.wan_video_dit import WanVideoDiT


class FakeVAE(nn.Module):
    z_dim = 4
    temporal_downsample_factor = 4
    upsampling_factor = 16


class ReleaseBoundaryTests(unittest.TestCase):
    def test_pure_idm_is_identified_by_updates_and_not_joint_constructor(self):
        config = {"stage": "joint", "training_regime": "mixed", "training_schedule": {
            "schema": "uniwave-acwm-prefix-four-branch-quota-v2", "prefix_updates": 0,
            "total_updates": 100, "probabilities": [0, 0, 0, 1]}}
        before = deepcopy(config)
        self.assertEqual(pure_method(config), "idm")
        self.assertEqual(pure_method(OmegaConf.create(config)), "idm")
        self.assertEqual(config, before)
        config["training_schedule"]["prefix_updates"] = 5
        with self.assertRaisesRegex(ValueError, "one pure objective"):
            pure_method(config)

    def test_inactive_idm_metadata_does_not_reclassify_acwm(self):
        model = {"training_regime": "mixed", "mode_probabilities": [0, 1, 0],
                 "idm_condition_noise_contract": "idm_future_rgb_75clean_25uniform_sigma0p1_v1"}
        self.assertEqual(pure_method(model), "acwm")
        model["mode_probabilities"] = [0, 0, 1]
        with self.assertRaisesRegex(ValueError, "clean RGB"):
            pure_method(model)

    def test_public_factories_map_to_unchanged_serialized_identities(self):
        for legacy, public in FACTORY_IMPORT_PATHS.items():
            self.assertTrue(public.startswith("uniwave.models."))
            self.assertNotIn("UniWAVEV2", public)
            self.assertEqual(_legacy_factory_target(public), legacy)
            self.assertEqual(_legacy_factory_target(legacy), legacy)

    def test_native_checkpoint_contract_accepts_new_factory_and_rejects_science_changes(self):
        from uniwave.inference.loader import validate_native
        dit = WanVideoDiT(hidden_dim=24, in_dim=4, ffn_dim=48, out_dim=4,
            text_dim=16, freq_dim=16, eps=1e-6, patch_size=(1, 2, 2),
            num_heads=2, attn_head_dim=12, num_layers=1,
            has_image_input=False, seperated_timestep=True, action_conditioned=False)
        model = CampaignDecoderAuxUniWAVE(dit, FakeVAE(), action_decoder=nn.Linear(1, 1),
                                          attention_contract=OBSERVED_PREFIX_ATTENTION)
        with patch("torch.save") as save:
            model.save_checkpoint("unused.pt", step=7)
            payload = save.call_args.args[0]
        config = {"model": {"_target_": "uniwave.models.campaign_model.CampaignDecoderAuxUniWAVE.from_wan22_pretrained",
            "stage": "joint", "action_decoder": {}, "renderer_config": model.renderer_config,
            "attention_contract": OBSERVED_PREFIX_ATTENTION},
            "data": {"train": {"horizon": 32}}}
        self.assertEqual(validate_native(config, payload)[1]["latent_frames"], 3)
        legacy = deepcopy(config)
        legacy["model"]["_target_"] = _legacy_factory_target(config["model"]["_target_"])
        validate_native(legacy, payload)
        changed = deepcopy(config)
        changed["model"]["decoder_loss_weight"] = 0.5
        with self.assertRaisesRegex(ValueError, "auxiliary objective"):
            validate_native(changed, payload)
        changed = deepcopy(config)
        changed["model"]["attention_contract"] = None
        with self.assertRaisesRegex(ValueError, "attention contract"):
            validate_native(changed, payload)

    def test_asset_relocation_only_changes_explicit_references(self):
        config = {"assets": {"root": "../../..", "model_root": "asset://components"},
                  "model": {"schema": "uniwave-v2-native", "sha256": "a" * 64,
                            "mode_prompt_cache": {"directory": "asset://text/generic"}}}
        original = deepcopy(config)
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "models/robodojo/policy"
            moved = resolve_asset_references(config, config_directory=base)
            self.assertEqual(moved["assets"]["model_root"], str(Path(directory) / "components"))
            self.assertEqual(moved["model"]["sha256"], "a" * 64)
            self.assertEqual(moved["model"]["schema"], "uniwave-v2-native")
            config["model"]["bad"] = "asset://../outside"
            with self.assertRaisesRegex(ValueError, "escapes"):
                resolve_asset_references(config, config_directory=base)
        self.assertEqual({k: v for k, v in config["model"].items() if k != "bad"}, original["model"])

    def test_shared_asset_dependencies_verify_hashes_and_reject_cycles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "shared").write_bytes(b"shared")
            (root / "model").write_bytes(b"weights")
            def file(name, content):
                return {"path": name, "sha256": hashlib.sha256(content).hexdigest()}
            manifest = {"schema": "uniwave-assets-v1", "assets": {
                "shared": {"files": [file("shared", b"shared")]},
                "policy": {"requires": ["shared"], "files": [file("model", b"weights")]}}}
            self.assertEqual(len(acquire_asset(manifest, "policy", root, verify_only=True)), 2)
            (root / "shared").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "differs"):
                acquire_asset(manifest, "policy", root, verify_only=True)
            manifest["assets"]["shared"]["requires"] = ["policy"]
            with self.assertRaisesRegex(ValueError, "cycle"):
                acquire_asset(manifest, "policy", root, verify_only=True)

    def test_full_resume_marker_requires_optimizer_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = {"schema_version": 2, "global_step": 7}
            raw = json.dumps(payload).encode()
            (root / "trainer_state.json").write_bytes(raw)
            marker = {"schema_version": 2, "global_step": 7,
                      "trainer_state_sha256": hashlib.sha256(raw).hexdigest(),
                      "payload_manifest": [{"path": "optimizer.pt", "size": 3}]}
            (root / COMPLETE).write_text(json.dumps(marker))
            with self.assertRaises(FileNotFoundError):
                read_completed_state(root)
            (root / "optimizer.pt").write_bytes(b"abc")
            self.assertEqual(read_completed_state(root)["global_step"], 7)
            (root / "optimizer.pt").write_bytes(b"broken")
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                read_completed_state(root)

    def test_hub_credentials_route_only_through_exact_huggingface_host(self):
        from uniwave.assets import _huggingface_location, _download_verified
        self.assertIsNone(_huggingface_location("https://huggingface.co.example.org/a/b/resolve/main/model.pt"))
        self.assertEqual(_huggingface_location("https://huggingface.co/owner/repo/resolve/abc123/models/model.pt"),
                         ("owner/repo", "abc123", "models/model.pt"))
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "model.pt"
            def fake_download(**kwargs):
                self.assertEqual(kwargs["endpoint"], "https://huggingface.co")
                self.assertNotIn("token", kwargs)  # the Hub library handles standard login
                path = Path(kwargs["local_dir"]) / "model.pt"
                path.write_bytes(b"model")
                return str(path)
            with patch("huggingface_hub.hf_hub_download", side_effect=fake_download) as hub, \
                 patch("uniwave.assets.urlopen") as raw_http:
                _download_verified({"url": "https://huggingface.co/owner/repo/resolve/abc123/model.pt",
                                    "sha256": hashlib.sha256(b"model").hexdigest()}, target)
                self.assertEqual(hub.call_count, 1)
                raw_http.assert_not_called()
                self.assertEqual(target.read_bytes(), b"model")

    def test_observed_prefix_dispatch_matches_native_all_modes_and_pointmaps(self):
        from uniwave.inference.profiles.default import install_inference_dispatch
        torch.set_num_threads(1)
        for pm in (False, True):
            for memory in (0, 2):
                torch.manual_seed(17)
                dit = WanVideoDiT(hidden_dim=24, in_dim=4, ffn_dim=48, out_dim=4,
                    text_dim=16, freq_dim=16, eps=1e-6, patch_size=(1, 2, 2),
                    num_heads=2, attn_head_dim=12, num_layers=2,
                    has_image_input=False, seperated_timestep=True, action_conditioned=False)
                options = dict(action_decoder=nn.Linear(1, 1), memory_frames=memory,
                               framewise_adaln=True, attention_contract=OBSERVED_PREFIX_ATTENTION)
                if pm:
                    options.update(enable_pointmap=True, pointmap_contract={"schema": "cpu-test"}, pointmap_vae_sha256="0" * 64)
                factory = CampaignPointMapDecoderAuxUniWAVE if pm else CampaignDecoderAuxUniWAVE
                model = factory(dit, FakeVAE(), **options).eval()
                samples, expected = [], []
                for stage in ("joint", "acwm", "idm"):
                    args = dict(condition_video_latents=torch.randn(1, 4, 3 if stage == "idm" else 1, 4, 4),
                        condition_action_latents=torch.randn(1, 4, 3 if stage == "acwm" else 1, 4, 4),
                        context=torch.randn(1, 3, 16), context_mask=torch.tensor([[True, True, False]]),
                        num_latent_frames=3, num_inference_steps=2, seed=19, stage=stage)
                    if memory:
                        args.update(memory_video_latents=torch.randn(1, 4, 2, 4, 4),
                            memory_valid=torch.tensor([[True, False]]), memory_source_ticks=torch.tensor([[0, 0]]),
                            window_control_tick=torch.tensor([0]))
                    samples.append(args)
                    expected.append(model.infer_latents(**args))
                install_inference_dispatch(model)
                self.assertTrue(model._inference_dispatch_installed)
                for args, reference in zip(samples, expected):
                    result = model.infer_latents(**args)
                    for key in reference:
                        torch.testing.assert_close(result[key], reference[key], atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
