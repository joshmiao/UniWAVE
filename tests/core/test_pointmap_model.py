"""CPU contracts for a third stream, using real tiny Wan attention blocks."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn

from fastwam.models.wan22.wan_video_dit import WanVideoDiT
from uniwave.models.model import UniWAVE
from uniwave.models.pointmap_model import PointMapUniWAVE
from uniwave.models.pointmap_sequence import PointMapSequenceLayout, interleave_pointmap, deinterleave_pointmap


CONTRACT = {"schema": "pointmap-cpu-fixture-v1", "coordinate_frame": "opencv_camera_xyz_m"}


class FakeVAE(nn.Module):
    z_dim = 4
    temporal_downsample_factor = 4
    upsampling_factor = 16

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))


def make_model(stage="joint", *, enabled=True, original=False, **kwargs):
    torch.manual_seed(17)
    dit = WanVideoDiT(hidden_dim=24, in_dim=4, ffn_dim=48, out_dim=4,
                      text_dim=16, freq_dim=16, eps=1e-6, patch_size=(1, 2, 2),
                      num_heads=2, attn_head_dim=12, num_layers=3, has_image_input=False,
                      seperated_timestep=True, action_conditioned=False)
    if original:
        return UniWAVE(dit, FakeVAE(), stage=stage, **kwargs)
    kwargs.setdefault("pointmap_contract", CONTRACT)
    kwargs.setdefault("pointmap_vae_sha256", "0" * 64)
    return PointMapUniWAVE(dit, FakeVAE(), stage=stage, enable_pointmap=enabled, **kwargs)


def sample():
    return {"video_latents": torch.randn(2, 4, 3, 4, 4),
            "action_image_latents": torch.randn(2, 4, 3, 4, 4),
            "pointmap_latents": torch.randn(2, 4, 3, 4, 4),
            "context": torch.randn(2, 3, 16), "context_mask": torch.ones(2, 3, dtype=torch.bool),
            "action_is_pad": torch.zeros(2, 32, dtype=torch.bool),
            "image_is_pad": torch.zeros(2, 9, dtype=torch.bool)}


def checkpoint_payload(model, **kwargs):
    with patch("torch.save") as saved:
        model.save_checkpoint("unused.pt", **kwargs)
    return deepcopy(saved.call_args.args[0])


class PointMapTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_triplet_roundtrip_and_semantic_positions(self):
        streams = [torch.randn(2, 4, 3, 4, 4) for _ in range(3)]
        for expected, actual in zip(streams, deinterleave_pointmap(interleave_pointmap(*streams))):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        layout = PointMapSequenceLayout(3)
        self.assertEqual(layout.time_indices().tolist(), [0, 0, 0, 1, 1, 1, 2, 2, 2])
        self.assertEqual(layout.attention_mask(120).shape, (1080, 1080))

    def test_p0_is_noisy_and_all_pointmaps_are_targets_in_every_stage(self):
        expected = {"joint": [0, 1], "acwm": [0, 1, 4, 7], "idm": [0, 1, 3, 6]}
        for stage, clean_frames in expected.items():
            layout = PointMapSequenceLayout(3, stage)
            self.assertEqual(layout.condition_frames().nonzero().flatten().tolist(), clean_frames)
            t = layout.frame_timesteps(torch.tensor([250., 700.]))
            self.assertTrue(bool((t[:, 2::3] == torch.tensor([[250.], [700.]])).all()))
            self.assertTrue(bool((t[:, clean_frames] == 0).all()))

    def test_multilayer_reachability_preserves_initial_and_condition_boundaries(self):
        for stage in ("joint", "acwm", "idm"):
            layout = PointMapSequenceLayout(3, stage)
            mask = layout.frame_attention_mask()
            reachable = mask.clone()
            for _ in range(10):
                reachable |= (reachable.int() @ mask.int()) > 0
            self.assertFalse(bool(reachable[:3, 3:].any()))
            known = layout.condition_frames()
            self.assertFalse(bool(reachable[known][:, ~known].any()))
            self.assertTrue(bool(mask[2, :3].all()))  # P0 can read V0/A0/its own noise.
            if stage == "acwm":
                future = layout.time_indices()[None] > layout.time_indices()[:, None]
                self.assertFalse(bool((reachable & future).any()))
            if stage == "idm":
                self.assertTrue(bool(mask[[4, 7]][:, [0, 3, 6]].all()))

    def test_future_perturbation_cannot_reach_initial_block_through_real_wan_layers(self):
        for stage in ("joint", "acwm", "idm"):
            model = make_model(stage).eval()
            layout = PointMapSequenceLayout(3, stage)
            x = torch.randn(1, 4, 9, 4, 4)
            changed = x.clone()
            changed[:, :, 3:] = torch.randn_like(changed[:, :, 3:]) * 10
            ctx, mask = torch.randn(1, 3, 16), torch.ones(1, 3, dtype=torch.bool)
            with torch.no_grad():
                a = model._predict(x, torch.tensor([500.]), ctx, mask, layout)
                b = model._predict(changed, torch.tensor([500.]), ctx, mask, layout)
            torch.testing.assert_close(a[:, :, :3], b[:, :, :3], atol=0, rtol=0)
            self.assertGreater((a[:, :, 3:] - b[:, :, 3:]).abs().max().item(), 1e-5)

    def test_acwm_future_commands_cannot_reach_earlier_targets(self):
        model = make_model("acwm").eval()
        x = torch.randn(1, 4, 9, 4, 4)
        changed = x.clone()
        changed[:, :, 7] += 10
        ctx, mask = torch.randn(1, 3, 16), torch.ones(1, 3, dtype=torch.bool)
        with torch.no_grad():
            a = model._predict(x, torch.tensor([500.]), ctx, mask, PointMapSequenceLayout(3, "acwm"))
            b = model._predict(changed, torch.tensor([500.]), ctx, mask, PointMapSequenceLayout(3, "acwm"))
        torch.testing.assert_close(a[:, :, :6], b[:, :, :6], atol=0, rtol=0)

    def test_rope_reuses_native_precision_with_shared_time_per_triplet(self):
        model = make_model()
        inputs = model.build_inputs(sample())
        layout = inputs["layout"]
        pre = model.dit.pre_dit(inputs["latents"], torch.tensor([500., 500.]),
                                inputs["context"], inputs["context_mask"],
                                fuse_vae_embedding_in_latents=True,
                                frame_timesteps=layout.frame_timesteps(torch.tensor([500., 500.])),
                                temporal_positions=layout.time_indices())
        self.assertEqual(pre["freqs"].dtype, torch.complex128)
        tokens = pre["meta"]["tokens_per_frame"]
        torch.testing.assert_close(pre["freqs"][:tokens], pre["freqs"][tokens:2 * tokens], atol=0, rtol=0)
        torch.testing.assert_close(pre["freqs"][:tokens], pre["freqs"][2 * tokens:3 * tokens], atol=0, rtol=0)

    def test_training_noises_p0_and_gradients_reach_third_modality(self):
        for stage in ("joint", "acwm", "idm"):
            model = make_model(stage)
            model.configure_trainable_modules()
            batch = sample()
            original = model._predict
            observed = {}

            def capture(latents, *args):
                observed["noisy"] = latents.detach().clone()
                return original(latents, *args)

            model._predict = capture
            loss, metrics = model.training_loss(batch)
            loss.backward()
            clean = interleave_pointmap(*(batch[key] for key in (
                "video_latents", "action_image_latents", "pointmap_latents")))
            torch.testing.assert_close(observed["noisy"][:, :, :2], clean[:, :, :2], atol=0, rtol=0)
            self.assertGreater((observed["noisy"][:, :, 2] - clean[:, :, 2]).abs().max().item(), 0)
            self.assertGreater(metrics["loss_pointmap"].item(), 0)
            gradient = model.dit.modality_embedding.weight.grad[2]
            self.assertTrue(bool(torch.isfinite(gradient).all()))
            self.assertGreater(gradient.abs().sum().item(), 0)
            self.assertIsNone(model.vae.weight.grad)
            if stage == "acwm":
                self.assertEqual(metrics["loss_action"].item(), 0)
            if stage == "idm":
                self.assertEqual(metrics["loss_video"].item(), 0)

    def test_p0_contributes_loss_and_gradient_even_when_every_future_prediction_is_exact(self):
        model = make_model(loss_lambda_video=0, loss_lambda_action=0)
        batch = sample()
        for key in ("video_latents", "action_image_latents", "pointmap_latents"):
            batch[key].zero_()
        error = nn.Parameter(torch.ones(()))

        def only_p0_error(latents, *args):
            frame = torch.zeros_like(latents)
            frame[:, :, 2] = 1
            return error * frame

        with patch.object(model, "_predict", side_effect=only_p0_error), \
             patch("torch.randn_like", side_effect=torch.zeros_like), \
             patch.object(model.train_scheduler, "training_weight", return_value=torch.ones(2)):
            loss, _ = model.training_loss(batch)
            loss.backward()
        self.assertAlmostEqual(loss.item(), 1 / 3, places=6)
        self.assertAlmostEqual(error.grad.item(), 2 / 3, places=6)

    def test_pointmap_padding_masks_anchor_but_preserves_partial_vae_groups(self):
        batch = sample()
        batch["pointmap_is_pad"] = torch.zeros(2, 9, dtype=torch.bool)
        batch["pointmap_is_pad"][:, [0, 8]] = True
        valid = make_model().build_inputs(batch)["valid"]
        self.assertEqual(valid[0, 2::3].tolist(), [False, True, True])
        batch["pointmap_is_pad"][:, 5:] = True
        valid = make_model().build_inputs(batch)["valid"]
        self.assertEqual(valid[0, 2::3].tolist(), [False, True, False])
        batch["pointmap_is_pad"].fill_(True)
        loss, metrics = make_model().training_loss(batch)
        self.assertEqual(metrics["loss_pointmap"].item(), 0)
        self.assertTrue(bool(torch.isfinite(loss)))

    def test_raw_streams_are_encoded_separately(self):
        model = make_model()
        batch = sample()
        raw_keys = ("video", "action_video", "pointmap_video")
        latent_keys = ("video_latents", "action_image_latents", "pointmap_latents")
        for i, (raw, latent) in enumerate(zip(raw_keys, latent_keys)):
            del batch[latent]
            batch[raw] = torch.full((2, 3, 9, 4, 4), float(i))
        with patch.object(model, "_encode", side_effect=lambda value: value[:, :1, ::4].expand(-1, 4, -1, -1, -1)) as encode:
            inputs = model.build_inputs(batch)
        self.assertEqual(encode.call_count, 3)
        for i, call in enumerate(encode.call_args_list):
            self.assertIs(call.args[0], batch[raw_keys[i]])
        self.assertEqual(inputs["latents"][0, 0, :, 0, 0].tolist(), [0, 1, 2] * 3)

    def test_checkpointing_preserves_loss_and_all_gradients(self):
        batch = sample()
        reference = None
        for count in (0, 3):
            model = make_model(checkpoint_blocks=count)
            model.dit.use_gradient_checkpointing = True
            model.configure_trainable_modules()
            torch.manual_seed(123)
            loss, _ = model.training_loss(batch)
            loss.backward()
            actual = (loss.detach(), {name: p.grad for name, p in model.dit.named_parameters()})
            if reference is None:
                reference = actual
            else:
                torch.testing.assert_close(actual[0], reference[0], atol=0, rtol=0)
                for name, grad in actual[1].items():
                    torch.testing.assert_close(grad, reference[1][name], atol=0, rtol=0)

    def test_inference_generates_all_pointmaps_and_clamps_only_supplied_conditions(self):
        for stage in ("joint", "acwm", "idm"):
            model = make_model(stage)
            batch = sample()
            rgb = batch["video_latents"] if stage == "idm" else batch["video_latents"][:, :, :1]
            action = batch["action_image_latents"] if stage == "acwm" else batch["action_image_latents"][:, :, :1]
            result = model.infer_latents(condition_video_latents=rgb, condition_action_latents=action,
                                        context=batch["context"], context_mask=batch["context_mask"],
                                        num_latent_frames=3, num_inference_steps=2, seed=42)
            torch.testing.assert_close(result["video_latents"][:, :, :rgb.shape[2]], rgb, atol=0, rtol=0)
            torch.testing.assert_close(result["action_image_latents"][:, :, :action.shape[2]], action, atol=0, rtol=0)
            self.assertEqual(result["pointmap_latents"].shape, (2, 4, 3, 4, 4))
            self.assertTrue(bool(torch.isfinite(result["pointmap_latents"]).all()))
            self.assertGreater(result["pointmap_latents"][:, :, 0].abs().sum().item(), 0)

    def test_disabled_model_exactly_matches_existing_training_and_sampling(self):
        old, disabled = make_model(original=True), make_model(enabled=False)
        batch = sample()
        del batch["pointmap_latents"]
        torch.manual_seed(43)
        expected = old.training_loss(batch)
        torch.manual_seed(43)
        actual = disabled.training_loss(batch)
        torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
        self.assertEqual(actual[1].keys(), expected[1].keys())
        kwargs = dict(condition_video_latents=batch["video_latents"][:, :, :1],
                      condition_action_latents=batch["action_image_latents"][:, :, :1],
                      context=batch["context"], context_mask=batch["context_mask"],
                      num_latent_frames=3, num_inference_steps=2, seed=42)
        expected, actual = old.infer_latents(**kwargs), disabled.infer_latents(**kwargs)
        self.assertEqual(actual.keys(), expected.keys())
        for key in actual:
            torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
        self.assertEqual(checkpoint_payload(disabled)["uniwave_schema"], 2)

    def test_public_action_inference_preserves_pointmap_latents_and_optionally_decodes_them(self):
        model = make_model()
        state = torch.tensor([[-.2, -.1, 1., 1., 0., 0., 0., .5, .2, -.1, 1., 1., 0., 0., 0., .5]])
        predictions = {"video_latents": torch.zeros(1, 4, 3, 24, 20),
                       "action_image_latents": torch.ones(1, 4, 3, 24, 20),
                       "pointmap_latents": torch.full((1, 4, 3, 24, 20), 2.)}
        pixels = torch.zeros(1, 3, 9, 384, 320)
        context = dict(context=torch.zeros(1, 3, 16), context_mask=torch.ones(1, 3, dtype=torch.bool))
        with patch.object(model, "_encode", return_value=torch.zeros(1, 4, 1, 24, 20)), \
             patch.object(model, "infer_latents", side_effect=lambda **kwargs: dict(predictions)), \
             patch.object(model, "decode_action_video", return_value=state[:, None].expand(-1, 32, -1)), \
             patch.object(model.vae, "decode", return_value=pixels, create=True) as decode, \
             patch('uniwave.models.pointmap_model.decode_pointmap', return_value=pixels) as decode_pm:
            result = model.infer_action(input_image=torch.zeros(1, 3, 384, 320), proprio=state,
                                        num_video_frames=9, return_pointmap=True, **context)
        self.assertIs(result["pointmap_latents"], predictions["pointmap_latents"])
        self.assertIs(result["pointmap_video"], pixels)
        self.assertEqual(result["action"].shape, (1, 32, 16))
        self.assertIs(decode.call_args_list[-1].args[0], predictions["action_image_latents"])
        decode_pm.assert_called_once_with(model.vae, predictions["pointmap_latents"], device=model.device)
        self.assertIn('native-compatible clamp', result['pointmap_decode_contract']['finite_output'])

    def test_original_wan_backbone_initialization_accepts_new_three_row_embedding(self):
        original = make_model(original=True)
        weights = {key: value for key, value in original.dit.state_dict().items()
                   if key != "modality_embedding.weight"}
        model = make_model()
        with patch("torch.load", return_value=weights):
            model.load_checkpoint("unused.pt")
        for name, expected in weights.items():
            torch.testing.assert_close(model.dit.state_dict()[name], expected, atol=0, rtol=0)
        self.assertEqual(model.dit.modality_embedding.weight.shape, (3, 24))
        self.assertEqual(model.dit.modality_embedding.weight.abs().sum().item(), 0)
        with patch("torch.load", return_value=weights), self.assertRaisesRegex(ValueError, "weights-only"):
            model.load_checkpoint("unused.pt", optimizer=torch.optim.AdamW(model.dit.parameters()))

    def test_auxiliary_loss_is_rejected_until_bounded_frozen_decoder_path_exists(self):
        with self.assertRaisesRegex(ValueError, "bounded, frozen-decoder"):
            make_model(action_decoder=nn.Linear(1, 1), decoder_loss_weight=.1)

    def test_native_checkpoint_rejects_domain_and_conditioning_changes(self):
        model = make_model("acwm")
        payload = checkpoint_payload(model, step=42)
        self.assertEqual(payload["uniwave_schema"], 3)
        self.assertEqual(payload["modalities"], ["video", "action", "pointmap"])
        with patch("torch.load", return_value=payload):
            make_model("idm").load_checkpoint("unused.pt")
            with self.assertRaisesRegex(ValueError, "domain/conditioning"):
                make_model(pointmap_contract=dict(CONTRACT, version=2)).load_checkpoint("unused.pt")
        for field, bad in (("pointmap_conditioning", "condition_on_p0"), ("pointmap_contract_sha256", "bad"),
                           ("pointmap_vae_sha256", "1" * 64)):
            changed = dict(payload, **{field: bad})
            with patch("torch.load", return_value=changed), self.assertRaisesRegex(ValueError, "domain/conditioning"):
                model.load_checkpoint("unused.pt")

    def test_two_stream_warmstart_is_explicit_weights_only_and_preserves_original_rows(self):
        original = make_model(original=True)
        with torch.no_grad():
            original.dit.modality_embedding.weight.copy_(torch.randn(2, 24))
        payload = checkpoint_payload(original)
        with patch("torch.load", return_value=payload):
            with self.assertRaisesRegex(ValueError, "explicit allow_two_stream"):
                make_model().load_checkpoint("unused.pt")
            model = make_model(allow_two_stream_warmstart=True)
            model.load_checkpoint("unused.pt")
            torch.testing.assert_close(model.dit.modality_embedding.weight[:2], original.dit.modality_embedding.weight)
            self.assertEqual(model.dit.modality_embedding.weight[2].abs().sum().item(), 0)
            with self.assertRaisesRegex(ValueError, "fresh optimizer"):
                model.load_checkpoint("unused.pt", optimizer=torch.optim.AdamW(model.dit.parameters()))

    def test_enabled_model_requires_domain_and_valid_shapes(self):
        with self.assertRaisesRegex(ValueError, "versioned pointmap_contract"):
            make_model(pointmap_contract=None)
        with self.assertRaisesRegex(ValueError, "pointmap_vae_sha256"):
            make_model(pointmap_vae_sha256=None)
        batch = sample()
        batch["pointmap_latents"] = batch["pointmap_latents"][:, :, :2]
        with self.assertRaisesRegex(ValueError, "must share"):
            make_model().build_inputs(batch)
        batch = sample()
        batch["pointmap_latents"][0, 0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite Point Map"):
            make_model().build_inputs(batch)

    def test_release_pointmap_recipes_keep_domain_and_temporal_contract(self):
        import yaml
        from uniwave.inference.loader import timing
        from uniwave.evaluation.datasets.evaluation_config import evaluation_source
        configs = Path(__file__).resolve().parents[2] / "configs/train"
        paths = list(configs.rglob("*_pointmap.yaml"))
        self.assertGreaterEqual(len(paths), 5)
        for path in paths:
            config = yaml.safe_load(path.read_text())
            leaf = evaluation_source(config)["leaf"]
            self.assertEqual(config["model"]["pointmap_contract"], leaf["pointmap_contract"])
            self.assertEqual(len(config["model"]["pointmap_vae_sha256"]), 64)
            for owner in (leaf, config):
                if "pointmap_vae_sha256" in owner:
                    self.assertEqual(config["model"]["pointmap_vae_sha256"], owner["pointmap_vae_sha256"])
            self.assertEqual(timing(config)["latent_frames"], 3)



if __name__ == "__main__":
    unittest.main()
