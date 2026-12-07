"""CPU contract tests; tiny real Wan blocks exercise multi-layer information flow."""
import unittest
from unittest.mock import patch

import torch
from torch import nn

from fastwam.models.wan22.wan_video_dit import WanVideoDiT
from uniwave.models.model import UniWAVE
from uniwave.models.sequence import SequenceLayout, canonical_stage, interleave, deinterleave, latent_validity


class FakeVAE(nn.Module):
    z_dim = 4
    temporal_downsample_factor = 4
    upsampling_factor = 16


def make_model(stage="joint", **kwargs):
    torch.manual_seed(17)
    dit = WanVideoDiT(hidden_dim=24, in_dim=4, ffn_dim=48, out_dim=4,
                      text_dim=16, freq_dim=16, eps=1e-6, patch_size=(1, 2, 2),
                      num_heads=2, attn_head_dim=12, num_layers=3, has_image_input=False,
                      seperated_timestep=True, action_conditioned=False)
    return UniWAVE(dit, FakeVAE(), stage=stage, **kwargs)


class SequenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_interleave_is_lossless(self):
        rgb = torch.randn(2, 4, 3, 4, 4)
        action = torch.randn_like(rgb)
        recovered = deinterleave(interleave(rgb, action))
        torch.testing.assert_close(recovered[0], rgb)
        torch.testing.assert_close(recovered[1], action)

    def test_semantic_positions_and_aliases(self):
        self.assertEqual(SequenceLayout(3).time_indices().tolist(), [0, 0, 1, 1, 2, 2])
        self.assertEqual(canonical_stage("policy"), "joint")
        with self.assertRaises(ValueError):
            canonical_stage("conditional_policy")

    def test_clean_timestep_zero_and_joint_synchronized(self):
        t = torch.tensor([250., 700.])
        expected = {
            "joint": [0, 0, 250, 250, 250, 250],
            "acwm": [0, 0, 250, 0, 250, 0],
            "idm": [0, 0, 0, 250, 0, 250],
        }
        for stage, row in expected.items():
            times = SequenceLayout(3, stage).frame_timesteps(t)
            self.assertEqual(times[0].tolist(), row)
            self.assertEqual(times[1].max().item(), 700)

    def test_masks_closed_under_multi_layer_paths(self):
        for stage in ("joint", "acwm", "idm"):
            layout = SequenceLayout(3, stage)
            mask = layout.frame_attention_mask()
            reachable = mask.clone()
            for _ in range(6):
                reachable |= (reachable.int() @ mask.int()) > 0
            condition = layout.condition_frames()
            self.assertFalse(bool(reachable[condition][:, ~condition].any()))
            if stage == "acwm":
                self.assertFalse(bool((reachable & (layout.time_indices()[None] > layout.time_indices()[:, None])).any()))

    def test_acwm_future_action_cannot_reach_earlier_rgb_through_three_blocks(self):
        model = make_model("acwm").eval()
        layout = SequenceLayout(3, "acwm")
        x, ctx, mask = torch.randn(1, 4, 6, 4, 4), torch.randn(1, 3, 16), torch.ones(1, 3, dtype=torch.bool)
        changed = x.clone()
        changed[:, :, 5] += 7  # clean A2 must not leak into R1, including through A1
        with torch.no_grad():
            first = model._predict(x, torch.tensor([500.]), ctx, mask, layout)
            second = model._predict(changed, torch.tensor([500.]), ctx, mask, layout)
        torch.testing.assert_close(first[:, :, :4], second[:, :, :4], atol=0, rtol=0)
        self.assertGreater((first[:, :, 4:] - second[:, :, 4:]).abs().max().item(), 1e-5)

    def test_joint_clean_anchor_does_not_read_future_targets(self):
        model = make_model().eval()
        x, ctx, mask = torch.randn(1, 4, 6, 4, 4), torch.randn(1, 3, 16), torch.ones(1, 3, dtype=torch.bool)
        changed = x.clone()
        changed[:, :, 2:] = torch.randn_like(changed[:, :, 2:])
        with torch.no_grad():
            a = model._predict(x, torch.tensor([500.]), ctx, mask, SequenceLayout(3))
            b = model._predict(changed, torch.tensor([500.]), ctx, mask, SequenceLayout(3))
        torch.testing.assert_close(a[:, :, :2], b[:, :, :2], atol=0, rtol=0)

    def test_original_rope_and_timestep_default_are_unchanged(self):
        model = make_model()
        x, ctx, mask = torch.randn(1, 4, 3, 4, 4), torch.randn(1, 3, 16), torch.ones(1, 3, dtype=torch.bool)
        base = model.dit.pre_dit(x, torch.tensor([500.]), ctx, mask, fuse_vae_embedding_in_latents=True)
        explicit = model.dit.pre_dit(x, torch.tensor([500.]), ctx, mask,
                                    fuse_vae_embedding_in_latents=True,
                                    frame_timesteps=torch.tensor([[0., 500., 500.]]),
                                    temporal_positions=torch.arange(3))
        for key in ("tokens", "freqs", "t", "t_mod"):
            torch.testing.assert_close(base[key], explicit[key], atol=0, rtol=0)
        self.assertEqual(base["freqs"].dtype, torch.complex128)

    def test_initial_condition_is_never_noised_in_training(self):
        model = make_model()
        sample = self.sample()
        original_predict = model._predict
        seen = {}

        def capture(latents, timestep, context, context_mask, layout):
            seen["latents"] = latents.detach().clone()
            return original_predict(latents, timestep, context, context_mask, layout)

        model._predict = capture
        loss, _ = model.training_loss(sample)
        clean = interleave(sample["video_latents"], sample["action_image_latents"])
        torch.testing.assert_close(seen["latents"][:, :, :2], clean[:, :, :2], atol=0, rtol=0)
        self.assertGreater((seen["latents"][:, :, 2:] - clean[:, :, 2:]).abs().max().item(), 0)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(model.dit.patch_embedding.weight.grad).all()))
        self.assertGreater(model.dit.patch_embedding.weight.grad.abs().sum().item(), 0)

    def test_padding_preserves_partial_temporal_groups(self):
        pad = torch.zeros(1, 32, dtype=torch.bool)
        pad[:, -1] = True
        self.assertEqual(latent_validity(pad, 16).tolist(), [[True, True]])
        sample = self.sample()
        sample["action_is_pad"][:, -1] = True
        valid = make_model().build_inputs(sample)["valid"]
        self.assertTrue(bool(valid[:, 5].all()))
        self.assertTrue(bool(valid[:, 3].all()))
        sample["action_is_pad"][:, 16:] = True
        self.assertFalse(bool(make_model().build_inputs(sample)["valid"][:, 5].any()))

    def test_checkpointing_follows_dit_train_mode(self):
        import uniwave.models.model as module
        model = make_model()
        model.dit.use_gradient_checkpointing = True
        model.configure_trainable_modules()
        self.assertFalse(model.training)
        self.assertTrue(model.dit.training)
        with patch.object(module, "gradient_checkpoint_forward", wraps=module.gradient_checkpoint_forward) as calls:
            loss, _ = model.training_loss(self.sample())
            loss.backward()
        self.assertEqual(len(calls.call_args_list), 3)
        self.assertTrue(all(call.args[1] for call in calls.call_args_list))

    def test_checkpoint_block_count_changes_only_recomputation(self):
        import uniwave.models.model as module
        sample = self.sample()
        reference = None
        for count in (0, 1, 3):
            model = make_model(checkpoint_blocks=count)
            model.dit.use_gradient_checkpointing = True
            model.configure_trainable_modules()
            torch.manual_seed(31)
            with patch.object(module, "gradient_checkpoint_forward", wraps=module.gradient_checkpoint_forward) as calls:
                loss, _ = model.training_loss(sample)
                loss.backward()
            self.assertEqual([call.args[1] for call in calls.call_args_list], [i < count for i in range(3)])
            result = (loss.detach(), {name: p.grad for name, p in model.dit.named_parameters()})
            if reference is None:
                reference = result
            else:
                torch.testing.assert_close(result[0], reference[0], atol=0, rtol=0)
                for name, gradient in result[1].items():
                    torch.testing.assert_close(gradient, reference[1][name], atol=0, rtol=0)
        for count in (-1, 4, True, 1.5):
            with self.assertRaisesRegex(ValueError, "checkpoint_blocks"):
                make_model(checkpoint_blocks=count)

    def test_sparse_keyframes_keep_two_future_latents_and_physical_padding(self):
        for stage in ("joint", "acwm", "idm"):
            model = make_model(stage, action_keyframe_stride=4)
            self.assertEqual(model.renderer_config["pack_size"], 1)
            sample = self.sample()
            sample["action_is_pad"][:, 0] = True
            inputs = model.build_inputs(sample)
            self.assertEqual(inputs["latents"].shape[2], 6)
            self.assertEqual(inputs["layout"].time_indices().tolist(), [0, 0, 1, 1, 2, 2])
            self.assertTrue(bool(inputs["valid"][:, 3].all()))
            self.assertTrue(bool(inputs["valid"][:, 5].all()))
            self.assertEqual(inputs["layout"].attention_mask(120).shape, (720, 720))
            rgb, action = sample["video_latents"], sample["action_image_latents"]
            rgb = rgb if stage == "idm" else rgb[:, :, :1]
            action = action if stage == "acwm" else action[:, :, :1]
            result = model.infer_latents(
                condition_video_latents=rgb, condition_action_latents=action,
                context=sample["context"], context_mask=sample["context_mask"],
                num_latent_frames=3, num_inference_steps=2, seed=42,
            )
            torch.testing.assert_close(result["video_latents"][:, :, :rgb.shape[2]], rgb, atol=0, rtol=0)
            torch.testing.assert_close(result["action_image_latents"][:, :, :action.shape[2]], action, atol=0, rtol=0)

    def test_decoder_auxiliary_targets_select_eight_keyframes_and_padding(self):
        class Decoder(nn.Module):
            def decode_video(self, pixels):
                return pixels.mean((1, 2, 3, 4))[:, None, None].expand(-1, 8, 16)

        model = make_model(action_keyframe_stride=4, action_decoder=Decoder(), decoder_loss_weight=1,
                           decoder_max_sigma=1)
        sample = self.sample()
        sample["action"] = torch.arange(2 * 32 * 16).reshape(2, 32, 16).float() / 1024
        sample["action_is_pad"][:, 7] = True
        observed = {}

        def decoder_loss(pred, target, valid_mask=None):
            observed.update(pred=pred.shape, target=target.detach(), valid=valid_mask)
            return (pred - target).square().mean()

        with patch('uniwave.representation.action_decoder.decode_vae_differentiably', side_effect=lambda vae, latents: latents), \
             patch('uniwave.representation.action_decoder.action_decoder_loss', side_effect=decoder_loss):
            loss, _ = model.training_loss(sample)
            loss.backward()
        self.assertEqual(observed["pred"], (2, 8, 16))
        torch.testing.assert_close(observed["target"], sample["action"][:, 3::4], atol=0, rtol=0)
        torch.testing.assert_close(observed["valid"], ~sample["action_is_pad"][:, 3::4])
        self.assertGreater(model.dit.patch_embedding.weight.grad.abs().sum().item(), 0)

    def test_public_inference_expands_rule_and_cnn_keyframes_to_32_commands(self):
        from uniwave.representation.action_codec import ActionImageCodec
        model = make_model(action_keyframe_stride=4, renderer_config={"height": 96, "width": 96})
        state = torch.tensor([[-.2, -.1, 1., 1., 0., 0., 0., .5, .2, -.1, 1., 1., 0., 0., 0., .5]])
        keyframes = state[:, None].expand(-1, 8, -1).clone()
        keyframes[:, :, 0] += torch.arange(1, 9) * .005
        codec = ActionImageCodec(**model.renderer_config)
        pixels = codec.encode_video(state, keyframes)

        class Decoder(nn.Module):
            def decode_video(self, images):
                return keyframes.clone()

        model.action_decoder = Decoder()
        context = dict(context=torch.zeros(1, 3, 16), context_mask=torch.ones(1, 3, dtype=torch.bool))
        result_latents = {"video_latents": torch.zeros(1, 4, 3, 6, 6),
                          "action_image_latents": torch.zeros(1, 4, 3, 6, 6)}
        with patch.object(model, "_encode", return_value=torch.zeros(1, 4, 1, 6, 6)), \
             patch.object(model, "infer_latents", return_value=result_latents), \
             patch.object(model.vae, "decode", return_value=pixels, create=True):
            for decoder in ("rule", "cnn"):
                result = model.infer_action(input_image=torch.zeros(1, 3, 96, 96), proprio=state.double(),
                                            num_video_frames=9, decoder=decoder, **context)
                self.assertEqual(result["action"].shape, (1, 32, 16))
                self.assertEqual(result["action_keyframes"].shape, (1, 8, 16))
                torch.testing.assert_close(result["action"][:, 3::4], result["action_keyframes"], atol=0, rtol=0)
                self.assertTrue(bool(torch.isfinite(result["action"]).all()))
            with self.assertRaisesRegex(ValueError, "current physical EEF"):
                model.infer_action(input_image=torch.zeros(1, 3, 96, 96),
                                   initial_action_image=pixels[:, :, 0], **context)

    def test_modes_do_not_supervise_clean_modalities(self):
        for stage, absent in (("acwm", "loss_action"), ("idm", "loss_video")):
            loss, metrics = make_model(stage).training_loss(self.sample())
            self.assertEqual(metrics[absent].item(), 0)
            self.assertTrue(bool(torch.isfinite(loss)))

    def test_pack1_32_commands_have_nine_latents_per_stream(self):
        model = make_model()
        model.action_video_freq_ratio = 1
        sample = self.sample()
        sample["video_latents"] = torch.randn(2, 4, 9, 4, 4)
        sample["action_image_latents"] = torch.randn(2, 4, 9, 4, 4)
        sample["image_is_pad"] = torch.zeros(2, 33, dtype=torch.bool)
        inputs = model.build_inputs(sample)
        self.assertEqual(inputs["latents"].shape[2], 18)
        self.assertEqual(inputs["layout"].time_indices().tolist(), [x for x in range(9) for _ in range(2)])
        self.assertEqual(int((~inputs["layout"].condition_frames()).sum()), 16)

    def test_cnn_inference_rejects_blank_glyphs_before_regression(self):
        model = make_model()
        model.action_decoder = nn.Identity()
        blank = torch.full((1, 3, 9, 384, 320), -1.)
        with self.assertRaisesRegex(ValueError, "invalid action glyph"):
            model.decode_action_video(blank, decoder="cnn")

    def test_inference_clamps_both_anchor_frames(self):
        model = make_model()
        sample = self.sample()
        rgb, action = sample["video_latents"][:, :, :1], sample["action_image_latents"][:, :, :1]
        result = model.infer_latents(condition_video_latents=rgb, condition_action_latents=action,
                                    context=sample["context"], context_mask=sample["context_mask"],
                                    num_latent_frames=3, num_inference_steps=2, seed=42)
        torch.testing.assert_close(result["video_latents"][:, :, :1], rgb, atol=0, rtol=0)
        torch.testing.assert_close(result["action_image_latents"][:, :, :1], action, atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "future conditions explicitly"):
            model.infer_latents(condition_video_latents=rgb, condition_action_latents=action,
                               context=sample["context"], context_mask=sample["context_mask"],
                               stage="idm", num_latent_frames=3)

    def test_checkpoint_allows_stage_transfer_but_rejects_changed_packing(self):
        model = make_model("acwm")
        with patch("torch.save") as save:
            model.save_checkpoint("unused.pt", step=10)
            payload = save.call_args.args[0]
        with patch("torch.load", return_value=payload):
            make_model("idm").load_checkpoint("unused.pt")
            wrong = make_model()
            wrong.action_video_freq_ratio = 1
            with self.assertRaisesRegex(ValueError, "packing"):
                wrong.load_checkpoint("unused.pt")
            wrong_renderer = make_model()
            wrong_renderer.renderer_config["marker_length"] = 0.3
            with self.assertRaisesRegex(ValueError, "renderer"):
                wrong_renderer.load_checkpoint("unused.pt")

    def test_checkpoint_keyframe_metadata_is_strict_and_legacy_defaults_to_one(self):
        model = make_model("acwm", action_keyframe_stride=4)
        with patch("torch.save") as save:
            model.save_checkpoint("unused.pt")
            payload = save.call_args.args[0]
        self.assertEqual(payload["uniwave_schema"], 2)
        self.assertEqual(payload["action_keyframe_stride"], 4)
        with patch("torch.load", return_value=payload):
            make_model("idm", action_keyframe_stride=4).load_checkpoint("unused.pt")
            with self.assertRaisesRegex(ValueError, "keyframe stride"):
                make_model().load_checkpoint("unused.pt")
        missing = {key: value for key, value in payload.items() if key != "action_keyframe_stride"}
        with patch("torch.load", return_value=missing):
            with self.assertRaisesRegex(ValueError, "missing.*keyframe stride"):
                model.load_checkpoint("unused.pt")
        legacy = dict(missing, uniwave_schema=1, renderer_config=make_model().renderer_config)
        with patch("torch.load", return_value=legacy):
            make_model().load_checkpoint("unused.pt")
            with self.assertRaisesRegex(ValueError, "keyframe stride"):
                model.load_checkpoint("unused.pt")

    @staticmethod
    def sample():
        return {"video_latents": torch.randn(2, 4, 3, 4, 4),
                "action_image_latents": torch.randn(2, 4, 3, 4, 4),
                "context": torch.randn(2, 3, 16), "context_mask": torch.ones(2, 3, dtype=torch.bool),
                "action_is_pad": torch.zeros(2, 32, dtype=torch.bool),
                "image_is_pad": torch.zeros(2, 9, dtype=torch.bool)}


if __name__ == "__main__":
    unittest.main()
