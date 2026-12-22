#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_hnet_ratio_loss as hnet


class HNetRatioLossAndConverterTests(unittest.TestCase):
    def test_ratio_loss_exact_minimum_at_one_over_n(self) -> None:
        for n in (2.0, 4.0, 8.0):
            inv_n = 1.0 / n
            steps = int(n) * 4
            probs = [inv_n] * steps
            mask = [(i % int(n)) == 0 for i in range(steps)]
            opt = hnet.compute_ratio_loss(probs, mask, target_ratio=n)
            self.assertAlmostEqual(opt, 1.0, places=9)
            for alt_f_frac in (0.0, 0.5, 1.0):
                if abs(alt_f_frac - inv_n) < 1e-6:
                    continue
                alt_probs = [alt_f_frac] * steps
                alt_mask = [i < int(round(alt_f_frac * steps)) for i in range(steps)]
                val = hnet.compute_ratio_loss(alt_probs, alt_mask, target_ratio=n)
                self.assertGreater(val, opt)

    def test_boundary_decision_math_and_non_finite_guard(self) -> None:
        probs, mask = hnet.compute_boundary_decision([0.9, 1.0, 0.0, -1.0, float("nan")], force_first_boundary=True)
        self.assertAlmostEqual(probs[0], 1.0, places=6)
        self.assertAlmostEqual(probs[1], 0.0, places=6)
        self.assertAlmostEqual(probs[2], 0.5, places=6)
        self.assertAlmostEqual(probs[3], 1.0, places=6)
        self.assertAlmostEqual(probs[4], 1.0, places=6)
        self.assertEqual(mask, [True, False, True, True, True])

    def test_utf8_byte_round_trip_multilingual(self) -> None:
        samples = [
            "Hello, H-Net 1D/2D/3D!",
            "Привет, Базальт! Динамическое разбиение.",
            "动态分块层次序列建模 2026",
            "🚀🔥🧪👩🏽‍🔬",
            "",
        ]
        for text in samples:
            ids = hnet.encode_utf8_bytes(text, add_bos=True, add_eos=True)
            self.assertEqual(ids[0], hnet.BOS_BYTE_ID)
            self.assertEqual(ids[-1], hnet.EOS_BYTE_ID)
            self.assertTrue(all(0 <= tid <= 255 for tid in ids))
            self.assertEqual(hnet.decode_utf8_bytes(ids), text)

    def test_cartesia_pt_key_mapping_1stage_and_2stage(self) -> None:
        cases = {
            "embeddings.weight": "embeddings.weight",
            "lm_head.weight": "lm_head.weight",
            "backbone.norm_f.weight": "norm_f.weight",
            "backbone.routing_module.q_proj_layer.weight": "stages.0.routing_module.q_proj_layer.weight",
            "backbone.routing_module.k_proj_layer.weight": "stages.0.routing_module.k_proj_layer.weight",
            "backbone.residual_proj.weight": "stages.0.dechunk.residual_proj.weight",
            "backbone.pad_dimension": "stages.0.pad_dimension",
            "backbone.encoder.layers.0.norm1.weight": "stages.0.encoder.layers.0.ssm.norm.weight",
            "backbone.encoder.layers.0.mixer.in_proj.weight": "stages.0.encoder.layers.0.ssm.in_proj.weight",
            "backbone.encoder.layers.0.mixer.conv1d.weight": "stages.0.encoder.layers.0.ssm.conv_weight",
            "backbone.encoder.layers.0.mixer.dt_proj.weight": "stages.0.encoder.layers.0.ssm.dt_proj.weight",
            "backbone.encoder.layers.0.mixer.in_proj_ba.weight": "stages.0.encoder.layers.0.ssm.in_proj_ba.weight",
            "backbone.encoder.layers.0.mixer.out_proj.weight": "stages.0.encoder.layers.0.ssm.out_proj.weight",
            "backbone.decoder.layers.1.mixer.A_log": "stages.0.decoder.layers.1.ssm.A_log",
            "backbone.main_network.layers.0.norm1.weight": "trunk.layers.0.attn.input_layernorm.weight",
            "backbone.main_network.layers.0.mixer.q_proj.weight": "trunk.layers.0.attn.q_proj.weight",
            "backbone.main_network.layers.0.mixer.out_proj.weight": "trunk.layers.0.attn.o_proj.weight",
            "backbone.main_network.layers.0.mlp.fc1.weight": "trunk.layers.0.attn.gate_proj.weight",
            "backbone.main_network.routing_module.q_proj_layer.weight": "stages.1.routing_module.q_proj_layer.weight",
            "backbone.main_network.residual_proj.weight": "stages.1.dechunk.residual_proj.weight",
            "backbone.main_network.main_network.layers.2.mlp.fc2.weight": "trunk.layers.2.attn.down_proj.weight",
            "backbone.main_network.layers.0.rotary_emb.inv_freq": None,
        }
        for raw, expected in cases.items():
            self.assertEqual(hnet.map_cartesia_pt_key(raw), expected, msg=f"key={raw}")

    def test_strict_export_allows_both_depths_and_derived_tables(self) -> None:
        weight = np.eye(4, dtype=np.float32)
        state = {
            "embeddings.weight": weight,
            "lm_head.weight": weight,
            "backbone.encoder.layers.0.mixer.in_proj.weight": weight,
            "backbone.main_network.routing_module.q_proj_layer.weight": weight,
            "backbone.main_network.main_network.layers.2.mlp.fc2.weight": weight,
            "backbone.encoder.layers.1.rotary_emb.inv_freq": weight,
            "rotary_emb.inv_freq": weight,
            "freqs_cis": weight,
            "backbone.main_network.freqs_cis": weight,
        }
        mapped = hnet.convert_state_dict_to_mlx_arrays(state, tie_word_embeddings=True)
        self.assertEqual(set(mapped), {
            "embeddings.weight",
            "stages.0.encoder.layers.0.ssm.in_proj.weight",
            "stages.1.routing_module.q_proj_layer.weight",
            "trunk.layers.2.attn.down_proj.weight",
        })
        self.assertIn("lm_head.weight", hnet.convert_state_dict_to_mlx_arrays(state))

    def test_strict_export_rejects_unknown_and_colliding_keys(self) -> None:
        weight = np.eye(2, dtype=np.float32)
        layer = "backbone.encoder.layers.0."
        unknown = [
            layer + "mixer.norm.weight", "backbone.encoder.rmsnorm.weight", "freqs_cis_proj",
            "other.weight", "backbone.rotary_emb.inv_freq.extra", "backbone.routing_module.extra",
            "backbone.residual_proj.bias", "backbone.encoder.layers.-1.norm1.weight",
        ]
        for name in unknown:
            with self.subTest(key=name), self.assertRaisesRegex(ValueError, "unmapped weight"):
                hnet.convert_state_dict_to_mlx_arrays({"embeddings.weight": weight, name: weight})
        for name in [layer + "mixer.Wqkv.weight", "trunk.layers.0.attn.wqkv.weight"]:
            with self.subTest(key=name), self.assertRaisesRegex(ValueError, "incompatible projection"):
                hnet.convert_state_dict_to_mlx_arrays({name: weight})
        for pair in [
            ("norm_f.weight", "backbone.norm_f.weight"),
            (layer + "mixer.dt_proj.bias", layer + "mixer.dt_bias"),
            (layer + "norm1.weight", layer + "norm.weight"),
        ]:
            with self.subTest(keys=pair), self.assertRaisesRegex(ValueError, "collision"):
                hnet.convert_state_dict_to_mlx_arrays(dict.fromkeys(pair, weight), tie_word_embeddings=True)
        for state in [{}, {"freqs_cis": weight}, {"lm_head.weight": weight}]:
            with self.assertRaises(ValueError):
                hnet.convert_state_dict_to_mlx_arrays(state, tie_word_embeddings=True)

    def test_checkpoint_admission_precedes_tensor_access_and_output(self) -> None:
        prefix = "backbone.encoder.layers.0."
        state = dict.fromkeys([
            prefix + "mixer.Wqkv.weight", prefix + "mixer.norm.weight",
            prefix + "norm.weight", prefix + "norm1.weight",
        ], object())
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(hnet, "torch") as loader, \
                mock.patch.object(hnet, "HAS_TORCH", True):
            root = Path(tmp)
            output = root / "export"
            for invalid in [state, {"state_dict": state}, {"state_dict": []}, {}, 42]:
                loader.load.return_value = invalid
                with self.assertRaises(ValueError) as caught:
                    hnet.convert_cartesia_pt_checkpoint(root / "model.pt", None, output)
                if invalid is state:
                    for part in ["unmapped weight", "incompatible projection", "collision"]:
                        self.assertIn(part, str(caught.exception))
                loader.load.assert_called_with(str(root / "model.pt"), map_location="cpu", weights_only=True)
                self.assertFalse(output.exists())

    def test_protected_weight_keys(self) -> None:
        self.assertTrue(hnet.is_protected_hnet_weight_key("stages.0.routing_module.q_proj_layer.weight"))
        self.assertTrue(hnet.is_protected_hnet_weight_key("stages.1.dechunk.residual_proj.weight"))
        self.assertTrue(hnet.is_protected_hnet_weight_key("stages.0.encoder.layers.0.ssm.in_proj_ba.weight"))
        self.assertTrue(hnet.is_protected_hnet_weight_key("stages.0.decoder.layers.0.ssm.dt_proj.weight"))
        self.assertFalse(hnet.is_protected_hnet_weight_key("trunk.layers.0.attn.q_proj.weight"))
        self.assertFalse(hnet.is_protected_hnet_weight_key("trunk.layers.0.attn.down_proj.weight"))

    def test_cartesia_l_config_and_zero_width_rejections(self) -> None:
        for dims, widths, layout in (
            ([1024, 1536], [0, 4096], ["m4", ["T22"], "m4"]),
            ([1024, 1024, 1536], [0, 2816, 4096], ["m4", ["T1m4", ["T26"], "m4T1"], "m4"]),
        ):
            heads = [16] * len(dims)
            cfg = hnet.build_basalt_hnet_config({
                "d_model": dims, "d_intermediate": widths, "arch_layout": layout, "attn_cfg": {"num_heads": heads},
            })
            self.assertEqual(cfg["d_intermediate"], widths)
            self.assertEqual(cfg["num_heads"], heads)
            self.assertEqual(cfg["num_key_value_heads"], heads)
        compact = {"d_intermediate": [0, 64], "arch_layout": ["m1", "T1"]}
        hnet.build_basalt_hnet_config(compact)
        for layout in (["T1m1", "T1"], ["m1", "T1", "m1T1"], ["M1", "T1"], ["t1", "T1"], ["m0", "T1"]):
            with self.assertRaises(ValueError):
                hnet.build_basalt_hnet_config({**compact, "arch_layout": layout})
        for widths in ([0, 0], [-1, 64], [2**31, 64], [False, 64], [-0.5, 64]):
            with self.assertRaises(ValueError):
                hnet.build_basalt_hnet_config({**compact, "d_intermediate": widths})

    def test_cartesia_nested_fields_and_flat_overrides(self) -> None:
        nested = {"ssm_cfg": {"d_conv": 7}, "attn_cfg": {"num_heads": [4, 8], "num_kv_heads": [2, 4]}, "tie_embeddings": True}
        cfg = hnet.build_basalt_hnet_config(nested)
        self.assertEqual(cfg["d_conv"], 7)
        self.assertEqual(cfg["num_key_value_heads"], [2, 4])
        self.assertTrue(cfg["tie_word_embeddings"])
        cfg = hnet.build_basalt_hnet_config({
            **nested, "d_conv": 3, "num_heads": [8, 16], "num_key_value_heads": [4, 8], "tie_word_embeddings": False,
        })
        self.assertEqual(cfg["d_conv"], 3)
        self.assertEqual(cfg["num_heads"], [8, 16])
        self.assertEqual(cfg["num_key_value_heads"], [4, 8])
        self.assertFalse(cfg["tie_word_embeddings"])
        for invalid in ({"tie_embeddings": "false"}, {"ssm_cfg": {"d_conv": 0}}, {"attn_cfg": []}):
            with self.assertRaises(ValueError):
                hnet.build_basalt_hnet_config(invalid)

    def test_missing_optional_nested_sections_and_invalid_overrides(self) -> None:
        self.assertEqual(
            hnet.build_basalt_hnet_config({"attn_cfg": None, "ssm_cfg": None}),
            hnet.build_basalt_hnet_config({}),
        )
        for field in ("num_heads", "num_key_value_heads", "num_kv_heads"):
            for value in (0, [], "", [False, 1], [4, -1], [3, 5], [1.5, 1]):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    hnet.build_basalt_hnet_config({field: value, "attn_cfg": {"num_heads": [8, 16]}})
        with self.assertRaises(ValueError):
            hnet.build_basalt_hnet_config({"stages": 2**40, "num_heads": 4})

    def test_null_intermediate_and_scalar_fallbacks(self) -> None:
        build = hnet.build_basalt_hnet_config
        cfg = build({
            "d_model": [128, 256], "d_intermediate": None, "d_conv": None, "ssm_cfg": {"d_conv": 8},
            "tie_word_embeddings": None, "tie_embeddings": True,
        })
        self.assertEqual(cfg["d_intermediate"], [256, 512])
        self.assertEqual(cfg["d_conv"], 8)
        self.assertIs(cfg["tie_word_embeddings"], True)
        self.assertEqual(build({"ssm_cfg": {"d_conv": None}, "tie_embeddings": None}), build({}))
        for invalid in (0, 4096, "45", {1: 1, 2: 2}, [], [True, 16], [1.5, 16]):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                build({"d_intermediate": invalid})

    def test_swift_default_geometry_and_explicit_width_types(self) -> None:
        build = hnet.build_basalt_hnet_config
        self.assertEqual(build({})["arch_layout"], ["m4", "T12", "m4"])
        cfg = build({"stages": 2, "d_model": None, "arch_layout": None})
        self.assertEqual(cfg["d_model"], [512, 1024, 1536])
        self.assertEqual(cfg["arch_layout"], ["m4", "m4", "T12", "m4", "m4"])
        self.assertEqual(build({"stages": None})["stages"], 1)
        for invalid in (0, "64", [True, 128], [64.5, 128], [2**32, 128], {"128": 0, "256": 0}):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                build({"d_model": invalid})

    def test_optional_numbers_and_flags_keep_defaults_but_do_not_coerce(self) -> None:
        build = hnet.build_basalt_hnet_config
        fields = ("target_ratios", "vocab_size", "is_byte_level", "modality", "rms_norm_eps", "rope_theta", "ratio_loss_weight")
        self.assertEqual(build(dict.fromkeys(fields)), build({}))
        for invalid in (
            {"target_ratios": 4}, {"target_ratios": ["4"]}, {"target_ratios": [True]},
            {"is_byte_level": "false"}, {"vocab_size": 256.75}, {"modality": False},
            {"rms_norm_eps": 0}, {"rope_theta": float("inf")}, {"ratio_loss_weight": True},
        ):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                build(invalid)

    def test_build_basalt_config_nested_arch_layout(self) -> None:
        raw_1 = {
            "d_model": [1024, 1536],
            "d_intermediate": [2048, 4096],
            "arch_layout": ["m4", ["T22"], "m4"],
            "vocab_size": 256,
        }
        cfg_1 = hnet.build_basalt_hnet_config(raw_1)
        self.assertEqual(cfg_1["model_type"], "hnet")
        self.assertEqual(cfg_1["stages"], 1)
        self.assertEqual(cfg_1["arch_layout"], ["m4", "T22", "m4"])
        self.assertEqual(cfg_1["target_ratios"], [4.0])

        raw_2 = {
            "d_model": [512, 1024, 1536],
            "arch_layout": ["m4", ["m4", ["T22"], "m4"], "m4"],
        }
        cfg_2 = hnet.build_basalt_hnet_config(raw_2)
        self.assertEqual(cfg_2["stages"], 2)
        self.assertEqual(cfg_2["arch_layout"], ["m4", "m4", "T22", "m4", "m4"])
        self.assertEqual(cfg_2["target_ratios"], [4.0, 2.0])

    @unittest.skipUnless(hnet.HAS_SAFETENSORS, "safetensors not installed")
    def test_convert_and_export_mlx_safetensors(self) -> None:
        from safetensors.numpy import load_file

        raw_sd = {
            "embeddings.weight": np.zeros((256, 32), dtype=np.float32),
            "backbone.encoder.layers.0.mixer.conv1d.weight": np.arange(32 * 4, dtype=np.float32).reshape(32, 1, 4),
            "backbone.routing_module.q_proj_layer.weight": np.eye(32, dtype=np.float32),
            "backbone.main_network.layers.0.rotary_emb.inv_freq": np.ones((8,), dtype=np.float32),
        }
        mlx_sd = hnet.convert_state_dict_to_mlx_arrays(raw_sd)
        self.assertIn("stages.0.encoder.layers.0.ssm.conv_weight", mlx_sd)
        self.assertEqual(mlx_sd["stages.0.encoder.layers.0.ssm.conv_weight"].shape, (4, 32))
        self.assertNotIn("trunk.layers.0.rotary_emb.inv_freq", mlx_sd)

        cfg = hnet.build_basalt_hnet_config({"d_model": [32, 64], "num_heads": [4, 8], "arch_layout": ["m1", ["T1"], "m1"]})
        with tempfile.TemporaryDirectory() as tmp:
            out_path = hnet.export_mlx_safetensors(mlx_sd, cfg, Path(tmp))
            self.assertTrue(out_path.exists())
            reloaded = load_file(str(out_path))
            self.assertEqual(reloaded["stages.0.encoder.layers.0.ssm.conv_weight"].shape, (4, 32))
            saved_cfg = json.loads((Path(tmp) / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_cfg["model_type"], "hnet")

    @unittest.skipUnless(hnet.HAS_TORCH, "PyTorch not installed")
    def test_torch_ratio_loss_trainer_step(self) -> None:
        import torch

        cfg = hnet.HNetTrainConfig(
            stages=1,
            d_model=(32, 64),
            d_intermediate=(64, 128),
            arch_layout=("m1", "T1", "m1"),
            num_heads=(4, 8),
            num_key_value_heads=(4, 8),
            target_ratios=(4.0,),
        ).validate()
        trainer = hnet.TorchHNetRatioLossTrainer(cfg, device="cpu")
        logits = torch.randn(2, 8, 256, requires_grad=True)
        targets = torch.randint(0, 256, (2, 8))
        hidden = torch.randn(2, 8, 32, requires_grad=True)
        out = trainer.compute_step_loss(logits, targets, [hidden])
        out["total_loss"].backward()
        self.assertTrue(math.isfinite(float(out["total_loss"].item())))
        self.assertTrue(math.isfinite(float(out["ratio_loss"].item())))


if __name__ == "__main__":
    unittest.main()
