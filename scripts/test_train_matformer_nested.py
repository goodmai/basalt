#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts import train_matformer_nested as mod


class TestTrainMatFormerNested(unittest.TestCase):
    def setUp(self) -> None:
        self.climbmix_cfg = {
            "model_type": "matformer",
            "architectures": ["MatFormerForCausalLM"],
            "hidden_size": 256,
            "num_hidden_layers": 4,
            "intermediate_size": 512,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "vocab_size": 64,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0,
            "matformer_factors": [1, 2, 4],
        }
        self.shell_elastic_cfg = {
            "model_type": "elastic",
            "architectures": ["ElasticForCausalLM"],
            "hidden_size": 256,
            "num_hidden_layers": 8,
            "intermediate_size": 512,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "vocab_size": 64,
            "matformer_factors": [1, 2, 4, 8],
        }

    def test_parse_granularity_presets_and_custom(self) -> None:
        self.assertEqual(mod.parse_granularity("S").label, "S")
        self.assertEqual(mod.parse_granularity("medium").label, "M")
        self.assertEqual(mod.parse_granularity("L").label, "L")
        self.assertEqual(mod.parse_granularity("XL").label, "XL")
        custom = mod.parse_granularity("custom:0.75,0.5,0.5")
        self.assertTrue(custom.is_custom)
        self.assertAlmostEqual(custom.width_ratio, 0.75)
        with self.assertRaises(ValueError):
            mod.parse_granularity("unknown")
        with self.assertRaises(ValueError):
            mod.parse_granularity("custom:1.5,0.5,0.5")

    def test_resolve_slice_alignment_dense_and_quantized(self) -> None:
        sl_l = mod.resolve_matformer_slice(self.climbmix_cfg, "L", group_size=64)
        sl_m = mod.resolve_matformer_slice(self.climbmix_cfg, "M", group_size=64)
        sl_s = mod.resolve_matformer_slice(self.climbmix_cfg, "S", group_size=64)
        self.assertEqual((sl_l.width, sl_l.heads, sl_l.kv_heads, sl_l.intermediate_width, sl_l.depth), (256, 8, 4, 512, 4))
        self.assertEqual((sl_m.width, sl_m.heads, sl_m.kv_heads, sl_m.intermediate_width, sl_m.depth), (128, 4, 2, 256, 2))
        self.assertEqual((sl_s.width, sl_s.heads, sl_s.kv_heads, sl_s.intermediate_width, sl_s.depth), (64, 2, 1, 128, 1))
        for sl in (sl_l, sl_m, sl_s):
            self.assertEqual(sl.width % 64, 0)
            self.assertEqual(sl.intermediate_width % 64, 0)
            self.assertEqual(sl.heads % sl.kv_heads, 0)

    def test_extract_submodel_weights_pure_python_shapes(self) -> None:
        cfg = self.climbmix_cfg
        head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
        q_full = cfg["num_attention_heads"] * head_dim
        kv_full = cfg["num_key_value_heads"] * head_dim

        def mat(rows: int, cols: int) -> list[list[float]]:
            return [[float(r * cols + c) for c in range(cols)] for r in range(rows)]

        weights: dict[str, object] = {
            "model.embed_tokens.weight": mat(cfg["vocab_size"], cfg["hidden_size"]),
            "model.norm.weight": [1.0] * cfg["hidden_size"],
            "lm_head.weight": mat(cfg["vocab_size"], cfg["hidden_size"]),
        }
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}"
            weights[f"{p}.input_layernorm.weight"] = [1.0] * cfg["hidden_size"]
            weights[f"{p}.post_attention_layernorm.weight"] = [1.0] * cfg["hidden_size"]
            weights[f"{p}.self_attn.q_proj.weight"] = mat(q_full, cfg["hidden_size"])
            weights[f"{p}.self_attn.k_proj.weight"] = mat(kv_full, cfg["hidden_size"])
            weights[f"{p}.self_attn.v_proj.weight"] = mat(kv_full, cfg["hidden_size"])
            weights[f"{p}.self_attn.o_proj.weight"] = mat(cfg["hidden_size"], q_full)
            weights[f"{p}.mlp.gate_proj.weight"] = mat(cfg["intermediate_size"], cfg["hidden_size"])
            weights[f"{p}.mlp.up_proj.weight"] = mat(cfg["intermediate_size"], cfg["hidden_size"])
            weights[f"{p}.mlp.down_proj.weight"] = mat(cfg["hidden_size"], cfg["intermediate_size"])

        sliced, sub_cfg = mod.slice_state_dict(weights, cfg, "M", group_size=64)
        self.assertEqual(sub_cfg["hidden_size"], 128)
        self.assertEqual(sub_cfg["num_hidden_layers"], 2)
        self.assertEqual(sub_cfg["intermediate_size"], 256)
        self.assertNotIn("model.layers.2.self_attn.q_proj.weight", sliced)
        self.assertEqual(len(sliced["model.embed_tokens.weight"][0]), 128)
        self.assertEqual(len(sliced["model.layers.0.self_attn.q_proj.weight"]), 128)
        self.assertEqual(len(sliced["model.layers.0.self_attn.q_proj.weight"][0]), 128)
        self.assertEqual(len(sliced["model.layers.0.mlp.gate_proj.weight"]), 256)
        self.assertEqual(len(sliced["model.layers.0.mlp.down_proj.weight"]), 128)
        self.assertEqual(len(sliced["model.layers.0.mlp.down_proj.weight"][0]), 256)

    def test_pure_python_nested_loss_and_distillation_kl_non_negative(self) -> None:
        logits = {
            "L": [[2.0, 0.5, -0.5, 0.0], [0.1, 1.8, -0.2, 0.3]],
            "M": [[1.4, 0.7, -0.3, 0.1], [0.2, 1.2, 0.0, 0.2]],
            "S": [[0.8, 0.9, 0.1, -0.2], [0.5, 0.6, 0.4, 0.1]],
        }
        metrics = mod.pure_python_nested_loss(logits, targets=[0, 1], self_distill_weight=0.25, temperature=1.0)
        self.assertTrue(math.isfinite(metrics["total_loss"]))
        self.assertGreater(metrics["total_loss"], 0.0)
        self.assertEqual(metrics["distill_loss"]["L"], 0.0)
        self.assertGreater(metrics["distill_loss"]["M"], 0.0)
        self.assertGreater(metrics["distill_loss"]["S"], 0.0)

    def test_cli_extract_granularity_writes_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            in_cfg = tmp_path / "in_config.json"
            out_dir = tmp_path / "out"
            in_cfg.write_text(json.dumps(self.shell_elastic_cfg), encoding="utf-8")
            rc = mod.main(
                [
                    "--config",
                    str(in_cfg),
                    "--extract-granularity",
                    "M",
                    "--group-size",
                    "32",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            written = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(written["hidden_size"], 64)
            self.assertEqual(written["num_hidden_layers"], 2)
            self.assertNotIn("matformer_factors", written)

    def test_optional_torch_nested_training_step(self) -> None:
        if mod.torch is None:
            self.skipTest("torch is not installed in local Python environment")
        tiny_cfg = {
            "model_type": "matformer",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 32,
        }
        _, history = mod.run_torch_nested_training(
            config=tiny_cfg,
            granularities=["L", "M", "S"],
            steps=2,
            self_distill_weight=0.25,
            distill_temperature=1.0,
            lr=1e-3,
            batch_size=2,
            seq_len=8,
        )
        self.assertEqual(len(history), 2)
        for item in history:
            self.assertTrue(math.isfinite(item["total_loss"]))
            self.assertGreater(item["total_loss"], 0.0)


if __name__ == "__main__":
    unittest.main()
