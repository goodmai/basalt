#!/usr/bin/env python3
from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import random
import sys
import tempfile
import unittest

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import photon_upcycle_qwen4_35b_16x as drv


def _make_tiny_plan() -> drv.Qwen4UpcyclePlan:
    return drv.Qwen4UpcyclePlan(
        vocab_size=64,
        levels=2,
        chunk_factors=(4, 4),
        conditioning_lengths=(2, 2),
        hidden_dim=16,
        intermediate_dim=32,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        head_dim=4,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        max_position_embeddings=512,
        hc_stream_count=2,
        num_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_dim=16,
        shared_expert_intermediate_dim=8,
        routed_expert_bits=4,
        ngram_orders=(2, 3),
        hash_head_count=2,
        table_slots=32,
        sub_dim=4,
        frozen_at_one_x=True,
        attach_to_encoder=True,
        attach_to_local_decoder=True,
    )


def _rand_tensor_3d(rng: random.Random, b: int, t: int, d: int) -> drv.FloatTensor3D:
    return [[[rng.gauss(0.0, 0.25) for _ in range(d)] for _ in range(t)] for _ in range(b)]


def _rand_tensor_4d(rng: random.Random, b: int, t: int, s: int, d: int) -> drv.FloatTensor4D:
    return [
        [[[rng.gauss(0.0, 0.25) for _ in range(d)] for _ in range(s)] for _ in range(t)]
        for _ in range(b)
    ]


class Qwen4PHOTONUpcycleTests(unittest.TestCase):
    def test_gpu_recipe_selection_and_fp8_skip_audit(self) -> None:
        h100 = drv.select_gpu_recipe("H100")
        a100 = drv.select_gpu_recipe("A100")
        l4 = drv.select_gpu_recipe("L4")

        self.assertTrue(h100.use_fp8_dynamic)
        self.assertEqual(h100.optimizer, "adamw_8bit")
        self.assertEqual(h100.tokens_per_step, 32768)
        self.assertFalse(a100.use_fp8_dynamic)
        self.assertEqual(a100.optimizer, "adamw_8bit")
        self.assertEqual(a100.tokens_per_step, 32768)
        self.assertFalse(l4.use_fp8_dynamic)
        self.assertEqual(l4.optimizer, "galore_8bit")
        self.assertIsNotNone(l4.galore_update_gap)
        assert l4.galore_update_gap is not None
        self.assertGreaterEqual(l4.galore_update_gap, 300)

        upcycler = drv.SyntheticQwen4PHOTONUpcycler(_make_tiny_plan())
        audit = drv.audit_qwen4_fp8_linears(upcycler.linear_descriptors())
        eligible = set(audit["eligible_names"])
        self.assertIn("levels.0.encoder.layers.0.self_attn.q_proj", eligible)
        self.assertIn("levels.0.decoder.layers.0.mlp.down_proj", eligible)
        for protected in (
            "engram_bridge.encoder_engram_proj",
            "engram_bridge.decoder_engram_proj",
            "engram_bridge.hc_trunk_proj",
            "engram_bridge.trunk_moe.switch_mlp.gate_proj",
            "levels.0.encoder.layers.0.input_layernorm",
            "lm_head",
        ):
            self.assertNotIn(protected, eligible)

    def test_config_export_matches_photon_configuration_schema(self) -> None:
        plan = drv.Qwen4UpcyclePlan()
        cfg = drv.build_qwen4_photon_config(plan)
        with tempfile.TemporaryDirectory() as tmp:
            path = drv.export_qwen4_photon_config(Path(tmp), cfg)
            loaded: drv.PHOTONConfigJSON = json.loads(path.read_text(encoding="utf-8"))
        drv.validate_photon_config_json(loaded)
        self.assertEqual(loaded["model_type"], "photon")
        self.assertEqual(loaded["levels"], 2)
        self.assertEqual(loaded["chunk_factors"], [4, 4])
        self.assertEqual(loaded["conditioning_lengths"], [2, 2])
        self.assertEqual(loaded["encoder_embed_dim"], 512)
        self.assertEqual(len(loaded["moe_specs"]), loaded["levels"])
        self.assertEqual(
            set(loaded["engram_spec"].keys()),
            {
                "ngram_orders",
                "hash_head_count",
                "table_slots",
                "sub_dim",
                "frozen_at_one_x",
                "attach_to_encoder",
                "attach_to_local_decoder",
            },
        )
        moe0 = loaded["moe_specs"][0]
        self.assertIsNotNone(moe0)
        assert moe0 is not None
        self.assertEqual(
            set(moe0.keys()),
            {
                "num_experts",
                "num_experts_per_tok",
                "moe_intermediate_dim",
                "shared_expert_intermediate_dim",
                "score_function",
                "norm_topk_prob",
                "routed_scaling_factor",
            },
        )
        bridge = drv.build_qwen4_bridge_spec(plan)
        self.assertEqual(bridge["photon_compression_factor"], 16)
        self.assertEqual(bridge["routed_expert_bits"], 4)
        self.assertTrue(bridge["freeze_routed_experts"])

        bad = drv.build_qwen4_photon_config(plan)
        bad["chunk_factors"] = [4]
        with self.assertRaises(ValueError):
            drv.validate_photon_config_json(bad)

    def test_parameter_partition_freezes_experts_and_engram_table(self) -> None:
        upcycler = drv.SyntheticQwen4PHOTONUpcycler(_make_tiny_plan())
        report = drv.partition_qwen4_upcycle_parameters(upcycler.all_parameter_keys())
        self.assertEqual(report["expert_trainable_count"], 0)
        self.assertEqual(report["engram_table_trainable_count"], 0)
        self.assertEqual(report["frozen_engram_keys"], ["engram_bridge.engram_table.embedding"])
        self.assertEqual(len(report["frozen_expert_keys"]), 3)
        self.assertIn("engram_bridge.encoder_engram_proj.weight", report["trainable_keys"])
        self.assertIn("engram_bridge.decoder_engram_proj.weight", report["trainable_keys"])
        self.assertIn("engram_bridge.encoder_engram_gate", report["trainable_keys"])
        self.assertIn("engram_bridge.decoder_engram_gate", report["trainable_keys"])

    def test_synthetic_step_has_zero_frozen_grads_and_finite_decreasing_loss(self) -> None:
        plan = _make_tiny_plan()
        upcycler = drv.SyntheticQwen4PHOTONUpcycler(plan, seed=7)
        rng = random.Random(42)
        tokens: drv.IntMatrix = [[3, 5, 9, 11, 14, 17, 21, 25]]
        hc_in = _rand_tensor_4d(rng, 1, 1, plan.hc_stream_count, plan.hidden_dim)
        tgt_enc = _rand_tensor_3d(rng, 1, 8, plan.encoder_embed_dim)
        tgt_dec = _rand_tensor_3d(rng, 1, 8, plan.hidden_dim)
        tgt_trunk = _rand_tensor_3d(rng, 1, 1, plan.hidden_dim)

        losses: list[float] = []
        for step_idx in range(1, 6):
            metrics = upcycler.train_step(tokens, hc_in, tgt_enc, tgt_dec, tgt_trunk, lr=0.05)
            self.assertEqual(metrics["step"], step_idx)
            self.assertTrue(metrics["finite"])
            self.assertEqual(metrics["expert_grad_tensors"], 0)
            self.assertEqual(metrics["engram_table_grad_tensors"], 0)
            self.assertEqual(metrics["trainable_grad_tensors"], 7)
            self.assertGreater(metrics["trainable_grad_norm"], 0.0)
            self.assertTrue(metrics["expert_weights_unchanged"])
            self.assertTrue(metrics["engram_table_unchanged"])
            losses.append(metrics["loss"])
        self.assertLess(losses[-1], losses[0])

    def test_engram_lookup_prefill_matches_step_by_step_and_chunked(self) -> None:
        plan = _make_tiny_plan()
        upcycler = drv.SyntheticQwen4PHOTONUpcycler(plan, seed=1352)
        for length in (1, 4, 5, 9, 17):
            tokens: drv.IntMatrix = [
                [(i * 7 + 3) % plan.vocab_size for i in range(length)],
                [(i * 11 + 5) % plan.vocab_size for i in range(length)],
            ]
            full = upcycler.lookup_one_x_engram(tokens)
            step_cache = drv.PureEngramStepCache(max_order=max(plan.ngram_orders))
            streamed: drv.FloatTensor3D = [[] for _ in tokens]
            for pos in range(length):
                piece = upcycler.lookup_one_x_engram([[row[pos]] for row in tokens], cache=step_cache)
                for b in range(len(tokens)):
                    streamed[b].extend(piece[b])
            self.assertEqual(full, streamed)
            self.assertEqual(step_cache.offset, length)
            if length > 2:
                chunk_cache = drv.PureEngramStepCache(max_order=max(plan.ngram_orders))
                chunked = upcycler.lookup_one_x_engram([row[:2] for row in tokens], cache=chunk_cache)
                for pos in range(2, length):
                    piece = upcycler.lookup_one_x_engram([[row[pos]] for row in tokens], cache=chunk_cache)
                    for b in range(len(tokens)):
                        chunked[b].extend(piece[b])
                self.assertEqual(full, chunked)
                self.assertEqual(chunk_cache.offset, length)

    @unittest.skipUnless(drv.HAS_TORCH and drv.HAS_ENGRAM_BRIDGE, "requires torch and numpy")
    def test_torch_engram_upcycle_step(self) -> None:
        plan = _make_tiny_plan()
        recipe = drv.select_gpu_recipe("H100")
        metrics = drv.run_torch_engram_upcycle_step(plan, recipe)
        self.assertTrue(metrics["finite"])
        self.assertEqual(metrics["expert_grad_tensors"], 0)
        self.assertEqual(metrics["engram_table_grad_tensors"], 0)
        self.assertTrue(metrics["expert_weights_unchanged"])
        self.assertTrue(metrics["engram_table_unchanged"])

    def test_cli_dry_run_exports_config(self) -> None:
        self.assertEqual(drv.main(["--gpu", "H100"]), 2)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = drv.main(["--gpu", "H100", "--export-config", tmp, "--dry-run"])
            self.assertEqual(rc, 0)
            summary: drv.UpcycleArtifactSummary = json.loads(buf.getvalue())
            self.assertEqual(summary["execution_mode"], "synthetic_toy")
            self.assertTrue(summary["synthetic"])
            self.assertEqual(summary["gpu"], "H100")
            self.assertTrue(summary["use_fp8_dynamic"])
            self.assertEqual(summary["partition"]["expert_trainable_count"], 0)
            self.assertEqual(summary["partition"]["engram_table_trainable_count"], 0)
            self.assertTrue(Path(summary["config_path"]).is_file())

            real_dir = tmp_path / "real"
            real_dir.mkdir()
            alias_dir = tmp_path / "alias"
            alias_dir.symlink_to(real_dir)
            cfg = drv.build_qwen4_photon_config(_make_tiny_plan())
            with self.assertRaises(ValueError):
                drv.export_qwen4_photon_config(alias_dir / "new", cfg)
            self.assertFalse((real_dir / "new").exists())

            existing = real_dir / "existing.json"
            existing.write_text("keep-me\n", encoding="utf-8")
            cfg_link = real_dir / "config.json"
            cfg_link.symlink_to(existing)
            with self.assertRaises(ValueError):
                drv.export_qwen4_photon_config(real_dir, cfg)
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep-me\n")


if __name__ == "__main__":
    unittest.main()
