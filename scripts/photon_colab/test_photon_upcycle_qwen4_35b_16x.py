#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import io
import json
from contextlib import redirect_stderr, redirect_stdout
import math
import os
from pathlib import Path
import random
import struct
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


def _pack_f32(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _pack_u32(values: list[int]) -> bytes:
    return struct.pack(f"<{len(values)}I", *values)


def _pack_bf16_bits(values: list[int]) -> bytes:
    return struct.pack(f"<{len(values)}H", *values)


def _write_test_safetensors(
    path: Path,
    tensors: dict[str, tuple[drv.SafetensorsDType, tuple[int, ...], bytes]],
) -> None:
    recs: dict[str, drv.RawTensorRecord] = {
        name: drv.RawTensorRecord(name=name, dtype=dtype, shape=shape, raw=raw, source_shard=path.name)
        for name, (dtype, shape, raw) in tensors.items()
    }
    path.write_bytes(drv._build_safetensors_bytes(recs, {"format": "pt"}))


def _read_test_safetensors(
    path: Path,
) -> dict[str, tuple[drv.SafetensorsDType, tuple[int, ...], bytes]]:
    fd = os.open(path, os.O_RDONLY)
    try:
        file_size = os.fstat(fd).st_size
        entries, data_base = drv._parse_safetensors_header(fd, file_size, path.name)
        out: dict[str, tuple[drv.SafetensorsDType, tuple[int, ...], bytes]] = {}
        for name, entry in entries.items():
            os.lseek(fd, data_base + entry.start, os.SEEK_SET)
            raw = drv._read_exact(fd, entry.end - entry.start, f"{path.name}:{name}")
            out[name] = (entry.dtype, entry.shape, raw)
        return out
    finally:
        os.close(fd)


def _tiny_qwen4_donor_config() -> dict[str, object]:
    return {
        "model_type": "qwen4_moe",
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 512,
        "tie_word_embeddings": False,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 8,
        "hc_stream_count": 2,
        "levels": 2,
        "chunk_factors": [4, 4],
        "conditioning_lengths": [2, 2],
        "engram_spec": {
            "ngram_orders": [2, 3],
            "hash_head_count": 2,
            "table_slots": 32,
            "sub_dim": 4,
            "frozen_at_one_x": True,
            "attach_to_encoder": True,
            "attach_to_local_decoder": True,
        },
    }


def _build_two_shard_donor(
    donor_dir: Path,
    *,
    seed: int = 19,
) -> tuple[dict[str, tuple[drv.SafetensorsDType, tuple[int, ...], bytes]], dict[str, bytes]]:
    rng = random.Random(seed)
    donor_dir.mkdir(parents=True, exist_ok=True)
    (donor_dir / "config.json").write_text(
        json.dumps(_tiny_qwen4_donor_config(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    embed_raw = _pack_f32([rng.gauss(0.0, 0.2) for _ in range(64 * 16)])
    exp0_gate_bf16 = _pack_bf16_bits([0x3C00 | (i % 0x007F) for i in range(16 * 16)])
    exp0_up_u32 = _pack_u32([(i * 2654435761) & 0xFFFFFFFF for i in range(16 * 4)])
    exp1_down_f32 = _pack_f32([rng.gauss(0.0, 0.1) for _ in range(16 * 16)])
    q_proj_f32 = _pack_f32([rng.gauss(0.0, 0.1) for _ in range(16 * 16)])
    engram_raw = _pack_f32([rng.gauss(0.0, 0.05) for _ in range(4 * 32 * 4)])

    shard1_name = "model-00001-of-00002.safetensors"
    shard2_name = "model-00002-of-00002.safetensors"
    shard1: dict[str, tuple[drv.SafetensorsDType, tuple[int, ...], bytes]] = {
        "model.embed_tokens.weight": ("F32", (64, 16), embed_raw),
        "model.layers.0.mlp.experts.0.gate_proj.weight": ("BF16", (16, 16), exp0_gate_bf16),
        "model.layers.0.mlp.experts.0.up_proj.weight": ("U32", (16, 4), exp0_up_u32),
    }
    shard2: dict[str, tuple[drv.SafetensorsDType, tuple[int, ...], bytes]] = {
        "model.layers.1.mlp.switch_mlp.down_proj.weight": ("F32", (16, 16), exp1_down_f32),
        "model.layers.1.self_attn.q_proj.weight": ("F32", (16, 16), q_proj_f32),
        "engram_bridge.engram_table.embedding": ("F32", (4, 32, 4), engram_raw),
    }
    _write_test_safetensors(donor_dir / shard1_name, shard1)
    _write_test_safetensors(donor_dir / shard2_name, shard2)
    weight_map: dict[str, str] = {}
    for k in shard1:
        weight_map[k] = shard1_name
    for k in shard2:
        weight_map[k] = shard2_name
    (donor_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    frozen_expected: dict[str, tuple[drv.SafetensorsDType, tuple[int, ...], bytes]] = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": shard1["model.layers.0.mlp.experts.0.gate_proj.weight"],
        "model.layers.0.mlp.experts.0.up_proj.weight": shard1["model.layers.0.mlp.experts.0.up_proj.weight"],
        "model.layers.1.mlp.switch_mlp.down_proj.weight": shard2["model.layers.1.mlp.switch_mlp.down_proj.weight"],
        "engram_bridge.engram_table.embedding": shard2["engram_bridge.engram_table.embedding"],
    }
    shard_bytes = {
        shard1_name: (donor_dir / shard1_name).read_bytes(),
        shard2_name: (donor_dir / shard2_name).read_bytes(),
    }
    return frozen_expected, shard_bytes


def _run_cli_capture(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with redirect_stdout(out_buf), redirect_stderr(err_buf):
        rc = drv.main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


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

    def test_real_multi_shard_donor_upcycle_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            donor_dir = tmp_path / "donor"
            out_dir = tmp_path / "exported"
            corpus_path = tmp_path / "corpus.jsonl"
            frozen_expected, shard_bytes = _build_two_shard_donor(donor_dir)
            corpus_path.write_text(
                json.dumps({"input_ids": [1, 5, 9, 13, 17, 21, 25, 29]}) + "\n"
                + json.dumps({"tokens": [2, 6, 10, 14, 18, 22, 26, 30]}) + "\n",
                encoding="utf-8",
            )

            rc, stdout, stderr = _run_cli_capture(
                [
                    "--gpu", "H100",
                    "--donor-dir", str(donor_dir),
                    "--export-config", str(out_dir),
                    "--corpus-jsonl", str(corpus_path),
                    "--steps", "4",
                    "--seed", "1352",
                ]
            )
            self.assertEqual(rc, 0, stderr)
            summary: drv.RealUpcycleArtifactSummary = json.loads(stdout)
            self.assertEqual(summary["execution_mode"], "real")
            self.assertIs(summary["synthetic"], False)
            self.assertEqual(summary["donor_shards_read"], 2)
            self.assertEqual(summary["donor_tensors_read"], 6)
            self.assertEqual(summary["partition"]["expert_trainable_count"], 0)
            self.assertEqual(summary["partition"]["engram_table_trainable_count"], 0)
            self.assertEqual(len(summary["step_metrics"]), 4)
            for metrics in summary["step_metrics"]:
                self.assertTrue(metrics["finite"])
                self.assertEqual(metrics["expert_grad_tensors"], 0)
                self.assertEqual(metrics["engram_table_grad_tensors"], 0)
                self.assertTrue(metrics["expert_weights_unchanged"])
                self.assertTrue(metrics["engram_table_unchanged"])
            self.assertLess(summary["step_metrics"][-1]["loss"], summary["step_metrics"][0]["loss"])

            cfg_bytes = (out_dir / "config.json").read_bytes()
            loaded_cfg: drv.PHOTONConfigJSON = json.loads(cfg_bytes.decode("utf-8"))
            drv.validate_photon_config_json(loaded_cfg)
            self.assertEqual(loaded_cfg["model_type"], "photon")
            self.assertEqual(loaded_cfg["hidden_dim"], 16)
            self.assertEqual(loaded_cfg["encoder_embed_dim"], 4)
            self.assertEqual(
                set(loaded_cfg["engram_spec"].keys()),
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

            weights_path = out_dir / "model.safetensors"
            exported_tensors = _read_test_safetensors(weights_path)
            for key, (exp_dtype, exp_shape, exp_raw) in frozen_expected.items():
                self.assertIn(key, exported_tensors)
                got_dtype, got_shape, got_raw = exported_tensors[key]
                self.assertEqual(got_dtype, exp_dtype)
                self.assertEqual(got_shape, exp_shape)
                self.assertEqual(got_raw, exp_raw)

            expected_trainable_shapes: dict[str, tuple[int, ...]] = {
                "engram_bridge.encoder_engram_norm.weight": (16,),
                "engram_bridge.encoder_engram_proj.weight": (4, 16),
                "engram_bridge.encoder_engram_gate": (1, 1, 4),
                "engram_bridge.decoder_engram_norm.weight": (16,),
                "engram_bridge.decoder_engram_proj.weight": (16, 16),
                "engram_bridge.decoder_engram_gate": (1, 1, 16),
                "engram_bridge.hc_trunk_norm.weight": (32,),
                "engram_bridge.hc_trunk_proj.weight": (16, 32),
            }
            for key, exp_shape in expected_trainable_shapes.items():
                self.assertIn(key, exported_tensors)
                self.assertIn(key, summary["updated_keys"])
                dtype, shape, raw = exported_tensors[key]
                self.assertEqual(dtype, "F32")
                self.assertEqual(shape, exp_shape)
                vals = drv._decode_float_raw(dtype, raw)
                self.assertTrue(all(math.isfinite(v) for v in vals))

            manifest: drv.RealUpcycleManifestJSON = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["execution_mode"], "real")
            self.assertIs(manifest["synthetic"], False)
            self.assertEqual(manifest["config_schema"], "PHOTONConfiguration+PHOTONEngramSpec")
            weights_bytes = weights_path.read_bytes()
            self.assertEqual(manifest["files"]["config.json"]["byte_count"], len(cfg_bytes))
            self.assertEqual(manifest["files"]["config.json"]["sha256"], hashlib.sha256(cfg_bytes).hexdigest())
            self.assertEqual(manifest["files"]["model.safetensors"]["byte_count"], len(weights_bytes))
            self.assertEqual(
                manifest["files"]["model.safetensors"]["sha256"],
                hashlib.sha256(weights_bytes).hexdigest(),
            )
            for shard_digest in manifest["donor_shards"]:
                raw_shard = shard_bytes[shard_digest["filename"]]
                self.assertEqual(shard_digest["byte_count"], len(raw_shard))
                self.assertEqual(shard_digest["sha256"], hashlib.sha256(raw_shard).hexdigest())
            for entry in manifest["tensors"]:
                _, _, raw = exported_tensors[entry["name"]]
                self.assertEqual(entry["byte_count"], len(raw))
                self.assertEqual(entry["sha256"], hashlib.sha256(raw).hexdigest())

    def test_real_single_shard_donor_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            donor_dir = tmp_path / "single"
            donor_dir.mkdir()
            (donor_dir / "config.json").write_text(
                json.dumps(_tiny_qwen4_donor_config(), indent=2) + "\n",
                encoding="utf-8",
            )
            rng = random.Random(3)
            _write_test_safetensors(
                donor_dir / "model.safetensors",
                {
                    "model.embed_tokens.weight": ("F32", (64, 16), _pack_f32([rng.gauss(0.0, 0.1) for _ in range(64 * 16)])),
                    "model.layers.0.mlp.experts.0.gate_proj.weight": (
                        "F32",
                        (16, 16),
                        _pack_f32([rng.gauss(0.0, 0.1) for _ in range(16 * 16)]),
                    ),
                },
            )
            out_a = tmp_path / "out_a"
            out_b = tmp_path / "out_b"
            corpus_path = tmp_path / "corpus.jsonl"
            corpus_path.write_text(
                json.dumps({"input_ids": [1, 5, 9, 13, 17, 21, 25, 29]}) + "\n",
                encoding="utf-8",
            )
            rc_a, _, err_a = _run_cli_capture(
                [
                    "--donor-dir", str(donor_dir),
                    "--export-config", str(out_a),
                    "--corpus-jsonl", str(corpus_path),
                    "--steps", "2",
                    "--seed", "99",
                ]
            )
            rc_b, _, err_b = _run_cli_capture(
                [
                    "--donor-dir", str(donor_dir),
                    "--export-config", str(out_b),
                    "--corpus-jsonl", str(corpus_path),
                    "--steps", "2",
                    "--seed", "99",
                ]
            )
            self.assertEqual(rc_a, 0, err_a)
            self.assertEqual(rc_b, 0, err_b)
            self.assertEqual((out_a / "model.safetensors").read_bytes(), (out_b / "model.safetensors").read_bytes())

    def test_real_donor_fail_closed_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "out"

            rc, _, _ = _run_cli_capture(["--donor-dir", str(tmp_path / "missing"), "--export-config", str(out_dir)])
            self.assertEqual(rc, 2)

            base_donor = tmp_path / "base"
            _build_two_shard_donor(base_donor)
            rc, _, _ = _run_cli_capture(["--donor-dir", str(base_donor)])
            self.assertEqual(rc, 2)
            rc, _, _ = _run_cli_capture(["--donor-dir", str(base_donor), "--export-config", str(out_dir), "--dry-run"])
            self.assertEqual(rc, 2)
            rc, _, _ = _run_cli_capture(["--donor-dir", str(base_donor), "--export-config", str(out_dir), "--synthetic"])
            self.assertEqual(rc, 2)
            rc, _, _ = _run_cli_capture(["--donor-dir", str(base_donor), "--export-config", str(out_dir), "--steps", "0"])
            self.assertEqual(rc, 2)

            link_donor = tmp_path / "donor_link"
            link_donor.symlink_to(base_donor)
            rc, _, _ = _run_cli_capture(["--donor-dir", str(link_donor), "--export-config", str(out_dir)])
            self.assertEqual(rc, 2)

            no_cfg = tmp_path / "no_cfg"
            _build_two_shard_donor(no_cfg)
            (no_cfg / "config.json").unlink()
            rc, _, _ = _run_cli_capture(["--donor-dir", str(no_cfg), "--export-config", str(out_dir)])
            self.assertEqual(rc, 2)

            missing_shard = tmp_path / "missing_shard"
            _build_two_shard_donor(missing_shard)
            (missing_shard / "model-00002-of-00002.safetensors").unlink()
            rc, _, _ = _run_cli_capture(["--donor-dir", str(missing_shard), "--export-config", str(out_dir)])
            self.assertEqual(rc, 2)

            bad_idx = tmp_path / "bad_idx"
            _build_two_shard_donor(bad_idx)
            (bad_idx / "model.safetensors.index.json").write_text("{not-json", encoding="utf-8")
            rc, _, _ = _run_cli_capture(["--donor-dir", str(bad_idx), "--export-config", str(out_dir)])
            self.assertEqual(rc, 2)

            for label, bad_target in (
                ("rel_escape", "../escape.safetensors"),
                ("abs_escape", "/etc/passwd.safetensors"),
                ("backslash", "sub\\model.safetensors"),
            ):
                esc_dir = tmp_path / label
                _build_two_shard_donor(esc_dir)
                (esc_dir / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"model.layers.0.mlp.experts.0.w": bad_target}}),
                    encoding="utf-8",
                )
                rc, _, _ = _run_cli_capture(["--donor-dir", str(esc_dir), "--export-config", str(out_dir)])
                self.assertEqual(rc, 2, label)

            sym_shard = tmp_path / "sym_shard"
            _build_two_shard_donor(sym_shard)
            real_s2 = tmp_path / "outside.safetensors"
            real_s2.write_bytes((sym_shard / "model-00002-of-00002.safetensors").read_bytes())
            (sym_shard / "model-00002-of-00002.safetensors").unlink()
            (sym_shard / "model-00002-of-00002.safetensors").symlink_to(real_s2)
            rc, _, _ = _run_cli_capture(["--donor-dir", str(sym_shard), "--export-config", str(out_dir)])
            self.assertEqual(rc, 2)

            corrupt_dir = tmp_path / "corrupt"
            _build_two_shard_donor(corrupt_dir)
            (corrupt_dir / "model-00001-of-00002.safetensors").write_bytes(b"\x10\x00\x00")
            rc, _, _ = _run_cli_capture(["--donor-dir", str(corrupt_dir), "--export-config", str(out_dir)])
            self.assertEqual(rc, 2)

            overlap_dir = tmp_path / "overlap"
            overlap_dir.mkdir()
            (overlap_dir / "config.json").write_text(json.dumps(_tiny_qwen4_donor_config()), encoding="utf-8")
            hdr = json.dumps(
                {
                    "model.layers.0.mlp.experts.0.a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                    "model.layers.0.mlp.experts.0.b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
                }
            ).encode("utf-8")
            (overlap_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 12)
            rc, _, _ = _run_cli_capture(["--donor-dir", str(overlap_dir), "--export-config", str(out_dir)])
            self.assertEqual(rc, 2)

            nan_dir = tmp_path / "nan_donor"
            nan_dir.mkdir()
            (nan_dir / "config.json").write_text(json.dumps(_tiny_qwen4_donor_config()), encoding="utf-8")
            _write_test_safetensors(
                nan_dir / "model.safetensors",
                {"model.layers.0.mlp.experts.0.w": ("F32", (2,), _pack_f32([1.0, float("nan")]))},
            )
            rc, _, _ = _run_cli_capture(["--donor-dir", str(nan_dir), "--export-config", str(out_dir)])
            self.assertEqual(rc, 2)

            bf16_inf_dir = tmp_path / "bf16_inf"
            bf16_inf_dir.mkdir()
            (bf16_inf_dir / "config.json").write_text(json.dumps(_tiny_qwen4_donor_config()), encoding="utf-8")
            _write_test_safetensors(
                bf16_inf_dir / "model.safetensors",
                {"model.layers.0.mlp.experts.0.w": ("BF16", (2,), _pack_bf16_bits([0x3F80, 0x7F80]))},
            )
            rc, _, _ = _run_cli_capture(["--donor-dir", str(bf16_inf_dir), "--export-config", str(out_dir)])
            self.assertEqual(rc, 2)

            no_exp_dir = tmp_path / "no_exp"
            no_exp_dir.mkdir()
            (no_exp_dir / "config.json").write_text(json.dumps(_tiny_qwen4_donor_config()), encoding="utf-8")
            _write_test_safetensors(
                no_exp_dir / "model.safetensors",
                {"model.layers.0.self_attn.q_proj.weight": ("F32", (2, 2), _pack_f32([1.0, 2.0, 3.0, 4.0]))},
            )
            rc, _, _ = _run_cli_capture(["--donor-dir", str(no_exp_dir), "--export-config", str(out_dir)])
            self.assertEqual(rc, 2)

            bad_corpus = tmp_path / "bad_corpus.jsonl"
            bad_corpus.write_text(json.dumps({"input_ids": [0, 999]}) + "\n", encoding="utf-8")
            rc, _, _ = _run_cli_capture(
                ["--donor-dir", str(base_donor), "--export-config", str(out_dir), "--corpus-jsonl", str(bad_corpus)]
            )
            self.assertEqual(rc, 2)

            link_corpus = tmp_path / "link_corpus.jsonl"
            real_corpus = tmp_path / "real_corpus.jsonl"
            real_corpus.write_text(json.dumps({"input_ids": [0, 1, 2]}) + "\n", encoding="utf-8")
            link_corpus.symlink_to(real_corpus)
            rc, _, _ = _run_cli_capture(
                ["--donor-dir", str(base_donor), "--export-config", str(out_dir), "--corpus-jsonl", str(link_corpus)]
            )
            self.assertEqual(rc, 2)

            rc, _, err_no_corpus = _run_cli_capture(
                ["--donor-dir", str(base_donor), "--export-config", str(out_dir), "--steps", "1"]
            )
            self.assertEqual(rc, 2)
            self.assertIn("corpus-jsonl", err_no_corpus)

            no_embed_dir = tmp_path / "no_embed"
            no_embed_dir.mkdir()
            (no_embed_dir / "config.json").write_text(json.dumps(_tiny_qwen4_donor_config()), encoding="utf-8")
            _write_test_safetensors(
                no_embed_dir / "model.safetensors",
                {
                    "model.layers.0.mlp.experts.0.gate_proj.weight": (
                        "F32",
                        (16, 16),
                        _pack_f32([0.1] * (16 * 16)),
                    )
                },
            )
            rc, _, err_no_embed = _run_cli_capture(
                [
                    "--donor-dir", str(no_embed_dir),
                    "--export-config", str(out_dir),
                    "--corpus-jsonl", str(real_corpus),
                    "--steps", "1",
                ]
            )
            self.assertEqual(rc, 2)
            self.assertIn("embed_tokens.weight", err_no_embed)

            bad_embed_dir = tmp_path / "bad_embed_dtype"
            bad_embed_dir.mkdir()
            (bad_embed_dir / "config.json").write_text(json.dumps(_tiny_qwen4_donor_config()), encoding="utf-8")
            _write_test_safetensors(
                bad_embed_dir / "model.safetensors",
                {
                    "model.embed_tokens.weight": ("U32", (64, 16), _pack_u32([1] * (64 * 16))),
                    "model.layers.0.mlp.experts.0.gate_proj.weight": (
                        "F32",
                        (16, 16),
                        _pack_f32([0.1] * (16 * 16)),
                    ),
                },
            )
            rc, _, err_bad_embed = _run_cli_capture(
                [
                    "--donor-dir", str(bad_embed_dir),
                    "--export-config", str(out_dir),
                    "--corpus-jsonl", str(real_corpus),
                    "--steps", "1",
                ]
            )
            self.assertEqual(rc, 2)
            self.assertIn("dtype", err_bad_embed)

            suffix_embed_dir = tmp_path / "suffix_embed"
            suffix_embed_dir.mkdir()
            (suffix_embed_dir / "config.json").write_text(json.dumps(_tiny_qwen4_donor_config()), encoding="utf-8")
            _write_test_safetensors(
                suffix_embed_dir / "model.safetensors",
                {
                    "not_embed_tokens.weight": ("F32", (64, 16), _pack_f32([0.1] * (64 * 16))),
                    "model.layers.0.mlp.experts.0.gate_proj.weight": (
                        "F32",
                        (16, 16),
                        _pack_f32([0.1] * (16 * 16)),
                    ),
                },
            )
            rc, _, err_suffix = _run_cli_capture(
                [
                    "--donor-dir", str(suffix_embed_dir),
                    "--export-config", str(out_dir),
                    "--corpus-jsonl", str(real_corpus),
                    "--steps", "1",
                ]
            )
            self.assertEqual(rc, 2)
            self.assertIn("embed_tokens.weight", err_suffix)

            dup_embed_dir = tmp_path / "dup_embed"
            dup_embed_dir.mkdir()
            (dup_embed_dir / "config.json").write_text(json.dumps(_tiny_qwen4_donor_config()), encoding="utf-8")
            _write_test_safetensors(
                dup_embed_dir / "model.safetensors",
                {
                    "model.embed_tokens.weight": ("F32", (64, 16), _pack_f32([1.0] * (64 * 16))),
                    "other.embed_tokens.weight": ("F32", (64, 16), _pack_f32([2.0] * (64 * 16))),
                    "model.layers.0.mlp.experts.0.gate_proj.weight": (
                        "F32",
                        (16, 16),
                        _pack_f32([0.1] * (16 * 16)),
                    ),
                },
            )
            rc, _, err_dup = _run_cli_capture(
                [
                    "--donor-dir", str(dup_embed_dir),
                    "--export-config", str(out_dir),
                    "--corpus-jsonl", str(real_corpus),
                    "--steps", "1",
                ]
            )
            self.assertEqual(rc, 2)
            self.assertIn("Ambiguous", err_dup)


if __name__ == "__main__":
    unittest.main()
