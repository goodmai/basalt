#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
from typing import Final
import unittest

SCRIPT_DIR: Final[Path] = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import photon_turbo_upcycle as runner  # noqa: E402
import turbo_photon_ops as ops  # noqa: E402


class TestSoftcapCCEKLParity(unittest.TestCase):
    def test_chunked_softcap_cce_top64_kl_matches_dense_fp32_reference(self) -> None:
        hidden, head_w, targets, top_indices, top_probs = runner.make_synthetic_eval_problem(
            seed=1351,
            num_tokens=18,
            hidden_dim=12,
            vocab_size=128,
            top_k=64,
        )
        rho1_weights = ops.compute_rho1_token_weights_py(
            [0.4 + (i % 7) * 0.3 for i in range(18)],
            [0.5 for _ in range(18)],
            top_frac=0.5,
            boundary_stride=4,
        )
        for chunk_tokens in (1, 5, 18):
            for vocab_tile in (11, 32, 128):
                for weights in (None, rho1_weights):
                    got = runner.chunked_softcap_cce_topk_kl(
                        hidden,
                        head_w,
                        targets,
                        top_indices,
                        top_probs,
                        softcap=30.0,
                        temperature=1.25,
                        chunk_tokens=chunk_tokens,
                        vocab_tile_size=vocab_tile,
                        tok_weights=weights,
                        fp32_round=True,
                    )
                    ref_ce, ref_kl, ref_rkl = runner.dense_fp32_softcap_cce_topk_kl_reference(
                        hidden,
                        head_w,
                        targets,
                        top_indices,
                        top_probs,
                        softcap=30.0,
                        temperature=1.25,
                        tok_weights=weights,
                    )
                    self.assertFalse(got["allocated_dense_logits"])
                    self.assertLess(abs(got["ce"] - ref_ce), 1e-3)
                    self.assertLess(abs(got["kl"] - ref_kl), 1e-3)
                    self.assertLess(abs(got["rkl"] - ref_rkl), 1e-3)


class TestStageFreezeMasksAndSchedule(unittest.TestCase):
    def test_stage_1_2_3_freeze_masks_and_wsd_curve(self) -> None:
        names = (
            "levels.0.chunker.proj",
            "levels.0.converter.proj",
            "levels.1.encoder.layers.0.self_attn.q_proj",
            "lm_head.weight",
        )
        s1 = runner.build_stage_step_plan("stage1_codec_warmup", progress=0.2)
        self.assertTrue(s1["freeze_mask"]["trunk_frozen"])
        self.assertFalse(s1["freeze_mask"]["codec_frozen"])
        self.assertTrue(s1["freeze_mask"]["lm_head_frozen"])
        self.assertTrue(s1["uses_lm_head"])
        m1 = runner.apply_freeze_mask_to_names(names, s1["freeze_mask"])
        self.assertTrue(m1["levels.0.chunker.proj"])
        self.assertFalse(m1["levels.1.encoder.layers.0.self_attn.q_proj"])
        self.assertFalse(m1["lm_head.weight"])

        s2 = runner.build_stage_step_plan("stage2_latent_jepa", progress=0.5)
        self.assertFalse(s2["freeze_mask"]["trunk_frozen"])
        self.assertTrue(s2["freeze_mask"]["codec_frozen"])
        self.assertTrue(s2["freeze_mask"]["lm_head_frozen"])
        self.assertFalse(s2["uses_lm_head"])
        self.assertFalse(s2["uses_local_decoder"])
        self.assertEqual(s2["jepa_weight"], 1.0)
        self.assertEqual(s2["kl_weight"], 0.0)
        m2 = runner.apply_freeze_mask_to_names(names, s2["freeze_mask"])
        self.assertFalse(m2["levels.0.chunker.proj"])
        self.assertTrue(m2["levels.1.encoder.layers.0.self_attn.q_proj"])
        self.assertFalse(m2["lm_head.weight"])

        s3 = runner.build_stage_step_plan("stage3_rho1_decode", progress=0.9)
        self.assertFalse(s3["freeze_mask"]["trunk_frozen"])
        self.assertFalse(s3["freeze_mask"]["codec_frozen"])
        self.assertFalse(s3["freeze_mask"]["lm_head_frozen"])
        self.assertEqual(s3["rho1_keep_fraction"], 0.5)
        self.assertTrue(s3["boundary_protected"])
        self.assertAlmostEqual(runner.wsd_learning_rate_scale(0.0), 0.0, places=6)
        self.assertAlmostEqual(runner.wsd_learning_rate_scale(0.5), 1.0, places=6)
        self.assertAlmostEqual(runner.wsd_learning_rate_scale(0.9), 0.5, places=4)
        self.assertAlmostEqual(runner.wsd_learning_rate_scale(1.0), 0.0, places=6)

        jepa_zero = runner.compute_stage2_latent_jepa_loss(((1.0, 2.0),), ((1.0, 2.0),))
        self.assertEqual(jepa_zero, 0.0)
        jepa_pos = runner.compute_stage2_latent_jepa_loss(((1.0, 4.0),), ((1.0, 2.0),))
        self.assertAlmostEqual(jepa_pos, 2.0, places=6)


class TestDiLoCoAndSidecarAndCLI(unittest.TestCase):
    def test_diloco_outer_nesterov_step_determinism(self) -> None:
        init = runner.DiLoCoOuterState(
            global_params={"trunk": (1.0, -2.0)},
            velocity={"trunk": (0.0, 0.0)},
        )
        w1: runner.ParamVectors = {"trunk": (0.8, -1.6)}
        w2: runner.ParamVectors = {"trunk": (0.6, -2.0)}
        step1 = runner.diloco_nesterov_step(init, [w1, w2], outer_lr=0.7, momentum=0.9)
        step1_repeat = runner.diloco_nesterov_step(init, [w1, w2], outer_lr=0.7, momentum=0.9)
        self.assertEqual(step1, step1_repeat)
        self.assertEqual(step1.sync_count, 1)
        expected_v0 = 0.3
        expected_g0 = 1.0 - 0.7 * (0.3 + 0.9 * expected_v0)
        expected_v1 = -0.2
        expected_g1 = -2.0 - 0.7 * (-0.2 + 0.9 * expected_v1)
        self.assertAlmostEqual(step1.velocity["trunk"][0], expected_v0, places=9)
        self.assertAlmostEqual(step1.velocity["trunk"][1], expected_v1, places=9)
        self.assertAlmostEqual(step1.global_params["trunk"][0], expected_g0, places=9)
        self.assertAlmostEqual(step1.global_params["trunk"][1], expected_g1, places=9)

    def test_trainer_and_sidecar_emit_valid_manifest_and_heartbeat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sync_dir = tmp_path / "diloco_sync"
            train_out = tmp_path / "trainer"
            cfg = runner.parse_args(
                [
                    "--synthetic",
                    "--run-id",
                    "test-turbo-1351",
                    "--steps",
                    "2",
                    "--diloco-inner-steps",
                    "2",
                    "--diloco-sync-uri",
                    f"file://{sync_dir}",
                    "--fp8-te",
                    "--output-dir",
                    str(train_out),
                ]
            )
            manifest = runner.run_trainer(cfg)
            manifest_path = train_out / "turbo_run_manifest.json"
            self.assertTrue(manifest_path.exists())
            disk_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(disk_manifest["schema_version"], 1)
            self.assertEqual(disk_manifest["role"], "trainer")
            self.assertEqual(disk_manifest["stage"], "stage3_rho1_decode")
            self.assertEqual(
                disk_manifest["completed_stages"],
                ["stage1_codec_warmup", "stage2_latent_jepa", "stage3_rho1_decode"],
            )
            self.assertEqual(disk_manifest["global_step"], 6)
            self.assertEqual(disk_manifest["diloco_sync_count"], 3)
            self.assertEqual(disk_manifest["execution_mode"], "synthetic")
            self.assertTrue(disk_manifest["synthetic"])
            self.assertEqual(disk_manifest["fp8_backend"], "disabled")
            self.assertTrue(math.isfinite(disk_manifest["ce_loss"]))
            self.assertTrue(math.isfinite(disk_manifest["kl_loss"]))
            self.assertTrue(math.isfinite(disk_manifest["jepa_loss"]))
            self.assertLess(disk_manifest["parity_max_abs_diff"], 1e-3)
            self.assertTrue((sync_dir / "sync_step_3.json").exists())
            self.assertEqual(manifest["run_id"], "test-turbo-1351")

            sidecar_out = tmp_path / "sidecar"
            rc = runner.main(
                [
                    "--synthetic",
                    "--run-id",
                    "test-sidecar-1351",
                    "--role",
                    "teacher-eval-worker",
                    "--sidecar-max-ticks",
                    "2",
                    "--output-dir",
                    str(sidecar_out),
                ]
            )
            self.assertEqual(rc, 0)
            heartbeat = json.loads(
                (sidecar_out / "sidecar_heartbeat.json").read_text(encoding="utf-8")
            )
            sidecar_manifest = json.loads(
                (sidecar_out / "turbo_run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(heartbeat["role"], "teacher-eval-worker")
            self.assertEqual(heartbeat["execution_mode"], "synthetic")
            self.assertTrue(heartbeat["synthetic"])
            self.assertEqual(heartbeat["step"], 2)
            self.assertEqual(sidecar_manifest["execution_mode"], "synthetic")
            self.assertTrue(sidecar_manifest["synthetic"])
            self.assertEqual(sidecar_manifest["fp8_backend"], "disabled")
            self.assertEqual(sidecar_manifest["stage"], "stage0_teacher_cache")
            self.assertEqual(sidecar_manifest["heartbeat_step"], 2)

    def test_uri_validation_and_invalid_cli_args_fail_closed(self) -> None:
        self.assertEqual(runner.validate_sync_uri("file:///tmp/sync"), "file:///tmp/sync")
        self.assertEqual(
            runner.validate_sync_uri("https://sync.example.com/v1"),
            "https://sync.example.com/v1",
        )
        self.assertEqual(
            runner.validate_sync_uri("http://127.0.0.1:8080/sync"),
            "http://127.0.0.1:8080/sync",
        )
        self.assertEqual(
            runner.validate_sync_uri("http://localhost:9000/sync"),
            "http://localhost:9000/sync",
        )
        self.assertEqual(
            runner.validate_sync_uri("http://[::1]:9000/sync"),
            "http://[::1]:9000/sync",
        )
        for bad_uri in (
            "",
            "ftp://example.com/sync",
            "s3://bucket/prefix",
            "http://example.com/sync",
            "http://localhost.evil.com/sync",
            "file://remote-host/tmp/sync",
            "file:relative/path",
            "file:///tmp/../etc/passwd",
            "https://user:pass@example.com/sync",
            "http://localhost@evil.com/sync",
            "https://example.com/sync?redirect=1",
            "https://example.com/sync#frag",
            "https://example.com/a\\b",
            "https://example.com/a b",
        ):
            with self.assertRaises(ValueError, msg=bad_uri):
                runner.validate_sync_uri(bad_uri)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            jepa_manifest = runner.run_trainer(
                runner.TurboUpcycleConfig(
                    run_id="test-jepa-null-parity",
                    stage="stage2_latent_jepa",
                    steps=1,
                    output_dir=tmp_path,
                    synthetic=True,
                )
            )
            self.assertIsNone(jepa_manifest["parity_max_abs_diff"])
            self.assertEqual(jepa_manifest["execution_mode"], "synthetic")
            self.assertTrue(jepa_manifest["synthetic"])

            real_dir = tmp_path / "real"
            real_dir.mkdir()
            alias_dir = tmp_path / "alias"
            alias_dir.symlink_to(real_dir)
            with self.assertRaises(ValueError):
                runner._atomic_write_json(alias_dir / "new" / "out.json", jepa_manifest)
            self.assertFalse((real_dir / "new").exists())

            secret_target = real_dir / "target.json"
            secret_target.write_text("keep-me\n", encoding="utf-8")
            file_link = real_dir / "link.json"
            file_link.symlink_to(secret_target)
            with self.assertRaises(ValueError):
                runner._atomic_write_json(file_link, jepa_manifest)
            self.assertEqual(secret_target.read_text(encoding="utf-8"), "keep-me\n")

            private_new = real_dir / "private_new.json"
            runner._atomic_write_json(private_new, jepa_manifest)
            self.assertEqual(private_new.stat().st_mode & 0o777, 0o600)

            existing_private = real_dir / "existing_private.json"
            existing_private.write_text("{}\n", encoding="utf-8")
            existing_private.chmod(0o600)
            runner._atomic_write_json(existing_private, jepa_manifest)
            self.assertEqual(existing_private.stat().st_mode & 0o777, 0o600)

        redirect_handler = runner._NoRedirectHandler()
        with self.assertRaises(ValueError):
            redirect_handler.redirect_request(
                runner.Request("http://127.0.0.1:8080/sync", method="POST"),
                object(),
                302,
                "Found",
                {},
                "http://169.254.169.254/latest/meta-data/",
            )

        for bad_argv in (
            ["--steps", "1"],
            ["--synthetic", "--diloco-sync-uri", "https://sync.example.com/v1"],
            ["--synthetic", "--steps", "0"],
            ["--synthetic", "--diloco-inner-steps", "0"],
            ["--synthetic", "--diloco-sync-uri", "http://evil.example.com/sync"],
            ["--synthetic", "--softcap", "-1"],
            ["--synthetic", "--top-k", "0"],
            ["--synthetic", "--rho1-keep-fraction", "1.5"],
            ["--synthetic", "--sidecar-max-ticks", "0"],
        ):
            self.assertEqual(runner.main(bad_argv), 2, msg=str(bad_argv))

        report = runner.resolve_fp8_te_dispatch(requested=True)
        self.assertEqual(report["backend"], "bf16_fallback")
        self.assertNotIn("lm_head", report["eligible_modules"])
        self.assertIn("lm_head", report["skipped_modules"])


def _encode_safetensors_dtype(
    tensors: dict[str, tuple[tuple[int, ...], list[float]]],
    dtype: runner.TensorDType,
) -> bytes:
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        shape, vals = tensors[name]
        if dtype == "F32":
            blob = struct.pack(f"<{len(vals)}f", *vals)
        elif dtype == "F16":
            blob = struct.pack(f"<{len(vals)}e", *vals)
        else:
            u32 = struct.unpack(f"<{len(vals)}I", struct.pack(f"<{len(vals)}f", *vals))
            blob = struct.pack(f"<{len(vals)}H", *(x >> 16 for x in u32))
        end = offset + len(blob)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
        chunks.append(blob)
        offset = end
    hdr_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)


def _make_tiny_donor_tensors(
    *,
    vocab_size: int = 32,
    hidden_size: int = 8,
    intermediate_size: int = 12,
    num_layers: int = 4,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 2,
    tie_word_embeddings: bool = False,
    qk_norm: bool = True,
    seed: int = 7,
) -> tuple[runner.DonorConfigDict, dict[str, tuple[tuple[int, ...], list[float]]]]:
    rng = random.Random(seed)

    def rand_vec(count: int, std: float = 0.25) -> list[float]:
        return [rng.gauss(0.0, std) for _ in range(count)]

    cfg: runner.DonorConfigDict = {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "max_position_embeddings": 64,
        "tie_word_embeddings": tie_word_embeddings,
        "qk_norm": qk_norm,
    }
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    tensors: dict[str, tuple[tuple[int, ...], list[float]]] = {
        "model.embed_tokens.weight": ((vocab_size, hidden_size), rand_vec(vocab_size * hidden_size, 0.3)),
        "model.norm.weight": ((hidden_size,), [1.0] * hidden_size),
    }
    if not tie_word_embeddings:
        tensors["lm_head.weight"] = ((vocab_size, hidden_size), rand_vec(vocab_size * hidden_size, 0.3))
    for i in range(num_layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.self_attn.q_proj.weight"] = ((q_dim, hidden_size), rand_vec(q_dim * hidden_size))
        tensors[f"{p}.self_attn.k_proj.weight"] = ((kv_dim, hidden_size), rand_vec(kv_dim * hidden_size))
        tensors[f"{p}.self_attn.v_proj.weight"] = ((kv_dim, hidden_size), rand_vec(kv_dim * hidden_size))
        tensors[f"{p}.self_attn.o_proj.weight"] = ((hidden_size, q_dim), rand_vec(hidden_size * q_dim))
        tensors[f"{p}.mlp.gate_proj.weight"] = ((intermediate_size, hidden_size), rand_vec(intermediate_size * hidden_size))
        tensors[f"{p}.mlp.up_proj.weight"] = ((intermediate_size, hidden_size), rand_vec(intermediate_size * hidden_size))
        tensors[f"{p}.mlp.down_proj.weight"] = ((hidden_size, intermediate_size), rand_vec(hidden_size * intermediate_size))
        tensors[f"{p}.input_layernorm.weight"] = ((hidden_size,), [1.0] * hidden_size)
        tensors[f"{p}.post_attention_layernorm.weight"] = ((hidden_size,), [1.0] * hidden_size)
        if qk_norm:
            tensors[f"{p}.self_attn.q_norm.weight"] = ((head_dim,), [1.0] * head_dim)
            tensors[f"{p}.self_attn.k_norm.weight"] = ((head_dim,), [1.0] * head_dim)
    return cfg, tensors


def _write_single_donor(
    donor_dir: Path,
    cfg: runner.DonorConfigDict,
    tensors: dict[str, tuple[tuple[int, ...], list[float]]],
    *,
    dtype: runner.TensorDType = "F32",
) -> None:
    donor_dir.mkdir(parents=True, exist_ok=True)
    (donor_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (donor_dir / "model.safetensors").write_bytes(_encode_safetensors_dtype(tensors, dtype))


class TestRealDonorUpcycle(unittest.TestCase):
    def test_real_donor_three_stage_upcycle_exports_verified_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            donor_dir = tmp_path / "donor"
            out_dir = tmp_path / "out"
            sync_dir = tmp_path / "sync"
            corpus_path = tmp_path / "corpus.jsonl"
            cfg, tensors = _make_tiny_donor_tensors(num_layers=4, tie_word_embeddings=False, qk_norm=True)
            _write_single_donor(donor_dir, cfg, tensors)
            corpus_path.write_text(
                "\n".join(
                    [
                        json.dumps({"input_ids": [1, 4, 7, 10, 13, 16, 19, 22]}),
                        json.dumps({"tokens": [2, 5, 8, 11, 14, 17, 20, 23]}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            rc = runner.main(
                [
                    "--run-id",
                    "real-turbo-1351",
                    "--donor-dir",
                    str(donor_dir),
                    "--corpus-jsonl",
                    str(corpus_path),
                    "--chunk-factor",
                    "2",
                    "--cond-length",
                    "1",
                    "--steps",
                    "4",
                    "--lr",
                    "0.25",
                    "--diloco-inner-steps",
                    "3",
                    "--diloco-sync-uri",
                    f"file://{sync_dir}",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            manifest = json.loads((out_dir / "turbo_run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["execution_mode"], "real")
            self.assertFalse(manifest["synthetic"])
            self.assertEqual(manifest["loss_backend"], "python_reference")
            self.assertEqual(manifest["fp8_backend"], "disabled")
            self.assertEqual(manifest["tokens_source"], "corpus_jsonl")
            self.assertEqual(manifest["sequence_count"], 2)
            self.assertEqual(manifest["global_step"], 12)
            self.assertEqual(manifest["diloco_sync_count"], 4)
            self.assertTrue((sync_dir / "sync_step_4.json").exists())
            self.assertEqual(
                manifest["completed_stages"],
                ["stage1_codec_warmup", "stage2_latent_jepa", "stage3_rho1_decode"],
            )
            self.assertEqual(
                manifest["unet_partition"],
                {
                    "donor_num_layers": 4,
                    "encoder_donor_layers": [0],
                    "context_donor_layers": [1, 2],
                    "decoder_donor_layers": [3],
                },
            )
            for stage_metric in manifest["stage_metrics"]:
                self.assertTrue(math.isfinite(stage_metric["initial_loss"]))
                self.assertTrue(math.isfinite(stage_metric["final_loss"]))
                self.assertLess(
                    stage_metric["final_loss"],
                    stage_metric["initial_loss"],
                    msg=str(stage_metric),
                )

            cfg_bytes = (out_dir / "config.json").read_bytes()
            self.assertEqual(manifest["exported_config"]["bytes"], len(cfg_bytes))
            self.assertEqual(manifest["exported_config"]["sha256"], hashlib.sha256(cfg_bytes).hexdigest())
            exported_cfg = json.loads(cfg_bytes.decode("utf-8"))
            self.assertEqual(exported_cfg["model_type"], "photon")
            self.assertEqual(exported_cfg["levels"], 1)
            self.assertEqual(exported_cfg["chunk_factors"], [2])
            self.assertEqual(exported_cfg["conditioning_lengths"], [1])
            self.assertEqual(exported_cfg["hidden_dim"], 8)
            self.assertEqual(exported_cfg["encoder_embed_dim"], 8)
            self.assertEqual(exported_cfg["intermediate_dim"], 12)
            self.assertEqual(exported_cfg["num_layers"], 1)
            self.assertEqual(exported_cfg["num_heads"], 4)
            self.assertEqual(exported_cfg["num_kv_heads"], 2)
            self.assertEqual(exported_cfg["head_dim"], 2)
            self.assertEqual(exported_cfg["chunker_type"], "linear")
            self.assertEqual(exported_cfg["converter_type"], "linear")
            self.assertEqual(exported_cfg["decoding_mode"], "hier_gen")
            self.assertTrue(exported_cfg["qk_norm"])

            weights_bytes = (out_dir / "model.safetensors").read_bytes()
            self.assertEqual(manifest["exported_weights"]["bytes"], len(weights_bytes))
            self.assertEqual(manifest["exported_weights"]["sha256"], hashlib.sha256(weights_bytes).hexdigest())
            exported_tensors = runner._parse_safetensors_bytes(weights_bytes, "exported")
            self.assertEqual(len(exported_tensors), manifest["exported_tensor_count"])
            for expected_key in (
                "encoder_embed_tokens.weight",
                "decoder_embed_tokens.weight",
                "lm_head.weight",
                "levels.0.start_latent",
                "levels.0.chunker.proj.weight",
                "levels.0.chunker.proj.bias",
                "levels.0.converter.proj.weight",
                "levels.0.encoder.norm.weight",
                "levels.0.decoder.norm.weight",
                "levels.0.encoder.layers.0.mlp.down_proj.weight",
                "levels.0.decoder.layers.0.mlp.down_proj.weight",
            ):
                self.assertIn(expected_key, exported_tensors)
            donor_ctx_down = tensors["model.layers.2.mlp.down_proj.weight"][1]
            exported_ctx_down = exported_tensors["levels.0.encoder.layers.0.mlp.down_proj.weight"].values
            self.assertNotEqual(donor_ctx_down, exported_ctx_down)

    def test_real_donor_sharded_bf16_f16_tied_and_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            donor_dir = tmp_path / "sharded_donor"
            donor_dir.mkdir()
            tokens_path = tmp_path / "tokens.json"
            out_dir = tmp_path / "out"
            sidecar_dir = tmp_path / "sidecar"
            cfg, tensors = _make_tiny_donor_tensors(num_layers=3, tie_word_embeddings=True, qk_norm=False)
            (donor_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            keys = sorted(tensors)
            mid = len(keys) // 2
            shard0 = {k: tensors[k] for k in keys[:mid]}
            shard1 = {k: tensors[k] for k in keys[mid:]}
            (donor_dir / "shard-00001.safetensors").write_bytes(_encode_safetensors_dtype(shard0, "BF16"))
            (donor_dir / "shard-00002.safetensors").write_bytes(_encode_safetensors_dtype(shard1, "F16"))
            weight_map = {k: "shard-00001.safetensors" for k in shard0}
            weight_map.update({k: "shard-00002.safetensors" for k in shard1})
            (donor_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map}),
                encoding="utf-8",
            )
            tokens_path.write_text(json.dumps([[0, 3, 6, 9, 12, 15]]), encoding="utf-8")
            rc = runner.main(
                [
                    "--donor-dir",
                    str(donor_dir),
                    "--tokens-file",
                    str(tokens_path),
                    "--steps",
                    "2",
                    "--diloco-inner-steps",
                    "50",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            manifest = json.loads((out_dir / "turbo_run_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["execution_mode"], "real")
            self.assertFalse(manifest["synthetic"])
            self.assertEqual(manifest["diloco_sync_count"], 0)
            self.assertEqual(manifest["tokens_source"], "tokens_file")
            exported = runner._parse_safetensors_bytes((out_dir / "model.safetensors").read_bytes(), "exported")
            self.assertNotIn("lm_head.weight", exported)

            sidecar_rc = runner.main(
                [
                    "--donor-dir",
                    str(donor_dir),
                    "--tokens-file",
                    str(tokens_path),
                    "--role",
                    "teacher-eval-worker",
                    "--sidecar-max-ticks",
                    "2",
                    "--output-dir",
                    str(sidecar_dir),
                ]
            )
            self.assertEqual(sidecar_rc, 0)
            hb = json.loads((sidecar_dir / "sidecar_heartbeat.json").read_text(encoding="utf-8"))
            self.assertEqual(hb["execution_mode"], "real")
            self.assertFalse(hb["synthetic"])
            self.assertTrue(math.isfinite(hb["teacher_eval_loss"]))

    def test_real_donor_fail_closed_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg, tensors = _make_tiny_donor_tensors(num_layers=3)
            good_donor = tmp_path / "good_donor"
            _write_single_donor(good_donor, cfg, tensors)
            out_dir = tmp_path / "out"

            self.assertEqual(runner.main(["--steps", "1"]), 2)
            self.assertEqual(runner.main(["--synthetic", "--donor-dir", str(good_donor)]), 2)
            self.assertEqual(runner.main(["--donor-dir", str(tmp_path / "missing"), "--output-dir", str(out_dir)]), 2)

            sym_donor = tmp_path / "sym_donor"
            sym_donor.symlink_to(good_donor)
            self.assertEqual(runner.main(["--donor-dir", str(sym_donor), "--output-dir", str(out_dir)]), 2)

            sym_weights_dir = tmp_path / "sym_weights"
            sym_weights_dir.mkdir()
            (sym_weights_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (sym_weights_dir / "model.safetensors").symlink_to(good_donor / "model.safetensors")
            self.assertEqual(runner.main(["--donor-dir", str(sym_weights_dir), "--output-dir", str(out_dir)]), 2)

            no_cfg_dir = tmp_path / "no_cfg"
            no_cfg_dir.mkdir()
            (no_cfg_dir / "model.safetensors").write_bytes((good_donor / "model.safetensors").read_bytes())
            self.assertEqual(runner.main(["--donor-dir", str(no_cfg_dir), "--output-dir", str(out_dir)]), 2)

            no_weights_dir = tmp_path / "no_weights"
            no_weights_dir.mkdir()
            (no_weights_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            self.assertEqual(runner.main(["--donor-dir", str(no_weights_dir), "--output-dir", str(out_dir)]), 2)

            corrupt_dir = tmp_path / "corrupt"
            corrupt_dir.mkdir()
            (corrupt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (corrupt_dir / "model.safetensors").write_bytes(b"\x99\x00bad")
            self.assertEqual(runner.main(["--donor-dir", str(corrupt_dir), "--output-dir", str(out_dir)]), 2)

            nan_tensors = dict(tensors)
            emb_shape, emb_vals = nan_tensors["model.embed_tokens.weight"]
            bad_vals = list(emb_vals)
            bad_vals[0] = float("nan")
            nan_tensors["model.embed_tokens.weight"] = (emb_shape, bad_vals)
            nan_dir = tmp_path / "nan_donor"
            _write_single_donor(nan_dir, cfg, nan_tensors)
            self.assertEqual(runner.main(["--donor-dir", str(nan_dir), "--output-dir", str(out_dir)]), 2)

            traversal_dir = tmp_path / "traversal_donor"
            traversal_dir.mkdir()
            (traversal_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (traversal_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.embed_tokens.weight": "../good_donor/model.safetensors"}}),
                encoding="utf-8",
            )
            self.assertEqual(runner.main(["--donor-dir", str(traversal_dir), "--output-dir", str(out_dir)]), 2)

            bad_tokens = tmp_path / "bad_tokens.json"
            bad_tokens.write_text(json.dumps([0, 999, 1, 2]), encoding="utf-8")
            self.assertEqual(
                runner.main(["--donor-dir", str(good_donor), "--tokens-file", str(bad_tokens), "--output-dir", str(out_dir)]),
                2,
            )

            real_tokens = tmp_path / "real_tokens.json"
            real_tokens.write_text(json.dumps([0, 1, 2, 3]), encoding="utf-8")
            sym_tokens = tmp_path / "sym_tokens.json"
            sym_tokens.symlink_to(real_tokens)
            self.assertEqual(
                runner.main(["--donor-dir", str(good_donor), "--tokens-file", str(sym_tokens), "--output-dir", str(out_dir)]),
                2,
            )

            self.assertEqual(
                runner.main(["--donor-dir", str(good_donor), "--steps", "1", "--output-dir", str(out_dir)]),
                2,
            )

            raw_text_corpus = tmp_path / "raw_text.jsonl"
            raw_text_corpus.write_text(json.dumps({"text": "hello world"}) + "\n", encoding="utf-8")
            self.assertEqual(
                runner.main(
                    [
                        "--donor-dir", str(good_donor),
                        "--corpus-jsonl", str(raw_text_corpus),
                        "--steps", "1",
                        "--output-dir", str(out_dir),
                    ]
                ),
                2,
            )

            fp8_out = tmp_path / "fp8_real_out"
            rc_fp8 = runner.main(
                [
                    "--donor-dir", str(good_donor),
                    "--tokens-file", str(real_tokens),
                    "--fp8-te",
                    "--steps", "1",
                    "--output-dir", str(fp8_out),
                ]
            )
            self.assertEqual(rc_fp8, 0)
            fp8_manifest = json.loads((fp8_out / "turbo_run_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(fp8_manifest["fp8_requested"])
            self.assertEqual(fp8_manifest["fp8_backend"], "disabled")
            self.assertEqual(fp8_manifest["loss_backend"], "python_reference")

            fp8_sidecar = tmp_path / "fp8_sidecar_out"
            rc_sc = runner.main(
                [
                    "--donor-dir", str(good_donor),
                    "--tokens-file", str(real_tokens),
                    "--role", "teacher-eval-worker",
                    "--fp8-te",
                    "--sidecar-max-ticks", "1",
                    "--output-dir", str(fp8_sidecar),
                ]
            )
            self.assertEqual(rc_sc, 0)
            sc_manifest = json.loads((fp8_sidecar / "turbo_run_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(sc_manifest["fp8_requested"])
            self.assertEqual(sc_manifest["fp8_backend"], "disabled")
            self.assertEqual(sc_manifest["loss_backend"], "python_reference")

    def test_jepa_and_softcap_gradients_match_finite_difference(self) -> None:
        pred = [[0.4, -0.3, 0.7, 0.2]]
        target = [[-0.2, 0.5, 0.1, -0.6]]
        _, grads = runner._jepa_loss_and_grad(pred, target)
        eps = 1e-5
        for d in range(4):
            p_plus = [list(pred[0])]
            p_minus = [list(pred[0])]
            p_plus[0][d] += eps
            p_minus[0][d] -= eps
            lp, _ = runner._jepa_loss_and_grad(p_plus, target)
            lm, _ = runner._jepa_loss_and_grad(p_minus, target)
            self.assertAlmostEqual(grads[0][d], (lp - lm) / (2.0 * eps), places=4)

        head = runner.TensorData(shape=(5, 3), values=[0.2 * (i - 7) for i in range(15)])
        h_vec = [[0.3, -0.4, 0.5], [-0.1, 0.6, -0.2]]
        targets = [1, 3]
        top_idx = [[1, 2], [3, 0]]
        top_prob = [[0.6, 0.25], [0.5, 0.3]]
        tok_w = [1.4, 0.6]
        _, _, _, d_h, d_w = runner._softcap_ce_kl_step_with_grad(
            h_vec,
            head,
            targets,
            top_idx,
            top_prob,
            softcap=30.0,
            vocab_tile_size=2,
            ce_weight=1.0,
            kl_weight=1.0,
            tok_weights=tok_w,
            compute_head_grad=True,
        )
        assert d_w is not None
        for d in range(3):
            hp = [list(h_vec[0]), list(h_vec[1])]
            hm = [list(h_vec[0]), list(h_vec[1])]
            hp[0][d] += eps
            hm[0][d] -= eps
            _, _, lp, _, _ = runner._softcap_ce_kl_step_with_grad(
                hp, head, targets, top_idx, top_prob, softcap=30.0, vocab_tile_size=2, ce_weight=1.0, kl_weight=1.0, tok_weights=tok_w, compute_head_grad=False
            )
            _, _, lm, _, _ = runner._softcap_ce_kl_step_with_grad(
                hm, head, targets, top_idx, top_prob, softcap=30.0, vocab_tile_size=2, ce_weight=1.0, kl_weight=1.0, tok_weights=tok_w, compute_head_grad=False
            )
            self.assertAlmostEqual(d_h[0][d], (lp - lm) / (2.0 * eps), places=4)
        for idx in (0, 4, 14):
            wp = head.copy()
            wm = head.copy()
            wp.values[idx] += eps
            wm.values[idx] -= eps
            _, _, lp, _, _ = runner._softcap_ce_kl_step_with_grad(
                h_vec, wp, targets, top_idx, top_prob, softcap=30.0, vocab_tile_size=2, ce_weight=1.0, kl_weight=1.0, tok_weights=tok_w, compute_head_grad=False
            )
            _, _, lm, _, _ = runner._softcap_ce_kl_step_with_grad(
                h_vec, wm, targets, top_idx, top_prob, softcap=30.0, vocab_tile_size=2, ce_weight=1.0, kl_weight=1.0, tok_weights=tok_w, compute_head_grad=False
            )
            self.assertAlmostEqual(d_w[idx], (lp - lm) / (2.0 * eps), places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
