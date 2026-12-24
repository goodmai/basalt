#!/usr/bin/env python3
from __future__ import annotations

import json
import math
from pathlib import Path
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
