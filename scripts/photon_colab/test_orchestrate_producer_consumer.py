#!/usr/bin/env python3
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import orchestrate_producer_consumer as opc


EXISTING_SHARD_MAP: dict[str, int] = {
    "3bd36242b034": 918_552_576,
    "763643e8b8db": 935_329_792,
    "4d1eb56b5c45": 952_107_008,
    "e75f89feade5": 968_884_224,
    "8463ed9e00fa": 985_661_440,
    "19597af3d82b": 1_002_438_656,
    "5dfa8b7967ed": 1_019_215_872,
}

SAMPLE_HF_MANIFEST_FILES: list[dict[str, object]] = [
    {"path": "banks/copy_curriculum_bank_google_gemma-4-31B-it.pt", "size_bytes": 406_456_924},
    {"path": "banks/copy_curriculum_bank_v2_google_gemma-4-31B-it.pt", "size_bytes": 611_255_769},
    {"path": "banks/openr1_math_replay_bank_google_gemma-4-31B-it.pt", "size_bytes": 1_308_279_235},
    {"path": "shards/teacher_19597af3d82b.pt", "size_bytes": 6_528_675_061},
    {"path": "shards/teacher_3bd36242b034.pt", "size_bytes": 6_528_675_061},
    {"path": "shards/teacher_4d1eb56b5c45.pt", "size_bytes": 6_528_675_061},
    {"path": "shards/teacher_5dfa8b7967ed.pt", "size_bytes": 6_528_675_061},
    {"path": "shards/teacher_763643e8b8db.pt", "size_bytes": 6_528_675_061},
    {"path": "shards/teacher_8463ed9e00fa.pt", "size_bytes": 6_528_675_061},
    {"path": "shards/teacher_e75f89feade5.pt", "size_bytes": 6_528_675_061},
]


class TestTeacherCacheKeysAndResolution(unittest.TestCase):
    def test_make_teacher_cache_keys_matches_all_7_existing_shards(self) -> None:
        cfg = opc.TeacherShardConfig()
        self.assertEqual(cfg.shard_tokens, 16_777_216)
        for expected_key, skip in EXISTING_SHARD_MAP.items():
            canon_fp8, legacy_fp8 = opc.make_teacher_cache_keys(
                cfg.teacher,
                teacher_bits=16,
                teacher_fp8=True,
                seq_len=cfg.seq_len,
                val_seq_len=cfg.val_seq_len,
                mix_web_frac=cfg.mix_web_frac,
                mix_inst_frac=cfg.mix_inst_frac,
                mix_decision_frac=cfg.mix_decision_frac,
                has_gemini_jsonl=cfg.has_gemini_jsonl,
                num_train_seqs=cfg.num_train_seqs,
                num_val_seqs=cfg.num_val_seqs,
                skip_tokens=skip,
                top_k=cfg.top_k,
            )
            canon_bf16, legacy_bf16 = opc.make_teacher_cache_keys(
                cfg.teacher,
                teacher_bits=16,
                teacher_fp8=False,
                seq_len=cfg.seq_len,
                val_seq_len=cfg.val_seq_len,
                mix_web_frac=cfg.mix_web_frac,
                mix_inst_frac=cfg.mix_inst_frac,
                mix_decision_frac=cfg.mix_decision_frac,
                has_gemini_jsonl=cfg.has_gemini_jsonl,
                num_train_seqs=cfg.num_train_seqs,
                num_val_seqs=cfg.num_val_seqs,
                skip_tokens=skip,
                top_k=cfg.top_k,
            )
            self.assertEqual(canon_fp8, expected_key)
            self.assertEqual(canon_bf16, expected_key)
            self.assertNotEqual(legacy_fp8, legacy_bf16)
            self.assertNotEqual(canon_fp8, legacy_fp8)

    def test_resolve_shard_skip_offsets_canonical_legacy_and_unknown(self) -> None:
        cfg = opc.TeacherShardConfig()
        _, legacy_key_0 = opc.keys_for_config(cfg, 1_035_993_088)
        unknown_key = "deadbeefcafe"
        query_keys = list(EXISTING_SHARD_MAP.keys()) + [legacy_key_0, unknown_key]
        resolved = opc.resolve_shard_skip_offsets(query_keys, cfg)

        for key, skip in EXISTING_SHARD_MAP.items():
            self.assertEqual(resolved[key], (skip, "canonical"))
        self.assertEqual(resolved[legacy_key_0], (1_035_993_088, "legacy_fp8"))
        self.assertNotIn(unknown_key, resolved)


class TestCatalogAndPlanning(unittest.TestCase):
    def test_catalog_merges_offline_manifest_and_local_cache_dir(self) -> None:
        cfg = opc.TeacherShardConfig()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest_path = tmp_path / "hf_manifest.json"
            manifest_path.write_text(json.dumps({"files": SAMPLE_HF_MANIFEST_FILES}), encoding="utf-8")

            local_dir = tmp_path / "local_cache"
            local_dir.mkdir()
            # Overlapping shard already on HF + one new local-only shard + one local bank
            (local_dir / "teacher_5dfa8b7967ed.pt").write_bytes(b"x" * 64)
            next_canon, _ = opc.keys_for_config(cfg, 1_035_993_088)
            (local_dir / f"teacher_{next_canon}.pt").write_bytes(b"y" * 128)
            (local_dir / "copy_curriculum_bank_v3_google_gemma-4-31B-it.pt").write_bytes(b"z" * 32)

            catalog = opc.build_cache_catalog(
                local_cache_dir=local_dir,
                manifest_path=manifest_path,
                online=False,
                cfg=cfg,
            )

            self.assertEqual(len(catalog.shards), 8)
            self.assertEqual(len(catalog.banks), 4)
            self.assertEqual(catalog.max_resolved_skip_tokens, 1_035_993_088)

            by_key = {s.key: s for s in catalog.shards}
            self.assertEqual(by_key["5dfa8b7967ed"].sources, ("local", "manifest"))
            self.assertEqual(by_key["5dfa8b7967ed"].size_bytes, 6_528_675_061)
            self.assertEqual(by_key[next_canon].sources, ("local",))
            self.assertEqual(by_key[next_canon].resolved_skip_tokens, 1_035_993_088)

            bank_names = {b.name for b in catalog.banks}
            self.assertIn("copy_curriculum_bank_v3_google_gemma-4-31B-it.pt", bank_names)
            self.assertIn("openr1_math_replay_bank_google_gemma-4-31B-it.pt", bank_names)

    def test_manifest_formats_supported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p_list = Path(tmp) / "list.json"
            p_list.write_text(json.dumps(["shards/teacher_3bd36242b034.pt", "banks/my_bank.pt"]), encoding="utf-8")
            self.assertEqual(len(opc.load_manifest_entries(p_list)), 2)

            p_grouped = Path(tmp) / "grouped.json"
            p_grouped.write_text(
                json.dumps(
                    {
                        "shards": [{"key": "3bd36242b034", "size_bytes": 100}],
                        "banks": [{"path": "banks/my_bank.pt", "size": 50}],
                    }
                ),
                encoding="utf-8",
            )
            entries = opc.load_manifest_entries(p_grouped)
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0]["path"], "shards/teacher_3bd36242b034.pt")

    def test_catalog_online_hf_path_mocked(self) -> None:
        cfg = opc.TeacherShardConfig()
        with mock.patch.object(opc, "fetch_hf_dataset_entries", return_value=SAMPLE_HF_MANIFEST_FILES) as m_fetch:
            catalog = opc.build_cache_catalog(repo_id=opc.DEFAULT_TEACHER_HF_REPO, online=True, cfg=cfg)
        m_fetch.assert_called_once_with(opc.DEFAULT_TEACHER_HF_REPO)
        self.assertEqual(len(catalog.shards), 7)
        self.assertEqual(len(catalog.banks), 3)
        self.assertEqual(catalog.max_resolved_skip_tokens, 1_019_215_872)
        self.assertTrue(all(s.sources == ("hf",) for s in catalog.shards))

    def test_plan_next_unseen_shards_avoids_all_7_existing_shards(self) -> None:
        cfg = opc.TeacherShardConfig()
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "hf.json"
            manifest_path.write_text(json.dumps({"files": SAMPLE_HF_MANIFEST_FILES}), encoding="utf-8")
            catalog = opc.build_cache_catalog(manifest_path=manifest_path, online=False, cfg=cfg)

        planned = opc.plan_next_unseen_shards(catalog, cfg, count=4, phase_idx_offset=99)
        self.assertEqual(len(planned), 4)
        self.assertEqual(
            [p.skip_tokens for p in planned],
            [1_035_993_088, 1_052_770_304, 1_069_547_520, 1_086_324_736],
        )
        self.assertEqual([p.phase_number for p in planned], [100, 101, 102, 103])

        existing_set = set(opc.KNOWN_EXISTING_SHARD_KEYS)
        for p in planned:
            self.assertNotIn(p.canon_key, existing_set)
            self.assertNotIn(p.legacy_key, existing_set)
            self.assertEqual(p.active_key, p.canon_key)
        self.assertEqual(len({p.active_key for p in planned}), 4)

    def test_plan_next_unseen_shards_skips_occupied_range_and_detects_gap(self) -> None:
        cfg = opc.TeacherShardConfig()
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "hf.json"
            manifest_path.write_text(json.dumps({"files": SAMPLE_HF_MANIFEST_FILES}), encoding="utf-8")
            catalog = opc.build_cache_catalog(manifest_path=manifest_path, online=False, cfg=cfg)

        # Explicitly starting at the beginning of the 7 occupied shards must skip all 7
        planned_from_old = opc.plan_next_unseen_shards(
            catalog,
            cfg,
            count=2,
            start_skip_tokens=918_552_576,
            phase_idx_offset=99,
        )
        self.assertEqual([p.skip_tokens for p in planned_from_old], [1_035_993_088, 1_052_770_304])

        # Starting 1 shard BEFORE the 7 occupied shards creates a gap across the 7 occupied shards
        planned_gap = opc.plan_next_unseen_shards(
            catalog,
            cfg,
            count=2,
            start_skip_tokens=918_552_576 - cfg.shard_tokens,
            phase_idx_offset=99,
        )
        self.assertEqual(
            [p.skip_tokens for p in planned_gap],
            [918_552_576 - cfg.shard_tokens, 1_035_993_088],
        )
        _, warnings = opc.build_producer_command(planned_gap, cfg, gpu_tier="G4")
        self.assertTrue(any("non-contiguous" in w for w in warnings))


class TestCommandGenerationAndRoofline(unittest.TestCase):
    def _sample_planned(self) -> tuple[opc.TeacherShardConfig, list[opc.PlannedShard]]:
        cfg = opc.TeacherShardConfig()
        catalog = opc.CacheCatalog(repo_id=opc.DEFAULT_TEACHER_HF_REPO, local_cache_dir=None, shards=(), banks=())
        planned = opc.plan_next_unseen_shards(
            catalog,
            cfg,
            count=4,
            start_skip_tokens=1_035_993_088,
            phase_idx_offset=99,
        )
        return cfg, planned

    def test_producer_commands_and_gpu_tier_warnings(self) -> None:
        cfg, planned = self._sample_planned()

        argv_g4, warn_g4 = opc.build_producer_command(planned, cfg, gpu_tier="G4")
        self.assertEqual(warn_g4, [])
        self.assertIn("--teacher-producer-only", argv_g4)
        self.assertIn("--teacher-fp8", argv_g4)
        self.assertIn("--teacher-compile", argv_g4)
        self.assertIn("--teacher-cache-canonical", argv_g4)
        self.assertIn(opc.DEFAULT_TEACHER_HF_REPO, argv_g4)
        self.assertEqual(argv_g4[argv_g4.index("--teacher-batch-size") + 1], "32")
        self.assertEqual(argv_g4[argv_g4.index("--dataset-skip-tokens") + 1], "1035993088")
        self.assertEqual(argv_g4[argv_g4.index("--skip-increment") + 1], "16777216")
        self.assertEqual(argv_g4[argv_g4.index("--auto-phases") + 1], "4")

        cmd_str = opc.format_shell_command(argv_g4)
        self.assertEqual(shlex.split(cmd_str.replace("\\\n", " ")), argv_g4)

        argv_a100_80, warn_a100_80 = opc.build_producer_command(planned, cfg, gpu_tier="A100-80GB")
        self.assertEqual(argv_a100_80[argv_a100_80.index("--teacher-batch-size") + 1], "16")
        self.assertTrue(any("Ampere" in w for w in warn_a100_80))

        argv_a100_40, warn_a100_40 = opc.build_producer_command(planned, cfg, gpu_tier="A100-40GB")
        self.assertEqual(argv_a100_40[argv_a100_40.index("--teacher-batch-size") + 1], "8")
        self.assertTrue(any("40 GB VRAM" in w for w in warn_a100_40))

    def test_consumer_command_flags_and_replay_shards(self) -> None:
        cfg, planned = self._sample_planned()
        argv = opc.build_consumer_command(
            planned,
            cfg,
            consumer_wait_seconds=3600,
            replay_hf_shards=["3bd36242b034", "763643e8b8db"],
        )
        self.assertIn("--async-push", argv)
        self.assertIn("--no-trunk-grad-ckpt", argv)
        self.assertEqual(argv[argv.index("--consumer-wait-seconds") + 1], "3600")
        self.assertEqual(argv[argv.index("--dataset-skip-tokens") + 1], "1035993088")
        self.assertEqual(argv[argv.index("--skip-increment") + 1], "16777216")
        self.assertEqual(argv[argv.index("--replay-hf-shards") + 1], "3bd36242b034,763643e8b8db")

        cmd_str = opc.format_shell_command(argv)
        self.assertEqual(shlex.split(cmd_str.replace("\\\n", " ")), argv)

    def test_roofline_comparison_verdict_and_math(self) -> None:
        profiles = opc.build_roofline_comparison()
        self.assertEqual(len(profiles), 4)
        inline, live_p97, pytorch_opt, jax_rewrite = profiles

        self.assertGreater(live_p97.effective_tok_s, inline.effective_tok_s)
        self.assertGreater(pytorch_opt.effective_tok_s / live_p97.effective_tok_s, 1.85)
        self.assertGreater(pytorch_opt.effective_tok_s, jax_rewrite.effective_tok_s)
        self.assertAlmostEqual(jax_rewrite.measured_gpu_ratio or 0.0, 0.919, places=3)
        self.assertLess(pytorch_opt.eng_hours, jax_rewrite.eng_hours)
        self.assertLessEqual(pytorch_opt.peak_vram_gb, 96.0)

        report = opc.render_roofline_report(profiles)
        self.assertIn("105,113.8", report)
        self.assertIn("96,561.1", report)
        self.assertIn("0.919", report)
        self.assertIn("KEEP PyTorch 2.14", report)
        self.assertIn("TPU v6e-1/v5e-1", report)

    def test_cli_offline_json_and_roofline_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "manifest.json"
            manifest_path.write_text(json.dumps({"files": SAMPLE_HF_MANIFEST_FILES}), encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = opc.main(
                    [
                        "--offline",
                        "--manifest",
                        str(manifest_path),
                        "--num-shards",
                        "3",
                        "--producer-gpu",
                        "G4",
                        "--consumer-wait-seconds",
                        "1800",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            out_text = buf.getvalue()
            self.assertNotIn("hf_", out_text)
            payload = json.loads(out_text)
            self.assertEqual(len(payload["catalog"]["shards"]), 7)
            self.assertEqual(len(payload["catalog"]["banks"]), 3)
            self.assertEqual(len(payload["planned_shards"]), 3)
            self.assertEqual(payload["planned_shards"][0]["skip_tokens"], 1_035_993_088)
            self.assertIn("--async-push", payload["consumer"]["argv"])
            self.assertIn("--no-trunk-grad-ckpt", payload["consumer"]["argv"])
            self.assertIn("--teacher-producer-only", payload["producer"]["argv"])
            self.assertEqual(len(payload["roofline"]), 4)

        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            rc2 = opc.main(["--roofline-only"])
        self.assertEqual(rc2, 0)
        self.assertIn("VERDICT (#1492)", buf2.getvalue())

    def test_validation_guards(self) -> None:
        with self.assertRaises(ValueError):
            opc.TeacherShardConfig(seq_len=0).validate()
        with self.assertRaises(ValueError):
            opc.TeacherShardConfig(teacher_bits=32).validate()
        cfg, planned = self._sample_planned()
        with self.assertRaises(ValueError):
            opc.build_producer_command(planned, cfg, gpu_tier="L4")
        with self.assertRaises(ValueError):
            opc.build_consumer_command(planned, cfg, consumer_wait_seconds=-1)


if __name__ == "__main__":
    unittest.main()
