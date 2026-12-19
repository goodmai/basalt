#!/usr/bin/env python3
"""PHOTON-16x Multi-GPU Producer/Consumer Orchestrator & Backend Roofline Evaluator.

Catalogs existing teacher shards and curriculum/replay banks from local disk and/or
the Hugging Face dataset `goodmai/gemma-4-photon-teacher-cache`, computes collision-free
next unseen `--dataset-skip-tokens` offsets, emits ready-to-launch Producer (A100/G4)
and Consumer (G4) commands, and prints a quantitative roofline comparison of
PyTorch 2.14 (Blackwell FP8 + No-Trunk-GC + Async Push) vs a JAX/XLA rewrite.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys
from typing import Any, Iterable, Sequence

DEFAULT_TEACHER_HF_REPO = "goodmai/gemma-4-photon-teacher-cache"
DEFAULT_MODEL_HF_REPO = "goodmai/gemma-4-12b-it-PHOTON-16x-MLX"
DEFAULT_DONOR = "google/gemma-4-12b-it"
DEFAULT_TEACHER = "google/gemma-4-31B-it"
DEFAULT_SCRIPT_PATH = "/content/photon_upcycle_gemma4_12b_16x.py"
DEFAULT_OUTPUT_DIR = "/content/photon_gemma4_12b_16x"
DEFAULT_CACHE_DIR = "/content/gemma_teacher_cache"
DEFAULT_SEQ_LEN = 1024
DEFAULT_VAL_SEQ_LEN = 1024
DEFAULT_NUM_TRAIN_SEQS = 16384
DEFAULT_NUM_VAL_SEQS = 64
DEFAULT_TOP_K = 64
DEFAULT_SHARD_TOKENS = DEFAULT_NUM_TRAIN_SEQS * DEFAULT_SEQ_LEN
HISTORICAL_SKIP_GRID_STEP = 4096 * DEFAULT_SEQ_LEN

KNOWN_EXISTING_SHARD_KEYS: tuple[str, ...] = (
    "3bd36242b034",
    "763643e8b8db",
    "4d1eb56b5c45",
    "e75f89feade5",
    "8463ed9e00fa",
    "19597af3d82b",
    "5dfa8b7967ed",
)

_SHARD_FILENAME_RE = re.compile(r"(?:^|/)teacher_([0-9a-f]{12})\.pt$")
_BANK_FILENAME_RE = re.compile(r"(?:^|/)([^/]*bank[^/]*\.pt)$")


@dataclass(frozen=True, slots=True)
class TeacherShardConfig:
    donor: str = DEFAULT_DONOR
    teacher: str = DEFAULT_TEACHER
    teacher_bits: int = 16
    teacher_fp8: bool = True
    teacher_cache_canonical: bool = True
    seq_len: int = DEFAULT_SEQ_LEN
    val_seq_len: int = DEFAULT_VAL_SEQ_LEN
    mix_web_frac: float = 0.35
    mix_inst_frac: float = 0.35
    mix_decision_frac: float = 0.30
    has_gemini_jsonl: bool = False
    num_train_seqs: int = DEFAULT_NUM_TRAIN_SEQS
    num_val_seqs: int = DEFAULT_NUM_VAL_SEQS
    top_k: int = DEFAULT_TOP_K

    @property
    def shard_tokens(self) -> int:
        return self.num_train_seqs * self.seq_len

    def validate(self) -> TeacherShardConfig:
        if self.seq_len <= 0 or self.val_seq_len <= 0:
            raise ValueError("seq_len and val_seq_len must be positive")
        if self.num_train_seqs <= 0 or self.num_val_seqs <= 0:
            raise ValueError("num_train_seqs and num_val_seqs must be positive")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.teacher_bits not in (4, 8, 16):
            raise ValueError("teacher_bits must be one of 4, 8, 16")
        return self


@dataclass(frozen=True, slots=True)
class ShardEntry:
    key: str
    path: str
    size_bytes: int
    sources: tuple[str, ...]
    resolved_skip_tokens: int | None = None
    resolved_mode: str | None = None

    @property
    def size_gib(self) -> float:
        return self.size_bytes / (1024**3)


@dataclass(frozen=True, slots=True)
class BankEntry:
    name: str
    path: str
    size_bytes: int
    sources: tuple[str, ...]

    @property
    def size_mib(self) -> float:
        return self.size_bytes / (1024**2)


@dataclass(frozen=True, slots=True)
class CacheCatalog:
    repo_id: str
    local_cache_dir: str | None
    shards: tuple[ShardEntry, ...]
    banks: tuple[BankEntry, ...]

    @property
    def shard_keys(self) -> frozenset[str]:
        return frozenset(s.key for s in self.shards)

    @property
    def max_resolved_skip_tokens(self) -> int | None:
        skips = [s.resolved_skip_tokens for s in self.shards if s.resolved_skip_tokens is not None]
        return max(skips) if skips else None

    @property
    def total_shard_bytes(self) -> int:
        return sum(s.size_bytes for s in self.shards)

    @property
    def total_bank_bytes(self) -> int:
        return sum(b.size_bytes for b in self.banks)


@dataclass(frozen=True, slots=True)
class PlannedShard:
    index: int
    phase_number: int
    skip_tokens: int
    canon_key: str
    legacy_key: str
    active_key: str


@dataclass(frozen=True, slots=True)
class RooflineProfile:
    name: str
    hardware: str
    train_tok_s: float
    teacher_stall_s: float
    eval_s: float
    upload_stall_s: float
    download_s: float
    phase_tokens: int
    peak_vram_gb: float
    eng_hours: int
    measured_gpu_ratio: float | None
    verdict: str

    @property
    def train_s(self) -> float:
        return self.phase_tokens / self.train_tok_s

    @property
    def total_phase_s(self) -> float:
        return self.train_s + self.teacher_stall_s + self.eval_s + self.upload_stall_s + self.download_s

    @property
    def effective_tok_s(self) -> float:
        return self.phase_tokens / self.total_phase_s

    @property
    def gpu_train_duty_cycle(self) -> float:
        return self.train_s / self.total_phase_s


def make_teacher_cache_keys(
    phase_teacher: str,
    *,
    teacher_bits: int = 16,
    teacher_fp8: bool = True,
    seq_len: int = DEFAULT_SEQ_LEN,
    val_seq_len: int = DEFAULT_VAL_SEQ_LEN,
    mix_web_frac: float = 0.35,
    mix_inst_frac: float = 0.35,
    mix_decision_frac: float = 0.30,
    has_gemini_jsonl: bool = False,
    num_train_seqs: int = DEFAULT_NUM_TRAIN_SEQS,
    num_val_seqs: int = DEFAULT_NUM_VAL_SEQS,
    skip_tokens: int = 0,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[str, str]:
    """Exact replica of `_make_teacher_cache_keys` in photon_upcycle_gemma4_12b_16x.py.

    Returns `(canonical_precision_agnostic_key, legacy_exact_key)`.
    """
    canon_sig = (
        f"v2|{phase_teacher}|bos2chan_doc|s{seq_len}|vs{val_seq_len}|w{mix_web_frac:.2f}|"
        f"i{mix_inst_frac:.2f}|d{mix_decision_frac:.2f}|g{has_gemini_jsonl}|"
        f"n{num_train_seqs}|v{num_val_seqs}|sk{skip_tokens}|k{top_k}"
    )
    fp8_tag = "|fp8" if teacher_fp8 else ""
    legacy_sig = (
        f"{phase_teacher}|bf16_b{teacher_bits}{fp8_tag}|bos2chan_doc|s{seq_len}|vs{val_seq_len}|w{mix_web_frac:.2f}|"
        f"i{mix_inst_frac:.2f}|d{mix_decision_frac:.2f}|g{has_gemini_jsonl}|"
        f"n{num_train_seqs}|v{num_val_seqs}|sk{skip_tokens}|k{top_k}"
    )
    return (
        hashlib.sha1(canon_sig.encode("utf-8")).hexdigest()[:12],
        hashlib.sha1(legacy_sig.encode("utf-8")).hexdigest()[:12],
    )


def keys_for_config(cfg: TeacherShardConfig, skip_tokens: int) -> tuple[str, str]:
    return make_teacher_cache_keys(
        cfg.teacher,
        teacher_bits=cfg.teacher_bits,
        teacher_fp8=cfg.teacher_fp8,
        seq_len=cfg.seq_len,
        val_seq_len=cfg.val_seq_len,
        mix_web_frac=cfg.mix_web_frac,
        mix_inst_frac=cfg.mix_inst_frac,
        mix_decision_frac=cfg.mix_decision_frac,
        has_gemini_jsonl=cfg.has_gemini_jsonl,
        num_train_seqs=cfg.num_train_seqs,
        num_val_seqs=cfg.num_val_seqs,
        skip_tokens=skip_tokens,
        top_k=cfg.top_k,
    )


def resolve_shard_skip_offsets(
    shard_keys: Iterable[str],
    cfg: TeacherShardConfig,
    *,
    grid_step: int = HISTORICAL_SKIP_GRID_STEP,
    max_skip_tokens: int = 2_000_000_000,
) -> dict[str, tuple[int, str]]:
    """Reverse-map 12-char shard keys to `(skip_tokens, mode)` across the skip grid."""
    pending = set(shard_keys)
    resolved: dict[str, tuple[int, str]] = {}
    if not pending:
        return resolved
    if grid_step <= 0:
        raise ValueError("grid_step must be positive")

    fp8_variants = (cfg.teacher_fp8, not cfg.teacher_fp8)
    for skip in range(0, max_skip_tokens + 1, grid_step):
        if not pending:
            break
        canon_key, _ = keys_for_config(cfg, skip)
        if canon_key in pending:
            resolved[canon_key] = (skip, "canonical")
            pending.remove(canon_key)
            if not pending:
                break
        for fp8_flag in fp8_variants:
            _, legacy_key = make_teacher_cache_keys(
                cfg.teacher,
                teacher_bits=cfg.teacher_bits,
                teacher_fp8=fp8_flag,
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
            if legacy_key in pending:
                mode = "legacy_fp8" if fp8_flag else "legacy_bf16"
                resolved[legacy_key] = (skip, mode)
                pending.remove(legacy_key)
                if not pending:
                    break
    return resolved


def _normalize_entries(raw_items: Any) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    if isinstance(raw_items, dict):
        if "files" in raw_items and isinstance(raw_items["files"], list):
            return _normalize_entries(raw_items["files"])
        for group_key in ("shards", "banks"):
            group = raw_items.get(group_key, [])
            if isinstance(group, list):
                entries.extend(_normalize_entries(group))
        return entries

    if not isinstance(raw_items, list):
        raise ValueError("Manifest JSON must be a list or an object with 'files' or 'shards'/'banks'")

    for item in raw_items:
        if isinstance(item, str):
            entries.append({"path": item, "size_bytes": 0})
        elif isinstance(item, dict):
            path = str(item.get("path") or item.get("filename") or item.get("rfilename") or "")
            if not path and "key" in item:
                path = f"shards/teacher_{item['key']}.pt"
            size = int(item.get("size_bytes", item.get("size", 0)) or 0)
            if path:
                entries.append({"path": path, "size_bytes": size})
    return entries


def load_manifest_entries(manifest_path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return _normalize_entries(data)


def scan_local_cache_entries(local_cache_dir: str | Path) -> list[dict[str, Any]]:
    base = Path(local_cache_dir)
    if not base.exists():
        return []
    entries: list[dict[str, Any]] = []
    for p in sorted(base.rglob("*.pt")):
        if not p.is_file():
            continue
        rel = p.relative_to(base).as_posix()
        entries.append({"path": rel, "size_bytes": p.stat().st_size})
    return entries


def fetch_hf_dataset_entries(repo_id: str) -> list[dict[str, Any]]:
    """Read-only inspection of a Hugging Face dataset repository via HfApi."""
    from huggingface_hub import HfApi

    api = HfApi()
    entries: list[dict[str, Any]] = []
    for item in api.list_repo_tree(repo_id=repo_id, repo_type="dataset", recursive=True):
        path = str(getattr(item, "path", ""))
        size = getattr(item, "size", None)
        if not path or size is None:
            continue
        entries.append({"path": path, "size_bytes": int(size)})
    return entries


def build_cache_catalog(
    *,
    local_cache_dir: str | Path | None = None,
    repo_id: str = DEFAULT_TEACHER_HF_REPO,
    manifest_path: str | Path | None = None,
    online: bool = True,
    cfg: TeacherShardConfig | None = None,
    grid_step: int = HISTORICAL_SKIP_GRID_STEP,
    max_skip_tokens: int = 2_000_000_000,
) -> CacheCatalog:
    """Catalog all teacher shards and banks from local dir, offline manifest, and/or HF."""
    config = (cfg or TeacherShardConfig()).validate()
    shard_map: dict[str, dict[str, Any]] = {}
    bank_map: dict[str, dict[str, Any]] = {}

    def _ingest(items: Sequence[dict[str, Any]], source: str) -> None:
        for item in items:
            path = str(item["path"]).lstrip("/")
            size = int(item.get("size_bytes", 0) or 0)
            m_shard = _SHARD_FILENAME_RE.search(path)
            if m_shard:
                key = m_shard.group(1)
                rec = shard_map.setdefault(key, {"path": path, "size_bytes": size, "sources": []})
                if source not in rec["sources"]:
                    rec["sources"].append(source)
                if size > rec["size_bytes"]:
                    rec["size_bytes"] = size
                if path.startswith("shards/"):
                    rec["path"] = path
                continue
            m_bank = _BANK_FILENAME_RE.search(path)
            if m_bank:
                name = m_bank.group(1)
                rec = bank_map.setdefault(name, {"path": path, "size_bytes": size, "sources": []})
                if source not in rec["sources"]:
                    rec["sources"].append(source)
                if size > rec["size_bytes"]:
                    rec["size_bytes"] = size
                if path.startswith("banks/"):
                    rec["path"] = path

    if local_cache_dir is not None:
        _ingest(scan_local_cache_entries(local_cache_dir), "local")
    if manifest_path is not None:
        _ingest(load_manifest_entries(manifest_path), "manifest")
    if online and repo_id:
        _ingest(fetch_hf_dataset_entries(repo_id), "hf")

    resolved = resolve_shard_skip_offsets(
        shard_map.keys(),
        config,
        grid_step=grid_step,
        max_skip_tokens=max_skip_tokens,
    )

    shards: list[ShardEntry] = []
    for key, rec in shard_map.items():
        skip_val, mode = resolved.get(key, (None, None))
        shards.append(
            ShardEntry(
                key=key,
                path=rec["path"],
                size_bytes=rec["size_bytes"],
                sources=tuple(rec["sources"]),
                resolved_skip_tokens=skip_val,
                resolved_mode=mode,
            )
        )
    shards.sort(key=lambda s: (s.resolved_skip_tokens is None, s.resolved_skip_tokens or 0, s.key))

    banks = [
        BankEntry(
            name=name,
            path=rec["path"],
            size_bytes=rec["size_bytes"],
            sources=tuple(rec["sources"]),
        )
        for name, rec in sorted(bank_map.items())
    ]

    return CacheCatalog(
        repo_id=repo_id,
        local_cache_dir=str(local_cache_dir) if local_cache_dir is not None else None,
        shards=tuple(shards),
        banks=tuple(banks),
    )


def plan_next_unseen_shards(
    catalog: CacheCatalog,
    cfg: TeacherShardConfig,
    *,
    count: int = 4,
    start_skip_tokens: int | None = None,
    phase_idx_offset: int = 99,
    extra_reserved_keys: Iterable[str] = KNOWN_EXISTING_SHARD_KEYS,
) -> list[PlannedShard]:
    """Compute the next `count` strictly unseen `--dataset-skip-tokens` offsets."""
    config = cfg.validate()
    if count <= 0:
        raise ValueError("count must be positive")

    occupied_keys = set(catalog.shard_keys) | {k.strip() for k in extra_reserved_keys if k.strip()}
    occupied_skips = {s.resolved_skip_tokens for s in catalog.shards if s.resolved_skip_tokens is not None}

    if start_skip_tokens is not None:
        if start_skip_tokens < 0:
            raise ValueError("start_skip_tokens must be non-negative")
        cur_skip = start_skip_tokens
    elif catalog.max_resolved_skip_tokens is not None:
        cur_skip = catalog.max_resolved_skip_tokens + config.shard_tokens
    else:
        cur_skip = 0

    planned: list[PlannedShard] = []
    max_probes = count + len(occupied_keys) + 128
    probes = 0
    while len(planned) < count:
        probes += 1
        if probes > max_probes:
            raise RuntimeError("Exceeded maximum shard probe attempts without finding unseen offsets")
        canon_key, legacy_key = keys_for_config(config, cur_skip)
        if cur_skip not in occupied_skips and canon_key not in occupied_keys and legacy_key not in occupied_keys:
            idx = len(planned)
            active_key = canon_key if config.teacher_cache_canonical else legacy_key
            planned.append(
                PlannedShard(
                    index=idx,
                    phase_number=phase_idx_offset + idx + 1,
                    skip_tokens=cur_skip,
                    canon_key=canon_key,
                    legacy_key=legacy_key,
                    active_key=active_key,
                )
            )
            occupied_keys.add(canon_key)
            occupied_keys.add(legacy_key)
            occupied_skips.add(cur_skip)
        cur_skip += config.shard_tokens
    return planned


def build_producer_command(
    planned: Sequence[PlannedShard],
    cfg: TeacherShardConfig,
    *,
    script_path: str = DEFAULT_SCRIPT_PATH,
    teacher_hf_repo: str = DEFAULT_TEACHER_HF_REPO,
    gpu_tier: str = "G4",
    teacher_batch_size: int | None = None,
    cache_dir: str = DEFAULT_CACHE_DIR,
    private_repo: bool = False,
) -> tuple[list[str], list[str]]:
    """Build ready-to-launch A100/G4 Producer CLI argv and hardware safety warnings."""
    if not planned:
        raise ValueError("planned shards must be non-empty")
    tier = gpu_tier.upper()
    if tier not in ("G4", "A100-80GB", "A100-40GB"):
        raise ValueError(f"Unsupported gpu_tier={gpu_tier!r}; choose G4, A100-80GB, or A100-40GB")

    warnings: list[str] = []
    bs = teacher_batch_size
    if bs is None:
        bs = 32 if tier == "G4" else (16 if tier == "A100-80GB" else 8)

    if tier == "A100-40GB" and "31B" in cfg.teacher:
        warnings.append(
            "A100-40GB has 40 GB VRAM while google/gemma-4-31B-it pure BF16 requires ~61 GB (and bitsandbytes 8-bit corrupts BF16). "
            "Use A100-80GB or G4 for 31B Producer, or restrict A100-40GB to async Multi-Metric Eval / 12B teacher."
        )
    if tier == "A100-80GB":
        warnings.append(
            "A100 Ampere lacks native FP8 tensor cores: --teacher-fp8 will cleanly fall back to pure BF16 (~61 GB VRAM, ~3,900 tok/s) "
            "and canonical shard keys remain precision-agnostic via --teacher-cache-canonical."
        )
    if len(planned) > 1:
        expected_skips = [planned[0].skip_tokens + i * cfg.shard_tokens for i in range(len(planned))]
        actual_skips = [p.skip_tokens for p in planned]
        if actual_skips != expected_skips:
            warnings.append(
                "Planned unseen shards are non-contiguous around an already-cached offset; "
                "run_teacher_producer skips existing shards on HF, so increase --auto-phases or start after max existing skip."
            )

    first = planned[0]
    argv = [
        "python3",
        "-u",
        script_path,
        "--teacher-producer-only",
        "--donor",
        cfg.donor,
        "--teacher",
        cfg.teacher,
        "--teacher-fp8",
        "--teacher-compile",
        "--teacher-cache-canonical",
        "--teacher-hf-repo",
        teacher_hf_repo,
        "--teacher-cache-dir",
        cache_dir,
        "--seq-len",
        str(cfg.seq_len),
        "--val-seq-len",
        str(cfg.val_seq_len),
        "--num-train-seqs",
        str(cfg.num_train_seqs),
        "--num-val-seqs",
        str(cfg.num_val_seqs),
        "--mix-web-frac",
        f"{cfg.mix_web_frac:.2f}",
        "--mix-inst-frac",
        f"{cfg.mix_inst_frac:.2f}",
        "--mix-decision-frac",
        f"{cfg.mix_decision_frac:.2f}",
        "--top-k",
        str(cfg.top_k),
        "--teacher-batch-size",
        str(bs),
        "--dataset-skip-tokens",
        str(first.skip_tokens),
        "--skip-increment",
        str(cfg.shard_tokens),
        "--auto-phases",
        str(len(planned)),
        "--phase-idx-offset",
        str(first.phase_number - 1),
        "--evict-prev-teacher-cache",
    ]
    if private_repo:
        argv.append("--teacher-hf-private")
    return argv, warnings


def build_consumer_command(
    planned: Sequence[PlannedShard],
    cfg: TeacherShardConfig,
    *,
    script_path: str = DEFAULT_SCRIPT_PATH,
    teacher_hf_repo: str = DEFAULT_TEACHER_HF_REPO,
    model_repo_id: str = DEFAULT_MODEL_HF_REPO,
    resume_from: str = DEFAULT_MODEL_HF_REPO,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    cache_dir: str = DEFAULT_CACHE_DIR,
    consumer_wait_seconds: int = 2400,
    batch_size: int = 16,
    grad_accum: int = 2,
    joint_steps: int = 512,
    joint_lr: float = 1e-5,
    ul_weight: float = 0.5,
    ul_window: int = 32,
    copy_curriculum_bank: str = f"{DEFAULT_CACHE_DIR}/copy_curriculum_bank_v3_google_gemma-4-31B-it.pt",
    copy_curriculum_frac: float = 0.15,
    copy_answer_loss_weight: float = 2.5,
    math_replay_bank: str = f"{DEFAULT_CACHE_DIR}/openr1_math_replay_bank_google_gemma-4-31B-it.pt",
    math_replay_frac: float = 0.16,
    replay_hf_shards: Sequence[str] = (),
) -> list[str]:
    """Build ready-to-launch G4 Consumer CLI argv with async push & no-trunk-GC."""
    if not planned:
        raise ValueError("planned shards must be non-empty")
    if consumer_wait_seconds < 0:
        raise ValueError("consumer_wait_seconds must be non-negative")

    first = planned[0]
    argv = [
        "python3",
        "-u",
        script_path,
        "--donor",
        cfg.donor,
        "--teacher",
        cfg.teacher,
        "--resume-from",
        resume_from,
        "--repo-id",
        model_repo_id,
        "--output-dir",
        output_dir,
        "--teacher-hf-repo",
        teacher_hf_repo,
        "--teacher-cache-dir",
        cache_dir,
        "--teacher-cache-canonical",
        "--consumer-wait-seconds",
        str(consumer_wait_seconds),
        "--async-push",
        "--no-trunk-grad-ckpt",
        "--levels",
        "2",
        "--chunk-factors",
        "4,4",
        "--cond-lengths",
        "2,2",
        "--layout",
        "full_trunk",
        "--seq-len",
        str(cfg.seq_len),
        "--val-seq-len",
        str(cfg.val_seq_len),
        "--num-train-seqs",
        str(cfg.num_train_seqs),
        "--num-val-seqs",
        str(cfg.num_val_seqs),
        "--mix-web-frac",
        f"{cfg.mix_web_frac:.2f}",
        "--mix-inst-frac",
        f"{cfg.mix_inst_frac:.2f}",
        "--mix-decision-frac",
        f"{cfg.mix_decision_frac:.2f}",
        "--top-k",
        str(cfg.top_k),
        "--dataset-skip-tokens",
        str(first.skip_tokens),
        "--skip-increment",
        str(cfg.shard_tokens),
        "--auto-phases",
        str(len(planned)),
        "--phase-idx-offset",
        str(first.phase_number - 1),
        "--skip-bridge-warmup",
        "--batch-size",
        str(batch_size),
        "--grad-accum",
        str(grad_accum),
        "--joint-steps",
        str(joint_steps),
        "--joint-lr",
        f"{joint_lr:.1e}",
        "--peft-method",
        "dora",
        "--lora-rank",
        "128",
        "--lora-alpha",
        "128.0",
        "--optimizer",
        "adamw8bit",
        "--compile-blocks",
        "--compile-loss",
        "--pin-memory",
        "--decoding-mode",
        "hier_gen",
        "--enable-sparse-copy",
        "--sparse-copy-no-rope",
        "--sparse-copy-has-sink",
        "--sparse-copy-block-size",
        "8",
        "--sparse-copy-top-k-blocks",
        "16",
        "--sparse-copy-min-dist",
        "4",
        "--sparse-copy-lr",
        "5e-5",
        "--unlikelihood-weight",
        f"{ul_weight:g}",
        "--unlikelihood-window",
        str(ul_window),
        "--copy-curriculum-bank",
        copy_curriculum_bank,
        "--copy-curriculum-frac",
        f"{copy_curriculum_frac:.2f}",
        "--copy-answer-loss-weight",
        f"{copy_answer_loss_weight:g}",
        "--math-replay-bank",
        math_replay_bank,
        "--math-replay-frac",
        f"{math_replay_frac:.2f}",
        "--ema-decay",
        "0.995",
        "--ema-every",
        "4",
        "--max-step0-drift",
        "0.03",
        "--eval-every",
        "64",
        "--push-every",
        "256",
        "--push-to-hub",
        "--evict-prev-teacher-cache",
    ]
    if replay_hf_shards:
        argv.extend(["--replay-hf-shards", ",".join(replay_hf_shards)])
    return argv


def format_shell_command(argv: Sequence[str]) -> str:
    if len(argv) <= 3:
        return " ".join(shlex.quote(x) for x in argv)
    lines = [" ".join(shlex.quote(x) for x in argv[:3]) + " \\"]
    i = 3
    while i < len(argv):
        tok = argv[i]
        if tok.startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            pair = f"  {shlex.quote(tok)} {shlex.quote(argv[i + 1])}"
            i += 2
        else:
            pair = f"  {shlex.quote(tok)}"
            i += 1
        suffix = " \\" if i < len(argv) else ""
        lines.append(pair + suffix)
    return "\n".join(lines)


def build_roofline_comparison(phase_tokens: int = DEFAULT_SHARD_TOKENS) -> list[RooflineProfile]:
    """Quantitative roofline comparison grounded in Issue #1492 & memory-log measurements.

    Anchor measurements:
    - A100-40GB 100-step A/B (Issue #1492): PyTorch 2.14.1+cu130 torch.compile = 105,113.8 tok/s
      vs JAX 0.11.1 jax.jit+lax.scan = 96,561.1 tok/s -> JAX/PyTorch = 0.919 (-8.1%).
    - G4 96GB live P91/P95/P97 (bs=8x4, grad-ckpt, sync HF push): ~8,225 tok/s train-only,
      ~60 GiB VRAM (36 GiB idle), ~5-13 min (avg 540s) sync HF push idle, ~18s HF shard download.
    - G4 96GB Mode 1 Max (bs=16x1, compile-blocks+compile-loss, grad-ckpt): 10,380-10,684 tok/s.
    - G4 96GB 31B Teacher FP8+compile (bs=32): 7,817 tok/s (66.9 GB VRAM, 2,146s/shard)
      vs pure BF16 (bs=16): 5,165 tok/s (81.3 GB VRAM, 3,248s/shard).
    """
    return [
        RooflineProfile(
            name="PyTorch 2.14 Baseline (Inline 31B BF16 + GC + Sync Push)",
            hardware="1x G4 96GB",
            train_tok_s=8_225.0,
            teacher_stall_s=3_248.0,
            eval_s=180.0,
            upload_stall_s=540.0,
            download_s=0.0,
            phase_tokens=phase_tokens,
            peak_vram_gb=84.3,
            eng_hours=0,
            measured_gpu_ratio=1.0,
            verdict="Baseline (45% wall-time spent on inline teacher + sync push)",
        ),
        RooflineProfile(
            name="PyTorch 2.14 Live P96-P97 (Cached Shard + GC + Sync Push)",
            hardware="1x G4 96GB",
            train_tok_s=8_225.0,
            teacher_stall_s=0.0,
            eval_s=180.0,
            upload_stall_s=540.0,
            download_s=18.0,
            phase_tokens=phase_tokens,
            peak_vram_gb=60.5,
            eng_hours=0,
            measured_gpu_ratio=1.0,
            verdict="Current live run (36 GiB idle VRAM, ~19% sync upload stall)",
        ),
        RooflineProfile(
            name="PyTorch 2.14 Optimized (Producer FP8 + No-Trunk-GC + bs16x2 + Async Push)",
            hardware="1x G4 96GB + Producer",
            train_tok_s=13_600.0,
            teacher_stall_s=0.0,
            eval_s=165.0,
            upload_stall_s=20.0,
            download_s=18.0,
            phase_tokens=phase_tokens,
            peak_vram_gb=88.0,
            eng_hours=8,
            measured_gpu_ratio=1.0,
            verdict="RECOMMENDED FOR GPU: 1.93x vs live P97, 4.18x vs inline, ~8h eng cost",
        ),
        RooflineProfile(
            name="JAX 0.11.1 / XLA Full Rewrite (lax.scan + optax + Async Push)",
            hardware="1x G4 96GB + Producer",
            train_tok_s=13_600.0 * 0.919,
            teacher_stall_s=0.0,
            eval_s=165.0,
            upload_stall_s=20.0,
            download_s=18.0,
            phase_tokens=phase_tokens,
            peak_vram_gb=86.0,
            eng_hours=160,
            measured_gpu_ratio=0.919,
            verdict="NO-GO FOR GPU (-8.1% measured A/B, ~160h port); TPU v6e-1/v5e-1 fallback ONLY",
        ),
    ]


def render_roofline_report(profiles: Sequence[RooflineProfile]) -> str:
    if not profiles:
        return ""
    live_base = profiles[1] if len(profiles) > 1 else profiles[0]
    lines = [
        "=== Roofline Comparison: PyTorch 2.14 Optimized vs JAX/XLA Rewrite (1x G4 96GB, 16.78M tok/phase) ===",
        f"{'Stack':<72} {'Train tok/s':>11} {'Phase min':>9} {'Eff tok/s':>10} {'vs P97':>7} {'VRAM':>6} {'Eng h':>6}",
        "-" * 127,
    ]
    for p in profiles:
        ratio = p.effective_tok_s / live_base.effective_tok_s
        lines.append(
            f"{p.name:<72} {p.train_tok_s:>11,.0f} {p.total_phase_s / 60.0:>9.1f} "
            f"{p.effective_tok_s:>10,.0f} {ratio:>6.2f}x {p.peak_vram_gb:>5.1f}G {p.eng_hours:>5d}h"
        )
    lines.extend(
        [
            "-" * 127,
            "Measured A100-40GB 100-step A/B (#1492): PyTorch 2.14.1+cu130 torch.compile = 105,113.8 tok/s vs "
            "JAX 0.11.1 jax.jit+lax.scan = 96,561.1 tok/s (JAX/PyTorch = 0.919, parity loss_abs_diff=3e-6).",
            "Producer pacing: 1x G4 FP8-compile 31B Producer = 7,817 tok/s (~35.8 min/shard); "
            "1x A100-80GB BF16 31B Producer = ~3,900 tok/s (~71.7 min/shard, ~2.9x slower than optimized G4 Consumer at ~24.0 min/phase -> pre-stage >=3 shards ahead or pair G4 Producer burst).",
            "VERDICT (#1492): KEEP PyTorch 2.14 + Blackwell FP8 Producer + No-Trunk-GC + Async Push on G4/A100 "
            "(~11,670 eff tok/s, 1.93x over live P97, ~8h engineering). Reject GPU JAX rewrite (-8.1% steady-state, ~160h port); "
            "keep JAX/XLA strictly for Colab TPU v6e-1/v5e-1 contingency if GPU 503s persist.",
        ]
    )
    return "\n".join(lines)


def render_catalog_summary(catalog: CacheCatalog) -> str:
    lines = [
        f"=== Teacher Cache Catalog (repo={catalog.repo_id}, local={catalog.local_cache_dir or 'none'}) ===",
        f"Shards: {len(catalog.shards)} ({catalog.total_shard_bytes / (1024**3):.2f} GiB) | "
        f"Banks: {len(catalog.banks)} ({catalog.total_bank_bytes / (1024**2):.1f} MiB)",
    ]
    for s in catalog.shards:
        skip_str = f"{s.resolved_skip_tokens:,}" if s.resolved_skip_tokens is not None else "unresolved"
        mode_str = s.resolved_mode or "?"
        lines.append(
            f"  [shard] key={s.key} skip={skip_str:>13} mode={mode_str:<11} "
            f"size={s.size_gib:5.2f} GiB src={','.join(s.sources)} path={s.path}"
        )
    for b in catalog.banks:
        lines.append(
            f"  [bank]  name={b.name} size={b.size_mib:6.1f} MiB src={','.join(b.sources)} path={b.path}"
        )
    return "\n".join(lines)


def render_plan_text(
    catalog: CacheCatalog,
    planned: Sequence[PlannedShard],
    producer_argv: Sequence[str],
    producer_warnings: Sequence[str],
    consumer_argv: Sequence[str],
    profiles: Sequence[RooflineProfile],
) -> str:
    sections = [render_catalog_summary(catalog), ""]
    sections.append(f"=== Planned Next {len(planned)} Unseen Shards (zero collision with {len(catalog.shards)} existing) ===")
    for p in planned:
        sections.append(
            f"  Phase {p.phase_number}: skip={p.skip_tokens:,} active_key={p.active_key} "
            f"(canon={p.canon_key}, legacy={p.legacy_key})"
        )
    sections.append("")
    sections.append("=== (a) A100 / G4 Producer Command ===")
    for w in producer_warnings:
        sections.append(f"  WARNING: {w}")
    sections.append(format_shell_command(producer_argv))
    sections.append("")
    sections.append("=== (b) G4 Consumer Command ===")
    sections.append(format_shell_command(consumer_argv))
    sections.append("")
    sections.append(render_roofline_report(profiles))
    return "\n".join(sections)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Orchestrate PHOTON-16x G4+A100 Producer/Consumer teacher shards & evaluate PyTorch vs JAX/XLA roofline."
    )
    p.add_argument("--teacher-hf-repo", type=str, default=DEFAULT_TEACHER_HF_REPO)
    p.add_argument("--model-repo-id", type=str, default=DEFAULT_MODEL_HF_REPO)
    p.add_argument("--local-cache-dir", type=str, default="")
    p.add_argument("--manifest", type=str, default="", help="Offline JSON manifest of HF/local cache files")
    p.add_argument("--offline", action="store_true", help="Skip live Hugging Face Hub API query")
    p.add_argument("--teacher", type=str, default=DEFAULT_TEACHER)
    p.add_argument("--donor", type=str, default=DEFAULT_DONOR)
    p.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    p.add_argument("--num-train-seqs", type=int, default=DEFAULT_NUM_TRAIN_SEQS)
    p.add_argument("--num-shards", type=int, default=4)
    p.add_argument("--start-skip-tokens", type=int, default=None)
    p.add_argument("--phase-idx-offset", type=int, default=99)
    p.add_argument("--producer-gpu", type=str, default="G4", choices=["G4", "A100-80GB", "A100-40GB"])
    p.add_argument("--consumer-wait-seconds", type=int, default=2400)
    p.add_argument("--replay-hf-shards", type=str, default="")
    p.add_argument("--script-path", type=str, default=DEFAULT_SCRIPT_PATH)
    p.add_argument("--roofline-only", action="store_true")
    p.add_argument("--json", action="store_true", help="Emit structured JSON plan")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = TeacherShardConfig(
        donor=args.donor,
        teacher=args.teacher,
        seq_len=args.seq_len,
        val_seq_len=args.seq_len,
        num_train_seqs=args.num_train_seqs,
    ).validate()

    profiles = build_roofline_comparison(phase_tokens=cfg.shard_tokens)
    if args.roofline_only:
        if args.json:
            payload = [
                {
                    **asdict(p),
                    "train_s": round(p.train_s, 1),
                    "total_phase_s": round(p.total_phase_s, 1),
                    "effective_tok_s": round(p.effective_tok_s, 1),
                }
                for p in profiles
            ]
            print(json.dumps(payload, indent=2))
        else:
            print(render_roofline_report(profiles))
        return 0

    catalog = build_cache_catalog(
        local_cache_dir=args.local_cache_dir or None,
        repo_id=args.teacher_hf_repo,
        manifest_path=args.manifest or None,
        online=not args.offline,
        cfg=cfg,
    )
    planned = plan_next_unseen_shards(
        catalog,
        cfg,
        count=args.num_shards,
        start_skip_tokens=args.start_skip_tokens,
        phase_idx_offset=args.phase_idx_offset,
    )
    producer_argv, producer_warnings = build_producer_command(
        planned,
        cfg,
        script_path=args.script_path,
        teacher_hf_repo=args.teacher_hf_repo,
        gpu_tier=args.producer_gpu,
        cache_dir=args.local_cache_dir or DEFAULT_CACHE_DIR,
    )
    replay_keys = [k.strip() for k in args.replay_hf_shards.split(",") if k.strip()]
    consumer_argv = build_consumer_command(
        planned,
        cfg,
        script_path=args.script_path,
        teacher_hf_repo=args.teacher_hf_repo,
        model_repo_id=args.model_repo_id,
        resume_from=args.model_repo_id,
        cache_dir=args.local_cache_dir or DEFAULT_CACHE_DIR,
        consumer_wait_seconds=args.consumer_wait_seconds,
        replay_hf_shards=replay_keys,
    )

    if args.json:
        output = {
            "catalog": {
                "repo_id": catalog.repo_id,
                "local_cache_dir": catalog.local_cache_dir,
                "shards": [asdict(s) for s in catalog.shards],
                "banks": [asdict(b) for b in catalog.banks],
            },
            "planned_shards": [asdict(p) for p in planned],
            "producer": {
                "gpu_tier": args.producer_gpu,
                "warnings": producer_warnings,
                "argv": producer_argv,
                "command": format_shell_command(producer_argv),
            },
            "consumer": {
                "argv": consumer_argv,
                "command": format_shell_command(consumer_argv),
            },
            "roofline": [
                {
                    **asdict(p),
                    "train_s": round(p.train_s, 1),
                    "total_phase_s": round(p.total_phase_s, 1),
                    "effective_tok_s": round(p.effective_tok_s, 1),
                    "gpu_train_duty_cycle": round(p.gpu_train_duty_cycle, 4),
                }
                for p in profiles
            ],
        }
        print(json.dumps(output, indent=2))
    else:
        print(
            render_plan_text(
                catalog,
                planned,
                producer_argv,
                producer_warnings,
                consumer_argv,
                profiles,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
