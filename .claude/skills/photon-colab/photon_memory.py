#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import fcntl
import io
import json
import math
import pathlib
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypedDict, get_args

GPUKind = Literal["G4", "H100", "A100", "L4", "T4", "CPU"]
EntryKind = Literal["checkpoint", "lesson", "incident", "gpu_probe"]
OptimizerKind = Literal["adamw_8bit", "adamw_bf16", "galore_8bit", "dora_pissa"]


class MultiMetricDict(TypedDict, total=False):
    val_ppl: float
    val_ce: float
    ce_boundary: float
    ce_interior: float
    boundary_gain: float
    forward_kl: float
    reverse_kl: float
    top1_agree_boundary: float
    top1_agree_interior: float
    top5_agree_boundary: float
    top5_agree_interior: float
    phase0_passkey_recall: float
    phase1_passkey_recall: float
    mini_task_score: float
    distinct_4: float
    repeat_3gram_rate: float
    tok_per_sec: float


@dataclass(frozen=True)
class PHOTONMemoryRecord:
    ts: str
    kind: EntryKind
    donor: str
    target_repo: str
    gpu: GPUKind
    levels: int
    chunk_factor: int
    phase: int
    step: int
    optimizer: OptimizerKind
    summary: str
    metrics: MultiMetricDict = field(default_factory=MultiMetricDict)
    hf_commit: str | None = None
    resume_cmd: str | None = None
    tags: tuple[str, ...] = ()

    def to_json_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ts": self.ts,
            "kind": self.kind,
            "donor": self.donor,
            "target_repo": self.target_repo,
            "gpu": self.gpu,
            "levels": self.levels,
            "chunk_factor": self.chunk_factor,
            "phase": self.phase,
            "step": self.step,
            "optimizer": self.optimizer,
            "summary": self.summary,
            "metrics": dict(self.metrics),
            "tags": list(self.tags),
        }
        if self.hf_commit is not None:
            payload["hf_commit"] = self.hf_commit
        if self.resume_cmd is not None:
            payload["resume_cmd"] = self.resume_cmd
        return payload

    @classmethod
    def from_json_dict(cls, raw: dict[str, Any]) -> PHOTONMemoryRecord:
        metrics: MultiMetricDict = raw["metrics"] if isinstance(raw.get("metrics"), dict) else {}
        tags_raw = raw.get("tags")
        tags = tuple(str(t) for t in tags_raw) if isinstance(tags_raw, list) else ()
        return cls(
            ts=str(raw["ts"] if "ts" in raw else raw["timestamp"]),
            kind=raw["kind"],
            donor=str(raw["donor"]),
            target_repo=str(raw["target_repo"]),
            gpu=raw["gpu"],
            levels=int(raw["levels"]),
            chunk_factor=int(raw["chunk_factor"]),
            phase=int(raw["phase"]),
            step=int(raw["step"]),
            optimizer=raw["optimizer"],
            summary=str(raw["summary"]),
            metrics=metrics,
            hf_commit=str(raw["hf_commit"]) if raw.get("hf_commit") is not None else None,
            resume_cmd=str(raw["resume_cmd"]) if raw.get("resume_cmd") is not None else None,
            tags=tags,
        )


class MemoryStore(Protocol):
    def append(self, record: PHOTONMemoryRecord) -> None: ...
    def load_all(self) -> list[PHOTONMemoryRecord]: ...


@dataclass(frozen=True)
class JSONLPhotonMemoryStore:
    path: pathlib.Path

    def append(self, record: PHOTONMemoryRecord) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record.to_json_dict(), ensure_ascii=False, sort_keys=True) + "\n"
        with self.path.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.write(line)
                handle.flush()
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def load_all(self) -> list[PHOTONMemoryRecord]:
        if not self.path.exists():
            return []
        records: list[PHOTONMemoryRecord] = []
        skipped = 0
        with self.path.open("r", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    raw = json.loads(stripped)
                    if not isinstance(raw, dict):
                        raise TypeError
                    records.append(PHOTONMemoryRecord.from_json_dict(raw))
                except (KeyError, TypeError, ValueError, OverflowError):
                    skipped += 1
        if skipped:
            print(f"Skipped {skipped} incompatible PHOTON memory rows.", file=sys.stderr)
        return records


def best_checkpoint(
    records: Sequence[PHOTONMemoryRecord],
    *,
    donor: str | None = None,
) -> PHOTONMemoryRecord | None:
    best = None
    lowest = math.inf
    for r in records:
        if r.kind != "checkpoint" or (donor is not None and r.donor != donor):
            continue
        value = r.metrics.get("val_ppl")
        if value is None or isinstance(value, bool):
            continue
        try:
            ppl = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if 0 < ppl < lowest:
            best, lowest = r, ppl
    return best


def format_summary(
    records: Sequence[PHOTONMemoryRecord],
    *,
    donor: str | None = None,
) -> str:
    filtered = [r for r in records if donor is None or r.donor == donor]
    if not filtered:
        return "No PHOTON Colab memory records found."
    lines: list[str] = [f"PHOTON Colab Memory ({len(filtered)} records):"]
    best = best_checkpoint(filtered, donor=donor)
    if best is not None:
        ppl = best.metrics.get("val_ppl")
        t1b = best.metrics.get("top1_agree_boundary")
        p0 = best.metrics.get("phase0_passkey_recall")
        lines.append(
            f"  Best checkpoint: {best.donor} -> {best.target_repo} | "
            f"phase={best.phase} step={best.step} gpu={best.gpu} opt={best.optimizer} "
            f"val_ppl={ppl} top1_b={t1b} passkey_p0={p0} hf={best.hf_commit or '-'}"
        )
        if best.resume_cmd:
            lines.append(f"  Resume cmd: {best.resume_cmd}")
    lessons = [r for r in filtered if r.kind in ("lesson", "incident")]
    if lessons:
        lines.append("  Recorded lessons & incidents:")
        for item in lessons[-10:]:
            lines.append(f"    - [{item.kind}/{item.gpu}] {item.summary}")
    return "\n".join(lines)


def default_memory_path() -> pathlib.Path:
    root = pathlib.Path.cwd()
    for parent in (root, *root.parents):
        if (parent / "Package.swift").exists():
            return parent / ".basalt" / "photon-colab-memory.jsonl"
    return root / ".basalt" / "photon-colab-memory.jsonl"


def run_self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = JSONLPhotonMemoryStore(pathlib.Path(tmp) / "photon-colab-memory.jsonl")
        r1 = PHOTONMemoryRecord(
            ts="2026-12-12T07:00:00Z",
            kind="checkpoint",
            donor="Qwen/Qwen3-4B-Instruct-2507",
            target_repo="goodmai/Qwen3-4B-Instruct-2507-PHOTON-MLX",
            gpu="L4",
            levels=1,
            chunk_factor=2,
            phase=2,
            step=900,
            optimizer="galore_8bit",
            summary="Phase 2 val@900 checkpoint",
            metrics={
                "val_ppl": 356.31,
                "ce_boundary": 6.0551,
                "ce_interior": 5.6971,
                "top1_agree_boundary": 0.41,
                "phase0_passkey_recall": 0.75,
            },
            hf_commit="abc1234",
            resume_cmd="python3 photon_upcycle_distill.py --resume goodmai/Qwen3-4B-Instruct-2507-PHOTON-MLX",
            tags=("qwen3-4b", "l1-c2"),
        )
        r2 = dataclasses.replace(
            r1,
            ts="2026-12-12T08:00:00Z",
            gpu="H100",
            phase=3,
            step=2000,
            optimizer="adamw_8bit",
            summary="Phase 3 H100 checkpoint",
            metrics={"val_ppl": 42.5, "top1_agree_boundary": 0.68, "phase0_passkey_recall": 0.94},
        )
        lesson = PHOTONMemoryRecord(
            ts="2026-12-12T07:10:00Z",
            kind="lesson",
            donor="Qwen/Qwen3-4B-Instruct-2507",
            target_repo="goodmai/Qwen3-4B-Instruct-2507-PHOTON-MLX",
            gpu="L4",
            levels=1,
            chunk_factor=2,
            phase=2,
            step=900,
            optimizer="galore_8bit",
            summary="galore-update-gap=100 spends ~35% wall time in SVD refresh; use adamw_8bit on H100/A100 or gap=300 on L4",
            tags=("galore", "svd"),
        )
        store.append(r1)
        store.append(r2)
        store.append(lesson)
        loaded = store.load_all()
        assert len(loaded) == 3, f"expected 3 records, got {len(loaded)}"
        best = best_checkpoint(loaded, donor="Qwen/Qwen3-4B-Instruct-2507")
        assert best is not None and best.step == 2000 and best.gpu == "H100"
        text = format_summary(loaded, donor="Qwen/Qwen3-4B-Instruct-2507")
        assert "val_ppl=42.5" in text and "SVD refresh" in text
        legacy = r2.to_json_dict()
        legacy["timestamp"] = legacy.pop("ts")
        legacy["gpu"] = "G4"
        with store.path.open("w", encoding="utf-8") as handle:
            handle.write('{"stage":"P211"}\n\n[]\n{\n')
            handle.write(json.dumps(legacy) + "\n")
        store.append(lesson)
        original = store.path.read_bytes()
        warnings = io.StringIO()
        with contextlib.redirect_stderr(warnings):
            recovered = store.load_all()
        assert recovered == [dataclasses.replace(r2, gpu="G4"), lesson]
        assert "Skipped 3" in warnings.getvalue() and store.path.read_bytes() == original
        for invalid in ("bad", True, None, -1, math.nan, math.inf):
            bad = r1.to_json_dict()
            bad["metrics"]["val_ppl"] = invalid
            assert best_checkpoint([PHOTONMemoryRecord.from_json_dict(bad), r2]) == r2
    print("photon_memory.py self-test: PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Persistent typed memory ledger for PHOTON Colab runs.")
    parser.add_argument("--memory-file", type=pathlib.Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    sub = parser.add_subparsers(dest="cmd")

    p_sum = sub.add_parser("summary", help="Print best checkpoint and recorded lessons")
    p_sum.add_argument("--donor", type=str, default=None)

    p_rec = sub.add_parser("record", help="Append a typed record to memory")
    p_rec.add_argument("--kind", required=True, choices=["checkpoint", "lesson", "incident", "gpu_probe"])
    p_rec.add_argument("--donor", required=True)
    p_rec.add_argument("--target-repo", required=True)
    p_rec.add_argument("--gpu", required=True, choices=get_args(GPUKind))
    p_rec.add_argument("--levels", type=int, default=1)
    p_rec.add_argument("--chunk-factor", type=int, default=2)
    p_rec.add_argument("--phase", type=int, default=1)
    p_rec.add_argument("--step", type=int, default=0)
    p_rec.add_argument("--optimizer", required=True, choices=["adamw_8bit", "adamw_bf16", "galore_8bit", "dora_pissa"])
    p_rec.add_argument("--summary", required=True)
    p_rec.add_argument("--metrics-json", type=str, default="{}")
    p_rec.add_argument("--hf-commit", type=str, default=None)
    p_rec.add_argument("--resume-cmd", type=str, default=None)
    p_rec.add_argument("--tags", type=str, default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    store = JSONLPhotonMemoryStore(args.memory_file or default_memory_path())
    if args.cmd == "summary":
        print(format_summary(store.load_all(), donor=args.donor))
        return 0
    if args.cmd == "record":
        metrics: MultiMetricDict = json.loads(args.metrics_json)
        tags = tuple(t.strip() for t in args.tags.split(",") if t.strip())
        record = PHOTONMemoryRecord(
            ts=datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            kind=args.kind,
            donor=args.donor,
            target_repo=args.target_repo,
            gpu=args.gpu,
            levels=args.levels,
            chunk_factor=args.chunk_factor,
            phase=args.phase,
            step=args.step,
            optimizer=args.optimizer,
            summary=args.summary,
            metrics=metrics,
            hf_commit=args.hf_commit,
            resume_cmd=args.resume_cmd,
            tags=tags,
        )
        store.append(record)
        print(f"recorded {record.kind} step={record.step} gpu={record.gpu} -> {store.path}")
        return 0
    build_parser().print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
