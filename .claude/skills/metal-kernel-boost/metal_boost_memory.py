#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import datetime
import fcntl
import json
import pathlib
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, Sequence, TypedDict

EntryKind = Literal["baseline", "hypothesis", "win", "dead_end", "regression", "lesson"]
BottleneckRegime = Literal[
    "memory_bound",
    "launch_bound",
    "host_sync_bound",
    "recompute_bound",
    "compute_bound",
    "unknown",
]
BoostPattern = Literal[
    "gpu_routing",
    "fused_recurrence",
    "quantized_gemv",
    "prefix_kv_diffusion",
    "l2_tiled_dit",
    "other",
]
AppleChip = Literal[
    "M4_Pro",
    "M4_Max",
    "M4_Ultra",
    "M3_Max",
    "M3_Pro",
    "M2_Ultra",
    "M2_Max",
    "M1_Max",
    "other",
]

CHIP_PEAK_BW_GBPS: dict[str, float] = {
    "M4_Pro": 273.0,
    "M4_Max": 546.0,
    "M4_Ultra": 819.0,
    "M3_Max": 400.0,
    "M3_Pro": 150.0,
    "M2_Ultra": 800.0,
    "M2_Max": 400.0,
    "M1_Max": 400.0,
}

ENTRY_KINDS: tuple[str, ...] = (
    "baseline",
    "hypothesis",
    "win",
    "dead_end",
    "regression",
    "lesson",
)
REGIMES: tuple[str, ...] = (
    "memory_bound",
    "launch_bound",
    "host_sync_bound",
    "recompute_bound",
    "compute_bound",
    "unknown",
)
PATTERNS: tuple[str, ...] = (
    "gpu_routing",
    "fused_recurrence",
    "quantized_gemv",
    "prefix_kv_diffusion",
    "l2_tiled_dit",
    "other",
)
CHIPS: tuple[str, ...] = (
    "M4_Pro",
    "M4_Max",
    "M4_Ultra",
    "M3_Max",
    "M3_Pro",
    "M2_Ultra",
    "M2_Max",
    "M1_Max",
    "other",
)


class BoostMetricsDict(TypedDict, total=False):
    decode_tok_s: float
    baseline_decode_tok_s: float
    prefill_tok_s: float
    baseline_prefill_tok_s: float
    decode_speedup: float
    prefill_ratio: float
    achieved_bw_gbps: float
    peak_bw_gbps: float
    bw_utilization: float
    ttft_ms: float
    peak_rss_gb: float
    max_abs_diff: float
    dispatch_count_before: int
    dispatch_count_after: int


@dataclass(frozen=True)
class MetalBoostRecord:
    ts: str
    kind: EntryKind
    model: str
    chip: AppleChip
    regime: BottleneckRegime
    pattern: BoostPattern
    kernel: str
    summary: str
    metrics: BoostMetricsDict = field(default_factory=dict)
    issue: str | None = None
    commit: str | None = None
    parity_ok: bool | None = None
    tags: tuple[str, ...] = ()

    def to_json_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ts": self.ts,
            "kind": self.kind,
            "model": self.model,
            "chip": self.chip,
            "regime": self.regime,
            "pattern": self.pattern,
            "kernel": self.kernel,
            "summary": self.summary,
            "metrics": dict(self.metrics),
            "tags": list(self.tags),
        }
        if self.issue is not None:
            payload["issue"] = self.issue
        if self.commit is not None:
            payload["commit"] = self.commit
        if self.parity_ok is not None:
            payload["parity_ok"] = self.parity_ok
        return payload

    @classmethod
    def from_json_dict(cls, raw: dict[str, Any]) -> MetalBoostRecord:
        metrics_raw = raw.get("metrics")
        metrics: BoostMetricsDict = metrics_raw if isinstance(metrics_raw, dict) else {}
        tags_raw = raw.get("tags")
        tags = tuple(str(t) for t in tags_raw) if isinstance(tags_raw, list) else ()
        parity_raw = raw.get("parity_ok")
        parity_ok: bool | None = bool(parity_raw) if parity_raw is not None else None
        return cls(
            ts=str(raw["ts"]),
            kind=raw["kind"],
            model=str(raw["model"]),
            chip=raw["chip"],
            regime=raw["regime"],
            pattern=raw["pattern"],
            kernel=str(raw["kernel"]),
            summary=str(raw["summary"]),
            metrics=metrics,
            issue=str(raw["issue"]) if raw.get("issue") is not None else None,
            commit=str(raw["commit"]) if raw.get("commit") is not None else None,
            parity_ok=parity_ok,
            tags=tags,
        )


class BoostMemoryStore(Protocol):
    def append(self, record: MetalBoostRecord) -> None: ...
    def load_all(self) -> list[MetalBoostRecord]: ...


def find_git_root(start: pathlib.Path) -> pathlib.Path | None:
    resolved = start.resolve(strict=False)
    candidates = (resolved, *resolved.parents)
    for parent in candidates:
        if (parent / ".git").exists():
            return parent
    return None


def verify_path_gitignored(path: pathlib.Path) -> tuple[bool, str]:
    resolved = path.resolve(strict=False)
    git_root = find_git_root(resolved.parent)
    if git_root is None:
        return True, f"outside git worktree: {resolved}"
    try:
        rel = resolved.relative_to(git_root)
    except ValueError:
        return True, f"outside git worktree: {resolved}"
    proc = subprocess.run(
        ["git", "-C", str(git_root), "check-ignore", "-q", "--no-index", "--", str(rel)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        return True, f"gitignored ({rel} in {git_root})"
    if proc.returncode == 1:
        return False, f"NOT gitignored ({rel} in {git_root}); add to .gitignore before writing"
    detail = proc.stderr.strip() or f"git check-ignore exited {proc.returncode}"
    return False, f"gitignore verification failed: {detail}"


@dataclass(frozen=True)
class JSONLMetalBoostStore:
    path: pathlib.Path
    enforce_gitignore: bool = True

    def append(self, record: MetalBoostRecord) -> None:
        if self.enforce_gitignore:
            ok, reason = verify_path_gitignored(self.path)
            if not ok:
                raise PermissionError(f"Refusing to write memory ledger: {reason}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record.to_json_dict(), ensure_ascii=False, sort_keys=True) + "\n"
        with self.path.open("a", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.write(line)
                handle.flush()
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def load_all(self) -> list[MetalBoostRecord]:
        if not self.path.exists():
            return []
        records: list[MetalBoostRecord] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                records.append(MetalBoostRecord.from_json_dict(json.loads(stripped)))
        return records


def filter_records(
    records: Sequence[MetalBoostRecord],
    *,
    model: str | None = None,
    kind: str | None = None,
    pattern: str | None = None,
    regime: str | None = None,
    kernel: str | None = None,
    tag: str | None = None,
    text: str | None = None,
) -> list[MetalBoostRecord]:
    needle = text.lower() if text else None
    out: list[MetalBoostRecord] = []
    for rec in records:
        if model and model.lower() not in rec.model.lower():
            continue
        if kind and rec.kind != kind:
            continue
        if pattern and rec.pattern != pattern:
            continue
        if regime and rec.regime != regime:
            continue
        if kernel and kernel.lower() not in rec.kernel.lower():
            continue
        if tag and tag not in rec.tags:
            continue
        if needle and needle not in rec.summary.lower() and needle not in rec.kernel.lower():
            continue
        out.append(rec)
    return out


def _win_sort_key(record: MetalBoostRecord) -> tuple[float, float]:
    speedup = float(record.metrics.get("decode_speedup", 0.0))
    if speedup <= 0.0:
        dec = float(record.metrics.get("decode_tok_s", 0.0))
        base = float(record.metrics.get("baseline_decode_tok_s", 0.0))
        if dec > 0.0 and base > 0.0:
            speedup = dec / base
    return (speedup, float(record.metrics.get("decode_tok_s", 0.0)))


def best_win(
    records: Sequence[MetalBoostRecord],
    *,
    model: str | None = None,
) -> MetalBoostRecord | None:
    wins = [r for r in filter_records(records, model=model, kind="win")]
    if not wins:
        return None
    return max(wins, key=_win_sort_key)


def _format_metrics_brief(metrics: BoostMetricsDict) -> str:
    parts: list[str] = []
    if "decode_tok_s" in metrics:
        parts.append(f"dec={metrics['decode_tok_s']:.1f} tok/s")
    if "prefill_tok_s" in metrics:
        parts.append(f"pre={metrics['prefill_tok_s']:.1f} tok/s")
    if "decode_speedup" in metrics:
        parts.append(f"speedup={metrics['decode_speedup']:.2f}x")
    if "bw_utilization" in metrics:
        parts.append(f"bw={metrics['bw_utilization'] * 100.0:.1f}%")
    elif "achieved_bw_gbps" in metrics:
        parts.append(f"bw={metrics['achieved_bw_gbps']:.1f} GB/s")
    if "max_abs_diff" in metrics:
        parts.append(f"diff={metrics['max_abs_diff']:.2e}")
    return ", ".join(parts) if parts else "-"


def format_summary(
    records: Sequence[MetalBoostRecord],
    *,
    model: str | None = None,
) -> str:
    filtered = filter_records(records, model=model)
    if not filtered:
        return "No metal-kernel-boost memory records found."
    lines: list[str] = [f"Metal Kernel Boost Memory ({len(filtered)} records):"]
    baselines = [r for r in filtered if r.kind == "baseline"]
    if baselines:
        latest = baselines[-1]
        lines.append(
            f"  Latest baseline: {latest.model} ({latest.chip}, {latest.regime}) | "
            f"{_format_metrics_brief(latest.metrics)} | {latest.summary}"
        )
    top = best_win(filtered, model=model)
    if top is not None:
        lines.append(
            f"  Best win: {top.model} [{top.pattern}/{top.kernel}] | "
            f"{_format_metrics_brief(top.metrics)} | parity={top.parity_ok} | {top.summary}"
        )
    dead_ends = [r for r in filtered if r.kind in ("dead_end", "regression")]
    if dead_ends:
        lines.append("  Dead-ends & regressions (DO NOT REPEAT):")
        for item in dead_ends[-10:]:
            lines.append(
                f"    - [{item.kind}/{item.pattern}/{item.kernel}] {item.model}: "
                f"{item.summary} ({_format_metrics_brief(item.metrics)})"
            )
    lessons = [r for r in filtered if r.kind == "lesson"]
    if lessons:
        lines.append("  Lessons:")
        for item in lessons[-10:]:
            lines.append(f"    - [{item.pattern}/{item.kernel}] {item.summary}")
    return "\n".join(lines)


def format_query_results(
    records: Sequence[MetalBoostRecord],
    *,
    as_json: bool = False,
    limit: int | None = None,
) -> str:
    sliced = list(records[-limit:]) if limit and limit > 0 else list(records)
    if as_json:
        return json.dumps([r.to_json_dict() for r in sliced], indent=2, ensure_ascii=False)
    if not sliced:
        return "No matching metal-kernel-boost records."
    lines: list[str] = []
    for rec in sliced:
        issue_part = f" {rec.issue}" if rec.issue else ""
        lines.append(
            f"[{rec.ts}] {rec.kind.upper()} {rec.model} ({rec.chip}/{rec.regime}) "
            f"pattern={rec.pattern} kernel={rec.kernel}{issue_part} | "
            f"{_format_metrics_brief(rec.metrics)} | {rec.summary}"
        )
    return "\n".join(lines)


def default_memory_path() -> pathlib.Path:
    root = pathlib.Path.cwd()
    for parent in (root, *root.parents):
        if (parent / "Package.swift").exists():
            return parent / ".basalt" / "metal-boost-memory.jsonl"
    return root / ".basalt" / "metal-boost-memory.jsonl"


def run_self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        store = JSONLMetalBoostStore(tmp_path / "metal-boost-memory.jsonl")
        base = MetalBoostRecord(
            ts="2026-12-12T09:00:00Z",
            kind="baseline",
            model="Qwen4-27B-A3B",
            chip="M4_Pro",
            regime="host_sync_bound",
            pattern="gpu_routing",
            kernel="streamed_switch_linear",
            summary="Baseline decode stalled by per-layer CPU expert slot lookup",
            metrics={
                "decode_tok_s": 30.2,
                "prefill_tok_s": 410.0,
                "achieved_bw_gbps": 82.0,
                "peak_bw_gbps": 273.0,
                "bw_utilization": 0.30,
            },
            issue="#1307",
            tags=("qwen4", "moe", "tier-b2"),
        )
        win = dataclasses.replace(
            base,
            ts="2026-12-12T10:00:00Z",
            kind="win",
            kernel="expert_to_slot_compiled",
            summary="GPU expertToSlot lookup + MLX.compile eliminated host sync",
            metrics={
                "decode_tok_s": 76.4,
                "baseline_decode_tok_s": 30.2,
                "prefill_tok_s": 415.0,
                "baseline_prefill_tok_s": 410.0,
                "decode_speedup": 2.53,
                "prefill_ratio": 1.01,
                "bw_utilization": 0.76,
                "max_abs_diff": 0.0,
            },
            parity_ok=True,
        )
        dead = MetalBoostRecord(
            ts="2026-12-12T10:30:00Z",
            kind="dead_end",
            model="Qwen4-27B-A3B",
            chip="M4_Pro",
            regime="memory_bound",
            pattern="quantized_gemv",
            kernel="naive_fp16_dequant_then_mm",
            summary="Materializing FP16 intermediate doubled HBM traffic and regressed decode 0.68x",
            metrics={"decode_tok_s": 51.9, "decode_speedup": 0.68},
            issue="#1307",
            parity_ok=True,
            tags=("qwen4", "anti-pattern"),
        )
        store.append(base)
        store.append(win)
        store.append(dead)

        loaded = store.load_all()
        assert len(loaded) == 3, f"expected 3 records, got {len(loaded)}"
        top = best_win(loaded, model="Qwen4")
        assert top is not None and top.kernel == "expert_to_slot_compiled"
        dead_only = filter_records(loaded, kind="dead_end", tag="anti-pattern")
        assert len(dead_only) == 1 and dead_only[0].kernel == "naive_fp16_dequant_then_mm"
        summary_text = format_summary(loaded, model="Qwen4")
        assert "2.53x" in summary_text and "DO NOT REPEAT" in summary_text
        query_json = json.loads(format_query_results(dead_only, as_json=True))
        assert len(query_json) == 1 and query_json[0]["kind"] == "dead_end"

        repo_dir = tmp_path / "git_guard_test"
        repo_dir.mkdir()
        subprocess.run(
            ["git", "init", "-q"],
            cwd=str(repo_dir),
            check=True,
        )
        unignored = repo_dir / ".basalt" / "metal-boost-memory.jsonl"
        ok_before, _ = verify_path_gitignored(unignored)
        assert not ok_before, "unignored file inside git repo must be rejected"
        refused = False
        try:
            JSONLMetalBoostStore(unignored).append(base)
        except PermissionError:
            refused = True
        assert refused, "append must refuse when memory path is not gitignored"

        (repo_dir / ".gitignore").write_text(".basalt/metal-boost-memory.jsonl\n", encoding="utf-8")
        ok_after, _ = verify_path_gitignored(unignored)
        assert ok_after, "gitignored file must pass verification"
        JSONLMetalBoostStore(unignored).append(base)
        assert len(JSONLMetalBoostStore(unignored).load_all()) == 1

    print("metal_boost_memory.py self-test: PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Persistent typed optimization ledger for Apple Silicon Metal kernel boosts."
    )
    parser.add_argument("--memory-file", type=pathlib.Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    sub = parser.add_subparsers(dest="cmd")

    p_sum = sub.add_parser("summary", help="Print baselines, best wins, dead-ends, and lessons")
    p_sum.add_argument("--model", type=str, default=None)

    p_query = sub.add_parser("query", help="Filter optimization records by model, kind, pattern, or text")
    p_query.add_argument("--model", type=str, default=None)
    p_query.add_argument("--kind", choices=list(ENTRY_KINDS), default=None)
    p_query.add_argument("--pattern", choices=list(PATTERNS), default=None)
    p_query.add_argument("--regime", choices=list(REGIMES), default=None)
    p_query.add_argument("--kernel", type=str, default=None)
    p_query.add_argument("--tag", type=str, default=None)
    p_query.add_argument("--text", type=str, default=None)
    p_query.add_argument("--limit", type=int, default=20)
    p_query.add_argument("--json", action="store_true", dest="as_json")

    p_verify = sub.add_parser("verify-gitignore", help="Verify memory path is gitignored")
    p_verify.add_argument("--path", type=pathlib.Path, default=None)

    p_rec = sub.add_parser("record", help="Append a typed Metal optimization record")
    p_rec.add_argument("--kind", required=True, choices=list(ENTRY_KINDS))
    p_rec.add_argument("--model", required=True)
    p_rec.add_argument("--chip", default="M4_Pro", choices=list(CHIPS))
    p_rec.add_argument("--regime", default="unknown", choices=list(REGIMES))
    p_rec.add_argument("--pattern", default="other", choices=list(PATTERNS))
    p_rec.add_argument("--kernel", required=True)
    p_rec.add_argument("--summary", required=True)
    p_rec.add_argument("--metrics-json", type=str, default="{}")
    p_rec.add_argument("--issue", type=str, default=None)
    p_rec.add_argument("--commit", type=str, default=None)
    parity_group = p_rec.add_mutually_exclusive_group()
    parity_group.add_argument("--parity-ok", action="store_true", dest="parity_ok", default=None)
    parity_group.add_argument("--no-parity-ok", action="store_false", dest="parity_ok")
    p_rec.add_argument("--tags", type=str, default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    memory_path = args.memory_file or default_memory_path()
    if args.cmd == "verify-gitignore":
        target = args.path or memory_path
        ok, reason = verify_path_gitignored(target)
        print(f"{'OK' if ok else 'FAIL'}: {reason}")
        return 0 if ok else 1
    store = JSONLMetalBoostStore(memory_path)
    if args.cmd == "summary":
        print(format_summary(store.load_all(), model=args.model))
        return 0
    if args.cmd == "query":
        matched = filter_records(
            store.load_all(),
            model=args.model,
            kind=args.kind,
            pattern=args.pattern,
            regime=args.regime,
            kernel=args.kernel,
            tag=args.tag,
            text=args.text,
        )
        print(format_query_results(matched, as_json=args.as_json, limit=args.limit))
        return 0
    if args.cmd == "record":
        metrics: BoostMetricsDict = json.loads(args.metrics_json)
        if "peak_bw_gbps" not in metrics and args.chip in CHIP_PEAK_BW_GBPS:
            metrics["peak_bw_gbps"] = CHIP_PEAK_BW_GBPS[args.chip]
        if (
            "bw_utilization" not in metrics
            and "achieved_bw_gbps" in metrics
            and "peak_bw_gbps" in metrics
            and metrics["peak_bw_gbps"] > 0
        ):
            metrics["bw_utilization"] = round(
                float(metrics["achieved_bw_gbps"]) / float(metrics["peak_bw_gbps"]), 4
            )
        if (
            "decode_speedup" not in metrics
            and "decode_tok_s" in metrics
            and "baseline_decode_tok_s" in metrics
            and metrics["baseline_decode_tok_s"] > 0
        ):
            metrics["decode_speedup"] = round(
                float(metrics["decode_tok_s"]) / float(metrics["baseline_decode_tok_s"]), 4
            )
        tags = tuple(t.strip() for t in args.tags.split(",") if t.strip())
        record = MetalBoostRecord(
            ts=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            kind=args.kind,
            model=args.model,
            chip=args.chip,
            regime=args.regime,
            pattern=args.pattern,
            kernel=args.kernel,
            summary=args.summary,
            metrics=metrics,
            issue=args.issue,
            commit=args.commit,
            parity_ok=args.parity_ok,
            tags=tags,
        )
        try:
            store.append(record)
        except PermissionError as err:
            print(str(err), file=sys.stderr)
            return 1
        print(f"recorded {record.kind} model={record.model} kernel={record.kernel} -> {store.path}")
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
