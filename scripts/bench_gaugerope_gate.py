#!/usr/bin/env python3
"""Reproducible Gate C equal-byte A/B benchmark for GaugeRoPE (#647).

Compares fp16 vs k8v4 (--kv-zones) vs KVarN vs GaugeRoPE (stored) on
Qwen3.8-27B-3bit (or another supported Qwen 3.5/3.8 checkpoint):
  1. Ensures a stored GaugeRoPE sidecar exists via `Basalt models convert --to gaugerope`.
  2. Measures quality (PPL, KLD vs fp16, measured KV bytes/tok, peak GPU GB) via
     `GaugeRoPEStoredRealModelTests` on a prose corpus separate from calibration.
  3. Measures decode throughput (tok/s, TTFT, active GPU MB, swap delta) via
     `PerformanceBenchmark` at 16K and 32K contexts.
  4. Emits JSON + Markdown tables and an explicit GO / NO-GO verdict for #647.

All subprocesses redirect stdout/stderr to log files (DJ-9: zero undrained PIPEs).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import fcntl
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "goodmai/Qwen3.8-27B-3bit-MLX-TextOnly"
GPU_LOCK_PATH = Path("/private/tmp/basalt-gpu.lock")

ARMS: list[dict[str, Any]] = [
    {"name": "fp16", "bench_flags": [], "quality_arm": "fp16"},
    {"name": "k8v4", "bench_flags": ["--kv-bits", "k8v4", "--kv-zones"], "quality_arm": "k8v4"},
    {"name": "kvarn", "bench_flags": ["--kv-bits", "kvarn"], "quality_arm": "kvarn"},
    {"name": "gaugerope", "bench_flags": ["--kv-bits", "gaugerope"], "quality_arm": "gaugerope-stored"},
]

PROMPT_CHUNK = (
    "Architectural trade-offs in long-context attention caches balance memory bandwidth, "
    "rotary position equivariance, and numerical fidelity across full-attention layers. "
    "Evaluate how compact latent projections interact with grouped-query heads under "
    "sustained autoregressive decoding on unified-memory Apple Silicon accelerators. "
)


@dataclasses.dataclass
class QualityMetrics:
    arm: str
    ppl: float
    kld: float
    kv_bytes_per_tok: float
    context: int
    peak_gb: float


@dataclasses.dataclass
class SpeedMetrics:
    arm: str
    context: int
    decode_tok_s: float
    ttft_seconds: float
    active_mem_mb: int
    swap_delta_mb: float


def run_logged(
    cmd: list[str],
    log_path: Path,
    *,
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
    dry_run: bool = False,
) -> int:
    if dry_run:
        print(f"[dry-run] {' '.join(cmd)}  (log -> {log_path})")
        return 0
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "wb") as log_file:
        proc = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(cwd) if cwd else None,
        )
        return proc.wait()


def sample_swap_used_mb() -> float:
    out = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"],
        text=True,
        capture_output=True,
        check=False,
    ).stdout
    match = re.search(r"used\s*=\s*([0-9.]+)\s*([MG])", out)
    if not match:
        return 0.0
    value = float(match.group(1))
    return value * 1024.0 if match.group(2) == "G" else value


def parse_quality_log(log_path: Path) -> dict[str, QualityMetrics]:
    pattern = re.compile(
        r"arm=(?P<arm>\S+)\s+ppl=(?P<ppl>[0-9.eE+-]+)\s+kld=(?P<kld>[0-9.eE+-]+)\s+"
        r"kvBytesPerTok=(?P<kv>[0-9.eE+-]+)\s+context=(?P<ctx>\d+)\s+peakGB=(?P<peak>[0-9.eE+-]+)"
    )
    results: dict[str, QualityMetrics] = {}
    if not log_path.exists():
        return results
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pattern.search(line)
        if not m:
            continue
        arm = m.group("arm")
        results[arm] = QualityMetrics(
            arm=arm,
            ppl=float(m.group("ppl")),
            kld=float(m.group("kld")),
            kv_bytes_per_tok=float(m.group("kv")),
            context=int(m.group("ctx")),
            peak_gb=float(m.group("peak")),
        )
    return results


def parse_benchmark_log(log_path: Path, arm: str, context: int, swap_delta_mb: float) -> SpeedMetrics | None:
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    tps_matches = re.findall(r"^\s*TPS\s+.*?mean\s+([0-9.]+)\s+tok/s", text, flags=re.MULTILINE)
    if not tps_matches:
        tps_matches = re.findall(r"^\s*\d+\s+([0-9.]+)\s+([0-9.]+)\s+[0-9.]+\s*$", text, flags=re.MULTILINE)
        if not tps_matches:
            return None
        decode_tok_s = sum(float(row[0]) for row in tps_matches) / len(tps_matches)
        ttft_s = sum(float(row[1]) for row in tps_matches) / len(tps_matches)
    else:
        decode_tok_s = float(tps_matches[-1])
        ttft_matches = re.findall(r"^\s*TTFT\s+.*?mean\s+([0-9.]+)\s+s", text, flags=re.MULTILINE)
        ttft_s = float(ttft_matches[-1]) if ttft_matches else 0.0
    mem_match = re.search(r"Memory \(active\):\s*(\d+)\s*MB", text)
    active_mb = int(mem_match.group(1)) if mem_match else 0
    return SpeedMetrics(
        arm=arm,
        context=context,
        decode_tok_s=decode_tok_s,
        ttft_seconds=ttft_s,
        active_mem_mb=active_mb,
        swap_delta_mb=swap_delta_mb,
    )


def evaluate_gate(
    quality: dict[str, QualityMetrics],
    speed: dict[tuple[str, int], SpeedMetrics],
    contexts: list[int],
) -> dict[str, Any]:
    reasons: list[str] = []
    checks: dict[str, bool] = {}

    q_fp16 = quality.get("fp16")
    q_k8v4 = quality.get("k8v4")
    q_gauge = quality.get("gaugerope-stored")

    if q_k8v4 and q_gauge:
        ppl_target = q_k8v4.ppl * 1.005
        ppl_ok = q_gauge.ppl <= ppl_target
        checks["quality_ppl_vs_k8v4"] = ppl_ok
        if not ppl_ok:
            reasons.append(f"PPL {q_gauge.ppl:.4f} > k8v4 + 0.5% ({ppl_target:.4f})")
        bytes_ratio = q_gauge.kv_bytes_per_tok / max(q_k8v4.kv_bytes_per_tok, 1.0)
        bytes_ok = bytes_ratio <= 0.61
        checks["kv_bytes_budget"] = bytes_ok
        if not bytes_ok:
            reasons.append(f"KV bytes ratio {bytes_ratio:.3f}x > 0.61x k8v4")
    else:
        checks["quality_measured"] = False
        reasons.append("Missing quality rows for k8v4 or gaugerope-stored")

    for ctx in contexts:
        s_k8v4 = speed.get(("k8v4", ctx))
        s_gauge = speed.get(("gaugerope", ctx))
        if s_k8v4 and s_gauge:
            speed_ok = s_gauge.decode_tok_s >= s_k8v4.decode_tok_s * 0.95
            checks[f"decode_speed_{ctx}"] = speed_ok
            if not speed_ok:
                reasons.append(
                    f"Decode@{ctx} {s_gauge.decode_tok_s:.2f} tok/s < 0.95x k8v4 ({s_k8v4.decode_tok_s:.2f})"
                )
        else:
            checks[f"decode_speed_{ctx}"] = False
            reasons.append(f"Missing speed measurement at context {ctx}")

    verdict = "GO" if checks and all(checks.values()) else "NO-GO"
    return {
        "verdict": verdict,
        "checks": checks,
        "reasons": reasons,
        "fp16_ppl": q_fp16.ppl if q_fp16 else None,
    }


def render_markdown(
    model: str,
    stored_dir: Path,
    contexts: list[int],
    quality: dict[str, QualityMetrics],
    speed: dict[tuple[str, int], SpeedMetrics],
    gate: dict[str, Any],
) -> str:
    lines = [
        "# GaugeRoPE Equal-Byte Gate C Report (#647)",
        "",
        f"- **Model**: `{model}`",
        f"- **Stored codec dir**: `{stored_dir}`",
        f"- **Verdict**: **{gate['verdict']}**",
        "",
        "## Quality & KV Memory (Second Half of Context Window)",
        "",
        "| Arm | PPL | vs fp16 | KLD vs fp16 | KV bytes/tok | vs k8v4 bytes | Peak GPU (GB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    fp16_ppl = quality["fp16"].ppl if "fp16" in quality else None
    k8v4_bytes = quality["k8v4"].kv_bytes_per_tok if "k8v4" in quality else None
    for key in ["fp16", "k8v4", "kvarn", "gaugerope-stored", "gaugerope-online"]:
        q = quality.get(key)
        if not q:
            continue
        vs_fp16 = f"{(q.ppl / fp16_ppl - 1.0) * 100:+.2f}%" if fp16_ppl else "-"
        vs_bytes = f"{q.kv_bytes_per_tok / k8v4_bytes:.3f}x" if k8v4_bytes else "-"
        lines.append(
            f"| `{key}` | {q.ppl:.4f} | {vs_fp16} | {q.kld:.6f} | {q.kv_bytes_per_tok:.1f} | {vs_bytes} | {q.peak_gb:.2f} |"
        )

    lines += [
        "",
        "## Decode Throughput & Memory",
        "",
        "| Context | Arm | Decode (tok/s) | vs k8v4 | TTFT (s) | Active GPU (MB) | Swap Delta (MB) |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for ctx in contexts:
        k8v4_tps = speed[("k8v4", ctx)].decode_tok_s if ("k8v4", ctx) in speed else None
        for arm_spec in ARMS:
            name = arm_spec["name"]
            s = speed.get((name, ctx))
            if not s:
                continue
            vs_k8 = f"{s.decode_tok_s / k8v4_tps:.2f}x" if k8v4_tps and k8v4_tps > 0 else "-"
            lines.append(
                f"| {ctx} | `{name}` | {s.decode_tok_s:.2f} | {vs_k8} | {s.ttft_seconds:.2f} | {s.active_mem_mb} | {s.swap_delta_mb:+.1f} |"
            )

    lines += ["", "## Gate Checks", ""]
    for check, passed in gate["checks"].items():
        lines.append(f"- `{check}`: {'PASS' if passed else 'FAIL'}")
    if gate["reasons"]:
        lines += ["", "### Blocking Reasons", ""]
        for reason in gate["reasons"]:
            lines.append(f"- {reason}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gate C equal-byte A/B benchmark for GaugeRoPE (#647)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Source HF repo or local MLX model directory")
    parser.add_argument("--stored-dir", required=True, type=Path, help="Output/existing directory with gaugerope.safetensors")
    parser.add_argument("--corpus", required=True, type=Path, help="Prose evaluation corpus file (>= context tokens)")
    parser.add_argument("--contexts", nargs="+", type=int, default=[16384, 32768], help="Context lengths for decode benchmark")
    parser.add_argument("--quality-context", type=int, default=16384, help="Total context window for PPL/KLD (scored on second half)")
    parser.add_argument("--decode-tokens", type=int, default=64, help="Generated tokens per decode benchmark iteration")
    parser.add_argument("--iterations", type=int, default=2, help="Timed iterations per arm and context")
    parser.add_argument("--recalibrate", action="store_true", help="Re-run `Basalt models convert --to gaugerope` even if sidecar exists")
    parser.add_argument("--skip-build", action="store_true", help="Reuse existing .build/release binaries")
    parser.add_argument("--skip-quality", action="store_true", help="Skip PPL/KLD quality run")
    parser.add_argument("--skip-speed", action="store_true", help="Skip PerformanceBenchmark speed runs")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without executing")
    parser.add_argument("--output-dir", type=Path, default=Path("logs/gaugerope-gate"), help="Directory for logs and reports")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = (repo_root / args.output_dir / stamp) if not args.output_dir.is_absolute() else (args.output_dir / stamp)
    if not args.dry_run:
        run_dir.mkdir(parents=True, exist_ok=True)

    basalt_bin = repo_root / ".build/release/Basalt"
    bench_bin = repo_root / ".build/release/PerformanceBenchmark"

    lock_file = None
    if not args.dry_run:
        GPU_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        lock_file = open(GPU_LOCK_PATH, "w")
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)

    try:
        if not args.skip_build:
            rc = run_logged(
                ["swift", "build", "-c", "release", "--product", "Basalt"],
                run_dir / "build_basalt.log",
                cwd=repo_root,
                dry_run=args.dry_run,
            )
            if rc != 0:
                print(f"Release build of Basalt failed (exit {rc}); see {run_dir / 'build_basalt.log'}", file=sys.stderr)
                return rc
            rc = run_logged(
                ["swift", "build", "-c", "release", "--product", "PerformanceBenchmark"],
                run_dir / "build_bench.log",
                cwd=repo_root,
                dry_run=args.dry_run,
            )
            if rc != 0:
                print(f"Release build of PerformanceBenchmark failed (exit {rc}); see {run_dir / 'build_bench.log'}", file=sys.stderr)
                return rc

        sidecar = args.stored_dir / "gaugerope.safetensors"
        if args.recalibrate or not sidecar.exists():
            rc = run_logged(
                [str(basalt_bin), "models", "convert", args.model, "--to", "gaugerope", "--out", str(args.stored_dir)],
                run_dir / "convert_gaugerope.log",
                cwd=repo_root,
                dry_run=args.dry_run,
            )
            if rc != 0:
                print(f"GaugeRoPE conversion failed (exit {rc}); see {run_dir / 'convert_gaugerope.log'}", file=sys.stderr)
                return rc

        quality: dict[str, QualityMetrics] = {}
        if not args.skip_quality:
            q_env = dict(os.environ)
            q_env["BASALT_E2E"] = "1"
            q_env["BASALT_E2E_GAUGEROPE_STORED_PATH"] = str(args.stored_dir)
            q_env["BASALT_E2E_KV_CORPUS"] = str(args.corpus)
            q_env["BASALT_E2E_GAUGEROPE_CONTEXT"] = str(args.quality_context)
            q_log = run_dir / "quality_ppl_kld.log"
            rc = run_logged(
                ["swift", "test", "-c", "release", "--filter", "GaugeRoPEStoredRealModelTests"],
                q_log,
                env=q_env,
                cwd=repo_root,
                dry_run=args.dry_run,
            )
            if rc != 0:
                print(f"Quality run failed (exit {rc}); see {q_log}", file=sys.stderr)
                return rc
            quality = parse_quality_log(q_log)

        speed: dict[tuple[str, int], SpeedMetrics] = {}
        if not args.skip_speed:
            tokens_per_chunk = 44
            for ctx in args.contexts:
                repeat = max(1, ctx // tokens_per_chunk)
                for arm_spec in ARMS:
                    name = arm_spec["name"]
                    model_arg = str(args.stored_dir) if name == "gaugerope" else args.model
                    s_log = run_dir / f"speed_{name}_{ctx}.log"
                    swap_before = 0.0 if args.dry_run else sample_swap_used_mb()
                    cmd = [
                        str(bench_bin),
                        "-m", model_arg,
                        "-p", PROMPT_CHUNK,
                        "--prompt-repeat", str(repeat),
                        "-n", str(args.decode_tokens),
                        "-i", str(args.iterations),
                        "--temperature", "0",
                        "--reasoning-effort", "none",
                        "--no-warmup",
                        *arm_spec["bench_flags"],
                    ]
                    rc = run_logged(cmd, s_log, cwd=repo_root, dry_run=args.dry_run)
                    swap_after = 0.0 if args.dry_run else sample_swap_used_mb()
                    if rc != 0:
                        print(f"Speed run {name}@{ctx} failed (exit {rc}); see {s_log}", file=sys.stderr)
                        continue
                    parsed = parse_benchmark_log(s_log, name, ctx, swap_after - swap_before)
                    if parsed:
                        speed[(name, ctx)] = parsed

        if args.dry_run:
            return 0

        gate = evaluate_gate(quality, speed, args.contexts)
        markdown = render_markdown(args.model, args.stored_dir, args.contexts, quality, speed, gate)
        payload = {
            "model": args.model,
            "stored_dir": str(args.stored_dir),
            "contexts": args.contexts,
            "quality_context": args.quality_context,
            "quality": {k: dataclasses.asdict(v) for k, v in quality.items()},
            "speed": {f"{k[0]}@{k[1]}": dataclasses.asdict(v) for k, v in speed.items()},
            "gate": gate,
        }
        (run_dir / "report.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        (run_dir / "report.md").write_text(markdown, encoding="utf-8")
        print(markdown)
        return 0 if gate["verdict"] == "GO" else 2
    finally:
        if lock_file is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            lock_file.close()


if __name__ == "__main__":
    raise SystemExit(main())
