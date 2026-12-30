#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import datetime
import fcntl
import io
import json
import pathlib
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol, TypedDict, TypeGuard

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
    "M3",
    "M3_Pro",
    "M3_Max",
    "M4",
    "M4_Pro",
    "M4_Max",
    "M4_Ultra",
    "M5",
    "M2_Ultra",
    "M2_Max",
    "M1_Max",
    "other",
]
RooflineBottleneck = Literal[
    "at_wall",
    "host_sync_bound",
    "recompute_bound",
    "launch_bound",
    "compute_bound",
    "memory_bound",
]

DEFAULT_DISPATCH_LATENCY_US: float = 6.0
DEFAULT_HOST_SYNC_LATENCY_US: float = 250.0
DEFAULT_MIN_DISPATCHES: int = 64
ROOFLINE_STOP_ETA: float = 0.85
ROOFLINE_SMALL_GAIN_STREAK_STOP: int = 2


@dataclass(frozen=True)
class ChipSpec:
    name: str
    peak_bw_gbps: float
    peak_fp16_tflops: float

    @property
    def ridge_point_flop_per_byte(self) -> float:
        return (self.peak_fp16_tflops * 1000.0) / self.peak_bw_gbps


CHIP_SPECS: dict[str, ChipSpec] = {
    "M3": ChipSpec(name="M3", peak_bw_gbps=100.0, peak_fp16_tflops=8.2),
    "M3_Pro": ChipSpec(name="M3_Pro", peak_bw_gbps=150.0, peak_fp16_tflops=14.8),
    "M3_Max": ChipSpec(name="M3_Max", peak_bw_gbps=400.0, peak_fp16_tflops=32.8),
    "M4": ChipSpec(name="M4", peak_bw_gbps=120.0, peak_fp16_tflops=9.2),
    "M4_Pro": ChipSpec(name="M4_Pro", peak_bw_gbps=273.0, peak_fp16_tflops=18.4),
    "M4_Max": ChipSpec(name="M4_Max", peak_bw_gbps=546.0, peak_fp16_tflops=36.8),
    "M4_Ultra": ChipSpec(name="M4_Ultra", peak_bw_gbps=819.0, peak_fp16_tflops=73.6),
    "M5": ChipSpec(name="M5", peak_bw_gbps=153.0, peak_fp16_tflops=12.0),
    "M2_Ultra": ChipSpec(name="M2_Ultra", peak_bw_gbps=800.0, peak_fp16_tflops=54.4),
    "M2_Max": ChipSpec(name="M2_Max", peak_bw_gbps=400.0, peak_fp16_tflops=27.2),
    "M1_Max": ChipSpec(name="M1_Max", peak_bw_gbps=400.0, peak_fp16_tflops=20.8),
}

_CHIP_LOOKUP: dict[str, ChipSpec] = {
    key.lower(): spec for key, spec in CHIP_SPECS.items()
}

CHIP_PEAK_BW_GBPS: dict[str, float] = {
    key: spec.peak_bw_gbps for key, spec in CHIP_SPECS.items()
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
    "M3",
    "M3_Pro",
    "M3_Max",
    "M4",
    "M4_Pro",
    "M4_Max",
    "M4_Ultra",
    "M5",
    "M2_Ultra",
    "M2_Max",
    "M1_Max",
    "other",
)


def resolve_chip_spec(chip: str) -> ChipSpec:
    normalized = chip.strip().lower().replace("-", "_").replace(" ", "_")
    spec = _CHIP_LOOKUP.get(normalized)
    if spec is None:
        supported = ", ".join(sorted(CHIP_SPECS.keys()))
        raise ValueError(f"Unsupported Apple Silicon chip '{chip}'. Supported: {supported}")
    return spec


@dataclass(frozen=True)
class RooflineResult:
    chip: str
    peak_bw_gbps: float
    peak_fp16_tflops: float
    ridge_point_flop_per_byte: float
    arithmetic_intensity_flop_per_byte: float
    t_mem_ms: float
    t_compute_ms: float
    t_launch_ms: float
    t_min_launch_ms: float
    t_roofline_ms: float
    tps_ceiling: float
    t_measured_ms: float | None
    measured_tps: float | None
    eta: float | None
    headroom_x: float | None
    dominant_bottleneck: RooflineBottleneck
    next_action: str
    stop_recommended: bool
    stop_reason: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "chip": self.chip,
            "peak_bw_gbps": round(self.peak_bw_gbps, 2),
            "peak_fp16_tflops": round(self.peak_fp16_tflops, 2),
            "ridge_point_flop_per_byte": round(self.ridge_point_flop_per_byte, 2),
            "arithmetic_intensity_flop_per_byte": round(self.arithmetic_intensity_flop_per_byte, 4),
            "t_mem_ms": round(self.t_mem_ms, 4),
            "t_compute_ms": round(self.t_compute_ms, 4),
            "t_launch_ms": round(self.t_launch_ms, 4),
            "t_min_launch_ms": round(self.t_min_launch_ms, 4),
            "t_roofline_ms": round(self.t_roofline_ms, 4),
            "tps_ceiling": round(self.tps_ceiling, 2),
            "t_measured_ms": round(self.t_measured_ms, 4) if self.t_measured_ms is not None else None,
            "measured_tps": round(self.measured_tps, 2) if self.measured_tps is not None else None,
            "eta": round(self.eta, 4) if self.eta is not None else None,
            "headroom_x": round(self.headroom_x, 4) if self.headroom_x is not None else None,
            "dominant_bottleneck": self.dominant_bottleneck,
            "next_action": self.next_action,
            "stop_recommended": self.stop_recommended,
            "stop_reason": self.stop_reason,
        }


def compute_roofline(
    *,
    chip: str,
    active_weight_gb: float,
    kv_read_mb: float = 0.0,
    flops_g: float = 0.0,
    dispatches: int = 0,
    host_syncs: int = 0,
    measured_tps: float | None = None,
    recompute_steps: int = 1,
    min_dispatches: int | None = None,
    l_disp_us: float = DEFAULT_DISPATCH_LATENCY_US,
    l_sync_us: float = DEFAULT_HOST_SYNC_LATENCY_US,
    consecutive_small_gains: int = 0,
) -> RooflineResult:
    if active_weight_gb < 0.0 or kv_read_mb < 0.0 or flops_g < 0.0:
        raise ValueError("active_weight_gb, kv_read_mb, and flops_g must be non-negative")
    if dispatches < 0 or host_syncs < 0 or consecutive_small_gains < 0:
        raise ValueError("dispatches, host_syncs, and consecutive_small_gains must be non-negative")
    if recompute_steps < 1:
        raise ValueError("recompute_steps must be >= 1")
    if l_disp_us < 0.0 or l_sync_us < 0.0:
        raise ValueError("l_disp_us and l_sync_us must be non-negative")
    if min_dispatches is not None and min_dispatches < 0:
        raise ValueError("min_dispatches must be non-negative")
    if measured_tps is not None and measured_tps <= 0.0:
        raise ValueError("measured_tps must be > 0")

    spec = resolve_chip_spec(chip)
    total_bytes_gb = active_weight_gb + (kv_read_mb / 1000.0)
    t_mem_ms = (total_bytes_gb / spec.peak_bw_gbps) * 1000.0
    t_compute_ms = flops_g / spec.peak_fp16_tflops
    l_disp_ms = l_disp_us / 1000.0
    l_sync_ms = l_sync_us / 1000.0
    t_launch_ms = (dispatches * l_disp_ms) + (host_syncs * l_sync_ms)
    eff_min_dispatches = (
        min(dispatches, DEFAULT_MIN_DISPATCHES)
        if min_dispatches is None
        else min(dispatches, min_dispatches)
    )
    t_min_launch_ms = eff_min_dispatches * l_disp_ms
    t_roofline_ms = max(t_mem_ms, t_compute_ms) + t_min_launch_ms
    tps_ceiling = (1000.0 / t_roofline_ms) if t_roofline_ms > 0.0 else 0.0
    arithmetic_intensity = (flops_g / total_bytes_gb) if total_bytes_gb > 0.0 else 0.0

    t_measured_ms: float | None = None
    eta: float | None = None
    headroom_x: float | None = None
    if measured_tps is not None:
        t_measured_ms = 1000.0 / measured_tps
        eta = t_roofline_ms / t_measured_ms if t_measured_ms > 0.0 else 0.0
        headroom_x = (1.0 / eta) if eta > 0.0 else 0.0

    dominant: RooflineBottleneck
    next_action: str
    stop_recommended = False
    stop_reason: str | None = None

    core_bound_ms = max(t_mem_ms, t_compute_ms)
    reducible_launch_ms = max(0.0, t_launch_ms - t_min_launch_ms)
    gap_ms = (t_measured_ms - t_roofline_ms) if t_measured_ms is not None else 0.0

    if eta is not None and eta >= ROOFLINE_STOP_ETA:
        dominant = "at_wall"
        stop_recommended = True
        stop_reason = f"eta={eta * 100.0:.1f}% >= {ROOFLINE_STOP_ETA * 100.0:.0f}% hardware roofline wall"
        next_action = (
            "STOP kernel optimization: near hardware roofline wall. "
            "Reduce W_active instead (lower-bit quant, KV compression, MoE/PHOTON sparsity, or speculative decoding)."
        )
    elif host_syncs > 0:
        dominant = "host_sync_bound"
        next_action = (
            "Eliminate per-layer host syncs first (Pattern 1: GPU-resident LUT / expertToSlot + MLX.compile, "
            "remove .item()/eval() from decode loop)."
        )
    elif recompute_steps > 1:
        dominant = "recompute_bound"
        next_action = (
            "Eliminate multi-step recomputation (Pattern 4/5: DualCache / Prefix-KV reuse, "
            "compiled block refinement, or TeaCache)."
        )
    elif (
        t_launch_ms >= 0.35 * core_bound_ms
        or (
            gap_ms > 0.0
            and reducible_launch_ms >= 0.40 * gap_ms
            and t_launch_ms >= 0.20 * core_bound_ms
        )
    ):
        dominant = "launch_bound"
        next_action = (
            "Fuse tiny dispatches into single-dispatch Metal kernels "
            "(Pattern 2: fused recurrence/elementwise MLXFast.metalKernel + MLX.compile)."
        )
    elif t_compute_ms > t_mem_ms:
        dominant = "compute_bound"
        next_action = (
            "Optimize ALU & L2 locality (Pattern 5: L2/simdgroup_matrix tiling, "
            "online softmax flash attention, fused AdaLN)."
        )
    else:
        dominant = "memory_bound"
        next_action = (
            "Cut redundant HBM round-trips (Pattern 3: in-register dequant/WHT + "
            "vectorized uint4/half4 GEMV, fuse RMSNorm/SiLU into matmul)."
        )

    if not stop_recommended and consecutive_small_gains >= ROOFLINE_SMALL_GAIN_STREAK_STOP:
        stop_recommended = True
        stop_reason = (
            f"{consecutive_small_gains} consecutive targeted moves yielded < 3% gain "
            "(diminishing returns threshold reached)"
        )
        next_action = (
            f"STOP kernel loop ({consecutive_small_gains} consecutive moves < 3% gain): "
            "record dead-ends in .basalt/metal-boost-memory.jsonl and reduce W_active instead."
        )

    return RooflineResult(
        chip=spec.name,
        peak_bw_gbps=spec.peak_bw_gbps,
        peak_fp16_tflops=spec.peak_fp16_tflops,
        ridge_point_flop_per_byte=spec.ridge_point_flop_per_byte,
        arithmetic_intensity_flop_per_byte=arithmetic_intensity,
        t_mem_ms=t_mem_ms,
        t_compute_ms=t_compute_ms,
        t_launch_ms=t_launch_ms,
        t_min_launch_ms=t_min_launch_ms,
        t_roofline_ms=t_roofline_ms,
        tps_ceiling=tps_ceiling,
        t_measured_ms=t_measured_ms,
        measured_tps=measured_tps,
        eta=eta,
        headroom_x=headroom_x,
        dominant_bottleneck=dominant,
        next_action=next_action,
        stop_recommended=stop_recommended,
        stop_reason=stop_reason,
    )


def format_roofline_result(result: RooflineResult, *, as_json: bool = False) -> str:
    if as_json:
        return json.dumps(result.to_json_dict(), indent=2, ensure_ascii=False)
    lines: list[str] = [
        f"Hardware Roofline ({result.chip}: B_peak={result.peak_bw_gbps:.0f} GB/s, "
        f"F_peak={result.peak_fp16_tflops:.1f} TFLOP/s, I*={result.ridge_point_flop_per_byte:.1f} FLOP/B):",
        f"  T_mem={result.t_mem_ms:.3f} ms | T_compute={result.t_compute_ms:.3f} ms | "
        f"T_launch={result.t_launch_ms:.3f} ms (T_min_launch={result.t_min_launch_ms:.3f} ms)",
        f"  T_roofline={result.t_roofline_ms:.3f} ms | TPS_ceiling={result.tps_ceiling:.2f} tok/s | "
        f"I={result.arithmetic_intensity_flop_per_byte:.2f} FLOP/B",
    ]
    if result.measured_tps is not None and result.eta is not None and result.headroom_x is not None:
        lines.append(
            f"  Measured={result.measured_tps:.2f} tok/s ({result.t_measured_ms:.3f} ms) | "
            f"eta={result.eta * 100.0:.1f}% | headroom={result.headroom_x:.2f}x"
        )
    lines.append(
        f"  Dominant={result.dominant_bottleneck} | stop_recommended={result.stop_recommended}"
    )
    if result.stop_reason:
        lines.append(f"  Stop reason: {result.stop_reason}")
    lines.append(f"  Next action: {result.next_action}")
    return "\n".join(lines)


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


LEGACY_TEXT_KEYS: Final[tuple[str, ...]] = ("notes", "techniques", "entries", "cases")
LEGACY_METRIC_MAP: Final[tuple[tuple[str, str], ...]] = (
    ("decode_tok_s", "decode_tok_s"),
    ("before_tok_s", "baseline_decode_tok_s"),
    ("after_tok_s", "decode_tok_s"),
    ("speedup", "decode_speedup"),
)


class _NormalizedRecordOptional(TypedDict, total=False):
    parity_ok: bool | None


class NormalizedRecordDict(_NormalizedRecordOptional):
    ts: str
    kind: EntryKind
    model: str
    chip: AppleChip
    regime: BottleneckRegime
    pattern: BoostPattern
    kernel: str
    summary: str
    metrics: BoostMetricsDict
    tags: list[str]


def _is_finite_non_negative_number(value: object) -> TypeGuard[int | float]:
    if type(value) is not int and type(value) is not float:
        return False
    return 0 <= value <= sys.float_info.max


def _legacy_record(raw: Mapping[str, object]) -> NormalizedRecordDict:
    timestamp = raw.get("timestamp")
    kind = raw.get("kind")
    if not isinstance(timestamp, str) or not timestamp.strip() or kind not in ENTRY_KINDS:
        raise ValueError("invalid legacy timestamp or kind")
    chip_raw = raw.get("chip")
    model_raw = raw.get("model")
    if not isinstance(chip_raw, str) or not chip_raw.strip():
        raise ValueError("invalid legacy chip")
    if not isinstance(model_raw, str) or not model_raw.strip():
        raise ValueError("invalid legacy model")
    chip_norm = chip_raw.partition("(")[0].strip().removeprefix("Apple ").replace(" ", "_")
    chip: AppleChip = chip_norm if chip_norm in CHIPS else "other"  # type: ignore[assignment]

    metrics: BoostMetricsDict = {}
    for source_key, target_key in LEGACY_METRIC_MAP:
        if source_key in raw:
            value = raw[source_key]
            if not _is_finite_non_negative_number(value) or target_key in metrics:
                raise ValueError("invalid or duplicate legacy metric")
            metrics[target_key] = float(value)  # type: ignore[literal-required]

    parts: list[str] = []
    branch_raw = raw.get("branch")
    if isinstance(branch_raw, str) and branch_raw.strip():
        parts.append(branch_raw.strip())
    for key in LEGACY_TEXT_KEYS:
        val = raw.get(key)
        if not val:
            continue
        if isinstance(val, str):
            parts.append(val)
        elif isinstance(val, (list, dict)):
            parts.append(json.dumps(val, ensure_ascii=False))
        else:
            raise ValueError("invalid legacy description field")
    target_parity = raw.get("target_parity_tok_s")
    if target_parity is not None and _is_finite_non_negative_number(target_parity):
        parts.append(f"target_parity_tok_s={target_parity}")
    if not parts:
        if metrics:
            parts.append(f"legacy {kind}")
        else:
            raise ValueError("missing legacy description")

    parity_raw = raw.get("parity_ok")
    if parity_raw is not None and not isinstance(parity_raw, bool):
        raise ValueError("parity_ok must be boolean or null")

    return {
        "ts": timestamp,
        "kind": kind,  # type: ignore[typeddict-item]
        "model": model_raw,
        "chip": chip,
        "regime": "unknown",
        "pattern": "other",
        "kernel": "unknown",
        "metrics": metrics,
        "tags": ["legacy"],
        "summary": " ".join(parts),
        "parity_ok": parity_raw,
    }


def _record_fields(raw: Mapping[str, object]) -> Mapping[str, object]:
    if "timestamp" not in raw or ("ts" in raw and raw.get("chip") in CHIPS):
        return raw
    legacy = _legacy_record(raw)
    if "ts" not in raw:
        return legacy
    metrics = raw.get("metrics", {})
    if raw["ts"] != legacy["ts"] or legacy["chip"] == "other" or not isinstance(metrics, dict):
        raise ValueError("invalid mixed Metal record")
    if any(not _is_finite_non_negative_number(value) for value in metrics.values()):
        raise ValueError("invalid mixed Metal metrics")
    return {
        **legacy,
        **raw,
        "chip": legacy["chip"],
        "metrics": {**legacy["metrics"], **metrics},
        "summary": raw.get("summary") or legacy["summary"],
    }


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
    metrics: BoostMetricsDict = field(default_factory=BoostMetricsDict)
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
    def from_json_dict(cls, raw: Mapping[str, object]) -> MetalBoostRecord:
        if not isinstance(raw, Mapping):
            raise ValueError("expected an object")
        source = _record_fields(raw)
        metrics_raw = source.get("metrics")
        metrics: BoostMetricsDict = metrics_raw if isinstance(metrics_raw, dict) else {}  # type: ignore[assignment]
        tags_raw = source.get("tags")
        tags = tuple(str(t) for t in tags_raw) if isinstance(tags_raw, list) else ()
        parity_raw = source.get("parity_ok")
        if parity_raw is not None and not isinstance(parity_raw, bool):
            raise ValueError("parity_ok must be boolean or null")
        parity_ok: bool | None = parity_raw
        regime_raw = source.get("regime", "unknown")
        if not isinstance(regime_raw, str):
            raise ValueError("invalid regime")
        regime_val: BottleneckRegime = regime_raw if regime_raw in REGIMES else "unknown"  # type: ignore[assignment]
        pattern_raw = source.get("pattern", "other")
        if not isinstance(pattern_raw, str):
            raise ValueError("invalid pattern")
        pattern_val: BoostPattern = pattern_raw if pattern_raw in PATTERNS else "other"  # type: ignore[assignment]
        ts_raw = source.get("ts")
        if not isinstance(ts_raw, str) or not ts_raw.strip():
            raise ValueError("invalid ts")
        kind_raw = source.get("kind")
        if kind_raw == "neutral":
            kind_raw = "hypothesis"
        if not isinstance(kind_raw, str) or kind_raw not in ENTRY_KINDS:
            raise ValueError("invalid kind")
        model_raw = source.get("model")
        if not isinstance(model_raw, str) or not model_raw.strip():
            raise ValueError("invalid model")
        chip_raw = source.get("chip")
        if not isinstance(chip_raw, str) or chip_raw not in CHIPS:
            raise ValueError("invalid chip")
        kernel_raw = source.get("kernel", "unknown")
        summary_raw = source.get("summary", "")
        return cls(
            ts=ts_raw,
            kind=kind_raw,  # type: ignore[arg-type]
            model=model_raw,
            chip=chip_raw,  # type: ignore[arg-type]
            regime=regime_val,
            pattern=pattern_val,
            kernel=str(kernel_raw),
            summary=str(summary_raw),
            metrics=metrics,
            issue=str(source["issue"]) if source.get("issue") is not None else None,
            commit=str(source["commit"]) if source.get("commit") is not None else None,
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
            for number, raw_line in enumerate(handle, 1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    records.append(MetalBoostRecord.from_json_dict(json.loads(stripped)))
                except (KeyError, ValueError, TypeError, OverflowError) as exc:
                    raise ValueError(f"Invalid Metal record at line {number}") from exc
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

        legacy = dict(timestamp=base.ts, kind="win", chip="Apple M4 Pro (24 GB)", model="local",
                      before_tok_s=2, after_tok_s=3, speedup=1.5, techniques=["bounded tiles"])
        legacy_cases = dict(
            timestamp=base.ts,
            kind="baseline",
            model="Qwen4-27B-A3B",
            chip="M4 Pro",
            branch="main",
            cases=[{"name": "decode", "tok_s": 30.2}],
            decode_tok_s=30.2,
            notes="",
            target_parity_tok_s=45.0,
            parity_ok=False,
        )
        legacy_entries = dict(
            timestamp=base.ts,
            kind="dead_end",
            model="Qwen4-27B-A3B",
            chip="M4 Pro",
            entries=[{"idea": "oversized batch"}],
        )
        with store.path.open("a", encoding="utf-8") as handle:
            for row in [legacy, legacy_entries, legacy_cases]:
                handle.write(json.dumps(row) + "\n")
        original = store.path.read_bytes()
        combined = store.load_all()
        assert store.path.read_bytes() == original and combined[:3] == loaded
        old = filter_records(combined, tag="legacy")
        assert len(old) == 3 and old[0].chip == "M4_Pro" and old[0].metrics["decode_speedup"] == 1.5
        assert old[0].parity_ok is None and old[2].chip == "M4_Pro" and old[2].parity_ok is False
        assert old[2].metrics["decode_tok_s"] == 30.2 and "target_parity_tok_s=45.0" in old[2].summary
        assert filter_records(old, text="oversized batch") == [old[1]]
        combined_summary = format_summary(combined)
        assert "Metal Kernel Boost Memory (6 records):" in combined_summary
        assert "Latest baseline:" in combined_summary and "Best win:" in combined_summary
        assert "DO NOT REPEAT" in combined_summary
        legacy_query_text = format_query_results(old)
        assert "target_parity_tok_s=45.0" in legacy_query_text and "oversized batch" in legacy_query_text
        partial_ts = MetalBoostRecord.from_json_dict(
            {"ts": base.ts, "kind": "lesson", "model": "local", "chip": "M4_Pro"}
        )
        assert partial_ts.regime == "unknown" and partial_ts.pattern == "other" and partial_ts.kernel == "unknown"
        mixed = dict(legacy, ts=base.ts, kernel="decode", summary="", metrics={}, issue="#1800")
        recovered = MetalBoostRecord.from_json_dict(mixed)
        assert recovered.chip == "M4_Pro" and recovered.kernel == "decode" and recovered.issue == "#1800"
        assert recovered.metrics["decode_speedup"] == 1.5 and "bounded tiles" in recovered.summary
        enriched = MetalBoostRecord.from_json_dict(dict(mixed, summary="new", metrics={"ttft_ms": 8.0}))
        assert enriched.summary == "new" and enriched.metrics == {**recovered.metrics, "ttft_ms": 8.0}
        for damaged in [dict(mixed, ts="wrong"), dict(mixed, chip="imaginary"), dict(mixed, metrics=[]),
                        dict(mixed, metrics={"ttft_ms": float("nan")}),
                        dict(legacy, speedup=True), dict(legacy, speedup=float("inf")), dict(legacy, speedup=10**400),
                        dict(legacy, decode_tok_s=3), dict(base.to_json_dict(), parity_ok="false"), {}]:
            store.path.write_bytes(original + json.dumps(damaged).encode() + b"\n")
            try:
                store.load_all()
            except ValueError as exc:
                assert "line 7" in str(exc)
            else:
                raise AssertionError("invalid record accepted")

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

    # Roofline self-tests across all regimes and stopping conditions
    lumine2 = compute_roofline(
        chip="m4-pro",
        active_weight_gb=6.50,
        kv_read_mb=46.0,
        flops_g=14.0,
        dispatches=240,
        host_syncs=0,
        measured_tps=38.13,
    )
    assert lumine2.dominant_bottleneck == "at_wall", f"Lumine2 expected at_wall, got {lumine2.dominant_bottleneck}"
    assert lumine2.stop_recommended is True, "Lumine2 at 92.9% must recommend STOP"
    assert lumine2.eta is not None and 0.925 <= lumine2.eta <= 0.935, f"Lumine2 eta expected ~0.929, got {lumine2.eta}"
    assert lumine2.headroom_x is not None and abs(lumine2.headroom_x - (1.0 / lumine2.eta)) < 1e-6
    assert "W_active" in lumine2.next_action

    qwen4 = compute_roofline(
        chip="M4_Pro",
        active_weight_gb=2.0,
        kv_read_mb=40.0,
        flops_g=6.0,
        dispatches=320,
        host_syncs=40,
        measured_tps=30.2,
    )
    assert qwen4.dominant_bottleneck == "host_sync_bound", f"Qwen4 expected host_sync_bound, got {qwen4.dominant_bottleneck}"
    assert qwen4.stop_recommended is False
    assert qwen4.t_launch_ms > 10.0
    assert qwen4.eta is not None and qwen4.eta < 0.35
    assert "host sync" in qwen4.next_action.lower()

    gigachat31 = compute_roofline(
        chip="m4-pro",
        active_weight_gb=1.1,
        kv_read_mb=20.0,
        flops_g=3.6,
        dispatches=900,
        host_syncs=0,
        measured_tps=83.5,
    )
    assert gigachat31.dominant_bottleneck == "launch_bound", (
        f"GigaChat3.1 expected launch_bound, got {gigachat31.dominant_bottleneck}"
    )
    assert gigachat31.stop_recommended is False
    assert gigachat31.t_launch_ms > gigachat31.t_mem_ms
    assert "fuse" in gigachat31.next_action.lower()

    flung8b = compute_roofline(
        chip="m4-pro",
        active_weight_gb=8.8,
        kv_read_mb=64.0,
        flops_g=16.0,
        dispatches=300,
        host_syncs=0,
        recompute_steps=32,
        measured_tps=3.31,
    )
    assert flung8b.dominant_bottleneck == "recompute_bound", (
        f"FLUNG-8B expected recompute_bound, got {flung8b.dominant_bottleneck}"
    )
    assert flung8b.stop_recommended is False
    assert flung8b.headroom_x is not None and flung8b.headroom_x > 5.0
    assert "DualCache" in flung8b.next_action and "TeaCache" in flung8b.next_action

    compute_case = compute_roofline(
        chip="m5",
        active_weight_gb=1.0,
        kv_read_mb=16.0,
        flops_g=200.0,
        dispatches=60,
        host_syncs=0,
        measured_tps=35.0,
    )
    assert compute_case.dominant_bottleneck == "compute_bound"
    assert compute_case.t_compute_ms > compute_case.t_mem_ms
    assert compute_case.stop_recommended is False

    mem_case = compute_roofline(
        chip="m4-max",
        active_weight_gb=8.0,
        kv_read_mb=64.0,
        flops_g=16.0,
        dispatches=100,
        host_syncs=0,
        measured_tps=45.0,
    )
    assert mem_case.dominant_bottleneck == "memory_bound"
    assert mem_case.stop_recommended is False

    diminishing_case = compute_roofline(
        chip="m4-max",
        active_weight_gb=8.0,
        kv_read_mb=64.0,
        flops_g=16.0,
        dispatches=100,
        host_syncs=0,
        measured_tps=45.0,
        consecutive_small_gains=2,
    )
    assert diminishing_case.stop_recommended is True
    assert diminishing_case.stop_reason is not None and "< 3%" in diminishing_case.stop_reason

    # CLI end-to-end JSON verification on the exact documented command
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(
            [
                "roofline",
                "--chip",
                "m4-pro",
                "--active-weight-gb",
                "1.8",
                "--kv-read-mb",
                "32",
                "--flops-g",
                "3.6",
                "--dispatches",
                "260",
                "--host-syncs",
                "0",
                "--measured-tps",
                "111.7",
                "--json",
            ]
        )
    assert rc == 0, f"roofline CLI returned {rc}"
    payload = json.loads(buf.getvalue())
    required_keys = (
        "t_mem_ms",
        "t_compute_ms",
        "t_launch_ms",
        "t_roofline_ms",
        "tps_ceiling",
        "eta",
        "headroom_x",
        "dominant_bottleneck",
        "next_action",
        "stop_recommended",
    )
    for key in required_keys:
        assert key in payload, f"missing required JSON key: {key}"
    assert isinstance(payload["stop_recommended"], bool)
    assert payload["tps_ceiling"] > 100.0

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

    p_roof = sub.add_parser(
        "roofline",
        help="Compute Apple Silicon hardware roofline ceiling, efficiency eta, and next action",
    )
    p_roof.add_argument("--chip", required=True, type=str)
    p_roof.add_argument("--active-weight-gb", required=True, type=float)
    p_roof.add_argument("--kv-read-mb", type=float, default=0.0)
    p_roof.add_argument("--flops-g", type=float, default=0.0)
    p_roof.add_argument("--dispatches", type=int, default=0)
    p_roof.add_argument("--host-syncs", type=int, default=0)
    p_roof.add_argument("--measured-tps", type=float, default=None)
    p_roof.add_argument("--recompute-steps", type=int, default=1)
    p_roof.add_argument("--min-dispatches", type=int, default=None)
    p_roof.add_argument("--l-disp-us", type=float, default=DEFAULT_DISPATCH_LATENCY_US)
    p_roof.add_argument("--l-sync-us", type=float, default=DEFAULT_HOST_SYNC_LATENCY_US)
    p_roof.add_argument("--consecutive-small-gains", type=int, default=0)
    p_roof.add_argument("--json", action="store_true", dest="as_json")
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
    if args.cmd == "roofline":
        try:
            result = compute_roofline(
                chip=args.chip,
                active_weight_gb=args.active_weight_gb,
                kv_read_mb=args.kv_read_mb,
                flops_g=args.flops_g,
                dispatches=args.dispatches,
                host_syncs=args.host_syncs,
                measured_tps=args.measured_tps,
                recompute_steps=args.recompute_steps,
                min_dispatches=args.min_dispatches,
                l_disp_us=args.l_disp_us,
                l_sync_us=args.l_sync_us,
                consecutive_small_gains=args.consecutive_small_gains,
            )
        except ValueError as err:
            print(str(err), file=sys.stderr)
            return 2
        print(format_roofline_result(result, as_json=args.as_json))
        return 0
    store = JSONLMetalBoostStore(memory_path)
    if args.cmd in ("summary", "query"):
        try:
            records = store.load_all()
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        if args.cmd == "summary":
            print(format_summary(records, model=args.model))
            return 0
        matched = filter_records(
            records,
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
