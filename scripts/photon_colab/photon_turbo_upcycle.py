#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import tempfile
import time
from typing import Final, Literal, TypedDict
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

SCRIPT_DIR: Final[Path] = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import photon_safe_io as safe_io  # noqa: E402
import turbo_photon_ops as ops  # noqa: E402

type ExecutionMode = Literal["synthetic", "production"]

type StageName = Literal[
    "stage0_teacher_cache",
    "stage1_codec_warmup",
    "stage2_latent_jepa",
    "stage3_rho1_decode",
]
type StageSelector = Literal[
    "all",
    "stage1_codec_warmup",
    "stage2_latent_jepa",
    "stage3_rho1_decode",
]
type WorkerRole = Literal["trainer", "teacher-eval-worker"]
type FP8Backend = Literal["transformer_engine", "bf16_fallback", "disabled"]
type LossBackend = Literal[
    "triton_tiled",
    "triton_gemm",
    "pytorch_tiled",
    "python_reference",
]
type FloatMatrix = Sequence[Sequence[float]]
type IntMatrix = Sequence[Sequence[int]]
type ParamVectors = dict[str, tuple[float, ...]]

SCHEMA_VERSION: Final[int] = 1
DEFAULT_SOFTCAP: Final[float] = 30.0
DEFAULT_TOP_K: Final[int] = 64
DEFAULT_RHO1_KEEP_FRACTION: Final[float] = 0.5
DEFAULT_BOUNDARY_STRIDE: Final[int] = 16
DEFAULT_RECURSIVE_ALPHA: Final[float] = 0.25
DEFAULT_DILOCO_OUTER_LR: Final[float] = 0.7
DEFAULT_DILOCO_MOMENTUM: Final[float] = 0.9
DEFAULT_CHUNK_TOKENS: Final[int] = 256
DEFAULT_VOCAB_TILE_SIZE: Final[int] = 4096
ALLOWED_SYNC_SCHEMES: Final[frozenset[str]] = frozenset({"file", "https", "http"})
LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"localhost", "127.0.0.1", "::1"})
CURRICULUM_STAGES: Final[tuple[StageName, ...]] = (
    "stage1_codec_warmup",
    "stage2_latent_jepa",
    "stage3_rho1_decode",
)
SAMPLE_LINEAR_DESCRIPTORS: Final[tuple[tuple[str, int, int], ...]] = (
    ("levels.0.chunker.proj", 64, 32),
    ("levels.0.converter.proj", 32, 64),
    ("levels.1.encoder.norm", 32, 32),
    ("lm_head", 32, 128),
    ("levels.1.encoder.layers.0.self_attn.q_proj", 32, 32),
    ("levels.1.encoder.layers.0.mlp.gate_proj", 32, 64),
)


class FreezeMaskDict(TypedDict):
    trunk_frozen: bool
    codec_frozen: bool
    lm_head_frozen: bool


class StageStepPlanDict(TypedDict):
    stage: StageName
    freeze_mask: FreezeMaskDict
    uses_lm_head: bool
    uses_local_decoder: bool
    kl_weight: float
    jepa_weight: float
    rho1_keep_fraction: float
    boundary_protected: bool
    recursive_consistency_weight: float
    learning_rate_scale: float


class SoftcapLossResult(TypedDict):
    ce: float
    kl: float
    rkl: float
    total: float
    backend: LossBackend
    allocated_dense_logits: Literal[False]


class FP8DispatchReport(TypedDict):
    requested: bool
    backend: FP8Backend
    reason: str
    eligible_modules: list[str]
    skipped_modules: list[str]


class DiLoCoSyncPayload(TypedDict):
    schema_version: int
    run_id: str
    sync_step: int
    inner_steps: int
    params: dict[str, list[float]]


class SidecarHeartbeat(TypedDict):
    schema_version: int
    run_id: str
    role: WorkerRole
    execution_mode: ExecutionMode
    synthetic: bool
    step: int
    stage: StageName
    teacher_eval_loss: float
    timestamp_utc: str


class TurboRunManifestDict(TypedDict):
    schema_version: int
    run_id: str
    role: WorkerRole
    execution_mode: ExecutionMode
    synthetic: bool
    stage: StageName
    completed_stages: list[StageName]
    global_step: int
    diloco_inner_steps: int
    diloco_sync_count: int
    diloco_sync_uri: str | None
    fp8_requested: bool
    fp8_backend: FP8Backend
    loss_backend: LossBackend
    ce_loss: float
    kl_loss: float
    jepa_loss: float
    total_loss: float
    rho1_keep_fraction: float
    boundary_protected: bool
    softcap: float
    top_k: int
    parity_max_abs_diff: float | None
    heartbeat_step: int
    timestamp_utc: str


@dataclass(frozen=True, slots=True)
class TurboUpcycleConfig:
    run_id: str = "turbo-photon-run"
    role: WorkerRole = "trainer"
    stage: StageSelector = "all"
    steps: int = 6
    diloco_inner_steps: int = 50
    diloco_sync_uri: str | None = None
    diloco_outer_lr: float = DEFAULT_DILOCO_OUTER_LR
    diloco_momentum: float = DEFAULT_DILOCO_MOMENTUM
    fp8_te: bool = False
    softcap: float = DEFAULT_SOFTCAP
    top_k: int = DEFAULT_TOP_K
    rho1_keep_fraction: float = DEFAULT_RHO1_KEEP_FRACTION
    boundary_stride: int = DEFAULT_BOUNDARY_STRIDE
    recursive_alpha: float = DEFAULT_RECURSIVE_ALPHA
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS
    vocab_tile_size: int = DEFAULT_VOCAB_TILE_SIZE
    output_dir: Path = Path("turbo_photon_out")
    sidecar_max_ticks: int = 1
    sidecar_interval_sec: float = 0.0
    seed: int = 1351
    synthetic: bool = False

    def validated(self) -> TurboUpcycleConfig:
        if not self.synthetic:
            raise ValueError(
                "production training mode is not implemented yet; pass --synthetic to run the synthetic smoke/parity driver"
            )
        if not self.run_id.strip():
            raise ValueError("run_id must not be empty")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.diloco_inner_steps < 1:
            raise ValueError(
                f"diloco_inner_steps must be >= 1, got {self.diloco_inner_steps}"
            )
        if self.diloco_sync_uri is not None:
            validated_uri = validate_sync_uri(self.diloco_sync_uri)
            parsed_sync = urlsplit(validated_uri)
            sync_scheme = parsed_sync.scheme.lower()
            sync_host = (parsed_sync.hostname or "").lower()
            if self.synthetic and sync_scheme != "file" and not (
                sync_scheme == "http" and sync_host in LOOPBACK_HOSTS
            ):
                raise ValueError(
                    f"Synthetic mode only permits file:// or loopback http:// diloco_sync_uri, got {self.diloco_sync_uri!r}"
                )
        if not math.isfinite(self.diloco_outer_lr) or self.diloco_outer_lr <= 0.0:
            raise ValueError(
                f"diloco_outer_lr must be finite and > 0, got {self.diloco_outer_lr}"
            )
        if not math.isfinite(self.diloco_momentum) or not (0.0 <= self.diloco_momentum < 1.0):
            raise ValueError(
                f"diloco_momentum must be in [0, 1), got {self.diloco_momentum}"
            )
        if not math.isfinite(self.softcap) or self.softcap < 0.0:
            raise ValueError(f"softcap must be finite and >= 0, got {self.softcap}")
        if self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if not math.isfinite(self.rho1_keep_fraction) or not (0.0 <= self.rho1_keep_fraction <= 1.0):
            raise ValueError(
                f"rho1_keep_fraction must be in [0, 1], got {self.rho1_keep_fraction}"
            )
        if self.boundary_stride < 0:
            raise ValueError(
                f"boundary_stride must be >= 0, got {self.boundary_stride}"
            )
        if not math.isfinite(self.recursive_alpha) or self.recursive_alpha < 0.0:
            raise ValueError(
                f"recursive_alpha must be finite and >= 0, got {self.recursive_alpha}"
            )
        if self.chunk_tokens < 1:
            raise ValueError(f"chunk_tokens must be >= 1, got {self.chunk_tokens}")
        if self.vocab_tile_size < 1:
            raise ValueError(f"vocab_tile_size must be >= 1, got {self.vocab_tile_size}")
        if self.sidecar_max_ticks < 1:
            raise ValueError(
                f"sidecar_max_ticks must be >= 1, got {self.sidecar_max_ticks}"
            )
        if not math.isfinite(self.sidecar_interval_sec) or self.sidecar_interval_sec < 0.0:
            raise ValueError(
                f"sidecar_interval_sec must be finite and >= 0, got {self.sidecar_interval_sec}"
            )
        return self


@dataclass(frozen=True, slots=True)
class DiLoCoOuterState:
    global_params: ParamVectors
    velocity: ParamVectors
    sync_count: int = 0


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def validate_sync_uri(uri: str) -> str:
    stripped = uri.strip()
    if not stripped or stripped != uri:
        raise ValueError("diloco_sync_uri must not be empty or contain surrounding whitespace")
    if any(ch.isspace() or ord(ch) < 0x20 for ch in stripped):
        raise ValueError(f"diloco_sync_uri contains control or whitespace chars: {uri!r}")
    if "\\" in stripped:
        raise ValueError(f"diloco_sync_uri must not contain backslashes: {uri!r}")
    lowered = stripped.lower()
    if "%00" in lowered or "%2e%2e" in lowered:
        raise ValueError(f"diloco_sync_uri contains forbidden encoded sequence: {uri!r}")
    parsed = urlsplit(stripped)
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"diloco_sync_uri must not contain userinfo: {uri!r}")
    if parsed.query or parsed.fragment:
        raise ValueError(f"diloco_sync_uri must not contain query or fragment: {uri!r}")
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_SYNC_SCHEMES:
        raise ValueError(
            f"Unsupported diloco_sync_uri scheme {scheme!r}; allowed: file, https, loopback http"
        )
    if scheme == "file":
        if parsed.netloc not in ("", "localhost"):
            raise ValueError(f"file URI must not specify remote host: {uri!r}")
        decoded_path = unquote(parsed.path)
        if not decoded_path.startswith("/") or "\0" in decoded_path or ".." in Path(decoded_path).parts:
            raise ValueError(f"file URI must use a clean absolute path without traversal: {uri!r}")
        return stripped
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError(f"{scheme} URI must include a hostname: {uri!r}")
    if scheme == "http" and host not in LOOPBACK_HOSTS:
        raise ValueError(
            f"Insecure http URI host {host!r} rejected; use https or loopback http"
        )
    return stripped


def wsd_learning_rate_scale(
    progress: float,
    warmup_fraction: float = 0.05,
    stable_fraction: float = 0.75,
) -> float:
    p = max(0.0, min(1.0, progress)) if math.isfinite(progress) else 0.0
    warmup = max(0.0, min(1.0, warmup_fraction))
    stable_end = max(warmup, min(1.0, warmup + max(0.0, stable_fraction)))
    if warmup > 0.0 and p < warmup:
        return p / warmup
    if p < stable_end:
        return 1.0
    decay_span = 1.0 - stable_end
    if decay_span <= 0.0:
        return 0.0
    decay_progress = min(1.0, (p - stable_end) / decay_span)
    return 0.5 * (1.0 + math.cos(math.pi * decay_progress))


def build_stage_step_plan(
    stage: StageName,
    *,
    progress: float = 0.0,
    rho1_keep_fraction: float = DEFAULT_RHO1_KEEP_FRACTION,
    recursive_alpha: float = DEFAULT_RECURSIVE_ALPHA,
) -> StageStepPlanDict:
    clamped_keep = (
        max(0.0, min(1.0, rho1_keep_fraction))
        if math.isfinite(rho1_keep_fraction)
        else DEFAULT_RHO1_KEEP_FRACTION
    )
    lr_scale = wsd_learning_rate_scale(progress)
    if stage == "stage0_teacher_cache":
        return {
            "stage": stage,
            "freeze_mask": {
                "trunk_frozen": True,
                "codec_frozen": True,
                "lm_head_frozen": True,
            },
            "uses_lm_head": False,
            "uses_local_decoder": False,
            "kl_weight": 0.0,
            "jepa_weight": 0.0,
            "rho1_keep_fraction": 0.0,
            "boundary_protected": False,
            "recursive_consistency_weight": 0.0,
            "learning_rate_scale": 0.0,
        }
    if stage == "stage1_codec_warmup":
        return {
            "stage": stage,
            "freeze_mask": {
                "trunk_frozen": True,
                "codec_frozen": False,
                "lm_head_frozen": True,
            },
            "uses_lm_head": True,
            "uses_local_decoder": True,
            "kl_weight": 1.0,
            "jepa_weight": 0.0,
            "rho1_keep_fraction": 1.0,
            "boundary_protected": False,
            "recursive_consistency_weight": recursive_alpha,
            "learning_rate_scale": lr_scale,
        }
    if stage == "stage2_latent_jepa":
        return {
            "stage": stage,
            "freeze_mask": {
                "trunk_frozen": False,
                "codec_frozen": True,
                "lm_head_frozen": True,
            },
            "uses_lm_head": False,
            "uses_local_decoder": False,
            "kl_weight": 0.0,
            "jepa_weight": 1.0,
            "rho1_keep_fraction": 0.0,
            "boundary_protected": False,
            "recursive_consistency_weight": 0.0,
            "learning_rate_scale": lr_scale,
        }
    return {
        "stage": "stage3_rho1_decode",
        "freeze_mask": {
            "trunk_frozen": False,
            "codec_frozen": False,
            "lm_head_frozen": False,
        },
        "uses_lm_head": True,
        "uses_local_decoder": True,
        "kl_weight": 1.0,
        "jepa_weight": 0.0,
        "rho1_keep_fraction": clamped_keep,
        "boundary_protected": True,
        "recursive_consistency_weight": recursive_alpha,
        "learning_rate_scale": lr_scale,
    }


def apply_freeze_mask_to_names(
    parameter_names: Sequence[str],
    freeze_mask: FreezeMaskDict,
) -> dict[str, bool]:
    requires_grad: dict[str, bool] = {}
    for name in parameter_names:
        low = name.lower()
        if "lm_head" in low:
            requires_grad[name] = not freeze_mask["lm_head_frozen"]
        elif any(key in low for key in ("chunker", "converter", "bridge", "local_decoder", "encoder_embed")):
            requires_grad[name] = not freeze_mask["codec_frozen"]
        else:
            requires_grad[name] = not freeze_mask["trunk_frozen"]
    return requires_grad


def resolve_loss_backend() -> LossBackend:
    if ops.HAS_TORCH and ops.HAS_TRITON and ops.torch is not None and ops.torch.cuda.is_available():
        return "triton_tiled"
    if ops.HAS_TORCH:
        return "pytorch_tiled"
    return "python_reference"


def resolve_fp8_te_dispatch(
    *,
    requested: bool,
    named_linears: Sequence[tuple[str, int, int]] = SAMPLE_LINEAR_DESCRIPTORS,
) -> FP8DispatchReport:
    eligible, skipped_pairs = ops.audit_fp8_eligible_names(named_linears)
    skipped = [name for name, _ in skipped_pairs]
    if not requested:
        return {
            "requested": False,
            "backend": "disabled",
            "reason": "fp8_not_requested",
            "eligible_modules": eligible,
            "skipped_modules": skipped,
        }
    has_te = importlib.util.find_spec("transformer_engine") is not None
    if not has_te:
        return {
            "requested": True,
            "backend": "bf16_fallback",
            "reason": "transformer_engine_unavailable",
            "eligible_modules": eligible,
            "skipped_modules": skipped,
        }
    if not ops.HAS_TORCH or ops.torch is None or not ops.torch.cuda.is_available():
        return {
            "requested": True,
            "backend": "bf16_fallback",
            "reason": "cuda_unavailable",
            "eligible_modules": eligible,
            "skipped_modules": skipped,
        }
    capability = ops.torch.cuda.get_device_capability()
    if (capability[0], capability[1]) < (9, 0):
        return {
            "requested": True,
            "backend": "bf16_fallback",
            "reason": f"compute_capability_{capability[0]}_{capability[1]}_below_9_0",
            "eligible_modules": eligible,
            "skipped_modules": skipped,
        }
    return {
        "requested": True,
        "backend": "transformer_engine",
        "reason": "hopper_te_available",
        "eligible_modules": eligible,
        "skipped_modules": skipped,
    }


def _to_fp32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", float(value)))[0]


def chunked_softcap_cce_topk_kl(
    pred_hidden: FloatMatrix,
    head_weight: FloatMatrix,
    targets: Sequence[int],
    top_indices: IntMatrix,
    top_probs: FloatMatrix,
    *,
    softcap: float = DEFAULT_SOFTCAP,
    temperature: float = 1.0,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    vocab_tile_size: int = DEFAULT_VOCAB_TILE_SIZE,
    ce_weight: float = 1.0,
    kl_weight: float = 1.0,
    tok_weights: Sequence[float] | None = None,
    fp32_round: bool = False,
) -> SoftcapLossResult:
    n = len(pred_hidden)
    vocab_size = len(head_weight)
    if len(targets) != n or len(top_indices) != n or len(top_probs) != n:
        raise ValueError("pred_hidden, targets, top_indices, and top_probs length mismatch")
    if tok_weights is not None and len(tok_weights) != n:
        raise ValueError("tok_weights length mismatch")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if softcap < 0.0 or not math.isfinite(softcap):
        raise ValueError(f"softcap must be finite and >= 0, got {softcap}")
    if chunk_tokens < 1 or vocab_tile_size < 1:
        raise ValueError("chunk_tokens and vocab_tile_size must be >= 1")
    for idx_row, prob_row in zip(top_indices, top_probs):
        if len(idx_row) != len(prob_row):
            raise ValueError("top_indices and top_probs row length mismatch")
        for vid in idx_row:
            if vid < 0 or vid >= vocab_size:
                raise ValueError(f"top-k index {vid} out of bounds for vocab_size={vocab_size}")

    backend: LossBackend = "python_reference"
    if n == 0 or vocab_size == 0:
        return {
            "ce": 0.0,
            "kl": 0.0,
            "rkl": 0.0,
            "total": 0.0,
            "backend": backend,
            "allocated_dense_logits": False,
        }

    h_rows = (
        [[_to_fp32(v) for v in row] for row in pred_hidden]
        if fp32_round
        else pred_hidden
    )
    w_rows = (
        [[_to_fp32(v) for v in row] for row in head_weight]
        if fp32_round
        else head_weight
    )
    global_denom = (
        max(1.0, sum(float(w) for w in tok_weights))
        if tok_weights is not None
        else float(n)
    )
    ce_acc = 0.0
    kl_acc = 0.0
    rkl_acc = 0.0
    for start in range(0, n, chunk_tokens):
        end = min(n, start + chunk_tokens)
        w_chunk = tok_weights[start:end] if tok_weights is not None else None
        chunk_denom = (
            max(1.0, sum(float(w) for w in w_chunk))
            if w_chunk is not None
            else float(end - start)
        )
        part = ops.online_softcap_ce_kl_reference_py(
            h_rows[start:end],
            w_rows,
            targets[start:end],
            top_indices[start:end],
            top_probs[start:end],
            softcap=softcap,
            temperature=temperature,
            vocab_tile_size=vocab_tile_size,
            tok_weights=w_chunk,
            kl_direction="forward",
        )
        ce_acc += float(part["ce"]) * chunk_denom
        kl_acc += float(part["kl"]) * chunk_denom
        rkl_acc += float(part["rkl"]) * chunk_denom

    ce_val = ce_acc / global_denom
    kl_val = kl_acc / global_denom
    rkl_val = rkl_acc / global_denom
    if fp32_round:
        ce_val = _to_fp32(ce_val)
        kl_val = _to_fp32(kl_val)
        rkl_val = _to_fp32(rkl_val)
    total = ce_weight * ce_val + kl_weight * kl_val
    return {
        "ce": ce_val,
        "kl": kl_val,
        "rkl": rkl_val,
        "total": total,
        "backend": backend,
        "allocated_dense_logits": False,
    }


def dense_fp32_softcap_cce_topk_kl_reference(
    pred_hidden: FloatMatrix,
    head_weight: FloatMatrix,
    targets: Sequence[int],
    top_indices: IntMatrix,
    top_probs: FloatMatrix,
    *,
    softcap: float = DEFAULT_SOFTCAP,
    temperature: float = 1.0,
    tok_weights: Sequence[float] | None = None,
) -> tuple[float, float, float]:
    n = len(pred_hidden)
    vocab_size = len(head_weight)
    if n == 0 or vocab_size == 0:
        return 0.0, 0.0, 0.0
    weights = [float(w) for w in tok_weights] if tok_weights is not None else [1.0] * n
    denom = max(1.0, sum(weights)) if tok_weights is not None else float(n)
    t2 = temperature * temperature
    ce_sum = 0.0
    kl_sum = 0.0
    rkl_sum = 0.0
    for i in range(n):
        h = [_to_fp32(v) for v in pred_hidden[i]]
        logits: list[float] = []
        for v in range(vocab_size):
            w_row = head_weight[v]
            raw = sum(h[d] * _to_fp32(w_row[d]) for d in range(len(h)))
            raw = _to_fp32(raw)
            z = _to_fp32(softcap * math.tanh(raw / softcap)) if softcap > 0.0 else raw
            logits.append(z)
        scaled = [_to_fp32(z / temperature) for z in logits] if temperature != 1.0 else logits
        max_s = max(scaled)
        lse_t = max_s + math.log(sum(math.exp(s - max_s) for s in scaled))
        log_p = [s - lse_t for s in scaled]
        if temperature == 1.0:
            ce_tok = -log_p[targets[i]]
        else:
            max_z = max(logits)
            lse_1 = max_z + math.log(sum(math.exp(z - max_z) for z in logits))
            ce_tok = lse_1 - logits[targets[i]]

        log_p_k = [log_p[vid] for vid in top_indices[i]]
        q_k = [max(1e-9, float(q)) for q in top_probs[i]]
        q_tail = max(1e-9, 1.0 - min(1.0, sum(q_k)))
        p_k = [math.exp(lp) for lp in log_p_k]
        p_tail = max(1e-9, 1.0 - min(1.0 - 1e-7, sum(p_k)))
        fwd = sum(q * (math.log(q) - lp) for q, lp in zip(q_k, log_p_k)) + q_tail * (
            math.log(q_tail) - math.log(p_tail)
        )
        rev = sum(p * (lp - math.log(q)) for p, lp, q in zip(p_k, log_p_k, q_k)) + p_tail * (
            math.log(p_tail) - math.log(q_tail)
        )
        wi = weights[i]
        ce_sum += ce_tok * wi
        kl_sum += fwd * wi * t2
        rkl_sum += rev * wi * t2
    return ce_sum / denom, kl_sum / denom, rkl_sum / denom


def compute_stage2_latent_jepa_loss(
    student_latents: FloatMatrix,
    teacher_latents: FloatMatrix,
) -> float:
    if len(student_latents) != len(teacher_latents):
        raise ValueError("student_latents and teacher_latents length mismatch")
    if not student_latents:
        return 0.0
    total = 0.0
    count = 0
    for s_row, t_row in zip(student_latents, teacher_latents):
        if len(s_row) != len(t_row):
            raise ValueError("latent vector dimension mismatch")
        for s_val, t_val in zip(s_row, t_row):
            diff = float(s_val) - float(t_val)
            total += diff * diff
            count += 1
    return total / float(max(1, count))


def diloco_nesterov_step(
    state: DiLoCoOuterState,
    worker_params_list: Sequence[ParamVectors],
    *,
    outer_lr: float = DEFAULT_DILOCO_OUTER_LR,
    momentum: float = DEFAULT_DILOCO_MOMENTUM,
) -> DiLoCoOuterState:
    if not worker_params_list:
        raise ValueError("worker_params_list must not be empty")
    if not math.isfinite(outer_lr) or outer_lr <= 0.0:
        raise ValueError(f"outer_lr must be finite and > 0, got {outer_lr}")
    if not math.isfinite(momentum) or not (0.0 <= momentum < 1.0):
        raise ValueError(f"momentum must be in [0, 1), got {momentum}")

    num_workers = float(len(worker_params_list))
    new_global: ParamVectors = {}
    new_velocity: ParamVectors = {}
    for name, g_vec in state.global_params.items():
        v_prev = state.velocity.get(name, (0.0,) * len(g_vec))
        if len(v_prev) != len(g_vec):
            raise ValueError(f"velocity length mismatch for parameter {name!r}")
        for worker in worker_params_list:
            if name not in worker or len(worker[name]) != len(g_vec):
                raise ValueError(f"worker parameter mismatch for {name!r}")
        updated_g: list[float] = []
        updated_v: list[float] = []
        for idx, g_val in enumerate(g_vec):
            avg_delta = sum(g_val - worker[name][idx] for worker in worker_params_list) / num_workers
            v_next = momentum * v_prev[idx] + avg_delta
            nesterov_grad = avg_delta + momentum * v_next
            updated_v.append(v_next)
            updated_g.append(g_val - outer_lr * nesterov_grad)
        new_global[name] = tuple(updated_g)
        new_velocity[name] = tuple(updated_v)
    return DiLoCoOuterState(
        global_params=new_global,
        velocity=new_velocity,
        sync_count=state.sync_count + 1,
    )


type JsonPayload = DiLoCoSyncPayload | SidecarHeartbeat | TurboRunManifestDict


class _NoRedirectHandler(HTTPRedirectHandler):
    def redirect_request(  # type: ignore[override]
        self,
        req: Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> Request | None:
        raise ValueError(f"HTTP redirect ({code}) rejected for diloco_sync_uri")


def _atomic_write_json(path: Path, payload: JsonPayload) -> None:
    safe_io.safe_atomic_write_json(path, payload, sort_keys=False)


def push_diloco_sync_payload(uri: str, payload: DiLoCoSyncPayload) -> Path | None:
    validated = validate_sync_uri(uri)
    parsed = urlsplit(validated)
    if parsed.scheme.lower() == "file":
        target = Path(unquote(parsed.path))
        if target.suffix != ".json":
            target = target / f"sync_step_{payload['sync_step']}.json"
        _atomic_write_json(target, payload)
        return target
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    req = Request(
        validated,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = build_opener(_NoRedirectHandler())
    with opener.open(req, timeout=10.0) as resp:
        resp.read(65536)
    return None


def make_synthetic_eval_problem(
    *,
    seed: int,
    num_tokens: int = 16,
    hidden_dim: int = 8,
    vocab_size: int = 128,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[
    list[list[float]],
    list[list[float]],
    list[int],
    list[list[int]],
    list[list[float]],
]:
    rng = random.Random(seed)
    eff_k = min(top_k, vocab_size)
    hidden = [[rng.gauss(0.0, 1.0) for _ in range(hidden_dim)] for _ in range(num_tokens)]
    head_w = [[rng.gauss(0.0, 0.5) for _ in range(hidden_dim)] for _ in range(vocab_size)]
    targets = [rng.randrange(vocab_size) for _ in range(num_tokens)]
    top_indices = [rng.sample(range(vocab_size), eff_k) for _ in range(num_tokens)]
    top_probs: list[list[float]] = []
    for _ in range(num_tokens):
        raw_p = [rng.uniform(0.05, 1.0) for _ in range(eff_k)]
        norm = sum(raw_p) / 0.95
        top_probs.append([p / norm for p in raw_p])
    return hidden, head_w, targets, top_indices, top_probs


def run_teacher_eval_sidecar(config: TurboUpcycleConfig) -> TurboRunManifestDict:
    cfg = config.validated()
    hidden, head_w, targets, top_indices, top_probs = make_synthetic_eval_problem(
        seed=cfg.seed,
        top_k=cfg.top_k,
    )
    fp8_backend: FP8Backend = "disabled"
    ce_loss = 0.0
    kl_loss = 0.0
    heartbeat_step = 0
    for tick in range(1, cfg.sidecar_max_ticks + 1):
        loss_res = chunked_softcap_cce_topk_kl(
            hidden,
            head_w,
            targets,
            top_indices,
            top_probs,
            softcap=cfg.softcap,
            chunk_tokens=cfg.chunk_tokens,
            vocab_tile_size=cfg.vocab_tile_size,
        )
        ce_loss = loss_res["ce"]
        kl_loss = loss_res["kl"]
        heartbeat_step = tick
        heartbeat: SidecarHeartbeat = {
            "schema_version": SCHEMA_VERSION,
            "run_id": cfg.run_id,
            "role": "teacher-eval-worker",
            "execution_mode": "synthetic",
            "synthetic": True,
            "step": heartbeat_step,
            "stage": "stage0_teacher_cache",
            "teacher_eval_loss": ce_loss,
            "timestamp_utc": utc_now_iso(),
        }
        _atomic_write_json(cfg.output_dir / "sidecar_heartbeat.json", heartbeat)
        if tick < cfg.sidecar_max_ticks and cfg.sidecar_interval_sec > 0.0:
            time.sleep(cfg.sidecar_interval_sec)

    manifest: TurboRunManifestDict = {
        "schema_version": SCHEMA_VERSION,
        "run_id": cfg.run_id,
        "role": "teacher-eval-worker",
        "execution_mode": "synthetic",
        "synthetic": True,
        "stage": "stage0_teacher_cache",
        "completed_stages": ["stage0_teacher_cache"],
        "global_step": heartbeat_step,
        "diloco_inner_steps": cfg.diloco_inner_steps,
        "diloco_sync_count": 0,
        "diloco_sync_uri": cfg.diloco_sync_uri,
        "fp8_requested": cfg.fp8_te,
        "fp8_backend": fp8_backend,
        "loss_backend": "python_reference",
        "ce_loss": ce_loss,
        "kl_loss": kl_loss,
        "jepa_loss": 0.0,
        "total_loss": ce_loss,
        "rho1_keep_fraction": 0.0,
        "boundary_protected": False,
        "softcap": cfg.softcap,
        "top_k": cfg.top_k,
        "parity_max_abs_diff": None,
        "heartbeat_step": heartbeat_step,
        "timestamp_utc": utc_now_iso(),
    }
    _atomic_write_json(cfg.output_dir / "turbo_run_manifest.json", manifest)
    return manifest


def _selected_stages(selector: StageSelector) -> tuple[StageName, ...]:
    if selector == "all":
        return CURRICULUM_STAGES
    return (selector,)


def run_trainer(config: TurboUpcycleConfig) -> TurboRunManifestDict:
    cfg = config.validated()
    hidden, head_w, targets, top_indices, top_probs = make_synthetic_eval_problem(
        seed=cfg.seed,
        top_k=cfg.top_k,
    )
    rng = random.Random(cfg.seed + 17)
    student_latents = [[v + rng.gauss(0.0, 0.15) for v in row] for row in hidden]
    fp8_backend: FP8Backend = "disabled"
    stages = _selected_stages(cfg.stage)

    outer_state = DiLoCoOuterState(
        global_params={"codec": (0.0, 0.0), "trunk": (0.0, 0.0)},
        velocity={"codec": (0.0, 0.0), "trunk": (0.0, 0.0)},
    )
    ce_loss = 0.0
    kl_loss = 0.0
    jepa_loss = 0.0
    total_loss = 0.0
    parity_diff: float | None = None
    last_loss_backend: LossBackend = "python_reference"
    completed: list[StageName] = []
    last_stage: StageName = stages[-1]
    last_plan = build_stage_step_plan(
        last_stage,
        progress=1.0,
        rho1_keep_fraction=cfg.rho1_keep_fraction,
        recursive_alpha=cfg.recursive_alpha,
    )
    global_step = 0

    for stage in stages:
        last_stage = stage
        for local_step in range(1, cfg.steps + 1):
            global_step += 1
            progress = float(local_step) / float(cfg.steps)
            plan = build_stage_step_plan(
                stage,
                progress=progress,
                rho1_keep_fraction=cfg.rho1_keep_fraction,
                recursive_alpha=cfg.recursive_alpha,
            )
            last_plan = plan
            if stage == "stage2_latent_jepa":
                jepa_loss = compute_stage2_latent_jepa_loss(student_latents, hidden)
                total_loss = jepa_loss
            else:
                tok_weights: list[float] | None = None
                if stage == "stage3_rho1_decode":
                    student_ce = [1.0 + 0.25 * float(i % 5) for i in range(len(targets))]
                    teacher_ce = [0.8 for _ in range(len(targets))]
                    tok_weights = ops.compute_rho1_token_weights_py(
                        student_ce,
                        teacher_ce,
                        top_frac=cfg.rho1_keep_fraction,
                        boundary_stride=cfg.boundary_stride,
                    )
                loss_res = chunked_softcap_cce_topk_kl(
                    hidden,
                    head_w,
                    targets,
                    top_indices,
                    top_probs,
                    softcap=cfg.softcap,
                    chunk_tokens=cfg.chunk_tokens,
                    vocab_tile_size=cfg.vocab_tile_size,
                    kl_weight=plan["kl_weight"],
                    tok_weights=tok_weights,
                    fp32_round=True,
                )
                ce_loss = loss_res["ce"]
                kl_loss = loss_res["kl"]
                total_loss = loss_res["total"]
                last_loss_backend = loss_res["backend"]
                ref_ce, ref_kl, _ = dense_fp32_softcap_cce_topk_kl_reference(
                    hidden,
                    head_w,
                    targets,
                    top_indices,
                    top_probs,
                    softcap=cfg.softcap,
                    tok_weights=tok_weights,
                )
                step_parity = max(
                    abs(ce_loss - ref_ce),
                    abs(kl_loss - ref_kl),
                )
                parity_diff = (
                    step_parity
                    if parity_diff is None
                    else max(parity_diff, step_parity)
                )

            if global_step % cfg.diloco_inner_steps == 0:
                lr = 0.01 * plan["learning_rate_scale"]
                local_params: ParamVectors = {
                    name: tuple(val - lr for val in vec)
                    for name, vec in outer_state.global_params.items()
                }
                outer_state = diloco_nesterov_step(
                    outer_state,
                    [local_params],
                    outer_lr=cfg.diloco_outer_lr,
                    momentum=cfg.diloco_momentum,
                )
                if cfg.diloco_sync_uri is not None:
                    sync_payload: DiLoCoSyncPayload = {
                        "schema_version": SCHEMA_VERSION,
                        "run_id": cfg.run_id,
                        "sync_step": outer_state.sync_count,
                        "inner_steps": cfg.diloco_inner_steps,
                        "params": {k: list(v) for k, v in outer_state.global_params.items()},
                    }
                    push_diloco_sync_payload(cfg.diloco_sync_uri, sync_payload)
        completed.append(stage)

    manifest: TurboRunManifestDict = {
        "schema_version": SCHEMA_VERSION,
        "run_id": cfg.run_id,
        "role": "trainer",
        "execution_mode": "synthetic",
        "synthetic": True,
        "stage": last_stage,
        "completed_stages": completed,
        "global_step": global_step,
        "diloco_inner_steps": cfg.diloco_inner_steps,
        "diloco_sync_count": outer_state.sync_count,
        "diloco_sync_uri": cfg.diloco_sync_uri,
        "fp8_requested": cfg.fp8_te,
        "fp8_backend": fp8_backend,
        "loss_backend": last_loss_backend,
        "ce_loss": ce_loss,
        "kl_loss": kl_loss,
        "jepa_loss": jepa_loss,
        "total_loss": total_loss,
        "rho1_keep_fraction": last_plan["rho1_keep_fraction"],
        "boundary_protected": last_plan["boundary_protected"],
        "softcap": cfg.softcap,
        "top_k": cfg.top_k,
        "parity_max_abs_diff": parity_diff,
        "heartbeat_step": global_step,
        "timestamp_utc": utc_now_iso(),
    }
    _atomic_write_json(cfg.output_dir / "turbo_run_manifest.json", manifest)
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> TurboUpcycleConfig:
    parser = argparse.ArgumentParser(
        description="Turbo-PHOTON 3-Stage Fast Upcycling Runner (#1351)"
    )
    parser.add_argument("--run-id", default="turbo-photon-run")
    parser.add_argument(
        "--role",
        choices=("trainer", "teacher-eval-worker"),
        default="trainer",
    )
    parser.add_argument(
        "--stage",
        choices=(
            "all",
            "stage1_codec_warmup",
            "stage2_latent_jepa",
            "stage3_rho1_decode",
        ),
        default="all",
    )
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--diloco-inner-steps", type=int, default=50)
    parser.add_argument("--diloco-sync-uri", default=None)
    parser.add_argument("--fp8-te", action="store_true")
    parser.add_argument("--softcap", type=float, default=DEFAULT_SOFTCAP)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument(
        "--rho1-keep-fraction",
        type=float,
        default=DEFAULT_RHO1_KEEP_FRACTION,
    )
    parser.add_argument("--boundary-stride", type=int, default=DEFAULT_BOUNDARY_STRIDE)
    parser.add_argument("--chunk-tokens", type=int, default=DEFAULT_CHUNK_TOKENS)
    parser.add_argument("--vocab-tile-size", type=int, default=DEFAULT_VOCAB_TILE_SIZE)
    parser.add_argument("--output-dir", type=Path, default=Path("turbo_photon_out"))
    parser.add_argument("--sidecar-max-ticks", type=int, default=1)
    parser.add_argument("--sidecar-interval-sec", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1351)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run the explicit synthetic smoke/parity driver (production training not implemented yet)",
    )
    ns = parser.parse_args(list(argv) if argv is not None else None)
    return TurboUpcycleConfig(
        run_id=str(ns.run_id),
        role=ns.role,
        stage=ns.stage,
        steps=int(ns.steps),
        diloco_inner_steps=int(ns.diloco_inner_steps),
        diloco_sync_uri=str(ns.diloco_sync_uri) if ns.diloco_sync_uri is not None else None,
        fp8_te=bool(ns.fp8_te),
        softcap=float(ns.softcap),
        top_k=int(ns.top_k),
        rho1_keep_fraction=float(ns.rho1_keep_fraction),
        boundary_stride=int(ns.boundary_stride),
        chunk_tokens=int(ns.chunk_tokens),
        vocab_tile_size=int(ns.vocab_tile_size),
        output_dir=Path(ns.output_dir),
        sidecar_max_ticks=int(ns.sidecar_max_ticks),
        sidecar_interval_sec=float(ns.sidecar_interval_sec),
        seed=int(ns.seed),
        synthetic=bool(ns.synthetic),
    ).validated()


def main(argv: Sequence[str] | None = None) -> int:
    try:
        cfg = parse_args(argv)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if cfg.role == "teacher-eval-worker":
        manifest = run_teacher_eval_sidecar(cfg)
    else:
        manifest = run_trainer(cfg)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
