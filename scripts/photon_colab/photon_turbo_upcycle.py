#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
import errno
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import stat
import struct
import sys
import tempfile
import time
from typing import Final, Literal, NotRequired, TypedDict
import uuid
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

SCRIPT_DIR: Final[Path] = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import photon_safe_io as safe_io  # noqa: E402
import turbo_photon_ops as ops  # noqa: E402

type ExecutionMode = Literal["synthetic", "real", "production"]
type TensorDType = Literal["F32", "F16", "BF16"]
type FloatVector = list[float]
type FloatMatrix2D = list[FloatVector]
type SafetensorsHeader = dict[str, SafetensorsEntryDict | dict[str, str]]
type TokenBatch = list[list[int]]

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
DEFAULT_CHUNK_FACTOR: Final[int] = 2
DEFAULT_COND_LENGTH: Final[int] = 1
DEFAULT_REAL_LR: Final[float] = 0.05
DEFAULT_MAX_GRAD_NORM: Final[float] = 1.0
MAX_SAFETENSORS_HEADER_BYTES: Final[int] = 100_000_000
MAX_SAFETENSORS_FILE_BYTES: Final[int] = 64 * 1024 * 1024 * 1024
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


class SafetensorsEntryDict(TypedDict):
    dtype: TensorDType
    shape: list[int]
    data_offsets: list[int]


class ArtifactDigestDict(TypedDict):
    filename: str
    sha256: str
    bytes: int


class UNetPartitionDict(TypedDict):
    donor_num_layers: int
    encoder_donor_layers: list[int]
    context_donor_layers: list[int]
    decoder_donor_layers: list[int]


class StageMetricDict(TypedDict):
    stage: StageName
    steps: int
    initial_loss: float
    final_loss: float
    ce_loss: float
    kl_loss: float
    jepa_loss: float


class DonorConfigDict(TypedDict):
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    qk_norm: bool


class ExportedPHOTONConfigDict(TypedDict):
    model_type: Literal["photon"]
    vocab_size: int
    levels: int
    chunk_factors: list[int]
    conditioning_lengths: list[int]
    hidden_dim: int
    encoder_embed_dim: int
    intermediate_dim: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    chunker_type: Literal["linear"]
    converter_type: Literal["linear"]
    decoding_mode: Literal["hier_gen"]
    recursive_loss_alpha: float
    qk_norm: bool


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
    donor_dir: NotRequired[str]
    exported_config: NotRequired[ArtifactDigestDict]
    exported_weights: NotRequired[ArtifactDigestDict]
    exported_tensor_count: NotRequired[int]
    unet_partition: NotRequired[UNetPartitionDict]
    stage_metrics: NotRequired[list[StageMetricDict]]
    tokens_source: NotRequired[str]
    sequence_count: NotRequired[int]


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
    donor_dir: Path | None = None
    corpus_jsonl: Path | None = None
    tokens_file: Path | None = None
    chunk_factor: int = DEFAULT_CHUNK_FACTOR
    cond_length: int = DEFAULT_COND_LENGTH
    lr: float = DEFAULT_REAL_LR

    def validated(self) -> TurboUpcycleConfig:
        if self.synthetic and self.donor_dir is not None:
            raise ValueError("cannot combine --donor-dir with --synthetic")
        if not self.synthetic and self.donor_dir is None:
            raise ValueError(
                "pass --donor-dir <path> for real execution or --synthetic for the smoke/parity driver"
            )
        if self.corpus_jsonl is not None and self.tokens_file is not None:
            raise ValueError("cannot combine --corpus-jsonl with --tokens-file")
        if self.chunk_factor < 1 or self.chunk_factor > 4096:
            raise ValueError(f"chunk_factor must be in 1..4096, got {self.chunk_factor}")
        if self.cond_length < 1 or self.cond_length > 4096:
            raise ValueError(f"cond_length must be in 1..4096, got {self.cond_length}")
        if not math.isfinite(self.lr) or self.lr <= 0.0:
            raise ValueError(f"lr must be finite and > 0, got {self.lr}")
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
    if cfg.donor_dir is not None:
        return run_real_teacher_eval_sidecar(cfg)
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


@dataclass(slots=True)
class TensorData:
    shape: tuple[int, ...]
    values: FloatVector

    @property
    def numel(self) -> int:
        prod = 1
        for dim in self.shape:
            prod *= dim
        return prod

    def copy(self) -> TensorData:
        return TensorData(shape=self.shape, values=list(self.values))


def _assert_all_finite(name: str, values: Sequence[float]) -> None:
    for idx, val in enumerate(values):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value detected in tensor {name!r} at index {idx}: {val!r}")


def _validate_rel_parts(rel_path: str) -> list[str]:
    if not rel_path or "\x00" in rel_path or "\\" in rel_path or rel_path.startswith("/"):
        raise ValueError(f"Unsafe relative path: {rel_path!r}")
    parts = Path(rel_path).parts
    if not parts:
        raise ValueError(f"Empty relative path: {rel_path!r}")
    for part in parts:
        if part in ("", ".", ".."):
            raise ValueError(f"Refusing path traversal component {part!r} in {rel_path!r}")
    return list(parts)


def _open_existing_dir_nofollow(path: Path) -> int:
    parent_parts, leaf = safe_io._validate_output_path(path)
    cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for idx, part in enumerate([*parent_parts, leaf]):
            try:
                if idx == 0:
                    next_fd, _ = safe_io._open_root_step(cur_fd, part)
                else:
                    next_fd = safe_io._open_dir_nofollow(part, dir_fd=cur_fd)
            except FileNotFoundError as exc:
                raise ValueError(f"Directory does not exist: {path}") from exc
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ValueError(
                        f"Refusing symlink or non-directory component {part!r} in {path}"
                    ) from exc
                raise
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def _read_regular_file_nofollow(base_dir_fd: int, rel_path: str, *, max_bytes: int = MAX_SAFETENSORS_FILE_BYTES) -> bytes:
    parts = _validate_rel_parts(rel_path)
    cur_fd = base_dir_fd
    owned_dir = False
    try:
        for part in parts[:-1]:
            try:
                next_fd = safe_io._open_dir_nofollow(part, dir_fd=cur_fd)
            except FileNotFoundError as exc:
                raise ValueError(f"Missing directory component {part!r} for {rel_path!r}") from exc
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ValueError(f"Refusing symlink or non-directory component {part!r} for {rel_path!r}") from exc
                raise
            if owned_dir:
                os.close(cur_fd)
            cur_fd = next_fd
            owned_dir = True
        try:
            file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=cur_fd)
        except FileNotFoundError as exc:
            raise ValueError(f"Missing file: {rel_path!r}") from exc
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError(f"Refusing symlink file: {rel_path!r}") from exc
            raise
        try:
            st = os.fstat(file_fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Refusing non-regular file: {rel_path!r}")
            if st.st_size > max_bytes:
                raise ValueError(f"File {rel_path!r} exceeds size limit ({st.st_size} > {max_bytes})")
            with os.fdopen(file_fd, "rb") as handle:
                file_fd = -1
                payload = handle.read(max_bytes + 1)
            if len(payload) > max_bytes:
                raise ValueError(f"File {rel_path!r} exceeds size limit ({len(payload)} > {max_bytes})")
            return payload
        finally:
            if file_fd >= 0:
                os.close(file_fd)
    finally:
        if owned_dir:
            os.close(cur_fd)


def _read_single_file_nofollow(path: Path, *, max_bytes: int = MAX_SAFETENSORS_FILE_BYTES) -> bytes:
    parent_parts, filename = safe_io._validate_output_path(path)
    parent_path = Path("/") / Path(*parent_parts) if parent_parts else Path("/")
    dir_fd = _open_existing_dir_nofollow(parent_path)
    try:
        return _read_regular_file_nofollow(dir_fd, filename, max_bytes=max_bytes)
    finally:
        os.close(dir_fd)


def safe_atomic_write_bytes(path: Path, data: bytes) -> Path:
    parent_parts, filename = safe_io._validate_output_path(path)
    dir_fd = safe_io._validate_existing_and_create_tail(parent_parts, path)
    tmp_name = f".{filename}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    created_tmp = False
    try:
        try:
            st = os.lstat(filename, dir_fd=dir_fd)
        except FileNotFoundError:
            st = None
        if st is not None and not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Refusing non-regular or symlink output target: {path}")
        file_mode = 0o600 if st is None else (stat.S_IMODE(st.st_mode) & 0o666)
        tmp_fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, file_mode, dir_fd=dir_fd)
        created_tmp = True
        try:
            os.fchmod(tmp_fd, file_mode)
        except Exception:
            os.close(tmp_fd)
            raise
        with os.fdopen(tmp_fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        created_tmp = False
        return path
    finally:
        if created_tmp:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        os.close(dir_fd)


def _decode_tensor_bytes(name: str, dtype: TensorDType, numel: int, raw: bytes) -> FloatVector:
    if numel == 0:
        if raw:
            raise ValueError(f"Zero-element tensor {name!r} has non-empty buffer")
        return []
    if dtype == "F32":
        if len(raw) != numel * 4:
            raise ValueError(f"Tensor {name!r} F32 byte length mismatch")
        values = list(struct.unpack(f"<{numel}f", raw))
    elif dtype == "F16":
        if len(raw) != numel * 2:
            raise ValueError(f"Tensor {name!r} F16 byte length mismatch")
        values = list(struct.unpack(f"<{numel}e", raw))
    else:
        if len(raw) != numel * 2:
            raise ValueError(f"Tensor {name!r} BF16 byte length mismatch")
        u16_vals = struct.unpack(f"<{numel}H", raw)
        u32_buf = struct.pack(f"<{numel}I", *(u << 16 for u in u16_vals))
        values = list(struct.unpack(f"<{numel}f", u32_buf))
    _assert_all_finite(name, values)
    return values


def _parse_safetensors_bytes(raw: bytes, label: str) -> dict[str, TensorData]:
    if len(raw) < 8:
        raise ValueError(f"Truncated safetensors file: {label}")
    header_len = int(struct.unpack("<Q", raw[:8])[0])
    if header_len <= 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > len(raw):
        raise ValueError(f"Corrupt safetensors header length {header_len} in {label}")
    try:
        header_obj: object = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupt safetensors JSON header in {label}: {exc}") from exc
    if not isinstance(header_obj, dict):
        raise ValueError(f"Safetensors header must be a JSON object: {label}")
    data_buf = raw[8 + header_len :]
    data_len = len(data_buf)
    pending: list[tuple[str, TensorDType, tuple[int, ...], int, int, int]] = []
    spans: list[tuple[int, int, str]] = []
    for key, entry in header_obj.items():
        if key == "__metadata__":
            continue
        if not isinstance(key, str) or not isinstance(entry, dict):
            raise ValueError(f"Invalid safetensors tensor entry in {label}")
        dtype_val = entry.get("dtype")
        shape_val = entry.get("shape")
        offsets_val = entry.get("data_offsets")
        if dtype_val not in ("F32", "F16", "BF16"):
            raise ValueError(f"Unsupported tensor dtype {dtype_val!r} for {key!r} in {label}")
        if (
            not isinstance(shape_val, list)
            or len(shape_val) > 16
            or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape_val)
        ):
            raise ValueError(f"Invalid shape {shape_val!r} for {key!r} in {label}")
        if (
            not isinstance(offsets_val, list)
            or len(offsets_val) != 2
            or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets_val)
        ):
            raise ValueError(f"Invalid data_offsets {offsets_val!r} for {key!r} in {label}")
        start, end = int(offsets_val[0]), int(offsets_val[1])
        if start < 0 or end < start or end > data_len:
            raise ValueError(f"Out-of-bounds data_offsets [{start}, {end}] for {key!r} in {label}")
        dtype_lit: TensorDType = dtype_val
        elem_bytes = 4 if dtype_lit == "F32" else 2
        numel = 1
        for dim in shape_val:
            dim_i = int(dim)
            if dim_i == 0:
                numel = 0
                break
            if numel > (end - start) // elem_bytes // max(1, dim_i) + 1:
                raise ValueError(f"Tensor shape {shape_val!r} overflows buffer for {key!r} in {label}")
            numel *= dim_i
        if numel * elem_bytes != end - start:
            raise ValueError(f"Tensor byte size mismatch for {key!r} in {label}: expected {numel * elem_bytes}, got {end - start}")
        spans.append((start, end, key))
        pending.append((key, dtype_lit, tuple(int(d) for d in shape_val), numel, start, end))
    spans.sort()
    prev_end = 0
    for start, end, key in spans:
        if start < prev_end:
            raise ValueError(f"Overlapping safetensors buffer offsets at {key!r} in {label}")
        prev_end = end
    tensors: dict[str, TensorData] = {}
    for key, dtype_lit, shape, numel, start, end in pending:
        values = _decode_tensor_bytes(key, dtype_lit, numel, data_buf[start:end])
        tensors[key] = TensorData(shape=shape, values=values)
    if not tensors:
        raise ValueError(f"Safetensors file contains no tensors: {label}")
    return tensors


def encode_f32_safetensors(
    tensors: dict[str, TensorData],
    *,
    metadata: dict[str, str] | None = None,
) -> bytes:
    header: SafetensorsHeader = {}
    if metadata is not None:
        header["__metadata__"] = dict(metadata)
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        tensor = tensors[name]
        if len(tensor.values) != tensor.numel:
            raise ValueError(f"Tensor {name!r} element count {len(tensor.values)} != shape {tensor.shape}")
        _assert_all_finite(name, tensor.values)
        try:
            packed = struct.pack(f"<{tensor.numel}f", *tensor.values) if tensor.numel > 0 else b""
        except OverflowError as exc:
            raise ValueError(f"Tensor {name!r} exceeds float32 range during export") from exc
        end = offset + len(packed)
        header[name] = {
            "dtype": "F32",
            "shape": list(tensor.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(packed)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def _require_pos_int(obj: dict[str, object], key: str, source: str) -> int:
    val = obj.get(key)
    if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
        raise ValueError(f"Donor config {source!r} requires positive integer {key!r}, got {val!r}")
    return val


def _require_pos_float(obj: dict[str, object], key: str, default: float, source: str) -> float:
    val = obj.get(key, default)
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        raise ValueError(f"Donor config {source!r} requires finite positive float {key!r}, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"Donor config {source!r} requires finite positive float {key!r}, got {val!r}")
    return fval


def _parse_donor_config(raw: bytes, source: str) -> DonorConfigDict:
    try:
        parsed: object = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupt donor config JSON {source!r}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Donor config {source!r} must be a JSON object")
    vocab_size = _require_pos_int(parsed, "vocab_size", source)
    hidden_size = _require_pos_int(parsed, "hidden_size", source)
    intermediate_size = _require_pos_int(parsed, "intermediate_size", source)
    num_layers = _require_pos_int(parsed, "num_hidden_layers", source)
    num_heads = _require_pos_int(parsed, "num_attention_heads", source)
    raw_kv = parsed.get("num_key_value_heads", num_heads)
    if not isinstance(raw_kv, int) or isinstance(raw_kv, bool) or raw_kv <= 0:
        raise ValueError(f"Invalid num_key_value_heads {raw_kv!r} in {source!r}")
    if num_heads % raw_kv != 0:
        raise ValueError(f"num_attention_heads ({num_heads}) must be divisible by num_key_value_heads ({raw_kv})")
    raw_head_dim = parsed.get("head_dim")
    if raw_head_dim is None:
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_heads})")
        head_dim = hidden_size // num_heads
    elif isinstance(raw_head_dim, int) and not isinstance(raw_head_dim, bool) and raw_head_dim > 0:
        head_dim = raw_head_dim
    else:
        raise ValueError(f"Invalid head_dim {raw_head_dim!r} in {source!r}")
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
    max_pos_raw = parsed.get("max_position_embeddings", 2048)
    if not isinstance(max_pos_raw, int) or isinstance(max_pos_raw, bool) or max_pos_raw <= 0:
        raise ValueError(f"Invalid max_position_embeddings {max_pos_raw!r} in {source!r}")
    tie_raw = parsed.get("tie_word_embeddings", False)
    if not isinstance(tie_raw, bool):
        raise ValueError(f"Invalid tie_word_embeddings {tie_raw!r} in {source!r}")
    qk_raw = parsed.get("qk_norm", parsed.get("use_qk_norm", False))
    if not isinstance(qk_raw, bool):
        raise ValueError(f"Invalid qk_norm {qk_raw!r} in {source!r}")
    return {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": raw_kv,
        "head_dim": head_dim,
        "rms_norm_eps": _require_pos_float(parsed, "rms_norm_eps", 1e-5, source),
        "rope_theta": _require_pos_float(parsed, "rope_theta", 10_000.0, source),
        "max_position_embeddings": max_pos_raw,
        "tie_word_embeddings": tie_raw,
        "qk_norm": qk_raw,
    }


def _normalize_donor_keys(raw_weights: dict[str, TensorData]) -> dict[str, TensorData]:
    normalized: dict[str, TensorData] = {}
    for raw_key, tensor in raw_weights.items():
        key = raw_key[len("language_model.") :] if raw_key.startswith("language_model.") else raw_key
        if key in normalized:
            raise ValueError(f"Duplicate normalized tensor key: {key!r}")
        normalized[key] = tensor
    return normalized


def _load_donor_weights_from_dir(dir_fd: int, donor_dir: Path) -> dict[str, TensorData]:
    try:
        single_raw = _read_regular_file_nofollow(dir_fd, "model.safetensors")
        return _normalize_donor_keys(_parse_safetensors_bytes(single_raw, str(donor_dir / "model.safetensors")))
    except ValueError as single_err:
        if "Missing file" not in str(single_err):
            raise
    index_raw = _read_regular_file_nofollow(dir_fd, "model.safetensors.index.json", max_bytes=32_000_000)
    try:
        index_obj: object = json.loads(index_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupt safetensors index JSON in {donor_dir}: {exc}") from exc
    if not isinstance(index_obj, dict) or not isinstance(index_obj.get("weight_map"), dict):
        raise ValueError(f"Invalid model.safetensors.index.json in {donor_dir}")
    weight_map: object = index_obj["weight_map"]
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Empty weight_map in {donor_dir / 'model.safetensors.index.json'}")
    shard_names: list[str] = []
    seen_shards: set[str] = set()
    for tensor_name, shard_name in weight_map.items():
        if not isinstance(tensor_name, str) or not isinstance(shard_name, str):
            raise ValueError("weight_map entries must be string-to-string")
        _validate_rel_parts(shard_name)
        if shard_name not in seen_shards:
            seen_shards.add(shard_name)
            shard_names.append(shard_name)
    merged: dict[str, TensorData] = {}
    total_bytes = 0
    for shard_name in shard_names:
        shard_raw = _read_regular_file_nofollow(dir_fd, shard_name)
        total_bytes += len(shard_raw)
        if total_bytes > MAX_SAFETENSORS_FILE_BYTES:
            raise ValueError(f"Sharded safetensors total size exceeds {MAX_SAFETENSORS_FILE_BYTES} bytes")
        shard_tensors = _parse_safetensors_bytes(shard_raw, str(donor_dir / shard_name))
        for k, v in shard_tensors.items():
            if k in merged:
                raise ValueError(f"Duplicate tensor {k!r} across sharded safetensors files")
            merged[k] = v
    missing_keys = [name for name in weight_map if name not in merged]
    if missing_keys:
        raise ValueError(f"Sharded safetensors missing indexed tensor(s): {missing_keys[:5]}")
    return _normalize_donor_keys(merged)


def load_donor_checkpoint(donor_dir: Path) -> tuple[DonorConfigDict, dict[str, TensorData]]:
    dir_fd = _open_existing_dir_nofollow(donor_dir)
    try:
        cfg_raw = _read_regular_file_nofollow(dir_fd, "config.json", max_bytes=16_000_000)
        donor_cfg = _parse_donor_config(cfg_raw, str(donor_dir / "config.json"))
        weights = _load_donor_weights_from_dir(dir_fd, donor_dir)
    finally:
        os.close(dir_fd)
    embed = weights.get("model.embed_tokens.weight")
    if embed is None or embed.shape != (donor_cfg["vocab_size"], donor_cfg["hidden_size"]):
        raise ValueError(
            f"Donor missing valid model.embed_tokens.weight of shape {(donor_cfg['vocab_size'], donor_cfg['hidden_size'])}"
        )
    for layer_idx in range(donor_cfg["num_hidden_layers"]):
        prefix = f"model.layers.{layer_idx}"
        q_dim = donor_cfg["num_attention_heads"] * donor_cfg["head_dim"]
        kv_dim = donor_cfg["num_key_value_heads"] * donor_cfg["head_dim"]
        h = donor_cfg["hidden_size"]
        inter = donor_cfg["intermediate_size"]
        required_shapes: tuple[tuple[str, tuple[int, ...]], ...] = (
            (f"{prefix}.self_attn.q_proj.weight", (q_dim, h)),
            (f"{prefix}.self_attn.k_proj.weight", (kv_dim, h)),
            (f"{prefix}.self_attn.v_proj.weight", (kv_dim, h)),
            (f"{prefix}.self_attn.o_proj.weight", (h, q_dim)),
            (f"{prefix}.mlp.gate_proj.weight", (inter, h)),
            (f"{prefix}.mlp.up_proj.weight", (inter, h)),
            (f"{prefix}.mlp.down_proj.weight", (h, inter)),
            (f"{prefix}.input_layernorm.weight", (h,)),
            (f"{prefix}.post_attention_layernorm.weight", (h,)),
        )
        for key, expected in required_shapes:
            tensor = weights.get(key)
            if tensor is None or tensor.shape != expected:
                got = None if tensor is None else tensor.shape
                raise ValueError(f"Donor tensor {key!r} invalid shape: got {got}, expected {expected}")
        if donor_cfg["qk_norm"]:
            for norm_key in (f"{prefix}.self_attn.q_norm.weight", f"{prefix}.self_attn.k_norm.weight"):
                norm_tensor = weights.get(norm_key)
                if norm_tensor is None or norm_tensor.shape != (donor_cfg["head_dim"],):
                    got = None if norm_tensor is None else norm_tensor.shape
                    raise ValueError(
                        f"Donor tensor {norm_key!r} invalid shape: got {got}, expected {(donor_cfg['head_dim'],)}"
                    )
    norm_w = weights.get("model.norm.weight")
    if norm_w is None or norm_w.shape != (donor_cfg["hidden_size"],):
        raise ValueError(f"Donor missing valid model.norm.weight of shape {(donor_cfg['hidden_size'],)}")
    if not donor_cfg["tie_word_embeddings"]:
        head_w = weights.get("lm_head.weight")
        if head_w is not None and head_w.shape != (donor_cfg["vocab_size"], donor_cfg["hidden_size"]):
            raise ValueError(
                f"Donor lm_head.weight invalid shape {head_w.shape}, expected {(donor_cfg['vocab_size'], donor_cfg['hidden_size'])}"
            )
    return donor_cfg, weights


def partition_unet_layers(donor_num_layers: int) -> UNetPartitionDict:
    if donor_num_layers < 1:
        raise ValueError(f"donor_num_layers must be >= 1, got {donor_num_layers}")
    if donor_num_layers == 1:
        return {
            "donor_num_layers": 1,
            "encoder_donor_layers": [0],
            "context_donor_layers": [0],
            "decoder_donor_layers": [0],
        }
    if donor_num_layers == 2:
        return {
            "donor_num_layers": 2,
            "encoder_donor_layers": [0],
            "context_donor_layers": [0],
            "decoder_donor_layers": [1],
        }
    n_enc = max(1, donor_num_layers // 3)
    n_dec = n_enc
    n_ctx = donor_num_layers - n_enc - n_dec
    return {
        "donor_num_layers": donor_num_layers,
        "encoder_donor_layers": list(range(0, n_enc)),
        "context_donor_layers": list(range(n_enc, n_enc + n_ctx)),
        "decoder_donor_layers": list(range(n_enc + n_ctx, donor_num_layers)),
    }


def _matvec(weight: TensorData, x: Sequence[float]) -> FloatVector:
    out_dim, in_dim = weight.shape
    vals = weight.values
    out: FloatVector = []
    for o in range(out_dim):
        base = o * in_dim
        acc = 0.0
        for i in range(in_dim):
            acc += vals[base + i] * x[i]
        out.append(acc)
    return out


def _rms_norm_forward(x: Sequence[float], weight: Sequence[float], eps: float) -> tuple[FloatVector, FloatVector, float]:
    dim = len(x)
    inv_rms = 1.0 / math.sqrt(sum(v * v for v in x) / float(dim) + eps)
    x_hat = [v * inv_rms for v in x]
    return [xh * w for xh, w in zip(x_hat, weight)], x_hat, inv_rms


def _rms_norm_backward(
    d_out: Sequence[float],
    x_hat: Sequence[float],
    weight: Sequence[float],
    inv_rms: float,
) -> tuple[FloatVector, FloatVector]:
    dim = len(x_hat)
    d_w = [do * xh for do, xh in zip(d_out, x_hat)]
    dx_hat = [do * w for do, w in zip(d_out, weight)]
    dot = sum(dxh * xh for dxh, xh in zip(dx_hat, x_hat)) / float(dim)
    d_x = [(dxh - xh * dot) * inv_rms for dxh, xh in zip(dx_hat, x_hat)]
    return d_x, d_w


def _apply_rope(vec: FloatVector, pos: int, head_dim: int, theta: float) -> FloatVector:
    half = head_dim // 2
    out = list(vec)
    for idx in range(half):
        inv_freq = theta ** (-2.0 * float(idx) / float(head_dim))
        angle = float(pos) * inv_freq
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        x0 = vec[idx]
        x1 = vec[idx + half]
        out[idx] = x0 * cos_a - x1 * sin_a
        out[idx + half] = x1 * cos_a + x0 * sin_a
    return out


def _silu(x: float) -> float:
    if x < -60.0:
        return 0.0
    return x / (1.0 + math.exp(-x))


@dataclass(slots=True)
class _BlockCache:
    h_pre_mlp: FloatVector
    mlp_act: FloatVector
    attn_concat: FloatVector
    mlp_out: FloatVector
    attn_out: FloatVector


@dataclass(slots=True)
class TransformerBlockWeights:
    q_proj: TensorData
    k_proj: TensorData
    v_proj: TensorData
    o_proj: TensorData
    q_norm: TensorData | None
    k_norm: TensorData | None
    gate_proj: TensorData
    up_proj: TensorData
    down_proj: TensorData
    input_norm: TensorData
    post_attn_norm: TensorData

    @classmethod
    def from_source(
        cls,
        weights: dict[str, TensorData],
        prefix: str,
        *,
        qk_norm: bool,
    ) -> TransformerBlockWeights:
        qn = weights.get(f"{prefix}.self_attn.q_norm.weight") if qk_norm else None
        kn = weights.get(f"{prefix}.self_attn.k_norm.weight") if qk_norm else None
        return cls(
            q_proj=weights[f"{prefix}.self_attn.q_proj.weight"].copy(),
            k_proj=weights[f"{prefix}.self_attn.k_proj.weight"].copy(),
            v_proj=weights[f"{prefix}.self_attn.v_proj.weight"].copy(),
            o_proj=weights[f"{prefix}.self_attn.o_proj.weight"].copy(),
            q_norm=qn.copy() if qn is not None else None,
            k_norm=kn.copy() if kn is not None else None,
            gate_proj=weights[f"{prefix}.mlp.gate_proj.weight"].copy(),
            up_proj=weights[f"{prefix}.mlp.up_proj.weight"].copy(),
            down_proj=weights[f"{prefix}.mlp.down_proj.weight"].copy(),
            input_norm=weights[f"{prefix}.input_layernorm.weight"].copy(),
            post_attn_norm=weights[f"{prefix}.post_attention_layernorm.weight"].copy(),
        )

    def export_into(self, out: dict[str, TensorData], prefix: str) -> None:
        out[f"{prefix}.self_attn.q_proj.weight"] = self.q_proj.copy()
        out[f"{prefix}.self_attn.k_proj.weight"] = self.k_proj.copy()
        out[f"{prefix}.self_attn.v_proj.weight"] = self.v_proj.copy()
        out[f"{prefix}.self_attn.o_proj.weight"] = self.o_proj.copy()
        if self.q_norm is not None:
            out[f"{prefix}.self_attn.q_norm.weight"] = self.q_norm.copy()
        if self.k_norm is not None:
            out[f"{prefix}.self_attn.k_norm.weight"] = self.k_norm.copy()
        out[f"{prefix}.mlp.gate_proj.weight"] = self.gate_proj.copy()
        out[f"{prefix}.mlp.up_proj.weight"] = self.up_proj.copy()
        out[f"{prefix}.mlp.down_proj.weight"] = self.down_proj.copy()
        out[f"{prefix}.input_layernorm.weight"] = self.input_norm.copy()
        out[f"{prefix}.post_attention_layernorm.weight"] = self.post_attn_norm.copy()


def _forward_block_stack(
    xs: list[FloatVector],
    blocks: list[TransformerBlockWeights],
    final_norm: TensorData,
    cfg: DonorConfigDict,
) -> tuple[list[FloatVector], list[_BlockCache], list[tuple[FloatVector, float]]]:
    seq_len = len(xs)
    hidden = [list(row) for row in xs]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    group = heads // kv_heads
    scale = 1.0 / math.sqrt(float(head_dim))
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    last_caches: list[_BlockCache] = []

    for block_idx, blk in enumerate(blocks):
        q_seq: list[list[FloatVector]] = []
        k_seq: list[list[FloatVector]] = []
        v_seq: list[list[FloatVector]] = []
        for pos, x in enumerate(hidden):
            normed, _, _ = _rms_norm_forward(x, blk.input_norm.values, eps)
            q_flat = _matvec(blk.q_proj, normed)
            k_flat = _matvec(blk.k_proj, normed)
            v_flat = _matvec(blk.v_proj, normed)
            qh_list: list[FloatVector] = []
            for h_idx in range(heads):
                sl = q_flat[h_idx * head_dim : (h_idx + 1) * head_dim]
                if blk.q_norm is not None:
                    sl, _, _ = _rms_norm_forward(sl, blk.q_norm.values, eps)
                qh_list.append(_apply_rope(sl, pos, head_dim, theta))
            kh_list: list[FloatVector] = []
            vh_list: list[FloatVector] = []
            for kv_idx in range(kv_heads):
                ksl = k_flat[kv_idx * head_dim : (kv_idx + 1) * head_dim]
                if blk.k_norm is not None:
                    ksl, _, _ = _rms_norm_forward(ksl, blk.k_norm.values, eps)
                kh_list.append(_apply_rope(ksl, pos, head_dim, theta))
                vh_list.append(v_flat[kv_idx * head_dim : (kv_idx + 1) * head_dim])
            q_seq.append(qh_list)
            k_seq.append(kh_list)
            v_seq.append(vh_list)

        next_hidden: list[FloatVector] = []
        block_caches: list[_BlockCache] = []
        for pos in range(seq_len):
            attn_concat: FloatVector = []
            for h_idx in range(heads):
                kv_idx = h_idx // group
                qh = q_seq[pos][h_idx]
                scores = [
                    sum(qh[d] * k_seq[src][kv_idx][d] for d in range(head_dim)) * scale
                    for src in range(pos + 1)
                ]
                max_s = max(scores)
                exps = [math.exp(s - max_s) for s in scores]
                denom = sum(exps)
                ctx_h = [0.0] * head_dim
                for src, e_val in enumerate(exps):
                    p = e_val / denom
                    vh = v_seq[src][kv_idx]
                    for d in range(head_dim):
                        ctx_h[d] += p * vh[d]
                attn_concat.extend(ctx_h)
            attn_out = _matvec(blk.o_proj, attn_concat)
            h_mid = [hidden[pos][d] + attn_out[d] for d in range(cfg["hidden_size"])]
            h_norm, _, _ = _rms_norm_forward(h_mid, blk.post_attn_norm.values, eps)
            gate = _matvec(blk.gate_proj, h_norm)
            up = _matvec(blk.up_proj, h_norm)
            act = [_silu(g) * u for g, u in zip(gate, up)]
            mlp_out = _matvec(blk.down_proj, act)
            next_hidden.append([h_mid[d] + mlp_out[d] for d in range(cfg["hidden_size"])])
            if block_idx == len(blocks) - 1:
                block_caches.append(
                    _BlockCache(
                        h_pre_mlp=h_mid,
                        mlp_act=act,
                        attn_concat=attn_concat,
                        mlp_out=mlp_out,
                        attn_out=attn_out,
                    )
                )
        hidden = next_hidden
        if block_idx == len(blocks) - 1:
            last_caches = block_caches

    normed_out: list[FloatVector] = []
    norm_caches: list[tuple[FloatVector, float]] = []
    for x in hidden:
        y, x_hat, inv_rms = _rms_norm_forward(x, final_norm.values, eps)
        normed_out.append(y)
        norm_caches.append((x_hat, inv_rms))
    return normed_out, last_caches, norm_caches


def _make_average_chunker_weight(hidden: int, chunk_factor: int) -> TensorData:
    in_dim = hidden * chunk_factor
    vals = [0.0] * (hidden * in_dim)
    scale = 1.0 / float(chunk_factor)
    for row in range(hidden):
        base = row * in_dim
        for c in range(chunk_factor):
            vals[base + c * hidden + row] = scale
    return TensorData(shape=(hidden, in_dim), values=vals)


def _make_identity_converter_weight(hidden: int, cond_length: int) -> TensorData:
    out_dim = hidden * cond_length
    vals = [0.0] * (out_dim * hidden)
    scale = 1.0 / float(cond_length)
    for r in range(cond_length):
        for col in range(hidden):
            vals[(r * hidden + col) * hidden + col] = scale
    return TensorData(shape=(out_dim, hidden), values=vals)


def _embedding_rows(embed: TensorData, tokens: Sequence[int]) -> list[FloatVector]:
    hidden = embed.shape[1]
    vals = embed.values
    return [list(vals[tok * hidden : (tok + 1) * hidden]) for tok in tokens]


def _load_real_token_batches(cfg: TurboUpcycleConfig, vocab_size: int) -> tuple[TokenBatch, str]:
    min_len = max(2, cfg.chunk_factor)
    if cfg.tokens_file is not None:
        raw = _read_single_file_nofollow(cfg.tokens_file, max_bytes=16_000_000)
        text = raw.decode("utf-8").strip()
        if not text:
            raise ValueError(f"Empty tokens file: {cfg.tokens_file}")
        if text.startswith("["):
            parsed: object = json.loads(text)
            if not isinstance(parsed, list) or not parsed:
                raise ValueError(f"tokens_file JSON must be a non-empty list: {cfg.tokens_file}")
            if isinstance(parsed[0], list):
                batches = [_validate_token_seq(row, vocab_size, min_len, str(cfg.tokens_file)) for row in parsed]
            else:
                batches = [_validate_token_seq(parsed, vocab_size, min_len, str(cfg.tokens_file))]
        else:
            nums = [int(tok) for tok in text.split()]
            batches = [_validate_token_seq(nums, vocab_size, min_len, str(cfg.tokens_file))]
        return batches, "tokens_file"
    if cfg.corpus_jsonl is not None:
        raw = _read_single_file_nofollow(cfg.corpus_jsonl, max_bytes=32_000_000)
        batches = []
        for line_no, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            item: object = json.loads(stripped)
            if isinstance(item, list):
                seq_obj: object = item
            elif isinstance(item, dict):
                if "input_ids" in item:
                    seq_obj = item["input_ids"]
                elif "tokens" in item:
                    seq_obj = item["tokens"]
                elif "text" in item:
                    raise ValueError(
                        f"corpus_jsonl line {line_no} contains raw 'text' without pretokenized 'input_ids' or 'tokens'; "
                        "pretokenize with the donor tokenizer before running real upcycling"
                    )
                else:
                    raise ValueError(f"corpus_jsonl line {line_no} needs pretokenized input_ids or tokens")
            else:
                raise ValueError(f"corpus_jsonl line {line_no} must be a JSON object or token list")
            batches.append(_validate_token_seq(seq_obj, vocab_size, min_len, f"{cfg.corpus_jsonl}:{line_no}"))
        if not batches:
            raise ValueError(f"corpus_jsonl contains no sequences: {cfg.corpus_jsonl}")
        return batches, "corpus_jsonl"
    raise ValueError(
        "Real --donor-dir mode requires pretokenized --tokens-file or --corpus-jsonl "
        "(use --synthetic for random-seed smoke runs)"
    )


def _validate_token_seq(obj: object, vocab_size: int, min_len: int, source: str) -> list[int]:
    if not isinstance(obj, list):
        raise ValueError(f"Token sequence in {source} must be a list of integers")
    out: list[int] = []
    for idx, tok in enumerate(obj):
        if not isinstance(tok, int) or isinstance(tok, bool) or not (0 <= tok < vocab_size):
            raise ValueError(f"Invalid token id {tok!r} at index {idx} in {source} for vocab_size={vocab_size}")
        out.append(tok)
    if len(out) < min_len:
        raise ValueError(f"Token sequence length {len(out)} in {source} must be >= {min_len}")
    return out


def _softcap_value(raw: float, softcap: float) -> float:
    return softcap * math.tanh(raw / softcap) if softcap > 0.0 else raw


def _softcap_ce_kl_step_with_grad(
    pred_hidden: list[FloatVector],
    head_weight: TensorData,
    targets: Sequence[int],
    top_indices: list[list[int]],
    top_probs: list[list[float]],
    *,
    softcap: float,
    vocab_tile_size: int,
    ce_weight: float,
    kl_weight: float,
    tok_weights: Sequence[float] | None,
    compute_head_grad: bool,
) -> tuple[float, float, float, list[FloatVector], FloatVector | None]:
    n = len(pred_hidden)
    vocab_size, hidden = head_weight.shape
    w_vals = head_weight.values
    weights = [float(w) for w in tok_weights] if tok_weights is not None else [1.0] * n
    denom = max(1.0, sum(weights)) if tok_weights is not None else float(max(1, n))
    d_hidden: list[FloatVector] = [[0.0] * hidden for _ in range(n)]
    d_head: FloatVector | None = [0.0] * (vocab_size * hidden) if compute_head_grad else None
    ce_sum = 0.0
    kl_sum = 0.0

    for i in range(n):
        h = pred_hidden[i]
        wi = weights[i] / denom
        target = targets[i]
        q_map: dict[int, float] = {
            vid: max(1e-9, float(q)) for vid, q in zip(top_indices[i], top_probs[i])
        }
        q_sum = sum(q_map.values())
        q_tail = max(1e-9, 1.0 - min(1.0, sum(float(q) for q in top_probs[i])))

        max_z = -math.inf
        exp_sum = 0.0
        target_z = 0.0
        top_z: dict[int, float] = {}
        for t0 in range(0, vocab_size, vocab_tile_size):
            t1 = min(vocab_size, t0 + vocab_tile_size)
            for v in range(t0, t1):
                base = v * hidden
                raw = sum(h[d] * w_vals[base + d] for d in range(hidden))
                z = _softcap_value(raw, softcap)
                if v == target:
                    target_z = z
                if v in q_map:
                    top_z[v] = z
                if z > max_z:
                    exp_sum = exp_sum * math.exp(max_z - z) + 1.0
                    max_z = z
                else:
                    exp_sum += math.exp(z - max_z)
        lse = max_z + math.log(max(exp_sum, 1e-30))
        ce_tok = lse - target_z
        p_k_sum = 0.0
        fwd_kl = 0.0
        for vid, q in q_map.items():
            lp = top_z[vid] - lse
            p_k_sum += math.exp(lp)
            fwd_kl += q * (math.log(q) - lp)
        p_tail = max(1e-9, 1.0 - min(1.0 - 1e-7, p_k_sum))
        fwd_kl += q_tail * (math.log(q_tail) - math.log(p_tail))
        ce_sum += ce_tok * weights[i]
        kl_sum += fwd_kl * weights[i]

        tail_coeff = q_sum - q_tail * p_k_sum / p_tail
        for t0 in range(0, vocab_size, vocab_tile_size):
            t1 = min(vocab_size, t0 + vocab_tile_size)
            for v in range(t0, t1):
                base = v * hidden
                raw = sum(h[d] * w_vals[base + d] for d in range(hidden))
                z = _softcap_value(raw, softcap)
                p_v = math.exp(z - lse)
                grad_ce = p_v - (1.0 if v == target else 0.0)
                if kl_weight != 0.0:
                    if v in q_map:
                        grad_kl = p_v * tail_coeff + (q_tail * p_v / p_tail - q_map[v])
                    else:
                        grad_kl = p_v * tail_coeff
                else:
                    grad_kl = 0.0
                dz = wi * (ce_weight * grad_ce + kl_weight * grad_kl)
                if softcap > 0.0:
                    th = z / softcap
                    dz *= 1.0 - th * th
                if dz == 0.0:
                    continue
                for d in range(hidden):
                    d_hidden[i][d] += dz * w_vals[base + d]
                    if d_head is not None:
                        d_head[base + d] += dz * h[d]

    ce_avg = ce_sum / denom
    kl_avg = kl_sum / denom
    total = ce_weight * ce_avg + kl_weight * kl_avg
    return ce_avg, kl_avg, total, d_hidden, d_head


def _jepa_loss_and_grad(
    predicted: list[FloatVector],
    target: list[FloatVector],
) -> tuple[float, list[FloatVector]]:
    m = len(predicted)
    if m == 0:
        return 0.0, []
    hidden = len(predicted[0])
    total = 0.0
    grads: list[FloatVector] = []
    inv_m = 1.0 / float(m)
    inv_h = 1.0 / float(hidden)
    for p, t in zip(predicted, target):
        p_sq = max(sum(v * v for v in p), 1e-24)
        t_sq = max(sum(v * v for v in t), 1e-24)
        pn = max(math.sqrt(p_sq), 1e-12)
        tn = max(math.sqrt(t_sq), 1e-12)
        cos_sim = sum(a * b for a, b in zip(p, t)) / max(pn * tn, 1e-12)
        cos_loss = 1.0 - cos_sim
        p_rms = math.sqrt(max(p_sq * inv_h, 1e-12))
        t_rms = math.sqrt(max(t_sq * inv_h, 1e-12))
        p_hat = [v / p_rms for v in p]
        t_hat = [v / t_rms for v in t]
        norm_mse = sum((a - b) * (a - b) for a, b in zip(p_hat, t_hat)) * inv_h
        total += 0.5 * cos_loss + 0.5 * norm_mse
        d_cos = [-(t[d] / max(pn * tn, 1e-12) - cos_sim * p[d] / max(pn * pn, 1e-12)) for d in range(hidden)]
        g_hat = [2.0 * inv_h * (p_hat[d] - t_hat[d]) for d in range(hidden)]
        gh_dot_ph = sum(a * b for a, b in zip(g_hat, p_hat)) * inv_h
        d_mse = [(g_hat[d] - gh_dot_ph * p_hat[d]) / p_rms for d in range(hidden)]
        grads.append([(0.5 * d_cos[d] + 0.5 * d_mse[d]) * inv_m for d in range(hidden)])
    return total * inv_m, grads


@dataclass(slots=True)
class _TeacherSequenceCache:
    tokens: list[int]
    hidden: list[FloatVector]
    chunk_latents: list[FloatVector]
    top_indices: list[list[int]]
    top_probs: list[list[float]]
    per_tok_ce: list[float]


def _build_teacher_cache(
    donor_cfg: DonorConfigDict,
    donor_weights: dict[str, TensorData],
    head_weight: TensorData,
    tokens: list[int],
    *,
    chunk_factor: int,
    top_k: int,
    softcap: float,
) -> _TeacherSequenceCache:
    n_layers = donor_cfg["num_hidden_layers"]
    blocks = [
        TransformerBlockWeights.from_source(donor_weights, f"model.layers.{i}", qk_norm=donor_cfg["qk_norm"])
        for i in range(n_layers)
    ]
    embed = donor_weights["model.embed_tokens.weight"]
    final_norm = donor_weights["model.norm.weight"]
    x_seq = _embedding_rows(embed, tokens)
    hidden_seq, _, _ = _forward_block_stack(x_seq, blocks, final_norm, donor_cfg)
    complete_chunks = len(tokens) // chunk_factor
    chunk_latents: list[FloatVector] = []
    h_dim = donor_cfg["hidden_size"]
    for m in range(complete_chunks):
        seg = hidden_seq[m * chunk_factor : (m + 1) * chunk_factor]
        chunk_latents.append([sum(row[d] for row in seg) / float(chunk_factor) for d in range(h_dim)])
    eff_k = min(top_k, donor_cfg["vocab_size"])
    top_indices: list[list[int]] = []
    top_probs: list[list[float]] = []
    per_tok_ce: list[float] = []
    for pos in range(len(tokens) - 1):
        logits = [_softcap_value(v, softcap) for v in _matvec(head_weight, hidden_seq[pos])]
        max_l = max(logits)
        exps = [math.exp(z - max_l) for z in logits]
        z_sum = sum(exps)
        probs = [e / z_sum for e in exps]
        target = tokens[pos + 1]
        per_tok_ce.append(-math.log(max(probs[target], 1e-30)))
        ranked = sorted(range(len(probs)), key=lambda idx: probs[idx], reverse=True)[:eff_k]
        top_indices.append(ranked)
        top_probs.append([probs[idx] for idx in ranked])
    return _TeacherSequenceCache(
        tokens=tokens,
        hidden=hidden_seq,
        chunk_latents=chunk_latents,
        top_indices=top_indices,
        top_probs=top_probs,
        per_tok_ce=per_tok_ce,
    )


def _apply_clipped_sgd(
    params_and_grads: list[tuple[TensorData, FloatVector]],
    lr: float,
    *,
    max_norm: float = DEFAULT_MAX_GRAD_NORM,
) -> None:
    if not params_and_grads or lr <= 0.0:
        return
    sq_sum = 0.0
    for _, grad in params_and_grads:
        for g in grad:
            if not math.isfinite(g):
                raise ValueError("Encountered non-finite gradient during real training")
            sq_sum += g * g
    norm = math.sqrt(sq_sum)
    scale = (max_norm / norm) if norm > max_norm else 1.0
    for tensor, grad in params_and_grads:
        vals = tensor.values
        for idx, g in enumerate(grad):
            updated = vals[idx] - lr * scale * g
            if not math.isfinite(updated):
                raise ValueError("Encountered non-finite parameter after optimizer update")
            vals[idx] = updated


def _add_linear_grad(
    d_out: Sequence[float],
    x: Sequence[float],
    d_w: FloatVector,
    d_x: FloatVector | None,
    weight: TensorData,
) -> None:
    out_dim, in_dim = weight.shape
    w_vals = weight.values
    for o in range(out_dim):
        go = d_out[o]
        base = o * in_dim
        for i in range(in_dim):
            d_w[base + i] += go * x[i]
            if d_x is not None:
                d_x[i] += go * w_vals[base + i]


class RealPHOTONStudent:
    def __init__(
        self,
        donor_cfg: DonorConfigDict,
        donor_weights: dict[str, TensorData],
        *,
        chunk_factor: int,
        cond_length: int,
        seed: int,
    ) -> None:
        self.donor_cfg: DonorConfigDict = donor_cfg
        self.chunk_factor: int = chunk_factor
        self.cond_length: int = cond_length
        self.partition: UNetPartitionDict = partition_unet_layers(donor_cfg["num_hidden_layers"])
        h = donor_cfg["hidden_size"]
        qk = donor_cfg["qk_norm"]
        self.encoder_embed: TensorData = donor_weights["model.embed_tokens.weight"].copy()
        self.decoder_embed: TensorData = donor_weights["model.embed_tokens.weight"].copy()
        raw_head = donor_weights.get("lm_head.weight")
        if donor_cfg["tie_word_embeddings"]:
            self.lm_head: TensorData = self.decoder_embed
            self.tied_head: bool = True
        else:
            self.lm_head = (raw_head if raw_head is not None else donor_weights["model.embed_tokens.weight"]).copy()
            self.tied_head = False
        self.bottom_blocks: list[TransformerBlockWeights] = [
            TransformerBlockWeights.from_source(donor_weights, f"model.layers.{i}", qk_norm=qk)
            for i in self.partition["encoder_donor_layers"]
        ]
        self.context_blocks: list[TransformerBlockWeights] = [
            TransformerBlockWeights.from_source(donor_weights, f"model.layers.{i}", qk_norm=qk)
            for i in self.partition["context_donor_layers"]
        ]
        self.decoder_blocks: list[TransformerBlockWeights] = [
            TransformerBlockWeights.from_source(donor_weights, f"model.layers.{i}", qk_norm=qk)
            for i in self.partition["decoder_donor_layers"]
        ]
        self.bottom_norm: TensorData = donor_weights["model.norm.weight"].copy()
        self.context_norm: TensorData = donor_weights["model.norm.weight"].copy()
        self.decoder_norm: TensorData = donor_weights["model.norm.weight"].copy()
        self.chunker_proj_w: TensorData = _make_average_chunker_weight(h, chunk_factor)
        self.chunker_proj_b: TensorData = TensorData(shape=(h,), values=[0.0] * h)
        self.converter_proj_w: TensorData = _make_identity_converter_weight(h, cond_length)
        rng = random.Random(seed)
        self.start_latent: TensorData = TensorData(shape=(1, 1, h), values=[rng.gauss(0.0, 0.02) for _ in range(h)])

    def exported_config(self, recursive_alpha: float) -> ExportedPHOTONConfigDict:
        h = self.donor_cfg["hidden_size"]
        return {
            "model_type": "photon",
            "vocab_size": self.donor_cfg["vocab_size"],
            "levels": 1,
            "chunk_factors": [self.chunk_factor],
            "conditioning_lengths": [self.cond_length],
            "hidden_dim": h,
            "encoder_embed_dim": h,
            "intermediate_dim": self.donor_cfg["intermediate_size"],
            "num_layers": len(self.decoder_blocks),
            "num_heads": self.donor_cfg["num_attention_heads"],
            "num_kv_heads": self.donor_cfg["num_key_value_heads"],
            "head_dim": self.donor_cfg["head_dim"],
            "rms_norm_eps": self.donor_cfg["rms_norm_eps"],
            "rope_theta": self.donor_cfg["rope_theta"],
            "max_position_embeddings": self.donor_cfg["max_position_embeddings"],
            "tie_word_embeddings": self.tied_head,
            "chunker_type": "linear",
            "converter_type": "linear",
            "decoding_mode": "hier_gen",
            "recursive_loss_alpha": recursive_alpha,
            "qk_norm": self.donor_cfg["qk_norm"],
        }

    def export_tensors(self) -> dict[str, TensorData]:
        out: dict[str, TensorData] = {
            "encoder_embed_tokens.weight": self.encoder_embed.copy(),
            "decoder_embed_tokens.weight": self.decoder_embed.copy(),
            "levels.0.start_latent": self.start_latent.copy(),
            "levels.0.chunker.proj.weight": self.chunker_proj_w.copy(),
            "levels.0.chunker.proj.bias": self.chunker_proj_b.copy(),
            "levels.0.converter.proj.weight": self.converter_proj_w.copy(),
            "levels.0.encoder.norm.weight": self.context_norm.copy(),
            "levels.0.decoder.norm.weight": self.decoder_norm.copy(),
        }
        if not self.tied_head:
            out["lm_head.weight"] = self.lm_head.copy()
        num_layers = len(self.decoder_blocks)
        ctx_offset = len(self.context_blocks) - num_layers
        for i in range(num_layers):
            self.context_blocks[ctx_offset + i].export_into(out, f"levels.0.encoder.layers.{i}")
            self.decoder_blocks[i].export_into(out, f"levels.0.decoder.layers.{i}")
        return out

    def named_sync_params(self) -> ParamVectors:
        return {
            "chunker_w": tuple(self.chunker_proj_w.values),
            "chunker_b": tuple(self.chunker_proj_b.values),
            "converter_w": tuple(self.converter_proj_w.values),
            "start_latent": tuple(self.start_latent.values),
            "context_norm": tuple(self.context_norm.values),
            "decoder_norm": tuple(self.decoder_norm.values),
        }

    def load_sync_params(self, params: ParamVectors) -> None:
        self.chunker_proj_w.values = list(params["chunker_w"])
        self.chunker_proj_b.values = list(params["chunker_b"])
        self.converter_proj_w.values = list(params["converter_w"])
        self.start_latent.values = list(params["start_latent"])
        self.context_norm.values = list(params["context_norm"])
        self.decoder_norm.values = list(params["decoder_norm"])

    def forward_encode(
        self,
        tokens: Sequence[int],
    ) -> tuple[list[FloatVector], list[FloatVector], list[_BlockCache], list[tuple[FloatVector, float]]]:
        emb = _embedding_rows(self.encoder_embed, tokens)
        bottom_h, _, _ = _forward_block_stack(emb, self.bottom_blocks, self.bottom_norm, self.donor_cfg)
        m_chunks = len(tokens) // self.chunk_factor
        h = self.donor_cfg["hidden_size"]
        packed_chunks: list[FloatVector] = []
        chunked: list[FloatVector] = []
        for m in range(m_chunks):
            flat: FloatVector = []
            for c in range(self.chunk_factor):
                flat.extend(bottom_h[m * self.chunk_factor + c])
            packed_chunks.append(flat)
            proj = _matvec(self.chunker_proj_w, flat)
            chunked.append([proj[d] + self.chunker_proj_b.values[d] for d in range(h)])
        ctx_latents, ctx_caches, ctx_norm_caches = _forward_block_stack(
            chunked, self.context_blocks, self.context_norm, self.donor_cfg
        )
        return packed_chunks, ctx_latents, ctx_caches, ctx_norm_caches

    def forward_decode(
        self,
        tokens: Sequence[int],
        ctx_latents: list[FloatVector],
    ) -> tuple[
        list[FloatVector],
        list[FloatVector],
        list[_BlockCache],
        list[tuple[FloatVector, float]],
    ]:
        h = self.donor_cfg["hidden_size"]
        dec_emb = _embedding_rows(self.decoder_embed, tokens)
        total_len = len(tokens)
        c = self.chunk_factor
        r = self.cond_length
        complete = total_len // c
        cond_inputs: list[FloatVector] = []
        decoded_tokens: list[FloatVector] = []
        dec_caches: list[_BlockCache] = []
        dec_norm_caches: list[tuple[FloatVector, float]] = []

        chunk_count = complete + (1 if total_len % c > 0 else 0)
        for m in range(chunk_count):
            cond_src = list(self.start_latent.values) if m == 0 else ctx_latents[m - 1]
            cond_inputs.append(cond_src)
            u_flat = _matvec(self.converter_proj_w, cond_src)
            local_seq: list[FloatVector] = [u_flat[idx * h : (idx + 1) * h] for idx in range(r)]
            start_tok = m * c
            end_tok = min(total_len, start_tok + c)
            hist_end = min(end_tok, start_tok + c - 1) if end_tok - start_tok < c else start_tok + c - 1
            if m == complete and total_len % c > 0:
                hist_end = total_len - 1
            for pos in range(start_tok, hist_end):
                local_seq.append(dec_emb[pos])
            out_seq, blk_c, nrm_c = _forward_block_stack(local_seq, self.decoder_blocks, self.decoder_norm, self.donor_cfg)
            take = end_tok - start_tok
            decoded_tokens.extend(out_seq[r - 1 : r - 1 + take])
            dec_caches.extend(blk_c[r - 1 : r - 1 + take])
            dec_norm_caches.extend(nrm_c[r - 1 : r - 1 + take])
        return cond_inputs, decoded_tokens, dec_caches, dec_norm_caches

    def _backward_last_block_norm(
        self,
        d_outs: list[FloatVector],
        last_block: TransformerBlockWeights,
        norm_w: TensorData,
        blk_caches: list[_BlockCache],
        norm_caches: list[tuple[FloatVector, float]],
        *,
        trainable: bool,
    ) -> tuple[list[FloatVector], list[tuple[TensorData, FloatVector]]]:
        h = self.donor_cfg["hidden_size"]
        d_norm = [0.0] * h
        d_down = [0.0] * len(last_block.down_proj.values)
        d_o = [0.0] * len(last_block.o_proj.values)
        d_inputs: list[FloatVector] = []
        for d_out, bc, (x_hat, inv_rms) in zip(d_outs, blk_caches, norm_caches):
            d_x, dw_row = _rms_norm_backward(d_out, x_hat, norm_w.values, inv_rms)
            for idx in range(h):
                d_norm[idx] += dw_row[idx]
            if trainable:
                _add_linear_grad(d_x, bc.mlp_act, d_down, None, last_block.down_proj)
                _add_linear_grad(d_x, bc.attn_concat, d_o, None, last_block.o_proj)
            d_inputs.append(d_x)
        updates: list[tuple[TensorData, FloatVector]] = []
        if trainable:
            updates.extend(
                [
                    (norm_w, d_norm),
                    (last_block.down_proj, d_down),
                    (last_block.o_proj, d_o),
                ]
            )
        return d_inputs, updates

    def train_jepa_step(self, cache: _TeacherSequenceCache, *, lr: float, train_trunk: bool) -> float:
        packed_chunks, ctx_latents, ctx_caches, ctx_norm_caches = self.forward_encode(cache.tokens)
        if not ctx_latents:
            return 0.0
        loss, d_ctx = _jepa_loss_and_grad(ctx_latents, cache.chunk_latents)
        if train_trunk:
            _, updates = self._backward_last_block_norm(
                d_ctx,
                self.context_blocks[-1],
                self.context_norm,
                ctx_caches,
                ctx_norm_caches,
                trainable=True,
            )
            _apply_clipped_sgd(updates, lr)
        return loss

    def train_decode_step(
        self,
        cache: _TeacherSequenceCache,
        *,
        cfg: TurboUpcycleConfig,
        plan: StageStepPlanDict,
        lr: float,
    ) -> tuple[float, float, float]:
        packed_chunks, ctx_latents, ctx_caches, ctx_norm_caches = self.forward_encode(cache.tokens)
        cond_inputs, decoded_tokens, dec_caches, dec_norm_caches = self.forward_decode(cache.tokens, ctx_latents)
        pred_hidden = decoded_tokens[: len(cache.tokens) - 1]
        targets = cache.tokens[1:]
        tok_weights: list[float] | None = None
        if plan["boundary_protected"]:
            h_dim = self.donor_cfg["hidden_size"]
            student_ce: list[float] = []
            for pos, h_vec in enumerate(pred_hidden):
                logits = [
                    _softcap_value(
                        sum(h_vec[d] * self.lm_head.values[v * h_dim + d] for d in range(h_dim)),
                        cfg.softcap,
                    )
                    for v in range(self.donor_cfg["vocab_size"])
                ]
                max_z = max(logits)
                lse = max_z + math.log(sum(math.exp(z - max_z) for z in logits))
                student_ce.append(lse - logits[targets[pos]])
            tok_weights = ops.compute_rho1_token_weights_py(
                student_ce,
                cache.per_tok_ce,
                top_frac=plan["rho1_keep_fraction"],
                boundary_stride=cfg.boundary_stride if cfg.boundary_stride > 0 else cfg.chunk_factor,
            )
        freeze = plan["freeze_mask"]
        train_head = not freeze["lm_head_frozen"]
        train_codec = not freeze["codec_frozen"]
        train_trunk = not freeze["trunk_frozen"]
        ce_loss, kl_loss, total_loss, d_pred, d_head = _softcap_ce_kl_step_with_grad(
            pred_hidden,
            self.lm_head,
            targets,
            cache.top_indices,
            cache.top_probs,
            softcap=cfg.softcap,
            vocab_tile_size=cfg.vocab_tile_size,
            ce_weight=1.0,
            kl_weight=plan["kl_weight"],
            tok_weights=tok_weights,
            compute_head_grad=train_head,
        )
        updates: list[tuple[TensorData, FloatVector]] = []
        if d_head is not None:
            updates.append((self.lm_head, d_head))

        d_dec_out = d_pred + [[0.0] * self.donor_cfg["hidden_size"]]
        d_dec_in, dec_updates = self._backward_last_block_norm(
            d_dec_out,
            self.decoder_blocks[-1],
            self.decoder_norm,
            dec_caches,
            dec_norm_caches,
            trainable=train_codec,
        )
        updates.extend(dec_updates)

        h = self.donor_cfg["hidden_size"]
        c = self.chunk_factor
        r = self.cond_length
        d_conv_w = [0.0] * len(self.converter_proj_w.values)
        d_start = [0.0] * h
        d_ctx_latents: list[FloatVector] = [[0.0] * h for _ in range(len(ctx_latents))]
        for m, cond_src in enumerate(cond_inputs):
            start_pos = m * c
            end_pos = min(len(d_dec_in), start_pos + c)
            if start_pos >= end_pos:
                continue
            avg_d = [
                sum(d_dec_in[p][d] for p in range(start_pos, end_pos)) / float(end_pos - start_pos)
                for d in range(h)
            ]
            d_u = [0.0] * (r * h)
            d_u[(r - 1) * h : r * h] = avg_d
            d_cond_src = [0.0] * h
            _add_linear_grad(d_u, cond_src, d_conv_w, d_cond_src, self.converter_proj_w)
            if m == 0:
                for d in range(h):
                    d_start[d] += d_cond_src[d]
            else:
                for d in range(h):
                    d_ctx_latents[m - 1][d] += d_cond_src[d]

        if train_codec:
            updates.append((self.converter_proj_w, d_conv_w))
            updates.append((self.start_latent, d_start))

        if ctx_latents:
            d_chunked, ctx_updates = self._backward_last_block_norm(
                d_ctx_latents,
                self.context_blocks[-1],
                self.context_norm,
                ctx_caches,
                ctx_norm_caches,
                trainable=train_trunk,
            )
            updates.extend(ctx_updates)
            if train_codec:
                d_chunk_w = [0.0] * len(self.chunker_proj_w.values)
                d_chunk_b = [0.0] * h
                for d_ch, flat_in in zip(d_chunked, packed_chunks):
                    _add_linear_grad(d_ch, flat_in, d_chunk_w, None, self.chunker_proj_w)
                    for d in range(h):
                        d_chunk_b[d] += d_ch[d]
                updates.append((self.chunker_proj_w, d_chunk_w))
                updates.append((self.chunker_proj_b, d_chunk_b))

        _apply_clipped_sgd(updates, lr)
        return ce_loss, kl_loss, total_loss


def _write_json_with_digest(path: Path, payload: object) -> ArtifactDigestDict:
    encoded = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    safe_atomic_write_bytes(path, encoded)
    return {
        "filename": path.name,
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "bytes": len(encoded),
    }


def _export_real_photon_artifacts(
    student: RealPHOTONStudent,
    output_dir: Path,
    *,
    recursive_alpha: float,
) -> tuple[ArtifactDigestDict, ArtifactDigestDict, int]:
    cfg_payload = student.exported_config(recursive_alpha)
    cfg_digest = _write_json_with_digest(output_dir / "config.json", cfg_payload)
    tensors = student.export_tensors()
    blob = encode_f32_safetensors(
        tensors,
        metadata={"format": "mlx", "architecture": "photon", "execution_mode": "real"},
    )
    weights_path = output_dir / "model.safetensors"
    safe_atomic_write_bytes(weights_path, blob)
    weights_digest: ArtifactDigestDict = {
        "filename": weights_path.name,
        "sha256": hashlib.sha256(blob).hexdigest(),
        "bytes": len(blob),
    }
    return cfg_digest, weights_digest, len(tensors)


def run_real_teacher_eval_sidecar(cfg: TurboUpcycleConfig) -> TurboRunManifestDict:
    assert cfg.donor_dir is not None
    donor_cfg, donor_weights = load_donor_checkpoint(cfg.donor_dir)
    batches, tokens_source = _load_real_token_batches(cfg, donor_cfg["vocab_size"])
    head_w = (
        donor_weights["lm_head.weight"]
        if (not donor_cfg["tie_word_embeddings"] and "lm_head.weight" in donor_weights)
        else donor_weights["model.embed_tokens.weight"]
    )
    fp8_backend: FP8Backend = "disabled"
    ce_loss = 0.0
    heartbeat_step = 0
    for tick in range(1, cfg.sidecar_max_ticks + 1):
        seq = batches[(tick - 1) % len(batches)]
        tc = _build_teacher_cache(
            donor_cfg,
            donor_weights,
            head_w,
            seq,
            chunk_factor=cfg.chunk_factor,
            top_k=cfg.top_k,
            softcap=cfg.softcap,
        )
        ce_loss = sum(tc.per_tok_ce) / float(max(1, len(tc.per_tok_ce)))
        heartbeat_step = tick
        heartbeat: SidecarHeartbeat = {
            "schema_version": SCHEMA_VERSION,
            "run_id": cfg.run_id,
            "role": "teacher-eval-worker",
            "execution_mode": "real",
            "synthetic": False,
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
        "execution_mode": "real",
        "synthetic": False,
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
        "kl_loss": 0.0,
        "jepa_loss": 0.0,
        "total_loss": ce_loss,
        "rho1_keep_fraction": 0.0,
        "boundary_protected": False,
        "softcap": cfg.softcap,
        "top_k": cfg.top_k,
        "parity_max_abs_diff": None,
        "heartbeat_step": heartbeat_step,
        "timestamp_utc": utc_now_iso(),
        "donor_dir": str(cfg.donor_dir),
        "tokens_source": tokens_source,
        "sequence_count": len(batches),
    }
    _atomic_write_json(cfg.output_dir / "turbo_run_manifest.json", manifest)
    return manifest


def run_real_trainer(cfg: TurboUpcycleConfig) -> TurboRunManifestDict:
    assert cfg.donor_dir is not None
    donor_cfg, donor_weights = load_donor_checkpoint(cfg.donor_dir)
    batches, tokens_source = _load_real_token_batches(cfg, donor_cfg["vocab_size"])
    student = RealPHOTONStudent(
        donor_cfg,
        donor_weights,
        chunk_factor=cfg.chunk_factor,
        cond_length=cfg.cond_length,
        seed=cfg.seed,
    )
    teacher_caches = [
        _build_teacher_cache(
            donor_cfg,
            donor_weights,
            student.lm_head,
            seq,
            chunk_factor=cfg.chunk_factor,
            top_k=cfg.top_k,
            softcap=cfg.softcap,
        )
        for seq in batches
    ]
    fp8_backend: FP8Backend = "disabled"
    stages = _selected_stages(cfg.stage)
    init_params = student.named_sync_params()
    outer_state = DiLoCoOuterState(
        global_params=init_params,
        velocity={k: (0.0,) * len(v) for k, v in init_params.items()},
    )
    ce_loss = 0.0
    kl_loss = 0.0
    jepa_loss = 0.0
    total_loss = 0.0
    completed: list[StageName] = []
    stage_metrics: list[StageMetricDict] = []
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
        stage_initial: float | None = None
        stage_final = 0.0
        stage_ce = 0.0
        stage_kl = 0.0
        stage_jepa = 0.0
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
            lr_step = cfg.lr * max(0.1, plan["learning_rate_scale"])
            tc = teacher_caches[(global_step - 1) % len(teacher_caches)]
            if stage == "stage2_latent_jepa":
                jepa_loss = student.train_jepa_step(
                    tc,
                    lr=lr_step,
                    train_trunk=not plan["freeze_mask"]["trunk_frozen"],
                )
                total_loss = jepa_loss
                stage_jepa = jepa_loss
            else:
                ce_loss, kl_loss, total_loss = student.train_decode_step(
                    tc,
                    cfg=cfg,
                    plan=plan,
                    lr=lr_step,
                )
                stage_ce = ce_loss
                stage_kl = kl_loss
            if not math.isfinite(total_loss):
                raise ValueError(f"Non-finite loss {total_loss!r} at stage={stage}, step={local_step}")
            if stage_initial is None:
                stage_initial = total_loss
            stage_final = total_loss

            if global_step % cfg.diloco_inner_steps == 0:
                local_params = student.named_sync_params()
                outer_state = diloco_nesterov_step(
                    outer_state,
                    [local_params],
                    outer_lr=cfg.diloco_outer_lr,
                    momentum=cfg.diloco_momentum,
                )
                student.load_sync_params(outer_state.global_params)
                if cfg.diloco_sync_uri is not None:
                    sync_payload: DiLoCoSyncPayload = {
                        "schema_version": SCHEMA_VERSION,
                        "run_id": cfg.run_id,
                        "sync_step": outer_state.sync_count,
                        "inner_steps": cfg.diloco_inner_steps,
                        "params": {k: list(v) for k, v in outer_state.global_params.items()},
                    }
                    push_diloco_sync_payload(cfg.diloco_sync_uri, sync_payload)
        stage_metrics.append(
            {
                "stage": stage,
                "steps": cfg.steps,
                "initial_loss": stage_initial if stage_initial is not None else 0.0,
                "final_loss": stage_final,
                "ce_loss": stage_ce,
                "kl_loss": stage_kl,
                "jepa_loss": stage_jepa,
            }
        )
        completed.append(stage)

    cfg_digest, weights_digest, tensor_count = _export_real_photon_artifacts(
        student,
        cfg.output_dir,
        recursive_alpha=cfg.recursive_alpha,
    )
    manifest: TurboRunManifestDict = {
        "schema_version": SCHEMA_VERSION,
        "run_id": cfg.run_id,
        "role": "trainer",
        "execution_mode": "real",
        "synthetic": False,
        "stage": last_stage,
        "completed_stages": completed,
        "global_step": global_step,
        "diloco_inner_steps": cfg.diloco_inner_steps,
        "diloco_sync_count": outer_state.sync_count,
        "diloco_sync_uri": cfg.diloco_sync_uri,
        "fp8_requested": cfg.fp8_te,
        "fp8_backend": fp8_backend,
        "loss_backend": "python_reference",
        "ce_loss": ce_loss,
        "kl_loss": kl_loss,
        "jepa_loss": jepa_loss,
        "total_loss": total_loss,
        "rho1_keep_fraction": last_plan["rho1_keep_fraction"],
        "boundary_protected": last_plan["boundary_protected"],
        "softcap": cfg.softcap,
        "top_k": cfg.top_k,
        "parity_max_abs_diff": None,
        "heartbeat_step": global_step,
        "timestamp_utc": utc_now_iso(),
        "donor_dir": str(cfg.donor_dir),
        "exported_config": cfg_digest,
        "exported_weights": weights_digest,
        "exported_tensor_count": tensor_count,
        "unet_partition": student.partition,
        "stage_metrics": stage_metrics,
        "tokens_source": tokens_source,
        "sequence_count": len(batches),
    }
    _atomic_write_json(cfg.output_dir / "turbo_run_manifest.json", manifest)
    return manifest


def run_trainer(config: TurboUpcycleConfig) -> TurboRunManifestDict:
    cfg = config.validated()
    if cfg.donor_dir is not None:
        return run_real_trainer(cfg)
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
        "--donor-dir",
        type=Path,
        default=None,
        help="Path to local donor checkpoint directory (config.json + model.safetensors or index)",
    )
    parser.add_argument(
        "--corpus-jsonl",
        type=Path,
        default=None,
        help="JSONL corpus containing pretokenized input_ids or tokens records (required in real mode unless --tokens-file is provided)",
    )
    parser.add_argument(
        "--tokens-file",
        type=Path,
        default=None,
        help="Optional JSON or whitespace-delimited token id file",
    )
    parser.add_argument("--chunk-factor", type=int, default=DEFAULT_CHUNK_FACTOR)
    parser.add_argument("--cond-length", type=int, default=DEFAULT_COND_LENGTH)
    parser.add_argument("--lr", type=float, default=DEFAULT_REAL_LR)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run the explicit synthetic smoke/parity driver",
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
        donor_dir=Path(ns.donor_dir) if ns.donor_dir is not None else None,
        corpus_jsonl=Path(ns.corpus_jsonl) if ns.corpus_jsonl is not None else None,
        tokens_file=Path(ns.tokens_file) if ns.tokens_file is not None else None,
        chunk_factor=int(ns.chunk_factor),
        cond_length=int(ns.cond_length),
        lr=float(ns.lr),
    ).validated()


def main(argv: Sequence[str] | None = None) -> int:
    try:
        cfg = parse_args(argv)
        if cfg.role == "teacher-eval-worker":
            manifest = run_teacher_eval_sidecar(cfg)
        else:
            manifest = run_trainer(cfg)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
