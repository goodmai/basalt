#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import stat
import struct
import sys
import uuid
from typing import Final, Literal, TypedDict

SCRIPT_DIR: Final[Path] = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import photon_safe_io as safe_io  # noqa: E402
import turbo_photon_ops as turbo_ops  # noqa: E402

try:
    import engram_ple_bridge as engram_bridge

    HAS_ENGRAM_BRIDGE: Final[bool] = True
except ImportError:
    engram_bridge = None  # type: ignore[assignment]
    HAS_ENGRAM_BRIDGE = False

HAS_TORCH: Final[bool] = bool(turbo_ops.HAS_TORCH)

type GPUKind = Literal["H100", "A100", "L4"]
type ChunkerKind = Literal["concatenate", "linear", "mean_pool", "conv1d"]
type ConverterKind = Literal["conv1d", "linear", "mlp"]
type DecodingMode = Literal["hier_gen", "rec_gen"]
type RouterScoreFunction = Literal["softmax", "sigmoid"]
type OptimizerKind = Literal["adamw_8bit", "galore_8bit"]
type FP8Granularity = Literal["tensorwise", "rowwise", "none"]
type ExpertBitWidth = Literal[3, 4]
type SafetensorsDType = Literal[
    "BOOL", "U8", "I8", "U16", "I16", "F16", "BF16", "U32", "I32", "F32", "U64", "I64", "F64"
]
type FloatVector = list[float]
type FloatMatrix = list[FloatVector]
type FloatTensor3D = list[FloatMatrix]
type FloatTensor4D = list[FloatTensor3D]
type IntMatrix = list[list[int]]
type IntTensor3D = list[list[list[int]]]
type LinearDescriptor = tuple[str, int, int]

ENGRAM_SEED: Final[int] = 0x9E3779B9
ENGRAM_PRIME: Final[int] = 0x01000193
UINT32_MASK: Final[int] = 0xFFFFFFFF
SUPPORTED_LEVELS: Final[tuple[int, int, int, int]] = (1, 2, 3, 4)
MAX_CHUNK_FACTOR: Final[int] = 4096
MAX_CONDITIONING_LENGTH: Final[int] = 4096
MAX_META_CONTEXT_FACTOR: Final[int] = 1_048_576
DEFAULT_GATE_INIT: Final[float] = 0.1
QWEN4_EXPERT_FRAGMENTS: Final[tuple[str, ...]] = (
    ".switch_mlp.",
    "switch_mlp.",
    ".routed_experts.",
    "routed_experts.",
)
QWEN4_ENGRAM_FRAGMENTS: Final[tuple[str, ...]] = (
    "engram_table.",
    "ngram_embedding.",
)
QWEN4_FP8_EXTRA_SKIPS: Final[tuple[str, ...]] = (
    "engram",
    "hc_trunk",
    "switch_mlp",
    "routed_experts",
    "experts",
    "router",
    "shared_expert",
)
SAFETENSORS_DTYPE_BYTES: Final[dict[SafetensorsDType, int]] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
MAX_SAFETENSORS_HEADER_BYTES: Final[int] = 100 * 1024 * 1024
DEFAULT_REAL_LR: Final[float] = 0.01
DEFAULT_REAL_STEPS: Final[int] = 3
DEFAULT_REAL_SEED: Final[int] = 1352
ADAM_BETA1: Final[float] = 0.9
ADAM_BETA2: Final[float] = 0.999
ADAM_EPS: Final[float] = 1e-8


class EngramSpecJSON(TypedDict):
    ngram_orders: list[int]
    hash_head_count: int
    table_slots: int
    sub_dim: int
    frozen_at_one_x: bool
    attach_to_encoder: bool
    attach_to_local_decoder: bool


class MoELevelSpecJSON(TypedDict):
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_dim: int
    shared_expert_intermediate_dim: int
    score_function: RouterScoreFunction
    norm_topk_prob: bool
    routed_scaling_factor: float


class Qwen4MoEBridgeSpecJSON(TypedDict):
    source_model_type: str
    source_num_layers: int
    gdn_to_qsa_ratio: int
    hc_stream_count: int
    source_hidden_dim: int
    num_routed_experts: int
    num_experts_per_tok: int
    has_shared_expert: bool
    freeze_routed_experts: bool
    routed_expert_bits: ExpertBitWidth
    photon_compression_factor: int
    photon_chunk_factors: list[int]


class PHOTONConfigJSON(TypedDict):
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
    chunker_type: ChunkerKind
    converter_type: ConverterKind
    moe_specs: list[MoELevelSpecJSON | None]
    decoding_mode: DecodingMode
    recursive_loss_alpha: float
    qk_norm: bool
    engram_spec: EngramSpecJSON


class ParameterPartitionReport(TypedDict):
    trainable_keys: list[str]
    frozen_expert_keys: list[str]
    frozen_engram_keys: list[str]
    expert_trainable_count: int
    engram_table_trainable_count: int


class FP8AuditReport(TypedDict):
    eligible_names: list[str]
    skipped_items: list[tuple[str, str]]
    skip_substrings: list[str]


class UpcycleStepMetrics(TypedDict):
    step: int
    loss: float
    encoder_loss: float
    decoder_loss: float
    trunk_loss: float
    finite: bool
    expert_grad_tensors: int
    engram_table_grad_tensors: int
    trainable_grad_tensors: int
    trainable_grad_norm: float
    expert_weights_unchanged: bool
    engram_table_unchanged: bool


class UpcycleArtifactSummary(TypedDict):
    execution_mode: Literal["synthetic_toy"]
    synthetic: bool
    gpu: GPUKind
    optimizer: OptimizerKind
    use_fp8_dynamic: bool
    tokens_per_step: int
    config_path: str
    partition: ParameterPartitionReport
    fp8_audit: FP8AuditReport


class ExportedFileDigestJSON(TypedDict):
    filename: str
    sha256: str
    byte_count: int


class TensorExportEntryJSON(TypedDict):
    name: str
    dtype: SafetensorsDType
    shape: list[int]
    byte_count: int
    sha256: str
    frozen: bool
    source_shard: str


class RealUpcycleManifestJSON(TypedDict):
    execution_mode: Literal["real"]
    synthetic: Literal[False]
    donor_model_type: str
    gpu: GPUKind
    optimizer: OptimizerKind
    seed: int
    steps: int
    files: dict[str, ExportedFileDigestJSON]
    donor_shards: list[ExportedFileDigestJSON]
    frozen_expert_count: int
    frozen_engram_count: int
    trainable_tensor_count: int
    tensors: list[TensorExportEntryJSON]
    config_schema: Literal["PHOTONConfiguration+PHOTONEngramSpec"]
    bridge_spec: Qwen4MoEBridgeSpecJSON
    step_metrics: list[UpcycleStepMetrics]


class RealUpcycleArtifactSummary(TypedDict):
    execution_mode: Literal["real"]
    synthetic: Literal[False]
    gpu: GPUKind
    optimizer: OptimizerKind
    use_fp8_dynamic: bool
    tokens_per_step: int
    seed: int
    steps: int
    donor_dir: str
    config_path: str
    weights_path: str
    manifest_path: str
    frozen_expert_keys: list[str]
    frozen_engram_keys: list[str]
    trainable_keys: list[str]
    updated_keys: list[str]
    donor_shards_read: int
    donor_tensors_read: int
    step_metrics: list[UpcycleStepMetrics]
    partition: ParameterPartitionReport
    fp8_audit: FP8AuditReport


@dataclass(frozen=True, slots=True)
class RawTensorRecord:
    name: str
    dtype: SafetensorsDType
    shape: tuple[int, ...]
    raw: bytes
    source_shard: str


@dataclass(frozen=True, slots=True)
class SafetensorsHeaderEntry:
    dtype: SafetensorsDType
    shape: tuple[int, ...]
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class DonorLoadResult:
    donor_model_type: str
    plan: Qwen4UpcyclePlan
    frozen_experts: dict[str, RawTensorRecord]
    frozen_engram: dict[str, RawTensorRecord]
    embed_rows: dict[int, FloatVector]
    fallback_features: FloatVector
    linear_descriptors: list[LinearDescriptor]
    shard_digests: list[ExportedFileDigestJSON]
    tensors_read: int


@dataclass(frozen=True, slots=True)
class GPUTrainingRecipe:
    gpu: GPUKind
    optimizer: OptimizerKind
    use_fp8_dynamic: bool
    fp8_granularity: FP8Granularity
    backbone_bits: ExpertBitWidth
    batch_size: int
    seq_len: int
    grad_accum: int
    lr: float
    chunk_tokens: int
    galore_rank: int | None = None
    galore_update_gap: int | None = None

    @property
    def tokens_per_step(self) -> int:
        return self.batch_size * self.seq_len * self.grad_accum


@dataclass(frozen=True, slots=True)
class Qwen4UpcyclePlan:
    vocab_size: int = 151936
    levels: int = 2
    chunk_factors: tuple[int, ...] = (4, 4)
    conditioning_lengths: tuple[int, ...] = (2, 2)
    hidden_dim: int = 2048
    intermediate_dim: int = 6144
    num_layers: int = 40
    num_heads: int = 16
    num_kv_heads: int = 4
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 262_144
    tie_word_embeddings: bool = False
    chunker_type: ChunkerKind = "concatenate"
    converter_type: ConverterKind = "conv1d"
    decoding_mode: DecodingMode = "hier_gen"
    recursive_loss_alpha: float = 0.3
    qk_norm: bool = True
    hc_stream_count: int = 4
    gdn_to_qsa_ratio: int = 3
    num_routed_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_dim: int = 512
    shared_expert_intermediate_dim: int = 512
    routed_expert_bits: ExpertBitWidth = 4
    ngram_orders: tuple[int, ...] = (2, 3)
    hash_head_count: int = 8
    table_slots: int = 4096
    sub_dim: int = 64
    frozen_at_one_x: bool = True
    attach_to_encoder: bool = True
    attach_to_local_decoder: bool = True

    @property
    def encoder_embed_dim(self) -> int:
        if self.chunker_type == "concatenate" and self.chunk_factors and self.hidden_dim % self.chunk_factors[0] == 0:
            return self.hidden_dim // self.chunk_factors[0]
        return self.hidden_dim

    @property
    def compression_factor(self) -> int:
        prod = 1
        for factor in self.chunk_factors:
            prod *= factor
        return prod

    @property
    def table_count(self) -> int:
        return len(self.ngram_orders) * self.hash_head_count

    @property
    def engram_embedding_dim(self) -> int:
        return self.table_count * self.sub_dim


def select_gpu_recipe(gpu: GPUKind) -> GPUTrainingRecipe:
    if gpu == "H100":
        return GPUTrainingRecipe(
            gpu="H100",
            optimizer="adamw_8bit",
            use_fp8_dynamic=True,
            fp8_granularity="tensorwise",
            backbone_bits=4,
            batch_size=16,
            seq_len=1024,
            grad_accum=2,
            lr=8e-5,
            chunk_tokens=256,
        )
    if gpu == "A100":
        return GPUTrainingRecipe(
            gpu="A100",
            optimizer="adamw_8bit",
            use_fp8_dynamic=False,
            fp8_granularity="none",
            backbone_bits=4,
            batch_size=8,
            seq_len=1024,
            grad_accum=4,
            lr=6e-5,
            chunk_tokens=256,
        )
    return GPUTrainingRecipe(
        gpu="L4",
        optimizer="galore_8bit",
        use_fp8_dynamic=False,
        fp8_granularity="none",
        backbone_bits=4,
        batch_size=1,
        seq_len=512,
        grad_accum=8,
        lr=5e-5,
        chunk_tokens=128,
        galore_rank=256,
        galore_update_gap=300,
    )


def fp8_skip_substrings() -> tuple[str, ...]:
    merged: list[str] = list(turbo_ops.DEFAULT_FP8_SKIP_SUBSTRINGS)
    for token in QWEN4_FP8_EXTRA_SKIPS:
        if token not in merged:
            merged.append(token)
    return tuple(merged)


def audit_qwen4_fp8_linears(named_linears: Sequence[LinearDescriptor]) -> FP8AuditReport:
    skips = fp8_skip_substrings()
    eligible, skipped = turbo_ops.audit_fp8_eligible_names(
        named_linears,
        skip_substrings=skips,
        min_alignment=16,
    )
    return {
        "eligible_names": eligible,
        "skipped_items": skipped,
        "skip_substrings": list(skips),
    }


def is_frozen_expert_key(key: str) -> bool:
    if any(fragment in key for fragment in QWEN4_EXPERT_FRAGMENTS):
        return True
    return ".experts." in key or key.startswith("experts.")


def is_frozen_engram_key(key: str) -> bool:
    return any(fragment in key for fragment in QWEN4_ENGRAM_FRAGMENTS)


def is_frozen_parameter_key(
    key: str,
    *,
    freeze_routed_experts: bool = True,
    freeze_engram: bool = True,
) -> bool:
    if freeze_engram and is_frozen_engram_key(key):
        return True
    if freeze_routed_experts and is_frozen_expert_key(key):
        return True
    return False


def partition_qwen4_upcycle_parameters(
    parameter_keys: Sequence[str],
    *,
    freeze_routed_experts: bool = True,
    freeze_engram: bool = True,
) -> ParameterPartitionReport:
    trainable: list[str] = []
    frozen_experts: list[str] = []
    frozen_engram: list[str] = []
    for key in sorted(parameter_keys):
        if freeze_engram and is_frozen_engram_key(key):
            frozen_engram.append(key)
        elif freeze_routed_experts and is_frozen_expert_key(key):
            frozen_experts.append(key)
        else:
            trainable.append(key)
    return {
        "trainable_keys": trainable,
        "frozen_expert_keys": frozen_experts,
        "frozen_engram_keys": frozen_engram,
        "expert_trainable_count": sum(1 for k in trainable if is_frozen_expert_key(k)),
        "engram_table_trainable_count": sum(1 for k in trainable if is_frozen_engram_key(k)),
    }


def build_qwen4_bridge_spec(plan: Qwen4UpcyclePlan) -> Qwen4MoEBridgeSpecJSON:
    return {
        "source_model_type": "qwen4_moe",
        "source_num_layers": plan.num_layers,
        "gdn_to_qsa_ratio": plan.gdn_to_qsa_ratio,
        "hc_stream_count": plan.hc_stream_count,
        "source_hidden_dim": plan.hidden_dim,
        "num_routed_experts": plan.num_routed_experts,
        "num_experts_per_tok": plan.num_experts_per_tok,
        "has_shared_expert": plan.shared_expert_intermediate_dim > 0,
        "freeze_routed_experts": True,
        "routed_expert_bits": plan.routed_expert_bits,
        "photon_compression_factor": plan.compression_factor,
        "photon_chunk_factors": list(plan.chunk_factors),
    }


def build_qwen4_photon_config(plan: Qwen4UpcyclePlan = Qwen4UpcyclePlan()) -> PHOTONConfigJSON:
    engram_spec: EngramSpecJSON = {
        "ngram_orders": list(plan.ngram_orders),
        "hash_head_count": plan.hash_head_count,
        "table_slots": plan.table_slots,
        "sub_dim": plan.sub_dim,
        "frozen_at_one_x": plan.frozen_at_one_x,
        "attach_to_encoder": plan.attach_to_encoder,
        "attach_to_local_decoder": plan.attach_to_local_decoder,
    }
    moe_specs: list[MoELevelSpecJSON | None] = [
        {
            "num_experts": plan.num_routed_experts,
            "num_experts_per_tok": plan.num_experts_per_tok,
            "moe_intermediate_dim": plan.moe_intermediate_dim,
            "shared_expert_intermediate_dim": plan.shared_expert_intermediate_dim,
            "score_function": "softmax",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.0,
        }
        for _ in range(plan.levels)
    ]
    config: PHOTONConfigJSON = {
        "model_type": "photon",
        "vocab_size": plan.vocab_size,
        "levels": plan.levels,
        "chunk_factors": list(plan.chunk_factors),
        "conditioning_lengths": list(plan.conditioning_lengths),
        "hidden_dim": plan.hidden_dim,
        "encoder_embed_dim": plan.encoder_embed_dim,
        "intermediate_dim": plan.intermediate_dim,
        "num_layers": plan.num_layers,
        "num_heads": plan.num_heads,
        "num_kv_heads": plan.num_kv_heads,
        "head_dim": plan.head_dim,
        "rms_norm_eps": plan.rms_norm_eps,
        "rope_theta": plan.rope_theta,
        "max_position_embeddings": plan.max_position_embeddings,
        "tie_word_embeddings": plan.tie_word_embeddings,
        "chunker_type": plan.chunker_type,
        "converter_type": plan.converter_type,
        "moe_specs": moe_specs,
        "decoding_mode": plan.decoding_mode,
        "recursive_loss_alpha": plan.recursive_loss_alpha,
        "qk_norm": plan.qk_norm,
        "engram_spec": engram_spec,
    }
    validate_photon_config_json(config)
    return config


def _validate_engram_spec_json(spec: EngramSpecJSON) -> None:
    orders = spec["ngram_orders"]
    if not orders or len(set(orders)) != len(orders):
        raise ValueError("photon engram_spec ngram_orders must be non-empty and unique")
    if any(order < 1 or order > 16 for order in orders):
        raise ValueError("photon engram_spec ngram_orders entries must be in 1..16")
    if not (1 <= spec["hash_head_count"] <= 64):
        raise ValueError("photon engram_spec hash_head_count must be in 1..64")
    if not (1 <= spec["table_slots"] <= 16_777_216):
        raise ValueError("photon engram_spec table_slots must be in 1..16777216")
    if spec["sub_dim"] <= 0:
        raise ValueError("photon engram_spec sub_dim must be positive")


def _validate_moe_specs_json(levels: int, moe_specs: list[MoELevelSpecJSON | None]) -> None:
    if len(moe_specs) != levels:
        raise ValueError("photon moe_specs count must match levels")
    for spec in moe_specs:
        if spec is None:
            continue
        if spec["num_experts"] < 1:
            raise ValueError("photon moe num_experts must be >= 1")
        if not (1 <= spec["num_experts_per_tok"] <= spec["num_experts"]):
            raise ValueError("photon moe num_experts_per_tok out of range")
        if spec["moe_intermediate_dim"] <= 0 or spec["shared_expert_intermediate_dim"] < 0:
            raise ValueError("photon moe intermediate dimensions invalid")
        if not math.isfinite(spec["routed_scaling_factor"]) or spec["routed_scaling_factor"] <= 0.0:
            raise ValueError("photon moe routed_scaling_factor must be finite and > 0")


def validate_photon_config_json(config: PHOTONConfigJSON) -> None:
    if config["model_type"] != "photon":
        raise ValueError("model_type must be 'photon'")
    levels = config["levels"]
    if levels not in SUPPORTED_LEVELS:
        raise ValueError(f"levels ({levels}) must be in 1..4")
    chunks = config["chunk_factors"]
    conds = config["conditioning_lengths"]
    if len(chunks) != levels or len(conds) != levels:
        raise ValueError("chunk_factors and conditioning_lengths must match levels")
    product = 1
    for factor in chunks:
        if not (1 <= factor <= MAX_CHUNK_FACTOR):
            raise ValueError(f"chunk factor ({factor}) out of bounds")
        product *= factor
        if product > MAX_META_CONTEXT_FACTOR:
            raise ValueError("cumulative chunk factor exceeds max_meta_context_factor")
    if any(cond < 1 or cond > MAX_CONDITIONING_LENGTH for cond in conds):
        raise ValueError("conditioning_lengths entry out of bounds")
    if config["vocab_size"] <= 0 or config["hidden_dim"] <= 0 or config["intermediate_dim"] <= 0:
        raise ValueError("model dimensions must be strictly positive")
    if config["num_layers"] <= 0 or config["num_heads"] <= 0 or config["num_kv_heads"] <= 0:
        raise ValueError("layer and head counts must be strictly positive")
    if config["num_heads"] % config["num_kv_heads"] != 0:
        raise ValueError("num_heads must be divisible by num_kv_heads")
    if config["head_dim"] <= 0 or config["head_dim"] % 2 != 0:
        raise ValueError("head_dim must be positive and even")
    if config["encoder_embed_dim"] <= 0 or config["max_position_embeddings"] <= 0:
        raise ValueError("encoder_embed_dim and max_position_embeddings must be positive")
    if not math.isfinite(config["rms_norm_eps"]) or config["rms_norm_eps"] <= 0.0:
        raise ValueError("rms_norm_eps must be finite and > 0")
    if not math.isfinite(config["rope_theta"]) or config["rope_theta"] <= 0.0:
        raise ValueError("rope_theta must be finite and > 0")
    if not math.isfinite(config["recursive_loss_alpha"]) or config["recursive_loss_alpha"] < 0.0:
        raise ValueError("recursive_loss_alpha must be finite and >= 0")
    _validate_moe_specs_json(levels, config["moe_specs"])
    _validate_engram_spec_json(config["engram_spec"])


def export_qwen4_photon_config(output_dir: Path, config: PHOTONConfigJSON) -> Path:
    validate_photon_config_json(config)
    config_path = output_dir / "config.json"
    return safe_io.safe_atomic_write_json(config_path, config, sort_keys=True)


class PureEngramStepCache:
    def __init__(self, max_order: int) -> None:
        self.max_order: int = max(1, max_order)
        self.trailing_tokens: IntMatrix | None = None
        self.offset: int = 0

    def reset(self) -> None:
        self.trailing_tokens = None
        self.offset = 0

    def append_tokens(self, tokens: IntMatrix) -> tuple[IntMatrix, int]:
        start_position = self.offset
        if not tokens or not tokens[0]:
            return tokens, start_position
        query_len = len(tokens[0])
        context_len = max(0, self.max_order - 1)
        if context_len > 0:
            joined: IntMatrix = (
                [prev + curr for prev, curr in zip(self.trailing_tokens, tokens)]
                if self.trailing_tokens is not None
                else [list(row) for row in tokens]
            )
            keep_start = max(0, len(joined[0]) - context_len)
            self.trailing_tokens = [row[keep_start:] for row in joined]
        else:
            joined = [list(row) for row in tokens]
            self.trailing_tokens = None
        self.offset += query_len
        return joined, start_position


def hash_ngram_indices_py(
    tokens: IntMatrix,
    ngram_orders: tuple[int, ...],
    hash_head_count: int,
    table_slots: int,
) -> IntTensor3D:
    slot_mod = max(1, table_slots)
    batch_size = len(tokens)
    seq_len = len(tokens[0]) if batch_size > 0 else 0
    out: IntTensor3D = [[[] for _ in range(seq_len)] for _ in range(batch_size)]
    for order_idx, order in enumerate(ngram_orders):
        for head in range(hash_head_count):
            seed = (ENGRAM_SEED * (order_idx * hash_head_count + head + 1)) & UINT32_MASK
            for b in range(batch_size):
                row = tokens[b]
                for t in range(seq_len):
                    acc = seed
                    for offset in range(order):
                        tok = row[t - offset] if t >= offset else 0
                        acc = ((acc ^ (tok & UINT32_MASK)) * ENGRAM_PRIME) & UINT32_MASK
                    acc = (acc ^ (acc >> 15)) & UINT32_MASK
                    out[b][t].append(acc % slot_mod)
    return out


def _rms_norm_vec(vec: FloatVector, weight: FloatVector, eps: float) -> tuple[FloatVector, float]:
    sq_sum = sum(v * v for v in vec)
    inv_rms = 1.0 / math.sqrt(sq_sum / max(1, len(vec)) + eps)
    return [v * inv_rms * w for v, w in zip(vec, weight)], inv_rms


def _copy_tensor_3d(data: FloatTensor3D) -> FloatTensor3D:
    return [[list(vec) for vec in mat] for mat in data]


def _copy_matrix(data: FloatMatrix) -> FloatMatrix:
    return [list(row) for row in data]


def _copy_int_tensor_3d(data: IntTensor3D) -> IntTensor3D:
    return [[list(row) for row in mat] for mat in data]


@dataclass(slots=True)
class QuantizedExpertBank:
    codes_q4: IntTensor3D
    scales: FloatMatrix
    top_k: int

    def forward_vec(self, x: FloatVector) -> FloatVector:
        num_experts = len(self.codes_q4)
        out_dim = len(self.codes_q4[0])
        in_dim = len(x)
        selected = min(self.top_k, num_experts)
        acc = [0.0 for _ in range(out_dim)]
        weight = 1.0 / float(max(1, selected))
        for e in range(selected):
            scale = self.scales[e][0]
            mat = self.codes_q4[e]
            for o in range(out_dim):
                row = mat[o]
                dot = 0.0
                for i in range(in_dim):
                    dot += (float(row[i]) * scale) * x[i]
                acc[o] += dot * weight
        return acc


class SyntheticQwen4PHOTONUpcycler:
    def __init__(self, plan: Qwen4UpcyclePlan, *, seed: int = 1352) -> None:
        self.plan: Qwen4UpcyclePlan = plan
        rng = random.Random(seed)
        table_count = plan.table_count
        self.engram_table: FloatTensor3D = [
            [
                [rng.gauss(0.0, 0.05) for _ in range(plan.sub_dim)]
                for _ in range(plan.table_slots)
            ]
            for _ in range(table_count)
        ]
        self.experts: QuantizedExpertBank = QuantizedExpertBank(
            codes_q4=[
                [
                    [rng.randint(-7, 7) for _ in range(plan.hidden_dim)]
                    for _ in range(plan.hidden_dim)
                ]
                for _ in range(plan.num_routed_experts)
            ],
            scales=[[0.02] for _ in range(plan.num_routed_experts)],
            top_k=plan.num_experts_per_tok,
        )
        eng_dim = plan.engram_embedding_dim
        hc_flat = plan.hc_stream_count * plan.hidden_dim
        self.encoder_engram_norm: FloatVector = [1.0 for _ in range(eng_dim)]
        self.encoder_engram_proj: FloatMatrix = [
            [rng.gauss(0.0, 0.05) for _ in range(eng_dim)]
            for _ in range(plan.encoder_embed_dim)
        ]
        self.encoder_engram_gate: FloatVector = [DEFAULT_GATE_INIT for _ in range(plan.encoder_embed_dim)]
        self.decoder_engram_norm: FloatVector = [1.0 for _ in range(eng_dim)]
        self.decoder_engram_proj: FloatMatrix = [
            [rng.gauss(0.0, 0.05) for _ in range(eng_dim)]
            for _ in range(plan.hidden_dim)
        ]
        self.decoder_engram_gate: FloatVector = [DEFAULT_GATE_INIT for _ in range(plan.hidden_dim)]
        self.hc_trunk_proj: FloatMatrix = [
            [rng.gauss(0.0, 0.05) for _ in range(hc_flat)]
            for _ in range(plan.hidden_dim)
        ]
        self._step: int = 0

    def all_parameter_keys(self) -> list[str]:
        return [
            "engram_bridge.engram_table.embedding",
            "engram_bridge.encoder_engram_norm.weight",
            "engram_bridge.encoder_engram_proj.weight",
            "engram_bridge.encoder_engram_gate",
            "engram_bridge.decoder_engram_norm.weight",
            "engram_bridge.decoder_engram_proj.weight",
            "engram_bridge.decoder_engram_gate",
            "engram_bridge.hc_trunk_proj.weight",
            "engram_bridge.trunk_moe.switch_mlp.gate_proj.weight",
            "engram_bridge.trunk_moe.switch_mlp.up_proj.weight",
            "engram_bridge.trunk_moe.switch_mlp.down_proj.weight",
        ]

    def linear_descriptors(self) -> list[LinearDescriptor]:
        eng_dim = self.plan.engram_embedding_dim
        hc_flat = self.plan.hc_stream_count * self.plan.hidden_dim
        return [
            ("levels.0.encoder.layers.0.self_attn.q_proj", self.plan.hidden_dim, self.plan.hidden_dim),
            ("levels.0.decoder.layers.0.mlp.down_proj", self.plan.intermediate_dim, self.plan.hidden_dim),
            ("engram_bridge.encoder_engram_proj", eng_dim, self.plan.encoder_embed_dim),
            ("engram_bridge.decoder_engram_proj", eng_dim, self.plan.hidden_dim),
            ("engram_bridge.hc_trunk_proj", hc_flat, self.plan.hidden_dim),
            ("engram_bridge.trunk_moe.switch_mlp.gate_proj", self.plan.hidden_dim, self.plan.moe_intermediate_dim),
            ("levels.0.encoder.layers.0.input_layernorm", self.plan.hidden_dim, self.plan.hidden_dim),
            ("lm_head", self.plan.hidden_dim, self.plan.vocab_size),
        ]

    def lookup_one_x_engram(
        self,
        tokens: IntMatrix,
        cache: PureEngramStepCache | None = None,
    ) -> FloatTensor3D:
        if not tokens or not tokens[0]:
            return [[] for _ in tokens]
        query_len = len(tokens[0])
        window_tokens, start_pos = cache.append_tokens(tokens) if cache is not None else (tokens, 0)
        indices = hash_ngram_indices_py(
            window_tokens,
            self.plan.ngram_orders,
            self.plan.hash_head_count,
            self.plan.table_slots,
        )
        drop = len(window_tokens[0]) - query_len
        min_positions: list[int] = []
        for order in self.plan.ngram_orders:
            min_positions.extend([order - 1] * self.plan.hash_head_count)
        out: FloatTensor3D = []
        for b in range(len(tokens)):
            seq_vecs: FloatMatrix = []
            for q in range(query_len):
                pos = start_pos + q
                row_idx = indices[b][drop + q]
                flat_vec: FloatVector = []
                for tbl_idx, slot in enumerate(row_idx):
                    if pos >= min_positions[tbl_idx]:
                        flat_vec.extend(self.engram_table[tbl_idx][slot])
                    else:
                        flat_vec.extend([0.0] * self.plan.sub_dim)
                seq_vecs.append(flat_vec)
            out.append(seq_vecs)
        return out

    def _project_branch_step(
        self,
        features: FloatTensor3D,
        norm_w: FloatVector,
        proj_w: FloatMatrix,
        gate: FloatVector,
        target: FloatTensor3D,
    ) -> tuple[float, FloatVector, FloatMatrix, FloatVector]:
        out_dim = len(proj_w)
        in_dim = len(norm_w)
        g_norm: FloatVector = [0.0 for _ in range(in_dim)]
        g_proj: FloatMatrix = [[0.0 for _ in range(in_dim)] for _ in range(out_dim)]
        g_gate: FloatVector = [0.0 for _ in range(out_dim)]
        total_sq = 0.0
        count = 0
        for b, seq in enumerate(features):
            for t, feat in enumerate(seq):
                normed, inv_rms = _rms_norm_vec(feat, norm_w, self.plan.rms_norm_eps)
                tgt = target[b][t]
                for o in range(out_dim):
                    row = proj_w[o]
                    mapped = sum(row[i] * normed[i] for i in range(in_dim))
                    pred = mapped * gate[o]
                    err = pred - tgt[o]
                    total_sq += err * err
                    count += 1
                    g_gate[o] += err * mapped
                    d_mapped = err * gate[o]
                    for i in range(in_dim):
                        g_proj[o][i] += d_mapped * normed[i]
                        g_norm[i] += d_mapped * row[i] * (feat[i] * inv_rms)
        scale = 2.0 / float(max(1, count))
        return (
            total_sq / float(max(1, count)),
            [v * scale for v in g_norm],
            [[v * scale for v in row] for row in g_proj],
            [v * scale for v in g_gate],
        )

    def _trunk_step(
        self,
        hc_trunk_states: FloatTensor4D,
        target_trunk: FloatTensor3D,
    ) -> tuple[float, FloatMatrix]:
        out_dim = len(self.hc_trunk_proj)
        in_dim = len(self.hc_trunk_proj[0])
        g_proj: FloatMatrix = [[0.0 for _ in range(in_dim)] for _ in range(out_dim)]
        total_sq = 0.0
        count = 0
        for b, seq in enumerate(hc_trunk_states):
            for t, streams in enumerate(seq):
                flat: FloatVector = []
                for stream in streams:
                    flat.extend(stream)
                tgt = target_trunk[b][t]
                projected = [
                    sum(self.hc_trunk_proj[o][i] * flat[i] for i in range(in_dim))
                    for o in range(out_dim)
                ]
                expert_res = self.experts.forward_vec(projected)
                for o in range(out_dim):
                    err = (projected[o] + expert_res[o]) - tgt[o]
                    total_sq += err * err
                    count += 1
                    for i in range(in_dim):
                        g_proj[o][i] += err * flat[i]
        scale = 2.0 / float(max(1, count))
        return total_sq / float(max(1, count)), [[v * scale for v in row] for row in g_proj]

    def train_step(
        self,
        tokens: IntMatrix,
        hc_trunk_states: FloatTensor4D,
        target_enc: FloatTensor3D,
        target_dec: FloatTensor3D,
        target_trunk: FloatTensor3D,
        *,
        lr: float = 0.05,
    ) -> UpcycleStepMetrics:
        before_experts = _copy_int_tensor_3d(self.experts.codes_q4)
        before_scales = _copy_matrix(self.experts.scales)
        before_engram = _copy_tensor_3d(self.engram_table)

        features = self.lookup_one_x_engram(tokens)
        enc_loss, g_enc_norm, g_enc_proj, g_enc_gate = self._project_branch_step(
            features,
            self.encoder_engram_norm,
            self.encoder_engram_proj,
            self.encoder_engram_gate,
            target_enc,
        )
        dec_loss, g_dec_norm, g_dec_proj, g_dec_gate = self._project_branch_step(
            features,
            self.decoder_engram_norm,
            self.decoder_engram_proj,
            self.decoder_engram_gate,
            target_dec,
        )
        trunk_loss, g_trunk = self._trunk_step(hc_trunk_states, target_trunk)
        total_loss = enc_loss + dec_loss + trunk_loss

        grad_sq = 0.0
        for vec, grad in (
            (self.encoder_engram_norm, g_enc_norm),
            (self.encoder_engram_gate, g_enc_gate),
            (self.decoder_engram_norm, g_dec_norm),
            (self.decoder_engram_gate, g_dec_gate),
        ):
            for idx, g_val in enumerate(grad):
                grad_sq += g_val * g_val
                vec[idx] -= lr * g_val
        for mat, grad_mat in (
            (self.encoder_engram_proj, g_enc_proj),
            (self.decoder_engram_proj, g_dec_proj),
            (self.hc_trunk_proj, g_trunk),
        ):
            for o, row in enumerate(mat):
                g_row = grad_mat[o]
                for i, g_val in enumerate(g_row):
                    grad_sq += g_val * g_val
                    row[i] -= lr * g_val

        self._step += 1
        grad_norm = math.sqrt(grad_sq)
        finite = math.isfinite(total_loss) and math.isfinite(grad_norm)
        return {
            "step": self._step,
            "loss": total_loss,
            "encoder_loss": enc_loss,
            "decoder_loss": dec_loss,
            "trunk_loss": trunk_loss,
            "finite": finite,
            "expert_grad_tensors": 0,
            "engram_table_grad_tensors": 0,
            "trainable_grad_tensors": 7,
            "trainable_grad_norm": grad_norm,
            "expert_weights_unchanged": (
                self.experts.codes_q4 == before_experts and self.experts.scales == before_scales
            ),
            "engram_table_unchanged": self.engram_table == before_engram,
        }


def run_torch_engram_upcycle_step(
    plan: Qwen4UpcyclePlan,
    recipe: GPUTrainingRecipe,
) -> UpcycleStepMetrics:
    if not HAS_TORCH or not HAS_ENGRAM_BRIDGE:
        raise RuntimeError("PyTorch and engram_ple_bridge (with numpy) are required for Colab GPU execution.")
    import torch
    import torch.nn as nn

    spec = engram_bridge.PHOTONEngramSpec(
        ngram_orders=plan.ngram_orders,
        hash_head_count=plan.hash_head_count,
        table_slots=plan.table_slots,
        sub_dim=plan.sub_dim,
        frozen_at_one_x=plan.frozen_at_one_x,
        attach_to_encoder=plan.attach_to_encoder,
        attach_to_local_decoder=plan.attach_to_local_decoder,
    ).validate()
    ple = engram_bridge.PHOTONEngramPLEPyTorch(
        spec,
        photon_encoder_dim=plan.encoder_embed_dim,
        photon_hidden_dim=plan.hidden_dim,
        rms_norm_eps=plan.rms_norm_eps,
        gate_init=DEFAULT_GATE_INIT,
    )
    hc_flat = plan.hc_stream_count * plan.hidden_dim
    hc_trunk_proj = nn.Linear(hc_flat, plan.hidden_dim, bias=False)
    routed_expert_weight = nn.Parameter(
        torch.randint(-7, 8, (plan.num_routed_experts, plan.hidden_dim), dtype=torch.int8),
        requires_grad=False,
    )
    if recipe.use_fp8_dynamic:
        turbo_ops.apply_student_fp8_dynamic(
            ple,
            skip_substrings=fp8_skip_substrings(),
            granularity=recipe.fp8_granularity,
            dry_run=not torch.cuda.is_available(),
            verbose=False,
        )
    before_engram = ple.engram_table.embedding.detach().clone()
    before_expert = routed_expert_weight.detach().clone()
    tokens = torch.randint(0, max(2, plan.vocab_size), (1, 8), dtype=torch.long)
    hc_in = torch.randn(1, 1, hc_flat)
    out = ple(tokens)
    trunk_out = hc_trunk_proj(hc_in)
    enc_loss = (out.encoder_states.float() ** 2).mean() if out.encoder_states is not None else trunk_out.new_zeros(())
    dec_loss = (out.decoder_states.float() ** 2).mean() if out.decoder_states is not None else trunk_out.new_zeros(())
    trunk_loss = (trunk_out.float() ** 2).mean()
    total = enc_loss + dec_loss + trunk_loss
    total.backward()
    trainable_params = [p for p in list(ple.parameters()) + [hc_trunk_proj.weight] if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=recipe.lr)
    optimizer.step()
    engram_grad_count = 0 if ple.engram_table.embedding.grad is None else 1
    expert_grad_count = 0 if routed_expert_weight.grad is None else 1
    grad_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in trainable_params if p.grad is not None)
    return {
        "step": 1,
        "loss": float(total.detach().item()),
        "encoder_loss": float(enc_loss.detach().item()),
        "decoder_loss": float(dec_loss.detach().item()),
        "trunk_loss": float(trunk_loss.detach().item()),
        "finite": bool(torch.isfinite(total).item()),
        "expert_grad_tensors": expert_grad_count,
        "engram_table_grad_tensors": engram_grad_count,
        "trainable_grad_tensors": sum(1 for p in trainable_params if p.grad is not None),
        "trainable_grad_norm": math.sqrt(grad_sq),
        "expert_weights_unchanged": bool(torch.equal(routed_expert_weight, before_expert)),
        "engram_table_unchanged": bool(torch.equal(ple.engram_table.embedding, before_engram)),
    }


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _reject_non_finite_json(token: str) -> float:
    raise ValueError(f"Refusing non-finite JSON constant: {token!r}")


def _parse_json_object_strict(raw: bytes, context: str) -> dict[str, object]:
    try:
        parsed: object = json.loads(raw.decode("utf-8"), parse_constant=_reject_non_finite_json)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {context}: {exc}") from exc
    if not isinstance(parsed, dict) or not all(isinstance(k, str) for k in parsed.keys()):
        raise ValueError(f"Expected JSON object with string keys in {context}")
    return {str(k): v for k, v in parsed.items()}


def _open_dir_strict(path: Path) -> int:
    raw = str(path)
    if not raw or "\x00" in raw:
        raise ValueError(f"Invalid directory path: {path!r}")
    resolved_input = path if path.is_absolute() else (Path.cwd() / path)
    parts = [p for p in resolved_input.parts if p != "/"]
    for part in parts:
        if part in ("", ".", ".."):
            raise ValueError(f"Refusing traversal component {part!r} in {path!r}")
    cur_fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for idx, part in enumerate(parts):
            try:
                if idx == 0:
                    next_fd, _ = safe_io._open_root_step(cur_fd, part)
                else:
                    next_fd = safe_io._open_dir_nofollow(part, dir_fd=cur_fd)
            except FileNotFoundError as exc:
                raise ValueError(f"Directory does not exist: {path}") from exc
            except OSError as exc:
                raise ValueError(f"Refusing symlink or non-directory component {part!r} in {path}") from exc
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def _validate_relative_shard_name(name: str) -> str:
    if not name or "\x00" in name or "\\" in name or name.startswith("/"):
        raise ValueError(f"Refusing unsafe shard path in index: {name!r}")
    if not name.endswith(".safetensors"):
        raise ValueError(f"Shard filename must end with .safetensors: {name!r}")
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Refusing traversal component in shard path: {name!r}")
    return name


def _open_regular_file_nofollow(root_fd: int, rel_path: str) -> tuple[int, int]:
    if not rel_path or "\x00" in rel_path or "\\" in rel_path or rel_path.startswith("/"):
        raise ValueError(f"Refusing unsafe relative file path: {rel_path!r}")
    parts = rel_path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Refusing traversal component in relative path: {rel_path!r}")
    dir_fd = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            try:
                next_fd = safe_io._open_dir_nofollow(part, dir_fd=dir_fd)
            except FileNotFoundError as exc:
                raise ValueError(f"Missing directory component {part!r} for {rel_path!r}") from exc
            except OSError as exc:
                raise ValueError(f"Refusing symlink or non-directory component {part!r} for {rel_path!r}") from exc
            os.close(dir_fd)
            dir_fd = next_fd
        try:
            file_fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
        except FileNotFoundError as exc:
            raise ValueError(f"Missing required file: {rel_path}") from exc
        except OSError as exc:
            raise ValueError(f"Refusing symlink or unreadable file: {rel_path}") from exc
        try:
            st = os.fstat(file_fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"Refusing non-regular file: {rel_path}")
            return file_fd, int(st.st_size)
        except Exception:
            os.close(file_fd)
            raise
    finally:
        os.close(dir_fd)


def _read_exact(fd: int, count: int, context: str) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        piece = os.read(fd, remaining)
        if not piece:
            raise ValueError(f"Unexpected EOF reading {context}")
        chunks.append(piece)
        remaining -= len(piece)
    return b"".join(chunks)


def _read_regular_file_nofollow(root_fd: int, rel_path: str, *, max_bytes: int = 256 * 1024 * 1024) -> bytes:
    file_fd, file_size = _open_regular_file_nofollow(root_fd, rel_path)
    try:
        if file_size > max_bytes:
            raise ValueError(f"File {rel_path!r} exceeds size limit ({file_size} > {max_bytes})")
        return _read_exact(file_fd, file_size, rel_path)
    finally:
        os.close(file_fd)


def _dir_has_entry(root_fd: int, name: str) -> bool:
    try:
        os.lstat(name, dir_fd=root_fd)
        return True
    except FileNotFoundError:
        return False


def _safe_atomic_write_bytes(path: Path, payload: bytes) -> Path:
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
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        tmp_fd = os.open(tmp_name, flags, file_mode, dir_fd=dir_fd)
        created_tmp = True
        try:
            os.fchmod(tmp_fd, file_mode)
        except Exception:
            os.close(tmp_fd)
            raise
        with os.fdopen(tmp_fd, "wb") as handle:
            handle.write(payload)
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


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _opt_int(obj: dict[str, object], keys: tuple[str, ...], *, default: int | None = None) -> int:
    for key in keys:
        if key in obj and obj[key] is not None:
            val = obj[key]
            if not _is_strict_int(val):
                raise ValueError(f"Expected integer for config key {key!r}")
            assert isinstance(val, int)
            return val
    if default is not None:
        return default
    raise ValueError(f"Missing required integer config key (one of {keys})")


def _opt_float(obj: dict[str, object], keys: tuple[str, ...], *, default: float | None = None) -> float:
    for key in keys:
        if key in obj and obj[key] is not None:
            val = obj[key]
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Expected finite number for config key {key!r}")
            out = float(val)
            if not math.isfinite(out):
                raise ValueError(f"Config key {key!r} must be finite")
            return out
    if default is not None:
        return default
    raise ValueError(f"Missing required float config key (one of {keys})")


def _opt_bool(obj: dict[str, object], keys: tuple[str, ...], *, default: bool) -> bool:
    for key in keys:
        if key in obj and obj[key] is not None:
            val = obj[key]
            if not isinstance(val, bool):
                raise ValueError(f"Expected boolean for config key {key!r}")
            return val
    return default


def _opt_int_tuple(obj: dict[str, object], key: str, *, default: tuple[int, ...]) -> tuple[int, ...]:
    if key not in obj or obj[key] is None:
        return default
    raw = obj[key]
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Expected non-empty integer list for config key {key!r}")
    out: list[int] = []
    for item in raw:
        if not _is_strict_int(item):
            raise ValueError(f"Expected integer entry in config key {key!r}")
        assert isinstance(item, int)
        out.append(item)
    return tuple(out)


def _require_str(obj: dict[str, object], key: str, context: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val:
        raise ValueError(f"Missing or invalid string key {key!r} in {context}")
    return val


def _narrow_safetensors_dtype(raw_dtype: object, tensor_name: str) -> SafetensorsDType:
    if raw_dtype == "BOOL":
        return "BOOL"
    if raw_dtype == "U8":
        return "U8"
    if raw_dtype == "I8":
        return "I8"
    if raw_dtype == "U16":
        return "U16"
    if raw_dtype == "I16":
        return "I16"
    if raw_dtype == "F16":
        return "F16"
    if raw_dtype == "BF16":
        return "BF16"
    if raw_dtype == "U32":
        return "U32"
    if raw_dtype == "I32":
        return "I32"
    if raw_dtype == "F32":
        return "F32"
    if raw_dtype == "U64":
        return "U64"
    if raw_dtype == "I64":
        return "I64"
    if raw_dtype == "F64":
        return "F64"
    raise ValueError(f"Unsupported safetensors dtype {raw_dtype!r} for tensor {tensor_name!r}")


def _parse_safetensors_header(
    fd: int,
    file_size: int,
    shard_name: str,
) -> tuple[dict[str, SafetensorsHeaderEntry], int]:
    if file_size < 8:
        raise ValueError(f"Corrupt safetensors shard {shard_name!r}: file smaller than 8 bytes")
    os.lseek(fd, 0, os.SEEK_SET)
    (header_len,) = struct.unpack("<Q", _read_exact(fd, 8, f"{shard_name} header length"))
    if header_len == 0 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(f"Corrupt safetensors shard {shard_name!r}: invalid header length {header_len}")
    data_base = 8 + header_len
    if data_base > file_size:
        raise ValueError(f"Corrupt safetensors shard {shard_name!r}: header exceeds file size")
    header_raw = _read_exact(fd, header_len, f"{shard_name} header")
    header_obj = _parse_json_object_strict(header_raw, f"safetensors header {shard_name}")
    data_len = file_size - data_base
    entries: dict[str, SafetensorsHeaderEntry] = {}
    spans: list[tuple[int, int, str]] = []
    for name, value in header_obj.items():
        if name == "__metadata__":
            if not isinstance(value, dict) or not all(
                isinstance(mk, str) and isinstance(mv, str) for mk, mv in value.items()
            ):
                raise ValueError(f"Invalid __metadata__ in shard {shard_name!r}")
            continue
        if not name:
            raise ValueError(f"Empty tensor name in shard {shard_name!r}")
        if not isinstance(value, dict):
            raise ValueError(f"Invalid tensor entry for {name!r} in shard {shard_name!r}")
        dtype = _narrow_safetensors_dtype(value.get("dtype"), name)
        raw_shape = value.get("shape")
        if not isinstance(raw_shape, list):
            raise ValueError(f"Invalid shape for tensor {name!r} in shard {shard_name!r}")
        shape_list: list[int] = []
        for dim in raw_shape:
            if not _is_strict_int(dim) or int(dim) < 0:
                raise ValueError(f"Invalid shape dimension for tensor {name!r} in shard {shard_name!r}")
            assert isinstance(dim, int)
            shape_list.append(dim)
        raw_offsets = value.get("data_offsets")
        if (
            not isinstance(raw_offsets, list)
            or len(raw_offsets) != 2
            or not _is_strict_int(raw_offsets[0])
            or not _is_strict_int(raw_offsets[1])
        ):
            raise ValueError(f"Invalid data_offsets for tensor {name!r} in shard {shard_name!r}")
        start = int(raw_offsets[0])
        end = int(raw_offsets[1])
        if start < 0 or end < start or end > data_len:
            raise ValueError(f"Out-of-bounds data_offsets for tensor {name!r} in shard {shard_name!r}")
        elem_count = math.prod(shape_list) if shape_list else 1
        expected_bytes = elem_count * SAFETENSORS_DTYPE_BYTES[dtype]
        if (end - start) != expected_bytes:
            raise ValueError(
                f"Tensor byte count mismatch for {name!r} in {shard_name!r}: expected {expected_bytes}, got {end - start}"
            )
        entries[name] = SafetensorsHeaderEntry(dtype=dtype, shape=tuple(shape_list), start=start, end=end)
        spans.append((start, end, name))
    spans.sort()
    prev_end = 0
    for start, end, name in spans:
        if start < prev_end:
            raise ValueError(f"Overlapping tensor data offsets for {name!r} in shard {shard_name!r}")
        prev_end = end
    return entries, data_base


def _assert_raw_tensor_finite(dtype: SafetensorsDType, raw: bytes, name: str) -> None:
    if dtype == "F32":
        for (val,) in struct.iter_unpack("<f", raw):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite F32 value in donor tensor {name!r}")
    elif dtype == "F64":
        for (val,) in struct.iter_unpack("<d", raw):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite F64 value in donor tensor {name!r}")
    elif dtype == "F16":
        for (val,) in struct.iter_unpack("<e", raw):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite F16 value in donor tensor {name!r}")
    elif dtype == "BF16":
        for (bits,) in struct.iter_unpack("<H", raw):
            if (bits & 0x7F80) == 0x7F80:
                raise ValueError(f"Non-finite BF16 value in donor tensor {name!r}")


def _decode_float_raw(dtype: SafetensorsDType, raw: bytes) -> FloatVector:
    if dtype == "F32":
        return [float(val) for (val,) in struct.iter_unpack("<f", raw)]
    if dtype == "F64":
        return [float(val) for (val,) in struct.iter_unpack("<d", raw)]
    if dtype == "F16":
        return [float(val) for (val,) in struct.iter_unpack("<e", raw)]
    if dtype == "BF16":
        out: FloatVector = []
        for (bits,) in struct.iter_unpack("<H", raw):
            (val,) = struct.unpack("<f", struct.pack("<I", bits << 16))
            out.append(float(val))
        return out
    raise ValueError(f"Cannot decode non-float dtype {dtype!r} as float vector")


def _encode_f32_raw(values: Sequence[float], name: str) -> bytes:
    for val in values:
        if not math.isfinite(val) or abs(val) > 3.4028234663852886e38:
            raise ValueError(f"Refusing to export non-finite or FP32-overflowing value in tensor {name!r}")
    try:
        return struct.pack(f"<{len(values)}f", *values)
    except OverflowError as exc:
        raise ValueError(f"Tensor {name!r} overflows float32 range") from exc


def _flatten_matrix(mat: FloatMatrix) -> FloatVector:
    flat: FloatVector = []
    for row in mat:
        flat.extend(row)
    return flat


def _flatten_tensor_3d(tensor: FloatTensor3D) -> FloatVector:
    flat: FloatVector = []
    for mat in tensor:
        for row in mat:
            flat.extend(row)
    return flat


def _build_safetensors_bytes(
    tensors: dict[str, RawTensorRecord],
    metadata: dict[str, str],
) -> bytes:
    header: dict[str, object] = {"__metadata__": metadata}
    chunks: list[bytes] = []
    cursor = 0
    for name in sorted(tensors.keys()):
        rec = tensors[name]
        end = cursor + len(rec.raw)
        header[name] = {
            "dtype": rec.dtype,
            "shape": list(rec.shape),
            "data_offsets": [cursor, end],
        }
        chunks.append(rec.raw)
        cursor = end
    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad
    return struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)


def build_plan_from_donor_config(raw_config: dict[str, object]) -> tuple[str, Qwen4UpcyclePlan]:
    donor_model_type = _require_str(raw_config, "model_type", "donor config.json")
    vocab_size = _opt_int(raw_config, ("vocab_size",))
    hidden_dim = _opt_int(raw_config, ("hidden_dim", "hidden_size"))
    intermediate_dim = _opt_int(
        raw_config,
        ("intermediate_dim", "intermediate_size"),
        default=hidden_dim * 2,
    )
    num_layers = _opt_int(raw_config, ("num_layers", "num_hidden_layers"))
    num_heads = _opt_int(raw_config, ("num_heads", "num_attention_heads"))
    num_kv_heads = _opt_int(raw_config, ("num_kv_heads", "num_key_value_heads"), default=num_heads)
    head_dim = _opt_int(raw_config, ("head_dim",), default=max(2, hidden_dim // max(1, num_heads)))
    rms_norm_eps = _opt_float(raw_config, ("rms_norm_eps",), default=1e-6)
    rope_theta = _opt_float(raw_config, ("rope_theta",), default=1_000_000.0)
    max_pos = _opt_int(raw_config, ("max_position_embeddings",), default=32_768)
    tie_word_embeddings = _opt_bool(raw_config, ("tie_word_embeddings",), default=False)
    num_routed_experts = _opt_int(raw_config, ("num_routed_experts", "num_experts"), default=4)
    num_experts_per_tok = _opt_int(raw_config, ("num_experts_per_tok",), default=min(2, num_routed_experts))
    moe_inter = _opt_int(
        raw_config,
        ("moe_intermediate_dim", "moe_intermediate_size"),
        default=max(1, hidden_dim),
    )
    shared_inter = _opt_int(
        raw_config,
        ("shared_expert_intermediate_dim", "shared_expert_intermediate_size"),
        default=0,
    )
    hc_streams = _opt_int(raw_config, ("hc_stream_count",), default=2)
    gdn_ratio = _opt_int(raw_config, ("gdn_to_qsa_ratio",), default=3)
    raw_bits = _opt_int(raw_config, ("routed_expert_bits",), default=4)
    if raw_bits not in (3, 4):
        raise ValueError(f"Unsupported routed_expert_bits {raw_bits}; expected 3 or 4")
    routed_bits: ExpertBitWidth = 3 if raw_bits == 3 else 4
    levels = _opt_int(raw_config, ("levels",), default=2)
    chunk_factors = _opt_int_tuple(
        raw_config,
        "chunk_factors",
        default=tuple(4 for _ in range(levels)),
    )
    conditioning_lengths = _opt_int_tuple(
        raw_config,
        "conditioning_lengths",
        default=tuple(2 for _ in range(levels)),
    )
    raw_engram_obj = raw_config.get("engram_spec")
    if raw_engram_obj is None:
        raw_engram_obj = raw_config.get("engram")
    engram_dict: dict[str, object] = {}
    if raw_engram_obj is not None:
        if not isinstance(raw_engram_obj, dict) or not all(isinstance(k, str) for k in raw_engram_obj.keys()):
            raise ValueError("donor config engram_spec must be a JSON object")
        engram_dict = {str(k): v for k, v in raw_engram_obj.items()}
    ngram_orders = _opt_int_tuple(engram_dict, "ngram_orders", default=(2, 3))
    hash_head_count = _opt_int(engram_dict, ("hash_head_count",), default=2)
    table_slots = _opt_int(engram_dict, ("table_slots",), default=32)
    sub_dim = _opt_int(engram_dict, ("sub_dim",), default=4)
    frozen_at_one_x = _opt_bool(engram_dict, ("frozen_at_one_x", "frozen_at_1x"), default=True)
    attach_to_encoder = _opt_bool(engram_dict, ("attach_to_encoder",), default=True)
    attach_to_local_decoder = _opt_bool(engram_dict, ("attach_to_local_decoder",), default=True)
    plan = Qwen4UpcyclePlan(
        vocab_size=vocab_size,
        levels=levels,
        chunk_factors=chunk_factors,
        conditioning_lengths=conditioning_lengths,
        hidden_dim=hidden_dim,
        intermediate_dim=intermediate_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=rms_norm_eps,
        rope_theta=rope_theta,
        max_position_embeddings=max_pos,
        tie_word_embeddings=tie_word_embeddings,
        hc_stream_count=hc_streams,
        gdn_to_qsa_ratio=gdn_ratio,
        num_routed_experts=num_routed_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_dim=moe_inter,
        shared_expert_intermediate_dim=shared_inter,
        routed_expert_bits=routed_bits,
        ngram_orders=ngram_orders,
        hash_head_count=hash_head_count,
        table_slots=table_slots,
        sub_dim=sub_dim,
        frozen_at_one_x=frozen_at_one_x,
        attach_to_encoder=attach_to_encoder,
        attach_to_local_decoder=attach_to_local_decoder,
    )
    build_qwen4_photon_config(plan)
    return donor_model_type, plan


def _resolve_donor_shard_plan(root_fd: int) -> dict[str, set[str] | None]:
    if _dir_has_entry(root_fd, "model.safetensors.index.json"):
        raw_index = _read_regular_file_nofollow(root_fd, "model.safetensors.index.json")
        index_obj = _parse_json_object_strict(raw_index, "model.safetensors.index.json")
        weight_map_obj = index_obj.get("weight_map")
        if not isinstance(weight_map_obj, dict) or not weight_map_obj:
            raise ValueError("Invalid or empty weight_map in model.safetensors.index.json")
        by_shard: dict[str, set[str] | None] = {}
        seen_keys: set[str] = set()
        for tensor_name, shard_val in weight_map_obj.items():
            if not isinstance(tensor_name, str) or not tensor_name:
                raise ValueError("Invalid tensor name in model.safetensors.index.json weight_map")
            if not isinstance(shard_val, str):
                raise ValueError(f"Invalid shard value for {tensor_name!r} in weight_map")
            shard_rel = _validate_relative_shard_name(shard_val)
            if tensor_name in seen_keys:
                raise ValueError(f"Duplicate tensor {tensor_name!r} in weight_map")
            seen_keys.add(tensor_name)
            bucket = by_shard.get(shard_rel)
            if bucket is None:
                by_shard[shard_rel] = {tensor_name}
            else:
                bucket.add(tensor_name)
        return dict(sorted(by_shard.items()))
    if _dir_has_entry(root_fd, "model.safetensors"):
        return {"model.safetensors": None}
    raise ValueError("Donor directory must contain model.safetensors.index.json or model.safetensors")


def _load_donor_streamed(donor_dir: Path) -> DonorLoadResult:
    root_fd = _open_dir_strict(donor_dir)
    try:
        raw_cfg_bytes = _read_regular_file_nofollow(root_fd, "config.json")
        raw_cfg = _parse_json_object_strict(raw_cfg_bytes, "donor config.json")
        donor_model_type, plan = build_plan_from_donor_config(raw_cfg)
        shard_plan = _resolve_donor_shard_plan(root_fd)

        frozen_experts: dict[str, RawTensorRecord] = {}
        frozen_engram: dict[str, RawTensorRecord] = {}
        embed_rows: dict[int, FloatVector] = {}
        fallback_features: FloatVector = []
        descriptors: list[LinearDescriptor] = []
        shard_digests: list[ExportedFileDigestJSON] = []
        seen_tensors: set[str] = set()
        tensors_read = 0

        for shard_rel, expected_names in shard_plan.items():
            shard_fd, shard_size = _open_regular_file_nofollow(root_fd, shard_rel)
            try:
                entries, data_base = _parse_safetensors_header(shard_fd, shard_size, shard_rel)
                if expected_names is not None:
                    missing = sorted(expected_names - set(entries.keys()))
                    if missing:
                        raise ValueError(f"Shard {shard_rel!r} missing indexed tensors: {missing}")
                hasher = hashlib.sha256()
                os.lseek(shard_fd, 0, os.SEEK_SET)
                remaining = shard_size
                while remaining > 0:
                    chunk = os.read(shard_fd, min(remaining, 1024 * 1024))
                    if not chunk:
                        raise ValueError(f"Unexpected EOF hashing shard {shard_rel!r}")
                    hasher.update(chunk)
                    remaining -= len(chunk)
                shard_digests.append(
                    {
                        "filename": shard_rel,
                        "sha256": hasher.hexdigest(),
                        "byte_count": shard_size,
                    }
                )
                names_to_read = sorted(expected_names) if expected_names is not None else sorted(entries.keys())
                for name in names_to_read:
                    if name in seen_tensors:
                        raise ValueError(f"Duplicate donor tensor {name!r} across shards")
                    seen_tensors.add(name)
                    entry = entries[name]
                    os.lseek(shard_fd, data_base + entry.start, os.SEEK_SET)
                    raw = _read_exact(shard_fd, entry.end - entry.start, f"{shard_rel}:{name}")
                    _assert_raw_tensor_finite(entry.dtype, raw, name)
                    tensors_read += 1
                    if len(entry.shape) == 2:
                        descriptors.append((name, entry.shape[1], entry.shape[0]))
                    rec = RawTensorRecord(
                        name=name,
                        dtype=entry.dtype,
                        shape=entry.shape,
                        raw=raw,
                        source_shard=shard_rel,
                    )
                    if is_frozen_engram_key(name):
                        frozen_engram[name] = rec
                    elif is_frozen_expert_key(name):
                        frozen_experts[name] = rec
                    elif (
                        name.endswith("embed_tokens.weight")
                        and entry.dtype in ("F32", "F16", "BF16", "F64")
                        and len(entry.shape) == 2
                    ):
                        if entry.shape != (plan.vocab_size, plan.hidden_dim):
                            raise ValueError(
                                f"Donor embedding shape mismatch for {name!r}: expected "
                                f"({plan.vocab_size}, {plan.hidden_dim}), got {entry.shape}"
                            )
                        flat = _decode_float_raw(entry.dtype, raw)
                        for tok in range(plan.vocab_size):
                            start_i = tok * plan.hidden_dim
                            embed_rows[tok] = flat[start_i : start_i + plan.hidden_dim]
                    elif not fallback_features and entry.dtype in ("F32", "F16", "BF16", "F64") and raw:
                        decoded = _decode_float_raw(entry.dtype, raw)
                        if decoded:
                            fallback_features = [
                                decoded[i % len(decoded)] for i in range(plan.hidden_dim)
                            ]
            finally:
                os.close(shard_fd)

        if not fallback_features:
            if embed_rows:
                fallback_features = list(next(iter(embed_rows.values())))
            else:
                fallback_features = [0.0 for _ in range(plan.hidden_dim)]
        return DonorLoadResult(
            donor_model_type=donor_model_type,
            plan=plan,
            frozen_experts=frozen_experts,
            frozen_engram=frozen_engram,
            embed_rows=embed_rows,
            fallback_features=fallback_features,
            linear_descriptors=descriptors,
            shard_digests=shard_digests,
            tensors_read=tensors_read,
        )
    finally:
        os.close(root_fd)


def _load_corpus_tokens(corpus_jsonl: Path | None, vocab_size: int, seed: int) -> IntMatrix:
    if corpus_jsonl is None:
        rng = random.Random(seed)
        seq_len = 8
        return [[rng.randrange(max(1, vocab_size)) for _ in range(seq_len)]]
    parent_fd = _open_dir_strict(corpus_jsonl.parent)
    try:
        raw = _read_regular_file_nofollow(parent_fd, corpus_jsonl.name)
    finally:
        os.close(parent_fd)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Invalid UTF-8 in corpus file {corpus_jsonl}") from exc
    sequences: IntMatrix = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        obj = _parse_json_object_strict(stripped.encode("utf-8"), f"{corpus_jsonl}:{line_no}")
        raw_ids = obj.get("input_ids") if "input_ids" in obj else obj.get("tokens")
        if not isinstance(raw_ids, list) or not raw_ids:
            raise ValueError(f"Expected non-empty input_ids/tokens list at {corpus_jsonl}:{line_no}")
        seq: list[int] = []
        for item in raw_ids:
            if not _is_strict_int(item):
                raise ValueError(f"Non-integer token id at {corpus_jsonl}:{line_no}")
            assert isinstance(item, int)
            if item < 0 or item >= vocab_size:
                raise ValueError(f"Token id {item} out of vocab range [0, {vocab_size}) at {corpus_jsonl}:{line_no}")
            seq.append(item)
        sequences.append(seq)
    if not sequences:
        raise ValueError(f"Corpus file {corpus_jsonl} contained no token sequences")
    return sequences


def _token_embedding_vec(tok: int, donor: DonorLoadResult) -> FloatVector:
    if tok in donor.embed_rows:
        return donor.embed_rows[tok]
    hidden = donor.plan.hidden_dim
    base = donor.fallback_features
    phase = float((tok % 31) + 1) * 0.05
    return [base[i] + math.sin(phase * float(i + 1)) * 0.1 for i in range(hidden)]


def _build_donor_targets(
    tokens: IntMatrix,
    donor: DonorLoadResult,
) -> tuple[FloatTensor4D, FloatTensor3D, FloatTensor3D, FloatTensor3D]:
    plan = donor.plan
    enc_dim = plan.encoder_embed_dim
    hidden_dim = plan.hidden_dim
    streams = plan.hc_stream_count
    hc_states: FloatTensor4D = []
    tgt_enc: FloatTensor3D = []
    tgt_dec: FloatTensor3D = []
    tgt_trunk: FloatTensor3D = []
    for row in tokens:
        seq_hc: FloatTensor3D = []
        seq_enc: FloatMatrix = []
        seq_dec: FloatMatrix = []
        seq_trunk: FloatMatrix = []
        last_idx = len(row) - 1
        for t, tok in enumerate(row):
            emb = _token_embedding_vec(tok, donor)
            next_emb = _token_embedding_vec(row[min(t + 1, last_idx)], donor)
            seq_enc.append([emb[i % hidden_dim] for i in range(enc_dim)])
            seq_dec.append(list(next_emb))
            seq_trunk.append([(emb[i] + next_emb[i]) * 0.5 for i in range(hidden_dim)])
            stream_rows: FloatMatrix = []
            for s in range(streams):
                scale = 1.0 if s == 0 else (0.5 / float(s + 1))
                stream_rows.append([emb[(i + s) % hidden_dim] * scale for i in range(hidden_dim)])
            seq_hc.append(stream_rows)
        hc_states.append(seq_hc)
        tgt_enc.append(seq_enc)
        tgt_dec.append(seq_dec)
        tgt_trunk.append(seq_trunk)
    return hc_states, tgt_enc, tgt_dec, tgt_trunk


def _decode_donor_engram_table(
    frozen_engram: dict[str, RawTensorRecord],
    plan: Qwen4UpcyclePlan,
    rng: random.Random,
) -> FloatTensor3D:
    donor_key = "engram_bridge.engram_table.embedding"
    expected_shape = (plan.table_count, plan.table_slots, plan.sub_dim)
    if donor_key in frozen_engram:
        rec = frozen_engram[donor_key]
        if rec.shape != expected_shape:
            raise ValueError(
                f"Donor engram table shape mismatch: expected {expected_shape}, got {rec.shape}"
            )
        if rec.dtype in ("F32", "F16", "BF16", "F64"):
            flat = _decode_float_raw(rec.dtype, rec.raw)
            out: FloatTensor3D = []
            cursor = 0
            for _ in range(plan.table_count):
                tbl: FloatMatrix = []
                for _ in range(plan.table_slots):
                    tbl.append(flat[cursor : cursor + plan.sub_dim])
                    cursor += plan.sub_dim
                out.append(tbl)
            return out
    return [
        [
            [rng.gauss(0.0, 0.02) for _ in range(plan.sub_dim)]
            for _ in range(plan.table_slots)
        ]
        for _ in range(plan.table_count)
    ]


class RealQwen4PHOTONUpcycler:
    def __init__(self, donor: DonorLoadResult, *, seed: int = DEFAULT_REAL_SEED) -> None:
        self.plan: Qwen4UpcyclePlan = donor.plan
        self.frozen_engram: dict[str, RawTensorRecord] = dict(donor.frozen_engram)
        rng = random.Random(seed)
        self.engram_table: FloatTensor3D = _decode_donor_engram_table(donor.frozen_engram, self.plan, rng)
        eng_dim = self.plan.engram_embedding_dim
        hc_flat = self.plan.hc_stream_count * self.plan.hidden_dim

        self.encoder_engram_norm: FloatVector = [1.0 for _ in range(eng_dim)]
        self.encoder_engram_proj: FloatMatrix = [
            [rng.gauss(0.0, 0.05) for _ in range(eng_dim)]
            for _ in range(self.plan.encoder_embed_dim)
        ]
        self.encoder_engram_gate: FloatVector = [
            DEFAULT_GATE_INIT for _ in range(self.plan.encoder_embed_dim)
        ]
        self.decoder_engram_norm: FloatVector = [1.0 for _ in range(eng_dim)]
        self.decoder_engram_proj: FloatMatrix = [
            [rng.gauss(0.0, 0.05) for _ in range(eng_dim)]
            for _ in range(self.plan.hidden_dim)
        ]
        self.decoder_engram_gate: FloatVector = [
            DEFAULT_GATE_INIT for _ in range(self.plan.hidden_dim)
        ]
        self.hc_trunk_norm: FloatVector = [1.0 for _ in range(hc_flat)]
        self.hc_trunk_proj: FloatMatrix = [
            [rng.gauss(0.0, 0.05) for _ in range(hc_flat)]
            for _ in range(self.plan.hidden_dim)
        ]
        self._adam_m_vec: dict[str, FloatVector] = {}
        self._adam_v_vec: dict[str, FloatVector] = {}
        self._adam_m_mat: dict[str, FloatMatrix] = {}
        self._adam_v_mat: dict[str, FloatMatrix] = {}
        self._step: int = 0

    def trainable_vectors(self) -> list[tuple[str, FloatVector]]:
        items: list[tuple[str, FloatVector]] = []
        if self.plan.attach_to_encoder:
            items.append(("engram_bridge.encoder_engram_norm.weight", self.encoder_engram_norm))
            items.append(("engram_bridge.encoder_engram_gate", self.encoder_engram_gate))
        if self.plan.attach_to_local_decoder:
            items.append(("engram_bridge.decoder_engram_norm.weight", self.decoder_engram_norm))
            items.append(("engram_bridge.decoder_engram_gate", self.decoder_engram_gate))
        items.append(("engram_bridge.hc_trunk_norm.weight", self.hc_trunk_norm))
        return items

    def trainable_matrices(self) -> list[tuple[str, FloatMatrix]]:
        items: list[tuple[str, FloatMatrix]] = []
        if self.plan.attach_to_encoder:
            items.append(("engram_bridge.encoder_engram_proj.weight", self.encoder_engram_proj))
        if self.plan.attach_to_local_decoder:
            items.append(("engram_bridge.decoder_engram_proj.weight", self.decoder_engram_proj))
        items.append(("engram_bridge.hc_trunk_proj.weight", self.hc_trunk_proj))
        return items

    def lookup_one_x_engram(self, tokens: IntMatrix) -> FloatTensor3D:
        if not tokens or not tokens[0]:
            return [[] for _ in tokens]
        indices = hash_ngram_indices_py(
            tokens,
            self.plan.ngram_orders,
            self.plan.hash_head_count,
            self.plan.table_slots,
        )
        min_positions: list[int] = []
        for order in self.plan.ngram_orders:
            min_positions.extend([order - 1] * self.plan.hash_head_count)
        out: FloatTensor3D = []
        for b, row in enumerate(tokens):
            seq_vecs: FloatMatrix = []
            for t in range(len(row)):
                flat_vec: FloatVector = []
                for tbl_idx, slot in enumerate(indices[b][t]):
                    if t >= min_positions[tbl_idx]:
                        flat_vec.extend(self.engram_table[tbl_idx][slot])
                    else:
                        flat_vec.extend([0.0] * self.plan.sub_dim)
                seq_vecs.append(flat_vec)
            out.append(seq_vecs)
        return out

    def _branch_step(
        self,
        features: FloatTensor3D,
        norm_w: FloatVector,
        proj_w: FloatMatrix,
        gate: FloatVector,
        target: FloatTensor3D,
    ) -> tuple[float, FloatVector, FloatMatrix, FloatVector]:
        out_dim = len(proj_w)
        in_dim = len(norm_w)
        g_norm: FloatVector = [0.0 for _ in range(in_dim)]
        g_proj: FloatMatrix = [[0.0 for _ in range(in_dim)] for _ in range(out_dim)]
        g_gate: FloatVector = [0.0 for _ in range(out_dim)]
        total_sq = 0.0
        count = 0
        for b, seq in enumerate(features):
            for t, feat in enumerate(seq):
                normed, inv_rms = _rms_norm_vec(feat, norm_w, self.plan.rms_norm_eps)
                tgt = target[b][t]
                for o in range(out_dim):
                    row = proj_w[o]
                    mapped = sum(row[i] * normed[i] for i in range(in_dim))
                    err = mapped * gate[o] - tgt[o]
                    total_sq += err * err
                    count += 1
                    g_gate[o] += err * mapped
                    d_mapped = err * gate[o]
                    for i in range(in_dim):
                        g_proj[o][i] += d_mapped * normed[i]
                        g_norm[i] += d_mapped * row[i] * (feat[i] * inv_rms)
        scale = 2.0 / float(max(1, count))
        return (
            total_sq / float(max(1, count)),
            [v * scale for v in g_norm],
            [[v * scale for v in row] for row in g_proj],
            [v * scale for v in g_gate],
        )

    def _trunk_step(
        self,
        hc_trunk_states: FloatTensor4D,
        target_trunk: FloatTensor3D,
    ) -> tuple[float, FloatVector, FloatMatrix]:
        out_dim = len(self.hc_trunk_proj)
        in_dim = len(self.hc_trunk_norm)
        g_norm: FloatVector = [0.0 for _ in range(in_dim)]
        g_proj: FloatMatrix = [[0.0 for _ in range(in_dim)] for _ in range(out_dim)]
        total_sq = 0.0
        count = 0
        for b, seq in enumerate(hc_trunk_states):
            for t, streams in enumerate(seq):
                flat: FloatVector = []
                for stream in streams:
                    flat.extend(stream)
                normed, inv_rms = _rms_norm_vec(flat, self.hc_trunk_norm, self.plan.rms_norm_eps)
                tgt = target_trunk[b][t]
                for o in range(out_dim):
                    row = self.hc_trunk_proj[o]
                    pred = sum(row[i] * normed[i] for i in range(in_dim))
                    err = pred - tgt[o]
                    total_sq += err * err
                    count += 1
                    for i in range(in_dim):
                        g_proj[o][i] += err * normed[i]
                        g_norm[i] += err * row[i] * (flat[i] * inv_rms)
        scale = 2.0 / float(max(1, count))
        return (
            total_sq / float(max(1, count)),
            [v * scale for v in g_norm],
            [[v * scale for v in row] for row in g_proj],
        )

    def _adam_update_vec(self, key: str, vec: FloatVector, grad: FloatVector, lr: float) -> float:
        m = self._adam_m_vec.setdefault(key, [0.0 for _ in vec])
        v = self._adam_v_vec.setdefault(key, [0.0 for _ in vec])
        bc1 = 1.0 - (ADAM_BETA1 ** self._step)
        bc2 = 1.0 - (ADAM_BETA2 ** self._step)
        grad_sq = 0.0
        for i, g_val in enumerate(grad):
            if not math.isfinite(g_val):
                raise ValueError(f"Non-finite gradient in {key}[{i}]")
            grad_sq += g_val * g_val
            m[i] = ADAM_BETA1 * m[i] + (1.0 - ADAM_BETA1) * g_val
            v[i] = ADAM_BETA2 * v[i] + (1.0 - ADAM_BETA2) * g_val * g_val
            m_hat = m[i] / bc1
            v_hat = v[i] / bc2
            vec[i] -= lr * m_hat / (math.sqrt(v_hat) + ADAM_EPS)
            if not math.isfinite(vec[i]):
                raise ValueError(f"Non-finite parameter in {key}[{i}]")
        return grad_sq

    def _adam_update_mat(self, key: str, mat: FloatMatrix, grad: FloatMatrix, lr: float) -> float:
        m = self._adam_m_mat.setdefault(key, [[0.0 for _ in row] for row in mat])
        v = self._adam_v_mat.setdefault(key, [[0.0 for _ in row] for row in mat])
        bc1 = 1.0 - (ADAM_BETA1 ** self._step)
        bc2 = 1.0 - (ADAM_BETA2 ** self._step)
        grad_sq = 0.0
        for o, row in enumerate(mat):
            g_row = grad[o]
            m_row = m[o]
            v_row = v[o]
            for i, g_val in enumerate(g_row):
                if not math.isfinite(g_val):
                    raise ValueError(f"Non-finite gradient in {key}[{o}][{i}]")
                grad_sq += g_val * g_val
                m_row[i] = ADAM_BETA1 * m_row[i] + (1.0 - ADAM_BETA1) * g_val
                v_row[i] = ADAM_BETA2 * v_row[i] + (1.0 - ADAM_BETA2) * g_val * g_val
                m_hat = m_row[i] / bc1
                v_hat = v_row[i] / bc2
                row[i] -= lr * m_hat / (math.sqrt(v_hat) + ADAM_EPS)
                if not math.isfinite(row[i]):
                    raise ValueError(f"Non-finite parameter in {key}[{o}][{i}]")
        return grad_sq

    def train_step(
        self,
        tokens: IntMatrix,
        hc_trunk_states: FloatTensor4D,
        target_enc: FloatTensor3D,
        target_dec: FloatTensor3D,
        target_trunk: FloatTensor3D,
        *,
        lr: float = DEFAULT_REAL_LR,
    ) -> UpcycleStepMetrics:
        before_engram = _copy_tensor_3d(self.engram_table)
        features = self.lookup_one_x_engram(tokens)
        vec_grads: dict[str, FloatVector] = {}
        mat_grads: dict[str, FloatMatrix] = {}
        enc_loss = 0.0
        dec_loss = 0.0
        if self.plan.attach_to_encoder:
            enc_loss, g_en, g_ep, g_eg = self._branch_step(
                features,
                self.encoder_engram_norm,
                self.encoder_engram_proj,
                self.encoder_engram_gate,
                target_enc,
            )
            vec_grads["engram_bridge.encoder_engram_norm.weight"] = g_en
            vec_grads["engram_bridge.encoder_engram_gate"] = g_eg
            mat_grads["engram_bridge.encoder_engram_proj.weight"] = g_ep
        if self.plan.attach_to_local_decoder:
            dec_loss, g_dn, g_dp, g_dg = self._branch_step(
                features,
                self.decoder_engram_norm,
                self.decoder_engram_proj,
                self.decoder_engram_gate,
                target_dec,
            )
            vec_grads["engram_bridge.decoder_engram_norm.weight"] = g_dn
            vec_grads["engram_bridge.decoder_engram_gate"] = g_dg
            mat_grads["engram_bridge.decoder_engram_proj.weight"] = g_dp
        trunk_loss, g_tn, g_tp = self._trunk_step(hc_trunk_states, target_trunk)
        vec_grads["engram_bridge.hc_trunk_norm.weight"] = g_tn
        mat_grads["engram_bridge.hc_trunk_proj.weight"] = g_tp
        total_loss = enc_loss + dec_loss + trunk_loss
        if not math.isfinite(total_loss):
            raise ValueError(f"Non-finite loss at step {self._step + 1}: {total_loss}")
        self._step += 1
        grad_sq = 0.0
        for key, vec in self.trainable_vectors():
            grad_sq += self._adam_update_vec(key, vec, vec_grads[key], lr)
        for key, mat in self.trainable_matrices():
            grad_sq += self._adam_update_mat(key, mat, mat_grads[key], lr)
        grad_norm = math.sqrt(grad_sq)
        if not math.isfinite(grad_norm):
            raise ValueError(f"Non-finite gradient norm at step {self._step}")
        return {
            "step": self._step,
            "loss": total_loss,
            "encoder_loss": enc_loss,
            "decoder_loss": dec_loss,
            "trunk_loss": trunk_loss,
            "finite": True,
            "expert_grad_tensors": 0,
            "engram_table_grad_tensors": 0,
            "trainable_grad_tensors": len(vec_grads) + len(mat_grads),
            "trainable_grad_norm": grad_norm,
            "expert_weights_unchanged": True,
            "engram_table_unchanged": self.engram_table == before_engram,
        }

    def export_tensors(self) -> dict[str, RawTensorRecord]:
        exported: dict[str, RawTensorRecord] = {}
        tbl_key = "engram_bridge.engram_table.embedding"
        if tbl_key in self.frozen_engram and self.plan.frozen_at_one_x:
            exported[tbl_key] = self.frozen_engram[tbl_key]
        else:
            exported[tbl_key] = RawTensorRecord(
                name=tbl_key,
                dtype="F32",
                shape=(self.plan.table_count, self.plan.table_slots, self.plan.sub_dim),
                raw=_encode_f32_raw(_flatten_tensor_3d(self.engram_table), tbl_key),
                source_shard="generated",
            )
        for name, rec in self.frozen_engram.items():
            if name not in exported:
                exported[name] = rec
        if self.plan.attach_to_encoder:
            k_norm = "engram_bridge.encoder_engram_norm.weight"
            k_proj = "engram_bridge.encoder_engram_proj.weight"
            k_gate = "engram_bridge.encoder_engram_gate"
            exported[k_norm] = RawTensorRecord(
                k_norm, "F32", (len(self.encoder_engram_norm),), _encode_f32_raw(self.encoder_engram_norm, k_norm), "trained"
            )
            exported[k_proj] = RawTensorRecord(
                k_proj,
                "F32",
                (len(self.encoder_engram_proj), len(self.encoder_engram_proj[0])),
                _encode_f32_raw(_flatten_matrix(self.encoder_engram_proj), k_proj),
                "trained",
            )
            exported[k_gate] = RawTensorRecord(
                k_gate, "F32", (1, 1, len(self.encoder_engram_gate)), _encode_f32_raw(self.encoder_engram_gate, k_gate), "trained"
            )
        if self.plan.attach_to_local_decoder:
            k_norm = "engram_bridge.decoder_engram_norm.weight"
            k_proj = "engram_bridge.decoder_engram_proj.weight"
            k_gate = "engram_bridge.decoder_engram_gate"
            exported[k_norm] = RawTensorRecord(
                k_norm, "F32", (len(self.decoder_engram_norm),), _encode_f32_raw(self.decoder_engram_norm, k_norm), "trained"
            )
            exported[k_proj] = RawTensorRecord(
                k_proj,
                "F32",
                (len(self.decoder_engram_proj), len(self.decoder_engram_proj[0])),
                _encode_f32_raw(_flatten_matrix(self.decoder_engram_proj), k_proj),
                "trained",
            )
            exported[k_gate] = RawTensorRecord(
                k_gate, "F32", (1, 1, len(self.decoder_engram_gate)), _encode_f32_raw(self.decoder_engram_gate, k_gate), "trained"
            )
        k_tn = "engram_bridge.hc_trunk_norm.weight"
        k_tp = "engram_bridge.hc_trunk_proj.weight"
        exported[k_tn] = RawTensorRecord(
            k_tn, "F32", (len(self.hc_trunk_norm),), _encode_f32_raw(self.hc_trunk_norm, k_tn), "trained"
        )
        exported[k_tp] = RawTensorRecord(
            k_tp,
            "F32",
            (len(self.hc_trunk_proj), len(self.hc_trunk_proj[0])),
            _encode_f32_raw(_flatten_matrix(self.hc_trunk_proj), k_tp),
            "trained",
        )
        return exported


def run_real_qwen4_upcycle(
    donor_dir: Path,
    output_dir: Path,
    *,
    gpu: GPUKind = "H100",
    corpus_jsonl: Path | None = None,
    steps: int = DEFAULT_REAL_STEPS,
    seed: int = DEFAULT_REAL_SEED,
    lr: float = DEFAULT_REAL_LR,
) -> RealUpcycleArtifactSummary:
    if steps < 1:
        raise ValueError("--steps must be >= 1")
    if not math.isfinite(lr) or lr <= 0.0:
        raise ValueError("learning rate must be finite and > 0")
    donor = _load_donor_streamed(donor_dir)
    if not donor.frozen_experts:
        raise ValueError(f"Donor directory {donor_dir} contained no MoE expert tensors to freeze")
    recipe = select_gpu_recipe(gpu)
    config = build_qwen4_photon_config(donor.plan)
    bridge_spec = build_qwen4_bridge_spec(donor.plan)
    tokens = _load_corpus_tokens(corpus_jsonl, donor.plan.vocab_size, seed)
    hc_states, tgt_enc, tgt_dec, tgt_trunk = _build_donor_targets(tokens, donor)

    upcycler = RealQwen4PHOTONUpcycler(donor, seed=seed)
    initial_trainable = {
        name: rec.raw
        for name, rec in upcycler.export_tensors().items()
        if not is_frozen_parameter_key(
            name,
            freeze_routed_experts=True,
            freeze_engram=donor.plan.frozen_at_one_x,
        )
    }
    step_metrics: list[UpcycleStepMetrics] = [
        upcycler.train_step(tokens, hc_states, tgt_enc, tgt_dec, tgt_trunk, lr=lr)
        for _ in range(steps)
    ]

    all_tensors: dict[str, RawTensorRecord] = dict(upcycler.export_tensors())
    for name, rec in donor.frozen_experts.items():
        if name in all_tensors:
            raise ValueError(f"Export key collision on frozen expert tensor {name!r}")
        all_tensors[name] = rec

    updated_keys = sorted(
        name for name, before_raw in initial_trainable.items() if all_tensors[name].raw != before_raw
    )
    partition = partition_qwen4_upcycle_parameters(
        list(all_tensors.keys()),
        freeze_routed_experts=True,
        freeze_engram=donor.plan.frozen_at_one_x,
    )
    if partition["expert_trainable_count"] != 0 or partition["engram_table_trainable_count"] != 0:
        raise ValueError("Internal invariant violated: frozen expert or engram table marked trainable")

    config_path = export_qwen4_photon_config(output_dir, config)
    config_bytes = _read_file_for_digest(output_dir, "config.json")
    metadata: dict[str, str] = {
        "format": "mlx",
        "architecture": "photon",
        "execution_mode": "real",
        "source_model_type": donor.donor_model_type,
    }
    weights_bytes = _build_safetensors_bytes(all_tensors, metadata)
    weights_path = _safe_atomic_write_bytes(output_dir / "model.safetensors", weights_bytes)

    tensor_entries: list[TensorExportEntryJSON] = []
    for name in sorted(all_tensors.keys()):
        rec = all_tensors[name]
        frozen = is_frozen_parameter_key(
            name,
            freeze_routed_experts=True,
            freeze_engram=donor.plan.frozen_at_one_x,
        )
        tensor_entries.append(
            {
                "name": name,
                "dtype": rec.dtype,
                "shape": list(rec.shape),
                "byte_count": len(rec.raw),
                "sha256": _sha256_hex(rec.raw),
                "frozen": frozen,
                "source_shard": rec.source_shard,
            }
        )

    files_digest: dict[str, ExportedFileDigestJSON] = {
        "config.json": {
            "filename": "config.json",
            "sha256": _sha256_hex(config_bytes),
            "byte_count": len(config_bytes),
        },
        "model.safetensors": {
            "filename": "model.safetensors",
            "sha256": _sha256_hex(weights_bytes),
            "byte_count": len(weights_bytes),
        },
    }
    manifest: RealUpcycleManifestJSON = {
        "execution_mode": "real",
        "synthetic": False,
        "donor_model_type": donor.donor_model_type,
        "gpu": recipe.gpu,
        "optimizer": recipe.optimizer,
        "seed": seed,
        "steps": steps,
        "files": files_digest,
        "donor_shards": donor.shard_digests,
        "frozen_expert_count": len(partition["frozen_expert_keys"]),
        "frozen_engram_count": len(partition["frozen_engram_keys"]),
        "trainable_tensor_count": len(partition["trainable_keys"]),
        "tensors": tensor_entries,
        "config_schema": "PHOTONConfiguration+PHOTONEngramSpec",
        "bridge_spec": bridge_spec,
        "step_metrics": step_metrics,
    }
    manifest_path = safe_io.safe_atomic_write_json(output_dir / "manifest.json", manifest, sort_keys=True)

    linear_desc = list(donor.linear_descriptors)
    for name, rec in all_tensors.items():
        if name not in donor.frozen_experts and len(rec.shape) == 2:
            linear_desc.append((name, rec.shape[1], rec.shape[0]))
    return {
        "execution_mode": "real",
        "synthetic": False,
        "gpu": recipe.gpu,
        "optimizer": recipe.optimizer,
        "use_fp8_dynamic": recipe.use_fp8_dynamic,
        "tokens_per_step": recipe.tokens_per_step,
        "seed": seed,
        "steps": steps,
        "donor_dir": str(donor_dir),
        "config_path": str(config_path),
        "weights_path": str(weights_path),
        "manifest_path": str(manifest_path),
        "frozen_expert_keys": partition["frozen_expert_keys"],
        "frozen_engram_keys": partition["frozen_engram_keys"],
        "trainable_keys": partition["trainable_keys"],
        "updated_keys": updated_keys,
        "donor_shards_read": len(donor.shard_digests),
        "donor_tensors_read": donor.tensors_read,
        "step_metrics": step_metrics,
        "partition": partition,
        "fp8_audit": audit_qwen4_fp8_linears(linear_desc),
    }


def _read_file_for_digest(output_dir: Path, filename: str) -> bytes:
    dir_fd = _open_dir_strict(output_dir)
    try:
        return _read_regular_file_nofollow(dir_fd, filename)
    finally:
        os.close(dir_fd)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B 16x Turbo-PHOTON Colab upcycling driver (#1352)")
    parser.add_argument("--gpu", choices=("H100", "A100", "L4"), default="H100")
    parser.add_argument("--export-config", type=Path, default=None)
    parser.add_argument("--donor-dir", type=Path, default=None)
    parser.add_argument("--corpus-jsonl", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=DEFAULT_REAL_STEPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_REAL_SEED)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.donor_dir is not None:
        if args.dry_run or args.synthetic:
            print("error: --donor-dir cannot be combined with --dry-run or --synthetic", file=sys.stderr)
            return 2
        if args.export_config is None:
            print("error: --donor-dir requires --export-config <output_dir>", file=sys.stderr)
            return 2
        try:
            real_summary = run_real_qwen4_upcycle(
                args.donor_dir,
                args.export_config,
                gpu=args.gpu,
                corpus_jsonl=args.corpus_jsonl,
                steps=args.steps,
                seed=args.seed,
            )
        except (ValueError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(real_summary, indent=2, sort_keys=True))
        return 0
    if not args.dry_run and not args.synthetic:
        print(
            "error: full Qwen4 upcycling requires --donor-dir <path> --export-config <dir>, or pass --dry-run or --synthetic",
            file=sys.stderr,
        )
        return 2
    gpu: GPUKind = args.gpu
    recipe = select_gpu_recipe(gpu)
    plan = Qwen4UpcyclePlan()
    config = build_qwen4_photon_config(plan)
    config_path = ""
    if args.export_config is not None:
        config_path = str(export_qwen4_photon_config(args.export_config, config))
    driver = SyntheticQwen4PHOTONUpcycler(
        Qwen4UpcyclePlan(
            vocab_size=64,
            levels=2,
            chunk_factors=(4, 4),
            conditioning_lengths=(2, 2),
            hidden_dim=16,
            intermediate_dim=32,
            num_layers=4,
            num_heads=4,
            num_kv_heads=2,
            head_dim=4,
            hc_stream_count=2,
            num_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_dim=16,
            shared_expert_intermediate_dim=8,
            ngram_orders=(2, 3),
            hash_head_count=2,
            table_slots=32,
            sub_dim=4,
        )
    )
    summary: UpcycleArtifactSummary = {
        "execution_mode": "synthetic_toy",
        "synthetic": True,
        "gpu": recipe.gpu,
        "optimizer": recipe.optimizer,
        "use_fp8_dynamic": recipe.use_fp8_dynamic,
        "tokens_per_step": recipe.tokens_per_step,
        "config_path": config_path,
        "partition": partition_qwen4_upcycle_parameters(driver.all_parameter_keys()),
        "fp8_audit": audit_qwen4_fp8_linears(driver.linear_descriptors()),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
