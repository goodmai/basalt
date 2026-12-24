#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import sys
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
    "router",
    "shared_expert",
)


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
    return any(fragment in key for fragment in QWEN4_EXPERT_FRAGMENTS)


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


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B 16x Turbo-PHOTON Colab upcycling driver (#1352)")
    parser.add_argument("--gpu", choices=("H100", "A100", "L4"), default="H100")
    parser.add_argument("--export-config", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.dry_run and not args.synthetic:
        print(
            "error: full Qwen4 upcycling is not implemented in this toy driver; pass --dry-run or --synthetic",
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
