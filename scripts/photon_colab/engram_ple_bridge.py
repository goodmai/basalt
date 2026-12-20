#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised when torch is absent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False


ENGRAM_SEED: int = 0x9E3779B9
ENGRAM_PRIME: int = 0x01000193
UINT32_MASK: int = 0xFFFFFFFF
INT64_MAX: int = (1 << 63) - 1

SWIFT_ENGRAM_DEFAULT_GATE_INIT: float = 0.1


@dataclass(frozen=True, slots=True)
class PHOTONEngramSpec:
    MAX_NGRAM_ORDER: int = 16
    MAX_HASH_HEADS: int = 64
    MAX_TABLE_SLOTS: int = 16_777_216

    ngram_orders: tuple[int, ...] = (2, 3)
    hash_head_count: int = 8
    table_slots: int = 4096
    sub_dim: int = 64
    frozen_at_one_x: bool = True
    attach_to_encoder: bool = True
    attach_to_local_decoder: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.ngram_orders, tuple):
            object.__setattr__(self, "ngram_orders", tuple(int(o) for o in self.ngram_orders))

    @property
    def table_count(self) -> int:
        return len(self.ngram_orders) * self.hash_head_count

    @property
    def total_embedding_dim(self) -> int:
        return self.table_count * self.sub_dim

    @property
    def max_order(self) -> int:
        return max(self.ngram_orders) if self.ngram_orders else 1

    def validate(self) -> "PHOTONEngramSpec":
        if not self.ngram_orders:
            raise ValueError("photon engram_spec ngram_orders must not be empty")
        if len(set(self.ngram_orders)) != len(self.ngram_orders):
            raise ValueError("photon engram_spec ngram_orders must be unique")
        for order in self.ngram_orders:
            if not (1 <= order <= self.MAX_NGRAM_ORDER):
                raise ValueError(
                    f"photon engram_spec n-gram order ({order}) must be in 1..{self.MAX_NGRAM_ORDER}"
                )
        if not (1 <= self.hash_head_count <= self.MAX_HASH_HEADS):
            raise ValueError(
                f"photon engram_spec hash_head_count ({self.hash_head_count}) must be in 1..{self.MAX_HASH_HEADS}"
            )
        if not (1 <= self.table_slots <= self.MAX_TABLE_SLOTS):
            raise ValueError(
                f"photon engram_spec table_slots ({self.table_slots}) must be in 1..{self.MAX_TABLE_SLOTS}"
            )
        if self.sub_dim <= 0:
            raise ValueError(f"photon engram_spec sub_dim ({self.sub_dim}) must be positive")
        if self.table_count > INT64_MAX or self.total_embedding_dim > INT64_MAX:
            raise ValueError("photon engram_spec total embedding dimension overflows Int")
        return self

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "ngram_orders": list(self.ngram_orders),
            "hash_head_count": int(self.hash_head_count),
            "table_slots": int(self.table_slots),
            "sub_dim": int(self.sub_dim),
            "frozen_at_one_x": bool(self.frozen_at_one_x),
            "attach_to_encoder": bool(self.attach_to_encoder),
            "attach_to_local_decoder": bool(self.attach_to_local_decoder),
        }

    @classmethod
    def from_config_dict(cls, data: Mapping[str, Any]) -> "PHOTONEngramSpec":
        raw_orders = data.get("ngram_orders")
        if raw_orders is None:
            raw_orders = [2, 3]
        if data.get("frozen_at_one_x") is not None:
            frozen = bool(data["frozen_at_one_x"])
        elif data.get("frozen_at_1x") is not None:
            frozen = bool(data["frozen_at_1x"])
        else:
            frozen = True
        return cls(
            ngram_orders=tuple(int(x) for x in raw_orders),
            hash_head_count=int(data["hash_head_count"]) if data.get("hash_head_count") is not None else 8,
            table_slots=int(data["table_slots"]) if data.get("table_slots") is not None else 4096,
            sub_dim=int(data["sub_dim"]) if data.get("sub_dim") is not None else 64,
            frozen_at_one_x=frozen,
            attach_to_encoder=bool(data["attach_to_encoder"]) if data.get("attach_to_encoder") is not None else True,
            attach_to_local_decoder=(
                bool(data["attach_to_local_decoder"]) if data.get("attach_to_local_decoder") is not None else True
            ),
        )


@dataclass(frozen=True, slots=True)
class PHOTONLoopedSpec:
    MIN_LOOPS: int = 1
    MAX_LOOPS: int = 4

    max_loops: int = 4
    early_exit_threshold: float = 0.02
    use_block_attn_res: bool = True
    adaln_rank: int = 32

    def validate(self) -> "PHOTONLoopedSpec":
        if not (self.MIN_LOOPS <= self.max_loops <= self.MAX_LOOPS):
            raise ValueError(f"photon max_loops ({self.max_loops}) must be in 1..4")
        if not math.isfinite(self.early_exit_threshold) or self.early_exit_threshold < 0.0:
            raise ValueError(
                f"photon early_exit_threshold ({self.early_exit_threshold}) must be finite and >= 0"
            )
        if self.adaln_rank < 1:
            raise ValueError(f"photon adaln_rank ({self.adaln_rank}) must be >= 1")
        return self

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "max_loops": int(self.max_loops),
            "early_exit_threshold": float(self.early_exit_threshold),
            "use_block_attn_res": bool(self.use_block_attn_res),
            "adaln_rank": int(self.adaln_rank),
        }

    @classmethod
    def from_config_dict(cls, data: Mapping[str, Any]) -> "PHOTONLoopedSpec":
        return cls(
            max_loops=int(data.get("max_loops", 4)),
            early_exit_threshold=float(data.get("early_exit_threshold", 0.02)),
            use_block_attn_res=bool(data.get("use_block_attn_res", True)),
            adaln_rank=int(data.get("adaln_rank", 32)),
        )


@dataclass(frozen=True, slots=True)
class PVMACaQProtectedBridgeSpec:
    SUPPORTED_QUANTIZED_BITS: tuple[int, ...] = (3, 4)
    SUPPORTED_PROTECTED_BITS: tuple[int, ...] = (8, 16)
    STATIC_PROTECTED_FRAGMENTS: tuple[str, ...] = (
        "embed",
        "lm_head",
        "engram",
        "chunker",
        "converter",
        "start_latent",
        "bos_latent",
        "l0_bridge",
        "l1_bridge",
        "sparse_copy_bypass",
        "gate_alpha",
        "sink_logit",
        "layer_scalar",
        "hc_trunk",
        "router",
        "e_loop",
        "loop_adaln",
        "adaln",
        "loop_gate",
        "stable_stop",
        "block_attn_res",
        "attn_res",
        "attnres",
        "norm",
    )

    routed_expert_bits: int = 3
    trunk_bits: int = 4
    protected_bridge_bits: int = 16
    custom_protected_patterns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.custom_protected_patterns, tuple):
            object.__setattr__(
                self,
                "custom_protected_patterns",
                tuple(str(p) for p in self.custom_protected_patterns),
            )

    def validate(self) -> "PVMACaQProtectedBridgeSpec":
        if self.routed_expert_bits not in self.SUPPORTED_QUANTIZED_BITS:
            raise ValueError(f"pv_macaq routed_expert_bits ({self.routed_expert_bits}) must be 3 or 4")
        if self.trunk_bits not in self.SUPPORTED_QUANTIZED_BITS:
            raise ValueError(f"pv_macaq trunk_bits ({self.trunk_bits}) must be 3 or 4")
        if self.protected_bridge_bits not in self.SUPPORTED_PROTECTED_BITS:
            raise ValueError(f"pv_macaq protected_bridge_bits ({self.protected_bridge_bits}) must be 8 or 16")
        return self

    def is_protected_tensor_key(self, key: str) -> bool:
        lower = key.lower()
        if any(frag in lower for frag in self.STATIC_PROTECTED_FRAGMENTS):
            return True
        if (
            ".mlp.gate." in lower
            or ".moe.gate." in lower
            or lower.endswith(".gate.weight")
            or lower.endswith(".gate.bias")
        ):
            return True
        return any(bool(pat) and pat.lower() in lower for pat in self.custom_protected_patterns)

    def is_routed_expert_tensor_key(self, key: str) -> bool:
        lower = key.lower()
        return ".experts." in lower or ".switch_mlp." in lower

    def bit_width(self, key: str) -> int:
        if self.is_protected_tensor_key(key):
            return self.protected_bridge_bits
        if self.is_routed_expert_tensor_key(key):
            return self.routed_expert_bits
        return self.trunk_bits

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "routed_expert_bits": int(self.routed_expert_bits),
            "trunk_bits": int(self.trunk_bits),
            "protected_bridge_bits": int(self.protected_bridge_bits),
            "custom_protected_patterns": list(self.custom_protected_patterns),
        }

    @classmethod
    def from_config_dict(cls, data: Mapping[str, Any]) -> "PVMACaQProtectedBridgeSpec":
        return cls(
            routed_expert_bits=int(data.get("routed_expert_bits", 3)),
            trunk_bits=int(data.get("trunk_bits", 4)),
            protected_bridge_bits=int(data.get("protected_bridge_bits", 16)),
            custom_protected_patterns=tuple(str(p) for p in data.get("custom_protected_patterns", ())),
        )


def inject_engram_config(config_json: Mapping[str, Any], spec: PHOTONEngramSpec) -> dict[str, Any]:
    spec.validate()
    updated = dict(config_json)
    updated.pop("engram", None)
    updated["engram_spec"] = spec.to_config_dict()
    return updated


def extract_engram_spec(config_json: Mapping[str, Any]) -> PHOTONEngramSpec | None:
    raw = config_json.get("engram_spec")
    if raw is None:
        raw = config_json.get("engram")
    if raw is None:
        return None
    return PHOTONEngramSpec.from_config_dict(raw).validate()


def inject_looped_config(
    config_json: Mapping[str, Any],
    loop_spec: PHOTONLoopedSpec,
    protection_spec: PVMACaQProtectedBridgeSpec | None = None,
) -> dict[str, Any]:
    loop_spec.validate()
    updated = dict(config_json)
    updated["loop_spec"] = loop_spec.to_config_dict()
    if protection_spec is not None:
        protection_spec.validate()
        updated["protection_spec"] = protection_spec.to_config_dict()
    return updated


def extract_looped_specs(
    config_json: Mapping[str, Any],
) -> tuple[PHOTONLoopedSpec, PVMACaQProtectedBridgeSpec]:
    raw_loop = config_json.get("loop_spec")
    loop_spec = (
        PHOTONLoopedSpec.from_config_dict(raw_loop).validate()
        if raw_loop is not None
        else PHOTONLoopedSpec().validate()
    )
    raw_prot = config_json.get("protection_spec")
    prot_spec = (
        PVMACaQProtectedBridgeSpec.from_config_dict(raw_prot).validate()
        if raw_prot is not None
        else PVMACaQProtectedBridgeSpec().validate()
    )
    return loop_spec, prot_spec


def _with_prefix(key: str, prefix: str) -> str:
    clean = prefix.strip(".")
    return f"{clean}.{key}" if clean else key


def expected_engram_weight_schema(
    spec: PHOTONEngramSpec,
    photon_encoder_dim: int,
    photon_hidden_dim: int,
    prefix: str = "",
) -> dict[str, tuple[int, ...]]:
    spec.validate()
    schema: dict[str, tuple[int, ...]] = {
        _with_prefix("engram_table.embedding", prefix): (
            spec.table_count,
            spec.table_slots,
            spec.sub_dim,
        ),
    }
    if spec.attach_to_encoder:
        schema[_with_prefix("encoder_engram_norm.weight", prefix)] = (spec.total_embedding_dim,)
        schema[_with_prefix("encoder_engram_proj.weight", prefix)] = (
            photon_encoder_dim,
            spec.total_embedding_dim,
        )
        schema[_with_prefix("encoder_engram_gate", prefix)] = (1, 1, photon_encoder_dim)
    if spec.attach_to_local_decoder:
        schema[_with_prefix("decoder_engram_norm.weight", prefix)] = (spec.total_embedding_dim,)
        schema[_with_prefix("decoder_engram_proj.weight", prefix)] = (
            photon_hidden_dim,
            spec.total_embedding_dim,
        )
        schema[_with_prefix("decoder_engram_gate", prefix)] = (1, 1, photon_hidden_dim)
    return schema


def expected_looped_weight_schema(
    spec: PHOTONLoopedSpec,
    hidden_dim: int,
    prefix: str = "",
) -> dict[str, tuple[int, ...]]:
    spec.validate()
    schema: dict[str, tuple[int, ...]] = {
        _with_prefix("loop_adaln.e_loop.weight", prefix): (spec.max_loops, hidden_dim),
        _with_prefix("loop_adaln.down_proj.weight", prefix): (spec.adaln_rank, hidden_dim),
        _with_prefix("loop_adaln.up_proj.weight", prefix): (3 * hidden_dim, spec.adaln_rank),
        _with_prefix("loop_adaln.up_proj.bias", prefix): (3 * hidden_dim,),
        _with_prefix("loop_adaln.norm.weight", prefix): (hidden_dim,),
    }
    if spec.use_block_attn_res:
        schema[_with_prefix("block_attn_res.key_norm.weight", prefix)] = (hidden_dim,)
        schema[_with_prefix("block_attn_res.query", prefix)] = (hidden_dim,)
    return schema


def validate_weight_schema(
    weights: Mapping[str, Any],
    expected: Mapping[str, tuple[int, ...]],
) -> None:
    actual_keys = set(weights.keys())
    expected_keys = set(expected.keys())
    missing = sorted(expected_keys - actual_keys)
    extra = sorted(actual_keys - expected_keys)
    if missing or extra:
        raise ValueError(f"Weight key mismatch: missing={missing}, extra={extra}")
    for key, exp_shape in expected.items():
        actual_shape = tuple(int(d) for d in weights[key].shape)
        if actual_shape != exp_shape:
            raise ValueError(f"Shape mismatch for '{key}': expected {exp_shape}, got {actual_shape}")


def hash_ngram_scalar(
    tokens_recent_first: Sequence[int],
    order_idx: int,
    head: int,
    hash_head_count: int,
    table_slots: int,
) -> int:
    seed = (ENGRAM_SEED * (order_idx * hash_head_count + head + 1)) & UINT32_MASK
    acc = seed
    for tok in tokens_recent_first:
        acc = ((acc ^ (int(tok) & UINT32_MASK)) * ENGRAM_PRIME) & UINT32_MASK
    acc = (acc ^ (acc >> 15)) & UINT32_MASK
    return int(acc % max(1, table_slots))


def _shift_right_numpy(u: np.ndarray, offset: int) -> np.ndarray:
    if offset <= 0:
        return u
    seq_len = u.shape[1]
    if offset >= seq_len:
        return np.zeros_like(u)
    out = np.zeros_like(u)
    out[:, offset:] = u[:, : seq_len - offset]
    return out


def hash_ngram_indices_numpy(tokens: np.ndarray | Sequence[Any], spec: PHOTONEngramSpec) -> np.ndarray:
    spec.validate()
    arr = np.asarray(tokens, dtype=np.int64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D token array, got shape {arr.shape}")
    u = (arr & np.int64(UINT32_MASK)).astype(np.uint64)
    prime = np.uint64(ENGRAM_PRIME)
    mask32 = np.uint64(UINT32_MASK)
    slot_mod = np.uint64(max(1, spec.table_slots))
    columns: list[np.ndarray] = []
    for order_idx, order in enumerate(spec.ngram_orders):
        for head in range(spec.hash_head_count):
            seed = np.uint64((ENGRAM_SEED * (order_idx * spec.hash_head_count + head + 1)) & UINT32_MASK)
            acc = np.full(u.shape, seed, dtype=np.uint64)
            for offset in range(order):
                shifted = _shift_right_numpy(u, offset)
                acc = ((acc ^ shifted) * prime) & mask32
            acc = (acc ^ (acc >> np.uint64(15))) & mask32
            columns.append((acc % slot_mod).astype(np.int32))
    return np.stack(columns, axis=-1)


class PHOTONEngramStepCacheNumPy:
    def __init__(self, max_order: int) -> None:
        self.max_order = max(1, int(max_order))
        self.trailing_tokens: np.ndarray | None = None
        self.offset: int = 0

    def copy(self) -> "PHOTONEngramStepCacheNumPy":
        cloned = PHOTONEngramStepCacheNumPy(self.max_order)
        cloned.trailing_tokens = None if self.trailing_tokens is None else self.trailing_tokens.copy()
        cloned.offset = self.offset
        return cloned

    def reset(self) -> None:
        self.trailing_tokens = None
        self.offset = 0

    def append_tokens(self, tokens: np.ndarray | Sequence[Any]) -> tuple[np.ndarray, int]:
        arr = np.asarray(tokens, dtype=np.int64)
        normalized = arr.reshape(1, -1) if arr.ndim == 1 else arr
        start_position = self.offset
        query_len = normalized.shape[1]
        if query_len == 0:
            return normalized, start_position
        context_len = max(0, self.max_order - 1)
        if context_len > 0:
            joined = (
                np.concatenate([self.trailing_tokens, normalized], axis=1)
                if self.trailing_tokens is not None
                else normalized
            )
            keep_start = max(0, joined.shape[1] - context_len)
            self.trailing_tokens = np.ascontiguousarray(joined[:, keep_start:])
        else:
            joined = normalized
            self.trailing_tokens = None
        self.offset += query_len
        return joined, start_position


def _rms_norm_numpy(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    orig_dtype = x.dtype
    x_f32 = x.astype(np.float32)
    denom = np.sqrt(np.mean(x_f32 * x_f32, axis=-1, keepdims=True) + np.float32(eps))
    return ((x_f32 / denom) * weight.astype(np.float32)).astype(orig_dtype)


def _silu_numpy(x: np.ndarray) -> np.ndarray:
    x_f32 = x.astype(np.float32)
    return (x_f32 / (1.0 + np.exp(-x_f32))).astype(x.dtype)


def engram_table_lookup_numpy(
    token_ids: np.ndarray | Sequence[Any],
    embedding: np.ndarray,
    spec: PHOTONEngramSpec,
    cache: PHOTONEngramStepCacheNumPy | None = None,
) -> np.ndarray:
    spec.validate()
    arr = np.asarray(token_ids, dtype=np.int64)
    normalized = arr.reshape(1, -1) if arr.ndim == 1 else arr
    batch_size, query_len = normalized.shape
    if query_len == 0:
        return np.zeros((batch_size, 0, spec.total_embedding_dim), dtype=embedding.dtype)
    window_tokens, start_position = (
        cache.append_tokens(normalized) if cache is not None else (normalized, 0)
    )
    indices = hash_ngram_indices_numpy(window_tokens, spec)
    num_tables = spec.table_count
    slots = spec.table_slots
    sub_dim = spec.sub_dim
    offsets = (np.arange(num_tables, dtype=np.int32) * slots).reshape(1, 1, num_tables)
    flat_indices = (indices + offsets).reshape(-1)
    fetched_all = embedding.reshape(num_tables * slots, sub_dim)[flat_indices].reshape(
        indices.shape[0], indices.shape[1], num_tables, sub_dim
    )
    drop = fetched_all.shape[1] - query_len
    fetched = fetched_all[:, drop:, :, :] if drop > 0 else fetched_all
    pos = np.arange(start_position, start_position + query_len, dtype=np.int32).reshape(1, query_len, 1, 1)
    min_pos_list: list[int] = []
    for order in spec.ngram_orders:
        min_pos_list.extend([order - 1] * spec.hash_head_count)
    min_pos = np.asarray(min_pos_list, dtype=np.int32).reshape(1, 1, num_tables, 1)
    mask = (pos >= min_pos).astype(fetched.dtype)
    return (fetched * mask).reshape(batch_size, query_len, spec.total_embedding_dim)


def project_engram_numpy(
    engram_features: np.ndarray,
    norm_weight: np.ndarray,
    proj_weight: np.ndarray,
    gate: np.ndarray,
    hidden: np.ndarray | None = None,
    rms_norm_eps: float = 1e-6,
) -> np.ndarray:
    normed = _rms_norm_numpy(engram_features, norm_weight, rms_norm_eps)
    mapped = np.matmul(normed, proj_weight.T)
    gated = mapped * gate.astype(mapped.dtype)
    if hidden is None:
        return gated
    return hidden + gated.astype(hidden.dtype)


@dataclass(frozen=True, slots=True)
class LoopedExecutionResult:
    hidden_states: Any
    executed_loops: int
    stopping_residuals: list[float]
    stopped_early: bool


def relative_residual_norm_numpy(
    current: np.ndarray,
    previous: np.ndarray,
    eps: float = 1e-6,
) -> float:
    diff = (current - previous).astype(np.float32)
    curr = current.astype(np.float32)
    diff_norm = float(np.sqrt(np.sum(diff * diff)))
    curr_norm = max(float(np.sqrt(np.sum(curr * curr))), float(eps))
    return diff_norm / curr_norm


def block_attn_res_numpy(
    states: Sequence[np.ndarray],
    key_norm_weight: np.ndarray,
    query: np.ndarray,
    rms_norm_eps: float = 1e-5,
) -> np.ndarray:
    if not states:
        raise ValueError("PHOTONBlockAttnRes requires at least one state tensor")
    if len(states) == 1:
        return states[0]
    values = np.stack(states, axis=-2)
    keys = _rms_norm_numpy(values, key_norm_weight, rms_norm_eps)
    hidden_dim = values.shape[-1]
    q = query.astype(keys.dtype).reshape((1,) * (values.ndim - 1) + (hidden_dim,))
    scale = float(1.0 / math.sqrt(hidden_dim))
    logits = np.sum(keys * q, axis=-1, keepdims=True).astype(np.float32) * scale
    logits = logits - np.max(logits, axis=-2, keepdims=True)
    exp_logits = np.exp(logits)
    weights = (exp_logits / np.sum(exp_logits, axis=-2, keepdims=True)).astype(values.dtype)
    return np.sum(values * weights, axis=-2)


def loop_adaln_gates_numpy(
    weights: Mapping[str, np.ndarray],
    loop_index: int,
    max_loops: int,
    hidden_dim: int,
    dtype: np.dtype[Any],
    prefix: str = "loop_adaln",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clamped = max(0, min(max_loops - 1, int(loop_index)))
    emb = weights[_with_prefix("e_loop.weight", prefix)][clamped : clamped + 1]
    down_w = weights[_with_prefix("down_proj.weight", prefix)]
    up_w = weights[_with_prefix("up_proj.weight", prefix)]
    up_b = weights[_with_prefix("up_proj.bias", prefix)]
    weight_dtype = down_w.dtype if np.issubdtype(down_w.dtype, np.floating) else dtype
    emb_cast = emb if emb.dtype == weight_dtype else emb.astype(weight_dtype)
    hidden = _silu_numpy(np.matmul(emb_cast, down_w.T))
    projected = (np.matmul(hidden, up_w.T) + up_b).reshape(1, 1, 3 * hidden_dim).astype(dtype)
    shift, scale, raw_gate = np.split(projected, 3, axis=-1)
    gate = (0.5 + 0.5 * np.tanh(raw_gate.astype(np.float32))).astype(dtype)
    return shift, scale, gate


def looped_adapter_execute_numpy(
    latents: np.ndarray,
    weights: Mapping[str, np.ndarray],
    spec: PHOTONLoopedSpec,
    trunk_pass: Callable[[np.ndarray, int], np.ndarray],
    rms_norm_eps: float = 1e-5,
    eps: float = 1e-6,
    prefix: str = "",
) -> LoopedExecutionResult:
    spec.validate()
    if not (math.isfinite(eps) and eps > 0.0):
        raise ValueError(f"photon looped trunk eps ({eps}) must be finite and > 0")
    if latents.shape[1] == 0:
        return LoopedExecutionResult(
            hidden_states=latents,
            executed_loops=0,
            stopping_residuals=[],
            stopped_early=False,
        )
    hidden_dim = latents.shape[-1]
    adaln_prefix = _with_prefix("loop_adaln", prefix)
    attn_prefix = _with_prefix("block_attn_res", prefix)
    norm_w = weights[_with_prefix("norm.weight", adaln_prefix)]
    current = latents
    state_history: list[np.ndarray] = [latents]
    residuals: list[float] = []
    stopped_early = False
    for loop_index in range(spec.max_loops):
        if spec.use_block_attn_res:
            block_input = block_attn_res_numpy(
                state_history,
                key_norm_weight=weights[_with_prefix("key_norm.weight", attn_prefix)],
                query=weights[_with_prefix("query", attn_prefix)],
                rms_norm_eps=rms_norm_eps,
            )
        else:
            block_input = current
        shift, scale, gate = loop_adaln_gates_numpy(
            weights=weights,
            loop_index=loop_index,
            max_loops=spec.max_loops,
            hidden_dim=hidden_dim,
            dtype=block_input.dtype,
            prefix=adaln_prefix,
        )
        conditioned = _rms_norm_numpy(block_input, norm_w, rms_norm_eps) * (1.0 + scale) + shift
        next_state = current + gate * trunk_pass(conditioned, loop_index)
        rel_res = relative_residual_norm_numpy(current=next_state, previous=current, eps=eps)
        current = next_state
        state_history.append(next_state)
        residuals.append(rel_res)
        if spec.early_exit_threshold > 0.0 and loop_index + 1 < spec.max_loops:
            if rel_res < spec.early_exit_threshold:
                stopped_early = True
                break
    return LoopedExecutionResult(
        hidden_states=current,
        executed_loops=len(residuals),
        stopping_residuals=residuals,
        stopped_early=stopped_early,
    )


def save_mlx_bridge_checkpoint(
    output_dir: str | Path,
    config_dict: Mapping[str, Any],
    weights: Mapping[str, Any],
    weights_filename: str = "model.safetensors",
) -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    weights_path = out / weights_filename
    config_path.write_text(json.dumps(dict(config_dict), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    first_val = next(iter(weights.values()), None)
    if HAS_TORCH and first_val is not None and isinstance(first_val, torch.Tensor):
        from safetensors.torch import save_file as save_torch_file

        contiguous_weights = {k: v.detach().contiguous().cpu() for k, v in weights.items()}
        save_torch_file(contiguous_weights, str(weights_path))
    else:
        from safetensors.numpy import save_file as save_numpy_file

        np_weights = {k: np.ascontiguousarray(v) for k, v in weights.items()}
        save_numpy_file(np_weights, str(weights_path))
    return config_path, weights_path


def _require_torch() -> None:
    if not HAS_TORCH:
        raise RuntimeError(
            "PyTorch is required for *PyTorch classes; install torch or use the NumPy/schema functions."
        )


@dataclass(frozen=True, slots=True)
class EngramPLEOutput:
    encoder_states: Any
    decoder_states: Any
    one_x_engram_features: Any


if HAS_TORCH:

    def _shift_right_torch(u: torch.Tensor, offset: int) -> torch.Tensor:
        if offset <= 0:
            return u
        seq_len = u.shape[1]
        if offset >= seq_len:
            return torch.zeros_like(u)
        return F.pad(u, (offset, 0), value=0)[:, :seq_len]

    def hash_ngram_indices_torch(tokens: torch.Tensor, spec: PHOTONEngramSpec) -> torch.Tensor:
        spec.validate()
        normalized = tokens.reshape(1, -1) if tokens.ndim == 1 else tokens
        if normalized.ndim != 2:
            raise ValueError(f"Expected 1D or 2D token tensor, got shape {tuple(normalized.shape)}")
        u = normalized.to(torch.int64) & UINT32_MASK
        slot_mod = max(1, spec.table_slots)
        columns: list[torch.Tensor] = []
        for order_idx, order in enumerate(spec.ngram_orders):
            for head in range(spec.hash_head_count):
                seed = (ENGRAM_SEED * (order_idx * spec.hash_head_count + head + 1)) & UINT32_MASK
                acc = torch.full_like(u, seed)
                for offset in range(order):
                    shifted = _shift_right_torch(u, offset)
                    acc = ((acc ^ shifted) * ENGRAM_PRIME) & UINT32_MASK
                acc = (acc ^ (acc >> 15)) & UINT32_MASK
                columns.append((acc % slot_mod).to(torch.int32))
        return torch.stack(columns, dim=-1).detach()

    class PHOTONRMSNormPyTorch(nn.Module):
        def __init__(self, dimensions: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.dimensions = int(dimensions)
            self.eps = float(eps)
            self.weight = nn.Parameter(torch.ones(self.dimensions, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            x_f32 = x.float()
            normed = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (normed * self.weight.float()).to(orig_dtype)

    class PHOTONEngramStepCachePyTorch:
        def __init__(self, max_order: int) -> None:
            self.max_order = max(1, int(max_order))
            self.trailing_tokens: torch.Tensor | None = None
            self.offset: int = 0

        def copy(self) -> "PHOTONEngramStepCachePyTorch":
            cloned = PHOTONEngramStepCachePyTorch(self.max_order)
            cloned.trailing_tokens = None if self.trailing_tokens is None else self.trailing_tokens.clone()
            cloned.offset = self.offset
            return cloned

        def reset(self) -> None:
            self.trailing_tokens = None
            self.offset = 0

        def append_tokens(self, tokens: torch.Tensor) -> tuple[torch.Tensor, int]:
            normalized = tokens.reshape(1, -1) if tokens.ndim == 1 else tokens
            start_position = self.offset
            query_len = normalized.shape[1]
            if query_len == 0:
                return normalized, start_position
            context_len = max(0, self.max_order - 1)
            if context_len > 0:
                joined = (
                    torch.cat([self.trailing_tokens, normalized], dim=1)
                    if self.trailing_tokens is not None
                    else normalized
                )
                keep_start = max(0, joined.shape[1] - context_len)
                self.trailing_tokens = joined[:, keep_start:].contiguous()
            else:
                joined = normalized
                self.trailing_tokens = None
            self.offset += query_len
            return joined, start_position

    class PHOTONTokenEngramTablePyTorch(nn.Module):
        def __init__(self, spec: PHOTONEngramSpec) -> None:
            super().__init__()
            self.spec = spec.validate()
            table = torch.randn(
                self.spec.table_count,
                self.spec.table_slots,
                self.spec.sub_dim,
                dtype=torch.float32,
            ) * 0.02
            self.embedding = nn.Parameter(table, requires_grad=not self.spec.frozen_at_one_x)

        def hash_indices(self, tokens: torch.Tensor) -> torch.Tensor:
            return hash_ngram_indices_torch(tokens, self.spec)

        def forward(
            self,
            token_ids: torch.Tensor,
            cache: PHOTONEngramStepCachePyTorch | None = None,
        ) -> torch.Tensor:
            normalized = token_ids.reshape(1, -1) if token_ids.ndim == 1 else token_ids
            batch_size, query_len = normalized.shape
            if query_len == 0:
                return torch.zeros(
                    (batch_size, 0, self.spec.total_embedding_dim),
                    dtype=self.embedding.dtype,
                    device=self.embedding.device,
                )
            window_tokens, start_position = (
                cache.append_tokens(normalized) if cache is not None else (normalized, 0)
            )
            indices = self.hash_indices(window_tokens).to(self.embedding.device)
            num_tables = self.spec.table_count
            slots = self.spec.table_slots
            sub_dim = self.spec.sub_dim
            offsets = (
                torch.arange(num_tables, device=indices.device, dtype=torch.int64) * slots
            ).view(1, 1, num_tables)
            flat_indices = (indices.to(torch.int64) + offsets).reshape(-1)
            fetched_all = self.embedding.reshape(num_tables * slots, sub_dim).index_select(
                0, flat_indices
            ).view(indices.shape[0], indices.shape[1], num_tables, sub_dim)
            drop = fetched_all.shape[1] - query_len
            fetched = fetched_all[:, drop:, :, :] if drop > 0 else fetched_all
            pos = torch.arange(
                start_position,
                start_position + query_len,
                device=fetched.device,
                dtype=torch.int64,
            ).view(1, query_len, 1, 1)
            min_pos_list: list[int] = []
            for order in self.spec.ngram_orders:
                min_pos_list.extend([order - 1] * self.spec.hash_head_count)
            min_pos = torch.tensor(min_pos_list, device=fetched.device, dtype=torch.int64).view(
                1, 1, num_tables, 1
            )
            mask = (pos >= min_pos).to(fetched.dtype).detach()
            output = (fetched * mask).reshape(batch_size, query_len, self.spec.total_embedding_dim)
            return output.detach() if self.spec.frozen_at_one_x else output

    class PHOTONEngramPLEPyTorch(nn.Module):
        def __init__(
            self,
            spec: PHOTONEngramSpec,
            photon_encoder_dim: int,
            photon_hidden_dim: int,
            rms_norm_eps: float = 1e-6,
            gate_init: float = 0.0,
        ) -> None:
            super().__init__()
            self.spec = spec.validate()
            self.photon_encoder_dim = int(photon_encoder_dim)
            self.photon_hidden_dim = int(photon_hidden_dim)
            self.rms_norm_eps = float(rms_norm_eps)
            self.gate_init = float(gate_init)

            self.engram_table = PHOTONTokenEngramTablePyTorch(self.spec)

            if self.spec.attach_to_encoder:
                self.encoder_engram_norm: PHOTONRMSNormPyTorch | None = PHOTONRMSNormPyTorch(
                    self.spec.total_embedding_dim, eps=self.rms_norm_eps
                )
                self.encoder_engram_proj: nn.Linear | None = nn.Linear(
                    self.spec.total_embedding_dim, self.photon_encoder_dim, bias=False
                )
                self.encoder_engram_gate: nn.Parameter | None = nn.Parameter(
                    torch.full((1, 1, self.photon_encoder_dim), self.gate_init, dtype=torch.float32)
                )
            else:
                self.encoder_engram_norm = None
                self.encoder_engram_proj = None
                self.register_parameter("encoder_engram_gate", None)

            if self.spec.attach_to_local_decoder:
                self.decoder_engram_norm: PHOTONRMSNormPyTorch | None = PHOTONRMSNormPyTorch(
                    self.spec.total_embedding_dim, eps=self.rms_norm_eps
                )
                self.decoder_engram_proj: nn.Linear | None = nn.Linear(
                    self.spec.total_embedding_dim, self.photon_hidden_dim, bias=False
                )
                self.decoder_engram_gate: nn.Parameter | None = nn.Parameter(
                    torch.full((1, 1, self.photon_hidden_dim), self.gate_init, dtype=torch.float32)
                )
            else:
                self.decoder_engram_norm = None
                self.decoder_engram_proj = None
                self.register_parameter("decoder_engram_gate", None)

        def lookup_one_x_engram(
            self,
            token_ids: torch.Tensor,
            cache: PHOTONEngramStepCachePyTorch | None = None,
        ) -> torch.Tensor:
            return self.engram_table(token_ids, cache=cache)

        def project_encoder_engram(
            self,
            engram_features: torch.Tensor,
            encoder_hidden: torch.Tensor | None = None,
        ) -> torch.Tensor | None:
            if (
                self.encoder_engram_norm is None
                or self.encoder_engram_proj is None
                or self.encoder_engram_gate is None
            ):
                return encoder_hidden
            normed = self.encoder_engram_norm(engram_features).to(self.encoder_engram_proj.weight.dtype)
            mapped = self.encoder_engram_proj(normed)
            gated = mapped * self.encoder_engram_gate.to(mapped.dtype)
            if encoder_hidden is None:
                return gated
            return encoder_hidden + gated.to(encoder_hidden.dtype)

        def project_local_decoder_engram(
            self,
            engram_features: torch.Tensor,
            decoder_hidden: torch.Tensor | None = None,
        ) -> torch.Tensor | None:
            if (
                self.decoder_engram_norm is None
                or self.decoder_engram_proj is None
                or self.decoder_engram_gate is None
            ):
                return decoder_hidden
            normed = self.decoder_engram_norm(engram_features).to(self.decoder_engram_proj.weight.dtype)
            mapped = self.decoder_engram_proj(normed)
            gated = mapped * self.decoder_engram_gate.to(mapped.dtype)
            if decoder_hidden is None:
                return gated
            return decoder_hidden + gated.to(decoder_hidden.dtype)

        def forward(
            self,
            token_ids: torch.Tensor,
            encoder_hidden: torch.Tensor | None = None,
            decoder_hidden: torch.Tensor | None = None,
            cache: PHOTONEngramStepCachePyTorch | None = None,
        ) -> EngramPLEOutput:
            features = self.lookup_one_x_engram(token_ids, cache=cache)
            return EngramPLEOutput(
                encoder_states=self.project_encoder_engram(features, encoder_hidden=encoder_hidden),
                decoder_states=self.project_local_decoder_engram(features, decoder_hidden=decoder_hidden),
                one_x_engram_features=features,
            )

        def trainable_parameter_keys(self, prefix: str = "") -> list[str]:
            return sorted(
                _with_prefix(name, prefix)
                for name, param in self.named_parameters()
                if param.requires_grad
            )

        def to_config_dict(self) -> dict[str, Any]:
            return self.spec.to_config_dict()

        def export_mlx_state_dict(
            self,
            prefix: str = "",
            dtype: torch.dtype | None = None,
        ) -> dict[str, torch.Tensor]:
            out: dict[str, torch.Tensor] = {}
            for name, tensor in self.state_dict().items():
                t = tensor.detach().cpu().contiguous()
                if dtype is not None and t.is_floating_point():
                    t = t.to(dtype)
                out[_with_prefix(name, prefix)] = t
            validate_weight_schema(
                out,
                expected_engram_weight_schema(
                    self.spec,
                    photon_encoder_dim=self.photon_encoder_dim,
                    photon_hidden_dim=self.photon_hidden_dim,
                    prefix=prefix,
                ),
            )
            return out

    class PHOTONLoopAdaLNPyTorch(nn.Module):
        def __init__(
            self,
            hidden_dim: int,
            max_loops: int,
            adaln_rank: int,
            rms_norm_eps: float = 1e-5,
            zero_init_up_proj: bool = True,
        ) -> None:
            super().__init__()
            self.hidden_dim = int(hidden_dim)
            self.max_loops = int(max_loops)
            self.adaln_rank = int(adaln_rank)
            self.eps = float(rms_norm_eps)
            self.e_loop = nn.Embedding(self.max_loops, self.hidden_dim)
            self.down_proj = nn.Linear(self.hidden_dim, self.adaln_rank, bias=False)
            self.up_proj = nn.Linear(self.adaln_rank, 3 * self.hidden_dim, bias=True)
            self.norm = PHOTONRMSNormPyTorch(self.hidden_dim, eps=self.eps)
            if zero_init_up_proj:
                nn.init.zeros_(self.up_proj.weight)
                nn.init.zeros_(self.up_proj.bias)

        def gates(
            self,
            loop_index: int,
            dtype: torch.dtype | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            clamped = max(0, min(self.max_loops - 1, int(loop_index)))
            idx = torch.tensor([clamped], device=self.e_loop.weight.device, dtype=torch.long)
            emb = self.e_loop(idx)
            target_dtype = dtype if dtype is not None else emb.dtype
            weight_dtype = (
                self.down_proj.weight.dtype if self.down_proj.weight.is_floating_point() else target_dtype
            )
            emb_cast = emb if emb.dtype == weight_dtype else emb.to(weight_dtype)
            projected = (
                self.up_proj(F.silu(self.down_proj(emb_cast)))
                .view(1, 1, 3 * self.hidden_dim)
                .to(target_dtype)
            )
            shift, scale, raw_gate = torch.chunk(projected, 3, dim=-1)
            gate = 0.5 + 0.5 * torch.tanh(raw_gate)
            return shift, scale, gate

        def modulate(
            self,
            x: torch.Tensor,
            gates: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ) -> torch.Tensor:
            shift, scale, _ = gates
            return self.norm(x) * (1.0 + scale) + shift

        def forward(self, x: torch.Tensor, loop_index: int) -> torch.Tensor:
            return self.modulate(x, self.gates(loop_index=loop_index, dtype=x.dtype))

    class PHOTONBlockAttnResPyTorch(nn.Module):
        def __init__(self, hidden_dim: int, rms_norm_eps: float = 1e-5) -> None:
            super().__init__()
            self.hidden_dim = int(hidden_dim)
            self.eps = float(rms_norm_eps)
            self.key_norm = PHOTONRMSNormPyTorch(self.hidden_dim, eps=self.eps)
            self.query = nn.Parameter(torch.randn(self.hidden_dim, dtype=torch.float32) * 0.02)

        def forward(self, states: Sequence[torch.Tensor]) -> torch.Tensor:
            if not states:
                raise ValueError("PHOTONBlockAttnRes requires at least one state tensor")
            if len(states) == 1:
                return states[0]
            values = torch.stack(list(states), dim=-2)
            keys = self.key_norm(values)
            q_shape = (1,) * (values.ndim - 1) + (self.hidden_dim,)
            q = self.query.to(keys.dtype).view(q_shape)
            scale = 1.0 / math.sqrt(self.hidden_dim)
            logits = (keys * q).sum(dim=-1, keepdim=True) * scale
            weights = F.softmax(logits.float(), dim=-2).to(values.dtype)
            return (values * weights).sum(dim=-2)

    class PHOTONLoopedAdapterPyTorch(nn.Module):
        def __init__(
            self,
            spec: PHOTONLoopedSpec,
            hidden_dim: int,
            rms_norm_eps: float = 1e-5,
            eps: float = 1e-6,
            zero_init_up_proj: bool = True,
        ) -> None:
            super().__init__()
            self.spec = spec.validate()
            if not (math.isfinite(eps) and eps > 0.0):
                raise ValueError(f"photon looped trunk eps ({eps}) must be finite and > 0")
            self.hidden_dim = int(hidden_dim)
            self.rms_norm_eps = float(rms_norm_eps)
            self.eps = float(eps)
            self.loop_adaln = PHOTONLoopAdaLNPyTorch(
                hidden_dim=self.hidden_dim,
                max_loops=self.spec.max_loops,
                adaln_rank=self.spec.adaln_rank,
                rms_norm_eps=self.rms_norm_eps,
                zero_init_up_proj=zero_init_up_proj,
            )
            self.block_attn_res: PHOTONBlockAttnResPyTorch | None = (
                PHOTONBlockAttnResPyTorch(hidden_dim=self.hidden_dim, rms_norm_eps=self.rms_norm_eps)
                if self.spec.use_block_attn_res
                else None
            )

        @staticmethod
        def relative_residual_norm(
            current: torch.Tensor,
            previous: torch.Tensor,
            eps: float = 1e-6,
        ) -> torch.Tensor:
            diff = (current - previous).float()
            curr = current.float()
            diff_norm = torch.sqrt(torch.sum(diff * diff))
            curr_norm = torch.clamp(torch.sqrt(torch.sum(curr * curr)), min=float(eps))
            return diff_norm / curr_norm

        def execute(
            self,
            latents: torch.Tensor,
            trunk_pass: Callable[[torch.Tensor, int], torch.Tensor],
            allow_early_exit: bool | None = None,
        ) -> LoopedExecutionResult:
            if latents.shape[1] == 0:
                return LoopedExecutionResult(
                    hidden_states=latents,
                    executed_loops=0,
                    stopping_residuals=[],
                    stopped_early=False,
                )
            early_exit = (not self.training) if allow_early_exit is None else bool(allow_early_exit)
            threshold = self.spec.early_exit_threshold
            current = latents
            state_history: list[torch.Tensor] = [latents]
            residuals: list[float] = []
            stopped_early = False
            for loop_index in range(self.spec.max_loops):
                block_input = (
                    self.block_attn_res(state_history)
                    if self.block_attn_res is not None
                    else current
                )
                step_gates = self.loop_adaln.gates(loop_index=loop_index, dtype=block_input.dtype)
                conditioned = self.loop_adaln.modulate(block_input, step_gates)
                next_state = current + step_gates[2] * trunk_pass(conditioned, loop_index)
                rel_res = self.relative_residual_norm(
                    current=next_state, previous=current, eps=self.eps
                )
                current = next_state
                state_history.append(next_state)
                scalar = float(rel_res.detach().item())
                residuals.append(scalar)
                if early_exit and threshold > 0.0 and loop_index + 1 < self.spec.max_loops:
                    if scalar < threshold:
                        stopped_early = True
                        break
            return LoopedExecutionResult(
                hidden_states=current,
                executed_loops=len(residuals),
                stopping_residuals=residuals,
                stopped_early=stopped_early,
            )

        def forward(
            self,
            latents: torch.Tensor,
            trunk_pass: Callable[[torch.Tensor, int], torch.Tensor],
            allow_early_exit: bool | None = None,
        ) -> torch.Tensor:
            return self.execute(latents, trunk_pass, allow_early_exit=allow_early_exit).hidden_states

        def to_config_dict(self) -> dict[str, Any]:
            return self.spec.to_config_dict()

        def export_mlx_state_dict(
            self,
            prefix: str = "",
            dtype: torch.dtype | None = None,
        ) -> dict[str, torch.Tensor]:
            out: dict[str, torch.Tensor] = {}
            for name, tensor in self.state_dict().items():
                t = tensor.detach().cpu().contiguous()
                if dtype is not None and t.is_floating_point():
                    t = t.to(dtype)
                out[_with_prefix(name, prefix)] = t
            validate_weight_schema(
                out,
                expected_looped_weight_schema(
                    self.spec, hidden_dim=self.hidden_dim, prefix=prefix
                ),
            )
            return out

else:

    def hash_ngram_indices_torch(*args: Any, **kwargs: Any) -> Any:
        _require_torch()

    class PHOTONEngramStepCachePyTorch:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class PHOTONTokenEngramTablePyTorch:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class PHOTONEngramPLEPyTorch:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class PHOTONLoopAdaLNPyTorch:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class PHOTONBlockAttnResPyTorch:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()

    class PHOTONLoopedAdapterPyTorch:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()
