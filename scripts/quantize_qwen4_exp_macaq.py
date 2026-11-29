#!/usr/bin/env python3
"""Shard-streamed PV-MACaQ 2/3/4-bit quantization pipeline for Qwen3.8-Flash-Next (qwen4_exp).

Supports:
  - Restartable, shard-streamed conversion (<= 5 GB output shards, progress.json, optional source shard deletion)
  - Routed MoE experts (switch_mlp.{gate,up,down}_proj, or unstacked HF experts.* stacked on the fly):
      PV-MACaQ {2,3,4}-bit affine g64 + per-expert pre_scale + block-64 WHT + clip sweep
      + exact block-Hessian +-1 V-step polish + closed-form least-squares pre_scale refit
  - Dense attention (GDN linear_attn + QSA self_attn), shared experts, hyper-connection projections:
      PV-MACaQ 4-bit affine g64 + 1D pre_scale + block-64 WHT
  - Embeddings & lm_head: 6-bit affine g64 (unrotated)
  - N-gram PLE table (ple.ple_embedding.ngram_embedding.shards.*): 4-bit affine g32 (unrotated, preserves shard layout)
  - Norms (casting FP32 -> BF16), router, GDN A_log/dt_bias/conv1d/in_proj_{a,b}, scalar gates: BF16
  - MTP layer (mtp.*): separate 8-bit affine g64 mtp.safetensors sidecar
  - Exact basalt MACaQNativeLoader config.json manifest + model.safetensors.index.json + manifest.json (SHA-256 + SQNR/MSE)
  - Pure-CPU --standin <out_dir> and --self-test verification mode (numpy + stdlib only)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MACAQ_CONFIG_KEY = "macaq_quantization"
NGRAM_PLE_MARKER = "ple.ple_embedding.ngram_embedding.shards."
HADAMARD_BLOCK_DEFAULT = 64
GROUP_SIZE_DEFAULT = 64
NGRAM_GROUP_SIZE = 32
NGRAM_BITS = 4
EMBED_BITS = 6
EMBED_GROUP_SIZE = 64
DENSE_MACAQ_BITS = 4
MTP_BITS = 8
MTP_GROUP_SIZE = 64
DEFAULT_ALPHA = 0.75
MAX_OUTPUT_SHARD_GB = 5.0
PRE_SCALE_MIN = 1e-4
PRE_SCALE_MAX = 1e4

DTYPE_ITEMSIZE: Dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "U64": 8,
    "I32": 4,
    "U32": 4,
    "I16": 2,
    "U16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

ST_TO_NP: Dict[str, np.dtype] = {
    "F64": np.dtype("<f8"),
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "I8": np.dtype("<i1"),
    "U8": np.dtype("<u1"),
    "BOOL": np.dtype("?"),
}

_UNSTACKED_EXPERT_RE = re.compile(
    r"^(.*?\.(?:mlp|feed_forward))\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$"
)
_STACKED_EXPERT_RE = re.compile(
    r"^(.*?\.(?:mlp|feed_forward)\.(?:switch_mlp|switch_glu)\.(?:gate_proj|up_proj|down_proj))\.weight$"
)
_NGRAM_SHARD_RE = re.compile(r"^(.*?ple\.ple_embedding\.ngram_embedding\.shards\.\d+)\.weight$")

_WHT_CACHE: Dict[int, np.ndarray] = {}


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert float32 array to IEEE-754 BF16 stored in little-endian uint16 (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    nan_bits = (u32 >> np.uint32(16)) | np.uint32(0x0040)
    return np.where(is_nan, nan_bits, rounded).astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert BF16 stored as uint16 back to float32."""
    u32 = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def round_to_bf16(arr: np.ndarray) -> np.ndarray:
    """Round float32 values to exact BF16 representable float32 values."""
    return bf16_u16_to_f32(f32_to_bf16_u16(arr))


def sylvester_hadamard(block_size: int) -> np.ndarray:
    """Return normalized symmetric Sylvester Walsh-Hadamard matrix H_B (H_B^T = H_B, H_B^2 = I)."""
    if block_size in _WHT_CACHE:
        return _WHT_CACHE[block_size]
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"hadamard_block must be a power of 2, got {block_size}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < block_size:
        h = np.block([[h, h], [h, -h]]).astype(np.float32)
    h = np.ascontiguousarray(h / math.sqrt(float(block_size)), dtype=np.float32)
    _WHT_CACHE[block_size] = h
    return h


def wht_blocks(x: np.ndarray, block_size: int) -> np.ndarray:
    """Apply block-diagonal normalized Sylvester WHT along the last dimension via butterfly FWHT."""
    if block_size <= 1:
        return np.asarray(x, dtype=np.float32)
    if (block_size & (block_size - 1)) != 0:
        raise ValueError(f"hadamard_block must be a power of 2, got {block_size}")
    orig_shape = x.shape
    cols = orig_shape[-1]
    if cols % block_size != 0:
        raise ValueError(f"last dim {cols} is not divisible by hadamard_block {block_size}")
    y = np.asarray(x, dtype=np.float32).reshape(-1, block_size).copy()
    step = 1
    while step < block_size:
        view = y.reshape(-1, block_size // (2 * step), 2, step)
        a = view[:, :, 0, :].copy()
        b = view[:, :, 1, :]
        view[:, :, 0, :] = a + b
        view[:, :, 1, :] = a - b
        step *= 2
    y *= np.float32(1.0 / math.sqrt(float(block_size)))
    return y.reshape(orig_shape)


def pack_affine_codes(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack integer codes [0, 2^bits - 1] into MLX little-endian uint32 words along last axis."""
    orig_shape = codes.shape
    cols = orig_shape[-1]
    leading = orig_shape[:-1]
    rows = int(np.prod(leading)) if leading else 1
    u = np.ascontiguousarray(codes, dtype=np.uint32).reshape(rows, cols)

    if bits == 2:
        if cols % 16 != 0:
            raise ValueError(f"2-bit packing requires cols % 16 == 0, got {cols}")
        shifts = np.arange(16, dtype=np.uint32) * np.uint32(2)
        g = u.reshape(rows, cols // 16, 16)
        packed = np.bitwise_or.reduce(g << shifts, axis=-1).astype(np.uint32)
    elif bits == 3:
        if cols % 32 != 0:
            raise ValueError(f"3-bit packing requires cols % 32 == 0, got {cols}")
        blocks = cols // 32
        b = u.reshape(rows, blocks, 32)
        s0 = np.arange(10, dtype=np.uint32) * np.uint32(3)
        s1 = np.uint32(1) + np.arange(10, dtype=np.uint32) * np.uint32(3)
        s2 = np.uint32(2) + np.arange(10, dtype=np.uint32) * np.uint32(3)
        u0 = np.bitwise_or.reduce(b[:, :, 0:10] << s0, axis=-1) | ((b[:, :, 10] & np.uint32(3)) << np.uint32(30))
        u1 = (
            (b[:, :, 10] >> np.uint32(2))
            | np.bitwise_or.reduce(b[:, :, 11:21] << s1, axis=-1)
            | ((b[:, :, 21] & np.uint32(1)) << np.uint32(31))
        )
        u2 = (b[:, :, 21] >> np.uint32(1)) | np.bitwise_or.reduce(b[:, :, 22:32] << s2, axis=-1)
        packed = np.stack([u0, u1, u2], axis=-1).reshape(rows, blocks * 3).astype(np.uint32)
    elif bits == 4:
        if cols % 8 != 0:
            raise ValueError(f"4-bit packing requires cols % 8 == 0, got {cols}")
        shifts = np.arange(8, dtype=np.uint32) * np.uint32(4)
        g = u.reshape(rows, cols // 8, 8)
        packed = np.bitwise_or.reduce(g << shifts, axis=-1).astype(np.uint32)
    elif bits == 6:
        if cols % 16 != 0:
            raise ValueError(f"6-bit packing requires cols % 16 == 0, got {cols}")
        blocks = cols // 16
        b = u.reshape(rows, blocks, 16)
        s0 = np.arange(5, dtype=np.uint32) * np.uint32(6)
        s1 = np.uint32(4) + np.arange(4, dtype=np.uint32) * np.uint32(6)
        s2 = np.uint32(2) + np.arange(5, dtype=np.uint32) * np.uint32(6)
        u0 = np.bitwise_or.reduce(b[:, :, 0:5] << s0, axis=-1) | ((b[:, :, 5] & np.uint32(0x3)) << np.uint32(30))
        u1 = (
            (b[:, :, 5] >> np.uint32(2))
            | np.bitwise_or.reduce(b[:, :, 6:10] << s1, axis=-1)
            | ((b[:, :, 10] & np.uint32(0xF)) << np.uint32(28))
        )
        u2 = (b[:, :, 10] >> np.uint32(4)) | np.bitwise_or.reduce(b[:, :, 11:16] << s2, axis=-1)
        packed = np.stack([u0, u1, u2], axis=-1).reshape(rows, blocks * 3).astype(np.uint32)
    elif bits == 8:
        if cols % 4 != 0:
            raise ValueError(f"8-bit packing requires cols % 4 == 0, got {cols}")
        shifts = np.arange(4, dtype=np.uint32) * np.uint32(8)
        g = u.reshape(rows, cols // 4, 4)
        packed = np.bitwise_or.reduce(g << shifts, axis=-1).astype(np.uint32)
    else:
        raise ValueError(f"Unsupported affine bit-width: {bits}")

    return packed.reshape(leading + (packed.shape[-1],))


def unpack_affine_codes(packed: np.ndarray, bits: int) -> np.ndarray:
    """Unpack MLX little-endian uint32 affine codes back to uint8 values in [0, 2^bits - 1]."""
    orig_shape = packed.shape
    words = orig_shape[-1]
    leading = orig_shape[:-1]
    rows = int(np.prod(leading)) if leading else 1
    p = np.ascontiguousarray(packed, dtype=np.uint32).reshape(rows, words)

    if bits == 2:
        shifts = np.arange(16, dtype=np.uint32) * np.uint32(2)
        out = ((p[:, :, None] >> shifts) & np.uint32(3)).astype(np.uint8).reshape(rows, words * 16)
    elif bits == 3:
        if words % 3 != 0:
            raise ValueError(f"3-bit unpacking requires words % 3 == 0, got {words}")
        blocks = words // 3
        t = p.reshape(rows, blocks, 3)
        u0, u1, u2 = t[:, :, 0], t[:, :, 1], t[:, :, 2]
        s0 = np.arange(10, dtype=np.uint32) * np.uint32(3)
        s1 = np.uint32(1) + np.arange(10, dtype=np.uint32) * np.uint32(3)
        s2 = np.uint32(2) + np.arange(10, dtype=np.uint32) * np.uint32(3)
        c0 = (u0[:, :, None] >> s0) & np.uint32(7)
        c10 = (((u0 >> np.uint32(30)) | ((u1 & np.uint32(1)) << np.uint32(2))) & np.uint32(7))[:, :, None]
        c11 = (u1[:, :, None] >> s1) & np.uint32(7)
        c21 = (((u1 >> np.uint32(31)) | ((u2 & np.uint32(3)) << np.uint32(1))) & np.uint32(7))[:, :, None]
        c22 = (u2[:, :, None] >> s2) & np.uint32(7)
        out = np.concatenate([c0, c10, c11, c21, c22], axis=-1).astype(np.uint8).reshape(rows, blocks * 32)
    elif bits == 4:
        shifts = np.arange(8, dtype=np.uint32) * np.uint32(4)
        out = ((p[:, :, None] >> shifts) & np.uint32(15)).astype(np.uint8).reshape(rows, words * 8)
    elif bits == 6:
        if words % 3 != 0:
            raise ValueError(f"6-bit unpacking requires words % 3 == 0, got {words}")
        blocks = words // 3
        t = p.reshape(rows, blocks, 3)
        u0, u1, u2 = t[:, :, 0], t[:, :, 1], t[:, :, 2]
        s0 = np.arange(5, dtype=np.uint32) * np.uint32(6)
        s1 = np.uint32(4) + np.arange(4, dtype=np.uint32) * np.uint32(6)
        s2 = np.uint32(2) + np.arange(5, dtype=np.uint32) * np.uint32(6)
        c0 = (u0[:, :, None] >> s0) & np.uint32(0x3F)
        c5 = (((u0 >> np.uint32(30)) | ((u1 & np.uint32(0xF)) << np.uint32(2))) & np.uint32(0x3F))[:, :, None]
        c6 = (u1[:, :, None] >> s1) & np.uint32(0x3F)
        c10 = (((u1 >> np.uint32(28)) | ((u2 & np.uint32(0x3)) << np.uint32(4))) & np.uint32(0x3F))[:, :, None]
        c11 = (u2[:, :, None] >> s2) & np.uint32(0x3F)
        out = np.concatenate([c0, c5, c6, c10, c11], axis=-1).astype(np.uint8).reshape(rows, blocks * 16)
    elif bits == 8:
        shifts = np.arange(4, dtype=np.uint32) * np.uint32(8)
        out = ((p[:, :, None] >> shifts) & np.uint32(0xFF)).astype(np.uint8).reshape(rows, words * 4)
    else:
        raise ValueError(f"Unsupported affine bit-width: {bits}")

    return out.reshape(leading + (out.shape[-1],))


def dequantize_affine(
    packed: np.ndarray,
    scales_bf16: np.ndarray,
    biases_bf16: np.ndarray,
    bits: int,
    group_size: int,
) -> np.ndarray:
    """Dequantize MLX affine packed tensor using exact BF16 scales and biases."""
    codes = unpack_affine_codes(packed, bits).astype(np.float32)
    leading = codes.shape[:-1]
    cols = codes.shape[-1]
    groups = cols // group_size
    s = bf16_u16_to_f32(scales_bf16).reshape(leading + (groups, 1))
    b = bf16_u16_to_f32(biases_bf16).reshape(leading + (groups, 1))
    q = codes.reshape(leading + (groups, group_size))
    return (q * s + b).reshape(leading + (cols,))


def dequantize_macaq_2d(
    packed: np.ndarray,
    scales_bf16: np.ndarray,
    biases_bf16: np.ndarray,
    pre_scale_bf16: np.ndarray,
    bits: int,
    group_size: int,
    hadamard_block: int,
) -> np.ndarray:
    """Exact MACaQ unrotated dense weight reconstruction matching basalt's unrotatedDenseWeight()."""
    w_rot = dequantize_affine(packed, scales_bf16, biases_bf16, bits=bits, group_size=group_size)
    unrot = wht_blocks(w_rot, hadamard_block)
    pre = bf16_u16_to_f32(pre_scale_bf16)
    return unrot * pre[None, :]


def compute_sqnr_and_mse(ref: np.ndarray, approx: np.ndarray) -> Tuple[float, float]:
    """Return (sqnr_db, mse) in float64 precision."""
    r = ref.astype(np.float64)
    a = approx.astype(np.float64)
    mse = float(np.mean((r - a) ** 2))
    sig = float(np.mean(r * r))
    if sig <= 1e-30:
        return (100.0 if mse <= 1e-30 else 0.0, mse)
    sqnr = 10.0 * math.log10(sig / max(mse, 1e-30))
    return (sqnr, mse)


def quantize_affine_rtn(
    w: np.ndarray,
    bits: int,
    group_size: int,
    clip_sweep: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize 2D/3D float32 array with MLX affine scheme.

    Returns (codes_u8, scales_bf16_u16, biases_bf16_u16, dequantized_f32).
    """
    wf = np.ascontiguousarray(w, dtype=np.float32)
    leading = wf.shape[:-1]
    cols = wf.shape[-1]
    if cols % group_size != 0:
        raise ValueError(f"cols={cols} not divisible by group_size={group_size}")
    groups = cols // group_size
    g = wf.reshape(leading + (groups, group_size))
    qmax = float((1 << bits) - 1)
    qmax_i = (1 << bits) - 1

    w_min = g.min(axis=-1, keepdims=True)
    w_max = g.max(axis=-1, keepdims=True)
    mid = 0.5 * (w_min + w_max)
    half = 0.5 * (w_max - w_min)

    if not clip_sweep:
        gammas = (1.0,)
    elif bits <= 2:
        gammas = (1.0, 0.94, 0.88, 0.82, 0.76, 0.70, 0.64, 0.58)
    elif bits == 3:
        gammas = (1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70)
    else:
        gammas = (1.0, 0.96, 0.92, 0.88, 0.84)

    best_err: Optional[np.ndarray] = None
    best_q = np.zeros_like(g, dtype=np.uint8)
    best_s_u16 = np.zeros(leading + (groups,), dtype=np.uint16)
    best_b_u16 = np.zeros(leading + (groups,), dtype=np.uint16)
    best_deq = np.zeros_like(g, dtype=np.float32)

    for gamma in gammas:
        lo = mid - half * gamma
        hi = mid + half * gamma
        raw_scale = np.maximum((hi - lo) / qmax, 1e-8)
        s_u16 = f32_to_bf16_u16(raw_scale[..., 0])
        b_u16 = f32_to_bf16_u16(lo[..., 0])
        s_f = bf16_u16_to_f32(s_u16)[..., None]
        b_f = bf16_u16_to_f32(b_u16)[..., None]
        safe_s = np.where(s_f > 0.0, s_f, 1e-8)
        q = np.clip(np.rint((g - b_f) / safe_s), 0, qmax_i).astype(np.uint8)
        deq = q.astype(np.float32) * s_f + b_f
        err = np.sum((g - deq) ** 2, axis=-1)
        if best_err is None:
            best_err = err
            best_q = q
            best_s_u16 = s_u16
            best_b_u16 = b_u16
            best_deq = deq
        else:
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_s_u16 = np.where(better, s_u16, best_s_u16)
            best_b_u16 = np.where(better, b_u16, best_b_u16)
            better_elem = better[..., None]
            best_q = np.where(better_elem, q, best_q)
            best_deq = np.where(better_elem, deq, best_deq)

    return (
        best_q.reshape(wf.shape),
        best_s_u16,
        best_b_u16,
        best_deq.reshape(wf.shape),
    )


def ls_refit_affine_scales_biases(
    w_rot: np.ndarray,
    codes: np.ndarray,
    scales_u16: np.ndarray,
    biases_u16: np.ndarray,
    group_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form per-group least-squares refit of BF16 (scale, bias) given discrete codes."""
    rows, cols = w_rot.shape
    groups = cols // group_size
    g = w_rot.reshape(rows, groups, group_size)
    q = codes.astype(np.float32).reshape(rows, groups, group_size)

    cur_s = bf16_u16_to_f32(scales_u16)[..., None]
    cur_b = bf16_u16_to_f32(biases_u16)[..., None]
    cur_err = np.sum((g - (q * cur_s + cur_b)) ** 2, axis=-1)

    q_mean = q.mean(axis=-1, keepdims=True)
    g_mean = g.mean(axis=-1, keepdims=True)
    dq = q - q_mean
    dg = g - g_mean
    var_q = np.sum(dq * dq, axis=-1, keepdims=True)
    cov_qg = np.sum(dq * dg, axis=-1, keepdims=True)

    valid = (var_q > 1e-10) & (cov_qg > 0.0)
    cand_s = np.where(valid, cov_qg / np.maximum(var_q, 1e-10), cur_s)
    cand_b = np.where(valid, g_mean - cand_s * q_mean, cur_b)

    cand_s_u16 = f32_to_bf16_u16(cand_s[..., 0])
    cand_b_u16 = f32_to_bf16_u16(cand_b[..., 0])
    cand_s_f = bf16_u16_to_f32(cand_s_u16)[..., None]
    cand_b_f = bf16_u16_to_f32(cand_b_u16)[..., None]
    cand_err = np.sum((g - (q * cand_s_f + cand_b_f)) ** 2, axis=-1)

    accept = (cand_err < cur_err) & (cand_s_f[..., 0] > 0.0) & np.isfinite(cand_s_f[..., 0]) & np.isfinite(cand_b_f[..., 0])
    return (
        np.where(accept, cand_s_u16, scales_u16),
        np.where(accept, cand_b_u16, biases_u16),
    )


def v_step_block_hessian_polish(
    w_dense: np.ndarray,
    codes: np.ndarray,
    scales_u16: np.ndarray,
    biases_u16: np.ndarray,
    pre_f32: np.ndarray,
    bits: int,
    group_size: int,
    hadamard_block: int,
    max_sweeps: int,
) -> Tuple[np.ndarray, int]:
    """Exact block-Hessian +-1 coordinate flip polish minimizing unrotated MSE ||W - W_hat||_F^2.

    Because H_rot = H_B diag(p^2) H_B is strictly block-diagonal across hadamard_block=64 blocks,
    flipping the best single coordinate in each (row, block) simultaneously has zero cross-block
    interference and strictly decreases unrotated reconstruction MSE every sweep.
    """
    if max_sweeps <= 0:
        return codes, 0
    rows, cols = w_dense.shape
    num_blocks = cols // hadamard_block
    groups = cols // group_size
    qmax = (1 << bits) - 1

    p_blocks = pre_f32.reshape(num_blocks, hadamard_block)
    p2_blocks = p_blocks * p_blocks
    # H_blocks[b] = H_B @ diag(p_b^2) @ H_B via two WHT passes (exact, avoids BLAS FPU flags)
    diag_p2 = np.zeros((num_blocks, hadamard_block, hadamard_block), dtype=np.float32)
    idx_b = np.arange(hadamard_block)
    diag_p2[:, idx_b, idx_b] = p2_blocks
    h_blocks = wht_blocks(wht_blocks(diag_p2, hadamard_block).transpose(0, 2, 1), hadamard_block)
    h_diag = np.diagonal(h_blocks, axis1=1, axis2=2).astype(np.float32)  # [num_blocks, B]

    s_elem = np.broadcast_to(
        bf16_u16_to_f32(scales_u16).reshape(rows, groups, 1), (rows, groups, group_size)
    ).reshape(rows, num_blocks, hadamard_block)
    b_elem = np.broadcast_to(
        bf16_u16_to_f32(biases_u16).reshape(rows, groups, 1), (rows, groups, group_size)
    ).reshape(rows, num_blocks, hadamard_block)

    q = codes.astype(np.int16).reshape(rows, num_blocks, hadamard_block).copy()
    w_hat_rot = (q.astype(np.float32) * s_elem + b_elem).reshape(rows, cols)
    w_hat = wht_blocks(w_hat_rot, hadamard_block) * pre_f32[None, :]
    # Exact gradient G = (W_rot - W_hat_rot) H_rot = WHT_B((W - W_hat) * pre)
    grad = wht_blocks((w_dense - w_hat) * pre_f32[None, :], hadamard_block).reshape(
        rows, num_blocks, hadamard_block
    )

    row_idx = np.arange(rows)[:, None]
    blk_idx = np.arange(num_blocks)[None, :]
    total_flips = 0
    s2_hd = (s_elem * s_elem) * h_diag[None, :, :]
    inf = np.float32(np.inf)

    for _ in range(max_sweeps):
        two_s_g = 2.0 * s_elem * grad
        dl_up = np.where(q < qmax, s2_hd - two_s_g, inf)
        dl_dn = np.where(q > 0, s2_hd + two_s_g, inf)
        up_better = dl_up <= dl_dn
        dl = np.where(up_better, dl_up, dl_dn)

        best_k = np.argmin(dl, axis=-1)  # [rows, num_blocks]
        best_dl = dl[row_idx, blk_idx, best_k]
        improving = best_dl < -1e-12
        flips = int(np.sum(improving))
        if flips == 0:
            break
        total_flips += flips

        choose_up = up_better[row_idx, blk_idx, best_k]
        delta_q = np.where(improving, np.where(choose_up, 1, -1), 0).astype(np.int16)
        q[row_idx, blk_idx, best_k] += delta_q

        delta_w = delta_q.astype(np.float32) * s_elem[row_idx, blk_idx, best_k]
        h_rows = h_blocks[blk_idx, best_k, :]  # [rows, num_blocks, B]
        grad -= delta_w[:, :, None] * h_rows

    return q.astype(np.uint8).reshape(rows, cols), total_flips


def refit_pre_scale_ls(
    w_dense: np.ndarray,
    u_hat: np.ndarray,
    cur_pre_u16: np.ndarray,
) -> np.ndarray:
    """Closed-form per-column least-squares refit of BF16 pre_scale minimizing ||W - U_hat diag(p)||_F^2."""
    cur_p = bf16_u16_to_f32(cur_pre_u16)
    cur_err = np.sum((w_dense - u_hat * cur_p[None, :]) ** 2, axis=0)

    denom = np.sum(u_hat * u_hat, axis=0)
    numer = np.sum(w_dense * u_hat, axis=0)
    raw = np.where(denom > 1e-12, numer / np.maximum(denom, 1e-12), cur_p)
    cand_p_u16 = f32_to_bf16_u16(np.clip(raw, PRE_SCALE_MIN, PRE_SCALE_MAX).astype(np.float32))
    cand_p = bf16_u16_to_f32(cand_p_u16)
    cand_err = np.sum((w_dense - u_hat * cand_p[None, :]) ** 2, axis=0)

    accept = (cand_err < cur_err) & np.isfinite(cand_p) & (cand_p >= PRE_SCALE_MIN)
    return np.where(accept, cand_p_u16, cur_pre_u16)


@dataclass
class Quantized2DResult:
    packed_weight: np.ndarray
    scales_bf16: np.ndarray
    biases_bf16: np.ndarray
    pre_scale_bf16: np.ndarray
    rtn_sqnr_db: float
    macaq_sqnr_db: float
    rtn_mse: float
    macaq_mse: float
    v_flips: int


def quantize_macaq_2d(
    w: np.ndarray,
    bits: int,
    group_size: int = GROUP_SIZE_DEFAULT,
    hadamard_block: int = HADAMARD_BLOCK_DEFAULT,
    alpha: float = DEFAULT_ALPHA,
    v_steps: int = 8,
) -> Quantized2DResult:
    """Run full PV-MACaQ quantization on a 2D weight matrix [out, in]."""
    wf = np.ascontiguousarray(w, dtype=np.float32)
    rows, cols = wf.shape

    _, _, _, rtn_deq = quantize_affine_rtn(wf, bits=bits, group_size=group_size, clip_sweep=False)
    rtn_sqnr, rtn_mse = compute_sqnr_and_mse(wf, rtn_deq)

    col_std = np.maximum(np.std(wf, axis=0, ddof=1 if rows > 1 else 0), 1e-8)
    pre_init = np.clip(np.power(col_std, alpha), PRE_SCALE_MIN, PRE_SCALE_MAX).astype(np.float32)
    pre_u16 = f32_to_bf16_u16(pre_init)
    pre_f = bf16_u16_to_f32(pre_u16)

    w_rot = wht_blocks(wf / pre_f[None, :], hadamard_block)
    codes, s_u16, b_u16, _ = quantize_affine_rtn(w_rot, bits=bits, group_size=group_size, clip_sweep=True)
    s_u16, b_u16 = ls_refit_affine_scales_biases(w_rot, codes, s_u16, b_u16, group_size)

    codes, v_flips = v_step_block_hessian_polish(
        wf,
        codes=codes,
        scales_u16=s_u16,
        biases_u16=b_u16,
        pre_f32=pre_f,
        bits=bits,
        group_size=group_size,
        hadamard_block=hadamard_block,
        max_sweeps=v_steps,
    )
    # Optional second P-step scale/bias refit accepted strictly if unrotated MSE improves
    s_cand, b_cand = ls_refit_affine_scales_biases(w_rot, codes, s_u16, b_u16, group_size)
    packed_cur = pack_affine_codes(codes, bits)
    w_hat_cur = dequantize_macaq_2d(packed_cur, s_u16, b_u16, pre_u16, bits, group_size, hadamard_block)
    w_hat_cand = dequantize_macaq_2d(packed_cur, s_cand, b_cand, pre_u16, bits, group_size, hadamard_block)
    if float(np.mean((wf - w_hat_cand) ** 2)) < float(np.mean((wf - w_hat_cur) ** 2)):
        s_u16, b_u16 = s_cand, b_cand

    w_hat_rot = dequantize_affine(packed_cur, s_u16, b_u16, bits=bits, group_size=group_size)
    u_hat = wht_blocks(w_hat_rot, hadamard_block)
    pre_u16 = refit_pre_scale_ls(wf, u_hat, pre_u16)

    w_hat_final = u_hat * bf16_u16_to_f32(pre_u16)[None, :]
    macaq_sqnr, macaq_mse = compute_sqnr_and_mse(wf, w_hat_final)

    return Quantized2DResult(
        packed_weight=packed_cur,
        scales_bf16=s_u16,
        biases_bf16=b_u16,
        pre_scale_bf16=pre_u16,
        rtn_sqnr_db=rtn_sqnr,
        macaq_sqnr_db=macaq_sqnr,
        rtn_mse=rtn_mse,
        macaq_mse=macaq_mse,
        v_flips=v_flips,
    )


def quantize_macaq_switch_3d(
    w3d: np.ndarray,
    bits: int,
    group_size: int = GROUP_SIZE_DEFAULT,
    hadamard_block: int = HADAMARD_BLOCK_DEFAULT,
    alpha: float = DEFAULT_ALPHA,
    v_steps: int = 8,
    workers: int = 1,
) -> Quantized2DResult:
    """Run per-expert PV-MACaQ quantization on a stacked 3D switch_mlp weight [E, out, in]."""
    wf = np.ascontiguousarray(w3d, dtype=np.float32)
    num_experts = wf.shape[0]

    def quant_one(e: int) -> Tuple[Quantized2DResult, float]:
        we = wf[e]
        res = quantize_macaq_2d(
            we,
            bits=bits,
            group_size=group_size,
            hadamard_block=hadamard_block,
            alpha=alpha,
            v_steps=v_steps,
        )
        return res, float(np.mean(we.astype(np.float64) ** 2))

    if workers > 1 and num_experts > 1:
        with ThreadPoolExecutor(max_workers=min(workers, num_experts)) as pool:
            per_expert = list(pool.map(quant_one, range(num_experts)))
    else:
        per_expert = [quant_one(e) for e in range(num_experts)]

    w_list: List[np.ndarray] = []
    s_list: List[np.ndarray] = []
    b_list: List[np.ndarray] = []
    p_list: List[np.ndarray] = []
    rtn_mse_sum = 0.0
    macaq_mse_sum = 0.0
    sig_sum = 0.0
    flips_sum = 0

    for res, sig_e in per_expert:
        w_list.append(res.packed_weight)
        s_list.append(res.scales_bf16)
        b_list.append(res.biases_bf16)
        p_list.append(res.pre_scale_bf16)
        rtn_mse_sum += res.rtn_mse
        macaq_mse_sum += res.macaq_mse
        sig_sum += sig_e
        flips_sum += res.v_flips

    rtn_mse = rtn_mse_sum / max(1, num_experts)
    macaq_mse = macaq_mse_sum / max(1, num_experts)
    sig = sig_sum / max(1, num_experts)
    rtn_sqnr = 10.0 * math.log10(max(sig, 1e-30) / max(rtn_mse, 1e-30))
    macaq_sqnr = 10.0 * math.log10(max(sig, 1e-30) / max(macaq_mse, 1e-30))

    return Quantized2DResult(
        packed_weight=np.stack(w_list, axis=0),
        scales_bf16=np.stack(s_list, axis=0),
        biases_bf16=np.stack(b_list, axis=0),
        pre_scale_bf16=np.stack(p_list, axis=0),
        rtn_sqnr_db=rtn_sqnr,
        macaq_sqnr_db=macaq_sqnr,
        rtn_mse=rtn_mse,
        macaq_mse=macaq_mse,
        v_flips=flips_sum,
    )


# ---------------------------------------------------------------------------
# Pure-Python + NumPy Safetensors I/O (native BF16 support without ml_dtypes/torch)
# ---------------------------------------------------------------------------


@dataclass
class RawTensor:
    dtype: str
    shape: Tuple[int, ...]
    data: np.ndarray

    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes)


def raw_bf16(arr_f32: np.ndarray) -> RawTensor:
    u16 = f32_to_bf16_u16(arr_f32)
    return RawTensor(dtype="BF16", shape=tuple(u16.shape), data=u16)


def raw_u16_as_bf16(u16: np.ndarray) -> RawTensor:
    c = np.ascontiguousarray(u16, dtype=np.dtype("<u2"))
    return RawTensor(dtype="BF16", shape=tuple(c.shape), data=c)


def raw_u32(arr_u32: np.ndarray) -> RawTensor:
    c = np.ascontiguousarray(arr_u32, dtype=np.dtype("<u4"))
    return RawTensor(dtype="U32", shape=tuple(c.shape), data=c)


def raw_f32(arr_f32: np.ndarray) -> RawTensor:
    c = np.ascontiguousarray(arr_f32, dtype=np.dtype("<f4"))
    return RawTensor(dtype="F32", shape=tuple(c.shape), data=c)


def raw_to_f32(tensor: RawTensor) -> np.ndarray:
    if tensor.dtype == "BF16":
        return bf16_u16_to_f32(tensor.data)
    return tensor.data.astype(np.float32)


def read_safetensors_header(path: Path) -> Tuple[Dict[str, Any], int]:
    with path.open("rb") as f:
        len_bytes = f.read(8)
        if len(len_bytes) != 8:
            raise ValueError(f"Truncated safetensors file: {path}")
        header_len = struct.unpack("<Q", len_bytes)[0]
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header: {path}")
    header = json.loads(header_bytes.decode("utf-8"))
    return header, 8 + header_len


def load_safetensors_file(path: Path) -> Dict[str, RawTensor]:
    header, data_start = read_safetensors_header(path)
    out: Dict[str, RawTensor] = {}
    with path.open("rb") as f:
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dtype = meta["dtype"]
            shape = tuple(int(d) for d in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            f.seek(data_start + start)
            raw = f.read(end - start)
            np_dtype = ST_TO_NP[dtype]
            arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape).copy()
            out[key] = RawTensor(dtype=dtype, shape=shape, data=arr)
    return out


def save_safetensors_file(
    path: Path,
    tensors: Dict[str, RawTensor],
    metadata: Optional[Dict[str, str]] = None,
) -> int:
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    ordered_keys = sorted(tensors.keys())
    cursor = 0
    blobs: List[bytes] = []
    for key in ordered_keys:
        t = tensors[key]
        raw_bytes = np.ascontiguousarray(t.data).tobytes()
        expected = int(np.prod(t.shape) if t.shape else 1) * DTYPE_ITEMSIZE[t.dtype]
        if len(raw_bytes) != expected:
            raise ValueError(f"Tensor {key} byte length {len(raw_bytes)} != expected {expected}")
        header[key] = {
            "dtype": t.dtype,
            "shape": list(t.shape),
            "data_offsets": [cursor, cursor + len(raw_bytes)],
        }
        cursor += len(raw_bytes)
        blobs.append(raw_bytes)

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for blob in blobs:
            f.write(blob)
    os.replace(tmp_path, path)
    return 8 + len(header_bytes) + cursor


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class StreamingShardWriter:
    """Appends quantized tensors into <= max_shard_bytes output shards with atomic flush."""

    def __init__(
        self,
        output_dir: Path,
        max_shard_bytes: int,
        start_index: int = 1,
        metadata: Optional[Dict[str, str]] = None,
    ) -> None:
        self.output_dir = output_dir
        self.max_shard_bytes = max(1, max_shard_bytes)
        self.next_index = start_index
        self.metadata = metadata or {"format": "mlx"}
        self.pending: Dict[str, RawTensor] = {}
        self.pending_bytes = 0
        self.flushed: List[Dict[str, Any]] = []
        self.weight_map: Dict[str, str] = {}

    def add_group(self, group: Dict[str, RawTensor]) -> None:
        group_bytes = sum(t.nbytes for t in group.values())
        if self.pending and (self.pending_bytes + group_bytes > self.max_shard_bytes):
            self.flush()
        for k, v in group.items():
            self.pending[k] = v
            self.pending_bytes += v.nbytes

    def flush(self) -> Optional[Dict[str, Any]]:
        if not self.pending:
            return None
        filename = f"model-part-{self.next_index:05d}.safetensors"
        out_path = self.output_dir / filename
        nbytes = save_safetensors_file(out_path, self.pending, metadata=self.metadata)
        digest = sha256_file(out_path)
        for k in self.pending:
            self.weight_map[k] = filename
        rec = {
            "filename": filename,
            "bytes": nbytes,
            "tensor_count": len(self.pending),
            "sha256": digest,
        }
        self.flushed.append(rec)
        self.next_index += 1
        self.pending.clear()
        self.pending_bytes = 0
        return rec


# ---------------------------------------------------------------------------
# Tensor classification for qwen4_exp (Qwen/Qwen3.8-Flash-Next)
# ---------------------------------------------------------------------------


def is_mtp_key(key: str) -> bool:
    return key.startswith("mtp.") or key.startswith("language_model.mtp.")


def is_ngram_ple_weight(key: str) -> bool:
    return _NGRAM_SHARD_RE.match(key) is not None


def is_embed_or_lm_head(key: str) -> bool:
    stripped = key[len("language_model.") :] if key.startswith("language_model.") else key
    return stripped in ("model.embed_tokens.weight", "embed_tokens.weight", "lm_head.weight")


def is_norm_or_sensitive_bf16(key: str) -> bool:
    lower = key.lower()
    if any(
        tok in lower
        for tok in (
            "layernorm",
            ".norm.",
            "_norm",
            "q_norm",
            "k_norm",
            "conv1d",
            "a_log",
            "dt_bias",
            "router",
            "shared_expert_gate",
            ".alpha_pre",
            ".alpha_post",
            ".alpha_res",
            ".bias_pre",
            ".bias_post",
            ".bias_res",
        )
    ):
        return True
    if key.endswith(
        (
            ".mlp.gate.weight",
            ".feed_forward.gate.weight",
            ".in_proj_a.weight",
            ".in_proj_b.weight",
            ".bias",
        )
    ):
        return True
    return False


def is_dense_macaq_candidate(key: str, tensor: RawTensor, align: int) -> bool:
    if not key.endswith(".weight") or len(tensor.shape) != 2:
        return False
    if is_mtp_key(key) or is_ngram_ple_weight(key) or is_embed_or_lm_head(key):
        return False
    if is_norm_or_sensitive_bf16(key):
        return False
    if ".layers." not in key:
        return False
    out_dim, in_dim = tensor.shape
    return in_dim > 0 and in_dim % align == 0 and out_dim >= 16


def is_mtp_quantizable_weight(key: str, tensor: RawTensor) -> bool:
    if not key.endswith(".weight"):
        return False
    if is_norm_or_sensitive_bf16(key):
        return False
    if len(tensor.shape) not in (2, 3):
        return False
    in_dim = tensor.shape[-1]
    out_dim = tensor.shape[-2]
    return in_dim > 0 and in_dim % MTP_GROUP_SIZE == 0 and out_dim >= 16


def canonical_expert_proj(name: str) -> str:
    return {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}.get(name, name)


@dataclass
class LayerMetric:
    name: str
    kind: str
    bits: int
    group_size: int
    shape: List[int]
    rtn_sqnr_db: float
    macaq_sqnr_db: float
    sqnr_gain_db: float
    rtn_mse: float
    macaq_mse: float
    mse_reduction_pct: float
    v_flips: int


def make_metric(
    name: str,
    kind: str,
    bits: int,
    group_size: int,
    shape: Sequence[int],
    rtn_sqnr: float,
    macaq_sqnr: float,
    rtn_mse: float,
    macaq_mse: float,
    v_flips: int,
) -> LayerMetric:
    red = 100.0 * (1.0 - (macaq_mse / max(rtn_mse, 1e-30))) if rtn_mse > 1e-30 else 0.0
    return LayerMetric(
        name=name,
        kind=kind,
        bits=bits,
        group_size=group_size,
        shape=[int(d) for d in shape],
        rtn_sqnr_db=round(rtn_sqnr, 4),
        macaq_sqnr_db=round(macaq_sqnr, 4),
        sqnr_gain_db=round(macaq_sqnr - rtn_sqnr, 4),
        rtn_mse=rtn_mse,
        macaq_mse=macaq_mse,
        mse_reduction_pct=round(red, 2),
        v_flips=v_flips,
    )


# ---------------------------------------------------------------------------
# Shard-Streamed Pipeline Runner
# ---------------------------------------------------------------------------


@dataclass
class PipelineOptions:
    source: str
    output_dir: Path
    bits: int = 2
    group_size: int = GROUP_SIZE_DEFAULT
    hadamard_block: int = HADAMARD_BLOCK_DEFAULT
    alpha: float = DEFAULT_ALPHA
    v_steps: int = 8
    max_shard_gb: float = 4.5
    delete_source_shards: bool = False
    resume: bool = False
    upload_repo: Optional[str] = None
    max_shards_per_run: Optional[int] = None
    workers: int = 1


def discover_source_layout(
    source: str, cache_dir: Path
) -> Tuple[Path, Dict[str, Any], List[str], List[str], bool]:
    """Resolve local dir or HF repo into (source_dir, config_dict, shard_filenames, all_tensor_keys, is_remote)."""
    src_path = Path(source)
    if src_path.exists() and src_path.is_dir():
        cfg = json.loads((src_path / "config.json").read_text(encoding="utf-8"))
        idx_path = src_path / "model.safetensors.index.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = idx.get("weight_map", {})
            shards = sorted(set(wmap.values()))
            all_keys = sorted(wmap.keys())
        else:
            shards = sorted(p.name for p in src_path.glob("*.safetensors"))
            all_keys = []
        return src_path, cfg, shards, all_keys, False

    from huggingface_hub import hf_hub_download  # type: ignore

    token = os.environ.get("HF_TOKEN")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = Path(hf_hub_download(repo_id=source, filename="config.json", local_dir=str(cache_dir), token=token))
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    try:
        idx_file = Path(
            hf_hub_download(
                repo_id=source, filename="model.safetensors.index.json", local_dir=str(cache_dir), token=token
            )
        )
        idx = json.loads(idx_file.read_text(encoding="utf-8"))
        wmap = idx.get("weight_map", {})
        shards = sorted(set(wmap.values()))
        all_keys = sorted(wmap.keys())
    except Exception:
        shards = ["model.safetensors"]
        all_keys = []
    return cache_dir, cfg, shards, all_keys, True


def copy_remote_sidecars(source_repo: str, out_dir: Path) -> None:
    """Best-effort download of tokenizer and generation config sidecars from a remote HF repo."""
    try:
        from huggingface_hub import HfApi, hf_hub_download  # type: ignore
    except ImportError:
        return
    token = os.environ.get("HF_TOKEN")
    try:
        files = HfApi(token=token).list_repo_files(repo_id=source_repo, repo_type="model")
    except Exception:
        return
    for name in files:
        if "/" in name or name.startswith("."):
            continue
        low = name.lower()
        if low in ("config.json", "progress.json", "manifest.json"):
            continue
        if low.endswith((".safetensors", ".safetensors.index.json", ".bin", ".pt", ".pth", ".gguf")):
            continue
        try:
            hf_hub_download(repo_id=source_repo, filename=name, local_dir=str(out_dir), token=token)
        except Exception:
            continue


def fetch_source_shard(source: str, local_dir: Path, shard_name: str, is_remote: bool) -> Path:
    local_path = local_dir / shard_name
    if local_path.exists() or not is_remote:
        return local_path
    from huggingface_hub import hf_hub_download  # type: ignore

    token = os.environ.get("HF_TOKEN")
    downloaded = hf_hub_download(repo_id=source, filename=shard_name, local_dir=str(local_dir), token=token)
    return Path(downloaded)


def save_progress(path: Path, state: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def copy_sidecar_files(src_dir: Path, out_dir: Path) -> None:
    if not src_dir.exists():
        return
    for entry in sorted(src_dir.iterdir()):
        if not entry.is_file() or entry.name.startswith("."):
            continue
        low = entry.name.lower()
        if low in ("config.json", "progress.json", "manifest.json"):
            continue
        if low.endswith(".safetensors") or low.endswith(".safetensors.index.json"):
            continue
        shutil.copy2(entry, out_dir / entry.name)


def upload_directory_to_hf(output_dir: Path, repo_id: str) -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("--upload-repo requires HF_TOKEN to be set in the environment")
    from huggingface_hub import HfApi  # type: ignore

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(output_dir),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["progress.json", "*.tmp", "_source_cache/*", "_pending_experts.safetensors"],
    )


def run_pipeline(opts: PipelineOptions) -> Dict[str, Any]:
    if opts.bits not in (2, 3, 4):
        raise ValueError(f"--bits must be 2, 3, or 4, got {opts.bits}")
    if opts.max_shard_gb <= 0.0 or opts.max_shard_gb > MAX_OUTPUT_SHARD_GB:
        raise ValueError(f"--max-shard-gb must be in (0, {MAX_OUTPUT_SHARD_GB}], got {opts.max_shard_gb}")
    if opts.hadamard_block <= 0 or (opts.hadamard_block & (opts.hadamard_block - 1)) != 0:
        raise ValueError(f"--hadamard-block must be a power of 2, got {opts.hadamard_block}")

    t0 = time.monotonic()
    opts.output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = opts.output_dir / "progress.json"
    cache_dir = opts.output_dir / "_source_cache"

    src_dir, src_cfg, shard_names, all_index_keys, is_remote = discover_source_layout(opts.source, cache_dir)
    text_cfg = src_cfg.get("text_config") if isinstance(src_cfg.get("text_config"), dict) else src_cfg
    num_experts_cfg = int(text_cfg.get("num_experts", text_cfg.get("n_routed_experts", src_cfg.get("num_experts", 0))))
    global_bias_keys = {k[:-5] for k in all_index_keys if k.endswith(".bias")}
    align = max(opts.hadamard_block, opts.group_size)
    max_shard_bytes = int(opts.max_shard_gb * (1024**3))

    if opts.resume and progress_path.exists():
        state = json.loads(progress_path.read_text(encoding="utf-8"))
        if state.get("bits") != opts.bits or state.get("hadamard_block") != opts.hadamard_block:
            raise ValueError("Cannot --resume with different --bits or --hadamard-block than progress.json")
    else:
        state = {
            "version": 1,
            "source": opts.source,
            "bits": opts.bits,
            "group_size": opts.group_size,
            "hadamard_block": opts.hadamard_block,
            "alpha": opts.alpha,
            "completed_source_shards": [],
            "emitted_output_shards": [],
            "weight_map": {},
            "macaq_modules": {},
            "quantization_overrides": {},
            "metrics": [],
            "has_mtp": False,
            "next_shard_index": 1,
            "bpw_weighted_bits": 0.0,
            "bpw_total_params": 0,
            "finalized": False,
        }

    writer = StreamingShardWriter(
        output_dir=opts.output_dir,
        max_shard_bytes=max_shard_bytes,
        start_index=int(state["next_shard_index"]),
        metadata={"format": "mlx"},
    )
    writer.flushed = list(state["emitted_output_shards"])
    writer.weight_map = dict(state["weight_map"])

    mtp_staging_path = opts.output_dir / "mtp.safetensors"
    mtp_tensors: Dict[str, RawTensor] = {}
    if opts.resume and mtp_staging_path.exists():
        mtp_tensors = load_safetensors_file(mtp_staging_path)

    # Buffer for unstacked HF expert weights until all experts for (prefix, proj) arrive
    pending_experts_path = opts.output_dir / "_pending_experts.safetensors"
    unstacked_experts: Dict[Tuple[str, str], Dict[int, np.ndarray]] = {}
    if opts.resume and pending_experts_path.exists():
        for pk, pt in load_safetensors_file(pending_experts_path).items():
            pm = _UNSTACKED_EXPERT_RE.match(pk)
            if pm is not None:
                unstacked_experts.setdefault((pm.group(1), canonical_expert_proj(pm.group(3))), {})[
                    int(pm.group(2))
                ] = raw_to_f32(pt)
    completed_set = set(state["completed_source_shards"])
    shards_processed_this_run = 0

    def record_bpw(param_count: int, bits: int, group_size: int, out_dim: int) -> None:
        eff_bpw = float(bits) + 32.0 / float(group_size) + 16.0 / float(max(1, out_dim))
        state["bpw_weighted_bits"] = float(state["bpw_weighted_bits"]) + eff_bpw * float(param_count)
        state["bpw_total_params"] = int(state["bpw_total_params"]) + int(param_count)

    def emit_switch_macaq(mod_path: str, w3d: np.ndarray, has_bias: bool = False) -> None:
        res = quantize_macaq_switch_3d(
            w3d,
            bits=opts.bits,
            group_size=opts.group_size,
            hadamard_block=opts.hadamard_block,
            alpha=opts.alpha,
            v_steps=opts.v_steps,
            workers=opts.workers,
        )
        writer.add_group(
            {
                f"{mod_path}.weight": raw_u32(res.packed_weight),
                f"{mod_path}.scales": raw_u16_as_bf16(res.scales_bf16),
                f"{mod_path}.biases": raw_u16_as_bf16(res.biases_bf16),
                f"{mod_path}.pre_scale": raw_u16_as_bf16(res.pre_scale_bf16),
            }
        )
        state["macaq_modules"][mod_path] = {
            "bits": opts.bits,
            "group_size": opts.group_size,
            "mode": "affine",
            "hadamard_block": opts.hadamard_block,
            "per_expert_pre_scale": True,
            "scale_dtype": "bfloat16",
            "has_bias": has_bias,
        }
        record_bpw(int(w3d.size), opts.bits, opts.group_size, int(w3d.shape[1]))
        state["metrics"].append(
            asdict(
                make_metric(
                    name=mod_path,
                    kind="routed_expert_macaq",
                    bits=opts.bits,
                    group_size=opts.group_size,
                    shape=w3d.shape,
                    rtn_sqnr=res.rtn_sqnr_db,
                    macaq_sqnr=res.macaq_sqnr_db,
                    rtn_mse=res.rtn_mse,
                    macaq_mse=res.macaq_mse,
                    v_flips=res.v_flips,
                )
            )
        )

    for shard_name in shard_names:
        if shard_name in completed_set:
            continue
        if opts.max_shards_per_run is not None and shards_processed_this_run >= opts.max_shards_per_run:
            break

        shard_path = fetch_source_shard(opts.source, src_dir, shard_name, is_remote)
        tensors = load_safetensors_file(shard_path)
        bias_keys = global_bias_keys | {k[:-5] for k in tensors if k.endswith(".bias")}

        for key in sorted(tensors.keys()):
            tensor = tensors[key]

            # 1. MTP sidecar (separate 8-bit mtp.safetensors)
            if is_mtp_key(key):
                state["has_mtp"] = True
                if is_mtp_quantizable_weight(key, tensor):
                    mod = key[: -len(".weight")]
                    wf = raw_to_f32(tensor)
                    codes, s_u16, b_u16, deq = quantize_affine_rtn(
                        wf, bits=MTP_BITS, group_size=MTP_GROUP_SIZE, clip_sweep=False
                    )
                    packed = pack_affine_codes(codes, MTP_BITS)
                    sqnr, mse = compute_sqnr_and_mse(wf, deq)
                    mtp_tensors[f"{mod}.weight"] = raw_u32(packed)
                    mtp_tensors[f"{mod}.scales"] = raw_u16_as_bf16(s_u16)
                    mtp_tensors[f"{mod}.biases"] = raw_u16_as_bf16(b_u16)
                    state["metrics"].append(
                        asdict(
                            make_metric(
                                name=mod,
                                kind="mtp_affine_8bit",
                                bits=MTP_BITS,
                                group_size=MTP_GROUP_SIZE,
                                shape=wf.shape,
                                rtn_sqnr=sqnr,
                                macaq_sqnr=sqnr,
                                rtn_mse=mse,
                                macaq_mse=mse,
                                v_flips=0,
                            )
                        )
                    )
                elif tensor.dtype in ("F32", "F16", "F64", "BF16"):
                    mtp_tensors[key] = raw_bf16(raw_to_f32(tensor)) if tensor.dtype != "BF16" else tensor
                else:
                    mtp_tensors[key] = tensor
                continue

            # 2. N-gram PLE table: 4-bit affine g32 unrotated, preserving shard layout
            ngram_match = _NGRAM_SHARD_RE.match(key)
            if ngram_match is not None and len(tensor.shape) == 2 and tensor.shape[1] % NGRAM_GROUP_SIZE == 0:
                mod = ngram_match.group(1)
                wf = raw_to_f32(tensor)
                codes, s_u16, b_u16, deq = quantize_affine_rtn(
                    wf, bits=NGRAM_BITS, group_size=NGRAM_GROUP_SIZE, clip_sweep=False
                )
                packed = pack_affine_codes(codes, NGRAM_BITS)
                sqnr, mse = compute_sqnr_and_mse(wf, deq)
                writer.add_group(
                    {
                        f"{mod}.weight": raw_u32(packed),
                        f"{mod}.scales": raw_u16_as_bf16(s_u16),
                        f"{mod}.biases": raw_u16_as_bf16(b_u16),
                    }
                )
                state["quantization_overrides"][mod] = {
                    "bits": NGRAM_BITS,
                    "group_size": NGRAM_GROUP_SIZE,
                    "mode": "affine",
                }
                state["metrics"].append(
                    asdict(
                        make_metric(
                            name=mod,
                            kind="ngram_ple_affine_4bit_g32",
                            bits=NGRAM_BITS,
                            group_size=NGRAM_GROUP_SIZE,
                            shape=wf.shape,
                            rtn_sqnr=sqnr,
                            macaq_sqnr=sqnr,
                            rtn_mse=mse,
                            macaq_mse=mse,
                            v_flips=0,
                        )
                    )
                )
                continue

            # 3. Embed / lm_head: 6-bit affine g64 unrotated
            if is_embed_or_lm_head(key) and len(tensor.shape) == 2 and tensor.shape[1] % EMBED_GROUP_SIZE == 0:
                mod = key[: -len(".weight")]
                wf = raw_to_f32(tensor)
                codes, s_u16, b_u16, deq = quantize_affine_rtn(
                    wf, bits=EMBED_BITS, group_size=EMBED_GROUP_SIZE, clip_sweep=False
                )
                packed = pack_affine_codes(codes, EMBED_BITS)
                sqnr, mse = compute_sqnr_and_mse(wf, deq)
                writer.add_group(
                    {
                        f"{mod}.weight": raw_u32(packed),
                        f"{mod}.scales": raw_u16_as_bf16(s_u16),
                        f"{mod}.biases": raw_u16_as_bf16(b_u16),
                    }
                )
                state["quantization_overrides"][mod] = {
                    "bits": EMBED_BITS,
                    "group_size": EMBED_GROUP_SIZE,
                    "mode": "affine",
                }
                state["metrics"].append(
                    asdict(
                        make_metric(
                            name=mod,
                            kind="embed_or_head_affine_6bit",
                            bits=EMBED_BITS,
                            group_size=EMBED_GROUP_SIZE,
                            shape=wf.shape,
                            rtn_sqnr=sqnr,
                            macaq_sqnr=sqnr,
                            rtn_mse=mse,
                            macaq_mse=mse,
                            v_flips=0,
                        )
                    )
                )
                continue

            # 4a. Stacked routed MoE experts: switch_mlp.{gate,up,down}_proj [E, out, in]
            stacked_match = _STACKED_EXPERT_RE.match(key)
            if stacked_match is not None and len(tensor.shape) == 3 and tensor.shape[2] % align == 0:
                mod = stacked_match.group(1)
                emit_switch_macaq(mod, raw_to_f32(tensor), has_bias=(mod in bias_keys))
                continue

            # 4b. Unstacked HF routed experts: experts.{e}.{gate,up,down}_proj -> stack to switch_mlp
            unstacked_match = _UNSTACKED_EXPERT_RE.match(key)
            if unstacked_match is not None and len(tensor.shape) == 2 and tensor.shape[1] % align == 0:
                mlp_prefix = unstacked_match.group(1)
                exp_idx = int(unstacked_match.group(2))
                proj = canonical_expert_proj(unstacked_match.group(3))
                bucket = unstacked_experts.setdefault((mlp_prefix, proj), {})
                bucket[exp_idx] = raw_to_f32(tensor)
                if num_experts_cfg > 0 and len(bucket) == num_experts_cfg:
                    ordered = [bucket[e] for e in range(num_experts_cfg)]
                    w3d = np.stack(ordered, axis=0)
                    del unstacked_experts[(mlp_prefix, proj)]
                    emit_switch_macaq(f"{mlp_prefix}.switch_mlp.{proj}", w3d, has_bias=False)
                continue

            # 5. Dense attention / shared expert / hyper-connection projections: PV-MACaQ 4-bit/g64
            if is_dense_macaq_candidate(key, tensor, align=align):
                mod = key[: -len(".weight")]
                wf = raw_to_f32(tensor)
                res = quantize_macaq_2d(
                    wf,
                    bits=DENSE_MACAQ_BITS,
                    group_size=opts.group_size,
                    hadamard_block=opts.hadamard_block,
                    alpha=opts.alpha,
                    v_steps=opts.v_steps,
                )
                writer.add_group(
                    {
                        f"{mod}.weight": raw_u32(res.packed_weight),
                        f"{mod}.scales": raw_u16_as_bf16(res.scales_bf16),
                        f"{mod}.biases": raw_u16_as_bf16(res.biases_bf16),
                        f"{mod}.pre_scale": raw_u16_as_bf16(res.pre_scale_bf16),
                    }
                )
                state["macaq_modules"][mod] = {
                    "bits": DENSE_MACAQ_BITS,
                    "group_size": opts.group_size,
                    "mode": "affine",
                    "hadamard_block": opts.hadamard_block,
                    "scale_dtype": "bfloat16",
                    "has_bias": mod in bias_keys,
                }
                record_bpw(int(wf.size), DENSE_MACAQ_BITS, opts.group_size, int(wf.shape[0]))
                state["metrics"].append(
                    asdict(
                        make_metric(
                            name=mod,
                            kind="dense_macaq_4bit",
                            bits=DENSE_MACAQ_BITS,
                            group_size=opts.group_size,
                            shape=wf.shape,
                            rtn_sqnr=res.rtn_sqnr_db,
                            macaq_sqnr=res.macaq_sqnr_db,
                            rtn_mse=res.rtn_mse,
                            macaq_mse=res.macaq_mse,
                            v_flips=res.v_flips,
                        )
                    )
                )
                continue

            # 6. Norms (casting FP32 -> BF16), router, GDN A_log/dt_bias/conv/in_proj_{a,b}, biases -> BF16
            if tensor.dtype in ("F32", "F16", "F64") and "inv_freq" not in key:
                writer.add_group({key: raw_bf16(raw_to_f32(tensor))})
            else:
                writer.add_group({key: tensor})

        # Flush shard boundary for clean restartability
        writer.flush()
        if mtp_tensors:
            save_safetensors_file(mtp_staging_path, mtp_tensors, metadata={"format": "mlx"})
        if unstacked_experts:
            staged = {
                f"{mlp_p}.experts.{e_idx}.{pr}.weight": raw_bf16(arr)
                for (mlp_p, pr), bkt in unstacked_experts.items()
                for e_idx, arr in bkt.items()
            }
            save_safetensors_file(pending_experts_path, staged, metadata={"format": "mlx"})
        elif pending_experts_path.exists():
            pending_experts_path.unlink()

        state["completed_source_shards"].append(shard_name)
        completed_set.add(shard_name)
        state["emitted_output_shards"] = list(writer.flushed)
        state["weight_map"] = dict(writer.weight_map)
        state["next_shard_index"] = writer.next_index
        save_progress(progress_path, state)

        if opts.delete_source_shards and shard_path.exists():
            shard_path.unlink()

        shards_processed_this_run += 1

    all_done = len(completed_set) == len(shard_names)
    if not all_done:
        save_progress(progress_path, state)
        return {
            "finalized": False,
            "completed_source_shards": len(completed_set),
            "total_source_shards": len(shard_names),
            "progress_file": str(progress_path),
        }

    # Flush any remaining unstacked experts once all source shards are consumed
    for (mlp_prefix, proj), bucket in list(unstacked_experts.items()):
        ordered = [bucket[e] for e in sorted(bucket.keys())]
        emit_switch_macaq(f"{mlp_prefix}.switch_mlp.{proj}", np.stack(ordered, axis=0), has_bias=False)
        del unstacked_experts[(mlp_prefix, proj)]
    if pending_experts_path.exists():
        pending_experts_path.unlink()

    writer.flush()
    state["emitted_output_shards"] = list(writer.flushed)
    state["weight_map"] = dict(writer.weight_map)
    state["next_shard_index"] = writer.next_index

    # Finalize shard filenames to standard model-XXXXX-of-YYYYY.safetensors
    total_shards = len(writer.flushed)
    rename_map: Dict[str, str] = {}
    final_shards: List[Dict[str, Any]] = []
    for idx, rec in enumerate(writer.flushed, start=1):
        old_name = rec["filename"]
        new_name = f"model-{idx:05d}-of-{total_shards:05d}.safetensors"
        old_path = opts.output_dir / old_name
        new_path = opts.output_dir / new_name
        if old_name != new_name and old_path.exists():
            os.replace(old_path, new_path)
        rename_map[old_name] = new_name
        final_shards.append(
            {
                "filename": new_name,
                "bytes": rec["bytes"],
                "tensor_count": rec["tensor_count"],
                "sha256": rec["sha256"],
            }
        )

    final_weight_map = {k: rename_map.get(v, v) for k, v in sorted(writer.weight_map.items())}
    total_weight_bytes = sum(int(s["bytes"]) for s in final_shards)
    index_obj = {
        "metadata": {"total_size": total_weight_bytes, "format": "mlx"},
        "weight_map": final_weight_map,
    }
    index_path = opts.output_dir / "model.safetensors.index.json"
    index_path.write_text(json.dumps(index_obj, indent=2, sort_keys=True), encoding="utf-8")

    if mtp_tensors:
        save_safetensors_file(mtp_staging_path, mtp_tensors, metadata={"format": "mlx"})

    # Emit exact basalt MACaQNativeLoader config.json
    out_cfg = dict(src_cfg)
    base_quant: Dict[str, Any] = {
        "bits": DENSE_MACAQ_BITS,
        "group_size": opts.group_size,
        "mode": "affine",
    }
    for layer_name, qspec in sorted(state["quantization_overrides"].items()):
        base_quant[layer_name] = qspec
    out_cfg["quantization"] = base_quant

    moe_bpw = (
        round(float(state["bpw_weighted_bits"]) / float(state["bpw_total_params"]), 4)
        if int(state["bpw_total_params"]) > 0
        else float(opts.bits)
    )
    out_cfg[MACAQ_CONFIG_KEY] = {
        "version": 1,
        "alpha": opts.alpha,
        "moe_bpw": moe_bpw,
        "bits": opts.bits,
        "group_size": opts.group_size,
        "hadamard_block": opts.hadamard_block,
        "per_expert_pre_scale": True,
        "modules": dict(sorted(state["macaq_modules"].items())),
    }
    if state["has_mtp"] and mtp_staging_path.exists():
        extra = dict(out_cfg.get("mlx_lm_extra_tensors") or {})
        extra["mtp_file"] = "mtp.safetensors"
        out_cfg["mlx_lm_extra_tensors"] = extra
    out_cfg["torch_dtype"] = "bfloat16"

    cfg_path = opts.output_dir / "config.json"
    cfg_path.write_text(json.dumps(out_cfg, indent=2, sort_keys=True), encoding="utf-8")

    if is_remote:
        copy_remote_sidecars(opts.source, opts.output_dir)
    else:
        copy_sidecar_files(src_dir, opts.output_dir)

    # Aggregate SQNR / MSE summary & SHA-256 manifest
    metrics = state["metrics"]
    macaq_only = [m for m in metrics if m["kind"] in ("routed_expert_macaq", "dense_macaq_4bit")]
    routed_only = [m for m in metrics if m["kind"] == "routed_expert_macaq"]
    dense_only = [m for m in metrics if m["kind"] == "dense_macaq_4bit"]

    def summarize(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not items:
            return {"count": 0, "mean_rtn_sqnr_db": 0.0, "mean_macaq_sqnr_db": 0.0, "mean_sqnr_gain_db": 0.0, "mean_mse_reduction_pct": 0.0, "total_v_flips": 0}
        return {
            "count": len(items),
            "mean_rtn_sqnr_db": round(sum(x["rtn_sqnr_db"] for x in items) / len(items), 4),
            "mean_macaq_sqnr_db": round(sum(x["macaq_sqnr_db"] for x in items) / len(items), 4),
            "mean_sqnr_gain_db": round(sum(x["sqnr_gain_db"] for x in items) / len(items), 4),
            "mean_mse_reduction_pct": round(sum(x["mse_reduction_pct"] for x in items) / len(items), 2),
            "total_v_flips": sum(int(x["v_flips"]) for x in items),
        }

    file_checksums: Dict[str, Dict[str, Any]] = {}
    for s in final_shards:
        file_checksums[s["filename"]] = {"bytes": s["bytes"], "sha256": s["sha256"]}
    for extra_name in ("config.json", "model.safetensors.index.json", "mtp.safetensors"):
        p = opts.output_dir / extra_name
        if p.exists():
            file_checksums[extra_name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    wall_seconds = round(time.monotonic() - t0, 3)
    manifest = {
        "schema_version": 1,
        "model_type": out_cfg.get("model_type", "qwen4_exp"),
        "quantization": {
            "routed_expert_bits": opts.bits,
            "dense_bits": DENSE_MACAQ_BITS,
            "embed_bits": EMBED_BITS,
            "ngram_bits": NGRAM_BITS,
            "ngram_group_size": NGRAM_GROUP_SIZE,
            "mtp_bits": MTP_BITS if state["has_mtp"] else None,
            "group_size": opts.group_size,
            "hadamard_block": opts.hadamard_block,
            "per_expert_pre_scale": True,
            "alpha": opts.alpha,
            "moe_bpw": moe_bpw,
        },
        "shards": final_shards,
        "files": file_checksums,
        "summary": {
            "all_macaq": summarize(macaq_only),
            "routed_experts": summarize(routed_only),
            "dense_macaq": summarize(dense_only),
            "total_quantized_layers": len(metrics),
            "wall_seconds": wall_seconds,
        },
        "layers": metrics,
    }
    manifest_path = opts.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    state["emitted_output_shards"] = final_shards
    state["weight_map"] = final_weight_map
    state["finalized"] = True
    save_progress(progress_path, state)

    if opts.upload_repo:
        upload_directory_to_hf(opts.output_dir, opts.upload_repo)

    return manifest


# ---------------------------------------------------------------------------
# Tiny 4-layer qwen4_exp Stand-in Checkpoint Generator & Pure-CPU Self-Test
# ---------------------------------------------------------------------------


def make_anisotropic_weight(rng: np.random.Generator, shape: Tuple[int, ...], scale: float = 0.08) -> np.ndarray:
    """Generate realistic LLM/MoE weight matrix with channel anisotropy and mild heavy tails."""
    base = rng.standard_normal(shape).astype(np.float32) * scale
    in_dim = shape[-1]
    channel_gain = rng.uniform(0.35, 1.4, size=(in_dim,)).astype(np.float32)
    outlier_cols = np.arange(0, in_dim, max(1, in_dim // 8))
    channel_gain[outlier_cols] *= rng.uniform(3.0, 5.5, size=outlier_cols.shape).astype(np.float32)
    # Inject sparse heavy-tail spikes like real Transformer/MoE weights
    spike_mask = rng.random(shape) < 0.004
    spikes = rng.standard_normal(shape).astype(np.float32) * (scale * 4.5)
    return (base + np.where(spike_mask, spikes, 0.0)) * channel_gain


def generate_qwen4_exp_standin(source_dir: Path, seed: int = 640) -> Dict[str, Any]:
    """Generate a tiny 4-layer qwen4_exp BF16/FP32-norm source checkpoint across 3 shards.

    Geometry:
      hidden_size=128, moe_intermediate_size=64, shared_expert_intermediate_size=128,
      num_experts=8, 4 layers (layers 0,1,2 = GDN linear_attn; layer 3 = QSA self_attn),
      hyper-connections (hc_attn, hc_mlp), 4-shard n-gram PLE table (16x128 each), 1 MTP layer.
    """
    source_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    hidden = 128
    moe_inter = 64
    shared_inter = 128
    num_experts = 8
    vocab = 256
    hc_rate = 2
    ngram_embed_dim = 160
    ngram_shards = 4
    ngram_rows = 16

    cfg = {
        "model_type": "qwen4_exp",
        "architectures": ["Qwen4ExpForCausalLM"],
        "hidden_size": hidden,
        "intermediate_size": shared_inter,
        "moe_intermediate_size": moe_inter,
        "shared_expert_intermediate_size": shared_inter,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "num_experts": num_experts,
        "num_experts_per_tok": 2,
        "hyper_connection_rate": hc_rate,
        "ngram_embed_dim": ngram_embed_dim,
        "ngram_num_shards": ngram_shards,
        "ngram_rows_per_shard": ngram_rows,
        "num_nextn_predict_layers": 1,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }

    def add_layer(bucket: Dict[str, RawTensor], layer_idx: int, is_full_attn: bool) -> None:
        p = f"model.layers.{layer_idx}"
        # Deliberately store norms in FP32 so pipeline casts FP32 norms -> BF16
        bucket[f"{p}.input_layernorm.weight"] = raw_f32(np.ones((hidden,), dtype=np.float32))
        bucket[f"{p}.post_attention_layernorm.weight"] = raw_f32(np.ones((hidden,), dtype=np.float32))

        if is_full_attn:
            bucket[f"{p}.self_attn.q_proj.weight"] = raw_bf16(make_anisotropic_weight(rng, (hidden, hidden)))
            bucket[f"{p}.self_attn.k_proj.weight"] = raw_bf16(make_anisotropic_weight(rng, (64, hidden)))
            bucket[f"{p}.self_attn.v_proj.weight"] = raw_bf16(make_anisotropic_weight(rng, (64, hidden)))
            bucket[f"{p}.self_attn.o_proj.weight"] = raw_bf16(make_anisotropic_weight(rng, (hidden, hidden)))
            bucket[f"{p}.self_attn.q_norm.weight"] = raw_f32(np.ones((32,), dtype=np.float32))
            bucket[f"{p}.self_attn.k_norm.weight"] = raw_f32(np.ones((32,), dtype=np.float32))
        else:
            bucket[f"{p}.linear_attn.in_proj_qkv.weight"] = raw_bf16(make_anisotropic_weight(rng, (3 * hidden, hidden)))
            bucket[f"{p}.linear_attn.in_proj_z.weight"] = raw_bf16(make_anisotropic_weight(rng, (hidden, hidden)))
            bucket[f"{p}.linear_attn.in_proj_a.weight"] = raw_bf16(rng.standard_normal((4, hidden)).astype(np.float32) * 0.05)
            bucket[f"{p}.linear_attn.in_proj_b.weight"] = raw_bf16(rng.standard_normal((4, hidden)).astype(np.float32) * 0.05)
            bucket[f"{p}.linear_attn.out_proj.weight"] = raw_bf16(make_anisotropic_weight(rng, (hidden, hidden)))
            bucket[f"{p}.linear_attn.conv1d.weight"] = raw_f32(rng.standard_normal((3 * hidden, 1, 4)).astype(np.float32) * 0.1)
            bucket[f"{p}.linear_attn.A_log"] = raw_f32(rng.uniform(-2.0, 0.5, size=(4,)).astype(np.float32))
            bucket[f"{p}.linear_attn.dt_bias"] = raw_f32(rng.uniform(-1.0, 1.0, size=(4,)).astype(np.float32))
            bucket[f"{p}.linear_attn.norm.weight"] = raw_f32(np.ones((32,), dtype=np.float32))

        for hc_name in ("hc_attn", "hc_mlp"):
            hp = f"{p}.{hc_name}"
            bucket[f"{hp}.phi_proj.weight"] = raw_bf16(make_anisotropic_weight(rng, (16, hc_rate * hidden)))
            bucket[f"{hp}.alpha_pre"] = raw_f32(np.array([0.01], dtype=np.float32))
            bucket[f"{hp}.alpha_post"] = raw_f32(np.array([0.01], dtype=np.float32))
            bucket[f"{hp}.alpha_res"] = raw_f32(np.array([0.01], dtype=np.float32))
            bucket[f"{hp}.bias_pre"] = raw_f32(np.zeros((hc_rate,), dtype=np.float32))
            bucket[f"{hp}.bias_post"] = raw_f32(np.zeros((hc_rate,), dtype=np.float32))
            bucket[f"{hp}.bias_res"] = raw_f32(np.eye(hc_rate, dtype=np.float32))

        bucket[f"{p}.mlp.gate.weight"] = raw_f32(rng.standard_normal((num_experts, hidden)).astype(np.float32) * 0.05)
        bucket[f"{p}.mlp.switch_mlp.gate_proj.weight"] = raw_bf16(
            make_anisotropic_weight(rng, (num_experts, moe_inter, hidden))
        )
        bucket[f"{p}.mlp.switch_mlp.up_proj.weight"] = raw_bf16(
            make_anisotropic_weight(rng, (num_experts, moe_inter, hidden))
        )
        bucket[f"{p}.mlp.switch_mlp.down_proj.weight"] = raw_bf16(
            make_anisotropic_weight(rng, (num_experts, hidden, moe_inter))
        )
        bucket[f"{p}.mlp.shared_expert.gate_proj.weight"] = raw_bf16(make_anisotropic_weight(rng, (shared_inter, hidden)))
        bucket[f"{p}.mlp.shared_expert.up_proj.weight"] = raw_bf16(make_anisotropic_weight(rng, (shared_inter, hidden)))
        bucket[f"{p}.mlp.shared_expert.down_proj.weight"] = raw_bf16(make_anisotropic_weight(rng, (hidden, shared_inter)))
        bucket[f"{p}.mlp.shared_expert_gate.weight"] = raw_bf16(rng.standard_normal((1, hidden)).astype(np.float32) * 0.05)

    shard1: Dict[str, RawTensor] = {
        "model.embed_tokens.weight": raw_bf16(make_anisotropic_weight(rng, (vocab, hidden), scale=0.04)),
    }
    add_layer(shard1, 0, is_full_attn=False)
    add_layer(shard1, 1, is_full_attn=False)

    shard2: Dict[str, RawTensor] = {}
    add_layer(shard2, 2, is_full_attn=False)
    add_layer(shard2, 3, is_full_attn=True)
    shard2["model.norm.weight"] = raw_f32(np.ones((hidden,), dtype=np.float32))
    shard2["lm_head.weight"] = raw_bf16(make_anisotropic_weight(rng, (vocab, hidden), scale=0.04))

    shard3: Dict[str, RawTensor] = {}
    for s in range(ngram_shards):
        shard3[f"model.ple.ple_embedding.ngram_embedding.shards.{s}.weight"] = raw_bf16(
            rng.standard_normal((ngram_rows, ngram_embed_dim)).astype(np.float32) * 0.05
        )
    # 1 MTP layer
    shard3["mtp.pre_fc_norm_embedding.weight"] = raw_f32(np.ones((hidden,), dtype=np.float32))
    shard3["mtp.pre_fc_norm_hidden.weight"] = raw_f32(np.ones((hidden,), dtype=np.float32))
    shard3["mtp.fc.weight"] = raw_bf16(make_anisotropic_weight(rng, (hidden, 2 * hidden)))
    shard3["mtp.norm.weight"] = raw_f32(np.ones((hidden,), dtype=np.float32))
    shard3["mtp.layers.0.input_layernorm.weight"] = raw_f32(np.ones((hidden,), dtype=np.float32))
    shard3["mtp.layers.0.post_attention_layernorm.weight"] = raw_f32(np.ones((hidden,), dtype=np.float32))
    shard3["mtp.layers.0.self_attn.q_proj.weight"] = raw_bf16(make_anisotropic_weight(rng, (hidden, hidden)))
    shard3["mtp.layers.0.self_attn.k_proj.weight"] = raw_bf16(make_anisotropic_weight(rng, (64, hidden)))
    shard3["mtp.layers.0.self_attn.v_proj.weight"] = raw_bf16(make_anisotropic_weight(rng, (64, hidden)))
    shard3["mtp.layers.0.self_attn.o_proj.weight"] = raw_bf16(make_anisotropic_weight(rng, (hidden, hidden)))
    shard3["mtp.layers.0.mlp.gate.weight"] = raw_f32(rng.standard_normal((num_experts, hidden)).astype(np.float32) * 0.05)
    shard3["mtp.layers.0.mlp.switch_mlp.gate_proj.weight"] = raw_bf16(
        make_anisotropic_weight(rng, (num_experts, moe_inter, hidden))
    )
    shard3["mtp.layers.0.mlp.switch_mlp.up_proj.weight"] = raw_bf16(
        make_anisotropic_weight(rng, (num_experts, moe_inter, hidden))
    )
    shard3["mtp.layers.0.mlp.switch_mlp.down_proj.weight"] = raw_bf16(
        make_anisotropic_weight(rng, (num_experts, hidden, moe_inter))
    )
    shard3["mtp.layers.0.mlp.shared_expert.gate_proj.weight"] = raw_bf16(
        make_anisotropic_weight(rng, (shared_inter, hidden))
    )
    shard3["mtp.layers.0.mlp.shared_expert.up_proj.weight"] = raw_bf16(
        make_anisotropic_weight(rng, (shared_inter, hidden))
    )
    shard3["mtp.layers.0.mlp.shared_expert.down_proj.weight"] = raw_bf16(
        make_anisotropic_weight(rng, (hidden, shared_inter))
    )
    shard3["mtp.layers.0.mlp.shared_expert_gate.weight"] = raw_bf16(
        rng.standard_normal((1, hidden)).astype(np.float32) * 0.05
    )

    shards = [
        ("model-00001-of-00003.safetensors", shard1),
        ("model-00002-of-00003.safetensors", shard2),
        ("model-00003-of-00003.safetensors", shard3),
    ]
    weight_map: Dict[str, str] = {}
    total_size = 0
    for name, tensors in shards:
        total_size += save_safetensors_file(source_dir / name, tensors, metadata={"format": "pt"})
        for k in tensors:
            weight_map[k] = name

    (source_dir / "config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")
    (source_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": weight_map}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (source_dir / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 4096}), encoding="utf-8")
    return cfg


def verify_quantized_standin(source_dir: Path, out_dir: Path, expected_bits: int) -> Dict[str, Any]:
    """Verify manifest schema, SHA-256 checksums, FP32->BF16 norm cast, SQNR gain, and forward parity."""
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))

    # 1. Exact MACaQNativeLoader schema verification
    macaq = cfg.get(MACAQ_CONFIG_KEY)
    assert isinstance(macaq, dict), "missing macaq_quantization"
    assert macaq["version"] == 1
    assert macaq["hadamard_block"] == 64
    assert "hadamard_block_size" not in macaq
    assert macaq["per_expert_pre_scale"] is True
    modules = macaq["modules"]
    assert len(modules) > 0
    for mod_name, spec in modules.items():
        assert spec["hadamard_block"] == 64, f"{mod_name}: wrong hadamard_block"
        assert "hadamard_block_size" not in spec, f"{mod_name}: forbidden typo key"
        assert spec["group_size"] == 64
        assert spec["mode"] == "affine"
        if ".switch_mlp." in mod_name:
            assert spec["bits"] == expected_bits
            assert spec["per_expert_pre_scale"] is True
        else:
            assert spec["bits"] == DENSE_MACAQ_BITS

    # 2. Verify base quantization overrides (6-bit embed/lm_head, 4-bit g32 n-gram)
    qcfg = cfg["quantization"]
    assert qcfg["model.embed_tokens"] == {"bits": 6, "group_size": 64, "mode": "affine"}
    assert qcfg["lm_head"] == {"bits": 6, "group_size": 64, "mode": "affine"}
    for s in range(4):
        assert qcfg[f"model.ple.ple_embedding.ngram_embedding.shards.{s}"] == {
            "bits": 4,
            "group_size": 32,
            "mode": "affine",
        }
    assert cfg["mlx_lm_extra_tensors"]["mtp_file"] == "mtp.safetensors"

    # 3. Verify SHA-256 checksums and optional safetensors library readability
    for fname, finfo in manifest["files"].items():
        fpath = out_dir / fname
        assert fpath.exists(), f"missing file {fname}"
        assert fpath.stat().st_size == finfo["bytes"], f"size mismatch for {fname}"
        assert sha256_file(fpath) == finfo["sha256"], f"sha256 mismatch for {fname}"
    try:
        from safetensors import safe_open  # type: ignore

        for s in manifest["shards"]:
            with safe_open(str(out_dir / s["filename"]), framework="numpy") as sf:
                assert len(list(sf.keys())) == s["tensor_count"]
    except ImportError:
        pass

    # 4. Load source and quantized tensors; verify BF16 norm cast, MTP 8-bit, and reconstruction + forward parity
    src_tensors: Dict[str, RawTensor] = {}
    for p in sorted(source_dir.glob("model-*.safetensors")):
        src_tensors.update(load_safetensors_file(p))
    out_tensors: Dict[str, RawTensor] = {}
    for s in sorted(set(idx["weight_map"].values())):
        out_tensors.update(load_safetensors_file(out_dir / s))
    mtp_tensors = load_safetensors_file(out_dir / "mtp.safetensors")

    assert "mtp.fc.weight" in mtp_tensors and mtp_tensors["mtp.fc.weight"].dtype == "U32"
    assert mtp_tensors["mtp.fc.weight"].shape == (128, (256 * 8) // 32)
    assert mtp_tensors["mtp.fc.scales"].shape == (128, 256 // 64)
    assert mtp_tensors["mtp.norm.weight"].dtype == "BF16"
    assert all(not k.startswith("mtp.") for k in out_tensors), "mtp keys must live only in mtp.safetensors"

    # FP32 norms / GDN A_log / dt_bias / router cast to BF16
    for bf16_key in (
        "model.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.linear_attn.A_log",
        "model.layers.0.linear_attn.dt_bias",
        "model.layers.0.linear_attn.conv1d.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.3.self_attn.q_norm.weight",
    ):
        assert out_tensors[bf16_key].dtype == "BF16", f"{bf16_key} expected BF16, got {out_tensors[bf16_key].dtype}"

    # Verify embed_tokens (6-bit g64) and n-gram shards (4-bit g32 unrotated, exact byte-range row layout)
    assert out_tensors["model.embed_tokens.weight"].shape == (256, (128 * 6) // 32)
    assert out_tensors["model.embed_tokens.scales"].shape == (256, 2)
    ngram_dim = int(cfg.get("ngram_embed_dim", 160))
    ngram_words = (ngram_dim * NGRAM_BITS) // 32
    ngram_groups = ngram_dim // NGRAM_GROUP_SIZE
    for s in range(4):
        base = f"model.ple.ple_embedding.ngram_embedding.shards.{s}"
        assert out_tensors[f"{base}.weight"].shape == (16, ngram_words)
        assert out_tensors[f"{base}.scales"].shape == (16, ngram_groups)
        assert out_tensors[f"{base}.biases"].shape == (16, ngram_groups)
        assert f"{base}.pre_scale" not in out_tensors
        # Verify exact byte-range single-row read matches full-shard dequantization (NGramRowStore contract)
        shard_file = out_dir / idx["weight_map"][f"{base}.weight"]
        assert idx["weight_map"][f"{base}.scales"] == shard_file.name
        assert idx["weight_map"][f"{base}.biases"] == shard_file.name
        st_hdr, data_start = read_safetensors_header(shard_file)
        w_off = st_hdr[f"{base}.weight"]["data_offsets"][0]
        s_off = st_hdr[f"{base}.scales"]["data_offsets"][0]
        b_off = st_hdr[f"{base}.biases"]["data_offsets"][0]
        row_idx = (s * 3 + 5) % 16
        with shard_file.open("rb") as f:
            f.seek(data_start + w_off + row_idx * ngram_words * 4)
            row_w = np.frombuffer(f.read(ngram_words * 4), dtype=np.dtype("<u4")).reshape(1, ngram_words)
            f.seek(data_start + s_off + row_idx * ngram_groups * 2)
            row_s = np.frombuffer(f.read(ngram_groups * 2), dtype=np.dtype("<u2")).reshape(1, ngram_groups)
            f.seek(data_start + b_off + row_idx * ngram_groups * 2)
            row_b = np.frombuffer(f.read(ngram_groups * 2), dtype=np.dtype("<u2")).reshape(1, ngram_groups)
        row_deq = dequantize_affine(row_w, row_s, row_b, bits=NGRAM_BITS, group_size=NGRAM_GROUP_SIZE)
        full_deq = dequantize_affine(
            out_tensors[f"{base}.weight"].data,
            out_tensors[f"{base}.scales"].data,
            out_tensors[f"{base}.biases"].data,
            bits=NGRAM_BITS,
            group_size=NGRAM_GROUP_SIZE,
        )
        assert np.array_equal(row_deq[0], full_deq[row_idx]), f"byte-range row mismatch on {base} row {row_idx}"

    # Verify forward parity: WHT_64(x * pre_scale) @ W_rot_hat^T == x @ W_unrot_hat^T (<= 1e-5)
    rng = np.random.default_rng(999)
    max_forward_parity_err = 0.0
    for mod_name, spec in modules.items():
        w_packed = out_tensors[f"{mod_name}.weight"].data
        s_bf16 = out_tensors[f"{mod_name}.scales"].data
        b_bf16 = out_tensors[f"{mod_name}.biases"].data
        p_bf16 = out_tensors[f"{mod_name}.pre_scale"].data
        bits = spec["bits"]
        gs = spec["group_size"]
        blk = spec["hadamard_block"]
        if spec.get("per_expert_pre_scale"):
            assert w_packed.ndim == 3 and p_bf16.ndim == 2
            e_count = w_packed.shape[0]
            in_dim = p_bf16.shape[1]
            x = rng.standard_normal((3, in_dim)).astype(np.float32)
            for e in range(e_count):
                w_rot_hat = dequantize_affine(w_packed[e], s_bf16[e], b_bf16[e], bits=bits, group_size=gs)
                pre_e = bf16_u16_to_f32(p_bf16[e])
                w_unrot_hat = wht_blocks(w_rot_hat, blk) * pre_e[None, :]
                y_macaq = wht_blocks(x * pre_e[None, :], blk) @ w_rot_hat.T
                y_dense = x @ w_unrot_hat.T
                err = float(np.max(np.abs(y_macaq - y_dense)))
                max_forward_parity_err = max(max_forward_parity_err, err)
        else:
            in_dim = p_bf16.shape[0]
            x = rng.standard_normal((3, in_dim)).astype(np.float32)
            w_rot_hat = dequantize_affine(w_packed, s_bf16, b_bf16, bits=bits, group_size=gs)
            pre = bf16_u16_to_f32(p_bf16)
            w_unrot_hat = wht_blocks(w_rot_hat, blk) * pre[None, :]
            y_macaq = wht_blocks(x * pre[None, :], blk) @ w_rot_hat.T
            y_dense = x @ w_unrot_hat.T
            err = float(np.max(np.abs(y_macaq - y_dense)))
            max_forward_parity_err = max(max_forward_parity_err, err)

    assert max_forward_parity_err <= 1e-4, f"Forward parity error too high: {max_forward_parity_err}"

    # Verify PV-MACaQ strictly beats RTN on SQNR and MSE
    routed_summary = manifest["summary"]["routed_experts"]
    dense_summary = manifest["summary"]["dense_macaq"]
    assert routed_summary["mean_sqnr_gain_db"] > 1.0, f"Expected >1 dB SQNR gain on routed experts: {routed_summary}"
    assert routed_summary["mean_mse_reduction_pct"] > 20.0, f"Expected >20% MSE reduction: {routed_summary}"
    assert dense_summary["mean_sqnr_gain_db"] > 0.5, f"Expected >0.5 dB SQNR gain on dense layers: {dense_summary}"

    return {
        "bits": expected_bits,
        "macaq_modules": len(modules),
        "shards": len(manifest["shards"]),
        "max_forward_parity_err": max_forward_parity_err,
        "routed_experts": routed_summary,
        "dense_macaq": dense_summary,
        "moe_bpw": manifest["quantization"]["moe_bpw"],
    }


def format_layer_sqnr_table(metrics: Sequence[Dict[str, Any]], max_rows: int = 12) -> str:
    """Format a Markdown per-layer SQNR before/after and MSE reduction table."""
    macaq_rows = [m for m in metrics if m.get("kind") in ("routed_expert_macaq", "dense_macaq_4bit")]
    lines = [
        "| Layer | Kind | Bits | RTN SQNR (dB) | PV-MACaQ SQNR (dB) | Gain (dB) | MSE Reduction | V-Flips |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in macaq_rows[:max_rows]:
        lines.append(
            f"| `{m['name']}` | {m['kind']} | {m['bits']} | {m['rtn_sqnr_db']:.2f} | "
            f"{m['macaq_sqnr_db']:.2f} | +{m['sqnr_gain_db']:.2f} | "
            f"{m['mse_reduction_pct']:.1f}% | {m['v_flips']} |"
        )
    if len(macaq_rows) > max_rows:
        lines.append(f"| _... ({len(macaq_rows) - max_rows} more layers in manifest.json)_ | | | | | | | |")
    return "\n".join(lines)


def run_self_test() -> int:
    """Run comprehensive pure-CPU self-test covering pack/unpack, 2/3/4-bit stand-in, and restartability."""
    rng = np.random.default_rng(42)
    # 1. Exact bit-packing round-trip across 2, 3, 4, 6, 8 bits
    for bits in (2, 3, 4, 6, 8):
        codes = rng.integers(0, 1 << bits, size=(5, 128), dtype=np.uint8)
        packed = pack_affine_codes(codes, bits)
        unpacked = unpack_affine_codes(packed, bits)
        assert np.array_equal(codes, unpacked), f"pack/unpack mismatch for {bits}-bit"

    # 2. WHT orthogonality and Sylvester matrix equivalence check for block 64
    x = rng.standard_normal((7, 128)).astype(np.float32)
    h64 = sylvester_hadamard(64).astype(np.float64)
    x_fwht = wht_blocks(x, 64)
    x_mat = (x.astype(np.float64).reshape(-1, 64) @ h64).reshape(x.shape)
    assert float(np.max(np.abs(x_fwht - x_mat))) < 1e-5, "FWHT-64 disagrees with Sylvester matrix"
    x_rt = wht_blocks(x_fwht, 64)
    assert float(np.max(np.abs(x - x_rt))) < 1e-5, "WHT-64 involution failed"

    results: List[Dict[str, Any]] = []
    q2_layers: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="qwen4-exp-macaq-selftest-") as tmp:
        root = Path(tmp)
        src_dir = root / "standin_src"
        generate_qwen4_exp_standin(src_dir, seed=640)

        for bits in (2, 3, 4):
            out_dir = root / f"standin_q{bits}"
            if bits == 2:
                # Exercise shard-streamed restartability: process 1 shard, stop, resume the rest!
                partial = run_pipeline(
                    PipelineOptions(source=str(src_dir), output_dir=out_dir, bits=bits, max_shards_per_run=1)
                )
                assert partial["finalized"] is False and partial["completed_source_shards"] == 1
                assert (out_dir / "progress.json").exists()
                resumed = run_pipeline(PipelineOptions(source=str(src_dir), output_dir=out_dir, bits=bits, resume=True))
                q2_layers = list(resumed.get("layers", []))
            else:
                run_pipeline(PipelineOptions(source=str(src_dir), output_dir=out_dir, bits=bits, workers=2))

            verdict = verify_quantized_standin(src_dir, out_dir, expected_bits=bits)
            results.append(verdict)

        # 3. Verify --delete-source-shards on a copy of standin_src
        src_del = root / "standin_src_del"
        shutil.copytree(src_dir, src_del)
        out_del = root / "standin_q2_del"
        run_pipeline(
            PipelineOptions(source=str(src_del), output_dir=out_del, bits=2, delete_source_shards=True)
        )
        assert list(src_del.glob("*.safetensors")) == [], "delete_source_shards did not remove source shards"
        verify_quantized_standin(src_dir, out_del, expected_bits=2)

        # 4. Verify unstacked HF experts split across 2 shards + resume stacks into switch_mlp
        src_unstacked = root / "unstacked_src"
        src_unstacked.mkdir(parents=True, exist_ok=True)
        (src_unstacked / "config.json").write_text(
            json.dumps({"model_type": "qwen4_exp", "hidden_size": 128, "num_experts": 4, "num_hidden_layers": 1}),
            encoding="utf-8",
        )
        sh_a: Dict[str, RawTensor] = {}
        sh_b: Dict[str, RawTensor] = {}
        for e in range(4):
            w_g = raw_bf16(make_anisotropic_weight(rng, (64, 128)))
            (sh_a if e < 2 else sh_b)[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = w_g
        save_safetensors_file(src_unstacked / "model-00001-of-00002.safetensors", sh_a)
        save_safetensors_file(src_unstacked / "model-00002-of-00002.safetensors", sh_b)
        out_unstacked = root / "unstacked_out"
        p_un = run_pipeline(
            PipelineOptions(source=str(src_unstacked), output_dir=out_unstacked, bits=2, max_shards_per_run=1)
        )
        assert p_un["finalized"] is False and (out_unstacked / "_pending_experts.safetensors").exists()
        run_pipeline(PipelineOptions(source=str(src_unstacked), output_dir=out_unstacked, bits=2, resume=True))
        assert not (out_unstacked / "_pending_experts.safetensors").exists()
        un_cfg = json.loads((out_unstacked / "config.json").read_text(encoding="utf-8"))
        un_spec = un_cfg[MACAQ_CONFIG_KEY]["modules"]["model.layers.0.mlp.switch_mlp.gate_proj"]
        assert un_spec["bits"] == 2 and un_spec["hadamard_block"] == 64 and un_spec["per_expert_pre_scale"] is True

    # Print clean Markdown + JSON summary
    print("### Qwen4Exp PV-MACaQ Stand-in Self-Test Summary (4L, H=128, E=8, block=64, g=64)\n")
    print("| Bits | MoE BPW | Routed RTN SQNR (dB) | Routed PV-MACaQ SQNR (dB) | Gain (dB) | MSE Reduction | Dense 4b Gain (dB) | Max Fwd Parity Err |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        re_s = r["routed_experts"]
        dn_s = r["dense_macaq"]
        print(
            f"| {r['bits']} | {r['moe_bpw']:.3f} | {re_s['mean_rtn_sqnr_db']:.2f} | "
            f"{re_s['mean_macaq_sqnr_db']:.2f} | +{re_s['mean_sqnr_gain_db']:.2f} | "
            f"{re_s['mean_mse_reduction_pct']:.1f}% | +{dn_s['mean_sqnr_gain_db']:.2f} | "
            f"{r['max_forward_parity_err']:.2e} |"
        )
    if q2_layers:
        print("\n#### Sample Per-Layer SQNR / MSE Reduction (2-bit Routed / 4-bit Dense)\n")
        print(format_layer_sqnr_table(q2_layers, max_rows=8))
    print("\n```json")
    print(json.dumps({"status": "PASS", "results": results}, indent=2))
    print("```")
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Shard-streamed PV-MACaQ 2/3/4-bit quantization pipeline for Qwen3.8-Flash-Next (qwen4_exp)."
    )
    parser.add_argument("--source", type=str, help="Local source checkpoint dir or HF repo id (e.g. Qwen/Qwen3.8-Flash-Next)")
    parser.add_argument("--output", type=str, help="Destination output directory for quantized checkpoint")
    parser.add_argument("--bits", type=int, choices=[2, 3, 4], default=2, help="Routed-expert PV-MACaQ bit width (default: 2)")
    parser.add_argument("--group-size", type=int, default=GROUP_SIZE_DEFAULT, help="MACaQ affine group size (default: 64)")
    parser.add_argument("--hadamard-block", type=int, default=HADAMARD_BLOCK_DEFAULT, help="WHT block size (default: 64)")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Pre-scale balancing exponent alpha (default: 0.75)")
    parser.add_argument("--v-steps", type=int, default=8, help="Max +-1 V-step block-Hessian polish sweeps (default: 8)")
    parser.add_argument("--max-shard-gb", type=float, default=4.5, help="Output shard size cap in GB, <= 5.0 (default: 4.5)")
    parser.add_argument("--delete-source-shards", action="store_true", help="Delete each source shard after quantizing")
    parser.add_argument("--resume", action="store_true", help="Resume from <output>/progress.json")
    parser.add_argument("--upload-repo", type=str, default=None, help="Optional HF repo to upload finalized output (uses HF_TOKEN env)")
    parser.add_argument("--standin", type=str, default=None, help="Generate and quantize a tiny 4-layer qwen4_exp stand-in into this dir")
    parser.add_argument("--self-test", action="store_true", help="Run pure-CPU end-to-end stand-in verification across 2/3/4-bit + resume")
    parser.add_argument("--workers", type=int, default=1, help="Worker threads for per-expert quantization (default: 1)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.standin:
        out_root = Path(args.standin)
        src_dir = out_root / "_standin_source"
        out_dir = out_root / "quantized"
        generate_qwen4_exp_standin(src_dir, seed=640)
        opts = PipelineOptions(
            source=str(src_dir),
            output_dir=out_dir,
            bits=args.bits,
            group_size=args.group_size,
            hadamard_block=args.hadamard_block,
            alpha=args.alpha,
            v_steps=args.v_steps,
            max_shard_gb=args.max_shard_gb,
            delete_source_shards=args.delete_source_shards,
            resume=args.resume,
            upload_repo=args.upload_repo,
            workers=args.workers,
        )
        run_pipeline(opts)
        verdict = verify_quantized_standin(src_dir, out_dir, expected_bits=args.bits)
        print(json.dumps({"status": "PASS", "output_dir": str(out_dir), "verdict": verdict}, indent=2))
        return 0

    if not args.source or not args.output:
        raise SystemExit("Provide --source and --output, or use --standin <dir> or --self-test")

    opts = PipelineOptions(
        source=args.source,
        output_dir=Path(args.output),
        bits=args.bits,
        group_size=args.group_size,
        hadamard_block=args.hadamard_block,
        alpha=args.alpha,
        v_steps=args.v_steps,
        max_shard_gb=args.max_shard_gb,
        delete_source_shards=args.delete_source_shards,
        resume=args.resume,
        upload_repo=args.upload_repo,
        workers=args.workers,
    )
    manifest = run_pipeline(opts)
    if isinstance(manifest.get("layers"), list) and manifest["layers"]:
        print(format_layer_sqnr_table(manifest["layers"], max_rows=16))
        print()
    print(json.dumps(manifest.get("summary", manifest), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
