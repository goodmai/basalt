#!/usr/bin/env python3
"""Turbo-PHOTON Colab acceleration ops for Blackwell G4 / H100 / A100 (#1351).

Drop-in acceleration primitives for ``photon_upcycle_gemma4_12b_16x_v2.py``:
1. ``fused_chunked_ce_kl_softcap``: Zero-[B*T, V] online-softmax chunked CE +
   forward/reverse/JSD/skew-RKL + teacher-filtered unlikelihood with Gemma-4
   logit softcapping (``c * tanh(x / c)``). Uses fused Triton kernels on CUDA
   when available and an exact vocab-tiled PyTorch fallback otherwise.
2. ``compute_rho1_token_weights``: Rho-1 selective token weighting focusing
   gradients on high excess-loss tokens while strictly preserving 100% relative
   weight on ``copy_ans_mask`` and chunk-boundary tokens, mean-normalized to 1.0.
3. ``apply_student_fp8_dynamic``: Safe ``torchao`` FP8 dynamic-activation/weight
   wrapper for the 48-layer PHOTON trunk on Blackwell G4, strictly skipping
   norms, bridges/chunkers/converters, sparse copy bypass, gate/sink scalars,
   embeddings/lm_head, LoRA adapters, and DoRA magnitudes.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - local macOS stdlib-only environments
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


DEFAULT_FP8_SKIP_SUBSTRINGS: Tuple[str, ...] = (
    "norm",
    "layernorm",
    "bridge",
    "chunker",
    "converter",
    "emeans",
    "sparse_copy_bypass",
    "gate_alpha",
    "sink_logit",
    "lm_head",
    "embed_tokens",
    "lora_",
    "magnitude",
)


# ---------------------------------------------------------------------------
# Pure-Python helpers (testable without torch on macOS)
# ---------------------------------------------------------------------------


def is_fp8_skipped_name(
    fqn: str,
    skip_substrings: Sequence[str] = DEFAULT_FP8_SKIP_SUBSTRINGS,
) -> bool:
    """Return True if ``fqn`` matches any protected substring (case-insensitive)."""
    low = fqn.lower()
    for sub in skip_substrings:
        if sub and sub.lower() in low:
            return True
    return False


def audit_fp8_eligible_names(
    named_linears: Sequence[Tuple[str, int, int]],
    skip_substrings: Sequence[str] = DEFAULT_FP8_SKIP_SUBSTRINGS,
    min_alignment: int = 16,
) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Pure-Python audit of ``(fqn, in_features, out_features)`` linear descriptors.

    Returns ``(eligible_names, skipped_name_reasons)``.
    """
    eligible: List[str] = []
    skipped: List[Tuple[str, str]] = []
    for fqn, in_f, out_f in named_linears:
        if is_fp8_skipped_name(fqn, skip_substrings):
            skipped.append((fqn, "skip_substring"))
        elif min_alignment > 0 and (
            in_f < min_alignment
            or out_f < min_alignment
            or (in_f % min_alignment) != 0
            or (out_f % min_alignment) != 0
        ):
            skipped.append((fqn, f"unaligned({in_f}x{out_f},align={min_alignment})"))
        else:
            eligible.append(fqn)
    return eligible, skipped


def compute_rho1_token_weights_py(
    student_ce: Sequence[float],
    teacher_ce_or_entropy: Optional[Sequence[float]] = None,
    top_frac: float = 0.5,
    min_weight: float = 0.1,
    copy_ans_mask: Optional[Sequence[bool]] = None,
    boundary_mask: Optional[Sequence[bool]] = None,
    *,
    boundary_stride: int = 0,
    base_weights: Optional[Sequence[float]] = None,
    eps: float = 1e-8,
) -> List[float]:
    """Pure-Python reference for Rho-1 selective token weighting."""
    n = len(student_ce)
    if n == 0:
        return []
    if not math.isfinite(top_frac) or top_frac < 0.0 or top_frac > 1.0:
        raise ValueError(f"top_frac must be in [0, 1], got {top_frac}")
    if not math.isfinite(min_weight) or min_weight < 0.0 or min_weight > 1.0:
        raise ValueError(f"min_weight must be in [0, 1], got {min_weight}")
    if teacher_ce_or_entropy is not None and len(teacher_ce_or_entropy) != n:
        raise ValueError("teacher_ce_or_entropy length mismatch")
    if copy_ans_mask is not None and len(copy_ans_mask) != n:
        raise ValueError("copy_ans_mask length mismatch")
    if boundary_mask is not None and len(boundary_mask) != n:
        raise ValueError("boundary_mask length mismatch")
    if base_weights is not None and len(base_weights) != n:
        raise ValueError("base_weights length mismatch")

    scores: List[float] = []
    for i in range(n):
        s_val = float(student_ce[i])
        t_val = float(teacher_ce_or_entropy[i]) if teacher_ce_or_entropy is not None else 0.0
        diff = s_val - t_val
        scores.append(diff if math.isfinite(diff) else -math.inf)

    selected = [False] * n
    if top_frac >= 1.0:
        k = n
    elif top_frac <= 0.0:
        k = 0
    else:
        k = min(n, int(math.ceil(n * top_frac)))

    if k > 0:
        ranked = sorted(range(n), key=lambda idx: (-scores[idx], idx))
        for idx in ranked[:k]:
            selected[idx] = True

    for i in range(n):
        if copy_ans_mask is not None and bool(copy_ans_mask[i]):
            selected[i] = True
        if boundary_mask is not None and bool(boundary_mask[i]):
            selected[i] = True
        if boundary_stride > 0 and (i % boundary_stride == 0):
            selected[i] = True

    raw = [1.0 if sel else float(min_weight) for sel in selected]
    mean_w = sum(raw) / float(n)
    if mean_w > eps:
        weights = [w / mean_w for w in raw]
    else:
        weights = [0.0] * n

    if base_weights is not None:
        weights = [w * float(bw) for w, bw in zip(weights, base_weights)]
    return weights


def _softcap_py(x: float, cap: float) -> float:
    if cap <= 0.0:
        return x
    return cap * math.tanh(x / cap)


def online_softcap_ce_kl_reference_py(
    pred_hidden: Sequence[Sequence[float]],
    head_weight: Sequence[Sequence[float]],
    targets: Sequence[int],
    top_indices: Sequence[Sequence[int]],
    top_probs: Sequence[Sequence[float]],
    *,
    softcap: float = 30.0,
    temperature: float = 1.0,
    vocab_tile_size: int = 4,
    jsd_weight: float = 0.0,
    srkl_weight: float = 0.0,
    srkl_skew: float = 0.10,
    tok_weights: Optional[Sequence[float]] = None,
    ul_neg_ids: Optional[Sequence[Sequence[int]]] = None,
    ul_neg_mask: Optional[Sequence[Sequence[bool]]] = None,
    kl_direction: str = "forward",
) -> Dict[str, float]:
    """Pure-Python online-softmax tiled reference matching ``fused_chunked_ce_kl_softcap``."""
    n = len(pred_hidden)
    v_size = len(head_weight)
    if n == 0 or v_size == 0:
        return {"ce": 0.0, "kl": 0.0, "jsd": 0.0, "srkl": 0.0, "ul": 0.0, "rkl": 0.0}
    tile = max(1, int(vocab_tile_size))
    weights = [float(w) for w in tok_weights] if tok_weights is not None else [1.0] * n
    denom = max(1.0, sum(weights)) if tok_weights is not None else float(n)
    has_ul = ul_neg_ids is not None and ul_neg_mask is not None
    lam = max(1e-3, min(0.5, float(srkl_skew)))

    ce_sum = 0.0
    kl_sum = 0.0
    rkl_sum = 0.0
    jsd_sum = 0.0
    srkl_sum = 0.0
    ul_sum = 0.0

    for i in range(n):
        h = pred_hidden[i]
        m_t = -math.inf
        l_t = 0.0
        m_1 = -math.inf
        l_1 = 0.0
        for v0 in range(0, v_size, tile):
            v1 = min(v_size, v0 + tile)
            z_tile = [
                _softcap_py(sum(a * b for a, b in zip(h, head_weight[v])), softcap)
                for v in range(v0, v1)
            ]
            s_tile = [z / temperature for z in z_tile] if temperature != 1.0 else z_tile
            tm = max(s_tile)
            nm = max(m_t, tm)
            scale = 0.0 if l_t == 0.0 else math.exp(m_t - nm)
            l_t = l_t * scale + sum(math.exp(s - nm) for s in s_tile)
            m_t = nm
            if temperature != 1.0:
                tm1 = max(z_tile)
                nm1 = max(m_1, tm1)
                scale1 = 0.0 if l_1 == 0.0 else math.exp(m_1 - nm1)
                l_1 = l_1 * scale1 + sum(math.exp(z - nm1) for z in z_tile)
                m_1 = nm1

        lse_t = m_t + math.log(l_t)
        lse_1 = (m_1 + math.log(l_1)) if temperature != 1.0 else lse_t

        t_id = int(targets[i])
        z_tgt = _softcap_py(sum(a * b for a, b in zip(h, head_weight[t_id])), softcap)
        ce_tok = lse_1 - z_tgt
        wi = weights[i]
        ce_sum += ce_tok * wi

        log_p_k = [
            (_softcap_py(sum(a * b for a, b in zip(h, head_weight[int(vid)])), softcap) / temperature) - lse_t
            for vid in top_indices[i]
        ]
        q_k = [max(1e-9, float(q)) for q in top_probs[i]]
        q_tail = max(1e-9, 1.0 - min(1.0, sum(q_k)))
        p_k = [math.exp(lp) for lp in log_p_k]
        p_tail = max(1e-9, 1.0 - min(1.0 - 1e-7, sum(p_k)))
        log_p_tail = math.log(p_tail)
        log_q_tail = math.log(q_tail)

        fwd_k = sum(q * (math.log(q) - lp) for q, lp in zip(q_k, log_p_k))
        fwd_tail = q_tail * (log_q_tail - log_p_tail)
        rev_k = sum(p * (lp - math.log(q)) for p, lp, q in zip(p_k, log_p_k, q_k))
        rev_tail = p_tail * (log_p_tail - log_q_tail)

        t2 = temperature * temperature
        rkl_sum += (rev_k + rev_tail) * wi * t2
        if kl_direction == "reverse":
            kl_sum += (rev_k + rev_tail) * wi * t2
        else:
            kl_sum += (fwd_k + fwd_tail) * wi * t2

        if jsd_weight > 0.0:
            m_k = [max(1e-9, 0.5 * (q + p)) for q, p in zip(q_k, p_k)]
            m_tail = max(1e-9, 0.5 * (q_tail + p_tail))
            lm_k = [math.log(m) for m in m_k]
            lm_tail = math.log(m_tail)
            jsd_fwd = sum(q * (math.log(q) - lm) for q, lm in zip(q_k, lm_k)) + q_tail * (log_q_tail - lm_tail)
            jsd_rev = sum(p * (lp - lm) for p, lp, lm in zip(p_k, log_p_k, lm_k)) + p_tail * (log_p_tail - lm_tail)
            jsd_sum += (0.5 * (jsd_fwd + jsd_rev)) * wi * t2

        if srkl_weight > 0.0:
            q_sk_k = [max(1e-9, (1.0 - lam) * q + lam * p) for q, p in zip(q_k, p_k)]
            q_sk_tail = max(1e-9, (1.0 - lam) * q_tail + lam * p_tail)
            sk_k = sum(p * (lp - math.log(qs)) for p, lp, qs in zip(p_k, log_p_k, q_sk_k))
            sk_tail = p_tail * (log_p_tail - math.log(q_sk_tail))
            srkl_sum += (sk_k + sk_tail) * wi * t2

        if has_ul:
            assert ul_neg_ids is not None and ul_neg_mask is not None
            ul_tok = 0.0
            for nid, nm_flag in zip(ul_neg_ids[i], ul_neg_mask[i]):
                if nm_flag:
                    z_n = _softcap_py(sum(a * b for a, b in zip(h, head_weight[int(nid)])), softcap)
                    p_n = math.exp((z_n / temperature) - lse_t)
                    ul_tok += -math.log(max(1e-4, 1.0 - p_n))
            ul_sum += ul_tok

    return {
        "ce": ce_sum / denom,
        "kl": kl_sum / denom,
        "jsd": jsd_sum / denom,
        "srkl": srkl_sum / denom,
        "ul": ul_sum / float(max(1, n)),
        "rkl": rkl_sum / denom,
    }


# ---------------------------------------------------------------------------
# Triton fused kernels (loaded only when Triton is installed)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _triton_online_lse_softcap_tile_kernel(
        raw_ptr,
        m_t_ptr,
        l_t_ptr,
        m_1_ptr,
        l_1_ptr,
        M,
        N,
        stride_rm,
        stride_rn,
        softcap,
        inv_temp,
        HAS_SOFTCAP: tl.constexpr,
        TRACK_UNSCALED: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= M:
            return
        m_t = tl.load(m_t_ptr + row)
        l_t = tl.load(l_t_ptr + row)
        if TRACK_UNSCALED:
            m_1 = tl.load(m_1_ptr + row)
            l_1 = tl.load(l_1_ptr + row)

        row_ptr = raw_ptr + row * stride_rm
        for col_start in range(0, N, BLOCK_N):
            cols = col_start + tl.arange(0, BLOCK_N)
            mask = cols < N
            r = tl.load(row_ptr + cols * stride_rn, mask=mask, other=0.0).to(tl.float32)
            if HAS_SOFTCAP:
                u = r / softcap
                au = tl.abs(u)
                e = tl.exp(-2.0 * au)
                t_pos = (1.0 - e) / (1.0 + e)
                t_small = u * (1.0 - u * u * (1.0 / 3.0))
                t_val = tl.where(au < 1e-3, t_small, tl.where(u >= 0.0, t_pos, -t_pos))
                z = softcap * t_val
            else:
                z = r

            if TRACK_UNSCALED:
                s = z * inv_temp
            else:
                s = z

            s_masked = tl.where(mask, s, -float("inf"))
            tile_m_t = tl.max(s_masked, axis=0)
            new_m_t = tl.maximum(m_t, tile_m_t)
            m_diff_t = tl.where(l_t == 0.0, 0.0, m_t - new_m_t)
            scale_t = tl.where(l_t == 0.0, 0.0, tl.exp(m_diff_t))
            l_t = l_t * scale_t + tl.sum(tl.where(mask, tl.exp(s_masked - new_m_t), 0.0), axis=0)
            m_t = new_m_t

            if TRACK_UNSCALED:
                z_masked = tl.where(mask, z, -float("inf"))
                tile_m_1 = tl.max(z_masked, axis=0)
                new_m_1 = tl.maximum(m_1, tile_m_1)
                m_diff_1 = tl.where(l_1 == 0.0, 0.0, m_1 - new_m_1)
                scale_1 = tl.where(l_1 == 0.0, 0.0, tl.exp(m_diff_1))
                l_1 = l_1 * scale_1 + tl.sum(tl.where(mask, tl.exp(z_masked - new_m_1), 0.0), axis=0)
                m_1 = new_m_1

        tl.store(m_t_ptr + row, m_t)
        tl.store(l_t_ptr + row, l_t)
        if TRACK_UNSCALED:
            tl.store(m_1_ptr + row, m_1)
            tl.store(l_1_ptr + row, l_1)

    @triton.jit
    def _triton_softcap_prob_grad_tile_kernel(
        raw_ptr,
        out_ptr,
        lse_t_ptr,
        alpha_t_ptr,
        lse_1_ptr,
        alpha_1_ptr,
        M,
        N,
        stride_rm,
        stride_rn,
        stride_om,
        stride_on,
        softcap,
        inv_temp,
        HAS_SOFTCAP: tl.constexpr,
        TRACK_UNSCALED: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (row < M) & (cols < N)

        r = tl.load(raw_ptr + row * stride_rm + cols * stride_rn, mask=mask, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            u = r / softcap
            au = tl.abs(u)
            e = tl.exp(-2.0 * au)
            t_pos = (1.0 - e) / (1.0 + e)
            t_small = u * (1.0 - u * u * (1.0 / 3.0))
            t_val = tl.where(au < 1e-3, t_small, tl.where(u >= 0.0, t_pos, -t_pos))
            z = softcap * t_val
            g_cap = 1.0 - t_val * t_val
        else:
            z = r
            g_cap = 1.0

        lse_t = tl.load(lse_t_ptr + row, mask=row < M, other=0.0)
        a_t = tl.load(alpha_t_ptr + row, mask=row < M, other=0.0)
        if TRACK_UNSCALED:
            s = z * inv_temp
            lse_1 = tl.load(lse_1_ptr + row, mask=row < M, other=0.0)
            a_1 = tl.load(alpha_1_ptr + row, mask=row < M, other=0.0)
            d = (a_t * tl.exp(s - lse_t) + a_1 * tl.exp(z - lse_1)) * g_cap
        else:
            d = (a_t * tl.exp(z - lse_t)) * g_cap

        tl.store(
            out_ptr + row * stride_om + cols * stride_on,
            d.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _triton_fused_lse_softcap_fwd_kernel(
        h_ptr,
        w_ptr,
        lse_t_ptr,
        lse_1_ptr,
        M,
        V,
        D,
        stride_hm,
        stride_hd,
        stride_wv,
        stride_wd,
        softcap,
        inv_temp,
        HAS_SOFTCAP: tl.constexpr,
        TRACK_UNSCALED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M

        m_t = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_t = tl.zeros((BLOCK_M,), dtype=tl.float32)
        if TRACK_UNSCALED:
            m_1 = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
            l_1 = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for v_start in range(0, V, BLOCK_N):
            offs_n = v_start + tl.arange(0, BLOCK_N)
            mask_n = offs_n < V
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k_start in range(0, D, BLOCK_K):
                offs_k = k_start + tl.arange(0, BLOCK_K)
                mask_k = offs_k < D
                h_blk = tl.load(
                    h_ptr + offs_m[:, None] * stride_hm + offs_k[None, :] * stride_hd,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                w_blk = tl.load(
                    w_ptr + offs_n[:, None] * stride_wv + offs_k[None, :] * stride_wd,
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                )
                acc = tl.dot(h_blk, tl.trans(w_blk), acc, input_precision="ieee")

            if HAS_SOFTCAP:
                u = acc / softcap
                au = tl.abs(u)
                e = tl.exp(-2.0 * au)
                t_pos = (1.0 - e) / (1.0 + e)
                t_small = u * (1.0 - u * u * (1.0 / 3.0))
                t_val = tl.where(au < 1e-3, t_small, tl.where(u >= 0.0, t_pos, -t_pos))
                z = softcap * t_val
            else:
                z = acc

            if TRACK_UNSCALED:
                s = z * inv_temp
            else:
                s = z

            s_masked = tl.where(mask_n[None, :], s, -float("inf"))
            tile_m_t = tl.max(s_masked, axis=1)
            new_m_t = tl.maximum(m_t, tile_m_t)
            m_diff_t = tl.where(l_t == 0.0, 0.0, m_t - new_m_t)
            scale_t = tl.where(l_t == 0.0, 0.0, tl.exp(m_diff_t))
            l_t = l_t * scale_t + tl.sum(
                tl.where(mask_n[None, :], tl.exp(s_masked - new_m_t[:, None]), 0.0),
                axis=1,
            )
            m_t = new_m_t

            if TRACK_UNSCALED:
                z_masked = tl.where(mask_n[None, :], z, -float("inf"))
                tile_m_1 = tl.max(z_masked, axis=1)
                new_m_1 = tl.maximum(m_1, tile_m_1)
                m_diff_1 = tl.where(l_1 == 0.0, 0.0, m_1 - new_m_1)
                scale_1 = tl.where(l_1 == 0.0, 0.0, tl.exp(m_diff_1))
                l_1 = l_1 * scale_1 + tl.sum(
                    tl.where(mask_n[None, :], tl.exp(z_masked - new_m_1[:, None]), 0.0),
                    axis=1,
                )
                m_1 = new_m_1

        tl.store(lse_t_ptr + offs_m, m_t + tl.log(l_t), mask=mask_m)
        if TRACK_UNSCALED:
            tl.store(lse_1_ptr + offs_m, m_1 + tl.log(l_1), mask=mask_m)


# ---------------------------------------------------------------------------
# PyTorch + Triton Online-Softmax Softcapped CE + KL + JSD + Skew-RKL + UL
# ---------------------------------------------------------------------------


def _require_torch() -> None:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for tensor operations in turbo_photon_ops.")


def _softcap_tensor(logits: Any, cap: float) -> Any:
    if cap <= 0.0:
        return logits
    return cap * torch.tanh(logits / cap)


def _softcap_grad_factor(z: Any, cap: float) -> Any:
    if cap <= 0.0:
        return torch.ones_like(z)
    u = z / cap
    return 1.0 - u * u


def _resolve_backend(backend: str, tensor: Any) -> str:
    if backend not in ("auto", "triton_tiled", "triton_gemm", "pytorch_tiled"):
        raise ValueError(f"Unsupported backend={backend!r}")
    cuda_triton_ok = HAS_TRITON and tensor.is_cuda and torch.cuda.is_available()
    if backend == "auto":
        return "triton_tiled" if cuda_triton_ok else "pytorch_tiled"
    if backend in ("triton_tiled", "triton_gemm") and not cuda_triton_ok:
        return "pytorch_tiled"
    return backend


def _compute_online_lse_chunk(
    h_c: Any,
    head_weight: Any,
    softcap: float,
    temperature: float,
    vocab_tile_size: int,
    backend: str,
) -> Tuple[Any, Optional[Any]]:
    """Compute exact FP32 ``(lse_T, lse_1)`` for a token chunk without ``[M, V]`` HBM."""
    m = h_c.shape[0]
    v_size, d = head_weight.shape
    track_unscaled = temperature != 1.0
    inv_temp = 1.0 / float(temperature)
    h_cast = h_c.to(head_weight.dtype).contiguous()

    if backend == "triton_gemm" and HAS_TRITON and h_cast.is_cuda:
        w_cont = head_weight.contiguous()
        lse_t = torch.empty((m,), device=h_cast.device, dtype=torch.float32)
        lse_1 = torch.empty((m,), device=h_cast.device, dtype=torch.float32) if track_unscaled else lse_t
        grid = (triton.cdiv(m, 32),)
        _triton_fused_lse_softcap_fwd_kernel[grid](
            h_cast,
            w_cont,
            lse_t,
            lse_1,
            m,
            v_size,
            d,
            h_cast.stride(0),
            h_cast.stride(1),
            w_cont.stride(0),
            w_cont.stride(1),
            float(softcap),
            inv_temp,
            HAS_SOFTCAP=(softcap > 0.0),
            TRACK_UNSCALED=track_unscaled,
            BLOCK_M=32,
            BLOCK_N=64,
            BLOCK_K=64,
        )
        return lse_t, (lse_1 if track_unscaled else None)

    use_triton_tile = backend == "triton_tiled" and HAS_TRITON and h_cast.is_cuda
    m_t = torch.full((m,), -float("inf"), device=h_cast.device, dtype=torch.float32)
    l_t = torch.zeros((m,), device=h_cast.device, dtype=torch.float32)
    m_1 = torch.full((m,), -float("inf"), device=h_cast.device, dtype=torch.float32) if track_unscaled else m_t
    l_1 = torch.zeros((m,), device=h_cast.device, dtype=torch.float32) if track_unscaled else l_t

    v_step = max(64, int(vocab_tile_size))
    for v0 in range(0, v_size, v_step):
        v1 = min(v_size, v0 + v_step)
        w_tile = head_weight[v0:v1]
        raw_tile = F.linear(h_cast, w_tile)
        if use_triton_tile:
            _triton_online_lse_softcap_tile_kernel[(m,)](
                raw_tile,
                m_t,
                l_t,
                m_1,
                l_1,
                m,
                v1 - v0,
                raw_tile.stride(0),
                raw_tile.stride(1),
                float(softcap),
                inv_temp,
                HAS_SOFTCAP=(softcap > 0.0),
                TRACK_UNSCALED=track_unscaled,
                BLOCK_N=1024,
            )
        else:
            z_tile = _softcap_tensor(raw_tile.float(), softcap)
            s_tile = z_tile * inv_temp if track_unscaled else z_tile
            tile_m_t = s_tile.max(dim=-1).values
            new_m_t = torch.maximum(m_t, tile_m_t)
            m_diff_t = torch.where(l_t == 0.0, torch.zeros_like(m_t), m_t - new_m_t)
            scale_t = torch.where(l_t == 0.0, torch.zeros_like(l_t), torch.exp(m_diff_t))
            l_t = l_t * scale_t + torch.exp(s_tile - new_m_t.unsqueeze(-1)).sum(dim=-1)
            m_t = new_m_t
            if track_unscaled:
                tile_m_1 = z_tile.max(dim=-1).values
                new_m_1 = torch.maximum(m_1, tile_m_1)
                m_diff_1 = torch.where(l_1 == 0.0, torch.zeros_like(m_1), m_1 - new_m_1)
                scale_1 = torch.where(l_1 == 0.0, torch.zeros_like(l_1), torch.exp(m_diff_1))
                l_1 = l_1 * scale_1 + torch.exp(z_tile - new_m_1.unsqueeze(-1)).sum(dim=-1)
                m_1 = new_m_1

    lse_t = m_t + torch.log(l_t)
    lse_1 = (m_1 + torch.log(l_1)) if track_unscaled else None
    return lse_t, lse_1


def _sparse_gather_raw_logits_1d(h: Any, head_weight: Any, indices: Any, sub_chunk: int = 256) -> Any:
    """Compute ``<h[n], W[indices[n]]>`` in FP32 without large temporary tensors."""
    n = h.shape[0]
    out = torch.empty((n,), device=h.device, dtype=torch.float32)
    h_cast = h.to(head_weight.dtype)
    step = max(1, int(sub_chunk))
    for s in range(0, n, step):
        e = min(n, s + step)
        w_sel = head_weight.index_select(0, indices[s:e])
        out[s:e] = (h_cast[s:e] * w_sel).sum(dim=-1).to(head_weight.dtype).float()
    return out


def _sparse_gather_raw_logits_2d(h: Any, head_weight: Any, indices: Any, sub_chunk: int = 64) -> Any:
    """Compute ``<h[n], W[indices[n, k]]>`` in FP32 with bounded O(sub_chunk * K * D) RAM."""
    n, k = indices.shape
    out = torch.empty((n, k), device=h.device, dtype=torch.float32)
    h_cast = h.to(head_weight.dtype)
    step = max(1, int(sub_chunk))
    for s in range(0, n, step):
        e = min(n, s + step)
        idx_sub = indices[s:e]
        w_sub = head_weight.index_select(0, idx_sub.reshape(-1)).view(e - s, k, -1)
        out[s:e] = torch.bmm(w_sub, h_cast[s:e].unsqueeze(-1)).squeeze(-1).float()
    return out


def _evaluate_sparse_losses(
    z_tgt: Any,
    lse_1: Any,
    s_k: Any,
    lse_t: Any,
    q_prob: Any,
    w_norm: Any,
    s_neg: Optional[Any],
    neg_mask: Optional[Any],
    total_tokens_for_ul: int,
    temperature: float,
    jsd_weight: float,
    srkl_weight: float,
    srkl_skew: float,
    kl_direction: str,
    compute_rkl: bool,
) -> Tuple[Any, Any, Any, Any, Any, Any, Any]:
    """Exact scalar losses from sparse logits + LSE (identical to ``_chunked_ce_kl_softcap``)."""
    ce_tok = lse_1 - z_tgt
    ce = (ce_tok * w_norm).sum()

    log_p_k = s_k - lse_t.unsqueeze(-1)
    q_k = q_prob.float().clamp(min=1e-9)
    q_sum = q_k.sum(dim=-1, keepdim=True).clamp(max=1.0)
    q_tail = (1.0 - q_sum).clamp(min=1e-9)
    p_k = log_p_k.exp()
    p_k_sum = p_k.sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-7)
    p_tail = (1.0 - p_k_sum).clamp(min=1e-9)
    log_p_tail = torch.log(p_tail)
    log_q_k = torch.log(q_k)
    log_q_tail = torch.log(q_tail)
    t2 = float(temperature * temperature)

    need_rev = (kl_direction == "reverse") or compute_rkl
    if kl_direction != "reverse":
        fwd_k = (q_k * (log_q_k - log_p_k)).sum(dim=-1)
        fwd_tail = (q_tail * (log_q_tail - log_p_tail)).squeeze(-1)
        kl = ((fwd_k + fwd_tail) * w_norm).sum() * t2
    else:
        kl = ce.new_zeros(())

    if need_rev:
        rev_k = (p_k * (log_p_k - log_q_k)).sum(dim=-1)
        rev_tail = (p_tail * (log_p_tail - log_q_tail)).squeeze(-1)
        rkl = ((rev_k + rev_tail) * w_norm).sum() * t2
        if kl_direction == "reverse":
            kl = rkl
    else:
        rkl = ce.new_zeros(())

    if jsd_weight > 0.0:
        m_k = (0.5 * (q_k + p_k)).clamp(min=1e-9)
        m_tail = (0.5 * (q_tail + p_tail)).clamp(min=1e-9)
        log_m_k = torch.log(m_k)
        log_m_tail = torch.log(m_tail)
        jsd_fwd = (q_k * (log_q_k - log_m_k)).sum(dim=-1) + (
            q_tail * (log_q_tail - log_m_tail)
        ).squeeze(-1)
        jsd_rev = (p_k * (log_p_k - log_m_k)).sum(dim=-1) + (
            p_tail * (log_p_tail - log_m_tail)
        ).squeeze(-1)
        jsd = ((0.5 * (jsd_fwd + jsd_rev)) * w_norm).sum() * t2
    else:
        jsd = ce.new_zeros(())

    if srkl_weight > 0.0:
        lam = max(1e-3, min(0.5, float(srkl_skew)))
        q_sk_k = ((1.0 - lam) * q_k + lam * p_k).clamp(min=1e-9)
        q_sk_tail = ((1.0 - lam) * q_tail + lam * p_tail).clamp(min=1e-9)
        srkl_k = (p_k * (log_p_k - torch.log(q_sk_k))).sum(dim=-1)
        srkl_tail = (p_tail * (log_p_tail - torch.log(q_sk_tail))).squeeze(-1)
        srkl = ((srkl_k + srkl_tail) * w_norm).sum() * t2
    else:
        srkl = ce.new_zeros(())

    if s_neg is not None and neg_mask is not None:
        log_p_neg = s_neg - lse_t.unsqueeze(-1)
        p_neg = log_p_neg.exp()
        ul_tok = -(torch.log((1.0 - p_neg).clamp(min=1e-4)) * neg_mask.float()).sum(dim=-1)
        ul = ul_tok.sum() / float(max(1, total_tokens_for_ul))
    else:
        ul = ce.new_zeros(())

    return ce, kl, jsd, srkl, ul, rkl, ce_tok


if HAS_TORCH:

    class _OnlineSoftcapCEKLFunction(torch.autograd.Function):
        """Memory-optimal online-softmax CE+KL+JSD+SkewRKL+UL autograd op."""

        @staticmethod
        def forward(  # type: ignore[override]
            ctx: Any,
            h_flat: torch.Tensor,
            head_weight: torch.Tensor,
            t_flat: torch.Tensor,
            idx_flat: torch.Tensor,
            prob_flat: torch.Tensor,
            w_norm: torch.Tensor,
            neg_flat: Optional[torch.Tensor],
            neg_m_flat: Optional[torch.Tensor],
            total_tokens_for_ul: int,
            softcap: float,
            temperature: float,
            chunk_tokens: int,
            vocab_tile_size: int,
            jsd_weight: float,
            srkl_weight: float,
            srkl_skew: float,
            kl_direction: str,
            compute_rkl: bool,
            backend: str,
            ce_per_token_box: Optional[List[torch.Tensor]],
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            n = h_flat.shape[0]
            track_unscaled = temperature != 1.0
            inv_temp = 1.0 / float(temperature)
            step = chunk_tokens if chunk_tokens > 0 else n
            resolved = _resolve_backend(backend, h_flat)

            lse_t = torch.empty((n,), device=h_flat.device, dtype=torch.float32)
            lse_1 = torch.empty((n,), device=h_flat.device, dtype=torch.float32) if track_unscaled else None

            with torch.no_grad():
                for s in range(0, n, step):
                    e = min(n, s + step)
                    lt_c, l1_c = _compute_online_lse_chunk(
                        h_flat[s:e], head_weight, softcap, temperature, vocab_tile_size, resolved
                    )
                    lse_t[s:e] = lt_c
                    if track_unscaled and lse_1 is not None and l1_c is not None:
                        lse_1[s:e] = l1_c

                r_tgt = _sparse_gather_raw_logits_1d(h_flat, head_weight, t_flat)
                z_tgt = _softcap_tensor(r_tgt, softcap)
                r_k = _sparse_gather_raw_logits_2d(h_flat, head_weight, idx_flat)
                z_k = _softcap_tensor(r_k, softcap)
                s_k = z_k * inv_temp if track_unscaled else z_k

                has_ul = neg_flat is not None and neg_m_flat is not None
                if has_ul:
                    r_neg = _sparse_gather_raw_logits_2d(h_flat, head_weight, neg_flat)
                    z_neg = _softcap_tensor(r_neg, softcap)
                    s_neg = z_neg * inv_temp if track_unscaled else z_neg
                else:
                    z_neg = None
                    s_neg = None

                lse_1_eff = lse_1 if (track_unscaled and lse_1 is not None) else lse_t
                ce, kl, jsd, srkl, ul, rkl, ce_tok = _evaluate_sparse_losses(
                    z_tgt=z_tgt,
                    lse_1=lse_1_eff,
                    s_k=s_k,
                    lse_t=lse_t,
                    q_prob=prob_flat,
                    w_norm=w_norm,
                    s_neg=s_neg,
                    neg_mask=neg_m_flat,
                    total_tokens_for_ul=total_tokens_for_ul,
                    temperature=temperature,
                    jsd_weight=jsd_weight,
                    srkl_weight=srkl_weight,
                    srkl_skew=srkl_skew,
                    kl_direction=kl_direction,
                    compute_rkl=compute_rkl,
                )
                if ce_per_token_box is not None:
                    ce_per_token_box.append(ce_tok.detach())

            ctx.save_for_backward(
                h_flat,
                head_weight,
                t_flat,
                idx_flat,
                prob_flat,
                w_norm,
                lse_t,
                lse_1 if lse_1 is not None else torch.empty(0, device=h_flat.device),
                z_tgt,
                z_k,
                neg_flat if neg_flat is not None else torch.empty(0, device=h_flat.device, dtype=torch.long),
                neg_m_flat if neg_m_flat is not None else torch.empty(0, device=h_flat.device, dtype=torch.bool),
                z_neg if z_neg is not None else torch.empty(0, device=h_flat.device),
            )
            ctx.has_ul = has_ul
            ctx.track_unscaled = track_unscaled
            ctx.total_tokens_for_ul = total_tokens_for_ul
            ctx.softcap = float(softcap)
            ctx.temperature = float(temperature)
            ctx.chunk_tokens = int(chunk_tokens)
            ctx.vocab_tile_size = int(vocab_tile_size)
            ctx.jsd_weight = float(jsd_weight)
            ctx.srkl_weight = float(srkl_weight)
            ctx.srkl_skew = float(srkl_skew)
            ctx.kl_direction = kl_direction
            ctx.compute_rkl = bool(compute_rkl)
            ctx.backend = resolved
            return ce, kl, jsd, srkl, ul, rkl

        @staticmethod
        def backward(  # type: ignore[override]
            ctx: Any,
            g_ce: Optional[torch.Tensor],
            g_kl: Optional[torch.Tensor],
            g_jsd: Optional[torch.Tensor],
            g_srkl: Optional[torch.Tensor],
            g_ul: Optional[torch.Tensor],
            g_rkl: Optional[torch.Tensor],
        ) -> Tuple[Optional[torch.Tensor], ...]:
            (
                h_flat,
                head_weight,
                t_flat,
                idx_flat,
                prob_flat,
                w_norm,
                lse_t,
                lse_1_saved,
                z_tgt_saved,
                z_k_saved,
                neg_flat_saved,
                neg_m_saved,
                z_neg_saved,
            ) = ctx.saved_tensors

            need_h = ctx.needs_input_grad[0]
            need_w = ctx.needs_input_grad[1]
            none_tail = (None,) * 18
            if not need_h and not need_w:
                return (None, None) + none_tail

            has_any_g = any(g is not None for g in (g_ce, g_kl, g_jsd, g_srkl, g_ul, g_rkl))
            if not has_any_g:
                return (
                    torch.zeros_like(h_flat) if need_h else None,
                    torch.zeros_like(head_weight) if need_w else None,
                ) + none_tail

            softcap = ctx.softcap
            temperature = ctx.temperature
            inv_temp = 1.0 / temperature
            track_unscaled = ctx.track_unscaled
            has_ul = ctx.has_ul
            n, d = h_flat.shape
            v_size = head_weight.shape[0]

            # Exact partial derivatives w.r.t. tiny [N] / [N, K] / [N, M] tensors
            with torch.enable_grad():
                z_tgt_v = z_tgt_saved.detach().requires_grad_(True)
                lse_t_v = lse_t.detach().requires_grad_(True)
                s_k_v = (z_k_saved.detach() * inv_temp if track_unscaled else z_k_saved.detach()).requires_grad_(True)
                inputs_ag: List[torch.Tensor] = [z_tgt_v, lse_t_v, s_k_v]

                if track_unscaled:
                    lse_1_v = lse_1_saved.detach().requires_grad_(True)
                    inputs_ag.append(lse_1_v)
                else:
                    lse_1_v = lse_t_v

                if has_ul:
                    s_neg_v = (
                        z_neg_saved.detach() * inv_temp if track_unscaled else z_neg_saved.detach()
                    ).requires_grad_(True)
                    inputs_ag.append(s_neg_v)
                else:
                    s_neg_v = None

                ce_v, kl_v, jsd_v, srkl_v, ul_v, rkl_v, _ = _evaluate_sparse_losses(
                    z_tgt=z_tgt_v,
                    lse_1=lse_1_v,
                    s_k=s_k_v,
                    lse_t=lse_t_v,
                    q_prob=prob_flat,
                    w_norm=w_norm,
                    s_neg=s_neg_v,
                    neg_mask=neg_m_saved if has_ul else None,
                    total_tokens_for_ul=ctx.total_tokens_for_ul,
                    temperature=temperature,
                    jsd_weight=ctx.jsd_weight,
                    srkl_weight=ctx.srkl_weight,
                    srkl_skew=ctx.srkl_skew,
                    kl_direction=ctx.kl_direction,
                    compute_rkl=ctx.compute_rkl,
                )

                obj = ce_v.new_zeros(())
                if g_ce is not None:
                    obj = obj + g_ce.float() * ce_v
                if g_kl is not None:
                    obj = obj + g_kl.float() * kl_v
                if g_jsd is not None and ctx.jsd_weight > 0.0:
                    obj = obj + g_jsd.float() * jsd_v
                if g_srkl is not None and ctx.srkl_weight > 0.0:
                    obj = obj + g_srkl.float() * srkl_v
                if g_ul is not None and has_ul:
                    obj = obj + g_ul.float() * ul_v
                if g_rkl is not None and ctx.compute_rkl:
                    obj = obj + g_rkl.float() * rkl_v

                if not obj.requires_grad:
                    return (
                        torch.zeros_like(h_flat) if need_h else None,
                        torch.zeros_like(head_weight) if need_w else None,
                    ) + none_tail

                grads_ag = torch.autograd.grad(obj, inputs_ag, allow_unused=True)

            def _or_zero(g: Optional[torch.Tensor], ref: torch.Tensor) -> torch.Tensor:
                return g.detach() if g is not None else torch.zeros_like(ref)

            beta_tgt = _or_zero(grads_ag[0], z_tgt_saved)
            alpha_t = _or_zero(grads_ag[1], lse_t)
            beta_k = _or_zero(grads_ag[2], z_k_saved)
            pos = 3
            if track_unscaled:
                alpha_1 = _or_zero(grads_ag[pos], lse_1_saved)
                pos += 1
            else:
                alpha_1 = None
            if has_ul:
                beta_neg = _or_zero(grads_ag[pos], z_neg_saved)
            else:
                beta_neg = None

            grad_h = torch.zeros((n, d), device=h_flat.device, dtype=torch.float32) if need_h else None
            grad_w = torch.zeros((v_size, d), device=head_weight.device, dtype=torch.float32) if need_w else None

            # 1) Sparse gradient contributions (targets, top-K, unlikelihood negatives)
            d_tgt = beta_tgt * _softcap_grad_factor(z_tgt_saved, softcap)
            d_k = (beta_k * inv_temp) * _softcap_grad_factor(z_k_saved, softcap)
            d_neg = (
                (beta_neg * inv_temp) * _softcap_grad_factor(z_neg_saved, softcap)
                if (has_ul and beta_neg is not None)
                else None
            )

            h_f = h_flat.float()
            sparse_step = 64
            for s in range(0, n, sparse_step):
                e = min(n, s + sparse_step)
                t_sub = t_flat[s:e]
                dt_sub = d_tgt[s:e]
                if need_h and grad_h is not None:
                    w_t = head_weight.index_select(0, t_sub).float()
                    grad_h[s:e].add_(w_t * dt_sub.unsqueeze(-1))
                if need_w and grad_w is not None:
                    grad_w.index_add_(0, t_sub, h_f[s:e] * dt_sub.unsqueeze(-1))

                idx_sub = idx_flat[s:e]
                dk_sub = d_k[s:e]
                k_dim = idx_sub.shape[1]
                if need_h and grad_h is not None:
                    w_k = head_weight.index_select(0, idx_sub.reshape(-1)).view(e - s, k_dim, d).float()
                    grad_h[s:e].add_(torch.bmm(dk_sub.unsqueeze(1), w_k).squeeze(1))
                if need_w and grad_w is not None:
                    contrib_k = (dk_sub.unsqueeze(-1) * h_f[s:e].unsqueeze(1)).reshape(-1, d)
                    grad_w.index_add_(0, idx_sub.reshape(-1), contrib_k)

                if has_ul and d_neg is not None:
                    neg_sub = neg_flat_saved[s:e]
                    dn_sub = d_neg[s:e]
                    m_dim = neg_sub.shape[1]
                    if need_h and grad_h is not None:
                        w_n = head_weight.index_select(0, neg_sub.reshape(-1)).view(e - s, m_dim, d).float()
                        grad_h[s:e].add_(torch.bmm(dn_sub.unsqueeze(1), w_n).squeeze(1))
                    if need_w and grad_w is not None:
                        contrib_n = (dn_sub.unsqueeze(-1) * h_f[s:e].unsqueeze(1)).reshape(-1, d)
                        grad_w.index_add_(0, neg_sub.reshape(-1), contrib_n)

            # 2) Dense LSE gradient contributions (vocab-tiled, zero [N, V] HBM)
            alpha_t_scaled = (alpha_t * inv_temp).contiguous()
            alpha_1_cont = alpha_1.contiguous() if alpha_1 is not None else alpha_t_scaled
            lse_t_cont = lse_t.contiguous()
            lse_1_cont = lse_1_saved.contiguous() if track_unscaled else lse_t_cont

            step = ctx.chunk_tokens if ctx.chunk_tokens > 0 else n
            v_step = max(64, int(ctx.vocab_tile_size))
            h_cast_all = h_flat.to(head_weight.dtype)
            # Avoid FP16 underflow on tiny softmax tail probs by using FP32 matmul for FP16 weights;
            # BF16 has full FP32 exponent range and runs natively on Blackwell/Hopper Tensor Cores.
            use_lowp_matmul = head_weight.dtype in (torch.bfloat16, torch.float32)
            use_triton_bwd = (
                ctx.backend in ("triton_tiled", "triton_gemm")
                and HAS_TRITON
                and h_flat.is_cuda
                and use_lowp_matmul
            )

            for s in range(0, n, step):
                e = min(n, s + step)
                m_c = e - s
                h_c = h_cast_all[s:e]
                lse_t_c = lse_t_cont[s:e]
                a_t_c = alpha_t_scaled[s:e]
                lse_1_c = lse_1_cont[s:e]
                a_1_c = alpha_1_cont[s:e]

                for v0 in range(0, v_size, v_step):
                    v1 = min(v_size, v0 + v_step)
                    w_tile = head_weight[v0:v1]
                    raw_tile = F.linear(h_c, w_tile)
                    if use_triton_bwd:
                        grid_bwd = (m_c, triton.cdiv(v1 - v0, 1024))
                        _triton_softcap_prob_grad_tile_kernel[grid_bwd](
                            raw_tile,
                            raw_tile,
                            lse_t_c,
                            a_t_c,
                            lse_1_c,
                            a_1_c,
                            m_c,
                            v1 - v0,
                            raw_tile.stride(0),
                            raw_tile.stride(1),
                            raw_tile.stride(0),
                            raw_tile.stride(1),
                            softcap,
                            inv_temp,
                            HAS_SOFTCAP=(softcap > 0.0),
                            TRACK_UNSCALED=track_unscaled,
                            BLOCK_N=1024,
                        )
                        d_tile_mm = raw_tile
                        if need_h and grad_h is not None:
                            grad_h[s:e].add_(torch.mm(d_tile_mm, w_tile).float())
                        if need_w and grad_w is not None:
                            grad_w[v0:v1].add_(torch.mm(d_tile_mm.T, h_c).float())
                    else:
                        z_tile = _softcap_tensor(raw_tile.float(), softcap)
                        g_cap = _softcap_grad_factor(z_tile, softcap)
                        s_tile = z_tile * inv_temp if track_unscaled else z_tile
                        p_t = torch.exp(s_tile - lse_t_c.unsqueeze(-1))
                        d_tile = a_t_c.unsqueeze(-1) * p_t
                        if track_unscaled:
                            p_1 = torch.exp(z_tile - lse_1_c.unsqueeze(-1))
                            d_tile = d_tile + a_1_c.unsqueeze(-1) * p_1
                        d_tile = d_tile * g_cap
                        if use_lowp_matmul:
                            d_mm = d_tile.to(w_tile.dtype)
                            if need_h and grad_h is not None:
                                grad_h[s:e].add_(torch.mm(d_mm, w_tile).float())
                            if need_w and grad_w is not None:
                                grad_w[v0:v1].add_(torch.mm(d_mm.T, h_c).float())
                        else:
                            if need_h and grad_h is not None:
                                grad_h[s:e].add_(torch.mm(d_tile, w_tile.float()))
                            if need_w and grad_w is not None:
                                grad_w[v0:v1].add_(torch.mm(d_tile.T, h_c.float()))

            out_h = grad_h.to(h_flat.dtype) if (need_h and grad_h is not None) else None
            out_w = grad_w.to(head_weight.dtype) if (need_w and grad_w is not None) else None
            return (out_h, out_w) + none_tail


def fused_chunked_ce_kl_softcap(
    pred_hidden: Any,
    head_weight: Any,
    targets: Any,
    top_indices: Any,
    top_probs: Any,
    softcap: float = 30.0,
    temperature: float = 1.0,
    chunk_tokens: int = 256,
    compile_loss: bool = False,
    jsd_weight: float = 0.0,
    srkl_weight: float = 0.0,
    srkl_skew: float = 0.10,
    tok_weights: Optional[Any] = None,
    ul_neg_ids: Optional[Any] = None,
    ul_neg_mask: Optional[Any] = None,
    ul_out: Optional[List[Any]] = None,
    *,
    kl_direction: str = "forward",
    rkl_out: Optional[List[Any]] = None,
    ce_per_token_out: Optional[List[Any]] = None,
    vocab_tile_size: int = 4096,
    backend: str = "auto",
) -> Tuple[Any, Any, Any, Any]:
    """Drop-in replacement for ``_chunked_ce_kl_softcap`` with zero ``[B*T, V]`` HBM.

    Supports forward KL, reverse KL (``kl_direction="reverse"`` or ``rkl_out``),
    JSD, skew-RKL, Gemma-4 logit softcapping, arbitrary ``tok_weights`` (with
    automatic zero-weight token compaction for Rho-1 speedup when ``not has_ul``),
    and teacher-filtered unlikelihood.
    """
    _require_torch()
    del compile_loss  # Kept for signature parity with _chunked_ce_kl_softcap; fused path needs no dynamo trace.
    if kl_direction not in ("forward", "reverse"):
        raise ValueError(f"kl_direction must be 'forward' or 'reverse', got {kl_direction!r}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    orig_target_shape = targets.shape
    h_flat = pred_hidden.reshape(-1, pred_hidden.shape[-1])
    t_flat = targets.reshape(-1).long()
    idx_flat = top_indices.reshape(-1, top_indices.shape[-1]).long()
    prob_flat = top_probs.reshape(-1, top_probs.shape[-1])
    total_tokens = int(h_flat.shape[0])

    if total_tokens == 0:
        z = h_flat.new_zeros((), dtype=torch.float32)
        if ul_out is not None:
            ul_out.append(z)
        if rkl_out is not None:
            rkl_out.append(z)
        if ce_per_token_out is not None:
            ce_per_token_out.append(h_flat.new_zeros(orig_target_shape, dtype=torch.float32))
        return z, z, z, z

    has_ul = ul_neg_ids is not None and ul_neg_mask is not None
    neg_flat = ul_neg_ids.reshape(-1, ul_neg_ids.shape[-1]).long() if has_ul else None
    neg_m_flat = ul_neg_mask.reshape(-1, ul_neg_mask.shape[-1]) if has_ul else None

    if tok_weights is not None:
        w_flat = tok_weights.reshape(-1).float()
        denom = w_flat.sum().clamp(min=1.0)
        w_norm = w_flat / denom
    else:
        w_flat = None
        w_norm = h_flat.new_full((total_tokens,), 1.0 / float(total_tokens), dtype=torch.float32)

    # Exact Rho-1 selective backprop compaction: skip zero-weight tokens completely
    # when unlikelihood and per-token CE export are not requested.
    if w_flat is not None and not has_ul and ce_per_token_out is None:
        active_mask = w_flat > 0.0
        n_active = int(active_mask.sum().item())
        if n_active == 0:
            z = (h_flat[:0].sum() * 0.0 + head_weight[:0].sum() * 0.0).float()
            if ul_out is not None:
                ul_out.append(z)
            if rkl_out is not None:
                rkl_out.append(z)
            return z, z, z, z
        if n_active < total_tokens:
            active_idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
            h_flat = h_flat.index_select(0, active_idx)
            t_flat = t_flat.index_select(0, active_idx)
            idx_flat = idx_flat.index_select(0, active_idx)
            prob_flat = prob_flat.index_select(0, active_idx)
            w_norm = w_norm.index_select(0, active_idx)

    ce_box: Optional[List[torch.Tensor]] = [] if ce_per_token_out is not None else None
    ce, kl, jsd, srkl, ul, rkl = _OnlineSoftcapCEKLFunction.apply(
        h_flat,
        head_weight,
        t_flat,
        idx_flat,
        prob_flat,
        w_norm,
        neg_flat,
        neg_m_flat,
        total_tokens,
        float(softcap),
        float(temperature),
        int(chunk_tokens),
        int(vocab_tile_size),
        float(jsd_weight),
        float(srkl_weight),
        float(srkl_skew),
        kl_direction,
        rkl_out is not None,
        backend,
        ce_box,
    )
    if ul_out is not None:
        ul_out.append(ul)
    if rkl_out is not None:
        rkl_out.append(rkl)
    if ce_per_token_out is not None and ce_box:
        ce_per_token_out.append(ce_box[0].reshape(orig_target_shape))
    return ce, kl, jsd, srkl


def compute_per_token_ce_softcap(
    pred_hidden: Any,
    head_weight: Any,
    targets: Any,
    *,
    softcap: float = 30.0,
    chunk_tokens: int = 256,
    vocab_tile_size: int = 4096,
    backend: str = "auto",
) -> Any:
    """Fast no-grad per-token student CE with zero ``[B*T, V]`` HBM (for Rho-1 scoring)."""
    _require_torch()
    orig_shape = targets.shape
    h_flat = pred_hidden.detach().reshape(-1, pred_hidden.shape[-1])
    t_flat = targets.reshape(-1).long()
    n = int(h_flat.shape[0])
    if n == 0:
        return h_flat.new_zeros(orig_shape, dtype=torch.float32)

    step = chunk_tokens if chunk_tokens > 0 else n
    resolved = _resolve_backend(backend, h_flat)
    ce_flat = torch.empty((n,), device=h_flat.device, dtype=torch.float32)
    with torch.no_grad():
        for s in range(0, n, step):
            e = min(n, s + step)
            lse_1, _ = _compute_online_lse_chunk(
                h_flat[s:e], head_weight, softcap, 1.0, vocab_tile_size, resolved
            )
            r_tgt = _sparse_gather_raw_logits_1d(h_flat[s:e], head_weight, t_flat[s:e])
            z_tgt = _softcap_tensor(r_tgt, softcap)
            ce_flat[s:e] = lse_1 - z_tgt
    return ce_flat.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Rho-1 Selective Token Weighting
# ---------------------------------------------------------------------------


def compute_rho1_token_weights(
    student_ce: Any,
    teacher_ce_or_entropy: Optional[Any] = None,
    top_frac: float = 0.5,
    min_weight: float = 0.1,
    copy_ans_mask: Optional[Any] = None,
    boundary_mask: Optional[Any] = None,
    *,
    boundary_stride: int = 0,
    base_weights: Optional[Any] = None,
    eps: float = 1e-8,
) -> Any:
    """Rho-1 selective token weighting with strict copy-answer & chunk-boundary protection.

    Focuses gradients on the top ``top_frac`` tokens ranked by excess loss
    (``student_ce - teacher_ce_or_entropy``) while strictly preserving 100%
    pre-normalization weight on every ``copy_ans_mask`` and ``boundary_mask``
    (or ``boundary_stride``) position. The Rho-1 weights are mean-normalized to
    ``1.0`` so effective LR/gradient scale stays invariant across ``top_frac``
    and ``min_weight``. If ``base_weights`` (e.g. ``2.5x`` copy-answer weights)
    is provided, it is multiplied after normalization so relative answer
    upweighting is preserved.
    """
    if not HAS_TORCH or not isinstance(student_ce, torch.Tensor):
        return compute_rho1_token_weights_py(
            student_ce,
            teacher_ce_or_entropy=teacher_ce_or_entropy,
            top_frac=top_frac,
            min_weight=min_weight,
            copy_ans_mask=copy_ans_mask,
            boundary_mask=boundary_mask,
            boundary_stride=boundary_stride,
            base_weights=base_weights,
            eps=eps,
        )

    if not math.isfinite(top_frac) or top_frac < 0.0 or top_frac > 1.0:
        raise ValueError(f"top_frac must be in [0, 1], got {top_frac}")
    if not math.isfinite(min_weight) or min_weight < 0.0 or min_weight > 1.0:
        raise ValueError(f"min_weight must be in [0, 1], got {min_weight}")

    orig_shape = student_ce.shape
    device = student_ce.device
    s_flat = student_ce.detach().float().reshape(-1)
    n = int(s_flat.numel())
    if n == 0:
        return torch.empty(orig_shape, device=device, dtype=torch.float32)

    if teacher_ce_or_entropy is not None:
        if teacher_ce_or_entropy.shape != orig_shape:
            raise ValueError(
                f"teacher_ce_or_entropy shape {tuple(teacher_ce_or_entropy.shape)} != {tuple(orig_shape)}"
            )
        excess = s_flat - teacher_ce_or_entropy.detach().to(device=device, dtype=torch.float32).reshape(-1)
    else:
        excess = s_flat

    scores = torch.where(torch.isfinite(excess), excess, torch.full_like(excess, -float("inf")))

    if top_frac >= 1.0:
        k = n
    elif top_frac <= 0.0:
        k = 0
    else:
        k = min(n, int(math.ceil(n * top_frac)))

    selected = torch.zeros((n,), device=device, dtype=torch.bool)
    if k == n:
        selected.fill_(True)
    elif k > 0:
        top_idx = torch.topk(scores, k=k, largest=True, sorted=False).indices
        selected.scatter_(0, top_idx, True)

    if copy_ans_mask is not None:
        if copy_ans_mask.shape != orig_shape:
            raise ValueError(f"copy_ans_mask shape {tuple(copy_ans_mask.shape)} != {tuple(orig_shape)}")
        selected = selected | copy_ans_mask.to(device=device, dtype=torch.bool).reshape(-1)

    if boundary_mask is not None:
        if boundary_mask.shape != orig_shape:
            raise ValueError(f"boundary_mask shape {tuple(boundary_mask.shape)} != {tuple(orig_shape)}")
        selected = selected | boundary_mask.to(device=device, dtype=torch.bool).reshape(-1)

    if boundary_stride > 0 and len(orig_shape) >= 1:
        seq_len = int(orig_shape[-1])
        pos_mask = (torch.arange(seq_len, device=device) % int(boundary_stride)) == 0
        pos_mask = pos_mask.expand(orig_shape).reshape(-1)
        selected = selected | pos_mask

    raw = torch.where(
        selected,
        torch.ones((n,), device=device, dtype=torch.float32),
        torch.full((n,), float(min_weight), device=device, dtype=torch.float32),
    )
    mean_w = raw.mean()
    if float(mean_w.item()) > eps:
        weights = raw / mean_w
    else:
        weights = torch.zeros_like(raw)

    if base_weights is not None:
        if base_weights.shape != orig_shape:
            raise ValueError(f"base_weights shape {tuple(base_weights.shape)} != {tuple(orig_shape)}")
        weights = weights * base_weights.detach().to(device=device, dtype=torch.float32).reshape(-1)

    return weights.reshape(orig_shape)


# ---------------------------------------------------------------------------
# torchao Student FP8 Dynamic-Activation/Weight Wrapper (Blackwell G4)
# ---------------------------------------------------------------------------


def make_fp8_module_filter(
    skip_substrings: Sequence[str] = DEFAULT_FP8_SKIP_SUBSTRINGS,
    *,
    min_alignment: int = 16,
    only_frozen: bool = False,
    only_trainable: bool = False,
) -> Callable[[Any, str], bool]:
    """Build a ``torchao`` ``filter_fn(module, fqn) -> bool`` enforcing strict skip invariants."""
    _require_torch()
    if only_frozen and only_trainable:
        raise ValueError("only_frozen and only_trainable cannot both be True")
    skip_tuple = tuple(skip_substrings)

    def _filter(module: Any, fqn: str) -> bool:
        if type(module) is not nn.Linear:
            return False
        if is_fp8_skipped_name(fqn, skip_tuple):
            return False
        for param_name, _ in module.named_parameters(recurse=False):
            if is_fp8_skipped_name(param_name, skip_tuple):
                return False
        if min_alignment > 0:
            if (
                module.in_features < min_alignment
                or module.out_features < min_alignment
                or (module.in_features % min_alignment) != 0
                or (module.out_features % min_alignment) != 0
            ):
                return False
        req_grad = bool(module.weight.requires_grad)
        if only_frozen and req_grad:
            return False
        if only_trainable and not req_grad:
            return False
        return True

    return _filter


def _build_dynamic_fp8_config(granularity: str) -> Any:
    from torchao.quantization import Float8DynamicActivationFloat8WeightConfig

    if granularity == "rowwise":
        try:
            from torchao.quantization.granularity import PerRow

            return Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())
        except Exception:
            return Float8DynamicActivationFloat8WeightConfig()
    return Float8DynamicActivationFloat8WeightConfig()


def apply_student_fp8_dynamic(
    model: Any,
    skip_substrings: Sequence[str] = DEFAULT_FP8_SKIP_SUBSTRINGS,
    *,
    min_alignment: int = 16,
    only_frozen: bool = False,
    granularity: str = "tensorwise",
    use_training_fp8_if_trainable: bool = True,
    allow_cpu_or_old_sm: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Safely wrap eligible PHOTON trunk ``nn.Linear`` layers in ``torchao`` FP8 dynamic.

    Strictly skips all modules matching ``skip_substrings`` (by default: ``norm``,
    ``layernorm``, ``bridge``, ``chunker``, ``converter``, ``emeans``,
    ``sparse_copy_bypass``, ``gate_alpha``, ``sink_logit``, ``lm_head``,
    ``embed_tokens``, ``lora_``, ``magnitude``), non-``nn.Linear`` modules
    (including ``bitsandbytes`` / ``QATMXFP4Linear`` / ``RMSNorm`` / ``Embedding``),
    and unaligned shapes (not multiples of ``min_alignment``).

    - Frozen trunk linears (e.g. ``FastDoRALinear.base``) use
      ``torchao.quantization.Float8DynamicActivationFloat8WeightConfig``.
    - Trainable trunk linears (when ``only_frozen=False`` and
      ``use_training_fp8_if_trainable=True``) use
      ``torchao.float8.convert_to_float8_training`` so BF16 master weights and
      AdamW/Muon updates remain intact; if unavailable, they stay safely in BF16.
    """
    _require_torch()
    skip_tuple = tuple(skip_substrings)
    all_filter = make_fp8_module_filter(skip_tuple, min_alignment=min_alignment, only_frozen=only_frozen)
    frozen_filter = make_fp8_module_filter(skip_tuple, min_alignment=min_alignment, only_frozen=True)
    trainable_filter = make_fp8_module_filter(skip_tuple, min_alignment=min_alignment, only_trainable=True)

    frozen_names: List[str] = []
    trainable_names: List[str] = []
    skipped_names: List[str] = []
    has_cuda_param = False

    for fqn, mod in model.named_modules():
        if not fqn:
            continue
        if type(mod) is nn.Linear:
            if mod.weight.is_cuda:
                has_cuda_param = True
            if all_filter(mod, fqn):
                if mod.weight.requires_grad:
                    trainable_names.append(fqn)
                else:
                    frozen_names.append(fqn)
            else:
                skipped_names.append(fqn)
        else:
            if is_fp8_skipped_name(fqn, skip_tuple):
                skipped_names.append(fqn)

    # Hard safety invariant: no protected substring may ever enter the eligible lists.
    for fqn in frozen_names + trainable_names:
        if is_fp8_skipped_name(fqn, skip_tuple):
            raise AssertionError(f"FP8 skip invariant violated for module {fqn!r}")

    report: Dict[str, Any] = {
        "applied": False,
        "mode": "none",
        "quantized_count": 0,
        "frozen_quantized_count": 0,
        "trainable_quantized_count": 0,
        "skipped_count": len(skipped_names),
        "quantized_names": [],
        "frozen_eligible_names": frozen_names,
        "trainable_eligible_names": trainable_names,
        "skipped_names": skipped_names,
        "skip_substrings": list(skip_tuple),
        "reason": "",
    }

    if dry_run:
        report["mode"] = "dry_run"
        report["quantized_names"] = frozen_names + ([] if only_frozen else trainable_names)
        report["quantized_count"] = len(report["quantized_names"])
        report["frozen_quantized_count"] = len(frozen_names)
        report["trainable_quantized_count"] = 0 if only_frozen else len(trainable_names)
        report["reason"] = "dry_run"
        return report

    if not frozen_names and not trainable_names:
        report["reason"] = "no_eligible_linear_modules"
        return report

    if not allow_cpu_or_old_sm:
        if not torch.cuda.is_available() or not has_cuda_param:
            report["reason"] = "cuda_required_for_fp8_tensor_cores"
            if verbose:
                print("[student-fp8] Skipping FP8 dynamic wrapper: model is not on CUDA.")
            return report
        cc_major, cc_minor = torch.cuda.get_device_capability()
        if (cc_major, cc_minor) < (8, 9):
            report["reason"] = f"sm_{cc_major}{cc_minor}_below_89"
            if verbose:
                print(
                    f"[student-fp8] Skipping FP8 dynamic wrapper: GPU SM {cc_major}.{cc_minor} < 8.9 (Ada/Hopper/Blackwell required)."
                )
            return report

    t0 = time.time()
    quantized_names: List[str] = []
    modes: List[str] = []

    if frozen_names:
        try:
            from torchao.quantization import quantize_

            cfg = _build_dynamic_fp8_config(granularity)
            quantize_(model, cfg, filter_fn=frozen_filter)
            quantized_names.extend(frozen_names)
            report["frozen_quantized_count"] = len(frozen_names)
            modes.append(f"dynamic_{granularity}")
        except Exception as exc:
            report["reason"] = f"torchao_dynamic_unavailable:{type(exc).__name__}:{exc}"
            if verbose:
                print(f"[student-fp8] WARNING: dynamic FP8 unavailable ({type(exc).__name__}: {exc}); keeping BF16.")

    if trainable_names and not only_frozen and use_training_fp8_if_trainable:
        try:
            from torchao.float8 import convert_to_float8_training

            convert_to_float8_training(model, module_filter_fn=trainable_filter)
            quantized_names.extend(trainable_names)
            report["trainable_quantized_count"] = len(trainable_names)
            modes.append("float8_training")
        except Exception as exc:
            extra = f"torchao_float8_training_unavailable:{type(exc).__name__}:{exc}"
            report["reason"] = f"{report['reason']};{extra}" if report["reason"] else extra
            if verbose:
                print(
                    f"[student-fp8] WARNING: trainable FP8 unavailable ({type(exc).__name__}: {exc}); "
                    f"keeping {len(trainable_names)} trainable trunk linears in BF16."
                )

    report["quantized_names"] = quantized_names
    report["quantized_count"] = len(quantized_names)
    report["applied"] = len(quantized_names) > 0
    report["mode"] = "+".join(modes) if modes else "none"
    if report["applied"]:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if verbose:
            vram_gb = (torch.cuda.memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
            print(
                f"[student-fp8] Wrapped {len(quantized_names)} trunk nn.Linear modules "
                f"(frozen={report['frozen_quantized_count']}, trainable={report['trainable_quantized_count']}, "
                f"skipped={len(skipped_names)}, mode={report['mode']}) in {time.time() - t0:.2f}s, "
                f"VRAM={vram_gb:.2f} GB"
            )
    return report
