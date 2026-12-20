#!/usr/bin/env python3
"""Unit tests for Turbo-PHOTON Colab acceleration ops (#1351).

Runs pure-Python logic tests on any Python 3.9+ environment (including local
macOS without PyTorch), and runs full numerical/gradient parity, Rho-1 tensor,
FP8 filter, and Triton CUDA tests whenever PyTorch / Triton / CUDA are present.
"""
from __future__ import annotations

import math
import os
import random
import sys
import unittest
from typing import List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import turbo_photon_ops as ops  # noqa: E402

HAS_TORCH = ops.HAS_TORCH
HAS_TRITON = ops.HAS_TRITON
HAS_CUDA = HAS_TORCH and ops.torch.cuda.is_available()
HAS_TRITON_CUDA = HAS_TORCH and HAS_TRITON and HAS_CUDA


# ---------------------------------------------------------------------------
# Pure-Python independent dense reference (for Torch-free verification)
# ---------------------------------------------------------------------------


def _dense_softcap_ce_kl_py(
    pred_hidden: Sequence[Sequence[float]],
    head_weight: Sequence[Sequence[float]],
    targets: Sequence[int],
    top_indices: Sequence[Sequence[int]],
    top_probs: Sequence[Sequence[float]],
    *,
    softcap: float = 30.0,
    temperature: float = 1.0,
    jsd_weight: float = 0.0,
    srkl_weight: float = 0.0,
    srkl_skew: float = 0.10,
    tok_weights: Optional[Sequence[float]] = None,
    ul_neg_ids: Optional[Sequence[Sequence[int]]] = None,
    ul_neg_mask: Optional[Sequence[Sequence[bool]]] = None,
    kl_direction: str = "forward",
) -> dict:
    n = len(pred_hidden)
    v_size = len(head_weight)
    weights = [float(w) for w in tok_weights] if tok_weights is not None else [1.0] * n
    denom = max(1.0, sum(weights)) if tok_weights is not None else float(n)
    has_ul = ul_neg_ids is not None and ul_neg_mask is not None
    lam = max(1e-3, min(0.5, float(srkl_skew)))

    ce_sum = kl_sum = rkl_sum = jsd_sum = srkl_sum = ul_sum = 0.0
    for i in range(n):
        h = pred_hidden[i]
        raw = [sum(a * b for a, b in zip(h, head_weight[v])) for v in range(v_size)]
        logits = [softcap * math.tanh(r / softcap) if softcap > 0.0 else r for r in raw]
        scaled = [z / temperature for z in logits] if temperature != 1.0 else logits

        ms = max(scaled)
        lse_t = ms + math.log(sum(math.exp(s - ms) for s in scaled))
        log_p = [s - lse_t for s in scaled]

        if temperature == 1.0:
            ce_tok = -log_p[int(targets[i])]
        else:
            m1 = max(logits)
            lse_1 = m1 + math.log(sum(math.exp(z - m1) for z in logits))
            ce_tok = lse_1 - logits[int(targets[i])]

        wi = weights[i]
        ce_sum += ce_tok * wi

        log_p_k = [log_p[int(vid)] for vid in top_indices[i]]
        q_k = [max(1e-9, float(q)) for q in top_probs[i]]
        q_tail = max(1e-9, 1.0 - min(1.0, sum(q_k)))
        p_k = [math.exp(lp) for lp in log_p_k]
        p_tail = max(1e-9, 1.0 - min(1.0 - 1e-7, sum(p_k)))
        log_p_tail = math.log(p_tail)
        log_q_tail = math.log(q_tail)

        fwd = sum(q * (math.log(q) - lp) for q, lp in zip(q_k, log_p_k)) + q_tail * (log_q_tail - log_p_tail)
        rev = sum(p * (lp - math.log(q)) for p, lp, q in zip(p_k, log_p_k, q_k)) + p_tail * (log_p_tail - log_q_tail)
        t2 = temperature * temperature
        rkl_sum += rev * wi * t2
        kl_sum += (rev if kl_direction == "reverse" else fwd) * wi * t2

        if jsd_weight > 0.0:
            m_k = [max(1e-9, 0.5 * (q + p)) for q, p in zip(q_k, p_k)]
            m_tail = max(1e-9, 0.5 * (q_tail + p_tail))
            lm_k = [math.log(m) for m in m_k]
            lm_tail = math.log(m_tail)
            jf = sum(q * (math.log(q) - lm) for q, lm in zip(q_k, lm_k)) + q_tail * (log_q_tail - lm_tail)
            jr = sum(p * (lp - lm) for p, lp, lm in zip(p_k, log_p_k, lm_k)) + p_tail * (log_p_tail - lm_tail)
            jsd_sum += (0.5 * (jf + jr)) * wi * t2

        if srkl_weight > 0.0:
            q_sk_k = [max(1e-9, (1.0 - lam) * q + lam * p) for q, p in zip(q_k, p_k)]
            q_sk_tail = max(1e-9, (1.0 - lam) * q_tail + lam * p_tail)
            sk = sum(p * (lp - math.log(qs)) for p, lp, qs in zip(p_k, log_p_k, q_sk_k)) + p_tail * (
                log_p_tail - math.log(q_sk_tail)
            )
            srkl_sum += sk * wi * t2

        if has_ul:
            assert ul_neg_ids is not None and ul_neg_mask is not None
            ul_tok = 0.0
            for nid, flag in zip(ul_neg_ids[i], ul_neg_mask[i]):
                if flag:
                    ul_tok += -math.log(max(1e-4, 1.0 - math.exp(log_p[int(nid)])))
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
# Pure-Python Test Suites (always executed)
# ---------------------------------------------------------------------------


class TestOnlineSoftmaxReferencePurePython(unittest.TestCase):
    def _make_problem(self, seed: int = 1351, n: int = 12, d: int = 8, v: int = 29, k: int = 5):
        rng = random.Random(seed)
        h = [[rng.gauss(0.0, 2.5) for _ in range(d)] for _ in range(n)]
        w = [[rng.gauss(0.0, 1.8) for _ in range(d)] for _ in range(v)]
        targets = [rng.randrange(v) for _ in range(n)]
        top_indices = [rng.sample(range(v), k) for _ in range(n)]
        top_probs = []
        for _ in range(n):
            raw_p = [rng.uniform(0.01, 1.0) for _ in range(k)]
            s = sum(raw_p) / 0.92
            top_probs.append([p / s for p in raw_p])
        ul_ids = [[rng.randrange(v) for _ in range(4)] for _ in range(n)]
        ul_mask = [[rng.random() < 0.6 for _ in range(4)] for _ in range(n)]
        tok_w = [rng.choice([0.0, 0.25, 1.0, 2.5]) for _ in range(n)]
        return h, w, targets, top_indices, top_probs, ul_ids, ul_mask, tok_w

    def test_tiled_online_softmax_matches_dense_across_tile_sizes(self):
        h, w, targets, tidx, tprob, ul_ids, ul_mask, tok_w = self._make_problem()
        for softcap in (30.0, 0.0):
            for temp in (1.0, 1.5):
                for kl_dir in ("forward", "reverse"):
                    ref = _dense_softcap_ce_kl_py(
                        h, w, targets, tidx, tprob,
                        softcap=softcap, temperature=temp,
                        jsd_weight=0.15, srkl_weight=0.25, srkl_skew=0.10,
                        tok_weights=tok_w, ul_neg_ids=ul_ids, ul_neg_mask=ul_mask,
                        kl_direction=kl_dir,
                    )
                    for tile in (1, 3, 7, 29):
                        got = ops.online_softcap_ce_kl_reference_py(
                            h, w, targets, tidx, tprob,
                            softcap=softcap, temperature=temp,
                            vocab_tile_size=tile,
                            jsd_weight=0.15, srkl_weight=0.25, srkl_skew=0.10,
                            tok_weights=tok_w, ul_neg_ids=ul_ids, ul_neg_mask=ul_mask,
                            kl_direction=kl_dir,
                        )
                        for key in ("ce", "kl", "jsd", "srkl", "ul", "rkl"):
                            self.assertAlmostEqual(
                                got[key], ref[key], places=11,
                                msg=f"mismatch key={key} softcap={softcap} temp={temp} dir={kl_dir} tile={tile}",
                            )


class TestRho1InvariantsPurePython(unittest.TestCase):
    def test_mean_normalization_and_excess_loss_ranking(self):
        # Token 0: high raw CE (8.0) but also high teacher entropy (7.9) -> tiny excess 0.1
        # Token 1: medium raw CE (4.0), low teacher CE (0.5) -> huge excess 3.5 (must be selected!)
        # Token 2: low CE (1.0), teacher 1.2 -> negative excess -0.2
        # Token 3: medium CE (5.0), teacher 2.0 -> high excess 3.0 (must be selected!)
        s_ce = [8.0, 4.0, 1.0, 5.0]
        t_ce = [7.9, 0.5, 1.2, 2.0]
        w = ops.compute_rho1_token_weights(s_ce, t_ce, top_frac=0.5, min_weight=0.1)
        self.assertAlmostEqual(sum(w) / len(w), 1.0, places=7)
        self.assertGreater(w[1], w[0])
        self.assertGreater(w[3], w[0])
        self.assertAlmostEqual(w[1], w[3], places=7)
        self.assertAlmostEqual(w[0], w[2], places=7)
        self.assertAlmostEqual(w[1] / w[0], 10.0, places=6)

    def test_copy_ans_and_boundary_strictly_preserve_full_weight(self):
        n = 32
        s_ce = [float(i) * 0.25 for i in range(n)]
        t_ce = [5.0] * n  # lowest excess at indices 0, 1, 2
        copy_ans = [i in (1, 2) for i in range(n)]
        boundary = [i % 16 == 0 for i in range(n)]  # 0 and 16
        for min_w in (0.0, 0.05, 0.25):
            w = ops.compute_rho1_token_weights(
                s_ce, t_ce, top_frac=0.25, min_weight=min_w,
                copy_ans_mask=copy_ans, boundary_mask=boundary,
            )
            self.assertAlmostEqual(sum(w) / n, 1.0, places=7)
            max_w = max(w)
            self.assertGreaterEqual(max_w, 1.0 - 1e-7)
            for idx in (0, 1, 2, 16):
                self.assertAlmostEqual(w[idx], max_w, places=7, msg=f"protected idx={idx} lost full weight")
            # Non-protected low-excess token 3 must be downweighted
            self.assertLess(w[3], max_w)
            if min_w == 0.0:
                self.assertEqual(w[3], 0.0)

    def test_boundary_stride_and_base_weights_and_nan_safety(self):
        s_ce = [math.nan, math.inf, -math.inf, 1.0, 2.0, 3.0, 4.0, 5.0]
        t_ce = [1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5]
        copy_ans = [True, False, False, False, False, False, False, False]
        base_w = [2.5 if m else 1.0 for m in copy_ans]
        w = ops.compute_rho1_token_weights(
            s_ce, t_ce, top_frac=0.25, min_weight=0.1,
            copy_ans_mask=copy_ans, boundary_stride=4, base_weights=base_w,
        )
        self.assertTrue(all(math.isfinite(x) and x >= 0.0 for x in w))
        # idx 0 is copy_ans (protected) + base_weight=2.5x; idx 4 is boundary_stride=4 (protected) + base=1.0
        self.assertAlmostEqual(w[0] / w[4], 2.5, places=6)
        # idx 7 (highest finite excess) is selected + base=1.0 -> equals boundary idx 4
        self.assertAlmostEqual(w[7], w[4], places=6)
        # idx 1, 2 (non-finite excess, not protected) must be downweighted
        self.assertLess(w[1], w[4])
        self.assertLess(w[2], w[4])

    def test_zero_selection_edge_cases_and_validation(self):
        w_zero = ops.compute_rho1_token_weights([1.0, 2.0, 3.0], None, top_frac=0.0, min_weight=0.0)
        self.assertEqual(w_zero, [0.0, 0.0, 0.0])

        w_prot = ops.compute_rho1_token_weights(
            [1.0, 2.0, 3.0, 4.0], None, top_frac=0.0, min_weight=0.0,
            copy_ans_mask=[True, False, False, False],
        )
        self.assertEqual(w_prot, [4.0, 0.0, 0.0, 0.0])

        with self.assertRaises(ValueError):
            ops.compute_rho1_token_weights([1.0], top_frac=-0.1)
        with self.assertRaises(ValueError):
            ops.compute_rho1_token_weights([1.0], min_weight=1.2)


class TestFP8SkipFilterPurePython(unittest.TestCase):
    def test_all_required_skip_substrings_present_and_enforced(self):
        required = (
            "norm",
            "layernorm",
            "bridge",
            "converter",
            "sparse_copy_bypass",
            "gate_alpha",
            "sink_logit",
            "lm_head",
            "embed_tokens",
            "lora_",
            "magnitude",
        )
        for sub in required:
            self.assertIn(sub, ops.DEFAULT_FP8_SKIP_SUBSTRINGS)
            self.assertTrue(ops.is_fp8_skipped_name(f"levels.1.encoder.{sub}.weight"))
            self.assertTrue(ops.is_fp8_skipped_name(f"MODEL.{sub.upper()}.proj"))

    def test_audit_realistic_48_layer_photon_trunk(self):
        named: List[Tuple[str, int, int]] = [
            ("encoder_embed_tokens", 262144, 3840),
            ("decoder_embed_tokens", 262144, 3840),
            ("lm_head", 3840, 262144),
            ("levels.0.chunker.proj", 15360, 3840),
            ("levels.0.converter.proj", 3840, 15360),
            ("levels.0.bridge.down_proj", 3840, 3840),
            ("levels.0.emeans.proj", 3840, 3840),
            ("sparse_copy_bypass.q_proj", 3840, 256),
            ("sparse_copy_bypass.o_proj", 256, 3840),
            ("sparse_copy_bypass.gate_alpha", 3840, 3840),
            ("sparse_copy_bypass.sink_logit", 3840, 3840),
            ("levels.1.encoder.norm", 3840, 3840),
            ("levels.1.encoder.layers.0.input_layernorm", 3840, 3840),
            ("levels.1.encoder.layers.0.self_attn.q_proj.lora_A", 3840, 64),
            ("levels.1.encoder.layers.0.self_attn.q_proj.lora_B", 64, 4096),
            ("levels.1.encoder.layers.0.self_attn.q_proj.magnitude", 4096, 16),
            ("levels.1.encoder.layers.0.unaligned_proj", 3840, 17),
        ]
        trunk_expected: List[str] = []
        for layer in range(48):
            for proj, out_d in (
                ("self_attn.q_proj.base", 4096),
                ("self_attn.k_proj.base", 2048),
                ("self_attn.v_proj.base", 2048),
                ("self_attn.o_proj.base", 3840),
                ("mlp.gate_proj.base", 15360),
                ("mlp.up_proj.base", 15360),
                ("mlp.down_proj.base", 3840),
            ):
                fqn = f"levels.1.encoder.layers.{layer}.{proj}"
                in_d = 15360 if "down_proj" in proj else (4096 if "o_proj" in proj else 3840)
                named.append((fqn, in_d, out_d))
                trunk_expected.append(fqn)

        eligible, skipped = ops.audit_fp8_eligible_names(named)
        self.assertEqual(eligible, trunk_expected)
        self.assertEqual(len(eligible), 48 * 7)
        self.assertEqual(len(skipped), 17)
        for fqn in eligible:
            self.assertFalse(ops.is_fp8_skipped_name(fqn))


# ---------------------------------------------------------------------------
# PyTorch Numerical Parity, Gradient, Rho-1 Tensor, and FP8 Wrapper Tests
# ---------------------------------------------------------------------------


def _torch_dense_reference(
    pred_hidden,
    head_weight,
    targets,
    top_indices,
    top_probs,
    *,
    softcap: float = 30.0,
    temperature: float = 1.0,
    jsd_weight: float = 0.0,
    srkl_weight: float = 0.0,
    srkl_skew: float = 0.10,
    tok_weights=None,
    ul_neg_ids=None,
    ul_neg_mask=None,
    kl_direction: str = "forward",
):
    torch = ops.torch
    F = ops.F
    h = pred_hidden.reshape(-1, pred_hidden.shape[-1])
    t = targets.reshape(-1).long()
    idx = top_indices.reshape(-1, top_indices.shape[-1]).long()
    prob = top_probs.reshape(-1, top_probs.shape[-1])
    n = h.shape[0]
    wf = tok_weights.reshape(-1).float() if tok_weights is not None else h.new_ones((n,), dtype=torch.float32)
    denom = wf.sum().clamp(min=1.0) if tok_weights is not None else float(n)

    raw = F.linear(h.to(head_weight.dtype), head_weight).float()
    logits = softcap * torch.tanh(raw / softcap) if softcap > 0.0 else raw
    scaled = logits / temperature if temperature != 1.0 else logits
    log_p = F.log_softmax(scaled, dim=-1)

    if temperature == 1.0:
        ce_tok = -torch.gather(log_p, dim=-1, index=t.unsqueeze(-1)).squeeze(-1)
    else:
        ce_tok = F.cross_entropy(logits, t, reduction="none")
    ce = (ce_tok * wf).sum() / denom

    log_p_k = torch.gather(log_p, dim=-1, index=idx)
    q_k = prob.float().clamp(min=1e-9)
    q_tail = (1.0 - q_k.sum(dim=-1, keepdim=True).clamp(max=1.0)).clamp(min=1e-9)
    p_k = log_p_k.exp()
    p_tail = (1.0 - p_k.sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-7)).clamp(min=1e-9)
    t2 = temperature * temperature

    fwd = (q_k * (torch.log(q_k) - log_p_k)).sum(dim=-1) + (q_tail * (torch.log(q_tail) - torch.log(p_tail))).squeeze(-1)
    rev = (p_k * (log_p_k - torch.log(q_k))).sum(dim=-1) + (p_tail * (torch.log(p_tail) - torch.log(q_tail))).squeeze(-1)
    rkl = (rev * wf).sum() * t2 / denom
    kl = rkl if kl_direction == "reverse" else ((fwd * wf).sum() * t2 / denom)

    if jsd_weight > 0.0:
        m_k = (0.5 * (q_k + p_k)).clamp(min=1e-9)
        m_tail = (0.5 * (q_tail + p_tail)).clamp(min=1e-9)
        jf = (q_k * (torch.log(q_k) - torch.log(m_k))).sum(dim=-1) + (
            q_tail * (torch.log(q_tail) - torch.log(m_tail))
        ).squeeze(-1)
        jr = (p_k * (log_p_k - torch.log(m_k))).sum(dim=-1) + (
            p_tail * (torch.log(p_tail) - torch.log(m_tail))
        ).squeeze(-1)
        jsd = ((0.5 * (jf + jr)) * wf).sum() * t2 / denom
    else:
        jsd = ce.new_zeros(())

    if srkl_weight > 0.0:
        lam = max(1e-3, min(0.5, float(srkl_skew)))
        q_sk_k = ((1.0 - lam) * q_k + lam * p_k).clamp(min=1e-9)
        q_sk_tail = ((1.0 - lam) * q_tail + lam * p_tail).clamp(min=1e-9)
        sk = (p_k * (log_p_k - torch.log(q_sk_k))).sum(dim=-1) + (
            p_tail * (torch.log(p_tail) - torch.log(q_sk_tail))
        ).squeeze(-1)
        srkl = (sk * wf).sum() * t2 / denom
    else:
        srkl = ce.new_zeros(())

    if ul_neg_ids is not None and ul_neg_mask is not None:
        neg_f = ul_neg_ids.reshape(-1, ul_neg_ids.shape[-1]).long()
        neg_m = ul_neg_mask.reshape(-1, ul_neg_mask.shape[-1]).float()
        p_neg = torch.gather(log_p, dim=-1, index=neg_f).exp()
        ul = -(torch.log((1.0 - p_neg).clamp(min=1e-4)) * neg_m).sum() / float(max(1, n))
    else:
        ul = ce.new_zeros(())

    return ce, kl, jsd, srkl, ul, rkl, ce_tok.reshape(targets.shape)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestFusedChunkedCEKLSoftcapTorch(unittest.TestCase):
    def _make_tensors(self, device="cpu", dtype=None, b=2, t=9, d=32, v=137, k=8, seed=42):
        torch = ops.torch
        dtype = dtype or torch.float32
        g = torch.Generator(device="cpu").manual_seed(seed)
        h = torch.randn((b, t, d), generator=g, dtype=torch.float32).to(device=device, dtype=dtype) * 1.5
        w = torch.randn((v, d), generator=g, dtype=torch.float32).to(device=device, dtype=dtype) * 0.4
        targets = torch.randint(0, v, (b, t), generator=g).to(device=device)
        # Distinct top-k indices via argsort of random scores
        scores = torch.randn((b, t, v), generator=g)
        top_indices = scores.topk(k, dim=-1).indices.to(device=device)
        raw_p = torch.rand((b, t, k), generator=g) + 0.05
        top_probs = (raw_p / raw_p.sum(dim=-1, keepdim=True) * 0.90).to(device=device, dtype=dtype)
        ul_neg_ids = torch.randint(0, v, (b, t, 5), generator=g).to(device=device)
        ul_neg_mask = (torch.rand((b, t, 5), generator=g) < 0.5).to(device=device)
        tok_w = torch.rand((b, t), generator=g).to(device=device) * 2.0
        return h, w, targets, top_indices, top_probs, ul_neg_ids, ul_neg_mask, tok_w

    def test_fp32_forward_and_gradient_parity_full_features(self):
        torch = ops.torch
        h0, w0, targets, tidx, tprob, ul_ids, ul_mask, tok_w = self._make_tensors()
        for softcap in (30.0, 0.0):
            for temp in (1.0, 1.4):
                for kl_dir in ("forward", "reverse"):
                    h_ref = h0.clone().detach().requires_grad_(True)
                    w_ref = w0.clone().detach().requires_grad_(True)
                    ce_r, kl_r, jsd_r, srkl_r, ul_r, rkl_r, ce_tok_r = _torch_dense_reference(
                        h_ref, w_ref, targets, tidx, tprob,
                        softcap=softcap, temperature=temp,
                        jsd_weight=0.15, srkl_weight=0.25, srkl_skew=0.10,
                        tok_weights=tok_w, ul_neg_ids=ul_ids, ul_neg_mask=ul_mask,
                        kl_direction=kl_dir,
                    )
                    loss_r = 0.25 * ce_r + 1.0 * kl_r + 0.15 * jsd_r + 0.25 * srkl_r + 0.20 * ul_r + 0.10 * rkl_r
                    loss_r.backward()

                    h_got = h0.clone().detach().requires_grad_(True)
                    w_got = w0.clone().detach().requires_grad_(True)
                    ul_box: List[ops.torch.Tensor] = []
                    rkl_box: List[ops.torch.Tensor] = []
                    ce_tok_box: List[ops.torch.Tensor] = []
                    ce_g, kl_g, jsd_g, srkl_g = ops.fused_chunked_ce_kl_softcap(
                        h_got, w_got, targets, tidx, tprob,
                        softcap=softcap, temperature=temp,
                        chunk_tokens=5, vocab_tile_size=19,
                        jsd_weight=0.15, srkl_weight=0.25, srkl_skew=0.10,
                        tok_weights=tok_w, ul_neg_ids=ul_ids, ul_neg_mask=ul_mask, ul_out=ul_box,
                        kl_direction=kl_dir, rkl_out=rkl_box, ce_per_token_out=ce_tok_box,
                        backend="pytorch_tiled",
                    )
                    loss_g = (
                        0.25 * ce_g + 1.0 * kl_g + 0.15 * jsd_g + 0.25 * srkl_g
                        + 0.20 * ul_box[0] + 0.10 * rkl_box[0]
                    )
                    loss_g.backward()

                    for name, a, b in (
                        ("ce", ce_g, ce_r),
                        ("kl", kl_g, kl_r),
                        ("jsd", jsd_g, jsd_r),
                        ("srkl", srkl_g, srkl_r),
                        ("ul", ul_box[0], ul_r),
                        ("rkl", rkl_box[0], rkl_r),
                    ):
                        diff = float((a - b).abs().max().item())
                        self.assertLess(diff, 1e-5, f"{name} diff={diff} softcap={softcap} temp={temp} dir={kl_dir}")
                    self.assertLess(float((ce_tok_box[0] - ce_tok_r).abs().max().item()), 1e-5)
                    self.assertLess(float((h_got.grad - h_ref.grad).abs().max().item()), 1e-5)
                    self.assertLess(float((w_got.grad - w_ref.grad).abs().max().item()), 1e-5)
                    self.assertTrue(torch.isfinite(h_got.grad).all())
                    self.assertTrue(torch.isfinite(w_got.grad).all())

    def test_frozen_head_and_rho1_zero_weight_compaction_parity(self):
        torch = ops.torch
        h0, w0, targets, tidx, tprob, _, _, _ = self._make_tensors(seed=99)
        rho_w = torch.zeros_like(targets, dtype=torch.float32)
        rho_w[:, ::2] = 2.0  # 50% exact zeros -> triggers active-token compaction

        h_ref = h0.clone().detach().requires_grad_(True)
        w_frozen = w0.clone().detach().requires_grad_(False)
        ce_r, kl_r, _, _, _, _, _ = _torch_dense_reference(
            h_ref, w_frozen, targets, tidx, tprob, softcap=30.0, tok_weights=rho_w
        )
        (0.25 * ce_r + kl_r).backward()

        h_got = h0.clone().detach().requires_grad_(True)
        ce_g, kl_g, jsd_g, srkl_g = ops.fused_chunked_ce_kl_softcap(
            h_got, w_frozen, targets, tidx, tprob,
            softcap=30.0, chunk_tokens=4, vocab_tile_size=23, tok_weights=rho_w,
        )
        (0.25 * ce_g + kl_g).backward()

        self.assertIsNone(w_frozen.grad)
        self.assertLess(float((ce_g - ce_r).abs().item()), 1e-5)
        self.assertLess(float((kl_g - kl_r).abs().item()), 1e-5)
        self.assertEqual(float(jsd_g.item()), 0.0)
        self.assertEqual(float(srkl_g.item()), 0.0)
        self.assertLess(float((h_got.grad - h_ref.grad).abs().max().item()), 1e-5)
        # Dropped odd positions must have exact zero grad
        self.assertEqual(float(h_got.grad[:, 1::2, :].abs().max().item()), 0.0)

    def test_unused_zero_loss_backward_and_per_token_ce_helper(self):
        torch = ops.torch
        h0, w0, targets, tidx, tprob, _, _, _ = self._make_tensors(seed=7)
        h = h0.clone().detach().requires_grad_(True)
        w = w0.clone().detach().requires_grad_(True)
        _, _, jsd, _ = ops.fused_chunked_ce_kl_softcap(h, w, targets, tidx, tprob, jsd_weight=0.0)
        jsd.backward()
        self.assertEqual(float(h.grad.abs().max().item()), 0.0)
        self.assertEqual(float(w.grad.abs().max().item()), 0.0)

        ce_tok = ops.compute_per_token_ce_softcap(h0, w0, targets, softcap=30.0, chunk_tokens=5, vocab_tile_size=17)
        _, _, _, _, _, _, ce_tok_ref = _torch_dense_reference(h0, w0, targets, tidx, tprob, softcap=30.0)
        self.assertLess(float((ce_tok - ce_tok_ref).abs().max().item()), 1e-5)

        # All-zero tok_weights must not NaN
        h_z = h0.clone().detach().requires_grad_(True)
        ce_z, kl_z, _, _ = ops.fused_chunked_ce_kl_softcap(
            h_z, w0, targets, tidx, tprob, tok_weights=torch.zeros_like(targets, dtype=torch.float32)
        )
        (ce_z + kl_z).backward()
        self.assertTrue(torch.isfinite(h_z.grad).all())
        self.assertEqual(float(h_z.grad.abs().max().item()), 0.0)

    def test_bf16_finiteness_and_parity(self):
        torch = ops.torch
        h0, w0, targets, tidx, tprob, ul_ids, ul_mask, tok_w = self._make_tensors(dtype=torch.bfloat16, seed=123)
        h_ref = h0.clone().detach().requires_grad_(True)
        w_ref = w0.clone().detach().requires_grad_(True)
        ce_r, kl_r, jsd_r, srkl_r, ul_r, _, _ = _torch_dense_reference(
            h_ref, w_ref, targets, tidx, tprob,
            softcap=30.0, jsd_weight=0.10, srkl_weight=0.20,
            tok_weights=tok_w, ul_neg_ids=ul_ids, ul_neg_mask=ul_mask,
        )
        (0.25 * ce_r + kl_r + 0.10 * jsd_r + 0.20 * srkl_r + 0.10 * ul_r).backward()

        h_got = h0.clone().detach().requires_grad_(True)
        w_got = w0.clone().detach().requires_grad_(True)
        ul_box: List[ops.torch.Tensor] = []
        ce_g, kl_g, jsd_g, srkl_g = ops.fused_chunked_ce_kl_softcap(
            h_got, w_got, targets, tidx, tprob,
            softcap=30.0, chunk_tokens=6, vocab_tile_size=31,
            jsd_weight=0.10, srkl_weight=0.20,
            tok_weights=tok_w, ul_neg_ids=ul_ids, ul_neg_mask=ul_mask, ul_out=ul_box,
        )
        (0.25 * ce_g + kl_g + 0.10 * jsd_g + 0.20 * srkl_g + 0.10 * ul_box[0]).backward()
        self.assertLess(float((ce_g - ce_r).abs().item()), 1e-3)
        self.assertLess(float((kl_g - kl_r).abs().item()), 1e-3)
        self.assertTrue(torch.isfinite(h_got.grad).all())
        self.assertTrue(torch.isfinite(w_got.grad).all())


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed")
class TestRho1AndFP8Torch(unittest.TestCase):
    def test_rho1_tensor_invariants_and_python_parity(self):
        torch = ops.torch
        s_ce = torch.tensor([[0.1, 0.2, 5.0, 4.0, 0.3, 6.0, 0.4, 3.0],
                             [7.0, 0.5, 0.1, 0.2, 8.0, 0.3, 0.2, 0.1]], dtype=torch.float32)
        t_ce = torch.full_like(s_ce, 1.0)
        copy_ans = torch.zeros_like(s_ce, dtype=torch.bool)
        copy_ans[0, 0] = True
        copy_ans[1, 7] = True
        boundary = torch.zeros_like(s_ce, dtype=torch.bool)
        boundary[:, 0] = True
        boundary[:, 4] = True

        w = ops.compute_rho1_token_weights(
            s_ce, t_ce, top_frac=0.25, min_weight=0.1,
            copy_ans_mask=copy_ans, boundary_mask=boundary,
        )
        self.assertFalse(w.requires_grad)
        self.assertEqual(w.shape, s_ce.shape)
        self.assertAlmostEqual(float(w.mean().item()), 1.0, places=6)
        max_w = float(w.max().item())
        self.assertTrue(torch.allclose(w[copy_ans], torch.full_like(w[copy_ans], max_w)))
        self.assertTrue(torch.allclose(w[boundary], torch.full_like(w[boundary], max_w)))

        w_py = ops.compute_rho1_token_weights_py(
            s_ce.reshape(-1).tolist(),
            t_ce.reshape(-1).tolist(),
            top_frac=0.25,
            min_weight=0.1,
            copy_ans_mask=copy_ans.reshape(-1).tolist(),
            boundary_mask=boundary.reshape(-1).tolist(),
        )
        self.assertLess(float((w.reshape(-1) - torch.tensor(w_py)).abs().max().item()), 1e-6)

    def test_student_fp8_wrapper_skip_invariants_on_mock_photon(self):
        torch = ops.torch
        nn = ops.nn

        class _MockDoRALinear(nn.Module):
            def __init__(self, in_f: int, out_f: int, r: int = 16):
                super().__init__()
                self.base = nn.Linear(in_f, out_f, bias=False)
                self.base.weight.requires_grad_(False)
                self.lora_A = nn.Linear(in_f, r, bias=False)
                self.lora_B = nn.Linear(r, out_f, bias=False)
                self.magnitude = nn.Parameter(torch.ones(out_f))

        class _MockPHOTONStudent(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder_embed_tokens = nn.Embedding(64, 32)
                self.decoder_embed_tokens = nn.Embedding(64, 32)
                self.lm_head = nn.Linear(32, 64, bias=False)
                self.bridge = nn.Linear(32, 32, bias=False)
                self.chunker = nn.Linear(64, 32, bias=True)
                self.converter = nn.Conv1d(32, 64, kernel_size=1)
                self.sparse_copy_bypass = nn.Module()
                self.sparse_copy_bypass.q_proj = nn.Linear(32, 32, bias=False)
                self.sparse_copy_bypass.gate_alpha = nn.Parameter(torch.zeros(4))
                self.sparse_copy_bypass.sink_logit = nn.Parameter(torch.full((4,), 2.0))
                self.input_layernorm = nn.LayerNorm(32)
                self.norm = nn.LayerNorm(32)
                self.trunk = nn.ModuleDict({
                    "layer0_q": _MockDoRALinear(32, 32),
                    "layer0_mlp": nn.Linear(32, 64, bias=False),  # trainable trunk linear
                    "layer0_odd": nn.Linear(32, 13, bias=False),  # unaligned -> skipped
                })

        model = _MockPHOTONStudent()
        rep = ops.apply_student_fp8_dynamic(model, dry_run=True, verbose=False)
        self.assertEqual(rep["mode"], "dry_run")
        self.assertEqual(sorted(rep["quantized_names"]), ["trunk.layer0_mlp", "trunk.layer0_q.base"])
        self.assertEqual(rep["frozen_eligible_names"], ["trunk.layer0_q.base"])
        self.assertEqual(rep["trainable_eligible_names"], ["trunk.layer0_mlp"])

        rep_frozen = ops.apply_student_fp8_dynamic(model, only_frozen=True, dry_run=True, verbose=False)
        self.assertEqual(rep_frozen["quantized_names"], ["trunk.layer0_q.base"])

        # Non-dry-run on CPU must gracefully no-op without mutating or raising
        rep_cpu = ops.apply_student_fp8_dynamic(model, verbose=False)
        self.assertFalse(rep_cpu["applied"])
        self.assertEqual(rep_cpu["reason"], "cuda_required_for_fp8_tensor_cores")


@unittest.skipUnless(HAS_TRITON_CUDA, "Requires CUDA + Triton")
class TestTritonCudaParity(unittest.TestCase):
    def test_triton_tiled_and_gemm_match_dense_reference_fp32_and_bf16(self):
        torch = ops.torch
        for dtype, tol_fwd, tol_grad in ((torch.float32, 1e-4, 1e-4), (torch.bfloat16, 2e-3, 5e-3)):
            g = torch.Generator(device="cpu").manual_seed(2026)
            b, t, d, v, k = 2, 16, 64, 513, 16
            h0 = (torch.randn((b, t, d), generator=g) * 1.4).to(device="cuda", dtype=dtype)
            w0 = (torch.randn((v, d), generator=g) * 0.35).to(device="cuda", dtype=dtype)
            targets = torch.randint(0, v, (b, t), generator=g).cuda()
            top_indices = torch.randn((b, t, v), generator=g).topk(k, dim=-1).indices.cuda()
            rp = torch.rand((b, t, k), generator=g) + 0.05
            top_probs = (rp / rp.sum(dim=-1, keepdim=True) * 0.92).to(device="cuda", dtype=dtype)
            ul_ids = torch.randint(0, v, (b, t, 4), generator=g).cuda()
            ul_mask = (torch.rand((b, t, 4), generator=g) < 0.5).cuda()
            tok_w = torch.rand((b, t), generator=g).cuda() * 1.5

            h_ref = h0.clone().detach().requires_grad_(True)
            w_ref = w0.clone().detach().requires_grad_(True)
            ce_r, kl_r, jsd_r, srkl_r, ul_r, _, _ = _torch_dense_reference(
                h_ref, w_ref, targets, top_indices, top_probs,
                softcap=30.0, temperature=1.25, jsd_weight=0.10, srkl_weight=0.20,
                tok_weights=tok_w, ul_neg_ids=ul_ids, ul_neg_mask=ul_mask,
            )
            (0.25 * ce_r + kl_r + 0.10 * jsd_r + 0.20 * srkl_r + 0.15 * ul_r).backward()

            for backend in ("triton_tiled", "triton_gemm"):
                eff_fwd = 1e-3 if (backend == "triton_gemm" and dtype == torch.float32) else tol_fwd
                eff_grad = 1e-3 if (backend == "triton_gemm" and dtype == torch.float32) else tol_grad
                h_g = h0.clone().detach().requires_grad_(True)
                w_g = w0.clone().detach().requires_grad_(True)
                ul_box: List[ops.torch.Tensor] = []
                ce_g, kl_g, jsd_g, srkl_g = ops.fused_chunked_ce_kl_softcap(
                    h_g, w_g, targets, top_indices, top_probs,
                    softcap=30.0, temperature=1.25, chunk_tokens=12, vocab_tile_size=128,
                    jsd_weight=0.10, srkl_weight=0.20,
                    tok_weights=tok_w, ul_neg_ids=ul_ids, ul_neg_mask=ul_mask, ul_out=ul_box,
                    backend=backend,
                )
                (0.25 * ce_g + kl_g + 0.10 * jsd_g + 0.20 * srkl_g + 0.15 * ul_box[0]).backward()
                self.assertLess(float((ce_g - ce_r).abs().item()), eff_fwd, f"{backend} {dtype} ce")
                self.assertLess(float((kl_g - kl_r).abs().item()), eff_fwd, f"{backend} {dtype} kl")
                self.assertLess(float((jsd_g - jsd_r).abs().item()), eff_fwd, f"{backend} {dtype} jsd")
                self.assertLess(float((srkl_g - srkl_r).abs().item()), eff_fwd, f"{backend} {dtype} srkl")
                self.assertLess(float((ul_box[0] - ul_r).abs().item()), eff_fwd, f"{backend} {dtype} ul")
                self.assertLess(float((h_g.grad - h_ref.grad).abs().max().item()), eff_grad, f"{backend} {dtype} dH")
                self.assertLess(float((w_g.grad - w_ref.grad).abs().max().item()), eff_grad, f"{backend} {dtype} dW")


if __name__ == "__main__":
    unittest.main(verbosity=2)
