import BasaltCore

enum DFlash2MetalMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.simdgroup, .math, .templatedLoads]
    )

    static let simdMatrixHeader = BasaltMetalPrelude.header(
        features: [.simdgroup, .simdgroupMatrix, .math, .templatedLoads]
    )

    static let convSource = """
        const uint i = thread_position_in_grid.x;
        const uint rows = basalt_load_u32(meta, 0ul);
        const uint H = basalt_load_u32(meta, 1ul);
        const uint group = basalt_load_u32(meta, 2ul);
        const uint dyn_stride = basalt_load_u32(meta, 3ul);
        const uint has_resid = basalt_load_u32(meta, 4ul);
        const uint branch_off = basalt_load_u32(meta, 5ul);
        if (i >= rows * H) { return; }
        const uint b = i / H;
        const uint c = i % H;
        const uint groups = H / group;
        float acc = 0.0f;
        for (uint o = 0u; o < 2u; ++o) {
            if (b < o) { continue; }
            const float bv = float(base[o * H + c]);
            const float dv = float(dyn[b * dyn_stride + branch_off + o * groups + c / group]);
            const float k = bv + dv;
            acc = fma(k, float(x[(b - o) * H + c]), acc);
        }
        const float v = has_resid != 0u ? (float(resid[i]) + acc) : acc;
        out[i] = static_cast<T>(v);
        if (DUAL_H != 0) {
            outh[i] = half(v);
        }
        """

    static let rmsDualSource = """
        threadgroup float part[8];
        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint rows = basalt_load_u32(meta, 0ul);
        const uint n = basalt_load_u32(meta, 1ul);
        const float eps = as_type<float>(basalt_load_u32(meta, 2ul));
        if (row >= rows) { return; }
        const ulong base_off = ulong(row) * ulong(n);
        float ss = 0.0f;
        for (uint d = tid; d < n; d += 256u) {
            const float xv = float(x[base_off + ulong(d)]);
            ss = fma(xv, xv, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) { part[sg] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) { tot += part[i]; }
        const float rs = rsqrt(tot / float(n) + eps);
        for (uint d = tid; d < n; d += 256u) {
            const float v = float(x[base_off + ulong(d)]) * rs * float(w[d]);
            y[base_off + ulong(d)] = v;
            yh[base_off + ulong(d)] = half(v);
        }
        """

    static let swigluDualSource = """
        const uint i = thread_position_in_grid.x;
        const uint n = basalt_load_u32(meta, 0ul);
        if (i >= n) { return; }
        const float gv = float(g[i]);
        const float uv = float(u[i]);
        const float v = (gv / (1.0f + metal::exp(-gv))) * uv;
        y[i] = v;
        yh[i] = half(v);
        """

    static let normRopeSource = """
        threadgroup float red[4];
        threadgroup float buf[128];
        const uint r = threadgroup_position_in_grid.x;
        const uint h = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint rows = basalt_load_u32(meta, 0ul);
        const uint heads = basalt_load_u32(meta, 1ul);
        const float eps = as_type<float>(basalt_load_u32(meta, 2ul));
        const uint has_rope = basalt_load_u32(meta, 3ul);
        const uint in_stride = basalt_load_u32(meta, 4ul);
        if (r >= rows || h >= heads || tid >= uint(HD)) { return; }
        const ulong in_off = ulong(r) * ulong(in_stride) + ulong(h) * ulong(HD) + ulong(tid);
        const float xv = float(in_buf[in_off]);
        float ss = simd_sum(xv * xv);
        if (lane == 0u) { red[sg] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        const uint nsg = (uint(HD) + 31u) >> 5u;
        for (uint i = 0u; i < nsg; ++i) { tot += red[i]; }
        const float v = xv * rsqrt(tot / float(HD) + eps) * float(gamma[tid]);
        float res = v;
        if (has_rope != 0u) {
            buf[tid] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint half_hd = uint(HD) >> 1u;
            const uint idx = tid % half_hd;
            const float c = float(table[(ulong(r) * 2ul) * ulong(half_hd) + ulong(idx)]);
            const float s = float(table[(ulong(r) * 2ul + 1ul) * ulong(half_hd) + ulong(idx)]);
            res = tid < half_hd ? (v * c - buf[tid + half_hd] * s) : (v * c + buf[tid - half_hd] * s);
        }
        out[(ulong(r) * ulong(heads) + ulong(h)) * ulong(HD) + ulong(tid)] = res;
        """

    static let ringScatterSource = """
        const uint i = thread_position_in_grid.x;
        const uint ring_size = basalt_load_u32(meta, 0ul);
        const uint rows = basalt_load_u32(meta, 1ul);
        const uint cols = basalt_load_u32(meta, 2ul);
        if (i >= ring_size * cols) { return; }
        const uint slot = i / cols;
        const uint c = i % cols;
        float val = float(existing[i]);
        for (uint r = 0u; r < rows; ++r) {
            const uint p = uint(basalt_load_i32(pos, ulong(r)));
            if ((p % ring_size) == slot) {
                val = float(updates[ulong(r) * ulong(cols) + ulong(c)]);
            }
        }
        out[i] = static_cast<T>(val);
        """

    static let rowGatherSource = """
        const uint i = thread_position_in_grid.x;
        const uint slot_mod = basalt_load_u32(meta, 0ul);
        const uint rows = basalt_load_u32(meta, 1ul);
        const uint cols = basalt_load_u32(meta, 2ul);
        if (i >= rows * cols) { return; }
        const uint r = i / cols;
        const uint c = i % cols;
        const uint slot = uint(basalt_load_i32(pos, ulong(r))) % slot_mod;
        out[i] = static_cast<T>(log_buf[ulong(slot) * ulong(cols) + ulong(c)]);
        """
}

extension DFlash2MetalMSL {
    static let attnPartSource = """
        threadgroup float Qs[32 * HD];
        threadgroup float Ss[32 * 64];
        threadgroup float Mx[32];
        threadgroup float Ls[32];
        const uint qgroup = threadgroup_position_in_grid.x;
        const uint chunk = threadgroup_position_in_grid.y;
        const uint tid = thread_index_in_threadgroup;
        const uint q_heads = basalt_load_u32(meta, 0ul);
        const uint kv_heads = basalt_load_u32(meta, 1ul);
        const uint window = basalt_load_u32(meta, 2ul);
        const uint causal = basalt_load_u32(meta, 3ul);
        const uint arows = basalt_load_u32(meta, 4ul);
        const int s = basalt_load_i32(anchor_pos, 0ul);
        const int floor_pos = basalt_load_i32(anchor_pos, 1ul);
        const uint groups = q_heads / uint(QH_PER_TG);
        if (qgroup >= groups) { return; }
        const uint kvh = (qgroup * uint(QH_PER_TG)) / (q_heads / kv_heads);
        const int lo = metal::max(metal::max(0, s - (int(window) - 1)), floor_pos);
        const int nctx = metal::max(0, s - lo);
        const int nkeys = nctx + int(arows);
        const int k_begin = int(chunk) * 64;
        if (k_begin >= nkeys) { return; }
        const uint qcount = arows * uint(QH_PER_TG);
        const ulong row_stride = ulong(HD + 2);
        const ulong pbase = ((ulong(chunk) * ulong(groups) + ulong(qgroup)) * 32ul) * row_stride;
        const float scale = rsqrt(float(HD));
        for (uint idx = tid; idx < qcount * uint(HD); idx += 64u) {
            const uint qa = idx / uint(HD);
            const uint d = idx % uint(HD);
            const uint row = qa / uint(QH_PER_TG);
            const uint g = qa % uint(QH_PER_TG);
            const ulong q_off = (ulong(row) * ulong(q_heads) + ulong(qgroup * uint(QH_PER_TG) + g)) * ulong(HD) + ulong(d);
            Qs[qa * uint(HD) + d] = float(q[q_off]) * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int k = k_begin + int(tid);
        const bool valid = k < nkeys;
        float sc[32];
        for (int qi = 0; qi < 32; ++qi) { sc[qi] = 0.0f; }
        if (valid) {
            const ulong kv_row = k < nctx ? ulong(k) : ulong(k - nctx);
            const ulong kv_base = (kv_row * ulong(kv_heads) + ulong(kvh)) * ulong(HD);
            for (int d = 0; d < HD; ++d) {
                const float kv = k < nctx ? float(kctx[kv_base + ulong(d)]) : float(kblk[kv_base + ulong(d)]);
                for (uint qi = 0u; qi < qcount; ++qi) {
                    sc[qi] = fma(kv, Qs[qi * uint(HD) + uint(d)], sc[qi]);
                }
            }
        }
        for (uint qi = 0u; qi < qcount; ++qi) {
            const int row = int(qi / uint(QH_PER_TG));
            bool ok = valid;
            if (ok && k < nctx) {
                ok = (lo + k) > (s + row - int(window));
            } else if (ok && causal != 0u) {
                ok = (k - nctx) <= row;
            }
            Ss[qi * 64u + tid] = ok ? sc[qi] : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < qcount) {
            float m = -INFINITY;
            for (int j = 0; j < 64; ++j) { m = metal::max(m, Ss[tid * 64u + uint(j)]); }
            float l = 0.0f;
            for (int j = 0; j < 64; ++j) {
                const float sv = Ss[tid * 64u + uint(j)];
                const float p = (sv == -INFINITY) ? 0.0f : metal::exp(sv - m);
                Ss[tid * 64u + uint(j)] = p;
                l += p;
            }
            Mx[tid] = m;
            Ls[tid] = l;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float acc[32];
        for (int qi = 0; qi < 32; ++qi) { acc[qi] = 0.0f; }
        const int kend = metal::min(64, nkeys - k_begin);
        const uint d_iters = (uint(HD) + 63u) >> 6u;
        for (uint d_it = 0u; d_it < d_iters; ++d_it) {
            const uint d = tid + d_it * 64u;
            if (d < uint(HD)) {
                for (int qi = 0; qi < 32; ++qi) { acc[qi] = 0.0f; }
                for (int j = 0; j < kend; ++j) {
                    const int kk = k_begin + j;
                    const ulong v_row = kk < nctx ? ulong(kk) : ulong(kk - nctx);
                    const ulong v_off = (v_row * ulong(kv_heads) + ulong(kvh)) * ulong(HD) + ulong(d);
                    const float vv = kk < nctx ? float(vctx[v_off]) : float(vblk[v_off]);
                    for (uint qi = 0u; qi < qcount; ++qi) {
                        acc[qi] = fma(Ss[qi * 64u + uint(j)], vv, acc[qi]);
                    }
                }
                for (uint qi = 0u; qi < qcount; ++qi) {
                    part[pbase + ulong(qi) * row_stride + 2ul + ulong(d)] = acc[qi];
                }
            }
        }
        if (tid == 0u) {
            for (uint qi = 0u; qi < qcount; ++qi) {
                part[pbase + ulong(qi) * row_stride] = Mx[qi];
                part[pbase + ulong(qi) * row_stride + 1ul] = Ls[qi];
            }
        }
        """
}

extension DFlash2MetalMSL {
    static let attnMergeSource = """
        const uint q_heads = basalt_load_u32(meta, 0ul);
        const uint window = basalt_load_u32(meta, 2ul);
        const uint arows = basalt_load_u32(meta, 4ul);
        const uint d = thread_index_in_threadgroup;
        if (d >= uint(HD)) { return; }
        const uint qgroup = threadgroup_position_in_grid.x / (arows * uint(QH_PER_TG));
        const uint qi = threadgroup_position_in_grid.x % (arows * uint(QH_PER_TG));
        const uint groups = q_heads / uint(QH_PER_TG);
        if (qgroup >= groups) { return; }
        const int s = basalt_load_i32(anchor_pos, 0ul);
        const int floor_pos = basalt_load_i32(anchor_pos, 1ul);
        const int lo = metal::max(metal::max(0, s - (int(window) - 1)), floor_pos);
        const int nkeys = metal::max(0, s - lo) + int(arows);
        const int nchunks = (nkeys + 63) / 64;
        const ulong row_stride = ulong(HD + 2);
        float M = -INFINITY;
        for (int c = 0; c < nchunks; ++c) {
            const ulong off = (((ulong(c) * ulong(groups) + ulong(qgroup)) * 32ul) + ulong(qi)) * row_stride;
            M = metal::max(M, part[off]);
        }
        float L = 0.0f;
        float o = 0.0f;
        for (int c = 0; c < nchunks; ++c) {
            const ulong off = (((ulong(c) * ulong(groups) + ulong(qgroup)) * 32ul) + ulong(qi)) * row_stride;
            const float mc = part[off];
            const float w = (mc == -INFINITY) ? 0.0f : metal::exp(mc - M);
            L += part[off + 1ul] * w;
            o = fma(part[off + 2ul + ulong(d)], w, o);
        }
        const float v = (L > 0.0f) ? (o / L) : 0.0f;
        const uint row = qi / uint(QH_PER_TG);
        const uint g = qi % uint(QH_PER_TG);
        const ulong out_off = (ulong(row) * ulong(q_heads) + ulong(qgroup * uint(QH_PER_TG) + g)) * ulong(HD) + ulong(d);
        out[out_off] = v;
        if (DUAL_H != 0) {
            outh[out_off] = half(v);
        }
        """

    static let topkPartSource = """
        threadgroup float vals[4096];
        threadgroup float wv[8];
        threadgroup int wi[8];
        const int row = int(threadgroup_position_in_grid.x);
        const int blk = int(threadgroup_position_in_grid.y);
        const ushort tid = thread_index_in_threadgroup;
        const ushort sg = simdgroup_index_in_threadgroup;
        const ushort lane = thread_index_in_simdgroup;
        const int n = int(basalt_load_u32(meta, 0ul));
        const int topb = int(basalt_load_u32(meta, 1ul));
        const int topk = int(basalt_load_u32(meta, 2ul));
        const int cs = (n + topb - 1) / topb;
        const int c0 = blk * cs;
        const int c1 = metal::min(c0 + cs, n);
        for (int i = int(tid); i < cs; i += 256) {
            vals[i] = (c0 + i < c1) ? float(logits[ulong(row) * ulong(n) + ulong(c0 + i)]) : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < topk; ++k) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            for (int i = int(tid); i < cs; i += 256) {
                const float va = vals[i];
                if (va > bv || (va == bv && i < bi)) { bv = va; bi = i; }
            }
            for (ushort o = 16u; o > 0u; o >>= 1u) {
                const float ov = simd_shuffle_xor(bv, o);
                const int oi = simd_shuffle_xor(bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { wv[sg] = bv; wi[sg] = bi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float v = wv[0];
                int ix = wi[0];
                for (int w = 1; w < 8; ++w) {
                    if (wv[w] > v || (wv[w] == v && wi[w] < ix)) { v = wv[w]; ix = wi[w]; }
                }
                const int o = (row * topb + blk) * topk + k;
                cval[o] = v;
                cidx[o] = (v == -INFINITY) ? -1 : (c0 + ix);
                if (v != -INFINITY) { vals[ix] = -INFINITY; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """

    static let topkMergeSource = """
        threadgroup float sv[1024];
        threadgroup int si[1024];
        threadgroup float wv[8];
        threadgroup int wi[8];
        threadgroup int wp[8];
        const int row = int(threadgroup_position_in_grid.x);
        const ushort tid = thread_index_in_threadgroup;
        const ushort sg = simdgroup_index_in_threadgroup;
        const ushort lane = thread_index_in_simdgroup;
        const int topb = int(basalt_load_u32(meta, 0ul));
        const int topk = int(basalt_load_u32(meta, 1ul));
        const int use_map = int(basalt_load_u32(meta, 2ul));
        const int nc = topb * topk;
        for (int i = int(tid); i < nc; i += 256) {
            sv[i] = float(cval[row * nc + i]);
            si[i] = int(cidx[row * nc + i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < topk; ++k) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            int bp = -1;
            for (int i = int(tid); i < nc; i += 256) {
                const int idx = si[i];
                const float va = sv[i];
                if (idx >= 0 && (va > bv || (va == bv && idx < bi))) { bv = va; bi = idx; bp = i; }
            }
            for (ushort o = 16u; o > 0u; o >>= 1u) {
                const float ov = simd_shuffle_xor(bv, o);
                const int oi = simd_shuffle_xor(bi, o);
                const int op = simd_shuffle_xor(bp, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
            }
            if (lane == 0u) { wv[sg] = bv; wi[sg] = bi; wp[sg] = bp; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float v = wv[0];
                int ix = wi[0];
                int p = wp[0];
                for (int w = 1; w < 8; ++w) {
                    if (wv[w] > v || (wv[w] == v && wi[w] < ix)) { v = wv[w]; ix = wi[w]; p = wp[w]; }
                }
                if (p >= 0) { si[p] = -1; }
                val[row * topk + k] = v;
                tok[row * topk + k] = p >= 0 ? (use_map != 0 ? basalt_load_i32(idx_map, ulong(ix)) : ix) : 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """
}

extension DFlash2MetalMSL {
    static let selectSource = """
        threadgroup float vp[256];
        threadgroup float sc[16];
        threadgroup int prev;
        const ushort tid = thread_index_in_threadgroup;
        const ushort w = simdgroup_index_in_threadgroup;
        const ushort lane = thread_index_in_simdgroup;
        const uint rank = basalt_load_u32(meta, 0ul);
        const uint rows = basalt_load_u32(meta, 1ul);
        const uint topk = basalt_load_u32(meta, 2ul);
        const uint chunks = rank / 32u;
        const uint rowb = (rank / 32u) * 18u;
        if (tid == 0u) { prev = basalt_load_i32(anchor_tok, 0ul); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < rows; ++i) {
            if (tid < rank) {
                float pv = 0.0f;
                if (IS_Q4 != 0) {
                    const ulong base_b = ulong(prev) * ulong(rowb) + (ulong(tid) >> 5u) * 18ul;
                    const ushort d16 = ushort(pred_cb[base_b]) | (ushort(pred_cb[base_b + 1ul]) << 8u);
                    const float d = float(as_type<half>(d16));
                    const uint jj = uint(tid) & 31u;
                    const uint q = jj < 16u ? (uint(pred_cb[base_b + 2ul + jj]) & 15u) : (uint(pred_cb[base_b + 2ul + jj - 16u]) >> 4u);
                    pv = d * (float(q) - 8.0f);
                } else {
                    pv = float(pred_cb[ulong(prev) * ulong(rank) + ulong(tid)]);
                }
                vp[tid] = pv * float(hp[ulong(i) * ulong(rank) + ulong(tid)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = uint(w) * 2u; j < uint(w) * 2u + 2u; ++j) {
                if (j < topk) {
                    const int t = basalt_load_i32(tok, ulong(i) * ulong(topk) + ulong(j));
                    float acc = 0.0f;
                    for (uint e = 0u; e < chunks; ++e) {
                        const uint idx = uint(lane) * chunks + e;
                        float sv = 0.0f;
                        if (IS_Q4 != 0) {
                            const ulong base_b = ulong(t) * ulong(rowb) + (ulong(idx) >> 5u) * 18ul;
                            const ushort d16 = ushort(succ_cb[base_b]) | (ushort(succ_cb[base_b + 1ul]) << 8u);
                            const float d = float(as_type<half>(d16));
                            const uint jj = idx & 31u;
                            const uint q = jj < 16u ? (uint(succ_cb[base_b + 2ul + jj]) & 15u) : (uint(succ_cb[base_b + 2ul + jj - 16u]) >> 4u);
                            sv = d * (float(q) - 8.0f);
                        } else {
                            sv = float(succ_cb[ulong(t) * ulong(rank) + ulong(idx)]);
                        }
                        acc = fma(sv, vp[idx], acc);
                    }
                    acc = simd_sum(acc);
                    if (lane == 0u) { sc[j] = float(unary[ulong(i) * ulong(topk) + ulong(j)]) + acc; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint bj = 0u;
                float bv = sc[0];
                for (uint j = 1u; j < topk; ++j) {
                    if (sc[j] > bv) { bv = sc[j]; bj = j; }
                }
                float z = 0.0f;
                for (uint j = 0u; j < topk; ++j) { z += metal::exp(sc[j] - bv); }
                const int chosen = basalt_load_i32(tok, ulong(i) * ulong(topk) + ulong(bj));
                out_tok[i] = chosen;
                out_prob[i] = 1.0f / z;
                prev = chosen;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """

    static let tapWeightedSource = """
        const uint gid = thread_position_in_grid.x;
        const uint rows = basalt_load_u32(meta, 0ul);
        const uint hc = basalt_load_u32(meta, 1ul);
        const uint n = basalt_load_u32(meta, 2ul);
        if (gid >= rows * n) { return; }
        const uint r = gid / n;
        const uint i = gid % n;
        float wsum = 0.0f;
        float rs = 0.0f;
        for (uint c = 0u; c < hc; ++c) {
            const float x = float(inj[ulong(r) * ulong(hc) + ulong(c)]) / float(hc);
            wsum += 2.0f / (1.0f + metal::exp(-x));
            rs += float(r_buf[(ulong(r) * ulong(hc) + ulong(c)) * ulong(n) + ulong(i)]);
        }
        out[gid] = static_cast<T>((rs + float(bo[gid]) * wsum) / float(hc));
        """

    static let tapCopySource = """
        const uint gid = thread_position_in_grid.x;
        const uint total = basalt_load_u32(meta, 0ul);
        if (gid >= total) { return; }
        out[gid] = static_cast<T>(src[gid]);
        """
}
