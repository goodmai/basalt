import Foundation

enum Raon1MHCWave2MSL {
    static let commonHeader = """
        #include <metal_math>
        #include <metal_simdgroup>
        inline float r1w2_sigmoid(float x) {
            return (x >= 0.0f)
                ? metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-x))
                : (metal::exp(x) / (1.0f + metal::exp(x)));
        }
        inline float r1w2_silu(float x) {
            return x * r1w2_sigmoid(x);
        }
        inline float r1w2_det_sum(float v) {
            for (ushort o = 16; o > 0; o >>= 1) {
                v += simd_shuffle_xor(v, o);
            }
            return v;
        }
        inline float r1w2_tg_sum(float v, threadgroup float* part, uint sg, uint lane) {
            v = r1w2_det_sum(v);
            if (lane == 0u) { part[sg] = v; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (uint i = 0u; i < 8u; ++i) { tot += part[i]; }
            return tot;
        }
        inline float r1w2_bo_at(
            device const float* bo,
            device const int* plan,
            device const float* ye,
            device const float* ysh,
            device const float* sgv,
            uint t,
            uint d,
            uint n,
            uint comb,
            uint topk
        ) {
            if (comb == 0u) { return bo[ulong(t) * ulong(n) + ulong(d)]; }
            float s = 0.0f;
            for (uint j = 0u; j < topk; ++j) {
                const int idx = plan[ulong(t) * ulong(topk) + ulong(j)];
                if (idx >= 0) {
                    const float ev = ye[ulong(idx) * ulong(n) + ulong(d)];
                    if (isfinite(ev)) { s += ev; }
                }
            }
            const float gs = r1w2_sigmoid(sgv[t]);
            return fma(gs, ysh[ulong(t) * ulong(n) + ulong(d)], s);
        }
        """

    static let fusedDownNormCombineSource = """
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint c = threadgroup_position_in_grid.y;
        const uint row_blk = threadgroup_position_in_grid.x;

        const uint n = uint(dims[0]);
        const uint hc = uint(dims[1]);
        const uint hc_lr = uint(dims[2]);
        const uint n_tok = uint(dims[3]);
        const uint apply = uint(dims[4]);
        const uint comb = uint(dims[5]);
        const uint topk = uint(dims[6]);
        const float eps = as_type<float>(uint(dims[7]));
        const uint nrows = hc_lr + hc;
        const uint nin = hc * n;

        const uint row = row_blk * 8u + sg;
        const uint rr = min(row, nrows - 1u);
        const device uchar* w_base = (rr < hc_lr)
            ? ((const device uchar*)w_down + ulong(rr) * ulong(hc) * ulong(n) * sizeof(WT))
            : ((const device uchar*)w_inject + ulong(rr - hc_lr) * ulong(hc) * ulong(n) * sizeof(WT));
        const device WT* w_stream = (const device WT*)w_base + ulong(c) * ulong(n);

        uint4 wr_prefetch[4];
        const bool can_prefetch = (sizeof(WT) == 2u) && (n <= 1024u) && ((n & 7u) == 0u);
        if (can_prefetch) {
            const device uint4* wp = (const device uint4*)w_stream;
            const uint n_vec = n / 8u;
            for (uint i = 0u; i < 4u; ++i) {
                const uint v_idx = lane + 32u * i;
                wr_prefetch[i] = (v_idx < n_vec) ? wp[v_idx] : uint4(0u);
            }
        }

        threadgroup float xs_tg[2560];
        threadgroup float part[8];
        threadgroup float g_tg;
        threadgroup float rs_tg;

        for (uint t = 0u; t < n_tok; ++t) {
            if (tid == 0u) {
                float g = 0.0f;
                if (apply != 0u) {
                    const ulong dp_base = (ulong(t) * ulong(nrows) + ulong(hc_lr + c)) * ulong(hc);
                    float ip = 0.0f;
                    for (uint s = 0u; s < hc; ++s) { ip += float(d_prev[dp_base + ulong(s)]); }
                    g = 2.0f * r1w2_sigmoid(ip / float(hc));
                }
                g_tg = g;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const device float* rt = r_in + ulong(t) * ulong(nin) + ulong(c) * ulong(n);
            float ss = 0.0f;
            for (uint d = tid; d < n; d += 256u) {
                float v = rt[d];
                if (apply != 0u) {
                    const float bo_v = r1w2_bo_at(bo, plan, ye, ysh, sgv, t, d, n, comb, topk);
                    v = fma(bo_v, g_tg, v);
                }
                xs_tg[d] = v;
                ss = fma(v, v, ss);
                if (row_blk == 0u) {
                    r_out[ulong(t) * ulong(nin) + ulong(c) * ulong(n) + ulong(d)] = v;
                }
            }
            const float tot = r1w2_tg_sum(ss, part, sg, lane);
            if (tid == 0u) {
                const float rsv = rsqrt(tot / float(n) + eps);
                rs_tg = rsv;
                if (row_blk == 0u) { rs_out[ulong(t) * ulong(hc) + ulong(c)] = rsv; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint d = tid; d < n; d += 256u) {
                xs_tg[d] = xs_tg[d] * float(wn[ulong(c) * ulong(n) + ulong(d)]) * rs_tg;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float acc = 0.0f;
            if (can_prefetch) {
                const uint n_vec = n / 8u;
                for (uint i = 0u; i < 4u; ++i) {
                    const uint v_idx = lane + 32u * i;
                    if (v_idx < n_vec) {
                        const uint d0 = v_idx * 8u;
                        const uint4 packed = wr_prefetch[i];
                        const uint words[4] = { packed.x, packed.y, packed.z, packed.w };
                        for (uint e = 0u; e < 4u; ++e) {
                            if (IS_BF16) {
                                const float w0 = as_type<float>(words[e] << 16u);
                                const float w1 = as_type<float>(words[e] & 0xFFFF0000u);
                                acc = fma(w0, xs_tg[d0 + 2u * e], acc);
                                acc = fma(w1, xs_tg[d0 + 2u * e + 1u], acc);
                            } else {
                                const half2 h2 = as_type<half2>(words[e]);
                                acc = fma(float(h2.x), xs_tg[d0 + 2u * e], acc);
                                acc = fma(float(h2.y), xs_tg[d0 + 2u * e + 1u], acc);
                            }
                        }
                    }
                }
            } else {
                for (uint d = lane; d < n; d += 32u) {
                    acc = fma(float(w_stream[d]), xs_tg[d], acc);
                }
            }
            const float sum_v = r1w2_det_sum(acc);
            if (lane == 0u && row < nrows) {
                d_out[(ulong(t) * ulong(nrows) + ulong(row)) * ulong(hc) + ulong(c)] = sum_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """

    static let hy4FlashHCMixNormSource = """
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tok = threadgroup_position_in_grid.x;
        const uint n = uint(dims[0]);
        const uint hc = uint(dims[1]);
        const uint mix_stride = uint(dims[2]);
        const float hc_eps = as_type<float>(uint(dims[3]));
        const float hc_mag = as_type<float>(uint(dims[4]));
        const float norm_eps = as_type<float>(uint(dims[5]));
        const uint post_gate = uint(dims[6]);

        const device float* m = mixes + ulong(tok) * ulong(mix_stride);
        float pre[8];
        for (uint i = 0u; i < hc; ++i) {
            pre[i] = r1w2_sigmoid(m[i] * scale[0] + base[i]) + hc_eps;
        }
        if (tid == 0u) {
            for (uint i = 0u; i < hc; ++i) {
                pre_out[ulong(tok) * ulong(hc) + ulong(i)] = pre[i];
                if (post_gate != 0u) {
                    post_out[ulong(tok) * ulong(hc) + ulong(i)] =
                        r1w2_sigmoid(m[hc + i] * scale[1] + base[hc + i]) * hc_mag + hc_eps;
                }
            }
        }
        const device float* xr = x + ulong(tok) * ulong(hc) * ulong(n);
        device float* cr = cur_out + ulong(tok) * ulong(n);
        float ss = 0.0f;
        for (uint d = tid; d < n; d += 256u) {
            float s = 0.0f;
            for (uint i = 0u; i < hc; ++i) {
                s += xr[ulong(i) * ulong(n) + ulong(d)] * pre[i];
            }
            cr[d] = s;
            ss += s * s;
        }
        threadgroup float part[8];
        const float sc = metal::precise::rsqrt(r1w2_tg_sum(ss, part, sg, lane) / float(n) + norm_eps);
        device float* yr = norm_out + ulong(tok) * ulong(n);
        for (uint d = tid; d < n; d += 256u) {
            yr[d] = (cr[d] * sc) * norm_w[d];
        }
        """
}
