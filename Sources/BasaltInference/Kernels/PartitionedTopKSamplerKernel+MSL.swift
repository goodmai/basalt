import BasaltCore
import MLX

enum PartitionedTopKSamplerMSL {
    static let header = BasaltMetalPrelude.headerAndRecordDump(
        kernelName: "basalt_partitioned_topk_sampler",
        features: [.math, .simdgroup, .templatedLoads, .nanMath],
        source: stage1Source + "\n" + stage2Source,
        extra: """
        inline void ptks_better(thread float& bv, thread int& bi, float v, int i) {
            if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }

        inline void ptks_tg_argmax(
            thread float& bv,
            thread int& bi,
            threadgroup float* sv,
            threadgroup int* si,
            ushort sg,
            ushort lane
        ) {
            for (ushort m = 16u; m > 0u; m >>= 1u) {
                const float ov = simd_shuffle_xor(bv, m);
                const int oi = simd_shuffle_xor(bi, m);
                ptks_better(bv, bi, ov, oi);
            }
            if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bv = -INFINITY;
            bi = 0x7fffffff;
            for (int k = 0; k < 8; ++k) {
                ptks_better(bv, bi, sv[k], si[k]);
            }
        }

        inline float ptks_philox_u(ulong seed, ulong ctr) {
            uint c0 = uint(ctr);
            uint c1 = uint(ctr >> 32u);
            uint c2 = uint(seed);
            uint c3 = uint(seed >> 32u);
            for (uint i = 0u; i < 10u; ++i) {
                const uint hi0 = mulhi(0x9E3779B9u, c0);
                const uint hi1 = mulhi(0xBB67AE85u, c2);
                const uint lo0 = 0x9E3779B9u * c0;
                const uint lo1 = 0xBB67AE85u * c2;
                const uint n0 = hi1 ^ c1 ^ i;
                const uint n1 = lo1;
                const uint n2 = hi0 ^ c3;
                const uint n3 = lo0;
                c0 = n0;
                c1 = n1;
                c2 = n2;
                c3 = n3;
            }
            return float(c0 >> 8u) * (1.0f / 16777216.0f);
        }
        """
    )

    static let stage1Source = """
        const uint tid = uint(thread_position_in_threadgroup.x);
        const uint part = uint(threadgroup_position_in_grid.x);
        const uint row = uint(threadgroup_position_in_grid.y);
        const ushort sg = ushort(simdgroup_index_in_threadgroup);
        const ushort lane = ushort(thread_index_in_simdgroup);

        const uint n_vocab = uint(N);
        const uint parts = basalt_load_u32(meta, 0ul);
        const uint k = basalt_load_u32(meta, 1ul);
        const uint hist_len = basalt_load_u32(meta, 2ul);
        const uint pen_n = basalt_load_u32(meta, 3ul);
        const uint flags = basalt_load_u32(meta, 4ul);
        const uint rows = basalt_load_u32(meta, 5ul);
        if (tid >= 256u || row >= rows || part >= parts) { return; }

        const float rep = basalt_load_f32(params, 3ul);
        const float freq = basalt_load_f32(params, 4ul);
        const float pres = basalt_load_f32(params, 5ul);

        threadgroup float sv[4096];
        threadgroup float rv[8];
        threadgroup int ri[8];

        const uint per = (n_vocab + parts - 1u) / parts;
        const uint b0 = part * per;
        const uint b1 = min(b0 + per, n_vocab);
        const uint cnt = (b1 > b0) ? (b1 - b0) : 0u;
        const ulong row_offset = ulong(row) * ulong(n_vocab);
        const ulong hist_offset = ulong(row) * ulong(hist_len) + ulong(hist_len - pen_n);

        for (uint i = tid; i < 4096u; i += 256u) {
            float s = -INFINITY;
            if (i < cnt) {
                const uint v = b0 + i;
                s = float(logits[row_offset + ulong(v)]);
                if ((flags & 1u) != 0u) { s += basalt_load_f32(bias, ulong(v)); }
                if ((flags & 4u) != 0u && pen_n > 0u) {
                    int c = 0;
                    for (uint j = 0u; j < pen_n; ++j) {
                        c += (basalt_load_i32(hist, hist_offset + ulong(j)) == int(v)) ? 1 : 0;
                    }
                    if (c > 0) {
                        if (rep != 1.0f && rep > 0.0f) {
                            s = (s <= 0.0f) ? (s * rep) : (s / rep);
                        }
                        s -= float(c) * freq + pres;
                    }
                }
                if (basalt_is_nan(s)) { s = -INFINITY; }
            }
            sv[i] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong out_base = (ulong(row) * ulong(parts) + ulong(part)) * ulong(k);
        for (uint r = 0u; r < k; ++r) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            for (uint i = tid; i < cnt; i += 256u) {
                const float s = sv[i];
                if (s > bv || (s == bv && int(i) < bi)) {
                    bv = s;
                    bi = int(i);
                }
            }
            ptks_tg_argmax(bv, bi, rv, ri, sg, lane);
            if (tid == 0u) {
                cv[out_base + ulong(r)] = bv;
                ci[out_base + ulong(r)] = (bi < int(cnt)) ? int(b0) + bi : 0x7fffffff;
                if (bi < int(cnt)) { sv[bi] = -INFINITY; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """

    static let stage2Source = """
        const uint tid = uint(thread_position_in_threadgroup.x);
        const uint row = uint(threadgroup_position_in_grid.y);
        const ushort sg = ushort(simdgroup_index_in_threadgroup);
        const ushort lane = ushort(thread_index_in_simdgroup);

        const uint n = min(4096u, uint(N));
        const uint n_vocab = basalt_load_u32(meta, 0ul);
        const uint k = min(64u, basalt_load_u32(meta, 1ul));
        const uint min_keep = basalt_load_u32(meta, 2ul);
        const uint flags = basalt_load_u32(meta, 3ul);
        const uint rows = basalt_load_u32(meta, 4ul);
        const uint seed_lo = basalt_load_u32(meta, 5ul);
        const uint seed_hi = basalt_load_u32(meta, 6ul);
        const uint ctr_lo = basalt_load_u32(meta, 7ul);
        const uint ctr_hi = basalt_load_u32(meta, 8ul);
        if (tid >= 256u || row >= rows || k == 0u) { return; }

        const float top_p = basalt_load_f32(params, 0ul);
        const float min_p = basalt_load_f32(params, 1ul);
        const float inv_t = basalt_load_f32(params, 2ul);

        threadgroup float cvs[4096];
        threadgroup float rv[8];
        threadgroup int ri[8];
        threadgroup int sel_id[64];
        threadgroup float sel_lg[64];

        const ulong row_offset = ulong(row) * ulong(n);
        for (uint i = tid; i < n; i += 256u) {
            cvs[i] = basalt_load_f32(cv, row_offset + ulong(i));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < k; ++r) {
            float bv = -INFINITY;
            int bi = 0x7fffffff;
            for (uint i = tid; i < n; i += 256u) {
                const float v = cvs[i];
                if (v > bv) { bv = v; bi = int(i); }
            }
            ptks_tg_argmax(bv, bi, rv, ri, sg, lane);
            int mn = 0x7fffffff;
            if (bv > -INFINITY) {
                for (uint i = tid; i < n; i += 256u) {
                    if (cvs[i] == bv) {
                        mn = min(mn, basalt_load_i32(ci, row_offset + ulong(i)));
                    }
                }
            }
            mn = simd_min(mn);
            if (lane == 0u) { ri[sg] = mn; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int s = 0; s < 8; ++s) { mn = min(mn, ri[s]); }
            if (bv > -INFINITY) {
                for (uint i = tid; i < n; i += 256u) {
                    if (cvs[i] == bv && basalt_load_i32(ci, row_offset + ulong(i)) == mn) {
                        cvs[i] = -INFINITY;
                    }
                }
            }
            if (tid == 0u) {
                sel_id[r] = (bv > -INFINITY && mn < int(n_vocab)) ? mn : 0;
                sel_lg[r] = bv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid != 0u) { return; }
        int pick = sel_id[0];
        if ((flags & 2u) == 0u) {
            uint n_keep = k;
            float mx = sel_lg[0];
            for (uint i = 1u; i < k; ++i) { mx = max(mx, sel_lg[i]); }
            if (top_p > 0.0f && top_p < 1.0f && mx > -INFINITY) {
                float sum = 0.0f;
                for (uint i = 0u; i < k; ++i) {
                    if (sel_lg[i] > -INFINITY) { sum += metal::exp(sel_lg[i] - mx); }
                }
                if (sum > 0.0f) {
                    float cum = 0.0f;
                    uint cut = k;
                    for (uint i = 0u; i < k; ++i) {
                        if (sel_lg[i] > -INFINITY) { cum += metal::exp(sel_lg[i] - mx) / sum; }
                        if (cum >= top_p) { cut = i + 1u; break; }
                    }
                    const uint mk = (min_keep < k) ? min_keep : k;
                    if (cut < mk) { cut = mk; }
                    n_keep = max(1u, cut);
                }
            }
            if (min_p > 0.0f && sel_lg[0] > -INFINITY) {
                const float thresh = sel_lg[0] + metal::log(min_p);
                for (uint i = 0u; i < n_keep; ++i) {
                    if (sel_lg[i] < thresh) { n_keep = max(1u, i); break; }
                }
            }
            float smx = sel_lg[0] * inv_t;
            for (uint i = 1u; i < n_keep; ++i) {
                if (sel_lg[i] > -INFINITY) { smx = max(smx, sel_lg[i] * inv_t); }
            }
            float sum = 0.0f;
            for (uint i = 0u; i < n_keep; ++i) {
                if (sel_lg[i] > -INFINITY) { sum += metal::exp(sel_lg[i] * inv_t - smx); }
            }
            pick = sel_id[n_keep - 1u];
            if (sum > 0.0f) {
                const ulong seed = ulong(seed_lo) | (ulong(seed_hi) << 32u);
                const ulong ctr = (ulong(ctr_lo) | (ulong(ctr_hi) << 32u)) + ulong(row);
                const float u = ptks_philox_u(seed, ctr);
                float cum = 0.0f;
                for (uint i = 0u; i < n_keep; ++i) {
                    if (sel_lg[i] > -INFINITY) {
                        cum += metal::exp(sel_lg[i] * inv_t - smx) / sum;
                    }
                    if (u < cum) { pick = sel_id[i]; break; }
                }
            }
        }
        out_id[row] = pick;
        """
}
