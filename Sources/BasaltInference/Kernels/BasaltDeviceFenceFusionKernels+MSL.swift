import Foundation

enum BasaltDeviceFenceFusionMSL {
    static let header = """
        #include <metal_atomic>
        #include <metal_math>
        #include <metal_simdgroup>
        template <typename P> inline float dff_load_f(P ptr, ulong idx) { return float(ptr[idx]); }
        template <typename P> inline int dff_load_i(P ptr, ulong idx) { return int(ptr[idx]); }
        template <typename P> inline uint dff_load_u(P ptr, ulong idx) { return uint(ptr[idx]); }
        inline bool dff_is_nan(float x) { return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u; } inline bool dff_is_finite(float x) { return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u; }
        """
    static let routerGemvRoutePlanSource = """
        constexpr int MAX_IDX = 2147483647;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tgx = threadgroup_position_in_grid.x;
        const uint ngx = threadgroups_per_grid.x;
        const uint M = dff_load_u(dims, 0ul), K = dff_load_u(dims, 1ul), E = dff_load_u(dims, 2ul);
        const uint topk = dff_load_u(dims, 3ul), norm_topk = dff_load_u(dims, 4ul);
        const uint sm_first = dff_load_u(dims, 5ul), v_span = dff_load_u(dims, 6ul);
        const uint row = tgx * 16u + sg;
        if (row < E) {
            float acc[16];
            for (uint t = 0u; t < M; ++t) { acc[t] = 0.0f; }
            const ulong w_base = ulong(row) * ulong(K);
            for (uint k = lane; k < K; k += 32u) {
                const float wv = dff_load_f(w, w_base + ulong(k));
                for (uint t = 0u; t < M; ++t) {
                    acc[t] = fma(wv, dff_load_f(x, ulong(t) * ulong(K) + ulong(k)), acc[t]);
                }
            }
            for (uint t = 0u; t < M; ++t) {
                const float v = simd_sum(acc[t]);
                if (lane == 0u) { atomic_store_explicit(&logits[ulong(t) * ulong(E) + ulong(row)], v, memory_order_relaxed); }
            }
        }
        threadgroup uint last_tg;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) {
            last_tg = (atomic_fetch_add_explicit(&counter[0], 1u, memory_order_relaxed) == (ngx - 1u)) ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (last_tg == 0u) { return; }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        for (uint t = sg; t < M; t += 16u) {
            float vals[32];
            uint active_mask = 0u;
            float lane_max = -INFINITY;
            const ulong l_base = ulong(t) * ulong(E);
            for (int slot = 0; slot < PER_LANE; ++slot) {
                const uint col = lane + 32u * uint(slot);
                if (col < E) {
                    const float raw = atomic_load_explicit(&logits[l_base + ulong(col)], memory_order_relaxed);
                    const float clean = dff_is_nan(raw) ? -INFINITY : raw;
                    vals[slot] = clean;
                    active_mask |= (1u << uint(slot));
                    lane_max = max(lane_max, clean);
                } else { vals[slot] = -INFINITY; }
            }
            float row_max = -INFINITY, row_sum = 0.0f;
            if (sm_first != 0u) {
                row_max = simd_max(lane_max);
                float lane_exp = 0.0f;
                if (row_max == INFINITY) {
                    for (int slot = 0; slot < PER_LANE; ++slot) {
                        if (((active_mask >> uint(slot)) & 1u) != 0u && vals[slot] == INFINITY) { lane_exp += 1.0f; }
                    }
                } else if (row_max > -INFINITY) {
                    for (int slot = 0; slot < PER_LANE; ++slot) {
                        if (((active_mask >> uint(slot)) & 1u) != 0u) { lane_exp += metal::precise::exp(vals[slot] - row_max); }
                    }
                }
                row_sum = simd_sum(lane_exp);
            }
            float top_max = -INFINITY, my_top_val = -INFINITY;
            int my_top_idx = MAX_IDX;
            for (uint r = 0u; r < topk; ++r) {
                float lane_best = -INFINITY;
                for (int slot = 0; slot < PER_LANE; ++slot) {
                    if (((active_mask >> uint(slot)) & 1u) != 0u && vals[slot] > lane_best) { lane_best = vals[slot]; }
                }
                const float win_val = simd_max(lane_best);
                int lane_win = MAX_IDX;
                for (int slot = 0; slot < PER_LANE; ++slot) {
                    if (((active_mask >> uint(slot)) & 1u) != 0u && vals[slot] == win_val) {
                        const int col = int(lane) + 32 * slot;
                        if (col < lane_win) { lane_win = col; }
                    }
                }
                const int win_idx = simd_min(lane_win);
                if (win_idx < int(E) && lane == uint(win_idx & 31)) { active_mask &= ~(1u << uint(win_idx >> 5)); }
                if (r == 0u) { top_max = win_val; }
                if (lane == r) { my_top_val = win_val; my_top_idx = win_idx; }
            }
            float my_prob = 0.0f;
            if (sm_first != 0u) {
                if (lane < topk) {
                    if (row_max == INFINITY) { my_prob = (my_top_val == INFINITY && row_sum > 0.0f) ? metal::precise::divide(1.0f, row_sum) : 0.0f; }
                    else if (row_max > -INFINITY && row_sum > 0.0f) { my_prob = metal::precise::exp(my_top_val - row_max) / row_sum; }
                    else { my_prob = metal::precise::divide(1.0f, float(E)); }
                }
                if (norm_topk != 0u) {
                    const float p_sum = simd_sum(my_prob);
                    if (lane < topk) { my_prob = (p_sum > 0.0f) ? (my_prob / p_sum) : 0.0f; }
                }
            } else {
                if (lane < topk) {
                    if (top_max == INFINITY) { my_prob = (my_top_val == INFINITY) ? 1.0f : 0.0f; }
                    else if (top_max > -INFINITY) { my_prob = metal::precise::exp(my_top_val - top_max); }
                    else { my_prob = 1.0f; }
                }
                const float top_sum = simd_sum(my_prob);
                if (lane < topk) { my_prob = (top_sum > 0.0f) ? (my_prob / top_sum) : 0.0f; }
            }
            if (lane < topk) {
                const ulong o_idx = ulong(t) * ulong(topk) + ulong(lane);
                atomic_store_explicit(&indices[o_idx], my_top_idx, memory_order_relaxed);
                atomic_store_explicit(&weights[o_idx], my_prob, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        const uint ns = M * topk;
        const uint sentinel = (E <= 128u) ? 128u : 1024u;
        const uint pack_shift = (E <= 128u) ? 8u : 12u;
        threadgroup atomic_uint hist[1025];
        threadgroup uint starts[1025], sg_sums[16];
        for (uint i = tid; i <= sentinel; i += 512u) { atomic_store_explicit(hist + i, 0u, memory_order_relaxed); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tid; s < ns; s += 512u) {
            const int e_raw = atomic_load_explicit(&indices[s], memory_order_relaxed);
            const uint e = (e_raw >= 0 && uint(e_raw) < E) ? uint(e_raw) : sentinel;
            atomic_fetch_add_explicit(hist + e, 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint loc_u = 0u;
        for (uint k = 0u; k < 2u; ++k) {
            const uint e = tid * 2u + k;
            if (e < sentinel) {
                const uint c = atomic_load_explicit(hist + e, memory_order_relaxed);
                loc_u += (c + v_span - 1u) / v_span;
            }
        }
        uint b_off = simd_prefix_exclusive_sum(loc_u);
        const uint z = simd_sum(loc_u);
        if (lane == 0u) { sg_sums[sg] = z; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < sg; ++j) { b_off += sg_sums[j]; }
        uint cur = b_off;
        for (uint k = 0u; k < 2u; ++k) {
            const uint e = tid * 2u + k;
            if (e < sentinel) {
                const uint c = atomic_load_explicit(hist + e, memory_order_relaxed);
                const uint u = (c + v_span - 1u) / v_span;
                starts[e] = cur * v_span;
                atomic_store_explicit(hist + e, 0u, memory_order_relaxed);
                for (uint j = 0u; j < u; ++j) {
                    atomic_store_explicit(&plan_desc[1ul + ulong(cur + j)], e | (min(c - j * v_span, v_span) << pack_shift), memory_order_relaxed);
                }
                cur += u;
            }
        }
        if (tid == 511u) {
            const uint bad = atomic_load_explicit(hist + sentinel, memory_order_relaxed);
            const uint nu = (bad + v_span - 1u) / v_span;
            atomic_store_explicit(&plan_desc[0ul], cur + nu, memory_order_relaxed);
            starts[sentinel] = cur * v_span;
            atomic_store_explicit(hist + sentinel, 0u, memory_order_relaxed);
            for (uint j = 0u; j < nu; ++j) {
                atomic_store_explicit(&plan_desc[1ul + ulong(cur + j)], sentinel | (min(bad - j * v_span, v_span) << pack_shift), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tid; s < ns; s += 512u) {
            const int e_raw = atomic_load_explicit(&indices[s], memory_order_relaxed);
            const uint e = (e_raw >= 0 && uint(e_raw) < E) ? uint(e_raw) : sentinel;
            const uint pos = starts[e] + atomic_fetch_add_explicit(hist + e, 1u, memory_order_relaxed);
            atomic_store_explicit(&plan_order[pos], s, memory_order_relaxed);
        }
        if (tid == 0u) { atomic_store_explicit(&counter[0], 0u, memory_order_relaxed); }
        """

    static let gemvRMSNormSource = """
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint tgx = threadgroup_position_in_grid.x, ngx = threadgroups_per_grid.x;
        const uint M = dff_load_u(dims, 0ul), K = dff_load_u(dims, 1ul), N = dff_load_u(dims, 2ul);
        const float eps = dff_load_f(scalars, 0ul), inj_scale = dff_load_f(scalars, 1ul);
        const uint row = tgx * 8u + sg;
        if (row < N) {
            float acc[16];
            for (uint t = 0u; t < M; ++t) { acc[t] = 0.0f; }
            const ulong w_base = ulong(row) * ulong(K);
            for (uint k = lane; k < K; k += 32u) {
                const float wv = dff_load_f(w, w_base + ulong(k));
                for (uint t = 0u; t < M; ++t) {
                    acc[t] = fma(wv, dff_load_f(x, ulong(t) * ulong(K) + ulong(k)), acc[t]);
                }
            }
            for (uint t = 0u; t < M; ++t) {
                const float v = simd_sum(acc[t]);
                if (lane == 0u) {
                    const ulong idx = ulong(t) * ulong(N) + ulong(row);
                    atomic_store_explicit(&y[idx], v, memory_order_relaxed);
                    const float r_prev = dff_load_f(residual, idx);
                    const float g = HAS_GATE ? dff_load_f(gate, ulong(t)) * inj_scale : inj_scale;
                    atomic_store_explicit(&r_out[idx], fma(v, g, r_prev), memory_order_relaxed);
                }
            }
        }
        threadgroup uint last_tg;
        threadgroup float sg_part[8];
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) {
            last_tg = (atomic_fetch_add_explicit(&counter[0], 1u, memory_order_relaxed) == (ngx - 1u)) ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (last_tg == 0u) { return; }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        for (uint t = 0u; t < M; ++t) {
            const ulong r_base = ulong(t) * ulong(N);
            float ss = 0.0f;
            for (uint d = tid; d < N; d += 256u) {
                const float rv = atomic_load_explicit(&r_out[r_base + ulong(d)], memory_order_relaxed);
                ss = fma(rv, rv, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) { sg_part[sg] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (uint s = 0u; s < 8u; ++s) { tot += sg_part[s]; }
            const float rs = rsqrt(tot / float(N) + eps);
            for (uint d = tid; d < N; d += 256u) {
                const float rv = atomic_load_explicit(&r_out[r_base + ulong(d)], memory_order_relaxed);
                const float wn = dff_load_f(norm_w, ulong(d));
                atomic_store_explicit(&xn[r_base + ulong(d)], rv * wn * rs, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) { atomic_store_explicit(&counter[0], 0u, memory_order_relaxed); }
        """

    static let moeCombineRMSNormSource = """
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint tgx = threadgroup_position_in_grid.x, ngx = threadgroups_per_grid.x;
        const uint M = dff_load_u(dims, 0ul), K = dff_load_u(dims, 1ul), D = dff_load_u(dims, 2ul);
        const float eps = dff_load_f(scalars, 0ul);
        const ulong gid = ulong(tgx) * 256ul + ulong(tid);
        const ulong t_gid = gid / ulong(D), d_gid = gid % ulong(D);
        if (t_gid < ulong(M)) {
            float acc = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const float wk = dff_load_f(weights, t_gid * ulong(K) + ulong(k));
                const float ev = dff_load_f(experts, (t_gid * ulong(K) + ulong(k)) * ulong(D) + d_gid);
                if (dff_is_finite(wk) && dff_is_finite(ev)) { acc = fma(wk, ev, acc); }
            }
            const float r_prev = dff_load_f(residual, gid);
            atomic_store_explicit(&r_out[gid], acc + r_prev, memory_order_relaxed);
        }
        threadgroup uint last_tg;
        threadgroup float sg_part[8];
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0u) {
            last_tg = (atomic_fetch_add_explicit(&counter[0], 1u, memory_order_relaxed) == (ngx - 1u)) ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (last_tg == 0u) { return; }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        for (uint t = 0u; t < M; ++t) {
            const ulong r_base = ulong(t) * ulong(D);
            float ss = 0.0f;
            for (uint d = tid; d < D; d += 256u) {
                const float rv = atomic_load_explicit(&r_out[r_base + ulong(d)], memory_order_relaxed);
                ss = fma(rv, rv, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) { sg_part[sg] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = 0.0f;
            for (uint s = 0u; s < 8u; ++s) { tot += sg_part[s]; }
            const float rs = rsqrt(tot / float(D) + eps);
            for (uint d = tid; d < D; d += 256u) {
                const float rv = atomic_load_explicit(&r_out[r_base + ulong(d)], memory_order_relaxed);
                const float wn = dff_load_f(norm_w, ulong(d));
                atomic_store_explicit(&xn[r_base + ulong(d)], rv * wn * rs, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) { atomic_store_explicit(&counter[0], 0u, memory_order_relaxed); }
        """
}
