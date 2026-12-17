import MLX

enum Qwen4MegaMoEMSL {
    static let header = """
        #include <metal_simdgroup>
        #include <metal_math>
        \(Qwen4UzuCacheControlMSL.header)

        template <typename P>
        inline uint q4mm_u32(P ptr, int idx) {
            return uint(ptr[idx]);
        }

        inline float q4mm_sigmoid(float x) {
            return metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-x));
        }

        inline float q4mm_silu(float x) {
            return (x < -88.0f) ? 0.0f : (x * q4mm_sigmoid(x));
        }

        template <typename T>
        inline T q4mm_sat_impl(float v, T) {
            return static_cast<T>(v);
        }

        inline half q4mm_sat_impl(float v, half) {
            return half(clamp(v, -65504.0f, 65504.0f));
        }

        template <typename T>
        inline T q4mm_sat(float v) {
            return q4mm_sat_impl(v, T{});
        }

        inline float q4mm_simd_max(float v) {
            v = metal::max(v, simd_shuffle_xor(v, ushort(16)));
            v = metal::max(v, simd_shuffle_xor(v, ushort(8)));
            v = metal::max(v, simd_shuffle_xor(v, ushort(4)));
            v = metal::max(v, simd_shuffle_xor(v, ushort(2)));
            v = metal::max(v, simd_shuffle_xor(v, ushort(1)));
            return v;
        }

        inline void q4mm_route_topk(
            threadgroup float* logits,
            threadgroup uint* out_ids,
            threadgroup float* out_scores,
            uint num_experts,
            uint top_k,
            bool norm_prob,
            uint lane
        ) {
            float lmax = -INFINITY;
            for (uint e = lane; e < num_experts; e += 32u) {
                lmax = metal::max(lmax, logits[e]);
            }
            lmax = q4mm_simd_max(lmax);
            float sum_exp = 0.0f;
            for (uint e = lane; e < num_experts; e += 32u) {
                const float p = (lmax > -INFINITY) ? metal::precise::exp(logits[e] - lmax) : 0.0f;
                logits[e] = p;
                sum_exp += p;
            }
            sum_exp = simd_sum(sum_exp);
            const float inv_sum = (sum_exp > 0.0f) ? metal::precise::divide(1.0f, sum_exp) : 0.0f;
            for (uint e = lane; e < num_experts; e += 32u) {
                logits[e] *= inv_sum;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float w_sum = 0.0f;
            for (uint k = 0u; k < top_k; ++k) {
                float best_p = -1.0f;
                uint best_e = 0u;
                for (uint e = lane; e < num_experts; e += 32u) {
                    const float p = logits[e];
                    if (p > best_p) {
                        best_p = p;
                        best_e = e;
                    }
                }
                const float g_max = q4mm_simd_max(best_p);
                const uint cand = (best_p == g_max) ? best_e : 0xffffffffu;
                uint win_e = cand;
                win_e = metal::min(win_e, simd_shuffle_xor(win_e, ushort(16)));
                win_e = metal::min(win_e, simd_shuffle_xor(win_e, ushort(8)));
                win_e = metal::min(win_e, simd_shuffle_xor(win_e, ushort(4)));
                win_e = metal::min(win_e, simd_shuffle_xor(win_e, ushort(2)));
                win_e = metal::min(win_e, simd_shuffle_xor(win_e, ushort(1)));
                if (lane == 0u) {
                    out_ids[k] = win_e;
                    const float wp = metal::max(0.0f, logits[win_e]);
                    out_scores[k] = wp;
                    w_sum += wp;
                    logits[win_e] = -1.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (lane == 0u && norm_prob && w_sum > 0.0f) {
                const float inv_w = metal::precise::divide(1.0f, w_sum);
                for (uint k = 0u; k < top_k; ++k) {
                    out_scores[k] *= inv_w;
                }
            }
        }
        """

    static let megaDenseSource = """
        const uint D = q4mm_u32(params, 1);
        const uint H = q4mm_u32(params, 2);
        const uint E = q4mm_u32(params, 3);
        const uint TOPK = q4mm_u32(params, 4);
        const bool NORM_PROB = q4mm_u32(params, 5) != 0u;
        const bool HAS_SH = q4mm_u32(params, 6) != 0u;
        const uint SH_H = q4mm_u32(params, 7);
        const bool HAS_SH_GATE = q4mm_u32(params, 8) != 0u;
        const uint tok = uint(threadgroup_position_in_grid.z);
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint tid = sg * 32u + lane;

        threadgroup float tg_x[2048];
        threadgroup float tg_accum[2048];
        threadgroup float tg_act[2048];
        threadgroup float tg_logits[512];
        threadgroup uint tg_ids[16];
        threadgroup float tg_scores[16];
        threadgroup float sh_scale;

        const ulong x_base = ulong(tok) * ulong(D);
        for (uint c = tid; c < D; c += 256u) {
            tg_x[c] = float(x[x_base + ulong(c)]);
            tg_accum[c] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint e = sg; e < E; e += 8u) {
            const ulong r_base = ulong(e) * ulong(D);
            float acc = 0.0f;
            for (uint c = lane; c < D; c += 32u) {
                acc = fma(float(load_cache_control<CachePolicy::BypassL1L2>(router_w + r_base + ulong(c))), tg_x[c], acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                tg_logits[e] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            q4mm_route_topk(tg_logits, tg_ids, tg_scores, E, TOPK, NORM_PROB, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint slot = 0u; slot < TOPK; ++slot) {
            const uint eid = tg_ids[slot];
            const float score = tg_scores[slot];
            const ulong e_up_base = ulong(eid) * ulong(H) * ulong(D);
            for (uint h = sg; h < H; h += 8u) {
                const ulong row_off = e_up_base + ulong(h) * ulong(D);
                float u_acc = 0.0f;
                float g_acc = 0.0f;
                for (uint c = lane; c < D; c += 32u) {
                    const float xv = tg_x[c];
                    u_acc = fma(float(load_cache_control<CachePolicy::BypassL1L2>(up_w + row_off + ulong(c))), xv, u_acc);
                    g_acc = fma(float(load_cache_control<CachePolicy::BypassL1L2>(gate_w + row_off + ulong(c))), xv, g_acc);
                }
                const float u = simd_sum(u_acc);
                const float g = simd_sum(g_acc);
                if (lane == 0u) {
                    const float gt = float(static_cast<T>(g));
                    const float ut = float(static_cast<T>(u));
                    tg_act[h] = float(q4mm_sat<T>(q4mm_silu(gt) * ut));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const ulong e_dn_base = ulong(eid) * ulong(D) * ulong(H);
            for (uint r = sg; r < D; r += 8u) {
                const ulong row_off = e_dn_base + ulong(r) * ulong(H);
                float d_acc = 0.0f;
                for (uint h = lane; h < H; h += 32u) {
                    d_acc = fma(float(load_cache_control<CachePolicy::BypassL1L2>(down_w + row_off + ulong(h))), tg_act[h], d_acc);
                }
                const float d_val = simd_sum(d_acc);
                if (lane == 0u) {
                    tg_accum[r] = fma(float(static_cast<T>(d_val)), score, tg_accum[r]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (HAS_SH) {
            if (sg == 0u) {
                float sg_dot = 0.0f;
                if (HAS_SH_GATE) {
                    for (uint c = lane; c < D; c += 32u) {
                        sg_dot = fma(float(sh_router_w[c]), tg_x[c], sg_dot);
                    }
                    sg_dot = simd_sum(sg_dot);
                }
                if (lane == 0u) {
                    sh_scale = HAS_SH_GATE ? float(static_cast<T>(q4mm_sigmoid(sg_dot))) : 1.0f;
                }
            }
            for (uint h = sg; h < SH_H; h += 8u) {
                const ulong row_off = ulong(h) * ulong(D);
                float u_acc = 0.0f;
                float g_acc = 0.0f;
                for (uint c = lane; c < D; c += 32u) {
                    const float xv = tg_x[c];
                    u_acc = fma(float(load_cache_control<CachePolicy::BypassL1L2>(sh_up_w + row_off + ulong(c))), xv, u_acc);
                    g_acc = fma(float(load_cache_control<CachePolicy::BypassL1L2>(sh_gate_w + row_off + ulong(c))), xv, g_acc);
                }
                const float u = simd_sum(u_acc);
                const float g = simd_sum(g_acc);
                if (lane == 0u) {
                    const float gt = float(static_cast<T>(g));
                    const float ut = float(static_cast<T>(u));
                    tg_act[h] = float(q4mm_sat<T>(q4mm_silu(gt) * ut));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float sh_w = sh_scale;
            for (uint r = sg; r < D; r += 8u) {
                const ulong row_off = ulong(r) * ulong(SH_H);
                float d_acc = 0.0f;
                for (uint h = lane; h < SH_H; h += 32u) {
                    d_acc = fma(float(load_cache_control<CachePolicy::BypassL1L2>(sh_down_w + row_off + ulong(h))), tg_act[h], d_acc);
                }
                const float d_val = simd_sum(d_acc);
                if (lane == 0u) {
                    tg_accum[r] = fma(float(static_cast<T>(d_val)), sh_w, tg_accum[r]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint c = tid; c < D; c += 256u) {
            out[x_base + ulong(c)] = static_cast<T>(tg_accum[c]);
        }
        """

    static let megaQAffineSource = """
        const uint D = q4mm_u32(params, 1);
        const uint H = q4mm_u32(params, 2);
        const uint E = q4mm_u32(params, 3);
        const uint TOPK = q4mm_u32(params, 4);
        const bool NORM_PROB = q4mm_u32(params, 5) != 0u;
        const bool HAS_SH = q4mm_u32(params, 6) != 0u;
        const bool HAS_SH_GATE = q4mm_u32(params, 7) != 0u;
        const uint tok = uint(threadgroup_position_in_grid.z);
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint tid = sg * 32u + lane;

        constexpr uint ELEMS = 32u / BITS;
        constexpr uint MASK = (1u << BITS) - 1u;
        const uint w_d = D / ELEMS;
        const uint g_d = D / GS;
        const uint w_h = H / ELEMS;
        const uint g_h = H / GS;

        threadgroup float tg_x[2048];
        threadgroup float tg_accum[2048];
        threadgroup float tg_act[2048];
        threadgroup float tg_logits[512];
        threadgroup uint tg_ids[16];
        threadgroup float tg_scores[16];

        const ulong x_base = ulong(tok) * ulong(D);
        for (uint c = tid; c < D; c += 256u) {
            tg_x[c] = float(x[x_base + ulong(c)]);
            tg_accum[c] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint e = sg; e < E; e += 8u) {
            const ulong r_base = ulong(e) * ulong(D);
            float acc = 0.0f;
            for (uint c = lane; c < D; c += 32u) {
                acc = fma(float(load_cache_control<CachePolicy::BypassL1L2>(router_w + r_base + ulong(c))), tg_x[c], acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) {
                tg_logits[e] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            q4mm_route_topk(tg_logits, tg_ids, tg_scores, E, TOPK, NORM_PROB, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint slot = 0u; slot < TOPK; ++slot) {
            const uint eid = tg_ids[slot];
            const float score = tg_scores[slot];
            const ulong e_w_base = ulong(eid) * ulong(H) * ulong(w_d);
            const ulong e_s_base = ulong(eid) * ulong(H) * ulong(g_d);
            for (uint h = sg; h < H; h += 8u) {
                const ulong w_off = e_w_base + ulong(h) * ulong(w_d);
                const ulong s_off = e_s_base + ulong(h) * ulong(g_d);
                float u_acc = 0.0f;
                float g_acc = 0.0f;
                for (uint wi = lane; wi < w_d; wi += 32u) {
                    const uint wu = load_cache_control<CachePolicy::BypassL1L2>(up_w + w_off + ulong(wi));
                    const uint wg = load_cache_control<CachePolicy::BypassL1L2>(gate_w + w_off + ulong(wi));
                    const uint k0 = wi * ELEMS;
                    const uint gi = k0 / GS;
                    float du = 0.0f;
                    float dg = 0.0f;
                    float xs = 0.0f;
                    for (uint j = 0u; j < ELEMS; ++j) {
                        const float xv = tg_x[k0 + j];
                        xs += xv;
                        du = fma(float((wu >> (j * BITS)) & MASK), xv, du);
                        dg = fma(float((wg >> (j * BITS)) & MASK), xv, dg);
                    }
                    u_acc += fma(du, float(load_cache_control<CachePolicy::BypassL1>(up_s + s_off + ulong(gi))), xs * float(load_cache_control<CachePolicy::BypassL1>(up_b + s_off + ulong(gi))));
                    g_acc += fma(dg, float(load_cache_control<CachePolicy::BypassL1>(gate_s + s_off + ulong(gi))), xs * float(load_cache_control<CachePolicy::BypassL1>(gate_b + s_off + ulong(gi))));
                }
                const float u = simd_sum(u_acc);
                const float g = simd_sum(g_acc);
                if (lane == 0u) {
                    const float gt = float(static_cast<T>(g));
                    const float ut = float(static_cast<T>(u));
                    tg_act[h] = float(q4mm_sat<T>(q4mm_silu(gt) * ut));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const ulong d_w_base = ulong(eid) * ulong(D) * ulong(w_h);
            const ulong d_s_base = ulong(eid) * ulong(D) * ulong(g_h);
            for (uint r = sg; r < D; r += 8u) {
                const ulong w_off = d_w_base + ulong(r) * ulong(w_h);
                const ulong s_off = d_s_base + ulong(r) * ulong(g_h);
                float d_acc = 0.0f;
                for (uint wi = lane; wi < w_h; wi += 32u) {
                    const uint wd = load_cache_control<CachePolicy::BypassL1L2>(down_w + w_off + ulong(wi));
                    const uint k0 = wi * ELEMS;
                    const uint gi = k0 / GS;
                    float dd = 0.0f;
                    float xs = 0.0f;
                    for (uint j = 0u; j < ELEMS; ++j) {
                        const float av = tg_act[k0 + j];
                        xs += av;
                        dd = fma(float((wd >> (j * BITS)) & MASK), av, dd);
                    }
                    d_acc += fma(dd, float(load_cache_control<CachePolicy::BypassL1>(down_s + s_off + ulong(gi))), xs * float(load_cache_control<CachePolicy::BypassL1>(down_b + s_off + ulong(gi))));
                }
                const float d_val = simd_sum(d_acc);
                if (lane == 0u) {
                    tg_accum[r] = fma(float(static_cast<T>(d_val)), score, tg_accum[r]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (HAS_SH) {
            const float sg_w = HAS_SH_GATE ? float(static_cast<T>(q4mm_sigmoid(float(sh_gate[tok])))) : 1.0f;
            for (uint c = tid; c < D; c += 256u) {
                tg_accum[c] = fma(float(sh_out[x_base + ulong(c)]), sg_w, tg_accum[c]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint c = tid; c < D; c += 256u) {
            out[x_base + ulong(c)] = static_cast<T>(tg_accum[c]);
        }
        """
}
