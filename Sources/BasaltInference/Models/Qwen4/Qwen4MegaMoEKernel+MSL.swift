import MLX

enum Qwen4MegaMoEMSL {
    static let header = """
        #include <metal_simdgroup>
        #include <metal_math>
        \(Qwen4UzuCacheControlMSL.header)

        template <typename P>
        inline uint q4mm_u32(P ptr, ulong idx) {
            return uint(ptr[idx]);
        }

        template <typename P>
        inline int q4mm_i32(P ptr, ulong idx) {
            return int(ptr[idx]);
        }

        template <typename P>
        inline float q4mm_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        inline uint4 q4mm_load_u4(const device uint* p) {
            return load_cache_control<CachePolicy::BypassL1L2>(reinterpret_cast<const device uint4*>(p));
        }

        inline uint4 q4mm_load_u4(const constant uint* p) {
            return uint4(p[0], p[1], p[2], p[3]);
        }

        inline float q4mm_sigmoid(float x) {
            const float c = clamp(x, -88.0f, 88.0f);
            return metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-c));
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

        inline float q4mm_dot8_q4(uint w, threadgroup const float* xp, thread float& xsum) {
            const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            xsum += ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            float a = float(w & 0xFu) * x0;
            a = fma(float((w >> 4) & 0xFu), x1, a);
            a = fma(float((w >> 8) & 0xFu), x2, a);
            a = fma(float((w >> 12) & 0xFu), x3, a);
            a = fma(float((w >> 16) & 0xFu), x4, a);
            a = fma(float((w >> 20) & 0xFu), x5, a);
            a = fma(float((w >> 24) & 0xFu), x6, a);
            a = fma(float((w >> 28) & 0xFu), x7, a);
            return a;
        }

        inline float q4mm_dot8_q4_nosum(uint w, threadgroup const float* xp) {
            float a = float(w & 0xFu) * xp[0];
            a = fma(float((w >> 4) & 0xFu), xp[1], a);
            a = fma(float((w >> 8) & 0xFu), xp[2], a);
            a = fma(float((w >> 12) & 0xFu), xp[3], a);
            a = fma(float((w >> 16) & 0xFu), xp[4], a);
            a = fma(float((w >> 20) & 0xFu), xp[5], a);
            a = fma(float((w >> 24) & 0xFu), xp[6], a);
            a = fma(float((w >> 28) & 0xFu), xp[7], a);
            return a;
        }

        inline float q4mm_dot32_q4(uint4 wv, threadgroup const float* xp, thread float& xsum) {
            return q4mm_dot8_q4(wv.x, xp, xsum)
                 + q4mm_dot8_q4(wv.y, xp + 8, xsum)
                 + q4mm_dot8_q4(wv.z, xp + 16, xsum)
                 + q4mm_dot8_q4(wv.w, xp + 24, xsum);
        }

        inline float q4mm_dot32_q4_nosum(uint4 wv, threadgroup const float* xp) {
            return q4mm_dot8_q4_nosum(wv.x, xp)
                 + q4mm_dot8_q4_nosum(wv.y, xp + 8)
                 + q4mm_dot8_q4_nosum(wv.z, xp + 16)
                 + q4mm_dot8_q4_nosum(wv.w, xp + 24);
        }

        inline float q4mm_dot4_q8(uint w, threadgroup const float* xp, thread float& xsum) {
            const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            xsum += (x0 + x1) + (x2 + x3);
            float a = float(w & 0xFFu) * x0;
            a = fma(float((w >> 8) & 0xFFu), x1, a);
            a = fma(float((w >> 16) & 0xFFu), x2, a);
            a = fma(float((w >> 24) & 0xFFu), x3, a);
            return a;
        }

        inline float q4mm_dot4_q8_nosum(uint w, threadgroup const float* xp) {
            float a = float(w & 0xFFu) * xp[0];
            a = fma(float((w >> 8) & 0xFFu), xp[1], a);
            a = fma(float((w >> 16) & 0xFFu), xp[2], a);
            a = fma(float((w >> 24) & 0xFFu), xp[3], a);
            return a;
        }

        inline float q4mm_dot16_q8(uint4 wv, threadgroup const float* xp, thread float& xsum) {
            return q4mm_dot4_q8(wv.x, xp, xsum)
                 + q4mm_dot4_q8(wv.y, xp + 4, xsum)
                 + q4mm_dot4_q8(wv.z, xp + 8, xsum)
                 + q4mm_dot4_q8(wv.w, xp + 12, xsum);
        }

        inline float q4mm_dot16_q8_nosum(uint4 wv, threadgroup const float* xp) {
            return q4mm_dot4_q8_nosum(wv.x, xp)
                 + q4mm_dot4_q8_nosum(wv.y, xp + 4)
                 + q4mm_dot4_q8_nosum(wv.z, xp + 8)
                 + q4mm_dot4_q8_nosum(wv.w, xp + 12);
        }
        """

    static let denseGateUpActSource = """
        const uint D = q4mm_u32(params, 1ul);
        const uint H = q4mm_u32(params, 2ul);
        const uint E = q4mm_u32(params, 3ul);
        const uint TOPK = q4mm_u32(params, 4ul);
        const uint p = uint(threadgroup_position_in_grid.z);
        const uint tgY = uint(threadgroup_position_in_grid.y);
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint tid = sg * 32u + lane;
        const uint tok = p / TOPK;

        threadgroup float tg_x[2048];
        const ulong x_base = ulong(tok) * ulong(D);
        for (uint c = tid; c < D; c += 128u) {
            tg_x[c] = q4mm_load_f(x, x_base + ulong(c));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint h0 = (tgY * 4u + sg) * 2u;
        if (h0 >= H) { return; }
        const uint last = min(1u, H - 1u - h0);
        const int eid = q4mm_i32(expert_ids, ulong(p));
        const ulong act_base = ulong(p) * ulong(H);
        if (eid < 0 || uint(eid) >= E) {
            if (lane == 0u) {
                for (uint r = 0u; r <= last; ++r) {
                    act[act_base + ulong(h0 + r)] = static_cast<T>(0.0f);
                }
            }
            return;
        }
        const ulong e_base = ulong(eid) * ulong(H) * ulong(D);
        float u_acc[2] = {0.0f, 0.0f};
        float g_acc[2] = {0.0f, 0.0f};
        for (uint c = lane; c < D; c += 32u) {
            const float xv = tg_x[c];
            for (uint r = 0u; r <= last; ++r) {
                const ulong off = e_base + ulong(h0 + r) * ulong(D) + ulong(c);
                u_acc[r] = fma(float(load_cache_control<CachePolicy::BypassL1L2>(up_w + off)), xv, u_acc[r]);
                g_acc[r] = fma(float(load_cache_control<CachePolicy::BypassL1L2>(gate_w + off)), xv, g_acc[r]);
            }
        }
        for (uint r = 0u; r <= last; ++r) {
            const float u = simd_sum(u_acc[r]);
            const float g = simd_sum(g_acc[r]);
            if (lane == 0u) {
                const float gt = float(static_cast<T>(g));
                const float ut = float(static_cast<T>(u));
                act[act_base + ulong(h0 + r)] = q4mm_sat<T>(q4mm_silu(gt) * ut);
            }
        }
        """

    static let denseDownCombineSource = """
        const uint D = q4mm_u32(params, 1ul);
        const uint H = q4mm_u32(params, 2ul);
        const uint E = q4mm_u32(params, 3ul);
        const uint TOPK = q4mm_u32(params, 4ul);
        const bool HAS_SH = q4mm_u32(params, 5ul) != 0u;
        const bool HAS_SH_GATE = q4mm_u32(params, 6ul) != 0u;
        const uint tok = uint(threadgroup_position_in_grid.z);
        const uint tgY = uint(threadgroup_position_in_grid.y);
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint tid = sg * 32u + lane;
        const uint r0 = (tgY * 4u + sg) * 2u;
        const bool active = r0 < D;
        const uint last = active ? min(1u, D - 1u - r0) : 0u;

        threadgroup float tg_act[2048];
        float out_acc[2] = {0.0f, 0.0f};
        for (uint slot = 0u; slot < TOPK; ++slot) {
            const uint p = tok * TOPK + slot;
            const ulong act_base = ulong(p) * ulong(H);
            for (uint h = tid; h < H; h += 128u) {
                tg_act[h] = q4mm_load_f(act, act_base + ulong(h));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int eid = q4mm_i32(expert_ids, ulong(p));
            const float score = q4mm_load_f(expert_scores, ulong(p));
            if (active && eid >= 0 && uint(eid) < E) {
                const ulong e_base = ulong(eid) * ulong(D) * ulong(H);
                float d_acc[2] = {0.0f, 0.0f};
                for (uint h = lane; h < H; h += 32u) {
                    const float av = tg_act[h];
                    for (uint r = 0u; r <= last; ++r) {
                        const ulong off = e_base + ulong(r0 + r) * ulong(H) + ulong(h);
                        d_acc[r] = fma(float(load_cache_control<CachePolicy::BypassL1L2>(down_w + off)), av, d_acc[r]);
                    }
                }
                for (uint r = 0u; r <= last; ++r) {
                    const float d_val = simd_sum(d_acc[r]);
                    if (lane == 0u) {
                        out_acc[r] = fma(float(static_cast<T>(d_val)), score, out_acc[r]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active && lane == 0u) {
            const float sg_w = (HAS_SH && HAS_SH_GATE) ? float(static_cast<T>(q4mm_sigmoid(q4mm_load_f(sh_gate, ulong(tok))))) : 1.0f;
            const ulong out_base = ulong(tok) * ulong(D);
            for (uint r = 0u; r <= last; ++r) {
                float total = out_acc[r];
                if (HAS_SH) {
                    total = fma(q4mm_load_f(sh_out, out_base + ulong(r0 + r)), sg_w, total);
                }
                out[out_base + ulong(r0 + r)] = q4mm_sat<T>(total);
            }
        }
        """

    static let qAffineGateUpActSource = """
        const uint D = q4mm_u32(params, 1ul);
        const uint H = q4mm_u32(params, 2ul);
        const uint E = q4mm_u32(params, 3ul);
        const uint TOPK = q4mm_u32(params, 4ul);
        const uint p = uint(threadgroup_position_in_grid.z);
        const uint tgY = uint(threadgroup_position_in_grid.y);
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint tid = sg * 32u + lane;
        const uint tok = p / TOPK;

        constexpr uint ELEMS_U4 = (BITS == 4) ? 32u : 16u;
        const uint q_d = D / ELEMS_U4;
        const uint w_d = q_d * 4u;
        const uint g_d = D / uint(GS);

        threadgroup float tg_x[2048];
        const ulong x_base = ulong(tok) * ulong(D);
        for (uint c = tid; c < D; c += 128u) {
            tg_x[c] = q4mm_load_f(x, x_base + ulong(c));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint h0 = (tgY * 4u + sg) * 2u;
        if (h0 >= H) { return; }
        const uint last = min(1u, H - 1u - h0);
        const int eid = q4mm_i32(expert_ids, ulong(p));
        const ulong act_base = ulong(p) * ulong(H);
        if (eid < 0 || uint(eid) >= E) {
            if (lane == 0u) {
                for (uint r = 0u; r <= last; ++r) {
                    act[act_base + ulong(h0 + r)] = static_cast<T>(0.0f);
                }
            }
            return;
        }
        const ulong e_w_base = ulong(eid) * ulong(H) * ulong(w_d);
        const ulong e_s_base = ulong(eid) * ulong(H) * ulong(g_d);
        float u_acc[2] = {0.0f, 0.0f};
        float g_acc[2] = {0.0f, 0.0f};
        for (uint qi = lane; qi < q_d; qi += 32u) {
            const uint k0 = qi * ELEMS_U4;
            const uint gi = k0 / uint(GS);
            float xsum = 0.0f;
            for (uint r = 0u; r <= last; ++r) {
                const ulong row = ulong(h0 + r);
                const ulong w_off = e_w_base + row * ulong(w_d) + ulong(qi) * 4ul;
                const ulong s_off = e_s_base + row * ulong(g_d) + ulong(gi);
                const uint4 wu = q4mm_load_u4(up_w + w_off);
                const uint4 wg = q4mm_load_u4(gate_w + w_off);
                float du;
                float dg;
                if (BITS == 4) {
                    du = (r == 0u) ? q4mm_dot32_q4(wu, tg_x + k0, xsum) : q4mm_dot32_q4_nosum(wu, tg_x + k0);
                    dg = q4mm_dot32_q4_nosum(wg, tg_x + k0);
                } else {
                    du = (r == 0u) ? q4mm_dot16_q8(wu, tg_x + k0, xsum) : q4mm_dot16_q8_nosum(wu, tg_x + k0);
                    dg = q4mm_dot16_q8_nosum(wg, tg_x + k0);
                }
                const float us = float(load_cache_control<CachePolicy::BypassL1>(up_s + s_off));
                const float ub = float(load_cache_control<CachePolicy::BypassL1>(up_b + s_off));
                const float gs = float(load_cache_control<CachePolicy::BypassL1>(gate_s + s_off));
                const float gb = float(load_cache_control<CachePolicy::BypassL1>(gate_b + s_off));
                u_acc[r] += fma(du, us, xsum * ub);
                g_acc[r] += fma(dg, gs, xsum * gb);
            }
        }
        for (uint r = 0u; r <= last; ++r) {
            const float u = simd_sum(u_acc[r]);
            const float g = simd_sum(g_acc[r]);
            if (lane == 0u) {
                const float gt = float(static_cast<T>(g));
                const float ut = float(static_cast<T>(u));
                act[act_base + ulong(h0 + r)] = q4mm_sat<T>(q4mm_silu(gt) * ut);
            }
        }
        """

    static let qAffineDownCombineSource = """
        const uint D = q4mm_u32(params, 1ul);
        const uint H = q4mm_u32(params, 2ul);
        const uint E = q4mm_u32(params, 3ul);
        const uint TOPK = q4mm_u32(params, 4ul);
        const bool HAS_SH = q4mm_u32(params, 5ul) != 0u;
        const bool HAS_SH_GATE = q4mm_u32(params, 6ul) != 0u;
        const uint tok = uint(threadgroup_position_in_grid.z);
        const uint tgY = uint(threadgroup_position_in_grid.y);
        const uint sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint tid = sg * 32u + lane;
        const uint r0 = (tgY * 4u + sg) * 2u;
        const bool active = r0 < D;
        const uint last = active ? min(1u, D - 1u - r0) : 0u;

        constexpr uint ELEMS_U4 = (BITS == 4) ? 32u : 16u;
        const uint q_h = H / ELEMS_U4;
        const uint w_h = q_h * 4u;
        const uint g_h = H / uint(GS);

        threadgroup float tg_act[2048];
        float out_acc[2] = {0.0f, 0.0f};
        for (uint slot = 0u; slot < TOPK; ++slot) {
            const uint p = tok * TOPK + slot;
            const ulong act_base = ulong(p) * ulong(H);
            for (uint h = tid; h < H; h += 128u) {
                tg_act[h] = q4mm_load_f(act, act_base + ulong(h));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int eid = q4mm_i32(expert_ids, ulong(p));
            const float score = q4mm_load_f(expert_scores, ulong(p));
            if (active && eid >= 0 && uint(eid) < E) {
                const ulong e_w_base = ulong(eid) * ulong(D) * ulong(w_h);
                const ulong e_s_base = ulong(eid) * ulong(D) * ulong(g_h);
                float d_acc[2] = {0.0f, 0.0f};
                for (uint qi = lane; qi < q_h; qi += 32u) {
                    const uint k0 = qi * ELEMS_U4;
                    const uint gi = k0 / uint(GS);
                    float xsum = 0.0f;
                    for (uint r = 0u; r <= last; ++r) {
                        const ulong row = ulong(r0 + r);
                        const ulong w_off = e_w_base + row * ulong(w_h) + ulong(qi) * 4ul;
                        const ulong s_off = e_s_base + row * ulong(g_h) + ulong(gi);
                        const uint4 wd = q4mm_load_u4(down_w + w_off);
                        float dd;
                        if (BITS == 4) {
                            dd = (r == 0u) ? q4mm_dot32_q4(wd, tg_act + k0, xsum) : q4mm_dot32_q4_nosum(wd, tg_act + k0);
                        } else {
                            dd = (r == 0u) ? q4mm_dot16_q8(wd, tg_act + k0, xsum) : q4mm_dot16_q8_nosum(wd, tg_act + k0);
                        }
                        const float ds = float(load_cache_control<CachePolicy::BypassL1>(down_s + s_off));
                        const float db = float(load_cache_control<CachePolicy::BypassL1>(down_b + s_off));
                        d_acc[r] += fma(dd, ds, xsum * db);
                    }
                }
                for (uint r = 0u; r <= last; ++r) {
                    const float d_val = simd_sum(d_acc[r]);
                    if (lane == 0u) {
                        out_acc[r] = fma(float(static_cast<T>(d_val)), score, out_acc[r]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active && lane == 0u) {
            const float sg_w = (HAS_SH && HAS_SH_GATE) ? float(static_cast<T>(q4mm_sigmoid(q4mm_load_f(sh_gate, ulong(tok))))) : 1.0f;
            const ulong out_base = ulong(tok) * ulong(D);
            for (uint r = 0u; r <= last; ++r) {
                float total = out_acc[r];
                if (HAS_SH) {
                    total = fma(q4mm_load_f(sh_out, out_base + ulong(r0 + r)), sg_w, total);
                }
                out[out_base + ulong(r0 + r)] = q4mm_sat<T>(total);
            }
        }
        """
}
