import Foundation

enum BasaltSKSuperblockMoEMSL {
    static let e8pConstantSource: String = {
        let items = SKSuperblockCodec.e8pTable.map { String($0) }.joined(separator: ",")
        return "constant uchar E8P_TAB[2048] = {\(items)};\n"
    }()

    static let header = "#include <metal_math>\n#include <metal_simdgroup>\n"
        + BasaltMetalSubstrate.wave2Header + "\n"
        + e8pConstantSource + "\n"
        + """
        inline int sk_sb_bytes(int code) {
            return code == 1 ? 58 : (code == 2 || code == 7) ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : 262;
        }

        inline void sk_load_tab(threadgroup uint* tab, uint tid, uint nthr) {
            for (uint i = tid; i < 512u; i += nthr) {
                tab[i] = uint(E8P_TAB[4u * i])
                    | (uint(E8P_TAB[4u * i + 1u]) << 8u)
                    | (uint(E8P_TAB[4u * i + 2u]) << 16u)
                    | (uint(E8P_TAB[4u * i + 3u]) << 24u);
            }
            for (uint v = tid; v < 256u; v += nthr) {
                uint x = 0u;
                uint t = v;
                for (int d = 0; d < 5; ++d) {
                    x |= (t % 3u) << uint(2 * d);
                    t /= 3u;
                }
                tab[512u + v] = v < 243u ? x : 0x155u;
            }
        }

        template <int CODE>
        inline float4 sk_q4(device const uchar* pl, int j, threadgroup const uint* tab) {
            if (CODE == 8) {
                device const ushort* p = (device const ushort*)(pl + j);
                const char2 c0 = as_type<char2>(p[0]);
                const char2 c1 = as_type<char2>(p[1]);
                return float4(float(c0.x), float(c0.y), float(c1.x), float(c1.y));
            }
            if (CODE == 7) {
                const uint pr = *(device const ushort*)(pl + 2 * (j >> 3));
                const uint idx = pr & 255u;
                const uint sg = (pr >> 8u) >> uint(j & 4);
                const float4 m = float4(as_type<uchar4>(tab[2u * idx + uint((j >> 2) & 1)]));
                return float4(
                    (sg & 1u) ? -m.x : m.x,
                    (sg & 2u) ? -m.y : m.y,
                    (sg & 4u) ? -m.z : m.z,
                    (sg & 8u) ? -m.w : m.w
                );
            }
            if (CODE == 1) {
                const int b0 = j / 5;
                const int r0 = j - b0 * 5;
                const uint b1 = (b0 + 1 < 52) ? uint(pl[b0 + 1]) : 0u;
                const uint x = (tab[512u + uint(pl[b0])] | (tab[512u + b1] << 10u)) >> uint(2 * r0);
                return float4(float(x & 3u), float((x >> 2u) & 3u), float((x >> 4u) & 3u), float((x >> 6u) & 3u)) - 1.0f;
            }
            if (CODE == 2 || CODE == 3) {
                const uint c = pl[j >> 2];
                float4 q = float4(float(c & 3u), float((c >> 2u) & 3u), float((c >> 4u) & 3u), float((c >> 6u) & 3u));
                if (CODE == 3) {
                    const uint hb = uint(pl[64 + (j >> 3)]) >> uint(j & 4);
                    q += float4(float((hb & 1u) << 2u), float((hb & 2u) << 1u), float(hb & 4u), float((hb & 8u) >> 1u));
                }
                return q - (CODE == 2 ? 1.5f : 3.5f);
            }
            const uint u = *(device const ushort*)(pl + (j >> 1));
            float4 q = float4(float(u & 15u), float((u >> 4u) & 15u), float((u >> 8u) & 15u), float((u >> 12u) & 15u));
            if (CODE == 5) {
                const uint hb = uint(pl[128 + (j >> 3)]) >> uint(j & 4);
                q += float4(float((hb & 1u) << 4u), float((hb & 2u) << 3u), float((hb & 4u) << 2u), float((hb & 8u) << 1u));
            } else if (CODE == 6) {
                const uint h = pl[128 + (j >> 2)];
                q += float4(float((h & 3u) << 4u), float(((h >> 2u) & 3u) << 4u), float(((h >> 4u) & 3u) << 4u), float(((h >> 6u) & 3u) << 4u));
            }
            return q - (CODE == 4 ? 7.5f : (CODE == 5 ? 15.5f : 31.5f));
        }

        template <int CODE, typename Px>
        inline float sk_row_dot_impl(device const uchar* rowp, int nsb, Px x, uint lane, threadgroup const uint* tab) {
            const int g = int(lane >> 3u);
            const int in_g = int((lane & 7u) * 8u);
            const int idx0 = g * 64 + in_g;
            const int sbb = sk_sb_bytes(CODE);
            float acc = 0.0f;
            for (int sb = 0; sb < nsb; ++sb) {
                device const uchar* blk = rowp + ulong(sb) * ulong(sbb);
                const float dh = float(as_type<half>(*(device const ushort*)blk));
                const float eff = dh * (float(blk[2 + g]) / 255.0f);
                const float4 q0 = sk_q4<CODE>(blk + 6, idx0, tab);
                const float4 q1 = sk_q4<CODE>(blk + 6, idx0 + 4, tab);
                const ulong x_at = ulong(sb) * 256ul + ulong(idx0);
                const float4 x0 = float4(float(x[x_at]), float(x[x_at + 1ul]), float(x[x_at + 2ul]), float(x[x_at + 3ul]));
                const float4 x1 = float4(float(x[x_at + 4ul]), float(x[x_at + 5ul]), float(x[x_at + 6ul]), float(x[x_at + 7ul]));
                acc += eff * (dot(q0, x0) + dot(q1, x1));
            }
            return basalt_det_simd_sum(acc);
        }

        template <typename Px>
        inline float sk_dot_dispatch(int code, device const uchar* rowp, int nsb, Px x, uint lane, threadgroup const uint* tab) {
            switch (code) {
                case 1: return sk_row_dot_impl<1>(rowp, nsb, x, lane, tab);
                case 2: return sk_row_dot_impl<2>(rowp, nsb, x, lane, tab);
                case 3: return sk_row_dot_impl<3>(rowp, nsb, x, lane, tab);
                case 4: return sk_row_dot_impl<4>(rowp, nsb, x, lane, tab);
                case 5: return sk_row_dot_impl<5>(rowp, nsb, x, lane, tab);
                case 6: return sk_row_dot_impl<6>(rowp, nsb, x, lane, tab);
                case 7: return sk_row_dot_impl<7>(rowp, nsb, x, lane, tab);
                default: return sk_row_dot_impl<8>(rowp, nsb, x, lane, tab);
            }
        }
        """

    static let gateUpSwiGLUSource = """
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup uint tab[768];
        sk_load_tab(tab, tid, 128u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint model_dim = uint(dims[0]);
        const uint hidden_dim = uint(dims[1]);
        const uint top_k = uint(dims[2]);
        const uint has_sxd = uint(dims[3]);
        const uint apply_fwht = uint(dims[4]);
        const uint num_experts = uint(dims[5]);
        const uint pair = threadgroup_position_in_grid.y;
        const uint blk128 = threadgroup_position_in_grid.x * 4u + sg;
        if (blk128 * 128u >= hidden_dim) { return; }

        const int eid = int(expert_ids[pair]);
        const uint tok = pair / top_k;
        const int nsb = int(model_dim >> 8u);
        if (eid < 0 || uint(eid) >= num_experts) {
            const ulong out_base = ulong(pair) * ulong(hidden_dim) + ulong(blk128) * 128ul + ulong(lane) * 4ul;
            for (uint i = 0u; i < 4u; ++i) { hidden[out_base + ulong(i)] = 0.0f; }
            return;
        }

        const ulong desc_base = ulong(eid) * 5ul;
        const ulong exp_off = ulong(desc[desc_base]) | (ulong(desc[desc_base + 1ul]) << 32u);
        const int gu_code = int(desc[desc_base + 2ul]);
        const uint row_bytes = uint(nsb) * uint(sk_sb_bytes(gu_code));
        const ulong sxd_bytes = (has_sxd != 0u) ? ulong(hidden_dim) * 2ul : 0ul;
        device const uchar* exp_ptr = weights + exp_off;
        device const half* sxd_ptr = (device const half*)exp_ptr;
        device const uchar* g_base = exp_ptr + sxd_bytes;
        device const uchar* u_base = g_base + ulong(hidden_dim) * ulong(row_bytes);
        device const float* x_row = x + ulong(tok) * ulong(model_dim);

        threadgroup float tg_a[4][128];
        for (uint local_h = 0u; local_h < 128u; ++local_h) {
            const uint h = blk128 * 128u + local_h;
            const float g_val = sk_dot_dispatch(gu_code, g_base + ulong(h) * ulong(row_bytes), nsb, x_row, lane, tab);
            const float u_val = sk_dot_dispatch(gu_code, u_base + ulong(h) * ulong(row_bytes), nsb, x_row, lane, tab);
            if (lane == 0u) {
                const float sig = 1.0f / (1.0f + metal::precise::exp(-g_val));
                float a = (g_val * sig) * u_val;
                if (has_sxd != 0u) {
                    const float sd = float(sxd_ptr[h]);
                    a = (sd != 0.0f) ? (a / sd) : 0.0f;
                }
                tg_a[sg][local_h] = a;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float v[4];
        for (uint i = 0u; i < 4u; ++i) {
            v[i] = tg_a[sg][lane * 4u + i];
        }
        if (apply_fwht != 0u) {
            basalt_fwht128_simd(v, lane);
        }
        const ulong out_base = ulong(pair) * ulong(hidden_dim) + ulong(blk128) * 128ul + ulong(lane) * 4ul;
        for (uint i = 0u; i < 4u; ++i) {
            hidden[out_base + ulong(i)] = v[i];
        }
        """

    static let downCombineSource = """
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        threadgroup uint tab[768];
        sk_load_tab(tab, tid, 128u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint model_dim = uint(dims[0]);
        const uint hidden_dim = uint(dims[1]);
        const uint top_k = uint(dims[2]);
        const uint num_experts = uint(dims[3]);
        const uint row = threadgroup_position_in_grid.x * 4u + sg;
        const uint tok = threadgroup_position_in_grid.y;
        if (row >= model_dim) { return; }

        const int nsb = int(hidden_dim >> 8u);
        float acc = 0.0f;
        for (uint sl = 0u; sl < top_k; ++sl) {
            const uint pair = tok * top_k + sl;
            const int eid = int(expert_ids[pair]);
            const float w_score = float(expert_weights[pair]);
            if (eid >= 0 && uint(eid) < num_experts && isfinite(w_score)) {
                const ulong desc_base = ulong(eid) * 5ul;
                const ulong exp_off = ulong(desc[desc_base]) | (ulong(desc[desc_base + 1ul]) << 32u);
                const int dn_code = int(desc[desc_base + 3ul]);
                const ulong dn_off = ulong(desc[desc_base + 4ul]);
                const uint row_bytes = uint(nsb) * uint(sk_sb_bytes(dn_code));
                device const uchar* dn_base = weights + exp_off + dn_off;
                device const float* h_row = hidden + ulong(pair) * ulong(hidden_dim);
                const float ev = sk_dot_dispatch(dn_code, dn_base + ulong(row) * ulong(row_bytes), nsb, h_row, lane, tab);
                if (lane == 0u && isfinite(ev)) {
                    acc = fma(w_score, ev, acc);
                }
            }
        }
        if (lane == 0u) {
            out[ulong(tok) * ulong(model_dim) + ulong(row)] = static_cast<OutT>(acc);
        }
        """
}
