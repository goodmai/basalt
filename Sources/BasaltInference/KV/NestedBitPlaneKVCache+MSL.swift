import Foundation
import MLX

enum NestedBitPlaneMSL {
    static let rht128Header = """
        #include <metal_simdgroup>
        #include <metal_math>
        #define NESTED_LOG2E 1.4426950408889634f
        #define NESTED_RHT128_M0 0xc8c7c6f6u
        #define NESTED_RHT128_M1 0x22a48a8bu
        #define NESTED_RHT128_M2 0x2e85fe47u
        #define NESTED_RHT128_M3 0x41b92d24u

        template <typename P> inline uint nested_load_u32(P ptr, ulong idx) { return uint(ptr[idx]); }
        template <typename P> inline int nested_load_i32(P ptr, ulong idx) { return int(ptr[idx]); }
        template <typename P> inline float nested_load_f32(P ptr, ulong idx) { return float(ptr[idx]); }
        template <typename P> inline float4 nested_load_f32x4(P ptr, ulong base_idx) {
            return float4(float(ptr[base_idx]), float(ptr[base_idx + 1ul]), float(ptr[base_idx + 2ul]), float(ptr[base_idx + 3ul]));
        }
        template <typename P> inline uint4 nested_load_u32x4(P ptr, ulong base_idx) {
            return uint4(uint(ptr[base_idx]), uint(ptr[base_idx + 1ul]), uint(ptr[base_idx + 2ul]), uint(ptr[base_idx + 3ul]));
        }
        inline bool nested_is_nan(float x) { return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u; }
        inline bool nested_is_finite(float x) { return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u; }

        inline float4 h128_vec(float4 v, uint lane) {
            const float a0 = v.x + v.y, b0 = v.x - v.y, a1 = v.z + v.w, b1 = v.z - v.w;
            v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1);
            for (ushort h = 1u; h < 32u; h <<= 1u) {
                const float4 o = float4(simd_shuffle_xor(v.x, h), simd_shuffle_xor(v.y, h), simd_shuffle_xor(v.z, h), simd_shuffle_xor(v.w, h));
                v = (lane & h) ? (o - v) : (v + o);
            }
            return v * 0.08838834764831845f;
        }
        inline float4 nested_rht128_signs(uint lane) {
            return float4(
                ((NESTED_RHT128_M0 >> lane) & 1u) ? -1.0f : 1.0f, ((NESTED_RHT128_M1 >> lane) & 1u) ? -1.0f : 1.0f,
                ((NESTED_RHT128_M2 >> lane) & 1u) ? -1.0f : 1.0f, ((NESTED_RHT128_M3 >> lane) & 1u) ? -1.0f : 1.0f);
        }
        inline float4 nested_rht128_vec(float4 v, uint lane) {
            const float4 s = nested_rht128_signs(lane);
            return h128_vec(v * s, lane) * s;
        }
        inline float4 nested_irht128_vec(float4 v, uint lane) { return nested_rht128_vec(v, lane); }
        """ + "\n"

    static let companderHeader = """
        constant float NESTED4_BOUNDS[15] = {
            -2.4256576f, -1.8188621f, -1.4027019f, -1.0664619f, -0.7728234f, -0.5038131f, -0.2487300f, 0.0f,
            0.2487300f, 0.5038131f, 0.7728234f, 1.0664619f, 1.4027019f, 1.8188621f, 2.4256576f
        };
        constant float NESTED4_LUT[16] = {
            -2.7551373f, -2.0596104f, -1.5878378f, -1.2230271f, -0.9130617f, -0.6344800f, -0.3742360f, -0.1237252f,
            0.1237252f, 0.3742360f, 0.6344800f, 0.9130617f, 1.2230271f, 1.5878378f, 2.0596104f, 2.7551373f
        };
        constant float NESTED3_LUT[8] = {-2.2137920f, -1.3771117f, -0.7647075f, -0.2466245f, 0.2466245f, 0.7647075f, 1.3771117f, 2.2137920f};
        constant float NESTED2_LUT[4] = {-1.5786192f, -0.4848241f, 0.4848241f, 1.5786192f};

        inline uint nested4_quant(float x) {
            uint q = (x >= NESTED4_BOUNDS[7]) ? 8u : 0u;
            if (x >= NESTED4_BOUNDS[q + 3u]) q |= 4u;
            if (x >= NESTED4_BOUNDS[q + 1u]) q |= 2u;
            if (x >= NESTED4_BOUNDS[q]) q |= 1u;
            return q;
        }
        inline float4 decode_nested4(uint4 b0, uint4 b1, uint4 b2, uint4 b3, uint lane, float sc) {
            const uint4 idx = (((b0 >> lane) & 1u) << 3) | (((b1 >> lane) & 1u) << 2) | (((b2 >> lane) & 1u) << 1) | ((b3 >> lane) & 1u);
            return float4(NESTED4_LUT[idx.x], NESTED4_LUT[idx.y], NESTED4_LUT[idx.z], NESTED4_LUT[idx.w]) * sc;
        }
        inline float4 decode_nested3(uint4 b0, uint4 b1, uint4 b2, uint lane, float sc) {
            const uint4 idx = (((b0 >> lane) & 1u) << 2) | (((b1 >> lane) & 1u) << 1) | ((b2 >> lane) & 1u);
            return float4(NESTED3_LUT[idx.x], NESTED3_LUT[idx.y], NESTED3_LUT[idx.z], NESTED3_LUT[idx.w]) * sc;
        }
        inline float4 decode_nested2(uint4 b0, uint4 b1, uint lane, float sc) {
            const uint4 idx = (((b0 >> lane) & 1u) << 1) | ((b1 >> lane) & 1u);
            return float4(NESTED2_LUT[idx.x], NESTED2_LUT[idx.y], NESTED2_LUT[idx.z], NESTED2_LUT[idx.w]) * sc;
        }
        inline void nested_online_softmax_step(thread float& m_run, thread float& l_run, thread float4& acc, float score, float4 vv) {
            const bool bad = nested_is_nan(score) || nested_is_nan(m_run);
            const float m_new = bad ? NAN : max(m_run, score);
            const float alpha = bad ? NAN
                : ((m_new == -INFINITY) ? 0.0f : ((m_run == m_new) ? 1.0f : ((m_run > -INFINITY) ? exp2(clamp(m_run - m_new, -80.0f, 0.0f)) : 0.0f)));
            const float beta = bad ? NAN
                : ((m_new == -INFINITY) ? 0.0f : ((score == m_new) ? 1.0f : ((score > -INFINITY) ? exp2(clamp(score - m_new, -80.0f, 0.0f)) : 0.0f)));
            l_run = l_run * alpha + beta;
            acc = acc * alpha + beta * vv;
            m_run = m_new;
        }
        inline void nested_merge_4splits(threadgroup const float* tg_m, threadgroup const float* tg_l, threadgroup const float4* tg_a, uint lane, thread float& m_all, thread float& l_all, thread float4& a_all) {
            m_all = -INFINITY; l_all = 0.0f; a_all = float4(0.0f);
            for (uint s = 0u; s < 4u; ++s) {
                if (tg_l[s] > 0.0f && nested_is_finite(tg_m[s])) { m_all = max(m_all, tg_m[s]); }
            }
            if (m_all > -INFINITY) {
                for (uint s = 0u; s < 4u; ++s) {
                    if (tg_l[s] > 0.0f && nested_is_finite(tg_m[s])) {
                        const float sc = (tg_m[s] == m_all) ? 1.0f : exp2(clamp(tg_m[s] - m_all, -80.0f, 0.0f));
                        l_all += tg_l[s] * sc;
                        a_all += tg_a[s * 32u + lane] * sc;
                    }
                }
            }
        }
        """ + "\n"

    static let fullHeader = rht128Header + companderHeader
}

extension NestedBitPlaneMSL {
    private static let rht128RowsSource = """
        const uint row = threadgroup_position_in_grid.z * 65535u + threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        if (row >= nested_load_u32(meta, 0ul)) { return; }
        const ulong base = ulong(row) * 128ul + ulong(lane) * 4ul;
        const float4 rv = nested_rht128_vec(nested_load_f32x4(x, base), lane);
        out[base] = static_cast<T>(rv.x); out[base + 1ul] = static_cast<T>(rv.y);
        out[base + 2ul] = static_cast<T>(rv.z); out[base + 3ul] = static_cast<T>(rv.w);
        """

    private static let quantizeSource = """
        const uint row = threadgroup_position_in_grid.z * 65535u + threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        if (row >= nested_load_u32(meta, 0ul)) { return; }
        const float4 hv = nested_rht128_vec(nested_load_f32x4(x, ulong(row) * 128ul + ulong(lane) * 4ul), lane);
        const half sc_h = half(clamp(metal::precise::sqrt(simd_sum(dot(hv, hv)) * (1.0f / 128.0f)), 1e-6f, 65504.0f));
        const float sc_f = float(sc_h);
        const uint q0 = nested4_quant(hv.x / sc_f), q1 = nested4_quant(hv.y / sc_f);
        const uint q2 = nested4_quant(hv.z / sc_f), q3 = nested4_quant(hv.w / sc_f);
        const uint p0_0 = simd_sum(((q0 >> 3) & 1u) << lane), p0_1 = simd_sum(((q1 >> 3) & 1u) << lane);
        const uint p0_2 = simd_sum(((q2 >> 3) & 1u) << lane), p0_3 = simd_sum(((q3 >> 3) & 1u) << lane);
        const uint p1_0 = simd_sum(((q0 >> 2) & 1u) << lane), p1_1 = simd_sum(((q1 >> 2) & 1u) << lane);
        const uint p1_2 = simd_sum(((q2 >> 2) & 1u) << lane), p1_3 = simd_sum(((q3 >> 2) & 1u) << lane);
        const uint p2_0 = simd_sum(((q0 >> 1) & 1u) << lane), p2_1 = simd_sum(((q1 >> 1) & 1u) << lane);
        const uint p2_2 = simd_sum(((q2 >> 1) & 1u) << lane), p2_3 = simd_sum(((q3 >> 1) & 1u) << lane);
        const uint p3_0 = simd_sum((q0 & 1u) << lane), p3_1 = simd_sum((q1 & 1u) << lane);
        const uint p3_2 = simd_sum((q2 & 1u) << lane), p3_3 = simd_sum((q3 & 1u) << lane);
        if (lane == 0u) {
            sc_out[ulong(row)] = sc_h;
            const ulong b_off = ulong(row) * 8ul;
            base_out[b_off] = p0_0; base_out[b_off + 1ul] = p0_1; base_out[b_off + 2ul] = p0_2; base_out[b_off + 3ul] = p0_3;
            base_out[b_off + 4ul] = p1_0; base_out[b_off + 5ul] = p1_1; base_out[b_off + 6ul] = p1_2; base_out[b_off + 7ul] = p1_3;
            const ulong p_off = ulong(row) * 4ul;
            p2_out[p_off] = p2_0; p2_out[p_off + 1ul] = p2_1; p2_out[p_off + 2ul] = p2_2; p2_out[p_off + 3ul] = p2_3;
            p3_out[p_off] = p3_0; p3_out[p_off + 1ul] = p3_1; p3_out[p_off + 2ul] = p3_2; p3_out[p_off + 3ul] = p3_3;
        }
        """

    private static let dequantizeSource = """
        const uint row = threadgroup_position_in_grid.z * 65535u + threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        if (row >= nested_load_u32(meta, 0ul)) { return; }
        const uint4 kb0 = nested_load_u32x4(base_in, ulong(row) * 8ul);
        const uint4 kb1 = nested_load_u32x4(base_in, ulong(row) * 8ul + 4ul);
        const float sc = nested_load_f32(sc_in, ulong(row));
        float4 hv;
        if (BITS == 4) {
            hv = decode_nested4(kb0, kb1, nested_load_u32x4(p2_in, ulong(row) * 4ul), nested_load_u32x4(p3_in, ulong(row) * 4ul), lane, sc);
        } else if (BITS == 3) {
            hv = decode_nested3(kb0, kb1, nested_load_u32x4(p2_in, ulong(row) * 4ul), lane, sc);
        } else {
            hv = decode_nested2(kb0, kb1, lane, sc);
        }
        const float4 res = nested_irht128_vec(hv, lane);
        const ulong out_base = ulong(row) * 128ul + ulong(lane) * 4ul;
        out[out_base] = static_cast<T>(res.x); out[out_base + 1ul] = static_cast<T>(res.y);
        out[out_base + 2ul] = static_cast<T>(res.z); out[out_base + 3ul] = static_cast<T>(res.w);
        """

    static let rht128RowsKernel = MLXFast.metalKernel(name: "basalt_nested_rht128_rows", inputNames: ["x", "meta"], outputNames: ["out"], source: rht128RowsSource, header: rht128Header)
    static let quantizeKernel = MLXFast.metalKernel(name: "basalt_nested4_quantize", inputNames: ["x", "meta"], outputNames: ["base_out", "sc_out", "p2_out", "p3_out"], source: quantizeSource, header: fullHeader)
    static let dequantizeKernel = MLXFast.metalKernel(name: "basalt_nested_dequantize", inputNames: ["base_in", "sc_in", "p2_in", "p3_in", "meta"], outputNames: ["out"], source: dequantizeSource, header: fullHeader)
}

extension NestedBitPlaneMSL {
    private static let sdpaHelperHeader = fullHeader + """
        template <bool USE_MASK, typename PQ, typename PB, typename PS, typename PP2, typename PP3, typename PBT, typename PP2B, typename PP3B, typename PMask, typename PSL, typename PQP, typename PM, typename PP>
        inline void nested_sdpa_accumulate(
            PQ q, PB base_pool, PS scale_pool, PP2 p2_pool, PP3 p3_pool,
            PBT block_table, PP2B block_p2, PP3B block_p3, PMask active_block_mask,
            PSL seq_lens, PQP q_pos0, PM meta, PP params,
            uint b, uint lt, uint kvh, uint g_tile, uint split_id, uint simd, uint lane,
            threadgroup float4* tg_k, threadgroup float4* tg_v,
            thread float* m_loc, thread float* l_loc, thread float4* acc, thread uint& g_cnt_out
        ) {
            const uint H_q = nested_load_u32(meta, 1ul), H_kv = nested_load_u32(meta, 2ul);
            const uint seqT = nested_load_u32(meta, 3ul), max_blocks = nested_load_u32(meta, 4ul);
            const uint n_splits = nested_load_u32(meta, 5ul), causal = nested_load_u32(meta, 6ul);
            const uint win_size = nested_load_u32(meta, 7ul), max_bits = nested_load_u32(meta, 8ul);
            const uint gqa = H_q / H_kv, g_cnt = min(4u, gqa - g_tile * 4u);
            g_cnt_out = g_cnt;
            const float attn_scale = nested_load_f32(params, 0ul) * NESTED_LOG2E;
            float4 qv[4];
            for (uint g = 0u; g < g_cnt; ++g) {
                const uint h = kvh * gqa + g_tile * 4u + g;
                const ulong q_off = ((ulong(b) * ulong(H_q) + ulong(h)) * ulong(seqT) + ulong(lt)) * 128ul + ulong(lane) * 4ul;
                qv[g] = nested_rht128_vec(nested_load_f32x4(q, q_off) * attn_scale, lane);
                m_loc[g] = -INFINITY; l_loc[g] = 0.0f; acc[g] = float4(0.0f);
            }
            const uint kv_len = nested_load_u32(seq_lens, ulong(b)), q_pos = nested_load_u32(q_pos0, ulong(b)) + lt;
            const uint j_hi_raw = (causal != 0u) ? min(kv_len, q_pos + 1u) : kv_len;
            const uint j_lo = (win_size > 0u && q_pos + 1u > win_size) ? (q_pos + 1u - win_size) : 0u;
            const uint j_hi = max(j_lo, j_hi_raw), span = j_hi - j_lo;
            const uint chunk = (span + n_splits - 1u) / max(n_splits, 1u);
            const uint sbeg = min(j_hi, j_lo + split_id * chunk), send = min(j_hi, sbeg + chunk);
            if (sbeg >= send) { return; }
            const uint blk_beg = sbeg >> 6, blk_end = (send - 1u) >> 6;
            const ulong kv_stride2 = ulong(2u * H_kv);
            for (uint blk_idx = blk_beg; blk_idx <= blk_end; ++blk_idx) {
                const ulong bt_idx = ulong(b) * ulong(max_blocks) + ulong(blk_idx);
                if (USE_MASK) { if (nested_load_u32(active_block_mask, bt_idx) == 0u) { continue; } }
                const uint g_blk = nested_load_u32(block_table, bt_idx);
                const int p2_blk = (max_bits >= 3u) ? nested_load_i32(block_p2, ulong(g_blk)) : -1;
                const int p3_blk = (max_bits >= 4u) ? nested_load_i32(block_p3, ulong(g_blk)) : -1;
                const uint blk_lo = max(sbeg, blk_idx << 6), blk_hi = min(send, (blk_idx + 1u) << 6);
                for (uint tile0 = blk_lo; tile0 < blk_hi; tile0 += 16u) {
                    const uint r_hi = min(16u, blk_hi - tile0);
                    for (uint p = 0u; p < 4u; ++p) {
                        const uint r = simd + p * 4u;
                        if (r < r_hi) {
                            const uint tok = (tile0 + r) & 63u;
                            const ulong g_pt = ulong(g_blk) * 64ul + ulong(tok), b_tok = g_pt * kv_stride2 * 8ul, sc_tok = g_pt * kv_stride2;
                            const uint4 kb0 = nested_load_u32x4(base_pool, b_tok + ulong(kvh) * 8ul);
                            const uint4 kb1 = nested_load_u32x4(base_pool, b_tok + ulong(kvh) * 8ul + 4ul);
                            const float ksc = nested_load_f32(scale_pool, sc_tok + ulong(kvh));
                            const uint4 vb0 = nested_load_u32x4(base_pool, b_tok + ulong(H_kv + kvh) * 8ul);
                            const uint4 vb1 = nested_load_u32x4(base_pool, b_tok + ulong(H_kv + kvh) * 8ul + 4ul);
                            const float vsc = nested_load_f32(scale_pool, sc_tok + ulong(H_kv + kvh));
                            if (p3_blk >= 0 && p2_blk >= 0) {
                                const ulong p2_tok = (ulong(p2_blk) * 64ul + ulong(tok)) * kv_stride2 * 4ul;
                                const ulong p3_tok = (ulong(p3_blk) * 64ul + ulong(tok)) * kv_stride2 * 4ul;
                                tg_k[r * 32u + lane] = decode_nested4(kb0, kb1, nested_load_u32x4(p2_pool, p2_tok + ulong(kvh) * 4ul), nested_load_u32x4(p3_pool, p3_tok + ulong(kvh) * 4ul), lane, ksc);
                                tg_v[r * 32u + lane] = decode_nested4(vb0, vb1, nested_load_u32x4(p2_pool, p2_tok + ulong(H_kv + kvh) * 4ul), nested_load_u32x4(p3_pool, p3_tok + ulong(H_kv + kvh) * 4ul), lane, vsc);
                            } else if (p2_blk >= 0) {
                                const ulong p2_tok = (ulong(p2_blk) * 64ul + ulong(tok)) * kv_stride2 * 4ul;
                                tg_k[r * 32u + lane] = decode_nested3(kb0, kb1, nested_load_u32x4(p2_pool, p2_tok + ulong(kvh) * 4ul), lane, ksc);
                                tg_v[r * 32u + lane] = decode_nested3(vb0, vb1, nested_load_u32x4(p2_pool, p2_tok + ulong(H_kv + kvh) * 4ul), lane, vsc);
                            } else {
                                tg_k[r * 32u + lane] = decode_nested2(kb0, kb1, lane, ksc);
                                tg_v[r * 32u + lane] = decode_nested2(vb0, vb1, lane, vsc);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint r = simd; r < r_hi; r += 4u) {
                        const float4 kv = tg_k[r * 32u + lane], vv = tg_v[r * 32u + lane];
                        for (uint g = 0u; g < g_cnt; ++g) { nested_online_softmax_step(m_loc[g], l_loc[g], acc[g], simd_sum(dot(qv[g], kv)), vv); }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        """ + "\n"

    private static let sdpaUnpackPrelude = """
        const uint B = nested_load_u32(meta, 0ul), H_q = nested_load_u32(meta, 1ul), H_kv = nested_load_u32(meta, 2ul);
        const uint seqT = nested_load_u32(meta, 3ul), n_splits = nested_load_u32(meta, 5ul);
        const uint gqa = H_q / H_kv, n_gtiles = (gqa + 3u) / 4u;
        const uint gid = threadgroup_position_in_grid.z * 65535u + threadgroup_position_in_grid.y;
        if (gid >= B * seqT * H_kv * n_gtiles * n_splits) { return; }
        const uint split_id = gid % n_splits, tmp0 = gid / n_splits;
        const uint g_tile = tmp0 % n_gtiles, tmp1 = tmp0 / n_gtiles;
        const uint kvh = tmp1 % H_kv, tmp2 = tmp1 / H_kv, lt = tmp2 % seqT, b = tmp2 / seqT;
        const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        threadgroup float4 tg_k[16u * 32u], tg_v[16u * 32u];
        float m_loc[4], l_loc[4]; float4 acc[4]; uint g_cnt = 0u;
        nested_sdpa_accumulate<USE_MASK != 0>(
            q, base_pool, scale_pool, p2_pool, p3_pool, block_table, block_p2, block_p3, active_block_mask,
            seq_lens, q_pos0, meta, params, b, lt, kvh, g_tile, split_id, simd, lane,
            tg_k, tg_v, m_loc, l_loc, acc, g_cnt
        );
        threadgroup float tg_m[4], tg_l[4];
        threadgroup float4 tg_a[128];
        """

    private static let pagedSDPADirectSource = sdpaUnpackPrelude + """
        for (uint g = 0u; g < g_cnt; ++g) {
            if (lane == 0u) { tg_m[simd] = m_loc[g]; tg_l[simd] = l_loc[g]; }
            tg_a[simd * 32u + lane] = acc[g];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                float m_all, l_all; float4 a_all;
                nested_merge_4splits(tg_m, tg_l, tg_a, lane, m_all, l_all, a_all);
                const float4 res = nested_irht128_vec((l_all > 0.0f) ? (a_all / l_all) : float4(0.0f), lane);
                const uint h = kvh * gqa + g_tile * 4u + g;
                const ulong out_off = ((ulong(b) * ulong(H_q) + ulong(h)) * ulong(seqT) + ulong(lt)) * 128ul + ulong(lane) * 4ul;
                out[out_off] = static_cast<T>(res.x); out[out_off + 1ul] = static_cast<T>(res.y);
                out[out_off + 2ul] = static_cast<T>(res.z); out[out_off + 3ul] = static_cast<T>(res.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """

    private static let pagedSDPASplitKSource = sdpaUnpackPrelude + """
        for (uint g = 0u; g < g_cnt; ++g) {
            if (lane == 0u) { tg_m[simd] = m_loc[g]; tg_l[simd] = l_loc[g]; }
            tg_a[simd * 32u + lane] = acc[g];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0u) {
                float m_all, l_all; float4 a_all;
                nested_merge_4splits(tg_m, tg_l, tg_a, lane, m_all, l_all, a_all);
                const uint h = kvh * gqa + g_tile * 4u + g;
                const ulong out_idx = ((ulong(split_id) * ulong(B) + ulong(b)) * ulong(seqT) + ulong(lt)) * ulong(H_q) + ulong(h);
                if (lane == 0u) { part_m[out_idx] = m_all; part_l[out_idx] = l_all; }
                const ulong po_off = out_idx * 128ul + ulong(lane) * 4ul;
                part_o[po_off] = a_all.x; part_o[po_off + 1ul] = a_all.y;
                part_o[po_off + 2ul] = a_all.z; part_o[po_off + 3ul] = a_all.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """

    private static let pagedSDPAReduceSource = """
        const uint B = nested_load_u32(meta, 0ul), H_q = nested_load_u32(meta, 1ul), seqT = nested_load_u32(meta, 2ul), n_splits = nested_load_u32(meta, 3ul);
        const uint gid = threadgroup_position_in_grid.z * 65535u + threadgroup_position_in_grid.y;
        if (gid >= B * seqT * H_q) { return; }
        const uint h = gid % H_q, tmp = gid / H_q, lt = tmp % seqT, b = tmp / seqT;
        const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        float m_s = -INFINITY, l_s = 0.0f; float4 a_s = float4(0.0f);
        for (uint s = simd; s < n_splits; s += 4u) {
            const ulong idx = ((ulong(s) * ulong(B) + ulong(b)) * ulong(seqT) + ulong(lt)) * ulong(H_q) + ulong(h);
            const float ms = nested_load_f32(part_m, idx), ls = nested_load_f32(part_l, idx);
            if (ls > 0.0f && nested_is_finite(ms)) {
                const float m_new = max(m_s, ms);
                const float al = (l_s > 0.0f) ? ((m_s == m_new) ? 1.0f : exp2(clamp(m_s - m_new, -80.0f, 0.0f))) : 0.0f;
                const float be = (ms == m_new) ? 1.0f : exp2(clamp(ms - m_new, -80.0f, 0.0f));
                l_s = l_s * al + ls * be;
                a_s = a_s * al + nested_load_f32x4(part_o, idx * 128ul + ulong(lane) * 4ul) * be;
                m_s = m_new;
            }
        }
        threadgroup float tg_m[4], tg_l[4]; threadgroup float4 tg_a[128];
        if (lane == 0u) { tg_m[simd] = m_s; tg_l[simd] = l_s; }
        tg_a[simd * 32u + lane] = a_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u) {
            float m_all, l_all; float4 a_all;
            nested_merge_4splits(tg_m, tg_l, tg_a, lane, m_all, l_all, a_all);
            const float4 res = nested_irht128_vec((l_all > 0.0f) ? (a_all / l_all) : float4(0.0f), lane);
            const ulong out_off = ((ulong(b) * ulong(H_q) + ulong(h)) * ulong(seqT) + ulong(lt)) * 128ul + ulong(lane) * 4ul;
            out[out_off] = static_cast<T>(res.x); out[out_off + 1ul] = static_cast<T>(res.y);
            out[out_off + 2ul] = static_cast<T>(res.z); out[out_off + 3ul] = static_cast<T>(res.w);
        }
        """

    private static let sdpaInputs = [
        "q", "base_pool", "scale_pool", "p2_pool", "p3_pool",
        "block_table", "block_p2", "block_p3", "active_block_mask", "seq_lens", "q_pos0", "meta", "params",
    ]
    static let pagedSDPADirectKernel = MLXFast.metalKernel(name: "basalt_nested_paged_sdpa_direct", inputNames: sdpaInputs, outputNames: ["out"], source: pagedSDPADirectSource, header: sdpaHelperHeader)
    static let pagedSDPASplitKKernel = MLXFast.metalKernel(name: "basalt_nested_paged_sdpa_splitk", inputNames: sdpaInputs, outputNames: ["part_m", "part_l", "part_o"], source: pagedSDPASplitKSource, header: sdpaHelperHeader)
    static let pagedSDPAReduceKernel = MLXFast.metalKernel(name: "basalt_nested_paged_sdpa_reduce", inputNames: ["part_m", "part_l", "part_o", "meta"], outputNames: ["out"], source: pagedSDPAReduceSource, header: fullHeader)
}

extension NestedBitPlaneMSL {
    private static let coarseScoreSource = """
        const uint B = nested_load_u32(meta, 0ul), H_q = nested_load_u32(meta, 1ul), H_kv = nested_load_u32(meta, 2ul);
        const uint seqT = nested_load_u32(meta, 3ul), max_blocks = nested_load_u32(meta, 4ul), causal = nested_load_u32(meta, 5ul);
        const uint win_size = nested_load_u32(meta, 6ul), n_qt = nested_load_u32(meta, 7ul), gqa = H_q / H_kv;
        const uint gid = threadgroup_position_in_grid.z * 65535u + threadgroup_position_in_grid.y;
        if (gid >= B * n_qt * H_kv * max_blocks) { return; }
        const uint blk_idx = gid % max_blocks, tmp0 = gid / max_blocks, kvh = tmp0 % H_kv, tmp1 = tmp0 / H_kv;
        const uint qt = tmp1 % n_qt, b = tmp1 / n_qt, lt0 = qt * 4u, n_tok = min(4u, seqT - lt0);
        const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint kv_len = nested_load_u32(seq_lens, ulong(b)), qp_base = nested_load_u32(q_pos0, ulong(b));
        const float attn_scale = nested_load_f32(params, 0ul);
        uint j_lo_t[4], j_hi_t[4]; uint j_lo_all = kv_len, j_hi_all = 0u;
        for (uint u = 0u; u < n_tok; ++u) {
            const uint qp = qp_base + lt0 + u;
            const uint jh = (causal != 0u) ? min(kv_len, qp + 1u) : kv_len;
            const uint jl = (win_size > 0u && qp + 1u > win_size) ? (qp + 1u - win_size) : 0u;
            j_lo_t[u] = jl; j_hi_t[u] = max(jl, jh);
            j_lo_all = min(j_lo_all, jl); j_hi_all = max(j_hi_all, j_hi_t[u]);
        }
        const uint blk_k0 = max(j_lo_all, blk_idx * 64u), blk_k1 = min(j_hi_all, (blk_idx + 1u) * 64u);
        if (blk_k0 >= blk_k1) {
            if (simd == 0u && lane < n_tok) { block_max[(((ulong(b) * ulong(seqT) + ulong(lt0 + lane)) * ulong(H_kv) + ulong(kvh)) * ulong(max_blocks)) + ulong(blk_idx)] = -1e30f; }
            return;
        }
        const uint g_blk = nested_load_u32(block_table, ulong(b) * ulong(max_blocks) + ulong(blk_idx));
        const ulong kv_stride2 = ulong(2u * H_kv);
        threadgroup float4 tg_k[16u * 32u];
        float m_loc[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        for (uint tile0 = blk_k0; tile0 < blk_k1; tile0 += 16u) {
            const uint r_hi = min(16u, blk_k1 - tile0);
            for (uint p = 0u; p < 4u; ++p) {
                const uint r = simd + p * 4u;
                if (r < r_hi) {
                    const ulong g_pt = ulong(g_blk) * 64ul + ulong((tile0 + r) & 63u), b_tok = g_pt * kv_stride2 * 8ul;
                    const uint4 kb0 = nested_load_u32x4(base_pool, b_tok + ulong(kvh) * 8ul);
                    const uint4 kb1 = nested_load_u32x4(base_pool, b_tok + ulong(kvh) * 8ul + 4ul);
                    tg_k[r * 32u + lane] = decode_nested2(kb0, kb1, lane, nested_load_f32(scale_pool, g_pt * kv_stride2 + ulong(kvh)));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint g = 0u; g < gqa; ++g) {
                const uint h = kvh * gqa + g; float4 qv_g[4];
                for (uint u = 0u; u < n_tok; ++u) {
                    const ulong q_off = ((ulong(b) * ulong(H_q) + ulong(h)) * ulong(seqT) + ulong(lt0 + u)) * 128ul + ulong(lane) * 4ul;
                    qv_g[u] = nested_rht128_vec(nested_load_f32x4(q, q_off) * attn_scale, lane);
                }
                for (uint r = simd; r < r_hi; r += 4u) {
                    const uint j = tile0 + r; const float4 kv = tg_k[r * 32u + lane];
                    for (uint u = 0u; u < n_tok; ++u) {
                        if (j >= j_lo_t[u] && j < j_hi_t[u]) { m_loc[u] = max(m_loc[u], simd_sum(dot(qv_g[u], kv))); }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float tg_m[4][4];
        if (lane == 0u) { for (uint u = 0u; u < n_tok; ++u) { tg_m[simd][u] = m_loc[u]; } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u && lane < n_tok) {
            const float best = max(max(tg_m[0][lane], tg_m[1][lane]), max(tg_m[2][lane], tg_m[3][lane]));
            block_max[(((ulong(b) * ulong(seqT) + ulong(lt0 + lane)) * ulong(H_kv) + ulong(kvh)) * ulong(max_blocks)) + ulong(blk_idx)] = best;
        }
        """

    private static let coarseScoreReduceQSource = """
        const uint B = nested_load_u32(meta, 0ul), H_q = nested_load_u32(meta, 1ul), H_kv = nested_load_u32(meta, 2ul);
        const uint seqT = nested_load_u32(meta, 3ul), max_blocks = nested_load_u32(meta, 4ul), causal = nested_load_u32(meta, 5ul);
        const uint win_size = nested_load_u32(meta, 6ul), gqa = H_q / H_kv;
        const uint gid = threadgroup_position_in_grid.z * 65535u + threadgroup_position_in_grid.y;
        if (gid >= B * H_kv * max_blocks) { return; }
        const uint blk_idx = gid % max_blocks, tmp0 = gid / max_blocks, kvh = tmp0 % H_kv, b = tmp0 / H_kv;
        const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint kv_len = nested_load_u32(seq_lens, ulong(b)), qp_base = nested_load_u32(q_pos0, ulong(b));
        const float attn_scale = nested_load_f32(params, 0ul);
        const uint j_hi_all = (causal != 0u) ? min(kv_len, qp_base + seqT) : kv_len;
        const uint j_lo_all = (win_size > 0u && qp_base + 1u > win_size) ? (qp_base + 1u - win_size) : 0u;
        const uint blk_k0 = max(j_lo_all, blk_idx * 64u), blk_k1 = min(j_hi_all, (blk_idx + 1u) * 64u);
        if (blk_k0 >= blk_k1) {
            if (simd == 0u && lane == 0u) { block_max[(ulong(b) * ulong(H_kv) + ulong(kvh)) * ulong(max_blocks) + ulong(blk_idx)] = -1e30f; }
            return;
        }
        const uint g_blk = nested_load_u32(block_table, ulong(b) * ulong(max_blocks) + ulong(blk_idx));
        const ulong kv_stride2 = ulong(2u * H_kv);
        threadgroup float4 tg_k[16u * 32u]; float m_best = -1e30f;
        for (uint tile0 = blk_k0; tile0 < blk_k1; tile0 += 16u) {
            const uint r_hi = min(16u, blk_k1 - tile0);
            for (uint p = 0u; p < 4u; ++p) {
                const uint r = simd + p * 4u;
                if (r < r_hi) {
                    const ulong g_pt = ulong(g_blk) * 64ul + ulong((tile0 + r) & 63u), b_tok = g_pt * kv_stride2 * 8ul;
                    const uint4 kb0 = nested_load_u32x4(base_pool, b_tok + ulong(kvh) * 8ul);
                    const uint4 kb1 = nested_load_u32x4(base_pool, b_tok + ulong(kvh) * 8ul + 4ul);
                    tg_k[r * 32u + lane] = decode_nested2(kb0, kb1, lane, nested_load_f32(scale_pool, g_pt * kv_stride2 + ulong(kvh)));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint lt = 0u; lt < seqT; ++lt) {
                const uint qp = qp_base + lt;
                const uint j_hi_t = (causal != 0u) ? min(kv_len, qp + 1u) : kv_len;
                const uint j_lo_t = (win_size > 0u && qp + 1u > win_size) ? (qp + 1u - win_size) : 0u;
                const uint t_lo = max(tile0, j_lo_t), t_hi = min(tile0 + r_hi, j_hi_t);
                if (t_lo < t_hi) {
                    for (uint g = 0u; g < gqa; ++g) {
                        const uint h = kvh * gqa + g;
                        const ulong q_off = ((ulong(b) * ulong(H_q) + ulong(h)) * ulong(seqT) + ulong(lt)) * 128ul + ulong(lane) * 4ul;
                        const float4 qv = nested_rht128_vec(nested_load_f32x4(q, q_off) * attn_scale, lane);
                        for (uint r = (t_lo - tile0) + simd; r < (t_hi - tile0); r += 4u) {
                            m_best = max(m_best, simd_sum(dot(qv, tg_k[r * 32u + lane])));
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float tg_m[4];
        if (lane == 0u) { tg_m[simd] = m_best; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd == 0u && lane == 0u) {
            block_max[(ulong(b) * ulong(H_kv) + ulong(kvh)) * ulong(max_blocks) + ulong(blk_idx)] = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
        }
        """

    private static let coarseInputs = ["q", "base_pool", "scale_pool", "block_table", "seq_lens", "q_pos0", "meta", "params"]
    static let coarseScoreKernel = MLXFast.metalKernel(name: "basalt_nested_coarse_score", inputNames: coarseInputs, outputNames: ["block_max"], source: coarseScoreSource, header: fullHeader)
    static let coarseScoreReduceQKernel = MLXFast.metalKernel(name: "basalt_nested_coarse_score_reduce_q", inputNames: coarseInputs, outputNames: ["block_max"], source: coarseScoreReduceQSource, header: fullHeader)
}

extension NestedBitPlaneMetalKernels {
    private static var gpuDummyU32: MLXArray { MLXArray([UInt32](repeating: 0, count: 8)) }

    static func gpuRHT128(_ x: MLXArray) -> MLXArray {
        let (nRows, xc) = (x.size / headDim, contiguous(x))
        let meta = MLXArray([UInt32(nRows), 0, 0, 0, 0, 0, 0, 0])
        return NestedBitPlaneMSL.rht128RowsKernel(
            [xc.reshaped([-1]), meta], template: [("T", xc.dtype)],
            grid: (32, min(nRows, 65535), (nRows + 65534) / 65535), threadGroup: (32, 1, 1),
            outputShapes: [xc.shape], outputDTypes: [xc.dtype]
        )[0]
    }

    static func gpuQuantize(_ x: MLXArray, prefix: [Int], nRows: Int) -> NestedBitPlaneQuantized {
        let (xc, meta) = (contiguous(x), MLXArray([UInt32(nRows), 0, 0, 0, 0, 0, 0, 0]))
        let outs = NestedBitPlaneMSL.quantizeKernel(
            [xc.reshaped([-1]), meta], template: [("T", xc.dtype)],
            grid: (32, min(nRows, 65535), (nRows + 65534) / 65535), threadGroup: (32, 1, 1),
            outputShapes: [prefix + [2, 4], prefix, prefix + [4], prefix + [4]], outputDTypes: [.uint32, .float16, .uint32, .uint32]
        )
        return NestedBitPlaneQuantized(base: outs[0], scales: outs[1], p2: outs[2], p3: outs[3])
    }

    static func gpuDequantize(_ q: NestedBitPlaneQuantized, prefix: [Int], nRows: Int, dtype: DType) -> MLXArray {
        let p2In = q.p2.map { contiguous($0.asType(.uint32)).reshaped([-1]) } ?? gpuDummyU32
        let p3In = q.p3.map { contiguous($0.asType(.uint32)).reshaped([-1]) } ?? gpuDummyU32
        let meta = MLXArray([UInt32(nRows), 0, 0, 0, 0, 0, 0, 0])
        return NestedBitPlaneMSL.dequantizeKernel(
            [contiguous(q.base.asType(.uint32)).reshaped([-1]), contiguous(q.scales.asType(.float16)).reshaped([-1]), p2In, p3In, meta],
            template: [("T", dtype), ("BITS", q.activeBits.rawValue)],
            grid: (32, min(nRows, 65535), (nRows + 65534) / 65535), threadGroup: (32, 1, 1),
            outputShapes: [prefix + [headDim]], outputDTypes: [dtype]
        )[0]
    }

    static func gpuPagedNestedSDPA(_ request: NestedPagedAttentionRequest) -> MLXArray {
        let (b, hQ, seqT) = (request.queries.dim(0), request.queries.dim(1), request.queries.dim(2))
        let (hKV, maxBlocks) = (request.pool.base.dim(3), request.layout.blockTable.dim(1))
        let nSplits = maxBlocks > 2 ? min(8, min(maxBlocks, max(1, (64 + max(1, b * seqT * hKV) - 1) / max(1, b * seqT * hKV)))) : 1
        let totalTG = b * seqT * hKV * (((hQ / hKV) + 3) / 4) * nSplits
        let meta = MLXArray([
            UInt32(b), UInt32(hQ), UInt32(hKV), UInt32(seqT), UInt32(maxBlocks), UInt32(nSplits),
            UInt32(request.options.causal ? 1 : 0), UInt32(max(0, request.options.windowSize)),
            UInt32(request.options.maxBits.rawValue), 0, 0, 0, 0, 0, 0, 0,
        ])
        let ins: [MLXArray] = [
            contiguous(request.queries).reshaped([-1]), contiguous(request.pool.base).reshaped([-1]),
            contiguous(request.pool.scales.asType(.float16)).reshaped([-1]),
            request.pool.p2.map { contiguous($0).reshaped([-1]) } ?? gpuDummyU32,
            request.pool.p3.map { contiguous($0).reshaped([-1]) } ?? gpuDummyU32,
            contiguous(request.layout.blockTable.asType(.uint32)).reshaped([-1]),
            contiguous(request.layout.blockP2.asType(.int32)).reshaped([-1]),
            contiguous(request.layout.blockP3.asType(.int32)).reshaped([-1]),
            request.layout.activeBlockMask.map { contiguous($0.asType(.uint32)).reshaped([-1]) } ?? gpuDummyU32,
            contiguous(request.layout.seqLens.asType(.uint32)).reshaped([-1]),
            contiguous(request.layout.qPos0.asType(.uint32)).reshaped([-1]),
            meta, MLXArray([request.options.scale, 0, 0, 0, 0, 0, 0, 0]),
        ]
        let tpl: [(String, KernelTemplateArg)] = [("T", request.queries.dtype), ("USE_MASK", request.layout.activeBlockMask != nil ? 1 : 0)]
        let grid = (128, min(totalTG, 65535), (totalTG + 65534) / 65535)
        if nSplits == 1 {
            return NestedBitPlaneMSL.pagedSDPADirectKernel(ins, template: tpl, grid: grid, threadGroup: (128, 1, 1), outputShapes: [[b, hQ, seqT, headDim]], outputDTypes: [request.queries.dtype])[0]
        }
        let parts = NestedBitPlaneMSL.pagedSDPASplitKKernel(ins, template: tpl, grid: grid, threadGroup: (128, 1, 1), outputShapes: [[nSplits, b, seqT, hQ], [nSplits, b, seqT, hQ], [nSplits, b, seqT, hQ, headDim]], outputDTypes: [.float32, .float32, .float32])
        let redMeta = MLXArray([UInt32(b), UInt32(hQ), UInt32(seqT), UInt32(nSplits), 0, 0, 0, 0])
        let totalHeads = b * seqT * hQ
        return NestedBitPlaneMSL.pagedSDPAReduceKernel(
            [parts[0].reshaped([-1]), parts[1].reshaped([-1]), parts[2].reshaped([-1]), redMeta],
            template: [("T", request.queries.dtype)], grid: (128, min(totalHeads, 65535), (totalHeads + 65534) / 65535),
            threadGroup: (128, 1, 1), outputShapes: [[b, hQ, seqT, headDim]], outputDTypes: [request.queries.dtype]
        )[0]
    }

    static func gpuCoarseScore(_ request: NestedCoarseScoreRequest, reduceQ: Bool) -> MLXArray {
        let (b, hQ, seqT) = (request.queries.dim(0), request.queries.dim(1), request.queries.dim(2))
        let (hKV, maxBlocks) = (request.pool.base.dim(3), request.blockTable.dim(1))
        let nQT = (seqT + 3) / 4
        let meta = MLXArray([UInt32(b), UInt32(hQ), UInt32(hKV), UInt32(seqT), UInt32(maxBlocks), UInt32(request.options.causal ? 1 : 0), UInt32(max(0, request.options.windowSize)), UInt32(nQT)])
        let ins: [MLXArray] = [
            contiguous(request.queries).reshaped([-1]), contiguous(request.pool.base).reshaped([-1]), contiguous(request.pool.scales.asType(.float16)).reshaped([-1]),
            contiguous(request.blockTable.asType(.uint32)).reshaped([-1]), contiguous(request.seqLens.asType(.uint32)).reshaped([-1]),
            contiguous(request.qPos0.asType(.uint32)).reshaped([-1]), meta, MLXArray([request.options.scale, 0, 0, 0, 0, 0, 0, 0]),
        ]
        let totalTG = reduceQ ? (b * hKV * maxBlocks) : (b * nQT * hKV * maxBlocks)
        let kernel = reduceQ ? NestedBitPlaneMSL.coarseScoreReduceQKernel : NestedBitPlaneMSL.coarseScoreKernel
        return kernel(
            ins, template: [("T", request.queries.dtype)],
            grid: (128, min(totalTG, 65535), (totalTG + 65534) / 65535), threadGroup: (128, 1, 1),
            outputShapes: [reduceQ ? [b, hKV, maxBlocks] : [b, seqT, hKV, maxBlocks]], outputDTypes: [.float32]
        )[0]
    }
}
