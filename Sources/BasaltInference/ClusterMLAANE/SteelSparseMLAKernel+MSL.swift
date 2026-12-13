import Foundation

extension SteelSparseMLAKernel {
    public static let mslHeader = """
        #include <metal_simdgroup>
        #include <metal_math>

        template <typename P>
        inline float steel_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline int steel_load_i32(P ptr, ulong idx) {
            return int(ptr[idx]);
        }

        inline bool steel_is_nan(float x) {
            const uint bits = as_type<uint>(x);
            return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
        }

        inline bool steel_is_neg_inf(float x) {
            return as_type<uint>(x) == 0xff800000u;
        }
        """

    public static let mslSource = """
        const int B = steel_load_i32(shapes, 0ul);
        const int H = steel_load_i32(shapes, 1ul);
        const int LQ = steel_load_i32(shapes, 2ul);
        const int LK = steel_load_i32(shapes, 3ul);
        const int DC = steel_load_i32(shapes, 4ul);
        const int DR = steel_load_i32(shapes, 5ul);
        const int TOPK = steel_load_i32(shapes, 6ul);
        const int CAUSAL = steel_load_i32(shapes, 7ul);
        const int Q_OFF = steel_load_i32(shapes, 8ul);

        const int lane = int(thread_index_in_simdgroup);
        const int qi = int(threadgroup_position_in_grid.y);
        const int bh = int(threadgroup_position_in_grid.z);
        if (bh >= B * H || qi >= LQ) { return; }

        const int b_idx = bh / H;
        const int max_tok = (CAUSAL != 0) ? min(LK - 1, Q_OFF + qi) : (LK - 1);
        const float attn_scale = steel_load_f(params, 0ul);

        const ulong bh64 = ulong(bh);
        const ulong b64 = ulong(b_idx);
        const ulong lq64 = ulong(LQ);
        const ulong lk64 = ulong(LK);
        const ulong dc64 = ulong(DC);
        const ulong dr64 = ulong(DR);
        const ulong topk64 = ulong(TOPK);
        const ulong qi64 = ulong(qi);

        const ulong q_off = (bh64 * lq64 + qi64) * dc64;
        float q_reg[DC_BLOCKS];
        float o_acc[DC_BLOCKS];
        for (int blk = 0; blk < DC_BLOCKS; ++blk) {
            const int col = blk * 32 + lane;
            q_reg[blk] = (col < DC) ? steel_load_f(q_abs, q_off + ulong(col)) : 0.0f;
            o_acc[blk] = 0.0f;
        }

        constexpr int DR_ARR = (DR_BLOCKS > 0) ? DR_BLOCKS : 1;
        float qpe_reg[DR_ARR];
        if (HAS_PE) {
            const ulong qpe_off = (bh64 * lq64 + qi64) * dr64;
            for (int blk = 0; blk < DR_BLOCKS; ++blk) {
                const int col = blk * 32 + lane;
                qpe_reg[blk] = (col < DR) ? steel_load_f(q_pe, qpe_off + ulong(col)) : 0.0f;
            }
        }

        const ulong idx_base = (b64 * lq64 + qi64) * topk64;
        const ulong c_base = b64 * lk64 * dc64;
        const ulong kpe_base = b64 * lk64 * dr64;
        const ulong vg_base = bh64 * lk64;

        threadgroup float shared_scores[33];
        threadgroup int shared_toks[33];
        threadgroup uint8_t shared_valid[33];

        float m_run = -INFINITY;
        float l_run = 0.0f;
        bool saw_nan = false;

        for (int tile_start = 0; tile_start < TOPK; tile_start += BLOCK_K) {
            const int tile_len = min(BLOCK_K, TOPK - tile_start);
            if (lane < BLOCK_K) {
                if (lane < tile_len) {
                    const int tok = steel_load_i32(top_idx, idx_base + ulong(tile_start + lane));
                    const bool ok = (tok >= 0 && tok < LK && tok <= max_tok);
                    shared_toks[lane] = ok ? tok : 0;
                    shared_valid[lane] = ok ? uint8_t(1) : uint8_t(0);
                } else {
                    shared_toks[lane] = 0;
                    shared_valid[lane] = uint8_t(0);
                }
                shared_scores[lane] = -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float tile_max = -INFINITY;
            for (int t = 0; t < tile_len; ++t) {
                const bool ok = shared_valid[t] != uint8_t(0);
                float dot_part = 0.0f;
                if (ok) {
                    const ulong tok64 = ulong(shared_toks[t]);
                    const ulong c_off = c_base + tok64 * dc64;
                    for (int blk = 0; blk < DC_BLOCKS; ++blk) {
                        const int col = blk * 32 + lane;
                        if (col < DC) {
                            dot_part = fma(q_reg[blk], steel_load_f(c_kv, c_off + ulong(col)), dot_part);
                        }
                    }
                    if (HAS_PE) {
                        const ulong kpe_off = kpe_base + tok64 * dr64;
                        for (int blk = 0; blk < DR_BLOCKS; ++blk) {
                            const int col = blk * 32 + lane;
                            if (col < DR) {
                                dot_part = fma(qpe_reg[blk], steel_load_f(k_pe, kpe_off + ulong(col)), dot_part);
                            }
                        }
                    }
                }
                const float score = ok ? (simd_sum(dot_part) * attn_scale) : -INFINITY;
                if (lane == 0) {
                    shared_scores[t] = score;
                }
                if (ok) {
                    if (steel_is_nan(score)) {
                        saw_nan = true;
                    } else if (!steel_is_neg_inf(score)) {
                        tile_max = max(tile_max, score);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (!saw_nan && !steel_is_neg_inf(tile_max)) {
                const float m_new = steel_is_neg_inf(m_run) ? tile_max : max(m_run, tile_max);
                const float alpha = steel_is_neg_inf(m_run) ? 0.0f : metal::exp(min(m_run - m_new, 0.0f));
                l_run *= alpha;
                for (int blk = 0; blk < DC_BLOCKS; ++blk) {
                    o_acc[blk] *= alpha;
                }
                for (int t = 0; t < tile_len; ++t) {
                    if (shared_valid[t] == uint8_t(0)) { continue; }
                    const float sc = shared_scores[t];
                    if (steel_is_neg_inf(sc)) { continue; }
                    const float beta = metal::exp(min(sc - m_new, 0.0f));
                    l_run += beta;
                    const ulong tok64 = ulong(shared_toks[t]);
                    const float v_scale = HAS_VGATE ? steel_load_f(v_gate, vg_base + tok64) : 1.0f;
                    const float vb = beta * v_scale;
                    const ulong c_off = c_base + tok64 * dc64;
                    for (int blk = 0; blk < DC_BLOCKS; ++blk) {
                        const int col = blk * 32 + lane;
                        if (col < DC) {
                            o_acc[blk] = fma(vb, steel_load_f(c_kv, c_off + ulong(col)), o_acc[blk]);
                        }
                    }
                }
                m_run = m_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const ulong out_off = (bh64 * lq64 + qi64) * dc64;
        for (int blk = 0; blk < DC_BLOCKS; ++blk) {
            const int col = blk * 32 + lane;
            if (col < DC) {
                float val = 0.0f;
                if (saw_nan || steel_is_nan(l_run) || steel_is_nan(m_run)) {
                    val = NAN;
                } else if (l_run > 0.0f) {
                    val = o_acc[blk] / l_run;
                }
                out[out_off + ulong(col)] = static_cast<T>(val);
            }
        }
        """
}
