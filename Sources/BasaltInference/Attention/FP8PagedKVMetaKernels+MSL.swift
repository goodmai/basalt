import MLX

enum FP8PagedKVMetaMSL {
    static let e4m3fnLUTDeclaration: String = {
        let entries = (0 ..< 256).map { raw in
            let bits = FP8PagedKVMetaKernels.e4m3fnToFloat(UInt8(raw)).bitPattern
            return "0x" + String(bits, radix: 16, uppercase: true) + "u"
        }.joined(separator: ",")
        return "constant uint kBasaltE4M3FNBits[256] = {\(entries)};\n"
    }()

    static let header: String = """
        #include <metal_math>
        #include <metal_simdgroup>
        """ + "\n" + e4m3fnLUTDeclaration + """
        constant float kBasaltFP8NegMax = -3.4028234663852886e+38f;

        inline bool basalt_fp8_is_nan(float v) {
            const uint bits = as_type<uint>(v);
            return (bits & 0x7FFFFFFFu) > 0x7F800000u;
        }

        template <typename P>
        inline int basalt_fp8_load_int(P ptr, size_t idx) {
            return int(ptr[idx]);
        }

        template <typename P>
        inline float basalt_fp8_load_float(P ptr, size_t idx) {
            return float(ptr[idx]);
        }

        template <bool IS_E5M2>
        inline float basalt_fp8_decode(uchar bits) {
            if (IS_E5M2) {
                return float(as_type<half>(ushort(ushort(bits) << 8)));
            }
            return as_type<float>(kBasaltE4M3FNBits[bits]);
        }

        template <int CHUNKS, bool IS_E5M2, typename KP, typename VP>
        inline void basalt_fp8_attend_token(
            KP k_row,
            VP v_row,
            float k_sc,
            float v_sc,
            int D,
            int lane,
            const thread float q_reg[CHUNKS],
            thread float o_acc[CHUNKS],
            thread float& m_run,
            thread float& l_run,
            thread uint& score_abs_max
        ) {
            uchar k_raw[CHUNKS];
            uchar v_raw[CHUNKS];
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                k_raw[c] = (d < D) ? k_row[d] : uchar(0);
                v_raw[c] = (d < D) ? v_row[d] : uchar(0);
            }
            float dot_part = 0.0f;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                if (d < D) {
                    dot_part = fma(q_reg[c], basalt_fp8_decode<IS_E5M2>(k_raw[c]), dot_part);
                }
            }
            const float score = simd_sum(dot_part) * k_sc;
            score_abs_max = metal::max(score_abs_max, as_type<uint>(score) & 0x7FFFFFFFu);
            const float m_new = metal::max(m_run, score);
            const float alpha = metal::fast::exp(m_run - m_new);
            const float beta = metal::fast::exp(score - m_new);
            const float beta_v = beta * v_sc;
            l_run = fma(l_run, alpha, beta);
            m_run = m_new;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                if (d < D) {
                    o_acc[c] = fma(beta_v, basalt_fp8_decode<IS_E5M2>(v_raw[c]), o_acc[c] * alpha);
                }
            }
        }
        """

    static let sdpaSource = """
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int h = int(threadgroup_position_in_grid.y);
        const int b = int(threadgroup_position_in_grid.z);
        const int B = basalt_fp8_load_int(shapes, 0);
        const int H = basalt_fp8_load_int(shapes, 1);
        const int HKV = basalt_fp8_load_int(shapes, 2);
        const int D = basalt_fp8_load_int(shapes, 3);
        const int BS = basalt_fp8_load_int(shapes, 4);
        const int MB = basalt_fp8_load_int(shapes, 5);
        if (b >= B || h >= H) { return; }

        const float attn_scale = basalt_fp8_load_float(params, 0);
        const size_t q_base = (size_t(b) * size_t(H) + size_t(h)) * size_t(D);
        const int raw_len = basalt_fp8_load_int(seq_lens, size_t(b));
        const size_t max_pos = size_t(MB) * size_t(BS);
        if (raw_len <= 0 || max_pos == 0) {
            if (sg == 0) {
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const int d = c * 32 + lane;
                    if (d < D) { out[q_base + size_t(d)] = static_cast<T>(0.0f); }
                }
            }
            return;
        }

        const int kv_head = h / (H / HKV);
        const int num_blocks = int(k_pool_shape[0]);
        const uint seq_len = uint((size_t(raw_len) < max_pos) ? size_t(raw_len) : max_pos);
        const uint uBS = uint(BS);
        float q_reg[CHUNKS];
        float o_acc[CHUNKS];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + lane;
            q_reg[c] = (d < D) ? (float(q_in[q_base + size_t(d)]) * attn_scale) : 0.0f;
            o_acc[c] = 0.0f;
        }

        float m_run = kBasaltFP8NegMax;
        float l_run = 0.0f;
        uint score_abs_max = 0u;
        const size_t bt_base = size_t(b) * size_t(MB);
        const uint num_logical = uint((size_t(seq_len) + size_t(BS) - 1) / size_t(BS));
        const size_t stride_tok = size_t(HKV);
        const size_t uD = size_t(D);
        if (uBS >= uint(NSG)) {
            for (uint lb = 0u; lb < num_logical; ++lb) {
                const int pb = basalt_fp8_load_int(block_tables, bt_base + size_t(lb));
                if (pb < 0 || pb >= num_blocks) { continue; }
                const uint rem = seq_len - lb * uBS;
                const uint valid = (rem < uBS) ? rem : uBS;
                const size_t pb_base = size_t(pb) * size_t(uBS);
                for (uint off = uint(sg); off < valid; off += uint(NSG)) {
                    const size_t sc_idx = (pb_base + size_t(off)) * stride_tok + size_t(kv_head);
                    const size_t kv_base = sc_idx * uD;
                    basalt_fp8_attend_token<CHUNKS, IS_E5M2>(
                        k_pool + kv_base,
                        v_pool + kv_base,
                        basalt_fp8_load_float(k_scales, sc_idx),
                        basalt_fp8_load_float(v_scales, sc_idx),
                        D, lane, q_reg, o_acc, m_run, l_run, score_abs_max
                    );
                }
            }
        } else {
            for (uint lb = uint(sg); lb < num_logical; lb += uint(NSG)) {
                const int pb = basalt_fp8_load_int(block_tables, bt_base + size_t(lb));
                if (pb < 0 || pb >= num_blocks) { continue; }
                const uint rem = seq_len - lb * uBS;
                const uint valid = (rem < uBS) ? rem : uBS;
                const size_t pb_base = size_t(pb) * size_t(uBS);
                for (uint off = 0u; off < valid; ++off) {
                    const size_t sc_idx = (pb_base + size_t(off)) * stride_tok + size_t(kv_head);
                    const size_t kv_base = sc_idx * uD;
                    basalt_fp8_attend_token<CHUNKS, IS_E5M2>(
                        k_pool + kv_base,
                        v_pool + kv_base,
                        basalt_fp8_load_float(k_scales, sc_idx),
                        basalt_fp8_load_float(v_scales, sc_idx),
                        D, lane, q_reg, o_acc, m_run, l_run, score_abs_max
                    );
                }
            }
        }

        if (score_abs_max > 0x7F800000u
            || as_type<uint>(m_run) == 0x7F800000u
            || basalt_fp8_is_nan(l_run)) {
            m_run = NAN;
            l_run = NAN;
        }

        threadgroup float sm_m[NSG];
        threadgroup float sm_l[NSG];
        threadgroup float sm_o[NSG * 32];
        if (lane == 0) {
            sm_m[sg] = m_run;
            sm_l[sg] = l_run;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_glob = kBasaltFP8NegMax;
        bool any_nan = false;
        #pragma unroll
        for (int s = 0; s < NSG; ++s) {
            const float ms = sm_m[s];
            const float ls = sm_l[s];
            if (basalt_fp8_is_nan(ms) || basalt_fp8_is_nan(ls) || as_type<uint>(ms) == 0x7F800000u) {
                any_nan = true;
            } else {
                m_glob = metal::max(m_glob, ms);
            }
        }
        float l_glob = 0.0f;
        float weights[NSG];
        if (any_nan) {
            m_glob = NAN;
            l_glob = NAN;
            #pragma unroll
            for (int s = 0; s < NSG; ++s) { weights[s] = NAN; }
        } else {
            #pragma unroll
            for (int s = 0; s < NSG; ++s) {
                const float w = metal::fast::exp(sm_m[s] - m_glob);
                weights[s] = w;
                l_glob = fma(sm_l[s], w, l_glob);
            }
        }
        const bool out_nan = any_nan;
        const bool out_ok = !out_nan && l_glob > 0.0f && as_type<uint>(l_glob) < 0x7F800000u;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            sm_o[sg * 32 + lane] = o_acc[c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const int d = c * 32 + lane;
                if (d < D) {
                    float sum_o = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < NSG; ++s) {
                        sum_o = fma(sm_o[s * 32 + lane], weights[s], sum_o);
                    }
                    const float val = out_nan
                        ? NAN
                        : (out_ok ? metal::precise::divide(sum_o, l_glob)
                                  : (basalt_fp8_is_nan(sum_o) ? NAN : 0.0f));
                    out[q_base + size_t(d)] = static_cast<T>(val);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """
}
