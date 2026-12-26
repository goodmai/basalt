import MLX

enum FP8PagedKVMetaMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        template <typename P>
        inline int basalt_fp8_load_int(P ptr, size_t idx) {
            return int(ptr[idx]);
        }

        template <typename P>
        inline float basalt_fp8_load_float(P ptr, size_t idx) {
            return float(ptr[idx]);
        }

        inline float basalt_e4m3fn_to_float(uchar bits) {
            const uint s = uint(bits >> 7);
            const uint e = uint((bits >> 3) & 0xFu);
            const uint m = uint(bits & 0x7u);
            const float sign_mul = (s != 0u) ? -1.0f : 1.0f;
            if (e == 0u) {
                return sign_mul * float(m) * (1.0f / 512.0f);
            }
            if (e == 15u && m == 7u) {
                return as_type<float>(0x7FC00000u);
            }
            const float exp_scale = as_type<float>((e + 120u) << 23);
            return sign_mul * (1.0f + float(m) * 0.125f) * exp_scale;
        }

        inline float basalt_e5m2_to_float(uchar bits) {
            const ushort hbits = ushort(bits) << 8;
            return float(as_type<half>(hbits));
        }

        inline float basalt_fp8_decode(uchar bits, bool is_e5m2) {
            return is_e5m2 ? basalt_e5m2_to_float(bits) : basalt_e4m3fn_to_float(bits);
        }

        template <int CHUNKS, typename KP, typename VP>
        inline void basalt_fp8_attend_token(
            KP k_row,
            VP v_row,
            float k_sc,
            float v_sc,
            float attn_scale,
            int D,
            int lane,
            const threadgroup float* fp8_lut,
            const thread float* q_reg,
            thread float* o_acc,
            thread float& m_run,
            thread float& l_run
        ) {
            float dot_part = 0.0f;
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                if (d < D) {
                    dot_part = fma(q_reg[c], fp8_lut[k_row[d]], dot_part);
                }
            }
            const float score = simd_sum(dot_part) * (k_sc * attn_scale);
            const uint mb = as_type<uint>(m_run);
            const uint sb = as_type<uint>(score);
            const bool bad = ((mb & 0x7F800000u) == 0x7F800000u && (mb & 0x007FFFFFu) != 0u)
                || ((sb & 0x7F800000u) == 0x7F800000u && (sb & 0x007FFFFFu) != 0u);
            const float m_new = bad ? NAN : metal::max(m_run, score);
            const bool active = bad || (m_new != -INFINITY);
            const float alpha = bad ? NAN : ((m_run != -INFINITY && active) ? metal::exp(m_run - m_new) : 0.0f);
            const float beta = bad ? NAN : ((active && score != -INFINITY) ? metal::exp(score - m_new) : 0.0f);
            const float beta_v = beta * v_sc;
            l_run = fma(l_run, alpha, beta);
            m_run = m_new;
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                if (d < D) {
                    o_acc[c] = fma(beta_v, fp8_lut[v_row[d]], o_acc[c] * alpha);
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
                for (int c = 0; c < CHUNKS; ++c) {
                    const int d = c * 32 + lane;
                    if (d < D) { out[q_base + size_t(d)] = static_cast<T>(0.0f); }
                }
            }
            return;
        }

        const int kv_head = h / (H / HKV);
        const int num_blocks = int(k_pool_shape[0]);
        const size_t seq_len = (size_t(raw_len) < max_pos) ? size_t(raw_len) : max_pos;
        const size_t uBS = size_t(BS);
        float q_reg[CHUNKS];
        float o_acc[CHUNKS];
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + lane;
            q_reg[c] = (d < D) ? float(q_in[q_base + size_t(d)]) : 0.0f;
            o_acc[c] = 0.0f;
        }

        threadgroup float fp8_lut[256];
        const int tid = sg * 32 + lane;
        for (int i = tid; i < 256; i += NSG * 32) {
            fp8_lut[i] = basalt_fp8_decode(uchar(i), IS_E5M2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_run = -INFINITY;
        float l_run = 0.0f;
        const size_t bt_base = size_t(b) * size_t(MB);
        const size_t num_logical = (seq_len + uBS - 1) / uBS;
        const size_t stride_tok = size_t(HKV);
        const size_t uD = size_t(D);
        if (uBS >= size_t(NSG)) {
            for (size_t lb = 0; lb < num_logical; ++lb) {
                const int pb = basalt_fp8_load_int(block_tables, bt_base + lb);
                if (pb < 0 || pb >= num_blocks) { continue; }
                const size_t blk_start = lb * uBS;
                const size_t rem = seq_len - blk_start;
                const size_t valid = (rem < uBS) ? rem : uBS;
                const size_t pb_base = size_t(pb) * uBS;
                for (size_t off = size_t(sg); off < valid; off += size_t(NSG)) {
                    const size_t sc_idx = (pb_base + off) * stride_tok + size_t(kv_head);
                    const size_t kv_base = sc_idx * uD;
                    basalt_fp8_attend_token<CHUNKS>(
                        k_pool + kv_base,
                        v_pool + kv_base,
                        basalt_fp8_load_float(k_scales, sc_idx),
                        basalt_fp8_load_float(v_scales, sc_idx),
                        attn_scale, D, lane, fp8_lut, q_reg, o_acc, m_run, l_run
                    );
                }
            }
        } else {
            for (size_t lb = size_t(sg); lb < num_logical; lb += size_t(NSG)) {
                const int pb = basalt_fp8_load_int(block_tables, bt_base + lb);
                if (pb < 0 || pb >= num_blocks) { continue; }
                const size_t blk_start = lb * uBS;
                const size_t rem = seq_len - blk_start;
                const size_t valid = (rem < uBS) ? rem : uBS;
                const size_t pb_base = size_t(pb) * uBS;
                for (size_t off = 0; off < valid; ++off) {
                    const size_t sc_idx = (pb_base + off) * stride_tok + size_t(kv_head);
                    const size_t kv_base = sc_idx * uD;
                    basalt_fp8_attend_token<CHUNKS>(
                        k_pool + kv_base,
                        v_pool + kv_base,
                        basalt_fp8_load_float(k_scales, sc_idx),
                        basalt_fp8_load_float(v_scales, sc_idx),
                        attn_scale, D, lane, fp8_lut, q_reg, o_acc, m_run, l_run
                    );
                }
            }
        }

        threadgroup float sm_m[NSG];
        threadgroup float sm_l[NSG];
        threadgroup float sm_o[NSG * 32];
        if (lane == 0) {
            sm_m[sg] = m_run;
            sm_l[sg] = l_run;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_glob = -INFINITY;
        bool any_nan = false;
        for (int s = 0; s < NSG; ++s) {
            const float ms = sm_m[s];
            const float ls = sm_l[s];
            const uint mb = as_type<uint>(ms);
            const uint lb = as_type<uint>(ls);
            if (((mb & 0x7F800000u) == 0x7F800000u && (mb & 0x007FFFFFu) != 0u)
                || ((lb & 0x7F800000u) == 0x7F800000u && (lb & 0x007FFFFFu) != 0u)) {
                any_nan = true;
            } else if (ms > m_glob) {
                m_glob = ms;
            }
        }
        float l_glob = 0.0f;
        float weights[NSG];
        if (any_nan) {
            m_glob = NAN;
            l_glob = NAN;
            for (int s = 0; s < NSG; ++s) { weights[s] = NAN; }
        } else {
            for (int s = 0; s < NSG; ++s) {
                const float ms = sm_m[s];
                const float ls = sm_l[s];
                const float w = (ms != -INFINITY && m_glob != -INFINITY) ? metal::exp(ms - m_glob) : 0.0f;
                weights[s] = w;
                l_glob = fma(ls, w, l_glob);
            }
        }
        const bool out_nan = any_nan;
        const bool out_ok = !out_nan && l_glob > 0.0f && m_glob != -INFINITY;
        for (int c = 0; c < CHUNKS; ++c) {
            sm_o[sg * 32 + lane] = o_acc[c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                const int d = c * 32 + lane;
                if (d < D) {
                    float sum_o = 0.0f;
                    for (int s = 0; s < NSG; ++s) {
                        sum_o = fma(sm_o[s * 32 + lane], weights[s], sum_o);
                    }
                    const float val = out_nan ? NAN : (out_ok ? metal::precise::divide(sum_o, l_glob) : 0.0f);
                    out[q_base + size_t(d)] = static_cast<T>(val);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """
}
