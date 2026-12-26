import MLX

enum FP8PagedSplitKVMSL {
    static let header: String = """
        #include <metal_math>
        #include <metal_simdgroup>
        """ + "\n" + FP8PagedKVMetaMSL.e4m3fnLUTDeclaration + """
        constant float kBasaltFP8SNegMax = -3.4028234663852886e+38f;

        inline bool basalt_fp8s_is_nan(float v) {
            return (as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u;
        }

        template <bool IS_E5M2>
        inline float basalt_fp8s_decode(uchar bits) {
            if (IS_E5M2) {
                return float(as_type<half>(ushort(ushort(bits) << 8)));
            }
            return as_type<float>(kBasaltE4M3FNBits[bits]);
        }

        template <bool IS_E5M2>
        inline float4 basalt_fp8s_decode4(uchar4 v) {
            return float4(
                basalt_fp8s_decode<IS_E5M2>(v.x),
                basalt_fp8s_decode<IS_E5M2>(v.y),
                basalt_fp8s_decode<IS_E5M2>(v.z),
                basalt_fp8s_decode<IS_E5M2>(v.w)
            );
        }

        template <int CHUNKS, int G_TG, bool IS_E5M2, typename KP, typename VP>
        inline void basalt_fp8s_attend_vec4(
            KP k_row,
            VP v_row,
            float k_sc,
            float v_sc,
            int lane,
            const thread float4 q_reg[G_TG][CHUNKS],
            thread float4 o_acc[G_TG][CHUNKS],
            thread float m_run[G_TG],
            thread float l_run[G_TG],
            thread uint score_abs_max[G_TG]
        ) {
            uchar4 k_raw[CHUNKS];
            uchar4 v_raw[CHUNKS];
            const device uchar4* k4 = (const device uchar4*)k_row;
            const device uchar4* v4 = (const device uchar4*)v_row;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                k_raw[c] = k4[c * 32 + lane];
                v_raw[c] = v4[c * 32 + lane];
            }
            float4 kv[CHUNKS];
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                kv[c] = basalt_fp8s_decode4<IS_E5M2>(k_raw[c]);
            }
            float alpha[G_TG];
            float beta_v[G_TG];
            #pragma unroll
            for (int g = 0; g < G_TG; ++g) {
                float dot_part = 0.0f;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    dot_part += dot(q_reg[g][c], kv[c]);
                }
                const float score = simd_sum(dot_part) * k_sc;
                score_abs_max[g] = metal::max(score_abs_max[g], as_type<uint>(score) & 0x7FFFFFFFu);
                const float m_new = metal::max(m_run[g], score);
                const float a = metal::fast::exp(m_run[g] - m_new);
                const float b = metal::fast::exp(score - m_new);
                l_run[g] = fma(l_run[g], a, b);
                m_run[g] = m_new;
                alpha[g] = a;
                beta_v[g] = b * v_sc;
            }
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const float4 vv = basalt_fp8s_decode4<IS_E5M2>(v_raw[c]);
                #pragma unroll
                for (int g = 0; g < G_TG; ++g) {
                    o_acc[g][c] = fma(float4(beta_v[g]), vv, o_acc[g][c] * alpha[g]);
                }
            }
        }

        template <int CHUNKS, int G_TG, bool IS_E5M2, typename KP, typename VP>
        inline void basalt_fp8s_attend_scalar(
            KP k_row,
            VP v_row,
            float k_sc,
            float v_sc,
            int D,
            int lane,
            const thread float q_reg[G_TG][CHUNKS],
            thread float o_acc[G_TG][CHUNKS],
            thread float m_run[G_TG],
            thread float l_run[G_TG],
            thread uint score_abs_max[G_TG]
        ) {
            uchar k_raw[CHUNKS];
            uchar v_raw[CHUNKS];
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                k_raw[c] = (d < D) ? k_row[d] : uchar(0);
                v_raw[c] = (d < D) ? v_row[d] : uchar(0);
            }
            float kv[CHUNKS];
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                kv[c] = (d < D) ? basalt_fp8s_decode<IS_E5M2>(k_raw[c]) : 0.0f;
            }
            float alpha[G_TG];
            float beta_v[G_TG];
            #pragma unroll
            for (int g = 0; g < G_TG; ++g) {
                float dot_part = 0.0f;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    dot_part = fma(q_reg[g][c], kv[c], dot_part);
                }
                const float score = simd_sum(dot_part) * k_sc;
                score_abs_max[g] = metal::max(score_abs_max[g], as_type<uint>(score) & 0x7FFFFFFFu);
                const float m_new = metal::max(m_run[g], score);
                const float a = metal::fast::exp(m_run[g] - m_new);
                const float b = metal::fast::exp(score - m_new);
                l_run[g] = fma(l_run[g], a, b);
                m_run[g] = m_new;
                alpha[g] = a;
                beta_v[g] = b * v_sc;
            }
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                const float vv = (d < D) ? basalt_fp8s_decode<IS_E5M2>(v_raw[c]) : 0.0f;
                #pragma unroll
                for (int g = 0; g < G_TG; ++g) {
                    if (d < D) { o_acc[g][c] = fma(beta_v[g], vv, o_acc[g][c] * alpha[g]); }
                }
            }
        }

        template <int NSG>
        inline void basalt_fp8s_reduce_ml(
            int sg,
            int lane,
            float m_val,
            float l_val,
            uint abs_max,
            threadgroup float* sm_m,
            threadgroup float* sm_l,
            thread float& m_glob,
            thread float& l_glob,
            thread float* weights
        ) {
            if (abs_max > 0x7F800000u || as_type<uint>(m_val) == 0x7F800000u || basalt_fp8s_is_nan(l_val)) {
                m_val = NAN;
                l_val = NAN;
            }
            if (lane == 0) {
                sm_m[sg] = m_val;
                sm_l[sg] = l_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            m_glob = kBasaltFP8SNegMax;
            bool any_nan = false;
            #pragma unroll
            for (int s = 0; s < NSG; ++s) {
                const float ms = sm_m[s];
                const float ls = sm_l[s];
                if (basalt_fp8s_is_nan(ms) || basalt_fp8s_is_nan(ls) || as_type<uint>(ms) == 0x7F800000u) {
                    any_nan = true;
                } else {
                    m_glob = metal::max(m_glob, ms);
                }
            }
            l_glob = 0.0f;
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
        }
        """

    private static let pass1Preamble = """
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int grp = int(threadgroup_position_in_grid.y);
        const int bsp = int(threadgroup_position_in_grid.z);
        const int B = int(shapes[0]);
        const int H = int(shapes[1]);
        const int HKV = int(shapes[2]);
        const int D = int(shapes[3]);
        const int BS = int(shapes[4]);
        const int MB = int(shapes[5]);
        const int NS = int(shapes[6]);
        const int gqa = H / HKV;
        const int sub_groups = gqa / G_TG;
        const int kv_head = grp / sub_groups;
        const int sub = grp - kv_head * sub_groups;
        const int h_start = kv_head * gqa + sub * G_TG;
        const int b = bsp / NS;
        const int sp = bsp - b * NS;
        if (b >= B || kv_head >= HKV || sp >= NS) { return; }

        const int raw_len = int(seq_lens[b]);
        const size_t max_pos = size_t(MB) * size_t(BS);
        const uint seq_len = (raw_len > 0) ? uint((size_t(raw_len) < max_pos) ? size_t(raw_len) : max_pos) : 0u;
        const uint uBS = uint(BS);
        const size_t num_logical = (size_t(seq_len) + size_t(BS) - 1) / size_t(BS);
        const uint lb_start = uint((num_logical * size_t(sp)) / size_t(NS));
        const uint lb_end = uint((num_logical * size_t(sp + 1)) / size_t(NS));
        """

    static let pass1Vec4Source: String = pass1Preamble + "\n" + """
        if (seq_len == 0u || lb_start >= lb_end) {
            if (sg == 0) {
                #pragma unroll
                for (int g = 0; g < G_TG; ++g) {
                    const size_t part_idx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
                    if (lane == 0) {
                        part_m[part_idx] = kBasaltFP8SNegMax;
                        part_l[part_idx] = 0.0f;
                    }
                    const size_t po_base = part_idx * size_t(D);
                    #pragma unroll
                    for (int c = 0; c < CHUNKS; ++c) {
                        const int d = (c * 32 + lane) * 4;
                        part_o[po_base + size_t(d)] = 0.0f;
                        part_o[po_base + size_t(d + 1)] = 0.0f;
                        part_o[po_base + size_t(d + 2)] = 0.0f;
                        part_o[po_base + size_t(d + 3)] = 0.0f;
                    }
                }
            }
            return;
        }

        const float attn_scale = float(params[0]);
        const int num_blocks = int(k_pool_shape[0]);
        float4 q_reg[G_TG][CHUNKS];
        float4 o_acc[G_TG][CHUNKS];
        float m_run[G_TG];
        float l_run[G_TG];
        uint score_abs_max[G_TG];
        #pragma unroll
        for (int g = 0; g < G_TG; ++g) {
            const size_t q_base = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(D);
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = (c * 32 + lane) * 4;
                q_reg[g][c] = float4(
                    float(q_in[q_base + size_t(d)]),
                    float(q_in[q_base + size_t(d + 1)]),
                    float(q_in[q_base + size_t(d + 2)]),
                    float(q_in[q_base + size_t(d + 3)])
                ) * attn_scale;
                o_acc[g][c] = float4(0.0f);
            }
            m_run[g] = kBasaltFP8SNegMax;
            l_run[g] = 0.0f;
            score_abs_max[g] = 0u;
        }

        const size_t bt_base = size_t(b) * size_t(MB);
        const size_t stride_tok = size_t(HKV);
        const size_t uD = size_t(D);
        if (uBS >= uint(NSG)) {
            for (uint lb = lb_start; lb < lb_end; ++lb) {
                const int pb = int(block_tables[bt_base + size_t(lb)]);
                if (pb < 0 || pb >= num_blocks) { continue; }
                const uint rem = seq_len - lb * uBS;
                const uint valid = (rem < uBS) ? rem : uBS;
                const size_t pb_base = size_t(pb) * size_t(uBS);
                for (uint off = uint(sg); off < valid; off += uint(NSG)) {
                    const size_t sc_idx = (pb_base + size_t(off)) * stride_tok + size_t(kv_head);
                    const size_t kv_base = sc_idx * uD;
                    basalt_fp8s_attend_vec4<CHUNKS, G_TG, IS_E5M2>(
                        k_pool + kv_base, v_pool + kv_base,
                        float(k_scales[sc_idx]), float(v_scales[sc_idx]),
                        lane, q_reg, o_acc, m_run, l_run, score_abs_max
                    );
                }
            }
        } else {
            for (uint lb = lb_start + uint(sg); lb < lb_end; lb += uint(NSG)) {
                const int pb = int(block_tables[bt_base + size_t(lb)]);
                if (pb < 0 || pb >= num_blocks) { continue; }
                const uint rem = seq_len - lb * uBS;
                const uint valid = (rem < uBS) ? rem : uBS;
                const size_t pb_base = size_t(pb) * size_t(uBS);
                for (uint off = 0u; off < valid; ++off) {
                    const size_t sc_idx = (pb_base + size_t(off)) * stride_tok + size_t(kv_head);
                    const size_t kv_base = sc_idx * uD;
                    basalt_fp8s_attend_vec4<CHUNKS, G_TG, IS_E5M2>(
                        k_pool + kv_base, v_pool + kv_base,
                        float(k_scales[sc_idx]), float(v_scales[sc_idx]),
                        lane, q_reg, o_acc, m_run, l_run, score_abs_max
                    );
                }
            }
        }

        threadgroup float sm_m[NSG];
        threadgroup float sm_l[NSG];
        threadgroup float4 sm_o[NSG * 32];
        #pragma unroll
        for (int g = 0; g < G_TG; ++g) {
            float m_glob;
            float l_glob;
            float weights[NSG];
            basalt_fp8s_reduce_ml<NSG>(sg, lane, m_run[g], l_run[g], score_abs_max[g], sm_m, sm_l, m_glob, l_glob, weights);
            const size_t part_idx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
            if (sg == 0 && lane == 0) {
                part_m[part_idx] = m_glob;
                part_l[part_idx] = l_glob;
            }
            const size_t po_base = part_idx * size_t(D);
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                sm_o[sg * 32 + lane] = o_acc[g][c];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    float4 sum_o = float4(0.0f);
                    #pragma unroll
                    for (int s = 0; s < NSG; ++s) {
                        sum_o = fma(sm_o[s * 32 + lane], float4(weights[s]), sum_o);
                    }
                    const int d = (c * 32 + lane) * 4;
                    part_o[po_base + size_t(d)] = sum_o.x;
                    part_o[po_base + size_t(d + 1)] = sum_o.y;
                    part_o[po_base + size_t(d + 2)] = sum_o.z;
                    part_o[po_base + size_t(d + 3)] = sum_o.w;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        """

    static let pass1ScalarSource: String = pass1Preamble + "\n" + """
        if (seq_len == 0u || lb_start >= lb_end) {
            if (sg == 0) {
                #pragma unroll
                for (int g = 0; g < G_TG; ++g) {
                    const size_t part_idx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
                    if (lane == 0) {
                        part_m[part_idx] = kBasaltFP8SNegMax;
                        part_l[part_idx] = 0.0f;
                    }
                    const size_t po_base = part_idx * size_t(D);
                    #pragma unroll
                    for (int c = 0; c < CHUNKS; ++c) {
                        const int d = c * 32 + lane;
                        if (d < D) { part_o[po_base + size_t(d)] = 0.0f; }
                    }
                }
            }
            return;
        }

        const float attn_scale = float(params[0]);
        const int num_blocks = int(k_pool_shape[0]);
        float q_reg[G_TG][CHUNKS];
        float o_acc[G_TG][CHUNKS];
        float m_run[G_TG];
        float l_run[G_TG];
        uint score_abs_max[G_TG];
        #pragma unroll
        for (int g = 0; g < G_TG; ++g) {
            const size_t q_base = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(D);
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                q_reg[g][c] = (d < D) ? (float(q_in[q_base + size_t(d)]) * attn_scale) : 0.0f;
                o_acc[g][c] = 0.0f;
            }
            m_run[g] = kBasaltFP8SNegMax;
            l_run[g] = 0.0f;
            score_abs_max[g] = 0u;
        }

        const size_t bt_base = size_t(b) * size_t(MB);
        const size_t stride_tok = size_t(HKV);
        const size_t uD = size_t(D);
        if (uBS >= uint(NSG)) {
            for (uint lb = lb_start; lb < lb_end; ++lb) {
                const int pb = int(block_tables[bt_base + size_t(lb)]);
                if (pb < 0 || pb >= num_blocks) { continue; }
                const uint rem = seq_len - lb * uBS;
                const uint valid = (rem < uBS) ? rem : uBS;
                const size_t pb_base = size_t(pb) * size_t(uBS);
                for (uint off = uint(sg); off < valid; off += uint(NSG)) {
                    const size_t sc_idx = (pb_base + size_t(off)) * stride_tok + size_t(kv_head);
                    const size_t kv_base = sc_idx * uD;
                    basalt_fp8s_attend_scalar<CHUNKS, G_TG, IS_E5M2>(
                        k_pool + kv_base, v_pool + kv_base,
                        float(k_scales[sc_idx]), float(v_scales[sc_idx]),
                        D, lane, q_reg, o_acc, m_run, l_run, score_abs_max
                    );
                }
            }
        } else {
            for (uint lb = lb_start + uint(sg); lb < lb_end; lb += uint(NSG)) {
                const int pb = int(block_tables[bt_base + size_t(lb)]);
                if (pb < 0 || pb >= num_blocks) { continue; }
                const uint rem = seq_len - lb * uBS;
                const uint valid = (rem < uBS) ? rem : uBS;
                const size_t pb_base = size_t(pb) * size_t(uBS);
                for (uint off = 0u; off < valid; ++off) {
                    const size_t sc_idx = (pb_base + size_t(off)) * stride_tok + size_t(kv_head);
                    const size_t kv_base = sc_idx * uD;
                    basalt_fp8s_attend_scalar<CHUNKS, G_TG, IS_E5M2>(
                        k_pool + kv_base, v_pool + kv_base,
                        float(k_scales[sc_idx]), float(v_scales[sc_idx]),
                        D, lane, q_reg, o_acc, m_run, l_run, score_abs_max
                    );
                }
            }
        }

        threadgroup float sm_m[NSG];
        threadgroup float sm_l[NSG];
        threadgroup float sm_o[NSG * 32];
        #pragma unroll
        for (int g = 0; g < G_TG; ++g) {
            float m_glob;
            float l_glob;
            float weights[NSG];
            basalt_fp8s_reduce_ml<NSG>(sg, lane, m_run[g], l_run[g], score_abs_max[g], sm_m, sm_l, m_glob, l_glob, weights);
            const size_t part_idx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
            if (sg == 0 && lane == 0) {
                part_m[part_idx] = m_glob;
                part_l[part_idx] = l_glob;
            }
            const size_t po_base = part_idx * size_t(D);
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                sm_o[sg * 32 + lane] = o_acc[g][c];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    const int d = c * 32 + lane;
                    if (d < D) {
                        float sum_o = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < NSG; ++s) {
                            sum_o = fma(sm_o[s * 32 + lane], weights[s], sum_o);
                        }
                        part_o[po_base + size_t(d)] = sum_o;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        """

    static let pass2Source = """
        const int lane = int(thread_index_in_simdgroup);
        const int h = int(threadgroup_position_in_grid.y);
        const int b = int(threadgroup_position_in_grid.z);
        const int B = int(shapes[0]);
        const int H = int(shapes[1]);
        const int HKV = int(shapes[2]);
        const int D = int(shapes[3]);
        const int NS = int(shapes[6]);
        const int TL = int(shapes[7]);
        if (b >= B || h >= H) { return; }

        const size_t q_base = (size_t(b) * size_t(H) + size_t(h)) * size_t(D);
        const size_t part_head = (size_t(b) * size_t(H) + size_t(h)) * size_t(NS);
        float m_run = kBasaltFP8SNegMax;
        uint score_abs_max = 0u;
        bool any_nan = false;
        for (int s = 0; s < NS; ++s) {
            const float ms = part_m[part_head + size_t(s)];
            const float ls = part_l[part_head + size_t(s)];
            if (basalt_fp8s_is_nan(ms) || basalt_fp8s_is_nan(ls) || as_type<uint>(ms) == 0x7F800000u) {
                any_nan = true;
            } else {
                m_run = metal::max(m_run, ms);
            }
        }
        float l_run = 0.0f;
        float o_acc[CHUNKS];
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) { o_acc[c] = 0.0f; }
        if (any_nan) {
            m_run = NAN;
            l_run = NAN;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) { o_acc[c] = NAN; }
        } else {
            for (int s = 0; s < NS; ++s) {
                const float ms = part_m[part_head + size_t(s)];
                const float ls = part_l[part_head + size_t(s)];
                const float w = metal::fast::exp(ms - m_run);
                l_run = fma(ls, w, l_run);
                const size_t po_base = (part_head + size_t(s)) * size_t(D);
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const int d = c * 32 + lane;
                    if (d < D) { o_acc[c] = fma(part_o[po_base + size_t(d)], w, o_acc[c]); }
                }
            }
        }

        if (HAS_TAIL && TL > 0) {
            const float attn_scale = float(params[0]);
            const int kv_head = h / (H / HKV);
            float q_reg[CHUNKS];
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                q_reg[c] = (d < D) ? (float(q_in[q_base + size_t(d)]) * attn_scale) : 0.0f;
            }
            const size_t t_base_head = (size_t(b) * size_t(HKV) + size_t(kv_head)) * size_t(TL) * size_t(D);
            for (int t = 0; t < TL; ++t) {
                const size_t row_base = t_base_head + size_t(t) * size_t(D);
                float dot_part = 0.0f;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const int d = c * 32 + lane;
                    if (d < D) { dot_part = fma(q_reg[c], float(tail_k[row_base + size_t(d)]), dot_part); }
                }
                const float score = simd_sum(dot_part);
                score_abs_max = metal::max(score_abs_max, as_type<uint>(score) & 0x7FFFFFFFu);
                const float m_new = metal::max(m_run, score);
                const float alpha = metal::fast::exp(m_run - m_new);
                const float beta = metal::fast::exp(score - m_new);
                l_run = fma(l_run, alpha, beta);
                m_run = m_new;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const int d = c * 32 + lane;
                    if (d < D) { o_acc[c] = fma(beta, float(tail_v[row_base + size_t(d)]), o_acc[c] * alpha); }
                }
            }
        }

        const bool out_nan = any_nan
            || score_abs_max > 0x7F800000u
            || as_type<uint>(m_run) == 0x7F800000u
            || basalt_fp8s_is_nan(m_run)
            || basalt_fp8s_is_nan(l_run);
        const bool out_ok = !out_nan && l_run > 0.0f && as_type<uint>(l_run) < 0x7F800000u;
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + lane;
            if (d < D) {
                const float val = out_nan
                    ? NAN
                    : (out_ok ? metal::precise::divide(o_acc[c], l_run)
                              : (basalt_fp8s_is_nan(o_acc[c]) ? NAN : 0.0f));
                out[q_base + size_t(d)] = static_cast<T>(val);
            }
        }
        """
}
