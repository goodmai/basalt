import MLX

enum FP8PagedSplitKVMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        inline bool basalt_fp8s_is_nan(float v) {
            const uint bits = as_type<uint>(v);
            return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
        }

        inline float basalt_fp8s_decode(uchar bits, bool is_e5m2) {
            if (is_e5m2) {
                return float(as_type<half>(ushort(ushort(bits) << 8)));
            }
            const ushort s = ushort(bits & 0x80u) << 8;
            const uint em = uint(bits & 0x7Fu);
            if (em < 8u) {
                const float mag = float(em) * (1.0f / 512.0f);
                return (s != 0u) ? -mag : mag;
            }
            if (em == 0x7Fu) {
                return as_type<float>(0x7FC00000u);
            }
            return float(as_type<half>(ushort(s | ushort((em + 0x40u) << 7))));
        }

        inline float4 basalt_fp8s_decode4(uchar4 v, bool is_e5m2) {
            return float4(
                basalt_fp8s_decode(v.x, is_e5m2),
                basalt_fp8s_decode(v.y, is_e5m2),
                basalt_fp8s_decode(v.z, is_e5m2),
                basalt_fp8s_decode(v.w, is_e5m2)
            );
        }

        template <int CHUNKS, int G_TG, typename KP, typename VP>
        inline void basalt_fp8s_attend_vec4(
            KP k_row,
            VP v_row,
            float k_sc,
            float v_sc,
            float attn_scale,
            int g_cnt,
            int lane,
            bool is_e5m2,
            const thread float4 q_reg[G_TG][CHUNKS],
            thread float4 o_acc[G_TG][CHUNKS],
            thread float m_run[G_TG],
            thread float l_run[G_TG]
        ) {
            float4 kv[CHUNKS];
            const device uchar4* k4 = (const device uchar4*)k_row;
            for (int c = 0; c < CHUNKS; ++c) {
                kv[c] = basalt_fp8s_decode4(k4[c * 32 + lane], is_e5m2);
            }
            float alpha[G_TG];
            float beta_v[G_TG];
            const float k_factor = k_sc * attn_scale;
            for (int g = 0; g < g_cnt; ++g) {
                float dot_part = 0.0f;
                for (int c = 0; c < CHUNKS; ++c) {
                    dot_part += dot(q_reg[g][c], kv[c]);
                }
                const float score = simd_sum(dot_part) * k_factor;
                const bool bad = basalt_fp8s_is_nan(m_run[g]) || basalt_fp8s_is_nan(score);
                const float m_new = bad ? NAN : metal::max(m_run[g], score);
                const bool active = bad || (m_new != -INFINITY);
                const float a = bad ? NAN : ((m_run[g] != -INFINITY && active) ? metal::exp(m_run[g] - m_new) : 0.0f);
                const float b = bad ? NAN : ((active && score != -INFINITY) ? metal::exp(score - m_new) : 0.0f);
                l_run[g] = fma(l_run[g], a, b);
                m_run[g] = m_new;
                alpha[g] = a;
                beta_v[g] = b * v_sc;
            }
            const device uchar4* v4 = (const device uchar4*)v_row;
            for (int c = 0; c < CHUNKS; ++c) {
                const float4 vv = basalt_fp8s_decode4(v4[c * 32 + lane], is_e5m2);
                for (int g = 0; g < g_cnt; ++g) {
                    o_acc[g][c] = fma(float4(beta_v[g]), vv, o_acc[g][c] * alpha[g]);
                }
            }
        }

        template <int CHUNKS, int G_TG, typename KP, typename VP>
        inline void basalt_fp8s_attend_scalar(
            KP k_row,
            VP v_row,
            float k_sc,
            float v_sc,
            float attn_scale,
            int D,
            int g_cnt,
            int lane,
            bool is_e5m2,
            const thread float q_reg[G_TG][CHUNKS],
            thread float o_acc[G_TG][CHUNKS],
            thread float m_run[G_TG],
            thread float l_run[G_TG]
        ) {
            float kv[CHUNKS];
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                kv[c] = (d < D) ? basalt_fp8s_decode(k_row[d], is_e5m2) : 0.0f;
            }
            float alpha[G_TG];
            float beta_v[G_TG];
            const float k_factor = k_sc * attn_scale;
            for (int g = 0; g < g_cnt; ++g) {
                float dot_part = 0.0f;
                for (int c = 0; c < CHUNKS; ++c) {
                    dot_part = fma(q_reg[g][c], kv[c], dot_part);
                }
                const float score = simd_sum(dot_part) * k_factor;
                const bool bad = basalt_fp8s_is_nan(m_run[g]) || basalt_fp8s_is_nan(score);
                const float m_new = bad ? NAN : metal::max(m_run[g], score);
                const bool active = bad || (m_new != -INFINITY);
                const float a = bad ? NAN : ((m_run[g] != -INFINITY && active) ? metal::exp(m_run[g] - m_new) : 0.0f);
                const float b = bad ? NAN : ((active && score != -INFINITY) ? metal::exp(score - m_new) : 0.0f);
                l_run[g] = fma(l_run[g], a, b);
                m_run[g] = m_new;
                alpha[g] = a;
                beta_v[g] = b * v_sc;
            }
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                const float vv = (d < D) ? basalt_fp8s_decode(v_row[d], is_e5m2) : 0.0f;
                for (int g = 0; g < g_cnt; ++g) {
                    if (d < D) { o_acc[g][c] = fma(beta_v[g], vv, o_acc[g][c] * alpha[g]); }
                }
            }
        }
        """

    static let pass1Vec4Source = """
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
        const int sub_groups = (gqa + G_TG - 1) / G_TG;
        const int kv_head = grp / sub_groups;
        const int sub = grp - kv_head * sub_groups;
        const int h_start = kv_head * gqa + sub * G_TG;
        const int h_end = min(h_start + G_TG, (kv_head + 1) * gqa);
        const int g_cnt = h_end - h_start;
        const int b = bsp / NS;
        const int sp = bsp - b * NS;
        if (b >= B || kv_head >= HKV || g_cnt <= 0 || sp >= NS) { return; }

        const int raw_len = int(seq_lens[b]);
        const size_t max_pos = size_t(MB) * size_t(BS);
        const size_t seq_len = (raw_len > 0) ? ((size_t(raw_len) < max_pos) ? size_t(raw_len) : max_pos) : 0;
        const size_t uBS = size_t(BS);
        const size_t num_logical = (seq_len + uBS - 1) / uBS;
        const size_t lb_start = (num_logical * size_t(sp)) / size_t(NS);
        const size_t lb_end = (num_logical * size_t(sp + 1)) / size_t(NS);
        if (seq_len == 0 || lb_start >= lb_end) {
            if (sg == 0) {
                for (int g = 0; g < g_cnt; ++g) {
                    const size_t part_idx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
                    if (lane == 0) {
                        part_m[part_idx] = -INFINITY;
                        part_l[part_idx] = 0.0f;
                    }
                    const size_t po_base = part_idx * size_t(D);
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
        for (int g = 0; g < g_cnt; ++g) {
            const size_t q_base = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(D);
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = (c * 32 + lane) * 4;
                q_reg[g][c] = float4(
                    float(q_in[q_base + size_t(d)]),
                    float(q_in[q_base + size_t(d + 1)]),
                    float(q_in[q_base + size_t(d + 2)]),
                    float(q_in[q_base + size_t(d + 3)])
                );
                o_acc[g][c] = float4(0.0f);
            }
            m_run[g] = -INFINITY;
            l_run[g] = 0.0f;
        }

        const size_t bt_base = size_t(b) * size_t(MB);
        const size_t stride_tok = size_t(HKV);
        const size_t uD = size_t(D);
        if (uBS >= size_t(NSG)) {
            for (size_t lb = lb_start; lb < lb_end; ++lb) {
                const int pb = int(block_tables[bt_base + lb]);
                if (pb < 0 || pb >= num_blocks) { continue; }
                const size_t rem = seq_len - lb * uBS;
                const size_t valid = (rem < uBS) ? rem : uBS;
                const size_t pb_base = size_t(pb) * uBS;
                for (size_t off = size_t(sg); off < valid; off += size_t(NSG)) {
                    const size_t sc_idx = (pb_base + off) * stride_tok + size_t(kv_head);
                    const size_t kv_base = sc_idx * uD;
                    basalt_fp8s_attend_vec4<CHUNKS, G_TG>(
                        k_pool + kv_base, v_pool + kv_base,
                        float(k_scales[sc_idx]), float(v_scales[sc_idx]),
                        attn_scale, g_cnt, lane, IS_E5M2, q_reg, o_acc, m_run, l_run
                    );
                }
            }
        } else {
            for (size_t lb = lb_start + size_t(sg); lb < lb_end; lb += size_t(NSG)) {
                const int pb = int(block_tables[bt_base + lb]);
                if (pb < 0 || pb >= num_blocks) { continue; }
                const size_t rem = seq_len - lb * uBS;
                const size_t valid = (rem < uBS) ? rem : uBS;
                const size_t pb_base = size_t(pb) * uBS;
                for (size_t off = 0; off < valid; ++off) {
                    const size_t sc_idx = (pb_base + off) * stride_tok + size_t(kv_head);
                    const size_t kv_base = sc_idx * uD;
                    basalt_fp8s_attend_vec4<CHUNKS, G_TG>(
                        k_pool + kv_base, v_pool + kv_base,
                        float(k_scales[sc_idx]), float(v_scales[sc_idx]),
                        attn_scale, g_cnt, lane, IS_E5M2, q_reg, o_acc, m_run, l_run
                    );
                }
            }
        }

        threadgroup float sm_m[NSG];
        threadgroup float sm_l[NSG];
        threadgroup float4 sm_o[NSG * 32];
        for (int g = 0; g < g_cnt; ++g) {
            if (lane == 0) {
                sm_m[sg] = m_run[g];
                sm_l[sg] = l_run[g];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float m_glob = -INFINITY;
            bool any_nan = false;
            for (int s = 0; s < NSG; ++s) {
                const float ms = sm_m[s];
                const float ls = sm_l[s];
                if (basalt_fp8s_is_nan(ms) || basalt_fp8s_is_nan(ls)) {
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
                    const float w = (sm_m[s] != -INFINITY && m_glob != -INFINITY) ? metal::exp(sm_m[s] - m_glob) : 0.0f;
                    weights[s] = w;
                    l_glob = fma(sm_l[s], w, l_glob);
                }
            }
            const size_t part_idx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
            if (sg == 0 && lane == 0) {
                part_m[part_idx] = m_glob;
                part_l[part_idx] = l_glob;
            }
            const size_t po_base = part_idx * size_t(D);
            for (int c = 0; c < CHUNKS; ++c) {
                sm_o[sg * 32 + lane] = o_acc[g][c];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    float4 sum_o = float4(0.0f);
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

    static let pass1ScalarSource = """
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
        const int sub_groups = (gqa + G_TG - 1) / G_TG;
        const int kv_head = grp / sub_groups;
        const int sub = grp - kv_head * sub_groups;
        const int h_start = kv_head * gqa + sub * G_TG;
        const int h_end = min(h_start + G_TG, (kv_head + 1) * gqa);
        const int g_cnt = h_end - h_start;
        const int b = bsp / NS;
        const int sp = bsp - b * NS;
        if (b >= B || kv_head >= HKV || g_cnt <= 0 || sp >= NS) { return; }

        const int raw_len = int(seq_lens[b]);
        const size_t max_pos = size_t(MB) * size_t(BS);
        const size_t seq_len = (raw_len > 0) ? ((size_t(raw_len) < max_pos) ? size_t(raw_len) : max_pos) : 0;
        const size_t uBS = size_t(BS);
        const size_t num_logical = (seq_len + uBS - 1) / uBS;
        const size_t lb_start = (num_logical * size_t(sp)) / size_t(NS);
        const size_t lb_end = (num_logical * size_t(sp + 1)) / size_t(NS);
        if (seq_len == 0 || lb_start >= lb_end) {
            if (sg == 0) {
                for (int g = 0; g < g_cnt; ++g) {
                    const size_t part_idx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
                    if (lane == 0) {
                        part_m[part_idx] = -INFINITY;
                        part_l[part_idx] = 0.0f;
                    }
                    const size_t po_base = part_idx * size_t(D);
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
        for (int g = 0; g < g_cnt; ++g) {
            const size_t q_base = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(D);
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                q_reg[g][c] = (d < D) ? float(q_in[q_base + size_t(d)]) : 0.0f;
                o_acc[g][c] = 0.0f;
            }
            m_run[g] = -INFINITY;
            l_run[g] = 0.0f;
        }

        const size_t bt_base = size_t(b) * size_t(MB);
        const size_t stride_tok = size_t(HKV);
        const size_t uD = size_t(D);
        if (uBS >= size_t(NSG)) {
            for (size_t lb = lb_start; lb < lb_end; ++lb) {
                const int pb = int(block_tables[bt_base + lb]);
                if (pb < 0 || pb >= num_blocks) { continue; }
                const size_t rem = seq_len - lb * uBS;
                const size_t valid = (rem < uBS) ? rem : uBS;
                const size_t pb_base = size_t(pb) * uBS;
                for (size_t off = size_t(sg); off < valid; off += size_t(NSG)) {
                    const size_t sc_idx = (pb_base + off) * stride_tok + size_t(kv_head);
                    const size_t kv_base = sc_idx * uD;
                    basalt_fp8s_attend_scalar<CHUNKS, G_TG>(
                        k_pool + kv_base, v_pool + kv_base,
                        float(k_scales[sc_idx]), float(v_scales[sc_idx]),
                        attn_scale, D, g_cnt, lane, IS_E5M2, q_reg, o_acc, m_run, l_run
                    );
                }
            }
        } else {
            for (size_t lb = lb_start + size_t(sg); lb < lb_end; lb += size_t(NSG)) {
                const int pb = int(block_tables[bt_base + lb]);
                if (pb < 0 || pb >= num_blocks) { continue; }
                const size_t rem = seq_len - lb * uBS;
                const size_t valid = (rem < uBS) ? rem : uBS;
                const size_t pb_base = size_t(pb) * uBS;
                for (size_t off = 0; off < valid; ++off) {
                    const size_t sc_idx = (pb_base + off) * stride_tok + size_t(kv_head);
                    const size_t kv_base = sc_idx * uD;
                    basalt_fp8s_attend_scalar<CHUNKS, G_TG>(
                        k_pool + kv_base, v_pool + kv_base,
                        float(k_scales[sc_idx]), float(v_scales[sc_idx]),
                        attn_scale, D, g_cnt, lane, IS_E5M2, q_reg, o_acc, m_run, l_run
                    );
                }
            }
        }

        threadgroup float sm_m[NSG];
        threadgroup float sm_l[NSG];
        threadgroup float sm_o[NSG * 32];
        for (int g = 0; g < g_cnt; ++g) {
            if (lane == 0) {
                sm_m[sg] = m_run[g];
                sm_l[sg] = l_run[g];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float m_glob = -INFINITY;
            bool any_nan = false;
            for (int s = 0; s < NSG; ++s) {
                const float ms = sm_m[s];
                const float ls = sm_l[s];
                if (basalt_fp8s_is_nan(ms) || basalt_fp8s_is_nan(ls)) {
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
                    const float w = (sm_m[s] != -INFINITY && m_glob != -INFINITY) ? metal::exp(sm_m[s] - m_glob) : 0.0f;
                    weights[s] = w;
                    l_glob = fma(sm_l[s], w, l_glob);
                }
            }
            const size_t part_idx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
            if (sg == 0 && lane == 0) {
                part_m[part_idx] = m_glob;
                part_l[part_idx] = l_glob;
            }
            const size_t po_base = part_idx * size_t(D);
            for (int c = 0; c < CHUNKS; ++c) {
                sm_o[sg * 32 + lane] = o_acc[g][c];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    const int d = c * 32 + lane;
                    if (d < D) {
                        float sum_o = 0.0f;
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
        float m_run = -INFINITY;
        bool any_nan = false;
        for (int s = 0; s < NS; ++s) {
            const float ms = part_m[part_head + size_t(s)];
            const float ls = part_l[part_head + size_t(s)];
            if (basalt_fp8s_is_nan(ms) || basalt_fp8s_is_nan(ls)) {
                any_nan = true;
            } else if (ms > m_run) {
                m_run = ms;
            }
        }
        float l_run = 0.0f;
        float o_acc[CHUNKS];
        for (int c = 0; c < CHUNKS; ++c) { o_acc[c] = 0.0f; }
        if (any_nan) {
            m_run = NAN;
            l_run = NAN;
            for (int c = 0; c < CHUNKS; ++c) { o_acc[c] = NAN; }
        } else {
            for (int s = 0; s < NS; ++s) {
                const float ms = part_m[part_head + size_t(s)];
                const float ls = part_l[part_head + size_t(s)];
                const float w = (ms != -INFINITY && m_run != -INFINITY) ? metal::exp(ms - m_run) : 0.0f;
                l_run = fma(ls, w, l_run);
                const size_t po_base = (part_head + size_t(s)) * size_t(D);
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
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                q_reg[c] = (d < D) ? float(q_in[q_base + size_t(d)]) : 0.0f;
            }
            const size_t t_base_head = (size_t(b) * size_t(HKV) + size_t(kv_head)) * size_t(TL) * size_t(D);
            for (int t = 0; t < TL; ++t) {
                const size_t row_base = t_base_head + size_t(t) * size_t(D);
                float dot_part = 0.0f;
                for (int c = 0; c < CHUNKS; ++c) {
                    const int d = c * 32 + lane;
                    if (d < D) { dot_part = fma(q_reg[c], float(tail_k[row_base + size_t(d)]), dot_part); }
                }
                const float score = simd_sum(dot_part) * attn_scale;
                const bool bad = basalt_fp8s_is_nan(m_run) || basalt_fp8s_is_nan(score);
                const float m_new = bad ? NAN : metal::max(m_run, score);
                const bool active = bad || (m_new != -INFINITY);
                const float alpha = bad ? NAN : ((m_run != -INFINITY && active) ? metal::exp(m_run - m_new) : 0.0f);
                const float beta = bad ? NAN : ((active && score != -INFINITY) ? metal::exp(score - m_new) : 0.0f);
                l_run = fma(l_run, alpha, beta);
                m_run = m_new;
                for (int c = 0; c < CHUNKS; ++c) {
                    const int d = c * 32 + lane;
                    if (d < D) { o_acc[c] = fma(beta, float(tail_v[row_base + size_t(d)]), o_acc[c] * alpha); }
                }
            }
        }

        const bool out_nan = basalt_fp8s_is_nan(m_run) || basalt_fp8s_is_nan(l_run);
        const bool out_ok = !out_nan && l_run > 0.0f && m_run != -INFINITY;
        for (int c = 0; c < CHUNKS; ++c) {
            const int d = c * 32 + lane;
            if (d < D) {
                const float val = out_nan ? NAN : (out_ok ? metal::precise::divide(o_acc[c], l_run) : 0.0f);
                out[q_base + size_t(d)] = static_cast<T>(val);
            }
        }
        """
}
