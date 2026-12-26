import MLX

enum BasaltMLADecodeMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        inline bool basalt_mla_is_nan(float v) {
            const uint bits = as_type<uint>(v);
            return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
        }

        template <typename P>
        inline float4 basalt_mla_load4(P ptr, int64_t row, int idx, int64_t s3) {
            if (s3 == 1) {
                const int64_t base = row + int64_t(idx);
                return float4(float(ptr[base]), float(ptr[base + 1]), float(ptr[base + 2]), float(ptr[base + 3]));
            }
            const int64_t base = row + int64_t(idx) * s3;
            return float4(float(ptr[base]), float(ptr[base + s3]), float(ptr[base + 2 * s3]), float(ptr[base + 3 * s3]));
        }
        """

    private static let vec4Setup = """
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int grp = int(threadgroup_position_in_grid.y);
        const int B = int(meta[0]);
        const int H = int(meta[1]);
        const int64_t K = int64_t(meta[2]);
        const int Dk = int(meta[3]);
        const int Dr = int(meta[4]);
        const int NS = int(meta[5]);
        const int h_start = grp * G_TG;
        const int h_end = min(h_start + G_TG, H);
        const int g_cnt = h_end - h_start;
        """

    private static let vec4Body = """
        const float sc = float(params[0]);
        const int64_t q_l_s0 = q_abs_strides[0], q_l_s1 = q_abs_strides[1], q_l_s3 = q_abs_strides[3];
        const int64_t q_r_s0 = q_pe_strides[0], q_r_s1 = q_pe_strides[1], q_r_s3 = q_pe_strides[3];
        const int64_t k_l_b = int64_t(b) * latent_strides[0], k_l_s2 = latent_strides[2], k_l_s3 = latent_strides[3];
        const int64_t k_r_b = int64_t(b) * pe_strides[0], k_r_s2 = pe_strides[2], k_r_s3 = pe_strides[3];

        float4 q_l[G_TG][CHUNKS_L];
        float4 q_r[G_TG][CHUNKS_R];
        float4 acc[G_TG][CHUNKS_L];
        float m_val[G_TG];
        float l_sum[G_TG];
        for (int g = 0; g < g_cnt; ++g) {
            const int64_t ql_row = int64_t(b) * q_l_s0 + int64_t(h_start + g) * q_l_s1;
            const int64_t qr_row = int64_t(b) * q_r_s0 + int64_t(h_start + g) * q_r_s1;
            for (int c = 0; c < CHUNKS_L; ++c) {
                q_l[g][c] = basalt_mla_load4(q_abs, ql_row, (c * 32 + lane) * 4, q_l_s3);
                acc[g][c] = float4(0.0f);
            }
            for (int c = 0; c < CHUNKS_R; ++c) {
                const int d = (c * 32 + lane) * 4;
                q_r[g][c] = (d < Dr) ? basalt_mla_load4(q_pe, qr_row, d, q_r_s3) : float4(0.0f);
            }
            m_val[g] = -INFINITY;
            l_sum[g] = 0.0f;
        }

        const int64_t span = k_end - k_start;
        const int64_t t_start = k_start + (span * int64_t(sg)) / int64_t(NSG);
        const int64_t t_end = k_start + (span * int64_t(sg + 1)) / int64_t(NSG);
        for (int64_t t = t_start; t < t_end; ++t) {
            const int64_t kl_row = k_l_b + t * k_l_s2;
            const int64_t kr_row = k_r_b + t * k_r_s2;
            float4 lv[CHUNKS_L];
            for (int c = 0; c < CHUNKS_L; ++c) {
                lv[c] = basalt_mla_load4(latent, kl_row, (c * 32 + lane) * 4, k_l_s3);
            }
            float4 rv[CHUNKS_R];
            for (int c = 0; c < CHUNKS_R; ++c) {
                const int d = (c * 32 + lane) * 4;
                rv[c] = (d < Dr) ? basalt_mla_load4(pe, kr_row, d, k_r_s3) : float4(0.0f);
            }
            for (int g = 0; g < g_cnt; ++g) {
                float s = 0.0f;
                for (int c = 0; c < CHUNKS_L; ++c) { s += dot(q_l[g][c], lv[c]); }
                for (int c = 0; c < CHUNKS_R; ++c) { s += dot(q_r[g][c], rv[c]); }
                const float score = simd_sum(s) * sc;
                const bool bad = basalt_mla_is_nan(m_val[g]) || basalt_mla_is_nan(score);
                const float m_new = bad ? NAN : metal::max(m_val[g], score);
                const bool active = bad || (m_new != -INFINITY);
                const float alpha = bad ? NAN : ((m_val[g] != -INFINITY && active) ? metal::exp(m_val[g] - m_new) : 0.0f);
                const float beta = bad ? NAN : ((active && score != -INFINITY) ? metal::exp(score - m_new) : 0.0f);
                l_sum[g] = fma(l_sum[g], alpha, beta);
                m_val[g] = m_new;
                for (int c = 0; c < CHUNKS_L; ++c) {
                    acc[g][c] = fma(float4(beta), lv[c], acc[g][c] * alpha);
                }
            }
        }
        """

    private static let vec4MergeHeader = """
        threadgroup float sm_m[NSG];
        threadgroup float sm_l[NSG];
        threadgroup float4 sm_o[NSG * 32];
        for (int g = 0; g < g_cnt; ++g) {
            float m_glob = m_val[g];
            float l_glob = l_sum[g];
            float weights[NSG];
            bool any_nan = basalt_mla_is_nan(m_glob) || basalt_mla_is_nan(l_glob);
            if (NSG > 1) {
                if (lane == 0) { sm_m[sg] = m_val[g]; sm_l[sg] = l_sum[g]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                m_glob = -INFINITY;
                any_nan = false;
                for (int s = 0; s < NSG; ++s) {
                    const float ms = sm_m[s], ls = sm_l[s];
                    if (basalt_mla_is_nan(ms) || basalt_mla_is_nan(ls)) { any_nan = true; }
                    else if (ms > m_glob) { m_glob = ms; }
                }
                l_glob = 0.0f;
                if (any_nan) {
                    m_glob = NAN; l_glob = NAN;
                    for (int s = 0; s < NSG; ++s) { weights[s] = NAN; }
                } else {
                    for (int s = 0; s < NSG; ++s) {
                        const float w = (sm_m[s] != -INFINITY && m_glob != -INFINITY) ? metal::exp(sm_m[s] - m_glob) : 0.0f;
                        weights[s] = w;
                        l_glob = fma(sm_l[s], w, l_glob);
                    }
                }
            }
        """

    static let singleVec4Source = vec4Setup + """
        const int b = int(threadgroup_position_in_grid.z);
        if (b >= B || g_cnt <= 0) { return; }
        const int64_t k_start = 0;
        const int64_t k_end = K;
        """ + vec4Body + vec4MergeHeader + """
            const float inv_l = any_nan ? NAN : ((l_glob > 0.0f && m_glob != -INFINITY) ? metal::precise::divide(1.0f, l_glob) : 0.0f);
            const size_t out_base = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(Dk);
            for (int c = 0; c < CHUNKS_L; ++c) {
                float4 final_v = acc[g][c];
                if (NSG > 1) {
                    sm_o[sg * 32 + lane] = final_v;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float4 sum_o = float4(0.0f);
                        for (int s = 0; s < NSG; ++s) { sum_o = fma(sm_o[s * 32 + lane], float4(weights[s]), sum_o); }
                        final_v = sum_o;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (sg == 0) {
                    const float4 scaled = final_v * inv_l;
                    const size_t d = out_base + size_t((c * 32 + lane) * 4);
                    out[d] = static_cast<InT>(scaled.x);
                    out[d + 1] = static_cast<InT>(scaled.y);
                    out[d + 2] = static_cast<InT>(scaled.z);
                    out[d + 3] = static_cast<InT>(scaled.w);
                }
            }
        }
        """

    static let splitP1Vec4Source = vec4Setup + """
        const int bsp = int(threadgroup_position_in_grid.z);
        const int b = bsp / NS;
        const int sp = bsp - b * NS;
        if (b >= B || g_cnt <= 0 || sp >= NS) { return; }
        const int64_t chunk = (K + int64_t(NS) - 1) / int64_t(NS);
        const int64_t k_start = min(int64_t(sp) * chunk, K);
        const int64_t k_end = min(k_start + chunk, K);
        if (k_start >= k_end) {
            if (sg == 0) {
                for (int g = 0; g < g_cnt; ++g) {
                    const size_t pidx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
                    if (lane == 0) { part_m[pidx] = -INFINITY; part_l[pidx] = 0.0f; }
                    const size_t po_base = pidx * size_t(Dk);
                    for (int c = 0; c < CHUNKS_L; ++c) {
                        const size_t d = po_base + size_t((c * 32 + lane) * 4);
                        part_o[d] = 0.0f; part_o[d + 1] = 0.0f; part_o[d + 2] = 0.0f; part_o[d + 3] = 0.0f;
                    }
                }
            }
            return;
        }
        """ + vec4Body + vec4MergeHeader + """
            const size_t pidx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
            if (sg == 0 && lane == 0) { part_m[pidx] = m_glob; part_l[pidx] = l_glob; }
            const size_t po_base = pidx * size_t(Dk);
            for (int c = 0; c < CHUNKS_L; ++c) {
                float4 final_v = acc[g][c];
                if (NSG > 1) {
                    sm_o[sg * 32 + lane] = final_v;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float4 sum_o = float4(0.0f);
                        for (int s = 0; s < NSG; ++s) { sum_o = fma(sm_o[s * 32 + lane], float4(weights[s]), sum_o); }
                        final_v = sum_o;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (sg == 0) {
                    const size_t d = po_base + size_t((c * 32 + lane) * 4);
                    part_o[d] = final_v.x; part_o[d + 1] = final_v.y; part_o[d + 2] = final_v.z; part_o[d + 3] = final_v.w;
                }
            }
        }
        """

    private static let scalarBody = """
        const float sc = float(params[0]);
        const int64_t q_l_s0 = q_abs_strides[0], q_l_s1 = q_abs_strides[1], q_l_s3 = q_abs_strides[3];
        const int64_t q_r_s0 = q_pe_strides[0], q_r_s1 = q_pe_strides[1], q_r_s3 = q_pe_strides[3];
        const int64_t k_l_b = int64_t(b) * latent_strides[0], k_l_s2 = latent_strides[2], k_l_s3 = latent_strides[3];
        const int64_t k_r_b = int64_t(b) * pe_strides[0], k_r_s2 = pe_strides[2], k_r_s3 = pe_strides[3];

        float q_l[G_TG][CHUNKS_L];
        float q_r[G_TG][CHUNKS_R];
        float acc[G_TG][CHUNKS_L];
        float m_val[G_TG];
        float l_sum[G_TG];
        for (int g = 0; g < g_cnt; ++g) {
            const int64_t ql_row = int64_t(b) * q_l_s0 + int64_t(h_start + g) * q_l_s1;
            const int64_t qr_row = int64_t(b) * q_r_s0 + int64_t(h_start + g) * q_r_s1;
            for (int c = 0; c < CHUNKS_L; ++c) {
                const int d = c * 32 + lane;
                q_l[g][c] = (d < Dk) ? float(q_abs[ql_row + int64_t(d) * q_l_s3]) : 0.0f;
                acc[g][c] = 0.0f;
            }
            for (int c = 0; c < CHUNKS_R; ++c) {
                const int d = c * 32 + lane;
                q_r[g][c] = (d < Dr) ? float(q_pe[qr_row + int64_t(d) * q_r_s3]) : 0.0f;
            }
            m_val[g] = -INFINITY;
            l_sum[g] = 0.0f;
        }

        const int64_t span = k_end - k_start;
        const int64_t t_start = k_start + (span * int64_t(sg)) / int64_t(NSG);
        const int64_t t_end = k_start + (span * int64_t(sg + 1)) / int64_t(NSG);
        for (int64_t t = t_start; t < t_end; ++t) {
            const int64_t kl_row = k_l_b + t * k_l_s2;
            const int64_t kr_row = k_r_b + t * k_r_s2;
            float lv[CHUNKS_L];
            for (int c = 0; c < CHUNKS_L; ++c) {
                const int d = c * 32 + lane;
                lv[c] = (d < Dk) ? float(latent[kl_row + int64_t(d) * k_l_s3]) : 0.0f;
            }
            float rv[CHUNKS_R];
            for (int c = 0; c < CHUNKS_R; ++c) {
                const int d = c * 32 + lane;
                rv[c] = (d < Dr) ? float(pe[kr_row + int64_t(d) * k_r_s3]) : 0.0f;
            }
            for (int g = 0; g < g_cnt; ++g) {
                float s = 0.0f;
                for (int c = 0; c < CHUNKS_L; ++c) { s = fma(q_l[g][c], lv[c], s); }
                for (int c = 0; c < CHUNKS_R; ++c) { s = fma(q_r[g][c], rv[c], s); }
                const float score = simd_sum(s) * sc;
                const bool bad = basalt_mla_is_nan(m_val[g]) || basalt_mla_is_nan(score);
                const float m_new = bad ? NAN : metal::max(m_val[g], score);
                const bool active = bad || (m_new != -INFINITY);
                const float alpha = bad ? NAN : ((m_val[g] != -INFINITY && active) ? metal::exp(m_val[g] - m_new) : 0.0f);
                const float beta = bad ? NAN : ((active && score != -INFINITY) ? metal::exp(score - m_new) : 0.0f);
                l_sum[g] = fma(l_sum[g], alpha, beta);
                m_val[g] = m_new;
                for (int c = 0; c < CHUNKS_L; ++c) {
                    acc[g][c] = fma(beta, lv[c], acc[g][c] * alpha);
                }
            }
        }
        """

    private static let scalarMergeHeader = """
        threadgroup float sm_m[NSG];
        threadgroup float sm_l[NSG];
        threadgroup float sm_o[NSG * 32];
        for (int g = 0; g < g_cnt; ++g) {
            float m_glob = m_val[g];
            float l_glob = l_sum[g];
            float weights[NSG];
            bool any_nan = basalt_mla_is_nan(m_glob) || basalt_mla_is_nan(l_glob);
            if (NSG > 1) {
                if (lane == 0) { sm_m[sg] = m_val[g]; sm_l[sg] = l_sum[g]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                m_glob = -INFINITY;
                any_nan = false;
                for (int s = 0; s < NSG; ++s) {
                    const float ms = sm_m[s], ls = sm_l[s];
                    if (basalt_mla_is_nan(ms) || basalt_mla_is_nan(ls)) { any_nan = true; }
                    else if (ms > m_glob) { m_glob = ms; }
                }
                l_glob = 0.0f;
                if (any_nan) {
                    m_glob = NAN; l_glob = NAN;
                    for (int s = 0; s < NSG; ++s) { weights[s] = NAN; }
                } else {
                    for (int s = 0; s < NSG; ++s) {
                        const float w = (sm_m[s] != -INFINITY && m_glob != -INFINITY) ? metal::exp(sm_m[s] - m_glob) : 0.0f;
                        weights[s] = w;
                        l_glob = fma(sm_l[s], w, l_glob);
                    }
                }
            }
        """

    static let singleScalarSource = vec4Setup + """
        const int b = int(threadgroup_position_in_grid.z);
        if (b >= B || g_cnt <= 0) { return; }
        const int64_t k_start = 0;
        const int64_t k_end = K;
        """ + scalarBody + scalarMergeHeader + """
            const float inv_l = any_nan ? NAN : ((l_glob > 0.0f && m_glob != -INFINITY) ? metal::precise::divide(1.0f, l_glob) : 0.0f);
            const size_t out_base = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(Dk);
            for (int c = 0; c < CHUNKS_L; ++c) {
                float final_v = acc[g][c];
                if (NSG > 1) {
                    sm_o[sg * 32 + lane] = final_v;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float sum_o = 0.0f;
                        for (int s = 0; s < NSG; ++s) { sum_o = fma(sm_o[s * 32 + lane], weights[s], sum_o); }
                        final_v = sum_o;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (sg == 0) {
                    const int d = c * 32 + lane;
                    if (d < Dk) { out[out_base + size_t(d)] = static_cast<InT>(final_v * inv_l); }
                }
            }
        }
        """

    static let splitP1ScalarSource = vec4Setup + """
        const int bsp = int(threadgroup_position_in_grid.z);
        const int b = bsp / NS;
        const int sp = bsp - b * NS;
        if (b >= B || g_cnt <= 0 || sp >= NS) { return; }
        const int64_t chunk = (K + int64_t(NS) - 1) / int64_t(NS);
        const int64_t k_start = min(int64_t(sp) * chunk, K);
        const int64_t k_end = min(k_start + chunk, K);
        if (k_start >= k_end) {
            if (sg == 0) {
                for (int g = 0; g < g_cnt; ++g) {
                    const size_t pidx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
                    if (lane == 0) { part_m[pidx] = -INFINITY; part_l[pidx] = 0.0f; }
                    const size_t po_base = pidx * size_t(Dk);
                    for (int c = 0; c < CHUNKS_L; ++c) {
                        const int d = c * 32 + lane;
                        if (d < Dk) { part_o[po_base + size_t(d)] = 0.0f; }
                    }
                }
            }
            return;
        }
        """ + scalarBody + scalarMergeHeader + """
            const size_t pidx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
            if (sg == 0 && lane == 0) { part_m[pidx] = m_glob; part_l[pidx] = l_glob; }
            const size_t po_base = pidx * size_t(Dk);
            for (int c = 0; c < CHUNKS_L; ++c) {
                float final_v = acc[g][c];
                if (NSG > 1) {
                    sm_o[sg * 32 + lane] = final_v;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        float sum_o = 0.0f;
                        for (int s = 0; s < NSG; ++s) { sum_o = fma(sm_o[s * 32 + lane], weights[s], sum_o); }
                        final_v = sum_o;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (sg == 0) {
                    const int d = c * 32 + lane;
                    if (d < Dk) { part_o[po_base + size_t(d)] = final_v; }
                }
            }
        }
        """

    static let splitP2Source = """
        const int lane = int(thread_index_in_simdgroup);
        const int h = int(threadgroup_position_in_grid.y);
        const int b = int(threadgroup_position_in_grid.z);
        const int B = int(meta[0]);
        const int H = int(meta[1]);
        const int Dk = int(meta[3]);
        const int NS = int(meta[5]);
        if (b >= B || h >= H) { return; }

        const size_t head_base = (size_t(b) * size_t(H) + size_t(h)) * size_t(NS);
        float m_glob = -INFINITY;
        bool any_nan = false;
        for (int s = 0; s < NS; ++s) {
            const float ms = part_m[head_base + size_t(s)];
            const float ls = part_l[head_base + size_t(s)];
            if (basalt_mla_is_nan(ms) || basalt_mla_is_nan(ls)) { any_nan = true; }
            else if (ms > m_glob) { m_glob = ms; }
        }
        float l_glob = 0.0f;
        float acc[CHUNKS_L];
        for (int c = 0; c < CHUNKS_L; ++c) { acc[c] = 0.0f; }
        if (any_nan) {
            l_glob = NAN;
            for (int c = 0; c < CHUNKS_L; ++c) { acc[c] = NAN; }
        } else {
            for (int s = 0; s < NS; ++s) {
                const float ms = part_m[head_base + size_t(s)];
                const float ls = part_l[head_base + size_t(s)];
                const float w = (ms != -INFINITY && m_glob != -INFINITY) ? metal::exp(ms - m_glob) : 0.0f;
                l_glob = fma(ls, w, l_glob);
                const size_t po_base = (head_base + size_t(s)) * size_t(Dk);
                for (int c = 0; c < CHUNKS_L; ++c) {
                    const int d = c * 32 + lane;
                    if (d < Dk) { acc[c] = fma(part_o[po_base + size_t(d)], w, acc[c]); }
                }
            }
        }
        const float inv_l = any_nan ? NAN : ((l_glob > 0.0f && m_glob != -INFINITY) ? metal::precise::divide(1.0f, l_glob) : 0.0f);
        const size_t out_base = (size_t(b) * size_t(H) + size_t(h)) * size_t(Dk);
        for (int c = 0; c < CHUNKS_L; ++c) {
            const int d = c * 32 + lane;
            if (d < Dk) { out[out_base + size_t(d)] = static_cast<InT>(acc[c] * inv_l); }
        }
        """
}
