import MLX

enum KIVI2BitFlashDecodeMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        inline bool basalt_kivi_is_nan(float v) {
            const uint bits = as_type<uint>(v);
            return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
        }

        inline float basalt_kivi_unpack(uchar byte, int d) {
            return float((uint(byte) >> uint((d & 3) * 2)) & 3u);
        }

        inline float4 basalt_kivi_unpack4(uchar byte) {
            const uint b = uint(byte);
            return float4(
                float(b & 3u),
                float((b >> 2) & 3u),
                float((b >> 4) & 3u),
                float((b >> 6) & 3u)
            );
        }

        template <typename T>
        inline float4 basalt_kivi_round4(float4 v) {
            return float4(
                float(static_cast<T>(v.x)),
                float(static_cast<T>(v.y)),
                float(static_cast<T>(v.z)),
                float(static_cast<T>(v.w))
            );
        }
        """

    private static let commonSetup = """
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int grp = int(threadgroup_position_in_grid.y);
        const int B = int(shapes[0]), H = int(shapes[1]), HKV = int(shapes[2]), D = int(shapes[3]);
        const int PC = int(shapes[4]), NC = int(shapes[5]), Q = int(shapes[6]), TL = int(shapes[7]);
        const int TB = int(shapes[8]), QB = int(shapes[9]), CB = int(shapes[10]), NS = int(shapes[11]);
        const int gqa = H / HKV;
        const int sub_groups = gqa / G_TG;
        const int kv_head = grp / sub_groups;
        const int sub = grp - kv_head * sub_groups;
        const int h_start = kv_head * gqa + sub * G_TG;
        """

    private static func makeMergeHeader(vecType: String) -> String {
        """
        threadgroup float sm_m[NSG];
        threadgroup float sm_l[NSG];
        threadgroup \(vecType) sm_o[NSG * 32];
        #pragma unroll
        for (int g = 0; g < G_TG; ++g) {
            float m_glob = m_run[g], l_glob = l_run[g];
            float weights[NSG];
            bool any_nan = basalt_kivi_is_nan(m_glob) || basalt_kivi_is_nan(l_glob);
            if (NSG > 1) {
                if (lane == 0) { sm_m[sg] = m_run[g]; sm_l[sg] = l_run[g]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                m_glob = -INFINITY;
                any_nan = false;
                for (int s = 0; s < NSG; ++s) {
                    const float ms = sm_m[s], ls = sm_l[s];
                    if (basalt_kivi_is_nan(ms) || basalt_kivi_is_nan(ls)) { any_nan = true; }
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
    }

    private static func makeSplitPrologue(zeroStore: String) -> String {
        """
        const int bsp = int(threadgroup_position_in_grid.z);
        const int b = bsp / NS;
        const int sp = bsp - b * NS;
        if (b >= B || kv_head >= HKV || sp >= NS) { return; }
        const size_t uQ = (Q > 0) ? size_t(Q) : size_t(0);
        const size_t pos_start = (uQ * size_t(sp)) / size_t(NS);
        const size_t pos_end = (uQ * size_t(sp + 1)) / size_t(NS);
        if (pos_start >= pos_end) {
            if (sg == 0) {
                #pragma unroll
                for (int g = 0; g < G_TG; ++g) {
                    const size_t pidx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
                    if (lane == 0) { part_m[pidx] = -INFINITY; part_l[pidx] = 0.0f; }
                    const size_t po_base = pidx * size_t(D);
                    for (int c = 0; c < CHUNKS; ++c) { \(zeroStore) }
                }
            }
            return;
        }
        """
    }

    private static let vec4QuantizedLoop = """
        const float attn_scale = float(params[0]);
        const size_t uD = size_t(D), uPC = size_t(PC), uQB = size_t(QB), uCB = size_t(CB);
        const size_t bh = size_t(b) * size_t(HKV) + size_t(kv_head);
        const size_t p_row = bh * uQB * uPC, km_row = bh * uCB * uD, vm_row = bh * uQB;

        float4 q_reg[G_TG][CHUNKS], o_acc[G_TG][CHUNKS];
        float m_run[G_TG], l_run[G_TG];
        #pragma unroll
        for (int g = 0; g < G_TG; ++g) {
            const size_t q_base = (size_t(b) * size_t(H) + size_t(h_start + g)) * uD;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const size_t d = q_base + size_t((c * 32 + lane) * 4);
                q_reg[g][c] = float4(float(q_in[d]), float(q_in[d + 1]), float(q_in[d + 2]), float(q_in[d + 3])) * attn_scale;
                o_acc[g][c] = float4(0.0f);
            }
            m_run[g] = -INFINITY; l_run[g] = 0.0f;
        }

        const size_t span = pos_end - pos_start;
        const size_t t_start = pos_start + (span * size_t(sg)) / size_t(NSG);
        const size_t t_end = pos_start + (span * size_t(sg + 1)) / size_t(NSG);
        int cached_cidx = -1;
        bool k_bad = false;
        float4 km_reg[CHUNKS], ks_reg[CHUNKS];
        for (size_t pos = t_start; pos < t_end; ++pos) {
            const int cidx = int(token_chunk_ids[pos]);
            if (cidx < 0 || cidx >= NC) { continue; }
            if (cidx != cached_cidx) {
                cached_cidx = cidx;
                float kb_local = 0.0f;
                const size_t km_base = km_row + size_t(cidx) * uD;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const size_t d = km_base + size_t((c * 32 + lane) * 4);
                    km_reg[c] = float4(float(k_mins[d]), float(k_mins[d + 1]), float(k_mins[d + 2]), float(k_mins[d + 3]));
                    ks_reg[c] = float4(float(k_scales[d]), float(k_scales[d + 1]), float(k_scales[d + 2]), float(k_scales[d + 3]));
                    if (basalt_kivi_is_nan(km_reg[c].x) || basalt_kivi_is_nan(km_reg[c].y) || basalt_kivi_is_nan(km_reg[c].z) || basalt_kivi_is_nan(km_reg[c].w)
                        || basalt_kivi_is_nan(ks_reg[c].x) || basalt_kivi_is_nan(ks_reg[c].y) || basalt_kivi_is_nan(ks_reg[c].z) || basalt_kivi_is_nan(ks_reg[c].w)) {
                        kb_local = 1.0f;
                    }
                }
                k_bad = (simd_max(kb_local) > 0.5f);
            }
            const size_t kp_base = p_row + pos * uPC;
            float4 kv[CHUNKS];
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const float4 codes = basalt_kivi_unpack4(k_packed[kp_base + size_t(c * 32 + lane)]);
                kv[c] = basalt_kivi_round4<T>(fma(codes, ks_reg[c], km_reg[c]));
            }
            const float v_min = float(v_mins[vm_row + pos]), v_sc = float(v_scales[vm_row + pos]);
            const bool kv_bad = k_bad || basalt_kivi_is_nan(v_min) || basalt_kivi_is_nan(v_sc);
            float alpha[G_TG], beta[G_TG];
            #pragma unroll
            for (int g = 0; g < G_TG; ++g) {
                float dot_part = 0.0f;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) { dot_part += dot(q_reg[g][c], kv[c]); }
                const float score = simd_sum(dot_part);
                const bool bad = kv_bad || basalt_kivi_is_nan(m_run[g]) || basalt_kivi_is_nan(score);
                const float m_new = bad ? NAN : metal::max(m_run[g], score);
                const bool active = bad || (m_new != -INFINITY);
                const float a = bad ? NAN : ((m_run[g] != -INFINITY && active) ? metal::fast::exp(m_run[g] - m_new) : 0.0f);
                const float bt = bad ? NAN : ((active && score != -INFINITY) ? metal::fast::exp(score - m_new) : 0.0f);
                l_run[g] = fma(l_run[g], a, bt); m_run[g] = m_new; alpha[g] = a; beta[g] = bt;
            }
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const float4 vcodes = basalt_kivi_unpack4(v_packed[kp_base + size_t(c * 32 + lane)]);
                const float4 vv = basalt_kivi_round4<T>(fma(vcodes, float4(v_sc), float4(v_min)));
                #pragma unroll
                for (int g = 0; g < G_TG; ++g) { o_acc[g][c] = fma(float4(beta[g]), vv, o_acc[g][c] * alpha[g]); }
            }
        }
        """

    static let singleVec4Source = commonSetup + """
        const int b = int(threadgroup_position_in_grid.z);
        if (b >= B || kv_head >= HKV) { return; }
        const size_t pos_start = 0, pos_end = (Q > 0) ? size_t(Q) : size_t(0);
        """ + vec4QuantizedLoop + """
        const size_t uTL = (TL > 0) ? size_t(TL) : size_t(0);
        const size_t t_row = bh * size_t(TB) * uD;
        for (size_t tpos = size_t(sg); tpos < uTL; tpos += size_t(NSG)) {
            const size_t tk_base = t_row + tpos * uD;
            float4 kv[CHUNKS];
            for (int c = 0; c < CHUNKS; ++c) {
                const size_t d = tk_base + size_t((c * 32 + lane) * 4);
                kv[c] = float4(float(tail_k[d]), float(tail_k[d + 1]), float(tail_k[d + 2]), float(tail_k[d + 3]));
            }
            float alpha[G_TG], beta[G_TG];
            #pragma unroll
            for (int g = 0; g < G_TG; ++g) {
                float dot_part = 0.0f;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) { dot_part += dot(q_reg[g][c], kv[c]); }
                const float score = simd_sum(dot_part);
                const bool bad = basalt_kivi_is_nan(m_run[g]) || basalt_kivi_is_nan(score);
                const float m_new = bad ? NAN : metal::max(m_run[g], score);
                const bool active = bad || (m_new != -INFINITY);
                const float a = bad ? NAN : ((m_run[g] != -INFINITY && active) ? metal::fast::exp(m_run[g] - m_new) : 0.0f);
                const float bt = bad ? NAN : ((active && score != -INFINITY) ? metal::fast::exp(score - m_new) : 0.0f);
                l_run[g] = fma(l_run[g], a, bt); m_run[g] = m_new; alpha[g] = a; beta[g] = bt;
            }
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const size_t d = tk_base + size_t((c * 32 + lane) * 4);
                const float4 vv = float4(float(tail_v[d]), float(tail_v[d + 1]), float(tail_v[d + 2]), float(tail_v[d + 3]));
                #pragma unroll
                for (int g = 0; g < G_TG; ++g) { o_acc[g][c] = fma(float4(beta[g]), vv, o_acc[g][c] * alpha[g]); }
            }
        }
        """ + makeMergeHeader(vecType: "float4") + """
            const float inv_l = any_nan ? NAN : ((l_glob > 0.0f && m_glob != -INFINITY) ? metal::precise::divide(1.0f, l_glob) : 0.0f);
            const size_t out_base = (size_t(b) * size_t(H) + size_t(h_start + g)) * uD;
            for (int c = 0; c < CHUNKS; ++c) {
                float4 final_v = o_acc[g][c];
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
                    const float4 sc = final_v * inv_l;
                    const size_t d = out_base + size_t((c * 32 + lane) * 4);
                    out[d] = static_cast<T>(sc.x); out[d + 1] = static_cast<T>(sc.y);
                    out[d + 2] = static_cast<T>(sc.z); out[d + 3] = static_cast<T>(sc.w);
                }
            }
        }
        """

    static let splitP1Vec4Source = commonSetup + makeSplitPrologue(
        zeroStore: "const size_t d = po_base + size_t((c * 32 + lane) * 4); part_o[d] = 0.0f; part_o[d + 1] = 0.0f; part_o[d + 2] = 0.0f; part_o[d + 3] = 0.0f;"
    ) + vec4QuantizedLoop + makeMergeHeader(vecType: "float4") + """
            const size_t pidx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
            if (sg == 0 && lane == 0) { part_m[pidx] = m_glob; part_l[pidx] = l_glob; }
            const size_t po_base = pidx * uD;
            for (int c = 0; c < CHUNKS; ++c) {
                float4 final_v = o_acc[g][c];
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

    private static let scalarQuantizedLoop = """
        const float attn_scale = float(params[0]);
        const size_t uD = size_t(D), uPC = size_t(PC), uQB = size_t(QB), uCB = size_t(CB);
        const size_t bh = size_t(b) * size_t(HKV) + size_t(kv_head);
        const size_t p_row = bh * uQB * uPC, km_row = bh * uCB * uD, vm_row = bh * uQB;

        float q_reg[G_TG][CHUNKS], o_acc[G_TG][CHUNKS], m_run[G_TG], l_run[G_TG];
        #pragma unroll
        for (int g = 0; g < G_TG; ++g) {
            const size_t q_base = (size_t(b) * size_t(H) + size_t(h_start + g)) * uD;
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                q_reg[g][c] = (d < D) ? (float(q_in[q_base + size_t(d)]) * attn_scale) : 0.0f;
                o_acc[g][c] = 0.0f;
            }
            m_run[g] = -INFINITY; l_run[g] = 0.0f;
        }

        const size_t span = pos_end - pos_start;
        const size_t t_start = pos_start + (span * size_t(sg)) / size_t(NSG);
        const size_t t_end = pos_start + (span * size_t(sg + 1)) / size_t(NSG);
        int cached_cidx = -1;
        bool k_bad = false;
        float km_reg[CHUNKS], ks_reg[CHUNKS];
        for (size_t pos = t_start; pos < t_end; ++pos) {
            const int cidx = int(token_chunk_ids[pos]);
            if (cidx < 0 || cidx >= NC) { continue; }
            if (cidx != cached_cidx) {
                cached_cidx = cidx;
                float kb_local = 0.0f;
                const size_t km_base = km_row + size_t(cidx) * uD;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) {
                    const int d = c * 32 + lane;
                    km_reg[c] = (d < D) ? float(k_mins[km_base + size_t(d)]) : 0.0f;
                    ks_reg[c] = (d < D) ? float(k_scales[km_base + size_t(d)]) : 0.0f;
                    if (d < D && (basalt_kivi_is_nan(km_reg[c]) || basalt_kivi_is_nan(ks_reg[c]))) {
                        kb_local = 1.0f;
                    }
                }
                k_bad = (simd_max(kb_local) > 0.5f);
            }
            const size_t kp_base = p_row + pos * uPC;
            float kv[CHUNKS];
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                kv[c] = (d < D) ? float(static_cast<T>(fma(basalt_kivi_unpack(k_packed[kp_base + size_t(d >> 2)], d), ks_reg[c], km_reg[c]))) : 0.0f;
            }
            const float v_min = float(v_mins[vm_row + pos]), v_sc = float(v_scales[vm_row + pos]);
            const bool kv_bad = k_bad || basalt_kivi_is_nan(v_min) || basalt_kivi_is_nan(v_sc);
            float alpha[G_TG], beta[G_TG];
            #pragma unroll
            for (int g = 0; g < G_TG; ++g) {
                float dot_part = 0.0f;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) { dot_part = fma(q_reg[g][c], kv[c], dot_part); }
                const float score = simd_sum(dot_part);
                const bool bad = kv_bad || basalt_kivi_is_nan(m_run[g]) || basalt_kivi_is_nan(score);
                const float m_new = bad ? NAN : metal::max(m_run[g], score);
                const bool active = bad || (m_new != -INFINITY);
                const float a = bad ? NAN : ((m_run[g] != -INFINITY && active) ? metal::fast::exp(m_run[g] - m_new) : 0.0f);
                const float bt = bad ? NAN : ((active && score != -INFINITY) ? metal::fast::exp(score - m_new) : 0.0f);
                l_run[g] = fma(l_run[g], a, bt); m_run[g] = m_new; alpha[g] = a; beta[g] = bt;
            }
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                if (d < D) {
                    const float vv = float(static_cast<T>(fma(basalt_kivi_unpack(v_packed[kp_base + size_t(d >> 2)], d), v_sc, v_min)));
                    #pragma unroll
                    for (int g = 0; g < G_TG; ++g) { o_acc[g][c] = fma(beta[g], vv, o_acc[g][c] * alpha[g]); }
                }
            }
        }
        """

    static let singleScalarSource = commonSetup + """
        const int b = int(threadgroup_position_in_grid.z);
        if (b >= B || kv_head >= HKV) { return; }
        const size_t pos_start = 0, pos_end = (Q > 0) ? size_t(Q) : size_t(0);
        """ + scalarQuantizedLoop + """
        const size_t uTL = (TL > 0) ? size_t(TL) : size_t(0);
        const size_t t_row = bh * size_t(TB) * uD;
        for (size_t tpos = size_t(sg); tpos < uTL; tpos += size_t(NSG)) {
            const size_t tk_base = t_row + tpos * uD;
            float kv[CHUNKS];
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                kv[c] = (d < D) ? float(tail_k[tk_base + size_t(d)]) : 0.0f;
            }
            float alpha[G_TG], beta[G_TG];
            #pragma unroll
            for (int g = 0; g < G_TG; ++g) {
                float dot_part = 0.0f;
                #pragma unroll
                for (int c = 0; c < CHUNKS; ++c) { dot_part = fma(q_reg[g][c], kv[c], dot_part); }
                const float score = simd_sum(dot_part);
                const bool bad = basalt_kivi_is_nan(m_run[g]) || basalt_kivi_is_nan(score);
                const float m_new = bad ? NAN : metal::max(m_run[g], score);
                const bool active = bad || (m_new != -INFINITY);
                const float a = bad ? NAN : ((m_run[g] != -INFINITY && active) ? metal::fast::exp(m_run[g] - m_new) : 0.0f);
                const float bt = bad ? NAN : ((active && score != -INFINITY) ? metal::fast::exp(score - m_new) : 0.0f);
                l_run[g] = fma(l_run[g], a, bt); m_run[g] = m_new; alpha[g] = a; beta[g] = bt;
            }
            #pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                const int d = c * 32 + lane;
                if (d < D) {
                    const float vv = float(tail_v[tk_base + size_t(d)]);
                    #pragma unroll
                    for (int g = 0; g < G_TG; ++g) { o_acc[g][c] = fma(beta[g], vv, o_acc[g][c] * alpha[g]); }
                }
            }
        }
        """ + makeMergeHeader(vecType: "float") + """
            const float inv_l = any_nan ? NAN : ((l_glob > 0.0f && m_glob != -INFINITY) ? metal::precise::divide(1.0f, l_glob) : 0.0f);
            const size_t out_base = (size_t(b) * size_t(H) + size_t(h_start + g)) * uD;
            for (int c = 0; c < CHUNKS; ++c) {
                float final_v = o_acc[g][c];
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
                    if (d < D) { out[out_base + size_t(d)] = static_cast<T>(final_v * inv_l); }
                }
            }
        }
        """

    static let splitP1ScalarSource = commonSetup + makeSplitPrologue(
        zeroStore: "const int d = c * 32 + lane; if (d < D) { part_o[po_base + size_t(d)] = 0.0f; }"
    ) + scalarQuantizedLoop + makeMergeHeader(vecType: "float") + """
            const size_t pidx = (size_t(b) * size_t(H) + size_t(h_start + g)) * size_t(NS) + size_t(sp);
            if (sg == 0 && lane == 0) { part_m[pidx] = m_glob; part_l[pidx] = l_glob; }
            const size_t po_base = pidx * uD;
            for (int c = 0; c < CHUNKS; ++c) {
                float final_v = o_acc[g][c];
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
                    if (d < D) { part_o[po_base + size_t(d)] = final_v; }
                }
            }
        }
        """

    static let splitP2Source = """
        const int lane = int(thread_index_in_simdgroup);
        const int h = int(threadgroup_position_in_grid.y), b = int(threadgroup_position_in_grid.z);
        const int B = int(shapes[0]), H = int(shapes[1]), HKV = int(shapes[2]), D = int(shapes[3]);
        const int TL = int(shapes[7]), TB = int(shapes[8]), NS = int(shapes[11]);
        if (b >= B || h >= H) { return; }

        const size_t uD = size_t(D);
        const size_t q_base = (size_t(b) * size_t(H) + size_t(h)) * uD;
        const size_t head_base = (size_t(b) * size_t(H) + size_t(h)) * size_t(NS);
        float m_run = -INFINITY;
        bool any_nan = false;
        for (int s = 0; s < NS; ++s) {
            const float ms = part_m[head_base + size_t(s)], ls = part_l[head_base + size_t(s)];
            if (basalt_kivi_is_nan(ms) || basalt_kivi_is_nan(ls)) { any_nan = true; }
            else if (ms > m_run) { m_run = ms; }
        }
        float l_run = 0.0f;
        float o_acc[CHUNKS];
        for (int c = 0; c < CHUNKS; ++c) { o_acc[c] = 0.0f; }
        if (any_nan) {
            m_run = NAN; l_run = NAN;
            for (int c = 0; c < CHUNKS; ++c) { o_acc[c] = NAN; }
        } else {
            for (int s = 0; s < NS; ++s) {
                const float ms = part_m[head_base + size_t(s)], ls = part_l[head_base + size_t(s)];
                const float w = (ms != -INFINITY && m_run != -INFINITY) ? metal::exp(ms - m_run) : 0.0f;
                l_run = fma(ls, w, l_run);
                const size_t po_base = (head_base + size_t(s)) * uD;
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
            const size_t t_base = (size_t(b) * size_t(HKV) + size_t(kv_head)) * size_t(TB) * uD;
            for (int t = 0; t < TL; ++t) {
                const size_t row = t_base + size_t(t) * uD;
                float dot_part = 0.0f;
                for (int c = 0; c < CHUNKS; ++c) {
                    const int d = c * 32 + lane;
                    if (d < D) { dot_part = fma(q_reg[c], float(tail_k[row + size_t(d)]), dot_part); }
                }
                const float score = simd_sum(dot_part) * attn_scale;
                const bool bad = basalt_kivi_is_nan(m_run) || basalt_kivi_is_nan(score);
                const float m_new = bad ? NAN : metal::max(m_run, score);
                const bool active = bad || (m_new != -INFINITY);
                const float alpha = bad ? NAN : ((m_run != -INFINITY && active) ? metal::exp(m_run - m_new) : 0.0f);
                const float beta = bad ? NAN : ((active && score != -INFINITY) ? metal::exp(score - m_new) : 0.0f);
                l_run = fma(l_run, alpha, beta); m_run = m_new;
                for (int c = 0; c < CHUNKS; ++c) {
                    const int d = c * 32 + lane;
                    if (d < D) { o_acc[c] = fma(beta, float(tail_v[row + size_t(d)]), o_acc[c] * alpha); }
                }
            }
        }

        const bool out_nan = basalt_kivi_is_nan(m_run) || basalt_kivi_is_nan(l_run);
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
