import BasaltCore
import MLX

enum MuseGlimmerParityAffineMSL {
    static let affineKernel = MLXFast.metalKernel(
        name: "mg_parity_affine_qmv",
        inputNames: ["x", "w", "scales", "biases", "shapes"],
        outputNames: ["out"],
        source: affineSource,
        header: header,
        ensureRowContiguous: true
    )

    static let denseHeadKernel = MLXFast.metalKernel(
        name: "mg_parity_dense_head",
        inputNames: ["x", "w", "shapes"],
        outputNames: ["out"],
        source: denseHeadSource,
        header: BasaltMetalPrelude.header(features: [.simdgroup, .math, .templatedLoads]),
        ensureRowContiguous: true
    )

    static let header = BasaltMetalPrelude.header(features: [.simdgroup, .math, .templatedLoads], extra: helpers)

    private static let helpers = """
        inline float mg_parity_dot_q3(uint u0, uint u1, int half_idx, thread const float* xt) {
            const uint h0 = (half_idx == 0) ? (u0 & 0xFFFFu) : (u0 >> 16);
            const uint h1 = (half_idx == 0) ? (u0 >> 16) : (u1 & 0xFFFFu);
            const uint h2 = (half_idx == 0) ? (u1 & 0xFFFFu) : (u1 >> 16);
            float d = float(h0 & 7u) * xt[0];
            d = fma(float((h0 >> 3) & 7u), xt[1], d);
            d = fma(float((h0 >> 6) & 7u), xt[2], d);
            d = fma(float((h0 >> 9) & 7u), xt[3], d);
            d = fma(float((h0 >> 12) & 7u), xt[4], d);
            d = fma(float((h0 >> 15) | ((h1 & 3u) << 1)), xt[5], d);
            d = fma(float((h1 >> 2) & 7u), xt[6], d);
            d = fma(float((h1 >> 5) & 7u), xt[7], d);
            d = fma(float((h1 >> 8) & 7u), xt[8], d);
            d = fma(float((h1 >> 11) & 7u), xt[9], d);
            d = fma(float((h1 >> 14) | ((h2 & 1u) << 2)), xt[10], d);
            d = fma(float((h2 >> 1) & 7u), xt[11], d);
            d = fma(float((h2 >> 4) & 7u), xt[12], d);
            d = fma(float((h2 >> 7) & 7u), xt[13], d);
            d = fma(float((h2 >> 10) & 7u), xt[14], d);
            return fma(float((h2 >> 13) & 7u), xt[15], d);
        }

        inline float mg_parity_dot_q4(uint u0, uint u1, thread const float* xt) {
            float d = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { d = fma(float((u0 >> uint(i * 4)) & 0xFu), xt[i], d); }
            #pragma unroll
            for (int i = 0; i < 8; ++i) { d = fma(float((u1 >> uint(i * 4)) & 0xFu), xt[8 + i], d); }
            return d;
        }

        inline float mg_parity_dot_q6(uint u0, uint u1, uint u2, thread const float* xt) {
            float d = float(u0 & 0x3Fu) * xt[0];
            d = fma(float((u0 >> 6) & 0x3Fu), xt[1], d);
            d = fma(float((u0 >> 12) & 0x3Fu), xt[2], d);
            d = fma(float((u0 >> 18) & 0x3Fu), xt[3], d);
            d = fma(float((u0 >> 24) & 0x3Fu), xt[4], d);
            d = fma(float((u0 >> 30) | ((u1 & 0xFu) << 2)), xt[5], d);
            d = fma(float((u1 >> 4) & 0x3Fu), xt[6], d);
            d = fma(float((u1 >> 10) & 0x3Fu), xt[7], d);
            d = fma(float((u1 >> 16) & 0x3Fu), xt[8], d);
            d = fma(float((u1 >> 22) & 0x3Fu), xt[9], d);
            d = fma(float((u1 >> 28) | ((u2 & 3u) << 4)), xt[10], d);
            d = fma(float((u2 >> 2) & 0x3Fu), xt[11], d);
            d = fma(float((u2 >> 8) & 0x3Fu), xt[12], d);
            d = fma(float((u2 >> 14) & 0x3Fu), xt[13], d);
            d = fma(float((u2 >> 20) & 0x3Fu), xt[14], d);
            return fma(float((u2 >> 26) & 0x3Fu), xt[15], d);
        }

        inline float mg_parity_dot_q8(uint u0, uint u1, uint u2, uint u3, thread const float* xt) {
            const uint ws[4] = {u0, u1, u2, u3};
            float d = 0.0f;
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                    d = fma(float((ws[wi] >> uint(bi * 8)) & 0xFFu), xt[wi * 4 + bi], d);
                }
            }
            return d;
        }
        """
}

extension MuseGlimmerParityAffineMSL {
    static let affineSource = """
        const int M = basalt_load_i32(shapes, 0ul);
        const int N = basalt_load_i32(shapes, 1ul);
        const int K = basalt_load_i32(shapes, 2ul);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int n0 = (int(threadgroup_position_in_grid.y) * 2 + sg) * 4;
        if (n0 >= N) { return; }
        const int m_base = int(threadgroup_position_in_grid.z) * MT;
        const int last = metal::min(3, N - 1 - n0);
        const int half_idx = lane & 1;
        const ulong uN = ulong(N), uK = ulong(K);
        const ulong uKW = (uK * ulong(BITS)) >> 5ul;
        const ulong uKG = uK / ulong(G);

        float acc[MT][4];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
        }

        for (int k = 0; k < K; k += 512) {
            const int col = k + lane * 16;
            if (col < K) {
                const ulong g = ulong(col / G);
                uint wq0[4] = {0u, 0u, 0u, 0u}, wq1[4] = {0u, 0u, 0u, 0u};
                uint wq2[4] = {0u, 0u, 0u, 0u}, wq3[4] = {0u, 0u, 0u, 0u};
                float sc[4], bi[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const ulong row = ulong(n0 + metal::min(r, last));
                    const ulong sg_off = row * uKG + g;
                    sc[r] = basalt_load_f32(scales, sg_off);
                    bi[r] = basalt_load_f32(biases, sg_off);
                    if (BITS == 3) {
                        const ulong w_off = row * uKW + ulong(col >> 5) * 3ul + ulong(half_idx);
                        wq0[r] = basalt_load_u32(w, w_off);
                        wq1[r] = basalt_load_u32(w, w_off + 1ul);
                    } else if (BITS == 4) {
                        const ulong w_off = row * uKW + ulong(col >> 3);
                        wq0[r] = basalt_load_u32(w, w_off);
                        wq1[r] = basalt_load_u32(w, w_off + 1ul);
                    } else if (BITS == 6) {
                        const ulong w_off = row * uKW + ulong(col >> 4) * 3ul;
                        wq0[r] = basalt_load_u32(w, w_off);
                        wq1[r] = basalt_load_u32(w, w_off + 1ul);
                        wq2[r] = basalt_load_u32(w, w_off + 2ul);
                    } else {
                        const ulong w_off = row * uKW + ulong(col >> 2);
                        wq0[r] = basalt_load_u32(w, w_off);
                        wq1[r] = basalt_load_u32(w, w_off + 1ul);
                        wq2[r] = basalt_load_u32(w, w_off + 2ul);
                        wq3[r] = basalt_load_u32(w, w_off + 3ul);
                    }
                }
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const int rm = m_base + m;
                    if (rm >= M) { break; }
                    const ulong x_off = ulong(rm) * uK + ulong(col);
                    float xt[16];
                    float xsum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float xv = basalt_load_f32(x, x_off + ulong(j));
                        xt[j] = xv;
                        xsum += xv;
                    }
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        float d = 0.0f;
                        if (BITS == 3) { d = mg_parity_dot_q3(wq0[r], wq1[r], half_idx, xt); }
                        else if (BITS == 4) { d = mg_parity_dot_q4(wq0[r], wq1[r], xt); }
                        else if (BITS == 6) { d = mg_parity_dot_q6(wq0[r], wq1[r], wq2[r], xt); }
                        else { d = mg_parity_dot_q8(wq0[r], wq1[r], wq2[r], wq3[r], xt); }
                        acc[m][r] = fma(sc[r], d, fma(bi[r], xsum, acc[m][r]));
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int rm = m_base + m;
            if (rm >= M) { break; }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float v = simd_sum(acc[m][r]);
                if (lane == 0 && r <= last) { out[ulong(rm) * uN + ulong(n0 + r)] = static_cast<T>(v); }
            }
        }
        """

    static let denseHeadSource = """
        const int M = basalt_load_i32(shapes, 0ul);
        const int N = basalt_load_i32(shapes, 1ul);
        const int K = basalt_load_i32(shapes, 2ul);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int n0 = (int(threadgroup_position_in_grid.y) * 2 + sg) * 4;
        if (n0 >= N) { return; }
        const int m_base = int(threadgroup_position_in_grid.z) * MT;
        const int last = metal::min(3, N - 1 - n0);
        const ulong uN = ulong(N), uK = ulong(K);
        const ulong r0 = ulong(n0) * uK, r1 = ulong(n0 + metal::min(1, last)) * uK;
        const ulong r2 = ulong(n0 + metal::min(2, last)) * uK, r3 = ulong(n0 + last) * uK;
        float acc[MT][4];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            acc[m][0] = 0.0f; acc[m][1] = 0.0f; acc[m][2] = 0.0f; acc[m][3] = 0.0f;
        }
        for (ulong k = ulong(lane); k < uK; k += 32ul) {
            const float w0 = basalt_load_f32(w, r0 + k), w1 = basalt_load_f32(w, r1 + k);
            const float w2 = basalt_load_f32(w, r2 + k), w3 = basalt_load_f32(w, r3 + k);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int rm = m_base + m;
                if (rm >= M) { break; }
                const float xv = basalt_load_f32(x, ulong(rm) * uK + k);
                acc[m][0] = fma(w0, xv, acc[m][0]); acc[m][1] = fma(w1, xv, acc[m][1]);
                acc[m][2] = fma(w2, xv, acc[m][2]); acc[m][3] = fma(w3, xv, acc[m][3]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int rm = m_base + m;
            if (rm >= M) { break; }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float v = simd_sum(acc[m][r]);
                if (lane == 0 && r <= last) { out[ulong(rm) * uN + ulong(n0 + r)] = static_cast<T>(v); }
            }
        }
        """
}

enum MuseGlimmerParityAttentionMSL {
    static let verify16Pass1Kernel = MLXFast.metalKernel(
        name: "mg_parity_gqa16_p1",
        inputNames: ["q_in", "k_in", "v_in", "q_pos_buf", "k_pos_buf", "valid_lens", "k_limits", "splits_buf", "shapes", "params"],
        outputNames: ["part_m", "part_l", "part_o"],
        source: verify16Pass1Source,
        header: MuseGlimmerGQAAttentionMSL.header,
        ensureRowContiguous: true
    )

    static let verify16Pass2Kernel = MLXFast.metalKernel(
        name: "mg_parity_gqa16_p2",
        inputNames: ["part_m", "part_l", "part_o", "splits_buf", "shapes"],
        outputNames: ["out"],
        source: verify16Pass2Source,
        header: MuseGlimmerGQAAttentionMSL.header,
        ensureRowContiguous: true
    )

    static let smallParityKernel = MLXFast.metalKernel(
        name: "mg_parity_gqa_small",
        inputNames: ["q_in", "k_in", "v_in", "q_pos_buf", "k_pos_buf", "valid_lens", "shapes", "params"],
        outputNames: ["out"],
        source: smallParitySource,
        header: MuseGlimmerGQAAttentionMSL.header,
        ensureRowContiguous: true
    )

    static let verify16Pass1Source = """
        constexpr int ELEMS = HEAD_DIM / 32;
        threadgroup float sm_m[NSG], sm_l[NSG], sm_o[ELEMS][NSG * 32];
        const int sg = int(simdgroup_index_in_threadgroup), lane = int(thread_index_in_simdgroup);
        const int grp = int(threadgroup_position_in_grid.y), qsp = int(threadgroup_position_in_grid.z);
        const int Q = basalt_load_i32(shapes, 0ul), H = basalt_load_i32(shapes, 1ul);
        const int HKV = basalt_load_i32(shapes, 2ul), K = basalt_load_i32(shapes, 3ul);
        const int MAX_NS = basalt_load_i32(shapes, 4ul), win = basalt_load_i32(shapes, 5ul);
        const float attn_scale = basalt_load_f32(params, 0ul);
        const int q_idx = qsp / MAX_NS, sp = qsp - q_idx * MAX_NS;
        const int gqa = H / HKV, sub_groups = gqa / G_TG;
        const int kv_head = grp / sub_groups, sub = grp - kv_head * sub_groups;
        const int h_start = kv_head * gqa + sub * G_TG;
        if (q_idx >= Q || kv_head >= HKV) { return; }
        const int NS = basalt_load_i32(splits_buf, ulong(q_idx));
        if (sp >= NS) { return; }
        const ulong uQ = ulong(Q), uH = ulong(H), uK = ulong(K), uD = ulong(HEAD_DIM), uMNS = ulong(MAX_NS);
        const ulong uKt = ulong(basalt_load_i32(k_limits, ulong(q_idx)));
        const ulong pos_start = (uKt * ulong(sp)) / ulong(NS);
        const ulong pos_end = (uKt * ulong(sp + 1)) / ulong(NS);
        if (pos_start >= pos_end) {
            if (sg == 0) {
                #pragma unroll
                for (int g = 0; g < G_TG; ++g) {
                    const ulong pidx = (ulong(q_idx) * uH + ulong(h_start + g)) * uMNS + ulong(sp);
                    if (lane == 0) { part_m[pidx] = -INFINITY; part_l[pidx] = 0.0f; }
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) { part_o[pidx * uD + ulong(e * 32 + lane)] = 0.0f; }
                }
            }
            return;
        }
        const int q_pos = basalt_load_i32(q_pos_buf, ulong(q_idx));
        const int valid_len = metal::min(K, basalt_load_i32(valid_lens, ulong(q_idx)));
        float q_reg[G_TG][ELEMS], o_acc[G_TG][ELEMS], m_run[G_TG], l_run[G_TG];
        #pragma unroll
        for (int g = 0; g < G_TG; ++g) {
            const ulong q_base = (ulong(h_start + g) * uQ + ulong(q_idx)) * uD;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                q_reg[g][e] = basalt_load_f32(q_in, q_base + ulong(e * 32 + lane));
                o_acc[g][e] = 0.0f;
            }
            m_run[g] = -INFINITY; l_run[g] = 0.0f;
        }
        const ulong span = pos_end - pos_start;
        const ulong t_start = pos_start + (span * ulong(sg)) / ulong(NSG);
        const ulong t_end = metal::min(uK, pos_start + (span * ulong(sg + 1)) / ulong(NSG));
        const ulong kv_row = ulong(kv_head) * uK;
        for (ulong pos = t_start; pos < t_end; ++pos) {
            const int k_pos = basalt_load_i32(k_pos_buf, pos);
            if (!mg_key_visible(int(pos), valid_len, q_pos, k_pos, win)) { continue; }
            const ulong kv_off = (kv_row + pos) * uD;
            float kv[ELEMS], vv[ELEMS];
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                const ulong ch = ulong(e * 32 + lane);
                kv[e] = basalt_load_f32(k_in, kv_off + ch);
                vv[e] = basalt_load_f32(v_in, kv_off + ch);
            }
            #pragma unroll
            for (int g = 0; g < G_TG; ++g) {
                float dot_part = 0.0f;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) { dot_part = fma(q_reg[g][e], kv[e], dot_part); }
                const float score = simd_sum(dot_part) * attn_scale;
                const bool bad = basalt_is_nan(m_run[g]) || basalt_is_nan(score);
                const float m_new = bad ? NAN : metal::max(m_run[g], score);
                const float a = mg_safe_exp_diff(m_run[g], m_new);
                const float bt = mg_safe_exp_diff(score, m_new);
                l_run[g] = fma(l_run[g], a, bt);
                m_run[g] = m_new;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) { o_acc[g][e] = fma(bt, vv[e], o_acc[g][e] * a); }
            }
        }
        #pragma unroll
        for (int g = 0; g < G_TG; ++g) {
            if (lane == 0) { sm_m[sg] = m_run[g]; sm_l[sg] = l_run[g]; }
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) { sm_o[e][sg * 32 + lane] = o_acc[g][e]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                float m_glob = -INFINITY;
                bool any_nan = false;
                #pragma unroll
                for (int s = 0; s < NSG; ++s) {
                    const float ms = sm_m[s], ls = sm_l[s];
                    if (basalt_is_nan(ms) || basalt_is_nan(ls)) { any_nan = true; }
                    else if (ms > m_glob) { m_glob = ms; }
                }
                float l_glob = 0.0f, weights[NSG];
                if (any_nan) {
                    m_glob = NAN; l_glob = NAN;
                    #pragma unroll
                    for (int s = 0; s < NSG; ++s) { weights[s] = NAN; }
                } else {
                    #pragma unroll
                    for (int s = 0; s < NSG; ++s) {
                        const float w = mg_safe_exp_diff(sm_m[s], m_glob);
                        weights[s] = w;
                        l_glob = fma(sm_l[s], w, l_glob);
                    }
                }
                const ulong pidx = (ulong(q_idx) * uH + ulong(h_start + g)) * uMNS + ulong(sp);
                if (lane == 0) { part_m[pidx] = m_glob; part_l[pidx] = l_glob; }
                const ulong po_base = pidx * uD;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    float sum_o = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < NSG; ++s) { sum_o = fma(sm_o[e][s * 32 + lane], weights[s], sum_o); }
                    part_o[po_base + ulong(e * 32 + lane)] = any_nan ? NAN : sum_o;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """
}

extension MuseGlimmerParityAttentionMSL {
    static let verify16Pass2Source = """
        const int lane = int(thread_index_in_simdgroup);
        const int h = int(threadgroup_position_in_grid.y), q_idx = int(threadgroup_position_in_grid.z);
        const int Q = basalt_load_i32(shapes, 0ul), H = basalt_load_i32(shapes, 1ul);
        const int MAX_NS = basalt_load_i32(shapes, 4ul);
        if (q_idx >= Q || h >= H) { return; }
        const int NS = basalt_load_i32(splits_buf, ulong(q_idx));
        constexpr int ELEMS = HEAD_DIM / 32;
        const ulong uQ = ulong(Q), uH = ulong(H), uD = ulong(HEAD_DIM), uMNS = ulong(MAX_NS);
        const ulong head_base = (ulong(q_idx) * uH + ulong(h)) * uMNS;
        float m_run = -INFINITY;
        bool any_nan = false;
        for (int s = 0; s < NS; ++s) {
            const float ms = basalt_load_f32(part_m, head_base + ulong(s));
            const float ls = basalt_load_f32(part_l, head_base + ulong(s));
            if (basalt_is_nan(ms) || basalt_is_nan(ls)) { any_nan = true; }
            else if (ms > m_run) { m_run = ms; }
        }
        float l_run = 0.0f, o_acc[ELEMS];
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) { o_acc[e] = any_nan ? NAN : 0.0f; }
        if (any_nan) {
            m_run = NAN; l_run = NAN;
        } else {
            for (int s = 0; s < NS; ++s) {
                const ulong sp_idx = head_base + ulong(s);
                const float w = mg_safe_exp_diff(basalt_load_f32(part_m, sp_idx), m_run);
                l_run = fma(basalt_load_f32(part_l, sp_idx), w, l_run);
                const ulong po_base = sp_idx * uD;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    o_acc[e] = fma(basalt_load_f32(part_o, po_base + ulong(e * 32 + lane)), w, o_acc[e]);
                }
            }
        }
        const bool out_nan = any_nan || basalt_is_nan(m_run) || basalt_is_nan(l_run);
        const bool out_ok = !out_nan && l_run > 0.0f && !mg_is_neg_inf(m_run);
        const ulong out_base = (ulong(h) * uQ + ulong(q_idx)) * uD;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            const float val = out_nan ? NAN : (out_ok ? metal::precise::divide(o_acc[e], l_run) : 0.0f);
            out[out_base + ulong(e * 32 + lane)] = static_cast<T>(val);
        }
        """

    static let smallParitySource = """
        constexpr int ELEMS = (HEAD_DIM + 31) / 32;
        const int lane = int(thread_index_in_simdgroup);
        const int h = int(threadgroup_position_in_grid.y), q_idx = int(threadgroup_position_in_grid.z);
        const int Q = basalt_load_i32(shapes, 0ul), H = basalt_load_i32(shapes, 1ul);
        const int HKV = basalt_load_i32(shapes, 2ul), K = basalt_load_i32(shapes, 3ul);
        const int win = basalt_load_i32(shapes, 4ul);
        const float attn_scale = basalt_load_f32(params, 0ul);
        if (q_idx >= Q || h >= H) { return; }
        const int kv_head = h / (H / HKV);
        const int q_pos = basalt_load_i32(q_pos_buf, ulong(q_idx));
        const int valid_len = metal::min(K, basalt_load_i32(valid_lens, ulong(q_idx)));
        const ulong uQ = ulong(Q), uK = ulong(K), uD = ulong(HEAD_DIM);
        const ulong q_base = (ulong(h) * uQ + ulong(q_idx)) * uD;
        const ulong kv_row = ulong(kv_head) * uK;
        float q_reg[ELEMS], o_acc[ELEMS];
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            const int ch = e * 32 + lane;
            q_reg[e] = (ch < HEAD_DIM) ? basalt_load_f32(q_in, q_base + ulong(ch)) : 0.0f;
            o_acc[e] = 0.0f;
        }
        float m_run = -INFINITY, l_run = 0.0f;
        for (int pos = 0; pos < valid_len; ++pos) {
            const int k_pos = basalt_load_i32(k_pos_buf, ulong(pos));
            if (!mg_key_visible(pos, valid_len, q_pos, k_pos, win)) { continue; }
            const ulong kv_off = (kv_row + ulong(pos)) * uD;
            float dot_part = 0.0f;
            float vv[ELEMS];
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                const int ch = e * 32 + lane;
                const float kv = (ch < HEAD_DIM) ? basalt_load_f32(k_in, kv_off + ulong(ch)) : 0.0f;
                vv[e] = (ch < HEAD_DIM) ? basalt_load_f32(v_in, kv_off + ulong(ch)) : 0.0f;
                dot_part = fma(q_reg[e], kv, dot_part);
            }
            const float score = simd_sum(dot_part) * attn_scale;
            const bool bad = basalt_is_nan(m_run) || basalt_is_nan(score);
            const float m_new = bad ? NAN : metal::max(m_run, score);
            const float a = mg_safe_exp_diff(m_run, m_new);
            const float bt = mg_safe_exp_diff(score, m_new);
            l_run = fma(l_run, a, bt);
            m_run = m_new;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) { o_acc[e] = fma(bt, vv[e], o_acc[e] * a); }
        }
        const bool out_nan = basalt_is_nan(m_run) || basalt_is_nan(l_run);
        const bool out_ok = !out_nan && l_run > 0.0f && !mg_is_neg_inf(m_run);
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            const int ch = e * 32 + lane;
            if (ch < HEAD_DIM) {
                const float val = out_nan ? NAN : (out_ok ? metal::precise::divide(o_acc[e], l_run) : 0.0f);
                out[q_base + ulong(ch)] = static_cast<T>(val);
            }
        }
        """
}
