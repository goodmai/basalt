import BasaltCore
import MLX

extension MuseGlimmerGQAAttentionKernel {
    static let splitKVPass1Kernel = MLXFast.metalKernel(
        name: "muse_glimmer_gqa_split_p1",
        inputNames: [
            "q_in", "k_in", "v_in",
            "q_pos_buf", "k_pos_buf", "valid_lens",
            "shapes", "params",
        ],
        outputNames: ["part_m", "part_l", "part_o"],
        source: MuseGlimmerGQAAttentionMSL.pass1Source,
        header: MuseGlimmerGQAAttentionMSL.header,
        ensureRowContiguous: true
    )

    static let splitKVPass2Kernel = MLXFast.metalKernel(
        name: "muse_glimmer_gqa_split_p2",
        inputNames: ["part_m", "part_l", "part_o", "shapes"],
        outputNames: ["out"],
        source: MuseGlimmerGQAAttentionMSL.pass2Source,
        header: MuseGlimmerGQAAttentionMSL.header,
        ensureRowContiguous: true
    )
}

enum MuseGlimmerGQAAttentionMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.simdgroup, .math, .templatedLoads, .nanMath],
        extra: helpers
    )

    private static let helpers = """
        inline bool mg_is_neg_inf(float x) { return as_type<uint>(x) == 0xFF800000u; }
        inline bool mg_is_pos_inf(float x) { return as_type<uint>(x) == 0x7F800000u; }

        inline float mg_safe_exp_diff(float x, float m_new) {
            if (basalt_is_nan(x) || basalt_is_nan(m_new)) { return NAN; }
            if (mg_is_neg_inf(x) || mg_is_neg_inf(m_new)) { return 0.0f; }
            if (as_type<uint>(x) == as_type<uint>(m_new)) { return 1.0f; }
            if (mg_is_pos_inf(m_new)) { return 0.0f; }
            const float d = x - m_new;
            if (d <= -88.0f) { return 0.0f; }
            return metal::exp(metal::clamp(d, -88.0f, 0.0f));
        }

        inline bool mg_key_visible(int pos, int valid_len, int q_pos, int k_pos, int win) {
            if (pos >= valid_len || q_pos < 0 || k_pos < 0 || k_pos > q_pos) { return false; }
            if (win >= 0 && uint(q_pos - k_pos) >= uint(win)) { return false; }
            return true;
        }
        """

    static let pass1Source = """
        constexpr int ELEMS = HEAD_DIM / 32;
        threadgroup float sm_m[NSG], sm_l[NSG], sm_o[ELEMS][NSG * 32];

        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int grp = int(threadgroup_position_in_grid.y);
        const int bsp = int(threadgroup_position_in_grid.z);

        const int B = basalt_load_i32(shapes, 0ul), H = basalt_load_i32(shapes, 1ul);
        const int HKV = basalt_load_i32(shapes, 2ul), K = basalt_load_i32(shapes, 3ul);
        const int NS = basalt_load_i32(shapes, 4ul), kp_stride = basalt_load_i32(shapes, 5ul);
        const int win = basalt_load_i32(shapes, 6ul);
        const float attn_scale = basalt_load_f32(params, 0ul);

        const int b = bsp / NS, sp = bsp - b * NS;
        const int gqa = H / HKV, sub_groups = gqa / G_TG;
        const int kv_head = grp / sub_groups, sub = grp - kv_head * sub_groups;
        const int h_start = kv_head * gqa + sub * G_TG;
        if (b >= B || kv_head >= HKV || sp >= NS) { return; }

        const ulong uH = ulong(H), uHKV = ulong(HKV), uK = ulong(K), uD = ulong(HEAD_DIM), uNS = ulong(NS);
        const ulong split_keys = ulong(basalt_load_i32(shapes, 7ul));
        const ulong pos_start = (split_keys * ulong(sp)) / uNS;
        const ulong pos_end = (split_keys * ulong(sp + 1)) / uNS;
        if (pos_start >= pos_end) {
            if (sg == 0) {
                #pragma unroll
                for (int g = 0; g < G_TG; ++g) {
                    const ulong pidx = (ulong(b) * uH + ulong(h_start + g)) * uNS + ulong(sp);
                    if (lane == 0) { part_m[pidx] = -INFINITY; part_l[pidx] = 0.0f; }
                    const ulong po_base = pidx * uD;
                    #pragma unroll
                    for (int e = 0; e < ELEMS; ++e) { part_o[po_base + ulong(e * 32 + lane)] = 0.0f; }
                }
            }
            return;
        }

        const int q_pos = basalt_load_i32(q_pos_buf, ulong(b));
        const int valid_len = basalt_load_i32(valid_lens, ulong(b));
        float q_reg[G_TG][ELEMS], o_acc[G_TG][ELEMS], m_run[G_TG], l_run[G_TG];
        #pragma unroll
        for (int g = 0; g < G_TG; ++g) {
            const ulong q_base = (ulong(b) * uH + ulong(h_start + g)) * uD;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) {
                q_reg[g][e] = basalt_load_f32(q_in, q_base + ulong(e * 32 + lane));
                o_acc[g][e] = 0.0f;
            }
            m_run[g] = -INFINITY;
            l_run[g] = 0.0f;
        }

        const ulong span = pos_end - pos_start;
        const ulong t_start = pos_start + (span * ulong(sg)) / ulong(NSG);
        const ulong t_end = metal::min(uK, pos_start + (span * ulong(sg + 1)) / ulong(NSG));
        const ulong kv_row = (ulong(b) * uHKV + ulong(kv_head)) * uK;
        const ulong kp_row = ulong(b) * ulong(kp_stride);

        for (ulong pos = t_start; pos < t_end; ++pos) {
            const int k_pos = basalt_load_i32(k_pos_buf, kp_row + pos);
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
                const ulong pidx = (ulong(b) * uH + ulong(h_start + g)) * uNS + ulong(sp);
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

extension MuseGlimmerGQAAttentionMSL {
    static let pass2Source = """
        const int lane = int(thread_index_in_simdgroup);
        const int h = int(threadgroup_position_in_grid.y);
        const int b = int(threadgroup_position_in_grid.z);
        const int B = basalt_load_i32(shapes, 0ul);
        const int H = basalt_load_i32(shapes, 1ul);
        const int NS = basalt_load_i32(shapes, 4ul);
        if (b >= B || h >= H) { return; }

        constexpr int ELEMS = HEAD_DIM / 32;
        const ulong uH = ulong(H), uD = ulong(HEAD_DIM), uNS = ulong(NS);
        const ulong head_base = (ulong(b) * uH + ulong(h)) * uNS;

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
        for (int e = 0; e < ELEMS; ++e) { o_acc[e] = 0.0f; }

        if (any_nan) {
            m_run = NAN; l_run = NAN;
            #pragma unroll
            for (int e = 0; e < ELEMS; ++e) { o_acc[e] = NAN; }
        } else {
            for (int s = 0; s < NS; ++s) {
                const ulong sp_idx = head_base + ulong(s);
                const float ms = basalt_load_f32(part_m, sp_idx);
                const float ls = basalt_load_f32(part_l, sp_idx);
                const float w = mg_safe_exp_diff(ms, m_run);
                l_run = fma(ls, w, l_run);
                const ulong po_base = sp_idx * uD;
                #pragma unroll
                for (int e = 0; e < ELEMS; ++e) {
                    const float po = basalt_load_f32(part_o, po_base + ulong(e * 32 + lane));
                    o_acc[e] = fma(po, w, o_acc[e]);
                }
            }
        }

        const bool out_nan = any_nan || basalt_is_nan(m_run) || basalt_is_nan(l_run);
        const bool out_ok = !out_nan && l_run > 0.0f && !mg_is_neg_inf(m_run);
        const ulong out_base = (ulong(b) * uH + ulong(h)) * uD;
        #pragma unroll
        for (int e = 0; e < ELEMS; ++e) {
            const float val = out_nan ? NAN : (out_ok ? metal::precise::divide(o_acc[e], l_run) : 0.0f);
            out[out_base + ulong(e * 32 + lane)] = static_cast<T>(val);
        }
        """
}
