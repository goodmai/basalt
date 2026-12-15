import BasaltCore
import MLX

enum LAMQPagedFlashSDPAMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.simdgroup, .simdgroupMatrix, .math, .templatedLoads, .nanMath, .softcapMath],
        extra: """
        #define LAMQ_LOG2E BASALT_LOG2E
        #define lamq_is_nan basalt_is_nan
        #define lamq_nan_max basalt_nan_max
        #define lamq_safe_div basalt_safe_div
        #define lamq_safe_tanh basalt_safe_tanh
        #define lamq_softcap basalt_softcap
        #define lamq_load_u32 basalt_load_u32
        #define lamq_load_i32 basalt_load_i32
        #define lamq_load_f32 basalt_load_f32

        template <typename PKV, typename PSC>
        inline float lamq_dequant_kv(
            PKV kv_pool, PSC kv_scales, ulong tok_head, uint col,
            uint head_dim, uint n_groups, uint group_size, int kv_mode
        ) {
            if (kv_mode == 0) {
                return float(kv_pool[tok_head * ulong(head_dim) + ulong(col)]);
            }
            const ulong sc_idx = tok_head * ulong(n_groups) + ulong(col / group_size);
            const float sc = float(kv_scales[sc_idx]);
            if (kv_mode == 1) {
                return float(int(kv_pool[tok_head * ulong(head_dim) + ulong(col)])) * sc;
            }
            const ulong packed_cols = ulong((head_dim + 1u) >> 1u);
            const uint packed = uint(kv_pool[tok_head * packed_cols + ulong(col >> 1u)]);
            const uint nibble = ((col & 1u) != 0u) ? (packed >> 4u) : (packed & 0xFu);
            return float(int(nibble) - 8) * sc;
        }

        template <typename PBT>
        inline bool lamq_valid_paged_blk(
            PBT block_table, ulong bt_row, uint k_idx, uint block_size, uint max_blocks
        ) {
            const uint blk_idx = k_idx / block_size;
            return (blk_idx < max_blocks) && (lamq_load_i32(block_table, bt_row + ulong(blk_idx)) >= 0);
        }

        template <typename PKV, typename PSC, typename PBT>
        inline float lamq_load_paged_kv(
            PKV kv_pool, PSC kv_scales, PBT block_table,
            ulong bt_row, uint k_idx, uint block_size, uint max_blocks, uint n_kv_heads, uint kvh,
            ulong kv_plane, uint col, uint head_dim, uint n_groups, uint group_size, int kv_mode
        ) {
            const uint blk_idx = k_idx / block_size;
            if (blk_idx >= max_blocks) { return 0.0f; }
            const uint blk_off = k_idx - blk_idx * block_size;
            const int phys_blk = lamq_load_i32(block_table, bt_row + ulong(blk_idx));
            if (phys_blk < 0) { return 0.0f; }
            const ulong pt = ulong(phys_blk) * ulong(block_size) + ulong(blk_off);
            const ulong head_off = (pt * 2ul + kv_plane) * ulong(n_kv_heads) + ulong(kvh);
            return lamq_dequant_kv(kv_pool, kv_scales, head_off, col, head_dim, n_groups, group_size, kv_mode);
        }
        """
    )

    static let splitKDirectKernel = MLXFast.metalKernel(
        name: "lamq_paged_splitk_direct",
        inputNames: ["q", "kv_pool", "kv_scales", "block_table", "seq_lens", "q_pos0", "meta", "params"],
        outputNames: ["out"],
        source: splitKDirectSource, header: header, ensureRowContiguous: true
    )

    static let splitKKernel = MLXFast.metalKernel(
        name: "lamq_paged_splitk_part",
        inputNames: ["q", "kv_pool", "kv_scales", "block_table", "seq_lens", "q_pos0", "meta", "params"],
        outputNames: ["part_m", "part_l", "part_o"],
        source: splitKPartSource, header: header, ensureRowContiguous: true
    )

    static let splitKReduceKernel = MLXFast.metalKernel(
        name: "lamq_paged_splitk_reduce",
        inputNames: ["part_m", "part_l", "part_o", "meta"],
        outputNames: ["out"],
        source: splitKReduceSource, header: header, ensureRowContiguous: true
    )

    static let flashPrefillKernel = MLXFast.metalKernel(
        name: "lamq_paged_flash_prefill",
        inputNames: ["q", "kv_pool", "kv_scales", "block_table", "seq_lens", "q_pos0", "meta", "params"],
        outputNames: ["out"],
        source: flashPrefillSource, header: header, ensureRowContiguous: true
    )
}

extension LAMQPagedFlashSDPAMSL {
    private static let splitKDecodeBody = """
        const uint seqT = lamq_load_u32(meta, 0u), seqQ = lamq_load_u32(meta, 1u);
        const uint n_heads = lamq_load_u32(meta, 2u), n_kv_heads = lamq_load_u32(meta, 3u);
        const uint block_size = lamq_load_u32(meta, 4u), max_blocks = lamq_load_u32(meta, 5u);
        const uint n_splits = lamq_load_u32(meta, 6u), n_gqa_tiles = lamq_load_u32(meta, 7u);
        const uint group_size = lamq_load_u32(meta, 8u), n_groups = lamq_load_u32(meta, 9u);
        const uint window_size = lamq_load_u32(meta, 10u);
        const float attn_scale = lamq_load_f32(params, 0u), softcap = lamq_load_f32(params, 1u);

        const uint t_global = threadgroup_position_in_grid.y;
        const uint z_idx = threadgroup_position_in_grid.z;
        if (t_global >= seqT || z_idx >= n_kv_heads * n_gqa_tiles * n_splits) { return; }

        const uint kvh = z_idx / (n_gqa_tiles * n_splits);
        const uint rem = z_idx - kvh * (n_gqa_tiles * n_splits);
        const uint gqa_tile_idx = rem / n_splits, split_id = rem - gqa_tile_idx * n_splits;
        const uint b = t_global / seqQ, lt = t_global - b * seqQ;
        const uint g0 = gqa_tile_idx * uint(GQA_TILE);
        const uint g_count = min(uint(GQA_TILE), uint(GQA_GROUP) - g0);
        const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;

        const uint kv_len = lamq_load_u32(seq_lens, ulong(b));
        const uint q_pos = lamq_load_u32(q_pos0, ulong(b)) + lt;
        const ulong bt_row = ulong(b) * ulong(max_blocks);

        uint j_lo = 0u;
        if (HAS_WINDOW != 0) {
            const int min_pos = int(q_pos) + 1 - int(window_size);
            j_lo = (min_pos > 0) ? uint(min_pos) : 0u;
        }
        const uint j_hi = (IS_CAUSAL != 0) ? min(kv_len, q_pos + 1u) : kv_len;
        const uint span = (j_hi > j_lo) ? (j_hi - j_lo) : 0u;
        const uint chunk = (span + n_splits - 1u) / n_splits;
        const uint sbeg = min(j_hi, j_lo + split_id * chunk);
        const uint send = min(j_hi, sbeg + chunk);

        float qv[GQA_TILE * D_CHUNKS], acc[GQA_TILE * D_CHUNKS], m_loc[GQA_TILE], l_loc[GQA_TILE];
        for (uint g = 0u; g < uint(GQA_TILE); ++g) {
            m_loc[g] = -INFINITY; l_loc[g] = 0.0f;
            const uint h = kvh * uint(GQA_GROUP) + g0 + g;
            const ulong q_row = ((ulong(b) * ulong(n_heads) + ulong(h)) * ulong(seqQ) + ulong(lt)) * ulong(HEAD_DIM);
            for (uint c = 0u; c < uint(D_CHUNKS); ++c) {
                const uint col = c * 32u + lane;
                const bool active = (g < g_count) && (col < uint(HEAD_DIM));
                qv[g * uint(D_CHUNKS) + c] = active ? (float(q[q_row + ulong(col)]) * attn_scale) : 0.0f;
                acc[g * uint(D_CHUNKS) + c] = 0.0f;
            }
        }

        constexpr uint TG_STRIDE = uint(D_CHUNKS) * 32u;
        threadgroup float tg_k[TILE_K * D_CHUNKS * 32], tg_v[TILE_K * D_CHUNKS * 32];
        threadgroup uint tg_valid[TILE_K];

        for (uint tile0 = sbeg; tile0 < send; tile0 += uint(TILE_K)) {
            const uint r_hi = min(uint(TILE_K), send - tile0);
            for (uint r = simd; r < r_hi; r += 4u) {
                const uint j_cur = tile0 + r;
                const uint blk_idx = j_cur / block_size, blk_off = j_cur - blk_idx * block_size;
                const int phys_blk = (blk_idx < max_blocks) ? lamq_load_i32(block_table, bt_row + ulong(blk_idx)) : -1;
                const ulong pt = (phys_blk >= 0) ? (ulong(phys_blk) * ulong(block_size) + ulong(blk_off)) : 0ul;
                const ulong k_head = (pt * 2ul) * ulong(n_kv_heads) + ulong(kvh);
                const ulong v_head = (pt * 2ul + 1ul) * ulong(n_kv_heads) + ulong(kvh);
                for (uint c = 0u; c < uint(D_CHUNKS); ++c) {
                    const uint col = c * 32u + lane;
                    const bool ok = (phys_blk >= 0) && (col < uint(HEAD_DIM));
                    tg_k[r * TG_STRIDE + col] = ok ? lamq_dequant_kv(kv_pool, kv_scales, k_head, col, uint(HEAD_DIM), n_groups, group_size, KV_MODE) : 0.0f;
                    tg_v[r * TG_STRIDE + col] = ok ? lamq_dequant_kv(kv_pool, kv_scales, v_head, col, uint(HEAD_DIM), n_groups, group_size, KV_MODE) : 0.0f;
                }
                if (lane == 0u) { tg_valid[r] = (phys_blk >= 0) ? 1u : 0u; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = simd; r < r_hi; r += 4u) {
                const bool k_valid = (tg_valid[r] != 0u);
                for (uint g = 0u; g < g_count; ++g) {
                    float dot_part = 0.0f;
                    for (uint c = 0u; c < uint(D_CHUNKS); ++c) {
                        dot_part = fma(qv[g * uint(D_CHUNKS) + c], tg_k[r * TG_STRIDE + c * 32u + lane], dot_part);
                    }
                    float score = simd_sum(dot_part);
                    if (HAS_SOFTCAP != 0) { score = lamq_softcap(score, softcap); }
                    score = k_valid ? (score * LAMQ_LOG2E) : -INFINITY;
                    const float m_prev = m_loc[g], m_new = lamq_nan_max(m_prev, score);
                    const bool bad = lamq_is_nan(m_new), active = bad || (m_new > -INFINITY);
                    const float alpha = bad ? NAN : ((m_prev > -INFINITY && active) ? exp2(clamp(m_prev - m_new, -80.0f, 0.0f)) : 0.0f);
                    const float p_w = bad ? NAN : ((active && score > -INFINITY) ? exp2(clamp(score - m_new, -80.0f, 0.0f)) : 0.0f);
                    l_loc[g] = l_loc[g] * alpha + p_w;
                    m_loc[g] = m_new;
                    for (uint c = 0u; c < uint(D_CHUNKS); ++c) {
                        acc[g * uint(D_CHUNKS) + c] = fma(p_w, tg_v[r * TG_STRIDE + c * 32u + lane], acc[g * uint(D_CHUNKS) + c] * alpha);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float tg_m[4], tg_l[4], tg_a[4 * D_CHUNKS * 32];
        for (uint g = 0u; g < g_count; ++g) {
            if (lane == 0u) { tg_m[simd] = m_loc[g]; tg_l[simd] = l_loc[g]; }
            for (uint c = 0u; c < uint(D_CHUNKS); ++c) { tg_a[(simd * uint(D_CHUNKS) + c) * 32u + lane] = acc[g * uint(D_CHUNKS) + c]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd == 0u) {
                float m_all = -INFINITY; bool bad = false;
                for (uint s = 0u; s < 4u; ++s) {
                    const float ms = tg_m[s], ls = tg_l[s];
                    if (lamq_is_nan(ms) || lamq_is_nan(ls)) { bad = true; } else if (ls > 0.0f) { m_all = max(m_all, ms); }
                }
                float l_all = 0.0f, sc_arr[4];
                for (uint s = 0u; s < 4u; ++s) {
                    const float ls = tg_l[s];
                    sc_arr[s] = (!bad && ls > 0.0f && m_all > -INFINITY) ? ((tg_m[s] == m_all) ? 1.0f : exp2(clamp(tg_m[s] - m_all, -80.0f, 0.0f))) : 0.0f;
                    l_all += ls * sc_arr[s];
                }
                const uint h = kvh * uint(GQA_GROUP) + g0 + g;
        """

    private static let splitKDirectTail = """
                for (uint c = 0u; c < uint(D_CHUNKS); ++c) {
                    float a_all = 0.0f;
                    if (!bad && l_all > 0.0f) {
                        for (uint s = 0u; s < 4u; ++s) {
                            if (sc_arr[s] > 0.0f) { a_all = fma(tg_a[(s * uint(D_CHUNKS) + c) * 32u + lane], sc_arr[s], a_all); }
                        }
                    }
                    const uint col = c * 32u + lane;
                    if (col < uint(HEAD_DIM)) {
                        const float final_val = bad ? NAN : ((l_all > 0.0f) ? lamq_safe_div(a_all, l_all) : 0.0f);
                        const ulong out_row = ((ulong(b) * ulong(n_heads) + ulong(h)) * ulong(seqQ) + ulong(lt)) * ulong(HEAD_DIM);
                        out[out_row + ulong(col)] = static_cast<T>(final_val);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """

    private static let splitKPartTail = """
                const ulong part_idx = (ulong(split_id) * ulong(seqT) + ulong(t_global)) * ulong(n_heads) + ulong(h);
                if (lane == 0u) { part_m[part_idx] = bad ? NAN : m_all; part_l[part_idx] = bad ? NAN : l_all; }
                for (uint c = 0u; c < uint(D_CHUNKS); ++c) {
                    float a_all = 0.0f;
                    if (!bad && l_all > 0.0f) {
                        for (uint s = 0u; s < 4u; ++s) {
                            if (sc_arr[s] > 0.0f) { a_all = fma(tg_a[(s * uint(D_CHUNKS) + c) * 32u + lane], sc_arr[s], a_all); }
                        }
                    }
                    const uint col = c * 32u + lane;
                    if (col < uint(HEAD_DIM)) {
                        part_o[part_idx * ulong(HEAD_DIM) + ulong(col)] = bad ? NAN : a_all;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """

    static let splitKDirectSource = splitKDecodeBody + "\n" + splitKDirectTail
    static let splitKPartSource = splitKDecodeBody + "\n" + splitKPartTail

    static let splitKReduceSource = """
        const uint seqT = lamq_load_u32(meta, 0u), seqQ = lamq_load_u32(meta, 1u);
        const uint n_heads = lamq_load_u32(meta, 2u), n_splits = lamq_load_u32(meta, 6u);
        const uint t_global = threadgroup_position_in_grid.y, h = threadgroup_position_in_grid.z;
        if (t_global >= seqT || h >= n_heads) { return; }

        const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint b = t_global / seqQ, lt = t_global - b * seqQ;
        float m_s = -INFINITY, l_s = 0.0f, a_s[D_CHUNKS];
        for (uint c = 0u; c < uint(D_CHUNKS); ++c) { a_s[c] = 0.0f; }
        bool bad_s = false;

        for (uint s = simd; s < n_splits; s += 4u) {
            const ulong idx = (ulong(s) * ulong(seqT) + ulong(t_global)) * ulong(n_heads) + ulong(h);
            const float ms = part_m[idx], ls = part_l[idx];
            if (lamq_is_nan(ms) || lamq_is_nan(ls)) {
                bad_s = true;
            } else if (ls > 0.0f) {
                const float m_new = max(m_s, ms);
                const float al = (l_s > 0.0f) ? ((m_s == m_new) ? 1.0f : exp2(clamp(m_s - m_new, -80.0f, 0.0f))) : 0.0f;
                const float be = (ms == m_new) ? 1.0f : exp2(clamp(ms - m_new, -80.0f, 0.0f));
                l_s = l_s * al + ls * be; m_s = m_new;
                for (uint c = 0u; c < uint(D_CHUNKS); ++c) {
                    const uint col = c * 32u + lane;
                    const float po = (col < uint(HEAD_DIM)) ? part_o[idx * ulong(HEAD_DIM) + ulong(col)] : 0.0f;
                    a_s[c] = fma(po, be, a_s[c] * al);
                }
            }
        }

        threadgroup float tg_m[4], tg_l[4], tg_a[4 * D_CHUNKS * 32];
        if (lane == 0u) { tg_m[simd] = bad_s ? NAN : m_s; tg_l[simd] = bad_s ? NAN : l_s; }
        for (uint c = 0u; c < uint(D_CHUNKS); ++c) { tg_a[(simd * uint(D_CHUNKS) + c) * 32u + lane] = a_s[c]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd == 0u) {
            float m_all = -INFINITY; bool bad = false;
            for (uint s = 0u; s < 4u; ++s) {
                const float ms = tg_m[s], ls = tg_l[s];
                if (lamq_is_nan(ms) || lamq_is_nan(ls)) { bad = true; } else if (ls > 0.0f) { m_all = max(m_all, ms); }
            }
            float l_all = 0.0f, sc_arr[4];
            for (uint s = 0u; s < 4u; ++s) {
                const float ls = tg_l[s];
                sc_arr[s] = (!bad && ls > 0.0f && m_all > -INFINITY) ? ((tg_m[s] == m_all) ? 1.0f : exp2(clamp(tg_m[s] - m_all, -80.0f, 0.0f))) : 0.0f;
                l_all += ls * sc_arr[s];
            }
            const ulong out_row = ((ulong(b) * ulong(n_heads) + ulong(h)) * ulong(seqQ) + ulong(lt)) * ulong(HEAD_DIM);
            for (uint c = 0u; c < uint(D_CHUNKS); ++c) {
                float a_all = 0.0f;
                if (!bad && l_all > 0.0f) {
                    for (uint s = 0u; s < 4u; ++s) {
                        if (sc_arr[s] > 0.0f) { a_all = fma(tg_a[(s * uint(D_CHUNKS) + c) * 32u + lane], sc_arr[s], a_all); }
                    }
                }
                const float final_val = bad ? NAN : ((l_all > 0.0f) ? lamq_safe_div(a_all, l_all) : 0.0f);
                const uint col = c * 32u + lane;
                if (col < uint(HEAD_DIM)) { out[out_row + ulong(col)] = static_cast<T>(final_val); }
            }
        }
        """
}

extension LAMQPagedFlashSDPAMSL {
    static let flashPrefillSource = """
        const uint seqQ = lamq_load_u32(meta, 1u), n_heads = lamq_load_u32(meta, 2u), n_kv_heads = lamq_load_u32(meta, 3u);
        const uint block_size = lamq_load_u32(meta, 4u), max_blocks = lamq_load_u32(meta, 5u), n_qblocks = lamq_load_u32(meta, 6u);
        const uint batch = lamq_load_u32(meta, 7u), group_size = lamq_load_u32(meta, 8u), n_groups = lamq_load_u32(meta, 9u);
        const uint window_size = lamq_load_u32(meta, 10u);
        const float attn_scale = lamq_load_f32(params, 0u), softcap = lamq_load_f32(params, 1u);

        const uint y_idx = threadgroup_position_in_grid.y, z_idx = threadgroup_position_in_grid.z;
        if (y_idx >= batch * uint(GQA_GROUP) || z_idx >= n_kv_heads * n_qblocks) { return; }

        const uint b = y_idx / uint(GQA_GROUP), g = y_idx - b * uint(GQA_GROUP);
        const uint kvh = z_idx / n_qblocks, qb = z_idx - kvh * n_qblocks;
        const uint h = kvh * uint(GQA_GROUP) + g, q0 = qb * 32u;
        const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = simd * 32u + lane;
        const uint kv_len = lamq_load_u32(seq_lens, ulong(b)), qp0 = lamq_load_u32(q_pos0, ulong(b));

        const uint qid = lane >> 2u;
        const uint fm = (qid & 4u) + ((lane / 2u) % 4u);
        const uint fn = (qid & 2u) * 2u + (lane % 2u) * 2u;
        const uint q_t = q0 + simd * 8u + fm, q_pos = qp0 + q_t;

        constexpr uint D_PAD = uint(TD) * 8u, LD_KV = D_PAD + 8u, TK = uint(BK) / 8u;
        constexpr uint TG_ROWS = (uint(BK) >= 32u) ? uint(BK) : 32u;
        threadgroup half tg_kv[TG_ROWS * LD_KV];

        const ulong q_head_base = (ulong(b) * ulong(n_heads) + ulong(h)) * ulong(seqQ);
        for (uint idx = tid; idx < 32u * D_PAD; idx += 128u) {
            const uint qt_l = idx / D_PAD, col = idx - qt_l * D_PAD, q_row = q0 + qt_l;
            const bool ok = (q_row < seqQ) && (col < uint(HEAD_DIM));
            tg_kv[qt_l * LD_KV + col] = ok ? half(float(q[(q_head_base + ulong(q_row)) * ulong(HEAD_DIM) + ulong(col)])) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 Qm[TD];
        for (uint d8 = 0u; d8 < uint(TD); ++d8) {
            simdgroup_load(Qm[d8], tg_kv + (simd * 8u) * LD_KV + d8 * 8u, ulong(LD_KV), ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_row = -INFINITY, l_row = 0.0f;
        simdgroup_float8x8 O[TD];
        for (uint d8 = 0u; d8 < uint(TD); ++d8) { O[d8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }

        const uint q_pos_min = qp0 + q0, q_pos_max = qp0 + min(q0 + 31u, seqQ - 1u);
        uint k_lo = 0u;
        if (HAS_WINDOW != 0) {
            const int min_pos = int(q_pos_min) + 1 - int(window_size);
            k_lo = (min_pos > 0) ? uint(min_pos) : 0u;
        }
        const uint k_hi = (IS_CAUSAL != 0) ? min(kv_len, q_pos_max + 1u) : kv_len;
        const ulong bt_row = ulong(b) * ulong(max_blocks);

        for (uint k0 = k_lo; k0 < k_hi; k0 += uint(BK)) {
            for (uint idx = tid; idx < uint(BK) * D_PAD; idx += 128u) {
                const uint kt_l = idx / D_PAD, col = idx - kt_l * D_PAD, kj = k0 + kt_l;
                const bool ok = (kj < k_hi) && (col < uint(HEAD_DIM));
                const float kv = ok ? lamq_load_paged_kv(kv_pool, kv_scales, block_table, bt_row, kj, block_size, max_blocks, n_kv_heads, kvh, 0ul, col, uint(HEAD_DIM), n_groups, group_size, KV_MODE) : 0.0f;
                tg_kv[kt_l * LD_KV + col] = half(kv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 S[TK];
            for (uint kb = 0u; kb < TK; ++kb) { S[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
            for (uint d8 = 0u; d8 < uint(TD); ++d8) {
                for (uint kb = 0u; kb < TK; ++kb) {
                    simdgroup_half8x8 Km;
                    simdgroup_load(Km, tg_kv + (kb * 8u) * LD_KV + d8 * 8u, ulong(LD_KV), ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(S[kb], Qm[d8], Km, S[kb]);
                }
            }

            float m_tile = -INFINITY;
            float2 sv[TK];
            for (uint kb = 0u; kb < TK; ++kb) {
                const uint k_a = k0 + kb * 8u + fn, k_b = k_a + 1u;
                const bool valid_a = (q_t < seqQ) && (k_a < k_hi) && (IS_CAUSAL == 0 || k_a <= q_pos) && (HAS_WINDOW == 0 || (int(q_pos) - int(k_a)) < int(window_size)) && lamq_valid_paged_blk(block_table, bt_row, k_a, block_size, max_blocks);
                const bool valid_b = (q_t < seqQ) && (k_b < k_hi) && (IS_CAUSAL == 0 || k_b <= q_pos) && (HAS_WINDOW == 0 || (int(q_pos) - int(k_b)) < int(window_size)) && lamq_valid_paged_blk(block_table, bt_row, k_b, block_size, max_blocks);
                float sa = valid_a ? (S[kb].thread_elements()[0] * attn_scale) : 0.0f;
                float sb = valid_b ? (S[kb].thread_elements()[1] * attn_scale) : 0.0f;
                if (HAS_SOFTCAP != 0) {
                    if (valid_a) { sa = lamq_softcap(sa, softcap); }
                    if (valid_b) { sb = lamq_softcap(sb, softcap); }
                }
                sa = valid_a ? (sa * LAMQ_LOG2E) : -INFINITY;
                sb = valid_b ? (sb * LAMQ_LOG2E) : -INFINITY;
                sv[kb] = float2(sa, sb);
                m_tile = lamq_nan_max(m_tile, lamq_nan_max(sa, sb));
            }
            m_tile = lamq_nan_max(m_tile, simd_shuffle_xor(m_tile, ushort(1u)));
            m_tile = lamq_nan_max(m_tile, simd_shuffle_xor(m_tile, ushort(8u)));

            const float m_new = lamq_nan_max(m_row, m_tile);
            const bool bad_row = lamq_is_nan(m_new), active_row = bad_row || (m_new > -INFINITY);
            const float alpha = bad_row ? NAN : ((m_row > -INFINITY && active_row) ? exp2(clamp(m_row - m_new, -80.0f, 0.0f)) : 0.0f);
            l_row *= alpha;
            for (uint d8 = 0u; d8 < uint(TD); ++d8) { O[d8].thread_elements()[0] *= alpha; O[d8].thread_elements()[1] *= alpha; }

            float l_tile = 0.0f;
            simdgroup_half8x8 Pm[TK];
            for (uint kb = 0u; kb < TK; ++kb) {
                const float px = bad_row ? NAN : ((active_row && sv[kb].x > -INFINITY) ? exp2(clamp(sv[kb].x - m_new, -80.0f, 0.0f)) : 0.0f);
                const float py = bad_row ? NAN : ((active_row && sv[kb].y > -INFINITY) ? exp2(clamp(sv[kb].y - m_new, -80.0f, 0.0f)) : 0.0f);
                l_tile += px + py;
                Pm[kb].thread_elements()[0] = half(px);
                Pm[kb].thread_elements()[1] = half(py);
            }
            l_tile += simd_shuffle_xor(l_tile, ushort(1u));
            l_tile += simd_shuffle_xor(l_tile, ushort(8u));
            l_row += l_tile; m_row = m_new;

            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < uint(BK) * D_PAD; idx += 128u) {
                const uint kt_l = idx / D_PAD, col = idx - kt_l * D_PAD, kj = k0 + kt_l;
                const bool ok = (kj < k_hi) && (col < uint(HEAD_DIM));
                const float vv = ok ? lamq_load_paged_kv(kv_pool, kv_scales, block_table, bt_row, kj, block_size, max_blocks, n_kv_heads, kvh, 1ul, col, uint(HEAD_DIM), n_groups, group_size, KV_MODE) : 0.0f;
                tg_kv[kt_l * LD_KV + col] = half(vv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kb = 0u; kb < TK; ++kb) {
                for (uint d8 = 0u; d8 < uint(TD); ++d8) {
                    simdgroup_half8x8 Vm;
                    simdgroup_load(Vm, tg_kv + (kb * 8u) * LD_KV + d8 * 8u, ulong(LD_KV), ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(O[d8], Pm[kb], Vm, O[d8]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (q_t < seqQ) {
            const bool bad = lamq_is_nan(l_row) || lamq_is_nan(m_row);
            const ulong out_row = ((ulong(b) * ulong(n_heads) + ulong(h)) * ulong(seqQ) + ulong(q_t)) * ulong(HEAD_DIM);
            for (uint d8 = 0u; d8 < uint(TD); ++d8) {
                const float v0 = bad ? NAN : ((l_row > 0.0f) ? lamq_safe_div(O[d8].thread_elements()[0], l_row) : 0.0f);
                const float v1 = bad ? NAN : ((l_row > 0.0f) ? lamq_safe_div(O[d8].thread_elements()[1], l_row) : 0.0f);
                const uint col = d8 * 8u + fn;
                if (col < uint(HEAD_DIM)) { out[out_row + ulong(col)] = static_cast<T>(v0); }
                if (col + 1u < uint(HEAD_DIM)) { out[out_row + ulong(col + 1u)] = static_cast<T>(v1); }
            }
        }
        """
}
