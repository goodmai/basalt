import BasaltCore
import Foundation
import MLX

extension UzuSplitKVAttentionKernel {
    static let matrixKernel = MLXFast.metalKernel(
        name: "uzu_attention_matrix",
        inputNames: [
            "query_codes", "query_scales",
            "key_codes", "key_scales",
            "value_codes", "value_scales",
            "selected_blocks", "trie", "gate", "sinks", "params", "shapes",
        ],
        outputNames: ["output", "partial_maxs", "partial_sums"],
        source: UzuSplitKVAttentionMatrixMSL.matrixSource,
        header: UzuSplitKVAttentionMSL.header,
        ensureRowContiguous: true
    )

    static let blockScoreKernel = MLXFast.metalKernel(
        name: "uzu_attention_block_score",
        inputNames: ["query_codes", "query_scales", "key_codes", "key_scales", "trie", "shapes"],
        outputNames: ["scores"],
        source: UzuSplitKVAttentionMatrixMSL.blockScoreSource,
        header: UzuSplitKVAttentionMSL.header,
        ensureRowContiguous: true
    )
}

enum UzuSplitKVAttentionMatrixMSL {
    static let blockScoreSource = """
        const uint first_row = basalt_load_u32(shapes, 0ul);
        const uint row_count = basalt_load_u32(shapes, 1ul);
        const uint query_rows = basalt_load_u32(shapes, 2ul);
        const uint prefix_tokens = basalt_load_u32(shapes, 3ul);
        const uint cached_block_row = basalt_load_u32(shapes, 4ul);
        const uint candidate_blocks = basalt_load_u32(shapes, 5ul);
        const uint compression_ratio = basalt_load_u32(shapes, 6ul);
        const uint total_key_slots = basalt_load_u32(shapes, 7ul);
        const uint cached_blocks = prefix_tokens / compression_ratio;

        const uint block_group = threadgroup_position_in_grid.x;
        const uint row_group = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        const uint row_base = row_group * 8u;
        const uint block_base = block_group * 32u + sg * 8u;
        if (row_base >= row_count) { return; }

        threadgroup half tg_q[8u * 40u];
        threadgroup half tg_k[32u * 40u];
        threadgroup float tg_dot[4u * 64u];
        threadgroup float tg_accum[4u * 64u];

        for (uint h = 0u; h < uint(NUM_HEADS); ++h) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k_base = 0u; k_base < uint(HEAD_DIM); k_base += 32u) {
                for (uint idx = tid; idx < 8u * 32u; idx += 128u) {
                    const uint r = idx / 32u;
                    const uint c = idx % 32u;
                    const uint q_row = row_base + r;
                    const bool ok = (q_row < row_count) && (k_base + c < uint(HEAD_DIM));
                    const ulong q_off = (ulong(h) * ulong(query_rows) + ulong(first_row + q_row)) * ulong(HEAD_DIM) + ulong(k_base + c);
                    tg_q[r * 40u + c] = ok ? half(float(query_codes[q_off])) : half(0.0h);
                }
                for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
                    const uint b = idx / 32u;
                    const uint c = idx % 32u;
                    const uint cand = block_group * 32u + b;
                    const bool ok = (cand < candidate_blocks) && (k_base + c < uint(HEAD_DIM));
                    const uint slot = !ok ? 0u : (cand < cached_blocks
                        ? (cached_block_row + cand)
                        : (IS_TRIE ? (cand - cached_blocks) : ((cand + 1u) * compression_ratio - 1u - prefix_tokens)));
                    const bool slot_ok = ok && (slot < total_key_slots);
                    tg_k[b * 40u + c] = slot_ok ? half(float(key_codes[ulong(slot) * ulong(HEAD_DIM) + ulong(k_base + c)])) : half(0.0h);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 a_mat;
                    simdgroup_half8x8 b_mat;
                    simdgroup_load(a_mat, tg_q + kk, 40ul, ulong2(0ul, 0ul), false);
                    simdgroup_load(b_mat, tg_k + (sg * 8u) * 40ul + kk, 40ul, ulong2(0ul, 0ul), true);
                    simdgroup_multiply_accumulate(acc, a_mat, b_mat, acc);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            simdgroup_store(acc, tg_dot + sg * 64u, 8ul, ulong2(0ul, 0ul), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint idx = pass * 32u + lane;
                const uint r = idx / 8u;
                const uint q_row = row_base + r;
                const float q_sc = q_row < row_count
                    ? basalt_load_f32(query_scales, ulong(h) * ulong(query_rows) + ulong(first_row + q_row))
                    : 0.0f;
                const float dot_val = tg_dot[sg * 64u + idx];
                const float prev = (h == 0u) ? 0.0f : tg_accum[sg * 64u + idx];
                tg_accum[sg * 64u + idx] = fma(q_sc, metal::max(dot_val, 0.0f), prev);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint idx = pass * 32u + lane;
            const uint r = idx / 8u;
            const uint c = idx % 8u;
            const uint q_row = row_base + r;
            const uint key = block_base + c;
            if (q_row < row_count && key < candidate_blocks) {
                const uint slot = key < cached_blocks
                    ? (cached_block_row + key)
                    : (IS_TRIE ? (key - cached_blocks) : ((key + 1u) * compression_ratio - 1u - prefix_tokens));
                bool visible = key < ((prefix_tokens + first_row + q_row + 1u) / compression_ratio);
                if (IS_TRIE && key >= cached_blocks) {
                    const ulong node_base = ulong(key - cached_blocks) * 4ul;
                    const uint t_start = basalt_load_u32(trie, node_base);
                    const uint t_end = basalt_load_u32(trie, node_base + 1ul);
                    const uint t_height = basalt_load_u32(trie, node_base + 2ul);
                    const uint query = first_row + q_row;
                    visible = ((prefix_tokens + t_height + 1u) % compression_ratio == 0u)
                        && (query >= t_start) && (query <= t_end);
                }
                const float final_val = (visible && slot < total_key_slots)
                    ? (tg_accum[sg * 64u + idx] * basalt_load_f32(key_scales, ulong(slot)))
                    : -INFINITY;
                scores[ulong(q_row) * ulong(candidate_blocks) + ulong(key)] = static_cast<T>(final_val);
            }
        }
        """

    static let matrixSource = """
        const uint q_len = basalt_load_u32(shapes, 0ul);
        const uint k_len = basalt_load_u32(shapes, 1ul);
        const uint prefix_len = basalt_load_u32(shapes, 2ul);
        const uint gqa_factor = basalt_load_u32(shapes, 3ul);
        const uint query_tiles = basalt_load_u32(shapes, 4ul);
        const uint num_splits = basalt_load_u32(shapes, 5ul);
        const uint padded_rows = basalt_load_u32(shapes, 6ul);
        const uint o_stride_h = basalt_load_u32(shapes, 7ul);
        const uint o_stride_q = basalt_load_u32(shapes, 8ul);
        const uint ring_offset = IS_RING ? basalt_load_u32(shapes, 9ul) : 0u;
        const uint window_size = basalt_load_u32(shapes, 10ul);
        const uint gate_row_stride = basalt_load_u32(shapes, 11ul);
        const uint blocks_per_query = basalt_load_u32(shapes, 12ul);
        const uint compression_ratio = basalt_load_u32(shapes, 13ul);
        const float attn_scale = basalt_load_f32(params, 0ul);

        constexpr uint BK = 16u;
        constexpr uint SLICES = HEAD_DIM < 128 ? 1u : uint(HEAD_DIM / 128);
        constexpr uint BANDS = 4u / SLICES;
        constexpr uint BLOCK_ROWS = BANDS * 8u;
        constexpr uint SLICE_D = uint(HEAD_DIM) / SLICES;
        constexpr uint TD = SLICE_D / 8u;
        constexpr uint LD_KV = uint(HEAD_DIM) + 8u;

        const uint tile_split_idx = threadgroup_position_in_grid.x;
        const uint kv_head = threadgroup_position_in_grid.y;
        const uint query_tile = tile_split_idx % query_tiles;
        const uint split = tile_split_idx / query_tiles;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        const uint band = sg / SLICES;
        const uint slice = sg % SLICES;

        const uint grouped_rows = gqa_factor * q_len;
        const uint query_row_step = IS_SPARSE ? q_len : 1u;
        const uint row_base = IS_SPARSE ? (query_tile + band * 8u * q_len) : (query_tile * BLOCK_ROWS + band * 8u);
        const uint last_row = IS_SPARSE ? ((gqa_factor - 1u) * q_len + query_tile) : (grouped_rows - 1u);
        const uint tile_first = IS_SPARSE ? query_tile : (query_tile * BLOCK_ROWS);
        const ulong q_group_off = ulong(kv_head) * ulong(grouped_rows);

        threadgroup float tg_scratch[4160];
        threadgroup half* tg_kv = reinterpret_cast<threadgroup half*>(tg_scratch);
        threadgroup float tg_scores[4u * 8u * 16u];
        threadgroup half tg_probs[4u * 8u * 16u];
        threadgroup float tg_stats[32u * 2u];
        threadgroup float tg_alpha[32u];
        threadgroup int tg_key_slots[16u];
        threadgroup float tg_key_scales[16u];
        threadgroup float tg_val_scales[16u];

        for (uint idx = tid; idx < BLOCK_ROWS * uint(HEAD_DIM); idx += 128u) {
            const uint r = idx / uint(HEAD_DIM);
            const uint c = idx % uint(HEAD_DIM);
            const uint g_row = tile_first + r * query_row_step;
            const bool ok = (g_row <= last_row) && (g_row < grouped_rows);
            tg_kv[r * LD_KV + c] = ok
                ? half(float(query_codes[(q_group_off + ulong(g_row)) * ulong(HEAD_DIM) + ulong(c)]))
                : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 Qm[TD];
        for (uint d8 = 0u; d8 < TD; ++d8) {
            simdgroup_load(Qm[d8], tg_kv + (band * 8u) * LD_KV + slice * SLICE_D + d8 * 8u, ulong(LD_KV), ulong2(0ul, 0ul), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint win = IS_SLIDING ? metal::max(1u, window_size) : UZU_INVALID_POS;
        const uint win_behind = IS_CAUSAL ? (win - 1u) : (win / 2u);
        const uint win_span = win_behind + (IS_CAUSAL ? 0u : (win / 2u)) + 1u;
        const uint tile_q_last = metal::min(tile_first + BLOCK_ROWS - 1u, grouped_rows - 1u);
        const bool one_head = (tile_first / q_len) == (tile_q_last / q_len);
        const uint q_range_x = (one_head && !IS_TRIE) ? (tile_first % q_len) : 0u;
        const uint q_range_y = one_head ? (tile_q_last % q_len) : (q_len - 1u);
        const UzuVisibleBlocks visible = uzu_make_visible_blocks(
            BK, !IS_SPARSE && IS_CAUSAL, IS_SLIDING, win_behind, prefix_len, ring_offset,
            IS_SPARSE || !(IS_RING || IS_SLIDING), q_range_x, q_range_y
        );

        const uint sp_tokens = IS_SPARSE
            ? (prefix_len + (IS_TRIE ? basalt_load_u32(trie, ulong(query_tile) * 4ul + 2ul) : query_tile) + 1u)
            : 0u;
        const uint sp_contig_blocks = IS_SPARSE ? ((IS_TRIE ? prefix_len : sp_tokens) / compression_ratio) : 0u;
        const uint sp_partial_count = IS_SPARSE ? (sp_tokens % compression_ratio) : 0u;
        const uint sp_block_keys = IS_SPARSE ? (blocks_per_query * compression_ratio) : 0u;
        const uint sp_key_count = IS_SPARSE ? (sp_block_keys + sp_partial_count) : 0u;
        const uint total_blocks = IS_SPARSE
            ? ((sp_key_count + BK - 1u) / BK)
            : uzu_count_until(visible, (k_len + BK - 1u) / BK);
        const uint2 split_blocks = uzu_split_range(visible, total_blocks, split, num_splits);

        const uint row_in_band = lane / 4u;
        const uint col_chunk = (lane % 4u) * 4u;
        const uint q_row_lane = metal::min(row_base + row_in_band * query_row_step, last_row);
        const uint q_pos_lane = q_row_lane % q_len;
        const uint q_height = (IS_TRIE && IS_SLIDING) ? basalt_load_u32(trie, ulong(q_pos_lane) * 4ul + 2ul) : q_pos_lane;
        const uint oldest_vis = uzu_oldest_visible(prefix_len, q_height, win_behind, IS_SLIDING);
        const float q_scale_lane = basalt_load_f32(query_scales, q_group_off + ulong(q_row_lane)) * attn_scale * BASALT_LOG2E;
        const uint fm = ((lane >> 2u) & 4u) + ((lane / 2u) % 4u);

        simdgroup_float8x8 O[TD];
        for (uint d8 = 0u; d8 < TD; ++d8) {
            O[d8] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        float m_row = -INFINITY;
        float l_row = 0.0f;

        for (uint blk = split_blocks.x; blk < split_blocks.y; ++blk) {
            const uint key_base = uzu_block_at(visible, blk) * BK;
            if (tid < BK) {
                const uint k = key_base + tid;
                int slot = -1;
                if (IS_SPARSE) {
                    if (k < sp_block_keys) {
                        const int blk_id = basalt_load_i32(selected_blocks, ulong(query_tile) * ulong(blocks_per_query) + ulong(k / compression_ratio));
                        if (blk_id >= 0 && uint(blk_id) < sp_contig_blocks) {
                            slot = int(uint(blk_id) * compression_ratio + (k % compression_ratio));
                        } else if (IS_TRIE && blk_id >= 0 && (uint(blk_id) - sp_contig_blocks) < q_len) {
                            const uint ni = uint(blk_id) - sp_contig_blocks;
                            const uint ns = basalt_load_u32(trie, ulong(ni) * 4ul);
                            const uint ne = basalt_load_u32(trie, ulong(ni) * 4ul + 1ul);
                            const uint nh = basalt_load_u32(trie, ulong(ni) * 4ul + 2ul);
                            if (((prefix_len + nh + 1u) % compression_ratio == 0u) && (query_tile >= ns) && (query_tile <= ne)) {
                                slot = basalt_load_i32(selected_blocks, ulong(q_len) * ulong(blocks_per_query) + ulong(ni) * ulong(compression_ratio) + ulong(k % compression_ratio));
                            }
                        }
                    } else if (k < sp_key_count) {
                        if (HAS_BLOCK_TOKEN_ROWS) {
                            const ulong row_off = ulong(q_len) * ulong(blocks_per_query) + ulong(query_tile) * ulong(compression_ratio) + ulong(compression_ratio - sp_partial_count + (k - sp_block_keys));
                            slot = basalt_load_i32(selected_blocks, row_off);
                        } else {
                            slot = int(sp_contig_blocks * compression_ratio + (k - sp_block_keys));
                        }
                    }
                } else if (k < k_len) {
                    slot = int(k);
                }
                if (slot >= 0 && uint(slot) < k_len) {
                    tg_key_slots[tid] = slot;
                    const uint sc_idx = uzu_kv_scale_index(uint(slot), kv_head, uint(NUM_KV_HEADS), 0u);
                    tg_key_scales[tid] = basalt_load_f32(key_scales, ulong(sc_idx));
                    tg_val_scales[tid] = basalt_load_f32(value_scales, ulong(sc_idx));
                } else {
                    tg_key_slots[tid] = -1;
                    tg_key_scales[tid] = 0.0f;
                    tg_val_scales[tid] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < BK * uint(HEAD_DIM); idx += 128u) {
                const uint k_l = idx / uint(HEAD_DIM);
                const uint c = idx % uint(HEAD_DIM);
                const int slot = tg_key_slots[k_l];
                if (slot >= 0) {
                    const ulong k_idx = uzu_kv_k_code_index(uint(slot), kv_head, c, uint(HEAD_DIM), uint(NUM_KV_HEADS), 0u);
                    tg_kv[k_l * LD_KV + c] = half(float(key_codes[k_idx]));
                } else {
                    tg_kv[k_l * LD_KV + c] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 S[2];
            S[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            S[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d8 = 0u; d8 < TD; ++d8) {
                for (uint kb = 0u; kb < 2u; ++kb) {
                    simdgroup_half8x8 Km;
                    simdgroup_load(Km, tg_kv + (kb * 8u) * LD_KV + slice * SLICE_D + d8 * 8u, ulong(LD_KV), ulong2(0ul, 0ul), true);
                    simdgroup_multiply_accumulate(S[kb], Qm[d8], Km, S[kb]);
                }
            }
            simdgroup_store(S[0], tg_scores + sg * 128u, 16ul, ulong2(0ul, 0ul), false);
            simdgroup_store(S[1], tg_scores + sg * 128u + 8u, 16ul, ulong2(0ul, 0ul), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < BK * uint(HEAD_DIM); idx += 128u) {
                const uint k_l = idx / uint(HEAD_DIM);
                const uint c = idx % uint(HEAD_DIM);
                const int slot = tg_key_slots[k_l];
                if (slot >= 0) {
                    const ulong v_idx = uzu_kv_v_code_index(uint(slot), kv_head, c, uint(HEAD_DIM), uint(NUM_KV_HEADS), 0u);
                    tg_kv[k_l * LD_KV + c] = half(float(int(value_codes[v_idx]) - 128));
                } else {
                    tg_kv[k_l * LD_KV + c] = half(0.0h);
                }
            }

            float sc_vec[4];
            float m_lane = -INFINITY;
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = col_chunk + j;
                float dot_sum = 0.0f;
                for (uint s = 0u; s < SLICES; ++s) {
                    dot_sum += tg_scores[(band * SLICES + s) * 128u + row_in_band * 16u + col];
                }
                bool vis = tg_key_slots[col] >= 0;
                if (vis && !IS_SPARSE) {
                    const uint key = key_base + col;
                    uint key_pos = uzu_position_of_key(key, k_len, prefix_len, ring_offset);
                    bool in_trie = true;
                    if (IS_TRIE && key >= prefix_len && key < k_len) {
                        const ulong nb = ulong(key - prefix_len) * 4ul;
                        const uint ts = basalt_load_u32(trie, nb);
                        const uint te = basalt_load_u32(trie, nb + 1ul);
                        in_trie = !IS_CAUSAL || (q_pos_lane >= ts && q_pos_lane <= te);
                        if (IS_SLIDING) {
                            key_pos = prefix_len + basalt_load_u32(trie, nb + 2ul);
                        }
                    }
                    const bool causal_ok = (!IS_CAUSAL || IS_TRIE) || (key_pos <= (prefix_len + q_height));
                    vis = causal_ok && uzu_window_sees(oldest_vis, key_pos, win_span) && in_trie;
                }
                const float sc = vis ? (dot_sum * q_scale_lane * tg_key_scales[col]) : -INFINITY;
                sc_vec[j] = sc;
                m_lane = basalt_nan_max(m_lane, sc);
            }
            m_lane = basalt_nan_max(m_lane, simd_shuffle_xor(m_lane, ushort(1u)));
            m_lane = basalt_nan_max(m_lane, simd_shuffle_xor(m_lane, ushort(2u)));
            const float m_new = basalt_nan_max(m_row, m_lane);
            const float alpha = l_row > 0.0f ? uzu_safe_exp2_diff(m_row, m_new) : 0.0f;
            float l_lane = 0.0f;
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = col_chunk + j;
                const float p = uzu_safe_exp2_diff(sc_vec[j], m_new);
                l_lane += p;
                if (slice == 0u) {
                    tg_probs[band * 128u + row_in_band * 16u + col] = half(p * tg_val_scales[col]);
                }
            }
            l_lane += simd_shuffle_xor(l_lane, ushort(1u));
            l_lane += simd_shuffle_xor(l_lane, ushort(2u));
            l_row = l_row * alpha + l_lane;
            m_row = m_new;
            if (slice == 0u && (lane % 4u) == 0u) {
                tg_alpha[band * 8u + row_in_band] = alpha;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float o_alpha = tg_alpha[band * 8u + fm];
            for (uint d8 = 0u; d8 < TD; ++d8) {
                O[d8].thread_elements()[0] *= o_alpha;
                O[d8].thread_elements()[1] *= o_alpha;
            }
            for (uint kb = 0u; kb < 2u; ++kb) {
                simdgroup_half8x8 Pm;
                simdgroup_load(Pm, tg_probs + band * 128u + kb * 8u, 16ul, ulong2(0ul, 0ul), false);
                for (uint d8 = 0u; d8 < TD; ++d8) {
                    simdgroup_half8x8 Vm;
                    simdgroup_load(Vm, tg_kv + (kb * 8u) * LD_KV + slice * SLICE_D + d8 * 8u, ulong(LD_KV), ulong2(0ul, 0ul), false);
                    simdgroup_multiply_accumulate(O[d8], Pm, Vm, O[d8]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint d8 = 0u; d8 < TD; ++d8) {
            simdgroup_store(O[d8], tg_scratch + (band * 8u) * uint(HEAD_DIM) + slice * SLICE_D + d8 * 8u, ulong(HEAD_DIM), ulong2(0ul, 0ul), false);
        }
        if (slice == 0u && (lane % 4u) == 0u) {
            tg_stats[(band * 8u + row_in_band) * 2u + 0u] = m_row;
            tg_stats[(band * 8u + row_in_band) * 2u + 1u] = l_row;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (IS_SPLIT) {
            for (uint idx = tid; idx < BLOCK_ROWS * uint(HEAD_DIM); idx += 128u) {
                const uint r = idx / uint(HEAD_DIM);
                const uint c = idx % uint(HEAD_DIM);
                const uint g_row = tile_first + r * query_row_step;
                if (g_row <= last_row && g_row < grouped_rows) {
                    const ulong p_row = (ulong(split) * ulong(NUM_KV_HEADS) + ulong(kv_head)) * ulong(padded_rows) + ulong(g_row);
                    output[p_row * ulong(HEAD_DIM) + ulong(c)] = static_cast<T>(tg_scratch[r * uint(HEAD_DIM) + c]);
                    if (c == 0u) {
                        partial_maxs[p_row] = tg_stats[r * 2u + 0u];
                        partial_sums[p_row] = tg_stats[r * 2u + 1u];
                    }
                }
            }
        } else {
            constexpr ushort VALUES_PER_LANE = HEAD_DIM / 32;
            for (uint r = sg; r < BLOCK_ROWS; r += 4u) {
                const uint g_row = tile_first + r * query_row_step;
                if (g_row <= last_row && g_row < grouped_rows) {
                    float rotated[VALUES_PER_LANE];
                    for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) {
                        rotated[vi] = tg_scratch[r * uint(HEAD_DIM) + uint(vi) * 32u + lane];
                    }
                    uzu_store_output_row<T, HEAD_DIM>(
                        ushort(lane), rotated, tg_stats[r * 2u + 0u], tg_stats[r * 2u + 1u],
                        sinks, HAS_SINKS, output, gate,
                        gqa_factor, q_len, o_stride_h, o_stride_q,
                        kv_head, g_row, gate_row_stride, HAS_GATE
                    );
                }
            }
        }
        """
}
