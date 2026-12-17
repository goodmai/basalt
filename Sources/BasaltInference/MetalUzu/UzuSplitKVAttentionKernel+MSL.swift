import BasaltCore
import Foundation
import MLX

extension UzuSplitKVAttentionKernel {
    static let vectorKernel = MLXFast.metalKernel(
        name: "uzu_attention_vector",
        inputNames: [
            "query_codes", "query_scales",
            "key_codes", "key_scales",
            "value_codes", "value_scales",
            "trie", "gate", "sinks", "params", "shapes",
        ],
        outputNames: ["output", "partial_maxs", "partial_sums"],
        source: UzuSplitKVAttentionMSL.vectorSource,
        header: UzuSplitKVAttentionMSL.header,
        ensureRowContiguous: true
    )

    static let matrixCombineKernel = MLXFast.metalKernel(
        name: "uzu_attention_matrix_combine",
        inputNames: ["partials", "partial_maxs", "partial_sums", "gate", "sinks", "params", "shapes"],
        outputNames: ["output"],
        source: UzuSplitKVAttentionMSL.matrixCombineSource,
        header: UzuSplitKVAttentionMSL.header,
        ensureRowContiguous: true
    )

    static let rotatedOutputKernel = MLXFast.metalKernel(
        name: "uzu_rotated_output",
        inputNames: ["rotated_values", "row_maxs", "denominators", "gate", "sinks", "params", "shapes"],
        outputNames: ["output"],
        source: UzuSplitKVAttentionMSL.rotatedOutputSource,
        header: UzuSplitKVAttentionMSL.header,
        ensureRowContiguous: true
    )
}

enum UzuSplitKVAttentionMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.simdgroup, .simdgroupMatrix, .math, .templatedLoads, .nanMath],
        extra: UzuAttentionPrepareMSL.commonHelpers + attentionHelpers + rotatedOutputHelper
    )

    private static let attentionHelpers = """
        constant uint UZU_INVALID_POS = 0x7FFFFFFFu;

        inline uint uzu_oldest_visible(uint prefix_len, uint query_pos, uint behind, bool is_sliding) {
            return is_sliding ? (metal::max(prefix_len + query_pos, behind) - behind) : 0u;
        }

        inline uint uzu_tile_oldest_visible(uint prefix_len, uint first_query, uint behind, bool is_sliding) {
            return is_sliding ? (metal::max(prefix_len + first_query, behind) - behind) : 0u;
        }

        inline bool uzu_window_sees(uint oldest_visible, uint key_pos, uint span) {
            return (key_pos - oldest_visible) < span;
        }

        inline uint uzu_position_of_key(uint key, uint k_len, uint prefix_len, uint ring_offset) {
            if (key >= k_len) { return UZU_INVALID_POS; }
            if (key >= prefix_len) { return key; }
            return key >= ring_offset ? (key - ring_offset) : (key + prefix_len - ring_offset);
        }

        inline float uzu_safe_exp2_diff(float x, float m_new) {
            if (basalt_is_nan(x) || basalt_is_nan(m_new)) { return NAN; }
            if (m_new == -INFINITY || x == -INFINITY) { return 0.0f; }
            return metal::exp2(metal::clamp(x - m_new, -80.0f, 0.0f));
        }

        struct UzuVisibleBlocks {
            uint ring_blocks;
            uint first_ring_block;
            uint visible_ring_blocks;
            uint first_suffix_block;
            uint causal_blocks;
        };

        inline uint uzu_count_until(thread const UzuVisibleBlocks& b, uint end_block) {
            return b.visible_ring_blocks + end_block - b.first_suffix_block;
        }

        inline uint uzu_block_at(thread const UzuVisibleBlocks& b, uint i) {
            const uint ring_block = b.first_ring_block + i;
            if (i < b.visible_ring_blocks) {
                return ring_block >= b.ring_blocks ? (ring_block - b.ring_blocks) : ring_block;
            }
            return b.first_suffix_block + i - b.visible_ring_blocks;
        }

        inline UzuVisibleBlocks uzu_make_visible_blocks(
            uint tile_keys,
            bool is_causal,
            bool is_sliding,
            uint window_behind,
            uint prefix_len,
            uint ring_offset,
            bool unrotated,
            uint q_first,
            uint q_last
        ) {
            const uint oldest = uzu_tile_oldest_visible(prefix_len, q_first, window_behind, is_sliding);
            const uint ring_blocks = prefix_len / tile_keys;
            const uint vis_ring_keys = oldest < prefix_len ? (prefix_len - oldest) : 0u;
            const uint shifted = oldest + ring_offset;
            const uint oldest_slot = shifted >= prefix_len ? (shifted - prefix_len) : shifted;
            const uint oldest_blk = oldest_slot / tile_keys;
            const bool in_partial = oldest_blk >= ring_blocks;
            const uint first_ring_blk = in_partial ? 0u : oldest_blk;
            const uint vis_ring_blks = (unrotated || vis_ring_keys == 0u)
                ? 0u
                : metal::min(ring_blocks, ((oldest_slot % tile_keys + vis_ring_keys) + tile_keys - 1u) / tile_keys);
            UzuVisibleBlocks out;
            out.ring_blocks = ring_blocks;
            out.first_ring_block = first_ring_blk;
            out.visible_ring_blocks = vis_ring_blks;
            out.first_suffix_block = unrotated ? 0u : (metal::max(oldest, prefix_len) / tile_keys);
            const uint end_blk = (prefix_len + q_last + 1u + tile_keys - 1u) / tile_keys;
            out.causal_blocks = is_causal ? uzu_count_until(out, end_blk) : ~0u;
            return out;
        }

        inline uint2 uzu_split_range(thread const UzuVisibleBlocks& b, uint total_blocks, uint split, uint num_splits) {
            const uint first = split * total_blocks / num_splits;
            const uint end = metal::min((split + 1u) * total_blocks / num_splits, b.causal_blocks);
            return uint2(first, metal::max(first, end));
        }
        """

    private static let rotatedOutputHelper = """
        template <typename T, ushort HEAD_DIM, typename PSink, typename PGate>
        inline void uzu_store_output_row(
            ushort lane,
            thread float* rotated,
            float row_max,
            float denominator,
            PSink sinks,
            bool has_sinks,
            device T* output,
            PGate gate,
            uint gqa_factor,
            uint q_len,
            uint o_stride_h,
            uint o_stride_q,
            uint kv_head_index,
            uint grouped_row,
            uint gate_row_stride,
            bool has_gate
        ) {
            constexpr ushort VALUES_PER_LANE = HEAD_DIM / 32;
            const uint head_in_group = grouped_row / q_len;
            const uint query_pos = grouped_row - head_in_group * q_len;
            const uint q_head_index = kv_head_index * gqa_factor + head_in_group;
            const float sink_term = (has_sinks && basalt_is_finite(row_max))
                ? metal::exp2(metal::clamp(float(sinks[q_head_index]) * BASALT_LOG2E - row_max, -80.0f, 80.0f))
                : 0.0f;
            const bool bad = basalt_is_nan(denominator) || basalt_is_nan(row_max);
            const float inv_denom = bad ? NAN : ((denominator > 0.0f) ? metal::precise::divide(1.0f, denominator + sink_term) : 0.0f);
            for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) {
                rotated[vi] *= inv_denom;
            }
            uzu_simdgroup_hadamard<VALUES_PER_LANE>(lane, rotated);
            const ulong out_base = ulong(q_head_index) * ulong(o_stride_h) + ulong(query_pos) * ulong(o_stride_q);
            const ulong gate_base = ulong(query_pos) * ulong(gate_row_stride) + ulong(q_head_index) * ulong(HEAD_DIM);
            for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) {
                const uint channel = uint(vi) * 32u + uint(lane);
                float val = rotated[vi] * uzu_rotation_sign(channel);
                if (has_gate) {
                    const float g = float(gate[gate_base + ulong(channel)]);
                    val *= metal::precise::divide(1.0f, 1.0f + metal::exp(-g));
                }
                output[out_base + ulong(channel)] = static_cast<T>(val);
            }
        }
        """

    static let vectorSource = """
        const uint q_len = basalt_load_u32(shapes, 0ul);
        const uint k_len = basalt_load_u32(shapes, 1ul);
        const uint prefix_len = basalt_load_u32(shapes, 2ul);
        const uint gqa_factor = basalt_load_u32(shapes, 3ul);
        const uint rows = basalt_load_u32(shapes, 4ul);
        const uint num_splits = basalt_load_u32(shapes, 5ul);
        const uint o_stride_h = basalt_load_u32(shapes, 6ul);
        const uint o_stride_q = basalt_load_u32(shapes, 7ul);
        const uint ring_offset = IS_RING ? basalt_load_u32(shapes, 8ul) : 0u;
        const uint window_size = basalt_load_u32(shapes, 9ul);
        const uint gate_row_stride = basalt_load_u32(shapes, 10ul);
        const float attn_scale = basalt_load_f32(params, 0ul);

        const uint group = threadgroup_position_in_grid.x;
        const uint split = threadgroup_position_in_grid.y;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint row = (group * 4u + sg) * uint(QUERIES);
        if (row >= rows) { return; }

        constexpr uint N = (HEAD_DIM + 127) / 128;
        constexpr uint TILE_KEYS = SPLIT_KV ? 32u : 4u;
        constexpr uint CHANNEL_LANES = SPLIT_KV ? 4u : 8u;
        constexpr uint KEY_ROWS = 32u / CHANNEL_LANES;
        constexpr uint KEYS_PER_LANE = SPLIT_KV ? 4u : 1u;
        const uint key_row = lane / CHANNEL_LANES;
        const uint channel_group = lane % CHANNEL_LANES;
        const uint kv_head = row / (q_len * gqa_factor);
        const uint win = IS_SLIDING ? metal::max(1u, window_size) : UZU_INVALID_POS;
        const uint win_behind = IS_CAUSAL ? (win - 1u) : (win / 2u);
        const uint win_span = win_behind + (IS_CAUSAL ? 0u : (win / 2u)) + 1u;

        uint q_pos[QUERIES];
        uint oldest_vis[QUERIES];
        float q_scale[QUERIES];
        float4 result[QUERIES][N];
        float maximum[QUERIES];
        float denominator[QUERIES];
        for (uint q = 0u; q < uint(QUERIES); ++q) {
            q_pos[q] = (row + q) % q_len;
            const uint height = (IS_TRIE && IS_SLIDING) ? basalt_load_u32(trie, ulong(q_pos[q]) * 4ul + 2ul) : q_pos[q];
            oldest_vis[q] = uzu_oldest_visible(prefix_len, height, win_behind, IS_SLIDING);
            q_scale[q] = basalt_load_f32(query_scales, ulong(row + q)) * attn_scale * BASALT_LOG2E;
            maximum[q] = -INFINITY;
            denominator[q] = 0.0f;
            for (uint i = 0u; i < N; ++i) { result[q][i] = float4(0.0f); }
        }

        const uint first_q = row;
        const uint last_q = row + uint(QUERIES) - 1u;
        const bool one_head = (first_q / q_len) == (last_q / q_len);
        const uint q_range_x = (one_head && !IS_TRIE) ? (first_q % q_len) : 0u;
        const uint q_range_y = one_head ? (last_q % q_len) : (q_len - 1u);
        const UzuVisibleBlocks blocks = uzu_make_visible_blocks(
            TILE_KEYS, IS_CAUSAL, IS_SLIDING, win_behind, prefix_len, ring_offset,
            !(IS_RING || IS_SLIDING), q_range_x, q_range_y
        );
        const uint total_blocks = uzu_count_until(blocks, (k_len + TILE_KEYS - 1u) / TILE_KEYS);
        const uint2 split_blocks = uzu_split_range(blocks, total_blocks, split, num_splits);

        for (uint blk = split_blocks.x; blk < split_blocks.y; ++blk) {
            const uint first_key = uzu_block_at(blocks, blk) * TILE_KEYS;
            const ulong region = uzu_kv_block_region(first_key / 32u, kv_head, uint(HEAD_DIM), uint(NUM_KV_HEADS))
                + ulong(first_key % 32u) * ulong(HEAD_DIM);
            float4 scores[QUERIES];
            for (uint q = 0u; q < uint(QUERIES); ++q) { scores[q] = float4(0.0f); }
            for (uint frag = 0u; frag < uint(HEAD_DIM) / (CHANNEL_LANES * 4u); ++frag) {
                const uint ch = frag * CHANNEL_LANES * 4u + channel_group * 4u;
                float4 keys[KEYS_PER_LANE];
                for (uint i = 0u; i < KEYS_PER_LANE; ++i) {
                    const uint k_idx = first_key + key_row + i * KEY_ROWS;
                    if (k_idx < k_len) {
                        keys[i] = float4(*reinterpret_cast<const device char4*>(
                            key_codes + region + ulong(key_row + i * KEY_ROWS) * ulong(HEAD_DIM) + ulong(ch)
                        ));
                    } else {
                        keys[i] = float4(0.0f);
                    }
                }
                for (uint q = 0u; q < uint(QUERIES); ++q) {
                    const float4 qv = float4(*reinterpret_cast<const device char4*>(
                        query_codes + ulong(row + q) * ulong(HEAD_DIM) + ulong(ch)
                    ));
                    for (uint i = 0u; i < KEYS_PER_LANE; ++i) {
                        scores[q][i] += dot(qv, keys[i]);
                    }
                }
            }

            uint key_positions[KEYS_PER_LANE];
            uint trie_first[KEYS_PER_LANE];
            uint trie_last[KEYS_PER_LANE];
            for (uint i = 0u; i < KEYS_PER_LANE; ++i) {
                const uint key = first_key + key_row + i * KEY_ROWS;
                key_positions[i] = uzu_position_of_key(key, k_len, prefix_len, ring_offset);
                trie_first[i] = 0u;
                trie_last[i] = 0xFFFFu;
                if (IS_TRIE && key >= prefix_len && key < k_len) {
                    const ulong node_base = ulong(key - prefix_len) * 4ul;
                    trie_first[i] = basalt_load_u32(trie, node_base);
                    trie_last[i] = basalt_load_u32(trie, node_base + 1ul);
                    if (IS_SLIDING) {
                        key_positions[i] = prefix_len + basalt_load_u32(trie, node_base + 2ul);
                    }
                }
            }

            float4 probs[QUERIES];
            float correction[QUERIES];
            for (uint q = 0u; q < uint(QUERIES); ++q) {
                for (ushort off = 1; off < ushort(CHANNEL_LANES); off <<= 1) {
                    scores[q] += simd_shuffle_xor(scores[q], off);
                }
                float4 v_scale = float4(0.0f);
                for (uint i = 0u; i < KEYS_PER_LANE; ++i) {
                    const uint key = first_key + key_row + i * KEY_ROWS;
                    const bool in_trie = !(IS_TRIE && IS_CAUSAL) || (q_pos[q] >= trie_first[i] && q_pos[q] <= trie_last[i]);
                    const bool causal_ok = (!IS_CAUSAL || IS_TRIE) || (key_positions[i] <= (prefix_len + q_pos[q]));
                    const bool vis = (key < k_len) && causal_ok && uzu_window_sees(oldest_vis[q], key_positions[i], win_span) && in_trie;
                    const uint sc_idx = vis ? uzu_kv_scale_index(key, kv_head, uint(NUM_KV_HEADS), 0u) : 0u;
                    scores[q][i] = vis ? (scores[q][i] * q_scale[q] * basalt_load_f32(key_scales, ulong(sc_idx))) : -INFINITY;
                    v_scale[i] = vis ? basalt_load_f32(value_scales, ulong(sc_idx)) : 0.0f;
                }
                const float lane_max = SPLIT_KV
                    ? basalt_nan_max(basalt_nan_max(scores[q].x, scores[q].y), basalt_nan_max(scores[q].z, scores[q].w))
                    : scores[q].x;
                const float tile_max = basalt_simd_nan_max(lane_max);
                const float next_max = basalt_nan_max(maximum[q], tile_max);
                correction[q] = denominator[q] > 0.0f ? uzu_safe_exp2_diff(maximum[q], next_max) : 0.0f;
                float4 exp_p = float4(0.0f);
                for (uint i = 0u; i < KEYS_PER_LANE; ++i) {
                    exp_p[i] = uzu_safe_exp2_diff(scores[q][i], next_max);
                }
                const float lane_sum = SPLIT_KV ? (exp_p.x + exp_p.y + exp_p.z + exp_p.w) : exp_p.x;
                denominator[q] = denominator[q] * correction[q] + simd_sum(lane_sum) / float(CHANNEL_LANES);
                probs[q] = exp_p * v_scale;
                maximum[q] = next_max;
                for (uint i = 0u; i < N; ++i) { result[q][i] *= correction[q]; }
            }

            for (uint k = 0u; k < TILE_KEYS; ++k) {
                float weights[QUERIES];
                for (uint q = 0u; q < uint(QUERIES); ++q) {
                    weights[q] = simd_shuffle(probs[q][k / KEY_ROWS], ushort((k % KEY_ROWS) * CHANNEL_LANES));
                }
                if ((first_key + k) < k_len) {
                    for (uint i = 0u; i < N; ++i) {
                        const uint ch = i * 128u + lane * 4u;
                        if (ch < uint(HEAD_DIM)) {
                            const uchar4 raw_v = *reinterpret_cast<const device uchar4*>(
                                value_codes + region + ulong(k) * ulong(HEAD_DIM) + ulong(ch)
                            );
                            const float4 val = float4(
                                float(int(raw_v.x) - 128), float(int(raw_v.y) - 128),
                                float(int(raw_v.z) - 128), float(int(raw_v.w) - 128)
                            );
                            for (uint q = 0u; q < uint(QUERIES); ++q) {
                                result[q][i] += weights[q] * val;
                            }
                        }
                    }
                }
            }
        }

        for (uint q = 0u; q < uint(QUERIES); ++q) {
            if (SPLIT_KV) {
                const ulong partial_row = ulong(split) * ulong(rows) + ulong(row + q);
                for (uint i = 0u; i < N; ++i) {
                    const uint ch = i * 128u + lane * 4u;
                    if (ch < uint(HEAD_DIM)) {
                        const ulong out_off = partial_row * ulong(HEAD_DIM) + ulong(ch);
                        output[out_off + 0ul] = static_cast<T>(result[q][i].x);
                        output[out_off + 1ul] = static_cast<T>(result[q][i].y);
                        output[out_off + 2ul] = static_cast<T>(result[q][i].z);
                        output[out_off + 3ul] = static_cast<T>(result[q][i].w);
                    }
                }
                if (lane == 0u) {
                    partial_maxs[partial_row] = maximum[q];
                    partial_sums[partial_row] = denominator[q];
                }
            } else {
                constexpr ushort VALUES_PER_LANE = HEAD_DIM / 32;
                float rotated[VALUES_PER_LANE];
                for (ushort i = 0; i < VALUES_PER_LANE; ++i) {
                    const float4 vals = simd_shuffle(result[q][i / 4], ushort((i % 4) * 8u + lane / 4u));
                    rotated[i] = vals[lane % 4u];
                }
                uzu_store_output_row<T, HEAD_DIM>(
                    ushort(lane), rotated, maximum[q], denominator[q],
                    sinks, HAS_SINKS, output, gate,
                    gqa_factor, q_len, o_stride_h, o_stride_q,
                    kv_head, row + q - kv_head * q_len * gqa_factor, gate_row_stride, HAS_GATE
                );
            }
        }
        """

    static let matrixCombineSource = """
        const uint grouped_rows = basalt_load_u32(shapes, 0ul);
        const uint padded_rows = basalt_load_u32(shapes, 1ul);
        const uint kv_heads = basalt_load_u32(shapes, 2ul);
        const uint num_splits = basalt_load_u32(shapes, 3ul);
        const uint gqa_factor = basalt_load_u32(shapes, 4ul);
        const uint q_len = basalt_load_u32(shapes, 5ul);
        const uint o_stride_h = basalt_load_u32(shapes, 6ul);
        const uint o_stride_q = basalt_load_u32(shapes, 7ul);
        const uint gate_row_stride = basalt_load_u32(shapes, 8ul);

        const uint grouped_row_idx = threadgroup_position_in_grid.x;
        const uint kv_head_idx = threadgroup_position_in_grid.y;
        const uint column = thread_position_in_threadgroup.x;
        if (grouped_row_idx >= grouped_rows || kv_head_idx >= kv_heads || column >= uint(HEAD_DIM)) { return; }

        const ulong row = ulong(kv_head_idx) * ulong(padded_rows) + ulong(grouped_row_idx);
        const ulong split_rows = ulong(kv_heads) * ulong(padded_rows);
        const uint q_head_idx = kv_head_idx * gqa_factor + (grouped_row_idx / q_len);

        constexpr uint SIMDGROUPS = HEAD_DIM / 32;
        const float sink = HAS_SINKS ? (basalt_load_f32(sinks, ulong(q_head_idx)) * BASALT_LOG2E) : -INFINITY;
        float global_max = sink;
        for (uint s = column; s < num_splits; s += uint(HEAD_DIM)) {
            const ulong sp_idx = ulong(s) * split_rows + row;
            if (basalt_load_f32(partial_sums, sp_idx) > 0.0f) {
                global_max = basalt_nan_max(global_max, basalt_load_f32(partial_maxs, sp_idx));
            }
        }
        global_max = basalt_simd_nan_max(global_max);
        threadgroup float rotation[2 * HEAD_DIM];
        if (column % 32u == 0u) { rotation[column / 32u] = global_max; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        global_max = rotation[0];
        for (uint sg_i = 1u; sg_i < SIMDGROUPS; ++sg_i) {
            global_max = basalt_nan_max(global_max, rotation[sg_i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float numerator = 0.0f;
        float denominator = 0.0f;
        threadgroup float* split_weights = rotation;
        threadgroup float* split_denoms = rotation + HEAD_DIM;
        for (uint chunk_start = 0u; chunk_start < num_splits; chunk_start += uint(HEAD_DIM)) {
            const uint sp = chunk_start + column;
            float weight = 0.0f;
            float scaled_denom = 0.0f;
            if (sp < num_splits) {
                const ulong sp_idx = ulong(sp) * split_rows + row;
                const float p_sum = basalt_load_f32(partial_sums, sp_idx);
                if (p_sum > 0.0f) {
                    weight = uzu_safe_exp2_diff(basalt_load_f32(partial_maxs, sp_idx), global_max);
                    scaled_denom = weight * p_sum;
                }
            }
            split_weights[column] = weight;
            split_denoms[column] = scaled_denom;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint chunk_size = metal::min(num_splits - chunk_start, uint(HEAD_DIM));
            for (uint i = 0u; i < chunk_size; ++i) {
                denominator += split_denoms[i];
                const ulong val_off = (ulong(chunk_start + i) * split_rows + row) * ulong(HEAD_DIM) + ulong(column);
                numerator = fma(split_weights[i], float(partials[val_off]), numerator);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        rotation[column] = numerator;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (column >= 32u) { return; }

        constexpr ushort VALUES_PER_LANE = HEAD_DIM / 32;
        float rotated[VALUES_PER_LANE];
        for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) {
            rotated[vi] = rotation[uint(vi) * 32u + column];
        }
        uzu_store_output_row<T, HEAD_DIM>(
            ushort(column), rotated, global_max, denominator,
            sinks, HAS_SINKS, output, gate,
            gqa_factor, q_len, o_stride_h, o_stride_q,
            kv_head_idx, grouped_row_idx, gate_row_stride, HAS_GATE
        );
        """

    static let rotatedOutputSource = """
        const uint grouped_rows = basalt_load_u32(shapes, 0ul);
        const uint kv_heads = basalt_load_u32(shapes, 1ul);
        const uint gqa_factor = basalt_load_u32(shapes, 2ul);
        const uint q_len = basalt_load_u32(shapes, 3ul);
        const uint o_stride_h = basalt_load_u32(shapes, 4ul);
        const uint o_stride_q = basalt_load_u32(shapes, 5ul);
        const uint gate_row_stride = basalt_load_u32(shapes, 6ul);

        const uint grouped_row_idx = threadgroup_position_in_grid.x;
        const uint kv_head_idx = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        if (grouped_row_idx >= grouped_rows || kv_head_idx >= kv_heads) { return; }

        constexpr ushort VALUES_PER_LANE = HEAD_DIM / 32;
        const ulong row = ulong(kv_head_idx) * ulong(grouped_rows) + ulong(grouped_row_idx);
        float rotated[VALUES_PER_LANE];
        for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) {
            const uint ch = uint(vi) * 32u + lane;
            rotated[vi] = float(rotated_values[row * ulong(HEAD_DIM) + ulong(ch)]);
        }
        const float r_max = basalt_load_f32(row_maxs, row);
        const float denom = basalt_load_f32(denominators, row);
        uzu_store_output_row<T, HEAD_DIM>(
            ushort(lane), rotated, r_max, denom,
            sinks, HAS_SINKS, output, gate,
            gqa_factor, q_len, o_stride_h, o_stride_q,
            kv_head_idx, grouped_row_idx, gate_row_stride, HAS_GATE
        );
        """
}
