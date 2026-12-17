import BasaltCore
import Foundation
import MLX

extension UzuAttentionPrepareKernel {
    static let prepareKernel = MLXFast.metalKernel(
        name: "uzu_attention_prepare",
        inputNames: [
            "qkvg",
            "rope_inv_freqs",
            "query_norm_scales",
            "key_norm_scales",
            "value_norm_scales",
            "trie",
            "rope_grid",
            "norm_params",
            "shapes",
        ],
        outputNames: ["q_codes", "q_scales", "k_codes", "k_scales", "v_codes", "v_scales"],
        source: UzuAttentionPrepareMSL.prepareSource,
        header: UzuAttentionPrepareMSL.header,
        ensureRowContiguous: true
    )

    static let preparePooledKernel = MLXFast.metalKernel(
        name: "uzu_attention_prepare_pooled",
        inputNames: [
            "qkvg",
            "rope_inv_freqs",
            "query_norm_scales",
            "key_norm_scales",
            "block_token_rows",
            "raw_keys_in",
            "raw_rope_coords_in",
            "trie",
            "rope_grid",
            "norm_params",
            "shapes",
        ],
        outputNames: ["q_codes", "q_scales", "k_codes", "k_scales", "raw_keys_out", "raw_rope_coords_out"],
        source: UzuAttentionPrepareMSL.preparePooledSource,
        header: UzuAttentionPrepareMSL.header,
        ensureRowContiguous: true
    )
}

enum UzuAttentionPrepareMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.simdgroup, .math, .templatedLoads, .nanMath],
        extra: commonHelpers + normAndRopeHelpers
    )

    static let commonHelpers = """
        constant uint UZU_ROTATION_SIGN_BITS[8] = {
            2654435769u, 2246822507u, 3266489909u, 668265263u,
            374761393u, 3210233709u, 2496678331u, 3605593784u
        };

        inline float uzu_rotation_sign(uint channel) {
            const uint word = UZU_ROTATION_SIGN_BITS[(channel / 32u) % 8u];
            const uint bit = channel % 32u;
            return ((word >> bit) & 1u) ? -1.0f : 1.0f;
        }

        inline ulong uzu_kv_block_region(uint block, uint kv_head, uint head_dim, uint num_kv_heads) {
            return (ulong(block) * ulong(num_kv_heads) + ulong(kv_head)) * ulong(32u * head_dim);
        }

        inline uint uzu_kv_scale_index(uint key, uint kv_head, uint num_kv_heads, uint layout) {
            if (layout == 1u) {
                return (key / 32u * num_kv_heads + kv_head) * 32u + 8u * (key % 4u) + (key % 32u) / 4u;
            }
            return (key / 32u * num_kv_heads + kv_head) * 32u + (key % 32u);
        }

        inline ulong uzu_kv_k_code_index(
            uint key, uint kv_head, uint channel, uint head_dim, uint num_kv_heads, uint layout
        ) {
            if (layout == 0u) {
                return ulong(uzu_kv_scale_index(key, kv_head, num_kv_heads, 0u)) * ulong(head_dim) + ulong(channel);
            }
            const uint row = key % 32u;
            return uzu_kv_block_region(key / 32u, kv_head, head_dim, num_kv_heads)
                + ulong(row / 4u) * ulong(4u * head_dim)
                + ulong(channel / 16u) * 64ul
                + ulong((channel % 16u) / 4u) * 16ul
                + ulong(row % 4u) * 4ul
                + ulong(channel % 4u);
        }

        inline ulong uzu_kv_v_code_index(
            uint key, uint kv_head, uint channel, uint head_dim, uint num_kv_heads, uint layout
        ) {
            if (layout == 0u) {
                return uzu_kv_k_code_index(key, kv_head, channel, head_dim, num_kv_heads, 0u);
            }
            const uint row = key % 32u;
            const uint slice_channel = channel % 64u;
            const uint tile = slice_channel / 16u;
            const uint key_in_block = row % 4u;
            const uint slice_panels = metal::max(1u, metal::min(64u, head_dim) / 32u);
            return uzu_kv_block_region(key / 32u, kv_head, head_dim, num_kv_heads)
                + ulong(row / 4u) * ulong(4u * head_dim)
                + ulong(channel / 64u) * ulong(4u * 64u)
                + ulong((key_in_block / 2u) * slice_panels + tile / 2u) * 64ul
                + ulong((slice_channel % 16u) / 4u) * 16ul
                + ulong(tile % 2u) * 8ul
                + ulong(key_in_block % 2u) * 4ul
                + ulong(channel % 4u);
        }

        template <ushort VALUES_PER_LANE>
        inline void uzu_simdgroup_hadamard(ushort lane_index, thread float* values) {
            constexpr ushort SIZE = VALUES_PER_LANE * 32;
            for (ushort stride = 1; stride < VALUES_PER_LANE; stride <<= 1) {
                for (ushort idx = 0; idx < VALUES_PER_LANE; ++idx) {
                    if (!(idx & stride)) {
                        const float v = values[idx];
                        const float p = values[idx + stride];
                        values[idx] = p + v;
                        values[idx + stride] = v - p;
                    }
                }
            }
            for (ushort lane_stride = 1; lane_stride < 32; lane_stride <<= 1) {
                for (ushort idx = 0; idx < VALUES_PER_LANE; ++idx) {
                    const float cur = values[idx];
                    const float partner = simd_shuffle_xor(cur, lane_stride);
                    values[idx] = fma(cur, (lane_index & lane_stride) ? -1.0f : 1.0f, partner);
                }
            }
            const float inv_sqrt = metal::rsqrt(float(SIZE));
            for (ushort idx = 0; idx < VALUES_PER_LANE; ++idx) {
                values[idx] *= inv_sqrt;
            }
        }

        template <ushort VALUES_PER_LANE, typename ST>
        inline ST uzu_kv_quantize_row(const thread float* values, thread int* codes) {
            float abs_max = 0.0f;
            for (ushort i = 0; i < VALUES_PER_LANE; ++i) {
                abs_max = metal::max(abs_max, metal::abs(values[i]));
            }
            abs_max = metal::simd_max(abs_max);
            const ST q_scale = ST(abs_max > 0.0f ? metal::precise::divide(abs_max, 127.0f) : 1.0f);
            const float f_scale = float(q_scale);
            for (ushort i = 0; i < VALUES_PER_LANE; ++i) {
                codes[i] = int(metal::clamp(metal::rint(metal::precise::divide(values[i], f_scale)), -127.0f, 127.0f));
            }
            return q_scale;
        }
        """

    private static let normAndRopeHelpers = """
        template <typename T, typename P>
        inline T uzu_prepare_norm(
            T value,
            uint channel,
            float row_scale,
            P scales,
            bool has_scales,
            bool enabled,
            bool full_layer,
            float scale_offset
        ) {
            if (!enabled) {
                return value;
            }
            const float normalized = float(value) * row_scale;
            if (!has_scales) {
                return T(normalized);
            }
            const float scale = float(scales[channel]) + scale_offset;
            if (full_layer) {
                return T(normalized * scale);
            }
            return T(T(normalized) * T(scale));
        }

        template <typename P>
        inline float uzu_rope_rotate(
            float element,
            float paired,
            P inverse_frequencies,
            float scale,
            uint position,
            uint channel,
            uint rope_dim
        ) {
            const uint half_rope_dim = rope_dim / 2u;
            const float angle = float(position) * float(inverse_frequencies[channel % half_rope_dim]);
            float cos_val;
            const float sin_val = metal::precise::sincos(angle, cos_val);
            const float signed_paired = channel < half_rope_dim ? -paired : paired;
            return element * (cos_val * scale) + signed_paired * (sin_val * scale);
        }

        inline uint2 uzu_vision_patch_coords(uint row, uint grid_width, uint merge_size) {
            const uint block_size = merge_size * merge_size;
            const uint blocks_per_row = grid_width / merge_size;
            const uint block = row / block_size;
            const uint in_block = row % block_size;
            const uint y = (block / blocks_per_row) * merge_size + in_block / merge_size;
            const uint x = (block % blocks_per_row) * merge_size + in_block % merge_size;
            return uint2(x, y);
        }

        inline uint3 uzu_mrope_coordinates(
            uint first_cell, uint grid_width, uint grid_height, uint merge_size, uint position_offset, uint row
        ) {
            const uint cell = first_cell + row;
            const uint grid_size = grid_width * grid_height;
            const uint2 patch = uzu_vision_patch_coords(cell % grid_size, grid_width, merge_size);
            return uint3(position_offset + (cell / grid_size) * metal::max(grid_width, grid_height), patch);
        }

        inline uint uzu_mrope_axis_offset(
            uint pair, uint pairs, uint grid_row, uint grid_column, uint height_pairs, uint width_pairs, bool interleaved
        ) {
            if (!interleaved) {
                const uint position_pairs = pairs - height_pairs - width_pairs;
                if (pair < position_pairs) {
                    return 0u;
                }
                return pair < (position_pairs + height_pairs) ? grid_row : grid_column;
            }
            if ((pair % 3u) == 1u && pair < 3u * height_pairs) {
                return grid_row;
            }
            if ((pair % 3u) == 2u && pair < 3u * width_pairs) {
                return grid_column;
            }
            return 0u;
        }
        """

    private static let prepareSharedCore = """
        const uint norm_index = is_query ? 0u : (is_key ? 1u : 2u);
        const uint norm_op = basalt_load_u32(norm_params, ulong(norm_index));
        const bool norm_enabled = norm_op != 0u;
        const bool norm_full_layer = basalt_load_u32(norm_params, ulong(3u + norm_index)) != 0u;
        const float norm_epsilon = basalt_load_f32(norm_params, ulong(6u + norm_index));
        const float norm_scale_offset = basalt_load_f32(norm_params, ulong(9u + norm_index));
        const float norm_clip_threshold = basalt_load_f32(norm_params, ulong(12u + norm_index));

        const bool has_scales = is_query ? HAS_Q_SCALES : (is_key ? HAS_K_SCALES : HAS_V_SCALES);
        float row_scale = 1.0f;
        if (norm_enabled) {
            float sum = 0.0f;
            for (uint ch = lane; ch < uint(HEAD_DIM); ch += 32u) {
                const float val = row_input[ch];
                sum = fma(val, val, sum);
            }
            const float sum_sq = simd_sum(sum);
            if (norm_op == 2u) {
                row_scale = metal::min(1.0f, metal::precise::divide(norm_clip_threshold, metal::sqrt(sum_sq) + norm_epsilon));
            } else {
                row_scale = metal::rsqrt(sum_sq / float(HEAD_DIM) + norm_epsilon);
            }
        }

        const bool has_rope = ROPE_KIND != 0;
        const bool has_mrope = ROPE_KIND == 2 || ROPE_KIND == 3;
        uint rope_position = has_rope ? (rope_position_offset + token_height) : 0u;
        if (POOL_KEYS && is_key) {
            const uint base_pos = prefix_tokens + token_height + 1u;
            rope_position = has_rope ? (metal::max(base_pos, uint(COMPRESSION_RATIO)) - uint(COMPRESSION_RATIO)) : 0u;
        }
        uint grid_row = 0u;
        uint grid_column = 0u;
        if (has_mrope) {
            const uint grid_first = basalt_load_u32(rope_grid, 0ul);
            const uint grid_w = basalt_load_u32(rope_grid, 1ul);
            const uint grid_h = basalt_load_u32(rope_grid, 2ul);
            const uint merge_sz = basalt_load_u32(rope_grid, 5ul);
            const bool is_cached_start = POOL_KEYS && is_key && rope_position < prefix_tokens;
            const uint3 coords = is_cached_start
                ? uint3(basalt_load_u32(raw_rope_coords_in, 0ul), basalt_load_u32(raw_rope_coords_in, 1ul), basalt_load_u32(raw_rope_coords_in, 2ul))
                : uzu_mrope_coordinates(grid_first, grid_w, grid_h, merge_sz, rope_position_offset, (POOL_KEYS && is_key) ? (rope_position - prefix_tokens) : token_height);
            rope_position = coords.x;
            grid_column = coords.y;
            grid_row = coords.z;
        }

        const uint rope_h_pairs = has_mrope ? basalt_load_u32(rope_grid, 3ul) : 0u;
        const uint rope_w_pairs = has_mrope ? basalt_load_u32(rope_grid, 4ul) : 0u;
        float values[VALUES_PER_LANE];
        for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) {
            const uint channel = uint(vi) * 32u + lane;
            const T raw_el = T(row_input[channel]);
            T element = is_query
                ? uzu_prepare_norm(raw_el, channel, row_scale, query_norm_scales, has_scales, norm_enabled, norm_full_layer, norm_scale_offset)
                : (is_key
                    ? uzu_prepare_norm(raw_el, channel, row_scale, key_norm_scales, has_scales, norm_enabled, norm_full_layer, norm_scale_offset)
                    : uzu_prepare_norm(raw_el, channel, row_scale, value_norm_scales, has_scales, norm_enabled, norm_full_layer, norm_scale_offset));
            if (has_rope && (is_query || is_key) && channel < rope_dim) {
                const uint half_dim = rope_dim / 2u;
                const uint paired_channel = channel < half_dim ? (channel + half_dim) : (channel - half_dim);
                const T raw_pair = T(row_input[paired_channel]);
                const float paired = float(is_query
                    ? uzu_prepare_norm(raw_pair, paired_channel, row_scale, query_norm_scales, has_scales, norm_enabled, norm_full_layer, norm_scale_offset)
                    : uzu_prepare_norm(raw_pair, paired_channel, row_scale, key_norm_scales, has_scales, norm_enabled, norm_full_layer, norm_scale_offset));
                uint pos = rope_position;
                if (has_mrope) {
                    pos += uzu_mrope_axis_offset(channel % half_dim, half_dim, grid_row, grid_column, rope_h_pairs, rope_w_pairs, ROPE_KIND == 3);
                }
                element = T(uzu_rope_rotate(float(element), paired, rope_inv_freqs, rope_scale, pos, channel, rope_dim));
            }
            values[vi] = float(element) * uzu_rotation_sign(channel);
        }

        uzu_simdgroup_hadamard<VALUES_PER_LANE>(ushort(lane), values);
        int codes[VALUES_PER_LANE];
        const bfloat16_t scale = uzu_kv_quantize_row<VALUES_PER_LANE, bfloat16_t>(values, codes);
        const uint key = kv_token_offset + token_idx;
        const ulong scale_idx = is_query ? ulong(query_row) : ulong(uzu_kv_scale_index(key, kv_head, uint(NUM_KV_HEADS), uint(LAYOUT)));
        for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) {
            const uint channel = uint(vi) * 32u + lane;
            if (is_query) {
                q_codes[scale_idx * ulong(HEAD_DIM) + ulong(channel)] = int8_t(codes[vi]);
            } else if (is_key) {
                k_codes[uzu_kv_k_code_index(key, kv_head, channel, uint(HEAD_DIM), uint(NUM_KV_HEADS), uint(LAYOUT))] = int8_t(codes[vi]);
            } else if (!POOL_KEYS) {
                v_codes[uzu_kv_v_code_index(key, kv_head, channel, uint(HEAD_DIM), uint(NUM_KV_HEADS), uint(LAYOUT))] = uchar(codes[vi] + 128);
            }
        }
        if (lane == 0u) {
            if (is_query) {
                q_scales[scale_idx] = scale;
            } else if (is_key) {
                k_scales[scale_idx] = scale;
            } else if (!POOL_KEYS) {
                v_scales[scale_idx] = scale;
            }
        }
        """

    static let prepareSource = """
        constexpr bool POOL_KEYS = false;
        constexpr int COMPRESSION_RATIO = 1;
        constexpr ushort VALUES_PER_LANE = HEAD_DIM / 32;
        const uint token_idx = threadgroup_position_in_grid.x;
        const uint head_idx = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;

        const uint num_q_heads = basalt_load_u32(shapes, 0ul);
        const uint rope_dim = basalt_load_u32(shapes, 1ul);
        const float rope_scale = basalt_load_f32(norm_params, 15ul);
        const uint rope_position_offset = basalt_load_u32(shapes, 2ul);
        const uint kv_token_offset = basalt_load_u32(shapes, 3ul);
        const uint input_row_stride = basalt_load_u32(shapes, 4ul);
        const uint suffix_length = basalt_load_u32(shapes, 5ul);
        const uint query_rows = basalt_load_u32(shapes, 6ul);
        const uint prefix_tokens = 0u;

        if (token_idx >= suffix_length) { return; }
        const bool is_query = HAS_QUERIES && head_idx < num_q_heads;
        if (!APPEND_KV && !is_query) { return; }

        const uint gqa_factor = num_q_heads / uint(NUM_KV_HEADS);
        const ulong query_row = is_query
            ? ulong(head_idx / gqa_factor) * ulong(query_rows) + ulong(head_idx % gqa_factor) * ulong(suffix_length) + ulong(token_idx)
            : 0ul;
        const bool is_key = !is_query && head_idx < (num_q_heads + uint(NUM_KV_HEADS));
        const uint kv_head = is_key ? (head_idx - num_q_heads) : (head_idx - num_q_heads - uint(NUM_KV_HEADS));
        const uint token_height = HAS_TRIE ? basalt_load_u32(trie, ulong(token_idx) * 4ul + 2ul) : token_idx;
        const ulong head_base = ulong(token_idx) * ulong(input_row_stride) + ulong(head_idx) * ulong(HEAD_DIM);

        threadgroup float row_input[HEAD_DIM];
        for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) {
            const uint ch = uint(vi) * 32u + lane;
            row_input[ch] = float(qkvg[head_base + ulong(ch)]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint raw_rope_coords_in[3] = {0u, 0u, 0u};
        \(prepareSharedCore)
        """

    static let preparePooledSource = """
        constexpr bool POOL_KEYS = true;
        constexpr bool HAS_V_SCALES = false;
        constexpr ushort VALUES_PER_LANE = HEAD_DIM / 32;
        const uint token_idx = threadgroup_position_in_grid.x;
        const uint head_idx = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;

        const uint num_q_heads = basalt_load_u32(shapes, 0ul);
        const uint rope_dim = basalt_load_u32(shapes, 1ul);
        const float rope_scale = basalt_load_f32(norm_params, 15ul);
        const uint rope_position_offset = basalt_load_u32(shapes, 2ul);
        const uint kv_token_offset = basalt_load_u32(shapes, 3ul);
        const uint input_row_stride = basalt_load_u32(shapes, 4ul);
        const uint suffix_length = basalt_load_u32(shapes, 5ul);
        const uint query_rows = basalt_load_u32(shapes, 6ul);
        const uint prefix_tokens = basalt_load_u32(shapes, 7ul);

        if (token_idx >= suffix_length) { return; }
        const bool is_query = HAS_QUERIES && head_idx < num_q_heads;
        if (!APPEND_KV && !is_query) { return; }

        const uint gqa_factor = num_q_heads / uint(NUM_KV_HEADS);
        const ulong query_row = is_query
            ? ulong(head_idx / gqa_factor) * ulong(query_rows) + ulong(head_idx % gqa_factor) * ulong(suffix_length) + ulong(token_idx)
            : 0ul;
        const bool is_key = !is_query && head_idx < (num_q_heads + uint(NUM_KV_HEADS));
        const uint kv_head = is_key ? (head_idx - num_q_heads) : 0u;
        const uint token_height = HAS_TRIE ? basalt_load_u32(trie, ulong(token_idx) * 4ul + 2ul) : token_idx;
        const ulong head_base = ulong(token_idx) * ulong(input_row_stride) + ulong(head_idx) * ulong(HEAD_DIM);

        threadgroup float row_input[HEAD_DIM];
        if (is_key) {
            const uint tail_rows = uint(COMPRESSION_RATIO) - 1u;
            const bool has_mrope = ROPE_KIND == 2 || ROPE_KIND == 3;
            if (token_idx == 0u) {
                for (uint tr = 0u; tr < tail_rows; ++tr) {
                    for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) {
                        const uint ch = uint(vi) * 32u + lane;
                        raw_keys_out[ulong(tr) * ulong(HEAD_DIM) + ulong(ch)] = raw_keys_in[ulong(tr) * ulong(HEAD_DIM) + ulong(ch)];
                    }
                    if (has_mrope && lane < 3u) {
                        raw_rope_coords_out[tr * 3u + lane] = raw_rope_coords_in[tr * 3u + lane];
                    }
                }
            }
            if (has_mrope && lane == 0u) {
                const uint3 coords = uzu_mrope_coordinates(
                    basalt_load_u32(rope_grid, 0ul),
                    basalt_load_u32(rope_grid, 1ul),
                    basalt_load_u32(rope_grid, 2ul),
                    basalt_load_u32(rope_grid, 5ul),
                    rope_position_offset,
                    token_height
                );
                raw_rope_coords_out[(tail_rows + token_idx) * 3u + 0u] = coords.x;
                raw_rope_coords_out[(tail_rows + token_idx) * 3u + 1u] = coords.y;
                raw_rope_coords_out[(tail_rows + token_idx) * 3u + 2u] = coords.z;
            }
            const uint block_start = prefix_tokens - (prefix_tokens % uint(COMPRESSION_RATIO));
            const uint position = prefix_tokens + token_height;
            const bool completes_block = ((position + 1u) % uint(COMPRESSION_RATIO)) == 0u;
            for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) {
                const uint ch = uint(vi) * 32u + lane;
                const T raw_val = qkvg[head_base + ulong(ch)];
                raw_keys_out[ulong(tail_rows + token_idx) * ulong(HEAD_DIM) + ulong(ch)] = raw_val;
                if (!completes_block) {
                    k_codes[uzu_kv_k_code_index(kv_token_offset + token_idx, kv_head, ch, uint(HEAD_DIM), uint(NUM_KV_HEADS), uint(LAYOUT))] = int8_t(0);
                }
            }
            if (!completes_block) {
                if (lane == 0u) {
                    k_scales[uzu_kv_scale_index(kv_token_offset + token_idx, kv_head, uint(NUM_KV_HEADS), uint(LAYOUT))] = bfloat16_t(1.0f);
                }
                return;
            }
            float sums[VALUES_PER_LANE];
            for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) { sums[vi] = 0.0f; }
            for (uint i = 0u; i < uint(COMPRESSION_RATIO); ++i) {
                const int raw_slot = basalt_load_i32(block_token_rows, ulong(token_idx) * ulong(COMPRESSION_RATIO) + ulong(i));
                if (raw_slot < 0) { continue; }
                const uint slot = uint(raw_slot);
                for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) {
                    const uint ch = uint(vi) * 32u + lane;
                    float v = 0.0f;
                    if (slot >= prefix_tokens) {
                        const uint suffix_idx = slot - prefix_tokens;
                        if (suffix_idx < suffix_length) {
                            v = float(qkvg[ulong(suffix_idx) * ulong(input_row_stride) + ulong(head_idx) * ulong(HEAD_DIM) + ulong(ch)]);
                        }
                    } else if (slot >= block_start) {
                        const uint in_idx = slot - block_start;
                        if (in_idx < tail_rows) {
                            v = float(raw_keys_in[ulong(in_idx) * ulong(HEAD_DIM) + ulong(ch)]);
                        }
                    }
                    sums[vi] += v;
                }
            }
            for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) {
                row_input[uint(vi) * 32u + lane] = float(T(sums[vi] / float(COMPRESSION_RATIO)));
            }
        } else {
            for (ushort vi = 0; vi < VALUES_PER_LANE; ++vi) {
                const uint ch = uint(vi) * 32u + lane;
                row_input[ch] = float(qkvg[head_base + ulong(ch)]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint8_t value_norm_scales[1] = {0};
        uint8_t v_codes[1];
        bfloat16_t v_scales[1];
        \(prepareSharedCore)
        """
}
