import BasaltCore
import Foundation
import MLX

extension UzuAttentionPrepareKernel {
    static let kvCacheUpdateKernel = MLXFast.metalKernel(
        name: "uzu_kv_cache_update",
        inputNames: ["in_k_codes", "in_v_codes", "in_k_scales", "in_v_scales", "slot_sources", "shapes"],
        outputNames: ["out_k_codes", "out_v_codes", "out_k_scales", "out_v_scales"],
        source: UzuAttentionCacheMSL.kvCacheUpdateSource,
        header: UzuAttentionPrepareMSL.header,
        ensureRowContiguous: true
    )

    static let kvCacheAppendKernel = MLXFast.metalKernel(
        name: "uzu_kv_cache_append",
        inputNames: [
            "in_k_codes", "in_v_codes", "in_k_scales", "in_v_scales",
            "suf_k_codes", "suf_v_codes", "suf_k_scales", "suf_v_scales",
            "shapes",
        ],
        outputNames: ["out_k_codes", "out_v_codes", "out_k_scales", "out_v_scales"],
        source: UzuAttentionCacheMSL.kvCacheAppendSource,
        header: UzuAttentionPrepareMSL.header,
        ensureRowContiguous: true
    )

    static let indexerBlockUpdateKernel = MLXFast.metalKernel(
        name: "uzu_indexer_block_update",
        inputNames: ["in_block_codes", "in_block_scales", "accepted_indices", "shapes"],
        outputNames: ["out_block_codes", "out_block_scales"],
        source: UzuAttentionCacheMSL.indexerBlockUpdateSource,
        header: UzuAttentionPrepareMSL.header,
        ensureRowContiguous: true
    )

    static let indexerUnpooledUpdateKernel = MLXFast.metalKernel(
        name: "uzu_indexer_unpooled_update",
        inputNames: ["in_unpooled_keys", "in_unpooled_rope_coords", "accepted_indices", "shapes"],
        outputNames: ["out_unpooled_keys", "out_unpooled_rope_coords"],
        source: UzuAttentionCacheMSL.indexerUnpooledUpdateSource,
        header: UzuAttentionPrepareMSL.header,
        ensureRowContiguous: true
    )
}

enum UzuAttentionCacheMSL {
    static let kvCacheUpdateSource = """
        const uint head_dim = basalt_load_u32(shapes, 0ul);
        const uint num_kv_heads = basalt_load_u32(shapes, 1ul);
        const uint total_slots = basalt_load_u32(shapes, 2ul);
        const uint layout = basalt_load_u32(shapes, 3ul);

        const uint elem = thread_position_in_grid.x;
        const uint dst_slot = thread_position_in_grid.y;
        const uint elems_per_slot = num_kv_heads * head_dim;
        if (elem >= elems_per_slot || dst_slot >= total_slots) { return; }

        const uint kv_head = elem / head_dim;
        const uint channel = elem % head_dim;
        const uint src_slot = basalt_load_u32(slot_sources, ulong(dst_slot));

        const ulong src_k = uzu_kv_k_code_index(src_slot, kv_head, channel, head_dim, num_kv_heads, layout);
        const ulong dst_k = uzu_kv_k_code_index(dst_slot, kv_head, channel, head_dim, num_kv_heads, layout);
        out_k_codes[dst_k] = in_k_codes[src_k];

        const uint src_sc = uzu_kv_scale_index(src_slot, kv_head, num_kv_heads, layout);
        const uint dst_sc = uzu_kv_scale_index(dst_slot, kv_head, num_kv_heads, layout);
        if (channel == 0u) {
            out_k_scales[dst_sc] = in_k_scales[src_sc];
        }
        if (!KEYS_ONLY) {
            const ulong src_v = uzu_kv_v_code_index(src_slot, kv_head, channel, head_dim, num_kv_heads, layout);
            const ulong dst_v = uzu_kv_v_code_index(dst_slot, kv_head, channel, head_dim, num_kv_heads, layout);
            out_v_codes[dst_v] = in_v_codes[src_v];
            if (channel == 0u) {
                out_v_scales[dst_sc] = in_v_scales[src_sc];
            }
        }
        """

    static let kvCacheAppendSource = """
        const uint head_dim = basalt_load_u32(shapes, 0ul);
        const uint num_kv_heads = basalt_load_u32(shapes, 1ul);
        const uint total_slots = basalt_load_u32(shapes, 2ul);
        const uint layout = basalt_load_u32(shapes, 3ul);
        const uint token_offset = basalt_load_u32(shapes, 4ul);
        const uint suffix_len = basalt_load_u32(shapes, 5ul);
        const uint in_slots = basalt_load_u32(shapes, 6ul);
        const uint suf_layout = basalt_load_u32(shapes, 7ul);

        const uint elem = thread_position_in_grid.x;
        const uint dst_slot = thread_position_in_grid.y;
        const uint elems_per_slot = num_kv_heads * head_dim;
        if (elem >= elems_per_slot || dst_slot >= total_slots) { return; }

        const uint kv_head = elem / head_dim;
        const uint channel = elem % head_dim;
        const ulong dst_k = uzu_kv_k_code_index(dst_slot, kv_head, channel, head_dim, num_kv_heads, layout);
        const uint dst_sc = uzu_kv_scale_index(dst_slot, kv_head, num_kv_heads, layout);

        const bool in_suffix = (dst_slot >= token_offset) && (dst_slot < token_offset + suffix_len);
        if (in_suffix) {
            const uint suf_slot = dst_slot - token_offset;
            const ulong suf_k = uzu_kv_k_code_index(suf_slot, kv_head, channel, head_dim, num_kv_heads, suf_layout);
            const uint suf_sc = uzu_kv_scale_index(suf_slot, kv_head, num_kv_heads, suf_layout);
            out_k_codes[dst_k] = suf_k_codes[suf_k];
            if (channel == 0u) {
                out_k_scales[dst_sc] = suf_k_scales[suf_sc];
            }
            if (!KEYS_ONLY) {
                const ulong suf_v = uzu_kv_v_code_index(suf_slot, kv_head, channel, head_dim, num_kv_heads, suf_layout);
                const ulong dst_v = uzu_kv_v_code_index(dst_slot, kv_head, channel, head_dim, num_kv_heads, layout);
                out_v_codes[dst_v] = suf_v_codes[suf_v];
                if (channel == 0u) {
                    out_v_scales[dst_sc] = suf_v_scales[suf_sc];
                }
            }
        } else if (dst_slot < in_slots) {
            const ulong src_k = uzu_kv_k_code_index(dst_slot, kv_head, channel, head_dim, num_kv_heads, layout);
            const uint src_sc = uzu_kv_scale_index(dst_slot, kv_head, num_kv_heads, layout);
            out_k_codes[dst_k] = in_k_codes[src_k];
            if (channel == 0u) {
                out_k_scales[dst_sc] = in_k_scales[src_sc];
            }
            if (!KEYS_ONLY) {
                const ulong src_v = uzu_kv_v_code_index(dst_slot, kv_head, channel, head_dim, num_kv_heads, layout);
                const ulong dst_v = uzu_kv_v_code_index(dst_slot, kv_head, channel, head_dim, num_kv_heads, layout);
                out_v_codes[dst_v] = in_v_codes[src_v];
                if (channel == 0u) {
                    out_v_scales[dst_sc] = in_v_scales[src_sc];
                }
            }
        } else {
            out_k_codes[dst_k] = int8_t(0);
            if (channel == 0u) {
                out_k_scales[dst_sc] = bfloat16_t(1.0f);
            }
            if (!KEYS_ONLY) {
                const ulong dst_v = uzu_kv_v_code_index(dst_slot, kv_head, channel, head_dim, num_kv_heads, layout);
                out_v_codes[dst_v] = uchar(128u);
                if (channel == 0u) {
                    out_v_scales[dst_sc] = bfloat16_t(1.0f);
                }
            }
        }
        """

    static let indexerBlockUpdateSource = """
        const uint head_dim = basalt_load_u32(shapes, 0ul);
        const uint total_block_rows = basalt_load_u32(shapes, 1ul);
        const uint accepted_count = basalt_load_u32(shapes, 2ul);
        const uint prefix_tokens = basalt_load_u32(shapes, 3ul);
        const uint cached_block_row = basalt_load_u32(shapes, 4ul);
        const uint compression_ratio = basalt_load_u32(shapes, 5ul);

        const uint channel = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        if (channel >= head_dim || row >= total_block_rows) { return; }

        uint src_row = row;
        if (row >= cached_block_row) {
            const uint completed_pos = (row - cached_block_row) * compression_ratio + (compression_ratio - 1u);
            if (completed_pos >= prefix_tokens && (completed_pos - prefix_tokens) < accepted_count) {
                src_row = basalt_load_u32(accepted_indices, ulong(completed_pos - prefix_tokens));
            }
        }
        out_block_codes[ulong(row) * ulong(head_dim) + ulong(channel)] =
            in_block_codes[ulong(src_row) * ulong(head_dim) + ulong(channel)];
        if (channel == 0u) {
            out_block_scales[row] = in_block_scales[src_row];
        }
        """

    static let indexerUnpooledUpdateSource = """
        const uint head_dim = basalt_load_u32(shapes, 0ul);
        const uint unpooled_rows = basalt_load_u32(shapes, 1ul);
        const uint accepted_count = basalt_load_u32(shapes, 2ul);
        const uint prefix_tokens = basalt_load_u32(shapes, 3ul);
        const uint compression_ratio = basalt_load_u32(shapes, 5ul);

        const uint channel = thread_position_in_grid.x;
        const uint row = thread_position_in_grid.y;
        if (channel >= head_dim || row >= unpooled_rows) { return; }

        const uint partial_block_start = ((prefix_tokens + accepted_count) / compression_ratio) * compression_ratio;
        const uint partial_count = (prefix_tokens + accepted_count) - partial_block_start;
        uint src_row = row;
        if (row < partial_count) {
            const uint token_pos = partial_block_start + row;
            if (token_pos >= prefix_tokens && (token_pos - prefix_tokens) < accepted_count) {
                const uint draft_node = basalt_load_u32(accepted_indices, ulong(token_pos - prefix_tokens));
                src_row = (compression_ratio - 1u) + draft_node;
            }
        }
        out_unpooled_keys[ulong(row) * ulong(head_dim) + ulong(channel)] =
            in_unpooled_keys[ulong(src_row) * ulong(head_dim) + ulong(channel)];
        if (HAS_ROPE_COORDS && channel < 3u) {
            out_unpooled_rope_coords[ulong(row) * 3ul + ulong(channel)] =
                in_unpooled_rope_coords[ulong(src_row) * 3ul + ulong(channel)];
        }
        """
}
