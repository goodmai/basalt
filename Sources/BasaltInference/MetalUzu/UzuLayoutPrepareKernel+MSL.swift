import MLX

enum UzuLayoutPrepareMSL {
    static let header = """
        #include <metal_stdlib>
        using namespace metal;

        template <typename P>
        inline uint uzu_lp_u32(P ptr, ulong idx) {
            return uint(ptr[idx]);
        }

        template <typename P>
        inline uint uzu_codes_in_activation_order_w2(P source, ulong base_idx, uint column) {
            constexpr uint QUANTS_PER_BYTE = 4u;
            const uint source_byte = column / QUANTS_PER_BYTE;
            uint packed = 0u;
            for (uint sw = 0u; sw < QUANTS_PER_BYTE; ++sw) {
                const uint codes = uzu_lp_u32(source, base_idx + ulong(sw)) >> (8u * source_byte);
                for (uint code = 0u; code < QUANTS_PER_BYTE; ++code) {
                    packed |= ((codes >> (2u * code)) & 3u) << (8u * code + 2u * sw);
                }
            }
            return packed;
        }
        """

    static let prepareInterleavedRowsSource = """
        const uint row_words = uzu_lp_u32(dims, 0ul);
        const uint strip = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint strip_words = 32u * row_words;
        const ulong strip_base = ulong(strip) * ulong(strip_words);

        for (uint idx = tid; idx < strip_words; idx += 1024u) {
            const uint slot = idx & 31u;
            const uint rm = ((slot & 3u) * 8u + (slot >> 2u)) * row_words + (idx >> 5u);
            packed[strip_base + ulong(idx)] = uzu_lp_u32(weights, strip_base + ulong(rm));
        }
        """

    static let unpackInterleavedRowsSource = """
        const uint row_words = uzu_lp_u32(dims, 0ul);
        const uint strip = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint strip_words = 32u * row_words;
        const ulong strip_base = ulong(strip) * ulong(strip_words);

        for (uint idx = tid; idx < strip_words; idx += 1024u) {
            const uint slot = idx & 31u;
            const uint rm = ((slot & 3u) * 8u + (slot >> 2u)) * row_words + (idx >> 5u);
            unpacked[strip_base + ulong(rm)] = uzu_lp_u32(packed, strip_base + ulong(idx));
        }
        """

    static let prepareGemmBLayoutSource = """
        const uint row_words = uzu_lp_u32(dims, 0ul);
        const uint row_block = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;

        const uint block_rows = (BITS == 2) ? 16u : 32u;
        const uint row_fragments = block_rows / 16u;
        const uint col_fragments = (BITS == 4) ? 1u : 2u;
        const uint lane_words = row_fragments * 2u * col_fragments;
        const uint row_slot_stride = (BITS == 2) ? 1u : col_fragments;
        const uint col_stride = (BITS == 2) ? 2u : 1u;

        const uint block_words = block_rows * row_words;
        const ulong block_off = ulong(row_block) * ulong(block_words);

        for (uint idx = tid; idx < block_words; idx += 1024u) {
            const uint chunk = idx / (32u * lane_words);
            const uint word = idx % lane_words;
            const uint lane = (idx / lane_words) & 31u;
            const uint quad = lane >> 2u;
            const uint pos_y = (quad & 4u) + ((lane >> 1u) & 3u);
            const uint pos_x = ((quad & 2u) + (lane & 1u)) * 4u;
            const uint frag_row = word / (2u * col_fragments);
            const uint row_slot = (word / row_slot_stride) & 1u;
            const uint frag_col = (word / col_stride) % col_fragments;
            const uint row = pos_y + frag_row * 16u + row_slot * 8u;
            const ulong src_off = block_off + ulong(row) * ulong(row_words)
                + ulong((chunk * col_fragments + frag_col) * 4u);
            const uint out_word = (BITS == 2)
                ? uzu_codes_in_activation_order_w2(weights, src_off, pos_x)
                : uzu_lp_u32(weights, src_off + ulong(pos_x >> 2u));
            packed[block_off + ulong(idx)] = out_word;
        }
        """
}
