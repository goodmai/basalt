import BasaltCore
import MLX

enum UzuMXUTiledGemvMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.math, .simdgroup, .templatedLoads, .nanMath, .softcapMath],
        extra: """
        inline float uzu_mxu_wht32(float v, uint lane) {
            for (uint h = 1u; h < 32u; h <<= 1u) {
                const float other = simd_shuffle_xor(v, ushort(h));
                v = other + (((lane & h) != 0u) ? -v : v);
            }
            return v * 0.176776695f;
        }
        """
    )

    static let packSource = """
        const uint words_per_chunk = (B == 4) ? 4u : 8u;
        const uint block = threadgroup_position_in_grid.y;
        const uint k_chunk = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;

        const uint k_chunks = basalt_load_u32(dims, 0ul);
        const uint n_blocks = basalt_load_u32(dims, 1ul);
        if (block >= n_blocks || k_chunk >= k_chunks) { return; }

        const ulong row = ulong(block) * 32ul + ulong(lane);
        const ulong row_words = ulong(k_chunks) * ulong(words_per_chunk);
        const ulong src_base = row * row_words + ulong(k_chunk) * ulong(words_per_chunk);
        const ulong dst_base = (ulong(block) * ulong(k_chunks) + ulong(k_chunk))
            * 32ul * ulong(words_per_chunk)
            + ulong(lane) * ulong(words_per_chunk);

        for (uint w = 0u; w < words_per_chunk; ++w) {
            packed_out[dst_base + ulong(w)] = basalt_load_u32(weights_in, src_base + ulong(w));
        }
        """

    static let gemvSource = """
        constexpr uint K_SPLIT = 8u;
        constexpr uint CHUNK_VALUES = 32u;
        constexpr uint WORDS_PER_CHUNK = (B == 4) ? 4u : 8u;

        const uint lane = thread_index_in_simdgroup;
        const uint k_slice = simdgroup_index_in_threadgroup;
        const uint block = threadgroup_position_in_grid.y;

        const uint in_vec_size = basalt_load_u32(dims, 0ul);
        const uint out_vec_size = basalt_load_u32(dims, 1ul);
        const uint batch_rows = basalt_load_u32(dims, 2ul);
        const float ab_scale = basalt_load_f32(scalars, 0ul);
        const float soft_cap = basalt_load_f32(scalars, 1ul);

        const uint n_blocks = out_vec_size / 32u;
        if (block >= n_blocks || in_vec_size == 0u) { return; }

        const uint chunks = in_vec_size / CHUNK_VALUES;
        const uint groups_per_row = in_vec_size / uint(G);
        const uint out_row = block * 32u + lane;

        threadgroup float shared_x[K_SPLIT * 32u];
        threadgroup float shared_results[K_SPLIT * 32u];

        for (uint m = 0u; m < batch_rows; ++m) {
            float acc = 0.0f;
            const ulong a_row_base = ulong(m) * ulong(in_vec_size);
            const ulong sb_row_base = ulong(out_row) * ulong(groups_per_row);

            for (uint chunk = k_slice; chunk < chunks; chunk += K_SPLIT) {
                const uint k_base = chunk * CHUNK_VALUES;
                shared_x[k_slice * 32u + lane] = basalt_load_f32(a, a_row_base + ulong(k_base + lane));
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const ulong g_idx = ulong(k_base / uint(G));
                const float sc = basalt_load_f32(scales, sb_row_base + g_idx);
                const float bi = basalt_load_f32(biases, sb_row_base + g_idx);
                const ulong w_base = (ulong(block) * ulong(chunks) + ulong(chunk))
                    * 32ul * ulong(WORDS_PER_CHUNK)
                    + ulong(lane) * ulong(WORDS_PER_CHUNK);

                float dot = 0.0f;
                float xsum = 0.0f;
                const uint x_off = k_slice * 32u;
                if (B == 4) {
                    for (uint w = 0u; w < 4u; ++w) {
                        const uint word = basalt_load_u32(b, w_base + ulong(w));
                        const uint x_word = x_off + w * 8u;
                        for (uint j = 0u; j < 8u; ++j) {
                            const float xv = shared_x[x_word + j];
                            xsum += xv;
                            dot = fma(float((word >> (4u * j)) & 0xFu), xv, dot);
                        }
                    }
                } else {
                    for (uint w = 0u; w < 8u; ++w) {
                        const uint word = basalt_load_u32(b, w_base + ulong(w));
                        const uint x_word = x_off + w * 4u;
                        for (uint j = 0u; j < 4u; ++j) {
                            const float xv = shared_x[x_word + j];
                            xsum += xv;
                            dot = fma(float((word >> (8u * j)) & 0xFFu), xv, dot);
                        }
                    }
                }
                acc += fma(sc, dot, bi * xsum);
            }

            shared_results[k_slice * 32u + lane] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (k_slice == 0u) {
                float value = 0.0f;
                for (uint s = 0u; s < K_SPLIT; ++s) {
                    value += shared_results[s * 32u + lane];
                }
                if (HAS_SCALE) {
                    value *= ab_scale;
                }
                if (HAS_BIAS && !HAS_RHT) {
                    value += basalt_load_f32(output_bias, ulong(out_row));
                }
                if (HAS_SOFT_CAP) {
                    value = basalt_softcap(value, soft_cap);
                }
                if (HAS_RHT) {
                    value = uzu_mxu_wht32(value, lane);
                    value *= float(basalt_load_i32(rht_factors, ulong(out_row)));
                    if (HAS_BIAS) {
                        value += basalt_load_f32(output_bias, ulong(out_row));
                    }
                }
                d[ulong(m) * ulong(out_vec_size) + ulong(out_row)] = static_cast<T>(value);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """
}
