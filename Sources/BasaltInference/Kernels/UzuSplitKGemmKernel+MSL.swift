import BasaltCore
import MLX

enum UzuSplitKGemmMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.math, .simdgroup, .templatedLoads, .nanMath, .softcapMath],
        extra: """
        inline float uzu_wht32_lane(float v, uint lane) {
            for (uint h = 1u; h < 32u; h <<= 1u) {
                const float other = simd_shuffle_xor(v, ushort(h));
                v = other + (((lane & h) != 0u) ? -v : v);
            }
            return v * 0.176776695f;
        }
        """
    )

    static let partialSource = """
        constexpr uint SIMD_W = 32u;
        constexpr uint SG_COUNT = 4u;
        constexpr uint PACK = 32u / uint(B);
        constexpr uint TILE_K = 128u;
        constexpr uint TILE_STRIDE = TILE_K + 1u;

        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * SIMD_W + lane;

        const uint K = basalt_load_u32(dims, 0ul);
        const uint N = basalt_load_u32(dims, 1ul);
        const uint M = basalt_load_u32(dims, 2ul);
        const uint split_k = basalt_load_u32(dims, 3ul);
        const uint n_blocks = basalt_load_u32(dims, 4ul);

        const uint gy = threadgroup_position_in_grid.y;
        const uint k_part = gy / n_blocks;
        const uint n_block = gy % n_blocks;
        const uint col = n_block * SG_COUNT + sg;

        if (k_part >= split_k || M == 0u || M > uint(M_CAP) || K == 0u) { return; }

        const ulong k_u = ulong(K);
        const ulong n_u = ulong(N);
        const ulong kg_u = ulong(K / uint(G));
        const ulong kw_u = ulong(K / PACK);
        const ulong part_base = ulong(k_part) * ulong(M) * n_u;

        float acc[M_CAP];
        for (uint m = 0u; m < M; ++m) { acc[m] = 0.0f; }

        threadgroup float x_tile[uint(M_CAP) * TILE_STRIDE];
        const uint k_chunk_step = split_k * TILE_K;

        for (uint k_base = k_part * TILE_K; k_base < K; k_base += k_chunk_step) {
            const uint tile_len = metal::min(TILE_K, K - k_base);
            for (uint t = tid; t < tile_len; t += (SIMD_W * SG_COUNT)) {
                const ulong kg = ulong(k_base + t);
                for (uint m = 0u; m < M; ++m) {
                    x_tile[m * TILE_STRIDE + t] = basalt_load_f32(x, ulong(m) * k_u + kg);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint k_local = lane * 4u;
            if (col < N && k_local < tile_len) {
                const uint k_global = k_base + k_local;
                const ulong col_u = ulong(col);
                const ulong g_idx = ulong(k_global / uint(G));
                const ulong sb_off = col_u * kg_u + g_idx;
                const float sc = basalt_load_f32(scales, sb_off);
                const float bi = basalt_load_f32(biases, sb_off);
                float w_deq[4];
                if (B == 4) {
                    const uint32_t word = basalt_load_u32(w, col_u * kw_u + ulong(k_global / 8u));
                    const uint nib_shift = (lane & 1u) * 16u;
                    for (uint j = 0u; j < 4u; ++j) {
                        w_deq[j] = fma(sc, float((word >> (nib_shift + 4u * j)) & 0xFu), bi);
                    }
                } else {
                    const uint32_t word = basalt_load_u32(w, col_u * kw_u + ulong(k_global / 4u));
                    for (uint j = 0u; j < 4u; ++j) {
                        w_deq[j] = fma(sc, float((word >> (8u * j)) & 0xFFu), bi);
                    }
                }
                for (uint m = 0u; m < M; ++m) {
                    const uint x_base = m * TILE_STRIDE + k_local;
                    float dot = 0.0f;
                    for (uint j = 0u; j < 4u; ++j) {
                        dot = fma(w_deq[j], x_tile[x_base + j], dot);
                    }
                    acc[m] += dot;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (col < N) {
            for (uint m = 0u; m < M; ++m) {
                const float total = simd_sum(acc[m]);
                if (lane == 0u) {
                    partial_out[part_base + ulong(m) * n_u + ulong(col)] = total;
                }
            }
        }
        """

    static let reduceSource = """
        const uint tid = thread_position_in_threadgroup.x;
        const uint tg_idx = threadgroup_position_in_grid.x;
        const uint idx = tg_idx * 256u + tid;
        const uint lane = thread_index_in_simdgroup;

        const uint element_count = basalt_load_u32(dims, 0ul);
        const uint partition_count = basalt_load_u32(dims, 1ul);
        const uint column_count = basalt_load_u32(dims, 2ul);
        if (column_count == 0u) { return; }

        const float output_scale = basalt_load_f32(scalars, 0ul);
        const float soft_cap = basalt_load_f32(scalars, 1ul);
        const ulong elem_u = ulong(element_count);
        const bool active = idx < element_count;
        const ulong col = active ? ulong(idx % column_count) : 0ul;

        float acc = 0.0f;
        if (active) {
            if (TWO_PARTITIONS) {
                acc = basalt_load_f32(partials, ulong(idx))
                    + basalt_load_f32(partials, elem_u + ulong(idx));
            } else {
                for (uint p = 0u; p < partition_count; ++p) {
                    acc += basalt_load_f32(partials, ulong(p) * elem_u + ulong(idx));
                }
            }
            if (HAS_LINEAR_BIAS) {
                acc += basalt_load_f32(linear_bias, col);
            }
            if (HAS_SCALE) {
                acc *= output_scale;
            }
            if (HAS_BIAS && !HAS_RHT) {
                acc += basalt_load_f32(output_bias, col);
            }
            if (HAS_SOFT_CAP) {
                acc = basalt_softcap(acc, soft_cap);
            }
        }
        if (HAS_RHT) {
            acc = uzu_wht32_lane(acc, lane);
            if (active) {
                acc *= float(basalt_load_i32(rht_factors, col));
                if (HAS_BIAS) {
                    acc += basalt_load_f32(output_bias, col);
                }
            }
        }
        if (active) {
            output[idx] = static_cast<T>(acc);
        }
        """
}
