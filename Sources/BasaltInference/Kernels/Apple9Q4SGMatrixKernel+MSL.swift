import BasaltCore

enum Apple9Q4SGMatrixMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.math, .simdgroup, .simdgroupMatrix, .templatedLoads],
        extra: """
        template <bool B, typename T1, typename T2> struct a9q4_if { using type = T2; };
        template <typename T1, typename T2> struct a9q4_if<true, T1, T2> { using type = T1; };

        inline void a9q4_unpack8_128(uint word, threadgroup bfloat* dst) {
            const bfloat2 p0 = as_type<bfloat2>((word & 0x000F000Fu) | 0x43004300u);
            const bfloat2 p1 = as_type<bfloat2>(((word >> 4u) & 0x000F000Fu) | 0x43004300u);
            const bfloat2 p2 = as_type<bfloat2>(((word >> 8u) & 0x000F000Fu) | 0x43004300u);
            const bfloat2 p3 = as_type<bfloat2>(((word >> 12u) & 0x000F000Fu) | 0x43004300u);
            dst[0] = p0.x; dst[1] = p1.x; dst[2] = p2.x; dst[3] = p3.x;
            dst[4] = p0.y; dst[5] = p1.y; dst[6] = p2.y; dst[7] = p3.y;
        }

        inline void a9q4_unpack8_128(uint word, threadgroup float* dst) {
            const float2 p0 = float2(as_type<bfloat2>((word & 0x000F000Fu) | 0x43004300u));
            const float2 p1 = float2(as_type<bfloat2>(((word >> 4u) & 0x000F000Fu) | 0x43004300u));
            const float2 p2 = float2(as_type<bfloat2>(((word >> 8u) & 0x000F000Fu) | 0x43004300u));
            const float2 p3 = float2(as_type<bfloat2>(((word >> 12u) & 0x000F000Fu) | 0x43004300u));
            dst[0] = p0.x; dst[1] = p1.x; dst[2] = p2.x; dst[3] = p3.x;
            dst[4] = p0.y; dst[5] = p1.y; dst[6] = p2.y; dst[7] = p3.y;
        }
        """
    )

    static let decodeSource = """
        const ulong M = ulong(basalt_load_u32(meta, 0ul));
        const ulong N = ulong(basalt_load_u32(meta, 1ul));
        const ulong K = ulong(basalt_load_u32(meta, 2ul));
        if (M == 0ul || M > 8ul || N == 0ul || K == 0ul || (K & 63ul) != 0ul) { return; }
        using MatEl = typename a9q4_if<IS_BF16, bfloat, float>::type;
        using MatTile = typename a9q4_if<IS_BF16, simdgroup_bfloat8x8, simdgroup_float8x8>::type;
        constexpr uint STRIDE = IS_BF16 ? 72u : 68u;
        const ulong groups = K >> 6ul;
        const ulong words_per_row = K >> 3ul;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong n_base = ulong(threadgroup_position_in_grid.y) * 32ul;
        if (n_base >= N) { return; }
        threadgroup MatEl x_tile[8u * STRIDE];
        threadgroup MatEl w_tile[32u * STRIDE];
        threadgroup float d_scratch[4][64];
        threadgroup float group_sum[8];
        static_assert(
            sizeof(x_tile) + sizeof(w_tile) + sizeof(d_scratch) + sizeof(group_sum) <= 32768,
            "TG > 32KB"
        );
        const uint xr = tid >> 4u;
        const uint xc = (tid & 15u) * 4u;
        const uint wr = tid >> 2u;
        const uint wchunk = (tid & 3u) * 2u;
        const ulong w_row = n_base + ulong(wr);
        const uint j_col = lane & 7u;
        const uint m0 = lane >> 3u;
        const uint m1 = m0 + 4u;
        const ulong n_col = n_base + ulong(sg) * 8ul + ulong(j_col);
        const ulong safe_n_col = metal::min(n_col, N - 1ul);
        simdgroup_float8x8 grp_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        float out_acc0 = 0.0f;
        float out_acc1 = 0.0f;
        for (ulong g = 0ul; g < groups; ++g) {
            const ulong k0 = g << 6ul;
            float psum = 0.0f;
            const uint x_dst = xr * STRIDE + xc;
            if (ulong(xr) < M) {
                const ulong x_off = ulong(xr) * K + k0 + ulong(xc);
                const float x0 = basalt_load_f32(x, x_off);
                const float x1 = basalt_load_f32(x, x_off + 1ul);
                const float x2 = basalt_load_f32(x, x_off + 2ul);
                const float x3 = basalt_load_f32(x, x_off + 3ul);
                x_tile[x_dst + 0u] = static_cast<MatEl>(x0);
                x_tile[x_dst + 1u] = static_cast<MatEl>(x1);
                x_tile[x_dst + 2u] = static_cast<MatEl>(x2);
                x_tile[x_dst + 3u] = static_cast<MatEl>(x3);
                psum = (x0 + x1) + (x2 + x3);
            } else {
                x_tile[x_dst + 0u] = static_cast<MatEl>(0.0f);
                x_tile[x_dst + 1u] = static_cast<MatEl>(0.0f);
                x_tile[x_dst + 2u] = static_cast<MatEl>(0.0f);
                x_tile[x_dst + 3u] = static_cast<MatEl>(0.0f);
            }
            psum += simd_shuffle_xor(psum, ushort(8u));
            psum += simd_shuffle_xor(psum, ushort(4u));
            psum += simd_shuffle_xor(psum, ushort(2u));
            psum += simd_shuffle_xor(psum, ushort(1u));
            if ((tid & 15u) == 0u) {
                group_sum[xr] = psum;
            }
            const uint w_dst = wr * STRIDE + wchunk * 8u;
            if (w_row < N) {
                const ulong w_off = w_row * words_per_row + (g << 3ul) + ulong(wchunk);
                const uint word0 = basalt_load_u32(w, w_off);
                const uint word1 = basalt_load_u32(w, w_off + 1ul);
                a9q4_unpack8_128(word0, w_tile + w_dst);
                a9q4_unpack8_128(word1, w_tile + w_dst + 8u);
            } else {
                for (uint i = 0u; i < 16u; ++i) {
                    w_tile[w_dst + i] = static_cast<MatEl>(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                MatTile a_mat;
                MatTile b_mat;
                simdgroup_load(a_mat, x_tile + ks, ulong(STRIDE), ulong2(0ul, 0ul), false);
                simdgroup_load(
                    b_mat,
                    w_tile + sg * 8u * STRIDE + ks,
                    ulong(STRIDE),
                    ulong2(0ul, 0ul),
                    true
                );
                simdgroup_multiply_accumulate(grp_acc, a_mat, b_mat, grp_acc);
            }
            simdgroup_store(grp_acc, d_scratch[sg], 8ul, ulong2(0ul, 0ul), false);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const ulong sb_off = safe_n_col * groups + g;
            const float sc = basalt_load_f32(scales, sb_off);
            const float bi = basalt_load_f32(biases, sb_off);
            const float gs0 = group_sum[m0];
            const float d0 = fma(-128.0f, gs0, d_scratch[sg][lane]);
            out_acc0 = fma(gs0, bi, fma(d0, sc, out_acc0));
            if (M > 4ul) {
                const float gs1 = group_sum[m1];
                const float d1 = fma(-128.0f, gs1, d_scratch[sg][lane + 32u]);
                out_acc1 = fma(gs1, bi, fma(d1, sc, out_acc1));
            }
            grp_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (n_col < N) {
            if (ulong(m0) < M) {
                out[ulong(m0) * N + n_col] = static_cast<T>(out_acc0);
            }
            if (ulong(m1) < M) {
                out[ulong(m1) * N + n_col] = static_cast<T>(out_acc1);
            }
        }
        """
}
