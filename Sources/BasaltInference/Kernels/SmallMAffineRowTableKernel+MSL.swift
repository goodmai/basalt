import BasaltCore

enum SmallMAffineRowTableMSL {
    private static let dequantHelpers = """
        template <typename T>
        inline float smrt_weight(float scale, uint code, float bias) {
            return fma(scale, float(code), bias);
        }

        template <>
        inline float smrt_weight<half>(float scale, uint code, float bias) {
            return float(half(fma(scale, float(code), bias)));
        }

        template <typename T>
        inline void smrt_dequant_q4_u32(uint word, float sc, float bi, threadgroup float* dst) {
            dst[0] = smrt_weight<T>(sc, word & 0xFu, bi);
            dst[1] = smrt_weight<T>(sc, (word >> 4u) & 0xFu, bi);
            dst[2] = smrt_weight<T>(sc, (word >> 8u) & 0xFu, bi);
            dst[3] = smrt_weight<T>(sc, (word >> 12u) & 0xFu, bi);
            dst[4] = smrt_weight<T>(sc, (word >> 16u) & 0xFu, bi);
            dst[5] = smrt_weight<T>(sc, (word >> 20u) & 0xFu, bi);
            dst[6] = smrt_weight<T>(sc, (word >> 24u) & 0xFu, bi);
            dst[7] = smrt_weight<T>(sc, (word >> 28u) & 0xFu, bi);
        }

        template <typename T>
        inline void smrt_dequant_q4_u4(uint4 packed, float sc, float bi, threadgroup float* dst) {
            smrt_dequant_q4_u32<T>(packed.x, sc, bi, dst);
            smrt_dequant_q4_u32<T>(packed.y, sc, bi, dst + 8u);
            smrt_dequant_q4_u32<T>(packed.z, sc, bi, dst + 16u);
            smrt_dequant_q4_u32<T>(packed.w, sc, bi, dst + 24u);
        }

        template <typename T>
        inline void smrt_dequant_q6_u3(
            uint w0, uint w1, uint w2, float sc, float bi, threadgroup float* dst
        ) {
            dst[0] = smrt_weight<T>(sc, w0 & 0x3Fu, bi);
            dst[1] = smrt_weight<T>(sc, (w0 >> 6u) & 0x3Fu, bi);
            dst[2] = smrt_weight<T>(sc, (w0 >> 12u) & 0x3Fu, bi);
            dst[3] = smrt_weight<T>(sc, (w0 >> 18u) & 0x3Fu, bi);
            dst[4] = smrt_weight<T>(sc, (w0 >> 24u) & 0x3Fu, bi);
            dst[5] = smrt_weight<T>(sc, ((w0 >> 30u) | (w1 << 2u)) & 0x3Fu, bi);
            dst[6] = smrt_weight<T>(sc, (w1 >> 4u) & 0x3Fu, bi);
            dst[7] = smrt_weight<T>(sc, (w1 >> 10u) & 0x3Fu, bi);
            dst[8] = smrt_weight<T>(sc, (w1 >> 16u) & 0x3Fu, bi);
            dst[9] = smrt_weight<T>(sc, (w1 >> 22u) & 0x3Fu, bi);
            dst[10] = smrt_weight<T>(sc, ((w1 >> 28u) | (w2 << 4u)) & 0x3Fu, bi);
            dst[11] = smrt_weight<T>(sc, (w2 >> 2u) & 0x3Fu, bi);
            dst[12] = smrt_weight<T>(sc, (w2 >> 8u) & 0x3Fu, bi);
            dst[13] = smrt_weight<T>(sc, (w2 >> 14u) & 0x3Fu, bi);
            dst[14] = smrt_weight<T>(sc, (w2 >> 20u) & 0x3Fu, bi);
            dst[15] = smrt_weight<T>(sc, (w2 >> 26u) & 0x3Fu, bi);
        }

        template <typename T>
        inline void smrt_dequant_q8_u32(uint word, float sc, float bi, threadgroup float* dst) {
            dst[0] = smrt_weight<T>(sc, word & 0xFFu, bi);
            dst[1] = smrt_weight<T>(sc, (word >> 8u) & 0xFFu, bi);
            dst[2] = smrt_weight<T>(sc, (word >> 16u) & 0xFFu, bi);
            dst[3] = smrt_weight<T>(sc, (word >> 24u) & 0xFFu, bi);
        }

        template <typename T>
        inline void smrt_dequant_q8_u4(uint4 packed, float sc, float bi, threadgroup float* dst) {
            smrt_dequant_q8_u32<T>(packed.x, sc, bi, dst);
            smrt_dequant_q8_u32<T>(packed.y, sc, bi, dst + 4u);
            smrt_dequant_q8_u32<T>(packed.z, sc, bi, dst + 8u);
            smrt_dequant_q8_u32<T>(packed.w, sc, bi, dst + 12u);
        }
        """

    static let header = BasaltMetalPrelude.header(
        features: [.stdlib, .simdgroup, .simdgroupMatrix, .math, .usingNamespaceMetal, .templatedLoads],
        extra: dequantHelpers
    )

    static let groupedQ4G64Source = """
        const ulong M = ulong(basalt_load_u32(meta, 0ul));
        const ulong N = ulong(basalt_load_u32(meta, 1ul));
        const ulong K = ulong(basalt_load_u32(meta, 2ul));
        const ulong row0 = ulong(threadgroup_position_in_grid.y) * ulong(V);
        const ulong col = ulong(thread_position_in_grid.x) >> 3u;
        const uint lane = thread_index_in_simdgroup & 7u;
        const ulong groups = K >> 6u;
        float result[V] = {};
        for (ulong g = ulong(lane); g < groups; g += 8ul) {
            const ulong group = col * groups + g;
            const float sc = basalt_load_f32(scales, group);
            const float bi = basalt_load_f32(biases, group);
            #pragma unroll
            for (uint part = 0u; part < 8u; ++part) {
                const uint word = basalt_load_u32(w, group * 8ul + part);
                float values[8];
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    values[i] = smrt_weight<T>(sc, (word >> (4u * i)) & 15u, bi);
                }
                #pragma unroll
                for (uint v = 0u; v < uint(V); ++v) {
                    const ulong start = min(row0 + v, M - 1ul) * K + g * 64ul + part * 8u;
                    float partial = 0.0f;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        partial += basalt_load_f32(x, start + i) * values[i];
                    }
                    result[v] += partial;
                }
            }
        }
        #pragma unroll
        for (uint v = 0u; v < uint(V); ++v) {
            float sum = result[v];
            sum += simd_shuffle_down(sum, 4);
            sum += simd_shuffle_down(sum, 2);
            sum += simd_shuffle_down(sum, 1);
            if (lane == 0u && row0 + v < M) {
                out[(row0 + v) * N + col] = static_cast<T>(sum);
            }
        }
        """

    static let fastQ4G64Source = """
        constexpr uint BK = 128u;
        constexpr uint SK = 132u;
        constexpr uint BN = 16u;
        constexpr uint MR = uint(TB) * 8u;

        const ulong M = ulong(basalt_load_u32(meta, 0ul));
        const ulong N = ulong(basalt_load_u32(meta, 1ul));
        const ulong K = ulong(basalt_load_u32(meta, 2ul));
        const ulong kw_u = K >> 3ul;
        const ulong kg_u = K >> 6ul;

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        const ulong n0 = ulong(threadgroup_position_in_grid.x) * ulong(BN);

        threadgroup float xs[MR * SK];
        threadgroup float ws[BN * SK];
        threadgroup float ys[MR * BN];
        static_assert(sizeof(xs) + sizeof(ws) + sizeof(ys) <= 32768, "TG > 32KB");

        simdgroup_float8x8 acc[TB];
        for (uint tb = 0u; tb < uint(TB); ++tb) {
            acc[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        const uint wr = lane >> 2u;
        const uint wc = lane & 3u;
        const ulong col = min(n0 + ulong(sg * 8u + wr), N - 1ul);
        const ulong w_row_base = col * kw_u;
        const ulong sb_row_base = col * kg_u;
        threadgroup float* w_dst = ws + (sg * 8u + wr) * SK + wc * 32u;
        const uint x_k = lane * 4u;

        for (ulong k0 = 0ul; k0 < K; k0 += ulong(BK)) {
            for (uint m = sg; m < MR; m += 2u) {
                const uint x_dst = m * SK + x_k;
                if (ulong(m) < M) {
                    const float4 xv = basalt_load_f32x4(x, ulong(m) * K + k0 + ulong(x_k));
                    xs[x_dst] = xv.x;
                    xs[x_dst + 1u] = xv.y;
                    xs[x_dst + 2u] = xv.z;
                    xs[x_dst + 3u] = xv.w;
                } else {
                    xs[x_dst] = 0.0f;
                    xs[x_dst + 1u] = 0.0f;
                    xs[x_dst + 2u] = 0.0f;
                    xs[x_dst + 3u] = 0.0f;
                }
            }
            const ulong sb_off = sb_row_base + (k0 >> 6ul) + ulong(wc >> 1u);
            const float sc = basalt_load_f32(scales, sb_off);
            const float bi = basalt_load_f32(biases, sb_off);
            const uint4 packed = basalt_load_u32x4(w, w_row_base + (k0 >> 3ul) + ulong(wc) * 4ul);
            smrt_dequant_q4_u4<T>(packed, sc, bi, w_dst);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < BK; ks += 8u) {
                simdgroup_float8x8 bv;
                simdgroup_load(bv, ws + sg * 8u * SK + ks, ulong(SK), ulong2(0ul, 0ul), true);
                for (uint tb = 0u; tb < uint(TB); ++tb) {
                    simdgroup_float8x8 av;
                    simdgroup_load(av, xs + tb * 8u * SK + ks, ulong(SK), ulong2(0ul, 0ul), false);
                    simdgroup_multiply_accumulate(acc[tb], av, bv, acc[tb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint tb = 0u; tb < uint(TB); ++tb) {
            simdgroup_store(acc[tb], ys + tb * 8u * BN + sg * 8u, ulong(BN));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < MR * BN; i += 64u) {
            const ulong y = ulong(i >> 4u);
            const ulong c = ulong(i & 15u);
            if (y < M && n0 + c < N) {
                out[y * N + n0 + c] = static_cast<T>(ys[i]);
            }
        }
        """

    static let generalAffineSource = """
        constexpr uint BK = 64u;
        constexpr uint SK = 68u;
        constexpr uint BN = 16u;
        constexpr uint MR = uint(TB) * 8u;

        const ulong M = ulong(basalt_load_u32(meta, 0ul));
        const ulong N = ulong(basalt_load_u32(meta, 1ul));
        const ulong K = ulong(basalt_load_u32(meta, 2ul));
        const ulong kw_u = (K * ulong(B)) >> 5ul;
        const ulong kg_u = K / ulong(G);

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        const ulong n0 = ulong(threadgroup_position_in_grid.x) * ulong(BN);

        threadgroup float xs[MR * SK];
        threadgroup float ws[BN * SK];
        threadgroup float ys[MR * BN];
        static_assert(sizeof(xs) + sizeof(ws) + sizeof(ys) <= 32768, "TG > 32KB");

        simdgroup_float8x8 acc[TB];
        for (uint tb = 0u; tb < uint(TB); ++tb) {
            acc[tb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        const uint wr = lane >> 2u;
        const uint wc = lane & 3u;
        const uint w_k_loc = wc * 16u;
        const ulong raw_col = n0 + ulong(sg * 8u + wr);
        const bool col_valid = raw_col < N;
        const ulong w_row_base = col_valid ? (raw_col * kw_u) : 0ul;
        const ulong sb_row_base = col_valid ? (raw_col * kg_u) : 0ul;
        threadgroup float* w_dst = ws + (sg * 8u + wr) * SK + w_k_loc;
        const uint x_k = lane * 2u;

        for (ulong k0 = 0ul; k0 < K; k0 += ulong(BK)) {
            const uint tile_k = uint(min(ulong(BK), K - k0));
            for (uint m = sg; m < MR; m += 2u) {
                const uint x_dst = m * SK + x_k;
                if (ulong(m) < M && x_k < tile_k) {
                    const ulong x_off = ulong(m) * K + k0 + ulong(x_k);
                    xs[x_dst] = basalt_load_f32(x, x_off);
                    xs[x_dst + 1u] = basalt_load_f32(x, x_off + 1ul);
                } else {
                    xs[x_dst] = 0.0f;
                    xs[x_dst + 1u] = 0.0f;
                }
            }
            if (col_valid && w_k_loc < tile_k) {
                const ulong k_global = k0 + ulong(w_k_loc);
                const ulong sb_off = sb_row_base + (k_global / ulong(G));
                const float sc = basalt_load_f32(scales, sb_off);
                const float bi = basalt_load_f32(biases, sb_off);
                if (B == 4) {
                    const ulong w_off = w_row_base + (k_global >> 3ul);
                    smrt_dequant_q4_u32<T>(basalt_load_u32(w, w_off), sc, bi, w_dst);
                    smrt_dequant_q4_u32<T>(basalt_load_u32(w, w_off + 1ul), sc, bi, w_dst + 8u);
                } else if (B == 6) {
                    const ulong w_off = w_row_base + (k_global >> 4ul) * 3ul;
                    const uint w0 = basalt_load_u32(w, w_off);
                    const uint w1 = basalt_load_u32(w, w_off + 1ul);
                    const uint w2 = basalt_load_u32(w, w_off + 2ul);
                    smrt_dequant_q6_u3<T>(w0, w1, w2, sc, bi, w_dst);
                } else {
                    const ulong w_off = w_row_base + (k_global >> 2ul);
                    const uint4 packed = basalt_load_u32x4(w, w_off);
                    smrt_dequant_q8_u4<T>(packed, sc, bi, w_dst);
                }
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    w_dst[j] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < tile_k; ks += 8u) {
                simdgroup_float8x8 bv;
                simdgroup_load(bv, ws + sg * 8u * SK + ks, ulong(SK), ulong2(0ul, 0ul), true);
                for (uint tb = 0u; tb < uint(TB); ++tb) {
                    simdgroup_float8x8 av;
                    simdgroup_load(av, xs + tb * 8u * SK + ks, ulong(SK), ulong2(0ul, 0ul), false);
                    simdgroup_multiply_accumulate(acc[tb], av, bv, acc[tb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint tb = 0u; tb < uint(TB); ++tb) {
            simdgroup_store(acc[tb], ys + tb * 8u * BN + sg * 8u, ulong(BN));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < MR * BN; i += 64u) {
            const ulong y = ulong(i >> 4u);
            const ulong c = ulong(i & 15u);
            if (y < M && n0 + c < N) {
                out[y * N + n0 + c] = static_cast<T>(ys[i]);
            }
        }
        """
}
