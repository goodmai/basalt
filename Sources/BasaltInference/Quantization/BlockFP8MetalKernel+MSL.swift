enum BlockFP8MetalMSL {
    static let header: String = """
        #include <metal_math>
        #include <metal_simdgroup>
        """ + "\n" + FP8PagedKVMetaMSL.e4m3fnLUTDeclaration + """
        template <typename P>
        inline uint bfp8_load_u32(P ptr, size_t idx) {
            return uint(ptr[idx]);
        }

        template <typename P>
        inline uchar bfp8_load_u8(P ptr, size_t idx) {
            return uchar(ptr[idx]);
        }

        template <typename P>
        inline float bfp8_load_f(P ptr, size_t idx) {
            return float(ptr[idx]);
        }

        template <int FMT>
        inline float bfp8_decode(uchar bits) {
            if (FMT == 1) {
                return float(as_type<half>(ushort(ushort(bits) << 8)));
            }
            return as_type<float>(kBasaltE4M3FNBits[bits]);
        }

        inline float4 bfp8_load_f4(const device bfloat* ptr, size_t idx) {
            const ushort4 raw = *(const device packed_ushort4*)(ptr + idx);
            return float4(
                as_type<float>(uint(raw.x) << 16),
                as_type<float>(uint(raw.y) << 16),
                as_type<float>(uint(raw.z) << 16),
                as_type<float>(uint(raw.w) << 16)
            );
        }

        inline float4 bfp8_load_f4(const device half* ptr, size_t idx) {
            return float4(*(const device packed_half4*)(ptr + idx));
        }

        inline float4 bfp8_load_f4(const device float* ptr, size_t idx) {
            return float4(*(const device packed_float4*)(ptr + idx));
        }

        template <typename P>
        inline float4 bfp8_load_f4(P ptr, size_t idx) {
            return float4(
                float(ptr[idx]),
                float(ptr[idx + 1ul]),
                float(ptr[idx + 2ul]),
                float(ptr[idx + 3ul])
            );
        }

        inline uint4 bfp8_load_u4(const device uint8_t* ptr, size_t byte_off) {
            return uint4(*(const device packed_uint4*)(ptr + byte_off));
        }

        template <typename P>
        inline uint4 bfp8_load_u4(P ptr, size_t byte_off) {
            const uint w0 = uint(ptr[byte_off + 0ul])
                          | (uint(ptr[byte_off + 1ul]) << 8)
                          | (uint(ptr[byte_off + 2ul]) << 16)
                          | (uint(ptr[byte_off + 3ul]) << 24);
            const uint w1 = uint(ptr[byte_off + 4ul])
                          | (uint(ptr[byte_off + 5ul]) << 8)
                          | (uint(ptr[byte_off + 6ul]) << 16)
                          | (uint(ptr[byte_off + 7ul]) << 24);
            const uint w2 = uint(ptr[byte_off + 8ul])
                          | (uint(ptr[byte_off + 9ul]) << 8)
                          | (uint(ptr[byte_off + 10ul]) << 16)
                          | (uint(ptr[byte_off + 11ul]) << 24);
            const uint w3 = uint(ptr[byte_off + 12ul])
                          | (uint(ptr[byte_off + 13ul]) << 8)
                          | (uint(ptr[byte_off + 14ul]) << 16)
                          | (uint(ptr[byte_off + 15ul]) << 24);
            return uint4(w0, w1, w2, w3);
        }

        inline bool bfp8_word_has_nan(uint word) {
            return (((word & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u) != 0u;
        }

        template <int FMT>
        inline float4 bfp8_decode4(uint word, float s) {
            if (FMT == 1) {
                const float2 w02 = float2(as_type<half2>((word & 0x00FF00FFu) << 8)) * s;
                const float2 w13 = float2(as_type<half2>(word & 0xFF00FF00u)) * s;
                return float4(w02.x, w13.x, w02.y, w13.y);
            }
            if (!bfp8_word_has_nan(word)) {
                const half2 scale = half2(half(256.0f));
                const float2 w02 = float2(as_type<half2>(((word & 0x00800080u) << 8) | ((word & 0x007F007Fu) << 7)) * scale) * s;
                const float2 w13 = float2(as_type<half2>((word & 0x80008000u) | ((word & 0x7F007F00u) >> 1)) * scale) * s;
                return float4(w02.x, w13.x, w02.y, w13.y);
            }
            return float4(
                bfp8_decode<0>(uchar(word & 0xFFu)) * s,
                bfp8_decode<0>(uchar((word >> 8) & 0xFFu)) * s,
                bfp8_decode<0>(uchar((word >> 16) & 0xFFu)) * s,
                bfp8_decode<0>(uchar((word >> 24) & 0xFFu)) * s
            );
        }

        inline float bfp8_dot_f4(float4 a, float4 b) {
            return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, a.x * b.x)));
        }

        template <typename T>
        inline float bfp8_round_t(float v) {
            return float(static_cast<T>(v));
        }

        template <typename T, int FMT>
        inline float4 bfp8_decode4_t(uint word, float s) {
            const float4 v = bfp8_decode4<FMT>(word, s);
            return float4(
                bfp8_round_t<T>(v.x),
                bfp8_round_t<T>(v.y),
                bfp8_round_t<T>(v.z),
                bfp8_round_t<T>(v.w)
            );
        }

        template <typename T, int FMT>
        inline float bfp8_dot4_scaled_fast(uint word, float s, float4 xv) {
            float2 w02;
            float2 w13;
            if (FMT == 1) {
                w02 = float2(as_type<half2>((word & 0x00FF00FFu) << 8)) * s;
                w13 = float2(as_type<half2>(word & 0xFF00FF00u)) * s;
            } else {
                const half2 scale = half2(half(256.0f));
                w02 = float2(as_type<half2>(((word & 0x00800080u) << 8) | ((word & 0x007F007Fu) << 7)) * scale) * s;
                w13 = float2(as_type<half2>((word & 0x80008000u) | ((word & 0x7F007F00u) >> 1)) * scale) * s;
            }
            return fma(bfp8_round_t<T>(w13.y), xv.w,
                   fma(bfp8_round_t<T>(w02.y), xv.z,
                   fma(bfp8_round_t<T>(w13.x), xv.y,
                       bfp8_round_t<T>(w02.x) * xv.x)));
        }

        template <typename T>
        inline float bfp8_dot4_scaled(uint word, float s, float4 xv) {
            if (!bfp8_word_has_nan(word)) {
                return bfp8_dot4_scaled_fast<T, 0>(word, s, xv);
            }
            float acc = bfp8_round_t<T>(bfp8_decode<0>(uchar(word & 0xFFu)) * s) * xv.x;
            acc = fma(bfp8_round_t<T>(bfp8_decode<0>(uchar((word >> 8) & 0xFFu)) * s), xv.y, acc);
            acc = fma(bfp8_round_t<T>(bfp8_decode<0>(uchar((word >> 16) & 0xFFu)) * s), xv.z, acc);
            acc = fma(bfp8_round_t<T>(bfp8_decode<0>(uchar((word >> 24) & 0xFFu)) * s), xv.w, acc);
            return acc;
        }

        template <typename T, int FMT>
        inline float bfp8_dot16_scaled(uint4 w4, float s, float4 x0, float4 x1, float4 x2, float4 x3) {
            if (FMT == 1) {
                return (bfp8_dot4_scaled_fast<T, 1>(w4.x, s, x0) + bfp8_dot4_scaled_fast<T, 1>(w4.y, s, x1))
                     + (bfp8_dot4_scaled_fast<T, 1>(w4.z, s, x2) + bfp8_dot4_scaled_fast<T, 1>(w4.w, s, x3));
            }
            const uint nan_mask =
                (((w4.x & 0x7F7F7F7Fu) + 0x01010101u)
               | ((w4.y & 0x7F7F7F7Fu) + 0x01010101u)
               | ((w4.z & 0x7F7F7F7Fu) + 0x01010101u)
               | ((w4.w & 0x7F7F7F7Fu) + 0x01010101u)) & 0x80808080u;
            if (nan_mask == 0u) {
                return (bfp8_dot4_scaled_fast<T, 0>(w4.x, s, x0) + bfp8_dot4_scaled_fast<T, 0>(w4.y, s, x1))
                     + (bfp8_dot4_scaled_fast<T, 0>(w4.z, s, x2) + bfp8_dot4_scaled_fast<T, 0>(w4.w, s, x3));
            }
            return (bfp8_dot4_scaled<T>(w4.x, s, x0) + bfp8_dot4_scaled<T>(w4.y, s, x1))
                 + (bfp8_dot4_scaled<T>(w4.z, s, x2) + bfp8_dot4_scaled<T>(w4.w, s, x3));
        }

        inline uint bfp8_div_or_shift(uint v, uint divisor, uint shift) {
            return (shift < 32u) ? (v >> shift) : (v / divisor);
        }
        """

    static let gemvSource = """
        const uint N = uint(w_shape[0]);
        const uint K = uint(w_shape[1]);
        const uint block_m = bfp8_load_u32(meta, 0ul);
        const uint block_n = bfp8_load_u32(meta, 1ul);
        const uint scale_cols = bfp8_load_u32(meta, 2ul);
        const uint bm_shift = bfp8_load_u32(meta, 3ul);
        const uint bn_shift = bfp8_load_u32(meta, 4ul);

        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint row_base = threadgroup_position_in_grid.y * 8u + sg * 2u;
        if (row_base >= N) {
            return;
        }

        const uint row0 = row_base;
        const uint row1 = row_base + 1u;
        const bool v0 = row0 < N;
        const bool v1 = row1 < N;

        const size_t w_base0 = v0 ? size_t(row0) * size_t(K) : 0ul;
        const size_t w_base1 = v1 ? size_t(row1) * size_t(K) : 0ul;

        const size_t sr0 = (SCALE_MODE == 2 && v0) ? size_t(bfp8_div_or_shift(row0, block_m, bm_shift)) * size_t(scale_cols) : 0ul;
        const size_t sr1 = (SCALE_MODE == 2 && v1) ? size_t(bfp8_div_or_shift(row1, block_m, bm_shift)) * size_t(scale_cols) : 0ul;

        float fixed_s0 = 1.0f;
        float fixed_s1 = 1.0f;
        if (SCALE_MODE == 0) {
            fixed_s0 = bfp8_load_f(scales, 0ul);
            fixed_s1 = fixed_s0;
        } else if (SCALE_MODE == 1) {
            fixed_s0 = v0 ? bfp8_load_f(scales, size_t(row0)) : 1.0f;
            fixed_s1 = v1 ? bfp8_load_f(scales, size_t(row1)) : 1.0f;
        }

        float acc[M][2];
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m][0] = 0.0f;
            acc[m][1] = 0.0f;
        }

        if (VEC16 != 0) {
            for (uint k_base = 0u; k_base < K; k_base += 512u) {
                const uint k_col = k_base + lane * 16u;
                if (k_col < K) {
                    const size_t k_off = size_t(k_col);
                    const size_t sb = (SCALE_MODE == 2) ? size_t(bfp8_div_or_shift(k_col, block_n, bn_shift)) : 0ul;
                    const float s0 = (SCALE_MODE == 2 && v0) ? bfp8_load_f(scales, sr0 + sb) : fixed_s0;
                    const float s1 = (SCALE_MODE == 2 && v1) ? ((sr1 == sr0) ? s0 : bfp8_load_f(scales, sr1 + sb)) : fixed_s1;
                    if (M == 1) {
                        const float4 x0 = bfp8_load_f4(x, k_off);
                        const float4 x1 = bfp8_load_f4(x, k_off + 4ul);
                        const float4 x2 = bfp8_load_f4(x, k_off + 8ul);
                        const float4 x3 = bfp8_load_f4(x, k_off + 12ul);
                        if (v0) {
                            acc[0][0] += bfp8_dot16_scaled<T, FMT>(bfp8_load_u4(w, w_base0 + k_off), s0, x0, x1, x2, x3);
                        }
                        if (v1) {
                            acc[0][1] += bfp8_dot16_scaled<T, FMT>(bfp8_load_u4(w, w_base1 + k_off), s1, x0, x1, x2, x3);
                        }
                    } else {
                        const bool valid_r[2] = {v0, v1};
                        const size_t w_bases[2] = {w_base0, w_base1};
                        const float s_vals[2] = {s0, s1};
                        #pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            if (valid_r[r]) {
                                const uint4 w4 = bfp8_load_u4(w, w_bases[r] + k_off);
                                const float s = s_vals[r];
                                const float4 wv0 = bfp8_decode4_t<T, FMT>(w4.x, s);
                                const float4 wv1 = bfp8_decode4_t<T, FMT>(w4.y, s);
                                const float4 wv2 = bfp8_decode4_t<T, FMT>(w4.z, s);
                                const float4 wv3 = bfp8_decode4_t<T, FMT>(w4.w, s);
                                #pragma unroll
                                for (int m = 0; m < M; ++m) {
                                    const size_t xm_off = size_t(m) * size_t(K) + k_off;
                                    const float d = (bfp8_dot_f4(wv0, bfp8_load_f4(x, xm_off))
                                                  + bfp8_dot_f4(wv1, bfp8_load_f4(x, xm_off + 4ul)))
                                                  + (bfp8_dot_f4(wv2, bfp8_load_f4(x, xm_off + 8ul))
                                                  + bfp8_dot_f4(wv3, bfp8_load_f4(x, xm_off + 12ul)));
                                    acc[m][r] += d;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for (uint col = lane; col < K; col += 32u) {
                const size_t c_off = size_t(col);
                const size_t sb = (SCALE_MODE == 2) ? size_t(bfp8_div_or_shift(col, block_n, bn_shift)) : 0ul;
                const float s0 = (SCALE_MODE == 2 && v0) ? bfp8_load_f(scales, sr0 + sb) : fixed_s0;
                const float s1 = (SCALE_MODE == 2 && v1) ? ((sr1 == sr0) ? s0 : bfp8_load_f(scales, sr1 + sb)) : fixed_s1;
                const float w0 = v0 ? bfp8_round_t<T>(bfp8_decode<FMT>(bfp8_load_u8(w, w_base0 + c_off)) * s0) : 0.0f;
                const float w1 = v1 ? bfp8_round_t<T>(bfp8_decode<FMT>(bfp8_load_u8(w, w_base1 + c_off)) * s1) : 0.0f;
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float xv = bfp8_load_f(x, size_t(m) * size_t(K) + c_off);
                    acc[m][0] = fma(w0, xv, acc[m][0]);
                    acc[m][1] = fma(w1, xv, acc[m][1]);
                }
            }
        }

        float b0 = 0.0f;
        float b1 = 0.0f;
        if (lane == 0u && HAS_BIAS != 0) {
            b0 = v0 ? bfp8_round_t<T>(bfp8_load_f(bias, size_t(row0))) : 0.0f;
            b1 = v1 ? bfp8_round_t<T>(bfp8_load_f(bias, size_t(row1))) : 0.0f;
        }

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float sum0 = simd_sum(acc[m][0]);
            const float sum1 = simd_sum(acc[m][1]);
            if (lane == 0u) {
                const size_t out_base = size_t(m) * size_t(N);
                if (v0) { out[out_base + size_t(row0)] = static_cast<T>(sum0 + b0); }
                if (v1) { out[out_base + size_t(row1)] = static_cast<T>(sum1 + b1); }
            }
        }
        """

    static let dequantSource = """
        const uint N = uint(w_shape[0]);
        const uint K = uint(w_shape[1]);
        const uint block_m = bfp8_load_u32(meta, 0ul);
        const uint block_n = bfp8_load_u32(meta, 1ul);
        const uint scale_cols = bfp8_load_u32(meta, 2ul);
        const uint bm_shift = bfp8_load_u32(meta, 3ul);
        const uint bn_shift = bfp8_load_u32(meta, 4ul);

        const uint row = thread_position_in_grid.y;
        if (row >= N) {
            return;
        }

        if (VEC16 != 0) {
            const uint vec_col = thread_position_in_grid.x;
            const uint col = vec_col * 16u;
            if (col >= K) {
                return;
            }
            const size_t base = size_t(row) * size_t(K) + size_t(col);
            const uint4 w4 = bfp8_load_u4(w, base);
            float s = 1.0f;
            if (SCALE_MODE == 0) {
                s = bfp8_load_f(scales, 0ul);
            } else if (SCALE_MODE == 1) {
                s = bfp8_load_f(scales, size_t(row));
            } else {
                const size_t sr = size_t(bfp8_div_or_shift(row, block_m, bm_shift)) * size_t(scale_cols);
                const size_t sb = size_t(bfp8_div_or_shift(col, block_n, bn_shift));
                s = bfp8_load_f(scales, sr + sb);
            }
            const uint words[4] = {w4.x, w4.y, w4.z, w4.w};
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const float4 vals = bfp8_decode4<FMT>(words[j], s);
                const size_t dst = base + size_t(j * 4u);
                out[dst + 0ul] = static_cast<T>(vals.x);
                out[dst + 1ul] = static_cast<T>(vals.y);
                out[dst + 2ul] = static_cast<T>(vals.z);
                out[dst + 3ul] = static_cast<T>(vals.w);
            }
        } else {
            const uint col = thread_position_in_grid.x;
            if (col >= K) {
                return;
            }
            const size_t idx = size_t(row) * size_t(K) + size_t(col);
            const float wv = bfp8_decode<FMT>(bfp8_load_u8(w, idx));
            float s = 1.0f;
            if (SCALE_MODE == 0) {
                s = bfp8_load_f(scales, 0ul);
            } else if (SCALE_MODE == 1) {
                s = bfp8_load_f(scales, size_t(row));
            } else {
                const size_t sr = size_t(bfp8_div_or_shift(row, block_m, bm_shift)) * size_t(scale_cols);
                const size_t sb = size_t(bfp8_div_or_shift(col, block_n, bn_shift));
                s = bfp8_load_f(scales, sr + sb);
            }
            out[idx] = static_cast<T>(wv * s);
        }
        """
}
