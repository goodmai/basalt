extension GGUFGlimmerFastMSL {
    static let q4KHelpers = """
        inline float4 gguf_g_load_f4(device const bfloat* ptr, ulong idx) {
            const ushort4 raw = ushort4(*(device const packed_ushort4*)(ptr + idx));
            return float4(
                as_type<float>(uint(raw.x) << 16u),
                as_type<float>(uint(raw.y) << 16u),
                as_type<float>(uint(raw.z) << 16u),
                as_type<float>(uint(raw.w) << 16u)
            );
        }

        inline float4 gguf_g_load_f4(device const half* ptr, ulong idx) {
            return float4(*(device const packed_half4*)(ptr + idx));
        }

        inline float4 gguf_g_load_f4(device const float* ptr, ulong idx) {
            return float4(*(device const packed_float4*)(ptr + idx));
        }

        template <typename P>
        inline float4 gguf_g_load_f4(P ptr, ulong idx) {
            return float4(float(ptr[idx]), float(ptr[idx + 1ul]), float(ptr[idx + 2ul]), float(ptr[idx + 3ul]));
        }

        template <uint CHUNKS>
        inline void gguf_g_load_qs(device const uchar* ptr, thread uint* q_words);

        template <>
        inline void gguf_g_load_qs<4u>(device const uchar* ptr, thread uint* q_words) {
            const uint4 qv = gguf_g_load_u32x4(ptr);
            q_words[0] = qv.x;
            q_words[1] = qv.y;
            q_words[2] = qv.z;
            q_words[3] = qv.w;
        }

        template <>
        inline void gguf_g_load_qs<2u>(device const uchar* ptr, thread uint* q_words) {
            const uint2 qv = gguf_g_load_u32x2(ptr);
            q_words[0] = qv.x;
            q_words[1] = qv.y;
        }

        inline void gguf_g_q4k_pair_scales(
            device const uchar* b,
            uint pair,
            thread float& ds0,
            thread float& ds1,
            thread float& dm0,
            thread float& dm1
        ) {
            const uint4 hdr = gguf_g_load_u32x4(b);
            const half2 dmh = as_type<half2>(hdr.x);
            const float d = float(dmh.x);
            const float dm = float(dmh.y);
            const uint shift = (pair & 1u) * 16u;
            const uint w1 = hdr.y >> shift;
            const uint w2 = hdr.z >> shift;
            const uint w3 = hdr.w >> shift;
            const uint sc_pair = (pair < 2u)
                ? (w1 & 0x3F3Fu)
                : ((w3 & 0x0F0Fu) | ((w1 & 0xC0C0u) >> 2u));
            const uint mn_pair = (pair < 2u)
                ? (w2 & 0x3F3Fu)
                : (((w3 >> 4u) & 0x0F0Fu) | ((w2 & 0xC0C0u) >> 2u));
            ds0 = d * float(sc_pair & 0xFFu);
            ds1 = d * float(sc_pair >> 8u);
            dm0 = -dm * float(mn_pair & 0xFFu);
            dm1 = -dm * float(mn_pair >> 8u);
        }
        """
}

extension GGUFGlimmerFastMSL {
    static let q4KPairedDecodeSource = """
        const ulong M = ulong(uint(x_shape[0]));
        const ulong N = ulong(uint(w_shape[0]));
        const ulong K = ulong(uint(x_shape[1]));
        const ulong blocks = K >> 8ul;
        static_assert(MR == 1 || MR == 2, "expected one or two tokens");
        if (M < ulong(MR) || N == 0ul || blocks == 0ul) return;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        constexpr uint rowsPerLane = 4u;
        const ulong row = (ulong(threadgroup_position_in_grid.y) * 2ul + ulong(sg)) * ulong(rowsPerLane);
        if (row >= N) return;
        const uint group = (lane >> 1u) & 3u;
        const uint offset = (lane & 1u) * 16u;
        const ulong q_off = ulong(16u + group * 32u + offset);
        float acc[MR][rowsPerLane] = {};
        for (ulong block = ulong(lane >> 3u); block < blocks; block += 4ul) {
            const ulong col = block * 256ul + ulong(group * 64u + offset);
            if constexpr (MR == 1) {
                float4 xl[4], xh[4];
                float lc = 0.0f, hc = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const ulong xp = col + ulong(j) * 4ul;
                    const float4 lv = gguf_g_load_f4(x, xp);
                    const float4 hv = gguf_g_load_f4(x, xp + 32ul);
                    lc += (lv.x + lv.y) + (lv.z + lv.w);
                    hc += (hv.x + hv.y) + (hv.z + hv.w);
                    xl[j] = lv.xzyw * float4(1.0f, 1.0f, 1.0f / 256.0f, 1.0f / 256.0f);
                    xh[j] = hv.xzyw * float4(1.0f / 16.0f, 1.0f / 16.0f, 1.0f / 4096.0f, 1.0f / 4096.0f);
                }
                #pragma unroll
                for (uint i = 0u; i < rowsPerLane; ++i) {
                    const ulong n = min(row + ulong(i), N - 1ul);
                    device const uchar* b = w + (n * blocks + block) * 144ul;
                    float ds0, ds1, dm0, dm1;
                    gguf_g_q4k_pair_scales(b, group, ds0, ds1, dm0, dm1);
                    const uint4 qv = gguf_g_load_u32x4(b + q_off);
                    const uint qw[4] = { qv.x, qv.y, qv.z, qv.w };
                    float lo = 0.0f, hi = 0.0f;
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        const ushort2 z = as_type<ushort2>(qw[j]);
                        lo += dot(float4(ushort4(z & ushort2(15u), z & ushort2(0xf00u))), xl[j]);
                        hi += dot(float4(ushort4(z & ushort2(240u), z & ushort2(0xf000u))), xh[j]);
                    }
                    acc[0][i] = fma(ds0, lo, fma(ds1, hi, fma(dm0, lc, fma(dm1, hc, acc[0][i]))));
                }
            } else {
                float ds0[rowsPerLane], ds1[rowsPerLane], dm0[rowsPerLane], dm1[rowsPerLane];
                uint4 qv[rowsPerLane];
                #pragma unroll
                for (uint i = 0u; i < rowsPerLane; ++i) {
                    const ulong n = min(row + ulong(i), N - 1ul);
                    device const uchar* b = w + (n * blocks + block) * 144ul;
                    gguf_g_q4k_pair_scales(b, group, ds0[i], ds1[i], dm0[i], dm1[i]);
                    qv[i] = gguf_g_load_u32x4(b + q_off);
                }
                #pragma unroll
                for (uint t = 0u; t < MR; ++t) {
                    const ulong xbase = ulong(t) * K + col;
                    float4 xl[4], xh[4];
                    float lc = 0.0f, hc = 0.0f;
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        const float4 lv = gguf_g_load_f4(x, xbase + ulong(j) * 4ul);
                        const float4 hv = gguf_g_load_f4(x, xbase + 32ul + ulong(j) * 4ul);
                        lc += (lv.x + lv.y) + (lv.z + lv.w);
                        hc += (hv.x + hv.y) + (hv.z + hv.w);
                        xl[j] = lv.xzyw * float4(1.0f, 1.0f, 1.0f / 256.0f, 1.0f / 256.0f);
                        xh[j] = hv.xzyw * float4(1.0f / 16.0f, 1.0f / 16.0f, 1.0f / 4096.0f, 1.0f / 4096.0f);
                    }
                    #pragma unroll
                    for (uint i = 0u; i < rowsPerLane; ++i) {
                        const uint qw[4] = { qv[i].x, qv[i].y, qv[i].z, qv[i].w };
                        float lo = 0.0f, hi = 0.0f;
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            const ushort2 z = as_type<ushort2>(qw[j]);
                            lo += dot(float4(ushort4(z & ushort2(15u), z & ushort2(0xf00u))), xl[j]);
                            hi += dot(float4(ushort4(z & ushort2(240u), z & ushort2(0xf000u))), xh[j]);
                        }
                        acc[t][i] = fma(ds0[i], lo, fma(ds1[i], hi, fma(dm0[i], lc, fma(dm1[i], hc, acc[t][i]))));
                    }
                }
            }
        }
        #pragma unroll
        for (uint t = 0u; t < MR; ++t) {
            #pragma unroll
            for (uint i = 0u; i < rowsPerLane; ++i) {
                const float s = simd_sum(acc[t][i]);
                if (lane == 0u && row + ulong(i) < N) out[ulong(t) * N + row + ulong(i)] = T(s);
            }
        }
        """
}
