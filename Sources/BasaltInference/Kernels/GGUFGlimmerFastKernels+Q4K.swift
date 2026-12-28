extension GGUFGlimmerFastMSL {
    static let q4KRegisterSource = """
        const ulong M = ulong(gguf_g_meta(meta, 0u));
        const ulong N = ulong(gguf_g_meta(meta, 1u));
        const ulong K = ulong(gguf_g_meta(meta, 2u));
        const ulong blocks = K >> 8ul;
        if (M == 0ul || N == 0ul || blocks == 0ul) return;
        static_assert(MR == 2 || MR == 4 || MR == 8, "expected register verify tile");
        static_assert(NR == 2 || NR == 4, "expected register output tile");
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong row = (ulong(threadgroup_position_in_grid.y) * 4ul + ulong(sg)) * ulong(NR);
        if (row >= N) return;
        const uint group = (lane >> 3u) * 2u;
        const uint offset = (lane & 7u) * 4u;
        const ulong q_off = ulong(16u + group * 16u + offset);
        float acc[MR][NR] = {};
        for (ulong block = 0ul; block < blocks; ++block) {
            const ulong col = block * 256ul + ulong(group * 32u + offset);
            float4 xl[MR], xh[MR];
            #pragma unroll
            for (uint t = 0u; t < MR; ++t) {
                const ulong xp = min(ulong(t), M - 1ul) * K + col;
                xl[t] = float4(float(x[xp]), float(x[xp + 1ul]), float(x[xp + 2ul]), float(x[xp + 3ul]));
                xh[t] = float4(float(x[xp + 32ul]), float(x[xp + 33ul]), float(x[xp + 34ul]), float(x[xp + 35ul]));
            }
            #pragma unroll
            for (uint i = 0u; i < NR; ++i) {
                const ulong n = min(row + ulong(i), N - 1ul);
                device const uchar* b = w + (n * blocks + block) * 144ul;
                const uchar4 h0 = uchar4(*(device const packed_uchar4*)b);
                const float d = float(as_type<half>(ushort(uint(h0.x) | (uint(h0.y) << 8u))));
                const float dm = float(as_type<half>(ushort(uint(h0.z) | (uint(h0.w) << 8u))));
                uint s0, s1, m0, m1;
                if (group < 4u) {
                    s0 = uint(b[4ul + ulong(group)]) & 63u;
                    s1 = uint(b[5ul + ulong(group)]) & 63u;
                    m0 = uint(b[8ul + ulong(group)]) & 63u;
                    m1 = uint(b[9ul + ulong(group)]) & 63u;
                } else {
                    const uint lo0 = uint(b[8ul + ulong(group)]);
                    const uint lo1 = uint(b[9ul + ulong(group)]);
                    s0 = (lo0 & 15u) | ((uint(b[ulong(group)]) & 192u) >> 2u);
                    m0 = (lo0 >> 4u) | ((uint(b[4ul + ulong(group)]) & 192u) >> 2u);
                    s1 = (lo1 & 15u) | ((uint(b[1ul + ulong(group)]) & 192u) >> 2u);
                    m1 = (lo1 >> 4u) | ((uint(b[5ul + ulong(group)]) & 192u) >> 2u);
                }
                const uchar4 q = uchar4(*(device const packed_uchar4*)(b + q_off));
                const float4 wl = fma(float4(d * float(s0)), float4(q & uchar(15)), float4(-dm * float(m0)));
                const float4 wh = fma(float4(d * float(s1)), float4(q >> uchar(4)), float4(-dm * float(m1)));
                #pragma unroll
                for (uint t = 0u; t < MR; ++t) {
                    acc[t][i] += dot(wl, xl[t]) + dot(wh, xh[t]);
                }
            }
        }
        #pragma unroll
        for (uint t = 0u; t < MR; ++t) {
            #pragma unroll
            for (uint i = 0u; i < NR; ++i) {
                const float s = simd_sum(acc[t][i]);
                if (lane == 0u && ulong(t) < M && row + ulong(i) < N) out[ulong(t) * N + row + ulong(i)] = T(s);
            }
        }
        """
}

extension GGUFGlimmerFastMSL {
    static let q4KMatrixSource = """
        const ulong M = ulong(gguf_g_meta(meta, 0u));
        const ulong N = ulong(gguf_g_meta(meta, 1u));
        const ulong K = ulong(gguf_g_meta(meta, 2u));
        const ulong blocks = K >> 8ul;
        if (M == 0ul || N == 0ul || blocks == 0ul) return;
        static_assert(MR == 8 || MR == 16, "expected matrix verify tile");
        using MatEl = typename gguf_g_if<HALF_MMA, half, float>::type;
        using MatTile = typename gguf_g_if<HALF_MMA, simdgroup_half8x8, simdgroup_float8x8>::type;
        constexpr uint S = HALF_MMA ? 72u : 68u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const ulong rb = ulong(threadgroup_position_in_grid.x) * 32ul;
        const uint wr = tid >> 2u;
        const uint chunk = (tid & 3u) * 8u;
        const bool valid_w = (rb + ulong(wr)) < N;
        const ulong nb = (valid_w ? (rb + ulong(wr)) : 0ul) * blocks;
        const uint xr = tid >> 3u;
        const uint xo = (tid & 7u) * 8u;
        threadgroup MatEl xs[MR * S];
        threadgroup MatEl ws[32u * S];
        threadgroup float ys[MR * 32u];
        static_assert(sizeof(xs) + sizeof(ws) + sizeof(ys) <= 32768, "TG > 32KB");
        simdgroup_float8x8 acc[MR / 8u];
        #pragma unroll
        for (uint t = 0u; t < MR / 8u; ++t) {
            acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (ulong block = 0ul; block < blocks; ++block) {
            float dl[8] = {};
            float ml[8] = {};
            device const uchar* b = w + (nb + block) * 144ul;
            if (valid_w) {
                const uchar4 h0 = uchar4(*(device const packed_uchar4*)b);
                const float d = float(as_type<half>(ushort(uint(h0.x) | (uint(h0.y) << 8u))));
                const float dm = float(as_type<half>(ushort(uint(h0.z) | (uint(h0.w) << 8u))));
                const uint4 lo4 = uint4(uchar4(*(device const packed_uchar4*)(b + 4ul)));
                const uint4 md4 = uint4(uchar4(*(device const packed_uchar4*)(b + 8ul)));
                const uint4 hi4 = uint4(uchar4(*(device const packed_uchar4*)(b + 12ul)));
                const float4 sc_lo = d * float4(lo4 & uint4(63u));
                const float4 mn_lo = -dm * float4(md4 & uint4(63u));
                const float4 sc_hi = d * float4((hi4 & uint4(15u)) | ((lo4 & uint4(192u)) >> uint4(2u)));
                const float4 mn_hi = -dm * float4((hi4 >> uint4(4u)) | ((md4 & uint4(192u)) >> uint4(2u)));
                dl[0] = sc_lo.x; dl[1] = sc_lo.y; dl[2] = sc_lo.z; dl[3] = sc_lo.w;
                dl[4] = sc_hi.x; dl[5] = sc_hi.y; dl[6] = sc_hi.z; dl[7] = sc_hi.w;
                ml[0] = mn_lo.x; ml[1] = mn_lo.y; ml[2] = mn_lo.z; ml[3] = mn_lo.w;
                ml[4] = mn_hi.x; ml[5] = mn_hi.y; ml[6] = mn_hi.z; ml[7] = mn_hi.w;
            }
            #pragma unroll
            for (uint p = 0u; p < 4u; ++p) {
                const ulong k0 = block * 256ul + ulong(p) * 64ul;
                if (valid_w) {
                    const float4 d0 = float4(dl[2u * p]);
                    const float4 m0 = float4(ml[2u * p]);
                    const float4 d1 = float4(dl[2u * p + 1u]);
                    const float4 m1 = float4(ml[2u * p + 1u]);
                    #pragma unroll
                    for (uint j = 0u; j < 8u; j += 4u) {
                        const uchar4 q = uchar4(*(device const packed_uchar4*)(b + ulong(16u + p * 32u + chunk + j)));
                        const float4 wl = fma(d0, float4(q & uchar(15)), m0);
                        const float4 wh = fma(d1, float4(q >> uchar(4)), m1);
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            const uint dst = wr * S + chunk + j + i;
                            ws[dst] = HALF_MMA ? MatEl(metal::clamp(wl[i], -65504.0f, 65504.0f)) : MatEl(wl[i]);
                            ws[dst + 32u] = HALF_MMA ? MatEl(metal::clamp(wh[i], -65504.0f, 65504.0f)) : MatEl(wh[i]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        const uint dst = wr * S + chunk + i;
                        ws[dst] = MatEl(0.0f);
                        ws[dst + 32u] = MatEl(0.0f);
                    }
                }
                if (xr < MR) {
                    if (ulong(xr) < M) {
                        const ulong xp = ulong(xr) * K + k0 + ulong(xo);
                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {
                            const float xv = float(x[xp + ulong(i)]);
                            xs[xr * S + xo + i] = HALF_MMA ? MatEl(metal::clamp(xv, -65504.0f, 65504.0f)) : MatEl(xv);
                        }
                    } else {
                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {
                            xs[xr * S + xo + i] = MatEl(0.0f);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 64u; ks += 8u) {
                    MatTile bv;
                    simdgroup_load(bv, ws + ulong(sg) * 8ul * ulong(S) + ulong(ks), ulong(S), ulong2(0ul, 0ul), true);
                    #pragma unroll
                    for (uint t = 0u; t < MR / 8u; ++t) {
                        MatTile av;
                        simdgroup_load(av, xs + ulong(t) * 8ul * ulong(S) + ulong(ks), ulong(S), ulong2(0ul, 0ul), false);
                        simdgroup_multiply_accumulate(acc[t], av, bv, acc[t]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        #pragma unroll
        for (uint t = 0u; t < MR / 8u; ++t) {
            simdgroup_store(acc[t], ys + ulong(t) * 256ul + ulong(sg) * 8ul, 32ul, ulong2(0ul, 0ul), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < MR * 32u; i += 128u) {
            const ulong y = ulong(i >> 5u);
            const ulong col = rb + ulong(i & 31u);
            if (y < M && col < N) out[y * N + col] = T(ys[i]);
        }
        """
}
