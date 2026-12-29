extension GGUFGlimmerFastMSL {
    static let q4KRegisterSource = """
        const ulong M = ulong(uint(x_shape[0]));
        const ulong N = ulong(uint(w_shape[0]));
        const ulong K = ulong(uint(x_shape[1]));
        const ulong blocks = K >> 8ul;
        if (M == 0ul || N == 0ul || blocks == 0ul) return;
        static_assert(MR == 2 || MR == 4 || MR == 8, "expected register verify tile");
        static_assert(NR == 2 || NR == 4, "expected register output tile");
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong row = (ulong(threadgroup_position_in_grid.y) * 2ul + ulong(sg)) * ulong(NR);
        if (row >= N) return;
        const uint group = (lane >> 1u) & 3u;
        const uint offset = (lane & 1u) * 16u;
        const ulong q_off = ulong(16u + group * 32u + offset);
        float acc[MR][NR] = {};
        for (ulong block = ulong(lane >> 3u); block < blocks; block += 4ul) {
            const ulong col = block * 256ul + ulong(group * 64u + offset);
            float ds0[NR], ds1[NR], dm0[NR], dm1[NR];
            uint4 qv[NR];
            #pragma unroll
            for (uint i = 0u; i < NR; ++i) {
                const ulong n = min(row + ulong(i), N - 1ul);
                device const uchar* b = w + (n * blocks + block) * 144ul;
                gguf_g_q4k_pair_scales(b, group, ds0[i], ds1[i], dm0[i], dm1[i]);
                qv[i] = gguf_g_load_u32x4(b + q_off);
            }
            #pragma unroll
            for (uint t = 0u; t < MR; ++t) {
                const ulong xbase = min(ulong(t), M - 1ul) * K + col;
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
                for (uint i = 0u; i < NR; ++i) {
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
        const ulong M = ulong(uint(x_shape[0]));
        const ulong N = ulong(uint(w_shape[0]));
        const ulong K = ulong(uint(x_shape[1]));
        const ulong blocks = K >> 8ul;
        if (M == 0ul || N == 0ul || blocks == 0ul) return;
        static_assert(MR == 8 || MR == 16, "expected matrix verify tile");
        constexpr uint BN = HALF_MMA ? 64u : 32u;
        constexpr uint S = HALF_MMA ? 72u : 68u;
        constexpr uint NT = HALF_MMA ? 2u : 1u;
        using MatEl = typename gguf_g_if<HALF_MMA, half, float>::type;
        using MatTile = typename gguf_g_if<HALF_MMA, simdgroup_half8x8, simdgroup_float8x8>::type;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const ulong rb = ulong(threadgroup_position_in_grid.x) * ulong(BN);
        if (rb >= N) return;
        const uint wr = HALF_MMA ? (tid >> 1u) : (tid >> 2u);
        const uint chunk = HALF_MMA ? ((tid & 1u) * 16u) : ((tid & 3u) * 8u);
        const bool valid_w = (rb + ulong(wr)) < N;
        const ulong nb = (valid_w ? (rb + ulong(wr)) : 0ul) * blocks;
        const uint xr = tid >> 3u;
        const uint xo = (tid & 7u) * 8u;
        alignas(16) threadgroup MatEl xs[MR * S];
        alignas(16) threadgroup MatEl ws[BN * S];
        threadgroup float ys_f32[HALF_MMA ? 1u : (MR * 32u)];
        threadgroup float x_scale[MR];
        threadgroup float x_inv[MR];
        static_assert(sizeof(xs) + sizeof(ws) + sizeof(ys_f32) + sizeof(x_scale) + sizeof(x_inv) <= 32768, "TG > 32KB");
        static_assert(!HALF_MMA || sizeof(ws) >= MR * 64u * sizeof(float), "ws reuse < ys");
        if constexpr (HALF_MMA && SCALE_X) {
            constexpr uint tpr = 128u / uint(MR);
            const uint s_row = tid / tpr;
            const uint s_sub = tid % tpr;
            float lmax = 0.0f;
            if (ulong(s_row) < M) {
                const ulong rbase = ulong(s_row) * K;
                for (ulong k = ulong(s_sub) * 4ul; k < K; k += ulong(tpr) * 4ul) {
                    const float4 v = gguf_g_load_f4(x, rbase + k);
                    if (isfinite(v.x)) lmax = fmax(lmax, abs(v.x));
                    if (isfinite(v.y)) lmax = fmax(lmax, abs(v.y));
                    if (isfinite(v.z)) lmax = fmax(lmax, abs(v.z));
                    if (isfinite(v.w)) lmax = fmax(lmax, abs(v.w));
                }
            }
            lmax = fmax(lmax, simd_shuffle_xor(lmax, 1u));
            lmax = fmax(lmax, simd_shuffle_xor(lmax, 2u));
            lmax = fmax(lmax, simd_shuffle_xor(lmax, 4u));
            if constexpr (tpr == 16u) {
                lmax = fmax(lmax, simd_shuffle_xor(lmax, 8u));
            }
            if (s_sub == 0u) {
                const bool need = lmax > 16384.0f;
                x_scale[s_row] = need ? (lmax * (1.0f / 16384.0f)) : 1.0f;
                x_inv[s_row] = need ? (16384.0f / lmax) : 1.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (tid < uint(MR)) {
                x_scale[tid] = 1.0f;
                x_inv[tid] = 1.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_float8x8 acc[MR / 8u][NT];
        #pragma unroll
        for (uint t = 0u; t < MR / 8u; ++t) {
            #pragma unroll
            for (uint u = 0u; u < NT; ++u) {
                acc[t][u] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        for (ulong block = 0ul; block < blocks; ++block) {
            float dl[8] = {};
            float ml[8] = {};
            device const uchar* b = w + (nb + block) * 144ul;
            if (valid_w) {
                const uint4 hdr = gguf_g_load_u32x4(b);
                const half2 dmh = as_type<half2>(hdr.x);
                const float d = float(dmh.x);
                const float dm = float(dmh.y);
                const uint4 lo4 = uint4(as_type<uchar4>(hdr.y));
                const uint4 md4 = uint4(as_type<uchar4>(hdr.z));
                const uint4 hi4 = uint4(as_type<uchar4>(hdr.w));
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
                const uint wdst = wr * S + chunk;
                if constexpr (HALF_MMA) {
                    if (valid_w) {
                        const float4 d0 = float4(dl[2u * p]);
                        const float4 m0 = float4(ml[2u * p]);
                        const float4 d1 = float4(dl[2u * p + 1u]);
                        const float4 m1 = float4(ml[2u * p + 1u]);
                        const uint4 q4 = gguf_g_load_u32x4(b + ulong(16u + p * 32u + chunk));
                        const uchar4 q0 = as_type<uchar4>(q4.x);
                        const uchar4 q1 = as_type<uchar4>(q4.y);
                        const uchar4 q2 = as_type<uchar4>(q4.z);
                        const uchar4 q3 = as_type<uchar4>(q4.w);
                        *(threadgroup packed_half4*)(ws + wdst + 0u)  = packed_half4(half4(fma(d0, float4(q0 & uchar(15)), m0)));
                        *(threadgroup packed_half4*)(ws + wdst + 4u)  = packed_half4(half4(fma(d0, float4(q1 & uchar(15)), m0)));
                        *(threadgroup packed_half4*)(ws + wdst + 8u)  = packed_half4(half4(fma(d0, float4(q2 & uchar(15)), m0)));
                        *(threadgroup packed_half4*)(ws + wdst + 12u) = packed_half4(half4(fma(d0, float4(q3 & uchar(15)), m0)));
                        *(threadgroup packed_half4*)(ws + wdst + 32u) = packed_half4(half4(fma(d1, float4(q0 >> uchar(4)), m1)));
                        *(threadgroup packed_half4*)(ws + wdst + 36u) = packed_half4(half4(fma(d1, float4(q1 >> uchar(4)), m1)));
                        *(threadgroup packed_half4*)(ws + wdst + 40u) = packed_half4(half4(fma(d1, float4(q2 >> uchar(4)), m1)));
                        *(threadgroup packed_half4*)(ws + wdst + 44u) = packed_half4(half4(fma(d1, float4(q3 >> uchar(4)), m1)));
                    } else {
                        const packed_half4 z4 = packed_half4(half4(0.0h));
                        *(threadgroup packed_half4*)(ws + wdst + 0u)  = z4;
                        *(threadgroup packed_half4*)(ws + wdst + 4u)  = z4;
                        *(threadgroup packed_half4*)(ws + wdst + 8u)  = z4;
                        *(threadgroup packed_half4*)(ws + wdst + 12u) = z4;
                        *(threadgroup packed_half4*)(ws + wdst + 32u) = z4;
                        *(threadgroup packed_half4*)(ws + wdst + 36u) = z4;
                        *(threadgroup packed_half4*)(ws + wdst + 40u) = z4;
                        *(threadgroup packed_half4*)(ws + wdst + 44u) = z4;
                    }
                } else {
                    if (valid_w) {
                        const float4 d0 = float4(dl[2u * p]);
                        const float4 m0 = float4(ml[2u * p]);
                        const float4 d1 = float4(dl[2u * p + 1u]);
                        const float4 m1 = float4(ml[2u * p + 1u]);
                        const uint2 q2 = gguf_g_load_u32x2(b + ulong(16u + p * 32u + chunk));
                        const uchar4 q0 = as_type<uchar4>(q2.x);
                        const uchar4 q1 = as_type<uchar4>(q2.y);
                        *(threadgroup packed_float4*)(ws + wdst)       = packed_float4(fma(d0, float4(q0 & uchar(15)), m0));
                        *(threadgroup packed_float4*)(ws + wdst + 4u)  = packed_float4(fma(d0, float4(q1 & uchar(15)), m0));
                        *(threadgroup packed_float4*)(ws + wdst + 32u) = packed_float4(fma(d1, float4(q0 >> uchar(4)), m1));
                        *(threadgroup packed_float4*)(ws + wdst + 36u) = packed_float4(fma(d1, float4(q1 >> uchar(4)), m1));
                    } else {
                        const packed_float4 z4 = packed_float4(float4(0.0f));
                        *(threadgroup packed_float4*)(ws + wdst)       = z4;
                        *(threadgroup packed_float4*)(ws + wdst + 4u)  = z4;
                        *(threadgroup packed_float4*)(ws + wdst + 32u) = z4;
                        *(threadgroup packed_float4*)(ws + wdst + 36u) = z4;
                    }
                }
                if (xr < MR) {
                    const uint xdst = xr * S + xo;
                    if (ulong(xr) < M) {
                        const ulong xp = ulong(xr) * K + k0 + ulong(xo);
                        const float inv_s = x_inv[xr];
                        const float4 v0 = gguf_g_load_f4(x, xp) * inv_s;
                        const float4 v1 = gguf_g_load_f4(x, xp + 4ul) * inv_s;
                        if constexpr (HALF_MMA) {
                            *(threadgroup packed_half4*)(xs + xdst) = packed_half4(half4(v0));
                            *(threadgroup packed_half4*)(xs + xdst + 4u) = packed_half4(half4(v1));
                        } else {
                            *(threadgroup packed_float4*)(xs + xdst) = packed_float4(v0);
                            *(threadgroup packed_float4*)(xs + xdst + 4u) = packed_float4(v1);
                        }
                    } else {
                        if constexpr (HALF_MMA) {
                            const packed_half4 z4 = packed_half4(half4(0.0h));
                            *(threadgroup packed_half4*)(xs + xdst) = z4;
                            *(threadgroup packed_half4*)(xs + xdst + 4u) = z4;
                        } else {
                            const packed_float4 z4 = packed_float4(float4(0.0f));
                            *(threadgroup packed_float4*)(xs + xdst) = z4;
                            *(threadgroup packed_float4*)(xs + xdst + 4u) = z4;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 64u; ks += 8u) {
                    MatTile bv[NT];
                    #pragma unroll
                    for (uint u = 0u; u < NT; ++u) {
                        simdgroup_load(bv[u], ws + ulong(sg * 8u * NT + u * 8u) * ulong(S) + ulong(ks), ulong(S), ulong2(0ul, 0ul), true);
                    }
                    #pragma unroll
                    for (uint t = 0u; t < MR / 8u; ++t) {
                        MatTile av;
                        simdgroup_load(av, xs + ulong(t) * 8ul * ulong(S) + ulong(ks), ulong(S), ulong2(0ul, 0ul), false);
                        #pragma unroll
                        for (uint u = 0u; u < NT; ++u) {
                            simdgroup_multiply_accumulate(acc[t][u], av, bv[u], acc[t][u]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup float* ys = HALF_MMA ? (threadgroup float*)ws : ys_f32;
        #pragma unroll
        for (uint t = 0u; t < MR / 8u; ++t) {
            #pragma unroll
            for (uint u = 0u; u < NT; ++u) {
                simdgroup_store(
                    acc[t][u],
                    ys + ulong(t) * 8ul * ulong(BN) + ulong(sg * 8u * NT + u * 8u),
                    ulong(BN),
                    ulong2(0ul, 0ul),
                    false
                );
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < MR * BN; i += 128u) {
            const ulong y = ulong(i / BN);
            const ulong col = rb + ulong(i % BN);
            if (y < M && col < N) out[y * N + col] = T(ys[i] * x_scale[y]);
        }
        """
}
