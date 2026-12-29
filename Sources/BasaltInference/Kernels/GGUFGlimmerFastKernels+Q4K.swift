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
        static_assert(MR == 8 || MR == 16 || MR == 32, "unexpected matrix tile");
        const ulong rowStart = ulong(threadgroup_position_in_grid.y) * ulong(MR);
        constexpr uint BN = 64u;
        constexpr uint S = 36u;
        constexpr uint NT = 2u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const ulong rb = ulong(threadgroup_position_in_grid.x) * ulong(BN);
        if (rb >= N) return;
        const uint wr = tid >> 1u;
        const uint chunk = (tid & 1u) * 16u;
        const bool valid_w = (rb + ulong(wr)) < N;
        const ulong nb = (valid_w ? (rb + ulong(wr)) : 0ul) * blocks;
        const uint xBase = tid >> 3u;
        const uint xo = (tid & 7u) * 4u;
        alignas(16) threadgroup float xs[MR * S];
        alignas(16) threadgroup float ws[BN * S];
        static_assert(sizeof(xs) + sizeof(ws) <= 32768, "TG > 32KB");
        static_assert(sizeof(ws) >= MR * 64u * sizeof(float), "ws reuse < ys");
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
            for (uint p = 0u; p < 8u; ++p) {
                const ulong k0 = block * 256ul + ulong(p) * 32ul;
                const uint wdst = wr * S + chunk;
                if (valid_w) {
                    const float4 d0 = float4(dl[p]);
                    const float4 m0 = float4(ml[p]);
                    const uint4 bits = gguf_g_load_u32x4(b + ulong(16u + (p >> 1u) * 32u + chunk));
                    const uint4 q4 = bits >> ((p & 1u) * 4u);
                    const uchar4 q0 = as_type<uchar4>(q4.x);
                    const uchar4 q1 = as_type<uchar4>(q4.y);
                    const uchar4 q2 = as_type<uchar4>(q4.z);
                    const uchar4 q3 = as_type<uchar4>(q4.w);
                    *(threadgroup float4*)(ws + wdst + 0u)  = fma(d0, float4(q0 & uchar(15)), m0);
                    *(threadgroup float4*)(ws + wdst + 4u)  = fma(d0, float4(q1 & uchar(15)), m0);
                    *(threadgroup float4*)(ws + wdst + 8u)  = fma(d0, float4(q2 & uchar(15)), m0);
                    *(threadgroup float4*)(ws + wdst + 12u) = fma(d0, float4(q3 & uchar(15)), m0);
                } else {
                    const float4 z4 = float4(0.0f);
                    *(threadgroup float4*)(ws + wdst + 0u)  = z4;
                    *(threadgroup float4*)(ws + wdst + 4u)  = z4;
                    *(threadgroup float4*)(ws + wdst + 8u)  = z4;
                    *(threadgroup float4*)(ws + wdst + 12u) = z4;
                }
                for (uint xr = xBase; xr < MR; xr += 16u) {
                    const uint xdst = xr * S + xo;
                    const ulong row = rowStart + ulong(xr);
                    if (row < M) {
                        const ulong xp = row * K + k0 + ulong(xo);
                        *(threadgroup float4*)(xs + xdst) = gguf_g_load_f4(x, xp);
                    } else {
                        *(threadgroup float4*)(xs + xdst) = float4(0.0f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_float8x8 bv[NT];
                    #pragma unroll
                    for (uint u = 0u; u < NT; ++u) {
                        simdgroup_load(bv[u], ws + ulong(sg * 8u * NT + u * 8u) * ulong(S) + ulong(ks), ulong(S), ulong2(0ul, 0ul), true);
                    }
                    #pragma unroll
                    for (uint t = 0u; t < MR / 8u; ++t) {
                        simdgroup_float8x8 av;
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
        threadgroup float* ys = ws;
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
            const ulong y = rowStart + ulong(i / BN);
            const ulong col = rb + ulong(i % BN);
            if (y < M && col < N) out[y * N + col] = T(ys[i]);
        }
        """
}
