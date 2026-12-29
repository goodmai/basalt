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
        const ulong row = (ulong(threadgroup_position_in_grid.y) * 4ul + ulong(sg)) * ulong(NR);
        if (row >= N) return;
        const uint pair = lane >> 3u;
        const uint offset = (lane & 7u) * 4u;
        const ulong q_off = ulong(16u + pair * 32u + offset);
        float acc[MR][NR] = {};
        for (ulong block = 0ul; block < blocks; ++block) {
            const ulong col = block * 256ul + ulong(pair * 64u + offset);
            float4 xl[MR], xh[MR];
            float lc[MR], hc[MR];
            #pragma unroll
            for (uint t = 0u; t < MR; ++t) {
                const ulong xp = min(ulong(t), M - 1ul) * K + col;
                const float4 lv = gguf_g_load_f4(x, xp);
                const float4 hv = gguf_g_load_f4(x, xp + 32ul);
                lc[t] = (lv.x + lv.y) + (lv.z + lv.w);
                hc[t] = (hv.x + hv.y) + (hv.z + hv.w);
                xl[t] = lv.xzyw * float4(1.0f, 1.0f, 1.0f / 256.0f, 1.0f / 256.0f);
                xh[t] = hv.xzyw * float4(1.0f / 16.0f, 1.0f / 16.0f, 1.0f / 4096.0f, 1.0f / 4096.0f);
            }
            #pragma unroll
            for (uint i = 0u; i < NR; ++i) {
                const ulong n = min(row + ulong(i), N - 1ul);
                device const uchar* b = w + (n * blocks + block) * 144ul;
                float ds0, ds1, dm0, dm1;
                gguf_g_q4k_pair_scales(b, pair, ds0, ds1, dm0, dm1);
                const uchar4 q = uchar4(*(device const packed_uchar4*)(b + q_off));
                const ushort2 z = as_type<ushort2>(q);
                const float4 low = float4(ushort4(z & ushort2(15u), z & ushort2(0xf00u)));
                const float4 high = float4(ushort4(z & ushort2(240u), z & ushort2(0xf000u)));
                #pragma unroll
                for (uint t = 0u; t < MR; ++t) {
                    acc[t][i] = fma(ds0, dot(low, xl[t]), fma(ds1, dot(high, xh[t]), fma(dm0, lc[t], fma(dm1, hc[t], acc[t][i]))));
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
        constexpr uint S = 68u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const ulong rb = ulong(threadgroup_position_in_grid.x) * 32ul;
        if (rb >= N) return;
        const uint wr = tid >> 2u;
        const uint chunk = (tid & 3u) * 8u;
        const bool valid_w = (rb + ulong(wr)) < N;
        const ulong nb = (valid_w ? (rb + ulong(wr)) : 0ul) * blocks;
        const uint xr = tid >> 3u;
        const uint xo = (tid & 7u) * 8u;
        threadgroup float xs[MR * S];
        threadgroup float ws[32u * S];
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
                if (valid_w) {
                    const float4 d0 = float4(dl[2u * p]);
                    const float4 m0 = float4(ml[2u * p]);
                    const float4 d1 = float4(dl[2u * p + 1u]);
                    const float4 m1 = float4(ml[2u * p + 1u]);
                    const uint2 q2 = gguf_g_load_u32x2(b + ulong(16u + p * 32u + chunk));
                    const uchar4 q0 = as_type<uchar4>(q2.x);
                    const uchar4 q1 = as_type<uchar4>(q2.y);
                    *(threadgroup packed_float4*)(ws + wdst) = packed_float4(fma(d0, float4(q0 & uchar(15)), m0));
                    *(threadgroup packed_float4*)(ws + wdst + 4u) = packed_float4(fma(d0, float4(q1 & uchar(15)), m0));
                    *(threadgroup packed_float4*)(ws + wdst + 32u) = packed_float4(fma(d1, float4(q0 >> uchar(4)), m1));
                    *(threadgroup packed_float4*)(ws + wdst + 36u) = packed_float4(fma(d1, float4(q1 >> uchar(4)), m1));
                } else {
                    const packed_float4 z4 = packed_float4(float4(0.0f));
                    *(threadgroup packed_float4*)(ws + wdst) = z4;
                    *(threadgroup packed_float4*)(ws + wdst + 4u) = z4;
                    *(threadgroup packed_float4*)(ws + wdst + 32u) = z4;
                    *(threadgroup packed_float4*)(ws + wdst + 36u) = z4;
                }
                if (xr < MR) {
                    const uint xdst = xr * S + xo;
                    if (ulong(xr) < M) {
                        const ulong xp = ulong(xr) * K + k0 + ulong(xo);
                        *(threadgroup packed_float4*)(xs + xdst) = packed_float4(gguf_g_load_f4(x, xp));
                        *(threadgroup packed_float4*)(xs + xdst + 4u) = packed_float4(gguf_g_load_f4(x, xp + 4ul));
                    } else {
                        const packed_float4 z4 = packed_float4(float4(0.0f));
                        *(threadgroup packed_float4*)(xs + xdst) = z4;
                        *(threadgroup packed_float4*)(xs + xdst + 4u) = z4;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 64u; ks += 8u) {
                    simdgroup_float8x8 bv;
                    simdgroup_load(bv, ws + ulong(sg) * 8ul * ulong(S) + ulong(ks), ulong(S), ulong2(0ul, 0ul), true);
                    #pragma unroll
                    for (uint t = 0u; t < MR / 8u; ++t) {
                        simdgroup_float8x8 av;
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
