import BasaltCore
import Foundation
import MLX

enum MuseGlimmerQ4KMatrixRowsMSL {
    static let gemvKernel = MLXFast.metalKernel(
        name: "mg_q4k_matrix_rows_gemv",
        inputNames: ["x", "w", "meta"],
        outputNames: ["out"],
        source: gemvSource,
        header: header,
        ensureRowContiguous: true
    )

    static let qmmKernel = MLXFast.metalKernel(
        name: "mg_q4k_matrix_rows_qmm",
        inputNames: ["x", "w", "meta"],
        outputNames: ["out"],
        source: qmmSource,
        header: header,
        ensureRowContiguous: true
    )

    static let header = BasaltMetalPrelude.header(
        features: [.math, .simdgroup, .simdgroupMatrix, .nanMath, .templatedLoads],
        extra: helpers
    )

    private static let helpers = """
        template <bool B, typename T1, typename T2> struct mg_q4k_if { using type = T2; };
        template <typename T1, typename T2> struct mg_q4k_if<true, T1, T2> { using type = T1; };

        template <typename OutT>
        inline OutT mg_q4k_narrow(float v) {
            return static_cast<OutT>(v);
        }

        template <>
        inline half mg_q4k_narrow<half>(float v) {
            if (basalt_is_nan(v)) { return static_cast<half>(v); }
            return static_cast<half>(metal::clamp(v, -65504.0f, 65504.0f));
        }

        inline void mg_q4k_decode_all_scales(device const uchar* blk, thread float* dl, thread float* ml) {
            const uchar4 h0 = uchar4(*(device const packed_uchar4*)blk);
            const float d = float(as_type<half>(ushort(uint(h0.x) | (uint(h0.y) << 8u))));
            const float dm = float(as_type<half>(ushort(uint(h0.z) | (uint(h0.w) << 8u))));
            const uint4 lo4 = uint4(uchar4(*(device const packed_uchar4*)(blk + 4ul)));
            const uint4 md4 = uint4(uchar4(*(device const packed_uchar4*)(blk + 8ul)));
            const uint4 hi4 = uint4(uchar4(*(device const packed_uchar4*)(blk + 12ul)));
            const float4 sc_lo = d * float4(lo4 & uint4(63u));
            const float4 mn_lo = -dm * float4(md4 & uint4(63u));
            const float4 sc_hi = d * float4((hi4 & uint4(15u)) | ((lo4 & uint4(192u)) >> uint4(2u)));
            const float4 mn_hi = -dm * float4((hi4 >> uint4(4u)) | ((md4 & uint4(192u)) >> uint4(2u)));
            dl[0] = sc_lo.x; dl[1] = sc_lo.y; dl[2] = sc_lo.z; dl[3] = sc_lo.w;
            dl[4] = sc_hi.x; dl[5] = sc_hi.y; dl[6] = sc_hi.z; dl[7] = sc_hi.w;
            ml[0] = mn_lo.x; ml[1] = mn_lo.y; ml[2] = mn_lo.z; ml[3] = mn_lo.w;
            ml[4] = mn_hi.x; ml[5] = mn_hi.y; ml[6] = mn_hi.z; ml[7] = mn_hi.w;
        }

        inline void mg_q4k_pair_scale_min(
            device const uchar* blk,
            uint pair_idx,
            thread float& d0,
            thread float& m0,
            thread float& d1,
            thread float& m1
        ) {
            const uchar4 h0 = uchar4(*(device const packed_uchar4*)blk);
            const float d = float(as_type<half>(ushort(uint(h0.x) | (uint(h0.y) << 8u))));
            const float dm = float(as_type<half>(ushort(uint(h0.z) | (uint(h0.w) << 8u))));
            const uint g0 = pair_idx * 2u;
            uint s0 = 0u, s1 = 0u, mn0 = 0u, mn1 = 0u;
            if (g0 < 4u) {
                s0 = uint(blk[4ul + ulong(g0)]) & 63u;
                s1 = uint(blk[5ul + ulong(g0)]) & 63u;
                mn0 = uint(blk[8ul + ulong(g0)]) & 63u;
                mn1 = uint(blk[9ul + ulong(g0)]) & 63u;
            } else {
                const uint lo0 = uint(blk[8ul + ulong(g0)]);
                const uint lo1 = uint(blk[9ul + ulong(g0)]);
                s0 = (lo0 & 15u) | ((uint(blk[ulong(g0)]) & 192u) >> 2u);
                mn0 = (lo0 >> 4u) | ((uint(blk[4ul + ulong(g0)]) & 192u) >> 2u);
                s1 = (lo1 & 15u) | ((uint(blk[1ul + ulong(g0)]) & 192u) >> 2u);
                mn1 = (lo1 >> 4u) | ((uint(blk[5ul + ulong(g0)]) & 192u) >> 2u);
            }
            d0 = d * float(s0);
            m0 = -dm * float(mn0);
            d1 = d * float(s1);
            m1 = -dm * float(mn1);
        }
        """
}

extension MuseGlimmerQ4KMatrixRowsMSL {
    static let gemvSource = """
        const ulong M = ulong(basalt_load_u32(meta, 0ul));
        const ulong N = ulong(basalt_load_u32(meta, 1ul));
        const ulong K = ulong(basalt_load_u32(meta, 2ul));
        const ulong blocks = K >> 8ul;
        if (M == 0ul || N == 0ul || blocks == 0ul) { return; }

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong row0 = (ulong(threadgroup_position_in_grid.y) * 4ul + ulong(sg)) * 4ul;
        if (row0 >= N) { return; }

        const uint pair_idx = lane >> 3u;
        const uint off = (lane & 7u) * 4u;
        const ulong q_off = 16ul + ulong(pair_idx) * 32ul + ulong(off);

        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (ulong block = 0ul; block < blocks; ++block) {
            const ulong col = block * 256ul + ulong(pair_idx) * 64ul + ulong(off);
            const float4 xl = basalt_load_f32x4(x, col);
            const float4 xh = basalt_load_f32x4(x, col + 32ul);

            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                const ulong n = metal::min(row0 + ulong(r), N - 1ul);
                device const uchar* blk = w + (n * blocks + block) * 144ul;
                float d0 = 0.0f, m0 = 0.0f, d1 = 0.0f, m1 = 0.0f;
                mg_q4k_pair_scale_min(blk, pair_idx, d0, m0, d1, m1);
                const uchar4 q = uchar4(*(device const packed_uchar4*)(blk + q_off));
                const float4 wl = fma(float4(d0), float4(q & uchar(15)), float4(m0));
                const float4 wh = fma(float4(d1), float4(q >> uchar(4)), float4(m1));
                acc[r] += dot(wl, xl) + dot(wh, xh);
            }
        }

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            const float sum = simd_sum(acc[r]);
            if (lane == 0u && row0 + ulong(r) < N) {
                out[row0 + ulong(r)] = mg_q4k_narrow<T>(sum);
            }
        }
        """
}

extension MuseGlimmerQ4KMatrixRowsMSL {
    static let qmmSource = """
        const ulong M = ulong(basalt_load_u32(meta, 0ul));
        const ulong N = ulong(basalt_load_u32(meta, 1ul));
        const ulong K = ulong(basalt_load_u32(meta, 2ul));
        const ulong blocks = K >> 8ul;
        if (M == 0ul || N == 0ul || blocks == 0ul) { return; }

        static_assert(MT == 8 || MT == 16 || MT == 32, "expected MT in {8, 16, 32}");
        constexpr uint M_TILES = uint(MT) / 8u;
        using MatEl = typename mg_q4k_if<HALF_MMA, half, float>::type;
        using MatTile = typename mg_q4k_if<HALF_MMA, simdgroup_half8x8, simdgroup_float8x8>::type;
        constexpr uint S = HALF_MMA ? 72u : 68u;

        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const ulong rb = ulong(threadgroup_position_in_grid.x) * 32ul;
        if (rb >= N) { return; }

        const uint wr = tid >> 2u;
        const uint chunk = (tid & 3u) * 8u;
        const bool valid_w = (rb + ulong(wr)) < N;
        const ulong nb = (valid_w ? (rb + ulong(wr)) : 0ul) * blocks;
        const uint xr0 = tid >> 3u;
        const uint xo = (tid & 7u) * 8u;

        threadgroup MatEl xs[uint(MT) * S];
        threadgroup MatEl ws[32u * S];
        threadgroup float ys[uint(MT) * 32u];
        static_assert(sizeof(xs) + sizeof(ws) + sizeof(ys) <= 32768, "TG > 32KB");

        simdgroup_float8x8 acc[M_TILES];
        #pragma unroll
        for (uint t = 0u; t < M_TILES; ++t) {
            acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (ulong block = 0ul; block < blocks; ++block) {
            float dl[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            float ml[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            device const uchar* blk = w + (nb + block) * 144ul;
            if (valid_w) {
                mg_q4k_decode_all_scales(blk, dl, ml);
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
                        const ulong q_off = 16ul + ulong(p) * 32ul + ulong(chunk + j);
                        const uchar4 q = uchar4(*(device const packed_uchar4*)(blk + q_off));
                        const float4 wl = fma(d0, float4(q & uchar(15)), m0);
                        const float4 wh = fma(d1, float4(q >> uchar(4)), m1);
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            const uint dst = wr * S + chunk + j + i;
                            ws[dst] = mg_q4k_narrow<MatEl>(wl[i]);
                            ws[dst + 32u] = mg_q4k_narrow<MatEl>(wh[i]);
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

                #pragma unroll
                for (uint xr = xr0; xr < uint(MT); xr += 16u) {
                    if (ulong(xr) < M) {
                        const ulong xp = ulong(xr) * K + k0 + ulong(xo);
                        #pragma unroll
                        for (uint i = 0u; i < 8u; ++i) {
                            xs[xr * S + xo + i] = mg_q4k_narrow<MatEl>(basalt_load_f32(x, xp + ulong(i)));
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
                    for (uint t = 0u; t < M_TILES; ++t) {
                        MatTile av;
                        simdgroup_load(av, xs + ulong(t) * 8ul * ulong(S) + ulong(ks), ulong(S), ulong2(0ul, 0ul), false);
                        simdgroup_multiply_accumulate(acc[t], av, bv, acc[t]);
                    }
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        #pragma unroll
        for (uint t = 0u; t < M_TILES; ++t) {
            simdgroup_store(acc[t], ys + ulong(t) * 256ul + ulong(sg) * 8ul, 32ul, ulong2(0ul, 0ul), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < uint(MT) * 32u; i += 128u) {
            const ulong y = ulong(i >> 5u);
            const ulong col = rb + ulong(i & 31u);
            if (y < M && col < N) {
                out[y * N + col] = mg_q4k_narrow<T>(ys[i]);
            }
        }
        """
}
