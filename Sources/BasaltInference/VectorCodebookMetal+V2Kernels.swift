import BasaltCore
import MLX

enum VectorCodebookV2MetalSource {
    static let header = BasaltMetalPrelude.header(
        features: [.stdlib, .simdgroup, .simdgroupMatrix, .math, .usingNamespaceMetal, .templatedLoads],
        extra: """
        template <bool B, typename T1, typename T2> struct vq2_if { using type = T2; };
        template <typename T1, typename T2> struct vq2_if<true, T1, T2> { using type = T1; };

        template <typename P>
        inline int64_t vq2_load_i64(P ptr, ulong idx) {
            return int64_t(ptr[idx]);
        }

        template <int LAYOUT, uint TG_SIZE, uint LUT4_CAP, typename CBPtr, typename Lut4, typename Lut2>
        inline void vq2_load_lut(
            CBPtr codebook,
            ulong cbBase,
            uint cbEntries,
            uint tid,
            threadgroup Lut4* tg_cb4,
            threadgroup Lut2* tg_cb2
        ) {
            if (LAYOUT == 2) {
                const uint entries = min(cbEntries, 256u);
                for (uint i = tid; i < 256u; i += TG_SIZE) {
                    if (i < entries) {
                        const ulong off = cbBase + ulong(i) * 2ul;
                        tg_cb2[i] = Lut2(float2(
                            basalt_load_f32(codebook, off),
                            basalt_load_f32(codebook, off + 1ul)
                        ));
                    } else {
                        tg_cb2[i] = Lut2(float2(0.0f));
                    }
                }
            } else {
                const uint totalEntries = (LAYOUT == 1)
                    ? (2u * min(cbEntries, 256u))
                    : min(cbEntries, LUT4_CAP);
                for (uint i = tid; i < LUT4_CAP; i += TG_SIZE) {
                    if (i < totalEntries) {
                        const ulong off = cbBase + ulong(i) * 4ul;
                        tg_cb4[i] = Lut4(float4(
                            basalt_load_f32(codebook, off),
                            basalt_load_f32(codebook, off + 1ul),
                            basalt_load_f32(codebook, off + 2ul),
                            basalt_load_f32(codebook, off + 3ul)
                        ));
                    } else {
                        tg_cb4[i] = Lut4(float4(0.0f));
                    }
                }
            }
        }

        template <int LAYOUT, typename WPtr, typename Lut4Ptr, typename Lut2Ptr>
        inline float4 vq2_decode4(
            WPtr w,
            ulong rowBase,
            ulong kw,
            uint q4,
            float scale,
            uint cbMax,
            Lut4Ptr tg_cb4,
            Lut2Ptr tg_cb2
        ) {
            if (LAYOUT == 0) {
                const ulong wi = ulong(q4) >> 2ul;
                const uint sh = (q4 & 3u) * 8u;
                const uint word = (wi < kw) ? basalt_load_u32(w, rowBase + wi) : 0u;
                const uint code = min((word >> sh) & 0xFFu, cbMax);
                return float4(tg_cb4[code]) * scale;
            }
            if (LAYOUT == 1) {
                const ulong wi = ulong(q4) >> 1ul;
                const uint sh = (q4 & 1u) * 16u;
                const uint word = (wi < kw) ? basalt_load_u32(w, rowBase + wi) : 0u;
                const uint code16 = (word >> sh) & 0xFFFFu;
                const uint c0 = min(code16 & 0xFFu, cbMax);
                const uint c1 = min((code16 >> 8u) & 0xFFu, cbMax);
                return (float4(tg_cb4[c0]) + float4(tg_cb4[256u + c1])) * scale;
            }
            if (LAYOUT == 2) {
                const ulong wi = ulong(q4) >> 1ul;
                const uint sh = (q4 & 1u) * 16u;
                const uint word = (wi < kw) ? basalt_load_u32(w, rowBase + wi) : 0u;
                const uint pair = (word >> sh) & 0xFFFFu;
                const uint c0 = min(pair & 0xFFu, cbMax);
                const uint c1 = min((pair >> 8u) & 0xFFu, cbMax);
                const float2 p0 = float2(tg_cb2[c0]);
                const float2 p1 = float2(tg_cb2[c1]);
                return float4(p0.x, p0.y, p1.x, p1.y) * scale;
            }
            constexpr uint W = (LAYOUT == 4) ? 13u : 12u;
            constexpr uint MAG_BITS = (LAYOUT == 4) ? 9u : 8u;
            constexpr uint CODE_MASK = (1u << W) - 1u;
            constexpr uint MAG_MASK = (1u << MAG_BITS) - 1u;
            const ulong bitPos = ulong(q4) * ulong(W);
            const ulong wi = bitPos >> 5ul;
            const uint sh = uint(bitPos & 31ul);
            uint raw = (wi < kw) ? (basalt_load_u32(w, rowBase + wi) >> sh) : 0u;
            if (sh + W > 32u && (wi + 1ul) < kw) {
                raw |= basalt_load_u32(w, rowBase + wi + 1ul) << (32u - sh);
            }
            const uint code = raw & CODE_MASK;
            const uint idx = min(code & MAG_MASK, cbMax);
            const float4 mag = float4(tg_cb4[idx]);
            const uint signs = code >> MAG_BITS;
            const float4 signedVec = float4(
                ((signs & 1u) != 0u) ? -mag.x : mag.x,
                ((signs & 2u) != 0u) ? -mag.y : mag.y,
                ((signs & 4u) != 0u) ? -mag.z : mag.z,
                ((signs & 8u) != 0u) ? -mag.w : mag.w
            );
            return signedVec * scale;
        }
        """
    )

    static let qmv = """
        const ulong N = ulong(basalt_load_u32(meta, 1ul));
        const ulong K = ulong(basalt_load_u32(meta, 2ul));
        const ulong KW = ulong(basalt_load_u32(meta, 3ul));
        const ulong KG = ulong(basalt_load_u32(meta, 4ul));
        const uint cbEntries = basalt_load_u32(meta, 5ul);
        const ulong n0 = ulong(threadgroup_position_in_grid.y) * 16ul;
        if (n0 >= N) { return; }

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        using Lut4 = typename vq2_if<LUT_F32, float4, half4>::type;
        using Lut2 = typename vq2_if<LUT_F32, float2, half2>::type;
        constexpr uint LUT4_CAP = (LAYOUT == 2) ? 1u : ((LAYOUT == 1 || LAYOUT == 4) ? 512u : 256u);
        constexpr uint LUT2_CAP = (LAYOUT == 2) ? 256u : 1u;
        threadgroup Lut4 tg_cb4[LUT4_CAP];
        threadgroup Lut2 tg_cb2[LUT2_CAP];
        static_assert(sizeof(tg_cb4) + sizeof(tg_cb2) <= 32768, "TG > 32KB");

        vq2_load_lut<LAYOUT, 128u, LUT4_CAP>(codebook, 0ul, cbEntries, tid, tg_cb4, tg_cb2);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cbMax = cbEntries > 0u ? (cbEntries - 1u) : 0u;
        const uint numQ4 = uint(K >> 2ul);
        const ulong row0 = n0 + ulong(sg) * 4ul;
        float acc[M_ROWS][4];
        for (uint m = 0u; m < uint(M_ROWS); ++m) {
            acc[m][0] = 0.0f;
            acc[m][1] = 0.0f;
            acc[m][2] = 0.0f;
            acc[m][3] = 0.0f;
        }
        for (uint q4 = lane; q4 < numQ4; q4 += 32u) {
            const ulong colBase = ulong(q4) * 4ul;
            float4 xv[M_ROWS];
            for (uint m = 0u; m < uint(M_ROWS); ++m) {
                xv[m] = basalt_load_f32x4(x, ulong(m) * K + colBase);
            }
            const ulong g = colBase / ulong(G);
            for (uint r = 0u; r < 4u; ++r) {
                const ulong n = row0 + ulong(r);
                if (n >= N) { break; }
                const float sc = basalt_load_f32(scales, n * KG + g);
                const float4 wv = vq2_decode4<LAYOUT>(w, n * KW, KW, q4, sc, cbMax, tg_cb4, tg_cb2);
                for (uint m = 0u; m < uint(M_ROWS); ++m) {
                    acc[m][r] += dot(wv, xv[m]);
                }
            }
        }
        for (uint r = 0u; r < 4u; ++r) {
            const ulong n = row0 + ulong(r);
            if (n < N) {
                for (uint m = 0u; m < uint(M_ROWS); ++m) {
                    const float sum = simd_sum(acc[m][r]);
                    if (lane == 0u) {
                        out[ulong(m) * N + n] = static_cast<T>(sum);
                    }
                }
            }
        }
        """

    static let qmm = """
        constexpr uint BM = 16u;
        constexpr uint BN = 16u;
        constexpr uint BK = 32u;
        constexpr uint SK = 36u;

        const ulong M = ulong(basalt_load_u32(meta, 0ul));
        const ulong N = ulong(basalt_load_u32(meta, 1ul));
        const ulong K = ulong(basalt_load_u32(meta, 2ul));
        const ulong KW = ulong(basalt_load_u32(meta, 3ul));
        const ulong KG = ulong(basalt_load_u32(meta, 4ul));
        const uint cbEntries = basalt_load_u32(meta, 5ul);
        const ulong n0 = ulong(threadgroup_position_in_grid.y) * ulong(BN);
        const ulong m0 = ulong(threadgroup_position_in_grid.z) * ulong(BM);
        if (n0 >= N || m0 >= M) { return; }

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        using Lut4 = typename vq2_if<LUT_F32, float4, half4>::type;
        using Lut2 = typename vq2_if<LUT_F32, float2, half2>::type;
        constexpr uint LUT4_CAP = (LAYOUT == 2) ? 1u : ((LAYOUT == 1 || LAYOUT == 4) ? 512u : 256u);
        constexpr uint LUT2_CAP = (LAYOUT == 2) ? 256u : 1u;
        threadgroup Lut4 tg_cb4[LUT4_CAP];
        threadgroup Lut2 tg_cb2[LUT2_CAP];
        threadgroup float xs[BM * SK];
        threadgroup float ws[BN * SK];
        threadgroup float ys[BM * BN];
        static_assert(
            sizeof(tg_cb4) + sizeof(tg_cb2) + sizeof(xs) + sizeof(ws) + sizeof(ys) <= 32768,
            "TG > 32KB"
        );

        vq2_load_lut<LAYOUT, 64u, LUT4_CAP>(codebook, 0ul, cbEntries, tid, tg_cb4, tg_cb2);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cbMax = cbEntries > 0u ? (cbEntries - 1u) : 0u;
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (ulong k0 = 0ul; k0 < K; k0 += ulong(BK)) {
            const ulong g = k0 / ulong(G);
            for (uint p = 0u; p < 2u; ++p) {
                const uint idx4 = tid + p * 64u;
                const uint row = idx4 >> 3u;
                const uint q = idx4 & 7u;
                const uint dst = row * SK + q * 4u;
                if (m0 + ulong(row) < M) {
                    const float4 xv = basalt_load_f32x4(x, (m0 + ulong(row)) * K + k0 + ulong(q) * 4ul);
                    xs[dst] = xv.x;
                    xs[dst + 1u] = xv.y;
                    xs[dst + 2u] = xv.z;
                    xs[dst + 3u] = xv.w;
                } else {
                    xs[dst] = 0.0f;
                    xs[dst + 1u] = 0.0f;
                    xs[dst + 2u] = 0.0f;
                    xs[dst + 3u] = 0.0f;
                }
                const ulong wn = n0 + ulong(row);
                if (wn < N) {
                    const float sc = basalt_load_f32(scales, wn * KG + g);
                    const float4 wv = vq2_decode4<LAYOUT>(
                        w, wn * KW, KW, uint(k0 >> 2ul) + q, sc, cbMax, tg_cb4, tg_cb2
                    );
                    ws[dst] = wv.x;
                    ws[dst + 1u] = wv.y;
                    ws[dst + 2u] = wv.z;
                    ws[dst + 3u] = wv.w;
                } else {
                    ws[dst] = 0.0f;
                    ws[dst + 1u] = 0.0f;
                    ws[dst + 2u] = 0.0f;
                    ws[dst + 3u] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < BK; ks += 8u) {
                simdgroup_float8x8 bv;
                simdgroup_load(bv, ws + sg * 8u * SK + ks, ulong(SK), ulong2(0ul, 0ul), true);
                simdgroup_float8x8 av0;
                simdgroup_load(av0, xs + ks, ulong(SK), ulong2(0ul, 0ul), false);
                simdgroup_multiply_accumulate(acc0, av0, bv, acc0);
                simdgroup_float8x8 av1;
                simdgroup_load(av1, xs + 8u * SK + ks, ulong(SK), ulong2(0ul, 0ul), false);
                simdgroup_multiply_accumulate(acc1, av1, bv, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc0, ys + sg * 8u, ulong(BN));
        simdgroup_store(acc1, ys + 8u * BN + sg * 8u, ulong(BN));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < BM * BN; i += 64u) {
            const ulong ym = m0 + ulong(i >> 4u);
            const ulong yn = n0 + ulong(i & 15u);
            if (ym < M && yn < N) {
                out[ym * N + yn] = static_cast<T>(ys[i]);
            }
        }
        """

    static let gatherQmv = """
        const ulong M = ulong(basalt_load_u32(meta, 0ul));
        const ulong N = ulong(basalt_load_u32(meta, 1ul));
        const ulong K = ulong(basalt_load_u32(meta, 2ul));
        const ulong KW = ulong(basalt_load_u32(meta, 3ul));
        const ulong KG = ulong(basalt_load_u32(meta, 4ul));
        const uint cbEntries = basalt_load_u32(meta, 5ul);
        const ulong cbStride = ulong(basalt_load_u32(meta, 6ul));
        const int64_t E = int64_t(basalt_load_u32(meta, 7ul));
        const ulong B = ulong(basalt_load_u32(meta, 8ul));
        const ulong n0 = ulong(threadgroup_position_in_grid.y) * 16ul;
        const ulong bIdx = ulong(threadgroup_position_in_grid.z);
        if (n0 >= N || bIdx >= B) { return; }

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        const ulong row0 = n0 + ulong(sg) * 4ul;
        const ulong outBase = bIdx * M * N;
        const int64_t expert = vq2_load_i64(idx, bIdx);
        if (expert < 0 || expert >= E) {
            if (lane == 0u) {
                for (uint r = 0u; r < 4u; ++r) {
                    const ulong n = row0 + ulong(r);
                    if (n >= N) { break; }
                    for (uint m = 0u; m < uint(M_ROWS); ++m) {
                        out[outBase + ulong(m) * N + n] = static_cast<T>(0.0f);
                    }
                }
            }
            return;
        }

        using Lut4 = typename vq2_if<LUT_F32, float4, half4>::type;
        using Lut2 = typename vq2_if<LUT_F32, float2, half2>::type;
        constexpr uint LUT4_CAP = (LAYOUT == 2) ? 1u : ((LAYOUT == 1 || LAYOUT == 4) ? 512u : 256u);
        constexpr uint LUT2_CAP = (LAYOUT == 2) ? 256u : 1u;
        threadgroup Lut4 tg_cb4[LUT4_CAP];
        threadgroup Lut2 tg_cb2[LUT2_CAP];
        static_assert(sizeof(tg_cb4) + sizeof(tg_cb2) <= 32768, "TG > 32KB");

        const ulong cbBase = PER_EXPERT_CB ? (ulong(expert) * cbStride) : 0ul;
        vq2_load_lut<LAYOUT, 128u, LUT4_CAP>(codebook, cbBase, cbEntries, tid, tg_cb4, tg_cb2);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cbMax = cbEntries > 0u ? (cbEntries - 1u) : 0u;
        const uint numQ4 = uint(K >> 2ul);
        const ulong wBase = ulong(expert) * N * KW;
        const ulong sBase = ulong(expert) * N * KG;
        const ulong xBase = bIdx * M * K;
        float acc[M_ROWS][4];
        for (uint m = 0u; m < uint(M_ROWS); ++m) {
            acc[m][0] = 0.0f;
            acc[m][1] = 0.0f;
            acc[m][2] = 0.0f;
            acc[m][3] = 0.0f;
        }
        for (uint q4 = lane; q4 < numQ4; q4 += 32u) {
            const ulong colBase = ulong(q4) * 4ul;
            float4 xv[M_ROWS];
            for (uint m = 0u; m < uint(M_ROWS); ++m) {
                xv[m] = basalt_load_f32x4(x, xBase + ulong(m) * K + colBase);
            }
            const ulong g = colBase / ulong(G);
            for (uint r = 0u; r < 4u; ++r) {
                const ulong n = row0 + ulong(r);
                if (n >= N) { break; }
                const float sc = basalt_load_f32(scales, sBase + n * KG + g);
                const float4 wv = vq2_decode4<LAYOUT>(w, wBase + n * KW, KW, q4, sc, cbMax, tg_cb4, tg_cb2);
                for (uint m = 0u; m < uint(M_ROWS); ++m) {
                    acc[m][r] += dot(wv, xv[m]);
                }
            }
        }
        for (uint r = 0u; r < 4u; ++r) {
            const ulong n = row0 + ulong(r);
            if (n < N) {
                for (uint m = 0u; m < uint(M_ROWS); ++m) {
                    const float sum = simd_sum(acc[m][r]);
                    if (lane == 0u) {
                        out[outBase + ulong(m) * N + n] = static_cast<T>(sum);
                    }
                }
            }
        }
        """

    static let gatherQmm = """
        constexpr uint BM = 16u;
        constexpr uint BN = 16u;
        constexpr uint BK = 32u;
        constexpr uint SK = 36u;

        const ulong M = ulong(basalt_load_u32(meta, 0ul));
        const ulong N = ulong(basalt_load_u32(meta, 1ul));
        const ulong K = ulong(basalt_load_u32(meta, 2ul));
        const ulong KW = ulong(basalt_load_u32(meta, 3ul));
        const ulong KG = ulong(basalt_load_u32(meta, 4ul));
        const uint cbEntries = basalt_load_u32(meta, 5ul);
        const ulong cbStride = ulong(basalt_load_u32(meta, 6ul));
        const int64_t E = int64_t(basalt_load_u32(meta, 7ul));
        const ulong B = ulong(basalt_load_u32(meta, 8ul));
        const ulong mTiles = ulong(basalt_load_u32(meta, 9ul));
        const ulong n0 = ulong(threadgroup_position_in_grid.y) * ulong(BN);
        const ulong z = ulong(threadgroup_position_in_grid.z);
        const ulong bIdx = z / mTiles;
        const ulong m0 = (z % mTiles) * ulong(BM);
        if (n0 >= N || bIdx >= B || m0 >= M) { return; }

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint tid = sg * 32u + lane;
        const ulong outBase = bIdx * M * N;
        const int64_t expert = vq2_load_i64(idx, bIdx);
        if (expert < 0 || expert >= E) {
            for (uint i = tid; i < BM * BN; i += 64u) {
                const ulong ym = m0 + ulong(i >> 4u);
                const ulong yn = n0 + ulong(i & 15u);
                if (ym < M && yn < N) {
                    out[outBase + ym * N + yn] = static_cast<T>(0.0f);
                }
            }
            return;
        }

        using Lut4 = typename vq2_if<LUT_F32, float4, half4>::type;
        using Lut2 = typename vq2_if<LUT_F32, float2, half2>::type;
        constexpr uint LUT4_CAP = (LAYOUT == 2) ? 1u : ((LAYOUT == 1 || LAYOUT == 4) ? 512u : 256u);
        constexpr uint LUT2_CAP = (LAYOUT == 2) ? 256u : 1u;
        threadgroup Lut4 tg_cb4[LUT4_CAP];
        threadgroup Lut2 tg_cb2[LUT2_CAP];
        threadgroup float xs[BM * SK];
        threadgroup float ws[BN * SK];
        threadgroup float ys[BM * BN];
        static_assert(
            sizeof(tg_cb4) + sizeof(tg_cb2) + sizeof(xs) + sizeof(ws) + sizeof(ys) <= 32768,
            "TG > 32KB"
        );

        const ulong cbBase = PER_EXPERT_CB ? (ulong(expert) * cbStride) : 0ul;
        vq2_load_lut<LAYOUT, 64u, LUT4_CAP>(codebook, cbBase, cbEntries, tid, tg_cb4, tg_cb2);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint cbMax = cbEntries > 0u ? (cbEntries - 1u) : 0u;
        const ulong wBase = ulong(expert) * N * KW;
        const ulong sBase = ulong(expert) * N * KG;
        const ulong xBase = bIdx * M * K;
        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (ulong k0 = 0ul; k0 < K; k0 += ulong(BK)) {
            const ulong g = k0 / ulong(G);
            for (uint p = 0u; p < 2u; ++p) {
                const uint idx4 = tid + p * 64u;
                const uint row = idx4 >> 3u;
                const uint q = idx4 & 7u;
                const uint dst = row * SK + q * 4u;
                if (m0 + ulong(row) < M) {
                    const float4 xv = basalt_load_f32x4(
                        x, xBase + (m0 + ulong(row)) * K + k0 + ulong(q) * 4ul
                    );
                    xs[dst] = xv.x;
                    xs[dst + 1u] = xv.y;
                    xs[dst + 2u] = xv.z;
                    xs[dst + 3u] = xv.w;
                } else {
                    xs[dst] = 0.0f;
                    xs[dst + 1u] = 0.0f;
                    xs[dst + 2u] = 0.0f;
                    xs[dst + 3u] = 0.0f;
                }
                const ulong wn = n0 + ulong(row);
                if (wn < N) {
                    const float sc = basalt_load_f32(scales, sBase + wn * KG + g);
                    const float4 wv = vq2_decode4<LAYOUT>(
                        w, wBase + wn * KW, KW, uint(k0 >> 2ul) + q, sc, cbMax, tg_cb4, tg_cb2
                    );
                    ws[dst] = wv.x;
                    ws[dst + 1u] = wv.y;
                    ws[dst + 2u] = wv.z;
                    ws[dst + 3u] = wv.w;
                } else {
                    ws[dst] = 0.0f;
                    ws[dst + 1u] = 0.0f;
                    ws[dst + 2u] = 0.0f;
                    ws[dst + 3u] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < BK; ks += 8u) {
                simdgroup_float8x8 bv;
                simdgroup_load(bv, ws + sg * 8u * SK + ks, ulong(SK), ulong2(0ul, 0ul), true);
                simdgroup_float8x8 av0;
                simdgroup_load(av0, xs + ks, ulong(SK), ulong2(0ul, 0ul), false);
                simdgroup_multiply_accumulate(acc0, av0, bv, acc0);
                simdgroup_float8x8 av1;
                simdgroup_load(av1, xs + 8u * SK + ks, ulong(SK), ulong2(0ul, 0ul), false);
                simdgroup_multiply_accumulate(acc1, av1, bv, acc1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc0, ys + sg * 8u, ulong(BN));
        simdgroup_store(acc1, ys + 8u * BN + sg * 8u, ulong(BN));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < BM * BN; i += 64u) {
            const ulong ym = m0 + ulong(i >> 4u);
            const ulong yn = n0 + ulong(i & 15u);
            if (ym < M && yn < N) {
                out[outBase + ym * N + yn] = static_cast<T>(ys[i]);
            }
        }
        """
}

enum VectorCodebookV2MetalKernels {
    static let qmv = MLXFast.metalKernel(
        name: VectorCodebookV2Dispatch.qmvKernelName,
        inputNames: ["x", "w", "scales", "codebook", "meta"],
        outputNames: ["out"],
        source: VectorCodebookV2MetalSource.qmv,
        header: VectorCodebookV2MetalSource.header,
        ensureRowContiguous: true
    )

    static let qmm = MLXFast.metalKernel(
        name: VectorCodebookV2Dispatch.qmmKernelName,
        inputNames: ["x", "w", "scales", "codebook", "meta"],
        outputNames: ["out"],
        source: VectorCodebookV2MetalSource.qmm,
        header: VectorCodebookV2MetalSource.header,
        ensureRowContiguous: true
    )

    static let gatherQmv = MLXFast.metalKernel(
        name: VectorCodebookV2Dispatch.gatherQmvKernelName,
        inputNames: ["x", "w", "scales", "codebook", "idx", "meta"],
        outputNames: ["out"],
        source: VectorCodebookV2MetalSource.gatherQmv,
        header: VectorCodebookV2MetalSource.header,
        ensureRowContiguous: true
    )

    static let gatherQmm = MLXFast.metalKernel(
        name: VectorCodebookV2Dispatch.gatherQmmKernelName,
        inputNames: ["x", "w", "scales", "codebook", "idx", "meta"],
        outputNames: ["out"],
        source: VectorCodebookV2MetalSource.gatherQmm,
        header: VectorCodebookV2MetalSource.header,
        ensureRowContiguous: true
    )
}
