extension GGUFGlimmerFastMSL {
    static let q4KPairedDecodeSource = """
        const ulong N = ulong(gguf_g_meta(meta, 1u));
        const ulong K = ulong(gguf_g_meta(meta, 2u));
        const ulong blocks = K >> 8ul;
        if (N == 0ul || blocks == 0ul) return;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        static_assert(MR == 1 || MR == 2, "expected one or two tokens");
        constexpr uint rowsPerLane = (MR == 1) ? 4u : 2u;
        const ulong row = (ulong(threadgroup_position_in_grid.y) * 4ul + ulong(sg)) * ulong(rowsPerLane);
        if (row >= N) return;
        constexpr uint chunks = 4u / MR;
        constexpr uint perGroup = 8u / chunks;
        constexpr uint perBlock = 4u * perGroup;
        const uint group = (lane / perGroup) % 4u;
        const uint g0 = group * 2u;
        const uint offset = (lane % perGroup) * 4u * chunks;
        const ulong q_off = ulong(16u + group * 32u + offset);
        float acc[MR][rowsPerLane] = {};
        for (ulong block = ulong(lane / perBlock); block < blocks; block += ulong(32u / perBlock)) {
            const ulong col = block * 256ul + ulong(group * 64u + offset);
            float4 xl[MR][chunks], xh[MR][chunks];
            float lc[MR] = {}, hc[MR] = {};
            #pragma unroll
            for (uint t = 0u; t < MR; ++t) {
                #pragma unroll
                for (uint j = 0u; j < chunks; ++j) {
                    const ulong xp = ulong(t) * K + col + ulong(j) * 4ul;
                    const float4 lv = float4(float(x[xp]), float(x[xp + 1ul]), float(x[xp + 2ul]), float(x[xp + 3ul]));
                    const float4 hv = float4(float(x[xp + 32ul]), float(x[xp + 33ul]), float(x[xp + 34ul]), float(x[xp + 35ul]));
                    lc[t] += (lv.x + lv.y) + (lv.z + lv.w);
                    hc[t] += (hv.x + hv.y) + (hv.z + hv.w);
                    xl[t][j] = lv.xzyw * float4(1.0f, 1.0f, 1.0f / 256.0f, 1.0f / 256.0f);
                    xh[t][j] = hv.xzyw * float4(1.0f / 16.0f, 1.0f / 16.0f, 1.0f / 4096.0f, 1.0f / 4096.0f);
                }
            }
            #pragma unroll
            for (uint i = 0u; i < rowsPerLane; ++i) {
                const ulong n = min(row + ulong(i), N - 1ul);
                device const uchar* b = w + (n * blocks + block) * 144ul;
                const uchar4 h0 = uchar4(*(device const packed_uchar4*)b);
                const float d = float(as_type<half>(ushort(uint(h0.x) | (uint(h0.y) << 8u))));
                const float dm = float(as_type<half>(ushort(uint(h0.z) | (uint(h0.w) << 8u))));
                uint s0, s1, m0, m1;
                if (g0 < 4u) {
                    s0 = uint(b[4ul + ulong(g0)]) & 63u;
                    s1 = uint(b[5ul + ulong(g0)]) & 63u;
                    m0 = uint(b[8ul + ulong(g0)]) & 63u;
                    m1 = uint(b[9ul + ulong(g0)]) & 63u;
                } else {
                    const uint lo0 = uint(b[8ul + ulong(g0)]);
                    const uint lo1 = uint(b[9ul + ulong(g0)]);
                    s0 = (lo0 & 15u) | ((uint(b[ulong(g0)]) & 192u) >> 2u);
                    m0 = (lo0 >> 4u) | ((uint(b[4ul + ulong(g0)]) & 192u) >> 2u);
                    s1 = (lo1 & 15u) | ((uint(b[1ul + ulong(g0)]) & 192u) >> 2u);
                    m1 = (lo1 >> 4u) | ((uint(b[5ul + ulong(g0)]) & 192u) >> 2u);
                }
                const float ds0 = d * float(s0);
                const float ds1 = d * float(s1);
                const float dm0 = -dm * float(m0);
                const float dm1 = -dm * float(m1);
                float lo[MR] = {}, hi[MR] = {};
                #pragma unroll
                for (uint j = 0u; j < chunks; ++j) {
                    const uchar4 q = uchar4(*(device const packed_uchar4*)(b + q_off + ulong(j) * 4ul));
                    const ushort2 z = as_type<ushort2>(q);
                    const float4 low = float4(ushort4(z & ushort2(15u), z & ushort2(0xf00u)));
                    const float4 high = float4(ushort4(z & ushort2(240u), z & ushort2(0xf000u)));
                    #pragma unroll
                    for (uint t = 0u; t < MR; ++t) {
                        lo[t] += dot(low, xl[t][j]);
                        hi[t] += dot(high, xh[t][j]);
                    }
                }
                #pragma unroll
                for (uint t = 0u; t < MR; ++t) {
                    acc[t][i] = fma(ds0, lo[t], fma(ds1, hi[t], fma(dm0, lc[t], fma(dm1, hc[t], acc[t][i]))));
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
