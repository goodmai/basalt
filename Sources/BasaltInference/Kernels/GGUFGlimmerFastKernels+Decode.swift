extension GGUFGlimmerFastMSL {
    static let q4KPairedDecodeSource = """
        const ulong N = ulong(gguf_g_meta(meta, 1u));
        const ulong K = ulong(gguf_g_meta(meta, 2u));
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        constexpr uint rowsPerLane = 2u;
        const ulong row = (ulong(threadgroup_position_in_grid.y) * 4ul + ulong(sg)) * ulong(rowsPerLane);
        if (row >= N) return;
        static_assert(MR == 1 || MR == 2, "expected one or two tokens");
        constexpr uint chunks = 4u / MR;
        constexpr uint perGroup = 8u / chunks;
        constexpr uint perBlock = 4u * perGroup;
        const uint group = (lane / perGroup) % 4u;
        const uint offset = (lane % perGroup) * 4u * chunks;
        const ulong blocks = K / 256ul;
        float acc[MR][rowsPerLane] = {};
        for (ulong block = lane / perBlock; block < blocks; block += 32u / perBlock) {
            const ulong col = block * 256ul + ulong(group * 64u + offset);
            float4 xl[MR][chunks], xh[MR][chunks];
            float lc[MR] = {}, hc[MR] = {};
            #pragma unroll
            for (uint t = 0u; t < MR; ++t) {
                #pragma unroll
                for (uint j = 0u; j < chunks; ++j) {
                    const ulong xp = ulong(t) * K + col + j * 4u;
                    xl[t][j] = float4(x[xp], x[xp+1ul], x[xp+2ul], x[xp+3ul]);
                    xh[t][j] = float4(x[xp+32ul], x[xp+33ul], x[xp+34ul], x[xp+35ul]);
                    lc[t] += dot(xl[t][j], float4(1.0f));
                    hc[t] += dot(xh[t][j], float4(1.0f));
                    xl[t][j] *= float4(1.0f, 1.0f/256.0f, 1.0f, 1.0f/256.0f);
                    xh[t][j] *= float4(1.0f/16.0f, 1.0f/4096.0f, 1.0f/16.0f, 1.0f/4096.0f);
                }
            }
            #pragma unroll
            for (uint i = 0u; i < rowsPerLane; ++i) {
                const ulong n = min(row + ulong(i), N - 1ul);
                device const uchar* b = w + (n * blocks + block) * 144ul;
                const float d = gguf_g_h16(b, 0ul);
                const float dm = gguf_g_h16(b, 2ul);
                uint s0, s1, m0, m1;
                gguf_g_q4k_scale_min(b, group * 2u, s0, m0);
                gguf_g_q4k_scale_min(b, group * 2u + 1u, s1, m1);
                float lo[MR] = {}, hi[MR] = {};
                #pragma unroll
                for (uint j = 0u; j < chunks; ++j) {
                    const uchar4 q = uchar4(*(device const packed_uchar4*)(b + 16u + group * 32u + offset + 4u * j));
                    const ushort2 z = as_type<ushort2>(q);
                    const float4 low = float4(ushort4(z & ushort2(15u), z & ushort2(0xf00u)));
                    const float4 high = float4(ushort4(z & ushort2(240u), z & ushort2(0xf000u)));
                    #pragma unroll
                    for (uint t = 0u; t < MR; ++t) {
                        lo[t] += dot(low, xl[t][j].xzyw);
                        hi[t] += dot(high, xh[t][j].xzyw);
                    }
                }
                #pragma unroll
                for (uint t = 0u; t < MR; ++t) {
                    acc[t][i] += d * (float(s0) * lo[t] + float(s1) * hi[t])
                        - dm * (float(m0) * lc[t] + float(m1) * hc[t]);
                }
            }
        }
        for (uint t = 0u; t < MR; ++t) {
            for (uint i = 0u; i < rowsPerLane; ++i) {
                const float s = simd_sum(acc[t][i]);
                if (lane == 0u && row + i < N) out[ulong(t) * N + row + i] = T(s);
            }
        }
        """
}
