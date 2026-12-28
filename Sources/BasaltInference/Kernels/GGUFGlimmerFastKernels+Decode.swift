extension GGUFGlimmerFastMSL {
    static let q4KPairedDecodeSource = """
        const ulong N = ulong(gguf_g_meta(meta, 1u));
        const ulong K = ulong(gguf_g_meta(meta, 2u));
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        constexpr uint rowsPerLane = 2u;
        const ulong row = (ulong(threadgroup_position_in_grid.y) * 4ul + ulong(sg)) * ulong(rowsPerLane);
        if (row >= N) return;
        constexpr uint chunks = 4u;
        constexpr uint perGroup = 8u / chunks;
        constexpr uint perBlock = 4u * perGroup;
        const uint group = (lane / perGroup) % 4u;
        const uint offset = (lane % perGroup) * 4u * chunks;
        const ulong blocks = K / 256ul;
        float acc[rowsPerLane] = {};
        for (ulong block = lane / perBlock; block < blocks; block += 32u / perBlock) {
            const ulong col = block * 256ul + ulong(group * 64u + offset);
            float4 xl[chunks], xh[chunks];
            float lc = 0.0f, hc = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < chunks; ++j) {
                const ulong xp = col + j * 4u;
                xl[j] = float4(x[xp], x[xp+1ul], x[xp+2ul], x[xp+3ul]);
                xh[j] = float4(x[xp+32ul], x[xp+33ul], x[xp+34ul], x[xp+35ul]);
                lc += dot(xl[j], float4(1.0f));
                hc += dot(xh[j], float4(1.0f));
                xl[j] *= float4(1.0f, 1.0f/256.0f, 1.0f, 1.0f/256.0f);
                xh[j] *= float4(1.0f/16.0f, 1.0f/4096.0f, 1.0f/16.0f, 1.0f/4096.0f);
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
                float lo = 0.0f, hi = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < chunks; ++j) {
                    const uchar4 q = uchar4(*(device const packed_uchar4*)(b + 16u + group * 32u + offset + 4u * j));
                    const ushort2 z = as_type<ushort2>(q);
                    lo += dot(float4(ushort4(z & ushort2(15u), z & ushort2(0xf00u))), xl[j].xzyw);
                    hi += dot(float4(ushort4(z & ushort2(240u), z & ushort2(0xf000u))), xh[j].xzyw);
                }
                acc[i] += d * (float(s0) * lo + float(s1) * hi) - dm * (float(m0) * lc + float(m1) * hc);
            }
        }
        for (uint i = 0u; i < rowsPerLane; ++i) {
            const float s = simd_sum(acc[i]);
            if (lane == 0u && row + i < N) out[row + i] = T(s);
        }
        """
}
