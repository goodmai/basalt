extension GGUFGlimmerFastMSL {
    static let q4KRegisterSource = """
        const ulong M = ulong(gguf_g_meta(meta, 0u));
        const ulong N = ulong(gguf_g_meta(meta, 1u));
        const ulong K = ulong(gguf_g_meta(meta, 2u));
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong row = (ulong(threadgroup_position_in_grid.y) * 4ul + ulong(sg)) * ulong(NR);
        if (row >= N) return;
        const uint group = (lane >> 3u) * 2u;
        const uint offset = (lane & 7u) * 4u;
        const ulong blocks = K / 256ul;
        float acc[MR][NR] = {};
        for (ulong block = 0ul; block < blocks; ++block) {
            const ulong col = block * 256ul + ulong(group * 32u + offset);
            float4 xl[MR], xh[MR];
            for (uint t = 0u; t < MR; ++t) {
                const ulong xp = min(ulong(t), M - 1ul) * K + col;
                xl[t] = float4(x[xp], x[xp+1ul], x[xp+2ul], x[xp+3ul]);
                xh[t] = float4(x[xp+32ul], x[xp+33ul], x[xp+34ul], x[xp+35ul]);
            }
            for (uint i = 0u; i < NR; ++i) {
                const ulong n = min(row + ulong(i), N - 1ul);
                device const uchar* b = w + (n * blocks + block) * 144ul;
                const float d = gguf_g_h16(b, 0ul);
                const float dm = gguf_g_h16(b, 2ul);
                uint s0, s1, m0, m1;
                gguf_g_q4k_scale_min(b, group, s0, m0);
                gguf_g_q4k_scale_min(b, group+1u, s1, m1);
                const uchar4 q = uchar4(*(device const packed_uchar4*)(b + 16u + group * 16u + offset));
                const float4 wl = fma(float4(d * float(s0)), float4(q & uchar(15)), float4(-dm * float(m0)));
                const float4 wh = fma(float4(d * float(s1)), float4(q >> uchar(4)), float4(-dm * float(m1)));
                for (uint t = 0u; t < MR; ++t) {
                    acc[t][i] += dot(wl, xl[t]) + dot(wh, xh[t]);
                }
            }
        }
        for (uint t = 0u; t < MR; ++t) {
            for (uint i = 0u; i < NR; ++i) {
                const float s = simd_sum(acc[t][i]);
                if (lane == 0u && t < M && row + i < N) out[ulong(t) * N + row + i] = T(s);
            }
        }
        """

    static let q4KMatrixSource = """
        const ulong M = ulong(gguf_g_meta(meta, 0u));
        const ulong N = ulong(gguf_g_meta(meta, 1u));
        const ulong K = ulong(gguf_g_meta(meta, 2u));
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const ulong rb = ulong(threadgroup_position_in_grid.x) * 32ul;
        const uint wr = tid >> 2u;
        const uint chunk = (tid & 3u) * 8u;
        const ulong n = min(rb + wr, N - 1ul);
        const ulong nb = n * (K >> 8u);
        constexpr uint S = 68u;
        threadgroup float xs[MR * S], ws[32u * S], ys[MR * 32u];
        static_assert(sizeof(xs) + sizeof(ws) + sizeof(ys) <= 32768, "TG > 32KB");
        simdgroup_float8x8 acc[MR/8];
        for (uint t = 0u; t < MR/8; ++t) {
            acc[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        for (ulong k0 = 0ul; k0 < K; k0 += 64ul) {
            const uint group = uint(k0 >> 5u) & 7u;
            device const uchar* b = w + (nb + (k0 >> 8u)) * 144ul;
            const float d = gguf_g_h16(b, 0ul);
            const float dm = gguf_g_h16(b, 2ul);
            uint s0, s1, m0, m1;
            gguf_g_q4k_scale_min(b, group, s0, m0);
            gguf_g_q4k_scale_min(b, group+1u, s1, m1);
            for (uint j = 0u; j < 8u; j += 4u) {
                const uchar4 q = uchar4(*(device const packed_uchar4*)(b + 16u + group * 16u + chunk + j));
                const float4 wl = fma(float4(d * float(s0)), float4(q & uchar(15)), float4(-dm * float(m0)));
                const float4 wh = fma(float4(d * float(s1)), float4(q >> uchar(4)), float4(-dm * float(m1)));
                for (uint i = 0u; i < 4u; ++i) {
                    ws[wr * S + chunk + j + i] = wl[i];
                    ws[wr * S + chunk + j + i + 32u] = wh[i];
                }
            }
            const uint xr = tid >> 3u;
            const uint xo = (tid & 7u) * 8u;
            if (xr < MR) {
                const ulong xp = min(ulong(xr), M - 1ul) * K + k0 + xo;
                for (uint i = 0u; i < 8u; ++i) {
                    xs[xr * S + xo + i] = float(x[xp + i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_float8x8 bv;
                simdgroup_load(bv, ws + sg * 8u * S + ks, ulong(S), ulong2(0ul, 0ul), true);
                for (uint t = 0u; t < MR/8; ++t) {
                    simdgroup_float8x8 av;
                    simdgroup_load(av, xs + t * 8u * S + ks, ulong(S), ulong2(0ul, 0ul), false);
                    simdgroup_multiply_accumulate(acc[t], av, bv, acc[t]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint t = 0u; t < MR/8; ++t) {
            simdgroup_store(acc[t], ys + t * 8u * 32u + sg * 8u, 32ul);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < MR * 32u; i += 128u) {
            const ulong y = ulong(i >> 5u);
            const ulong col = rb + ulong(i & 31u);
            if (y < M && col < N) out[y * N + col] = T(ys[i]);
        }
        """
}
