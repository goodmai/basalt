import MLX

enum VerifyGemmMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        template <typename P>
        inline float vg_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline uint32_t vg_load_u32(P ptr, ulong idx) {
            return uint32_t(ptr[idx]);
        }

        template <typename P>
        inline int vg_load_i(P ptr, ulong idx) {
            return int(ptr[idx]);
        }
        """

    static let quantizedSource = """
        constexpr int SIMD_W = 32;
        constexpr int SG_COUNT = 4;
        constexpr int THREADS = SIMD_W * SG_COUNT;
        constexpr int COLS_PER_SG = 2;
        constexpr int COLS_PER_TG = SG_COUNT * COLS_PER_SG;
        constexpr int TILE_K = 256;
        constexpr int TILE_STRIDE = TILE_K + 1;
        constexpr int PACK = 32 / B;

        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * SIMD_W + lane;
        const int col_base = int(threadgroup_position_in_grid.y) * COLS_PER_TG;

        const int K = vg_load_i(dims, 0ul);
        const int N = vg_load_i(dims, 1ul);
        const ulong k_u = ulong(K);
        const ulong n_u = ulong(N);
        const ulong kg_u = ulong(K / G);
        const ulong kw_u = ulong(K / PACK);

        float acc0[M];
        float acc1[M];
        for (int m = 0; m < M; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        threadgroup float x_tile[M * TILE_STRIDE];

        for (int k_base = 0; k_base < K; k_base += TILE_K) {
            const int tile_len = min(TILE_K, K - k_base);
            for (int t = tid; t < tile_len; t += THREADS) {
                const ulong kg = ulong(k_base + t);
                for (int m = 0; m < M; ++m) {
                    x_tile[m * TILE_STRIDE + t] = vg_load_f(x, ulong(m) * k_u + kg);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int k_local = lane * 8;
            if (k_local < tile_len) {
                const int k_global = k_base + k_local;
                const ulong g_idx = ulong(k_global / G);
                for (int r = 0; r < COLS_PER_SG; ++r) {
                    const int col = col_base + sg * COLS_PER_SG + r;
                    if (col < N) {
                        const ulong col_u = ulong(col);
                        const ulong sb_off = col_u * kg_u + g_idx;
                        const float sc = vg_load_f(scales, sb_off);
                        const float bi = vg_load_f(biases, sb_off);
                        float w_deq[8];
                        if (B == 4) {
                            const uint32_t word = vg_load_u32(w, col_u * kw_u + ulong(k_global / 8));
                            for (int j = 0; j < 8; ++j) {
                                w_deq[j] = fma(sc, float((word >> uint(4 * j)) & 0xFu), bi);
                            }
                        } else {
                            const ulong w_off = col_u * kw_u + ulong(k_global / 4);
                            const uint32_t w0 = vg_load_u32(w, w_off);
                            const uint32_t w1 = vg_load_u32(w, w_off + 1ul);
                            for (int j = 0; j < 4; ++j) {
                                w_deq[j] = fma(sc, float((w0 >> uint(8 * j)) & 0xFFu), bi);
                                w_deq[j + 4] = fma(sc, float((w1 >> uint(8 * j)) & 0xFFu), bi);
                            }
                        }
                        for (int m = 0; m < M; ++m) {
                            float dot = 0.0f;
                            const int x_base = m * TILE_STRIDE + k_local;
                            for (int j = 0; j < 8; ++j) {
                                dot = fma(w_deq[j], x_tile[x_base + j], dot);
                            }
                            if (r == 0) { acc0[m] += dot; } else { acc1[m] += dot; }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int col0 = col_base + sg * COLS_PER_SG;
        const int col1 = col0 + 1;
        for (int m = 0; m < M; ++m) {
            const float sum0 = simd_sum(acc0[m]);
            const float sum1 = simd_sum(acc1[m]);
            if (lane == 0) {
                const ulong row_off = ulong(m) * n_u;
                if (col0 < N) { out[row_off + ulong(col0)] = static_cast<T>(sum0); }
                if (col1 < N) { out[row_off + ulong(col1)] = static_cast<T>(sum1); }
            }
        }
        """

    static let denseSource = """
        constexpr int SIMD_W = 32;
        constexpr int SG_COUNT = 4;
        constexpr int THREADS = SIMD_W * SG_COUNT;
        constexpr int COLS_PER_SG = 2;
        constexpr int COLS_PER_TG = SG_COUNT * COLS_PER_SG;
        constexpr int TILE_K = 64;
        constexpr int TILE_STRIDE = TILE_K + 1;

        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * SIMD_W + lane;
        const int col_base = int(threadgroup_position_in_grid.y) * COLS_PER_TG;

        const int K = vg_load_i(dims, 0ul);
        const int N = vg_load_i(dims, 1ul);
        const ulong k_u = ulong(K);
        const ulong n_u = ulong(N);

        float acc0[M];
        float acc1[M];
        for (int m = 0; m < M; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        threadgroup float x_tile[M * TILE_STRIDE];

        for (int k_base = 0; k_base < K; k_base += TILE_K) {
            const int tile_len = min(TILE_K, K - k_base);
            for (int t = tid; t < tile_len; t += THREADS) {
                const ulong kg = ulong(k_base + t);
                for (int m = 0; m < M; ++m) {
                    x_tile[m * TILE_STRIDE + t] = vg_load_f(x, ulong(m) * k_u + kg);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int step = 0; step < 2; ++step) {
                const int k_local = lane + step * SIMD_W;
                if (k_local < tile_len) {
                    const ulong kg = ulong(k_base + k_local);
                    for (int r = 0; r < COLS_PER_SG; ++r) {
                        const int col = col_base + sg * COLS_PER_SG + r;
                        if (col < N) {
                            const float wv = vg_load_f(w, ulong(col) * k_u + kg);
                            for (int m = 0; m < M; ++m) {
                                const float xv = x_tile[m * TILE_STRIDE + k_local];
                                if (r == 0) {
                                    acc0[m] = fma(wv, xv, acc0[m]);
                                } else {
                                    acc1[m] = fma(wv, xv, acc1[m]);
                                }
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int col0 = col_base + sg * COLS_PER_SG;
        const int col1 = col0 + 1;
        for (int m = 0; m < M; ++m) {
            const float sum0 = simd_sum(acc0[m]);
            const float sum1 = simd_sum(acc1[m]);
            if (lane == 0) {
                const ulong row_off = ulong(m) * n_u;
                if (col0 < N) { out[row_off + ulong(col0)] = static_cast<T>(sum0); }
                if (col1 < N) { out[row_off + ulong(col1)] = static_cast<T>(sum1); }
            }
        }
        """
}
