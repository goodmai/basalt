import MLX

enum Int8ActivationPrefillMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        template <typename P>
        inline float oqa8_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline int oqa8_load_i(P ptr, ulong idx) {
            return int(ptr[idx]);
        }

        template <typename P>
        inline int8_t oqa8_load_i8(P ptr, ulong idx) {
            return int8_t(ptr[idx]);
        }

        template <typename P>
        inline uint32_t oqa8_load_u32(P ptr, ulong idx) {
            return uint32_t(ptr[idx]);
        }

        inline bool oqa8_is_nan(float x) {
            const uint bits = as_type<uint>(x);
            return ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u);
        }
        """

    static let quantizeSource = """
        constexpr int THREADS = 256;
        constexpr int SIMDGROUPS = 8;

        const ulong row = ulong(threadgroup_position_in_grid.y);
        const int tid = int(thread_position_in_threadgroup.x);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int K = oqa8_load_i(dims, 0ul);
        const ulong row_base = row * ulong(K);

        float local_max = 0.0f;
        for (ulong col = ulong(tid); col < ulong(K); col += ulong(THREADS)) {
            const float v = oqa8_load_f(x, row_base + col);
            if (!oqa8_is_nan(v)) {
                const float a = fabs(clamp(v, -65504.0f, 65504.0f));
                local_max = max(local_max, a);
            }
        }

        const float sg_max = simd_max(local_max);
        threadgroup float tg_max[SIMDGROUPS];
        if (lane == 0) { tg_max[sg] = sg_max; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float m = 0.0f;
            for (int s = 0; s < SIMDGROUPS; ++s) { m = max(m, tg_max[s]); }
            tg_max[0] = (m > 0.0f) ? (m / 127.0f) : 0.0f;
            act_scales[row] = tg_max[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sc = tg_max[0];
        for (ulong col = ulong(tid); col < ulong(K); col += ulong(THREADS)) {
            if (sc > 0.0f) {
                const float v = oqa8_load_f(x, row_base + col);
                const float safe_v = oqa8_is_nan(v) ? 0.0f : clamp(v, -65504.0f, 65504.0f);
                const float scaled = clamp(rint(safe_v / sc), -127.0f, 127.0f);
                q_out[row_base + col] = static_cast<int8_t>(int(scaled));
            } else {
                q_out[row_base + col] = static_cast<int8_t>(0);
            }
        }
        """

    static let denseMatmulSource = """
        constexpr int SIMD_W = 32;
        constexpr int SG_COUNT = 4;
        constexpr int THREADS = SIMD_W * SG_COUNT;
        constexpr int TILE_K = 64;

        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * SIMD_W + lane;

        const ulong row = ulong(threadgroup_position_in_grid.x);
        const int col_base = int(threadgroup_position_in_grid.y) * SG_COUNT;
        const int col = col_base + sg;

        const int K = oqa8_load_i(dims, 0ul);
        const int N = oqa8_load_i(dims, 1ul);
        const ulong k_u = ulong(K);
        const ulong n_u = ulong(N);

        threadgroup float qx_tile[TILE_K + 1];
        float acc = 0.0f;

        for (int k_base = 0; k_base < K; k_base += TILE_K) {
            const int tile_len = min(TILE_K, K - k_base);
            if (tid < tile_len) {
                qx_tile[tid] = float(oqa8_load_i8(qx, row * k_u + ulong(k_base + tid)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (col < N) {
                const ulong w_row = ulong(col) * k_u + ulong(k_base);
                for (int k_local = lane; k_local < tile_len; k_local += SIMD_W) {
                    acc = fma(qx_tile[k_local], oqa8_load_f(w, w_row + ulong(k_local)), acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float total = simd_sum(acc);
        if (lane == 0 && col < N) {
            const float sc = oqa8_load_f(act_scales, row);
            out[row * n_u + ulong(col)] = static_cast<T>(total * sc);
        }
        """

    static let quantizedMatmulSource = """
        constexpr int SIMD_W = 32;
        constexpr int SG_COUNT = 4;
        constexpr int THREADS = SIMD_W * SG_COUNT;
        constexpr int TILE_K = 256;
        constexpr int PACK = 32 / B;

        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * SIMD_W + lane;

        const ulong row = ulong(threadgroup_position_in_grid.x);
        const int col = int(threadgroup_position_in_grid.y) * SG_COUNT + sg;

        const int K = oqa8_load_i(dims, 0ul);
        const int N = oqa8_load_i(dims, 1ul);
        const ulong k_u = ulong(K);
        const ulong n_u = ulong(N);
        const ulong kg_u = ulong(K / G);
        const ulong kw_u = ulong(K / PACK);

        threadgroup float qx_tile[TILE_K + 1];
        float acc = 0.0f;

        for (int k_base = 0; k_base < K; k_base += TILE_K) {
            const int tile_len = min(TILE_K, K - k_base);
            for (int t = tid; t < tile_len; t += THREADS) {
                qx_tile[t] = float(oqa8_load_i8(qx, row * k_u + ulong(k_base + t)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int k_local = lane * 8;
            if (k_local < tile_len && col < N) {
                const int k_global = k_base + k_local;
                const ulong col_u = ulong(col);
                const ulong sb_off = col_u * kg_u + ulong(k_global / G);
                const float sc = oqa8_load_f(scales, sb_off);
                const float bi = oqa8_load_f(biases, sb_off);
                float dot = 0.0f;
                if (B == 4) {
                    const uint32_t word = oqa8_load_u32(w, col_u * kw_u + ulong(k_global / 8));
                    for (int j = 0; j < 8; ++j) {
                        const float wv = fma(sc, float((word >> uint(4 * j)) & 0xFu), bi);
                        dot = fma(wv, qx_tile[k_local + j], dot);
                    }
                } else {
                    const ulong w_off = col_u * kw_u + ulong(k_global / 4);
                    const uint32_t w0 = oqa8_load_u32(w, w_off);
                    const uint32_t w1 = oqa8_load_u32(w, w_off + 1ul);
                    for (int j = 0; j < 4; ++j) {
                        dot = fma(fma(sc, float((w0 >> uint(8 * j)) & 0xFFu), bi), qx_tile[k_local + j], dot);
                        dot = fma(fma(sc, float((w1 >> uint(8 * j)) & 0xFFu), bi), qx_tile[k_local + j + 4], dot);
                    }
                }
                acc += dot;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float total = simd_sum(acc);
        if (lane == 0 && col < N) {
            const float asc = oqa8_load_f(act_scales, row);
            out[row * n_u + ulong(col)] = static_cast<T>(total * asc);
        }
        """
}
