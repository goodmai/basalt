enum ClusteredOutputHeadMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        template <typename P>
        inline float clh_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline int clh_load_i(P ptr, ulong idx) {
            return int(ptr[idx]);
        }

        inline float4 clh_load_f4(const device bfloat* ptr, ulong idx) {
            const ushort4 raw = *(const device packed_ushort4*)(ptr + idx);
            return float4(
                as_type<float>(uint(raw.x) << 16),
                as_type<float>(uint(raw.y) << 16),
                as_type<float>(uint(raw.z) << 16),
                as_type<float>(uint(raw.w) << 16)
            );
        }

        inline float4 clh_load_f4(const device half* ptr, ulong idx) {
            return float4(*(const device packed_half4*)(ptr + idx));
        }

        inline float4 clh_load_f4(const device float* ptr, ulong idx) {
            return float4(*(const device packed_float4*)(ptr + idx));
        }

        template <typename P>
        inline float4 clh_load_f4(P ptr, ulong idx) {
            return float4(
                float(ptr[idx]),
                float(ptr[idx + 1]),
                float(ptr[idx + 2]),
                float(ptr[idx + 3])
            );
        }

        inline uint4 clh_load_u4(const device uint32_t* ptr, ulong idx) {
            const uint4 v = *(const device packed_uint4*)(ptr + idx);
            return v;
        }

        template <typename P>
        inline uint4 clh_load_u4(P ptr, ulong idx) {
            return uint4(
                uint32_t(ptr[idx]),
                uint32_t(ptr[idx + 1]),
                uint32_t(ptr[idx + 2]),
                uint32_t(ptr[idx + 3])
            );
        }

        inline float clh_dot8_q4(uint32_t word, threadgroup const float* xp, thread float& xsum) {
            const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            xsum += ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            float acc = float(word & 0xFu) * x0;
            acc = fma(float((word >> 4) & 0xFu), x1, acc);
            acc = fma(float((word >> 8) & 0xFu), x2, acc);
            acc = fma(float((word >> 12) & 0xFu), x3, acc);
            acc = fma(float((word >> 16) & 0xFu), x4, acc);
            acc = fma(float((word >> 20) & 0xFu), x5, acc);
            acc = fma(float((word >> 24) & 0xFu), x6, acc);
            acc = fma(float((word >> 28) & 0xFu), x7, acc);
            return acc;
        }

        inline float clh_dot32_q4_u4(uint4 packed, threadgroup const float* xp, float sc, float bi) {
            float xsum = 0.0f;
            float dot = clh_dot8_q4(packed.x, xp, xsum)
                      + clh_dot8_q4(packed.y, xp + 8, xsum)
                      + clh_dot8_q4(packed.z, xp + 16, xsum)
                      + clh_dot8_q4(packed.w, xp + 24, xsum);
            return fma(dot, sc, xsum * bi);
        }

        inline float clh_dot4_q8(uint32_t word, threadgroup const float* xp, thread float& xsum) {
            const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            xsum += (x0 + x1) + (x2 + x3);
            float acc = float(word & 0xFFu) * x0;
            acc = fma(float((word >> 8) & 0xFFu), x1, acc);
            acc = fma(float((word >> 16) & 0xFFu), x2, acc);
            acc = fma(float((word >> 24) & 0xFFu), x3, acc);
            return acc;
        }

        inline float clh_dot16_q8_u4(uint4 packed, threadgroup const float* xp, float sc, float bi) {
            float xsum = 0.0f;
            float dot = clh_dot4_q8(packed.x, xp, xsum)
                      + clh_dot4_q8(packed.y, xp + 4, xsum)
                      + clh_dot4_q8(packed.z, xp + 8, xsum)
                      + clh_dot4_q8(packed.w, xp + 12, xsum);
            return fma(dot, sc, xsum * bi);
        }
        """

    static let quantizedSource = """
        constexpr int SIMD_W = 32;
        constexpr int SG_COUNT = 4;
        constexpr int THREADS = SIMD_W * SG_COUNT;
        constexpr int ROWS_PER_SG = 2;
        constexpr int ROWS_PER_TG = SG_COUNT * ROWS_PER_SG;
        constexpr int ELEMS_PER_LANE = (B == 4) ? 32 : 16;
        constexpr int STRIDE = ELEMS_PER_LANE + 1;
        constexpr int TILE_K = SIMD_W * ELEMS_PER_LANE;

        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * SIMD_W + lane;
        const int row_base = int(threadgroup_position_in_grid.y) * ROWS_PER_TG;

        const int K = int(x_shape[0]);
        const int N = int(token_ids_shape[0]);
        const int V = int(weight_shape[0]);
        const int KW = int(weight_shape[1]);
        const int KG = int(scales_shape[1]);

        const int row0 = row_base + sg * ROWS_PER_SG;
        const int row1 = row0 + 1;
        const int tok0 = (row0 < N) ? clh_load_i(token_ids, ulong(row0)) : -1;
        const int tok1 = (row1 < N) ? clh_load_i(token_ids, ulong(row1)) : -1;
        const bool valid0 = (row0 < N) && (tok0 >= 0) && (tok0 < V);
        const bool valid1 = (row1 < N) && (tok1 >= 0) && (tok1 < V);

        const ulong w_base0 = valid0 ? (ulong(tok0) * ulong(KW)) : ulong(0);
        const ulong w_base1 = valid1 ? (ulong(tok1) * ulong(KW)) : ulong(0);
        const ulong g_base0 = valid0 ? (ulong(tok0) * ulong(KG)) : ulong(0);
        const ulong g_base1 = valid1 ? (ulong(tok1) * ulong(KG)) : ulong(0);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        threadgroup float x_tile[SIMD_W * STRIDE];

        for (int k_base = 0; k_base < K; k_base += TILE_K) {
            const int tile_len = min(TILE_K, K - k_base);
            for (int t = tid; t < tile_len; t += THREADS) {
                const int chunk = (B == 4) ? (t >> 5) : (t >> 4);
                const int elem = (B == 4) ? (t & 31) : (t & 15);
                x_tile[chunk * STRIDE + elem] = clh_load_f(x, ulong(k_base + t));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int k_local = lane * ELEMS_PER_LANE;
            if (k_local < tile_len) {
                const int k_global = k_base + k_local;
                const ulong g_off = ulong(k_global / G);
                const ulong w_off = (B == 4) ? ulong(k_global >> 3) : ulong(k_global >> 2);
                threadgroup const float* xp = x_tile + lane * STRIDE;
                if (valid0) {
                    const float sc = clh_load_f(scales, g_base0 + g_off);
                    const float bi = clh_load_f(biases, g_base0 + g_off);
                    const uint4 w4 = clh_load_u4(weight, w_base0 + w_off);
                    acc0 += (B == 4) ? clh_dot32_q4_u4(w4, xp, sc, bi) : clh_dot16_q8_u4(w4, xp, sc, bi);
                }
                if (valid1) {
                    const float sc = clh_load_f(scales, g_base1 + g_off);
                    const float bi = clh_load_f(biases, g_base1 + g_off);
                    const uint4 w4 = clh_load_u4(weight, w_base1 + w_off);
                    acc1 += (B == 4) ? clh_dot32_q4_u4(w4, xp, sc, bi) : clh_dot16_q8_u4(w4, xp, sc, bi);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float sum0 = simd_sum(acc0);
        const float sum1 = simd_sum(acc1);
        const float gscale = clh_load_f(params, ulong(0));
        if (lane == 0) {
            if (row0 < N) {
                out[ulong(row0)] = static_cast<T>(valid0 ? (sum0 * gscale) : -INFINITY);
            }
            if (row1 < N) {
                out[ulong(row1)] = static_cast<T>(valid1 ? (sum1 * gscale) : -INFINITY);
            }
        }
        """

    static let denseSource = """
        constexpr int SIMD_W = 32;
        constexpr int SG_COUNT = 4;
        constexpr int THREADS = SIMD_W * SG_COUNT;
        constexpr int ROWS_PER_SG = 2;
        constexpr int ROWS_PER_TG = SG_COUNT * ROWS_PER_SG;
        constexpr int TILE_K = 256;

        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int tid = sg * SIMD_W + lane;
        const int row_base = int(threadgroup_position_in_grid.y) * ROWS_PER_TG;

        const int K = int(x_shape[0]);
        const int N = int(token_ids_shape[0]);
        const int V = int(weight_shape[0]);

        const int row0 = row_base + sg * ROWS_PER_SG;
        const int row1 = row0 + 1;
        const int tok0 = (row0 < N) ? clh_load_i(token_ids, ulong(row0)) : -1;
        const int tok1 = (row1 < N) ? clh_load_i(token_ids, ulong(row1)) : -1;
        const bool valid0 = (row0 < N) && (tok0 >= 0) && (tok0 < V);
        const bool valid1 = (row1 < N) && (tok1 >= 0) && (tok1 < V);

        const ulong r_base0 = valid0 ? (ulong(tok0) * ulong(K)) : ulong(0);
        const ulong r_base1 = valid1 ? (ulong(tok1) * ulong(K)) : ulong(0);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        threadgroup float x_tile[TILE_K];

        for (int k_base = 0; k_base < K; k_base += TILE_K) {
            const int tile_len = min(TILE_K, K - k_base);
            for (int t = tid; t < tile_len; t += THREADS) {
                x_tile[t] = clh_load_f(x, ulong(k_base + t));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int vec_len = tile_len & ~3;
            if (valid0) {
                for (int t = lane * 4; t < vec_len; t += SIMD_W * 4) {
                    const float4 w = clh_load_f4(weight, r_base0 + ulong(k_base + t));
                    acc0 = fma(w.x, x_tile[t], acc0);
                    acc0 = fma(w.y, x_tile[t + 1], acc0);
                    acc0 = fma(w.z, x_tile[t + 2], acc0);
                    acc0 = fma(w.w, x_tile[t + 3], acc0);
                }
                for (int t = vec_len + lane; t < tile_len; t += SIMD_W) {
                    acc0 = fma(clh_load_f(weight, r_base0 + ulong(k_base + t)), x_tile[t], acc0);
                }
            }
            if (valid1) {
                for (int t = lane * 4; t < vec_len; t += SIMD_W * 4) {
                    const float4 w = clh_load_f4(weight, r_base1 + ulong(k_base + t));
                    acc1 = fma(w.x, x_tile[t], acc1);
                    acc1 = fma(w.y, x_tile[t + 1], acc1);
                    acc1 = fma(w.z, x_tile[t + 2], acc1);
                    acc1 = fma(w.w, x_tile[t + 3], acc1);
                }
                for (int t = vec_len + lane; t < tile_len; t += SIMD_W) {
                    acc1 = fma(clh_load_f(weight, r_base1 + ulong(k_base + t)), x_tile[t], acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float sum0 = simd_sum(acc0);
        const float sum1 = simd_sum(acc1);
        const float gscale = clh_load_f(params, ulong(0));
        if (lane == 0) {
            if (row0 < N) {
                out[ulong(row0)] = static_cast<T>(valid0 ? (sum0 * gscale) : -INFINITY);
            }
            if (row1 < N) {
                out[ulong(row1)] = static_cast<T>(valid1 ? (sum1 * gscale) : -INFINITY);
            }
        }
        """

    static let expandSlotTokensSource = """
        constexpr int THREADS = 128;
        constexpr int MAX_PROBES = 256;

        const int tid = int(thread_position_in_threadgroup.x);
        const int M = int(top_order_shape[0]);
        const int C = int(cluster_first_slot_shape[0]);
        const int S = int(slot_tokens_shape[0]);
        const int W = int(slot_tokens_shape[1]);
        const int count = min(MAX_PROBES, max(0, clh_load_i(params, ulong(0))));

        threadgroup int picked[MAX_PROBES];
        if (tid == 0) {
            int written = 0;
            for (int i = 0; i < M && written < count; i++) {
                const int c = clh_load_i(top_order, ulong(i));
                if (c >= 0 && c < C) {
                    const int first = clh_load_i(cluster_first_slot, ulong(c));
                    const int len = clh_load_i(cluster_slots, ulong(c));
                    for (int r = 0; r < len && written < count; r++) {
                        picked[written++] = first + r;
                    }
                }
            }
            while (written < count) {
                picked[written++] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int total = count * W;
        for (int idx = tid; idx < total; idx += THREADS) {
            const int s_pos = idx / W;
            const int w_pos = idx - s_pos * W;
            const int slot = picked[s_pos];
            const int tok = (slot >= 0 && slot < S)
                ? clh_load_i(slot_tokens, ulong(slot) * ulong(W) + ulong(w_pos))
                : -1;
            out_tokens[ulong(idx)] = tok;
        }
        """
}
