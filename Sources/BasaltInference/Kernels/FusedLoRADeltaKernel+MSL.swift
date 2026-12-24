enum FusedLoRADeltaMSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>

        template <typename P>
        inline float fld_load_f(P ptr, uint64_t idx) {
            return float(ptr[idx]);
        }
        """

    static let source = """
        constexpr int THREADS = 256;
        constexpr int SIMDGROUPS = 8;
        constexpr int PARTIAL_STRIDE = TILE_R + 1;

        const uint64_t b = uint64_t(threadgroup_position_in_grid.z);
        const uint64_t o_base = uint64_t(threadgroup_position_in_grid.y) * uint64_t(THREADS);
        const int tid = int(thread_position_in_threadgroup.x);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);

        const int K = int(lora_a_shape[0]);
        const int R = int(lora_a_shape[1]);
        const int O = int(lora_b_shape[1]);
        const uint64_t k_u = uint64_t(K);
        const uint64_t r_u = uint64_t(R);
        const uint64_t o_u = uint64_t(O);
        const uint64_t x_row = b * k_u;
        const uint64_t y_row = b * o_u;

        threadgroup float shared_h[65];
        threadgroup float tg_partials[SIMDGROUPS * PARTIAL_STRIDE];

        for (int r_base = 0; r_base < R; r_base += TILE_R) {
            const int chunk = min(TILE_R, R - r_base);
            float acc[TILE_R];
            for (int j = 0; j < TILE_R; ++j) {
                acc[j] = 0.0f;
            }
            for (uint64_t k = uint64_t(tid); k < k_u; k += uint64_t(THREADS)) {
                const float xv = fld_load_f(x, x_row + k);
                const uint64_t a_row = k * r_u + uint64_t(r_base);
                for (int j = 0; j < chunk; ++j) {
                    acc[j] = fma(xv, fld_load_f(lora_a, a_row + uint64_t(j)), acc[j]);
                }
            }
            for (int j = 0; j < chunk; ++j) {
                const float sg_sum = simd_sum(acc[j]);
                if (lane == 0) {
                    tg_partials[sg * PARTIAL_STRIDE + j] = sg_sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0 && lane < chunk) {
                float total = 0.0f;
                for (int s = 0; s < SIMDGROUPS; ++s) {
                    total += tg_partials[s * PARTIAL_STRIDE + lane];
                }
                shared_h[r_base + lane] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint64_t o = o_base + uint64_t(tid);
        if (o < o_u) {
            float delta = 0.0f;
            for (int r = 0; r < R; ++r) {
                delta = fma(shared_h[r], fld_load_f(lora_b, uint64_t(r) * o_u + o), delta);
            }
            const uint64_t y_idx = y_row + o;
            y_out[y_idx] = static_cast<TY>(fld_load_f(y_base, y_idx) + scale_buf[0] * delta);
        }
        """
}
