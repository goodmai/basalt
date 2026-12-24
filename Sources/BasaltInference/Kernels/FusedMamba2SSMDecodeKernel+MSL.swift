import Foundation

enum FusedMamba2SSMDecodeMSL {
    static let header = """
        #include <metal_simdgroup>
        #include <metal_math>

        template <typename P>
        inline float fm2_load_f(P ptr, uint64_t idx) { return float(ptr[idx]); }

        inline float fm2_softplus(float v) {
            if (v > 20.0f) { return v; }
            if (v < -20.0f) { return metal::exp(v); }
            return metal::log(1.0f + metal::exp(v));
        }

        inline float fm2_silu(float v) {
            if (v < -20.0f) { return 0.0f; }
            return v / (1.0f + metal::exp(-v));
        }
        """

    static let ssmDecodeSource = """
        const uint64_t h_idx = uint64_t(threadgroup_position_in_grid.x);
        const uint64_t d_idx = uint64_t(thread_position_in_grid.y);
        const uint64_t b_idx = uint64_t(threadgroup_position_in_grid.z);
        if (h_idx >= uint64_t(H) || d_idx >= uint64_t(DH)) { return; }
        const uint64_t lane = uint64_t(thread_index_in_simdgroup);
        const uint64_t num_groups = uint64_t(H / HEADS_PER_GROUP);
        const uint64_t g_idx = b_idx * num_groups + (h_idx / uint64_t(HEADS_PER_GROUP));
        const uint64_t bh_idx = b_idx * uint64_t(H) + h_idx;
        const uint64_t hd_idx = bh_idx * uint64_t(DH) + d_idx;
        const uint64_t state_base = hd_idx * uint64_t(DS);
        const uint64_t bc_base = g_idx * uint64_t(DS);

        const float min_dt = fm2_load_f(time_step_limit, uint64_t(0));
        const float max_dt = fm2_load_f(time_step_limit, uint64_t(1));
        const float raw_dt = fm2_load_f(dt_in, bh_idx) + fm2_load_f(dt_bias, h_idx);
        const float dt_val = metal::clamp(fm2_softplus(raw_dt), min_dt, max_dt);
        const float a_val = -metal::exp(metal::min(fm2_load_f(a_log, h_idx), 88.0f));
        const float exponent = a_val * dt_val;
        const float dA = (exponent < -88.0f) ? 0.0f : metal::exp(metal::min(exponent, 88.0f));
        const float x_val = fm2_load_f(x, hd_idx);
        const float dt_x = dt_val * x_val;

        float acc = 0.0f;
        for (uint64_t s_idx = lane; s_idx < uint64_t(DS); s_idx += uint64_t(32)) {
            const uint64_t st_idx = state_base + s_idx;
            const float prev_s = fm2_load_f(state_in, st_idx);
            const float b_val = fm2_load_f(b_in, bc_base + s_idx);
            const float c_val = fm2_load_f(c_in, bc_base + s_idx);
            const float next_s = fma(dA, prev_s, dt_x * b_val);
            state_out[st_idx] = static_cast<U>(next_s);
            acc = fma(next_s, c_val, acc);
        }
        acc = simd_sum(acc);
        if (lane == uint64_t(0)) {
            float y_val = fma(x_val, fm2_load_f(d_in, h_idx), acc);
            if (HAS_GATE) {
                y_val *= fm2_silu(fm2_load_f(gate_in, hd_idx));
            }
            out[hd_idx] = static_cast<TOUT>(y_val);
        }
        """

    static let groupRMSNormSource = """
        const uint64_t g_idx = uint64_t(threadgroup_position_in_grid.y);
        const uint64_t b_idx = uint64_t(threadgroup_position_in_grid.z);
        const uint64_t tid = uint64_t(thread_index_in_threadgroup);
        const uint64_t lane = uint64_t(thread_index_in_simdgroup);
        const uint64_t sg = uint64_t(simdgroup_index_in_threadgroup);
        const uint64_t g_off = g_idx * uint64_t(GROUP_SIZE);
        const uint64_t base = b_idx * uint64_t(NUM_GROUPS) * uint64_t(GROUP_SIZE) + g_off;
        threadgroup float shared_norm[8];

        float acc_sq = 0.0f;
        for (uint64_t i = tid; i < uint64_t(GROUP_SIZE); i += uint64_t(TG)) {
            const float v = fm2_load_f(y_in, base + i);
            acc_sq = fma(v, v, acc_sq);
        }
        const float sg_sum = simd_sum(acc_sq);
        if (lane == uint64_t(0)) {
            shared_norm[sg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == uint64_t(0)) {
            const float partial = (lane < uint64_t(NSG)) ? shared_norm[lane] : 0.0f;
            const float total = simd_sum(partial);
            if (lane == uint64_t(0)) {
                const float eps = fm2_load_f(eps_buf, uint64_t(0));
                shared_norm[0] = metal::rsqrt(total / float(GROUP_SIZE) + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = shared_norm[0];
        for (uint64_t i = tid; i < uint64_t(GROUP_SIZE); i += uint64_t(TG)) {
            const float v = fm2_load_f(y_in, base + i) * inv_rms * fm2_load_f(norm_w, g_off + i);
            out[base + i] = static_cast<T>(v);
        }
        """
}
