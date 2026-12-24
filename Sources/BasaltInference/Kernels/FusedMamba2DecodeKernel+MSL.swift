import Foundation

enum FusedMamba2DecodeMSL {
    static let header = """
        #include <metal_simdgroup>
        #include <metal_math>

        template <typename P>
        inline float fm2_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        inline bool fm2_is_nan(float v) {
            return (as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u;
        }

        inline bool fm2_is_finite(float v) {
            return (as_type<uint>(v) & 0x7F800000u) != 0x7F800000u;
        }

        inline float fm2_clamp_half(float v) {
            if (fm2_is_nan(v)) { return 0.0f; }
            return metal::clamp(v, -65504.0f, 65504.0f);
        }

        inline float fm2_clamp_finite(float v, float limit) {
            if (fm2_is_nan(v)) { return 0.0f; }
            return metal::clamp(v, -limit, limit);
        }

        inline float fm2_silu(float x) {
            if (fm2_is_nan(x)) { return 0.0f; }
            if (!fm2_is_finite(x)) { return x > 0.0f ? 1e15f : 0.0f; }
            if (x > 88.0f) { return x; }
            if (x < -88.0f) { return 0.0f; }
            const float denom = 1.0f + metal::exp(-x);
            return x / denom;
        }

        inline float fm2_softplus(float x) {
            if (fm2_is_nan(x)) { return 0.0f; }
            if (!fm2_is_finite(x)) { return x > 0.0f ? 1e15f : 0.0f; }
            if (x > 20.0f) { return x; }
            if (x < -88.0f) { return 0.0f; }
            return metal::log(1.0f + metal::exp(x));
        }

        inline float fm2_safe_decay(float a_log_f, float dt_val) {
            if (fm2_is_nan(a_log_f) || fm2_is_nan(dt_val) || dt_val <= 0.0f) {
                return 1.0f;
            }
            if (a_log_f > 88.0f) {
                return (dt_val > 1e-36f) ? 0.0f : 1.0f;
            }
            if (a_log_f > 20.0f && dt_val > 1e-6f) {
                return 0.0f;
            }
            const float a_val = -metal::exp(metal::clamp(a_log_f, -88.0f, 88.0f));
            const float prod = a_val * dt_val;
            if (fm2_is_nan(prod) || prod < -88.0f) { return 0.0f; }
            return metal::exp(metal::min(prod, 88.0f));
        }
        """

    static let convSiluSource = """
        const uint c = thread_position_in_grid.x;
        if (c >= uint(CONV_DIM)) {
            return;
        }
        const ulong cu = ulong(c);
        const ulong cd = ulong(CONV_DIM);
        const ulong w_base = cu * ulong(K);
        float acc = HAS_BIAS ? fm2_load_f(conv_bias, cu) : 0.0f;
        const float x_new = fm2_load_f(projected, ulong(CONV_OFF) + cu);

        for (uint j = 0u; j < uint(K - 1); ++j) {
            const float s_j = fm2_load_f(conv_state, ulong(j) * cd + cu);
            acc = fma(s_j, fm2_load_f(conv_weight, w_base + ulong(j)), acc);
            if (j > 0u) {
                next_conv_state[ulong(j - 1u) * cd + cu] = static_cast<T>(CLAMP_FP16 ? fm2_clamp_half(s_j) : fm2_clamp_finite(s_j, 1e15f));
            }
        }

        acc = fma(x_new, fm2_load_f(conv_weight, w_base + ulong(K - 1)), acc);
        next_conv_state[ulong(K - 2) * cd + cu] = static_cast<T>(CLAMP_FP16 ? fm2_clamp_half(x_new) : fm2_clamp_finite(x_new, 1e15f));
        const float activated = fm2_silu(acc);
        conv_out[cu] = static_cast<T>(CLAMP_FP16 ? fm2_clamp_half(activated) : fm2_clamp_finite(activated, 1e15f));
        """

    static let ssmGatedSource = """
        const uint lane = thread_index_in_simdgroup;
        const uint d_idx = thread_position_in_grid.y;
        const uint h_idx = thread_position_in_grid.z;
        if (d_idx >= uint(DH) || h_idx >= uint(H)) {
            return;
        }

        const uint heads_per_group = uint(H) / uint(G);
        const uint g_idx = h_idx / heads_per_group;
        const ulong x_idx = ulong(h_idx) * ulong(DH) + ulong(d_idx);
        const ulong b_base = ulong(INTER) + ulong(g_idx) * ulong(DS);
        const ulong c_base = ulong(INTER) + ulong(G) * ulong(DS) + ulong(g_idx) * ulong(DS);
        const ulong state_base = x_idx * ulong(DS);

        const float x_val = fm2_load_f(conv_out, x_idx);
        const float dt_raw = fm2_load_f(projected, ulong(DT_OFF) + ulong(h_idx))
            + fm2_load_f(dt_bias, ulong(h_idx));
        const float min_dt = fm2_load_f(dt_limits, 0ul);
        const float raw_max_dt = fm2_load_f(dt_limits, 1ul);
        const float max_dt = (raw_max_dt < min_dt) ? min_dt : raw_max_dt;
        float dt_val = fm2_softplus(dt_raw);
        if (fm2_is_nan(dt_val)) { dt_val = min_dt; }
        if (dt_val < min_dt) { dt_val = min_dt; }
        if (dt_val > max_dt) { dt_val = max_dt; }
        dt_val = fm2_clamp_finite(dt_val, 1e15f);

        const float dA = fm2_safe_decay(fm2_load_f(a_log, ulong(h_idx)), dt_val);
        const float dtx = dt_val * x_val;

        float acc = 0.0f;
        for (uint s_idx = lane; s_idx < uint(DS); s_idx += 32u) {
            const ulong s_off = state_base + ulong(s_idx);
            const float b_val = fm2_load_f(conv_out, b_base + ulong(s_idx));
            const float c_val = fm2_load_f(conv_out, c_base + ulong(s_idx));
            const float prev = fm2_load_f(state_in, s_off);
            const float raw_next = fma(dA, prev, dtx * b_val);
            const float next_s = CLAMP_STATE_FP16 ? fm2_clamp_half(raw_next) : fm2_clamp_finite(raw_next, 1e15f);
            state_out[s_off] = static_cast<U>(next_s);
            acc = fma(next_s, c_val, acc);
        }

        acc = simd_sum(acc);
        if (lane == 0u) {
            const float d_val = fm2_load_f(d_param, ulong(h_idx));
            const float y_raw = fma(x_val, d_val, acc);
            const float y_safe = CLAMP_FP16 ? fm2_clamp_half(y_raw) : fm2_clamp_finite(y_raw, 1e15f);
            const float y_rounded = float(static_cast<T>(y_safe));
            const float gate_val = fm2_load_f(projected, x_idx);
            const float gated = y_rounded * fm2_silu(gate_val);
            gated_y[x_idx] = fm2_clamp_finite(gated, 1e15f);
        }
        """
}
