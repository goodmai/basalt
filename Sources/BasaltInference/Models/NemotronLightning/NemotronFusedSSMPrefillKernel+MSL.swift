enum NemotronFusedSSMPrefillMSL {
    static let header = """
        #include <metal_math>

        template <typename P>
        inline float nfp_load_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline uint nfp_load_u32(P ptr, ulong idx) {
            return uint(ptr[idx]);
        }

        inline bool nfp_is_nan(float v) {
            return (as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u;
        }

        inline bool nfp_is_finite(float v) {
            return (as_type<uint>(v) & 0x7F800000u) != 0x7F800000u;
        }

        inline bool nfp_is_nonnegative_bits(float v) {
            return (as_type<uint>(v) & 0x80000000u) == 0u;
        }

        inline float nfp_clamp_half(float v) {
            if (nfp_is_nan(v)) { return 0.0f; }
            if (!nfp_is_finite(v)) { return nfp_is_nonnegative_bits(v) ? 65504.0f : -65504.0f; }
            return metal::clamp(v, -65504.0f, 65504.0f);
        }

        inline float nfp_clamp_finite(float v, float limit) {
            if (nfp_is_nan(v)) { return 0.0f; }
            if (!nfp_is_finite(v)) { return nfp_is_nonnegative_bits(v) ? limit : -limit; }
            return metal::clamp(v, -limit, limit);
        }

        template <typename T>
        inline T nfp_sigmoid_t(T x) {
            const float xf = float(x);
            if (nfp_is_nan(xf)) { return T(0); }
            if (!nfp_is_finite(xf)) { return nfp_is_nonnegative_bits(xf) ? T(1) : T(0); }
            const float ax = metal::abs(xf);
            if (ax > 88.0f) { return (xf < 0.0f) ? T(0) : T(1); }
            const float y = 1.0f / (1.0f + metal::precise::exp(ax));
            return static_cast<T>((xf < 0.0f) ? y : (1.0f - y));
        }

        template <>
        inline bfloat nfp_sigmoid_t<bfloat>(bfloat x) {
            const float xf = float(x);
            if (nfp_is_nan(xf)) { return bfloat(0.0f); }
            if (!nfp_is_finite(xf)) { return nfp_is_nonnegative_bits(xf) ? bfloat(1.0f) : bfloat(0.0f); }
            const float ax = metal::abs(xf);
            if (ax > 88.0f) { return (xf < 0.0f) ? bfloat(0.0f) : bfloat(1.0f); }
            const bfloat e = static_cast<bfloat>(metal::precise::exp(ax));
            const bfloat den = static_cast<bfloat>(1.0f + float(e));
            const bfloat y = static_cast<bfloat>(1.0f / float(den));
            return (xf < 0.0f) ? y : static_cast<bfloat>(1.0f - float(y));
        }

        inline float nfp_softplus(float x) {
            if (nfp_is_nan(x)) { return 0.0f; }
            if (!nfp_is_finite(x)) { return nfp_is_nonnegative_bits(x) ? 1e15f : 0.0f; }
            const float z = metal::exp(-metal::abs(x));
            const float xp1 = 1.0f + z;
            const float l1p = (xp1 == 1.0f) ? z : (z * (metal::log(xp1) / (xp1 - 1.0f)));
            return metal::max(x, 0.0f) + l1p;
        }

        inline float nfp_safe_decay(float a_log_f, float dt_val) {
            if (nfp_is_nan(a_log_f) || nfp_is_nan(dt_val)) { return 1.0f; }
            if (!nfp_is_finite(dt_val)) {
                if (!nfp_is_nonnegative_bits(dt_val)) { return 1.0f; }
                dt_val = 1e15f;
            }
            if (dt_val <= 0.0f) { return 1.0f; }
            if (!nfp_is_finite(a_log_f)) { return nfp_is_nonnegative_bits(a_log_f) ? 0.0f : 1.0f; }
            if (a_log_f > 88.0f) { return (dt_val > 1e-36f) ? 0.0f : 1.0f; }
            if (a_log_f < -88.0f) { return 1.0f; }
            const float a_val = -metal::precise::exp(a_log_f);
            const float prod = a_val * dt_val;
            if (nfp_is_nan(prod) || !nfp_is_finite(prod) || prod < -88.0f) { return 0.0f; }
            return metal::precise::exp(metal::min(prod, 0.0f));
        }
        """

    static let convSiluSource = """
        const uint c = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        const uint b = thread_position_in_grid.z;
        const uint b_size = nfp_load_u32(dims, 0ul);
        const uint t_size = nfp_load_u32(dims, 1ul);
        const uint c_size = nfp_load_u32(dims, 2ul);
        const uint k_size = nfp_load_u32(dims, 3ul);
        const uint in_stride = nfp_load_u32(dims, 4ul);
        const uint in_off = nfp_load_u32(dims, 5ul);
        const bool has_state = nfp_load_u32(dims, 6ul) != 0u;

        if (c >= c_size || t >= t_size || b >= b_size || k_size < 2u) {
            return;
        }

        const ulong cu = ulong(c);
        const ulong tu = ulong(t);
        const ulong bu = ulong(b);
        const ulong c_ul = ulong(c_size);
        const ulong t_ul = ulong(t_size);
        const ulong s_ul = ulong(k_size - 1u);
        const ulong in_stride_ul = ulong(in_stride);
        const ulong in_off_ul = ulong(in_off);
        const ulong w_base = cu * ulong(k_size);
        const ulong x_batch_base = bu * t_ul * in_stride_ul + in_off_ul + cu;
        const ulong state_batch_base = bu * s_ul * c_ul + cu;
        const bool is_last_step = (t + 1u == t_size);

        float acc = 0.0f;
        for (uint j = 0u; j < k_size; ++j) {
            const ulong p = tu + ulong(j);
            float sample = 0.0f;
            if (p < s_ul) {
                if (has_state) {
                    sample = nfp_load_f(conv_state, state_batch_base + p * c_ul);
                }
            } else {
                const ulong x_t = p - s_ul;
                sample = nfp_load_f(x_in, x_batch_base + x_t * in_stride_ul);
            }
            acc += sample * nfp_load_f(conv_weight, w_base + ulong(j));
            if (is_last_step && j > 0u) {
                const float safe_s = CLAMP_FP16 ? nfp_clamp_half(sample) : nfp_clamp_finite(sample, 1e15f);
                new_conv_state[state_batch_base + ulong(j - 1u) * c_ul] = static_cast<T>(safe_s);
            }
        }

        if (HAS_BIAS) {
            const float conv_val = float(static_cast<T>(CLAMP_FP16 ? nfp_clamp_half(acc) : nfp_clamp_finite(acc, 1e15f)));
            acc = conv_val + nfp_load_f(conv_bias, cu);
        }
        const T pre_silu_t = static_cast<T>(CLAMP_FP16 ? nfp_clamp_half(acc) : nfp_clamp_finite(acc, 1e15f));
        const T sig_t = nfp_sigmoid_t<T>(pre_silu_t);
        const T activated_t = pre_silu_t * sig_t;
        const float out_val = CLAMP_FP16 ? nfp_clamp_half(float(activated_t)) : nfp_clamp_finite(float(activated_t), 1e15f);
        const ulong out_idx = (bu * t_ul + tu) * c_ul + cu;
        conv_out[out_idx] = static_cast<T>(out_val);
        """

    static let dtDecaySource = """
        const uint h = thread_position_in_grid.x;
        const uint t = thread_position_in_grid.y;
        const uint b = thread_position_in_grid.z;
        const uint b_size = nfp_load_u32(dims, 0ul);
        const uint t_size = nfp_load_u32(dims, 1ul);
        const uint h_size = nfp_load_u32(dims, 2ul);
        const uint in_stride = nfp_load_u32(dims, 3ul);
        const uint dt_off = nfp_load_u32(dims, 4ul);

        if (h >= h_size || t >= t_size || b >= b_size) {
            return;
        }

        const ulong bu = ulong(b);
        const ulong tu = ulong(t);
        const ulong hu = ulong(h);
        const ulong t_ul = ulong(t_size);
        const ulong h_ul = ulong(h_size);
        const ulong in_idx = (bu * t_ul + tu) * ulong(in_stride) + ulong(dt_off) + hu;
        const ulong out_idx = (bu * t_ul + tu) * h_ul + hu;

        const float raw_dt = nfp_load_f(dt_in, in_idx) + nfp_load_f(dt_bias, hu);
        const float min_dt = nfp_load_f(dt_limits, 0ul);
        const float raw_max_dt = nfp_load_f(dt_limits, 1ul);
        const float max_dt = (raw_max_dt < min_dt) ? min_dt : raw_max_dt;

        float dt_val = nfp_softplus(raw_dt);
        if (nfp_is_nan(dt_val) || dt_val < min_dt) {
            dt_val = min_dt;
        }
        if (dt_val > max_dt) {
            dt_val = max_dt;
        }
        dt_val = nfp_clamp_finite(dt_val, 1e15f);

        const float da_val = nfp_safe_decay(nfp_load_f(a_log, hu), dt_val);
        dt_out[out_idx] = dt_val;
        da_out[out_idx] = da_val;
        """
}
