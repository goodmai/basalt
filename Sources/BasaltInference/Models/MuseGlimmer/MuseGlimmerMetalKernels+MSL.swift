import Foundation
import MLX

extension MuseGlimmerMetalKernels {
    static let centeredNormKernel = MLXFast.metalKernel(
        name: "mg_centered_rms_norm",
        inputNames: ["x", "weight", "params", "dims"],
        outputNames: ["out"],
        source: MuseGlimmerMetalMSL.centeredRMSNormSource,
        header: MuseGlimmerMetalMSL.header,
        ensureRowContiguous: true
    )

    static let residualPostNormKernel = MLXFast.metalKernel(
        name: "mg_residual_add_post_norm",
        inputNames: ["residual", "delta", "post_weight", "params", "dims"],
        outputNames: ["out"],
        source: MuseGlimmerMetalMSL.residualAddPostNormSource,
        header: MuseGlimmerMetalMSL.header,
        ensureRowContiguous: true
    )

    static let residualPostPreNormKernel = MLXFast.metalKernel(
        name: "mg_residual_add_post_pre_norm",
        inputNames: ["residual", "delta", "post_weight", "pre_weight", "params", "dims"],
        outputNames: ["added_out", "normed_out"],
        source: MuseGlimmerMetalMSL.residualAddPostAndPreNormSource,
        header: MuseGlimmerMetalMSL.header,
        ensureRowContiguous: true
    )

    static let qkNormRoPEKernel = MLXFast.metalKernel(
        name: "mg_qk_norm_scale_rope",
        inputNames: ["q_in", "k_in", "positions", "params", "dims"],
        outputNames: ["q_out", "k_out"],
        source: MuseGlimmerMetalMSL.qkNormScaleRoPESource,
        header: MuseGlimmerMetalMSL.header,
        ensureRowContiguous: true
    )

    static let gatedOutputKernel = MLXFast.metalKernel(
        name: "mg_gated_output",
        inputNames: ["attended", "gate", "dims"],
        outputNames: ["out"],
        source: MuseGlimmerMetalMSL.gatedOutputSource,
        header: MuseGlimmerMetalMSL.header,
        ensureRowContiguous: true
    )

    static let softcapKernel = MLXFast.metalKernel(
        name: "mg_scale_softcap_logits",
        inputNames: ["logits", "params", "dims"],
        outputNames: ["out"],
        source: MuseGlimmerMetalMSL.scaleSoftcapLogitsSource,
        header: MuseGlimmerMetalMSL.header,
        ensureRowContiguous: true
    )

    static let bitplaneStage1Kernel = MLXFast.metalKernel(
        name: "mg_bitplane_argmax_stage1",
        inputNames: ["hidden", "weight", "params", "dims"],
        outputNames: ["stage_ord", "stage_id"],
        source: MuseGlimmerMetalMSL.bitplaneArgMaxStage1Source,
        header: MuseGlimmerMetalMSL.header,
        ensureRowContiguous: true
    )

    static let bitplaneFinishKernel = MLXFast.metalKernel(
        name: "mg_bitplane_argmax_finish",
        inputNames: ["stage_ord", "stage_id", "dims"],
        outputNames: ["out_id"],
        source: MuseGlimmerMetalMSL.bitplaneArgMaxFinishSource,
        header: MuseGlimmerMetalMSL.header,
        ensureRowContiguous: true
    )
}

enum MuseGlimmerMetalMSL {
    static let header = """
        #include <metal_stdlib>
        #include <metal_math>
        #include <metal_simdgroup>
        using namespace metal;

        template <typename P>
        inline float mg_load_f32(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline int mg_load_i32(P ptr, ulong idx) {
            return int(ptr[idx]);
        }

        template <typename P>
        inline uint mg_load_u32(P ptr, ulong idx) {
            return uint(ptr[idx]);
        }

        inline bool mg_is_nan(float x) {
            const uint bits = as_type<uint>(x);
            return ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u);
        }

        template <typename T>
        inline T mg_narrow(float v) {
            return static_cast<T>(v);
        }

        template <>
        inline half mg_narrow<half>(float v) {
            if (mg_is_nan(v)) { return static_cast<half>(v); }
            return static_cast<half>(metal::clamp(v, -65504.0f, 65504.0f));
        }

        inline float mg_inv_rms(float sum_sq, ulong dim, float eps) {
            const float mean_sq = metal::precise::divide(sum_sq, float(dim));
            const float denom = mean_sq + eps;
            return (denom > 0.0f) ? metal::precise::rsqrt(denom) : 0.0f;
        }

        inline float mg_sigmoid(float x) {
            if (mg_is_nan(x)) { return NAN; }
            if (x >= 80.0f) { return 1.0f; }
            if (x <= -80.0f) { return 0.0f; }
            const float neg_clamped = metal::clamp(-x, -80.0f, 80.0f);
            return metal::precise::divide(1.0f, 1.0f + metal::precise::exp(neg_clamped));
        }

        inline float mg_safe_tanh(float x) {
            if (mg_is_nan(x)) { return NAN; }
            if (x >= 20.0f) { return 1.0f; }
            if (x <= -20.0f) { return -1.0f; }
            return metal::precise::tanh(x);
        }

        inline uint mg_float_to_ordered_u32(float f) {
            const float canon = (f == 0.0f) ? 0.0f : f;
            const uint bits = as_type<uint>(canon);
            const uint mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
            return bits ^ mask;
        }

        inline void mg_keep_best(
            thread uint& best_ord,
            thread uint& best_id,
            uint cand_ord,
            uint cand_id
        ) {
            if (cand_id == 0xFFFFFFFFu) { return; }
            if (cand_ord > best_ord || (cand_ord == best_ord && cand_id < best_id)) {
                best_ord = cand_ord;
                best_id = cand_id;
            }
        }

        inline void mg_simd_argmax(thread uint& best_ord, thread uint& best_id) {
            const uint max_ord = simd_max(best_ord);
            const uint tied_id = (best_ord == max_ord) ? best_id : 0xFFFFFFFFu;
            best_id = simd_min(tied_id);
            best_ord = max_ord;
        }
        """

    static let centeredRMSNormSource = """
        const ulong row = ulong(threadgroup_position_in_grid.y);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const ulong d_len = ulong(mg_load_u32(dims, 1ul));
        const float eps = mg_load_f32(params, 0ul);
        const ulong base = row * d_len;

        float local_sq = 0.0f;
        for (ulong c = ulong(tid); c < d_len; c += 256ul) {
            const float v = mg_load_f32(x, base + c);
            local_sq = fma(v, v, local_sq);
        }

        const float sg_sq = simd_sum(local_sq);
        threadgroup float tg_sq[8];
        threadgroup float tg_inv_rms;
        if (lane == 0u) { tg_sq[sg] = sg_sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float part = (lane < 8u) ? tg_sq[lane] : 0.0f;
            const float total_sq = simd_sum(part);
            if (lane == 0u) { tg_inv_rms = mg_inv_rms(total_sq, d_len, eps); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = tg_inv_rms;
        for (ulong c = ulong(tid); c < d_len; c += 256ul) {
            const float v = mg_load_f32(x, base + c);
            const float w = 1.0f + mg_load_f32(weight, c);
            out[base + c] = mg_narrow<T>((v * inv_rms) * w);
        }
        """

    static let residualAddPostNormSource = """
        const ulong row = ulong(threadgroup_position_in_grid.y);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const ulong d_len = ulong(mg_load_u32(dims, 1ul));
        const float post_eps = mg_load_f32(params, 0ul);
        const ulong base = row * d_len;

        float local_sq = 0.0f;
        for (ulong c = ulong(tid); c < d_len; c += 256ul) {
            const float d_val = mg_load_f32(delta, base + c);
            local_sq = fma(d_val, d_val, local_sq);
        }

        const float sg_sq = simd_sum(local_sq);
        threadgroup float tg_sq[8];
        threadgroup float tg_inv_rms;
        if (lane == 0u) { tg_sq[sg] = sg_sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float part = (lane < 8u) ? tg_sq[lane] : 0.0f;
            const float total_sq = simd_sum(part);
            if (lane == 0u) { tg_inv_rms = mg_inv_rms(total_sq, d_len, post_eps); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = tg_inv_rms;
        for (ulong c = ulong(tid); c < d_len; c += 256ul) {
            const float d_val = mg_load_f32(delta, base + c);
            const float w = 1.0f + mg_load_f32(post_weight, c);
            const float post_val = float(mg_narrow<T>((d_val * inv_rms) * w));
            const float res_val = mg_load_f32(residual, base + c);
            out[base + c] = mg_narrow<T>(res_val + post_val);
        }
        """

    static let residualAddPostAndPreNormSource = """
        const ulong row = ulong(threadgroup_position_in_grid.y);
        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const ulong d_len = ulong(mg_load_u32(dims, 1ul));
        const float post_eps = mg_load_f32(params, 0ul);
        const float pre_eps = mg_load_f32(params, 1ul);
        const ulong base = row * d_len;

        float post_sq = 0.0f;
        for (ulong c = ulong(tid); c < d_len; c += 256ul) {
            const float d_val = mg_load_f32(delta, base + c);
            post_sq = fma(d_val, d_val, post_sq);
        }

        const float post_sg_sq = simd_sum(post_sq);
        threadgroup float tg_post_sq[8];
        threadgroup float tg_post_inv_rms;
        if (lane == 0u) { tg_post_sq[sg] = post_sg_sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float part = (lane < 8u) ? tg_post_sq[lane] : 0.0f;
            const float total_sq = simd_sum(part);
            if (lane == 0u) { tg_post_inv_rms = mg_inv_rms(total_sq, d_len, post_eps); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms_post = tg_post_inv_rms;
        float pre_sq = 0.0f;
        for (ulong c = ulong(tid); c < d_len; c += 256ul) {
            const float d_val = mg_load_f32(delta, base + c);
            const float w_post = 1.0f + mg_load_f32(post_weight, c);
            const float post_val = float(mg_narrow<T>((d_val * inv_rms_post) * w_post));
            const float res_val = mg_load_f32(residual, base + c);
            const T added_t = mg_narrow<T>(res_val + post_val);
            added_out[base + c] = added_t;
            const float added_f = float(added_t);
            pre_sq = fma(added_f, added_f, pre_sq);
        }

        const float pre_sg_sq = simd_sum(pre_sq);
        threadgroup float tg_pre_sq[8];
        threadgroup float tg_pre_inv_rms;
        if (lane == 0u) { tg_pre_sq[sg] = pre_sg_sq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float part = (lane < 8u) ? tg_pre_sq[lane] : 0.0f;
            const float total_sq = simd_sum(part);
            if (lane == 0u) { tg_pre_inv_rms = mg_inv_rms(total_sq, d_len, pre_eps); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms_pre = tg_pre_inv_rms;
        for (ulong c = ulong(tid); c < d_len; c += 256ul) {
            const float added_f = float(added_out[base + c]);
            const float w_pre = 1.0f + mg_load_f32(pre_weight, c);
            normed_out[base + c] = mg_narrow<T>((added_f * inv_rms_pre) * w_pre);
        }
        """

    static let qkNormScaleRoPESource = """
        const uint lane = thread_index_in_simdgroup;
        const ulong bt = ulong(threadgroup_position_in_grid.y);
        const ulong h_global = ulong(threadgroup_position_in_grid.z);
        const ulong t_len = ulong(mg_load_u32(dims, 1ul));
        const ulong hq = ulong(mg_load_u32(dims, 2ul));
        const ulong hkv = ulong(mg_load_u32(dims, 3ul));
        const ulong d_len = ulong(mg_load_u32(dims, 4ul));
        const uint pos_mode = mg_load_u32(dims, 5ul);
        const float eps = mg_load_f32(params, 0ul);
        const float qk_scale = mg_load_f32(params, 1ul);
        const float ln_base = mg_load_f32(params, 2ul);

        const ulong b = bt / t_len;
        const ulong t = bt % t_len;
        const bool is_q = h_global < hq;
        const ulong h = is_q ? h_global : (h_global - hq);
        const ulong h_count = is_q ? hq : hkv;
        const ulong in_base = ((b * t_len + t) * h_count + h) * d_len;
        const ulong out_base = ((b * h_count + h) * t_len + t) * d_len;

        float local_sq = 0.0f;
        for (ulong c = ulong(lane); c < d_len; c += 32ul) {
            const float v = is_q ? mg_load_f32(q_in, in_base + c) : mg_load_f32(k_in, in_base + c);
            local_sq = fma(v, v, local_sq);
        }
        const float total_sq = simd_sum(local_sq);
        const float inv_rms = mg_inv_rms(total_sq, d_len, eps);
        const float scale = is_q ? (inv_rms * qk_scale) : inv_rms;

        if (USE_ROPE) {
            long raw_pos = long(0);
            if (pos_mode == 0u) {
                raw_pos = long(mg_load_i32(positions, 0ul)) + long(t);
            } else if (pos_mode == 1u) {
                raw_pos = long(mg_load_i32(positions, b)) + long(t);
            } else if (pos_mode == 2u) {
                raw_pos = long(mg_load_i32(positions, b * t_len + t));
            } else {
                raw_pos = long(mg_load_i32(positions, t));
            }
            const float pos = (raw_pos > long(0)) ? float(raw_pos) : 0.0f;
            const ulong half_d = d_len >> 1ul;
            const ulong rot_d = half_d << 1ul;
            for (ulong j = ulong(lane); j < half_d; j += 32ul) {
                const float exponent = metal::clamp(
                    -metal::precise::divide(float(j), float(half_d)) * ln_base,
                    -80.0f,
                    80.0f
                );
                const float inv_freq = metal::precise::exp(exponent);
                const float theta = pos * inv_freq;
                float cos_t = 1.0f;
                const float sin_t = metal::precise::sincos(theta, cos_t);
                const float x1 = (is_q ? mg_load_f32(q_in, in_base + j) : mg_load_f32(k_in, in_base + j)) * scale;
                const float x2 = (is_q ? mg_load_f32(q_in, in_base + j + half_d) : mg_load_f32(k_in, in_base + j + half_d)) * scale;
                const T rx1 = mg_narrow<T>(x1 * cos_t - x2 * sin_t);
                const T rx2 = mg_narrow<T>(x1 * sin_t + x2 * cos_t);
                if (is_q) {
                    q_out[out_base + j] = rx1;
                    q_out[out_base + j + half_d] = rx2;
                } else {
                    k_out[out_base + j] = rx1;
                    k_out[out_base + j + half_d] = rx2;
                }
            }
            if (rot_d < d_len && lane == 0u) {
                const float tail = (is_q ? mg_load_f32(q_in, in_base + rot_d) : mg_load_f32(k_in, in_base + rot_d)) * scale;
                const T rtail = mg_narrow<T>(tail);
                if (is_q) {
                    q_out[out_base + rot_d] = rtail;
                } else {
                    k_out[out_base + rot_d] = rtail;
                }
            }
        } else {
            for (ulong c = ulong(lane); c < d_len; c += 32ul) {
                const float v = (is_q ? mg_load_f32(q_in, in_base + c) : mg_load_f32(k_in, in_base + c)) * scale;
                const T out_v = mg_narrow<T>(v);
                if (is_q) {
                    q_out[out_base + c] = out_v;
                } else {
                    k_out[out_base + c] = out_v;
                }
            }
        }
        """

    static let gatedOutputSource = """
        const ulong b_len = ulong(mg_load_u32(dims, 0ul));
        const ulong t_len = ulong(mg_load_u32(dims, 1ul));
        const ulong h_len = ulong(mg_load_u32(dims, 2ul));
        const ulong d_len = ulong(mg_load_u32(dims, 3ul));
        const ulong hd_len = h_len * d_len;
        const ulong bt = ulong(thread_position_in_grid.y);
        const ulong hd = ulong(thread_position_in_grid.x);
        if (bt >= b_len * t_len || hd >= hd_len) { return; }

        const ulong out_idx = bt * hd_len + hd;
        ulong att_idx = out_idx;
        if (IS_4D) {
            const ulong b = bt / t_len;
            const ulong t = bt % t_len;
            const ulong h = hd / d_len;
            const ulong d = hd % d_len;
            att_idx = ((b * h_len + h) * t_len + t) * d_len + d;
        }
        const float a_val = mg_load_f32(attended, att_idx);
        const float g_val = mg_load_f32(gate, out_idx);
        out[out_idx] = mg_narrow<T>(a_val * mg_sigmoid(g_val));
        """

    static let scaleSoftcapLogitsSource = """
        const ulong rows = ulong(mg_load_u32(dims, 0ul));
        const ulong cols = ulong(mg_load_u32(dims, 1ul));
        const ulong row = ulong(thread_position_in_grid.y);
        const ulong col = ulong(thread_position_in_grid.x);
        if (row >= rows || col >= cols) { return; }

        const float mult = mg_load_f32(params, 0ul);
        const float softcap = mg_load_f32(params, 1ul);
        const ulong idx = row * cols + col;
        const float scaled = mg_load_f32(logits, idx) * mult;
        const float res = HAS_SOFTCAP
            ? (mg_safe_tanh(metal::precise::divide(scaled, softcap)) * softcap)
            : scaled;
        out[idx] = mg_narrow<T>(res);
        """

    static let bitplaneArgMaxStage1Source = """
        const ulong tg = ulong(threadgroup_position_in_grid.x);
        const ulong b = ulong(threadgroup_position_in_grid.y);
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong v_len = ulong(mg_load_u32(dims, 1ul));
        const ulong d_len = ulong(mg_load_u32(dims, 2ul));
        const uint num_groups = mg_load_u32(dims, 3ul);
        const float mult = mg_load_f32(params, 0ul);
        const float softcap = mg_load_f32(params, 1ul);

        const ulong total_sg = ulong(num_groups) * 8ul;
        const ulong sg_global = tg * 8ul + ulong(sg);
        const ulong h_base = b * d_len;

        uint best_ord = 0u;
        uint best_id = 0xFFFFFFFFu;
        for (ulong v = sg_global; v < v_len; v += total_sg) {
            const ulong w_base = v * d_len;
            float acc = 0.0f;
            for (ulong k = ulong(lane); k < d_len; k += 32ul) {
                acc = fma(mg_load_f32(hidden, h_base + k), mg_load_f32(weight, w_base + k), acc);
            }
            const float dot = simd_sum(acc);
            if (lane == 0u) {
                const float raw = float(mg_narrow<T>(dot));
                const float scaled = raw * mult;
                const float capped = HAS_SOFTCAP
                    ? (mg_safe_tanh(metal::precise::divide(scaled, softcap)) * softcap)
                    : scaled;
                const float final_val = float(mg_narrow<T>(capped));
                if (!mg_is_nan(final_val)) {
                    mg_keep_best(best_ord, best_id, mg_float_to_ordered_u32(final_val), uint(v));
                }
            }
        }

        threadgroup uint tg_ord[8];
        threadgroup uint tg_id[8];
        if (lane == 0u) {
            tg_ord[sg] = best_ord;
            tg_id[sg] = best_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint red_ord = (lane < 8u) ? tg_ord[lane] : 0u;
            uint red_id = (lane < 8u) ? tg_id[lane] : 0xFFFFFFFFu;
            mg_simd_argmax(red_ord, red_id);
            if (lane == 0u) {
                if (num_groups == 1u && red_id == 0xFFFFFFFFu) { red_id = 0u; }
                const ulong out_idx = b * ulong(num_groups) + tg;
                stage_ord[out_idx] = red_ord;
                stage_id[out_idx] = red_id;
            }
        }
        """

    static let bitplaneArgMaxFinishSource = """
        const ulong b = ulong(threadgroup_position_in_grid.y);
        const uint lane = thread_index_in_simdgroup;
        const ulong num_groups = ulong(mg_load_u32(dims, 1ul));
        const ulong base = b * num_groups;

        uint best_ord = 0u;
        uint best_id = 0xFFFFFFFFu;
        for (ulong g = ulong(lane); g < num_groups; g += 32ul) {
            mg_keep_best(
                best_ord,
                best_id,
                mg_load_u32(stage_ord, base + g),
                mg_load_u32(stage_id, base + g)
            );
        }
        mg_simd_argmax(best_ord, best_id);
        if (lane == 0u) {
            out_id[b] = (best_id == 0xFFFFFFFFu) ? 0u : best_id;
        }
        """
}
