import BasaltCore
import Foundation
import MLX

extension DFlash2MetalDraftKernels {
    static let dynamicConv2TapKernel = MLXFast.metalKernel(
        name: dynamicConvKernelName,
        inputNames: ["x", "dyn", "base", "resid", "meta"],
        outputNames: ["out"],
        source: DFlash2MetalDraftMSL.dynamicConv2TapSource,
        header: DFlash2MetalDraftMSL.header,
        ensureRowContiguous: true
    )

    static let proposalQKVNormRoPEKernel = MLXFast.metalKernel(
        name: proposalQKVKernelName,
        inputNames: ["qkv", "q_norm", "k_norm", "rope_cos", "rope_sin", "meta"],
        outputNames: ["q_out", "k_out", "v_out"],
        source: DFlash2MetalDraftMSL.proposalQKVNormRoPESource,
        header: DFlash2MetalDraftMSL.header,
        ensureRowContiguous: true
    )

    static let commitRingContextKVKernel = MLXFast.metalKernel(
        name: ringCommitKernelName,
        inputNames: ["context_kv", "k_norm", "rope_cos", "rope_sin", "ring_keys", "ring_values", "meta"],
        outputNames: ["out_keys", "out_values"],
        source: DFlash2MetalDraftMSL.commitRingContextKVSource,
        header: DFlash2MetalDraftMSL.header,
        ensureRowContiguous: true
    )
}

enum DFlash2MetalDraftMSL {
    static let extraHelpers = """
        template <typename T>
        inline T df2_draft_narrow(float v) {
            return static_cast<T>(v);
        }

        template <>
        inline half df2_draft_narrow<half>(float v) {
            if (basalt_is_nan(v)) { return static_cast<half>(v); }
            return static_cast<half>(metal::clamp(v, -65504.0f, 65504.0f));
        }

        inline float df2_draft_sum(float local_sq, threadgroup float* partials, uint lane, uint sg) {
            const float partial = simd_sum(local_sq);
            if (lane == 0u) { partials[sg] = partial; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return simd_sum(lane < 4u ? partials[lane] : 0.0f);
        }

        inline float df2_draft_inv_rms(float sum_sq, ulong dim, float eps) {
            const float mean_sq = metal::precise::divide(sum_sq, float(dim));
            const float denom = mean_sq + eps;
            return (denom > 0.0f) ? metal::precise::rsqrt(denom) : 0.0f;
        }
        """

    static let header = BasaltMetalPrelude.header(
        features: [.simdgroup, .math, .templatedLoads],
        extra: BasaltMetalPrelude.nanMathSnippet + "\n" + extraHelpers
    )

    static let dynamicConv2TapSource = """
        const ulong c = ulong(thread_position_in_grid.x);
        const ulong r = ulong(thread_position_in_grid.y);
        const ulong rows = ulong(basalt_load_u32(meta, 0ul));
        const ulong hidden = ulong(basalt_load_u32(meta, 1ul));
        const ulong group_size = ulong(basalt_load_u32(meta, 2ul));
        const ulong groups = ulong(basalt_load_u32(meta, 3ul));
        const ulong stage = ulong(basalt_load_u32(meta, 4ul));
        const uint base_has_stages = basalt_load_u32(meta, 5ul);
        const uint use_resid = basalt_load_u32(meta, 6ul);
        if (r >= rows || c >= hidden) { return; }

        const ulong g = c / group_size;
        const ulong base_stage_off = (base_has_stages != 0u) ? (stage * 2ul * hidden) : 0ul;
        const ulong dyn_base = (r * 4ul + stage * 2ul) * groups + g;
        const ulong out_idx = r * hidden + c;
        const float w0 = basalt_load_f32(base, base_stage_off + c)
            + basalt_load_f32(dyn, dyn_base);
        float acc = w0 * basalt_load_f32(x, out_idx);
        if (r > 0ul) {
            const float w1 = basalt_load_f32(base, base_stage_off + hidden + c)
                + basalt_load_f32(dyn, dyn_base + groups);
            acc = fma(w1, basalt_load_f32(x, (r - 1ul) * hidden + c), acc);
        }
        if (use_resid != 0u) {
            acc += basalt_load_f32(resid, out_idx);
        }
        out[out_idx] = df2_draft_narrow<T>(acc);
        """

    static let proposalQKVNormRoPESource = """
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong r = ulong(threadgroup_position_in_grid.y);
        const ulong h_global = ulong(threadgroup_position_in_grid.z);
        const ulong r_len = ulong(basalt_load_u32(meta, 0ul));
        const ulong hq = ulong(basalt_load_u32(meta, 1ul));
        const ulong hkv = ulong(basalt_load_u32(meta, 2ul));
        const ulong d_len = ulong(basalt_load_u32(meta, 3ul));
        const ulong rope_stride = ulong(basalt_load_u32(meta, 4ul));
        const float eps = as_type<float>(basalt_load_u32(meta, 5ul));

        const ulong qkv_stride = (hq + 2ul * hkv) * d_len;
        const ulong in_base = r * qkv_stride + h_global * d_len;
        const bool is_q = h_global < hq;
        const bool is_k = (!is_q) && (h_global < (hq + hkv));
        const bool is_v = !(is_q || is_k);

        float local_sq = 0.0f;
        if (!is_v) {
            for (ulong c = ulong(tid); c < d_len; c += 128ul) {
                const float xv = basalt_load_f32(qkv, in_base + c);
                local_sq = fma(xv, xv, local_sq);
            }
        }
        threadgroup float tg_sq[4];
        const float total_sq = df2_draft_sum(local_sq, tg_sq, lane, sg);
        const float inv_rms = df2_draft_inv_rms(total_sq, d_len, eps);
        const ulong half_d = d_len >> 1ul;
        const ulong rope_base = r * rope_stride;

        if (is_q) {
            const ulong out_base = (h_global * r_len + r) * d_len;
            for (ulong j = ulong(tid); j < half_d; j += 128ul) {
                const float x0 = basalt_load_f32(qkv, in_base + j) * inv_rms * basalt_load_f32(q_norm, j);
                const float x1 = basalt_load_f32(qkv, in_base + j + half_d) * inv_rms * basalt_load_f32(q_norm, j + half_d);
                const float cv = basalt_load_f32(rope_cos, rope_base + j);
                const float sv = basalt_load_f32(rope_sin, rope_base + j);
                q_out[out_base + j] = df2_draft_narrow<T>(fma(x0, cv, -(x1 * sv)));
                q_out[out_base + j + half_d] = df2_draft_narrow<T>(fma(x0, sv, x1 * cv));
            }
        } else if (is_k) {
            const ulong h = h_global - hq;
            const ulong out_base = (h * r_len + r) * d_len;
            for (ulong j = ulong(tid); j < half_d; j += 128ul) {
                const float x0 = basalt_load_f32(qkv, in_base + j) * inv_rms * basalt_load_f32(k_norm, j);
                const float x1 = basalt_load_f32(qkv, in_base + j + half_d) * inv_rms * basalt_load_f32(k_norm, j + half_d);
                const float cv = basalt_load_f32(rope_cos, rope_base + j);
                const float sv = basalt_load_f32(rope_sin, rope_base + j);
                k_out[out_base + j] = df2_draft_narrow<T>(fma(x0, cv, -(x1 * sv)));
                k_out[out_base + j + half_d] = df2_draft_narrow<T>(fma(x0, sv, x1 * cv));
            }
        } else {
            const ulong h = h_global - hq - hkv;
            const ulong out_base = (h * r_len + r) * d_len;
            for (ulong c = ulong(tid); c < d_len; c += 128ul) {
                v_out[out_base + c] = df2_draft_narrow<T>(basalt_load_f32(qkv, in_base + c));
            }
        }
        """

    static let commitRingContextKVSource = """
        const uint tid = thread_index_in_threadgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const ulong slot = ulong(threadgroup_position_in_grid.y);
        const ulong h = ulong(threadgroup_position_in_grid.z);
        const ulong ring_cap = ulong(basalt_load_u32(meta, 0ul));
        const ulong hkv = ulong(basalt_load_u32(meta, 1ul));
        const ulong d_len = ulong(basalt_load_u32(meta, 2ul));
        const ulong start_slot = ulong(basalt_load_u32(meta, 3ul));
        const ulong valid_rows = ulong(basalt_load_u32(meta, 4ul));
        const ulong rope_stride = ulong(basalt_load_u32(meta, 5ul));
        const float eps = as_type<float>(basalt_load_u32(meta, 6ul));

        const ulong dist = (slot >= start_slot) ? (slot - start_slot) : (slot + ring_cap - start_slot);
        const bool has_write = dist < valid_rows;
        const ulong r_win = has_write ? (dist + ((valid_rows - 1ul - dist) / ring_cap) * ring_cap) : 0ul;
        const ulong kv_stride = 2ul * hkv * d_len;
        const ulong k_in_base = r_win * kv_stride + h * d_len;
        const ulong v_in_base = r_win * kv_stride + (hkv + h) * d_len;
        const ulong ring_base = (slot * hkv + h) * d_len;

        float local_sq = 0.0f;
        if (has_write) {
            for (ulong c = ulong(tid); c < d_len; c += 128ul) {
                const float kv = basalt_load_f32(context_kv, k_in_base + c);
                local_sq = fma(kv, kv, local_sq);
            }
        }
        threadgroup float tg_sq[4];
        const float total_sq = df2_draft_sum(local_sq, tg_sq, lane, sg);
        const float inv_rms = df2_draft_inv_rms(total_sq, d_len, eps);
        if (has_write) {
            const ulong half_d = d_len >> 1ul;
            const ulong rope_base = r_win * rope_stride;
            for (ulong j = ulong(tid); j < half_d; j += 128ul) {
                const float x0 = basalt_load_f32(context_kv, k_in_base + j) * inv_rms * basalt_load_f32(k_norm, j);
                const float x1 = basalt_load_f32(context_kv, k_in_base + j + half_d) * inv_rms * basalt_load_f32(k_norm, j + half_d);
                const float cv = basalt_load_f32(rope_cos, rope_base + j);
                const float sv = basalt_load_f32(rope_sin, rope_base + j);
                out_keys[ring_base + j] = df2_draft_narrow<T>(fma(x0, cv, -(x1 * sv)));
                out_keys[ring_base + j + half_d] = df2_draft_narrow<T>(fma(x0, sv, x1 * cv));
            }
            for (ulong c = ulong(tid); c < d_len; c += 128ul) {
                out_values[ring_base + c] = df2_draft_narrow<T>(basalt_load_f32(context_kv, v_in_base + c));
            }
        } else {
            for (ulong c = ulong(tid); c < d_len; c += 128ul) {
                out_keys[ring_base + c] = df2_draft_narrow<T>(basalt_load_f32(ring_keys, ring_base + c));
                out_values[ring_base + c] = df2_draft_narrow<T>(basalt_load_f32(ring_values, ring_base + c));
            }
        }
        """
}
