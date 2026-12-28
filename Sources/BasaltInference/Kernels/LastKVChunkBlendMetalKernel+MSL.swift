import MLX

enum LastKVChunkBlendMetalMSL {
    static let blendKernel = MLXFast.metalKernel(
        name: LastKVChunkBlendMetalKernel.blendKernelName,
        inputNames: ["deep_k", "deep_v", "prev_k", "prev_v", "alpha", "deep_v_scale", "meta"],
        outputNames: ["out_k", "out_v"],
        source: blendSource,
        header: header,
        ensureRowContiguous: true
    )

    static let postRoPEQKNormKernel = MLXFast.metalKernel(
        name: LastKVChunkBlendMetalKernel.qkNormKernelName,
        inputNames: ["x", "weight", "params", "meta"],
        outputNames: ["out"],
        source: postRoPEQKNormSource,
        header: header,
        ensureRowContiguous: true
    )

    static let header = """
        #include <metal_stdlib>
        #include <metal_math>
        #include <metal_simdgroup>
        using namespace metal;

        template <typename P>
        inline float lkv_cb_load_f32(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline uint lkv_cb_load_u32(P ptr, ulong idx) {
            return uint(ptr[idx]);
        }

        inline bool lkv_cb_is_nan(float x) {
            const uint bits = as_type<uint>(x);
            return ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u);
        }

        template <typename T>
        inline T lkv_cb_narrow(float v) {
            return static_cast<T>(v);
        }

        template <>
        inline half lkv_cb_narrow<half>(float v) {
            return lkv_cb_is_nan(v)
                ? static_cast<half>(v)
                : static_cast<half>(metal::clamp(v, -65504.0f, 65504.0f));
        }

        inline float lkv_cb_sigmoid(float x) {
            if (lkv_cb_is_nan(x)) { return NAN; }
            if (x >= 80.0f) { return 1.0f; }
            if (x <= -80.0f) { return 0.0f; }
            return metal::precise::divide(
                1.0f,
                1.0f + metal::precise::exp(metal::clamp(-x, -80.0f, 80.0f))
            );
        }
        """

    static let blendSource = """
        const ulong b = ulong(thread_position_in_grid.z);
        const ulong h = ulong(thread_position_in_grid.y);
        const ulong b_len = ulong(lkv_cb_load_u32(meta, 0ul));
        const ulong h_len = ulong(lkv_cb_load_u32(meta, 1ul));
        const ulong t_len = ulong(lkv_cb_load_u32(meta, 2ul));
        const ulong d_len = ulong(lkv_cb_load_u32(meta, 3ul));
        const ulong stride = ulong(lkv_cb_load_u32(meta, 4ul));
        if (b >= b_len || h >= h_len || stride == 0ul) { return; }
        const ulong td = t_len * d_len;
        const ulong total_elems = b_len * h_len * td;
        const ulong slice_base = (b * h_len + h) * td;
        const float a = lkv_cb_sigmoid(lkv_cb_load_f32(alpha, h));
        const float one_minus_a = 1.0f - a;
        const float s = lkv_cb_load_f32(deep_v_scale, h);
        for (ulong elem = ulong(thread_position_in_grid.x); elem < td; elem += stride) {
            const ulong idx = slice_base + elem;
            if (idx >= total_elems) { break; }
            const float dk = lkv_cb_load_f32(deep_k, idx);
            const float pk = lkv_cb_load_f32(prev_k, idx);
            const float dv = lkv_cb_load_f32(deep_v, idx);
            const float pv = lkv_cb_load_f32(prev_v, idx);
            out_k[idx] = lkv_cb_narrow<T>(fma(a, dk, one_minus_a * pk));
            out_v[idx] = lkv_cb_narrow<T>(fma(a, s * dv, one_minus_a * pv));
        }
        """

    static let postRoPEQKNormSource = """
        const ulong b_len = ulong(lkv_cb_load_u32(meta, 0ul));
        const ulong h_len = ulong(lkv_cb_load_u32(meta, 1ul));
        const ulong t_len = ulong(lkv_cb_load_u32(meta, 2ul));
        const ulong d_len = ulong(lkv_cb_load_u32(meta, 3ul));
        const uint nsg = lkv_cb_load_u32(meta, 4ul);

        const ulong bh = ulong(threadgroup_position_in_grid.z);
        const ulong t_idx = ulong(threadgroup_position_in_grid.y);
        const uint tid = uint(thread_position_in_threadgroup.x);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint sg = uint(simdgroup_index_in_threadgroup);

        const ulong bh_len = b_len * h_len;
        const bool valid_row = (bh < bh_len) && (t_idx < t_len);
        const ulong row = bh * t_len + t_idx;
        const ulong total_elems = bh_len * t_len * d_len;
        const ulong row_base = row * d_len;
        const ulong idx = row_base + ulong(tid);
        const bool active = valid_row && (ulong(tid) < d_len) && (idx < total_elems);

        float xv = 0.0f;
        float sq = 0.0f;
        if (active) {
            xv = lkv_cb_load_f32(x, idx);
            sq = xv * xv;
        }

        const float sg_sq = simd_sum(sq);
        threadgroup float tg_sq[8];
        threadgroup float shared_inv_rms;
        if (lane == 0u && sg < 8u) {
            tg_sq[sg] = sg_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint clamped_nsg = (nsg < 8u) ? nsg : 8u;
            const float part = (lane < clamped_nsg) ? tg_sq[lane] : 0.0f;
            const float total_sq = simd_sum(part);
            if (lane == 0u) {
                const float eps = lkv_cb_load_f32(params, 0ul);
                const float denom_d = (d_len > 0ul) ? float(d_len) : 1.0f;
                const float mean_sq = metal::precise::divide(total_sq, denom_d);
                const float denom = mean_sq + eps;
                shared_inv_rms = lkv_cb_is_nan(denom)
                    ? NAN
                    : ((denom > 0.0f) ? metal::precise::rsqrt(denom) : 0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = shared_inv_rms;
        if (active) {
            const float w = lkv_cb_load_f32(weight, ulong(tid));
            out[idx] = lkv_cb_narrow<T>(xv * inv_rms * w);
        }
        """
}
