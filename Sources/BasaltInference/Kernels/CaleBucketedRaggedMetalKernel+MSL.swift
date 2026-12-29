import MLX

enum CaleBucketedRaggedMetalMSL {
    static let threadsPerGroup = 128
    static let blockHidden = 128

    static let oneShotDecodeKernel = MLXFast.metalKernel(
        name: BucketedRaggedPlan.telemetryKernelName,
        inputNames: [
            "x",
            "gu_weight",
            "dn_weight",
            "remap",
            "active",
            "expert_ids",
            "routing_weights",
            "dims",
        ],
        outputNames: ["out"],
        source: oneShotDecodeSource,
        header: header,
        ensureRowContiguous: true
    )

    static let header = """
        #include <metal_stdlib>
        #include <metal_math>
        #include <metal_simdgroup>
        using namespace metal;

        template <typename Ptr>
        inline float cale_load_f32(Ptr ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename Ptr>
        inline int cale_load_i32(Ptr ptr, ulong idx) {
            return int(ptr[idx]);
        }

        template <typename Ptr>
        inline uint cale_load_u32(Ptr ptr, ulong idx) {
            return uint(ptr[idx]);
        }

        template <typename Ptr>
        inline uchar cale_load_u8(Ptr ptr, ulong idx) {
            return uchar(ptr[idx]);
        }

        inline bool cale_is_nan(float x) {
            const uint bits = as_type<uint>(x);
            return ((bits & 0x7F800000u) == 0x7F800000u) && ((bits & 0x007FFFFFu) != 0u);
        }

        template <typename T>
        inline T cale_narrow(float v) {
            return static_cast<T>(v);
        }

        template <>
        inline half cale_narrow<half>(float v) {
            return cale_is_nan(v)
                ? static_cast<half>(v)
                : static_cast<half>(metal::clamp(v, -65504.0f, 65504.0f));
        }

        inline float cale_silu(float x) {
            if (cale_is_nan(x)) { return NAN; }
            if (x >= 80.0f) { return x; }
            if (x <= -80.0f) { return 0.0f; }
            const float sig = metal::precise::divide(
                1.0f,
                1.0f + metal::precise::exp(metal::clamp(-x, -80.0f, 80.0f))
            );
            return x * sig;
        }
        """

    static let oneShotDecodeSource = """
        const ulong m_len = ulong(cale_load_u32(dims, 0ul));
        const ulong top_k = ulong(cale_load_u32(dims, 1ul));
        const ulong h_len = ulong(cale_load_u32(dims, 2ul));
        const ulong e_len = ulong(cale_load_u32(dims, 3ul));
        const ulong w_len = ulong(cale_load_u32(dims, 4ul));
        const ulong num_exp = ulong(cale_load_u32(dims, 5ul));
        const uint down_t = cale_load_u32(dims, 6ul);

        const ulong m = ulong(threadgroup_position_in_grid.z);
        const ulong d_block = ulong(threadgroup_position_in_grid.y);
        const uint tid = uint(thread_position_in_threadgroup.x);
        const uint lane = uint(thread_index_in_simdgroup);
        const uint sg = uint(simdgroup_index_in_threadgroup);

        const ulong d_base = d_block * 128ul;
        const bool valid_tg = (m < m_len) && (d_base < h_len);
        const ulong d_count = valid_tg
            ? ((h_len - d_base < 128ul) ? (h_len - d_base) : 128ul)
            : 0ul;

        threadgroup float tg_out[128];
        threadgroup float tg_h[128];
        threadgroup uchar tg_act[128];

        tg_out[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_tg) {
            const ulong x_base = m * h_len;
            const ulong gu_expert_stride = (2ul * w_len) * h_len;
            const ulong dn_expert_stride = h_len * w_len;

            for (ulong k_idx = 0ul; k_idx < top_k; ++k_idx) {
                const ulong rk_idx = m * top_k + k_idx;
                const int eid = cale_load_i32(expert_ids, rk_idx);
                const bool valid_eid = (eid >= 0) && (ulong(eid) < num_exp);
                const int local_e = valid_eid ? cale_load_i32(remap, ulong(eid)) : -1;
                const bool valid_local = valid_eid && (local_e >= 0) && (ulong(local_e) < e_len);

                if (valid_local) {
                    const float rw = cale_load_f32(routing_weights, rk_idx);
                    const ulong e_u = ulong(local_e);
                    const ulong act_base = e_u * w_len;
                    const ulong gu_base = e_u * gu_expert_stride;
                    const ulong dn_base = e_u * dn_expert_stride;

                    for (ulong w_base = 0ul; w_base < w_len; w_base += 128ul) {
                        const ulong tile_len = (w_len - w_base < 128ul) ? (w_len - w_base) : 128ul;

                        for (ulong wl = ulong(sg); wl < tile_len; wl += 4ul) {
                            const ulong w_idx = w_base + wl;
                            const uchar is_act = cale_load_u8(active, act_base + w_idx);
                            if (is_act == 0u) {
                                if (lane == 0u) {
                                    tg_act[wl] = 0u;
                                    tg_h[wl] = 0.0f;
                                }
                            } else {
                                const ulong g_row = gu_base + w_idx * h_len;
                                const ulong u_row = gu_base + (w_len + w_idx) * h_len;
                                float g_acc = 0.0f;
                                float u_acc = 0.0f;
                                for (ulong j = ulong(lane); j < h_len; j += 32ul) {
                                    const float xv = cale_load_f32(x, x_base + j);
                                    g_acc = fma(xv, cale_load_f32(gu_weight, g_row + j), g_acc);
                                    u_acc = fma(xv, cale_load_f32(gu_weight, u_row + j), u_acc);
                                }
                                const float g_sum = simd_sum(g_acc);
                                const float u_sum = simd_sum(u_acc);
                                if (lane == 0u) {
                                    tg_act[wl] = 1u;
                                    tg_h[wl] = cale_silu(g_sum) * u_sum;
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        if (down_t != 0u) {
                            for (ulong dl = ulong(sg); dl < d_count; dl += 4ul) {
                                const ulong d_idx = d_base + dl;
                                const ulong dn_row = dn_base + d_idx * w_len + w_base;
                                float dn_acc = 0.0f;
                                for (ulong wl = ulong(lane); wl < tile_len; wl += 32ul) {
                                    if (tg_act[wl] != 0u) {
                                        dn_acc = fma(tg_h[wl], cale_load_f32(dn_weight, dn_row + wl), dn_acc);
                                    }
                                }
                                const float dn_sum = simd_sum(dn_acc);
                                if (lane == 0u) {
                                    tg_out[dl] = fma(rw, dn_sum, tg_out[dl]);
                                }
                            }
                        } else {
                            const ulong dl = ulong(tid);
                            if (dl < d_count) {
                                const ulong d_idx = d_base + dl;
                                float dn_acc = 0.0f;
                                for (ulong wl = 0ul; wl < tile_len; ++wl) {
                                    if (tg_act[wl] != 0u) {
                                        const ulong dn_idx = dn_base + (w_base + wl) * h_len + d_idx;
                                        dn_acc = fma(tg_h[wl], cale_load_f32(dn_weight, dn_idx), dn_acc);
                                    }
                                }
                                tg_out[dl] = fma(rw, dn_acc, tg_out[dl]);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }

            const ulong dl = ulong(tid);
            if (dl < d_count) {
                out[x_base + d_base + dl] = cale_narrow<T>(tg_out[dl]);
            }
        }
        """
}
