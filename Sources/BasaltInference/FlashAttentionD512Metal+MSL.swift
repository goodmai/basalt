import Foundation
import MLX

extension FlashAttentionD512Metal {
    static let tileSoftmaxMetalKernel = MLXFast.metalKernel(
        name: "basalt_flash_d512_tile_softmax",
        inputNames: ["scores", "mask", "m_in", "l_in", "params", "shapes"],
        outputNames: ["probs", "m_out", "l_out", "alpha_out"],
        source: FlashAttentionD512MSL.softmaxSource,
        header: FlashAttentionD512MSL.header,
        ensureRowContiguous: false
    )

    static let accumOMetalKernel = MLXFast.metalKernel(
        name: "basalt_flash_d512_accum_o",
        inputNames: ["o_prev", "pv_tile", "alpha", "l_cur", "m_cur", "shapes"],
        outputNames: ["o_out"],
        source: FlashAttentionD512MSL.accumOSource,
        header: FlashAttentionD512MSL.header,
        ensureRowContiguous: true
    )
}

private enum FlashAttentionD512MSL {
    static let header = """
        #include <metal_simdgroup>

        static inline float flash_d512_nan_max(float a, float b) {
            return (isnan(a) || isnan(b)) ? NAN : max(a, b);
        }

        static inline float flash_d512_simd_nan_max(float v) {
            v = flash_d512_nan_max(v, simd_shuffle_xor(v, ushort(16)));
            v = flash_d512_nan_max(v, simd_shuffle_xor(v, ushort(8)));
            v = flash_d512_nan_max(v, simd_shuffle_xor(v, ushort(4)));
            v = flash_d512_nan_max(v, simd_shuffle_xor(v, ushort(2)));
            v = flash_d512_nan_max(v, simd_shuffle_xor(v, ushort(1)));
            return v;
        }

        static inline float flash_d512_softcap(float score, float cap, float inv_cap) {
            const float x = score * inv_cap;
            if (isnan(x)) {
                return NAN;
            }
            const float t = (abs(x) > 20.0f) ? copysign(1.0f, x) : tanh(x);
            return cap * t;
        }
        """

    static let softmaxSource = """
        constexpr float kLog2E = 1.4426950408889634f;
        constexpr bool USE_PRE_LOG2 = (!HAS_MASK || BOOL_MASK) && (!HAS_SOFTCAP);
        constexpr int THREADS = 256;

        const int total_rows = shapes[0];
        const int k_cols = shapes[1];
        const int q_rows = shapes[2];
        const int q_start = shapes[3];
        const int k_start = shapes[4];
        const int causal_offset = shapes[5];
        const int H_q = shapes[6];

        const int row = int(threadgroup_position_in_grid.y);
        if (row >= total_rows) { return; }

        const int tid = int(thread_index_in_threadgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);

        const int local_q = row % q_rows;
        const int bh = row / q_rows;
        const int h_q = bh % H_q;
        const int b = bh / H_q;
        const int k_limit = DO_CAUSAL ? (causal_offset + q_start + local_q) : (k_start + k_cols - 1);

        const float scale = params[0];
        const float softcap = params[1];
        const float inv_softcap = params[2];
        const float score_scale = USE_PRE_LOG2 ? (scale * kLog2E) : scale;

        const int64_t s_row_base = int64_t(b) * scores_strides[0]
            + int64_t(h_q) * scores_strides[1]
            + int64_t(local_q) * scores_strides[2];
        const int64_t s_s3 = scores_strides[3];
        const int64_t m_row_base = HAS_MASK
            ? (int64_t(b) * mask_strides[0] + int64_t(h_q) * mask_strides[1] + int64_t(local_q) * mask_strides[2])
            : 0;
        const int64_t m_s3 = HAS_MASK ? mask_strides[3] : 0;

        float reg[8];
        float local_max = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = tid + i * THREADS;
            if (col < k_cols) {
                const bool valid = !DO_CAUSAL || ((k_start + col) <= k_limit);
                float v;
                if (!valid) {
                    v = -INFINITY;
                } else if (HAS_MASK && BOOL_MASK) {
                    const float mv = float(mask[m_row_base + int64_t(col) * m_s3]);
                    if (mv == 0.0f) {
                        v = -INFINITY;
                    } else {
                        v = float(scores[s_row_base + int64_t(col) * s_s3]) * score_scale;
                        if (HAS_SOFTCAP) {
                            v = flash_d512_softcap(v, softcap, inv_softcap);
                        }
                    }
                } else {
                    v = float(scores[s_row_base + int64_t(col) * s_s3]) * score_scale;
                    if (HAS_SOFTCAP) {
                        v = flash_d512_softcap(v, softcap, inv_softcap);
                    }
                    if (HAS_MASK) {
                        v += float(mask[m_row_base + int64_t(col) * m_s3]);
                    }
                }
                reg[i] = v;
                local_max = flash_d512_nan_max(local_max, v);
            }
        }

        threadgroup float sg_max[8];
        threadgroup float sg_sum[8];
        local_max = flash_d512_simd_nan_max(local_max);
        if (lane == 0) {
            sg_max[sg] = local_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tmax = sg_max[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                tmax = flash_d512_nan_max(tmax, sg_max[w]);
            }
            sg_max[0] = tmax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tile_max = sg_max[0];
        const float m_old = FIRST_TILE ? -INFINITY : m_in[row];
        const float l_old = FIRST_TILE ? 0.0f : l_in[row];
        const float m_new = FIRST_TILE ? tile_max : flash_d512_nan_max(m_old, tile_max);
        const bool bad_row = isnan(m_new);
        const bool active_row = bad_row || (m_new != -INFINITY);
        const float alpha = FIRST_TILE
            ? 0.0f
            : (bad_row
                ? NAN
                : ((m_old != -INFINITY && active_row)
                    ? (USE_PRE_LOG2 ? fast::exp2(m_old - m_new) : fast::exp2((m_old - m_new) * kLog2E))
                    : 0.0f));

        float local_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = tid + i * THREADS;
            if (col < k_cols) {
                const float p = bad_row
                    ? NAN
                    : ((active_row && reg[i] != -INFINITY)
                        ? (USE_PRE_LOG2
                            ? fast::exp2(reg[i] - m_new)
                            : fast::exp2((reg[i] - m_new) * kLog2E))
                        : 0.0f);
                reg[i] = p;
                local_sum += p;
            }
        }

        local_sum = simd_sum(local_sum);
        if (lane == 0) {
            sg_sum[sg] = local_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float tsum = sg_sum[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                tsum += sg_sum[w];
            }
            sg_sum[0] = tsum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tile_sum = sg_sum[0];
        const float l_new = FIRST_TILE ? tile_sum : (l_old * alpha + tile_sum);
        const float inv_l = SINGLE_TILE
            ? ((isnan(l_new) || isnan(m_new)) ? NAN : ((l_new > 0.0f) ? (1.0f / l_new) : 0.0f))
            : 1.0f;

        const size_t p_row_base = size_t(row) * size_t(k_cols);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int col = tid + i * THREADS;
            if (col < k_cols) {
                probs[p_row_base + size_t(col)] = static_cast<T>(SINGLE_TILE ? (reg[i] * inv_l) : reg[i]);
            }
        }

        if (tid == 0) {
            if (!SINGLE_TILE) {
                m_out[row] = m_new;
                l_out[row] = l_new;
                if (!FIRST_TILE) {
                    alpha_out[row] = alpha;
                }
            }
        }
        """

    static let accumOSource = """
        const int total_rows = shapes[0];
        const int head_dim = shapes[1];
        const int row = int(threadgroup_position_in_grid.y);
        if (row >= total_rows) { return; }

        const int tid = int(thread_index_in_threadgroup);
        const float a = alpha[row];
        const float l_val = FINAL_TILE ? l_cur[row] : 1.0f;
        const float m_val = FINAL_TILE ? m_cur[row] : 0.0f;
        const float inv_l = FINAL_TILE
            ? ((isnan(l_val) || isnan(m_val)) ? NAN : ((l_val > 0.0f) ? (1.0f / l_val) : 0.0f))
            : 1.0f;

        const size_t base = size_t(row) * size_t(head_dim) + size_t(tid) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float acc = o_prev[base + size_t(j)] * a + float(pv_tile[base + size_t(j)]);
            o_out[base + size_t(j)] = static_cast<OUT_T>(FINAL_TILE ? (acc * inv_l) : acc);
        }
        """
}
