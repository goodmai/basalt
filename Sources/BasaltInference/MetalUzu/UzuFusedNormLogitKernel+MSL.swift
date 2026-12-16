import Foundation
import MLX

enum UzuFusedNormLogitMSL {
    static let header = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_math>
        using namespace metal;

        template <typename P>
        inline float uzu_load_f(P ptr, size_t idx) {
            return float(ptr[idx]);
        }

        template <ushort LANES>
        inline float4 uzu_hadamard_vec4(ushort lane_index, float4 v, uint hadamard_size) {
            float vals[4] = { v.x, v.y, v.z, v.w };
            for (ushort stride = 1; stride < 4; stride <<= 1) {
                for (ushort idx = 0; idx < 4; ++idx) {
                    if (!(idx & stride)) {
                        const float a = vals[idx];
                        const float b = vals[idx + stride];
                        vals[idx] = b + a;
                        vals[idx + stride] = a - b;
                    }
                }
            }
            float4 vec_val = float4(vals[0], vals[1], vals[2], vals[3]);
            for (ushort lane_stride = 1; lane_stride < LANES; lane_stride <<= 1) {
                const float4 partner = simd_shuffle_xor(vec_val, lane_stride);
                const float sign = (lane_index & lane_stride) ? -1.0f : 1.0f;
                vec_val = fma(vec_val, float4(sign), partner);
            }
            return vec_val / metal::sqrt(float(hadamard_size));
        }

        inline float4 uzu_hadamard_dispatch(ushort lane_index, float4 v, uint hadamard_size) {
            if (hadamard_size == 128u) {
                return uzu_hadamard_vec4<32>(lane_index, v, 128u);
            }
            if (hadamard_size == 64u) {
                return uzu_hadamard_vec4<16>(lane_index, v, 64u);
            }
            return uzu_hadamard_vec4<8>(lane_index, v, 32u);
        }
        """

    static let normSource = """
        constexpr uint BLOCK_SIZE = 256u;
        constexpr uint NUM_SG = 8u;
        const uint rows = uint(dims[0]);
        const uint element_count = uint(dims[1]);
        const uint mixture_size = uint(dims[2]);
        const float epsilon = uzu_load_f(params, 0);
        const float scale_offset = uzu_load_f(params, 1);

        const uint row_idx = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = sg * 32u + lane;
        if (row_idx >= rows) {
            return;
        }

        threadgroup float shared_sum[NUM_SG];
        threadgroup float shared_sq[NUM_SG];
        const size_t row_base = size_t(row_idx) * size_t(element_count);
        const size_t affine_base = size_t(row_idx % mixture_size) * size_t(element_count);

        float thread_sum = 0.0f;
        float thread_sq = 0.0f;
        for (uint i = tid; i < element_count; i += BLOCK_SIZE) {
            float val = uzu_load_f(input, row_base + size_t(i));
            if (HAS_SHORTCUT) {
                if (RESIDUAL_ADD) {
                    val += uzu_load_f(shortcut, row_base + size_t(i));
                }
                shortcut_out[row_base + size_t(i)] = static_cast<T>(val);
            }
            if (SUBTRACT_MEAN) {
                thread_sum += val;
            }
            thread_sq = fma(val, val, thread_sq);
        }

        const float sg_sum = SUBTRACT_MEAN ? simd_sum(thread_sum) : 0.0f;
        const float sg_sq = simd_sum(thread_sq);
        if (lane == 0u) {
            shared_sum[sg] = sg_sum;
            shared_sq[sg] = sg_sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float part_sum = (lane < NUM_SG && SUBTRACT_MEAN) ? shared_sum[lane] : 0.0f;
            const float part_sq = (lane < NUM_SG) ? shared_sq[lane] : 0.0f;
            const float total_sum = SUBTRACT_MEAN ? simd_sum(part_sum) : 0.0f;
            const float total_sq = simd_sum(part_sq);
            if (lane == 0u) {
                const float mean_val = SUBTRACT_MEAN ? (total_sum / float(element_count)) : 0.0f;
                const float var_val = metal::max(0.0f, total_sq / float(element_count) - mean_val * mean_val);
                shared_sum[0] = mean_val;
                shared_sq[0] = metal::precise::rsqrt(var_val + epsilon);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float mean_val = shared_sum[0];
        const float rms_inv = shared_sq[0];

        if (HADAMARD_SIZE == 0u) {
            for (uint i = tid; i < element_count; i += BLOCK_SIZE) {
                float raw = uzu_load_f(input, row_base + size_t(i));
                if (HAS_SHORTCUT && RESIDUAL_ADD) {
                    raw += uzu_load_f(shortcut, row_base + size_t(i));
                }
                float normalized = (raw - mean_val) * rms_inv;
                if (HAS_SCALES) {
                    const float sc = uzu_load_f(scales, affine_base + size_t(i)) + scale_offset;
                    normalized = FULL_LAYER
                        ? (normalized * sc)
                        : float(static_cast<T>(normalized) * static_cast<T>(sc));
                }
                normalized = float(static_cast<T>(normalized));
                if (HAS_BIASES) {
                    normalized += uzu_load_f(biases, affine_base + size_t(i));
                }
                output[row_base + size_t(i)] = static_cast<T>(normalized);
            }
        } else {
            for (uint base = 0u; base < element_count; base += BLOCK_SIZE * 4u) {
                const uint first = base + tid * 4u;
                const bool in_bounds = first + 3u < element_count;
                float4 vals = float4(0.0f);
                if (in_bounds) {
                    for (uint k = 0u; k < 4u; ++k) {
                        const uint col = first + k;
                        float raw = uzu_load_f(input, row_base + size_t(col));
                        if (HAS_SHORTCUT && RESIDUAL_ADD) {
                            raw += uzu_load_f(shortcut, row_base + size_t(col));
                        }
                        float normalized = (raw - mean_val) * rms_inv;
                        if (HAS_SCALES) {
                            const float sc = uzu_load_f(scales, affine_base + size_t(col)) + scale_offset;
                            normalized = FULL_LAYER
                                ? (normalized * sc)
                                : float(static_cast<T>(normalized) * static_cast<T>(sc));
                        }
                        if (HAS_BIASES) {
                            normalized += uzu_load_f(biases, affine_base + size_t(col));
                        }
                        vals[k] = normalized * uzu_load_f(hadamard_factors, size_t(col));
                    }
                }
                const float4 transformed = uzu_hadamard_dispatch(ushort(lane), vals, HADAMARD_SIZE);
                if (in_bounds) {
                    for (uint k = 0u; k < 4u; ++k) {
                        output[row_base + size_t(first + k)] = static_cast<T>(transformed[k]);
                    }
                }
            }
        }
        """

    static let addBiasSource = """
        const size_t total = size_t(uint(dims[0])) * size_t(uint(dims[1]));
        const uint num_cols = uint(dims[1]);
        const size_t pos = size_t(thread_position_in_grid.x);
        if (pos >= total) {
            return;
        }
        const size_t col = pos % size_t(num_cols);
        output[pos] = static_cast<T>(uzu_load_f(input, pos) + uzu_load_f(bias, col));
        """

    static let addScaleSource = """
        const size_t total = size_t(uint(dims[0])) * size_t(uint(dims[1]));
        const uint num_cols = uint(dims[1]);
        const float scale = uzu_load_f(params, 0);
        const size_t pos = size_t(thread_position_in_grid.x);
        if (pos >= total) {
            return;
        }
        const float bias_val = HAS_BIAS ? uzu_load_f(bias, pos % size_t(num_cols)) : 0.0f;
        output[pos] = static_cast<T>((uzu_load_f(input, pos) + bias_val) * scale);
        """

    static let logitTransformSource = """
        const size_t total = size_t(uint(dims[0])) * size_t(uint(dims[1]));
        const uint num_cols = uint(dims[1]);
        const float scale = uzu_load_f(params, 0);
        const float soft_cap = uzu_load_f(params, 1);
        const size_t pos = size_t(thread_position_in_grid.x);
        if (pos >= total) {
            return;
        }
        float val = uzu_load_f(logits, pos);
        if (HAS_BIAS && !BIAS_AFTER_SCALE) {
            val += uzu_load_f(bias, pos % size_t(num_cols));
        }
        val *= scale;
        if (HAS_BIAS && BIAS_AFTER_SCALE) {
            val += uzu_load_f(bias, pos % size_t(num_cols));
        }
        if (HAS_SOFT_CAP) {
            const float scaled = val / soft_cap;
            const float th = (scaled > 20.0f) ? 1.0f : ((scaled < -20.0f) ? -1.0f : metal::precise::tanh(scaled));
            val = soft_cap * th;
        }
        output[pos] = static_cast<T>(val);
        """
}
