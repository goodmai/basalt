import Foundation
import MLX

enum UzuShortConvMSL {
    static let header = """
        #include <metal_stdlib>
        using namespace metal;

        template <typename P>
        inline float uzu_load_f(P ptr, size_t idx) {
            return float(ptr[idx]);
        }
        """

    static let packSource = """
        const uint model_dim = uint(dims[0]);
        const uint seq_len = uint(dims[1]);
        const uint in_proj_stride = uint(dims[2]);
        const uint state_stride = uint(dims[3]);
        const uint tap_count = uint(dims[4]);
        const uint batch_size = uint(dims[5]);

        const uint channel_idx = thread_position_in_grid.x;
        const uint row_idx = thread_position_in_grid.y;
        const uint batch_idx = thread_position_in_grid.z;
        if (channel_idx >= model_dim || row_idx >= tap_count + seq_len || batch_idx >= batch_size) {
            return;
        }

        const size_t padded_offset = (size_t(batch_idx) * size_t(tap_count + seq_len) + size_t(row_idx)) * size_t(model_dim) + size_t(channel_idx);
        if (row_idx < tap_count) {
            if (HAS_STATE) {
                const size_t state_idx = (size_t(batch_idx) * size_t(model_dim) + size_t(channel_idx)) * size_t(state_stride) + size_t(row_idx);
                padded[padded_offset] = static_cast<T>(uzu_load_f(state_in, state_idx));
            } else {
                padded[padded_offset] = static_cast<T>(0.0f);
            }
        } else {
            const uint token = row_idx - tap_count;
            const size_t in_proj_idx = (size_t(batch_idx) * size_t(seq_len) + size_t(token)) * size_t(in_proj_stride) + size_t(channel_idx);
            const float pre_gate = uzu_load_f(in_proj, in_proj_idx);
            const float x_in = uzu_load_f(in_proj, in_proj_idx + size_t(2u * model_dim));
            padded[padded_offset] = static_cast<T>(x_in * pre_gate);
        }
        """

    static let prefillSource = """
        const uint model_dim = uint(dims[0]);
        const uint seq_len = uint(dims[1]);
        const uint kernel_size = uint(dims[2]);
        const uint in_proj_stride = uint(dims[3]);
        const uint state_stride = uint(dims[4]);
        const uint batch_size = uint(dims[5]);

        const uint tap_count = kernel_size > 0u ? kernel_size - 1u : 0u;
        const uint channel_idx = thread_position_in_grid.x;
        const uint token_idx = thread_position_in_grid.y;
        const uint batch_idx = thread_position_in_grid.z;
        if (channel_idx >= model_dim || token_idx >= seq_len + tap_count || batch_idx >= batch_size) {
            return;
        }

        const size_t padded_batch_base = size_t(batch_idx) * size_t(tap_count + seq_len) * size_t(model_dim) + size_t(channel_idx);
        if (token_idx < seq_len) {
            const size_t w_base = size_t(channel_idx) * size_t(kernel_size);
            float acc = HAS_BIAS ? uzu_load_f(b, size_t(channel_idx)) : 0.0f;
            for (uint tap = 0u; tap < kernel_size; ++tap) {
                const float sample = uzu_load_f(padded, padded_batch_base + size_t(token_idx + tap) * size_t(model_dim));
                acc = fma(uzu_load_f(w, w_base + size_t(tap)), sample, acc);
            }
            const size_t in_proj_idx = (size_t(batch_idx) * size_t(seq_len) + size_t(token_idx)) * size_t(in_proj_stride) + size_t(channel_idx);
            const float post_gate = uzu_load_f(in_proj, in_proj_idx + size_t(model_dim));
            const size_t out_idx = (size_t(batch_idx) * size_t(seq_len) + size_t(token_idx)) * size_t(model_dim) + size_t(channel_idx);
            out[out_idx] = static_cast<T>(acc * post_gate);
        } else if (tap_count > 0u && state_stride >= tap_count) {
            const uint tap = token_idx - seq_len;
            const size_t state_idx = (size_t(batch_idx) * size_t(model_dim) + size_t(channel_idx)) * size_t(state_stride) + size_t(tap);
            next_state[state_idx] = static_cast<T>(uzu_load_f(padded, padded_batch_base + size_t(seq_len + tap) * size_t(model_dim)));
        }
        """

    static let decodeSource = """
        const uint model_dim = uint(dims[0]);
        const uint kernel_size = uint(dims[1]);
        const uint in_proj_stride = uint(dims[2]);
        const uint state_stride = uint(dims[3]);
        const uint batch_size = uint(dims[4]);

        const uint channel_idx = thread_position_in_grid.x;
        const uint batch_idx = thread_position_in_grid.y;
        if (channel_idx >= model_dim || batch_idx >= batch_size) {
            return;
        }

        const uint tap_count = kernel_size > 0u ? kernel_size - 1u : 0u;
        const size_t state_offset = (size_t(batch_idx) * size_t(model_dim) + size_t(channel_idx)) * size_t(state_stride);
        const size_t w_base = size_t(channel_idx) * size_t(kernel_size);
        const size_t in_proj_idx = size_t(batch_idx) * size_t(in_proj_stride) + size_t(channel_idx);

        const float pre_gate = uzu_load_f(in_proj, in_proj_idx);
        const float post_gate = uzu_load_f(in_proj, in_proj_idx + size_t(model_dim));
        const float x_in = uzu_load_f(in_proj, in_proj_idx + size_t(2u * model_dim));
        const float x = x_in * pre_gate;

        float acc = HAS_BIAS ? uzu_load_f(b, size_t(channel_idx)) : 0.0f;
        for (uint tap = 0u; tap < tap_count; ++tap) {
            const float sample = HAS_STATE ? uzu_load_f(state_in, state_offset + size_t(tap)) : 0.0f;
            acc = fma(uzu_load_f(w, w_base + size_t(tap)), sample, acc);
        }
        if (kernel_size > 0u) {
            acc = fma(uzu_load_f(w, w_base + size_t(tap_count)), x, acc);
        }
        out[size_t(batch_idx) * size_t(model_dim) + size_t(channel_idx)] = static_cast<T>(acc * post_gate);

        if (tap_count > 0u && state_stride >= tap_count) {
            for (uint tap = 0u; tap < tap_count - 1u; ++tap) {
                const float shifted = HAS_STATE ? uzu_load_f(state_in, state_offset + size_t(tap + 1u)) : 0.0f;
                next_state[state_offset + size_t(tap)] = static_cast<T>(shifted);
            }
            next_state[state_offset + size_t(tap_count - 1u)] = static_cast<T>(x);
        }
        """

    static let decodeRingSource = """
        const uint model_dim = uint(dims[0]);
        const uint kernel_size = uint(dims[1]);
        const uint in_proj_stride = uint(dims[2]);
        const uint state_capacity = uint(dims[3]);
        const uint ring_offset = uint(dims[4]);
        const uint batch_size = uint(dims[5]);

        const uint channel_idx = thread_position_in_grid.x;
        const uint batch_idx = thread_position_in_grid.y;
        if (channel_idx >= model_dim || batch_idx >= batch_size) {
            return;
        }

        const uint tap_count = kernel_size > 0u ? kernel_size - 1u : 0u;
        const size_t state_offset = (size_t(batch_idx) * size_t(model_dim) + size_t(channel_idx)) * size_t(state_capacity);
        const size_t w_base = size_t(channel_idx) * size_t(kernel_size);
        const size_t in_proj_idx = size_t(batch_idx) * size_t(in_proj_stride) + size_t(channel_idx);

        const float pre_gate = uzu_load_f(in_proj, in_proj_idx);
        const float post_gate = uzu_load_f(in_proj, in_proj_idx + size_t(model_dim));
        const float x_in = uzu_load_f(in_proj, in_proj_idx + size_t(2u * model_dim));
        const float x = x_in * pre_gate;

        float acc = HAS_BIAS ? uzu_load_f(b, size_t(channel_idx)) : 0.0f;
        for (uint tap = 0u; tap < tap_count; ++tap) {
            const uint slot = (ring_offset + state_capacity - tap_count + tap) % state_capacity;
            const float sample = uzu_load_f(state_in, state_offset + size_t(slot));
            acc = fma(uzu_load_f(w, w_base + size_t(tap)), sample, acc);
        }
        if (kernel_size > 0u) {
            acc = fma(uzu_load_f(w, w_base + size_t(tap_count)), x, acc);
        }
        out[size_t(batch_idx) * size_t(model_dim) + size_t(channel_idx)] = static_cast<T>(acc * post_gate);

        if (state_capacity > 0u) {
            for (uint slot = 0u; slot < state_capacity; ++slot) {
                next_state[state_offset + size_t(slot)] = (slot == ring_offset)
                    ? static_cast<T>(x)
                    : static_cast<T>(uzu_load_f(state_in, state_offset + size_t(slot)));
            }
        }
        """

    static let separableCausalConvSource = """
        const uint model_dim = uint(dims[0]);
        const uint seq_len = uint(dims[1]);
        const uint kernel_size = uint(dims[2]);
        const uint group_size = uint(dims[3]);
        const uint coeff_stride = uint(dims[4]);
        const uint batch_size = uint(dims[5]);

        const uint channel = thread_position_in_grid.x;
        const uint token = thread_position_in_grid.y;
        const uint batch_idx = thread_position_in_grid.z;
        if (channel >= model_dim || token >= seq_len || batch_idx >= batch_size) {
            return;
        }

        const uint num_groups = model_dim / group_size;
        const uint group = channel / group_size;
        const uint available = min(kernel_size, token + 1u);
        const size_t x_batch = size_t(batch_idx) * size_t(seq_len) * size_t(model_dim);
        const size_t c_batch = size_t(batch_idx) * size_t(seq_len) * size_t(coeff_stride);
        const size_t w_row = size_t(channel) * size_t(kernel_size);

        float acc = HAS_BIAS ? uzu_load_f(b, size_t(channel)) : 0.0f;
        for (uint back = 0u; back < available; ++back) {
            const uint input_token = token - back;
            const uint stored_w = kernel_size - 1u - back;
            const float w_val = uzu_load_f(w, w_row + size_t(stored_w));
            const size_t coeff_idx = c_batch + size_t(token) * size_t(coeff_stride) + size_t(back * num_groups + group);
            const float delta = uzu_load_f(coeff_deltas, coeff_idx);
            const float x_val = uzu_load_f(x, x_batch + size_t(input_token) * size_t(model_dim) + size_t(channel));
            acc = fma(w_val + delta, x_val, acc);
        }
        output[x_batch + size_t(token) * size_t(model_dim) + size_t(channel)] = static_cast<T>(acc);
        """
}
