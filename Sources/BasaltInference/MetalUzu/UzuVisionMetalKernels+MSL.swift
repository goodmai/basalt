import Foundation
import MLX

enum UzuVisionMetalMSL {
    static let header = """
        #include <metal_stdlib>
        #include <metal_math>
        using namespace metal;

        template <typename P>
        inline float uzu_load_f(P ptr, size_t idx) {
            return float(ptr[idx]);
        }

        inline uint2 uzu_vision_patch_coords(uint row, uint grid_width, uint merge_size) {
            const uint block_size = merge_size * merge_size;
            const uint blocks_per_row = grid_width / merge_size;
            const uint block = row / block_size;
            const uint in_block = row % block_size;
            const uint y = (block / blocks_per_row) * merge_size + in_block / merge_size;
            const uint x = (block % blocks_per_row) * merge_size + in_block % merge_size;
            return uint2(x, y);
        }

        inline float uzu_vision_linspace(uint index, uint count, uint side) {
            if (count <= 1u) {
                return 0.0f;
            }
            const float end = float(side - 1u);
            const float step = end / float(count - 1u);
            return (index < count / 2u)
                ? (float(index) * step)
                : (end - float(count - index - 1u) * step);
        }
        """

    static let patchifySource = """
        const uint width = uint(dims[0]);
        const uint channels = uint(dims[1]);
        const uint patch_size = uint(dims[2]);
        const uint merge_size = uint(dims[3]);
        const uint temporal_patch_size = uint(dims[4]);
        const size_t total = size_t(uint(dims[5])) * size_t(uint(dims[6]));
        const float pixel_scale = uzu_load_f(params, 0);

        const size_t out_idx = size_t(thread_position_in_grid.x);
        if (out_idx >= total) {
            return;
        }

        const uint patch_area = patch_size * patch_size;
        const uint patch_dim = channels * temporal_patch_size * patch_area;
        const uint patch_row = uint(out_idx / size_t(patch_dim));
        const uint patch_col = uint(out_idx % size_t(patch_dim));

        const uint channel = patch_col / (temporal_patch_size * patch_area);
        const uint rem = patch_col % patch_area;
        const uint y_in_patch = rem / patch_size;
        const uint x_in_patch = rem % patch_size;

        const uint grid_width = width / patch_size;
        const uint2 pos = uzu_vision_patch_coords(patch_row, grid_width, merge_size);
        const uint y = pos.y * patch_size + y_in_patch;
        const uint x = pos.x * patch_size + x_in_patch;

        const size_t pixel_idx = (size_t(y) * size_t(width) + size_t(x)) * size_t(channels) + size_t(channel);
        const float pixel = uzu_load_f(pixels, pixel_idx) * pixel_scale;
        const float mean_v = uzu_load_f(image_mean, size_t(channel));
        const float std_v = uzu_load_f(image_std, size_t(channel));
        const float normalized = (pixel - mean_v) / std_v;
        patches[out_idx] = static_cast<TOUT>(normalized);
        """

    static let positionEmbeddingSource = """
        const uint side = uint(dims[0]);
        const uint grid_width = uint(dims[1]);
        const uint grid_height = uint(dims[2]);
        const uint merge_size = uint(dims[3]);
        const uint model_dim = uint(dims[4]);
        const uint rows_per_batch = grid_width * grid_height;
        const size_t total = size_t(uint(dims[5])) * size_t(model_dim);

        const size_t out_idx = size_t(thread_position_in_grid.x);
        if (out_idx >= total) {
            return;
        }

        const uint global_row = uint(out_idx / size_t(model_dim));
        const uint row = global_row % rows_per_batch;
        const uint channel = uint(out_idx % size_t(model_dim));

        const uint2 pos = uzu_vision_patch_coords(row, grid_width, merge_size);
        const float y = uzu_vision_linspace(pos.y, grid_height, side);
        const float x = uzu_vision_linspace(pos.x, grid_width, side);
        const uint y_floor = uint(y);
        const uint x_floor = uint(x);
        const uint y_ceil = min(y_floor + 1u, side - 1u);
        const uint x_ceil = min(x_floor + 1u, side - 1u);

        const float dy = y - float(y_floor);
        const float dx = x - float(x_floor);
        const float w00 = (1.0f - dy) * (1.0f - dx);
        const float w01 = (1.0f - dy) * dx;
        const float w10 = dy * (1.0f - dx);
        const float w11 = dy * dx;

        const size_t c00 = size_t(y_floor * side + x_floor) * size_t(model_dim) + size_t(channel);
        const size_t c01 = size_t(y_floor * side + x_ceil) * size_t(model_dim) + size_t(channel);
        const size_t c10 = size_t(y_ceil * side + x_floor) * size_t(model_dim) + size_t(channel);
        const size_t c11 = size_t(y_ceil * side + x_ceil) * size_t(model_dim) + size_t(channel);

        float emb = w00 * uzu_load_f(table, c00);
        emb = fma(w01, uzu_load_f(table, c01), emb);
        emb = fma(w10, uzu_load_f(table, c10), emb);
        emb = fma(w11, uzu_load_f(table, c11), emb);

        output[out_idx] = static_cast<T>(uzu_load_f(stream, out_idx) + emb);
        """

    static let headPaddingSource = """
        const uint input_head_dim = uint(dims[0]);
        const uint output_head_dim = uint(dims[1]);
        const size_t total = size_t(uint(dims[2])) * size_t(output_head_dim);

        const size_t out_idx = size_t(thread_position_in_grid.x);
        if (out_idx >= total) {
            return;
        }

        const size_t head = out_idx / size_t(output_head_dim);
        const uint channel = uint(out_idx % size_t(output_head_dim));
        if (channel < input_head_dim) {
            output[out_idx] = static_cast<T>(uzu_load_f(input, head * size_t(input_head_dim) + size_t(channel)));
        } else {
            output[out_idx] = static_cast<T>(0.0f);
        }
        """
}
