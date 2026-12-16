import Foundation
import MLX

enum UzuEmbeddingPoolingMSL {
    static let header = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_math>
        using namespace metal;

        template <typename P>
        inline float uzu_load_f(P ptr, size_t idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline int64_t uzu_load_i64(P ptr, size_t idx) {
            return int64_t(ptr[idx]);
        }

        template <typename P>
        inline uint uzu_load_u8(P ptr, size_t idx) {
            return uint(uint8_t(ptr[idx]));
        }

        template <typename P>
        inline float uzu_load_i8_f(P ptr, size_t idx) {
            return float(int8_t(uint8_t(ptr[idx])));
        }

        template <typename P>
        inline uint uzu_read_packed_2(P ptr, size_t byte_base, uint elem_idx) {
            const uint b = uzu_load_u8(ptr, byte_base + size_t(elem_idx >> 2u));
            return (b >> (2u * (elem_idx & 3u))) & 0x3u;
        }

        template <typename P>
        inline uint uzu_read_packed_4(P ptr, size_t byte_base, uint elem_idx) {
            const uint b = uzu_load_u8(ptr, byte_base + size_t(elem_idx >> 1u));
            return (b >> (4u * (elem_idx & 1u))) & 0xFu;
        }

        template <typename PV, typename PS, typename PB, typename PZ>
        inline float uzu_decode_emb_elem(
            PV values,
            PS scales,
            PB biases,
            PZ zero_points,
            uint token_id,
            uint dim_idx,
            uint model_dim,
            uint group_size,
            float input_scale,
            int table_kind,
            int quant_bits,
            int quant_signed,
            int quant_method
        ) {
            if (table_kind == 0) {
                return uzu_load_f(values, size_t(token_id) * size_t(model_dim) + size_t(dim_idx)) * input_scale;
            }
            const uint num_groups = (model_dim + group_size - 1u) / group_size;
            const uint group_idx = dim_idx / group_size;
            const size_t scale_idx = size_t(token_id) * size_t(num_groups) + size_t(group_idx);
            const float scale = uzu_load_f(scales, scale_idx);
            const size_t row_bytes = (quant_bits == 2)
                ? size_t((model_dim + 3u) / 4u)
                : ((quant_bits == 4) ? size_t((model_dim + 1u) / 2u) : size_t(model_dim));
            const size_t row_base = size_t(token_id) * row_bytes;
            float code = 0.0f;
            if (quant_bits == 2) {
                code = float(uzu_read_packed_2(values, row_base, dim_idx));
            } else if (quant_bits == 4) {
                code = float(uzu_read_packed_4(values, row_base, dim_idx));
            } else if (quant_signed != 0) {
                code = uzu_load_i8_f(values, row_base + size_t(dim_idx));
            } else {
                code = float(uzu_load_u8(values, row_base + size_t(dim_idx)));
            }
            float bias = 0.0f;
            if (quant_method == 0) {
                bias = uzu_load_f(biases, scale_idx);
            } else if (quant_method == 1) {
                const size_t zp_bytes = (quant_bits == 2)
                    ? size_t((num_groups + 3u) / 4u)
                    : ((quant_bits == 4) ? size_t((num_groups + 1u) / 2u) : size_t(num_groups));
                const size_t zp_base = size_t(token_id) * zp_bytes;
                uint zp = 0u;
                if (quant_bits == 2) {
                    zp = uzu_read_packed_2(zero_points, zp_base, group_idx);
                } else if (quant_bits == 4) {
                    zp = uzu_read_packed_4(zero_points, zp_base, group_idx);
                } else {
                    zp = uzu_load_u8(zero_points, zp_base + size_t(group_idx));
                }
                bias = -scale * float(zp);
            } else {
                const float offset = (quant_bits == 2) ? 2.0f : ((quant_bits == 4) ? 8.0f : 128.0f);
                bias = -scale * offset;
            }
            return (scale * code + bias) * input_scale;
        }

        template <ushort LANES>
        inline float4 uzu_emb_hadamard_vec4(ushort lane_index, float4 v, uint hadamard_size) {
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

        inline float4 uzu_emb_hadamard_dispatch(ushort lane_index, float4 v, uint hadamard_size) {
            if (hadamard_size == 128u) {
                return uzu_emb_hadamard_vec4<32>(lane_index, v, 128u);
            }
            if (hadamard_size == 64u) {
                return uzu_emb_hadamard_vec4<16>(lane_index, v, 64u);
            }
            return uzu_emb_hadamard_vec4<8>(lane_index, v, 32u);
        }
        """

    static let embeddingLookupSource = """
        const uint batch_size = uint(dims[0]);
        const uint vocab_size = uint(dims[1]);
        const uint first_row = uint(dims[2]);
        const uint row_pos_count = uint(dims[3]);
        const uint model_dim = uint(dims[4]);
        const uint group_size = uint(dims[5]);
        const float input_scale = uzu_load_f(params, 0);

        const uint dim_idx = thread_position_in_grid.x;
        const uint batch_idx = thread_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        if (batch_idx >= batch_size) {
            return;
        }
        const uint max_dim_idx = (HADAMARD_SIZE != 0) ? (model_dim / 4u) : model_dim;
        if (HADAMARD_SIZE == 0 && dim_idx >= max_dim_idx) {
            return;
        }

        const uint first_dim = (HADAMARD_SIZE != 0) ? (dim_idx * 4u) : dim_idx;
        const size_t output_idx = size_t(batch_idx) * size_t(model_dim) + size_t(first_dim);

        int64_t pos = uzu_load_i64(token_ids, size_t(batch_idx));
        if (HAS_ROW_POSITIONS && pos >= 0 && uint64_t(pos) < uint64_t(row_pos_count)) {
            pos = uzu_load_i64(row_positions, size_t(pos));
        }
        const bool out_of_range = (pos < int64_t(first_row)) || (uint64_t(pos - int64_t(first_row)) >= uint64_t(vocab_size));

        if (HADAMARD_SIZE == 0) {
            if (out_of_range) {
                if (ZERO_BEYOND_ROWS) {
                    output[output_idx] = static_cast<T>(0.0f);
                }
                return;
            }
            const uint token_id = uint(pos - int64_t(first_row));
            const float decoded = uzu_decode_emb_elem(
                values, scales, biases, zero_points,
                token_id, dim_idx, model_dim, group_size, input_scale,
                TABLE_KIND, QUANT_BITS, QUANT_SIGNED, QUANT_METHOD
            );
            output[output_idx] = static_cast<T>(decoded);
            return;
        }

        const bool in_bounds = dim_idx < max_dim_idx;
        float4 loaded = float4(0.0f);
        if (in_bounds && !out_of_range) {
            const uint token_id = uint(pos - int64_t(first_row));
            for (uint k = 0u; k < 4u; ++k) {
                float dec = uzu_decode_emb_elem(
                    values, scales, biases, zero_points,
                    token_id, first_dim + k, model_dim, group_size, input_scale,
                    TABLE_KIND, QUANT_BITS, QUANT_SIGNED, QUANT_METHOD
                );
                if (TABLE_KIND == 1) {
                    dec = float(static_cast<T>(dec));
                }
                loaded[k] = dec;
            }
        }
        const float4 transformed = uzu_emb_hadamard_dispatch(ushort(lane), loaded, uint(HADAMARD_SIZE));
        if (in_bounds) {
            if (out_of_range) {
                if (ZERO_BEYOND_ROWS) {
                    for (uint k = 0u; k < 4u; ++k) {
                        output[output_idx + size_t(k)] = static_cast<T>(0.0f);
                    }
                }
            } else {
                for (uint k = 0u; k < 4u; ++k) {
                    const float fac = uzu_load_f(hadamard_factors, size_t(first_dim + k));
                    output[output_idx + size_t(k)] = static_cast<T>(transformed[k] * fac);
                }
            }
        }
        """

    static let mapTokenIDsSource = """
        const size_t count = size_t(uint(dims[0]));
        const int64_t vocab_size = int64_t(uint(dims[1]));
        const size_t i = size_t(thread_position_in_grid.x);
        if (i >= count) {
            return;
        }
        const int64_t id = uzu_load_i64(ids, i);
        if (id >= 0 && id < vocab_size) {
            output[i] = static_cast<TOUT>(uzu_load_i64(mapping, size_t(id)));
        } else {
            output[i] = static_cast<TOUT>(id);
        }
        """

    static let gatherVocabSource = """
        const uint vocab_size = uint(dims[0]);
        const uint columns = uint(dims[1]);
        const uint batch_size = uint(dims[2]);
        const uint token = thread_position_in_grid.x;
        const uint batch = thread_position_in_grid.y;
        if (token >= columns || batch >= batch_size) {
            return;
        }
        const int64_t row_pos = uzu_load_i64(row_positions, size_t(token));
        float val = 0.0f;
        if (row_pos >= 0 && uint64_t(row_pos) < uint64_t(vocab_size)) {
            val = uzu_load_f(packed, size_t(batch) * size_t(vocab_size) + size_t(row_pos));
            if (HAS_BIAS) {
                const size_t bias_idx = BIAS_BY_VOCAB ? size_t(row_pos) : size_t(token);
                val += uzu_load_f(bias, bias_idx);
            }
        }
        output[size_t(batch) * size_t(columns) + size_t(token)] = static_cast<T>(val);
        """

    static let poolingSource = """
        const uint seq_len = uint(dims[0]);
        const uint hidden_dim = uint(dims[1]);
        const uint batch_size = uint(dims[2]);
        const uint dim_idx = thread_position_in_grid.x;
        const uint batch_idx = thread_position_in_grid.y;
        if (dim_idx >= hidden_dim || batch_idx >= batch_size) {
            return;
        }

        const size_t seq_base = size_t(batch_idx) * size_t(seq_len) * size_t(hidden_dim) + size_t(dim_idx);
        const size_t mask_base = size_t(batch_idx) * size_t(seq_len);
        const size_t out_idx = size_t(batch_idx) * size_t(hidden_dim) + size_t(dim_idx);

        if (POOL_MODE == 0) {
            float sum = 0.0f;
            float weight_sum = 0.0f;
            for (uint t = 0u; t < seq_len; ++t) {
                const float w = HAS_MASK ? metal::max(0.0f, uzu_load_f(mask, mask_base + size_t(t))) : 1.0f;
                if (w > 0.0f) {
                    sum = fma(w, uzu_load_f(input, seq_base + size_t(t) * size_t(hidden_dim)), sum);
                    weight_sum += w;
                }
            }
            output[out_idx] = static_cast<T>(weight_sum > 0.0f ? (sum / weight_sum) : 0.0f);
        } else if (POOL_MODE == 1) {
            if (!HAS_MASK) {
                output[out_idx] = static_cast<T>(uzu_load_f(input, seq_base + size_t(seq_len - 1u) * size_t(hidden_dim)));
                return;
            }
            bool found = false;
            uint selected = 0u;
            for (uint rev = 0u; rev < seq_len; ++rev) {
                const uint t = seq_len - 1u - rev;
                if (uzu_load_f(mask, mask_base + size_t(t)) > 0.0f) {
                    selected = t;
                    found = true;
                    break;
                }
            }
            output[out_idx] = static_cast<T>(found ? uzu_load_f(input, seq_base + size_t(selected) * size_t(hidden_dim)) : 0.0f);
        } else {
            if (!HAS_MASK) {
                output[out_idx] = static_cast<T>(uzu_load_f(input, seq_base));
                return;
            }
            bool found = false;
            uint selected = 0u;
            for (uint t = 0u; t < seq_len; ++t) {
                if (uzu_load_f(mask, mask_base + size_t(t)) > 0.0f) {
                    selected = t;
                    found = true;
                    break;
                }
            }
            output[out_idx] = static_cast<T>(found ? uzu_load_f(input, seq_base + size_t(selected) * size_t(hidden_dim)) : 0.0f);
        }
        """
}
