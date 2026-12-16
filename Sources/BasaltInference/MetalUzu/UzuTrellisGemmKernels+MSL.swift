import MLX

enum UzuTrellisGemmMSL {
    static let header = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_simdgroup_matrix>
        #include <metal_math>
        using namespace metal;

        template <typename P>
        inline uint uzu_tg_u32(P ptr, ulong idx) {
            return uint(ptr[idx]);
        }

        template <typename P>
        inline uint8_t uzu_tg_u8(P ptr, ulong idx) {
            return uint8_t(ptr[idx]);
        }

        template <typename P>
        inline int8_t uzu_tg_i8(P ptr, ulong idx) {
            return int8_t(ptr[idx]);
        }

        template <typename P>
        inline int uzu_tg_i32(P ptr, ulong idx) {
            return int(ptr[idx]);
        }

        template <typename P>
        inline float uzu_tg_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        struct UzuTrellisFormatMSL {
            uint vector_width;
            uint transition_bits;
            uint restart_columns;
        };

        inline uint uzu_tr_block_bits(const UzuTrellisFormatMSL fmt, uint block_cols) {
            const uint state_count = block_cols / fmt.vector_width;
            return 16u + (state_count - 1u) * fmt.transition_bits;
        }

        inline uint uzu_tr_row_bytes(const UzuTrellisFormatMSL fmt, uint code_cols) {
            if (fmt.restart_columns == 0u) {
                return (uzu_tr_block_bits(fmt, code_cols) + 7u) >> 3u;
            }
            const uint stream_bits = (code_cols / fmt.restart_columns) * uzu_tr_block_bits(fmt, fmt.restart_columns);
            const uint stream_bytes = (stream_bits + 7u) >> 3u;
            return (stream_bytes + 15u) & ~15u;
        }

        inline uint uzu_tr_states_per_window(const UzuTrellisFormatMSL fmt) {
            const uint spl = 16u / fmt.vector_width;
            if (fmt.restart_columns == 0u) { return spl; }
            const uint bs = fmt.restart_columns / fmt.vector_width;
            return min(spl, 1u << ctz(bs));
        }

        inline uint uzu_tr_state_field(uint w0, uint w1, uint w2, uint first_bit) {
            const uint word = first_bit >> 5u;
            const uint bit = first_bit & 31u;
            const uint lo = (word == 0u) ? w0 : ((word == 1u) ? w1 : w2);
            uint val = lo >> bit;
            if (bit + 16u > 32u) {
                val |= ((word == 0u) ? w1 : w2) << (32u - bit);
            }
            return val & 0xFFFFu;
        }

        inline uint uzu_tr_hash_pre(uint code_state) {
            uint h = code_state * 0xCFCCB83Fu + 0x584B4AA3u;
            h ^= (h >> 16u);
            return h * 0x85EBCA6Bu;
        }

        inline uint uzu_tr_biased_weights(uint hash_bytes) {
            const uint nfs = hash_bytes - 3u * ((hash_bytes >> 2u) & 0x33333333u);
            const uint bfs = (nfs + (nfs >> 4u)) & 0x0F0F0F0Fu;
            const uint dither = ((hash_bytes & 0x0F0F0F0Fu) * 3u) & 0x0F0F0F0Fu;
            return (bfs << 3u) + dither;
        }

        inline uint uzu_tr_pair_weights(uint s0, uint s1) {
            const uint h0 = uzu_tr_hash_pre(s0);
            const uint h1 = uzu_tr_hash_pre(s1);
            const uint lo_h = (h0 & 0x0000FFFFu) | ((h1 & 0x0000FFFFu) << 16u);
            const uint hi_h = (h1 & 0xFFFF0000u) | ((h0 >> 16u) & 0x0000FFFFu);
            return uzu_tr_biased_weights(lo_h ^ hi_h);
        }

        template <typename PCode>
        inline uint4 uzu_tr_decode_quad(
            const UzuTrellisFormatMSL fmt,
            PCode codes,
            ulong row_start_byte,
            uint code_col,
            uint row_cols,
            ulong total_code_bytes
        ) {
            const uint tb = fmt.transition_bits;
            const uint ws = uzu_tr_states_per_window(fmt);
            const uint spl = 16u / fmt.vector_width;
            const uint spww = 4u / fmt.vector_width;
            const uint block_cols = fmt.restart_columns != 0u ? fmt.restart_columns : row_cols;
            const uint block_sz = uzu_tr_block_bits(fmt, block_cols);
            const uint bits_win = 16u + (ws - 1u) * tb;
            uint4 weights = uint4(0u);
            for (uint win = 0u; win < spl / ws; ++win) {
                const uint col = code_col + win * ws * fmt.vector_width;
                const uint blk = fmt.restart_columns != 0u ? (col / block_cols) : 0u;
                const uint sib = (col % block_cols) / fmt.vector_width;
                const uint first_bit = blk * block_sz + block_sz - 16u - (sib + ws - 1u) * tb;
                const ulong byte_idx = row_start_byte + ulong(first_bit >> 3u);
                const uint bit_off = first_bit & 7u;
                const uint max_bytes = (bit_off + bits_win + 7u) >> 3u;
                uint3 words = uint3(0u);
                for (uint bi = 0u; bi < max_bytes; ++bi) {
                    const ulong pos = byte_idx + ulong(bi);
                    const uint bval = (pos < total_code_bytes) ? uint(uzu_tg_u8(codes, pos)) : 0u;
                    const uint shifted = bval << ((bi & 3u) * 8u);
                    if (bi < 4u) { words.x |= shifted; }
                    else if (bi < 8u) { words.y |= shifted; }
                    else { words.z |= shifted; }
                }
                const uint w0 = (words.x >> bit_off) | ((words.y << 1u) << (31u - bit_off));
                const uint w1 = (words.y >> bit_off) | ((words.z << 1u) << (31u - bit_off));
                const uint w2 = words.z >> bit_off;
                for (uint out_i = 0u; out_i < ws / spww; ++out_i) {
                    const uint fsb = (ws - 1u - out_i * spww) * tb;
                    const uint s0 = uzu_tr_state_field(w0, w1, w2, fsb);
                    uint wval = 0u;
                    if (fmt.vector_width == 4u) {
                        const uint h = uzu_tr_hash_pre(s0);
                        wval = uzu_tr_biased_weights(h ^ (h >> 16u));
                    } else {
                        const uint s1 = uzu_tr_state_field(w0, w1, w2, fsb - tb);
                        wval = uzu_tr_pair_weights(s0, s1);
                    }
                    weights[win * (ws / spww) + out_i] = wval;
                }
            }
            return weights;
        }

        inline float4 uzu_bytes_to_float(uint word, float offset) {
            const half2 bias = half2(half(1024.0f + offset));
            const half2 even = as_type<half2>((word & 0x00FF00FFu) | 0x64006400u) - bias;
            const half2 odd = as_type<half2>(((word >> 8u) & 0x00FF00FFu) | 0x64006400u) - bias;
            return float4(float(even.x), float(odd.x), float(even.y), float(odd.y));
        }

        inline float4 uzu_int8_to_float(uint word) {
            return uzu_bytes_to_float(word ^ 0x80808080u, 128.0f);
        }

        template <typename PAct>
        inline uint4 uzu_load_act_quad(PAct activations, ulong base_byte) {
            uint4 res = uint4(0u);
            for (uint q = 0u; q < 4u; ++q) {
                uint w = 0u;
                for (uint b = 0u; b < 4u; ++b) {
                    w |= uint(uint8_t(uzu_tg_i8(activations, base_byte + ulong(q * 4u + b)))) << (8u * b);
                }
                res[q] = w;
            }
            return res;
        }
        """

    static let decodeSource = """
        const uint k = uzu_tg_u32(dims, 0ul);
        const uint n = uzu_tg_u32(dims, 1ul);
        const uint out_stride = uzu_tg_u32(dims, 2ul);
        const ulong total_code_bytes = ulong(uzu_tg_u32(dims, 3ul));
        const UzuTrellisFormatMSL fmt{uint(VW), uint(TB), uint(RC)};
        const uint rbytes = uzu_tr_row_bytes(fmt, k);
        const uint row_block = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint first_row = row_block * 32u + sg * 4u;

        float sums[BATCH][4];
        for (uint t = 0u; t < uint(BATCH); ++t) {
            for (uint r = 0u; r < 4u; ++r) { sums[t][r] = 0.0f; }
        }

        for (uint col = lane * 16u; col < k; col += 512u) {
            uint4 words[4];
            for (uint r = 0u; r < 4u; ++r) {
                const ulong rb = ulong(min(first_row + r, n - 1u)) * ulong(rbytes);
                words[r] = uzu_tr_decode_quad(fmt, codes, rb, col, k, total_code_bytes);
            }
            uint4 inputs[BATCH];
            for (uint t = 0u; t < uint(BATCH); ++t) {
                inputs[t] = uzu_load_act_quad(activations, ulong(t) * ulong(k) + ulong(col));
            }
            for (uint q = 0u; q < 4u; ++q) {
                float4 w_f[4];
                for (uint r = 0u; r < 4u; ++r) {
                    w_f[r] = uzu_bytes_to_float(words[r][q], 54.0f);
                }
                for (uint t = 0u; t < uint(BATCH); ++t) {
                    const float4 inp = uzu_int8_to_float(inputs[t][q]);
                    for (uint r = 0u; r < 4u; ++r) {
                        sums[t][r] = fma(w_f[r].x, inp.x, sums[t][r]);
                        sums[t][r] = fma(w_f[r].y, inp.y, sums[t][r]);
                        sums[t][r] = fma(w_f[r].z, inp.z, sums[t][r]);
                        sums[t][r] = fma(w_f[r].w, inp.w, sums[t][r]);
                    }
                }
            }
        }

        const float cb_scale = uzu_tg_f(codebook, 0ul);
        const float4 offsets = float4(
            uzu_tg_f(codebook, 1ul), uzu_tg_f(codebook, 2ul),
            uzu_tg_f(codebook, 3ul), uzu_tg_f(codebook, 4ul)
        );
        for (uint t = 0u; t < uint(BATCH); ++t) {
            const float4 cg = float4(
                uzu_tg_f(column_group_sums, ulong(t) * 4ul),
                uzu_tg_f(column_group_sums, ulong(t) * 4ul + 1ul),
                uzu_tg_f(column_group_sums, ulong(t) * 4ul + 2ul),
                uzu_tg_f(column_group_sums, ulong(t) * 4ul + 3ul)
            );
            const float offsets_dot = dot(cg, offsets);
            const float act_sc = uzu_tg_f(activation_scales, ulong(t));
            for (uint r = 0u; r < 4u; ++r) {
                const float level_dot = float(simd_sum(int(sums[t][r])));
                if (lane == 0u && first_row + r < n) {
                    const float r_sc = uzu_tg_f(row_scales, ulong(first_row + r));
                    output[ulong(t) * ulong(out_stride) + ulong(first_row + r)] =
                        static_cast<T>((level_dot * cb_scale + offsets_dot) * r_sc * act_sc);
                }
            }
        }
        """

    static let gatherSource = """
        const uint m = uzu_tg_u32(dims, 0ul);
        const uint n = uzu_tg_u32(dims, 1ul);
        const uint k = uzu_tg_u32(dims, 2ul);
        const uint out_stride = uzu_tg_u32(dims, 3ul);
        const uint first_g_row = uzu_tg_u32(dims, 4ul);
        const uint g_row_count = uzu_tg_u32(dims, 5ul);
        const ulong total_code_bytes = ulong(uzu_tg_u32(dims, 6ul));

        const UzuTrellisFormatMSL fmt{uint(VW), uint(TB), uint(RC)};
        const uint rbytes = uzu_tr_row_bytes(fmt, k);
        const uint elem_block = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint first_elem = elem_block * 32u + sg * 4u;

        uint tokens[4], cols[4], rows[4];
        bool live[4], in_win[4];
        for (uint e = 0u; e < 4u; ++e) {
            const uint flat = first_elem + e;
            live[e] = flat < (m * n);
            const uint idx = live[e] ? flat : (m * n - 1u);
            const uint g_idx = uzu_tg_u32(gather_indices, ulong(idx));
            const uint row = g_idx - first_g_row;
            tokens[e] = idx / n;
            cols[e] = idx % n;
            in_win[e] = live[e] && (row < g_row_count);
            rows[e] = in_win[e] ? row : 0u;
        }

        float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint col = lane * 16u; col < k; col += 512u) {
            for (uint e = 0u; e < 4u; ++e) {
                const uint4 wq = uzu_tr_decode_quad(fmt, codes, ulong(rows[e]) * ulong(rbytes), col, k, total_code_bytes);
                const uint4 iq = uzu_load_act_quad(activations, ulong(tokens[e]) * ulong(k) + ulong(col));
                for (uint q = 0u; q < 4u; ++q) {
                    sums[e] += dot(uzu_bytes_to_float(wq[q], 54.0f), uzu_int8_to_float(iq[q]));
                }
            }
        }

        const float cb_scale = uzu_tg_f(codebook, 0ul);
        const float4 offsets = float4(
            uzu_tg_f(codebook, 1ul), uzu_tg_f(codebook, 2ul),
            uzu_tg_f(codebook, 3ul), uzu_tg_f(codebook, 4ul)
        );
        for (uint e = 0u; e < 4u; ++e) {
            const float level_dot = float(simd_sum(int(sums[e])));
            if (lane == 0u && live[e]) {
                const ulong out_pos = ulong(tokens[e]) * ulong(out_stride) + ulong(cols[e]);
                if (in_win[e]) {
                    const uint tok = tokens[e];
                    const float4 cg = float4(
                        uzu_tg_f(column_group_sums, ulong(tok) * 4ul),
                        uzu_tg_f(column_group_sums, ulong(tok) * 4ul + 1ul),
                        uzu_tg_f(column_group_sums, ulong(tok) * 4ul + 2ul),
                        uzu_tg_f(column_group_sums, ulong(tok) * 4ul + 3ul)
                    );
                    const float d = level_dot * cb_scale + dot(cg, offsets);
                    output[out_pos] = static_cast<T>(
                        d * uzu_tg_f(row_scales, ulong(rows[e])) * uzu_tg_f(activation_scales, ulong(tok))
                    );
                } else {
                    output[out_pos] = static_cast<T>(0.0f);
                }
            }
        }
        """

    static let prefillGemmSource = """
        const uint m = uzu_tg_u32(dims, 0ul);
        const uint n = uzu_tg_u32(dims, 1ul);
        const uint k = uzu_tg_u32(dims, 2ul);
        const uint out_stride = uzu_tg_u32(dims, 3ul);
        const uint steps_per_part = uzu_tg_u32(dims, 4ul);
        const ulong total_code_bytes = ulong(uzu_tg_u32(dims, 5ul));

        const UzuTrellisFormatMSL fmt{uint(VW), uint(TB), uint(RC)};
        const uint rbytes = uzu_tr_row_bytes(fmt, k);
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint row_base = threadgroup_position_in_grid.x * 32u;
        const uint tok_base = threadgroup_position_in_grid.y * 32u;
        const uint part = threadgroup_position_in_grid.z;

        threadgroup half a_sh[32 * 40];
        threadgroup half b_sh[32 * 40];
        threadgroup float y_sh[32 * 32];

        const uint sg_m = (sg >> 1u) * 16u;
        const uint sg_n = (sg & 1u) * 16u;
        simdgroup_float8x8 acc[2][2];
        for (uint ti = 0u; ti < 2u; ++ti) {
            for (uint ni = 0u; ni < 2u; ++ni) {
                acc[ti][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }

        const uint k_start = part * steps_per_part * 32u;
        const uint k_end = min(k, k_start + steps_per_part * 32u);
        for (uint kb = k_start; kb < k_end; kb += 32u) {
            const uint t_loc = tid >> 2u;
            const uint k_loc = (tid & 3u) * 8u;
            const uint tok_g = tok_base + t_loc;
            const uint a_off = t_loc * 40u + k_loc;
            if (tok_g < m) {
                const ulong a_glob = ulong(tok_g) * ulong(k) + ulong(kb + k_loc);
                for (uint q = 0u; q < 8u; ++q) {
                    a_sh[a_off + q] = (kb + k_loc + q < k) ? half(int(uzu_tg_i8(activations, a_glob + ulong(q)))) : half(0.0h);
                }
            } else {
                for (uint q = 0u; q < 8u; ++q) { a_sh[a_off + q] = half(0.0h); }
            }

            if (tid < 64u) {
                const uint r_loc = tid >> 1u;
                const uint w_loc = (tid & 1u) * 16u;
                const uint row_g = row_base + r_loc;
                const uint b_off = r_loc * 40u + w_loc;
                if (row_g < n && kb + w_loc < k) {
                    const uint4 wq = uzu_tr_decode_quad(fmt, codes, ulong(row_g) * ulong(rbytes), kb + w_loc, k, total_code_bytes);
                    for (uint q = 0u; q < 4u; ++q) {
                        const uint word = wq[q];
                        for (uint c = 0u; c < 4u; ++c) {
                            const int unbiased = int((word >> (8u * c)) & 0xFFu) - 54;
                            b_sh[b_off + q * 4u + c] = half(unbiased);
                        }
                    }
                } else {
                    for (uint q = 0u; q < 16u; ++q) { b_sh[b_off + q] = half(0.0h); }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 a_mat[2], b_mat[2];
                for (uint ti = 0u; ti < 2u; ++ti) {
                    simdgroup_load(a_mat[ti], a_sh + (sg_m + ti * 8u) * 40u + ks, 40u, ulong2(0ul, 0ul), false);
                }
                for (uint ni = 0u; ni < 2u; ++ni) {
                    simdgroup_load(b_mat[ni], b_sh + (sg_n + ni * 8u) * 40u + ks, 40u, ulong2(0ul, 0ul), true);
                }
                for (uint ti = 0u; ti < 2u; ++ti) {
                    for (uint ni = 0u; ni < 2u; ++ni) {
                        simdgroup_multiply_accumulate(acc[ti][ni], a_mat[ti], b_mat[ni], acc[ti][ni]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint ti = 0u; ti < 2u; ++ti) {
            for (uint ni = 0u; ni < 2u; ++ni) {
                simdgroup_store(
                    acc[ti][ni], y_sh + (sg_m + ti * 8u) * 32u + (sg_n + ni * 8u), 32u, ulong2(0ul, 0ul), false
                );
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float cb_scale = uzu_tg_f(codebook, 0ul);
        const float4 offsets = float4(
            uzu_tg_f(codebook, 1ul), uzu_tg_f(codebook, 2ul),
            uzu_tg_f(codebook, 3ul), uzu_tg_f(codebook, 4ul)
        );
        for (uint j = tid; j < 1024u; j += 128u) {
            const uint t_loc = j >> 5u;
            const uint r_loc = j & 31u;
            const uint tok = tok_base + t_loc;
            const uint row = row_base + r_loc;
            if (tok < m && row < n) {
                const float raw_val = y_sh[t_loc * 32u + r_loc];
                if (SPLIT_K) {
                    partial_sums[(ulong(part) * ulong(m) + ulong(tok)) * ulong(n) + ulong(row)] = int(rint(raw_val));
                } else {
                    const float4 cg = float4(
                        uzu_tg_f(column_group_sums, ulong(tok) * 4ul),
                        uzu_tg_f(column_group_sums, ulong(tok) * 4ul + 1ul),
                        uzu_tg_f(column_group_sums, ulong(tok) * 4ul + 2ul),
                        uzu_tg_f(column_group_sums, ulong(tok) * 4ul + 3ul)
                    );
                    const float d = raw_val * cb_scale + dot(cg, offsets);
                    output[ulong(tok) * ulong(out_stride) + ulong(row)] =
                        static_cast<T>(d * uzu_tg_f(row_scales, ulong(row)) * uzu_tg_f(activation_scales, ulong(tok)));
                }
            }
        }
        """

    static let reduceSource = """
        const uint m = uzu_tg_u32(dims, 0ul);
        const uint n = uzu_tg_u32(dims, 1ul);
        const uint out_stride = uzu_tg_u32(dims, 2ul);
        const uint part_count = uzu_tg_u32(dims, 3ul);
        const uint gid = thread_position_in_grid.x;
        if (gid >= m * n) { return; }

        const uint tok = gid / n;
        const uint row = gid % n;
        int total = 0;
        const ulong plane = ulong(m) * ulong(n);
        for (uint p = 0u; p < part_count; ++p) {
            total += uzu_tg_i32(partial_sums, ulong(p) * plane + ulong(gid));
        }

        const float cb_scale = uzu_tg_f(codebook, 0ul);
        const float4 offsets = float4(
            uzu_tg_f(codebook, 1ul), uzu_tg_f(codebook, 2ul),
            uzu_tg_f(codebook, 3ul), uzu_tg_f(codebook, 4ul)
        );
        const float4 cg = float4(
            uzu_tg_f(column_group_sums, ulong(tok) * 4ul),
            uzu_tg_f(column_group_sums, ulong(tok) * 4ul + 1ul),
            uzu_tg_f(column_group_sums, ulong(tok) * 4ul + 2ul),
            uzu_tg_f(column_group_sums, ulong(tok) * 4ul + 3ul)
        );
        const float d = float(total) * cb_scale + dot(cg, offsets);
        output[ulong(tok) * ulong(out_stride) + ulong(row)] =
            static_cast<T>(d * uzu_tg_f(row_scales, ulong(row)) * uzu_tg_f(activation_scales, ulong(tok)));
        """
}
