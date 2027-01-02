import MLX

enum UzuActivationTransformMSL {
    static let header = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_math>
        using namespace metal;

        template <typename P>
        inline uint uzu_act_u32(P ptr, ulong idx) {
            return uint(ptr[idx]);
        }

        template <typename P>
        inline int uzu_act_i32(P ptr, ulong idx) {
            return int(ptr[idx]);
        }

        template <typename P>
        inline float uzu_act_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        inline bool uzu_act_isnan(float x) { return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u; }
        inline bool uzu_act_isfinite(float x) { return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u; }

        inline float4 uzu_wht4_block(ushort lane, float4 vals, ushort lanes, float inv_sqrt) {
            float v[4] = {vals.x, vals.y, vals.z, vals.w};
            for (ushort stride = 1u; stride < 4u; stride <<= 1u) {
                for (ushort idx = 0u; idx < 4u; ++idx) {
                    if ((idx & stride) == 0u) {
                        const float a = v[idx];
                        const float b = v[idx + stride];
                        v[idx] = b + a;
                        v[idx + stride] = a - b;
                    }
                }
            }
            float4 cur = float4(v[0], v[1], v[2], v[3]);
            const ushort mask = lanes - 1u;
            for (ushort ls = 1u; ls <= mask; ls <<= 1u) {
                const float sign = (lane & ls) ? -1.0f : 1.0f;
                const float4 partner = simd_shuffle_xor(cur, ls);
                cur = fma(cur, float4(sign), partner);
            }
            return cur * inv_sqrt;
        }

        inline float uzu_reduce_adj_fmax(float v, uint lanes) {
            for (ushort ls = 1u; ls < ushort(lanes); ls <<= 1u) {
                v = max(v, simd_shuffle_xor(v, ls));
            }
            return v;
        }

        inline float uzu_reduce_adj_fsum(float v, uint lanes) {
            for (ushort ls = 1u; ls < ushort(lanes); ls <<= 1u) {
                v += simd_shuffle_xor(v, ls);
            }
            return v;
        }

        inline int uzu_reduce_adj_isum(int v, uint lanes) {
            for (ushort ls = 1u; ls < ushort(lanes); ls <<= 1u) {
                v += simd_shuffle_xor(v, ls);
            }
            return v;
        }

        inline int8_t uzu_quant_i8(float v, float sc) {
            const float clean = uzu_act_isnan(v) ? 0.0f : v;
            return static_cast<int8_t>(clamp(round(clean / sc), -127.0f, 127.0f));
        }

        inline constexpr uint uzu_w2_mantissa_bit(uint t) {
            return t < 5u ? 2u * t : 2u * t - 6u;
        }

        inline constexpr float uzu_w2_bias(uint t) {
            return float(1u << (10u - uzu_w2_mantissa_bit(t)));
        }

        inline constexpr uint uzu_w4_pos(uint c) {
            const uint off = 4u * (c < 4u ? c : 3u);
            return off + 4u <= 10u ? off : off - 6u;
        }

        inline constexpr float uzu_w4_bias(uint c) {
            return float(1u << (10u - uzu_w4_pos(c)));
        }

        inline uint uzu_packed_half_word_offset(uint k, uint row, uint block_k, uint bits) {
            const uint steps = block_k / 8u;
            if (bits == 2u) {
                const uint octet = k / 8u;
                const uint fm = 2u * (octet / 4u) + (octet & 1u);
                const uint step = ((octet / 2u) & 1u) * 8u + (k & 7u);
                return ((row / 2u) * 8u + fm) * steps + step;
            }
            const uint chunk = (k & 15u) / 4u;
            const uint fm = (block_k == 32u) ? (k / 4u) : ((k / 16u) * 2u + (chunk & 1u));
            const uint step = (block_k == 32u) ? (k & 3u) : ((chunk / 2u) * 4u + (k & 3u));
            return ((row / 2u) * 8u + fm) * steps + step;
        }
        """

    static let fpTransformSource = """
        const uint elem_count = uzu_act_u32(dims, 0ul);
        const uint tid = thread_position_in_threadgroup.x;
        const uint tile = threadgroup_position_in_grid.x;
        const uint batch_idx = threadgroup_position_in_grid.y;
        const ushort lane = ushort(thread_index_in_simdgroup);
        const uint first_idx = tile * 512u + tid * 4u;
        const ulong row_base = ulong(batch_idx) * ulong(elem_count);

        if (H_SIZE == 0) {
            for (uint j = 0u; j < 4u && (first_idx + j) < elem_count; ++j) {
                const ulong col = ulong(first_idx + j);
                float v = uzu_act_f(input, row_base + col);
                if (HAS_BIAS) {
                    if (IS_BF16) { v = float(bfloat16_t(v)); }
                    v += uzu_act_f(bias, col);
                }
                fp_out[row_base + col] = static_cast<T>(v);
            }
            return;
        }

        const bool in_bounds = (first_idx + 3u) < elem_count;
        float4 vals = float4(0.0f);
        int4 factors = int4(1);
        if (in_bounds) {
            const ulong base = row_base + ulong(first_idx);
            vals = float4(
                uzu_act_f(input, base), uzu_act_f(input, base + 1ul),
                uzu_act_f(input, base + 2ul), uzu_act_f(input, base + 3ul)
            );
            factors = int4(
                uzu_act_i32(rht_factors, ulong(first_idx)), uzu_act_i32(rht_factors, ulong(first_idx + 1u)),
                uzu_act_i32(rht_factors, ulong(first_idx + 2u)), uzu_act_i32(rht_factors, ulong(first_idx + 3u))
            );
            if (!OUTPUT_RHT) { vals *= float4(factors); }
        }
        vals = uzu_wht4_block(lane, vals, ushort(H_SIZE / 4), rsqrt(float(H_SIZE)));
        if (OUTPUT_RHT) { vals *= float4(factors); }
        if (in_bounds) {
            if (HAS_BIAS) {
                if (IS_BF16) {
                    vals = float4(
                        float(bfloat16_t(vals.x)), float(bfloat16_t(vals.y)),
                        float(bfloat16_t(vals.z)), float(bfloat16_t(vals.w))
                    );
                }
                vals += float4(
                    uzu_act_f(bias, ulong(first_idx)), uzu_act_f(bias, ulong(first_idx + 1u)),
                    uzu_act_f(bias, ulong(first_idx + 2u)), uzu_act_f(bias, ulong(first_idx + 3u))
                );
            }
            const ulong out_base = row_base + ulong(first_idx);
            fp_out[out_base] = static_cast<T>(vals.x);
            fp_out[out_base + 1ul] = static_cast<T>(vals.y);
            fp_out[out_base + 2ul] = static_cast<T>(vals.z);
            fp_out[out_base + 3ul] = static_cast<T>(vals.w);
        }
        """

    static let quantizeSource = """
        const uint elem_count = uzu_act_u32(dims, 0ul);
        const uint tid = thread_position_in_threadgroup.x;
        const uint tile = threadgroup_position_in_grid.x;
        const uint batch_idx = threadgroup_position_in_grid.y;
        const ushort lane = ushort(thread_index_in_simdgroup);
        const uint first_idx = tile * 512u + tid * 4u;
        const bool in_bounds = first_idx < elem_count;
        const ulong row_base = ulong(batch_idx) * ulong(elem_count);

        float4 vals = float4(0.0f);
        if (in_bounds) {
            const ulong base = row_base + ulong(first_idx);
            vals = float4(
                uzu_act_f(input, base), uzu_act_f(input, base + 1ul),
                uzu_act_f(input, base + 2ul), uzu_act_f(input, base + 3ul)
            );
            if (H_SIZE != 0) {
                const int4 factors = int4(
                    uzu_act_i32(rht_factors, ulong(first_idx)), uzu_act_i32(rht_factors, ulong(first_idx + 1u)),
                    uzu_act_i32(rht_factors, ulong(first_idx + 2u)), uzu_act_i32(rht_factors, ulong(first_idx + 3u))
                );
                vals *= float4(factors);
            }
        }
        if (H_SIZE != 0) {
            vals = uzu_wht4_block(lane, vals, ushort(H_SIZE / 4), rsqrt(float(H_SIZE)));
        }

        const float local_abs = max(max(fabs(vals.x), fabs(vals.y)), max(fabs(vals.z), fabs(vals.w)));
        const uint scale_lanes = uint(SCALE_GS) / 4u;
        const float group_max = uzu_reduce_adj_fmax(in_bounds ? local_abs : 0.0f, scale_lanes);
        const float scale = (uzu_act_isfinite(group_max) && group_max > 0.0f) ? (group_max / 127.0f) : 1.0f;

        int8_t codes[4];
        int code_sum = 0;
        uint packed = 0u;
        for (uint i = 0u; i < 4u; ++i) {
            codes[i] = uzu_quant_i8(vals[i], scale);
            code_sum += int(codes[i]);
            packed |= uint(uchar(codes[i])) << (8u * i);
        }

        if (GROUPED_NIBBLE) {
            const uint neighbor = simd_shuffle_xor(packed, ushort(1u));
            const uint is_odd = uint(lane) & 1u;
            const uint even_c = is_odd ? neighbor : packed;
            const uint odd_c = is_odd ? packed : neighbor;
            if (in_bounds) {
                const uint sh = 16u * is_odd;
                const ulong dst = row_base + ulong((first_idx & ~7u) + 4u * is_odd);
                q_out[dst] = static_cast<int8_t>(char(even_c >> sh));
                q_out[dst + 1ul] = static_cast<int8_t>(char(odd_c >> sh));
                q_out[dst + 2ul] = static_cast<int8_t>(char(even_c >> (sh + 8u)));
                q_out[dst + 3ul] = static_cast<int8_t>(char(odd_c >> (sh + 8u)));
            }
        } else if (in_bounds) {
            const ulong dst = row_base + ulong(first_idx);
            q_out[dst] = codes[0];
            q_out[dst + 1ul] = codes[1];
            q_out[dst + 2ul] = codes[2];
            q_out[dst + 3ul] = codes[3];
        }

        if (in_bounds && (uint(lane) % scale_lanes) == 0u) {
            const ulong sc_idx = ulong(batch_idx) * ulong(elem_count / uint(SCALE_GS)) + ulong(first_idx / uint(SCALE_GS));
            scales_out[sc_idx] = scale;
        }
        if (EMIT_SUMS) {
            const uint sum_lanes = uint(SUM_GS) / 4u;
            const int gsum = uzu_reduce_adj_isum(in_bounds ? code_sum : 0, sum_lanes);
            if (in_bounds && (uint(lane) % sum_lanes) == 0u) {
                const ulong gs_idx = ulong(batch_idx) * ulong(elem_count / uint(SUM_GS)) + ulong(first_idx / uint(SUM_GS));
                group_sums_out[gs_idx] = gsum;
            }
        } else if (batch_idx == 0u && tile == 0u && tid == 0u) {
            group_sums_out[0] = 0;
        }
        """

    static let packHalfSource = """
        const uint elem_count = uzu_act_u32(dims, 0ul);
        const uint batch_size = uzu_act_u32(dims, 1ul);
        const uint tid = thread_position_in_threadgroup.x;
        const uint tile = threadgroup_position_in_grid.x;
        const uint row = threadgroup_position_in_grid.y;
        const ushort lane = ushort(thread_index_in_simdgroup);
        const uint first_idx = tile * 512u + tid * 4u;
        const bool in_bounds = first_idx < elem_count;
        const bool live_row = row < batch_size;

        float4 vals = float4(0.0f);
        if (in_bounds && live_row) {
            const ulong base = ulong(row) * ulong(elem_count) + ulong(first_idx);
            vals = float4(
                uzu_act_f(input, base), uzu_act_f(input, base + 1ul),
                uzu_act_f(input, base + 2ul), uzu_act_f(input, base + 3ul)
            );
            if (H_SIZE != 0) {
                const int4 factors = int4(
                    uzu_act_i32(rht_factors, ulong(first_idx)), uzu_act_i32(rht_factors, ulong(first_idx + 1u)),
                    uzu_act_i32(rht_factors, ulong(first_idx + 2u)), uzu_act_i32(rht_factors, ulong(first_idx + 3u))
                );
                vals *= float4(factors);
            }
        }
        if (H_SIZE != 0) {
            vals = uzu_wht4_block(lane, vals, ushort(H_SIZE / 4), rsqrt(float(H_SIZE)));
        }
        if (!live_row) { vals = float4(0.0f); }

        if (in_bounds) {
            const uint block_k = uint(BLOCK_K);
            const uint group = first_idx / block_k;
            const uint k = first_idx % block_k;
            const uint sums_offset = 32u * (block_k / 8u);
            const uint group_words = sums_offset + (32u / 8u) * 2u * 2u;
            const uint word = group * group_words + uzu_packed_half_word_offset(k, row, block_k, uint(W_BITS));
            device half* halves = reinterpret_cast<device half*>(packed_half_out);
            float2 sums = float2(0.0f);
            for (uint i = 0u; i < 4u; ++i) {
                const half hval = half(clamp(vals[i], -65504.0f, 65504.0f));
                halves[ulong(2u * (word + i) + (row & 1u))] = hval;
                const float bias_v = (W_BITS == 2) ? uzu_w2_bias((k + i) & 7u) : uzu_w4_bias(i);
                sums += float2(float(hval), bias_v * float(hval));
            }
            const uint lane_count = block_k / 4u;
            sums.x = uzu_reduce_adj_fsum(sums.x, lane_count);
            sums.y = uzu_reduce_adj_fsum(sums.y, lane_count);
            if ((uint(lane) % lane_count) == 0u) {
                device float* sum_out = reinterpret_cast<device float*>(packed_half_out + ulong(group * group_words + sums_offset));
                sum_out[ulong(row * 2u)] = sums.x;
                sum_out[ulong(row * 2u + 1u)] = sums.y;
            }
        }
        """

    static let trellisHeader = header + """
        inline float uzu_tr_butterfly(float v, ushort lane, ushort ls) {
            const float other = simd_shuffle_xor(v, ls);
            return (lane & ls) != 0u ? (other - v) : (v + other);
        }

        inline uint uzu_tr_bcf(uint idx) {
            return idx + (idx >> 5u);
        }

        inline uint uzu_tr_before(ushort lane, ushort sg, uint vi) {
            return 32u * (uint(sg) + 16u * vi) + uint(lane);
        }

        inline uint uzu_tr_after(uint h_size, uint in_tv, ushort lane, ushort sg, uint vi) {
            if (h_size == 512u) {
                return 32u * (uint(lane) & 15u) + 16u * (uint(lane) >> 4u) + uint(sg);
            }
            return 32u * (uint(lane) + 32u * (vi % in_tv)) + uint(sg) + 16u * (vi / in_tv);
        }

        inline void uzu_tr_wht_lanes(
            uint vpt, uint cols, thread float (&cv)[4][8], ushort lane, uint limit
        ) {
            for (ushort ls = 1u; ls <= ushort(limit); ls <<= 1u) {
                for (uint c = 0u; c < cols; ++c) {
                    for (uint vi = 0u; vi < vpt; ++vi) {
                        cv[c][vi] = uzu_tr_butterfly(cv[c][vi], lane, ls);
                    }
                }
            }
        }

        struct UzuTrellisRotateCtx {
            uint h_size;
            uint mix_dim;
            uint vpt;
            uint in_tv;
            uint lim2;
            uint scratch_stride;
            ushort lane;
            ushort sg;
        };

        inline void uzu_tr_rotate_cols(
            const thread UzuTrellisRotateCtx& ctx,
            uint cols,
            uint first_col,
            const thread float (&sf_in)[40],
            const threadgroup float* shared_mix,
            threadgroup float* scratch,
            thread float (&rotated)[40],
            thread float& local_max
        ) {
            const float norm = rsqrt(float(ctx.h_size));
            float cv[4][8];
            for (uint c = 0u; c < cols; ++c) {
                for (uint vi = 0u; vi < ctx.vpt; ++vi) { cv[c][vi] = 0.0f; }
            }
            for (uint mi = 0u; mi < ctx.mix_dim; ++mi) {
                for (uint c = 0u; c < cols; ++c) {
                    const float mx = shared_mix[(first_col + c) * ctx.mix_dim + mi];
                    for (uint vi = 0u; vi < ctx.vpt; ++vi) {
                        cv[c][vi] = fma(sf_in[vi * ctx.mix_dim + mi], mx, cv[c][vi]);
                    }
                }
            }
            uzu_tr_wht_lanes(ctx.vpt, cols, cv, ctx.lane, 16u);
            for (uint c = 0u; c < cols; ++c) {
                for (uint vi = 0u; vi < ctx.vpt; ++vi) {
                    const uint bidx = uzu_tr_before(ctx.lane, ctx.sg, vi);
                    scratch[c * ctx.scratch_stride + uzu_tr_bcf(bidx)] = cv[c][vi];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0u; c < cols; ++c) {
                for (uint vi = 0u; vi < ctx.vpt; ++vi) {
                    const uint aidx = uzu_tr_after(ctx.h_size, ctx.in_tv, ctx.lane, ctx.sg, vi);
                    cv[c][vi] = scratch[c * ctx.scratch_stride + uzu_tr_bcf(aidx)];
                }
            }
            uzu_tr_wht_lanes(ctx.vpt, cols, cv, ctx.lane, ctx.lim2);
            for (uint vs = 1u; vs < ctx.in_tv; vs <<= 1u) {
                for (uint c = 0u; c < cols; ++c) {
                    for (uint blk = 0u; blk < ctx.vpt; blk += 2u * vs) {
                        for (uint vi = blk; vi < blk + vs; ++vi) {
                            const float lo = cv[c][vi];
                            const float hi = cv[c][vi + vs];
                            cv[c][vi] = lo + hi;
                            cv[c][vi + vs] = lo - hi;
                        }
                    }
                }
            }
            for (uint c = 0u; c < cols; ++c) {
                for (uint vi = 0u; vi < ctx.vpt; ++vi) {
                    const float out_v = float(bfloat16_t(cv[c][vi] * norm));
                    rotated[(first_col + c) * ctx.vpt + vi] = out_v;
                    local_max = max(local_max, fabs(out_v));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """

    static let trellisTransformSource = """
        const uint dim = uint(DIM);
        const uint h_size = dim & (0u - dim);
        const uint mix_dim = dim / h_size;
        const uint vpt = h_size / 512u;
        const uint in_tv = h_size > 1024u ? (h_size / 1024u) : 1u;
        const uint lim2 = h_size == 512u ? 8u : 16u;
        const uint cols_pass = h_size >= 2048u ? 1u : (mix_dim > 8u ? 4u : 2u);
        const uint scratch_stride = h_size + (h_size >> 5u);

        const uint token = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const ushort lane = ushort(thread_index_in_simdgroup);
        const ushort sg = ushort(simdgroup_index_in_threadgroup);

        threadgroup float scratch[4224];
        threadgroup float sg_maxima[16];
        threadgroup float shared_mixing[1600];

        for (uint idx = tid; idx < mix_dim * mix_dim; idx += 512u) {
            shared_mixing[idx] = uzu_act_f(mixing, ulong(idx));
        }

        float sf_in[40];
        for (uint vi = 0u; vi < vpt; ++vi) {
            const uint hidx = uzu_tr_before(lane, sg, vi);
            const uint first_col = hidx * mix_dim;
            const ulong in_base = ulong(token) * ulong(dim) + ulong(first_col);
            for (uint mi = 0u; mi < mix_dim; ++mi) {
                sf_in[vi * mix_dim + mi] =
                    uzu_act_f(input, in_base + ulong(mi)) * float(uzu_act_i32(rht_factors, ulong(first_col + mi)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const UzuTrellisRotateCtx ctx{h_size, mix_dim, vpt, in_tv, lim2, scratch_stride, lane, sg};
        float rotated[40];
        float local_max = 0.0f;
        uint out_mix = 0u;
        for (; out_mix + cols_pass <= mix_dim; out_mix += cols_pass) {
            uzu_tr_rotate_cols(ctx, cols_pass, out_mix, sf_in, shared_mixing, scratch, rotated, local_max);
        }
        if (mix_dim % cols_pass != 0u) {
            uzu_tr_rotate_cols(ctx, mix_dim % cols_pass, out_mix, sf_in, shared_mixing, scratch, rotated, local_max);
        }

        const float sg_m = simd_max(local_max);
        if (lane == 0u) { sg_maxima[sg] = sg_m; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float row_max = simd_max(lane < 16u ? sg_maxima[lane] : 0.0f);
        const float sc = (uzu_act_isfinite(row_max) && row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;

        int cg_sums[4] = {0, 0, 0, 0};
        for (uint vi = 0u; vi < vpt; ++vi) {
            const uint first_col = uzu_tr_after(h_size, in_tv, lane, sg, vi) * mix_dim;
            const ulong out_base = ulong(token) * ulong(dim) + ulong(first_col);
            for (uint mi = 0u; mi < mix_dim; ++mi) {
                const int8_t q = uzu_quant_i8(rotated[mi * vpt + vi], sc);
                activations[out_base + ulong(mi)] = q;
                cg_sums[(first_col + mi) & 3u] += int(q);
            }
        }
        for (uint cg = 0u; cg < 4u; ++cg) {
            const int s = simd_sum(cg_sums[cg]);
            if (lane == 0u) { scratch[4u * uint(sg) + cg] = float(s); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float4 totals = float4(0.0f);
            for (uint s = 0u; s < 16u; ++s) {
                const uint b = 4u * s;
                totals += float4(scratch[b], scratch[b + 1u], scratch[b + 2u], scratch[b + 3u]);
            }
            const ulong cg_base = ulong(token) * 4ul;
            column_group_sums[cg_base] = totals.x;
            column_group_sums[cg_base + 1ul] = totals.y;
            column_group_sums[cg_base + 2ul] = totals.z;
            column_group_sums[cg_base + 3ul] = totals.w;
            scales[token] = sc;
        }
        """
}
