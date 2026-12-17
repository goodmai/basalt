import MLX

enum UzuStagedMoEMSL {
    static let header = """
        #include <metal_stdlib>
        #include <metal_simdgroup>
        #include <metal_math>
        using namespace metal;

        template <typename P>
        inline uint uzu_moe_u32(P ptr, ulong idx) {
            return uint(ptr[idx]);
        }

        template <typename P>
        inline int uzu_moe_i32(P ptr, ulong idx) {
            return int(ptr[idx]);
        }

        template <typename P>
        inline float uzu_moe_f(P ptr, ulong idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline uint8_t uzu_moe_u8(P ptr, ulong idx) {
            return uint8_t(ptr[idx]);
        }

        inline bool uzu_moe_isnan(float x) {
            const uint b = as_type<uint>(x);
            return ((b & 0x7F800000u) == 0x7F800000u) && ((b & 0x007FFFFFu) != 0u);
        }

        inline float uzu_moe_sigmoid(float x) {
            if (x >= 0.0f) {
                return 1.0f / (1.0f + metal::exp(-x));
            }
            const float e = metal::exp(x);
            return e / (1.0f + e);
        }

        inline float uzu_moe_silu(float x) {
            return x * uzu_moe_sigmoid(x);
        }

        template <typename T>
        inline T uzu_moe_sat_impl(float v, T) {
            return static_cast<T>(v);
        }

        inline half uzu_moe_sat_impl(float v, half) {
            return half(clamp(v, -65504.0f, 65504.0f));
        }

        template <typename T>
        inline T uzu_moe_sat(float v) {
            return uzu_moe_sat_impl(v, T{});
        }
        """

    static let prepareRouterSource = """
        const uint model_dim = uzu_moe_u32(dims, 0ul);
        const uint experts = uzu_moe_u32(dims, 1ul);
        const uint row_packets = model_dim / 8u;
        const uint total_packets = experts * row_packets;
        const uint packet = thread_position_in_grid.x;
        if (packet >= total_packets) { return; }

        const uint row = packet / row_packets;
        const uint col = packet % row_packets;
        const uint stripe_start = (col / 32u) * 32u;
        const uint stripe_width = min(32u, row_packets - stripe_start);
        const ulong src_base = ulong(packet) * 8ul;
        const ulong dst_pkt = ulong(stripe_start) * ulong(experts) + ulong(row) * ulong(stripe_width) + ulong(col - stripe_start);
        const ulong dst_base = dst_pkt * 8ul;
        for (uint i = 0u; i < 8u; ++i) {
            packed[dst_base + ulong(i)] = source[src_base + ulong(i)];
        }
        """

    static let prepareExpertsSource = """
        const uint input_dim = uzu_moe_u32(dims, 0ul);
        const uint output_dim = uzu_moe_u32(dims, 1ul);
        const uint lane = thread_index_in_simdgroup;
        const uint group = threadgroup_position_in_grid.x;
        const uint tile = threadgroup_position_in_grid.y;
        const uint expert = threadgroup_position_in_grid.z;

        const uint stride = input_dim / 8u;
        const uint k = group * 8u;
        const uint slices = min(2u, (stride - k) / 4u);
        const uint row = ((lane & 16u) >> 2u) + ((lane >> 1u) & 3u);
        const uint col = ((lane & 8u) >> 2u) + (lane & 1u);
        const ulong expert_base = ulong(expert) * ulong(output_dim) * ulong(stride);
        const ulong source_tile = expert_base + ulong(tile) * 16ul * ulong(stride);
        const ulong packed_tile = expert_base + ulong(k) * ulong(output_dim) + ulong(tile) * 16ul * ulong(slices * 4u);

        for (uint slice = 0u; slice < slices; ++slice) {
            const ulong idx = ulong(row) * ulong(stride) + ulong(k + slice * 4u + col);
            const ulong dst = packed_tile + ulong((lane * slices + slice) * 2u);
            const uint w0 = uzu_moe_u32(source, source_tile + idx);
            const uint w1 = uzu_moe_u32(source, source_tile + idx + 8ul * ulong(stride));
            uint p0 = 0u;
            uint p1 = 0u;
            if (PACK_INT8) {
                for (uint i = 0u; i < 4u; ++i) {
                    const uint lo0 = (w0 >> (4u * i)) & 15u;
                    const uint hi0 = (w0 >> (16u + 4u * i)) & 15u;
                    p0 |= (lo0 | (hi0 << 4u)) << (8u * i);
                    const uint lo1 = (w1 >> (4u * i)) & 15u;
                    const uint hi1 = (w1 >> (16u + 4u * i)) & 15u;
                    p1 |= (lo1 | (hi1 << 4u)) << (8u * i);
                }
            } else {
                for (uint i = 0u; i < 4u; ++i) {
                    p0 |= ((w0 >> (8u * i)) & 15u) << (4u * i);
                    p0 |= ((w0 >> (8u * i + 4u)) & 15u) << (16u + 4u * i);
                    p1 |= ((w1 >> (8u * i)) & 15u) << (4u * i);
                    p1 |= ((w1 >> (8u * i + 4u)) & 15u) << (16u + 4u * i);
                }
            }
            packed[dst] = p0;
            packed[dst + 1ul] = p1;
        }
        """

    static let selectExpertsSource = """
        const uint batch = uzu_moe_u32(dims, 0ul);
        const uint num_experts = uzu_moe_u32(dims, 1ul);
        const float w_scale = as_type<float>(uzu_moe_u32(dims, 2ul));
        const uint token = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        if (token >= batch) { return; }

        constexpr uint MAX_REGS = 32u;
        float keys[MAX_REGS];
        float raw_scores[MAX_REGS];
        uint active = 0u;
        float lane_max = -INFINITY;
        const ulong row_base = ulong(token) * ulong(num_experts);
        const bool bias_gating = (MODE == 2 || MODE == 4);
        const bool bias_weights = (MODE == 3 || MODE == 4);

        for (uint slot = 0u; slot < MAX_REGS; ++slot) {
            const uint e = slot * 32u + lane;
            if (e < num_experts) {
                const float raw = uzu_moe_f(logits, row_base + ulong(e));
                const float clean = uzu_moe_isnan(raw) ? -INFINITY : raw;
                float sc = clean;
                float key = clean;
                if (MODE != 0) {
                    sc = (clean == -INFINITY) ? 0.0f : uzu_moe_sigmoid(clean);
                    key = sc;
                    if (bias_gating) {
                        key += uzu_moe_f(expert_bias, ulong(e));
                    }
                    if (bias_weights) {
                        sc += uzu_moe_f(expert_bias, ulong(e));
                    }
                }
                keys[slot] = key;
                raw_scores[slot] = sc;
                active |= (1u << slot);
                lane_max = max(lane_max, clean);
            } else {
                keys[slot] = -INFINITY;
                raw_scores[slot] = 0.0f;
            }
        }

        float row_max = -INFINITY;
        float row_sum = 0.0f;
        if (MODE == 0 && !NORM_TOPK) {
            row_max = simd_max(lane_max);
            float lane_exp = 0.0f;
            if (row_max == INFINITY) {
                for (uint slot = 0u; slot < MAX_REGS; ++slot) {
                    if (((active >> slot) & 1u) != 0u && keys[slot] == INFINITY) { lane_exp += 1.0f; }
                }
            } else if (row_max > -INFINITY) {
                for (uint slot = 0u; slot < MAX_REGS; ++slot) {
                    if (((active >> slot) & 1u) != 0u) {
                        lane_exp += metal::precise::exp(keys[slot] - row_max);
                    }
                }
            }
            row_sum = simd_sum(lane_exp);
        }

        float top_max = -INFINITY;
        float my_val = -INFINITY;
        int my_idx = 0;
        for (uint rank = 0u; rank < uint(TOP_K); ++rank) {
            float best_val = -INFINITY;
            for (uint slot = 0u; slot < MAX_REGS; ++slot) {
                if (((active >> slot) & 1u) != 0u && keys[slot] > best_val) {
                    best_val = keys[slot];
                }
            }
            const float win_val = simd_max(best_val);
            uint best_idx = 0x7FFFFFFFu;
            float win_score = 0.0f;
            for (uint slot = 0u; slot < MAX_REGS; ++slot) {
                if (((active >> slot) & 1u) != 0u && keys[slot] == win_val) {
                    const uint e = slot * 32u + lane;
                    if (e < best_idx) {
                        best_idx = e;
                        win_score = raw_scores[slot];
                    }
                }
            }
            const uint win_idx = simd_min(best_idx);
            const float chosen_score = simd_max((best_idx == win_idx) ? win_score : -INFINITY);
            if (win_idx < num_experts && lane == (win_idx & 31u)) {
                active &= ~(1u << (win_idx >> 5u));
            }
            if (rank == 0u) { top_max = win_val; }
            if (lane == rank) {
                my_val = (MODE == 0) ? win_val : chosen_score;
                my_idx = int(win_idx);
            }
        }

        float my_prob = 0.0f;
        if (MODE == 0) {
            if (NORM_TOPK) {
                if (lane < uint(TOP_K)) {
                    if (top_max == INFINITY) {
                        my_prob = (my_val == INFINITY) ? 1.0f : 0.0f;
                    } else if (top_max > -INFINITY) {
                        my_prob = metal::precise::exp(my_val - top_max);
                    } else {
                        my_prob = 1.0f;
                    }
                }
                const float denom = simd_sum(my_prob);
                if (lane < uint(TOP_K)) {
                    my_prob = (denom > 0.0f) ? ((my_prob / denom) * w_scale) : 0.0f;
                }
            } else {
                if (lane < uint(TOP_K)) {
                    if (row_max == INFINITY) {
                        my_prob = (my_val == INFINITY && row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
                    } else if (row_max > -INFINITY && row_sum > 0.0f) {
                        my_prob = metal::precise::exp(my_val - row_max) / row_sum;
                    } else {
                        my_prob = 1.0f / float(num_experts);
                    }
                    my_prob *= w_scale;
                }
            }
        } else {
            if (lane < uint(TOP_K)) { my_prob = my_val; }
            if (NORM_TOPK) {
                const float denom = simd_sum(my_prob) + 1e-6f;
                if (lane < uint(TOP_K)) { my_prob = (my_prob / denom) * w_scale; }
            } else if (lane < uint(TOP_K)) {
                my_prob *= w_scale;
            }
        }

        if (lane < uint(TOP_K)) {
            const ulong out_pos = ulong(token) * ulong(TOP_K) + ulong(lane);
            expert_ids[out_pos] = my_idx;
            expert_scores[out_pos] = my_prob;
        }
        """

    static let bucketPlanSource = """
        const uint batch = uzu_moe_u32(dims, 0ul);
        const uint top_k = uzu_moe_u32(dims, 1ul);
        const uint num_experts = uzu_moe_u32(dims, 2ul);
        const uint chunk_size = uzu_moe_u32(dims, 3ul);
        const uint max_chunks = uzu_moe_u32(dims, 4ul);
        const uint tid = thread_position_in_threadgroup.x;
        const uint total_pairs = batch * top_k;

        threadgroup atomic_uint tg_counts[1024];
        threadgroup uint tg_offsets[1025];
        threadgroup uint tg_chunk_offsets[1025];

        for (uint e = tid; e < num_experts; e += 256u) {
            atomic_store_explicit(tg_counts + e, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p = tid; p < total_pairs; p += 256u) {
            const uint e = uint(uzu_moe_i32(expert_ids, ulong(p)));
            if (e < num_experts) {
                atomic_fetch_add_explicit(tg_counts + e, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint pair_acc = 0u;
            uint chunk_acc = 0u;
            for (uint e = 0u; e < num_experts; ++e) {
                const uint c = atomic_load_explicit(tg_counts + e, memory_order_relaxed);
                expert_counts[e] = c;
                expert_offsets[e] = pair_acc;
                tg_offsets[e] = pair_acc;
                tg_chunk_offsets[e] = chunk_acc;
                pair_acc += c;
                chunk_acc += (c + chunk_size - 1u) / chunk_size;
            }
            expert_offsets[num_experts] = pair_acc;
            tg_offsets[num_experts] = pair_acc;
            tg_chunk_offsets[num_experts] = chunk_acc;
            chunk_count[0] = min(chunk_acc, max_chunks);
            for (uint z = 1u; z < 8u; ++z) { chunk_count[z] = 0u; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint e = tid; e < num_experts; e += 256u) {
            const uint c = atomic_load_explicit(tg_counts + e, memory_order_relaxed);
            if (c > 0u) {
                const uint pair_base = tg_offsets[e];
                const uint chunk_base = tg_chunk_offsets[e];
                const uint n_chunks = (c + chunk_size - 1u) / chunk_size;
                for (uint ci = 0u; ci < n_chunks; ++ci) {
                    const uint dst_c = chunk_base + ci;
                    if (dst_c < max_chunks) {
                        const ulong off = ulong(dst_c) * 3ul;
                        chunks[off] = e;
                        chunks[off + 1ul] = pair_base + ci * chunk_size;
                        chunks[off + 2ul] = min(chunk_size, c - ci * chunk_size);
                    }
                }
            }
        }

        for (uint e = tid; e < num_experts; e += 256u) {
            atomic_store_explicit(tg_counts + e, tg_offsets[e], memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (total_pairs <= 2048u) {
            if (tid == 0u) {
                for (uint p = 0u; p < total_pairs; ++p) {
                    const uint e = uint(uzu_moe_i32(expert_ids, ulong(p)));
                    if (e < num_experts) {
                        const uint tok = p / top_k;
                        const uint sl = p % top_k;
                        const uint pos = tg_offsets[e]++;
                        bucketed_pairs[pos] = (tok << 8u) | sl;
                    }
                }
            }
        } else {
            for (uint p = tid; p < total_pairs; p += 256u) {
                const uint e = uint(uzu_moe_i32(expert_ids, ulong(p)));
                if (e < num_experts) {
                    const uint tok = p / top_k;
                    const uint sl = p % top_k;
                    const uint pos = atomic_fetch_add_explicit(tg_counts + e, 1u, memory_order_relaxed);
                    bucketed_pairs[pos] = (tok << 8u) | sl;
                }
            }
        }
        """

    static let stagedGateUpDenseSource = """
        const uint model_dim = uzu_moe_u32(dims, 0ul);
        const uint hidden_dim = uzu_moe_u32(dims, 1ul);
        const uint top_k = uzu_moe_u32(dims, 2ul);
        const uint chunk_idx = threadgroup_position_in_grid.y;
        const uint active_chunks = uzu_moe_u32(chunk_count, 0ul);
        if (chunk_idx >= active_chunks) { return; }

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint h = threadgroup_position_in_grid.x * 4u + sg;
        if (h >= hidden_dim) { return; }

        const uint expert = uzu_moe_u32(chunks, ulong(chunk_idx) * 3ul);
        const uint pair_start = uzu_moe_u32(chunks, ulong(chunk_idx) * 3ul + 1ul);
        const uint count = uzu_moe_u32(chunks, ulong(chunk_idx) * 3ul + 2ul);
        const ulong w_off = (ulong(expert) * ulong(hidden_dim) + ulong(h)) * ulong(model_dim);

        for (uint t0 = 0u; t0 < count; t0 += 8u) {
            const uint tb = min(8u, count - t0);
            uint tok[8], slot[8];
            float g_acc[8], u_acc[8];
            for (uint t = 0u; t < tb; ++t) {
                const uint packed_pair = uzu_moe_u32(bucketed_pairs, ulong(pair_start + t0 + t));
                tok[t] = packed_pair >> 8u;
                slot[t] = packed_pair & 0xFFu;
                g_acc[t] = 0.0f;
                u_acc[t] = 0.0f;
            }
            for (uint d = lane; d < model_dim; d += 32u) {
                const float gw = uzu_moe_f(gate_w, w_off + ulong(d));
                const float uw = uzu_moe_f(up_w, w_off + ulong(d));
                for (uint t = 0u; t < tb; ++t) {
                    const float xv = uzu_moe_f(x, ulong(tok[t]) * ulong(model_dim) + ulong(d));
                    g_acc[t] = fma(xv, gw, g_acc[t]);
                    u_acc[t] = fma(xv, uw, u_acc[t]);
                }
            }
            for (uint t = 0u; t < tb; ++t) {
                const float g_sum = simd_sum(g_acc[t]);
                const float u_sum = simd_sum(u_acc[t]);
                if (lane == 0u) {
                    const ulong dst = (ulong(tok[t]) * ulong(top_k) + ulong(slot[t])) * ulong(hidden_dim) + ulong(h);
                    hidden[dst] = uzu_moe_sat<T>(uzu_moe_silu(g_sum) * u_sum);
                }
            }
        }
        """

    static let stagedDownDenseSource = """
        const uint model_dim = uzu_moe_u32(dims, 0ul);
        const uint hidden_dim = uzu_moe_u32(dims, 1ul);
        const uint top_k = uzu_moe_u32(dims, 2ul);
        const uint chunk_idx = threadgroup_position_in_grid.y;
        const uint active_chunks = uzu_moe_u32(chunk_count, 0ul);
        if (chunk_idx >= active_chunks) { return; }

        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint col = threadgroup_position_in_grid.x * 4u + sg;
        if (col >= model_dim) { return; }

        const uint expert = uzu_moe_u32(chunks, ulong(chunk_idx) * 3ul);
        const uint pair_start = uzu_moe_u32(chunks, ulong(chunk_idx) * 3ul + 1ul);
        const uint count = uzu_moe_u32(chunks, ulong(chunk_idx) * 3ul + 2ul);
        const ulong w_off = (ulong(expert) * ulong(model_dim) + ulong(col)) * ulong(hidden_dim);

        for (uint t0 = 0u; t0 < count; t0 += 8u) {
            const uint tb = min(8u, count - t0);
            uint tok[8], slot[8];
            float d_acc[8];
            for (uint t = 0u; t < tb; ++t) {
                const uint packed_pair = uzu_moe_u32(bucketed_pairs, ulong(pair_start + t0 + t));
                tok[t] = packed_pair >> 8u;
                slot[t] = packed_pair & 0xFFu;
                d_acc[t] = 0.0f;
            }
            for (uint h = lane; h < hidden_dim; h += 32u) {
                const float dw = uzu_moe_f(down_w, w_off + ulong(h));
                for (uint t = 0u; t < tb; ++t) {
                    const ulong h_row = ulong(tok[t]) * ulong(top_k) + ulong(slot[t]);
                    const float hv = uzu_moe_f(hidden, h_row * ulong(hidden_dim) + ulong(h));
                    d_acc[t] = fma(hv, dw, d_acc[t]);
                }
            }
            for (uint t = 0u; t < tb; ++t) {
                const float total = simd_sum(d_acc[t]);
                if (lane == 0u) {
                    const ulong pair_row = ulong(tok[t]) * ulong(top_k) + ulong(slot[t]);
                    const float sc = uzu_moe_f(expert_scores, pair_row);
                    accum[pair_row * ulong(model_dim) + ulong(col)] = total * sc;
                }
            }
        }
        """

    static let reduceOutputSource = """
        const uint batch = uzu_moe_u32(dims, 0ul);
        const uint model_dim = uzu_moe_u32(dims, 1ul);
        const uint top_k = uzu_moe_u32(dims, 2ul);
        const uint col = thread_position_in_grid.x;
        const uint tok = thread_position_in_grid.y;
        if (tok >= batch || col >= model_dim) { return; }

        float acc = 0.0f;
        const ulong tok_base = ulong(tok) * ulong(top_k) * ulong(model_dim) + ulong(col);
        for (uint sl = 0u; sl < top_k; ++sl) {
            acc += uzu_moe_f(accum, tok_base + ulong(sl) * ulong(model_dim));
        }
        output[ulong(tok) * ulong(model_dim) + ulong(col)] = static_cast<T>(acc);
        """
}
