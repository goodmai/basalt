import BasaltCore
import MLX

enum UzuInt8KVAttentionMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.math, .simdgroup, .templatedLoads, .nanMath, .softcapMath],
        extra: """
        inline float uzu_kv_rot_sign(uint ch) {
            return ((ch & 1u) != 0u) ? -1.0f : 1.0f;
        }
        """
    )

    static let quantizeRowSource = """
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_index_in_simdgroup;
        const uint rows = basalt_load_u32(meta, 0ul);
        const uint head_dim = basalt_load_u32(meta, 1ul);
        if (row >= rows || head_dim == 0u) { return; }

        const ulong row_base = ulong(row) * ulong(head_dim);
        float abs_max = 0.0f;
        float vals[8];
        for (uint step = 0u; step < 8u; ++step) {
            const uint ch = lane + step * 32u;
            if (ch < head_dim) {
                float v = float(input[row_base + ulong(ch)]);
                if (APPLY_ROTATION) {
                    v *= uzu_kv_rot_sign(ch);
                }
                vals[step] = v;
                abs_max = metal::max(abs_max, metal::abs(v));
            } else {
                vals[step] = 0.0f;
            }
        }
        abs_max = simd_max(abs_max);
        const float scale = (abs_max > 0.0f) ? basalt_safe_div(abs_max, 127.0f) : 1.0f;
        if (lane == 0u) {
            scales[row] = static_cast<S>(scale);
        }
        for (uint step = 0u; step < 8u; ++step) {
            const uint ch = lane + step * 32u;
            if (ch < head_dim) {
                const int q = int(metal::clamp(
                    metal::rint(basalt_safe_div(vals[step], scale)),
                    -127.0f,
                    127.0f
                ));
                codes[row_base + ulong(ch)] = static_cast<C>(OFFSET_128 ? (q + 128) : q);
            }
        }
        """

    static let ancestorAttentionSource = """
        constexpr uint NSG = 4u;
        constexpr uint TG = 128u;
        constexpr uint MAX_DIM = 256u;

        const uint group = threadgroup_position_in_grid.y;
        const uint lid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint rows = basalt_load_u32(meta, 0ul);
        const uint num_heads = basalt_load_u32(meta, 1ul);
        const uint kv_heads = basalt_load_u32(meta, 2ul);
        const uint head_dim = basalt_load_u32(meta, 3ul);
        const uint prefix_len = basalt_load_u32(meta, 4ul);
        const uint ancestor_stride = basalt_load_u32(meta, 5ul);
        const uint node_cap = basalt_load_u32(meta, 6ul);
        const float attn_scale = basalt_load_f32(scalars, 0ul);

        if (group >= rows * num_heads || head_dim == 0u || head_dim > MAX_DIM || kv_heads == 0u) { return; }

        const uint row = group / num_heads;
        const uint head = group % num_heads;
        const uint kv_head = (head * kv_heads) / num_heads;
        const ulong q_base = (ulong(row) * ulong(num_heads) + ulong(head)) * ulong(head_dim);

        float q_vals[8];
        float q_abs_max = 0.0f;
        for (uint step = 0u; step < 8u; ++step) {
            const uint ch = lane + step * 32u;
            if (ch < head_dim) {
                const float v = float(queries[q_base + ulong(ch)]);
                q_vals[step] = v;
                q_abs_max = metal::max(q_abs_max, metal::abs(v));
            } else {
                q_vals[step] = 0.0f;
            }
        }
        q_abs_max = simd_max(q_abs_max);
        const float q_scale = (q_abs_max > 0.0f) ? basalt_safe_div(q_abs_max, 127.0f) : 1.0f;
        int q_codes[8];
        for (uint step = 0u; step < 8u; ++step) {
            const uint ch = lane + step * 32u;
            q_codes[step] = (ch < head_dim)
                ? int(metal::clamp(metal::rint(basalt_safe_div(q_vals[step], q_scale)), -127.0f, 127.0f))
                : 0;
        }
        const float score_scale = q_scale * attn_scale;

        float acc[8];
        for (uint step = 0u; step < 8u; ++step) { acc[step] = 0.0f; }
        float maximum = -INFINITY;
        float denominator = 0.0f;

        for (uint pk = sg; pk < prefix_len; pk += NSG) {
            const ulong scale_idx = ulong(pk) * ulong(kv_heads) + ulong(kv_head);
            const ulong code_base = scale_idx * ulong(head_dim);
            const float k_sc = float(prefix_k_scales[scale_idx]);
            const float v_sc = float(prefix_v_scales[scale_idx]);
            float dot_acc = 0.0f;
            float v_vals[8];
            for (uint step = 0u; step < 8u; ++step) {
                const uint ch = lane + step * 32u;
                if (ch < head_dim) {
                    const float kc = float(prefix_k_codes[code_base + ulong(ch)]);
                    dot_acc = fma(float(q_codes[step]), kc, dot_acc);
                    v_vals[step] = v_sc * (float(prefix_v_codes[code_base + ulong(ch)]) - 128.0f);
                } else {
                    v_vals[step] = 0.0f;
                }
            }
            const float score = simd_sum(dot_acc) * score_scale * k_sc;
            const float next_max = metal::max(maximum, score);
            const float correction = (maximum == -INFINITY || next_max == -INFINITY) ? 0.0f : metal::exp2((maximum - next_max) * BASALT_LOG2E);
            const float prob = (score == -INFINITY || next_max == -INFINITY) ? 0.0f : metal::exp2((score - next_max) * BASALT_LOG2E);
            denominator = fma(denominator, correction, prob);
            for (uint step = 0u; step < 8u; ++step) {
                acc[step] = fma(acc[step], correction, prob * v_vals[step]);
            }
            maximum = next_max;
        }

        const uint num_ancestors = basalt_load_u32(ancestor_counts, ulong(row));
        for (uint anc = sg; anc < num_ancestors; anc += NSG) {
            const uint slot = basalt_load_u32(ancestor_indices, ulong(row) * ulong(ancestor_stride) + ulong(anc));
            if (slot < node_cap) {
                const ulong scale_idx = ulong(slot) * ulong(kv_heads) + ulong(kv_head);
                const ulong code_base = scale_idx * ulong(head_dim);
                const float k_sc = float(node_k_scales[scale_idx]);
                const float v_sc = float(node_v_scales[scale_idx]);
                float dot_acc = 0.0f;
                float v_vals[8];
                for (uint step = 0u; step < 8u; ++step) {
                    const uint ch = lane + step * 32u;
                    if (ch < head_dim) {
                        const float kc = float(node_k_codes[code_base + ulong(ch)]);
                        dot_acc = fma(float(q_codes[step]), kc, dot_acc);
                        v_vals[step] = v_sc * (float(node_v_codes[code_base + ulong(ch)]) - 128.0f);
                    } else {
                        v_vals[step] = 0.0f;
                    }
                }
                const float score = simd_sum(dot_acc) * score_scale * k_sc;
                const float next_max = metal::max(maximum, score);
                const float correction = (maximum == -INFINITY || next_max == -INFINITY) ? 0.0f : metal::exp2((maximum - next_max) * BASALT_LOG2E);
                const float prob = (score == -INFINITY || next_max == -INFINITY) ? 0.0f : metal::exp2((score - next_max) * BASALT_LOG2E);
                denominator = fma(denominator, correction, prob);
                for (uint step = 0u; step < 8u; ++step) {
                    acc[step] = fma(acc[step], correction, prob * v_vals[step]);
                }
                maximum = next_max;
            }
        }

        threadgroup float split_results[NSG * MAX_DIM];
        threadgroup float split_maxs[NSG];
        threadgroup float split_sums[NSG];

        for (uint step = 0u; step < 8u; ++step) {
            const uint ch = lane + step * 32u;
            if (ch < head_dim) {
                split_results[sg * MAX_DIM + ch] = acc[step];
            }
        }
        if (lane == 0u) {
            split_maxs[sg] = maximum;
            split_sums[sg] = denominator;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float peak = -INFINITY;
        for (uint s = 0u; s < NSG; ++s) {
            peak = metal::max(peak, split_maxs[s]);
        }
        for (uint ch = lid; ch < head_dim; ch += TG) {
            if (peak == -INFINITY) {
                output[q_base + ulong(ch)] = static_cast<T>(0.0f);
            } else {
                float merged = 0.0f;
                float total = 0.0f;
                for (uint s = 0u; s < NSG; ++s) {
                    if (split_maxs[s] != -INFINITY) {
                        const float corr = metal::exp2((split_maxs[s] - peak) * BASALT_LOG2E);
                        total += corr * split_sums[s];
                        merged += corr * split_results[s * MAX_DIM + ch];
                    }
                }
                const float out_val = total > 0.0f ? basalt_safe_div(merged, total) : 0.0f;
                output[q_base + ulong(ch)] = static_cast<T>(out_val);
            }
        }
        """

    static let prepareDraftBlocksSource = """
        const uint node_index = threadgroup_position_in_grid.x * 128u + thread_position_in_threadgroup.x;
        const uint node_count = basalt_load_u32(meta, 0ul);
        const uint prefix_tokens = basalt_load_u32(meta, 1ul);
        const uint compression_ratio = basalt_load_u32(meta, 2ul);
        if (node_index >= node_count || compression_ratio == 0u) { return; }

        const uint height = HAS_TRIE
            ? basalt_load_u32(trie_heights, ulong(node_index))
            : node_index;
        int ancestor_index = int(node_index);
        int token_position = int(prefix_tokens + height);

        for (int offset = int(compression_ratio) - 1; offset >= 0; --offset, --token_position) {
            int token_row = metal::max(token_position, -1);
            if (HAS_TRIE && token_position >= int(prefix_tokens)) {
                token_row = (ancestor_index >= 0) ? (int(prefix_tokens) + ancestor_index) : -1;
                ancestor_index = (ancestor_index >= 0 && uint(ancestor_index) < node_count)
                    ? basalt_load_i32(trie_parents, ulong(ancestor_index))
                    : -1;
            }
            block_token_rows[ulong(node_index) * ulong(compression_ratio) + ulong(offset)] = token_row;
        }
        """
}
