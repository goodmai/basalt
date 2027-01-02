import BasaltCore
import MLX

enum UzuUnifiedSamplingMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.math, .simdgroup, .templatedLoads, .nanMath, .softcapMath],
        extra: """
        inline float uzu_philox_gumbel(
            uint vid,
            uint pos,
            uint domain,
            uint k0_init,
            uint k1_init
        ) {
            uint c0 = vid;
            uint c1 = pos;
            uint c2 = domain;
            uint c3 = 0u;
            uint k0 = k0_init;
            uint k1 = k1_init;
            for (uint r = 0u; r < 10u; ++r) {
                const uint lo0 = c0 * 0xD2511F53u;
                const uint hi0 = mulhi(c0, 0xD2511F53u);
                const uint lo1 = c2 * 0xCD9E8D57u;
                const uint hi1 = mulhi(c2, 0xCD9E8D57u);
                c0 = hi1 ^ c1 ^ k0;
                c1 = lo1;
                c2 = hi0 ^ c3 ^ k1;
                c3 = lo0;
                k0 += 0x9E3779B9u;
                k1 += 0xBB67AE85u;
            }
            const float u = (float(c0 >> 8u) + 0.5f) * (1.0f / 16777216.0f);
            return -metal::log(-metal::log(u));
        }

        inline bool uzu_better_logit(float score, int idx, float best_score, int best_idx) {
            return idx >= 0 && (best_idx < 0 || score > best_score || (score == best_score && idx < best_idx));
        }

        inline void uzu_tg_reduce_best(
            float best_score,
            int best_idx,
            uint tid,
            uint sg,
            uint lane,
            threadgroup float* sg_scores,
            threadgroup int* sg_indices,
            thread float& out_score,
            thread int& out_idx
        ) {
            for (ushort d = 16u; d > 0u; d >>= 1u) {
                const float o_score = simd_shuffle_xor(best_score, d);
                const int o_idx = simd_shuffle_xor(best_idx, d);
                if (uzu_better_logit(o_score, o_idx, best_score, best_idx)) {
                    best_score = o_score;
                    best_idx = o_idx;
                }
            }
            if (lane == 0u) {
                sg_scores[sg] = best_score;
                sg_indices[sg] = best_idx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float f_score = sg_scores[0];
                int f_idx = sg_indices[0];
                for (uint s = 1u; s < 8u; ++s) {
                    if (uzu_better_logit(sg_scores[s], sg_indices[s], f_score, f_idx)) {
                        f_score = sg_scores[s];
                        f_idx = sg_indices[s];
                    }
                }
                out_score = f_score;
                out_idx = f_idx;
            }
        }
        """
    )

    static let source = """
        constexpr uint TG = 256u;
        constexpr uint MAX_ITERS = 64u;
        const uint row = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint rows = basalt_load_u32(meta, 0ul);
        const uint vocab = basalt_load_u32(meta, 1ul);
        const uint domain = basalt_load_u32(meta, 2ul);
        const uint top_k = basalt_load_u32(meta, 3ul);
        const uint bitmask_stride = basalt_load_u32(meta, 4ul);
        if (row >= rows || vocab == 0u) { return; }

        const float temp = basalt_load_f32(params, 0ul);
        const float top_p = basalt_load_f32(params, 1ul);
        const float min_p = basalt_load_f32(params, 2ul);
        const float log_min_p = (HAS_MIN_P && min_p > 0.0f) ? metal::log(min_p) : -INFINITY;

        const uint k0_init = basalt_load_u32(seed_lo, ulong(row));
        const uint k1_init = basalt_load_u32(seed_hi, ulong(row));
        const uint pos = basalt_load_u32(positions, ulong(row));
        const ulong row_base = ulong(row) * ulong(vocab);
        const ulong mask_base = ulong(row) * ulong(bitmask_stride);

        float thread_pre_max = -INFINITY;
        float thread_pre_norm = 0.0f;
        float best_post = -INFINITY;
        int best_idx = -1;
        uint has_invalid = 0u;
        uint has_finite = 0u;

        for (uint col = tid; col < vocab; col += TG) {
            float raw = float(logits[row_base + ulong(col)]);
            if (HAS_BITMASK) {
                const uint word = basalt_load_u32(bitmask, mask_base + ulong(col >> 5u));
                if (((word >> (col & 31u)) & 1u) == 0u) {
                    raw = -INFINITY;
                }
            }
            if (basalt_is_nan(raw) || as_type<uint>(raw) == 0x7F800000u) {
                has_invalid = 1u;
                continue;
            }
            if (as_type<uint>(raw) == 0xFF800000u) { continue; }
            const float scaled = HAS_TEMP ? basalt_safe_div(raw, temp) : raw;
            if (!basalt_is_finite(scaled)) {
                has_invalid = 1u;
                continue;
            }
            has_finite = 1u;
            if (HAS_TOP_P) {
                const float next_max = metal::max(thread_pre_max, scaled);
                const float scale_prev = (thread_pre_norm == 0.0f) ? 0.0f : metal::exp(thread_pre_max - next_max);
                thread_pre_norm = fma(thread_pre_norm, scale_prev, metal::exp(scaled - next_max));
                thread_pre_max = next_max;
            } else if (HAS_MIN_P) {
                thread_pre_max = metal::max(thread_pre_max, scaled);
            }
            float score = scaled;
            if (STOCHASTIC) {
                const uint vid = HAS_VIDS ? basalt_load_u32(vocab_ids, ulong(col)) : col;
                score += uzu_philox_gumbel(vid, pos, domain, k0_init, k1_init);
            }
            if (uzu_better_logit(score, int(col), best_post, best_idx)) {
                best_post = score;
                best_idx = int(col);
            }
        }

        has_invalid = simd_max(has_invalid);
        has_finite = simd_max(has_finite);

        threadgroup float sg_scores[8];
        threadgroup int sg_indices[8];
        threadgroup uint sg_flags[16];
        threadgroup float sg_pre_max[8];
        threadgroup float sg_pre_norm[8];
        threadgroup float shared_scalars[4];
        threadgroup int shared_ints[4];

        if (lane == 0u) {
            sg_flags[sg] = has_invalid;
            sg_flags[8u + sg] = has_finite;
            sg_pre_max[sg] = thread_pre_max;
        }

        float cand_post = -INFINITY;
        int cand_idx = -1;
        uzu_tg_reduce_best(best_post, best_idx, tid, sg, lane, sg_scores, sg_indices, cand_post, cand_idx);

        float global_pre_max = -INFINITY;
        if (tid == 0u) {
            uint f_inv = 0u;
            uint f_fin = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                f_inv |= sg_flags[s];
                f_fin |= sg_flags[8u + s];
                global_pre_max = metal::max(global_pre_max, sg_pre_max[s]);
            }
            shared_scalars[0] = global_pre_max;
            shared_ints[0] = cand_idx;
            shared_ints[1] = (f_inv != 0u || f_fin == 0u || cand_idx < 0) ? 1 : 0;
            if (cand_idx >= 0) {
                const float c_raw = float(logits[row_base + ulong(cand_idx)]);
                shared_scalars[2] = HAS_TEMP ? basalt_safe_div(c_raw, temp) : c_raw;
            } else {
                shared_scalars[2] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        global_pre_max = shared_scalars[0];
        cand_idx = shared_ints[0];
        const int is_invalid = shared_ints[1];
        float cand_pre = shared_scalars[2];

        if (is_invalid != 0 || !STOCHASTIC || (!HAS_TOP_K && !HAS_TOP_P && !HAS_MIN_P)) {
            if (tid == 0u) {
                tokens[row] = cand_idx < 0 ? 0 : cand_idx;
                invalid[row] = uint(is_invalid);
            }
            return;
        }

        float global_pre_norm = 1.0f;
        if (HAS_TOP_P) {
            const float scaled_norm = (thread_pre_norm == 0.0f)
                ? 0.0f
                : thread_pre_norm * metal::exp(thread_pre_max - global_pre_max);
            const float sg_sum_norm = simd_sum(scaled_norm);
            if (lane == 0u) { sg_pre_norm[sg] = sg_sum_norm; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total = 0.0f;
                for (uint s = 0u; s < 8u; ++s) { total += sg_pre_norm[s]; }
                shared_scalars[1] = total > 0.0f ? total : 1.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            global_pre_norm = shared_scalars[1];
        }

        for (uint iter = 0u; iter < MAX_ITERS; ++iter) {
            uint t_above = 0u;
            float t_mass = 0.0f;
            float next_post = -INFINITY;
            int next_idx = -1;

            for (uint col = tid; col < vocab; col += TG) {
                float raw = float(logits[row_base + ulong(col)]);
                if (basalt_is_nan(raw) || as_type<uint>(raw) == 0x7F800000u) { continue; }
                if (HAS_BITMASK) {
                    const uint word = basalt_load_u32(bitmask, mask_base + ulong(col >> 5u));
                    if (((word >> (col & 31u)) & 1u) == 0u) { raw = -INFINITY; }
                }
                if (as_type<uint>(raw) == 0xFF800000u) { continue; }
                const float scaled = HAS_TEMP ? basalt_safe_div(raw, temp) : raw;
                const bool above = (scaled > cand_pre) || (scaled == cand_pre && int(col) < cand_idx);
                if (above) {
                    if (HAS_TOP_K) { t_above += 1u; }
                    if (HAS_TOP_P) {
                        t_mass += basalt_safe_div(metal::exp(scaled - global_pre_max), global_pre_norm);
                    }
                    const uint vid = HAS_VIDS ? basalt_load_u32(vocab_ids, ulong(col)) : col;
                    const float post = scaled + uzu_philox_gumbel(vid, pos, domain, k0_init, k1_init);
                    if (uzu_better_logit(post, int(col), next_post, next_idx)) {
                        next_post = post;
                        next_idx = int(col);
                    }
                }
            }

            const uint sg_a = simd_sum(t_above);
            const float sg_m = simd_sum(t_mass);
            if (lane == 0u) {
                sg_flags[sg] = sg_a;
                sg_pre_norm[sg] = sg_m;
            }
            float out_next_post = -INFINITY;
            int out_next_idx = -1;
            uzu_tg_reduce_best(next_post, next_idx, tid, sg, lane, sg_scores, sg_indices, out_next_post, out_next_idx);

            if (tid == 0u) {
                uint total_above = 0u;
                float total_mass = 0.0f;
                for (uint s = 0u; s < 8u; ++s) {
                    total_above += sg_flags[s];
                    total_mass += sg_pre_norm[s];
                }
                bool passed = true;
                if (HAS_TOP_K && total_above >= top_k) { passed = false; }
                if (HAS_TOP_P && total_mass >= top_p) { passed = false; }
                if (HAS_MIN_P && cand_pre < global_pre_max + log_min_p) { passed = false; }
                if (passed || out_next_idx < 0) {
                    tokens[row] = cand_idx;
                    invalid[row] = 0u;
                    shared_ints[2] = 1;
                } else if (iter == MAX_ITERS - 1u) {
                    tokens[row] = 0;
                    invalid[row] = 2u;
                    shared_ints[2] = 1;
                } else {
                    shared_ints[2] = 0;
                    shared_ints[3] = out_next_idx;
                    const float n_raw = float(logits[row_base + ulong(out_next_idx)]);
                    shared_scalars[3] = HAS_TEMP ? basalt_safe_div(n_raw, temp) : n_raw;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (shared_ints[2] != 0) { break; }
            cand_idx = shared_ints[3];
            cand_pre = shared_scalars[3];
        }
        """
}
