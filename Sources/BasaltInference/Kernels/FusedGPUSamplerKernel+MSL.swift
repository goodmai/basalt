import BasaltCore
import MLX

enum FusedGPUSamplerMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.atomic, .math, .simdgroup, .templatedLoads, .nanMath],
        extra: """
        #define fgs_load_f basalt_load_f32
        #define fgs_load_i basalt_load_i32
        #define fgs_is_nan basalt_is_nan

        inline bool fgs_is_neg_inf(float x) {
            return as_type<uint>(x) == 0xFF800000u;
        }

        inline bool fgs_is_pos_inf(float x) {
            return as_type<uint>(x) == 0x7F800000u;
        }

        inline uint fgs_lookup_count(
            threadgroup const atomic_int* keys,
            threadgroup const atomic_uint* counts,
            int tok
        ) {
            uint slot = (uint(tok) * 2654435761u) & 2047u;
            for (uint p = 0u; p < 2048u; ++p) {
                const int k = atomic_load_explicit(&keys[slot], memory_order_relaxed);
                if (k == -1) { return 0u; }
                if (k == tok) { return atomic_load_explicit(&counts[slot], memory_order_relaxed); }
                slot = (slot + 1u) & 2047u;
            }
            return 0u;
        }

        inline float fgs_adjusted_logit(
            float raw,
            uint count,
            float rep,
            float pres,
            float freq
        ) {
            if (fgs_is_nan(raw)) { return -INFINITY; }
            if (fgs_is_neg_inf(raw)) { return -INFINITY; }
            if (fgs_is_pos_inf(raw)) { return 65504.0f; }
            float v = raw;
            if (count > 0u) {
                if (rep != 1.0f && rep > 0.0f) {
                    v = (v < 0.0f) ? (v * rep) : (v / rep);
                }
                if (pres != 0.0f) { v -= pres; }
                if (freq != 0.0f) { v -= float(count) * freq; }
            }
            return v;
        }
        """
    )

    static let source = """
        constexpr int THREADS = 256;
        constexpr int SIMDGROUPS = 8;
        constexpr int MAX_IDX = 2147483647;
        constexpr int K_CAP = 64;

        const ulong row = ulong(threadgroup_position_in_grid.y);
        const int tid = int(thread_position_in_threadgroup.x);
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);

        const int penalty_count = fgs_load_i(meta, 0ul);
        const int top_k = fgs_load_i(meta, 1ul);
        const int V = fgs_load_i(meta, 2ul);
        const ulong row_base = row * ulong(V);

        const float temp = fgs_load_f(params, 0ul);
        const float top_p = fgs_load_f(params, 1ul);
        const float min_p = fgs_load_f(params, 2ul);
        const float rep_pen = fgs_load_f(params, 3ul);
        const float pres_pen = fgs_load_f(params, 4ul);
        const float freq_pen = fgs_load_f(params, 5ul);
        const float u_sample = clamp(fgs_load_f(uniforms, row), 1e-7f, 0.9999999f);

        threadgroup atomic_int tg_keys[2048];
        threadgroup atomic_uint tg_counts[2048];
        threadgroup float tg_sg_v[SIMDGROUPS];
        threadgroup float sg_evicted[SIMDGROUPS];
        threadgroup int tg_sg_i[SIMDGROUPS];
        threadgroup float tg_top_v[K_CAP];
        threadgroup int tg_top_i[K_CAP];
        threadgroup float tg_shared[4];
        threadgroup int tg_flags[4];

        if (penalty_count > 0) {
            for (int i = tid; i < 2048; i += THREADS) {
                atomic_store_explicit(&tg_keys[i], -1, memory_order_relaxed);
                atomic_store_explicit(&tg_counts[i], 0u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (penalty_count > 0) {
            for (int i = tid; i < penalty_count; i += THREADS) {
                const int tok = fgs_load_i(penalty_tokens, ulong(i));
                if (tok >= 0 && tok < V) {
                    uint slot = (uint(tok) * 2654435761u) & 2047u;
                    for (uint p = 0u; p < 2048u; ++p) {
                        int expected = -1;
                        if (atomic_compare_exchange_weak_explicit(
                                &tg_keys[slot], &expected, tok, memory_order_relaxed, memory_order_relaxed
                            ) || expected == tok) {
                            atomic_fetch_add_explicit(&tg_counts[slot], 1u, memory_order_relaxed);
                            break;
                        }
                        slot = (slot + 1u) & 2047u;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float local_max = -INFINITY;
        int local_arg = MAX_IDX;
        for (ulong col = ulong(tid); col < ulong(V); col += ulong(THREADS)) {
            const uint cnt = (penalty_count > 0) ? fgs_lookup_count(tg_keys, tg_counts, int(col)) : 0u;
            const float v = fgs_adjusted_logit(float(logits[row_base + col]), cnt, rep_pen, pres_pen, freq_pen);
            if (v > local_max || (v == local_max && int(col) < local_arg)) {
                local_max = v;
                local_arg = int(col);
            }
        }

        const float sg_m = simd_max(local_max);
        const int sg_a = simd_min((local_max == sg_m) ? local_arg : MAX_IDX);
        if (lane == 0) {
            tg_sg_v[sg] = sg_m;
            tg_sg_i[sg] = sg_a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float gm = -INFINITY;
            int ga = MAX_IDX;
            for (int s = 0; s < SIMDGROUPS; ++s) {
                if (tg_sg_v[s] > gm || (tg_sg_v[s] == gm && tg_sg_i[s] < ga)) {
                    gm = tg_sg_v[s];
                    ga = tg_sg_i[s];
                }
            }
            tg_shared[0] = gm;
            tg_flags[0] = (ga == MAX_IDX) ? 0 : ga;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float g_max = tg_shared[0];
        const int g_arg = tg_flags[0];

        float local_sum = 0.0f;
        float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        int li[4] = {MAX_IDX, MAX_IDX, MAX_IDX, MAX_IDX};
        float lane_evicted = -INFINITY;

        for (ulong col = ulong(tid); col < ulong(V); col += ulong(THREADS)) {
            const uint cnt = (penalty_count > 0) ? fgs_lookup_count(tg_keys, tg_counts, int(col)) : 0u;
            const float v = fgs_adjusted_logit(float(logits[row_base + col]), cnt, rep_pen, pres_pen, freq_pen);
            if (!fgs_is_neg_inf(v) && g_max > -INFINITY) {
                const float d = v - g_max;
                if (d > -88.0f) {
                    local_sum += metal::exp(d);
                }
                if (v > lv[3] || (v == lv[3] && int(col) < li[3])) {
                    if (li[3] != MAX_IDX) {
                        lane_evicted = max(lane_evicted, lv[3]);
                    }
                    lv[3] = v;
                    li[3] = int(col);
                    for (int j = 3; j > 0; --j) {
                        if (lv[j] > lv[j - 1] || (lv[j] == lv[j - 1] && li[j] < li[j - 1])) {
                            const float tv = lv[j - 1]; lv[j - 1] = lv[j]; lv[j] = tv;
                            const int ti = li[j - 1]; li[j - 1] = li[j]; li[j] = ti;
                        }
                    }
                } else {
                    lane_evicted = max(lane_evicted, v);
                }
            }
        }

        const float sg_sum = simd_sum(local_sum);
        const float sg_ev = simd_max(lane_evicted);
        if (lane == 0) {
            tg_sg_v[sg] = sg_sum;
            sg_evicted[sg] = sg_ev;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float max_evicted = -INFINITY;
        for (int s = 0; s < SIMDGROUPS; ++s) { max_evicted = max(max_evicted, sg_evicted[s]); }

        if (tid == 0) {
            float total = 0.0f;
            for (int s = 0; s < SIMDGROUPS; ++s) { total += tg_sg_v[s]; }
            tg_shared[1] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total_exp = tg_shared[1];

        int cur = 0;
        for (int step = 0; step < K_CAP; ++step) {
            const float cv = (cur < 4) ? lv[cur] : -INFINITY;
            const int ci = (cur < 4) ? li[cur] : MAX_IDX;
            const float sm = simd_max(cv);
            const int si = simd_min((cv == sm) ? ci : MAX_IDX);
            if (lane == 0) {
                tg_sg_v[sg] = sm;
                tg_sg_i[sg] = si;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float wv = -INFINITY;
            int wi = MAX_IDX;
            for (int s = 0; s < SIMDGROUPS; ++s) {
                if (tg_sg_v[s] > wv || (tg_sg_v[s] == wv && tg_sg_i[s] < wi)) {
                    wv = tg_sg_v[s];
                    wi = tg_sg_i[s];
                }
            }
            if (tid == 0) {
                tg_top_v[step] = wv;
                tg_top_i[step] = wi;
            }
            if (cur < 4 && ci == wi && cv == wv) {
                cur += 1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0) {
            if (!(g_max > -INFINITY) || !(total_exp > 0.0f)) {
                sampled_id[row] = 0;
                sampled_logprob[row] = 0.0f;
                tg_flags[1] = 0;
            } else if (temp <= 0.0f) {
                sampled_id[row] = g_arg;
                sampled_logprob[row] = -metal::log(total_exp);
                tg_flags[1] = 0;
            } else {
                int valid = 0;
                float cum_p = 0.0f;
                for (int i = 0; i < K_CAP; ++i) {
                    if (tg_top_i[i] == MAX_IDX || fgs_is_neg_inf(tg_top_v[i])) { break; }
                    valid += 1;
                    const float d = tg_top_v[i] - g_max;
                    if (d > -88.0f) { cum_p += metal::exp(d) / total_exp; }
                }
                const float last_p = (valid == K_CAP)
                    ? (metal::exp(clamp(tg_top_v[K_CAP - 1] - g_max, -88.0f, 0.0f)) / total_exp)
                    : 0.0f;
                const float last_v = (valid == K_CAP) ? tg_top_v[K_CAP - 1] : -INFINITY;
                const bool no_evict = valid > 0 && tg_top_v[valid - 1] >= max_evicted && last_v >= max_evicted;
                const bool covered = (V <= K_CAP)
                    || (no_evict && (
                           (top_k > 0 && top_k <= K_CAP)
                        || (top_p > 0.0f && top_p < 1.0f && cum_p >= top_p)
                        || (min_p > 0.0f && valid == K_CAP && last_p < (min_p / total_exp))
                    ));
                if (covered) {
                    int keep = valid;
                    if (top_p > 0.0f && top_p < 1.0f) {
                        float acc = 0.0f;
                        int p_keep = valid;
                        for (int i = 0; i < valid; ++i) {
                            const float d = tg_top_v[i] - g_max;
                            acc += (d > -88.0f) ? (metal::exp(d) / total_exp) : 0.0f;
                            if (acc >= top_p) { p_keep = i + 1; break; }
                        }
                        keep = min(keep, p_keep);
                    }
                    if (min_p > 0.0f) {
                        const float min_thresh = g_max + metal::log(min_p);
                        int m_keep = 0;
                        for (int i = 0; i < valid; ++i) {
                            if (tg_top_v[i] >= min_thresh) { m_keep += 1; } else { break; }
                        }
                        keep = min(keep, max(1, m_keep));
                    }
                    if (top_k > 0) { keep = min(keep, top_k); }
                    keep = max(1, keep);
                    float w_sum = 0.0f;
                    for (int i = 0; i < keep; ++i) {
                        const float s = clamp((tg_top_v[i] - tg_top_v[0]) / temp, -88.0f, 0.0f);
                        w_sum += metal::exp(s);
                    }
                    const float target = u_sample * w_sum;
                    float running = 0.0f;
                    int chosen = keep - 1;
                    for (int i = 0; i < keep; ++i) {
                        const float s = clamp((tg_top_v[i] - tg_top_v[0]) / temp, -88.0f, 0.0f);
                        running += metal::exp(s);
                        if (running >= target) { chosen = i; break; }
                    }
                    sampled_id[row] = tg_top_i[chosen];
                    sampled_logprob[row] = (tg_top_v[chosen] - g_max) - metal::log(total_exp);
                    tg_flags[1] = 0;
                } else {
                    tg_flags[1] = 1;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int needs_full = tg_flags[1];
        if (needs_full != 0) {
            float lo = g_max - 80.0f;
            float hi = g_max;
            if (top_p > 0.0f && top_p < 1.0f) {
                for (int it = 0; it < 16; ++it) {
                    const float mid = 0.5f * (lo + hi);
                    float part = 0.0f;
                    for (ulong col = ulong(tid); col < ulong(V); col += ulong(THREADS)) {
                        const uint cnt = (penalty_count > 0) ? fgs_lookup_count(tg_keys, tg_counts, int(col)) : 0u;
                        const float v = fgs_adjusted_logit(float(logits[row_base + col]), cnt, rep_pen, pres_pen, freq_pen);
                        if (v >= mid && !fgs_is_neg_inf(v)) {
                            const float d = v - g_max;
                            if (d > -88.0f) { part += metal::exp(d); }
                        }
                    }
                    const float sp = simd_sum(part);
                    if (lane == 0) { tg_sg_v[sg] = sp; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float sum_p = 0.0f;
                    for (int s = 0; s < SIMDGROUPS; ++s) { sum_p += tg_sg_v[s]; }
                    if ((sum_p / total_exp) >= top_p) { lo = mid; } else { hi = mid; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            float tau = (top_p > 0.0f && top_p < 1.0f) ? lo : -INFINITY;
            if (min_p > 0.0f) {
                tau = max(tau, g_max + metal::log(min_p));
            }
            if (top_k > 0) {
                float k_lo = min(g_max - 80.0f, max_evicted);
                float k_hi = g_max;
                for (int it = 0; it < 20; ++it) {
                    const float mid = 0.5f * (k_lo + k_hi);
                    int part_c = 0;
                    for (ulong col = ulong(tid); col < ulong(V); col += ulong(THREADS)) {
                        const uint cnt = (penalty_count > 0) ? fgs_lookup_count(tg_keys, tg_counts, int(col)) : 0u;
                        const float v = fgs_adjusted_logit(float(logits[row_base + col]), cnt, rep_pen, pres_pen, freq_pen);
                        if (v >= mid && !fgs_is_neg_inf(v)) { part_c += 1; }
                    }
                    const int sc = simd_sum(part_c);
                    if (lane == 0) { tg_sg_i[sg] = sc; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    int sum_c = 0;
                    for (int s = 0; s < SIMDGROUPS; ++s) { sum_c += tg_sg_i[s]; }
                    if (sum_c > top_k) { k_lo = mid; } else { k_hi = mid; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                tau = max(tau, k_hi);
            }
            float local_w = 0.0f;
            for (ulong col = ulong(tid); col < ulong(V); col += ulong(THREADS)) {
                const uint cnt = (penalty_count > 0) ? fgs_lookup_count(tg_keys, tg_counts, int(col)) : 0u;
                const float v = fgs_adjusted_logit(float(logits[row_base + col]), cnt, rep_pen, pres_pen, freq_pen);
                if (v >= tau && !fgs_is_neg_inf(v)) {
                    local_w += metal::exp(clamp((v - g_max) / temp, -88.0f, 0.0f));
                }
            }
            const float sw = simd_sum(local_w);
            if (lane == 0) { tg_sg_v[sg] = sw; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float w_total = 0.0f;
            for (int s = 0; s < SIMDGROUPS; ++s) { w_total += tg_sg_v[s]; }
            const float target = u_sample * w_total;
            float running = 0.0f;
            if (tid == 0) {
                tg_flags[2] = 0;
                sampled_id[row] = g_arg;
                sampled_logprob[row] = -metal::log(total_exp);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (ulong base = 0ul; base < ulong(V); base += ulong(THREADS)) {
                const ulong col = base + ulong(tid);
                float v = -INFINITY;
                float w = 0.0f;
                if (col < ulong(V)) {
                    const uint cnt = (penalty_count > 0) ? fgs_lookup_count(tg_keys, tg_counts, int(col)) : 0u;
                    v = fgs_adjusted_logit(float(logits[row_base + col]), cnt, rep_pen, pres_pen, freq_pen);
                    if (v >= tau && !fgs_is_neg_inf(v)) {
                        w = metal::exp(clamp((v - g_max) / temp, -88.0f, 0.0f));
                    }
                }
                const float sg_inc = simd_prefix_inclusive_sum(w);
                if (lane == 31) { tg_sg_v[sg] = sg_inc; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sg_offset = 0.0f;
                for (int s = 0; s < sg; ++s) { sg_offset += tg_sg_v[s]; }
                const float chunk_total = sg_offset + tg_sg_v[sg] + ((sg < SIMDGROUPS - 1) ? 0.0f : 0.0f);
                const float my_cdf = running + sg_offset + sg_inc;
                const int hit = (col < ulong(V) && w > 0.0f && my_cdf >= target) ? int(col) : MAX_IDX;
                const int sg_hit = simd_min(hit);
                if (lane == 0) { tg_sg_i[sg] = sg_hit; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int winner = MAX_IDX;
                for (int s = 0; s < SIMDGROUPS; ++s) { winner = min(winner, tg_sg_i[s]); }
                if (tg_flags[2] == 0 && winner != MAX_IDX && int(col) == winner) {
                    sampled_id[row] = winner;
                    sampled_logprob[row] = (v - g_max) - metal::log(total_exp);
                    tg_flags[2] = 1;
                }
                float full_chunk = 0.0f;
                for (int s = 0; s < SIMDGROUPS; ++s) { full_chunk += tg_sg_v[s]; }
                running += full_chunk;
                (void)chunk_total;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        """
}
