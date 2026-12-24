import Foundation

enum FusedMoEReLU2MSL {
    static let header = """
        #include <metal_simdgroup>
        #include <metal_math>

        inline float fmr_wht_inner(float v, int lane, int width) {
            for (int h = 1; h < width; h <<= 1) {
                const float other = simd_shuffle_xor(v, ushort(h));
                v = other + (((lane & h) != 0) ? -v : v);
            }
            return v;
        }

        inline float fmr_wht32(float v, int lane) {
            return fmr_wht_inner(v, lane, 32) * 0.1767766953f;
        }

        inline void fmr_wht64(float v0, float v1, int lane, thread float& out0, thread float& out1) {
            const float a0 = fmr_wht_inner(v0, lane, 32);
            const float a1 = fmr_wht_inner(v1, lane, 32);
            out0 = (a0 + a1) * 0.125f;
            out1 = (a0 - a1) * 0.125f;
        }

        inline float fmr_sum8(float v) {
            v += simd_shuffle_xor(v, ushort(1));
            v += simd_shuffle_xor(v, ushort(2));
            v += simd_shuffle_xor(v, ushort(4));
            return v;
        }

        inline float fmr_relu2(float v) {
            const float r = (v > 0.0f) ? v : 0.0f;
            return r * r;
        }

        template <typename P>
        inline float fmr_load_f(P ptr, ulong idx) { return float(ptr[idx]); }

        template <typename P>
        inline int64_t fmr_load_i64(P ptr, ulong idx) { return int64_t(ptr[idx]); }

        template <typename P>
        inline uint fmr_load_u32(P ptr, ulong idx) { return uint(ptr[idx]); }

        template <int BITS, typename PtrW>
        inline uint fmr_extract32(PtrW w, ulong w_base, int lane) {
            if (BITS == 2) {
                return (fmr_load_u32(w, w_base + ulong(lane >> 4)) >> uint((lane & 15) << 1)) & 0x3u;
            }
            if (BITS == 4) {
                return (fmr_load_u32(w, w_base + ulong(lane >> 3)) >> uint((lane & 7) << 2)) & 0xFu;
            }
            if (BITS == 8) {
                return (fmr_load_u32(w, w_base + ulong(lane >> 2)) >> uint((lane & 3) << 3)) & 0xFFu;
            }
            if (BITS == 6) {
                const int bit = lane * 6;
                const int wi = bit >> 5;
                const int sh = bit & 31;
                const uint lo = fmr_load_u32(w, w_base + ulong(wi)) >> uint(sh);
                if (sh <= 26) { return lo & 0x3Fu; }
                const uint hi = fmr_load_u32(w, w_base + ulong(wi + 1)) << uint(32 - sh);
                return (lo | hi) & 0x3Fu;
            }
            const int bit = lane * 3;
            const int wi = bit >> 5;
            const int sh = bit & 31;
            const uint lo = fmr_load_u32(w, w_base + ulong(wi)) >> uint(sh);
            if (sh <= 29) { return lo & 0x7u; }
            const uint hi = fmr_load_u32(w, w_base + ulong(wi + 1)) << uint(32 - sh);
            return (lo | hi) & 0x7u;
        }

        template <int BITS, typename PtrW>
        inline float fmr_dot32_tg(PtrW w, ulong w_base, threadgroup const float* xp, thread float& xsum) {
            float dq = 0.0f;
            float s = 0.0f;
            if (BITS == 2) {
                for (int wi = 0; wi < 2; ++wi) {
                    const uint word = fmr_load_u32(w, w_base + ulong(wi));
                    const int base = wi * 16;
                    for (int j = 0; j < 16; ++j) {
                        const float xv = xp[base + j];
                        s += xv;
                        dq = fma(float((word >> uint(j * 2)) & 0x3u), xv, dq);
                    }
                }
            } else if (BITS == 4) {
                for (int wi = 0; wi < 4; ++wi) {
                    const uint word = fmr_load_u32(w, w_base + ulong(wi));
                    const int base = wi * 8;
                    for (int j = 0; j < 8; ++j) {
                        const float xv = xp[base + j];
                        s += xv;
                        dq = fma(float((word >> uint(j * 4)) & 0xFu), xv, dq);
                    }
                }
            } else if (BITS == 8) {
                for (int wi = 0; wi < 8; ++wi) {
                    const uint word = fmr_load_u32(w, w_base + ulong(wi));
                    const int base = wi * 4;
                    for (int j = 0; j < 4; ++j) {
                        const float xv = xp[base + j];
                        s += xv;
                        dq = fma(float((word >> uint(j * 8)) & 0xFFu), xv, dq);
                    }
                }
            } else if (BITS == 6) {
                const uint w0 = fmr_load_u32(w, w_base);
                const uint w1 = fmr_load_u32(w, w_base + 1ul);
                const uint w2 = fmr_load_u32(w, w_base + 2ul);
                const uint w3 = fmr_load_u32(w, w_base + 3ul);
                const uint w4 = fmr_load_u32(w, w_base + 4ul);
                const uint w5 = fmr_load_u32(w, w_base + 5ul);
                for (int j = 0; j < 32; ++j) {
                    const float xv = xp[j];
                    s += xv;
                    const int bit = j * 6;
                    const int wi = bit >> 5;
                    const int sh = bit & 31;
                    const uint a = (wi == 0) ? w0 : ((wi == 1) ? w1 : ((wi == 2) ? w2 : ((wi == 3) ? w3 : ((wi == 4) ? w4 : w5))));
                    const uint b = (wi == 0) ? w1 : ((wi == 1) ? w2 : ((wi == 2) ? w3 : ((wi == 3) ? w4 : w5)));
                    uint q = (a >> uint(sh));
                    if (sh > 26) { q |= (b << uint(32 - sh)); }
                    dq = fma(float(q & 0x3Fu), xv, dq);
                }
            } else {
                const uint w0 = fmr_load_u32(w, w_base);
                const uint w1 = fmr_load_u32(w, w_base + 1ul);
                const uint w2 = fmr_load_u32(w, w_base + 2ul);
                for (int j = 0; j < 32; ++j) {
                    const float xv = xp[j];
                    s += xv;
                    const int bit = j * 3;
                    const int wi = bit >> 5;
                    const int sh = bit & 31;
                    const uint a = (wi == 0) ? w0 : ((wi == 1) ? w1 : w2);
                    const uint b = (wi == 0) ? w1 : w2;
                    uint q = (a >> uint(sh));
                    if (sh > 29) { q |= (b << uint(32 - sh)); }
                    dq = fma(float(q & 0x7u), xv, dq);
                }
            }
            xsum += s;
            return dq;
        }
        """

    static let fc1Source = """
        const int R = int(x_shape[0]);
        const int K = int(x_shape[1]);
        const int E = int(w_shape[0]);
        const int N = int(w_shape[1]);
        const int WPR = int(w_shape[2]);
        const int E_PRE = PER_EXPERT_PRE ? int(pre_scale_shape[0]) : 1;
        const int lane = int(thread_index_in_simdgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int n0 = (int(threadgroup_position_in_grid.y) * 4 + sg) * 4;
        const int task = int(threadgroup_position_in_grid.z);
        const bool validTask = task < R;
        const bool active = validTask && (n0 < N);
        const int last = active ? min(3, N - 1 - n0) : 0;
        const int64_t e = (validTask && IS_SWITCH) ? fmr_load_i64(rhs_indices, uint64_t(task)) : int64_t(0);
        const bool validExpert = validTask && (e >= 0 && e < int64_t(E));
        const int64_t preE = (validTask && HAS_PRE && PER_EXPERT_PRE) ? fmr_load_i64(pre_indices, uint64_t(task)) : int64_t(0);
        const bool validPre = validTask && (!(HAS_PRE && PER_EXPERT_PRE) || (preE >= 0 && preE < int64_t(E_PRE)));
        const bool canCompute = validExpert && validPre;
        const uint64_t xBase = validTask ? (uint64_t(task) * uint64_t(K)) : uint64_t(0);
        threadgroup float tg_x[TG_X_SIZE];
        if (HAS_TRANSFORM) {
            if (canCompute) {
                const uint64_t preBase = (HAS_PRE && PER_EXPERT_PRE) ? (uint64_t(preE) * uint64_t(K)) : uint64_t(0);
                if (HAD_B == 64) {
                    const int blks = K >> 6;
                    for (int blk = sg; blk < blks; blk += 4) {
                        const int c0 = blk * 64 + lane;
                        const int c1 = c0 + 32;
                        float v0 = fmr_load_f(x, xBase + uint64_t(c0));
                        float v1 = fmr_load_f(x, xBase + uint64_t(c1));
                        if (HAS_PRE) {
                            v0 *= fmr_load_f(pre_scale, preBase + uint64_t(c0));
                            v1 *= fmr_load_f(pre_scale, preBase + uint64_t(c1));
                        }
                        float r0 = 0.0f;
                        float r1 = 0.0f;
                        fmr_wht64(v0, v1, lane, r0, r1);
                        tg_x[c0] = r0;
                        tg_x[c1] = r1;
                    }
                } else {
                    const int blks = K >> 5;
                    for (int blk = sg; blk < blks; blk += 4) {
                        const int c0 = blk * 32 + lane;
                        float v0 = fmr_load_f(x, xBase + uint64_t(c0));
                        if (HAS_PRE) {
                            v0 *= fmr_load_f(pre_scale, preBase + uint64_t(c0));
                        }
                        tg_x[c0] = (HAD_B == 32) ? fmr_wht32(v0, lane) : v0;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (!active) { return; }
        if (!canCompute) {
            if (lane == 0) {
                for (int r = 0; r <= last; ++r) {
                    out[uint64_t(task) * uint64_t(N) + uint64_t(n0 + r)] = static_cast<T>(0.0f);
                }
            }
            return;
        }
        const uint64_t kg = uint64_t(K / G);
        uint64_t rowIdx[4];
        uint64_t wOff[4];
        uint64_t sOff[4];
        for (int r = 0; r < 4; ++r) {
            const uint64_t ri = uint64_t(e) * uint64_t(N) + uint64_t(n0 + min(r, last));
            rowIdx[r] = ri;
            wOff[r] = ri * uint64_t(WPR);
            sOff[r] = ri * kg;
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int base = 0; base < K; base += 32) {
            float xv;
            if (HAS_TRANSFORM) {
                xv = tg_x[base + lane];
            } else {
                xv = fmr_load_f(x, xBase + uint64_t(base + lane));
            }
            const uint64_t wStep = uint64_t((base >> 5) * BITS);
            const uint64_t g = uint64_t((G == 32) ? (base >> 5) : ((G == 64) ? (base >> 6) : (base >> 7)));
            for (int r = 0; r < 4; ++r) {
                const uint q = fmr_extract32<BITS>(w, wOff[r] + wStep, lane);
                const float sc = fmr_load_f(scales, sOff[r] + g);
                const float qb = fmr_load_f(qbiases, sOff[r] + g);
                acc[r] = fma(xv, fma(float(q), sc, qb), acc[r]);
            }
        }
        for (int r = 0; r <= last; ++r) {
            float total = simd_sum(acc[r]);
            if (lane == 0) {
                if (HAS_BIAS) { total += fmr_load_f(bias, rowIdx[r]); }
                out[uint64_t(task) * uint64_t(N) + uint64_t(n0 + r)] = static_cast<T>(fmr_relu2(total));
            }
        }
        """

    static let downReduceSource = """
        const int TOPK = int(h1_shape[1]);
        const int K = int(h1_shape[2]);
        const int E = int(w_shape[0]);
        const int N = int(w_shape[1]);
        const int WPR = int(w_shape[2]);
        const int E_PRE = PER_EXPERT_PRE ? int(pre_scale_shape[0]) : 1;
        const int tid = int(thread_index_in_threadgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int sub = lane & 7;
        const int row = int(threadgroup_position_in_grid.y) * 16 + (tid >> 3);
        const int batch = int(threadgroup_position_in_grid.z);
        const bool active = row < N;
        const int numGroups = K / G;
        const int sub32 = G >> 5;
        threadgroup float tg_x[4224];
        float outAcc = 0.0f;
        for (int t = 0; t < TOPK; ++t) {
            const ulong bt = ulong(batch) * ulong(TOPK) + ulong(t);
            const int64_t slotE = fmr_load_i64(rhs_indices, bt);
            const int64_t preE = (HAS_PRE && PER_EXPERT_PRE) ? fmr_load_i64(pre_indices, bt) : int64_t(0);
            const bool validPre = !(HAS_PRE && PER_EXPERT_PRE) || (preE >= 0 && preE < int64_t(E_PRE));
            const ulong preBase = (HAS_PRE && PER_EXPERT_PRE && validPre) ? (ulong(preE) * ulong(K)) : 0ul;
            const ulong inBase = bt * ulong(K);
            if (HAD_B == 64) {
                const int blks = K >> 6;
                for (int blk = sg; blk < blks; blk += 4) {
                    const int c0 = blk * 64 + lane;
                    const int c1 = c0 + 32;
                    float r0 = 0.0f;
                    float r1 = 0.0f;
                    if (validPre) {
                        float v0 = fmr_relu2(fmr_load_f(h1, inBase + ulong(c0)));
                        float v1 = fmr_relu2(fmr_load_f(h1, inBase + ulong(c1)));
                        if (HAS_PRE) {
                            v0 *= fmr_load_f(pre_scale, preBase + ulong(c0));
                            v1 *= fmr_load_f(pre_scale, preBase + ulong(c1));
                        }
                        fmr_wht64(v0, v1, lane, r0, r1);
                    }
                    tg_x[c0 + (c0 >> 5)] = r0;
                    tg_x[c1 + (c1 >> 5)] = r1;
                }
            } else {
                const int blks = K >> 5;
                for (int blk = sg; blk < blks; blk += 4) {
                    const int c0 = blk * 32 + lane;
                    float r0 = 0.0f;
                    if (validPre) {
                        float v0 = fmr_relu2(fmr_load_f(h1, inBase + ulong(c0)));
                        if (HAS_PRE) { v0 *= fmr_load_f(pre_scale, preBase + ulong(c0)); }
                        r0 = (HAD_B == 32) ? fmr_wht32(v0, lane) : v0;
                    }
                    tg_x[c0 + (c0 >> 5)] = r0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active && slotE >= 0 && slotE < int64_t(E) && validPre) {
                const ulong rIdx = ulong(slotE) * ulong(N) + ulong(row);
                const ulong wRow = rIdx * ulong(WPR);
                const ulong sRow = rIdx * ulong(numGroups);
                float part = 0.0f;
                for (int g = sub; g < numGroups; g += 8) {
                    float xsum = 0.0f;
                    float dq = 0.0f;
                    const int kBase = g * G;
                    for (int sb = 0; sb < sub32; ++sb) {
                        const int colBase = kBase + sb * 32;
                        const ulong wBase = wRow + ulong((colBase >> 5) * BITS);
                        dq += fmr_dot32_tg<BITS>(w, wBase, tg_x + colBase + (colBase >> 5), xsum);
                    }
                    const float sc = fmr_load_f(scales, sRow + ulong(g));
                    const float qb = fmr_load_f(qbiases, sRow + ulong(g));
                    part += fma(dq, sc, xsum * qb);
                }
                float dotVal = fmr_sum8(part);
                if (sub == 0) {
                    if (HAS_BIAS) { dotVal += fmr_load_f(bias, rIdx); }
                    const float rw = fmr_load_f(router_w, bt);
                    if (((as_type<uint>(rw) & 0x7F800000u) != 0x7F800000u) && ((as_type<uint>(dotVal) & 0x7F800000u) != 0x7F800000u)) {
                        outAcc = fma(dotVal, rw, outAcc);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (active && sub == 0) {
            out[ulong(batch) * ulong(N) + ulong(row)] = static_cast<T>(outAcc);
        }
        """
}
