import MLX

enum Qwen4TierB2MSL {
    static let header = """
        #include <metal_simdgroup>
        #include <metal_math>
        \(Qwen4UzuCacheControlMSL.header)

        constant float Q4B2_Q3_SCALE16[16] = {
            1.0f, 0.125f, 0.015625f, 0.001953125f, 0.000244140625f,
            1.0f, 0.25f, 0.03125f, 0.00390625f, 0.00048828125f,
            1.0f, 0.5f, 0.0625f, 0.0078125f, 0.0009765625f, 0.0001220703125f
        };

        inline float q4b2_wht32(float v, int lane) {
            for (int h = 1; h < 32; h <<= 1) {
                const float o = simd_shuffle_xor(v, ushort(h));
                v = o + (((lane & h) != 0) ? -v : v);
            }
            return v;
        }

        inline float q4b2_sum4_sub(float v) {
            v += simd_shuffle_xor(v, ushort(1));
            v += simd_shuffle_xor(v, ushort(2));
            return v;
        }

        inline float q4b2_sum8_sub(float v) {
            v += simd_shuffle_xor(v, ushort(1));
            v += simd_shuffle_xor(v, ushort(2));
            v += simd_shuffle_xor(v, ushort(4));
            return v;
        }

        inline float q4b2_q3_dot16_reg(uint h0, uint h1, uint h2, thread const float* x) {
            float a = float(h0 & 0x0007u) * x[0];
            a = fma(float(h0 & 0x0038u), x[1], a);
            a = fma(float(h0 & 0x01c0u), x[2], a);
            a = fma(float(h0 & 0x0e00u), x[3], a);
            a = fma(float(h0 & 0x7000u), x[4], a);
            a = fma(float(h0 >> 15) + float(h1 & 0x0003u) * 2.0f, x[5], a);
            a = fma(float(h1 & 0x001cu), x[6], a);
            a = fma(float(h1 & 0x00e0u), x[7], a);
            a = fma(float(h1 & 0x0700u), x[8], a);
            a = fma(float(h1 & 0x3800u), x[9], a);
            a = fma(float(h1 >> 14) + float(h2 & 0x0001u) * 4.0f, x[10], a);
            a = fma(float(h2 & 0x000eu), x[11], a);
            a = fma(float(h2 & 0x0070u), x[12], a);
            a = fma(float(h2 & 0x0380u), x[13], a);
            a = fma(float(h2 & 0x1c00u), x[14], a);
            a = fma(float(h2 & 0xe000u), x[15], a);
            return a;
        }

        inline float q4b2_q3_dot16_tg(uint h0, uint h1, uint h2, threadgroup const float* x) {
            float a = float(h0 & 0x0007u) * x[0];
            a = fma(float(h0 & 0x0038u), x[1], a);
            a = fma(float(h0 & 0x01c0u), x[2], a);
            a = fma(float(h0 & 0x0e00u), x[3], a);
            a = fma(float(h0 & 0x7000u), x[4], a);
            a = fma(float(h0 >> 15) + float(h1 & 0x0003u) * 2.0f, x[5], a);
            a = fma(float(h1 & 0x001cu), x[6], a);
            a = fma(float(h1 & 0x00e0u), x[7], a);
            a = fma(float(h1 & 0x0700u), x[8], a);
            a = fma(float(h1 & 0x3800u), x[9], a);
            a = fma(float(h1 >> 14) + float(h2 & 0x0001u) * 4.0f, x[10], a);
            a = fma(float(h2 & 0x000eu), x[11], a);
            a = fma(float(h2 & 0x0070u), x[12], a);
            a = fma(float(h2 & 0x0380u), x[13], a);
            a = fma(float(h2 & 0x1c00u), x[14], a);
            a = fma(float(h2 & 0xe000u), x[15], a);
            return a;
        }

        template <typename P>
        inline float q4b2_q3_dot64_tg(P wPtr, threadgroup const float* xp) {
            const uint w0 = load_cache_control<CachePolicy::BypassL1L2>(wPtr + 0);
            const uint w1 = load_cache_control<CachePolicy::BypassL1L2>(wPtr + 1);
            const uint w2 = load_cache_control<CachePolicy::BypassL1L2>(wPtr + 2);
            const uint w3 = load_cache_control<CachePolicy::BypassL1L2>(wPtr + 3);
            const uint w4 = load_cache_control<CachePolicy::BypassL1L2>(wPtr + 4);
            const uint w5 = load_cache_control<CachePolicy::BypassL1L2>(wPtr + 5);
            return q4b2_q3_dot16_tg(w0 & 0xffffu, w0 >> 16, w1 & 0xffffu, xp)
                 + q4b2_q3_dot16_tg(w1 >> 16, w2 & 0xffffu, w2 >> 16, xp + 16)
                 + q4b2_q3_dot16_tg(w3 & 0xffffu, w3 >> 16, w4 & 0xffffu, xp + 32)
                 + q4b2_q3_dot16_tg(w4 >> 16, w5 & 0xffffu, w5 >> 16, xp + 48);
        }

        inline float q4b2_u4_dot8_nosum(uint word, threadgroup const float* xp) {
            float a = float(word & 0xFu) * xp[0];
            a = fma(float((word >> 4) & 0xFu), xp[1], a);
            a = fma(float((word >> 8) & 0xFu), xp[2], a);
            a = fma(float((word >> 12) & 0xFu), xp[3], a);
            a = fma(float((word >> 16) & 0xFu), xp[4], a);
            a = fma(float((word >> 20) & 0xFu), xp[5], a);
            a = fma(float((word >> 24) & 0xFu), xp[6], a);
            a = fma(float((word >> 28) & 0xFu), xp[7], a);
            return a;
        }

        inline float q4b2_u4_dot32_nosum(uint4 wv, threadgroup const float* xp) {
            return q4b2_u4_dot8_nosum(wv.x, xp)
                 + q4b2_u4_dot8_nosum(wv.y, xp + 8)
                 + q4b2_u4_dot8_nosum(wv.z, xp + 16)
                 + q4b2_u4_dot8_nosum(wv.w, xp + 24);
        }
        """

    static let moeDualWHT64Source = """
        const int K = int(x_shape[0]);
        const int E_PRE = PER_EXPERT_PRE ? int(up_pre_shape[0]) : 1;
        const int blk = int(thread_position_in_grid.y);
        const int t = int(thread_position_in_grid.z);
        const int lane = int(thread_index_in_simdgroup);
        const int c0 = blk * 64 + lane;
        const int c1 = c0 + 32;
        const size_t outOff = size_t(t) * size_t(K);
        const int64_t expId = int64_t(expert_idx[t]);
        if (PER_EXPERT_PRE && (expId < 0 || expId >= int64_t(E_PRE))) {
            rot_up[outOff + size_t(c0)] = static_cast<T>(0.0f);
            rot_up[outOff + size_t(c1)] = static_cast<T>(0.0f);
            rot_gate[outOff + size_t(c0)] = static_cast<T>(0.0f);
            rot_gate[outOff + size_t(c1)] = static_cast<T>(0.0f);
            return;
        }
        const size_t preBase = PER_EXPERT_PRE ? (size_t(expId) * size_t(K)) : size_t(0);
        const float xv0 = float(x[c0]);
        const float xv1 = float(x[c1]);
        const float au0 = q4b2_wht32(xv0 * float(up_pre[preBase + size_t(c0)]), lane);
        const float au1 = q4b2_wht32(xv1 * float(up_pre[preBase + size_t(c1)]), lane);
        rot_up[outOff + size_t(c0)] = static_cast<T>((au0 + au1) * 0.125f);
        rot_up[outOff + size_t(c1)] = static_cast<T>((au0 - au1) * 0.125f);
        const float ag0 = q4b2_wht32(xv0 * float(gate_pre[preBase + size_t(c0)]), lane);
        const float ag1 = q4b2_wht32(xv1 * float(gate_pre[preBase + size_t(c1)]), lane);
        rot_gate[outOff + size_t(c0)] = static_cast<T>((ag0 + ag1) * 0.125f);
        rot_gate[outOff + size_t(c1)] = static_cast<T>((ag0 - ag1) * 0.125f);
        """
}

extension Qwen4TierB2MSL {
    static let moeUpGateQ3QMVSource = """
        const int K = int(rot_up_shape[1]);
        const int N = int(up_w_shape[1]);
        const int E_SLOTS = int(up_w_shape[0]);
        const int E_MAP = int(up_slot_map_shape[0]);
        const int t = int(threadgroup_position_in_grid.z);
        const int tgY = int(threadgroup_position_in_grid.y);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int n0 = (tgY * 4 + sg) * 4;
        const int64_t expId = int64_t(expert_idx[t]);
        const int upSlot = (expId >= 0 && expId < int64_t(E_MAP)) ? int(up_slot_map[expId]) : -1;
        const int gateSlot = (expId >= 0 && expId < int64_t(E_MAP)) ? int(gate_slot_map[expId]) : -1;
        if (tgY == 0 && sg == 0 && lane == 0) {
            missed_out[t] = (upSlot < 0 || gateSlot < 0) ? 1 : 0;
        }
        if (n0 >= N) { return; }
        const int last = min(3, N - 1 - n0);
        if (upSlot < 0 || upSlot >= E_SLOTS || gateSlot < 0 || gateSlot >= E_SLOTS) {
            if (lane == 0) {
                for (int r = 0; r <= last; ++r) {
                    act_out[size_t(t) * size_t(N) + size_t(n0 + r)] = static_cast<T>(0.0f);
                }
            }
            return;
        }
        const int numGroups = K >> 6;
        const int wpr = numGroups * 6;
        float accU[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float accG[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const size_t tBase = size_t(t) * size_t(K);
        for (int g = lane; g < numGroups; g += 32) {
            const size_t xBase = tBase + size_t(g * 64);
            float dqU[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float uSum = 0.0f;
            for (int q = 0; q < 4; ++q) {
                float xv[16];
                const size_t qOff = xBase + size_t(q * 16);
                for (int j = 0; j < 16; ++j) {
                    const float v = float(rot_up[qOff + size_t(j)]);
                    uSum += v;
                    xv[j] = v * Q4B2_Q3_SCALE16[j];
                }
                const int wPair = (q >> 1) * 3;
                const bool hiHalf = (q & 1) != 0;
                for (int r = 0; r <= last; ++r) {
                    const size_t upRow = size_t(upSlot) * size_t(N) + size_t(n0 + r);
                    const device uint* wp = up_w + upRow * size_t(wpr) + size_t(g * 6 + wPair);
                    const uint wA = load_cache_control<CachePolicy::BypassL1L2>(wp + (hiHalf ? 1 : 0));
                    const uint wB = load_cache_control<CachePolicy::BypassL1L2>(wp + (hiHalf ? 2 : 1));
                    const uint h0 = hiHalf ? (wA >> 16) : (wA & 0xffffu);
                    const uint h1 = hiHalf ? (wB & 0xffffu) : (wA >> 16);
                    const uint h2 = hiHalf ? (wB >> 16) : (wB & 0xffffu);
                    dqU[r] += q4b2_q3_dot16_reg(h0, h1, h2, xv);
                }
            }
            for (int r = 0; r <= last; ++r) {
                const size_t upRow = size_t(upSlot) * size_t(N) + size_t(n0 + r);
                const size_t sgOff = upRow * size_t(numGroups) + size_t(g);
                accU[r] += fma(
                    dqU[r],
                    float(load_cache_control<CachePolicy::BypassL1>(up_scales + sgOff)),
                    uSum * float(load_cache_control<CachePolicy::BypassL1>(up_biases + sgOff))
                );
            }
            float dqG[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float gSum = 0.0f;
            for (int q = 0; q < 4; ++q) {
                float xv[16];
                const size_t qOff = xBase + size_t(q * 16);
                for (int j = 0; j < 16; ++j) {
                    const float v = float(rot_gate[qOff + size_t(j)]);
                    gSum += v;
                    xv[j] = v * Q4B2_Q3_SCALE16[j];
                }
                const int wPair = (q >> 1) * 3;
                const bool hiHalf = (q & 1) != 0;
                for (int r = 0; r <= last; ++r) {
                    const size_t gateRow = size_t(gateSlot) * size_t(N) + size_t(n0 + r);
                    const device uint* wp = gate_w + gateRow * size_t(wpr) + size_t(g * 6 + wPair);
                    const uint wA = load_cache_control<CachePolicy::BypassL1L2>(wp + (hiHalf ? 1 : 0));
                    const uint wB = load_cache_control<CachePolicy::BypassL1L2>(wp + (hiHalf ? 2 : 1));
                    const uint h0 = hiHalf ? (wA >> 16) : (wA & 0xffffu);
                    const uint h1 = hiHalf ? (wB & 0xffffu) : (wA >> 16);
                    const uint h2 = hiHalf ? (wB >> 16) : (wB & 0xffffu);
                    dqG[r] += q4b2_q3_dot16_reg(h0, h1, h2, xv);
                }
            }
            for (int r = 0; r <= last; ++r) {
                const size_t gateRow = size_t(gateSlot) * size_t(N) + size_t(n0 + r);
                const size_t sgOff = gateRow * size_t(numGroups) + size_t(g);
                accG[r] += fma(
                    dqG[r],
                    float(load_cache_control<CachePolicy::BypassL1>(gate_scales + sgOff)),
                    gSum * float(load_cache_control<CachePolicy::BypassL1>(gate_biases + sgOff))
                );
            }
        }
        for (int r = 0; r <= last; ++r) {
            const float uVal = simd_sum(accU[r]);
            const float gVal = simd_sum(accG[r]);
            if (lane == 0) {
                const float gT = float(static_cast<T>(gVal));
                const float uT = float(static_cast<T>(uVal));
                act_out[size_t(t) * size_t(N) + size_t(n0 + r)] = static_cast<T>((gT / (1.0f + exp(-gT))) * uT);
            }
        }
        """
}

extension Qwen4TierB2MSL {
    static let moeDownQ3ReduceActSource = """
        const int TOPK = int(act_shape[0]);
        const int E_SLOTS = int(w_shape[0]);
        const int N = int(w_shape[1]);
        const int E_MAP = int(down_slot_map_shape[0]);
        const int E_PRE = PER_EXPERT_PRE ? int(pre_scale_shape[0]) : 1;
        const int tgY = int(threadgroup_position_in_grid.y);
        const int tid = int(thread_index_in_threadgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int sub = lane & 7;
        const int row = tgY * 16 + (tid >> 3);
        const bool active = row < N;
        threadgroup float tg_x[512];
        threadgroup float tg_xsum[8];
        const float sc16 = Q4B2_Q3_SCALE16[lane & 15];
        float outAcc = 0.0f;
        for (int t = 0; t < TOPK; ++t) {
            const int64_t expId = int64_t(expert_idx[t]);
            const int slotE = (expId >= 0 && expId < int64_t(E_MAP)) ? int(down_slot_map[expId]) : -1;
            const bool validPre = !PER_EXPERT_PRE || (expId >= 0 && expId < int64_t(E_PRE));
            const bool validSlot = slotE >= 0 && slotE < E_SLOTS && validPre;
            if (tgY == 0 && tid == 0) {
                missed_out[t] = (slotE < 0) ? 1 : 0;
            }
            const size_t preBase = (PER_EXPERT_PRE && validPre) ? (size_t(expId) * size_t(512)) : size_t(0);
            const size_t inBase = size_t(t) * size_t(512);
            for (int blk = sg; blk < 8; blk += 4) {
                const int c0 = blk * 64 + lane;
                const int c1 = c0 + 32;
                float r0 = 0.0f, r1 = 0.0f;
                if (validSlot) {
                    const float a0 = q4b2_wht32(float(act[inBase + size_t(c0)]) * float(pre_scale[preBase + size_t(c0)]), lane);
                    const float a1 = q4b2_wht32(float(act[inBase + size_t(c1)]) * float(pre_scale[preBase + size_t(c1)]), lane);
                    r0 = float(static_cast<T>((a0 + a1) * 0.125f));
                    r1 = float(static_cast<T>((a0 - a1) * 0.125f));
                }
                const float gsum = simd_sum(r0 + r1);
                if (lane == 0) { tg_xsum[blk] = gsum; }
                tg_x[c0] = r0 * sc16;
                tg_x[c1] = r1 * sc16;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active && validSlot) {
                const size_t rIdx = size_t(slotE) * size_t(N) + size_t(row);
                const device uint* wPtr = w + rIdx * size_t(48) + size_t(sub * 6);
                const float dq = q4b2_q3_dot64_tg(wPtr, tg_x + sub * 64);
                const size_t sgOff = rIdx * size_t(8) + size_t(sub);
                const float part = fma(
                    dq,
                    float(load_cache_control<CachePolicy::BypassL1>(scales + sgOff)),
                    tg_xsum[sub] * float(load_cache_control<CachePolicy::BypassL1>(biases + sgOff))
                );
                const float dotVal = q4b2_sum8_sub(part);
                if (sub == 0) {
                    outAcc = fma(float(static_cast<T>(dotVal)), float(router_w[t]), outAcc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (active && sub == 0) {
            if (HAS_SHARED) {
                float sh = float(shared_out[row]);
                if (HAS_GATE) {
                    const float g = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-float(shared_gate[0])));
                    sh = float(static_cast<T>(g)) * sh;
                }
                outAcc += sh;
            }
            out[row] = static_cast<T>(outAcc);
        }
        """

    static let hcUpMixQ4Source = """
        const int K = int(down_in_shape[0]);
        const int HC = int(normed_shape[0]);
        const int H = int(normed_shape[1]);
        const int numGroups = K >> 6;
        const int tid = int(thread_index_in_threadgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const float scale = as_type<float>(uint(SCALE_BITS));
        threadgroup float tg_x[512];
        threadgroup float tg_xsum[8];
        for (int blk = sg; blk < numGroups; blk += 4) {
            const int c0 = blk * 64 + lane;
            const int c1 = c0 + 32;
            const float v0 = float(down_in[c0]) * scale;
            const float v1 = float(down_in[c1]) * scale;
            const T s0 = static_cast<T>(v0 / (1.0f + exp(-v0)));
            const T s1 = static_cast<T>(v1 / (1.0f + exp(-v1)));
            const float a0 = q4b2_wht32(float(s0) * float(pre_scale[c0]), lane);
            const float a1 = q4b2_wht32(float(s1) * float(pre_scale[c1]), lane);
            const float r0 = float(static_cast<T>((a0 + a1) * 0.125f));
            const float r1 = float(static_cast<T>((a0 - a1) * 0.125f));
            const float gsum = simd_sum(r0 + r1);
            if (lane == 0) { tg_xsum[blk] = gsum; }
            tg_x[c0] = r0;
            tg_x[c1] = r1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int sub = lane & 3;
        const int col = int(threadgroup_position_in_grid.y) * 32 + (tid >> 2);
        if (col >= H) { return; }
        float acc = 0.0f;
        for (int h = 0; h < HC; ++h) {
            const size_t row = size_t(h) * size_t(H) + size_t(col);
            const device uint4* wRow = reinterpret_cast<const device uint4*>(w + row * size_t(K >> 3));
            float part = 0.0f;
            for (int g = sub; g < numGroups; g += 4) {
                const int kOff = g * 64;
                const float dq = q4b2_u4_dot32_nosum(
                                       load_cache_control<CachePolicy::BypassL1L2>(wRow + g * 2),
                                       tg_x + kOff
                                   )
                               + q4b2_u4_dot32_nosum(
                                       load_cache_control<CachePolicy::BypassL1L2>(wRow + g * 2 + 1),
                                       tg_x + kOff + 32
                                   );
                const size_t sgOff = row * size_t(numGroups) + size_t(g);
                part += fma(
                    dq,
                    float(load_cache_control<CachePolicy::BypassL1>(scales + sgOff)),
                    tg_xsum[g] * float(load_cache_control<CachePolicy::BypassL1>(biases + sgOff))
                );
            }
            const float uVal = q4b2_sum4_sub(part);
            if (sub == 0) {
                const float uT = float(static_cast<T>(uVal));
                const float sig = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-uT));
                acc = fma(sig, float(normed[row]), acc);
            }
        }
        if (sub == 0) {
            out[col] = static_cast<T>(acc / float(HC));
        }
        """
}

extension Qwen4TierB2MSL {
    static let gdnPreWHTABSource = """
        const int K = int(x_shape[0]);
        const int numBlocks = K >> 6;
        const int NA = int(wa_shape[0]);
        const int NB = int(wb_shape[0]);
        const int y = int(threadgroup_position_in_grid.y);
        const int lane = int(thread_index_in_simdgroup);
        if (y < numBlocks) {
            const int c0 = y * 64 + lane;
            const int c1 = c0 + 32;
            const float xv0 = float(x[c0]);
            const float xv1 = float(x[c1]);
            const float a0 = q4b2_wht32(xv0 * float(pre_qkv[c0]), lane);
            const float a1 = q4b2_wht32(xv1 * float(pre_qkv[c1]), lane);
            rot_qkv[c0] = static_cast<T>((a0 + a1) * 0.125f);
            rot_qkv[c1] = static_cast<T>((a0 - a1) * 0.125f);
            const float b0 = q4b2_wht32(xv0 * float(pre_z[c0]), lane);
            const float b1 = q4b2_wht32(xv1 * float(pre_z[c1]), lane);
            rot_z[c0] = static_cast<T>((b0 + b1) * 0.125f);
            rot_z[c1] = static_cast<T>((b0 - b1) * 0.125f);
            return;
        }
        const int row = y - numBlocks;
        const bool isA = row < NA;
        const int localRow = isA ? row : (row - NA);
        if (!isA && localRow >= NB) { return; }
        const size_t wOff = size_t(localRow) * size_t(K);
        float acc = 0.0f;
        for (int c = lane; c < K; c += 32) {
            const float wv = isA ? float(wa[wOff + size_t(c)]) : float(wb[wOff + size_t(c)]);
            acc = fma(float(x[c]), wv, acc);
        }
        const float total = simd_sum(acc);
        if (lane == 0) {
            if (isA) { out_a[localRow] = static_cast<T>(total); }
            else { out_b[localRow] = static_cast<T>(total); }
        }
        """

    static let dualWHT64GateSource = """
        const int K = int(x_shape[0]);
        const int numBlocks = K >> 6;
        const int y = int(threadgroup_position_in_grid.y);
        const int lane = int(thread_index_in_simdgroup);
        if (y < numBlocks) {
            const int c0 = y * 64 + lane;
            const int c1 = c0 + 32;
            const float xv0 = float(x[c0]);
            const float xv1 = float(x[c1]);
            const float a0 = q4b2_wht32(xv0 * float(pre_a[c0]), lane);
            const float a1 = q4b2_wht32(xv1 * float(pre_a[c1]), lane);
            rot_a[c0] = static_cast<T>((a0 + a1) * 0.125f);
            rot_a[c1] = static_cast<T>((a0 - a1) * 0.125f);
            const float b0 = q4b2_wht32(xv0 * float(pre_b[c0]), lane);
            const float b1 = q4b2_wht32(xv1 * float(pre_b[c1]), lane);
            rot_b[c0] = static_cast<T>((b0 + b1) * 0.125f);
            rot_b[c1] = static_cast<T>((b0 - b1) * 0.125f);
            return;
        }
        if (HAS_GATE && y == numBlocks) {
            float acc = 0.0f;
            for (int c = lane; c < K; c += 32) {
                acc = fma(float(x[c]), float(gate_w[c]), acc);
            }
            const float total = simd_sum(acc);
            if (lane == 0) { gate_out[0] = static_cast<T>(total); }
        }
        """

    static let quadWHT64Source = """
        const int blk = int(thread_position_in_grid.y);
        const int lane = int(thread_index_in_simdgroup);
        const int c0 = blk * 64 + lane;
        const int c1 = c0 + 32;
        const float xv0 = float(x[c0]);
        const float xv1 = float(x[c1]);
        const float q0 = q4b2_wht32(xv0 * float(pre_q[c0]), lane);
        const float q1 = q4b2_wht32(xv1 * float(pre_q[c1]), lane);
        rot_q[c0] = static_cast<T>((q0 + q1) * 0.125f);
        rot_q[c1] = static_cast<T>((q0 - q1) * 0.125f);
        const float k0 = q4b2_wht32(xv0 * float(pre_k[c0]), lane);
        const float k1 = q4b2_wht32(xv1 * float(pre_k[c1]), lane);
        rot_k[c0] = static_cast<T>((k0 + k1) * 0.125f);
        rot_k[c1] = static_cast<T>((k0 - k1) * 0.125f);
        const float v0 = q4b2_wht32(xv0 * float(pre_v[c0]), lane);
        const float v1 = q4b2_wht32(xv1 * float(pre_v[c1]), lane);
        rot_v[c0] = static_cast<T>((v0 + v1) * 0.125f);
        rot_v[c1] = static_cast<T>((v0 - v1) * 0.125f);
        const float i0 = q4b2_wht32(xv0 * float(pre_i[c0]), lane);
        const float i1 = q4b2_wht32(xv1 * float(pre_i[c1]), lane);
        rot_i[c0] = static_cast<T>((i0 + i1) * 0.125f);
        rot_i[c1] = static_cast<T>((i0 - i1) * 0.125f);
        """

    static let dualDenseMatvecSource = """
        const int K = int(x_shape[0]);
        const int NA = int(wa_shape[0]);
        const int NB = int(wb_shape[0]);
        const int row = int(threadgroup_position_in_grid.y);
        const int lane = int(thread_index_in_simdgroup);
        const bool isA = row < NA;
        const int localRow = isA ? row : (row - NA);
        if (!isA && localRow >= NB) { return; }
        const size_t wOff = size_t(localRow) * size_t(K);
        float acc = 0.0f;
        for (int c = lane; c < K; c += 32) {
            const float wv = isA ? float(wa[wOff + size_t(c)]) : float(wb[wOff + size_t(c)]);
            acc = fma(float(x[c]), wv, acc);
        }
        const float total = simd_sum(acc);
        if (lane == 0) {
            if (isA) { out_a[localRow] = static_cast<T>(total); }
            else { out_b[localRow] = static_cast<T>(total); }
        }
        """
}

let qwen4MoEDualWHT64Kernel = MLXFast.metalKernel(
    name: "qwen4_moe_dual_wht64",
    inputNames: ["x", "expert_idx", "up_pre", "gate_pre"],
    outputNames: ["rot_up", "rot_gate"],
    source: Qwen4TierB2MSL.moeDualWHT64Source,
    header: Qwen4TierB2MSL.header
)

let qwen4MoEUpGateQ3QMVKernel = MLXFast.metalKernel(
    name: "qwen4_moe_up_gate_q3_qmv",
    inputNames: [
        "rot_up", "rot_gate", "expert_idx", "up_slot_map", "gate_slot_map",
        "up_w", "up_scales", "up_biases",
        "gate_w", "gate_scales", "gate_biases",
    ],
    outputNames: ["act_out", "missed_out"],
    source: Qwen4TierB2MSL.moeUpGateQ3QMVSource,
    header: Qwen4TierB2MSL.header
)

let qwen4MoEDownQ3ReduceActKernel = MLXFast.metalKernel(
    name: "qwen4_moe_down_q3_reduce_act",
    inputNames: [
        "act", "expert_idx", "down_slot_map", "router_w",
        "pre_scale", "w", "scales", "biases",
        "shared_out", "shared_gate",
    ],
    outputNames: ["out", "missed_out"],
    source: Qwen4TierB2MSL.moeDownQ3ReduceActSource,
    header: Qwen4TierB2MSL.header
)

let qwen4HCUpMixQ4Kernel = MLXFast.metalKernel(
    name: "qwen4_hc_up_mix_q4",
    inputNames: ["down_in", "pre_scale", "w", "scales", "biases", "normed"],
    outputNames: ["out"],
    source: Qwen4TierB2MSL.hcUpMixQ4Source,
    header: Qwen4TierB2MSL.header
)

let qwen4GDNPreWHTABKernel = MLXFast.metalKernel(
    name: "qwen4_gdn_pre_wht_ab",
    inputNames: ["x", "pre_qkv", "pre_z", "wa", "wb"],
    outputNames: ["rot_qkv", "rot_z", "out_a", "out_b"],
    source: Qwen4TierB2MSL.gdnPreWHTABSource,
    header: Qwen4TierB2MSL.header
)

let qwen4DualWHT64GateKernel = MLXFast.metalKernel(
    name: "qwen4_dual_wht64_gate",
    inputNames: ["x", "pre_a", "pre_b", "gate_w"],
    outputNames: ["rot_a", "rot_b", "gate_out"],
    source: Qwen4TierB2MSL.dualWHT64GateSource,
    header: Qwen4TierB2MSL.header
)

let qwen4QuadWHT64Kernel = MLXFast.metalKernel(
    name: "qwen4_quad_wht64",
    inputNames: ["x", "pre_q", "pre_k", "pre_v", "pre_i"],
    outputNames: ["rot_q", "rot_k", "rot_v", "rot_i"],
    source: Qwen4TierB2MSL.quadWHT64Source,
    header: Qwen4TierB2MSL.header
)

let qwen4DualDenseMatvecKernel = MLXFast.metalKernel(
    name: "qwen4_dual_dense_matvec",
    inputNames: ["x", "wa", "wb"],
    outputNames: ["out_a", "out_b"],
    source: Qwen4TierB2MSL.dualDenseMatvecSource,
    header: Qwen4TierB2MSL.header
)
