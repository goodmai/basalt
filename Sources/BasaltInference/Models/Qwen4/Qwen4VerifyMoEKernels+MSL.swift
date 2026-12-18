import MLX

enum Qwen4VerifyMoEMSL {
    static let dualWHT64Source = """
        const int S = int(x_shape[0]);
        const int K = int(x_shape[1]);
        const int numGroups = K >> 6;
        const int E_PRE = PER_EXPERT_PRE ? int(up_pre_shape[0]) : 1;
        const int blk = int(thread_position_in_grid.y);
        const int p = int(thread_position_in_grid.z);
        const int lane = int(thread_index_in_simdgroup);
        const int c0 = blk * 64 + lane;
        const int c1 = c0 + 32;
        const size_t outOff = size_t(p) * size_t(K);
        const size_t sumOff = size_t(p) * size_t(numGroups) + size_t(blk);
        const int tok = int(pair_tok[p]);
        const int64_t expId = int64_t(pair_exp[p]);
        if (tok < 0 || tok >= S || (PER_EXPERT_PRE && (expId < 0 || expId >= int64_t(E_PRE)))) {
            rot_up[outOff + size_t(c0)] = 0.0f;
            rot_up[outOff + size_t(c1)] = 0.0f;
            rot_gate[outOff + size_t(c0)] = 0.0f;
            rot_gate[outOff + size_t(c1)] = 0.0f;
            if (lane == 0) {
                xsum_up[sumOff] = 0.0f;
                xsum_gate[sumOff] = 0.0f;
            }
            return;
        }
        const float sc16 = Q4B2_Q3_SCALE16[lane & 15];
        const size_t xBase = size_t(tok) * size_t(K);
        const size_t preBase = PER_EXPERT_PRE ? (size_t(expId) * size_t(K)) : size_t(0);
        const float xv0 = float(x[xBase + size_t(c0)]);
        const float xv1 = float(x[xBase + size_t(c1)]);
        const float au0 = q4b2_wht32(xv0 * float(up_pre[preBase + size_t(c0)]), lane);
        const float au1 = q4b2_wht32(xv1 * float(up_pre[preBase + size_t(c1)]), lane);
        const float ru0 = float(static_cast<T>((au0 + au1) * 0.125f));
        const float ru1 = float(static_cast<T>((au0 - au1) * 0.125f));
        const float uSum = simd_sum(ru0 + ru1);
        rot_up[outOff + size_t(c0)] = ru0 * sc16;
        rot_up[outOff + size_t(c1)] = ru1 * sc16;
        const float ag0 = q4b2_wht32(xv0 * float(gate_pre[preBase + size_t(c0)]), lane);
        const float ag1 = q4b2_wht32(xv1 * float(gate_pre[preBase + size_t(c1)]), lane);
        const float rg0 = float(static_cast<T>((ag0 + ag1) * 0.125f));
        const float rg1 = float(static_cast<T>((ag0 - ag1) * 0.125f));
        const float gSum = simd_sum(rg0 + rg1);
        rot_gate[outOff + size_t(c0)] = rg0 * sc16;
        rot_gate[outOff + size_t(c1)] = rg1 * sc16;
        if (lane == 0) {
            xsum_up[sumOff] = uSum;
            xsum_gate[sumOff] = gSum;
        }
        """

    static let upGateQ3GroupedSource = """
        const int P = int(rot_up_shape[0]);
        const int K = int(rot_up_shape[1]);
        const int E_SLOTS = int(up_w_shape[0]);
        const int N = int(up_w_shape[1]);
        const int u = int(threadgroup_position_in_grid.z);
        const int tgY = int(threadgroup_position_in_grid.y);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int n0 = (tgY * 4 + sg) * 2;
        if (n0 >= N) { return; }
        const int last = min(1, N - 1 - n0);
        const int upSlot = int(group_meta[u * 4 + 0]);
        const int gateSlot = int(group_meta[u * 4 + 1]);
        const int pStart = int(group_meta[u * 4 + 2]);
        const int pCount = int(group_meta[u * 4 + 3]);
        if (pCount <= 0 || pStart < 0 || pStart + pCount > P) { return; }
        if (upSlot < 0 || upSlot >= E_SLOTS || gateSlot < 0 || gateSlot >= E_SLOTS) {
            if (lane == 0) {
                for (int m = 0; m < pCount; ++m) {
                    const size_t base = size_t(pStart + m) * size_t(N);
                    for (int r = 0; r <= last; ++r) {
                        act_out[base + size_t(n0 + r)] = static_cast<T>(0.0f);
                    }
                }
            }
            return;
        }
        const int numGroups = K >> 6;
        const int wpr = numGroups * 6;
        for (int m0 = 0; m0 < pCount; m0 += 4) {
            const int cnt = min(4, pCount - m0);
            float acc[2][4];
            for (int r = 0; r < 2; ++r) {
                for (int m = 0; m < 4; ++m) { acc[r][m] = 0.0f; }
            }
            for (int g = lane; g < numGroups; g += 32) {
                for (int r = 0; r <= last; ++r) {
                    const size_t upRow = size_t(upSlot) * size_t(N) + size_t(n0 + r);
                    const device uint* wp = up_w + upRow * size_t(wpr) + size_t(g * 6);
                    const uint w0 = load_cache_control<CachePolicy::BypassL1L2>(wp + 0);
                    const uint w1 = load_cache_control<CachePolicy::BypassL1L2>(wp + 1);
                    const uint w2 = load_cache_control<CachePolicy::BypassL1L2>(wp + 2);
                    const uint w3 = load_cache_control<CachePolicy::BypassL1L2>(wp + 3);
                    const uint w4 = load_cache_control<CachePolicy::BypassL1L2>(wp + 4);
                    const uint w5 = load_cache_control<CachePolicy::BypassL1L2>(wp + 5);
                    const size_t sgOff = upRow * size_t(numGroups) + size_t(g);
                    const float sc = float(load_cache_control<CachePolicy::BypassL1>(up_scales + sgOff));
                    const float bi = float(load_cache_control<CachePolicy::BypassL1>(up_biases + sgOff));
                    for (int m = 0; m < cnt; ++m) {
                        const size_t gOff = size_t(pStart + m0 + m) * size_t(K) + size_t(g * 64);
                        const device float4* xp4 = reinterpret_cast<const device float4*>(rot_up + gOff);
                        float dq = 0.0f;
                        {
                            const float4 v0 = xp4[0], v1 = xp4[1], v2 = xp4[2], v3 = xp4[3];
                            float xv[16] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w };
                            dq += q4b2_q3_dot16_reg(w0 & 0xffffu, w0 >> 16, w1 & 0xffffu, xv);
                        }
                        {
                            const float4 v0 = xp4[4], v1 = xp4[5], v2 = xp4[6], v3 = xp4[7];
                            float xv[16] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w };
                            dq += q4b2_q3_dot16_reg(w1 >> 16, w2 & 0xffffu, w2 >> 16, xv);
                        }
                        {
                            const float4 v0 = xp4[8], v1 = xp4[9], v2 = xp4[10], v3 = xp4[11];
                            float xv[16] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w };
                            dq += q4b2_q3_dot16_reg(w3 & 0xffffu, w3 >> 16, w4 & 0xffffu, xv);
                        }
                        {
                            const float4 v0 = xp4[12], v1 = xp4[13], v2 = xp4[14], v3 = xp4[15];
                            float xv[16] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w };
                            dq += q4b2_q3_dot16_reg(w4 >> 16, w5 & 0xffffu, w5 >> 16, xv);
                        }
                        const float uSum = xsum_up[size_t(pStart + m0 + m) * size_t(numGroups) + size_t(g)];
                        acc[r][m] += fma(dq, sc, uSum * bi);
                    }
                }
            }
            float uOut[2][4];
            for (int r = 0; r <= last; ++r) {
                for (int m = 0; m < cnt; ++m) {
                    uOut[r][m] = simd_sum(acc[r][m]);
                    acc[r][m] = 0.0f;
                }
            }
            for (int g = lane; g < numGroups; g += 32) {
                for (int r = 0; r <= last; ++r) {
                    const size_t gateRow = size_t(gateSlot) * size_t(N) + size_t(n0 + r);
                    const device uint* wp = gate_w + gateRow * size_t(wpr) + size_t(g * 6);
                    const uint w0 = load_cache_control<CachePolicy::BypassL1L2>(wp + 0);
                    const uint w1 = load_cache_control<CachePolicy::BypassL1L2>(wp + 1);
                    const uint w2 = load_cache_control<CachePolicy::BypassL1L2>(wp + 2);
                    const uint w3 = load_cache_control<CachePolicy::BypassL1L2>(wp + 3);
                    const uint w4 = load_cache_control<CachePolicy::BypassL1L2>(wp + 4);
                    const uint w5 = load_cache_control<CachePolicy::BypassL1L2>(wp + 5);
                    const size_t sgOff = gateRow * size_t(numGroups) + size_t(g);
                    const float sc = float(load_cache_control<CachePolicy::BypassL1>(gate_scales + sgOff));
                    const float bi = float(load_cache_control<CachePolicy::BypassL1>(gate_biases + sgOff));
                    for (int m = 0; m < cnt; ++m) {
                        const size_t gOff = size_t(pStart + m0 + m) * size_t(K) + size_t(g * 64);
                        const device float4* xp4 = reinterpret_cast<const device float4*>(rot_gate + gOff);
                        float dq = 0.0f;
                        {
                            const float4 v0 = xp4[0], v1 = xp4[1], v2 = xp4[2], v3 = xp4[3];
                            float xv[16] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w };
                            dq += q4b2_q3_dot16_reg(w0 & 0xffffu, w0 >> 16, w1 & 0xffffu, xv);
                        }
                        {
                            const float4 v0 = xp4[4], v1 = xp4[5], v2 = xp4[6], v3 = xp4[7];
                            float xv[16] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w };
                            dq += q4b2_q3_dot16_reg(w1 >> 16, w2 & 0xffffu, w2 >> 16, xv);
                        }
                        {
                            const float4 v0 = xp4[8], v1 = xp4[9], v2 = xp4[10], v3 = xp4[11];
                            float xv[16] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w };
                            dq += q4b2_q3_dot16_reg(w3 & 0xffffu, w3 >> 16, w4 & 0xffffu, xv);
                        }
                        {
                            const float4 v0 = xp4[12], v1 = xp4[13], v2 = xp4[14], v3 = xp4[15];
                            float xv[16] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w };
                            dq += q4b2_q3_dot16_reg(w4 >> 16, w5 & 0xffffu, w5 >> 16, xv);
                        }
                        const float gSum = xsum_gate[size_t(pStart + m0 + m) * size_t(numGroups) + size_t(g)];
                        acc[r][m] += fma(dq, sc, gSum * bi);
                    }
                }
            }
            for (int r = 0; r <= last; ++r) {
                for (int m = 0; m < cnt; ++m) {
                    const float gVal = simd_sum(acc[r][m]);
                    if (lane == 0) {
                        const float gT = float(static_cast<T>(gVal));
                        const float uT = float(static_cast<T>(uOut[r][m]));
                        const float siluG = metal::precise::divide(gT, 1.0f + metal::precise::exp(-gT));
                        act_out[size_t(pStart + m0 + m) * size_t(N) + size_t(n0 + r)] = static_cast<T>(siluG * uT);
                    }
                }
            }
        }
        """

    static let downQ3GroupedSource = """
        const int P = int(act_shape[0]);
        const int E_SLOTS = int(w_shape[0]);
        const int N = int(w_shape[1]);
        const int E_PRE = PER_EXPERT_PRE ? int(pre_scale_shape[0]) : 1;
        const int u = int(threadgroup_position_in_grid.z);
        const int tgY = int(threadgroup_position_in_grid.y);
        const int tid = int(thread_index_in_threadgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int sub = lane & 7;
        const int row = tgY * 16 + (tid >> 3);
        const bool active = row < N;
        const int slotE = int(group_meta[u * 4 + 0]);
        const int64_t expId = int64_t(group_meta[u * 4 + 1]);
        const int pStart = int(group_meta[u * 4 + 2]);
        const int pCount = int(group_meta[u * 4 + 3]);
        const bool validPre = !PER_EXPERT_PRE || (expId >= 0 && expId < int64_t(E_PRE));
        const bool validSlot = slotE >= 0 && slotE < E_SLOTS && validPre && pStart >= 0 && pStart + pCount <= P;
        const size_t preBase = (PER_EXPERT_PRE && validPre) ? (size_t(expId) * size_t(512)) : size_t(0);
        threadgroup float tg_x[4][512];
        threadgroup float tg_xsum[4][8];
        const float sc16 = Q4B2_Q3_SCALE16[lane & 15];
        for (int m0 = 0; m0 < pCount; m0 += 4) {
            const int cnt = min(4, pCount - m0);
            for (int m = 0; m < cnt; ++m) {
                const size_t inBase = size_t(pStart + m0 + m) * size_t(512);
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
                    if (lane == 0) { tg_xsum[m][blk] = gsum; }
                    tg_x[m][c0] = r0 * sc16;
                    tg_x[m][c1] = r1 * sc16;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active && validSlot) {
                const size_t rIdx = size_t(slotE) * size_t(N) + size_t(row);
                const device uint* wPtr = w + rIdx * size_t(48) + size_t(sub * 6);
                const uint w0 = load_cache_control<CachePolicy::BypassL1L2>(wPtr + 0);
                const uint w1 = load_cache_control<CachePolicy::BypassL1L2>(wPtr + 1);
                const uint w2 = load_cache_control<CachePolicy::BypassL1L2>(wPtr + 2);
                const uint w3 = load_cache_control<CachePolicy::BypassL1L2>(wPtr + 3);
                const uint w4 = load_cache_control<CachePolicy::BypassL1L2>(wPtr + 4);
                const uint w5 = load_cache_control<CachePolicy::BypassL1L2>(wPtr + 5);
                const size_t sgOff = rIdx * size_t(8) + size_t(sub);
                const float sc = float(load_cache_control<CachePolicy::BypassL1>(scales + sgOff));
                const float bi = float(load_cache_control<CachePolicy::BypassL1>(biases + sgOff));
                for (int m = 0; m < cnt; ++m) {
                    threadgroup const float* xp = tg_x[m] + sub * 64;
                    const float dq = q4b2_q3_dot16_tg(w0 & 0xffffu, w0 >> 16, w1 & 0xffffu, xp)
                                   + q4b2_q3_dot16_tg(w1 >> 16, w2 & 0xffffu, w2 >> 16, xp + 16)
                                   + q4b2_q3_dot16_tg(w3 & 0xffffu, w3 >> 16, w4 & 0xffffu, xp + 32)
                                   + q4b2_q3_dot16_tg(w4 >> 16, w5 & 0xffffu, w5 >> 16, xp + 48);
                    const float part = fma(dq, sc, tg_xsum[m][sub] * bi);
                    const float dotVal = q4b2_sum8_sub(part);
                    if (sub == 0) {
                        const int dst = int(pair_out[pStart + m0 + m]);
                        if (dst >= 0 && dst < P) {
                            ye_out[size_t(dst) * size_t(N) + size_t(row)] = static_cast<T>(dotVal);
                        }
                    }
                }
            } else if (active) {
                if (sub == 0) {
                    for (int m = 0; m < cnt; ++m) {
                        const int dst = int(pair_out[pStart + m0 + m]);
                        if (dst >= 0 && dst < P) {
                            ye_out[size_t(dst) * size_t(N) + size_t(row)] = static_cast<T>(0.0f);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        """

    static let splitReduceSource = """
        const int col = int(thread_position_in_grid.x);
        const int tok = int(thread_position_in_grid.y);
        const int S = int(meta[0]);
        const int K = int(meta[1]);
        const int N = int(meta[2]);
        const int resCount = int(meta[3]);
        const int missCount = int(meta[4]);
        const int hasShared = int(meta[5]);
        const int hasGate = int(meta[6]);
        if (col >= N || tok >= S) { return; }
        float acc = 0.0f;
        const size_t baseK = size_t(tok) * size_t(K);
        for (int k = 0; k < K; ++k) {
            const int idx = int(comb_inv[baseK + size_t(k)]);
            float val = 0.0f;
            if (idx >= 0 && idx < resCount) {
                val = float(ye_res[size_t(idx) * size_t(N) + size_t(col)]);
            } else if (idx >= resCount && idx < resCount + missCount) {
                val = float(ye_miss[size_t(idx - resCount) * size_t(N) + size_t(col)]);
            }
            acc = fma(val, float(weights[baseK + size_t(k)]), acc);
        }
        T outVal = static_cast<T>(acc);
        if (hasShared != 0) {
            const T sh = shared_out[size_t(tok) * size_t(N) + size_t(col)];
            if (hasGate != 0) {
                const float g = float(shared_gate[tok]);
                const T sig = static_cast<T>(metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-g)));
                outVal = static_cast<T>(float(outVal) + float(sig) * float(sh));
            } else {
                outVal = static_cast<T>(float(outVal) + float(sh));
            }
        }
        out[size_t(tok) * size_t(N) + size_t(col)] = outVal;
        """
}

let qwen4VerifyMoEDualWHT64Kernel = MLXFast.metalKernel(
    name: "qwen4_verify_moe_dual_wht64",
    inputNames: ["x", "pair_tok", "pair_exp", "up_pre", "gate_pre"],
    outputNames: ["rot_up", "rot_gate", "xsum_up", "xsum_gate"],
    source: Qwen4VerifyMoEMSL.dualWHT64Source,
    header: Qwen4TierB2MSL.header
)

let qwen4VerifyMoEUpGateQ3GroupedKernel = MLXFast.metalKernel(
    name: "qwen4_verify_moe_up_gate_q3_grouped",
    inputNames: [
        "rot_up", "rot_gate", "xsum_up", "xsum_gate", "group_meta",
        "up_w", "up_scales", "up_biases",
        "gate_w", "gate_scales", "gate_biases",
    ],
    outputNames: ["act_out"],
    source: Qwen4VerifyMoEMSL.upGateQ3GroupedSource,
    header: Qwen4TierB2MSL.header
)

let qwen4VerifyMoEDownQ3GroupedKernel = MLXFast.metalKernel(
    name: "qwen4_verify_moe_down_q3_grouped",
    inputNames: [
        "act", "group_meta", "pair_out",
        "pre_scale", "w", "scales", "biases",
    ],
    outputNames: ["ye_out"],
    source: Qwen4VerifyMoEMSL.downQ3GroupedSource,
    header: Qwen4TierB2MSL.header
)

let qwen4VerifyMoESplitReduceKernel = MLXFast.metalKernel(
    name: "qwen4_verify_moe_split_reduce",
    inputNames: ["ye_res", "ye_miss", "comb_inv", "weights", "shared_out", "shared_gate", "meta"],
    outputNames: ["out"],
    source: Qwen4VerifyMoEMSL.splitReduceSource
)
