import MLX

public enum ModelGeometryMSLPrelude {
    public static func macros(
        for configuration: Qwen4Configuration,
        defaults: Qwen4ModelGeometry = .flashNext
    ) -> String {
        macros(for: Qwen4ModelGeometry(configuration: configuration), defaults: defaults)
    }

    public static func macros(
        for geometry: Qwen4ModelGeometry,
        defaults: Qwen4ModelGeometry = .flashNext
    ) -> String {
        var lines: [String] = []
        func emit(_ name: String, _ value: Int, _ defaultValue: Int) {
            if value != defaultValue {
                lines.append("#define \(name) \(value)")
            }
        }
        emit("GEO_N", geometry.hiddenSize, defaults.hiddenSize)
        emit("GEO_HC", geometry.hcCount, defaults.hcCount)
        emit("GEO_LR", geometry.hcLowrank, defaults.hcLowrank)
        emit("GEO_NFF", geometry.moeIntermediateSize, defaults.moeIntermediateSize)
        emit("GEO_TOPK", geometry.numExpertsPerToken, defaults.numExpertsPerToken)
        emit("GEO_NEXP", geometry.numExperts, defaults.numExperts)
        emit("GEO_NL", geometry.numHiddenLayers, defaults.numHiddenLayers)
        emit("GEO_QH", geometry.numAttentionHeads, defaults.numAttentionHeads)
        emit("GEO_QKV", geometry.numKeyValueHeads, defaults.numKeyValueHeads)
        emit("GEO_QD", geometry.headDim, defaults.headDim)
        emit("GEO_BUD", geometry.selectionBudgetCells, defaults.selectionBudgetCells)
        emit("GEO_NJ", geometry.hiddenSize / 256, defaults.hiddenSize / 256)
        emit("GEO_GRU_NU", (geometry.hcLowrank / 32 + 3) / 4, (defaults.hcLowrank / 32 + 3) / 4)
        emit("GEO_CONV", geometry.ssmConvChannels, defaults.ssmConvChannels)
        emit("GEO_ZV", geometry.ssmValueDim, defaults.ssmValueDim)
        emit("GEO_GDN_FUSED", geometry.gdnFusedRows, defaults.gdnFusedRows)
        return lines.isEmpty ? "" : lines.joined(separator: "\n") + "\n"
    }
}

enum Qwen4DecodeKernelMSL {
    static let header = """
        #include <metal_simdgroup>
        #include <metal_math>
        \(Qwen4UzuCacheControlMSL.header)

        inline float q4d_wht32(float v, int lane) {
            for (int h = 1; h < 32; h <<= 1) {
                const float o = simd_shuffle_xor(v, ushort(h));
                v = o + (((lane & h) != 0) ? -v : v);
            }
            return v;
        }

        inline float q4d_dot8_tg(uint word, threadgroup const float* xp, thread float& xsum) {
            const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
            xsum += ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            float a = float(word & 0xFu) * x0;
            a = fma(float((word >> 4) & 0xFu), x1, a);
            a = fma(float((word >> 8) & 0xFu), x2, a);
            a = fma(float((word >> 12) & 0xFu), x3, a);
            a = fma(float((word >> 16) & 0xFu), x4, a);
            a = fma(float((word >> 20) & 0xFu), x5, a);
            a = fma(float((word >> 24) & 0xFu), x6, a);
            a = fma(float((word >> 28) & 0xFu), x7, a);
            return a;
        }

        inline float q4d_dot32_u4_tg(uint4 wv, threadgroup const float* xp, thread float& xsum) {
            return q4d_dot8_tg(wv.x, xp, xsum)
                 + q4d_dot8_tg(wv.y, xp + 8, xsum)
                 + q4d_dot8_tg(wv.z, xp + 16, xsum)
                 + q4d_dot8_tg(wv.w, xp + 24, xsum);
        }

        inline float q4d_dot32_q3_tg(uint w0, uint w1, uint w2, threadgroup const float* x, thread float& xsum) {
            float a = 0.0f;
            float s = 0.0f;
            float v;
            v = x[0];  s += v; a = fma(float(w0 & 7u), v, a);
            v = x[1];  s += v; a = fma(float((w0 >> 3) & 7u), v, a);
            v = x[2];  s += v; a = fma(float((w0 >> 6) & 7u), v, a);
            v = x[3];  s += v; a = fma(float((w0 >> 9) & 7u), v, a);
            v = x[4];  s += v; a = fma(float((w0 >> 12) & 7u), v, a);
            v = x[5];  s += v; a = fma(float((w0 >> 15) & 7u), v, a);
            v = x[6];  s += v; a = fma(float((w0 >> 18) & 7u), v, a);
            v = x[7];  s += v; a = fma(float((w0 >> 21) & 7u), v, a);
            v = x[8];  s += v; a = fma(float((w0 >> 24) & 7u), v, a);
            v = x[9];  s += v; a = fma(float((w0 >> 27) & 7u), v, a);
            v = x[10]; s += v; a = fma(float((w0 >> 30) | ((w1 & 1u) << 2)), v, a);
            v = x[11]; s += v; a = fma(float((w1 >> 1) & 7u), v, a);
            v = x[12]; s += v; a = fma(float((w1 >> 4) & 7u), v, a);
            v = x[13]; s += v; a = fma(float((w1 >> 7) & 7u), v, a);
            v = x[14]; s += v; a = fma(float((w1 >> 10) & 7u), v, a);
            v = x[15]; s += v; a = fma(float((w1 >> 13) & 7u), v, a);
            v = x[16]; s += v; a = fma(float((w1 >> 16) & 7u), v, a);
            v = x[17]; s += v; a = fma(float((w1 >> 19) & 7u), v, a);
            v = x[18]; s += v; a = fma(float((w1 >> 22) & 7u), v, a);
            v = x[19]; s += v; a = fma(float((w1 >> 25) & 7u), v, a);
            v = x[20]; s += v; a = fma(float((w1 >> 28) & 7u), v, a);
            v = x[21]; s += v; a = fma(float((w1 >> 31) | ((w2 & 3u) << 1)), v, a);
            v = x[22]; s += v; a = fma(float((w2 >> 2) & 7u), v, a);
            v = x[23]; s += v; a = fma(float((w2 >> 5) & 7u), v, a);
            v = x[24]; s += v; a = fma(float((w2 >> 8) & 7u), v, a);
            v = x[25]; s += v; a = fma(float((w2 >> 11) & 7u), v, a);
            v = x[26]; s += v; a = fma(float((w2 >> 14) & 7u), v, a);
            v = x[27]; s += v; a = fma(float((w2 >> 17) & 7u), v, a);
            v = x[28]; s += v; a = fma(float((w2 >> 20) & 7u), v, a);
            v = x[29]; s += v; a = fma(float((w2 >> 23) & 7u), v, a);
            v = x[30]; s += v; a = fma(float((w2 >> 26) & 7u), v, a);
            v = x[31]; s += v; a = fma(float((w2 >> 29) & 7u), v, a);
            xsum += s;
            return a;
        }

        inline float q4d_sum8_sub(float v) {
            v += simd_shuffle_xor(v, ushort(1));
            v += simd_shuffle_xor(v, ushort(2));
            v += simd_shuffle_xor(v, ushort(4));
            return v;
        }
        """

    static let hcNormWHTSource = """
        const int H = int(x_shape[1]);
        const int h = int(threadgroup_position_in_grid.y);
        const int tid = int(thread_index_in_threadgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const float eps = as_type<float>(uint(EPS_BITS));
        const size_t base = size_t(h) * size_t(H);
        float ss = 0.0f;
        for (int c = tid; c < H; c += 256) {
            const float v = float(x[base + size_t(c)]);
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        threadgroup float partial[8];
        if (lane == 0) { partial[sg] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float s = (lane < 8) ? partial[lane] : 0.0f;
            partial[0] = simd_sum(s);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = rsqrt(partial[0] / float(H) + eps);
        const int blocks = H >> 6;
        for (int blk = sg; blk < blocks; blk += 8) {
            const size_t c0 = base + size_t(blk * 64 + lane);
            const size_t c1 = c0 + 32;
            const T n0 = static_cast<T>(float(x[c0]) * inv * (1.0f + float(norm_w[c0])));
            const T n1 = static_cast<T>(float(x[c1]) * inv * (1.0f + float(norm_w[c1])));
            normed[c0] = n0;
            normed[c1] = n1;
            const float a0 = q4d_wht32(float(n0) * float(pre_scale[c0]), lane);
            const float a1 = q4d_wht32(float(n1) * float(pre_scale[c1]), lane);
            rotated[c0] = static_cast<T>((a0 + a1) * 0.125f);
            rotated[c1] = static_cast<T>((a0 - a1) * 0.125f);
        }
        """

    static let siluScaleWHTSource = """
        const int blk = int(thread_position_in_grid.y);
        const int lane = int(thread_index_in_simdgroup);
        const float scale = as_type<float>(uint(SCALE_BITS));
        const int c0 = blk * 64 + lane;
        const int c1 = c0 + 32;
        const float v0 = float(x[c0]) * scale;
        const float v1 = float(x[c1]) * scale;
        const T s0 = static_cast<T>(v0 / (1.0f + exp(-v0)));
        const T s1 = static_cast<T>(v1 / (1.0f + exp(-v1)));
        const float a0 = q4d_wht32(float(s0) * float(pre_scale[c0]), lane);
        const float a1 = q4d_wht32(float(s1) * float(pre_scale[c1]), lane);
        out[c0] = static_cast<T>((a0 + a1) * 0.125f);
        out[c1] = static_cast<T>((a0 - a1) * 0.125f);
        """

    static let siluWHTQMV4512Source = """
        const int N = int(w_shape[0]);
        const int K = int(x_gate_shape[0]);
        const int BLKS = K >> 6;
        const int ROW_U4 = K >> 3;
        const int tid = int(thread_index_in_threadgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        threadgroup float tg_x[1024];
        for (int blk = sg; blk < BLKS; blk += 4) {
            const int c0 = blk * 64 + lane;
            const int c1 = c0 + 32;
            const float g0 = float(x_gate[c0]), g1 = float(x_gate[c1]);
            const T act0 = static_cast<T>((g0 / (1.0f + exp(-g0))) * float(x_up[c0]));
            const T act1 = static_cast<T>((g1 / (1.0f + exp(-g1))) * float(x_up[c1]));
            const float a0 = q4d_wht32(float(act0) * float(pre_scale[c0]), lane);
            const float a1 = q4d_wht32(float(act1) * float(pre_scale[c1]), lane);
            tg_x[c0] = float(static_cast<T>((a0 + a1) * 0.125f));
            tg_x[c1] = float(static_cast<T>((a0 - a1) * 0.125f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int row = int(threadgroup_position_in_grid.y) * 16 + (tid >> 3);
        if (row >= N) { return; }
        const device uint4* wRow = reinterpret_cast<const device uint4*>(w + size_t(row) * size_t(ROW_U4));
        const int sub = lane & 7;
        float part = 0.0f;
        for (int g = sub; g < BLKS; g += 8) {
            const int kOff = g * 64;
            float xsum = 0.0f;
            const float dq = q4d_dot32_u4_tg(
                                   load_cache_control<CachePolicy::BypassL1L2>(wRow + g * 2),
                                   tg_x + kOff,
                                   xsum
                               )
                           + q4d_dot32_u4_tg(
                                   load_cache_control<CachePolicy::BypassL1L2>(wRow + g * 2 + 1),
                                   tg_x + kOff + 32,
                                   xsum
                               );
            const size_t sgOff = size_t(row) * size_t(BLKS) + size_t(g);
            part += fma(
                dq,
                float(load_cache_control<CachePolicy::BypassL1>(scales + sgOff)),
                xsum * float(load_cache_control<CachePolicy::BypassL1>(biases + sgOff))
            );
        }
        const float total = q4d_sum8_sub(part);
        if (sub == 0) { out[row] = static_cast<T>(total); }
        """

    static let moeDownQ3ReduceSource = """
        const int TOPK = int(x_gate_shape[0]);
        const int K = int(x_gate_shape[1]);
        const int BLKS = K >> 6;
        const int ROW_Q3 = (K * 3) >> 5;
        const int E = int(w_shape[0]);
        const int N = int(w_shape[1]);
        const int E_PRE = PER_EXPERT_PRE ? int(pre_scale_shape[0]) : 1;
        const int tid = int(thread_index_in_threadgroup);
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lane = int(thread_index_in_simdgroup);
        const int sub = lane & 7;
        const int row = int(threadgroup_position_in_grid.y) * 16 + (tid >> 3);
        const bool active = row < N;
        threadgroup float tg_x[1024];
        float outAcc = 0.0f;
        for (int t = 0; t < TOPK; ++t) {
            const int64_t slotE = int64_t(slot_idx[t]);
            const int64_t preE = int64_t(pre_idx[t]);
            const bool validPre = !PER_EXPERT_PRE || (preE >= 0 && preE < int64_t(E_PRE));
            const size_t preBase = (PER_EXPERT_PRE && validPre) ? (size_t(preE) * size_t(K)) : size_t(0);
            const size_t inBase = size_t(t) * size_t(K);
            for (int blk = sg; blk < BLKS; blk += 4) {
                const int c0 = blk * 64 + lane;
                const int c1 = c0 + 32;
                float r0 = 0.0f, r1 = 0.0f;
                if (validPre) {
                    const float g0 = float(x_gate[inBase + size_t(c0)]);
                    const float g1 = float(x_gate[inBase + size_t(c1)]);
                    const T act0 = static_cast<T>((g0 / (1.0f + exp(-g0))) * float(x_up[inBase + size_t(c0)]));
                    const T act1 = static_cast<T>((g1 / (1.0f + exp(-g1))) * float(x_up[inBase + size_t(c1)]));
                    const float a0 = q4d_wht32(float(act0) * float(pre_scale[preBase + size_t(c0)]), lane);
                    const float a1 = q4d_wht32(float(act1) * float(pre_scale[preBase + size_t(c1)]), lane);
                    r0 = float(static_cast<T>((a0 + a1) * 0.125f));
                    r1 = float(static_cast<T>((a0 - a1) * 0.125f));
                }
                tg_x[c0] = r0;
                tg_x[c1] = r1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active && slotE >= 0 && slotE < int64_t(E) && validPre) {
                const size_t rIdx = size_t(slotE) * size_t(N) + size_t(row);
                float part = 0.0f;
                for (int g = sub; g < BLKS; g += 8) {
                    const device uint* wPtr = w + rIdx * size_t(ROW_Q3) + size_t(g * 6);
                    const int kOff = g * 64;
                    float xsum = 0.0f;
                    const float dq = q4d_dot32_q3_tg(
                                           load_cache_control<CachePolicy::BypassL1L2>(wPtr + 0),
                                           load_cache_control<CachePolicy::BypassL1L2>(wPtr + 1),
                                           load_cache_control<CachePolicy::BypassL1L2>(wPtr + 2),
                                           tg_x + kOff,
                                           xsum
                                       )
                                   + q4d_dot32_q3_tg(
                                           load_cache_control<CachePolicy::BypassL1L2>(wPtr + 3),
                                           load_cache_control<CachePolicy::BypassL1L2>(wPtr + 4),
                                           load_cache_control<CachePolicy::BypassL1L2>(wPtr + 5),
                                           tg_x + kOff + 32,
                                           xsum
                                       );
                    const size_t sgOff = rIdx * size_t(BLKS) + size_t(g);
                    part += fma(
                        dq,
                        float(load_cache_control<CachePolicy::BypassL1>(scales + sgOff)),
                        xsum * float(load_cache_control<CachePolicy::BypassL1>(biases + sgOff))
                    );
                }
                const float dotVal = q4d_sum8_sub(part);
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
}

let qwen4HCNormWHTKernel = MLXFast.metalKernel(
    name: "qwen4_hc_norm_wht",
    inputNames: ["x", "norm_w", "pre_scale"],
    outputNames: ["normed", "rotated"],
    source: Qwen4DecodeKernelMSL.hcNormWHTSource,
    header: Qwen4DecodeKernelMSL.header
)

let qwen4SiluScaleWHTKernel = MLXFast.metalKernel(
    name: "qwen4_silu_scale_wht",
    inputNames: ["x", "pre_scale"],
    outputNames: ["out"],
    source: Qwen4DecodeKernelMSL.siluScaleWHTSource,
    header: Qwen4DecodeKernelMSL.header
)

let qwen4SiluWHTQMV4512Kernel = MLXFast.metalKernel(
    name: "qwen4_silu_wht_qmv4_512",
    inputNames: ["x_gate", "x_up", "pre_scale", "w", "scales", "biases"],
    outputNames: ["out"],
    source: Qwen4DecodeKernelMSL.siluWHTQMV4512Source,
    header: Qwen4DecodeKernelMSL.header
)

let qwen4MoEDownQ3ReduceKernel = MLXFast.metalKernel(
    name: "qwen4_moe_down_q3_reduce",
    inputNames: ["x_gate", "x_up", "slot_idx", "pre_idx", "router_w", "pre_scale", "w", "scales", "biases", "shared_out", "shared_gate"],
    outputNames: ["out"],
    source: Qwen4DecodeKernelMSL.moeDownQ3ReduceSource,
    header: Qwen4DecodeKernelMSL.header
)
