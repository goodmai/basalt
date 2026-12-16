import BasaltCore
import Foundation
import MLX
import MLXNN

enum Qwen4LAMQStagesMSL {
    static let sharedHeader = """
        #include <metal_simdgroup>
        #include <metal_math>

        template <typename P> inline float q4l_load_f(P ptr, ulong idx) { return float(ptr[idx]); }
        template <typename P> inline uint q4l_load_u32(P ptr, ulong idx) { return uint(ptr[idx]); }
        template <typename P> inline int q4l_load_i32(P ptr, ulong idx) { return int(ptr[idx]); }
        template <typename P> inline ulong q4l_load_u64(P ptr, uint wordIdx) {
            return ulong(ptr[wordIdx]) | (ulong(ptr[wordIdx + 1u]) << 32u);
        }
        inline float q4l_safe_sigmoid(float v) {
            const float z = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(metal::abs(v)));
            return v < 0.0f ? z : (1.0f - z);
        }
        inline float q4l_safe_silu(float v) { return v * q4l_safe_sigmoid(v); }
        inline float q4l_safe_softplus(float v) { return v > 20.0f ? v : metal::precise::log(1.0f + metal::precise::exp(v)); }
        template <typename P>
        inline uint q4l_extract_affine(P codes, ulong rowWordBase, uint g32, uint lane, uint bits) {
            const uint bitPos = lane * bits, wi = bitPos >> 5u, sh = bitPos & 31u;
            const ulong base = rowWordBase + ulong(g32 * bits + wi);
            uint val = uint(codes[base]) >> sh;
            if (sh + bits > 32u) { val |= (uint(codes[base + 1u]) << (32u - sh)); }
            return val & ((1u << bits) - 1u);
        }
        template <typename PC, typename PS, typename PB>
        inline float q4l_decode_weight(
            PC codes, PS scales, PB biases, ulong rowWordBase, ulong rowScaleBase,
            uint g32, uint lane, uint bits, uint groupSize
        ) {
            if (bits == 16u) {
                const uint pair = uint(codes[rowWordBase + ulong(g32 * 16u + (lane >> 1u))]);
                return float(as_type<half>(ushort((pair >> ((lane & 1u) * 16u)) & 0xFFFFu)));
            }
            if (bits == 17u) {
                const uint pair = uint(codes[rowWordBase + ulong(g32 * 16u + (lane >> 1u))]);
                return as_type<float>(((pair >> ((lane & 1u) * 16u)) & 0xFFFFu) << 16u);
            }
            if (bits == 32u) { return as_type<float>(uint(codes[rowWordBase + ulong(g32 * 32u + lane)])); }
            const uint q = q4l_extract_affine(codes, rowWordBase, g32, lane, bits);
            const uint grp = (g32 * 32u) / groupSize;
            return fma(float(q), float(scales[rowScaleBase + ulong(grp)]), float(biases[rowScaleBase + ulong(grp)]));
        }
        """

    static let bucketHeadProjSource = """
        const uint nBuckets = q4l_load_u32(params, 0), seqT = q4l_load_u32(params, 1), D = q4l_load_u32(params, 2);
        const ulong V = ulong(q4l_load_u32(params, 3)), totalBlocks = ulong(q4l_load_u32(params, 4));
        const uint ntg = q4l_load_u32(params, 5), xSliceStride = q4l_load_u32(params, 6);
        const uint tg = uint(threadgroup_position_in_grid.x), sg = uint(simdgroup_index_in_threadgroup);
        const uint lane = uint(thread_index_in_simdgroup), g32Count = D >> 5u;
        for (ulong blk = ulong(tg); blk < totalBlocks; blk += ulong(ntg)) {
            uint bFound = 0u; ulong bStartFound = 0u;
            for (uint bi = 0u; bi < nBuckets; ++bi) {
                const uint mOff = bi * 16u;
                const ulong bStart = q4l_load_u64(bucket_meta, mOff + 14u), rCount = q4l_load_u64(bucket_meta, mOff + 6u);
                if (blk < bStart + ((rCount + ulong(SG) - 1u) / ulong(SG))) { bFound = bi; bStartFound = bStart; break; }
            }
            const uint mOff = bFound * 16u;
            const uint bits = q4l_load_u32(bucket_meta, mOff), groupSize = q4l_load_u32(bucket_meta, mOff + 1u);
            const uint wpr = q4l_load_u32(bucket_meta, mOff + 2u), spr = q4l_load_u32(bucket_meta, mOff + 3u), inIdx = q4l_load_u32(bucket_meta, mOff + 4u);
            const ulong rowCount = q4l_load_u64(bucket_meta, mOff + 6u), outRowOffset = q4l_load_u64(bucket_meta, mOff + 8u);
            const ulong codeWordOffset = q4l_load_u64(bucket_meta, mOff + 10u), scaleOffset = q4l_load_u64(bucket_meta, mOff + 12u);
            const ulong localRow = (blk - bStartFound) * ulong(SG) + ulong(sg);
            if (localRow >= rowCount) { continue; }
            const ulong rowWordBase = codeWordOffset + localRow * ulong(wpr), rowScaleBase = scaleOffset + localRow * ulong(spr);
            const ulong xSliceBase = ulong(inIdx * xSliceStride) * ulong(seqT) * ulong(D), packedRow = outRowOffset + localRow;
            const int rawCol = USE_PERM ? q4l_load_i32(row_to_global, packedRow) : 0;
            if (USE_PERM && (rawCol < 0 || ulong(rawCol) >= V)) { continue; }
            const ulong outCol = USE_PERM ? ulong(rawCol) : packedRow;
            const float bVal = HAS_BIAS ? q4l_load_f(head_bias, outCol) : 0.0f;
            for (uint t0 = 0u; t0 < seqT; t0 += 4u) {
                const uint tCount = min(4u, seqT - t0);
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint g32 = 0u; g32 < g32Count; ++g32) {
                    const float w = q4l_decode_weight(codes, scales, biases, rowWordBase, rowScaleBase, g32, lane, bits, groupSize);
                    const ulong col = ulong(g32 * 32u + lane);
                    a0 = fma(w, q4l_load_f(x_slices, xSliceBase + ulong(t0) * ulong(D) + col), a0);
                    if (tCount > 1u) { a1 = fma(w, q4l_load_f(x_slices, xSliceBase + ulong(t0 + 1u) * ulong(D) + col), a1); }
                    if (tCount > 2u) { a2 = fma(w, q4l_load_f(x_slices, xSliceBase + ulong(t0 + 2u) * ulong(D) + col), a2); }
                    if (tCount > 3u) { a3 = fma(w, q4l_load_f(x_slices, xSliceBase + ulong(t0 + 3u) * ulong(D) + col), a3); }
                }
                a0 = simd_sum(a0);
                if (tCount > 1u) { a1 = simd_sum(a1); }
                if (tCount > 2u) { a2 = simd_sum(a2); }
                if (tCount > 3u) { a3 = simd_sum(a3); }
                if (lane == 0u) {
                    out[ulong(t0) * V + outCol] = static_cast<TO>(a0 + bVal);
                    if (tCount > 1u) { out[ulong(t0 + 1u) * V + outCol] = static_cast<TO>(a1 + bVal); }
                    if (tCount > 2u) { out[ulong(t0 + 2u) * V + outCol] = static_cast<TO>(a2 + bVal); }
                    if (tCount > 3u) { out[ulong(t0 + 3u) * V + outCol] = static_cast<TO>(a3 + bVal); }
                }
            }
        }
        """

    static let gdnPreBatchSource = """
        const uint HK = q4l_load_u32(dims, 0), HV = q4l_load_u32(dims, 1), DK = q4l_load_u32(dims, 2), DV = q4l_load_u32(dims, 3);
        const uint KS = q4l_load_u32(dims, 4), CD = q4l_load_u32(dims, 5), seqT = q4l_load_u32(dims, 7), stLen = KS - 1u;
        const uint lane = uint(thread_index_in_simdgroup), seg = uint(threadgroup_position_in_grid.y), row = uint(threadgroup_position_in_grid.z);
        const uint b = row / seqT, t = row - b * seqT;
        const ulong stBase = ulong(b) * ulong(stLen) * ulong(CD);
        const bool isQ = seg < HK, isK = (seg >= HK) && (seg < 2u * HK);
        const uint headDim = (seg < 2u * HK) ? DK : DV;
        const uint chanBase = isQ ? (seg * DK) : (isK ? (HK * DK + (seg - HK) * DK) : (2u * HK * DK + (seg - 2u * HK) * DV));
        float ss = 0.0f;
        for (uint c = lane; c < headDim; c += 32u) {
            const uint ch = chanBase + c; float conv = 0.0f;
            for (uint ki = 0u; ki < KS; ++ki) {
                const int srcT = int(t) + int(ki) - int(stLen);
                const float sample = (srcT < 0)
                    ? (HAS_PRIOR ? q4l_load_f(conv_state, stBase + ulong(uint(int(stLen) + srcT)) * ulong(CD) + ulong(ch)) : 0.0f)
                    : q4l_load_f(mixed_qkv, (ulong(b) * ulong(seqT) + ulong(srcT)) * ulong(CD) + ulong(ch));
                conv = fma(sample, q4l_load_f(conv_w, ulong(ch) * ulong(KS) + ulong(ki)), conv);
            }
            const float act = float(static_cast<T>(q4l_safe_silu(conv)));
            if (seg < 2u * HK) { ss = fma(act, act, ss); }
            if (t == seqT - 1u) {
                for (uint si = 0u; si < stLen; ++si) {
                    const int srcT = int(seqT) - int(stLen) + int(si);
                    const float sv = (srcT < 0)
                        ? (HAS_PRIOR ? q4l_load_f(conv_state, stBase + ulong(uint(int(stLen) + srcT)) * ulong(CD) + ulong(ch)) : 0.0f)
                        : q4l_load_f(mixed_qkv, (ulong(b) * ulong(seqT) + ulong(srcT)) * ulong(CD) + ulong(ch));
                    next_state[stBase + ulong(si) * ulong(CD) + ulong(ch)] = static_cast<T>(sv);
                }
            }
            if (isQ) { q_out[(ulong(row) * ulong(HK) + ulong(seg)) * ulong(DK) + ulong(c)] = static_cast<TOUT>(act); }
            else if (isK) { k_out[(ulong(row) * ulong(HK) + ulong(seg - HK)) * ulong(DK) + ulong(c)] = static_cast<TOUT>(act); }
            else { v_out[(ulong(row) * ulong(HV) + ulong(seg - 2u * HK)) * ulong(DV) + ulong(c)] = static_cast<T>(act); }
        }
        if (seg < 2u * HK) {
            ss = simd_sum(ss);
            const float scale = metal::precise::rsqrt(ss + 1e-6f) * (isQ ? metal::precise::rsqrt(float(DK)) : 1.0f);
            for (uint c = lane; c < headDim; c += 32u) {
                const ulong idx = isQ ? ((ulong(row) * ulong(HK) + ulong(seg)) * ulong(DK) + ulong(c)) : ((ulong(row) * ulong(HK) + ulong(seg - HK)) * ulong(DK) + ulong(c));
                if (isQ) { q_out[idx] = static_cast<TOUT>(float(q_out[idx]) * scale); } else { k_out[idx] = static_cast<TOUT>(float(k_out[idx]) * scale); }
            }
        }
        if (seg == 0u) {
            for (uint hv = lane; hv < HV; hv += 32u) {
                const ulong gIdx = ulong(row) * ulong(HV) + ulong(hv);
                const float sp = q4l_safe_softplus(q4l_load_f(a_in, gIdx) + q4l_load_f(dt_bias, hv));
                g_out[gIdx] = metal::precise::exp(q4l_load_f(a_exp_neg, hv) * sp);
                beta_out[gIdx] = q4l_safe_sigmoid(q4l_load_f(b_in, gIdx));
            }
        }
        """
}

extension Qwen4LAMQStagesMSL {
    static let attnQKVNormSource = """
        const uint NH = q4l_load_u32(dims, 0), NKV = q4l_load_u32(dims, 1), HD = q4l_load_u32(dims, 2), seqT = q4l_load_u32(dims, 3);
        const float eps = as_type<float>(q4l_load_u32(dims, 4));
        const uint lane = uint(thread_index_in_simdgroup), h = uint(threadgroup_position_in_grid.y), row = uint(threadgroup_position_in_grid.z);
        const uint b = row / seqT, t = row - b * seqT;
        const bool isQ = h < NH;
        float ss = 0.0f;
        for (uint c = lane; c < HD; c += 32u) {
            float v;
            if (isQ) {
                const ulong qBase = (ulong(row) * ulong(NH) + ulong(h)) * ulong(HD * 2u);
                v = q4l_load_f(q_raw, qBase + ulong(c));
                gate_out[(ulong(row) * ulong(NH) + ulong(h)) * ulong(HD) + ulong(c)] = static_cast<T>(q4l_load_f(q_raw, qBase + ulong(HD) + ulong(c)));
            } else { v = q4l_load_f(k_raw, (ulong(row) * ulong(NKV) + ulong(h - NH)) * ulong(HD) + ulong(c)); }
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        const float inv = metal::precise::rsqrt(ss / float(HD) + eps);
        for (uint c = lane; c < HD; c += 32u) {
            if (isQ) {
                const ulong qBase = (ulong(row) * ulong(NH) + ulong(h)) * ulong(HD * 2u);
                q_out[((ulong(b) * ulong(NH) + ulong(h)) * ulong(seqT) + ulong(t)) * ulong(HD) + ulong(c)] = static_cast<T>(q4l_load_f(q_raw, qBase + ulong(c)) * inv * (1.0f + q4l_load_f(q_norm_w, c)));
            } else {
                const uint kvh = h - NH;
                const ulong kBase = (ulong(row) * ulong(NKV) + ulong(kvh)) * ulong(HD);
                k_out[((ulong(b) * ulong(NKV) + ulong(kvh)) * ulong(seqT) + ulong(t)) * ulong(HD) + ulong(c)] = static_cast<T>(q4l_load_f(k_raw, kBase + ulong(c)) * inv * (1.0f + q4l_load_f(k_norm_w, c)));
            }
        }
        """

    static let pleNormGateNormSource = """
        const uint HC = q4l_load_u32(dims, 2), H = q4l_load_u32(dims, 3);
        const float eps = as_type<float>(q4l_load_u32(dims, 4)), invSqrtH = as_type<float>(q4l_load_u32(dims, 5));
        const uint tid = uint(thread_index_in_threadgroup), sg = uint(simdgroup_index_in_threadgroup), lane = uint(thread_index_in_simdgroup);
        const uint slice = uint(threadgroup_position_in_grid.y), bt = slice / HC, hc = slice - bt * HC;
        const ulong vecBase = ulong(slice) * ulong(H), wBase = ulong(hc) * ulong(H), valBase = ulong(bt) * ulong(H);
        threadgroup float red[3][4];
        float sK = 0.0f, sQ = 0.0f;
        for (uint c = tid; c < H; c += TG) { sK = fma(q4l_load_f(k_raw, vecBase + ulong(c)), q4l_load_f(k_raw, vecBase + ulong(c)), sK); sQ = fma(q4l_load_f(hyper, vecBase + ulong(c)), q4l_load_f(hyper, vecBase + ulong(c)), sQ); }
        sK = simd_sum(sK); sQ = simd_sum(sQ);
        if (lane == 0u) { red[0][sg] = sK; red[1][sg] = sQ; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tk = simd_sum(lane < NSG ? red[0][lane] : 0.0f), tq = simd_sum(lane < NSG ? red[1][lane] : 0.0f);
            if (lane == 0u) { red[0][0] = metal::precise::rsqrt(tk / float(H) + eps); red[1][0] = metal::precise::rsqrt(tq / float(H) + eps); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float invK = red[0][0], invQ = red[1][0];
        float dot = 0.0f;
        for (uint c = tid; c < H; c += TG) {
            const float kn = float(static_cast<T>(q4l_load_f(k_raw, vecBase + ulong(c)) * invK * (1.0f + q4l_load_f(w_key, wBase + ulong(c)))));
            const float qn = float(static_cast<T>(q4l_load_f(hyper, vecBase + ulong(c)) * invQ * (1.0f + q4l_load_f(w_query, wBase + ulong(c)))));
            dot = fma(kn, qn, dot);
        }
        dot = simd_sum(dot);
        if (lane == 0u) { red[2][sg] = dot; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float totalDot = simd_sum(lane < NSG ? red[2][lane] : 0.0f);
            if (lane == 0u) {
                const float g = totalDot * invSqrtH, sgn = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
                red[2][0] = q4l_safe_sigmoid(metal::precise::sqrt(metal::max(metal::abs(g), 1e-6f)) * sgn);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float gateSig = red[2][0];
        float sC = 0.0f;
        for (uint c = tid; c < H; c += TG) {
            const T gv = static_cast<T>(gateSig * q4l_load_f(val, valBase + ulong(c)));
            gated[vecBase + ulong(c)] = gv; sC = fma(float(gv), float(gv), sC);
        }
        sC = simd_sum(sC);
        if (lane == 0u) { red[0][sg] = sC; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) { const float tc = simd_sum(lane < NSG ? red[0][lane] : 0.0f); if (lane == 0u) { red[0][0] = metal::precise::rsqrt(tc / float(H) + eps); } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float invC = red[0][0];
        for (uint c = tid; c < H; c += TG) { conv_in[vecBase + ulong(c)] = static_cast<T>(float(gated[vecBase + ulong(c)]) * invC * (1.0f + q4l_load_f(w_conv, wBase + ulong(c)))); }
        """

    static let pleConvSiluAddSource = """
        const uint seqT = q4l_load_u32(dims, 1), C = q4l_load_u32(dims, 2), KS = q4l_load_u32(dims, 3);
        const uint DIL = q4l_load_u32(dims, 4), ST = q4l_load_u32(dims, 5), HAS_PRIOR = q4l_load_u32(dims, 6);
        const uint col = uint(thread_position_in_grid.x), row = uint(thread_position_in_grid.y);
        if (col >= C) { return; }
        const uint b = row / seqT, t = row - b * seqT;
        const ulong bInBase = ulong(b) * ulong(seqT) * ulong(C), stBase = ulong(b) * ulong(ST) * ulong(C);
        float acc = 0.0f;
        for (uint ki = 0u; ki < KS; ++ki) {
            const int srcT = int(t) + int(ki * DIL) - int(ST);
            const float sample = (srcT < 0)
                ? (HAS_PRIOR ? q4l_load_f(prior, stBase + ulong(uint(int(ST) + srcT)) * ulong(C) + ulong(col)) : 0.0f)
                : q4l_load_f(conv_in, bInBase + ulong(srcT) * ulong(C) + ulong(col));
            acc = fma(sample, q4l_load_f(conv_w, ulong(col) * ulong(KS) + ulong(ki)), acc);
        }
        const ulong curOff = ulong(row) * ulong(C) + ulong(col);
        out[curOff] = static_cast<T>(q4l_load_f(gated, curOff) + q4l_safe_silu(acc));
        if (ST > 0u && t == seqT - 1u) {
            for (uint si = 0u; si < ST; ++si) {
                const int srcT = int(seqT) - int(ST) + int(si);
                const float sv = (srcT < 0)
                    ? (HAS_PRIOR ? q4l_load_f(prior, stBase + ulong(uint(int(ST) + srcT)) * ulong(C) + ulong(col)) : 0.0f)
                    : q4l_load_f(conv_in, bInBase + ulong(srcT) * ulong(C) + ulong(col));
                next_state[stBase + ulong(si) * ulong(C) + ulong(col)] = static_cast<T>(sv);
            }
        }
        """
}

extension Qwen4LAMQStagesMSL {
    static let hcNormInjectSource = """
        const uint HC = q4l_load_u32(dims, 1), H = q4l_load_u32(dims, 2);
        const float eps = as_type<float>(q4l_load_u32(dims, 3)), invHC = as_type<float>(q4l_load_u32(dims, 4));
        const uint HAS_INJ = q4l_load_u32(dims, 5);
        const uint tid = uint(thread_index_in_threadgroup), sg = uint(simdgroup_index_in_threadgroup), lane = uint(thread_index_in_simdgroup);
        const uint row = uint(threadgroup_position_in_grid.y);
        const ulong hcHidden = ulong(HC) * ulong(H), rowBase = ulong(row) * hcHidden;
        threadgroup float red[4];
        float injAcc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint h = 0u; h < HC; ++h) {
            const ulong streamOff = ulong(h) * ulong(H);
            float ss = 0.0f;
            for (uint c = tid; c < H; c += TG) { const float v = q4l_load_f(hyper, rowBase + streamOff + ulong(c)); ss = fma(v, v, ss); }
            ss = simd_sum(ss);
            if (lane == 0u) { red[sg] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) { const float total = simd_sum(lane < NSG ? red[lane] : 0.0f); if (lane == 0u) { red[0] = metal::precise::rsqrt(total / float(H) + eps); } }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float inv = red[0];
            for (uint c = tid; c < H; c += TG) {
                const ulong idx = streamOff + ulong(c);
                const T nOut = static_cast<T>(q4l_load_f(hyper, rowBase + idx) * inv * (1.0f + q4l_load_f(norm_w, idx)));
                normed[rowBase + idx] = nOut;
                if (HAS_INJ) { for (uint o = 0u; o < HC; ++o) { injAcc[o] = fma(float(nOut), q4l_load_f(inject_w, ulong(o) * hcHidden + idx), injAcc[o]); } }
            }
        }
        if (HAS_INJ) {
            for (uint o = 0u; o < HC; ++o) {
                const float s = simd_sum(injAcc[o]);
                if (lane == 0u) { red[sg] = s; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) { const float tot = simd_sum(lane < NSG ? red[lane] : 0.0f); if (lane == 0u) { inj_out[ulong(row) * ulong(HC) + ulong(o)] = static_cast<T>(2.0f * q4l_safe_sigmoid(tot * invHC)); } }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        """

    static let hcMixSource = """
        const uint rows = q4l_load_u32(dims, 0), HC = q4l_load_u32(dims, 1), H = q4l_load_u32(dims, 2);
        const float invHC = as_type<float>(q4l_load_u32(dims, 3));
        const uint col = uint(thread_position_in_grid.x), row = uint(thread_position_in_grid.y);
        if (col >= H || row >= rows) { return; }
        const ulong base = ulong(row) * ulong(HC) * ulong(H) + ulong(col);
        float acc = 0.0f;
        for (uint h = 0u; h < HC; ++h) { const ulong idx = base + ulong(h) * ulong(H); acc = fma(q4l_safe_sigmoid(q4l_load_f(up_out, idx)), q4l_load_f(normed, idx), acc); }
        out[ulong(row) * ulong(H) + ulong(col)] = static_cast<T>(acc * invHC);
        """

    static let batchedExpertRHTSource = """
        const uint N = q4l_load_u32(dims, 0), A = q4l_load_u32(dims, 1), P = q4l_load_u32(dims, 2);
        const int E = int(q4l_load_u32(dims, 3));
        const uint hasMask = q4l_load_u32(dims, 5), transpose = q4l_load_u32(dims, 6), useExpIds = q4l_load_u32(dims, 7);
        const uint v = uint(threadgroup_position_in_grid.y), tid = uint(thread_index_in_threadgroup), nt = uint(threads_per_threadgroup.x);
        const int eid = useExpIds ? q4l_load_i32(expert_ids, v) : int(v % uint(E));
        const ulong yBase = ulong(v) * ulong(N);
        if (eid < 0 || eid >= E) { for (uint i = tid; i < N; i += nt) { y[yBase + ulong(i)] = static_cast<TO>(0.0f); } return; }
        if (hasMask != 0u && q4l_load_u32(mask, uint(eid)) == 0u) {
            const ulong xBase = SWIGLU != 0 ? (ulong(v) * ulong(2u * N)) : (ulong(v) * ulong(N));
            for (uint i = tid; i < N; i += nt) {
                y[yBase + ulong(i)] = (SWIGLU != 0)
                    ? static_cast<TO>(float(static_cast<T>(q4l_safe_silu(q4l_load_f(x, xBase + ulong(i))) * q4l_load_f(x, xBase + ulong(N + i)))))
                    : static_cast<TO>(q4l_load_f(x, xBase + ulong(i)));
            }
            return;
        }
        threadgroup float buf[4096];
        const ulong sBase = ulong(eid) * ulong(N), xBase = SWIGLU != 0 ? (ulong(v) * ulong(2u * N)) : (ulong(v) * ulong(N));
        for (uint i = tid; i < N; i += nt) {
            const float xv = (SWIGLU != 0)
                ? float(static_cast<T>(q4l_safe_silu(q4l_load_f(x, xBase + ulong(i))) * q4l_load_f(x, xBase + ulong(N + i))))
                : q4l_load_f(x, xBase + ulong(i));
            buf[i] = (transpose != 0u) ? xv : (xv * q4l_load_f(signs, sBase + ulong(i)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pairs = (A >> 1u) * P;
        for (uint h = 1u; h < A; h <<= 1u) {
            for (uint j = tid; j < pairs; j += nt) {
                const uint pair = j / P, c = j - pair * P, r = (pair / h) * (2u * h) + (pair & (h - 1u));
                const uint i0 = r * P + c, i1 = (r + h) * P + c;
                const float u = buf[i0], w = buf[i1];
                buf[i0] = u + w; buf[i1] = u - w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float norm = metal::precise::rsqrt(float(N));
        for (uint i = tid; i < N; i += nt) {
            float acc;
            if (P == 1u) { acc = buf[i] * norm; }
            else {
                const uint r = i / P, c = i - r * P; float s = 0.0f;
                for (uint k = 0u; k < P; ++k) { s = fma(buf[r * P + k], q4l_load_f(pm, ulong(c) * ulong(P) + ulong(k)), s); }
                acc = s * norm;
            }
            y[yBase + ulong(i)] = static_cast<TO>((transpose != 0u) ? (acc * q4l_load_f(signs, sBase + ulong(i))) : acc);
        }
        """
}

let qwen4LAMQBucketHeadProjKernel = MLXFast.metalKernel(
    name: "qwen4_lamq_bucket_head_proj", inputNames: ["x_slices", "codes", "scales", "biases", "bucket_meta", "row_to_global", "head_bias", "params"],
    outputNames: ["out"], source: Qwen4LAMQStagesMSL.bucketHeadProjSource, header: Qwen4LAMQStagesMSL.sharedHeader)

let qwen4LAMQGDNPreBatchKernel = MLXFast.metalKernel(
    name: "qwen4_lamq_gdn_pre_batch", inputNames: ["mixed_qkv", "conv_state", "conv_w", "a_in", "b_in", "a_exp_neg", "dt_bias", "dims"],
    outputNames: ["q_out", "k_out", "v_out", "next_state", "g_out", "beta_out"], source: Qwen4LAMQStagesMSL.gdnPreBatchSource, header: Qwen4LAMQStagesMSL.sharedHeader)

let qwen4LAMQAttnQKVNormKernel = MLXFast.metalKernel(
    name: "qwen4_lamq_attn_qkv_norm", inputNames: ["q_raw", "k_raw", "q_norm_w", "k_norm_w", "dims"],
    outputNames: ["q_out", "k_out", "gate_out"], source: Qwen4LAMQStagesMSL.attnQKVNormSource, header: Qwen4LAMQStagesMSL.sharedHeader)

let qwen4LAMQPLENormGateNormKernel = MLXFast.metalKernel(
    name: "qwen4_lamq_ple_norm_gate_norm", inputNames: ["k_raw", "val", "hyper", "w_key", "w_query", "w_conv", "dims"],
    outputNames: ["gated", "conv_in"], source: Qwen4LAMQStagesMSL.pleNormGateNormSource, header: Qwen4LAMQStagesMSL.sharedHeader)

let qwen4LAMQPLEConvSiluAddKernel = MLXFast.metalKernel(
    name: "qwen4_lamq_ple_conv_silu_add", inputNames: ["gated", "conv_in", "prior", "conv_w", "dims"],
    outputNames: ["out", "next_state"], source: Qwen4LAMQStagesMSL.pleConvSiluAddSource, header: Qwen4LAMQStagesMSL.sharedHeader)

let qwen4LAMQHCNormInjectKernel = MLXFast.metalKernel(
    name: "qwen4_lamq_hc_norm_inject", inputNames: ["hyper", "norm_w", "inject_w", "dims"],
    outputNames: ["normed", "inj_out"], source: Qwen4LAMQStagesMSL.hcNormInjectSource, header: Qwen4LAMQStagesMSL.sharedHeader)

let qwen4LAMQHCMixKernel = MLXFast.metalKernel(
    name: "qwen4_lamq_hc_mix", inputNames: ["up_out", "normed", "dims"],
    outputNames: ["out"], source: Qwen4LAMQStagesMSL.hcMixSource, header: Qwen4LAMQStagesMSL.sharedHeader)

let qwen4LAMQBatchedExpertRHTKernel = MLXFast.metalKernel(
    name: "qwen4_lamq_batched_expert_rht", inputNames: ["x", "expert_ids", "signs", "pm", "mask", "dims"],
    outputNames: ["y"], source: Qwen4LAMQStagesMSL.batchedExpertRHTSource, header: Qwen4LAMQStagesMSL.sharedHeader)

package struct Qwen4LAMQGDNPrepInputs {
    package let mixedQKV: MLXArray
    package let convState: MLXArray?
    package let convWeight: MLXArray
    package let aIn: MLXArray
    package let bIn: MLXArray
    package let aExpNeg: MLXArray
    package let dtBias: MLXArray
    package let numKHeads: Int
    package let headKDim: Int
    package let numVHeads: Int
    package let headVDim: Int
    package let kernelSize: Int
}

package struct Qwen4LAMQAttnPrepInputs {
    package let qRaw: MLXArray
    package let kRaw: MLXArray
    package let vRaw: MLXArray
    package let qNormWeight: MLXArray
    package let kNormWeight: MLXArray
    package let numHeads: Int
    package let numKVHeads: Int
    package let headDim: Int
    package let eps: Float
}

package struct Qwen4LAMQPLENormGateInputs {
    package let kRaw: MLXArray
    package let value: MLXArray
    package let hyperStates: MLXArray
    package let normKeyWeight: MLXArray
    package let normQueryWeight: MLXArray
    package let normConvWeight: MLXArray
    package let hcCount: Int
    package let hiddenSize: Int
    package let eps: Float
}

package struct Qwen4LAMQPLEConvInputs {
    package let gated: MLXArray
    package let convIn: MLXArray
    package let priorState: MLXArray?
    package let convWeight: MLXArray
    package let kernelSize: Int
    package let dilation: Int
}

package struct Qwen4LAMQGDNPrepOutput {
    package let q: MLXArray
    package let k: MLXArray
    package let v: MLXArray
    package let nextConvState: MLXArray
    package let decayG: MLXArray
    package let beta: MLXArray
}

package struct Qwen4LAMQAttnPrepOutput {
    package let q: MLXArray
    package let k: MLXArray
    package let v: MLXArray
    package let gate: MLXArray
}

package struct Qwen4LAMQPLEStageOutput {
    package let output: MLXArray
    package let nextConvState: MLXArray
}

package struct Qwen4LAMQHCMixOutput {
    package let mixed: MLXArray
    package let injectionWeights: MLXArray?
}

package struct Qwen4LAMQSliceRotation {
    package let rhtBuffers: FusedKroneckerRHT.Buffers?
    package let preScale: MLXArray?
    package let hadamardBlock: Int

    package init(rhtBuffers: FusedKroneckerRHT.Buffers? = nil, preScale: MLXArray? = nil, hadamardBlock: Int = 0) {
        self.rhtBuffers = rhtBuffers
        self.preScale = preScale
        self.hadamardBlock = hadamardBlock
    }
}

package struct Qwen4LAMQMatrixSlice {
    package let weight: MLXArray
    package let scales: MLXArray?
    package let biases: MLXArray?
    package let bits: Int
    package let groupSize: Int
    package let rowCount: Int
    package let hiddenSize: Int
    package let rotation: Qwen4LAMQSliceRotation?

    package init(
        weight: MLXArray, scales: MLXArray? = nil, biases: MLXArray? = nil,
        bits: Int, groupSize: Int, rotation: Qwen4LAMQSliceRotation? = nil
    ) {
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.bits = bits
        self.groupSize = groupSize
        self.rowCount = weight.dim(0)
        self.hiddenSize = Self.resolvedHiddenSize(weight: weight, bits: bits)
        self.rotation = rotation
    }

    private static func resolvedHiddenSize(weight: MLXArray, bits: Int) -> Int {
        guard weight.ndim >= 2 else { return 0 }
        let cols = weight.dim(1)
        return [16, 17, 32].contains(bits) ? cols : (cols * 32) / max(1, bits)
    }

    package static func fromSlot(_ slot: BucketedEmbeddingSlot, hiddenSize: Int) -> Qwen4LAMQMatrixSlice {
        let denseBits: Int = slot.weight.dtype == .float16 ? 16 : (slot.weight.dtype == .bfloat16 ? 17 : 32)
        let bits = slot.width.isDense ? denseBits : slot.width.rawValue
        return Qwen4LAMQMatrixSlice(
            weight: slot.weight, scales: slot.scales, biases: slot.biases,
            bits: bits, groupSize: slot.width.isDense ? hiddenSize : slot.groupSize,
            rotation: slot.rhtBuffers.map { Qwen4LAMQSliceRotation(rhtBuffers: $0) }
        )
    }

    package static func fromLinear(_ linear: Linear) -> Qwen4LAMQMatrixSlice? {
        if let macaq = linear as? MACaQQuantizedLinear {
            guard macaq.mode == .affine, macaq.bias == nil, macaq.rowScale == nil,
                  macaq.levels == nil, macaq.codebook == nil, macaq.biases != nil,
                  [2, 3, 4, 5, 6, 8].contains(macaq.bits)
            else { return nil }
            return Qwen4LAMQMatrixSlice(
                weight: macaq.weight, scales: macaq.scales, biases: macaq.biases,
                bits: macaq.bits, groupSize: macaq.groupSize,
                rotation: Qwen4LAMQSliceRotation(preScale: macaq.preScale, hadamardBlock: macaq.hadamardBlock)
            )
        }
        if let qLin = linear as? QuantizedLinear {
            guard qLin.mode == .affine, qLin.bias == nil, qLin.biases != nil, [2, 3, 4, 5, 6, 8].contains(qLin.bits) else { return nil }
            return Qwen4LAMQMatrixSlice(weight: qLin.weight, scales: qLin.scales, biases: qLin.biases, bits: qLin.bits, groupSize: qLin.groupSize)
        }
        guard linear.bias == nil, linear.weight.ndim == 2 else { return nil }
        let denseBits: Int = linear.weight.dtype == .float16 ? 16 : (linear.weight.dtype == .bfloat16 ? 17 : 32)
        return Qwen4LAMQMatrixSlice(weight: linear.weight, bits: denseBits, groupSize: linear.weight.dim(1))
    }
}

package final class Qwen4LAMQBucketHead {
    package let packed: Qwen4LAMQPackedMultiLinear
    package let vocabSize: Int
    package let hiddenSize: Int

    package convenience init(head: BucketedEmbeddingHeadLinear) {
        self.init(embedding: head.bucketed, bias: head.bias)
    }

    package init(embedding: BucketedEmbeddingLinear, bias: MLXArray? = nil) {
        self.vocabSize = embedding.plan.vocabSize
        self.hiddenSize = embedding.plan.hiddenSize
        let slices = embedding.bucketSlots.map { Qwen4LAMQMatrixSlice.fromSlot($0, hiddenSize: embedding.plan.hiddenSize) }
        self.packed = Qwen4LAMQPackedMultiLinear(slices: slices, rowToGlobal: MLXArray(embedding.plan.concatenatedTokenOrder), bias: bias)
    }

    package init(slices: [Qwen4LAMQMatrixSlice], tokenOrder: [Int32]? = nil, bias: MLXArray? = nil) {
        self.vocabSize = slices.reduce(0) { $0 + $1.rowCount }
        self.hiddenSize = slices.first?.hiddenSize ?? 0
        self.packed = Qwen4LAMQPackedMultiLinear(slices: slices, rowToGlobal: tokenOrder.map { MLXArray($0) }, bias: bias)
    }

    package func callAsFunction(_ x: MLXArray, maxSingleLaunchTokens: Int = 8) -> MLXArray {
        packed.project(x, maxSingleLaunchTokens: maxSingleLaunchTokens)
    }

    package func referenceForward(_ x: MLXArray) -> MLXArray { packed.referenceProject(x) }
}

extension BucketedEmbeddingHeadLinear {
    package func makeSingleLaunchLAMQHead() -> Qwen4LAMQBucketHead { Qwen4LAMQBucketHead(head: self) }
}
