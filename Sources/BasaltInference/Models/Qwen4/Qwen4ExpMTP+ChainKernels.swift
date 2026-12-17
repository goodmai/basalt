import BasaltCore
import Foundation
import MLX

package enum Qwen4ExpMTPChainMSL {
    static let header = BasaltMetalPrelude.header(
        features: [.simdgroup, .math, .templatedLoads]
    )

    static let mtpPickSource = """
        threadgroup float part[32];
        const ushort tid = thread_index_in_threadgroup;
        const ushort sg = simdgroup_index_in_threadgroup;
        const ushort lane = thread_index_in_simdgroup;
        const uint nv = basalt_load_u32(meta, 0ul);
        const uint use_map = basalt_load_u32(meta, 1ul);
        const int di = basalt_load_i32(pick, 0ul);
        const float mx = (di >= 0 && uint(di) < nv) ? float(lg[di]) : 0.0f;
        float s = 0.0f;
        for (uint i = uint(tid); i < nv; i += 256u) {
            s += metal::exp(float(lg[i]) - mx);
        }
        s = simd_sum(s);
        if (lane == 0u) { part[sg] = s; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = 0.0f;
            for (int k = 0; k < 8; ++k) { t += part[k]; }
            dout[0] = (use_map != 0u && di >= 0) ? basalt_load_i32(vmap, ulong(di)) : di;
            dprob[0] = t > 0.0f ? (1.0f / t) : 0.0f;
        }
        """

    static let mtpEmbedSource = """
        const uint tid = thread_index_in_threadgroup;
        const uint n = basalt_load_u32(meta, 0ul);
        const uint row_bytes = basalt_load_u32(meta, 1ul);
        const uint fmt = basalt_load_u32(meta, 2ul);
        const int tok = basalt_load_i32(dout, 0ul);
        const ulong row_off = ulong(metal::max(0, tok)) * ulong(row_bytes);
        if (fmt == 30u) {
            for (uint d = tid; d < n; d += 256u) {
                const ulong b = row_off + ulong(d) * 2ul;
                const uint u = uint(w_bytes[b]) | (uint(w_bytes[b + 1ul]) << 8u);
                y[d] = as_type<float>(u << 16u);
            }
            return;
        }
        if (fmt == 8u) {
            const uint nb = n / 32u;
            for (uint idx = tid; idx < n; idx += 256u) {
                const uint blk = idx >> 5u;
                const uint j = idx & 31u;
                const ulong b = row_off + ulong(blk) * 34ul;
                const ushort d16 = ushort(w_bytes[b]) | (ushort(w_bytes[b + 1ul]) << 8u);
                const float d = float(as_type<half>(d16));
                const int q = int(as_type<char>(w_bytes[b + 2ul + ulong(j)]));
                y[idx] = d * float(q);
            }
            return;
        }
        if (fmt == 2u) {
            for (uint idx = tid; idx < n; idx += 256u) {
                const uint blk = idx >> 5u;
                const uint j = idx & 31u;
                const ulong b = row_off + ulong(blk) * 18ul;
                const ushort d16 = ushort(w_bytes[b]) | (ushort(w_bytes[b + 1ul]) << 8u);
                const float d = float(as_type<half>(d16));
                const uint q = j < 16u ? (uint(w_bytes[b + 2ul + ulong(j)]) & 15u) : (uint(w_bytes[b + 2ul + ulong(j - 16u)]) >> 4u);
                y[idx] = d * (float(q) - 8.0f);
            }
        }
        """

    static let mtpRmsBatchSource = """
        threadgroup float part[8];
        const uint row = threadgroup_position_in_grid.x;
        const ushort tid = thread_index_in_threadgroup;
        const ushort sg = simdgroup_index_in_threadgroup;
        const ushort lane = thread_index_in_simdgroup;
        const uint rows = basalt_load_u32(meta, 0ul);
        const uint n = basalt_load_u32(meta, 1ul);
        const float eps = as_type<float>(basalt_load_u32(meta, 2ul));
        if (row >= rows) { return; }
        const ulong base_off = ulong(row) * ulong(n);
        float xv[NJ];
        float wv[NJ];
        float ss = 0.0f;
        for (int j = 0; j < NJ; ++j) {
            const uint d = uint(tid) + 256u * uint(j);
            const float v = d < n ? float(x[base_off + ulong(d)]) : 0.0f;
            const float wval = d < n ? float(w[d]) : 0.0f;
            xv[j] = v;
            wv[j] = ADD_ONE != 0 ? (1.0f + wval) : wval;
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) { part[sg] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) { tot += part[i]; }
        const float rs = rsqrt(tot / float(n) + eps);
        for (int j = 0; j < NJ; ++j) {
            const uint d = uint(tid) + 256u * uint(j);
            if (d < n) {
                y[base_off + ulong(d)] = xv[j] * rs * wv[j];
            }
        }
        """

    static let mtpCombineSource = """
        const uint gid = thread_position_in_grid.x;
        const uint n = basalt_load_u32(meta, 0ul);
        const uint hc = basalt_load_u32(meta, 1ul);
        const uint n_tok = basalt_load_u32(meta, 2ul);
        const uint h_stride = basalt_load_u32(meta, 3ul);
        const uint per = hc * n;
        if (gid >= n_tok * per) { return; }
        const uint t = gid / per;
        const uint rem = gid % per;
        const uint c = rem / n;
        const uint d = rem % n;
        out[gid] = float(h[ulong(c) * ulong(h_stride) + ulong(t) * ulong(n) + ulong(d)]) + float(e[ulong(t) * ulong(n) + ulong(d)]);
        """
}

package enum Qwen4ExpMTPChainKernels {
    private static let pickKernel = MLXFast.metalKernel(
        name: "mtp_pick",
        inputNames: ["lg", "pick", "vmap", "meta"],
        outputNames: ["dout", "dprob"],
        source: Qwen4ExpMTPChainMSL.mtpPickSource,
        header: Qwen4ExpMTPChainMSL.header
    )

    private static let embedKernel = MLXFast.metalKernel(
        name: "mtp_embed_f",
        inputNames: ["w_bytes", "dout", "meta"],
        outputNames: ["y"],
        source: Qwen4ExpMTPChainMSL.mtpEmbedSource,
        header: Qwen4ExpMTPChainMSL.header
    )

    private static let rmsBatchKernel = MLXFast.metalKernel(
        name: "mtp_rms_b",
        inputNames: ["x", "w", "meta"],
        outputNames: ["y"],
        source: Qwen4ExpMTPChainMSL.mtpRmsBatchSource,
        header: Qwen4ExpMTPChainMSL.header
    )

    private static let combineKernel = MLXFast.metalKernel(
        name: "mtp_combine",
        inputNames: ["h", "e", "meta"],
        outputNames: ["out"],
        source: Qwen4ExpMTPChainMSL.mtpCombineSource,
        header: Qwen4ExpMTPChainMSL.header
    )

    package static func pickTokenAndProb(
        logits: MLXArray,
        vocabMap: MLXArray? = nil
    ) -> (token: MLXArray, prob: MLXArray)? {
        guard Device.defaultDevice() == .gpu, logits.size > 0 else { return nil }
        let flat = logits.asType(.float32).reshaped(-1)
        let nv = flat.dim(0)
        let pick = MLX.argMax(flat, axis: -1).asType(.int32).reshaped(1)
        let useMap: UInt32 = vocabMap != nil ? 1 : 0
        let mapArr = contiguous((vocabMap ?? MLXArray.zeros([8], dtype: .int32)).asType(.int32).reshaped(-1))
        let meta = MLXArray([UInt32(nv), useMap, 0, 0, 0, 0, 0, 0])
        let outs = pickKernel(
            [contiguous(flat), pick, mapArr, meta],
            grid: (256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[1], [1]],
            outputDTypes: [.int32, .float32]
        )
        return (outs[0], outs[1])
    }

    package static func embedRow(
        rawTableBytes: MLXArray,
        tokenId: MLXArray,
        hiddenSize: Int,
        rowBytes: Int,
        ggmlType: GGMLType
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              ggmlType == .bf16 || ggmlType == .q8_0 || ggmlType == .q4_0,
              hiddenSize > 0, rowBytes > 0 else {
            return nil
        }
        let meta = MLXArray([UInt32(hiddenSize), UInt32(rowBytes), ggmlType.rawValue, 0, 0, 0, 0, 0])
        return embedKernel(
            [contiguous(rawTableBytes.reshaped(-1)), contiguous(tokenId.asType(.int32).reshaped(-1)), meta],
            grid: (256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[1, 1, hiddenSize]],
            outputDTypes: [.float32]
        )[0]
    }

    package static func rmsNormPreloaded(
        x: MLXArray,
        weight: MLXArray,
        eps: Float,
        addOneWeight: Bool = true
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, x.ndim >= 2, x.size > 0 else { return nil }
        let n = x.dim(-1)
        let rows = x.size / max(1, n)
        guard rows > 0, n > 0 else { return nil }
        let nj = max(1, (n + 255) / 256)
        guard nj <= 64 else { return nil }
        let meta = MLXArray([UInt32(rows), UInt32(n), eps.bitPattern, 0, 0, 0, 0, 0])
        let out = rmsBatchKernel(
            [contiguous(x.asType(.float32).reshaped(rows, n)), contiguous(weight.asType(.float32).reshaped(n)), meta],
            template: [("NJ", nj), ("ADD_ONE", addOneWeight ? 1 : 0)],
            grid: (rows * 256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [x.shape],
            outputDTypes: [.float32]
        )[0]
        return out.asType(x.dtype)
    }

    package static func combineStreams(
        hStreams: MLXArray,
        embeddingProj: MLXArray,
        hcCount: Int
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, hcCount > 0, hStreams.ndim == 3, embeddingProj.ndim == 2 else { return nil }
        let nTok = embeddingProj.dim(0)
        let n = embeddingProj.dim(1)
        guard hStreams.dim(0) == hcCount, hStreams.dim(1) == nTok, hStreams.dim(2) == n else { return nil }
        let hStride = nTok * n
        let total = nTok * hcCount * n
        let meta = MLXArray([UInt32(n), UInt32(hcCount), UInt32(nTok), UInt32(hStride), 0, 0, 0, 0])
        let grid = (((total + 255) / 256) * 256, 1, 1)
        return combineKernel(
            [contiguous(hStreams.asType(.float32).reshaped(-1)), contiguous(embeddingProj.asType(.float32).reshaped(-1)), meta],
            grid: grid,
            threadGroup: (256, 1, 1),
            outputShapes: [[1, nTok, hcCount * n]],
            outputDTypes: [.float32]
        )[0]
    }
}
