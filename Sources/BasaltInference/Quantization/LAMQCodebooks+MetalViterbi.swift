import BasaltCore
import MLX

extension LAMQCodebooks {
    typealias TrellisPredecessorTables = (predState: MLXArray, predCode: MLXArray, predEdge: MLXArray)

    static let metalViterbiMaxBits = 6
    static let metalViterbiThreadGroupSize = 128
    static let metalViterbiMaxChunksPerLaunch = 262_144
    static let metalViterbiKernelName = "basalt_lamq_viterbi_encode"
    static let metalTrellisDecodeKernelName = "basalt_lamq_trellis_decode"

    static func viterbiEncodeMetalIfAvailable(
        _ zChunks: MLXArray,
        bits: Int,
        tables: TrellisPredecessorTables,
        predEdgeVals: MLXArray,
        maxChunksPerLaunch: Int = metalViterbiMaxChunksPerLaunch
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              (1 ... metalViterbiMaxBits).contains(bits),
              zChunks.ndim == 2,
              zChunks.dim(1) == 8,
              maxChunksPerLaunch > 0
        else { return nil }
        let fanout = 1 << bits
        guard predEdgeVals.shape == [16, fanout],
              tables.predState.shape == [16, fanout],
              tables.predCode.shape == [16, fanout]
        else { return nil }
        let totalChunks = zChunks.dim(0)
        if totalChunks == 0 {
            return MLXArray.zeros([0, 8], dtype: .uint8)
        }
        let zF32 = zChunks.dtype == .float32 ? zChunks : zChunks.asType(.float32)
        let edgeF32 = predEdgeVals.dtype == .float32 ? predEdgeVals : predEdgeVals.asType(.float32)
        let stateI32 = tables.predState.dtype == .int32 ? tables.predState : tables.predState.asType(.int32)
        let codeI32 = tables.predCode.dtype == .int32 ? tables.predCode : tables.predCode.asType(.int32)
        let launchCap = min(maxChunksPerLaunch, Int(UInt32.max))
        if totalChunks <= launchCap {
            return launchViterbiMetalSlice(
                zSlice: zF32, edgeVals: edgeF32, predState: stateI32, predCode: codeI32, fanout: fanout
            )
        }
        eval(zF32, edgeF32, stateI32, codeI32)
        var parts: [MLXArray] = []
        parts.reserveCapacity((totalChunks + launchCap - 1) / launchCap)
        for start in stride(from: 0, to: totalChunks, by: launchCap) {
            let end = min(totalChunks, start + launchCap)
            let part = launchViterbiMetalSlice(
                zSlice: zF32[start ..< end],
                edgeVals: edgeF32,
                predState: stateI32,
                predCode: codeI32,
                fanout: fanout
            )
            eval(part)
            parts.append(part)
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
    }

    static func viterbiEncodeReference(
        _ zChunks: MLXArray,
        fanout: Int,
        tables: TrellisPredecessorTables,
        predEdgeVals: MLXArray
    ) -> MLXArray {
        let totalChunks = zChunks.dim(0)
        guard totalChunks > 0 else { return MLXArray.zeros([0, 8], dtype: .uint8) }
        let chunkStep = 4096
        if totalChunks <= chunkStep {
            return viterbiEncodeChunk(zChunks, fanout: fanout, tables: tables, predEdgeVals: predEdgeVals)
        }
        eval(zChunks, predEdgeVals, tables.predState, tables.predCode)
        var codeParts: [MLXArray] = []
        codeParts.reserveCapacity((totalChunks + chunkStep - 1) / chunkStep)
        for start in stride(from: 0, to: totalChunks, by: chunkStep) {
            let end = min(totalChunks, start + chunkStep)
            let part = viterbiEncodeChunk(
                zChunks[start ..< end], fanout: fanout, tables: tables, predEdgeVals: predEdgeVals
            )
            eval(part)
            codeParts.append(part)
        }
        return codeParts.count == 1 ? codeParts[0] : concatenated(codeParts, axis: 0)
    }

    private static func launchViterbiMetalSlice(
        zSlice: MLXArray,
        edgeVals: MLXArray,
        predState: MLXArray,
        predCode: MLXArray,
        fanout: Int
    ) -> MLXArray {
        let count = zSlice.dim(0)
        let tg = metalViterbiThreadGroupSize
        let gridX = ((count + tg - 1) / tg) * tg
        let dims = MLXArray([UInt32(count), UInt32(fanout)])
        let output = LAMQMetalViterbiKernels.viterbiEncode(
            [zSlice, edgeVals, predState, predCode, dims],
            grid: (gridX, 1, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[count, 8]],
            outputDTypes: [.uint8]
        )[0]
        NativeKernelStatusRegistry.shared.recordKernelHit(
            metalViterbiKernelName, category: "lamq", uses64BitOffsets: true
        )
        return output
    }
}

extension LAMQCodebooks {
    static func trellisDecodeMetalIfAvailable(
        _ unpackedChunks: MLXArray,
        bits: Int,
        edgeLUT: MLXArray,
        maxChunksPerLaunch: Int = metalViterbiMaxChunksPerLaunch
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              (1 ... metalViterbiMaxBits).contains(bits),
              unpackedChunks.ndim == 2,
              unpackedChunks.dim(1) == 8,
              maxChunksPerLaunch > 0
        else { return nil }
        let lutLen = 16 << bits
        guard edgeLUT.size == lutLen else { return nil }
        let totalChunks = unpackedChunks.dim(0)
        if totalChunks == 0 {
            return MLXArray.zeros([0, 8], dtype: .float32)
        }
        let codesI32 = unpackedChunks.dtype == .int32 ? unpackedChunks : unpackedChunks.asType(.int32)
        let lutF32 = edgeLUT.dtype == .float32
            ? edgeLUT.reshaped([lutLen])
            : edgeLUT.asType(.float32).reshaped([lutLen])
        let launchCap = min(maxChunksPerLaunch, Int(UInt32.max))
        if totalChunks <= launchCap {
            return launchTrellisDecodeSlice(codesSlice: codesI32, edgeLUT: lutF32, bits: bits)
        }
        eval(codesI32, lutF32)
        var parts: [MLXArray] = []
        parts.reserveCapacity((totalChunks + launchCap - 1) / launchCap)
        for start in stride(from: 0, to: totalChunks, by: launchCap) {
            let end = min(totalChunks, start + launchCap)
            let part = launchTrellisDecodeSlice(codesSlice: codesI32[start ..< end], edgeLUT: lutF32, bits: bits)
            eval(part)
            parts.append(part)
        }
        return parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
    }

    static func trellisDecodeReference(
        _ unpackedChunks: MLXArray,
        bits: Int,
        edgeLUT: MLXArray
    ) -> MLXArray {
        let totalChunks = unpackedChunks.dim(0)
        guard totalChunks > 0 else { return MLXArray.zeros([0, 8], dtype: .float32) }
        let chunkStep = 16_384
        let shouldEvalPerChunk = totalChunks > chunkStep
        if shouldEvalPerChunk {
            eval(unpackedChunks, edgeLUT)
        }
        var outParts: [MLXArray] = []
        outParts.reserveCapacity((totalChunks + chunkStep - 1) / chunkStep)
        for start in stride(from: 0, to: totalChunks, by: chunkStep) {
            let end = min(totalChunks, start + chunkStep)
            let slice = unpackedChunks[start ..< end]
            var state = MLXArray.zeros([slice.dim(0)], dtype: .int32)
            var cols: [MLXArray] = []
            cols.reserveCapacity(8)
            for t in 0 ..< 8 {
                let edge = (state << Int32(bits)) + slice[0..., t]
                cols.append(edgeLUT.take(edge))
                state = edge & Int32(15)
            }
            let part = stacked(cols, axis: -1)
            if shouldEvalPerChunk {
                eval(part)
            }
            outParts.append(part)
        }
        return outParts.count == 1 ? outParts[0] : concatenated(outParts, axis: 0)
    }

    private static func launchTrellisDecodeSlice(
        codesSlice: MLXArray,
        edgeLUT: MLXArray,
        bits: Int
    ) -> MLXArray {
        let count = codesSlice.dim(0)
        let tg = metalViterbiThreadGroupSize
        let gridX = ((count + tg - 1) / tg) * tg
        let dims = MLXArray([UInt32(count), UInt32(bits)])
        let output = LAMQMetalViterbiKernels.trellisDecode(
            [codesSlice, edgeLUT, dims],
            grid: (gridX, 1, 1),
            threadGroup: (tg, 1, 1),
            outputShapes: [[count, 8]],
            outputDTypes: [.float32]
        )[0]
        NativeKernelStatusRegistry.shared.recordKernelHit(
            metalTrellisDecodeKernelName, category: "lamq", uses64BitOffsets: true
        )
        return output
    }
}

private enum LAMQMetalViterbiKernels {
    private static let header = """
        #include <metal_math>

        template <typename P>
        inline float lv_load_f(P ptr, size_t idx) {
            return float(ptr[idx]);
        }

        template <typename P>
        inline int lv_load_i32(P ptr, size_t idx) {
            return int(ptr[idx]);
        }

        template <typename P>
        inline uint lv_load_u32(P ptr, size_t idx) {
            return uint(ptr[idx]);
        }

        inline float lv_step_cost(float prev, float zt, float edge_val) {
        #pragma METAL fp math_mode(safe)
            const float diff = zt - edge_val;
            const float err = diff * diff;
            return prev + err;
        }

        inline bool lv_is_better(float cand, float best) {
        #pragma METAL fp math_mode(safe)
            return (!isnan(best) && isnan(cand)) || (cand < best);
        }
        """

    private static let viterbiEncodeSource = """
        const uint count = lv_load_u32(dims, size_t(0));
        const uint fanout = lv_load_u32(dims, size_t(1));
        if (fanout == 0u || fanout > 64u) { return; }

        const uint table_len = 16u * fanout;
        const uint tid = thread_position_in_threadgroup.x;
        const uint tg_size = threads_per_threadgroup.x;

        threadgroup float tg_edge[1024];
        threadgroup uchar tg_state[1024];
        threadgroup uchar tg_code[1024];

        for (uint idx = tid; idx < table_len; idx += tg_size) {
            const size_t sidx = size_t(idx);
            tg_edge[idx] = lv_load_f(predEdgeVals, sidx);
            tg_state[idx] = uchar(uint(lv_load_i32(predState, sidx)) & 15u);
            tg_code[idx] = uchar(uint(lv_load_i32(predCode, sidx)) & 255u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint chunk = thread_position_in_grid.x;
        if (chunk >= count) { return; }

        const size_t chunk_base = size_t(chunk) * size_t(8);
        float dp[16];
        float next_dp[16];
        uchar back[128];

        dp[0] = 0.0f;
        for (uint s = 1u; s < 16u; ++s) {
            dp[s] = 1e9f;
        }

        for (uint t = 0u; t < 8u; ++t) {
            const float zt = lv_load_f(zChunks, chunk_base + size_t(t));
            const uint back_row = t * 16u;
            for (uint s = 0u; s < 16u; ++s) {
                const uint row_off = s * fanout;
                float best_cost = lv_step_cost(dp[tg_state[row_off]], zt, tg_edge[row_off]);
                uchar best_k = 0u;
                for (uint k = 1u; k < fanout; ++k) {
                    const float cand = lv_step_cost(dp[tg_state[row_off + k]], zt, tg_edge[row_off + k]);
                    if (lv_is_better(cand, best_cost)) {
                        best_cost = cand;
                        best_k = uchar(k);
                    }
                }
                next_dp[s] = best_cost;
                back[back_row + s] = best_k;
            }
            for (uint s = 0u; s < 16u; ++s) {
                dp[s] = next_dp[s];
            }
        }

        float best_final = dp[0];
        uint cur_state = 0u;
        for (uint s = 1u; s < 16u; ++s) {
            if (lv_is_better(dp[s], best_final)) {
                best_final = dp[s];
                cur_state = s;
            }
        }

        uchar out_codes[8];
        for (int t = 7; t >= 0; --t) {
            const uint choice = uint(back[uint(t) * 16u + cur_state]);
            const uint table_idx = cur_state * fanout + choice;
            out_codes[t] = tg_code[table_idx];
            cur_state = uint(tg_state[table_idx]);
        }

        for (uint t = 0u; t < 8u; ++t) {
            codes[chunk_base + size_t(t)] = out_codes[t];
        }
        """

    private static let trellisDecodeSource = """
        const uint count = lv_load_u32(dims, size_t(0));
        const uint bits = lv_load_u32(dims, size_t(1));
        if (bits == 0u || bits > 6u) { return; }

        const uint lut_len = 16u << bits;
        const uint lut_mask = lut_len - 1u;
        const uint tid = thread_position_in_threadgroup.x;
        const uint tg_size = threads_per_threadgroup.x;

        threadgroup float tg_lut[1024];
        for (uint idx = tid; idx < lut_len; idx += tg_size) {
            tg_lut[idx] = lv_load_f(edgeLUT, size_t(idx));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint chunk = thread_position_in_grid.x;
        if (chunk >= count) { return; }

        const size_t chunk_base = size_t(chunk) * size_t(8);
        uint state = 0u;
        for (uint t = 0u; t < 8u; ++t) {
            const uint code = uint(lv_load_i32(codesIn, chunk_base + size_t(t)));
            const uint edge = ((state << bits) + code) & lut_mask;
            zOut[chunk_base + size_t(t)] = tg_lut[edge];
            state = edge & 15u;
        }
        """

    static let viterbiEncode = MLXFast.metalKernel(
        name: LAMQCodebooks.metalViterbiKernelName,
        inputNames: ["zChunks", "predEdgeVals", "predState", "predCode", "dims"],
        outputNames: ["codes"],
        source: viterbiEncodeSource,
        header: header,
        ensureRowContiguous: true
    )

    static let trellisDecode = MLXFast.metalKernel(
        name: LAMQCodebooks.metalTrellisDecodeKernelName,
        inputNames: ["codesIn", "edgeLUT", "dims"],
        outputNames: ["zOut"],
        source: trellisDecodeSource,
        header: header,
        ensureRowContiguous: true
    )
}
