import BasaltCore
import Foundation
import MLX

package struct GSQRCOTokenGrouping: Sendable, Equatable {
    package let totalAssignments: Int
    package let numGroups: Int
    package let groupExpertIDs: [Int32]
    package let groupOffsets: [Int32]
    package let tokenIndices: [Int32]
    package let assignIndices: [Int32]

    package static func build(
        tokenTopKIDs: [Int],
        kPerToken: Int,
        numExperts: Int
    ) -> GSQRCOTokenGrouping {
        let total = tokenTopKIDs.count
        guard total > 0, kPerToken > 0 else {
            return GSQRCOTokenGrouping(
                totalAssignments: 0,
                numGroups: 0,
                groupExpertIDs: [],
                groupOffsets: [0],
                tokenIndices: [],
                assignIndices: []
            )
        }
        var buckets: [Int32: [(tok: Int32, assign: Int32)]] = [:]
        for assign in 0 ..< total {
            let raw = tokenTopKIDs[assign]
            let key: Int32 = (raw >= 0 && raw < numExperts) ? Int32(raw) : -1
            let tok = Int32(assign / kPerToken)
            buckets[key, default: []].append((tok: tok, assign: Int32(assign)))
        }
        let sortedKeys = buckets.keys.sorted()
        var expertIDs: [Int32] = []
        var offsets: [Int32] = [0]
        var tokIdx: [Int32] = []
        var assignIdx: [Int32] = []
        expertIDs.reserveCapacity(sortedKeys.count)
        offsets.reserveCapacity(sortedKeys.count + 1)
        tokIdx.reserveCapacity(total)
        assignIdx.reserveCapacity(total)
        for key in sortedKeys {
            guard let items = buckets[key] else { continue }
            expertIDs.append(key)
            for item in items {
                tokIdx.append(item.tok)
                assignIdx.append(item.assign)
            }
            offsets.append(Int32(tokIdx.count))
        }
        return GSQRCOTokenGrouping(
            totalAssignments: total,
            numGroups: expertIDs.count,
            groupExpertIDs: expertIDs,
            groupOffsets: offsets,
            tokenIndices: tokIdx,
            assignIndices: assignIdx
        )
    }
}

private enum GSQRCOGroupedKernels {
    static let kernels: [GGMLType: MLXFast.MLXFastKernel] = Dictionary(
        uniqueKeysWithValues: GSQRCOExpertMetal.supportedTypes.map { type in
            let kernel = MLXFast.metalKernel(
                name: "gsq_rco_expdec_grouped_\(type.name)",
                inputNames: ["x", "w", "group_expert_ids", "group_offsets", "token_indices", "assign_indices"],
                outputNames: ["out"],
                source: GSQRCOGroupedShaders.groupedSource(for: type),
                header: IQMetalShaders.header(for: type)
            )
            return (type, kernel)
        }
    )
}

private enum GSQRCOGroupedShaders {
    static func groupedSource(for type: GGMLType) -> String {
        let setup = groupedSetupSource(lutSetup: IQMetalShaders.lutSetupBlock(for: type))
        let tile = groupedTileComputeSource(lutArgs: IQMetalShaders.lutSetupExtraArgs(for: type))
        let tail = groupedStoreTailSource(lutCleanup: IQMetalShaders.lutCleanup(for: type))
        return "\(setup)\n\(tile)\n\(tail)"
    }

    private static func groupedSetupSource(lutSetup: String) -> String {
        """
            constexpr uint GPR = uint(K) / 32u, SUB = uint(BE) / 32u, ROW = (uint(K) / uint(BE)) * uint(BB);
            const int64_t E = int64_t(w_shape[0]);
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint row0 = (threadgroup_position_in_grid.y * 2u + simdgroup_index_in_threadgroup) * 4u;
            const uint grpIdx = threadgroup_position_in_grid.z;
            if (grpIdx >= uint(G) || row0 >= uint(N)) { return; }
            threadgroup float4 x_p0[4 * 16 * 4];
            threadgroup float4 x_p1[4 * 16 * 4];
            \(lutSetup)
            const int64_t expert = int64_t(group_expert_ids[size_t(grpIdx)]);
            const uint gStart = uint(group_offsets[size_t(grpIdx)]);
            const uint gEnd = uint(group_offsets[size_t(grpIdx + 1u)]);
            if (expert < int64_t(0) || expert >= E) {
                if (lane == 0u) {
                    for (uint idx = gStart; idx < gEnd; ++idx) {
                        const uint aIdx = uint(assign_indices[size_t(idx)]);
                        if (aIdx < uint(A)) {
                            const size_t outBase = size_t(aIdx) * size_t(N);
                            for (uint r = 0u; r < 4u && row0 + r < uint(N); ++r) {
                                out[outBase + size_t(row0 + r)] = static_cast<T>(0.0f);
                            }
                        }
                    }
                }
                return;
            }
            const device uchar* wExpert = w + size_t(expert) * size_t(N) * size_t(ROW);
            for (uint slotBase = gStart; slotBase < gEnd; slotBase += 4u) {
                const uint batch = min(4u, gEnd - slotBase);
                float acc[4][4];
                for (uint b = 0u; b < 4u; ++b) {
                    for (uint r = 0u; r < 4u; ++r) { acc[b][r] = 0.0f; }
                }
            """
    }

    private static func groupedTileComputeSource(lutArgs: String) -> String {
        """
                for (uint gBase = 0u; gBase < GPR; gBase += 16u) {
                    const uint tileG = min(16u, GPR - gBase);
                    const uint totalLoad = batch * tileG * 4u;
                    for (uint vi = tid; vi < totalLoad; vi += 64u) {
                        const uint b = vi / (tileG * 4u);
                        const uint rem = vi - b * (tileG * 4u);
                        const uint gl = rem >> 2u;
                        const uint j = rem & 3u;
                        const uint tok = uint(token_indices[size_t(slotBase + b)]);
                        const size_t xBase = size_t(tok) * size_t(K) + size_t(gBase + gl) * size_t(32);
                        const size_t o0 = xBase + size_t(j) * size_t(4);
                        const size_t o1 = xBase + size_t(j + 4u) * size_t(4);
                        const uint tgOff = (b * 16u + gl) * 4u + j;
                        x_p0[tgOff] = float4(float(x[o0]), float(x[o0 + 1ul]), float(x[o0 + 2ul]), float(x[o0 + 3ul]));
                        x_p1[tgOff] = float4(float(x[o1]), float(x[o1 + 1ul]), float(x[o1 + 2ul]), float(x[o1 + 3ul]));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lane < tileG) {
                        const uint g = gBase + lane;
                        const size_t blkOff = size_t(g / SUB) * size_t(BB);
                        const uint sub = g % SUB;
                        for (uint r = 0u; r < 4u; ++r) {
                            float4 wv[8];
                            const float sc = iq_unpack32(wExpert + size_t(min(row0 + r, uint(N) - 1u)) * size_t(ROW) + blkOff, sub, wv\(lutArgs));
                            for (uint b = 0u; b < batch; ++b) {
                                const uint tgBase = (b * 16u + lane) * 4u;
                                float d = 0.0f;
                                for (uint j = 0u; j < 4u; ++j) {
                                    d += dot(wv[j], x_p0[tgBase + j]) + dot(wv[j + 4u], x_p1[tgBase + j]);
                                }
                                acc[b][r] += sc * d;
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            """
    }

    private static func groupedStoreTailSource(lutCleanup: String) -> String {
        """
                for (uint b = 0u; b < batch; ++b) {
                    const uint aIdx = uint(assign_indices[size_t(slotBase + b)]);
                    if (aIdx < uint(A)) {
                        const size_t outBase = size_t(aIdx) * size_t(N);
                        for (uint r = 0u; r < 4u && row0 + r < uint(N); ++r) {
                            const float s = simd_sum(acc[b][r]);
                            if (lane == 0u) { out[outBase + size_t(row0 + r)] = static_cast<T>(s); }
                        }
                    }
                }
            }
            \(lutCleanup)
            """
    }
}

extension GSQRCOExpertMetal {
    package static func groupedGatherMatmul(
        _ x: MLXArray,
        packed: MLXArray,
        indices: MLXArray,
        spec: GSQRCOSwitchSpec,
        bias: MLXArray? = nil
    ) -> MLXArray {
        if Device.defaultDevice() == .gpu, [x, packed, indices, bias].contains(where: { $0?.dtype == .float64 }) {
            return Device.withDefaultDevice(.cpu) {
                groupedGatherMatmul(x, packed: packed, indices: indices, spec: spec, bias: bias)
            }
        }
        guard Device.defaultDevice() == .gpu,
              supportedDTypes.contains(x.dtype),
              let kernel = GSQRCOGroupedKernels.kernels[spec.type],
              let plan = resolveGroupedPlan(x: x, indices: indices, spec: spec)
        else {
            return gatherMatmul(x, packed: packed, indices: indices, spec: spec, bias: bias)
        }
        if plan.isEmpty {
            return MLXArray.zeros(plan.outputShape, dtype: x.dtype)
        }
        let idsInt32 = plan.idx2D.asType(.int32)
        eval(idsInt32)
        let grouping = GSQRCOTokenGrouping.build(
            tokenTopKIDs: idsInt32.asArray(Int32.self).map(Int.init),
            kPerToken: plan.idx2D.dim(1),
            numExperts: spec.numExperts
        )
        guard grouping.numGroups > 0, grouping.numGroups <= 65_535 else {
            return gatherMatmul(x, packed: packed, indices: indices, spec: spec, bias: bias)
        }
        let raw = dispatchGroupedKernel(
            kernel: kernel,
            x2D: plan.x2D,
            packed: packed,
            grouping: grouping,
            spec: spec
        ).reshaped(plan.outputShape)
        return applyGroupedBias(raw, bias: bias, isTokenTopK: plan.isTokenTopK, indices: indices, numExperts: spec.numExperts)
    }

    package static func groupedGatherMatmul(
        x: MLXArray,
        packed: MLXArray,
        grouping: GSQRCOTokenGrouping,
        spec: GSQRCOSwitchSpec,
        useConstantLUT: Bool? = nil
    ) -> MLXArray {
        guard Device.defaultDevice() == .gpu,
              supportedDTypes.contains(x.dtype),
              let kernel = GSQRCOGroupedKernels.kernels[spec.type],
              grouping.totalAssignments > 0,
              grouping.numGroups > 0
        else {
            return MLXArray.zeros([grouping.totalAssignments, spec.outputDims], dtype: x.dtype)
        }
        let x2D = x.ndim == 2 ? x : x.reshaped(-1, spec.inputDims)
        return dispatchGroupedKernel(
            kernel: kernel,
            x2D: x2D,
            packed: packed,
            grouping: grouping,
            spec: spec,
            useConstantLUT: useConstantLUT
        )
    }

    private static func dispatchGroupedKernel(
        kernel: MLXFast.MLXFastKernel,
        x2D: MLXArray,
        packed: MLXArray,
        grouping: GSQRCOTokenGrouping,
        spec: GSQRCOSwitchSpec,
        useConstantLUT: Bool? = nil
    ) -> MLXArray {
        let simdgroups = 2
        let rowsPerSimdgroup = 4
        let groupsY = (spec.outputDims + simdgroups * rowsPerSimdgroup - 1) / (simdgroups * rowsPerSimdgroup)
        let useCtab = useConstantLUT ?? IQMetalKernels.defaultUseConstantLUT(for: spec.type)
        let expArr = paddedInt32Array(grouping.groupExpertIDs)
        let offArr = paddedInt32Array(grouping.groupOffsets)
        let tokArr = paddedInt32Array(grouping.tokenIndices)
        let assignArr = paddedInt32Array(grouping.assignIndices)
        let template: [(String, any KernelTemplateArg)] = [
            ("K", spec.inputDims),
            ("N", spec.outputDims),
            ("BE", spec.blockSize),
            ("BB", spec.blockBytes),
            ("G", grouping.numGroups),
            ("A", grouping.totalAssignments),
            ("T", x2D.dtype),
            ("USE_CTAB", useCtab),
        ]
        return kernel(
            [x2D, packed, expArr, offArr, tokArr, assignArr],
            template: template,
            grid: (32, simdgroups * groupsY, grouping.numGroups),
            threadGroup: (32, simdgroups, 1),
            outputShapes: [[grouping.totalAssignments, spec.outputDims]],
            outputDTypes: [x2D.dtype]
        )[0]
    }

    private static func paddedInt32Array(_ values: [Int32]) -> MLXArray {
        if values.count >= 8 { return MLXArray(values, [values.count]) }
        var padded = values
        padded.append(contentsOf: repeatElement(Int32(0), count: 8 - values.count))
        return MLXArray(padded, [padded.count])
    }

    private static func resolveGroupedPlan(
        x: MLXArray,
        indices: MLXArray,
        spec: GSQRCOSwitchSpec
    ) -> (x2D: MLXArray, idx2D: MLXArray, outputShape: [Int], isTokenTopK: Bool, isEmpty: Bool)? {
        if x.ndim == indices.ndim && Array(x.shape.dropLast()) == Array(indices.shape.dropLast()) {
            let leading = Array(x.shape.dropLast())
            let k = indices.dim(-1)
            let outputShape = leading + [k, spec.outputDims]
            let tokens = leading.reduce(1, *)
            if tokens == 0 || k == 0 {
                return (x, indices, outputShape, true, true)
            }
            return (x.reshaped(tokens, spec.inputDims), indices.asType(.int64).reshaped(tokens, k), outputShape, true, false)
        }
        if x.ndim == indices.ndim + 1 && Array(x.shape.dropLast()) == indices.shape {
            let outputShape = indices.shape + [spec.outputDims]
            let total = indices.size
            if total == 0 {
                return (x, indices, outputShape, false, true)
            }
            return (x.reshaped(total, spec.inputDims), indices.asType(.int64).reshaped(total, 1), outputShape, false, false)
        }
        return nil
    }

    private static func applyGroupedBias(
        _ out: MLXArray,
        bias: MLXArray?,
        isTokenTopK: Bool,
        indices: MLXArray,
        numExperts: Int
    ) -> MLXArray {
        _ = isTokenTopK
        guard let bias, out.size > 0, bias.ndim == 2, bias.dim(0) == numExperts else { return out }
        let idx64 = indices.asType(.int64)
        let valid = (idx64 .>= Int64(0)) .&& (idx64 .< Int64(numExperts))
        let safeIdx = which(valid, idx64, Int64(0)).asType(.int32)
        let gathered = bias[safeIdx]
        let validMask = valid.expandedDimensions(axis: -1)
        let masked = which(validMask, gathered, MLXArray.zeros(gathered.shape, dtype: gathered.dtype))
        return out + masked.asType(out.dtype)
    }
}
