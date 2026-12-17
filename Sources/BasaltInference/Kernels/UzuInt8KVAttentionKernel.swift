import BasaltCore
import Foundation
import MLX

public struct UzuInt8KVQuantizedTensor {
    public let codes: MLXArray
    public let scales: MLXArray
    public let offset128: Bool

    public init(codes: MLXArray, scales: MLXArray, offset128: Bool) {
        self.codes = codes
        self.scales = scales
        self.offset128 = offset128
    }

    public func dequantized() -> MLXArray {
        let raw = offset128 ? (codes.asType(.float32) - 128.0) : codes.asType(.float32)
        return raw * scales.asType(.float32).expandedDimensions(axis: -1)
    }
}

public struct UzuInt8KVTreeInputs {
    public let prefixK: UzuInt8KVQuantizedTensor
    public let prefixV: UzuInt8KVQuantizedTensor
    public let nodeK: UzuInt8KVQuantizedTensor
    public let nodeV: UzuInt8KVQuantizedTensor
    public let ancestorIndices: MLXArray
    public let ancestorCounts: MLXArray

    public init(
        prefixK: UzuInt8KVQuantizedTensor,
        prefixV: UzuInt8KVQuantizedTensor,
        nodeK: UzuInt8KVQuantizedTensor,
        nodeV: UzuInt8KVQuantizedTensor,
        ancestorIndices: MLXArray,
        ancestorCounts: MLXArray
    ) {
        self.prefixK = prefixK
        self.prefixV = prefixV
        self.nodeK = nodeK
        self.nodeV = nodeV
        self.ancestorIndices = ancestorIndices
        self.ancestorCounts = ancestorCounts
    }
}

public enum UzuInt8KVAttentionKernel {
    public static let maxHeadDim = 256
    public static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    private static let quantizeKernel = MLXFast.metalKernel(
        name: "basalt_uzu_kv_quantize_row",
        inputNames: ["input", "meta"],
        outputNames: ["codes", "scales"],
        source: UzuInt8KVAttentionMSL.quantizeRowSource,
        header: UzuInt8KVAttentionMSL.header,
        ensureRowContiguous: true
    )

    private static let attentionKernel = MLXFast.metalKernel(
        name: "basalt_uzu_ancestor_attention",
        inputNames: [
            "queries",
            "prefix_k_codes", "prefix_k_scales", "prefix_v_codes", "prefix_v_scales",
            "node_k_codes", "node_k_scales", "node_v_codes", "node_v_scales",
            "ancestor_indices", "ancestor_counts", "scalars", "meta",
        ],
        outputNames: ["output"],
        source: UzuInt8KVAttentionMSL.ancestorAttentionSource,
        header: UzuInt8KVAttentionMSL.header,
        ensureRowContiguous: true
    )

    private static let draftBlocksKernel = MLXFast.metalKernel(
        name: "basalt_uzu_prepare_draft_blocks",
        inputNames: ["trie_parents", "trie_heights", "meta"],
        outputNames: ["block_token_rows"],
        source: UzuInt8KVAttentionMSL.prepareDraftBlocksSource,
        header: UzuInt8KVAttentionMSL.header,
        ensureRowContiguous: true
    )

    public static func quantizeRow(
        _ input: MLXArray,
        offset128: Bool = false,
        applyRotation: Bool = false,
        scaleDType: DType = .float32,
        useMetal: Bool = true
    ) -> UzuInt8KVQuantizedTensor {
        let headDim = input.ndim > 0 ? input.dim(-1) : 0
        let rows = headDim > 0 ? input.size / headDim : 0
        let leading = Array(input.shape.dropLast())
        let codeDType: DType = offset128 ? .uint8 : .int8
        guard rows > 0, headDim > 0 else {
            return UzuInt8KVQuantizedTensor(
                codes: MLXArray.zeros(input.shape, dtype: codeDType),
                scales: MLXArray.zeros(leading, dtype: scaleDType),
                offset128: offset128
            )
        }
        if useMetal,
           Device.defaultDevice() == .gpu,
           headDim <= maxHeadDim,
           supportedDTypes.contains(input.dtype) {
            let meta = MLXArray([UInt32(rows), UInt32(headDim), 0, 0, 0, 0, 0, 0])
            let out = quantizeKernel(
                [contiguous(input.reshaped(rows, headDim)), meta],
                template: [
                    ("C", codeDType),
                    ("S", scaleDType),
                    ("APPLY_ROTATION", applyRotation),
                    ("OFFSET_128", offset128),
                ],
                grid: (32, rows, 1),
                threadGroup: (32, 1, 1),
                outputShapes: [[rows, headDim], [rows]],
                outputDTypes: [codeDType, scaleDType]
            )
            return UzuInt8KVQuantizedTensor(
                codes: out[0].reshaped(input.shape),
                scales: out[1].reshaped(leading),
                offset128: offset128
            )
        }
        return cpuQuantizeRow(
            input,
            offset128: offset128,
            applyRotation: applyRotation,
            scaleDType: scaleDType
        )
    }

    public static func ancestorAttention(
        queries: MLXArray,
        inputs: UzuInt8KVTreeInputs,
        scale: Float,
        useMetal: Bool = true
    ) -> MLXArray {
        let rows = queries.dim(0)
        let numHeads = queries.dim(1)
        let headDim = queries.dim(2)
        guard rows > 0, numHeads > 0, headDim > 0,
              !inputs.prefixK.offset128, !inputs.nodeK.offset128,
              inputs.prefixV.offset128, inputs.nodeV.offset128
        else { return queries }
        if useMetal,
           Device.defaultDevice() == .gpu,
           headDim <= maxHeadDim,
           supportedDTypes.contains(queries.dtype) {
            let prefixLen = inputs.prefixK.codes.dim(0)
            let kvHeads = inputs.prefixK.codes.dim(1)
            let nodeCap = inputs.nodeK.codes.dim(0)
            let ancestorStride = max(1, inputs.ancestorIndices.dim(1))
            let meta = MLXArray([
                UInt32(rows), UInt32(numHeads), UInt32(kvHeads), UInt32(headDim),
                UInt32(prefixLen), UInt32(ancestorStride), UInt32(nodeCap), 0,
            ])
            let scalars = MLXArray([scale, 0, 0, 0, 0, 0, 0, 0])
            let prefixKCodes = nonEmptyCodes(inputs.prefixK.codes, kvHeads: kvHeads, headDim: headDim, dtype: .int8)
            let prefixKScales = nonEmptyScales(inputs.prefixK.scales, kvHeads: kvHeads)
            let prefixVCodes = nonEmptyCodes(inputs.prefixV.codes, kvHeads: kvHeads, headDim: headDim, dtype: .uint8)
            let prefixVScales = nonEmptyScales(inputs.prefixV.scales, kvHeads: kvHeads)
            let nodeKCodes = nonEmptyCodes(inputs.nodeK.codes, kvHeads: kvHeads, headDim: headDim, dtype: .int8)
            let nodeKScales = nonEmptyScales(inputs.nodeK.scales, kvHeads: kvHeads)
            let nodeVCodes = nonEmptyCodes(inputs.nodeV.codes, kvHeads: kvHeads, headDim: headDim, dtype: .uint8)
            let nodeVScales = nonEmptyScales(inputs.nodeV.scales, kvHeads: kvHeads)
            return attentionKernel(
                [
                    contiguous(queries),
                    prefixKCodes, prefixKScales, prefixVCodes, prefixVScales,
                    nodeKCodes, nodeKScales, nodeVCodes, nodeVScales,
                    padMin8U32(inputs.ancestorIndices),
                    padMin8U32(inputs.ancestorCounts),
                    scalars,
                    meta,
                ],
                template: [("T", queries.dtype)],
                grid: (128, rows * numHeads, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[rows, numHeads, headDim]],
                outputDTypes: [queries.dtype]
            )[0]
        }
        return cpuAncestorAttention(queries: queries, inputs: inputs, scale: scale)
    }

    public static func prepareDraftBlocks(
        nodeCount: Int,
        prefixTokens: Int,
        compressionRatio: Int,
        trie: UzuTrieWindowContext? = nil,
        useMetal: Bool = true
    ) -> MLXArray {
        guard nodeCount > 0, compressionRatio > 0 else {
            return MLXArray.zeros([max(0, nodeCount), max(0, compressionRatio)], type: Int32.self)
        }
        if useMetal, Device.defaultDevice() == .gpu {
            let hasTrie = trie != nil
            let groups = (nodeCount + 127) / 128
            let meta = MLXArray([
                UInt32(nodeCount), UInt32(max(0, prefixTokens)), UInt32(compressionRatio),
                0, 0, 0, 0, 0,
            ])
            return draftBlocksKernel(
                [padMin8I32(trie?.parents), padMin8U32(trie?.heights), meta],
                template: [("HAS_TRIE", hasTrie)],
                grid: (groups * 128, 1, 1),
                threadGroup: (128, 1, 1),
                outputShapes: [[nodeCount, compressionRatio]],
                outputDTypes: [.int32]
            )[0]
        }
        return cpuPrepareDraftBlocks(
            nodeCount: nodeCount,
            prefixTokens: prefixTokens,
            compressionRatio: compressionRatio,
            trie: trie
        )
    }
}

extension UzuInt8KVAttentionKernel {
    private static func cpuQuantizeRow(
        _ input: MLXArray,
        offset128: Bool,
        applyRotation: Bool,
        scaleDType: DType
    ) -> UzuInt8KVQuantizedTensor {
        let headDim = input.dim(-1)
        let rows = input.size / headDim
        var f32 = input.asType(.float32).reshaped(rows, headDim)
        if applyRotation {
            let signs = MLXArray((0 ..< headDim).map { ($0 & 1) != 0 ? Float(-1) : Float(1) })
            f32 = f32 * signs
        }
        let absMax = abs(f32).max(axis: -1)
        let scales = MLX.where(absMax .> 0, absMax / Float(127.0), MLXArray(Float(1.0)))
        let scaled = round(f32 / scales.expandedDimensions(axis: -1))
        let clipped = clip(scaled, min: -127.0, max: 127.0)
        let codes = offset128 ? (clipped + 128.0).asType(.uint8) : clipped.asType(.int8)
        let leading = Array(input.shape.dropLast())
        return UzuInt8KVQuantizedTensor(
            codes: codes.reshaped(input.shape),
            scales: scales.asType(scaleDType).reshaped(leading),
            offset128: offset128
        )
    }

    private static func cpuAncestorAttention(
        queries: MLXArray,
        inputs: UzuInt8KVTreeInputs,
        scale: Float
    ) -> MLXArray {
        let rows = queries.dim(0)
        let numHeads = queries.dim(1)
        let headDim = queries.dim(2)
        let prefixLen = inputs.prefixK.codes.dim(0)
        let kvHeads = inputs.prefixK.codes.dim(1)
        let nodeCap = inputs.nodeK.codes.dim(0)
        let qQuant = cpuQuantizeRow(queries, offset128: false, applyRotation: false, scaleDType: .float32)
        let qEff = qQuant.dequantized()
        let pK = inputs.prefixK.dequantized()
        let pV = inputs.prefixV.dequantized()
        let nK = inputs.nodeK.dequantized()
        let nV = inputs.nodeV.dequantized()
        eval(qEff, pK, pV, nK, nV, inputs.ancestorIndices, inputs.ancestorCounts)
        let idxFlat = inputs.ancestorIndices.asType(.uint32).asArray(UInt32.self)
        let cntFlat = inputs.ancestorCounts.asType(.uint32).asArray(UInt32.self)
        let stride = max(1, inputs.ancestorIndices.dim(1))
        var rowOutputs: [MLXArray] = []
        rowOutputs.reserveCapacity(rows)
        for r in 0 ..< rows {
            let count = Int(cntFlat[r])
            let ancSlots = (0 ..< count).compactMap { idx -> Int32? in
                let slot = Int(idxFlat[r * stride + idx])
                return slot < nodeCap ? Int32(slot) : nil
            }
            var headOutputs: [MLXArray] = []
            for h in 0 ..< numHeads {
                let kvh = (h * kvHeads) / numHeads
                let qVec = qEff[r, h, 0...].reshaped(1, headDim)
                var keysList: [MLXArray] = []
                var valsList: [MLXArray] = []
                if prefixLen > 0 {
                    keysList.append(pK[0..., kvh, 0...])
                    valsList.append(pV[0..., kvh, 0...])
                }
                if !ancSlots.isEmpty {
                    let gather = MLXArray(ancSlots)
                    keysList.append(nK[gather, kvh, 0...])
                    valsList.append(nV[gather, kvh, 0...])
                }
                if keysList.isEmpty {
                    headOutputs.append(MLXArray.zeros([1, headDim], dtype: .float32))
                } else {
                    let allK = concatenated(keysList, axis: 0)
                    let allV = concatenated(valsList, axis: 0)
                    let scores = matmul(qVec, allK.T) * scale
                    let probs = softmax(scores, axis: -1)
                    headOutputs.append(matmul(probs, allV))
                }
            }
            rowOutputs.append(concatenated(headOutputs, axis: 0))
        }
        return stacked(rowOutputs, axis: 0).asType(queries.dtype)
    }

    private static func cpuPrepareDraftBlocks(
        nodeCount: Int,
        prefixTokens: Int,
        compressionRatio: Int,
        trie: UzuTrieWindowContext?
    ) -> MLXArray {
        let parents: [Int32]?
        let heights: [UInt32]?
        if let trie {
            eval(trie.parents, trie.heights)
            parents = trie.parents.asType(.int32).asArray(Int32.self)
            heights = trie.heights.asType(.uint32).asArray(UInt32.self)
        } else {
            parents = nil
            heights = nil
        }
        var out = [Int32](repeating: -1, count: nodeCount * compressionRatio)
        for node in 0 ..< nodeCount {
            let height = (heights != nil && node < heights!.count) ? Int(heights![node]) : node
            var ancestor = node
            var tokenPos = prefixTokens + height
            for offset in stride(from: compressionRatio - 1, through: 0, by: -1) {
                var tokenRow = max(tokenPos, -1)
                if let parents, tokenPos >= prefixTokens {
                    tokenRow = ancestor >= 0 ? (prefixTokens + ancestor) : -1
                    ancestor = (ancestor >= 0 && ancestor < parents.count) ? Int(parents[ancestor]) : -1
                }
                out[node * compressionRatio + offset] = Int32(tokenRow)
                tokenPos -= 1
            }
        }
        return MLXArray(out, [nodeCount, compressionRatio])
    }

    private static func nonEmptyCodes(_ array: MLXArray, kvHeads: Int, headDim: Int, dtype: DType) -> MLXArray {
        array.size > 0 ? contiguous(array) : MLXArray.zeros([1, max(1, kvHeads), max(1, headDim)], dtype: dtype)
    }

    private static func nonEmptyScales(_ array: MLXArray, kvHeads: Int) -> MLXArray {
        array.size > 0 ? contiguous(array) : MLXArray.ones([1, max(1, kvHeads)], dtype: array.dtype)
    }

    private static func padMin8U32(_ array: MLXArray?) -> MLXArray {
        guard let array else { return MLXArray.zeros([8], type: UInt32.self) }
        let flat = contiguous(array.dtype == .uint32 ? array : array.asType(.uint32)).reshaped(-1)
        guard flat.size < 8 else { return flat }
        let pad = MLXArray.zeros([8 - flat.size], type: UInt32.self)
        return flat.size == 0 ? pad : concatenated([flat, pad], axis: 0)
    }

    private static func padMin8I32(_ array: MLXArray?) -> MLXArray {
        guard let array else { return MLXArray.zeros([8], type: Int32.self) }
        let flat = contiguous(array.dtype == .int32 ? array : array.asType(.int32)).reshaped(-1)
        guard flat.size < 8 else { return flat }
        let pad = MLXArray.zeros([8 - flat.size], type: Int32.self)
        return flat.size == 0 ? pad : concatenated([flat, pad], axis: 0)
    }
}
