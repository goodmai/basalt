import BasaltCore
import Foundation
import MLX

package struct UzuAttentionOptions: Sendable, Equatable {
    package var qOffset: Int
    package var isCausal: Bool
    package var slidingWindowSize: Int?
    package var ringOffset: Int?
    package var numSplits: Int?
    package var outputRowMajorByHead: Bool

    package init(
        qOffset: Int = 0,
        isCausal: Bool = true,
        slidingWindowSize: Int? = nil,
        ringOffset: Int? = nil,
        numSplits: Int? = nil,
        outputRowMajorByHead: Bool = false
    ) {
        self.qOffset = qOffset
        self.isCausal = isCausal
        self.slidingWindowSize = slidingWindowSize
        self.ringOffset = ringOffset
        self.numSplits = numSplits
        self.outputRowMajorByHead = outputRowMajorByHead
    }
}

package struct UzuAttentionParams: Sendable, Equatable {
    package var numQHeads: Int
    package var numKVHeads: Int
    package var headDim: Int
    package var qLen: Int
    package var kLen: Int
    package var qOffset: Int
    package var scale: Float
    package var isCausal: Bool
    package var slidingWindowSize: Int?
    package var ringOffset: Int?
    package var numSplits: Int?
    package var gateRowStride: Int?
    package var outputRowMajorByHead: Bool

    package init(
        numQHeads: Int,
        numKVHeads: Int,
        headDim: Int,
        qLen: Int,
        kLen: Int,
        options: UzuAttentionOptions = UzuAttentionOptions()
    ) {
        self.numQHeads = numQHeads
        self.numKVHeads = numKVHeads
        self.headDim = headDim
        self.qLen = qLen
        self.kLen = kLen
        self.qOffset = options.qOffset
        self.scale = 1.0 / sqrt(Float(max(1, headDim)))
        self.isCausal = options.isCausal
        self.slidingWindowSize = options.slidingWindowSize
        self.ringOffset = options.ringOffset
        self.numSplits = options.numSplits
        self.gateRowStride = nil
        self.outputRowMajorByHead = options.outputRowMajorByHead
    }
}

package struct UzuSplitKVAttentionInputs {
    package var qCodes: MLXArray
    package var qScales: MLXArray
    package var kCodes: MLXArray
    package var kScales: MLXArray
    package var vCodes: MLXArray
    package var vScales: MLXArray
    package var gate: MLXArray?
    package var sinks: MLXArray?
    package var trie: MLXArray?
    package var selectedBlocks: MLXArray?
    package var blocksPerQuery: Int
    package var hasBlockTokenRows: Bool
    package var outputDType: DType

    package init(
        qCodes: MLXArray,
        qScales: MLXArray,
        kCodes: MLXArray,
        kScales: MLXArray,
        vCodes: MLXArray,
        vScales: MLXArray
    ) {
        self.qCodes = qCodes
        self.qScales = qScales
        self.kCodes = kCodes
        self.kScales = kScales
        self.vCodes = vCodes
        self.vScales = vScales
        self.gate = nil
        self.sinks = nil
        self.trie = nil
        self.selectedBlocks = nil
        self.blocksPerQuery = 0
        self.hasBlockTokenRows = false
        self.outputDType = .bfloat16
    }
}

package struct UzuSplitKVPartials {
    package var values: MLXArray
    package var maxs: MLXArray
    package var sums: MLXArray

    package init(values: MLXArray, maxs: MLXArray, sums: MLXArray) {
        self.values = values
        self.maxs = maxs
        self.sums = sums
    }
}

package struct UzuRotatedOutputInputs {
    package var rotatedValues: MLXArray
    package var rowMaxs: MLXArray
    package var denominators: MLXArray
    package var gate: MLXArray?
    package var sinks: MLXArray?

    package init(
        rotatedValues: MLXArray,
        rowMaxs: MLXArray,
        denominators: MLXArray,
        gate: MLXArray? = nil,
        sinks: MLXArray? = nil
    ) {
        self.rotatedValues = rotatedValues
        self.rowMaxs = rowMaxs
        self.denominators = denominators
        self.gate = gate
        self.sinks = sinks
    }
}

package struct UzuBlockScoreConfig: Sendable, Equatable {
    package var numHeads: Int
    package var headDim: Int
    package var firstRow: Int
    package var rowCount: Int
    package var queryRows: Int
    package var prefixTokens: Int
    package var cachedBlockRow: Int
    package var candidateBlocks: Int
    package var compressionRatio: Int
    package var isTrie: Bool
    package var outputDType: DType

    package init(
        numHeads: Int,
        headDim: Int,
        rowCount: Int,
        candidateBlocks: Int,
        compressionRatio: Int
    ) {
        self.numHeads = numHeads
        self.headDim = headDim
        self.firstRow = 0
        self.rowCount = rowCount
        self.queryRows = rowCount
        self.prefixTokens = 0
        self.cachedBlockRow = 0
        self.candidateBlocks = candidateBlocks
        self.compressionRatio = compressionRatio
        self.isTrie = false
        self.outputDType = .float16
    }
}

package struct UzuBlockScoreInputs {
    package var queryCodes: MLXArray
    package var queryScales: MLXArray
    package var keyCodes: MLXArray
    package var keyScales: MLXArray
    package var trie: MLXArray?

    package init(
        queryCodes: MLXArray,
        queryScales: MLXArray,
        keyCodes: MLXArray,
        keyScales: MLXArray,
        trie: MLXArray? = nil
    ) {
        self.queryCodes = queryCodes
        self.queryScales = queryScales
        self.keyCodes = keyCodes
        self.keyScales = keyScales
        self.trie = trie
    }
}

package enum UzuSplitKVAttentionKernel {
    package static let supportedMetalHeadDims: Set<Int> = [32, 64, 128, 256, 512]
    package static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]

    package static func outputShape(for params: UzuAttentionParams) -> [Int] {
        params.outputRowMajorByHead
            ? [params.numQHeads, params.qLen, params.headDim]
            : [params.qLen, params.numQHeads, params.headDim]
    }

    package static func outputStrides(for params: UzuAttentionParams) -> (headStride: Int, queryStride: Int) {
        params.outputRowMajorByHead
            ? (params.qLen * params.headDim, params.headDim)
            : (params.headDim, params.numQHeads * params.headDim)
    }

    package static func resolvedVectorSplits(for params: UzuAttentionParams) -> Int {
        if let explicit = params.numSplits, explicit >= 1 {
            return explicit
        }
        if params.kLen <= UzuKVLayoutShape.tileKeys {
            return 1
        }
        let blocks = (params.kLen + UzuKVLayoutShape.tileKeys - 1) / UzuKVLayoutShape.tileKeys
        return min(max(1, blocks), 8)
    }

    package static func supportsVectorMetal(
        inputs: UzuSplitKVAttentionInputs,
        params: UzuAttentionParams
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              supportedMetalHeadDims.contains(params.headDim),
              supportedDTypes.contains(inputs.outputDType),
              params.qLen > 0,
              params.kLen > 0,
              (params.slidingWindowSize ?? 1) > 0,
              params.numKVHeads > 0,
              params.numQHeads >= params.numKVHeads,
              params.numQHeads.isMultiple(of: params.numKVHeads),
              inputs.qCodes.dtype == .int8,
              inputs.kCodes.dtype == .int8,
              inputs.vCodes.dtype == .uint8,
              inputs.kCodes.size >= 8,
              inputs.vCodes.size >= 8
        else {
            return false
        }
        return true
    }

    package static func attendVector(
        inputs: UzuSplitKVAttentionInputs,
        params: UzuAttentionParams
    ) -> MLXArray {
        let outShape = outputShape(for: params)
        guard params.qLen > 0, params.numQHeads > 0 else {
            return MLXArray.zeros(outShape, dtype: inputs.outputDType)
        }
        guard supportsVectorMetal(inputs: inputs, params: params) else {
            return attendFallback(inputs: inputs, params: params)
        }
        let splits = resolvedVectorSplits(for: params)
        if splits <= 1 {
            return dispatchVectorDirect(inputs: inputs, params: params)
        }
        let partials = vectorSplit(inputs: inputs, params: params, numSplits: splits)
        let groupedRows = (params.numQHeads / params.numKVHeads) * params.qLen
        return combineSplits(
            partials: partials,
            params: params,
            paddedRows: groupedRows,
            gate: inputs.gate,
            sinks: inputs.sinks,
            outputDType: inputs.outputDType
        )
    }

    package static func vectorSplit(
        inputs: UzuSplitKVAttentionInputs,
        params: UzuAttentionParams,
        numSplits: Int
    ) -> UzuSplitKVPartials {
        guard supportsVectorMetal(inputs: inputs, params: params) else {
            return vectorSplitFallback(inputs: inputs, params: params, numSplits: numSplits)
        }
        let gqa = params.numQHeads / params.numKVHeads
        let groupedRows = gqa * params.qLen
        let totalRows = params.numKVHeads * groupedRows
        let queriesPerSG = groupedRows.isMultiple(of: 2) ? 2 : 1
        let groups = (totalRows + 4 * queriesPerSG - 1) / (4 * queriesPerSG)
        let (oStrideH, oStrideQ) = outputStrides(for: params)
        let dummy = makeVectorDummies(inputs: inputs, params: params, oStrideH: oStrideH, oStrideQ: oStrideQ, numSplits: numSplits)
        let partialDType: DType = inputs.outputDType == .float32 ? .float32 : .bfloat16
        let outputs = vectorKernel(
            [
                inputs.qCodes, inputs.qScales, inputs.kCodes, inputs.kScales,
                inputs.vCodes, inputs.vScales, dummy.trie, dummy.gate, dummy.sinks,
                dummy.paramsBuf, dummy.shapesBuf,
            ],
            template: makeVectorTemplate(inputs: inputs, params: params, queries: queriesPerSG, splitKV: true),
            grid: (groups * 128, numSplits, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [
                [numSplits, params.numKVHeads, groupedRows, params.headDim],
                [numSplits, params.numKVHeads, groupedRows],
                [numSplits, params.numKVHeads, groupedRows],
            ],
            outputDTypes: [partialDType, .float32, .float32]
        )
        return UzuSplitKVPartials(values: outputs[0], maxs: outputs[1], sums: outputs[2])
    }
}
