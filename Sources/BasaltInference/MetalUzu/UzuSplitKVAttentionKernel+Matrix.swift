import BasaltCore
import Foundation
import MLX

extension UzuSplitKVAttentionKernel {
    package static func blockScore(
        inputs: UzuBlockScoreInputs,
        config: UzuBlockScoreConfig
    ) -> MLXArray {
        guard config.rowCount > 0, config.candidateBlocks > 0 else {
            return MLXArray.zeros([max(0, config.rowCount), max(0, config.candidateBlocks)], dtype: config.outputDType)
        }
        guard Device.defaultDevice() == .gpu,
              supportedMetalHeadDims.contains(config.headDim),
              supportedDTypes.contains(config.outputDType),
              config.numHeads > 0,
              config.compressionRatio > 0,
              inputs.queryCodes.dtype == .int8,
              inputs.keyCodes.dtype == .int8
        else {
            return blockScoreFallback(inputs: inputs, config: config)
        }
        let shapes = MLXArray([
            UInt32(config.firstRow), UInt32(config.rowCount), UInt32(config.queryRows),
            UInt32(config.prefixTokens), UInt32(config.cachedBlockRow), UInt32(config.candidateBlocks),
            UInt32(config.compressionRatio), UInt32(inputs.keyCodes.dim(0)),
        ])
        let blockGroups = (config.candidateBlocks + 31) / 32
        let rowGroups = (config.rowCount + 7) / 8
        let trieBuf = (inputs.trie ?? MLXArray.zeros([8], dtype: .uint32)).asType(.uint32)
        let outs = blockScoreKernel(
            [inputs.queryCodes, inputs.queryScales, inputs.keyCodes, inputs.keyScales, trieBuf, shapes],
            template: [
                ("T", config.outputDType),
                ("NUM_HEADS", config.numHeads),
                ("HEAD_DIM", config.headDim),
                ("IS_TRIE", config.isTrie && inputs.trie != nil),
            ],
            grid: (blockGroups * 128, rowGroups, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[config.rowCount, config.candidateBlocks]],
            outputDTypes: [config.outputDType]
        )
        return outs[0]
    }

    package static func supportsMatrixMetal(
        inputs: UzuSplitKVAttentionInputs,
        params: UzuAttentionParams
    ) -> Bool {
        guard Device.defaultDevice() == .gpu,
              supportedMetalHeadDims.contains(params.headDim),
              supportedDTypes.contains(inputs.outputDType),
              params.qLen > 0, params.kLen > 0,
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
        if inputs.selectedBlocks != nil {
            let blockRows = matrixBlockRows(headDim: params.headDim)
            let gqa = params.numQHeads / params.numKVHeads
            guard gqa <= blockRows else { return false }
        }
        return true
    }
}

extension UzuSplitKVAttentionKernel {
    package static func attendMatrix(
        inputs: UzuSplitKVAttentionInputs,
        params: UzuAttentionParams,
        compressionRatio: Int = 1
    ) -> MLXArray {
        let outShape = outputShape(for: params)
        guard params.qLen > 0, params.numQHeads > 0 else {
            return MLXArray.zeros(outShape, dtype: inputs.outputDType)
        }
        guard supportsMatrixMetal(inputs: inputs, params: params) else {
            return attendFallback(inputs: inputs, params: params, compressionRatio: compressionRatio)
        }
        let gqa = params.numQHeads / params.numKVHeads
        let blockRows = matrixBlockRows(headDim: params.headDim)
        let isSparse = inputs.selectedBlocks != nil
        let queryTiles = isSparse ? params.qLen : ((gqa * params.qLen + blockRows - 1) / blockRows)
        let paddedRows = isSparse ? (gqa * params.qLen) : (queryTiles * blockRows)
        let splits = resolvedMatrixSplits(params: params, isSparse: isSparse)
        let isSplit = splits > 1
        let outs = dispatchMatrixKernel(
            inputs: inputs, params: params, queryTiles: queryTiles,
            paddedRows: paddedRows, splits: splits, compressionRatio: compressionRatio
        )
        if !isSplit { return outs[0] }
        let partials = UzuSplitKVPartials(values: outs[0], maxs: outs[1], sums: outs[2])
        return combineSplits(
            partials: partials, params: params, paddedRows: paddedRows,
            gate: inputs.gate, sinks: inputs.sinks, outputDType: inputs.outputDType
        )
    }

    private static func dispatchMatrixKernel(
        inputs: UzuSplitKVAttentionInputs,
        params: UzuAttentionParams,
        queryTiles: Int,
        paddedRows: Int,
        splits: Int,
        compressionRatio: Int
    ) -> [MLXArray] {
        let isSparse = inputs.selectedBlocks != nil
        let isSplit = splits > 1
        let gqa = params.numQHeads / params.numKVHeads
        let (oStrideH, oStrideQ) = outputStrides(for: params)
        let gateStride = params.gateRowStride ?? (params.numQHeads * params.headDim)
        let splitDType: DType = inputs.outputDType == .float32 ? .float32 : .bfloat16
        let outDType = isSplit ? splitDType : inputs.outputDType
        let dummyT = MLXArray.zeros([8], dtype: outDType)
        let shapes = MLXArray([
            UInt32(params.qLen), UInt32(params.kLen), UInt32(params.qOffset), UInt32(gqa),
            UInt32(queryTiles), UInt32(splits), UInt32(paddedRows), UInt32(oStrideH),
            UInt32(oStrideQ), UInt32(params.ringOffset ?? 0), UInt32(params.slidingWindowSize ?? 0),
            UInt32(gateStride), UInt32(inputs.blocksPerQuery), UInt32(max(1, compressionRatio)),
            0, 0,
        ])
        let selBuf = (inputs.selectedBlocks ?? MLXArray.zeros([8], dtype: .int32)).asType(.int32)
        let trieBuf = (inputs.trie ?? MLXArray.zeros([8], dtype: .uint32)).asType(.uint32)
        return matrixKernel(
            [
                inputs.qCodes, inputs.qScales, inputs.kCodes, inputs.kScales,
                inputs.vCodes, inputs.vScales, selBuf, trieBuf,
                (!isSplit ? inputs.gate : nil) ?? dummyT, (!isSplit ? inputs.sinks : nil) ?? dummyT,
                MLXArray([params.scale, 0, 0, 0, 0, 0, 0, 0]), shapes,
            ],
            template: makeMatrixTemplate(inputs: inputs, params: params, isSparse: isSparse, isSplit: isSplit),
            grid: (queryTiles * splits * 128, params.numKVHeads, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [
                isSplit ? [splits, params.numKVHeads, paddedRows, params.headDim] : outputShape(for: params),
                isSplit ? [splits, params.numKVHeads, paddedRows] : [1],
                isSplit ? [splits, params.numKVHeads, paddedRows] : [1],
            ],
            outputDTypes: [outDType, .float32, .float32]
        )
    }

    private static func makeMatrixTemplate(
        inputs: UzuSplitKVAttentionInputs,
        params: UzuAttentionParams,
        isSparse: Bool,
        isSplit: Bool
    ) -> [(String, any KernelTemplateArg)] {
        let splitDType: DType = inputs.outputDType == .float32 ? .float32 : .bfloat16
        return [
            ("T", isSplit ? splitDType : inputs.outputDType),
            ("HEAD_DIM", params.headDim),
            ("NUM_KV_HEADS", params.numKVHeads),
            ("IS_SPARSE", isSparse),
            ("IS_SPLIT", isSplit),
            ("IS_CAUSAL", params.isCausal),
            ("IS_RING", params.ringOffset != nil),
            ("IS_SLIDING", params.slidingWindowSize != nil),
            ("IS_TRIE", inputs.trie != nil),
            ("HAS_GATE", !isSplit && inputs.gate != nil),
            ("HAS_SINKS", !isSplit && inputs.sinks != nil),
            ("HAS_BLOCK_TOKEN_ROWS", inputs.hasBlockTokenRows),
        ]
    }

    package static func attend(
        inputs: UzuSplitKVAttentionInputs,
        params: UzuAttentionParams,
        compressionRatio: Int = 1
    ) -> MLXArray {
        let gqa = params.numKVHeads > 0 ? (params.numQHeads / params.numKVHeads) : 1
        let groupedRows = gqa * params.qLen
        let useMatrix = inputs.selectedBlocks != nil || (params.kLen > UzuKVLayoutShape.tileKeys && groupedRows > 4)
        return useMatrix
            ? attendMatrix(inputs: inputs, params: params, compressionRatio: compressionRatio)
            : attendVector(inputs: inputs, params: params)
    }

    private static func matrixBlockRows(headDim: Int) -> Int {
        headDim >= 512 ? 8 : (headDim >= 256 ? 16 : 32)
    }

    private static func resolvedMatrixSplits(params: UzuAttentionParams, isSparse: Bool) -> Int {
        if let explicit = params.numSplits, explicit >= 1 { return explicit }
        if isSparse || params.kLen <= UzuKVLayoutShape.tileKeys { return 1 }
        return min(max(1, (params.kLen + 31) / 32), 4)
    }
}
