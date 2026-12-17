import BasaltCore
import Foundation
import MLX

struct UzuVectorDispatchArrays {
    let trie: MLXArray
    let gate: MLXArray
    let sinks: MLXArray
    let paramsBuf: MLXArray
    let shapesBuf: MLXArray
}

extension UzuSplitKVAttentionKernel {
    static func dispatchVectorDirect(
        inputs: UzuSplitKVAttentionInputs,
        params: UzuAttentionParams
    ) -> MLXArray {
        let gqa = params.numQHeads / params.numKVHeads
        let groupedRows = gqa * params.qLen
        let totalRows = params.numKVHeads * groupedRows
        let groups = (totalRows + 3) / 4
        let (oStrideH, oStrideQ) = outputStrides(for: params)
        let dummy = makeVectorDummies(
            inputs: inputs, params: params, oStrideH: oStrideH, oStrideQ: oStrideQ, numSplits: 1
        )
        let outputs = vectorKernel(
            [
                inputs.qCodes, inputs.qScales, inputs.kCodes, inputs.kScales,
                inputs.vCodes, inputs.vScales, dummy.trie, dummy.gate, dummy.sinks,
                dummy.paramsBuf, dummy.shapesBuf,
            ],
            template: makeVectorTemplate(inputs: inputs, params: params, queries: 1, splitKV: false),
            grid: (groups * 128, 1, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [outputShape(for: params), [1], [1]],
            outputDTypes: [inputs.outputDType, .float32, .float32]
        )
        return outputs[0]
    }

    package static func combineSplits(
        partials: UzuSplitKVPartials,
        params: UzuAttentionParams,
        paddedRows: Int,
        gate: MLXArray? = nil,
        sinks: MLXArray? = nil,
        outputDType: DType = .bfloat16
    ) -> MLXArray {
        guard Device.defaultDevice() == .gpu,
              supportedMetalHeadDims.contains(params.headDim),
              supportedDTypes.contains(outputDType),
              params.qLen > 0, params.numQHeads > 0, params.numKVHeads > 0
        else {
            return combineSplitsFallback(
                partials: partials, params: params, paddedRows: paddedRows,
                gate: gate, sinks: sinks, outputDType: outputDType
            )
        }
        let gqa = params.numQHeads / params.numKVHeads
        let groupedRows = gqa * params.qLen
        let numSplits = partials.values.dim(0)
        let (oStrideH, oStrideQ) = outputStrides(for: params)
        let gateStride = params.gateRowStride ?? (params.numQHeads * params.headDim)
        let shapes = MLXArray([
            UInt32(groupedRows), UInt32(paddedRows), UInt32(params.numKVHeads), UInt32(numSplits),
            UInt32(gqa), UInt32(params.qLen), UInt32(oStrideH), UInt32(oStrideQ),
            UInt32(gateStride), 0, 0, 0,
        ])
        let dummyT = MLXArray.zeros([8], dtype: outputDType)
        let outs = matrixCombineKernel(
            [
                partials.values, partials.maxs, partials.sums,
                gate ?? dummyT, sinks ?? dummyT, MLXArray([params.scale, 0, 0, 0, 0, 0, 0, 0]), shapes,
            ],
            template: [
                ("T", outputDType),
                ("HEAD_DIM", params.headDim),
                ("HAS_GATE", gate != nil),
                ("HAS_SINKS", sinks != nil),
            ],
            grid: (groupedRows * params.headDim, params.numKVHeads, 1),
            threadGroup: (params.headDim, 1, 1),
            outputShapes: [outputShape(for: params)],
            outputDTypes: [outputDType]
        )
        return outs[0]
    }
}

extension UzuSplitKVAttentionKernel {
    package static func applyRotatedOutput(
        inputs: UzuRotatedOutputInputs,
        params: UzuAttentionParams,
        outputDType: DType = .bfloat16
    ) -> MLXArray {
        guard Device.defaultDevice() == .gpu,
              supportedMetalHeadDims.contains(params.headDim),
              supportedDTypes.contains(outputDType),
              params.qLen > 0, params.numQHeads > 0, params.numKVHeads > 0
        else {
            return applyRotatedOutputFallback(inputs: inputs, params: params, outputDType: outputDType)
        }
        let gqa = params.numQHeads / params.numKVHeads
        let groupedRows = gqa * params.qLen
        let (oStrideH, oStrideQ) = outputStrides(for: params)
        let gateStride = params.gateRowStride ?? (params.numQHeads * params.headDim)
        let shapes = MLXArray([
            UInt32(groupedRows), UInt32(params.numKVHeads), UInt32(gqa), UInt32(params.qLen),
            UInt32(oStrideH), UInt32(oStrideQ), UInt32(gateStride), 0,
        ])
        let dummyT = MLXArray.zeros([8], dtype: outputDType)
        let outs = rotatedOutputKernel(
            [
                inputs.rotatedValues, inputs.rowMaxs, inputs.denominators,
                inputs.gate ?? dummyT, inputs.sinks ?? dummyT,
                MLXArray([params.scale, 0, 0, 0, 0, 0, 0, 0]), shapes,
            ],
            template: [
                ("T", outputDType),
                ("HEAD_DIM", params.headDim),
                ("HAS_GATE", inputs.gate != nil),
                ("HAS_SINKS", inputs.sinks != nil),
            ],
            grid: (groupedRows * 32, params.numKVHeads, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [outputShape(for: params)],
            outputDTypes: [outputDType]
        )
        return outs[0]
    }

    static func makeVectorDummies(
        inputs: UzuSplitKVAttentionInputs,
        params: UzuAttentionParams,
        oStrideH: Int,
        oStrideQ: Int,
        numSplits: Int
    ) -> UzuVectorDispatchArrays {
        let gqa = params.numQHeads / params.numKVHeads
        let totalRows = params.numKVHeads * gqa * params.qLen
        let gateStride = params.gateRowStride ?? (params.numQHeads * params.headDim)
        let dummyT = MLXArray.zeros([8], dtype: inputs.outputDType)
        let shapesBuf = MLXArray([
            UInt32(params.qLen), UInt32(params.kLen), UInt32(params.qOffset),
            UInt32(gqa), UInt32(totalRows), UInt32(numSplits),
            UInt32(oStrideH), UInt32(oStrideQ),
            UInt32(params.ringOffset ?? 0), UInt32(params.slidingWindowSize ?? 0),
            UInt32(gateStride), 0,
        ])
        return UzuVectorDispatchArrays(
            trie: (inputs.trie ?? MLXArray.zeros([8], dtype: .uint32)).asType(.uint32),
            gate: inputs.gate ?? dummyT,
            sinks: inputs.sinks ?? dummyT,
            paramsBuf: MLXArray([params.scale, 0, 0, 0, 0, 0, 0, 0]),
            shapesBuf: shapesBuf
        )
    }

    static func makeVectorTemplate(
        inputs: UzuSplitKVAttentionInputs,
        params: UzuAttentionParams,
        queries: Int,
        splitKV: Bool
    ) -> [(String, any KernelTemplateArg)] {
        let splitDType: DType = inputs.outputDType == .float32 ? .float32 : .bfloat16
        return [
            ("T", splitKV ? splitDType : inputs.outputDType),
            ("HEAD_DIM", params.headDim),
            ("QUERIES", queries),
            ("SPLIT_KV", splitKV),
            ("NUM_KV_HEADS", params.numKVHeads),
            ("IS_CAUSAL", params.isCausal),
            ("IS_RING", params.ringOffset != nil),
            ("IS_SLIDING", params.slidingWindowSize != nil),
            ("IS_TRIE", inputs.trie != nil),
            ("HAS_GATE", !splitKV && inputs.gate != nil),
            ("HAS_SINKS", !splitKV && inputs.sinks != nil),
        ]
    }
}
