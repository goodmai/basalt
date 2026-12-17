import BasaltCore
import Foundation
import MLX

private struct PrepareKernelArrays {
    let invFreqs: MLXArray
    let qScales: MLXArray
    let kScales: MLXArray
    let vScales: MLXArray
    let trie: MLXArray
    let ropeGrid: MLXArray
    let normParams: MLXArray
    let shapes: MLXArray
}

extension UzuAttentionPrepareKernel {
    static func dispatchPrepareStandard(
        inputs: UzuAttentionPrepareInputs,
        config: UzuAttentionPrepareConfig
    ) -> UzuAttentionPreparedOutputs {
        let suffixLen = inputs.qkv.dim(0)
        let gqaFactor = config.numQHeads / config.numKVHeads
        let queryRows = config.queryRows ?? (gqaFactor * suffixLen)
        let layoutShape = UzuKVLayoutShape(
            headDim: config.headDim, numKVHeads: config.numKVHeads, layout: config.layout
        )
        let headSlots = config.numQHeads + 2 * config.numKVHeads
        let arrays = makePrepareArrays(inputs: inputs, config: config, queryRows: queryRows)
        let qCodesShape = [config.numKVHeads, queryRows, config.headDim]
        let qScalesShape = [config.numKVHeads, queryRows]
        let kCodesShape = layoutShape.codesShape(tokenCapacity: suffixLen)
        let kScalesShape = layoutShape.scalesShape(tokenCapacity: suffixLen)
        let outputs = prepareKernel(
            [
                inputs.qkv, arrays.invFreqs, arrays.qScales, arrays.kScales, arrays.vScales,
                arrays.trie, arrays.ropeGrid, arrays.normParams, arrays.shapes,
            ],
            template: makePrepareTemplate(inputs: inputs, config: config, hasVScales: inputs.valueNormScales != nil),
            grid: (suffixLen * 32, headSlots, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [qCodesShape, qScalesShape, kCodesShape, kScalesShape, kCodesShape, kScalesShape],
            outputDTypes: [.int8, .bfloat16, .int8, .bfloat16, .uint8, .bfloat16]
        )
        return UzuAttentionPreparedOutputs(
            qCodes: outputs[0], qScales: outputs[1],
            kCodes: outputs[2], kScales: outputs[3],
            vCodes: outputs[4], vScales: outputs[5]
        )
    }

    static func dispatchPreparePooled(
        inputs: UzuAttentionPrepareInputs,
        config: UzuAttentionPrepareConfig
    ) -> UzuAttentionPreparedOutputs {
        let suffixLen = inputs.qkv.dim(0)
        let gqaFactor = config.numQHeads / config.numKVHeads
        let queryRows = config.queryRows ?? (gqaFactor * suffixLen)
        let layoutShape = UzuKVLayoutShape(
            headDim: config.headDim, numKVHeads: config.numKVHeads, layout: config.layout
        )
        let headSlots = config.numQHeads + config.numKVHeads
        let arrays = makePrepareArrays(inputs: inputs, config: config, queryRows: queryRows)
        let tailRows = max(0, config.compressionRatio - 1)
        let rawRows = tailRows + suffixLen
        let rawKeysIn = inputs.existingRawKeys ?? MLXArray.zeros([max(1, tailRows), config.headDim], dtype: inputs.qkv.dtype)
        let rawRopeIn = inputs.existingRawRoPECoordinates ?? MLXArray.zeros([max(1, tailRows), 3], dtype: .uint32)
        let ratio = max(1, config.compressionRatio)
        let defaultRows: MLXArray = {
            var vals: [Int32] = []
            vals.reserveCapacity(suffixLen * ratio)
            for t in 0 ..< suffixLen {
                let end = config.prefixTokens + t
                for off in stride(from: ratio - 1, through: 0, by: -1) {
                    vals.append(Int32(end - off))
                }
            }
            return MLXArray(vals, [suffixLen, ratio])
        }()
        let blockRows = (inputs.blockTokenRows ?? defaultRows).asType(.int32)
        let qCodesShape = [config.numKVHeads, queryRows, config.headDim]
        let qScalesShape = [config.numKVHeads, queryRows]
        let kCodesShape = layoutShape.codesShape(tokenCapacity: suffixLen)
        let kScalesShape = layoutShape.scalesShape(tokenCapacity: suffixLen)
        let outputs = preparePooledKernel(
            [
                inputs.qkv, arrays.invFreqs, arrays.qScales, arrays.kScales,
                blockRows, rawKeysIn, rawRopeIn, arrays.trie, arrays.ropeGrid, arrays.normParams, arrays.shapes,
            ],
            template: makePrepareTemplate(inputs: inputs, config: config, hasVScales: false),
            grid: (suffixLen * 32, headSlots, 1),
            threadGroup: (32, 1, 1),
            outputShapes: [qCodesShape, qScalesShape, kCodesShape, kScalesShape, [rawRows, config.headDim], [rawRows, 3]],
            outputDTypes: [.int8, .bfloat16, .int8, .bfloat16, inputs.qkv.dtype, .uint32]
        )
        return UzuAttentionPreparedOutputs(
            qCodes: outputs[0], qScales: outputs[1],
            kCodes: outputs[2], kScales: outputs[3],
            vCodes: MLXArray.full([1], values: MLXArray(UInt8(128))),
            vScales: MLXArray.ones([1], dtype: .bfloat16),
            rawKeys: outputs[4], rawRoPECoordinates: outputs[5]
        )
    }

    private static func makePrepareArrays(
        inputs: UzuAttentionPrepareInputs,
        config: UzuAttentionPrepareConfig,
        queryRows: Int
    ) -> PrepareKernelArrays {
        let dummyF32 = MLXArray.zeros([8], dtype: .float32)
        let grid = config.rope.grid ?? UzuRoPEGridParams()
        let ropeGrid = MLXArray([
            UInt32(grid.firstCell), UInt32(grid.gridWidth), UInt32(grid.gridHeight),
            UInt32(grid.heightPairs), UInt32(grid.widthPairs), UInt32(grid.mergeSize), 0, 0,
        ])
        let normParams = MLXArray([
            Float(config.qNorm.op.rawValue), Float(config.kNorm.op.rawValue), Float(config.vNorm.op.rawValue),
            Float(config.qNorm.fullLayer ? 1 : 0), Float(config.kNorm.fullLayer ? 1 : 0), Float(config.vNorm.fullLayer ? 1 : 0),
            config.qNorm.epsilon, config.kNorm.epsilon, config.vNorm.epsilon,
            config.qNorm.scaleOffset, config.kNorm.scaleOffset, config.vNorm.scaleOffset,
            config.qNorm.clipThreshold, config.kNorm.clipThreshold, config.vNorm.clipThreshold,
            config.rope.scale,
        ])
        let shapes = MLXArray([
            UInt32(config.numQHeads), UInt32(config.rope.ropeDim), UInt32(config.rope.positionOffset),
            UInt32(config.kvTokenOffset), UInt32(inputs.qkv.dim(1)), UInt32(inputs.qkv.dim(0)),
            UInt32(queryRows), UInt32(config.prefixTokens),
        ])
        return PrepareKernelArrays(
            invFreqs: (inputs.ropeInverseFrequencies ?? dummyF32).asType(.float32),
            qScales: (inputs.queryNormScales ?? dummyF32).asType(.float32),
            kScales: (inputs.keyNormScales ?? dummyF32).asType(.float32),
            vScales: (inputs.valueNormScales ?? dummyF32).asType(.float32),
            trie: (inputs.trie ?? MLXArray.zeros([8], dtype: .uint32)).asType(.uint32),
            ropeGrid: ropeGrid,
            normParams: normParams,
            shapes: shapes
        )
    }

    private static func makePrepareTemplate(
        inputs: UzuAttentionPrepareInputs,
        config: UzuAttentionPrepareConfig,
        hasVScales: Bool
    ) -> [(String, any KernelTemplateArg)] {
        var args: [(String, any KernelTemplateArg)] = [
            ("T", inputs.qkv.dtype),
            ("HEAD_DIM", config.headDim),
            ("ROPE_KIND", Int(config.rope.kind.rawValue)),
            ("NUM_KV_HEADS", config.numKVHeads),
            ("LAYOUT", Int(config.layout.rawValue)),
            ("APPEND_KV", config.appendKV),
            ("HAS_QUERIES", config.hasQueries),
            ("HAS_Q_SCALES", inputs.queryNormScales != nil),
            ("HAS_K_SCALES", inputs.keyNormScales != nil),
            ("HAS_TRIE", inputs.trie != nil),
        ]
        if config.poolKeys {
            args.append(("COMPRESSION_RATIO", config.compressionRatio))
        } else {
            args.append(("HAS_V_SCALES", hasVScales))
        }
        return args
    }
}
