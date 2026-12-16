import BasaltCore
import Foundation
import MLX

extension UzuAttentionPrepareKernel {
    package static func scatterCopy(
        cache: UzuKVCacheBuffers,
        copies: [UzuKVCacheCopy],
        layout: UzuKVLayoutShape,
        tokenCapacity: Int
    ) -> UzuKVCacheBuffers {
        guard !copies.isEmpty else { return cache }
        let keysOnly = cache.vCodes == nil || cache.vScales == nil
        guard Device.defaultDevice() == .gpu, layout.headDim > 0, layout.numKVHeads > 0 else {
            return scatterCopyFallback(cache: cache, copies: copies, layout: layout, tokenCapacity: tokenCapacity)
        }
        let blockSlots = UzuKVLayoutShape.blockCount(forTokens: tokenCapacity) * UzuKVLayoutShape.tileKeys
        var slotSources = Array(0 ..< UInt32(blockSlots))
        for copy in copies where Int(copy.destination) < blockSlots && Int(copy.source) < blockSlots {
            slotSources[Int(copy.destination)] = copy.source
        }
        let shapes = MLXArray([
            UInt32(layout.headDim), UInt32(layout.numKVHeads),
            UInt32(blockSlots), layout.layout.rawValue,
            0, 0, 0, 0,
        ])
        let dummyV = MLXArray.full([8], values: MLXArray(UInt8(128)))
        let dummyVS = MLXArray.ones([8], dtype: .bfloat16)
        let elemsPerSlot = layout.numKVHeads * layout.headDim
        let outs = kvCacheUpdateKernel(
            [
                cache.kCodes, cache.vCodes ?? dummyV, cache.kScales, cache.vScales ?? dummyVS,
                MLXArray(slotSources), shapes,
            ],
            template: [("KEYS_ONLY", keysOnly)],
            grid: (elemsPerSlot, blockSlots, 1),
            threadGroup: (min(256, elemsPerSlot), 1, 1),
            outputShapes: [
                cache.kCodes.shape,
                cache.vCodes?.shape ?? [1],
                cache.kScales.shape,
                cache.vScales?.shape ?? [1],
            ],
            outputDTypes: [.int8, .uint8, .bfloat16, .bfloat16]
        )
        return UzuKVCacheBuffers(
            kCodes: outs[0],
            vCodes: keysOnly ? nil : outs[1],
            kScales: outs[2],
            vScales: keysOnly ? nil : outs[3]
        )
    }

    package static func appendPrepared(
        cache: UzuKVCacheBuffers,
        prepared: UzuAttentionPreparedOutputs,
        tokenOffset: Int,
        suffixLength: Int,
        layout: UzuKVLayoutShape
    ) -> UzuKVCacheBuffers {
        let keysOnly = cache.vCodes == nil || cache.vScales == nil
        let inSlots = cache.kCodes.dim(0) * UzuKVLayoutShape.tileKeys
        let requiredSlots = UzuKVLayoutShape.blockCount(forTokens: max(inSlots, tokenOffset + suffixLength))
            * UzuKVLayoutShape.tileKeys
        guard Device.defaultDevice() == .gpu, layout.headDim > 0, layout.numKVHeads > 0 else {
            return appendPreparedFallback(
                cache: cache, prepared: prepared, tokenOffset: tokenOffset, suffixLength: suffixLength, layout: layout
            )
        }
        let outCodeShape = layout.codesShape(tokenCapacity: requiredSlots)
        let outScaleShape = layout.scalesShape(tokenCapacity: requiredSlots)
        let shapes = MLXArray([
            UInt32(layout.headDim), UInt32(layout.numKVHeads),
            UInt32(requiredSlots), layout.layout.rawValue,
            UInt32(tokenOffset), UInt32(suffixLength),
            UInt32(inSlots), layout.layout.rawValue,
        ])
        let dummyV = MLXArray.full([8], values: MLXArray(UInt8(128)))
        let dummyVS = MLXArray.ones([8], dtype: .bfloat16)
        let elemsPerSlot = layout.numKVHeads * layout.headDim
        let outs = kvCacheAppendKernel(
            [
                cache.kCodes, cache.vCodes ?? dummyV, cache.kScales, cache.vScales ?? dummyVS,
                prepared.kCodes, keysOnly ? dummyV : prepared.vCodes, prepared.kScales, keysOnly ? dummyVS : prepared.vScales,
                shapes,
            ],
            template: [("KEYS_ONLY", keysOnly)],
            grid: (elemsPerSlot, requiredSlots, 1),
            threadGroup: (min(256, elemsPerSlot), 1, 1),
            outputShapes: [outCodeShape, keysOnly ? [1] : outCodeShape, outScaleShape, keysOnly ? [1] : outScaleShape],
            outputDTypes: [.int8, .uint8, .bfloat16, .bfloat16]
        )
        return UzuKVCacheBuffers(
            kCodes: outs[0],
            vCodes: keysOnly ? nil : outs[1],
            kScales: outs[2],
            vScales: keysOnly ? nil : outs[3]
        )
    }

    package static func updateIndexerCache(
        state: UzuIndexerCacheState,
        acceptedIndices: MLXArray,
        config: UzuIndexerCacheUpdateConfig
    ) -> UzuIndexerCacheState {
        let acceptedCount = acceptedIndices.dim(0)
        guard acceptedCount > 0, config.compressionRatio > 0 else { return state }
        guard Device.defaultDevice() == .gpu, config.headDim > 0 else {
            return updateIndexerCacheFallback(state: state, acceptedIndices: acceptedIndices, config: config)
        }
        let totalBlockRows = state.blockCodes.dim(0)
        let unpooledRows = state.unpooledKeys.dim(0)
        let indicesU32 = acceptedIndices.asType(.uint32)
        let blockShapes = MLXArray([
            UInt32(config.headDim), UInt32(totalBlockRows), UInt32(acceptedCount),
            UInt32(config.prefixTokens), UInt32(config.cachedBlockRow), UInt32(config.compressionRatio),
            0, 0,
        ])
        let blockOuts = indexerBlockUpdateKernel(
            [state.blockCodes, state.blockScales, indicesU32, blockShapes],
            template: [],
            grid: (config.headDim, totalBlockRows, 1),
            threadGroup: (min(256, config.headDim), 1, 1),
            outputShapes: [state.blockCodes.shape, state.blockScales.shape],
            outputDTypes: [.int8, .bfloat16]
        )
        let hasRope = state.unpooledRoPECoordinates != nil
        let ropeIn = (state.unpooledRoPECoordinates ?? MLXArray.zeros([8], dtype: .uint32)).asType(.uint32)
        let unpooledOuts = indexerUnpooledUpdateKernel(
            [state.unpooledKeys, ropeIn, indicesU32, blockShapes],
            template: [("HAS_ROPE_COORDS", hasRope)],
            grid: (config.headDim, unpooledRows, 1),
            threadGroup: (min(256, config.headDim), 1, 1),
            outputShapes: [state.unpooledKeys.shape, hasRope ? ropeIn.shape : [1]],
            outputDTypes: [state.unpooledKeys.dtype, .uint32]
        )
        return UzuIndexerCacheState(
            blockCodes: blockOuts[0],
            blockScales: blockOuts[1],
            unpooledKeys: unpooledOuts[0],
            unpooledRoPECoordinates: hasRope ? unpooledOuts[1] : nil
        )
    }
}
