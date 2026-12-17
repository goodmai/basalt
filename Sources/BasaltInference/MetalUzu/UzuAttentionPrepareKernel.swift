import BasaltCore
import Foundation
import MLX

package struct UzuQKVNormBundle: Sendable, Equatable {
    package var query: UzuQKVNormSpec
    package var key: UzuQKVNormSpec
    package var value: UzuQKVNormSpec

    package init(
        query: UzuQKVNormSpec = UzuQKVNormSpec(),
        key: UzuQKVNormSpec = UzuQKVNormSpec(),
        value: UzuQKVNormSpec = UzuQKVNormSpec()
    ) {
        self.query = query
        self.key = key
        self.value = value
    }
}

package struct UzuKeyPoolingConfig: Sendable, Equatable {
    package var poolKeys: Bool
    package var compressionRatio: Int
    package var prefixTokens: Int

    package init(poolKeys: Bool = false, compressionRatio: Int = 1, prefixTokens: Int = 0) {
        self.poolKeys = poolKeys
        self.compressionRatio = compressionRatio
        self.prefixTokens = prefixTokens
    }
}

package struct UzuAttentionPrepareConfig: Sendable, Equatable {
    package var numQHeads: Int
    package var numKVHeads: Int
    package var headDim: Int
    package var kvTokenOffset: Int
    package var queryRows: Int?
    package var layout: UzuKVLayout
    package var appendKV: Bool
    package var hasQueries: Bool
    package var qNorm: UzuQKVNormSpec
    package var kNorm: UzuQKVNormSpec
    package var vNorm: UzuQKVNormSpec
    package var rope: UzuRoPEConfig
    package var poolKeys: Bool
    package var compressionRatio: Int
    package var prefixTokens: Int

    package init(
        numQHeads: Int,
        numKVHeads: Int,
        headDim: Int,
        layout: UzuKVLayout = .rowMajor,
        norms: UzuQKVNormBundle = UzuQKVNormBundle(),
        rope: UzuRoPEConfig = UzuRoPEConfig()
    ) {
        self.numQHeads = numQHeads
        self.numKVHeads = numKVHeads
        self.headDim = headDim
        self.kvTokenOffset = 0
        self.queryRows = nil
        self.layout = layout
        self.appendKV = true
        self.hasQueries = true
        self.qNorm = norms.query
        self.kNorm = norms.key
        self.vNorm = norms.value
        self.rope = rope
        self.poolKeys = false
        self.compressionRatio = 1
        self.prefixTokens = 0
    }
}

package struct UzuQKVNormScales {
    package var query: MLXArray?
    package var key: MLXArray?
    package var value: MLXArray?

    package init(query: MLXArray? = nil, key: MLXArray? = nil, value: MLXArray? = nil) {
        self.query = query
        self.key = key
        self.value = value
    }
}

package struct UzuAttentionPrepareExtras {
    package var trie: MLXArray?
    package var blockTokenRows: MLXArray?
    package var existingRawKeys: MLXArray?
    package var existingRawRoPECoordinates: MLXArray?

    package init(
        trie: MLXArray? = nil,
        blockTokenRows: MLXArray? = nil,
        existingRawKeys: MLXArray? = nil,
        existingRawRoPECoordinates: MLXArray? = nil
    ) {
        self.trie = trie
        self.blockTokenRows = blockTokenRows
        self.existingRawKeys = existingRawKeys
        self.existingRawRoPECoordinates = existingRawRoPECoordinates
    }
}

package struct UzuAttentionPrepareInputs {
    package var qkv: MLXArray
    package var queryNormScales: MLXArray?
    package var keyNormScales: MLXArray?
    package var valueNormScales: MLXArray?
    package var ropeInverseFrequencies: MLXArray?
    package var trie: MLXArray?
    package var blockTokenRows: MLXArray?
    package var existingRawKeys: MLXArray?
    package var existingRawRoPECoordinates: MLXArray?

    package init(
        qkv: MLXArray,
        normScales: UzuQKVNormScales = UzuQKVNormScales(),
        ropeInverseFrequencies: MLXArray? = nil,
        extras: UzuAttentionPrepareExtras = UzuAttentionPrepareExtras()
    ) {
        self.qkv = qkv
        self.queryNormScales = normScales.query
        self.keyNormScales = normScales.key
        self.valueNormScales = normScales.value
        self.ropeInverseFrequencies = ropeInverseFrequencies
        self.trie = extras.trie
        self.blockTokenRows = extras.blockTokenRows
        self.existingRawKeys = extras.existingRawKeys
        self.existingRawRoPECoordinates = extras.existingRawRoPECoordinates
    }
}

package struct UzuAttentionPreparedOutputs {
    package var qCodes: MLXArray
    package var qScales: MLXArray
    package var kCodes: MLXArray
    package var kScales: MLXArray
    package var vCodes: MLXArray
    package var vScales: MLXArray
    package var rawKeys: MLXArray?
    package var rawRoPECoordinates: MLXArray?
}

package struct UzuKVCacheBuffers {
    package var kCodes: MLXArray
    package var vCodes: MLXArray?
    package var kScales: MLXArray
    package var vScales: MLXArray?

    package init(kCodes: MLXArray, vCodes: MLXArray? = nil, kScales: MLXArray, vScales: MLXArray? = nil) {
        self.kCodes = kCodes
        self.vCodes = vCodes
        self.kScales = kScales
        self.vScales = vScales
    }
}

package struct UzuKVCacheCopy: Sendable, Equatable {
    package var source: UInt32
    package var destination: UInt32

    package init(source: UInt32, destination: UInt32) {
        self.source = source
        self.destination = destination
    }
}

package struct UzuIndexerCacheState {
    package var blockCodes: MLXArray
    package var blockScales: MLXArray
    package var unpooledKeys: MLXArray
    package var unpooledRoPECoordinates: MLXArray?

    package init(
        blockCodes: MLXArray,
        blockScales: MLXArray,
        unpooledKeys: MLXArray,
        unpooledRoPECoordinates: MLXArray? = nil
    ) {
        self.blockCodes = blockCodes
        self.blockScales = blockScales
        self.unpooledKeys = unpooledKeys
        self.unpooledRoPECoordinates = unpooledRoPECoordinates
    }
}

package struct UzuIndexerCacheUpdateConfig: Sendable, Equatable {
    package var prefixTokens: Int
    package var cachedBlockRow: Int
    package var headDim: Int
    package var compressionRatio: Int

    package init(prefixTokens: Int, cachedBlockRow: Int, headDim: Int, compressionRatio: Int) {
        self.prefixTokens = prefixTokens
        self.cachedBlockRow = cachedBlockRow
        self.headDim = headDim
        self.compressionRatio = compressionRatio
    }
}

package enum UzuAttentionPrepareKernel {
    package static let supportedMetalHeadDims: Set<Int> = [32, 64, 128, 256, 512]
    package static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]

    package static func supportsMetal(inputs: UzuAttentionPrepareInputs, config: UzuAttentionPrepareConfig) -> Bool {
        guard Device.defaultDevice() == .gpu,
              inputs.qkv.ndim == 2,
              inputs.qkv.dim(0) > 0,
              supportedDTypes.contains(inputs.qkv.dtype),
              supportedMetalHeadDims.contains(config.headDim),
              config.numKVHeads > 0,
              config.numQHeads >= config.numKVHeads,
              config.numQHeads.isMultiple(of: config.numKVHeads)
        else {
            return false
        }
        let kvFactor = config.poolKeys ? 1 : 2
        let minStride = (config.numQHeads + kvFactor * config.numKVHeads) * config.headDim
        guard inputs.qkv.dim(1) >= minStride else { return false }
        if config.poolKeys {
            guard config.compressionRatio >= 1, config.numKVHeads == 1, inputs.blockTokenRows != nil else {
                return false
            }
        }
        return true
    }

    package static func prepare(
        inputs: UzuAttentionPrepareInputs,
        config: UzuAttentionPrepareConfig
    ) -> UzuAttentionPreparedOutputs {
        if config.kvTokenOffset > 0 {
            var zeroConfig = config
            zeroConfig.kvTokenOffset = 0
            let suffix = prepare(inputs: inputs, config: zeroConfig)
            let suffixLen = inputs.qkv.dim(0)
            let totalTokens = config.kvTokenOffset + suffixLen
            let layoutShape = UzuKVLayoutShape(
                headDim: config.headDim, numKVHeads: config.numKVHeads, layout: config.layout
            )
            let emptyCache = emptyKVCache(tokenCapacity: totalTokens, layout: layoutShape, keysOnly: config.poolKeys)
            let appended = appendPrepared(
                cache: emptyCache, prepared: suffix, tokenOffset: config.kvTokenOffset,
                suffixLength: suffixLen, layout: layoutShape
            )
            return UzuAttentionPreparedOutputs(
                qCodes: suffix.qCodes, qScales: suffix.qScales,
                kCodes: appended.kCodes, kScales: appended.kScales,
                vCodes: appended.vCodes ?? suffix.vCodes, vScales: appended.vScales ?? suffix.vScales,
                rawKeys: suffix.rawKeys, rawRoPECoordinates: suffix.rawRoPECoordinates
            )
        }
        guard supportsMetal(inputs: inputs, config: config) else {
            return prepareFallback(inputs: inputs, config: config)
        }
        return config.poolKeys
            ? dispatchPreparePooled(inputs: inputs, config: config)
            : dispatchPrepareStandard(inputs: inputs, config: config)
    }

    package static func emptyKVCache(
        tokenCapacity: Int,
        layout: UzuKVLayoutShape,
        keysOnly: Bool = false
    ) -> UzuKVCacheBuffers {
        let kCodes = MLXArray.zeros(layout.codesShape(tokenCapacity: tokenCapacity), dtype: .int8)
        let kScales = MLXArray.ones(layout.scalesShape(tokenCapacity: tokenCapacity), dtype: .bfloat16)
        if keysOnly {
            return UzuKVCacheBuffers(kCodes: kCodes, vCodes: nil, kScales: kScales, vScales: nil)
        }
        let vCodes = MLXArray.full(layout.codesShape(tokenCapacity: tokenCapacity), values: MLXArray(UInt8(128)))
        let vScales = MLXArray.ones(layout.scalesShape(tokenCapacity: tokenCapacity), dtype: .bfloat16)
        return UzuKVCacheBuffers(kCodes: kCodes, vCodes: vCodes, kScales: kScales, vScales: vScales)
    }
}
