import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

extension LastKVModel: LLMModel {
    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        if let selectiveRetentionConfig {
            return try LastKVRetentionCacheFactory.makeCaches(
                for: self,
                config: selectiveRetentionConfig,
                parameters: parameters
            )
        }
        return try newStockCache(parameters: parameters)
    }

    func newStockCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        guard try attentionCacheKind(parameters: parameters) == .attention(maxSize: nil) else {
            throw BasaltError.invalidRequestStructure(details: "LastKV requires an unbounded native shared cache")
        }
        guard let deepSpec = try resolveDeepQuantSpec(parameters: parameters) else {
            return LastKVSequenceCache(configuration: config).makeLayerAdapters()
        }
        return try LastKVSequenceCache(configuration: config, deepQuantSpec: deepSpec).makeLayerAdapters()
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let tokens = input.text.tokens
        guard tokens.ndim == 1, tokens.size > 0, tokens.dtype.isInteger else {
            throw BasaltError.invalidRequestStructure(details: "LastKV prefill requires a nonempty token vector")
        }
        if LastKVRetentionCacheFactory.isRetentionActive(in: cache) {
            _ = try LastKVRetentionCacheFactory.validateRetentionCaches(
                cache,
                for: config,
                incomingLength: tokens.size
            )
            return .tokens(try BasaltChunkedPrefill.prefillAllButTail(
                model: self,
                input: input,
                cache: cache,
                state: state,
                prefill: prefill
            ))
        }
        let sequence = try sequenceCache(cache)
        try sequence?.validateForForward(configuration: config)
        _ = try LastKVChunkPlanCore(config).slices(seenTokens: sequence?.seenTokens ?? 0, incomingLength: tokens.size)
        guard sequence != nil else { return .tokens(input.text) }
        return .tokens(try prefillAllButTail(input, cache: cache, state: state, prefill: prefill))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        do {
            if let cache, LastKVRetentionCacheFactory.isRetentionActive(in: cache) {
                return try LastKVRetentionCacheFactory.forward(model: self, inputIds: inputs, caches: cache)
            }
            let tokens = inputs.ndim == 1 ? inputs.reshaped(1, -1) : inputs
            return try forward(inputIds: tokens, cache: sequenceCache(cache))
        } catch {
            BasaltLogger(module: "LastKV").error("Rejected LastKV forward \(error)")
            return MLXArray.zeros([0, 0, vocabularySize], dtype: .float32)
        }
    }

    func sequenceCache(_ cache: [any KVCache]?) throws(BasaltError) -> LastKVSequenceCache? {
        guard let cache, !cache.isEmpty else { return nil }
        guard cache.count == config.numHiddenLayers, let first = cache.first as? LastKVLayerCacheAdapter else {
            throw .invalidRequestStructure(details: "LastKV needs a shared cache with one adapter per layer")
        }
        for (index, item) in cache.enumerated() {
            guard let adapter = item as? LastKVLayerCacheAdapter, adapter.layerIndex == index,
                  adapter.sequence === first.sequence else {
                throw .invalidRequestStructure(details: "LastKV cache adapters are out of order or belong to different sequences")
            }
        }
        return first.sequence
    }
}

private extension LastKVModel {
    func resolveDeepQuantSpec(parameters: GenerateParameters?) throws(BasaltError) -> LastKVDeepQuantSpec? {
        guard let parameters else { return nil }
        if let typed = parameters.kvCache {
            return try resolveTypedDeepQuantSpec(typed, quantizedKVStart: parameters.quantizedKVStart)
        }
        return try resolveLegacyDeepQuantSpec(parameters)
    }

    func resolveTypedDeepQuantSpec(_ typed: KVCacheConfiguration, quantizedKVStart: Int) throws(BasaltError) -> LastKVDeepQuantSpec? {
        if typed.strategy == .fullPrecision {
            return nil
        }
        if let matched = Self.matchedTypedAffineSpec(typed.strategy, quantizedKVStart: quantizedKVStart),
           config.headDim.isMultiple(of: matched.groupSize) {
            return matched
        }
        if typed.compatibility == .allowPartial {
            return nil
        }
        throw .invalidRequestStructure(
            details: "LastKV supports full-precision or 4/8-bit affine deep KV with groupSize dividing headDim \(config.headDim)"
        )
    }

    func resolveLegacyDeepQuantSpec(_ parameters: GenerateParameters) throws(BasaltError) -> LastKVDeepQuantSpec? {
        guard let requested = try Self.legacyQuantRequest(parameters) else { return nil }
        guard LastKVDeepQuantSpec.supportedBits.contains(requested.bits) else {
            throw .invalidRequestStructure(
                details: "LastKV deep KV quantization supports only 4-bit or 8-bit affine, got \(requested.bits)-bit"
            )
        }
        guard let groupSize = Self.compatibleDeepGroupSize(requested: requested.groupSize, headDim: config.headDim) else {
            return nil
        }
        return try LastKVDeepQuantSpec(bits: requested.bits, groupSize: groupSize)
    }

    static func legacyQuantRequest(_ parameters: GenerateParameters) throws(BasaltError) -> (bits: Int, groupSize: Int)? {
        if let rawScheme = parameters.kvScheme {
            switch rawScheme.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
            case "affine4": return (4, 64)
            case "affine8": return (8, 64)
            default:
                throw .invalidRequestStructure(
                    details: "LastKV deep KV quantization supports only affine4 or affine8 schemes, got \(rawScheme)"
                )
            }
        }
        guard let bits = parameters.kvBits else { return nil }
        return (bits, parameters.kvGroupSize)
    }

    static func matchedTypedAffineSpec(_ strategy: KVCacheConfiguration.Strategy, quantizedKVStart: Int) -> LastKVDeepQuantSpec? {
        let starts = Set([0, max(0, quantizedKVStart), KVCacheGeometry.defaultQuantizedKVStart]).sorted()
        for bits in [4, 8] {
            for groupSize in [32, 64, 128] {
                for start in starts {
                    guard let affine = try? AffineKVCacheConfiguration(
                        bits: bits, groupSize: groupSize, compressionStart: start
                    ), strategy == .affine(affine) else {
                        continue
                    }
                    return try? LastKVDeepQuantSpec(bits: bits, groupSize: groupSize)
                }
            }
        }
        return nil
    }

    static func compatibleDeepGroupSize(requested: Int, headDim: Int) -> Int? {
        if LastKVDeepQuantSpec.supportedGroupSizes.contains(requested),
           headDim.isMultiple(of: requested) {
            return requested
        }
        let target = max(1, requested)
        return [32, 64, 128].filter { headDim.isMultiple(of: $0) }.min { lhs, rhs in
            let (dl, dr) = (abs(lhs - target), abs(rhs - target))
            return dl == dr ? lhs < rhs : dl < dr
        }
    }
}
