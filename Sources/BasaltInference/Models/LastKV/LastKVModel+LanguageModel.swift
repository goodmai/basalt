import BasaltCore
import MLX
import MLXLLM
import MLXLMCommon

extension LastKVModel: LLMModel {
    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        guard try attentionCacheKind(parameters: parameters) == .attention(maxSize: nil),
              (parameters?.kvCache?.strategy ?? .fullPrecision) == .fullPrecision
                || parameters?.kvCache?.compatibility == .allowPartial else {
            throw BasaltError.invalidRequestStructure(details: "LastKV requires its native shared full-precision cache")
        }
        return LastKVSequenceCache(configuration: config).makeLayerAdapters()
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], state: LMOutput.State?, prefill: PrefillParameters
    ) throws -> PrepareResult {
        let tokens = input.text.tokens
        guard tokens.ndim == 1, tokens.size > 0, tokens.dtype.isInteger else {
            throw BasaltError.invalidRequestStructure(details: "LastKV prefill requires a nonempty token vector")
        }
        let sequence = try sequenceCache(cache)
        try sequence?.validateForForward(configuration: config)
        _ = try LastKVChunkPlanCore(config).slices(seenTokens: sequence?.seenTokens ?? 0, incomingLength: tokens.size)
        guard sequence != nil else { return .tokens(input.text) }
        return .tokens(try prefillAllButTail(input, cache: cache, state: state, prefill: prefill))
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        do {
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
