import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct LastKVRetentionRuntimeOptions: Sendable, Codable, Equatable, Hashable {
    public static let defaultSinkTokens = 4
    public static let defaultObservationWindow = 1

    public var budget: Int?
    public var sinkTokens: Int
    public var recentWindow: Int?
    public var observationWindow: Int

    public var isEnabled: Bool { budget != nil }

    public init(
        budget: Int? = nil,
        sinkTokens: Int = Self.defaultSinkTokens,
        recentWindow: Int? = nil,
        observationWindow: Int = Self.defaultObservationWindow
    ) {
        self.budget = budget
        self.sinkTokens = sinkTokens
        self.recentWindow = recentWindow
        self.observationWindow = observationWindow
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.budget = try container.decodeIfPresent(Int.self, forKey: .budget)
        self.sinkTokens = try container.decodeIfPresent(Int.self, forKey: .sinkTokens) ?? Self.defaultSinkTokens
        self.recentWindow = try container.decodeIfPresent(Int.self, forKey: .recentWindow)
        self.observationWindow = try container.decodeIfPresent(Int.self, forKey: .observationWindow)
            ?? Self.defaultObservationWindow
    }

    public func validateStandalone() throws(BasaltError) {
        guard (0 ... Int(Int32.max)).contains(sinkTokens) else {
            throw .invalidRequestStructure(
                details: "LastKV retention sinkTokens (\(sinkTokens)) must be in 0...\(Int32.max)"
            )
        }
        guard (1 ... Int(Int32.max)).contains(observationWindow) else {
            throw .invalidRequestStructure(
                details: "LastKV retention observationWindow (\(observationWindow)) must be in 1...\(Int32.max)"
            )
        }
        if let recentWindow {
            guard (0 ... Int(Int32.max)).contains(recentWindow) else {
                throw .invalidRequestStructure(
                    details: "LastKV retention recentWindow (\(recentWindow)) must be in 0...\(Int32.max)"
                )
            }
            guard budget != nil else {
                throw .invalidRequestStructure(
                    details: "LastKV retention recentWindow requires --lastkv-retention-budget"
                )
            }
        }
        if let budget {
            try validateBudget(budget)
        }
    }

    public func validated(
        for configuration: LastKVConfiguration
    ) throws(BasaltError) -> LastKVSelectiveRetentionConfig? {
        try validateStandalone()
        guard let budget else { return nil }
        return try LastKVSelectiveRetentionConfig.forLastKV(
            configuration,
            sinkCount: sinkTokens,
            recentWindow: recentWindow,
            maxBudget: budget,
            observationWindow: observationWindow
        )
    }

    private func validateBudget(_ budget: Int) throws(BasaltError) {
        guard (1 ... Int(Int32.max)).contains(budget) else {
            throw .invalidRequestStructure(
                details: "LastKV retention budget (\(budget)) must be in 1...\(Int32.max)"
            )
        }
        guard sinkTokens <= budget else {
            throw .invalidRequestStructure(
                details: "LastKV retention sinkTokens (\(sinkTokens)) exceeds budget (\(budget))"
            )
        }
        if let recentWindow {
            guard sinkTokens <= budget - recentWindow else {
                throw .invalidRequestStructure(
                    details: "LastKV retention sinkTokens (\(sinkTokens)) + recentWindow (\(recentWindow)) exceeds budget (\(budget))"
                )
            }
        }
    }
}

public struct LastKVRetentionTelemetrySnapshot: Sendable, Codable, Equatable, Hashable {
    public let compactionCount: Int
    public let evictedTokens: Int
    public let residentTokens: Int
    public let maxBudget: Int

    public var isActive: Bool { maxBudget > 0 }
    public var logicalTokens: Int { residentTokens + evictedTokens }

    public init(
        compactionCount: Int = 0,
        evictedTokens: Int = 0,
        residentTokens: Int = 0,
        maxBudget: Int = 0
    ) {
        self.compactionCount = compactionCount
        self.evictedTokens = evictedTokens
        self.residentTokens = residentTokens
        self.maxBudget = maxBudget
    }
}

public enum LastKVRetentionCacheFactory: Sendable {
    public static func wrap(
        _ caches: [any KVCache],
        config: LastKVSelectiveRetentionConfig
    ) -> [any KVCache] {
        caches.map { cache in
            if let existing = cache as? LastKVSelectiveRetentionCache {
                return existing.config == config ? existing : LastKVSelectiveRetentionCache(config: config)
            }
            if cache is LastKVLayerCacheAdapter || type(of: cache) == KVCacheSimple.self {
                return LastKVSelectiveRetentionCache(config: config)
            }
            return cache
        }
    }

    public static func makeCaches(
        for model: LastKVModel,
        options: LastKVRetentionRuntimeOptions,
        parameters: GenerateParameters? = nil
    ) throws(BasaltError) -> [any KVCache] {
        let retentionConfig = try options.validated(for: model.config)
        return try makeCaches(for: model, config: retentionConfig, parameters: parameters)
    }

    public static func makeCaches(
        for model: LastKVModel,
        config: LastKVSelectiveRetentionConfig?,
        parameters: GenerateParameters? = nil
    ) throws(BasaltError) -> [any KVCache] {
        if config != nil {
            try validateFullPrecisionParameters(parameters)
        }
        let baseCaches = try makeBaseCaches(for: model, parameters: parameters)
        guard let config else { return baseCaches }
        return wrap(baseCaches, config: config)
    }

    public static func isRetentionActive(in caches: [any KVCache]) -> Bool {
        caches.contains { $0 is LastKVSelectiveRetentionCache }
    }

    public static func telemetry(for caches: [any KVCache]) -> LastKVRetentionTelemetrySnapshot {
        var compactions = 0
        var evicted = 0
        var resident = 0
        var budget = 0
        for cache in caches {
            guard let retention = cache as? LastKVSelectiveRetentionCache else { continue }
            compactions = max(compactions, retention.compactionCount)
            evicted = max(evicted, retention.evictedCount)
            resident = max(resident, retention.storedCount)
            budget = max(budget, retention.config.maxBudget)
        }
        return LastKVRetentionTelemetrySnapshot(
            compactionCount: compactions,
            evictedTokens: evicted,
            residentTokens: resident,
            maxBudget: budget
        )
    }

    public static func makeModelAdapter(
        for model: LastKVModel,
        options: LastKVRetentionRuntimeOptions
    ) throws(BasaltError) -> LastKVRetentionModel {
        try LastKVRetentionModel(inner: model, options: options)
    }

    public static func forward(
        model: LastKVModel,
        inputIds: MLXArray,
        caches: [any KVCache]
    ) throws(BasaltError) -> MLXArray {
        let tokens = try normalizeInputIds(inputIds)
        guard caches.count == model.config.numHiddenLayers else {
            throw .invalidRequestStructure(
                details: "LastKV retention forward expected \(model.config.numHiddenLayers) layer caches, got \(caches.count)"
            )
        }
        if caches.first is LastKVLayerCacheAdapter {
            return try model.forward(inputIds: tokens, cache: try model.sequenceCache(caches))
        }
        let retentionCaches = try validateRetentionCaches(
            caches,
            for: model.config,
            incomingLength: tokens.dim(1)
        )
        return runRetentionForward(model: model, tokens: tokens, caches: retentionCaches)
    }
}

extension LastKVRetentionCacheFactory {
    static func validateRetentionCaches(
        _ caches: [any KVCache],
        for configuration: LastKVConfiguration,
        incomingLength: Int
    ) throws(BasaltError) -> [LastKVSelectiveRetentionCache] {
        guard caches.count == configuration.numHiddenLayers, incomingLength > 0 else {
            throw .invalidRequestStructure(
                details: "LastKV selective retention requires one cache per layer and positive token count"
            )
        }
        var typed: [LastKVSelectiveRetentionCache] = []
        typed.reserveCapacity(caches.count)
        var seenIds: Set<ObjectIdentifier> = []
        var referenceOffset: Int?
        var referenceStored: Int?
        for cache in caches {
            guard let retention = cache as? LastKVSelectiveRetentionCache else {
                throw .invalidRequestStructure(
                    details: "LastKV selective retention requires every layer cache to be LastKVSelectiveRetentionCache"
                )
            }
            guard seenIds.insert(ObjectIdentifier(retention)).inserted else {
                throw .invalidRequestStructure(
                    details: "LastKV selective retention layer caches must be distinct instances"
                )
            }
            if let expectedOffset = referenceOffset, let expectedStored = referenceStored {
                guard retention.offset == expectedOffset, retention.storedCount == expectedStored else {
                    throw .invalidRequestStructure(
                        details: "LastKV selective retention layer caches have mismatched offsets or resident counts"
                    )
                }
            } else {
                referenceOffset = retention.offset
                referenceStored = retention.storedCount
            }
            typed.append(retention)
        }
        try validateContextRange(
            offset: referenceOffset ?? 0,
            incomingLength: incomingLength,
            maxPositionEmbeddings: configuration.maxPositionEmbeddings
        )
        return typed
    }

    private static func validateContextRange(
        offset: Int,
        incomingLength: Int,
        maxPositionEmbeddings: Int
    ) throws(BasaltError) {
        guard (0 ... maxPositionEmbeddings).contains(offset),
              incomingLength <= maxPositionEmbeddings - offset else {
            throw .invalidRequestStructure(
                details: "LastKV selective retention forward exceeds maxPositionEmbeddings (\(maxPositionEmbeddings))"
            )
        }
        guard offset <= Int(Int32.max) - incomingLength else {
            throw .invalidRequestStructure(
                details: "LastKV selective retention offset overflows Int32 rotary position range"
            )
        }
    }

    private static func validateFullPrecisionParameters(
        _ parameters: GenerateParameters?
    ) throws(BasaltError) {
        guard let parameters else { return }
        if parameters.kvBits != nil || parameters.kvScheme != nil {
            throw .invalidRequestStructure(
                details: "LastKV selective retention requires full-precision KV parameters without kvBits or kvScheme"
            )
        }
        if let typed = parameters.kvCache, typed.strategy != .fullPrecision {
            throw .invalidRequestStructure(
                details: "LastKV selective retention requires full-precision KVCacheConfiguration"
            )
        }
    }

    public static func validateModelType(
        _ modelType: String?,
        options: LastKVRetentionRuntimeOptions
    ) throws(BasaltError) {
        try options.validateStandalone()
        guard options.isEnabled else { return }
        guard modelType == LastKVModel.modelType else {
            throw .invalidRequestStructure(
                details: "--lastkv-retention-budget requires a LastKV model (\(LastKVModel.modelType)), got \(modelType ?? "unknown")"
            )
        }
    }

    public static func configureLoadedModel(
        _ model: any LanguageModel,
        options: LastKVRetentionRuntimeOptions
    ) throws(BasaltError) {
        try options.validateStandalone()
        guard options.isEnabled else {
            if let lastKV = model as? LastKVModel {
                lastKV.selectiveRetentionConfig = nil
            }
            return
        }
        guard let lastKV = model as? LastKVModel else {
            throw .invalidRequestStructure(
                details: "--lastkv-retention-budget requires a LastKV model (\(LastKVModel.modelType))"
            )
        }
        lastKV.selectiveRetentionConfig = try options.validated(for: lastKV.config)
    }

    private static func makeBaseCaches(
        for model: LastKVModel,
        parameters: GenerateParameters?
    ) throws(BasaltError) -> [any KVCache] {
        do {
            return try model.newStockCache(parameters: parameters)
        } catch let error as BasaltError {
            throw error
        } catch {
            throw .invalidRequestStructure(details: "LastKV cache creation failed: \(error.localizedDescription)")
        }
    }
}

private extension LastKVRetentionCacheFactory {
    static func normalizeInputIds(_ inputIds: MLXArray) throws(BasaltError) -> MLXArray {
        guard inputIds.dtype.isInteger else {
            throw .invalidRequestStructure(details: "LastKV retention forward requires integer token IDs")
        }
        let tokens: MLXArray
        if inputIds.ndim == 1 {
            tokens = inputIds.reshaped(1, -1)
        } else if inputIds.ndim == 2 {
            tokens = inputIds
        } else {
            throw .invalidRequestStructure(details: "LastKV retention forward requires 1D or 2D token IDs")
        }
        guard tokens.dim(0) > 0, tokens.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "LastKV retention forward requires non-empty token dimensions")
        }
        return tokens
    }

    static func runRetentionForward(
        model: LastKVModel,
        tokens: MLXArray,
        caches: [LastKVSelectiveRetentionCache]
    ) -> MLXArray {
        var hidden = model.model.embedTokens(tokens)
        for (layer, layerCache) in zip(model.model.layers, caches) {
            hidden = forwardDecoderLayer(layer, hidden: hidden, cache: layerCache)
        }
        return model.lmHead(model.model.norm(hidden))
    }

    static func forwardDecoderLayer(
        _ layer: LastKVDecoderLayer,
        hidden: MLXArray,
        cache: LastKVSelectiveRetentionCache
    ) -> MLXArray {
        let normed = layer.inputLayerNorm(hidden)
        let attn = layer.selfAttn
        let batch = normed.dim(0)
        let length = normed.dim(1)
        let rawQueries = attn.qProj(normed).reshaped(batch, length, attn.numHeads, attn.headDim).transposed(0, 2, 1, 3)
        let rawKeys = attn.kProj(normed).reshaped(batch, length, attn.numKeyValueHeads, attn.headDim).transposed(0, 2, 1, 3)
        let values = attn.vProj(normed).reshaped(batch, length, attn.numKeyValueHeads, attn.headDim).transposed(0, 2, 1, 3)
        let ropeOffset = cache.ropeOffset
        let rotatedQueries = applyRotaryPosition(attn.rope, to: rawQueries, offset: ropeOffset)
        let rotatedKeys = applyRotaryPosition(attn.rope, to: rawKeys, offset: ropeOffset)
        let queries = attn.training
            ? attn.qNorm(rotatedQueries)
            : LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: rotatedQueries, weight: attn.qNorm.weight, eps: attn.qNorm.eps)
        let keys = attn.training
            ? attn.kNorm(rotatedKeys)
            : LastKVChunkBlendMetalKernel.fusedPostRoPEQKNorm(x: rotatedKeys, weight: attn.kNorm.weight, eps: attn.kNorm.eps)
        let mask = LastKVAttention.attentionMask(queryLength: length, keyLength: cache.storedCount + length)
        let attended = cache.updateAndAttend(queries: queries, keys: keys, values: values, scale: attn.scale, mask: mask)
        let projected = attn.oProj(attended.transposed(0, 2, 1, 3).reshaped(batch, length, attn.numHeads * attn.headDim))
        let residual = hidden + projected
        return residual + layer.mlp(layer.postAttentionLayerNorm(residual))
    }
}

public final class LastKVRetentionModel: Module {
    public let inner: LastKVModel
    public let options: LastKVRetentionRuntimeOptions
    public let retentionConfig: LastKVSelectiveRetentionConfig?

    public init(
        inner: LastKVModel,
        options: LastKVRetentionRuntimeOptions
    ) throws(BasaltError) {
        self.inner = inner
        self.options = options
        self.retentionConfig = try options.validated(for: inner.config)
        super.init()
    }
}

extension LastKVRetentionModel: LanguageModel {
    public func newCache(parameters: GenerateParameters?) throws -> [any KVCache] {
        try LastKVRetentionCacheFactory.makeCaches(for: inner, config: retentionConfig, parameters: parameters)
    }

    public func prepare() throws {
        try inner.prepare()
    }

    public func prepare(
        _ input: LMInput,
        cache: [any KVCache],
        state: LMOutput.State?,
        prefill: PrefillParameters
    ) throws -> PrepareResult {
        guard LastKVRetentionCacheFactory.isRetentionActive(in: cache) else {
            return try inner.prepare(input, cache: cache, state: state, prefill: prefill)
        }
        let tokens = input.text.tokens
        guard tokens.ndim == 1, tokens.size > 0, tokens.dtype.isInteger else {
            throw BasaltError.invalidRequestStructure(details: "LastKV retention prefill requires a nonempty token vector")
        }
        _ = try LastKVRetentionCacheFactory.validateRetentionCaches(
            cache,
            for: inner.config,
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

    public func callAsFunction(_ inputs: MLXArray, cache: [any KVCache]?) -> MLXArray {
        guard let cache, !cache.isEmpty else {
            return inner(inputs, cache: cache)
        }
        do {
            return try LastKVRetentionCacheFactory.forward(model: inner, inputIds: inputs, caches: cache)
        } catch {
            BasaltLogger(module: "LastKV").error("Rejected LastKV retention forward \(error)")
            return MLXArray.zeros([0, 0, inner.vocabularySize], dtype: .float32)
        }
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        inner.sanitize(weights: weights)
    }

    public func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String: MLXArray] {
        inner.sanitize(weights: weights, metadata: metadata)
    }
}
