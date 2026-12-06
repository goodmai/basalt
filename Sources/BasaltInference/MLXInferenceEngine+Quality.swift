import Foundation
import MLX
import MLXLMCommon
import BasaltCore

extension MLXInferenceEngine {
    static let qualityChunk = 256

    public func qualityPositions(_ row: QualityReferenceRow) async throws(BasaltError) -> [QualityPosition] {
        guard let container else { throw .modelNotLoaded }
        var parameters = GenerateParameters()
        parameters.kvBits = modelFacts.capabilities.kvBits(configuration.kvPrecision)
        parameters.kvScheme = modelFacts.capabilities.kvScheme(configuration.kvPrecision)
        parameters.quantizedKVStart = configuration.quantizedKVStart
        let kv = parameters
        let hints = modelFacts.coDesignHints
        let patchConfig = configuration.peftKVCoDesign.patchKV
        let expectedAdapter = modelFacts.adapter
        let expectedFence = modelFacts.cacheFence
        let cacheKey = "quality|\(kv.kvBits ?? 0)|\(kv.kvScheme ?? "")|\(expectedAdapter ?? "")"
        let cachedPatches = modelFacts.patchKVResiduals[cacheKey]
        let epoch = modelEpoch
        let servedWeights = activeServedAdapter?.weights
        do {
            let (positions, calibrated) = try await container.performEvaluating(nonSendable: ()) { context, _ in
                var patches = cachedPatches ?? [:]
                var newlyCalibrated: [Int: PatchKVLowRankResidual]? = nil
                let quantizesKV = kv.kvBits != nil && (row.promptTokens.count + row.continuationTokens.count) > kv.quantizedKVStart
                if patches.isEmpty, let patchConfig, quantizesKV {
                    patches = try PatchKVEngine.calibrateCompressedKVPatch(
                        model: context.model, hints: hints, tokens: row.promptTokens,
                        kvBits: kv.kvBits ?? 4, kvGroupSize: kv.kvGroupSize, config: patchConfig)
                    newlyCalibrated = patches
                }
                let classicRuntime = try servedWeights.flatMap {
                    try ClassicPEFTServingRuntime.build(from: $0, model: context.model, hints: hints)
                }
                let result = try Self.qualityPositions(
                    row, context: context, parameters: kv,
                    patchResiduals: quantizesKV ? patches : [:],
                    hints: hints,
                    classicRuntime: classicRuntime)
                return (result, newlyCalibrated)
            }
            if let calibrated, !calibrated.isEmpty,
               self.container === container, modelEpoch == epoch,
               modelFacts.cacheFence == expectedFence, modelFacts.adapter == expectedAdapter, !modelModified {
                record(.learned(epoch) { $0.patchKVResiduals[cacheKey] = calibrated })
            }
            return positions
        } catch let error as BasaltError {
            throw error
        } catch is CancellationError {
            throw .cancelled
        } catch {
            throw .inferenceError("quality \(row.id): \(Self.briefly(error))")
        }
    }

    public func tokenizerRoundTrips(_ sequences: [[Int]]) async throws(BasaltError) -> Bool {
        guard let container else { throw .modelNotLoaded }
        return await container.perform { (context: ModelContext) in
            sequences.allSatisfy { ids in
                context.tokenizer.encode(text: context.tokenizer.decode(tokenIds: ids, skipSpecialTokens: false), addSpecialTokens: false) == ids
            }
        }
    }

    static func qualityPositions(
        _ row: QualityReferenceRow, context: ModelContext, parameters: GenerateParameters, chunk: Int = qualityChunk,
        patchResiduals: [Int: PatchKVLowRankResidual] = [:], hints: CoDesignModelHints? = nil,
        classicRuntime: ClassicPEFTServingRuntime? = nil
    ) throws -> [QualityPosition] {
        let sequence = row.promptTokens + row.continuationTokens
        let first = row.promptTokens.count - 1
        guard context.tokenizer.convertIdToToken(row.maxTokenID) != nil else {
            throw BasaltError.modelConfigurationInvalid(
                path: row.model, reason: "the reference uses token id \(row.maxTokenID), which this model's tokenizer does not have, so it has another tokenizer")
        }
        var cache = try context.model.newCache(parameters: parameters)
        try classicRuntime?.validatePrefixKVCompatibility(parameters: parameters)
        try classicRuntime?.injectPrefixCachesIfNeeded(into: cache)
        var state: LMOutput.State?
        var positions: [QualityPosition] = []
        let patchGraph = patchResiduals.isEmpty ? nil : CoDesignModelGraph(context.model, hints: hints)
        var start = 0
        while start < sequence.count - 1 {
            try Task.checkCancellation()
            let stop = min(start + chunk, sequence.count - 1)
            let tokenSlice = Array(sequence[start ..< stop])
            let logits: MLXArray
            if let classicRuntime, classicRuntime.requiresCoDesignForward {
                let tokArr = MLXArray(tokenSlice.map(Int32.init)).reshaped(1, tokenSlice.count)
                logits = classicRuntime.forward(tokens: tokArr, cache: cache)
            } else if let patchGraph, !patchResiduals.isEmpty {
                let tokArr = MLXArray(tokenSlice.map(Int32.init)).reshaped(1, tokenSlice.count)
                logits = patchGraph.forward(tokens: tokArr, cache: cache, patchResiduals: patchResiduals)
            } else {
                logits = forward(context, probe: nil, tokenSlice, cache: cache, state: &state)
            }
            guard row.maxTokenID < logits.dim(-1) else {
                throw BasaltError.modelConfigurationInvalid(
                    path: row.model, reason: "the reference uses token id \(row.maxTokenID); this model's vocabulary has \(logits.dim(-1)) tokens, so it has another tokenizer")
            }
            maybeQuantizeKVCache(
                cache: &cache, kvBits: parameters.kvBits, kvGroupSize: parameters.kvGroupSize,
                quantizedKVStart: parameters.quantizedKVStart, kvScheme: parameters.kvScheme)
            let from = max(start, first)
            if from < stop {
                positions += qualityRows(
                    logits[0, (from - start) ..< (stop - start)], ids: Array(row.topkIds[(from - first) ..< (stop - first)]),
                    targets: Array(sequence[(from + 1) ... stop]))
            }
            eval(cache)
            start = stop
        }
        return positions
    }

    static func qualityRows(_ logits: MLXArray, ids: [[Int]], targets: [Int]) -> [QualityPosition] {
        let logp = LogitDrift.normalizedLogProbabilities(logits)
        let k = ids[0].count
        let support = takeAlong(logp, MLXArray(ids.joined().map(Int32.init)).reshaped(ids.count, k), axis: -1)
        let token = takeAlong(logp, MLXArray(targets.map(Int32.init))[0..., .newAxis], axis: -1).squeezed(axis: -1)
        let argmax = argMax(logp, axis: -1)
        eval(support, token, argmax)
        let (onSupport, tokenLogprobs, winners) = (support.asArray(Float.self), token.asArray(Float.self), argmax.asArray(Int32.self))
        return targets.indices.map { index in
            QualityPosition(
                candidateOnSupport: Array(onSupport[(index * k) ..< ((index + 1) * k)]),
                candidateArgmax: Int(winners[index]), candidateTokenLogprob: tokenLogprobs[index])
        }
    }
}
