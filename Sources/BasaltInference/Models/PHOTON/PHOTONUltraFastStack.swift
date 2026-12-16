import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct PHOTONUltraFastConfig: Sendable, Codable, Equatable {
    public var vocabCodec: VocabCodec
    public var useFusedTop2Argmax: Bool
    public var lowTempThreshold: Float
    public var enableDFlash4: Bool
    public var drafterLayers: Int
    public var useVectorizedHierGenPrefill: Bool
    public var splitK: Int?

    public static let standard = PHOTONUltraFastConfig()

    public init(
        vocabCodec: VocabCodec = .full,
        useFusedTop2Argmax: Bool = true,
        lowTempThreshold: Float = 1e-4,
        enableDFlash4: Bool = true,
        drafterLayers: Int = 2,
        useVectorizedHierGenPrefill: Bool = true
    ) {
        self.vocabCodec = vocabCodec
        self.useFusedTop2Argmax = useFusedTop2Argmax
        self.lowTempThreshold = max(0, lowTempThreshold)
        self.enableDFlash4 = enableDFlash4
        self.drafterLayers = max(1, min(2, drafterLayers))
        self.useVectorizedHierGenPrefill = useVectorizedHierGenPrefill
        self.splitK = nil
    }
}

public struct PHOTONUltraFastTelemetry: Sendable, Equatable {
    public let vocabCodec: VocabCodec
    public let activeVocabSize: Int
    public let fullVocabSize: Int
    public let fusedTop2Calls: Int
    public let denseFallbackCalls: Int
    public let dflashChunksAttempted: Int
    public let dflashDraftedTokens: Int
    public let dflashAcceptedTokens: Int
}

public final class PHOTONUltraFastEvaluator {
    public let model: PHOTONModel
    public let config: PHOTONUltraFastConfig
    public let vocabPlan: VocabCodecPlan?
    public let slicedHead: VocabSlicedLMHead?
    public let drafter: PHOTONLevel0DFlashDrafter?

    public private(set) var fusedTop2Calls = 0
    public private(set) var denseFallbackCalls = 0
    public private(set) var dflashChunksAttempted = 0
    public private(set) var dflashDraftedTokens = 0
    public private(set) var dflashAcceptedTokens = 0

    public init(
        model: PHOTONModel,
        config: PHOTONUltraFastConfig = PHOTONUltraFastConfig(),
        vocabPlan: VocabCodecPlan? = nil,
        drafter: PHOTONLevel0DFlashDrafter? = nil
    ) throws(BasaltError) {
        self.model = model
        self.config = config
        if let vocabPlan {
            self.vocabPlan = vocabPlan
            self.slicedHead = vocabPlan.isIdentity ? nil : try Self.sliceModelHead(model: model, plan: vocabPlan)
        } else if config.vocabCodec == .full {
            self.vocabPlan = nil
            self.slicedHead = nil
        } else {
            throw .invalidRequestStructure(
                details: "PHOTONUltraFastEvaluator requires a VocabCodecPlan or tokenizer when vocabCodec is '\(config.vocabCodec.rawValue)'"
            )
        }
        self.drafter = config.enableDFlash4
            ? (drafter ?? PHOTONLevel0DFlashDrafter(photonConfig: model.configuration, numLayers: config.drafterLayers))
            : nil
    }

    public convenience init(
        model: PHOTONModel,
        config: PHOTONUltraFastConfig = PHOTONUltraFastConfig(),
        tokenizer: any MLXLMCommon.Tokenizer,
        modelDirectory: URL? = nil,
        drafter: PHOTONLevel0DFlashDrafter? = nil
    ) throws(BasaltError) {
        let plan: VocabCodecPlan? = config.vocabCodec == .full
            ? nil
            : VocabSlicedLMHead.buildPlan(
                codec: config.vocabCodec,
                vocabSize: model.vocabularySize,
                tokenizer: tokenizer,
                modelDirectory: modelDirectory
            )
        try self.init(model: model, config: config, vocabPlan: plan, drafter: drafter)
    }

    public func telemetry() -> PHOTONUltraFastTelemetry {
        PHOTONUltraFastTelemetry(
            vocabCodec: vocabPlan?.codec ?? .full,
            activeVocabSize: slicedHead?.compactVocabSize ?? model.vocabularySize,
            fullVocabSize: model.vocabularySize,
            fusedTop2Calls: fusedTop2Calls,
            denseFallbackCalls: denseFallbackCalls,
            dflashChunksAttempted: dflashChunksAttempted,
            dflashDraftedTokens: dflashDraftedTokens,
            dflashAcceptedTokens: dflashAcceptedTokens
        )
    }
}

extension PHOTONUltraFastEvaluator {
    public func canUseFusedTop2(for hidden: MLXArray, temperature: Float = 0) -> Bool {
        config.useFusedTop2Argmax
            && temperature <= config.lowTempThreshold
            && resolveEligibleBucket(for: hidden) != nil
    }

    public func projectLogits(_ hidden: MLXArray) -> MLXArray {
        guard let slicedHead else {
            return model.projectLogits(hidden)
        }
        var logits = slicedHead.project(hidden)
        if let cap = model.configuration.gemma4.finalLogitSoftcapping, cap > 0 {
            logits = tanh(logits / cap) * cap
        }
        return logits
    }

    public func selectTop2(hidden: MLXArray) -> LAMQTop2Result {
        if config.useFusedTop2Argmax, let bucket = resolveEligibleBucket(for: hidden) {
            fusedTop2Calls += 1
            let raw = LAMQFusedTop2ArgmaxKernel.top2(
                hidden,
                buckets: [bucket],
                splitK: config.splitK,
                useMetal: true
            )
            if let cap = model.configuration.gemma4.finalLogitSoftcapping, cap > 0 {
                return LAMQTop2Result(scores: tanh(raw.scores / cap) * cap, ids: raw.ids)
            }
            return raw
        }
        denseFallbackCalls += 1
        return denseTop2(hidden: hidden)
    }

    public func selectGreedyTokens(hidden: MLXArray, temperature: Float = 0) -> MLXArray? {
        guard temperature <= config.lowTempThreshold else { return nil }
        if config.useFusedTop2Argmax, let bucket = resolveEligibleBucket(for: hidden) {
            fusedTop2Calls += 1
            let res = LAMQFusedTop2ArgmaxKernel.top2(
                hidden,
                buckets: [bucket],
                splitK: config.splitK,
                useMetal: true
            )
            return res.top1Id.asType(.int32)
        }
        denseFallbackCalls += 1
        if let slicedHead {
            var logits = slicedHead.project(hidden)
            if let cap = model.configuration.gemma4.finalLogitSoftcapping, cap > 0 {
                logits = tanh(logits / cap) * cap
            }
            return slicedHead.remapToCanonical(MLX.argMax(logits, axis: -1)).asType(.int32)
        }
        return MLX.argMax(model.projectLogits(hidden), axis: -1).asType(.int32)
    }

    public func prefill(
        text: LMInput.Text,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode? = nil,
        prefill: PrefillParameters = PrefillParameters()
    ) throws -> PrepareResult {
        let effectiveMode = mode ?? model.configuration.decodingMode
        let total = text.tokens.ndim == 0 ? 0 : text.tokens.dim(-1)
        if config.useVectorizedHierGenPrefill,
           let first = caches.first,
           first.offset == 0,
           total > 0
        {
            return try model.prefillVectorizedHierGen(
                text: text,
                total: total,
                levelCaches: caches,
                state: nil,
                prefill: prefill,
                releaseLowerEncoders: effectiveMode != .hierGen
            )
        }
        return try model.prepare(LMInput(text: text), cache: caches, state: nil, prefill: prefill)
    }

    public func stepDFlash4Chunk(
        anchorToken: Int? = nil,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode? = nil,
        completeBoundary: Bool = true
    ) -> PHOTONDFlash4VerificationResult {
        let effectiveMode = mode ?? model.configuration.decodingMode
        let chunkSize = max(1, model.configuration.chunkFactors[0])
        let draftCount = anchorToken == nil ? chunkSize : max(1, chunkSize - 1)
        let prefix = anchorToken.map { [$0] } ?? []
        let draftTokens: [Int]
        if let drafter {
            draftTokens = drafter.draftChunk(
                model: model,
                caches: caches,
                prefixTokens: prefix,
                draftCount: draftCount
            ).tokens
        } else {
            draftTokens = Array(repeating: anchorToken ?? 0, count: draftCount)
        }
        let result = model.verifyDFlash4Chunk(
            anchorToken: anchorToken,
            draftTokens: draftTokens,
            caches: caches,
            mode: effectiveMode,
            sampling: .greedy,
            completeBoundary: completeBoundary
        )
        dflashChunksAttempted += 1
        dflashDraftedTokens += result.draftedCount
        dflashAcceptedTokens += result.acceptedDraftCount
        return result
    }
}

extension PHOTONUltraFastEvaluator {
    public func generateGreedy(
        promptTokens: [Int],
        maxTokens: Int,
        mode: PHOTONDecodingMode? = nil
    ) throws -> [Int] {
        guard maxTokens > 0, !promptTokens.isEmpty else { return [] }
        let effectiveMode = mode ?? model.configuration.decodingMode
        let rawCaches = try model.newCache(parameters: nil)
        let caches = model.resolveLevelCaches(rawCaches)
        let text = LMInput.Text(tokens: MLXArray(promptTokens.map(Int32.init)))
        let prepared = try prefill(text: text, caches: caches, mode: effectiveMode)
        var pending = initialGreedyToken(prepared: prepared, caches: caches, mode: effectiveMode)
        var emitted: [Int] = []
        emitted.reserveCapacity(maxTokens)
        let chunkSize = max(1, model.configuration.chunkFactors[0])
        let canSpeculate = config.enableDFlash4 && drafter != nil && (vocabPlan?.isIdentity ?? true)
        while emitted.count < maxTokens {
            emitted.append(pending)
            if emitted.count >= maxTokens { break }
            if canSpeculate,
               chunkSize >= 2,
               (caches[0].offset % chunkSize) == 0,
               emitted.count + (chunkSize - 1) < maxTokens
            {
                let step = stepDFlash4Chunk(anchorToken: pending, caches: caches, mode: effectiveMode, completeBoundary: true)
                let committedCount = step.chunkCompleted ? step.emittedTokens.count : step.acceptedDraftCount
                let room = maxTokens - emitted.count
                emitted.append(contentsOf: step.emittedTokens.prefix(min(committedCount, room)))
                guard emitted.count < maxTokens, let next = step.nextPendingToken else { break }
                pending = next
                continue
            }
            let hidden = model.forwardSingleStepHidden(token: pending, caches: caches, mode: effectiveMode)
            guard let nextIDs = selectGreedyTokens(hidden: hidden, temperature: 0) else { break }
            eval(nextIDs)
            pending = Int(nextIDs.reshaped(-1).asArray(Int32.self)[0])
        }
        return emitted
    }

    private func initialGreedyToken(
        prepared: PrepareResult,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> Int {
        let logits: MLXArray
        switch prepared {
        case .logits(let output):
            logits = output.logits
        case .tokens(let remaining):
            logits = model.forward(remaining.batchedForForward.tokens, cache: caches, mode: mode)
        }
        let last = logits[0..., (logits.dim(1) - 1) ..< logits.dim(1), 0...]
        if let slicedHead, !slicedHead.plan.isIdentity {
            let compact = last[0..., 0..., slicedHead.keptIndices]
            let picked = slicedHead.remapToCanonical(MLX.argMax(compact, axis: -1))
            eval(picked)
            return Int(picked.reshaped(-1).asArray(Int32.self)[0])
        }
        let picked = MLX.argMax(last, axis: -1)
        eval(picked)
        return Int(picked.reshaped(-1).asArray(Int32.self)[0])
    }
}

extension PHOTONUltraFastEvaluator {
    private static func sliceModelHead(model: PHOTONModel, plan: VocabCodecPlan) throws(BasaltError) -> VocabSlicedLMHead {
        if let head = model.lmHead {
            return try VocabSlicedLMHead.slice(head: head, plan: plan, path: "lm_head")
        }
        return try VocabSlicedLMHead.slice(embedding: model.decoderEmbedTokens, plan: plan, path: "decoder_embed_tokens")
    }

    private func resolveEligibleBucket(for hidden: MLXArray) -> LAMQVocabBucket? {
        guard let bucket = buildAffineBucket() else { return nil }
        guard LAMQFusedTop2ArgmaxKernel.isEligible(x: hidden, buckets: [bucket], splitK: config.splitK) else {
            return nil
        }
        return bucket
    }

    private func buildAffineBucket() -> LAMQVocabBucket? {
        let hiddenDim = model.configuration.hiddenDim
        if let slicedHead {
            guard let qHead = slicedHead.head as? QuantizedLinear,
                  type(of: slicedHead.head) == QuantizedLinear.self || type(of: slicedHead.head) == SmallMQuantizedLinear.self else {
                return nil
            }
            let rowIDs = slicedHead.plan.isIdentity ? nil : slicedHead.keptIndices.asType(.uint32)
            return LAMQVocabBucket.fromAffineWeights(
                AffineQuantizedWeights(qHead),
                inFeatures: hiddenDim,
                rowIds: rowIDs
            )
        }
        if let qHead = model.lmHead as? QuantizedLinear,
           type(of: qHead) == QuantizedLinear.self || type(of: qHead) == SmallMQuantizedLinear.self {
            return LAMQVocabBucket.fromAffineWeights(AffineQuantizedWeights(qHead), inFeatures: hiddenDim)
        }
        if model.lmHead == nil,
           let qEmb = model.decoderEmbedTokens as? QuantizedEmbedding,
           qEmb.mode == .affine,
           qEmb.globalScale == nil,
           let biases = qEmb.biases
        {
            let weights = AffineQuantizedWeights(
                weight: qEmb.weight,
                scales: qEmb.scales,
                biases: biases,
                bias: nil,
                groupSize: qEmb.groupSize,
                bits: qEmb.bits
            )
            return LAMQVocabBucket.fromAffineWeights(weights, inFeatures: hiddenDim)
        }
        return nil
    }

    private func denseTop2(hidden: MLXArray) -> LAMQTop2Result {
        let logits = projectLogits(hidden).asType(.float32)
        let leading = Array(logits.shape.dropLast())
        let vocab = logits.dim(-1)
        let k = min(2, vocab)
        let sorted = MLX.argSort(-logits, axis: -1)[.ellipsis, ..<k]
        let topScores = takeAlong(logits, sorted, axis: -1)
        let canonical = slicedHead?.remapToCanonical(sorted) ?? sorted
        if k == 2 {
            return LAMQTop2Result(scores: topScores, ids: canonical.asType(.uint32))
        }
        let negInf = MLXArray.full(leading + [1], values: MLXArray(-Float.infinity))
        let maxId = MLXArray.full(leading + [1], values: MLXArray(UInt32.max))
        return LAMQTop2Result(
            scores: concatenated([topScores, negInf], axis: -1),
            ids: concatenated([canonical.asType(.uint32), maxId], axis: -1)
        )
    }
}
