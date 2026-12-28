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
        self.lowTempThreshold = lowTempThreshold.isFinite ? max(0, lowTempThreshold) : 0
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
    private let slicedRowIDsUInt32: MLXArray?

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
            guard vocabPlan.vocabSize == model.vocabularySize else {
                throw .invalidRequestStructure(
                    details: "VocabCodecPlan vocabSize (\(vocabPlan.vocabSize)) does not match PHOTONModel vocabularySize (\(model.vocabularySize))"
                )
            }
            guard vocabPlan.codec == config.vocabCodec else {
                throw .invalidRequestStructure(
                    details: "VocabCodecPlan codec '\(vocabPlan.codec.rawValue)' does not match config.vocabCodec '\(config.vocabCodec.rawValue)'"
                )
            }
            self.vocabPlan = vocabPlan
            let head = vocabPlan.isIdentity ? nil : try Self.sliceModelHead(model: model, plan: vocabPlan)
            self.slicedHead = head
            self.slicedRowIDsUInt32 = head.flatMap { $0.plan.isIdentity ? nil : $0.keptIndices.asType(.uint32) }
        } else if config.vocabCodec == .full {
            self.vocabPlan = nil
            self.slicedHead = nil
            self.slicedRowIDsUInt32 = nil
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
            && temperature.isFinite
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
        guard temperature.isFinite, temperature <= config.lowTempThreshold else { return nil }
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
        var state = LMOutput.State()
        state[PHOTONModel.decodingModeStateKey] = effectiveMode
        let total = text.tokens.ndim == 0 ? 0 : text.tokens.dim(-1)
        if config.useVectorizedHierGenPrefill, let first = caches.first, first.offset == 0, total > 0 {
            try model.markSparseCopyPromptBoundary(in: caches, promptLength: first.offset + total)
            if model.supportsVectorizedHierGenPrefill(firstOffset: first.offset, totalTokens: total, mode: .hierGen) {
                return try model.prefillVectorizedHierGen(
                    text: text, total: total, levelCaches: caches, state: state,
                    prefill: prefill, releaseLowerEncoders: effectiveMode != .hierGen
                )
            }
            var processed = 0
            if total > 1 {
                processed = try prefill.forEachChunk(total: total, reserving: 1) { range in
                    _ = model.forwardStreaming(model.slicedBatchTokens(text.tokens, range: range), caches: caches, mode: .hierGen)
                    asyncEval(caches)
                }
            }
            let tailLogits = model.forwardStreaming(model.slicedBatchTokens(text.tokens, range: processed ..< total), caches: caches, mode: .hierGen)
            let lastLogits = tailLogits[0..., (tailLogits.dim(1) - 1)..., 0...]
            if effectiveMode != .hierGen { model.releaseLowerEncoderCaches(in: caches) }
            eval(caches)
            prefill.progress?(total, total)
            return .logits(LMOutput(logits: lastLogits, state: state))
        }
        return try model.prepare(LMInput(text: text), cache: caches, state: state, prefill: prefill)
    }
}

extension PHOTONUltraFastEvaluator {
    private struct GreedyVerifyContext {
        let verifyDrafts: [Int]
        let acceptedCount: Int
        let emitted: [Int]
        let tailHidden: MLXArray
        let reachedChunkEnd: Bool
        let trimmed: Int
        let caches: [PHOTONLevelCache]
        let mode: PHOTONDecodingMode
        let completeBoundary: Bool
    }

    public func stepDFlash4Chunk(
        anchorToken: Int? = nil,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode? = nil,
        completeBoundary: Bool = true
    ) -> PHOTONDFlash4VerificationResult {
        model.ensureInitialized(caches: caches, batchSize: 1, dtype: model.embedDType)
        let effectiveMode = model.configuration.levels == 1 ? .hierGen : (mode ?? model.configuration.decodingMode)
        let chunkSize = max(1, model.configuration.chunkFactors.first ?? 1)
        let remainingCapacity = max(1, chunkSize - (caches[0].offset % chunkSize))
        let draftCount = anchorToken == nil ? remainingCapacity : max(0, remainingCapacity - 1)
        let draftTokens = draftGreedyTokens(anchorToken: anchorToken, caches: caches, draftCount: draftCount)
        let result: PHOTONDFlash4VerificationResult
        if model.requiresSequentialVerification {
            let stepOpts = PHOTONModel.PHOTONDFlash4EngramStepOptions(
                anchorToken: anchorToken, draftTokens: draftTokens, remainingCapacity: remainingCapacity,
                caches: caches, mode: effectiveMode, completeBoundary: completeBoundary
            )
            result = model.stepDFlash4EngramSequential(
                stepOpts,
                evaluateStep: { h, draft, _ in self.greedyTokenIDs(for: h).first.map { ($0 == draft, $0) } },
                pickTail: { h, _ in self.greedyTokenIDs(for: h).first }
            )
        } else {
            result = anchorToken.map { anchor in
                verifyGreedyAnchored(
                    anchor: anchor, draftTokens: draftTokens, remainingCapacity: remainingCapacity,
                    caches: caches, mode: effectiveMode, completeBoundary: completeBoundary
                )
            } ?? verifyGreedyUnanchored(
                draftTokens: draftTokens, remainingCapacity: remainingCapacity,
                caches: caches, mode: effectiveMode, completeBoundary: completeBoundary
            )
        }
        dflashChunksAttempted += 1
        dflashDraftedTokens += result.draftedCount
        dflashAcceptedTokens += result.acceptedDraftCount
        return result
    }

    private func draftGreedyTokens(anchorToken: Int?, caches: [PHOTONLevelCache], draftCount: Int) -> [Int] {
        guard draftCount > 0 else { return [] }
        guard let drafter else {
            return Array(repeating: anchorToken ?? slicedHead?.plan.keptTokenIDs.first ?? 0, count: draftCount)
        }
        let fallbackLatent = MLXArray.zeros([1, 1, drafter.config.hiddenDim], dtype: model.embedDType)
        let latent = caches.first?.activeLatent ?? fallbackLatent
        let prefixEmb: MLXArray? = anchorToken.map { token in
            model.scaledEmbeddings(model.decoderEmbedTokens(MLXArray([Int32(token)]).reshaped(1, 1)))
        }
        let draftHidden = drafter.forwardHidden(activeLatent: latent, prefixEmbeddings: prefixEmb, draftCount: draftCount)
        return greedyTokenIDs(for: draftHidden)
    }

    private func verifyGreedyAnchored(
        anchor: Int,
        draftTokens: [Int],
        remainingCapacity: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode,
        completeBoundary: Bool
    ) -> PHOTONDFlash4VerificationResult {
        let maxDrafts = remainingCapacity - 1
        let verifyDrafts = Array(draftTokens.prefix(max(0, maxDrafts)))
        if verifyDrafts.isEmpty {
            if remainingCapacity == 1, !completeBoundary {
                return PHOTONDFlash4VerificationResult(
                    draftedCount: 0, acceptedDraftCount: 0, emittedTokens: [],
                    nextPendingToken: anchor, trimmedKVPositions: 0, chunkCompleted: false
                )
            }
            let hidden = model.forwardSingleStepHidden(token: anchor, caches: caches, mode: mode)
            return PHOTONDFlash4VerificationResult(
                draftedCount: 0, acceptedDraftCount: 0, emittedTokens: [],
                nextPendingToken: greedyTokenIDs(for: hidden).first,
                trimmedKVPositions: 0, chunkCompleted: remainingCapacity == 1
            )
        }
        let savedKV = caches[0].decoderWindowPositions
        let decOut = runLevel0Batch(tokens: [anchor] + verifyDrafts, cache: caches[0])
        let (accepted, emitted) = matchGreedy(
            drafts: verifyDrafts, targets: greedyTokenIDs(for: decOut[0..., ..<verifyDrafts.count, 0...])
        )
        let reachedChunkEnd = accepted == verifyDrafts.count && verifyDrafts.count == maxDrafts
        let decoderKept = reachedChunkEnd ? maxDrafts : (1 + accepted)
        let trimmed = rewindLevel0(
            savedKV: savedKV, keptTokens: [anchor] + Array(verifyDrafts.prefix(decoderKept - 1)),
            caches: caches, mode: mode
        )
        let tailHidden = decOut[0..., verifyDrafts.count ..< (verifyDrafts.count + 1), 0...]
        return finalizeGreedyVerify(GreedyVerifyContext(
            verifyDrafts: verifyDrafts, acceptedCount: accepted, emitted: emitted, tailHidden: tailHidden,
            reachedChunkEnd: reachedChunkEnd, trimmed: trimmed, caches: caches, mode: mode, completeBoundary: completeBoundary
        ))
    }

    private func verifyGreedyUnanchored(
        draftTokens: [Int],
        remainingCapacity: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode,
        completeBoundary: Bool
    ) -> PHOTONDFlash4VerificationResult {
        let verifyDrafts = Array(draftTokens.prefix(remainingCapacity))
        guard !verifyDrafts.isEmpty else {
            return PHOTONDFlash4VerificationResult(
                draftedCount: 0, acceptedDraftCount: 0, emittedTokens: [],
                nextPendingToken: nil, trimmedKVPositions: 0, chunkCompleted: false
            )
        }
        let savedKV = caches[0].decoderWindowPositions
        let boundaryHidden = caches[0].lastDecoderOutput
            ?? MLXArray.zeros([1, 1, model.configuration.hiddenDim], dtype: model.embedDType)
        let decOut = runLevel0Batch(tokens: verifyDrafts, cache: caches[0])
        let verifyHidden = verifyDrafts.count > 1
            ? concatenated([boundaryHidden, decOut[0..., ..<(verifyDrafts.count - 1), 0...]], axis: 1)
            : boundaryHidden
        let (accepted, emitted) = matchGreedy(drafts: verifyDrafts, targets: greedyTokenIDs(for: verifyHidden))
        let reachedChunkEnd = accepted == verifyDrafts.count && verifyDrafts.count == remainingCapacity
        let decoderKept = reachedChunkEnd ? (remainingCapacity - 1) : accepted
        let trimmed = rewindLevel0(
            savedKV: savedKV, keptTokens: Array(verifyDrafts.prefix(decoderKept)), caches: caches, mode: mode
        )
        let tailHidden = decOut[0..., (verifyDrafts.count - 1) ..< verifyDrafts.count, 0...]
        return finalizeGreedyVerify(GreedyVerifyContext(
            verifyDrafts: verifyDrafts, acceptedCount: accepted, emitted: emitted, tailHidden: tailHidden,
            reachedChunkEnd: reachedChunkEnd, trimmed: trimmed, caches: caches, mode: mode, completeBoundary: completeBoundary
        ))
    }
}

extension PHOTONUltraFastEvaluator {
    private func finalizeGreedyVerify(_ ctx: GreedyVerifyContext) -> PHOTONDFlash4VerificationResult {
        if ctx.reachedChunkEnd, let lastToken = ctx.verifyDrafts.last {
            if ctx.completeBoundary {
                let boundaryHidden = model.forwardSingleStepHidden(token: lastToken, caches: ctx.caches, mode: ctx.mode)
                return PHOTONDFlash4VerificationResult(
                    draftedCount: ctx.verifyDrafts.count, acceptedDraftCount: ctx.acceptedCount,
                    emittedTokens: ctx.emitted, nextPendingToken: greedyTokenIDs(for: boundaryHidden).first,
                    trimmedKVPositions: ctx.trimmed, chunkCompleted: true
                )
            }
            return PHOTONDFlash4VerificationResult(
                draftedCount: ctx.verifyDrafts.count, acceptedDraftCount: ctx.acceptedCount,
                emittedTokens: ctx.emitted, nextPendingToken: nil,
                trimmedKVPositions: ctx.trimmed, chunkCompleted: false
            )
        }
        let nextPending = ctx.acceptedCount == ctx.verifyDrafts.count
            ? greedyTokenIDs(for: ctx.tailHidden).first
            : ctx.emitted.last
        return PHOTONDFlash4VerificationResult(
            draftedCount: ctx.verifyDrafts.count, acceptedDraftCount: ctx.acceptedCount,
            emittedTokens: ctx.emitted, nextPendingToken: nextPending,
            trimmedKVPositions: ctx.trimmed, chunkCompleted: false
        )
    }

    private func runLevel0Batch(tokens: [Int], cache: PHOTONLevelCache) -> MLXArray {
        let ids = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
        return model.levels[0].decoder(model.scaledEmbeddings(model.decoderEmbedTokens(ids)), caches: cache.decoderCaches())
    }

    private func rewindLevel0(savedKV: Int, keptTokens: [Int], caches: [PHOTONLevelCache], mode: PHOTONDecodingMode) -> Int {
        let targetKV = savedKV + keptTokens.count
        let trimmed = max(0, caches[0].decoderWindowPositions - targetKV)
        caches[0].trimDecoderKV(to: targetKV)
        if mode == .hierGen, !keptTokens.isEmpty {
            let ids = MLXArray(keptTokens.map(Int32.init)).reshaped(1, keptTokens.count)
            caches[0].appendEncoderBuffer(model.scaledEmbeddings(model.encoderEmbedTokens(ids)))
        }
        model.advanceCacheOffsets(caches, by: keptTokens.count)
        return trimmed
    }

    private func matchGreedy(drafts: [Int], targets: [Int]) -> (accepted: Int, emitted: [Int]) {
        var accepted = 0
        var emitted: [Int] = []
        emitted.reserveCapacity(drafts.count)
        for idx in 0 ..< min(drafts.count, targets.count) {
            let tok = targets[idx]
            emitted.append(tok)
            if tok == drafts[idx] { accepted += 1 } else { break }
        }
        return (accepted, emitted)
    }

    private func greedyTokenIDs(for hidden: MLXArray) -> [Int] {
        guard let ids = selectGreedyTokens(hidden: hidden, temperature: 0) else { return [] }
        eval(ids)
        return ids.reshaped(-1).asArray(Int32.self).map(Int.init)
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
        let chunkSize = max(1, model.configuration.chunkFactors.first ?? 1)
        let canSpeculate = config.enableDFlash4 && drafter != nil && !model.needsSCBTokenFeedback(in: caches.first)
        while emitted.count < maxTokens {
            emitted.append(pending)
            model.recordDecodedSCBToken(pending, in: caches)
            if emitted.count >= maxTokens { break }
            if canSpeculate,
               chunkSize >= 2,
               (caches[0].offset % chunkSize) == 0,
               emitted.count + (chunkSize - 1) <= maxTokens
            {
                let needsBoundary = emitted.count + (chunkSize - 1) < maxTokens
                let step = stepDFlash4Chunk(
                    anchorToken: pending,
                    caches: caches,
                    mode: effectiveMode,
                    completeBoundary: needsBoundary
                )
                let committedCount = step.chunkCompleted ? step.emittedTokens.count : step.acceptedDraftCount
                let room = maxTokens - emitted.count
                let slice = Array(step.emittedTokens.prefix(min(committedCount, room)))
                emitted.append(contentsOf: slice)
                model.recordDecodedSCBTokens(slice, in: caches)
                guard emitted.count < maxTokens, let next = step.nextPendingToken else { break }
                pending = next
                continue
            }
            let hidden = model.forwardSingleStepHidden(token: pending, caches: caches, mode: effectiveMode)
            guard let nextIDs = selectGreedyTokens(hidden: hidden, temperature: 0) else { break }
            eval(nextIDs)
            pending = Int(nextIDs.reshaped(-1).asArray(Int32.self)[0])
        }
        _ = model.finishSCBRequestDiagnostics(in: caches)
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
        guard logits.dim(1) > 0 else {
            return slicedHead?.plan.keptTokenIDs.first ?? 0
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
        guard let bucket = Self.buildAffineVocabBucket(
            model: model,
            head: slicedHead?.head,
            rowIDs: slicedRowIDsUInt32
        ) else {
            return nil
        }
        guard LAMQFusedTop2ArgmaxKernel.isEligible(x: hidden, buckets: [bucket], splitK: config.splitK) else {
            return nil
        }
        return bucket
    }

    package static func buildAffineVocabBucket(
        model: PHOTONModel,
        head: Linear?,
        rowIDs: MLXArray?
    ) -> LAMQVocabBucket? {
        let hiddenDim = model.configuration.hiddenDim
        if let head {
            guard let qHead = head as? QuantizedLinear,
                  type(of: head) == QuantizedLinear.self || type(of: head) == SmallMQuantizedLinear.self else {
                return nil
            }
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
           type(of: qEmb) == QuantizedEmbedding.self,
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
