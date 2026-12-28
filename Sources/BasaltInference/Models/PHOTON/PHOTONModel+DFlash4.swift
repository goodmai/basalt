import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public enum PHOTONDFlash4Sampling {
    case greedy
    case rejection(
        temperature: Float,
        draftLogits: MLXArray,
        acceptanceUniforms: [Float],
        resampleUniforms: [Float]
    )
}

public struct PHOTONDFlash4VerificationResult: Sendable, Equatable {
    public let draftedCount: Int
    public let acceptedDraftCount: Int
    public let emittedTokens: [Int]
    public let nextPendingToken: Int?
    public let trimmedKVPositions: Int
    public let chunkCompleted: Bool

    public init(
        draftedCount: Int,
        acceptedDraftCount: Int,
        emittedTokens: [Int],
        nextPendingToken: Int?,
        trimmedKVPositions: Int,
        chunkCompleted: Bool
    ) {
        self.draftedCount = draftedCount
        self.acceptedDraftCount = acceptedDraftCount
        self.emittedTokens = emittedTokens
        self.nextPendingToken = nextPendingToken
        self.trimmedKVPositions = trimmedKVPositions
        self.chunkCompleted = chunkCompleted
    }
}

private struct DFlash4VerifyOutcome {
    let acceptedCount: Int
    let emitted: [Int]
}

private struct DFlash4VerifyOptions {
    let remainingCapacity: Int
    let caches: [PHOTONLevelCache]
    let mode: PHOTONDecodingMode
    let sampling: PHOTONDFlash4Sampling
    let completeBoundary: Bool
}

private struct DFlash4FinalizeContext {
    let verifyDrafts: [Int]
    let outcome: DFlash4VerifyOutcome
    let tailHidden: MLXArray
    let reachedChunkEnd: Bool
    let trimmed: Int
    let options: DFlash4VerifyOptions
}

extension PHOTONModel {
    private static let emptyDFlash4Result = PHOTONDFlash4VerificationResult(
        draftedCount: 0, acceptedDraftCount: 0, emittedTokens: [], nextPendingToken: nil, trimmedKVPositions: 0, chunkCompleted: false
    )

    private func normalizedDFlash4Sampling(_ sampling: PHOTONDFlash4Sampling) -> PHOTONDFlash4Sampling {
        guard case .rejection(let temperature, _, _, _) = sampling else { return .greedy }
        return (temperature.isFinite && temperature > 0) ? sampling : .greedy
    }

    public func verifyDFlash4Chunk(
        anchorToken: Int? = nil,
        draftTokens: [Int],
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode? = nil,
        sampling: PHOTONDFlash4Sampling = .greedy,
        completeBoundary: Bool = false
    ) -> PHOTONDFlash4VerificationResult {
        let effectiveMode = configuration.levels == 1 ? .hierGen : (mode ?? configuration.decodingMode)
        let effectiveSampling = normalizedDFlash4Sampling(sampling)
        let chunkSize = max(1, configuration.chunkFactors[0])
        if requiresSequentialVerification {
            let preOffset = caches.first?.offset ?? 0
            let preRemaining = max(1, chunkSize - (preOffset % chunkSize))
            let preMaxDrafts = anchorToken == nil ? preRemaining : max(0, preRemaining - 1)
            validateEngramRejectionCoverage(verifyCount: min(draftTokens.count, preMaxDrafts), sampling: effectiveSampling)
            if anchorToken == nil && preOffset > 0 && caches.first?.validatedLastProjectedHidden(hiddenDim: configuration.hiddenDim) == nil {
                return Self.emptyDFlash4Result
            }
        }
        ensureInitialized(caches: caches, batchSize: 1, dtype: embedDType)
        let remainingCapacity = max(1, chunkSize - (caches[0].offset % chunkSize))
        let options = DFlash4VerifyOptions(
            remainingCapacity: remainingCapacity,
            caches: caches,
            mode: effectiveMode,
            sampling: effectiveSampling,
            completeBoundary: completeBoundary
        )
        if requiresSequentialVerification {
            let stepOpts = PHOTONDFlash4EngramStepOptions(
                anchorToken: anchorToken, draftTokens: draftTokens, remainingCapacity: remainingCapacity,
                caches: caches, mode: effectiveMode, completeBoundary: completeBoundary
            )
            return stepDFlash4EngramSequential(
                stepOpts,
                evaluateStep: { self.evaluateSingleEngramDFlashStep(hidden: $0, draft: $1, stepIndex: $2, sampling: effectiveSampling) },
                pickTail: { sampleDFlash4Token(hidden: $0, sampling: effectiveSampling, stepIndex: $1) }
            )
        }
        if let anchor = anchorToken {
            return verifyDFlash4WithAnchor(anchor: anchor, draftTokens: draftTokens, options: options)
        }
        return verifyDFlash4WithoutAnchor(draftTokens: draftTokens, options: options)
    }
}

extension PHOTONModel {
    package struct PHOTONDFlash4EngramStepOptions {
        package let anchorToken: Int?, draftTokens: [Int], remainingCapacity: Int
        package let caches: [PHOTONLevelCache], mode: PHOTONDecodingMode, completeBoundary: Bool

        package init(anchorToken: Int?, draftTokens: [Int], remainingCapacity: Int, caches: [PHOTONLevelCache], mode: PHOTONDecodingMode, completeBoundary: Bool) {
            self.anchorToken = anchorToken; self.draftTokens = draftTokens; self.remainingCapacity = remainingCapacity
            self.caches = caches; self.mode = mode; self.completeBoundary = completeBoundary
        }
    }

    private func validateEngramRejectionCoverage(verifyCount: Int, sampling: PHOTONDFlash4Sampling) {
        guard verifyCount > 0, case .rejection(let temperature, let draftLogits, let accU, let resU) = sampling, temperature.isFinite && temperature > 0 else {
            return
        }
        precondition(draftLogits.ndim == 2 || (draftLogits.ndim == 3 && draftLogits.dim(0) == 1), "draftLogits must have shape [T, V] or [1, T, V]")
        let dRows = draftLogits.ndim == 3 ? draftLogits[0] : draftLogits
        precondition(dRows.dim(-1) == vocabularySize, "Draft and target logits must share vocabulary size")
        precondition(dRows.dim(0) >= verifyCount, "Logit rows must cover all drafted tokens")
        precondition(accU.count >= verifyCount, "acceptanceUniforms must cover all drafted tokens")
        precondition(resU.count > verifyCount, "resampleUniforms must cover rejection and boundary steps")
    }

    private func evaluateSingleEngramDFlashStep(
        hidden: MLXArray,
        draft: Int,
        stepIndex: Int,
        sampling: PHOTONDFlash4Sampling
    ) -> (accepted: Bool, emitted: Int)? {
        switch normalizedDFlash4Sampling(sampling) {
        case .greedy:
            let tok = sampleDFlash4Token(hidden: hidden, sampling: .greedy, stepIndex: stepIndex)
            return (tok == draft, tok)
        case .rejection(let temperature, let draftLogits, let accU, let resU):
            let stepDraft: MLXArray = draftLogits.ndim == 3
                ? draftLogits[0..., stepIndex ..< (stepIndex + 1), 0...]
                : draftLogits[stepIndex ..< (stepIndex + 1), 0...]
            let stepSampling = PHOTONDFlash4Sampling.rejection(
                temperature: temperature,
                draftLogits: stepDraft,
                acceptanceUniforms: [accU[stepIndex]],
                resampleUniforms: [resU[stepIndex], resU[stepIndex]]
            )
            let outcome = evaluateDFlash4Acceptances(draftTokens: [draft], targetLogits: projectLogits(hidden), sampling: stepSampling)
            guard let tok = outcome.emitted.first else { return nil }
            return (outcome.acceptedCount == 1, tok)
        }
    }

    private struct EngramDFlashCallbacks {
        let evaluateStep: (MLXArray, Int, Int) -> (accepted: Bool, emitted: Int)?
        let pickTail: (MLXArray, Int) -> Int?
    }

    package func stepDFlash4EngramSequential(
        _ options: PHOTONDFlash4EngramStepOptions,
        evaluateStep: (MLXArray, Int, Int) -> (accepted: Bool, emitted: Int)?,
        pickTail: (MLXArray, Int) -> Int?
    ) -> PHOTONDFlash4VerificationResult {
        let maxDrafts = options.anchorToken == nil ? options.remainingCapacity : max(0, options.remainingCapacity - 1)
        let verifyDrafts = Array(options.draftTokens.prefix(maxDrafts))
        let initial = prepareEngramDFlashInitial(options, verifyDrafts: verifyDrafts, pickTail: pickTail)
        if let early = initial.early { return early }
        guard let startHidden = initial.hidden else {
            return Self.emptyDFlash4Result
        }
        return withoutActuallyEscaping(evaluateStep) { evalFn in
            withoutActuallyEscaping(pickTail) { tailFn in
                runEngramDFlashLoop(options, verifyDrafts: verifyDrafts, maxDrafts: maxDrafts, startHidden: startHidden, callbacks: EngramDFlashCallbacks(evaluateStep: evalFn, pickTail: tailFn))
            }
        }
    }

    private func prepareEngramDFlashInitial(
        _ options: PHOTONDFlash4EngramStepOptions,
        verifyDrafts: [Int],
        pickTail: (MLXArray, Int) -> Int?
    ) -> (hidden: MLXArray?, early: PHOTONDFlash4VerificationResult?) {
        guard let anchor = options.anchorToken else {
            if verifyDrafts.isEmpty { return (nil, Self.emptyDFlash4Result) }
            if options.caches[0].offset == 0 {
                return (options.caches[0].lastDecoderOutput ?? MLXArray.zeros([1, 1, configuration.hiddenDim], dtype: embedDType), nil)
            }
            guard let h = options.caches[0].validatedLastProjectedHidden(hiddenDim: configuration.hiddenDim) else {
                return (nil, Self.emptyDFlash4Result)
            }
            return (h, nil)
        }
        if verifyDrafts.isEmpty, options.remainingCapacity == 1, !options.completeBoundary {
            return (nil, PHOTONDFlash4VerificationResult(draftedCount: 0, acceptedDraftCount: 0, emittedTokens: [], nextPendingToken: anchor, trimmedKVPositions: 0, chunkCompleted: false))
        }
        let h = forwardSingleStepHidden(token: anchor, caches: options.caches, mode: options.mode)
        if verifyDrafts.isEmpty {
            return (nil, PHOTONDFlash4VerificationResult(draftedCount: 0, acceptedDraftCount: 0, emittedTokens: [], nextPendingToken: pickTail(h, 0), trimmedKVPositions: 0, chunkCompleted: options.remainingCapacity == 1))
        }
        return (h, nil)
    }

    private func runEngramDFlashLoop(
        _ options: PHOTONDFlash4EngramStepOptions,
        verifyDrafts: [Int],
        maxDrafts: Int,
        startHidden: MLXArray,
        callbacks: EngramDFlashCallbacks
    ) -> PHOTONDFlash4VerificationResult {
        var lastHidden = startHidden
        var emitted: [Int] = []
        var accepted = 0
        for (idx, draft) in verifyDrafts.enumerated() {
            guard let step = callbacks.evaluateStep(lastHidden, draft, idx) else { break }
            emitted.append(step.emitted)
            if !step.accepted {
                return PHOTONDFlash4VerificationResult(draftedCount: verifyDrafts.count, acceptedDraftCount: accepted, emittedTokens: emitted, nextPendingToken: step.emitted, trimmedKVPositions: 0, chunkCompleted: false)
            }
            accepted += 1
            if idx == maxDrafts - 1 {
                guard options.completeBoundary else {
                    return PHOTONDFlash4VerificationResult(draftedCount: verifyDrafts.count, acceptedDraftCount: accepted, emittedTokens: emitted, nextPendingToken: nil, trimmedKVPositions: 0, chunkCompleted: false)
                }
                let boundaryHidden = forwardSingleStepHidden(token: step.emitted, caches: options.caches, mode: options.mode)
                return PHOTONDFlash4VerificationResult(draftedCount: verifyDrafts.count, acceptedDraftCount: accepted, emittedTokens: emitted, nextPendingToken: callbacks.pickTail(boundaryHidden, verifyDrafts.count), trimmedKVPositions: 0, chunkCompleted: true)
            }
            lastHidden = forwardSingleStepHidden(token: step.emitted, caches: options.caches, mode: options.mode)
        }
        return PHOTONDFlash4VerificationResult(draftedCount: verifyDrafts.count, acceptedDraftCount: accepted, emittedTokens: emitted, nextPendingToken: callbacks.pickTail(lastHidden, verifyDrafts.count), trimmedKVPositions: 0, chunkCompleted: false)
    }
}

extension PHOTONModel {
    private func verifyDFlash4WithAnchor(
        anchor: Int,
        draftTokens: [Int],
        options: DFlash4VerifyOptions
    ) -> PHOTONDFlash4VerificationResult {
        let maxDrafts = options.remainingCapacity - 1
        let verifyDrafts = Array(draftTokens.prefix(maxDrafts))
        if verifyDrafts.isEmpty {
            return handleEmptyAnchoredDraft(anchor: anchor, options: options)
        }
        let savedKV = options.caches[0].decoderWindowPositions
        let hitsBoundary = verifyDrafts.count == maxDrafts
        let decoderTokens = hitsBoundary
            ? ([anchor] + Array(verifyDrafts.dropLast()))
            : ([anchor] + verifyDrafts)
        let decOut = runLevel0DecoderBatch(tokens: decoderTokens, cache: options.caches[0])
        let targetHidden = hitsBoundary ? decOut : decOut[0..., ..<verifyDrafts.count, 0...]
        let targetLogits = projectLogits(targetHidden)
        let outcome = evaluateDFlash4Acceptances(
            draftTokens: verifyDrafts,
            targetLogits: targetLogits,
            sampling: options.sampling
        )
        let reachedChunkEnd = outcome.acceptedCount == verifyDrafts.count && hitsBoundary
        let decoderKept = reachedChunkEnd ? maxDrafts : (1 + outcome.acceptedCount)
        let trimmed = rewindLevel0AfterVerify(
            savedKV: savedKV,
            keptTokens: [anchor] + Array(verifyDrafts.prefix(decoderKept - 1)),
            caches: options.caches,
            mode: options.mode
        )
        if !reachedChunkEnd, decoderKept > 0, decoderKept <= decOut.dim(1) {
            options.caches[0].lastDecoderOutput = decOut[0..., (decoderKept - 1) ..< decoderKept, 0...]
        }
        let tailIndex = decOut.dim(1) - 1
        let tailHidden = decOut[0..., tailIndex ..< (tailIndex + 1), 0...]
        return finalizeDFlash4Result(DFlash4FinalizeContext(
            verifyDrafts: verifyDrafts,
            outcome: outcome,
            tailHidden: tailHidden,
            reachedChunkEnd: reachedChunkEnd,
            trimmed: trimmed,
            options: options
        ))
    }

    private func handleEmptyAnchoredDraft(
        anchor: Int,
        options: DFlash4VerifyOptions
    ) -> PHOTONDFlash4VerificationResult {
        if options.remainingCapacity == 1, !options.completeBoundary {
            return PHOTONDFlash4VerificationResult(
                draftedCount: 0, acceptedDraftCount: 0, emittedTokens: [],
                nextPendingToken: anchor, trimmedKVPositions: 0, chunkCompleted: false
            )
        }
        let hidden = forwardSingleStepHidden(token: anchor, caches: options.caches, mode: options.mode)
        let nextTok = sampleDFlash4Token(hidden: hidden, sampling: options.sampling, stepIndex: 0)
        return PHOTONDFlash4VerificationResult(
            draftedCount: 0, acceptedDraftCount: 0, emittedTokens: [],
            nextPendingToken: nextTok, trimmedKVPositions: 0, chunkCompleted: options.remainingCapacity == 1
        )
    }
}

extension PHOTONModel {
    private func verifyDFlash4WithoutAnchor(
        draftTokens: [Int],
        options: DFlash4VerifyOptions
    ) -> PHOTONDFlash4VerificationResult {
        let verifyDrafts = Array(draftTokens.prefix(options.remainingCapacity))
        guard !verifyDrafts.isEmpty else {
            return Self.emptyDFlash4Result
        }
        let savedKV = options.caches[0].decoderWindowPositions
        let boundaryHidden = options.caches[0].lastDecoderOutput
            ?? MLXArray.zeros([1, 1, configuration.hiddenDim], dtype: embedDType)
        let hitsBoundary = verifyDrafts.count == options.remainingCapacity
        let decoderTokens = hitsBoundary ? Array(verifyDrafts.dropLast()) : verifyDrafts
        let decOut: MLXArray? = decoderTokens.isEmpty
            ? nil
            : runLevel0DecoderBatch(tokens: decoderTokens, cache: options.caches[0])
        let (verifyHidden, tailHidden) = unanchoredHiddenSlices(
            boundaryHidden: boundaryHidden,
            decOut: decOut,
            draftCount: verifyDrafts.count,
            hitsBoundary: hitsBoundary
        )
        let outcome = evaluateDFlash4Acceptances(
            draftTokens: verifyDrafts,
            targetLogits: projectLogits(verifyHidden),
            sampling: options.sampling
        )
        let reachedChunkEnd = outcome.acceptedCount == verifyDrafts.count && hitsBoundary
        let decoderKept = reachedChunkEnd ? (options.remainingCapacity - 1) : outcome.acceptedCount
        let trimmed = rewindLevel0AfterVerify(
            savedKV: savedKV,
            keptTokens: Array(verifyDrafts.prefix(decoderKept)),
            caches: options.caches,
            mode: options.mode
        )
        if !reachedChunkEnd, decoderKept > 0, let decOut, decoderKept <= decOut.dim(1) {
            options.caches[0].lastDecoderOutput = decOut[0..., (decoderKept - 1) ..< decoderKept, 0...]
        }
        return finalizeDFlash4Result(DFlash4FinalizeContext(
            verifyDrafts: verifyDrafts,
            outcome: outcome,
            tailHidden: tailHidden,
            reachedChunkEnd: reachedChunkEnd,
            trimmed: trimmed,
            options: options
        ))
    }

    private func unanchoredHiddenSlices(
        boundaryHidden: MLXArray,
        decOut: MLXArray?,
        draftCount: Int,
        hitsBoundary: Bool
    ) -> (verifyHidden: MLXArray, tailHidden: MLXArray) {
        guard let decOut else { return (boundaryHidden, boundaryHidden) }
        let verifyHidden: MLXArray = if hitsBoundary {
            concatenated([boundaryHidden, decOut], axis: 1)
        } else if draftCount > 1 {
            concatenated([boundaryHidden, decOut[0..., ..<(draftCount - 1), 0...]], axis: 1)
        } else {
            boundaryHidden
        }
        let tailIndex = decOut.dim(1) - 1
        return (verifyHidden, decOut[0..., tailIndex ..< (tailIndex + 1), 0...])
    }

    private func finalizeDFlash4Result(_ ctx: DFlash4FinalizeContext) -> PHOTONDFlash4VerificationResult {
        if ctx.reachedChunkEnd, let lastToken = ctx.verifyDrafts.last {
            if ctx.options.completeBoundary {
                let boundaryHidden = forwardSingleStepHidden(
                    token: lastToken,
                    caches: ctx.options.caches,
                    mode: ctx.options.mode
                )
                let nextTok = sampleDFlash4Token(
                    hidden: boundaryHidden,
                    sampling: ctx.options.sampling,
                    stepIndex: ctx.verifyDrafts.count
                )
                return PHOTONDFlash4VerificationResult(
                    draftedCount: ctx.verifyDrafts.count, acceptedDraftCount: ctx.outcome.acceptedCount,
                    emittedTokens: ctx.outcome.emitted, nextPendingToken: nextTok,
                    trimmedKVPositions: ctx.trimmed, chunkCompleted: true
                )
            }
            return PHOTONDFlash4VerificationResult(
                draftedCount: ctx.verifyDrafts.count, acceptedDraftCount: ctx.outcome.acceptedCount,
                emittedTokens: ctx.outcome.emitted, nextPendingToken: nil,
                trimmedKVPositions: ctx.trimmed, chunkCompleted: false
            )
        }
        let nextPending = ctx.outcome.acceptedCount == ctx.verifyDrafts.count
            ? sampleDFlash4Token(hidden: ctx.tailHidden, sampling: ctx.options.sampling, stepIndex: ctx.verifyDrafts.count)
            : ctx.outcome.emitted.last
        return PHOTONDFlash4VerificationResult(
            draftedCount: ctx.verifyDrafts.count, acceptedDraftCount: ctx.outcome.acceptedCount,
            emittedTokens: ctx.outcome.emitted, nextPendingToken: nextPending,
            trimmedKVPositions: ctx.trimmed, chunkCompleted: false
        )
    }
}

extension PHOTONModel {
    private func runLevel0DecoderBatch(tokens: [Int], cache: PHOTONLevelCache) -> MLXArray {
        let ids = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
        let emb = scaledEmbeddings(decoderEmbedTokens(ids))
        return levels[0].decoder(emb, caches: cache.decoderCaches())
    }

    private func rewindLevel0AfterVerify(
        savedKV: Int,
        keptTokens: [Int],
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> Int {
        let targetKV = savedKV + keptTokens.count
        let trimmed = max(0, caches[0].decoderWindowPositions - targetKV)
        caches[0].trimDecoderKV(to: targetKV)
        if mode == .hierGen, !keptTokens.isEmpty {
            let ids = MLXArray(keptTokens.map(Int32.init)).reshaped(1, keptTokens.count)
            caches[0].appendEncoderBuffer(scaledEmbeddings(encoderEmbedTokens(ids)))
        }
        advanceCacheOffsets(caches, by: keptTokens.count)
        return trimmed
    }

    private func evaluateDFlash4Acceptances(
        draftTokens: [Int],
        targetLogits: MLXArray,
        sampling: PHOTONDFlash4Sampling
    ) -> DFlash4VerifyOutcome {
        switch normalizedDFlash4Sampling(sampling) {
        case .greedy:
            return evaluateGreedyAcceptances(draftTokens: draftTokens, targetLogits: targetLogits)
        case .rejection(let temperature, let draftLogits, let acceptanceUniforms, let resampleUniforms):
            if !temperature.isFinite || temperature <= 0 {
                return evaluateGreedyAcceptances(draftTokens: draftTokens, targetLogits: targetLogits)
            }
            return evaluateRejectionAcceptances(
                draftTokens: draftTokens,
                targetLogits: targetLogits,
                draftLogits: draftLogits,
                temperature: temperature,
                acceptanceUniforms: acceptanceUniforms,
                resampleUniforms: resampleUniforms
            )
        }
    }
}

extension PHOTONModel {
    private func evaluateGreedyAcceptances(draftTokens: [Int], targetLogits: MLXArray) -> DFlash4VerifyOutcome {
        let greedy = MLX.argMax(targetLogits[0], axis: -1)
        eval(greedy)
        let targets = greedy.asArray(Int32.self).map(Int.init)
        var accepted = 0
        var emitted: [Int] = []
        emitted.reserveCapacity(draftTokens.count)
        for idx in 0 ..< min(draftTokens.count, targets.count) {
            let tok = targets[idx]
            emitted.append(tok)
            if tok == draftTokens[idx] {
                accepted += 1
            } else {
                break
            }
        }
        return DFlash4VerifyOutcome(acceptedCount: accepted, emitted: emitted)
    }

    private func evaluateRejectionAcceptances(
        draftTokens: [Int],
        targetLogits: MLXArray,
        draftLogits: MLXArray,
        temperature: Float,
        acceptanceUniforms: [Float],
        resampleUniforms: [Float]
    ) -> DFlash4VerifyOutcome {
        let tRows = (targetLogits.ndim == 3 ? targetLogits[0] : targetLogits).asType(.float32) / temperature
        let dRows = (draftLogits.ndim == 3 ? draftLogits[0] : draftLogits).asType(.float32) / temperature
        let pProbs = MLX.softmax(tRows, axis: -1)
        let qProbs = MLX.softmax(dRows, axis: -1)
        eval(pProbs, qProbs)
        let vocab = pProbs.dim(-1)
        precondition(qProbs.dim(-1) == vocab, "Draft and target logits must share vocabulary size")
        precondition(pProbs.dim(0) >= draftTokens.count && qProbs.dim(0) >= draftTokens.count, "Logit rows must cover all drafted tokens")
        precondition(acceptanceUniforms.count >= draftTokens.count, "acceptanceUniforms must cover all drafted tokens")
        precondition(resampleUniforms.count > draftTokens.count, "resampleUniforms must cover rejection and boundary steps")
        let limit = draftTokens.count
        let pFlat = pProbs.asArray(Float.self)
        let qFlat = qProbs.asArray(Float.self)
        var accepted = 0
        var emitted: [Int] = []
        emitted.reserveCapacity(limit)
        for idx in 0 ..< limit {
            let base = idx * vocab
            let cand = draftTokens[idx]
            let pVal = (0 ..< vocab).contains(cand) ? pFlat[base + cand] : 0
            let qVal = (0 ..< vocab).contains(cand) ? max(qFlat[base + cand], 1e-12) : 1e-12
            if acceptanceUniforms[idx] < min(Float(1.0), pVal / qVal) {
                accepted += 1
                emitted.append(cand)
            } else {
                let resampled = sampleResidualToken(
                    pSlice: pFlat[base ..< (base + vocab)],
                    qSlice: qFlat[base ..< (base + vocab)],
                    uniform: resampleUniforms[idx]
                )
                emitted.append(resampled)
                break
            }
        }
        return DFlash4VerifyOutcome(acceptedCount: accepted, emitted: emitted)
    }

    private func sampleDFlash4Token(hidden: MLXArray, sampling: PHOTONDFlash4Sampling, stepIndex: Int) -> Int {
        let logits = projectLogits(hidden)
        switch normalizedDFlash4Sampling(sampling) {
        case .greedy:
            let id = MLX.argMax(logits[0, -1, 0...], axis: -1)
            eval(id)
            return Int(id.item(Int32.self))
        case .rejection(let temperature, _, _, let resampleUniforms):
            if !temperature.isFinite || temperature <= 0 {
                let id = MLX.argMax(logits[0, -1, 0...], axis: -1)
                eval(id)
                return Int(id.item(Int32.self))
            }
            let probs = MLX.softmax(logits[0, -1, 0...].asType(.float32) / temperature, axis: -1)
            eval(probs)
            let uniform = stepIndex < resampleUniforms.count ? resampleUniforms[stepIndex] : 0.5
            return sampleCategoricalToken(probs: probs.asArray(Float.self)[...], uniform: uniform)
        }
    }

    private func sampleResidualToken(pSlice: ArraySlice<Float>, qSlice: ArraySlice<Float>, uniform: Float) -> Int {
        var sum = 0.0
        for (p, q) in zip(pSlice, qSlice) where p.isFinite && q.isFinite {
            let diff = Double(p) - Double(q)
            if diff > 0 { sum += diff }
        }
        guard sum > 1e-12 else { return sampleCategoricalToken(probs: pSlice, uniform: uniform) }
        let target = Double(min(max(uniform, 0), 0.99999994)) * sum
        var cumulative = 0.0
        var lastPositive = 0
        for (idx, (p, q)) in zip(pSlice, qSlice).enumerated() where p.isFinite && q.isFinite {
            let diff = Double(p) - Double(q)
            if diff > 0 {
                cumulative += diff
                lastPositive = idx
                if target < cumulative { return idx }
            }
        }
        return lastPositive
    }

    private func sampleCategoricalToken(probs: ArraySlice<Float>, uniform: Float) -> Int {
        guard !probs.isEmpty else { return 0 }
        let target = Double(min(max(uniform, 0), 0.99999994))
        var cumulative = 0.0
        var lastPositive = 0
        for (offset, prob) in probs.enumerated() where prob.isFinite && prob > 0 {
            cumulative += Double(prob)
            lastPositive = offset
            if target < cumulative { return offset }
        }
        return lastPositive
    }
}
