import BasaltCore
import Foundation
import MLX
import MLXLMCommon

package struct PHOTONSpeculativeStackInputs {
    package var policy: PHOTONSpeculativeStackPolicy
    package var mode: PHOTONDecodingMode?
    package var vocabPlan: VocabCodecPlan?
    package var dflashDrafter: PHOTONLevel0DFlashDrafter?
    package var weaver: PHOTONWeaverModule?
    package var weaverConfig: PHOTONWeaverConfig

    package init(
        policy: PHOTONSpeculativeStackPolicy = .default,
        mode: PHOTONDecodingMode? = nil,
        vocabPlan: VocabCodecPlan? = nil,
        dflashDrafter: PHOTONLevel0DFlashDrafter? = nil,
        weaver: PHOTONWeaverModule? = nil,
        weaverConfig: PHOTONWeaverConfig = PHOTONWeaverConfig()
    ) {
        self.policy = policy
        self.mode = mode
        self.vocabPlan = vocabPlan
        self.dflashDrafter = dflashDrafter
        self.weaver = weaver
        self.weaverConfig = weaverConfig
    }
}

package struct PHOTONSpeculativeStackResult: Sendable, Equatable {
    package let mode: PHOTONSpeculativeStackMode
    package let tokens: [Int]
    package let generatedTokens: [Int]
    package let draftLengthsUsed: [Int]
    package let telemetry: SpeculativeDecodingTelemetry?
    package let ultraFastTelemetry: PHOTONUltraFastTelemetry?
}

private struct SelfWeaverLoopState {
    let caches: [PHOTONLevelCache]
    let mode: PHOTONDecodingMode
    var pending: Int
    var generated: [Int]
    var rounds = 0
    var drafted = 0
    var accepted = 0
    var draftLengthsUsed: [Int] = []
}

extension PHOTONSpeculativeDrafter {
    package static func makeSpeculativeConfig(
        policy: PHOTONSpeculativeStackPolicy,
        decodingMode: PHOTONDecodingMode? = nil,
        useMetal: Bool = true
    ) throws(BasaltError) -> PHOTONSpeculativeConfig {
        let valid = try policy.validated()
        return PHOTONSpeculativeConfig(
            minDraftLength: 4,
            maxDraftLength: valid.draftChunkK,
            initialDraftLength: valid.draftChunkK,
            decodingMode: decodingMode,
            chunkAlignDrafts: true,
            useMetal: useMetal
        )
    }

    package static func makeUltraFastConfig(
        policy: PHOTONSpeculativeStackPolicy,
        drafterLayers: Int = 2
    ) throws(BasaltError) -> PHOTONUltraFastConfig {
        let valid = try policy.validated()
        guard valid.resolvedMode != .weaver else {
            throw .invalidRequestStructure(
                details: "Cannot construct PHOTONUltraFastConfig for Weaver speculative stack mode"
            )
        }
        return PHOTONUltraFastConfig(
            vocabCodec: valid.vocabCodec,
            useFusedTop2Argmax: valid.effectiveUseFusedTop2Argmax,
            enableDFlash4: valid.enableDFlash4 || valid.enableUltraFast,
            drafterLayers: drafterLayers,
            useVectorizedHierGenPrefill: valid.enableUltraFast
        )
    }

    package static func validated(
        drafter: PHOTONModel,
        target: any LanguageModel,
        policy: PHOTONSpeculativeStackPolicy,
        drafterTokenizer: (any Tokenizer)? = nil,
        targetTokenizer: (any Tokenizer)? = nil
    ) throws(BasaltError) -> PHOTONSpeculativeDrafter {
        let valid = try policy.validated()
        try valid.validateCompatibility(
            drafterVocabSize: drafter.vocabularySize,
            targetVocabSize: resolveVocabularySize(target)
        )
        let specConfig = try makeSpeculativeConfig(policy: valid)
        return try PHOTONSpeculativeDrafter(
            drafter: drafter,
            target: target,
            config: specConfig,
            drafterTokenizer: drafterTokenizer,
            targetTokenizer: targetTokenizer
        )
    }

    package static let maxSupportedNewTokens = 131_072
    package static let maxSupportedTotalTokens = 262_144

    package func runValidatedStack(
        promptTokens: [Int],
        maxNewTokens: Int,
        inputs: PHOTONSpeculativeStackInputs,
        eosTokenId: Int? = nil
    ) throws(BasaltError) -> PHOTONSpeculativeStackResult {
        let valid = try inputs.policy.validated()
        try valid.validateCompatibility(
            drafterVocabSize: drafter.vocabularySize,
            targetVocabSize: Self.resolveVocabularySize(target)
        )
        guard !promptTokens.isEmpty else {
            throw .invalidRequestStructure(details: "Prompt tokens must not be empty")
        }
        guard maxNewTokens >= 0, maxNewTokens <= Self.maxSupportedNewTokens else {
            throw .invalidRequestStructure(details: "maxNewTokens must be in 0...\(Self.maxSupportedNewTokens), got \(maxNewTokens)")
        }
        let (totalTokens, overflow) = promptTokens.count.addingReportingOverflow(maxNewTokens)
        guard !overflow, totalTokens <= Self.maxSupportedTotalTokens else {
            throw .invalidRequestStructure(details: "Total sequence length exceeds supported maximum \(Self.maxSupportedTotalTokens)")
        }
        let vocabSize = drafter.vocabularySize
        try Self.validateTokenBounds(promptTokens: promptTokens, eosTokenId: eosTokenId, vocabSize: vocabSize)
        guard valid.draftChunkK == config.maxDraftLength else {
            throw .invalidRequestStructure(
                details: "PHOTON policy draftChunkK (\(valid.draftChunkK)) does not match drafter maxDraftLength (\(config.maxDraftLength))"
            )
        }
        guard maxNewTokens > 0 else {
            return PHOTONSpeculativeStackResult(
                mode: valid.resolvedMode, tokens: promptTokens, generatedTokens: [],
                draftLengthsUsed: [], telemetry: nil, ultraFastTelemetry: nil
            )
        }
        switch valid.resolvedMode {
        case .standard:
            return try runStandardStackMode(promptTokens: promptTokens, maxNewTokens: maxNewTokens, inputs: inputs, eosTokenId: eosTokenId, policy: valid)
        case .dflash4, .ultraFast:
            return try runUltraFastMode(promptTokens: promptTokens, maxNewTokens: maxNewTokens, inputs: inputs, eosTokenId: eosTokenId, policy: valid)
        case .weaver:
            return try runWeaverMode(promptTokens: promptTokens, maxNewTokens: maxNewTokens, inputs: inputs, eosTokenId: eosTokenId, policy: valid)
        }
    }

    private func runStandardStackMode(
        promptTokens: [Int], maxNewTokens: Int, inputs: PHOTONSpeculativeStackInputs,
        eosTokenId: Int?, policy: PHOTONSpeculativeStackPolicy
    ) throws(BasaltError) -> PHOTONSpeculativeStackResult {
        guard policy.vocabCodec == .full, !policy.effectiveUseFusedTop2Argmax else {
            throw .invalidRequestStructure(details: "PHOTON standard stack mode does not support custom vocab codec or fused top-2 argmax")
        }
        let run = try generate(
            promptTokens: promptTokens, maxNewTokens: maxNewTokens, eosTokenId: eosTokenId,
            mode: inputs.mode ?? config.decodingMode, verificationMode: .greedy
        )
        return PHOTONSpeculativeStackResult(
            mode: .standard, tokens: run.tokens, generatedTokens: run.generatedTokens,
            draftLengthsUsed: run.draftLengthsUsed, telemetry: run.telemetry, ultraFastTelemetry: nil
        )
    }

    private static func validateTokenBounds(
        promptTokens: [Int], eosTokenId: Int?, vocabSize: Int
    ) throws(BasaltError) {
        guard vocabSize > 0, vocabSize <= Int(Int32.max) else {
            throw .modelConfigurationInvalid(path: "photon-speculative-stack", reason: "Invalid vocabulary size \(vocabSize)")
        }
        if let bad = promptTokens.first(where: { $0 < 0 || $0 >= vocabSize }) {
            throw .invalidRequestStructure(details: "Prompt token \(bad) outside shared vocabulary 0..<\(vocabSize)")
        }
        if let eos = eosTokenId, eos < 0 || eos >= vocabSize {
            throw .invalidRequestStructure(details: "EOS token \(eos) outside shared vocabulary 0..<\(vocabSize)")
        }
    }

    private func validateDFlashDrafter(_ candidate: PHOTONLevel0DFlashDrafter?) throws(BasaltError) {
        guard let candidate else { return }
        let expectedHidden = drafter.configuration.hiddenDim
        let expectedChunk = Swift.max(1, drafter.configuration.chunkFactors.first ?? 4)
        guard candidate.config.hiddenDim == expectedHidden, candidate.config.chunkFactor == expectedChunk else {
            throw .modelConfigurationInvalid(
                path: "dflash_l0",
                reason: "DFlash drafter (hidden=\(candidate.config.hiddenDim), chunk=\(candidate.config.chunkFactor)) mismatches PHOTON (hidden=\(expectedHidden), chunk=\(expectedChunk))"
            )
        }
    }
}

extension PHOTONSpeculativeDrafter {
    private func runUltraFastMode(
        promptTokens: [Int],
        maxNewTokens: Int,
        inputs: PHOTONSpeculativeStackInputs,
        eosTokenId: Int?,
        policy: PHOTONSpeculativeStackPolicy
    ) throws(BasaltError) -> PHOTONSpeculativeStackResult {
        try validateDFlashDrafter(inputs.dflashDrafter)
        let layers = inputs.dflashDrafter?.config.numLayers ?? 2
        let ultraConfig = try Self.makeUltraFastConfig(policy: policy, drafterLayers: layers)
        let evaluator = try PHOTONUltraFastEvaluator(
            model: drafter,
            config: ultraConfig,
            vocabPlan: inputs.vocabPlan,
            drafter: inputs.dflashDrafter
        )
        if let targetPhoton = target as? PHOTONModel, targetPhoton === drafter {
            return try runSelfUltraFast(
                evaluator: evaluator, promptTokens: promptTokens, maxNewTokens: maxNewTokens,
                mode: inputs.mode ?? config.decodingMode, eosTokenId: eosTokenId, policy: policy
            )
        }
        return try runExternalUltraFast(
            evaluator: evaluator, promptTokens: promptTokens, maxNewTokens: maxNewTokens,
            mode: inputs.mode ?? config.decodingMode, eosTokenId: eosTokenId, policy: policy
        )
    }

    private func runSelfUltraFast(
        evaluator: PHOTONUltraFastEvaluator,
        promptTokens: [Int],
        maxNewTokens: Int,
        mode: PHOTONDecodingMode?,
        eosTokenId: Int?,
        policy: PHOTONSpeculativeStackPolicy
    ) throws(BasaltError) -> PHOTONSpeculativeStackResult {
        let rawGenerated: [Int]
        do {
            rawGenerated = try evaluator.generateGreedy(
                promptTokens: promptTokens, maxTokens: maxNewTokens, mode: mode
            )
        } catch {
            throw .inferenceError("PHOTON ultra-fast generation failed: \(error)")
        }
        let truncated = Self.truncateAtEOS(rawGenerated, eosTokenId: eosTokenId)
        let generated = truncated.tokens
        let stats = evaluator.telemetry()
        let telemetry: SpeculativeDecodingTelemetry?
        if truncated.hitEOS {
            telemetry = nil
        } else {
            let accepted = Swift.min(stats.dflashAcceptedTokens, Swift.max(0, generated.count - 1))
            telemetry = SpeculativeDecodingTelemetry(
                roundCount: stats.dflashChunksAttempted, draftTokenCount: stats.dflashDraftedTokens,
                acceptedDraftTokenCount: accepted, targetModelCallCount: stats.dflashChunksAttempted,
                draftModelCallCount: stats.dflashDraftedTokens, targetVerifiedTokenCount: stats.dflashDraftedTokens,
                emittedTokenCount: generated.count
            )
        }
        return PHOTONSpeculativeStackResult(
            mode: policy.resolvedMode, tokens: promptTokens + generated,
            generatedTokens: generated, draftLengthsUsed: [],
            telemetry: telemetry, ultraFastTelemetry: stats
        )
    }

    private func runExternalUltraFast(
        evaluator: PHOTONUltraFastEvaluator,
        promptTokens: [Int],
        maxNewTokens: Int,
        mode: PHOTONDecodingMode?,
        eosTokenId: Int?,
        policy: PHOTONSpeculativeStackPolicy
    ) throws(BasaltError) -> PHOTONSpeculativeStackResult {
        var session = try beginSession(promptTokens: promptTokens, mode: mode, verificationMode: .greedy)
        let chunk0 = Swift.max(1, drafter.configuration.chunkFactors.first ?? 1)
        if eosTokenId != session.anchor {
            while session.generatedTokens.count < maxNewTokens {
                let remaining = maxNewTokens - session.generatedTokens.count
                if remaining == 1 {
                    try stepFinalSingleToken(session: &session, mode: .greedy)
                    break
                }
                let draftCount = session.budgetState.nextDraftLength(
                    chunkFactor: chunk0, remainingNewTokens: remaining, config: config
                )
                let (drafted, snapshots) = try draftUltraFastBlock(
                    evaluator: evaluator, anchorToken: session.anchor, count: draftCount,
                    caches: session.drafterCaches, mode: session.decodingMode
                )
                let hitEOS = try verifyAndCommit(
                    session: &session, draftTokens: drafted, stepSnapshots: snapshots,
                    eosTokenId: eosTokenId, mode: .greedy
                )
                if hitEOS { break }
            }
        }
        return PHOTONSpeculativeStackResult(
            mode: policy.resolvedMode,
            tokens: session.allTokens,
            generatedTokens: session.generatedTokens,
            draftLengthsUsed: session.budgetState.draftLengthsUsed,
            telemetry: PHOTONSpeculativeDecodeCore.telemetry(
                from: session.budgetState, emittedCount: session.generatedTokens.count
            ),
            ultraFastTelemetry: evaluator.telemetry()
        )
    }

}

extension PHOTONSpeculativeDrafter {
    package func draftUltraFastBlock(
        evaluator: PHOTONUltraFastEvaluator,
        anchorToken: Int,
        count: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) throws(BasaltError) -> (tokens: [Int], stepSnapshots: [Int: PHOTONCacheSnapshot]) {
        guard count > 0 else { return ([], [:]) }
        let chunk0 = Swift.max(1, drafter.configuration.chunkFactors.first ?? 1)
        var drafted: [Int] = []
        drafted.reserveCapacity(count)
        var snapshots: [Int: PHOTONCacheSnapshot] = [:]
        if let startOffset = caches.first?.offset {
            snapshots[startOffset] = caches.captureSnapshot()
        }
        var current = anchorToken
        while drafted.count < count {
            let offsetNow = caches.first?.offset ?? 0
            let chunkRem = Swift.max(1, chunk0 - (offsetNow % chunk0))
            let room = count - drafted.count
            if chunkRem <= room {
                let produced = try stepUltraFastChunkWithSnapshots(
                    evaluator: evaluator, current: current, caches: caches,
                    mode: mode, snapshots: &snapshots
                )
                guard !produced.isEmpty else { break }
                drafted.append(contentsOf: produced)
                if let last = produced.last { current = last }
                continue
            }
            let (tail, tailSnapshots) = draftBlock(
                anchorToken: current, count: room, caches: caches, mode: mode
            )
            drafted.append(contentsOf: tail)
            for (offset, snapshot) in tailSnapshots { snapshots[offset] = snapshot }
            break
        }
        return (drafted, snapshots)
    }

    private func stepUltraFastChunkWithSnapshots(
        evaluator: PHOTONUltraFastEvaluator,
        current: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode,
        snapshots: inout [Int: PHOTONCacheSnapshot]
    ) throws(BasaltError) -> [Int] {
        let step = evaluator.stepDFlash4Chunk(
            anchorToken: current, caches: caches, mode: mode, completeBoundary: false
        )
        if step.draftedCount == 0 {
            if let preOffset = caches.first?.offset { snapshots[preOffset] = caches.captureSnapshot() }
            let hidden = drafter.forwardSingleStepHidden(token: current, caches: caches, mode: mode)
            let nextToken = try selectNextGreedyToken(evaluator: evaluator, hidden: hidden)
            if let postOffset = caches.first?.offset { snapshots[postOffset] = caches.captureSnapshot() }
            return [nextToken]
        }
        if step.nextPendingToken == nil, let lastDraft = step.emittedTokens.last {
            if let preOffset = caches.first?.offset { snapshots[preOffset] = caches.captureSnapshot() }
            let hidden = drafter.forwardSingleStepHidden(token: lastDraft, caches: caches, mode: mode)
            let nextToken = try selectNextGreedyToken(evaluator: evaluator, hidden: hidden)
            if let postOffset = caches.first?.offset { snapshots[postOffset] = caches.captureSnapshot() }
            return step.emittedTokens + [nextToken]
        }
        if let postOffset = caches.first?.offset { snapshots[postOffset] = caches.captureSnapshot() }
        return step.emittedTokens
    }

    private func selectNextGreedyToken(
        evaluator: PHOTONUltraFastEvaluator,
        hidden: MLXArray
    ) throws(BasaltError) -> Int {
        guard let ids = evaluator.selectGreedyTokens(hidden: hidden, temperature: 0) else {
            throw .inferenceError("PHOTON ultra-fast greedy selection returned nil at temperature 0")
        }
        eval(ids)
        guard let token = ids.reshaped(-1).asArray(Int32.self).first else {
            throw .inferenceError("PHOTON ultra-fast greedy selection produced empty token array")
        }
        return Int(token)
    }
}

extension PHOTONSpeculativeDrafter {
    private func runWeaverMode(
        promptTokens: [Int], maxNewTokens: Int,
        inputs: PHOTONSpeculativeStackInputs, eosTokenId: Int?, policy: PHOTONSpeculativeStackPolicy
    ) throws(BasaltError) -> PHOTONSpeculativeStackResult {
        _ = try inputs.weaverConfig.validated()
        try validateDFlashDrafter(inputs.dflashDrafter)
        let l0Drafter = inputs.dflashDrafter ?? PHOTONLevel0DFlashDrafter(photonConfig: drafter.configuration)
        if let targetPhoton = target as? PHOTONModel, targetPhoton === drafter {
            return try runSelfWeaver(
                promptTokens: promptTokens, maxNewTokens: maxNewTokens,
                l0Drafter: l0Drafter, inputs: inputs, eosTokenId: eosTokenId, draftChunkK: policy.draftChunkK
            )
        }
        return try runExternalWeaver(
            promptTokens: promptTokens, maxNewTokens: maxNewTokens,
            l0Drafter: l0Drafter, inputs: inputs, eosTokenId: eosTokenId, draftChunkK: policy.draftChunkK
        )
    }

    private func runSelfWeaver(
        promptTokens: [Int], maxNewTokens: Int, l0Drafter: PHOTONLevel0DFlashDrafter,
        inputs: PHOTONSpeculativeStackInputs, eosTokenId: Int?, draftChunkK: Int
    ) throws(BasaltError) -> PHOTONSpeculativeStackResult {
        let rawMode = inputs.mode ?? config.decodingMode ?? drafter.configuration.decodingMode
        let mode: PHOTONDecodingMode = drafter.configuration.levels == 1 ? .hierGen : rawMode
        let caches: [PHOTONLevelCache]
        do { caches = drafter.resolveLevelCaches(try drafter.newCache(parameters: nil)) }
        catch { throw .inferenceError("Failed to allocate PHOTON Weaver caches: \(error)") }
        let promptTensor = MLXArray(promptTokens.map(Int32.init)).reshaped(1, promptTokens.count)
        let prefillLogits = drafter.forward(promptTensor, cache: caches, mode: mode)
        let firstToken = greedyLogitToken(prefillLogits[0, -1, 0...])
        var state = SelfWeaverLoopState(caches: caches, mode: mode, pending: firstToken, generated: [firstToken])
        let chunk0 = Swift.max(1, drafter.configuration.chunkFactors.first ?? 1)
        if eosTokenId != firstToken {
            while state.generated.count < maxNewTokens {
                let remaining = maxNewTokens - state.generated.count
                let chunkRem = Swift.max(1, chunk0 - ((caches.first?.offset ?? 0) % chunk0))
                let cap = Swift.min(Swift.min(remaining - 1, chunkRem - 1), draftChunkK)
                if try stepSelfWeaver(state: &state, l0Drafter: l0Drafter, inputs: inputs, depthCap: cap, eosTokenId: eosTokenId) { break }
            }
        }
        let telemetry = SpeculativeDecodingTelemetry(
            roundCount: state.rounds, draftTokenCount: state.drafted,
            acceptedDraftTokenCount: state.accepted, targetModelCallCount: state.rounds,
            draftModelCallCount: state.drafted, targetVerifiedTokenCount: state.drafted,
            emittedTokenCount: state.generated.count
        )
        return PHOTONSpeculativeStackResult(
            mode: .weaver, tokens: promptTokens + state.generated,
            generatedTokens: state.generated, draftLengthsUsed: state.draftLengthsUsed,
            telemetry: telemetry, ultraFastTelemetry: nil
        )
    }

    private func stepSelfWeaver(
        state: inout SelfWeaverLoopState,
        l0Drafter: PHOTONLevel0DFlashDrafter,
        inputs: PHOTONSpeculativeStackInputs,
        depthCap: Int,
        eosTokenId: Int?
    ) throws(BasaltError) -> Bool {
        if depthCap <= 0 {
            let hidden = drafter.forwardSingleStepHidden(
                token: state.pending, caches: state.caches, mode: state.mode
            )
            let nextTok = greedyLogitToken(drafter.projectLogits(hidden)[0, -1, 0...])
            state.generated.append(nextTok)
            state.pending = nextTok
            return eosTokenId == nextTok
        }
        var roundConfig = inputs.weaverConfig
        roundConfig.maxDepth = Swift.min(roundConfig.maxDepth ?? depthCap, depthCap)
        let draft = try drafter.draftWeaverTree(
            anchorToken: state.pending, drafter: l0Drafter, weaver: inputs.weaver,
            caches: state.caches, config: roundConfig
        )
        let result = try drafter.verifyWeaverTree(
            draft: draft, caches: state.caches, mode: state.mode,
            sampling: .greedy, completeBoundary: true
        )
        let rawEmitted = result.nextPendingToken.map { result.acceptedDraftTokens + [$0] } ?? result.acceptedDraftTokens
        let truncated = Self.truncateAtEOS(rawEmitted, eosTokenId: eosTokenId)
        state.rounds += 1
        state.drafted += Swift.max(0, draft.topology.maxDepth)
        let acceptedRound = truncated.hitEOS ? Swift.min(result.acceptedDraftCount, truncated.tokens.count) : result.acceptedDraftCount
        state.accepted += acceptedRound
        if draft.topology.maxDepth > 0 { state.draftLengthsUsed.append(draft.topology.maxDepth) }
        state.generated.append(contentsOf: truncated.tokens)
        if let last = truncated.tokens.last { state.pending = last }
        return truncated.hitEOS
    }

}

extension PHOTONSpeculativeDrafter {
    private func runExternalWeaver(
        promptTokens: [Int], maxNewTokens: Int, l0Drafter: PHOTONLevel0DFlashDrafter,
        inputs: PHOTONSpeculativeStackInputs, eosTokenId: Int?, draftChunkK: Int
    ) throws(BasaltError) -> PHOTONSpeculativeStackResult {
        var session = try beginSession(promptTokens: promptTokens, mode: inputs.mode, verificationMode: .greedy)
        if session.targetState != nil {
            throw .invalidRequestStructure(details: "External Weaver verification does not yet support stateful hybrid targets")
        }
        if eosTokenId != session.anchor {
            while session.generatedTokens.count < maxNewTokens {
                let remaining = maxNewTokens - session.generatedTokens.count
                if remaining == 1 { try stepFinalSingleToken(session: &session, mode: .greedy); break }
                let cap = Swift.min(remaining - 1, draftChunkK)
                if try stepExternalWeaver(session: &session, l0Drafter: l0Drafter, inputs: inputs, depthCap: cap, eosTokenId: eosTokenId) { break }
            }
        }
        return PHOTONSpeculativeStackResult(
            mode: .weaver, tokens: session.allTokens, generatedTokens: session.generatedTokens,
            draftLengthsUsed: session.budgetState.draftLengthsUsed,
            telemetry: PHOTONSpeculativeDecodeCore.telemetry(
                from: session.budgetState, emittedCount: session.generatedTokens.count
            ),
            ultraFastTelemetry: nil
        )
    }

    private func stepExternalWeaver(
        session: inout PHOTONSpeculativeSession,
        l0Drafter: PHOTONLevel0DFlashDrafter,
        inputs: PHOTONSpeculativeStackInputs,
        depthCap: Int,
        eosTokenId: Int?
    ) throws(BasaltError) -> Bool {
        var roundConfig = inputs.weaverConfig
        roundConfig.maxDepth = Swift.min(roundConfig.maxDepth ?? depthCap, depthCap)
        let draft = try drafter.draftWeaverTree(
            anchorToken: session.anchor, drafter: l0Drafter, weaver: inputs.weaver,
            caches: session.drafterCaches, config: roundConfig
        )
        let needsSnapshot = eosTokenId != nil && session.requiresSnapshot(beforeWriting: draft.topology.maxDepth + 1)
        let savedTarget = needsSnapshot ? session.targetCache.map { $0.copy() } : nil
        let savedState = session.targetState
        let outcome = try HybridTreeVerifier.verify(
            model: target, topology: draft.topology, cache: session.targetCache,
            mode: .greedy, useMetal: config.useMetal
        )
        let truncated = Self.truncateAtEOS(outcome.emittedTokens, eosTokenId: eosTokenId)
        let effectiveAccepted = truncated.hitEOS
            ? Swift.min(outcome.acceptedCount, Swift.max(0, truncated.tokens.count - 1))
            : outcome.acceptedCount
        let committedPrefix = [session.anchor] + Array(outcome.verification.acceptedDraftTokens.prefix(effectiveAccepted))
        if truncated.hitEOS {
            let extra = Swift.max(0, outcome.emittedTokens.count - truncated.tokens.count)
            rewindTargetCache(
                session: &session, savedTarget: savedTarget, savedState: savedState,
                committedTokens: committedPrefix, trimCount: extra
            )
        }
        for token in committedPrefix {
            _ = drafter.forwardSingleStepHidden(token: token, caches: session.drafterCaches, mode: session.decodingMode)
        }
        eval(session.targetCache.flatMap { $0.innerState() } + session.drafterCaches.flatMap { $0.innerState() })
        session.budgetState.observeRound(
            accepted: effectiveAccepted, drafted: Swift.max(0, draft.topology.maxDepth),
            verifiedCount: draft.topology.nodeCount, config: config
        )
        session.generatedTokens.append(contentsOf: truncated.tokens)
        session.allTokens.append(contentsOf: truncated.tokens)
        session.totalEmittedTokens += truncated.tokens.count
        if let last = truncated.tokens.last { session.anchor = last }
        return truncated.hitEOS
    }


    private func greedyLogitToken(_ rowLogits: MLXArray) -> Int {
        let id = MLX.argMax(rowLogits, axis: -1)
        eval(id)
        return Int(id.item(Int32.self))
    }

    private static func truncateAtEOS(
        _ tokens: [Int],
        eosTokenId: Int?
    ) -> (tokens: [Int], hitEOS: Bool) {
        guard let eosTokenId, let eosIndex = tokens.firstIndex(of: eosTokenId) else {
            return (tokens, false)
        }
        return (Array(tokens[...eosIndex]), true)
    }
}
