import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM

package struct PHOTONSpeculativeConfig: Sendable, Equatable {
    package static let supportedDraftLengths = [4, 8, 16]

    package var minDraftLength: Int
    package var maxDraftLength: Int
    package var initialDraftLength: Int
    package var decodingMode: PHOTONDecodingMode?
    package var chunkAlignDrafts: Bool
    package var useMetal: Bool
    package var emaSmoothing: Double = SpeculativeAcceptanceEMA.defaultSmoothing
    package var lowAcceptanceThreshold: Double = 0.45
    package var highAcceptanceThreshold: Double = 0.78

    package init(
        minDraftLength: Int = 4, maxDraftLength: Int = 16, initialDraftLength: Int = 8,
        decodingMode: PHOTONDecodingMode? = nil, chunkAlignDrafts: Bool = true, useMetal: Bool = true
    ) {
        let clampedMin = PHOTONSpeculativeDecodeCore.snapDraftTier(minDraftLength)
        let clampedMax = max(clampedMin, PHOTONSpeculativeDecodeCore.snapDraftTier(maxDraftLength))
        self.minDraftLength = clampedMin
        self.maxDraftLength = clampedMax
        self.initialDraftLength = min(clampedMax, max(clampedMin, PHOTONSpeculativeDecodeCore.snapDraftTier(initialDraftLength)))
        self.decodingMode = decodingMode
        self.chunkAlignDrafts = chunkAlignDrafts
        self.useMetal = useMetal
    }
}

package struct PHOTONSpeculativeVerifyResult: Sendable, Equatable {
    package let acceptedDraftCount: Int
    package let bonusToken: Int
    package let emittedTokens: [Int]
    package let targetTrimCount: Int
    package let drafterCommittedOffset: Int
}

package struct PHOTONSpeculativeRunResult: Sendable, Equatable {
    package let tokens: [Int]
    package let generatedTokens: [Int]
    package let telemetry: SpeculativeDecodingTelemetry
    package let draftLengthsUsed: [Int]
}

package struct PHOTONSpeculativeBudgetState: Sendable, Equatable {
    package private(set) var currentDraftLength: Int
    package private(set) var acceptanceEMA: SpeculativeAcceptanceEMA
    package private(set) var rounds = 0
    package private(set) var totalDrafted = 0
    package private(set) var totalAccepted = 0
    package private(set) var targetCalls = 0
    package private(set) var draftCalls = 0
    package private(set) var verifiedPositions = 0
    package private(set) var draftLengthsUsed: [Int] = []

    package init(config: PHOTONSpeculativeConfig = .init()) {
        self.currentDraftLength = config.initialDraftLength
        self.acceptanceEMA = SpeculativeAcceptanceEMA(initial: 0.5, smoothing: config.emaSmoothing)
    }

    package func nextDraftLength(chunkFactor: Int, remainingNewTokens: Int, config: PHOTONSpeculativeConfig) -> Int {
        guard remainingNewTokens > 1 else { return 0 }
        let maxAllowed = remainingNewTokens - 1
        let tier = PHOTONSpeculativeDecodeCore.alignedDraftTier(
            currentDraftLength, chunkFactor: chunkFactor, config: config
        )
        if maxAllowed >= tier { return tier }
        for candidate in PHOTONSpeculativeConfig.supportedDraftLengths.reversed() {
            if candidate >= config.minDraftLength && candidate <= maxAllowed { return candidate }
        }
        return maxAllowed
    }

    package mutating func observeRound(accepted: Int, drafted: Int, verifiedCount: Int, config: PHOTONSpeculativeConfig) {
        rounds += 1
        totalDrafted += max(0, drafted)
        totalAccepted += max(0, accepted)
        targetCalls += 1
        draftCalls += max(0, drafted)
        verifiedPositions += max(0, verifiedCount)
        if drafted > 0 { draftLengthsUsed.append(drafted) }
        acceptanceEMA.observe(accepted: accepted, drafted: drafted)
        let tiers = PHOTONSpeculativeConfig.supportedDraftLengths.filter {
            $0 >= config.minDraftLength && $0 <= config.maxDraftLength
        }
        guard let idx = tiers.firstIndex(of: currentDraftLength) else {
            currentDraftLength = config.minDraftLength
            return
        }
        if (drafted > 0 && accepted == drafted) || acceptanceEMA.value >= config.highAcceptanceThreshold {
            currentDraftLength = tiers[min(tiers.count - 1, idx + 1)]
        } else if accepted == 0 || acceptanceEMA.value < config.lowAcceptanceThreshold {
            currentDraftLength = tiers[max(0, idx - 1)]
        }
    }
}

package enum PHOTONSpeculativeDecodeCore: Sendable {
    package static func snapDraftTier(_ value: Int) -> Int {
        PHOTONSpeculativeConfig.supportedDraftLengths.min { abs($0 - value) < abs($1 - value) } ?? 4
    }

    package static func alignedDraftTier(_ tier: Int, chunkFactor: Int, config: PHOTONSpeculativeConfig) -> Int {
        let clamped = min(config.maxDraftLength, max(config.minDraftLength, snapDraftTier(tier)))
        guard config.chunkAlignDrafts, chunkFactor > 1 else { return clamped }
        let tiers = PHOTONSpeculativeConfig.supportedDraftLengths.filter {
            $0 >= config.minDraftLength && $0 <= config.maxDraftLength
        }
        return tiers.first { $0 >= clamped && $0.isMultiple(of: chunkFactor) } ?? clamped
    }

    package static func validateVocabParity(
        drafterVocabSize: Int, targetVocabSize: Int, tokenizersMatch: Bool = true
    ) throws(BasaltError) {
        guard drafterVocabSize > 0, targetVocabSize > 0 else {
            throw .modelConfigurationInvalid(path: "photon-speculative-drafter", reason: "Invalid vocabulary size (drafter=\(drafterVocabSize), target=\(targetVocabSize))")
        }
        guard drafterVocabSize == targetVocabSize else {
            throw .modelConfigurationInvalid(path: "photon-speculative-drafter", reason: "Vocabulary size mismatch between PHOTON drafter (\(drafterVocabSize)) and target model (\(targetVocabSize))")
        }
        guard tokenizersMatch else {
            throw .modelConfigurationInvalid(path: "photon-speculative-drafter", reason: "Tokenizer fingerprint mismatch between PHOTON drafter and target model")
        }
    }

    package static func buildLinearTopology(anchorToken: Int, draftTokens: [Int]) throws(BasaltError) -> DynamicTreeTopology {
        var parents = [-1]
        parents.reserveCapacity(1 + draftTokens.count)
        for index in 0 ..< draftTokens.count { parents.append(index) }
        do {
            return try DynamicTreeTopology.compile(parentOf: parents, tokens: [anchorToken] + draftTokens)
        } catch {
            throw .inferenceError("Failed to compile PHOTON speculative topology: \(error)")
        }
    }

    package static func verifyGreedy(
        anchorToken: Int, draftTokens: [Int], targetArgmaxTokens: [Int], anchorBaseOffset: Int
    ) throws(BasaltError) -> PHOTONSpeculativeVerifyResult {
        let topology = try buildLinearTopology(anchorToken: anchorToken, draftTokens: draftTokens)
        let needed = topology.nodeCount
        guard targetArgmaxTokens.count >= needed else {
            throw .inferenceError("Target logits length \(targetArgmaxTokens.count) below \(needed)")
        }
        let outcome: DynamicTreeVerificationResult
        do {
            outcome = try DynamicTreeVerifierCore.verifyGreedy(topology: topology, targetArgmaxTokens: Array(targetArgmaxTokens.prefix(needed)))
        } catch {
            throw .inferenceError("PHOTON speculative greedy verification failed: \(error)")
        }
        return PHOTONSpeculativeVerifyResult(
            acceptedDraftCount: outcome.acceptedDraftCount, bonusToken: outcome.bonusToken,
            emittedTokens: outcome.emittedTokens, targetTrimCount: max(0, draftTokens.count - outcome.acceptedDraftCount),
            drafterCommittedOffset: anchorBaseOffset + outcome.committedNodeCount
        )
    }

    package static func telemetry(from state: PHOTONSpeculativeBudgetState, emittedCount: Int) -> SpeculativeDecodingTelemetry {
        SpeculativeDecodingTelemetry(
            roundCount: state.rounds, draftTokenCount: state.totalDrafted,
            acceptedDraftTokenCount: state.totalAccepted, targetModelCallCount: state.targetCalls,
            draftModelCallCount: state.draftCalls, targetVerifiedTokenCount: state.verifiedPositions,
            emittedTokenCount: emittedCount
        )
    }
}

package struct PHOTONSpeculativeSession {
    package var targetCache: [any KVCache]
    package var targetState: LMOutput.State?
    package var drafterCaches: [PHOTONLevelCache]
    package var anchor: Int
    package var allTokens: [Int]
    package var generatedTokens: [Int]
    package var totalEmittedTokens: Int
    package var budgetState: PHOTONSpeculativeBudgetState
    package let decodingMode: PHOTONDecodingMode

    func requiresSnapshot(beforeWriting count: Int) -> Bool {
        targetCache.contains { $0.isSnapshotOnly || !$0.isTrimmable(after: count) }
    }
}

package final class PHOTONSpeculativeDrafter {
    package let drafter: PHOTONModel
    package let target: any LanguageModel
    package let config: PHOTONSpeculativeConfig

    package init(
        drafter: PHOTONModel, target: any LanguageModel, config: PHOTONSpeculativeConfig = .init(),
        drafterTokenizer: (any Tokenizer)? = nil, targetTokenizer: (any Tokenizer)? = nil
    ) throws(BasaltError) {
        try Self.validateVocabParity(drafter: drafter, target: target, drafterTokenizer: drafterTokenizer, targetTokenizer: targetTokenizer)
        self.drafter = drafter
        self.target = target
        self.config = config
    }

    package static func isPHOTONDrafterDirectory(_ directory: URL) -> Bool {
        guard let modelType = ModelCache.config(at: directory)?["model_type"] as? String else { return false }
        return PHOTONConfiguration.supportedModelTypes.contains(modelType.lowercased())
    }

    package static func fitsPHOTONDrafter(directory: URL, targetVocabSize: Int) -> Bool {
        guard targetVocabSize > 0, isPHOTONDrafterDirectory(directory),
              let data = try? Data(contentsOf: directory.appending(component: "config.json")),
              let cfg = try? JSONDecoder.json5().decode(PHOTONConfiguration.self, from: data).validated()
        else { return false }
        return cfg.vocabSize == targetVocabSize
    }

    package static func resolveVocabularySize(_ model: any LanguageModel) -> Int {
        if let photon = model as? PHOTONModel { return photon.vocabularySize }
        if let gemma4 = Gemma4AssistantDrafter.textConfiguration(of: model) { return gemma4.vocabularySize }
        let modules = (model as Module).namedModules().map {
            (name: $0.0.split(separator: ".").last.map(String.init) ?? "", module: $0.1)
        }
        for entry in modules where entry.name == "lm_head" {
            if let qLinear = entry.module as? QuantizedLinear { return qLinear.scales.dim(0) }
            if let linear = entry.module as? Linear { return linear.weight.dim(0) }
        }
        for entry in modules where ["embed_tokens", "decoder_embed_tokens", "embeddings"].contains(entry.name) {
            if let qEmb = entry.module as? QuantizedEmbedding { return qEmb.scales.dim(0) }
            if let emb = entry.module as? Embedding { return emb.weight.dim(0) }
        }
        return MLXInferenceEngine.vocabularySize(model)
    }

    package static func validateVocabParity(
        drafter: PHOTONModel, target: any LanguageModel,
        drafterTokenizer: (any Tokenizer)? = nil, targetTokenizer: (any Tokenizer)? = nil
    ) throws(BasaltError) {
        let tokenizersMatch = if let dTok = drafterTokenizer, let tTok = targetTokenizer {
            MLXInferenceEngine.tokenizerFingerprint(dTok) == MLXInferenceEngine.tokenizerFingerprint(tTok)
        } else {
            true
        }
        try PHOTONSpeculativeDecodeCore.validateVocabParity(
            drafterVocabSize: drafter.vocabularySize, targetVocabSize: resolveVocabularySize(target), tokenizersMatch: tokenizersMatch
        )
    }
}

extension PHOTONSpeculativeDrafter {
    package func beginSession(
        promptTokens: [Int], mode: PHOTONDecodingMode? = nil, verificationMode: HybridTreeVerificationMode = .greedy
    ) throws(BasaltError) -> PHOTONSpeculativeSession {
        guard !promptTokens.isEmpty else {
            throw BasaltError.invalidRequestStructure(details: "Prompt tokens must not be empty")
        }
        try HybridTreeVerifier.validateSingleTokenMode(verificationMode)
        let rawMode = mode ?? config.decodingMode ?? drafter.configuration.decodingMode
        let effectiveMode: PHOTONDecodingMode = drafter.configuration.levels == 1 ? .hierGen : rawMode
        let targetCache: [any KVCache]
        let drafterCaches: [PHOTONLevelCache]
        do {
            targetCache = try target.newCache(parameters: nil)
            drafterCaches = drafter.resolveLevelCaches(try drafter.newCache(parameters: nil))
        } catch {
            throw BasaltError.inferenceError("Failed to allocate speculative caches: \(error)")
        }
        let promptTensor = MLXArray(promptTokens.map(Int32.init)).reshaped(1, promptTokens.count)
        let targetOut = target(LMInput.Text(tokens: promptTensor), cache: targetCache, state: nil)
        let firstToken = try sampleSessionToken(
            logits: targetOut.logits[0, -1, 0...], emittedOffset: 0, mode: verificationMode
        )
        try prefillDrafter(promptTokens: promptTokens, caches: drafterCaches, mode: effectiveMode)
        eval(targetCache.flatMap { $0.innerState() } + drafterCaches.flatMap { $0.innerState() })
        return PHOTONSpeculativeSession(
            targetCache: targetCache, targetState: targetOut.state, drafterCaches: drafterCaches,
            anchor: firstToken, allTokens: promptTokens + [firstToken], generatedTokens: [firstToken],
            totalEmittedTokens: 1, budgetState: PHOTONSpeculativeBudgetState(config: config), decodingMode: effectiveMode
        )
    }

    package func generate(
        promptTokens: [Int], maxNewTokens: Int, eosTokenId: Int? = nil,
        mode: PHOTONDecodingMode? = nil, verificationMode: HybridTreeVerificationMode = .greedy
    ) throws(BasaltError) -> PHOTONSpeculativeRunResult {
        try HybridTreeVerifier.validateSingleTokenMode(verificationMode)
        guard maxNewTokens > 0 else {
            return PHOTONSpeculativeRunResult(tokens: promptTokens, generatedTokens: [], telemetry: SpeculativeDecodingTelemetry(), draftLengthsUsed: [])
        }
        var session = try beginSession(promptTokens: promptTokens, mode: mode, verificationMode: verificationMode)
        try runLoop(session: &session, maxNewTokens: maxNewTokens, eosTokenId: eosTokenId, mode: verificationMode)
        return buildRunResult(from: session)
    }

    package func continueTurn(
        session: inout PHOTONSpeculativeSession, userPromptTokens: [Int], maxNewTokens: Int,
        eosTokenId: Int? = nil, mode: HybridTreeVerificationMode = .greedy
    ) throws(BasaltError) -> PHOTONSpeculativeRunResult {
        try HybridTreeVerifier.validateSingleTokenMode(mode)
        guard maxNewTokens > 0 else {
            return PHOTONSpeculativeRunResult(tokens: session.allTokens, generatedTokens: [], telemetry: SpeculativeDecodingTelemetry(), draftLengthsUsed: [])
        }
        let turnTensor = MLXArray(([session.anchor] + userPromptTokens).map(Int32.init)).reshaped(1, 1 + userPromptTokens.count)
        let targetOut = target(LMInput.Text(tokens: turnTensor), cache: session.targetCache, state: session.targetState)
        let firstToken = try sampleSessionToken(
            logits: targetOut.logits[0, -1, 0...], emittedOffset: session.totalEmittedTokens, mode: mode
        )
        session.targetState = targetOut.state
        _ = drafter.forward(turnTensor, cache: session.drafterCaches, mode: session.decodingMode)
        eval(session.targetCache.flatMap { $0.innerState() } + session.drafterCaches.flatMap { $0.innerState() })
        session.anchor = firstToken
        session.allTokens.append(contentsOf: userPromptTokens + [firstToken])
        session.generatedTokens = [firstToken]
        session.totalEmittedTokens += 1
        try runLoop(session: &session, maxNewTokens: maxNewTokens, eosTokenId: eosTokenId, mode: mode)
        return buildRunResult(from: session)
    }

    private func buildRunResult(from session: PHOTONSpeculativeSession) -> PHOTONSpeculativeRunResult {
        PHOTONSpeculativeRunResult(
            tokens: session.allTokens, generatedTokens: session.generatedTokens,
            telemetry: PHOTONSpeculativeDecodeCore.telemetry(from: session.budgetState, emittedCount: session.generatedTokens.count),
            draftLengthsUsed: session.budgetState.draftLengthsUsed
        )
    }
}

extension PHOTONSpeculativeDrafter {
    package func prefillDrafter(promptTokens: [Int], caches: [PHOTONLevelCache], mode: PHOTONDecodingMode) throws(BasaltError) {
        if mode == .recGen {
            let input = LMInput(tokens: MLXArray(promptTokens.map(Int32.init)))
            var state = LMOutput.State()
            state[PHOTONModel.decodingModeStateKey] = .recGen
            do {
                let prepared = try drafter.prepare(input, cache: caches, state: state, prefill: PrefillParameters())
                if case .tokens(let remaining) = prepared {
                    _ = drafter.forward(remaining.tokens, cache: caches, mode: .recGen)
                }
            } catch {
                throw .inferenceError("PHOTON drafter prepare failed: \(error)")
            }
            return
        }
        let tensor = MLXArray(promptTokens.map(Int32.init)).reshaped(1, promptTokens.count)
        if drafter.supportsVectorizedHierGenPrefill(firstOffset: caches.first?.offset ?? -1, totalTokens: promptTokens.count, mode: .hierGen) {
            do {
                _ = try drafter.prefillVectorizedHierGen(
                    text: LMInput.Text(tokens: tensor), total: promptTokens.count,
                    levelCaches: caches, state: nil, prefill: PrefillParameters(), releaseLowerEncoders: false
                )
            } catch {
                throw .inferenceError("PHOTON drafter prefill failed: \(error)")
            }
            return
        }
        _ = drafter.forward(tensor, cache: caches, mode: .hierGen)
    }

    private func runLoop(
        session: inout PHOTONSpeculativeSession, maxNewTokens: Int, eosTokenId: Int?, mode: HybridTreeVerificationMode
    ) throws(BasaltError) {
        if eosTokenId == session.anchor || session.generatedTokens.count >= maxNewTokens { return }
        while session.generatedTokens.count < maxNewTokens {
            let remaining = maxNewTokens - session.generatedTokens.count
            if try stepRound(session: &session, remainingNewTokens: remaining, eosTokenId: eosTokenId, mode: mode) { break }
        }
    }

    package func stepRound(
        session: inout PHOTONSpeculativeSession, remainingNewTokens: Int,
        eosTokenId: Int? = nil, mode: HybridTreeVerificationMode = .greedy
    ) throws(BasaltError) -> Bool {
        try HybridTreeVerifier.validateSingleTokenMode(mode)
        guard remainingNewTokens > 0 else { return true }
        if remainingNewTokens == 1 {
            try stepFinalSingleToken(session: &session, mode: mode)
            return eosTokenId == session.anchor
        }
        let chunk0 = drafter.configuration.chunkFactors.first ?? 1
        let draftCount = session.budgetState.nextDraftLength(chunkFactor: chunk0, remainingNewTokens: remainingNewTokens, config: config)
        let (draftTokens, snapshots) = draftBlock(anchorToken: session.anchor, count: draftCount, caches: session.drafterCaches, mode: session.decodingMode)
        return try verifyAndCommit(session: &session, draftTokens: draftTokens, stepSnapshots: snapshots, eosTokenId: eosTokenId, mode: mode)
    }

    package func draftBlock(
        anchorToken: Int,
        count: Int,
        caches: [PHOTONLevelCache],
        mode: PHOTONDecodingMode
    ) -> (tokens: [Int], stepSnapshots: [Int: PHOTONCacheSnapshot]) {
        guard count > 0 else { return ([], [:]) }
        let chunk0 = max(1, drafter.configuration.chunkFactors.first ?? 1)
        var drafted: [Int] = []
        drafted.reserveCapacity(count)
        var snapshots: [Int: PHOTONCacheSnapshot] = [:]
        if let startOffset = caches.first?.offset { snapshots[startOffset] = caches.captureSnapshot() }
        var current = anchorToken
        for _ in 0 ..< count {
            let hidden = drafter.forwardSingleStepHidden(token: current, caches: caches, mode: mode)
            let nextTensor = MLX.argMax(drafter.projectLogits(hidden)[0, -1, 0...], axis: -1)
            eval(nextTensor)
            let nextToken = Int(nextTensor.item(Int32.self))
            drafted.append(nextToken)
            if let offset = caches.first?.offset, (offset + 1).isMultiple(of: chunk0) {
                snapshots[offset] = caches.captureSnapshot()
            }
            current = nextToken
        }
        return (drafted, snapshots)
    }

    package func rollbackDrafterCaches(
        _ caches: [PHOTONLevelCache],
        toOffset targetOffset: Int,
        snapshots: [Int: PHOTONCacheSnapshot],
        acceptedTokenIfFull: Int?,
        mode: PHOTONDecodingMode
    ) throws(BasaltError) {
        guard caches.count == drafter.configuration.levels, !caches.isEmpty, let currentOffset = caches.first?.offset, caches.allSatisfy({ $0.offset == currentOffset }) else {
            throw .inferenceError("PHOTON drafter rollback invalid live caches: count=\(caches.count) offsets=\(caches.map(\.offset))")
        }
        if targetOffset == currentOffset { return }
        if targetOffset == currentOffset + 1, let extra = acceptedTokenIfFull {
            _ = drafter.forwardSingleStepHidden(token: extra, caches: caches, mode: mode)
            guard caches.allSatisfy({ $0.offset == targetOffset }) else { throw .inferenceError("PHOTON drafter rollback +1 mismatch: \(caches.map(\.offset))") }
            return
        }
        guard targetOffset < currentOffset else { throw .inferenceError("PHOTON drafter rollback cannot advance from \(currentOffset) to \(targetOffset)") }
        if caches.trim(toTokenOffset: targetOffset) { return }
        if let snapshot = snapshots[targetOffset] {
            guard caches.restore(from: snapshot) else { throw .inferenceError("PHOTON drafter rollback failed: snapshot \(targetOffset) rejected") }
        } else if let candidate = snapshots.keys.filter({ $0 > targetOffset }).sorted().first(where: { snapshots[$0]?.canTrimExact(toTokenOffset: targetOffset) == true }),
                  let snapshot = snapshots[candidate] {
            guard caches.restore(from: snapshot), caches.trim(toTokenOffset: targetOffset) else { throw .inferenceError("PHOTON drafter rollback failed: candidate \(candidate) -> \(targetOffset)") }
        }
        guard caches.allSatisfy({ $0.offset == targetOffset }) else { throw .inferenceError("PHOTON drafter rollback failed: \(caches.map(\.offset)) != \(targetOffset)") }
    }
}

extension PHOTONSpeculativeDrafter {
    package func verify(
        topology: DynamicTreeTopology,
        targetCache: [any KVCache],
        drafterCaches: [PHOTONLevelCache],
        drafterSnapshots: [Int: PHOTONCacheSnapshot] = [:],
        drafterBaseOffset: Int,
        mode: HybridTreeVerificationMode = .greedy
    ) throws(BasaltError) -> HybridTreeVerificationOutcome {
        try Self.validateVocabParity(drafter: drafter, target: target)
        let outcome = try HybridTreeVerifier.verify(
            model: target, topology: topology, cache: targetCache, mode: mode, useMetal: config.useMetal
        )
        let committedOffset = drafterBaseOffset + outcome.committedNodeCount
        let fullLastToken = outcome.acceptedCount == max(0, topology.maxDepth)
            ? (outcome.verification.acceptedDraftTokens.last ?? topology.tokens.first)
            : nil
        let rawMode: PHOTONDecodingMode = drafterCaches.first?.encoderReleased == true
            ? .recGen
            : (config.decodingMode ?? drafter.configuration.decodingMode)
        let effectiveMode: PHOTONDecodingMode = drafter.configuration.levels == 1 ? .hierGen : rawMode
        try rollbackDrafterCaches(
            drafterCaches, toOffset: committedOffset, snapshots: drafterSnapshots,
            acceptedTokenIfFull: fullLastToken, mode: effectiveMode
        )
        eval(drafterCaches.flatMap { $0.innerState() })
        return outcome
    }

    @discardableResult
    package func verifyAndCommit(
        session: inout PHOTONSpeculativeSession,
        draftTokens: [Int],
        stepSnapshots: [Int: PHOTONCacheSnapshot],
        eosTokenId: Int?,
        mode: HybridTreeVerificationMode = .greedy
    ) throws(BasaltError) -> Bool {
        try validateRoundMode(mode, hasDrafts: !draftTokens.isEmpty)
        let baseOffset = (session.drafterCaches.first?.offset ?? 0) - draftTokens.count
        switch mode {
        case .greedy:
            return try verifyGreedyRound(
                session: &session, draftTokens: draftTokens, stepSnapshots: stepSnapshots, baseOffset: baseOffset, eosTokenId: eosTokenId
            )
        case .stochastic, .stochasticChildProbs, .philoxStochastic:
            let needsSnapshot = eosTokenId != nil && session.requiresSnapshot(beforeWriting: draftTokens.count + 1)
            let savedTarget = needsSnapshot ? session.targetCache.map { $0.copy() } : nil
            let savedState = session.targetState
            let topology = try PHOTONSpeculativeDecodeCore.buildLinearTopology(anchorToken: session.anchor, draftTokens: draftTokens)
            let resolvedMode = PHOTONSpeculativeDecodeCore.advanceVerificationMode(mode, emittedOffset: session.totalEmittedTokens)
            let outcome = try verify(
                topology: topology, targetCache: session.targetCache, drafterCaches: session.drafterCaches,
                drafterSnapshots: stepSnapshots, drafterBaseOffset: baseOffset, mode: resolvedMode
            )
            let eosSplit = splitAtEOS(outcome.emittedTokens, eosTokenId: eosTokenId)
            let effectiveAccepted = eosSplit.hitEOS ? min(outcome.acceptedCount, max(0, eosSplit.tokens.count - 1)) : outcome.acceptedCount
            if eosSplit.hitEOS {
                let extra = max(0, outcome.emittedTokens.count - eosSplit.tokens.count)
                rewindTargetCache(
                    session: &session, savedTarget: savedTarget, savedState: savedState,
                    committedTokens: [session.anchor] + Array(draftTokens.prefix(effectiveAccepted)), trimCount: extra
                )
                try rollbackDrafterCaches(
                    session.drafterCaches, toOffset: baseOffset + eosSplit.tokens.count, snapshots: stepSnapshots,
                    acceptedTokenIfFull: nil, mode: session.decodingMode
                )
                eval(session.targetCache.flatMap { $0.innerState() } + session.drafterCaches.flatMap { $0.innerState() })
            }
            return applyOutcome(
                session: &session, accepted: effectiveAccepted, emitted: eosSplit.tokens,
                draftCount: draftTokens.count, eosTokenId: eosTokenId
            )
        }
    }

    private func verifyGreedyRound(
        session: inout PHOTONSpeculativeSession,
        draftTokens: [Int],
        stepSnapshots: [Int: PHOTONCacheSnapshot],
        baseOffset: Int,
        eosTokenId: Int?
    ) throws(BasaltError) -> Bool {
        let fed = [session.anchor] + draftTokens
        let needsSnapshot = session.requiresSnapshot(beforeWriting: fed.count)
        let savedTarget = needsSnapshot ? session.targetCache.map { $0.copy() } : nil
        let savedState = session.targetState
        let out = target(LMInput.Text(tokens: MLXArray(fed.map(Int32.init)).reshaped(1, fed.count)), cache: session.targetCache, state: session.targetState)
        session.targetState = out.state
        let argmaxTensor = MLX.argMax(out.logits[0], axis: -1)
        eval(argmaxTensor)
        let result = try PHOTONSpeculativeDecodeCore.verifyGreedy(
            anchorToken: session.anchor, draftTokens: draftTokens,
            targetArgmaxTokens: argmaxTensor.asArray(Int32.self).map(Int.init), anchorBaseOffset: baseOffset
        )
        let eosSplit = splitAtEOS(result.emittedTokens, eosTokenId: eosTokenId)
        let effectiveAccepted = eosSplit.hitEOS ? min(result.acceptedDraftCount, max(0, eosSplit.tokens.count - 1)) : result.acceptedDraftCount
        rewindTargetCache(
            session: &session, savedTarget: savedTarget, savedState: savedState,
            committedTokens: Array(fed.prefix(effectiveAccepted + 1)), trimCount: max(0, draftTokens.count - effectiveAccepted)
        )
        try rollbackDrafterCaches(
            session.drafterCaches, toOffset: baseOffset + effectiveAccepted + 1, snapshots: stepSnapshots,
            acceptedTokenIfFull: effectiveAccepted == draftTokens.count ? (draftTokens.last ?? session.anchor) : nil, mode: session.decodingMode
        )
        eval(session.targetCache.flatMap { $0.innerState() } + session.drafterCaches.flatMap { $0.innerState() })
        return applyOutcome(
            session: &session, accepted: effectiveAccepted, emitted: eosSplit.tokens, draftCount: draftTokens.count, eosTokenId: eosTokenId
        )
    }

    func rewindTargetCache(
        session: inout PHOTONSpeculativeSession,
        savedTarget: [any KVCache]?,
        savedState: LMOutput.State?,
        committedTokens: [Int],
        trimCount: Int
    ) {
        guard trimCount > 0 else { return }
        if let savedTarget {
            session.targetCache = savedTarget
            session.targetState = savedState
            let replayTensor = MLXArray(committedTokens.map(Int32.init)).reshaped(1, committedTokens.count)
            session.targetState = target(LMInput.Text(tokens: replayTensor), cache: session.targetCache, state: session.targetState).state
        } else {
            _ = trimPromptCache(session.targetCache, numTokens: trimCount)
        }
    }

    private func splitAtEOS(_ tokens: [Int], eosTokenId: Int?) -> (tokens: [Int], hitEOS: Bool) {
        guard let eosTokenId, let eosIndex = tokens.firstIndex(of: eosTokenId) else { return (tokens, false) }
        return (Array(tokens[...eosIndex]), true)
    }

    private func applyOutcome(
        session: inout PHOTONSpeculativeSession,
        accepted: Int,
        emitted: [Int],
        draftCount: Int,
        eosTokenId: Int?
    ) -> Bool {
        let split = splitAtEOS(emitted, eosTokenId: eosTokenId)
        session.budgetState.observeRound(accepted: accepted, drafted: draftCount, verifiedCount: 1 + draftCount, config: config)
        session.generatedTokens.append(contentsOf: split.tokens)
        session.allTokens.append(contentsOf: split.tokens)
        session.totalEmittedTokens += split.tokens.count
        if let last = split.tokens.last { session.anchor = last }
        return split.hitEOS
    }
}
