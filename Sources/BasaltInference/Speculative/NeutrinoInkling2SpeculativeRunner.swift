import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum NeutrinoSpeculativeError: Error, Sendable, Equatable, CustomStringConvertible {
    case emptyPrompt, invalidMaxNewTokens(Int), invalidMaxSteps(Int)
    case invalidTemperature(Float), invalidMinConfidence(Float), invalidTokenID(Int, vocabSize: Int)
    case incompatibleDraftHead(String), runtime(Inkling2NeutrinoRuntimeError), eagle3(NeutrinoEagle3Error)

    public var description: String {
        switch self {
        case .emptyPrompt: "Neutrino speculative decoding requires a non-empty prompt"
        case .invalidMaxNewTokens(let count): "Neutrino maxNewTokens \(count) must be >= 1"
        case .invalidMaxSteps(let steps): "Neutrino maxSteps \(steps) outside 1...\(NeutrinoEagle3DraftLimits.maxAllowedDraftTokens)"
        case .invalidTemperature(let temp): "Neutrino temperature \(temp) must be finite and >= 0"
        case .invalidMinConfidence(let conf): "Neutrino minConfidence \(conf) must be finite and in 0...1"
        case .invalidTokenID(let token, let vocab): "Neutrino token ID \(token) outside 0..<\(vocab)"
        case .incompatibleDraftHead(let reason): "Neutrino draft head incompatible with Inkling2Model: \(reason)"
        case .runtime(let err): err.description
        case .eagle3(let err): err.description
        }
    }
}

public struct NeutrinoSpeculativeOptions: Sendable, Equatable {
    public let maxNewTokens: Int, maxSteps: Int
    public let temperature: Float, seed: UInt64, minConfidence: Float
    public let eosTokenID: Int?

    public init(
        maxNewTokens: Int = 16,
        maxSteps: Int = NeutrinoEagle3DraftLimits.maxAllowedDraftTokens,
        temperature: Float = 0,
        seed: UInt64 = 0,
        minConfidence: Float = 0,
        eosTokenID: Int? = nil
    ) {
        (self.maxNewTokens, self.maxSteps, self.temperature) = (maxNewTokens, maxSteps, temperature)
        (self.seed, self.minConfidence, self.eosTokenID) = (seed, minConfidence, eosTokenID)
    }

    public func validated() throws(NeutrinoSpeculativeError) -> NeutrinoSpeculativeOptions {
        guard maxNewTokens >= 1 else { throw .invalidMaxNewTokens(maxNewTokens) }
        guard (1 ... NeutrinoEagle3DraftLimits.maxAllowedDraftTokens).contains(maxSteps) else { throw .invalidMaxSteps(maxSteps) }
        guard temperature.isFinite, temperature >= 0 else { throw .invalidTemperature(temperature) }
        guard minConfidence.isFinite, minConfidence >= 0, minConfidence <= 1 else { throw .invalidMinConfidence(minConfidence) }
        return self
    }
}

public struct NeutrinoTargetCacheOptions: Sendable, Equatable {
    public let useFermion4BitKV: Bool
    public let groupSize: Int, sinkTokens: Int, hotTailTokens: Int, maxDraftSteps: Int

    public init(
        useFermion4BitKV: Bool = true,
        groupSize: Int = 64,
        sinkTokens: Int = 0,
        hotTailTokens: Int = 0,
        maxDraftSteps: Int = NeutrinoEagle3DraftLimits.maxAllowedDraftTokens
    ) {
        (self.useFermion4BitKV, self.groupSize) = (useFermion4BitKV, groupSize)
        (self.sinkTokens, self.hotTailTokens, self.maxDraftSteps) = (sinkTokens, hotTailTokens, maxDraftSteps)
    }
}

public struct NeutrinoSpeculativeRunResult: Sendable, Equatable {
    public struct Telemetry: Sendable, Equatable {
        public let rounds, totalDraftedTokens, totalAcceptedTokens, totalRejectedTokens, targetTrimmedTokens, draftTrimmedTokens: Int

        public init(
            rounds: Int, totalDraftedTokens: Int, totalAcceptedTokens: Int,
            totalRejectedTokens: Int, targetTrimmedTokens: Int, draftTrimmedTokens: Int
        ) {
            (self.rounds, self.totalDraftedTokens, self.totalAcceptedTokens) = (rounds, totalDraftedTokens, totalAcceptedTokens)
            (self.totalRejectedTokens, self.targetTrimmedTokens, self.draftTrimmedTokens) = (totalRejectedTokens, targetTrimmedTokens, draftTrimmedTokens)
        }

        public var acceptanceRate: Double {
            totalDraftedTokens > 0 ? Double(totalAcceptedTokens) / Double(totalDraftedTokens) : 0
        }
    }

    public struct CacheAudit: Sendable, Equatable {
        public let finalTargetCacheOffset, finalDraftCacheOffset, snapshotRollbacks: Int
        public let draftCutoffTriggered: Bool
        public let targetFermionEstimatedBytes: Int

        public init(
            finalTargetCacheOffset: Int, finalDraftCacheOffset: Int, snapshotRollbacks: Int,
            draftCutoffTriggered: Bool, targetFermionEstimatedBytes: Int
        ) {
            (self.finalTargetCacheOffset, self.finalDraftCacheOffset, self.snapshotRollbacks) = (finalTargetCacheOffset, finalDraftCacheOffset, snapshotRollbacks)
            (self.draftCutoffTriggered, self.targetFermionEstimatedBytes) = (draftCutoffTriggered, targetFermionEstimatedBytes)
        }
    }

    public let generatedTokens: [Int]
    public let telemetry: Telemetry
    public let cacheAudit: CacheAudit

    public init(generatedTokens: [Int], telemetry: Telemetry, cacheAudit: CacheAudit) {
        (self.generatedTokens, self.telemetry, self.cacheAudit) = (generatedTokens, telemetry, cacheAudit)
    }

    public var rounds: Int { telemetry.rounds }
    public var totalDraftedTokens: Int { telemetry.totalDraftedTokens }
    public var totalAcceptedTokens: Int { telemetry.totalAcceptedTokens }
    public var totalRejectedTokens: Int { telemetry.totalRejectedTokens }
    public var targetTrimmedTokens: Int { telemetry.targetTrimmedTokens }
    public var draftTrimmedTokens: Int { telemetry.draftTrimmedTokens }
    public var acceptanceRate: Double { telemetry.acceptanceRate }
    public var finalTargetCacheOffset: Int { cacheAudit.finalTargetCacheOffset }
    public var finalDraftCacheOffset: Int { cacheAudit.finalDraftCacheOffset }
    public var snapshotRollbacks: Int { cacheAudit.snapshotRollbacks }
    public var draftCutoffTriggered: Bool { cacheAudit.draftCutoffTriggered }
    public var targetFermionEstimatedBytes: Int { cacheAudit.targetFermionEstimatedBytes }
}

public struct NeutrinoSpeculativeSession {
    struct InitialState {
        let firstToken: Int
        let lastFusedHidden: MLXArray
        let fuseChWeight: MLXArray?
        let draftRng: SplitMix64
        let verifyRng: SplitMix64
    }

    public let model: Inkling2Model
    public let draftHead: NeutrinoEagle3DraftHead
    public let options: NeutrinoSpeculativeOptions
    public private(set) var targetCaches: [any KVCache]
    public private(set) var draftCaches: [KVCacheSimple]
    public private(set) var generatedTokens: [Int]
    public private(set) var pendingToken: Int
    public private(set) var lastFusedHidden: MLXArray
    public private(set) var rounds = 0, totalDraftedTokens = 0, totalAcceptedTokens = 0, totalRejectedTokens = 0
    public private(set) var targetTrimmedTokens = 0, draftTrimmedTokens = 0, snapshotRollbacks = 0
    public private(set) var draftCutoffTriggered = false, hitEOS = false
    fileprivate let fuseChWeight: MLXArray?
    fileprivate var draftRng: SplitMix64, verifyRng: SplitMix64
    fileprivate var uncommittedDraftRolloutSlots = 0

    public var isFinished: Bool { hitEOS || generatedTokens.count >= options.maxNewTokens }
    public var remainingTokens: Int { max(0, options.maxNewTokens - generatedTokens.count) }
    public var currentContextLength: Int { (targetCaches.first?.offset ?? 0) + 1 }

    init(
        model: Inkling2Model, draftHead: NeutrinoEagle3DraftHead, options: NeutrinoSpeculativeOptions,
        targetCaches: [any KVCache], draftCaches: [KVCacheSimple], initialState: InitialState
    ) {
        (self.model, self.draftHead, self.options) = (model, draftHead, options)
        (self.targetCaches, self.draftCaches) = (targetCaches, draftCaches)
        (self.generatedTokens, self.pendingToken, self.lastFusedHidden) = ([initialState.firstToken], initialState.firstToken, initialState.lastFusedHidden)
        self.hitEOS = options.eosTokenID == initialState.firstToken
        (self.fuseChWeight, self.draftRng, self.verifyRng) = (initialState.fuseChWeight, initialState.draftRng, initialState.verifyRng)
    }

    public func buildResult() -> NeutrinoSpeculativeRunResult {
        var fermionBytes = 0
        for cache in targetCaches {
            if let fermion = cache as? Inkling2Fermion4BitKVCache { fermionBytes += fermion.estimatedBytes }
        }
        let telemetry = NeutrinoSpeculativeRunResult.Telemetry(
            rounds: rounds, totalDraftedTokens: totalDraftedTokens, totalAcceptedTokens: totalAcceptedTokens,
            totalRejectedTokens: totalRejectedTokens, targetTrimmedTokens: targetTrimmedTokens, draftTrimmedTokens: draftTrimmedTokens
        )
        let audit = NeutrinoSpeculativeRunResult.CacheAudit(
            finalTargetCacheOffset: targetCaches.first?.offset ?? 0, finalDraftCacheOffset: draftCaches.first?.offset ?? 0,
            snapshotRollbacks: snapshotRollbacks, draftCutoffTriggered: draftCutoffTriggered, targetFermionEstimatedBytes: fermionBytes
        )
        return NeutrinoSpeculativeRunResult(generatedTokens: generatedTokens, telemetry: telemetry, cacheAudit: audit)
    }
}

extension NeutrinoSpeculativeSession {
    public mutating func draftNext(maxSteps: Int? = nil) throws(NeutrinoSpeculativeError) -> NeutrinoDraftProposal {
        if uncommittedDraftRolloutSlots > 0 {
            draftTrimmedTokens += NeutrinoInkling2SpeculativeRunner.trimAll(draftCaches, count: uncommittedDraftRolloutSlots)
            uncommittedDraftRolloutSlots = 0
        }
        let ctxLen = currentContextLength
        guard draftHead.header.isDraftActive(contextLength: ctxLen) else {
            draftCutoffTriggered = true
            return NeutrinoDraftProposal(tokens: [], draftLogits: [], confidences: [], disabledByContextCutoff: true)
        }
        let effective = draftHead.header.effectiveDraftSteps(requested: maxSteps ?? options.maxSteps, contextLength: ctxLen)
        let steps = isFinished ? 0 : min(effective, remainingTokens - 1)
        guard steps > 0 else {
            return NeutrinoDraftProposal(tokens: [], draftLogits: [], confidences: [], disabledByContextCutoff: false)
        }
        var curHidden = lastFusedHidden
        var curEmbed = draftHead.embedTokens(MLXArray([Int32(pendingToken)]).reshaped(1, 1))
        var (tokens, logitsList, confidences) = ([Int](), [[Float]](), [Float]())
        tokens.reserveCapacity(steps)
        logitsList.reserveCapacity(steps)
        confidences.reserveCapacity(steps)
        for step in 0 ..< steps {
            curHidden = draftHead.stepHidden(hiddenState: curHidden, tokenEmbedding: curEmbed, caches: draftCaches)
            uncommittedDraftRolloutSlots = step + 1
            let logitsTensor = draftHead.draftLogits(from: curHidden)
            let confTensor = MLX.sigmoid(draftHead.confHead(draftHead.finalNorm(curHidden)).asType(.float32))
            eval(logitsTensor, confTensor)
            let localLogits = logitsTensor.reshaped(-1).asArray(Float.self)
            let conf = confTensor.reshaped(-1)[0].item(Float.self)
            let localToken = try NeutrinoInkling2SpeculativeRunner.sampleToken(
                logits: localLogits, temperature: options.temperature, rng: &draftRng, position: step
            )
            let (globalToken, alignedLogits) = NeutrinoInkling2SpeculativeRunner.alignToTargetVocab(
                localToken: localToken, localLogits: localLogits, draftHead: draftHead
            )
            tokens.append(globalToken)
            logitsList.append(alignedLogits)
            confidences.append(conf)
            if options.eosTokenID == globalToken || (options.minConfidence > 0 && conf < options.minConfidence) { break }
            if step + 1 < steps { curEmbed = draftHead.embedTokens(MLXArray([Int32(globalToken)]).reshaped(1, 1)) }
        }
        return NeutrinoDraftProposal(tokens: tokens, draftLogits: logitsList, confidences: confidences, disabledByContextCutoff: false)
    }

    public mutating func verifyAndRollback(
        proposal: NeutrinoDraftProposal
    ) throws(NeutrinoSpeculativeError) -> NeutrinoVerificationResult {
        guard !isFinished else { throw .eagle3(.invalidVerificationInput("session is finished")) }
        guard !proposal.isEmpty else { return try stepTargetOnly() }
        let maxDraft = NeutrinoEagle3DraftLimits.maxAllowedDraftTokens
        guard proposal.count <= maxDraft else { throw .eagle3(.excessiveDraftTokens(requested: proposal.count, maxAllowed: maxDraft)) }
        for token in proposal.tokens where token < 0 || token >= model.vocabularySize {
            throw .invalidTokenID(token, vocabSize: model.vocabularySize)
        }
        guard proposal.draftLogits.count == proposal.count,
              proposal.draftLogits.allSatisfy({ $0.count == model.vocabularySize })
        else { throw .eagle3(.invalidVerificationInput("draft logits shape mismatch")) }
        let verifyTokens = [pendingToken] + proposal.tokens
        let needsSnapshot = NeutrinoInkling2SpeculativeRunner.requiresSnapshotRollback(targetCaches, verifyCount: verifyTokens.count)
        let working = needsSnapshot ? targetCaches.map { $0.copy() } : targetCaches
        let verifyTensor = MLXArray(verifyTokens.map(Int32.init)).reshaped(1, verifyTokens.count)
        let verified = try NeutrinoInkling2SpeculativeRunner.captureAndFuse(
            model: model, tokens: verifyTensor, cache: working, draftHead: draftHead, fuseChWeight: fuseChWeight
        )
        let verification: NeutrinoVerificationResult
        var nextRng = verifyRng
        do throws(NeutrinoSpeculativeError) {
            let rows = try NeutrinoInkling2SpeculativeRunner.extractLogitRows(
                verified.logits, expectedSteps: verifyTokens.count, vocabSize: model.vocabularySize
            )
            verification = try NeutrinoInkling2SpeculativeRunner.verifyTokens(
                proposal: proposal, targetRows: rows, temperature: options.temperature, rng: &nextRng
            ).stopping(after: remainingTokens, eosTokenID: options.eosTokenID)
        } catch {
            if !needsSnapshot {
                _ = NeutrinoInkling2SpeculativeRunner.trimAll(targetCaches, count: verifyTokens.count)
            }
            throw error
        }
        let committedFused = try applyTargetRollback(
            verification: verification, verifyTokens: verifyTokens, verifiedFused: verified.fused, scratch: needsSnapshot ? working : nil
        )
        verifyRng = nextRng
        let cached = verification.cachedDraftCount
        syncDraftCaches(accepted: cached, acceptedTokens: Array(proposal.tokens.prefix(cached)), committedFused: committedFused)
        lastFusedHidden = committedFused[0..., cached ..< (cached + 1), 0...]
        commitEmitted(verification.emittedTokens, draftedCount: proposal.count, acceptedCount: verification.acceptedCount)
        evaluateSessionState()
        return verification
    }
}

extension NeutrinoSpeculativeSession {
    private mutating func stepTargetOnly() throws(NeutrinoSpeculativeError) -> NeutrinoVerificationResult {
        if uncommittedDraftRolloutSlots > 0 {
            draftTrimmedTokens += NeutrinoInkling2SpeculativeRunner.trimAll(draftCaches, count: uncommittedDraftRolloutSlots)
            uncommittedDraftRolloutSlots = 0
        }
        let stepTensor = MLXArray([Int32(pendingToken)]).reshaped(1, 1)
        let captured = try NeutrinoInkling2SpeculativeRunner.captureAndFuse(
            model: model, tokens: stepTensor, cache: targetCaches, draftHead: draftHead, fuseChWeight: fuseChWeight
        )
        let rows = try NeutrinoInkling2SpeculativeRunner.extractLogitRows(
            captured.logits, expectedSteps: 1, vocabSize: model.vocabularySize
        )
        let nextToken = try NeutrinoInkling2SpeculativeRunner.sampleToken(
            logits: rows[0], temperature: options.temperature, rng: &verifyRng, position: 0
        )
        if !draftCutoffTriggered {
            _ = draftHead.stepHidden(hiddenState: lastFusedHidden, tokenEmbedding: draftHead.embedTokens(stepTensor), caches: draftCaches)
        }
        lastFusedHidden = captured.fused[0..., 0 ..< 1, 0...]
        commitEmitted([nextToken], draftedCount: 0, acceptedCount: 0)
        evaluateSessionState()
        return NeutrinoVerificationResult(acceptedCount: 0, emittedTokens: [nextToken], draftedCount: 0)
    }

    private mutating func applyTargetRollback(
        verification: NeutrinoVerificationResult, verifyTokens: [Int], verifiedFused: MLXArray, scratch: [any KVCache]?
    ) throws(NeutrinoSpeculativeError) -> MLXArray {
        let rejected = verification.kvRollbackCount
        if rejected > 0 {
            if scratch != nil {
                let committed = Array(verifyTokens.prefix(verification.emittedTokens.count))
                let replayTensor = MLXArray(committed.map(Int32.init)).reshaped(1, committed.count)
                let replayed = try NeutrinoInkling2SpeculativeRunner.captureAndFuse(
                    model: model, tokens: replayTensor, cache: targetCaches, draftHead: draftHead, fuseChWeight: fuseChWeight
                )
                snapshotRollbacks += 1
                targetTrimmedTokens += rejected
                return replayed.fused
            }
            targetTrimmedTokens += NeutrinoInkling2SpeculativeRunner.trimAll(targetCaches, count: rejected)
        } else if let scratch {
            targetCaches = scratch
        }
        return verifiedFused[0..., 0 ..< verification.emittedTokens.count, 0...]
    }

    private mutating func syncDraftCaches(accepted: Int, acceptedTokens: [Int], committedFused: MLXArray) {
        if uncommittedDraftRolloutSlots > 0 {
            let speculativeSlots = uncommittedDraftRolloutSlots - 1
            if speculativeSlots > 0 {
                draftTrimmedTokens += NeutrinoInkling2SpeculativeRunner.trimAll(draftCaches, count: speculativeSlots)
            }
            uncommittedDraftRolloutSlots = 0
            if accepted > 0 {
                let accHidden = committedFused[0..., 0 ..< accepted, 0...]
                let accEmbeds = draftHead.embedTokens(MLXArray(acceptedTokens.map(Int32.init)).reshaped(1, accepted))
                _ = draftHead.stepHidden(hiddenState: accHidden, tokenEmbedding: accEmbeds, caches: draftCaches)
            }
            return
        }
        let syncTokens = [pendingToken] + acceptedTokens
        let syncHidden = accepted > 0
            ? MLX.concatenated([lastFusedHidden, committedFused[0..., 0 ..< accepted, 0...]], axis: 1)
            : lastFusedHidden
        let syncEmbeds = draftHead.embedTokens(MLXArray(syncTokens.map(Int32.init)).reshaped(1, syncTokens.count))
        _ = draftHead.stepHidden(hiddenState: syncHidden, tokenEmbedding: syncEmbeds, caches: draftCaches)
    }

    private mutating func commitEmitted(_ emitted: [Int], draftedCount: Int, acceptedCount: Int) {
        rounds += 1
        totalDraftedTokens += draftedCount
        totalAcceptedTokens += acceptedCount
        totalRejectedTokens += max(0, draftedCount - acceptedCount)
        for token in emitted {
            generatedTokens.append(token)
            pendingToken = token
            if let eos = options.eosTokenID, token == eos { hitEOS = true; break }
        }
    }

    private func evaluateSessionState() {
        eval(targetCaches.flatMap { $0.innerState() } + draftCaches.flatMap { $0.innerState() } + [lastFusedHidden])
    }
}

public enum NeutrinoInkling2SpeculativeRunner {
    public static func makeTargetCache(
        for model: Inkling2Model,
        options: NeutrinoTargetCacheOptions = NeutrinoTargetCacheOptions()
    ) -> [any KVCache] {
        let config = model.config
        let local = Set(config.localLayers)
        let clampedDraft = min(NeutrinoEagle3DraftLimits.maxAllowedDraftTokens, max(1, options.maxDraftSteps))
        let rewindCap = max(17, clampedDraft + 1)
        return config.visitOrder.flatMap { index -> [any KVCache] in
            let attention: any KVCache
            if local.contains(index) {
                attention = Inkling2WindowKVCache(window: config.slidingWindow)
            } else if options.useFermion4BitKV {
                attention = Inkling2Fermion4BitKVCache(
                    groupSize: options.groupSize, sinkTokens: options.sinkTokens, hotTailTokens: options.hotTailTokens
                )
            } else {
                attention = KVCacheSimple()
            }
            return [attention, ConvolutionStatesCache(slots: 4, stateLength: config.shortConvKernel - 1, maximumRewind: rewindCap)]
        }
    }

    public static func makeDraftCaches(for draftHead: NeutrinoEagle3DraftHead) -> [KVCacheSimple] {
        (0 ..< draftHead.header.numLayers).map { _ in KVCacheSimple() }
    }

    public static func startSession(
        model: Inkling2Model,
        draftHead: NeutrinoEagle3DraftHead,
        promptTokens: [Int],
        options: NeutrinoSpeculativeOptions = NeutrinoSpeculativeOptions(),
        targetCache: [any KVCache]? = nil,
        fuseChWeight: MLXArray? = nil
    ) throws(NeutrinoSpeculativeError) -> NeutrinoSpeculativeSession {
        let validOptions = try options.validated()
        try validateCompatibility(model: model, draftHead: draftHead, promptTokens: promptTokens, targetCache: targetCache)
        let targetCaches = targetCache ?? makeTargetCache(for: model, options: NeutrinoTargetCacheOptions(maxDraftSteps: validOptions.maxSteps))
        let draftCaches = makeDraftCaches(for: draftHead)
        var verifyRng = SplitMix64(seed: validOptions.seed)
        let draftRng = SplitMix64(seed: validOptions.seed ^ 0x9E37_79B9_7F4A_7C15)
        let promptTensor = MLXArray(promptTokens.map(Int32.init)).reshaped(1, promptTokens.count)
        let prefill = try captureAndFuse(
            model: model, tokens: promptTensor, cache: targetCaches, draftHead: draftHead, fuseChWeight: fuseChWeight
        )
        let lastLogits = try extractLastLogitRow(prefill.logits, vocabSize: model.vocabularySize)
        let firstToken = try sampleToken(logits: lastLogits, temperature: validOptions.temperature, rng: &verifyRng, position: 0)
        if promptTokens.count > 1 {
            let prefixHidden = prefill.fused[0..., 0 ..< (promptTokens.count - 1), 0...]
            let shifted = MLXArray(promptTokens.dropFirst().map(Int32.init)).reshaped(1, promptTokens.count - 1)
            _ = draftHead.stepHidden(hiddenState: prefixHidden, tokenEmbedding: draftHead.embedTokens(shifted), caches: draftCaches)
        }
        let lastHidden = prefill.fused[0..., (promptTokens.count - 1) ..< promptTokens.count, 0...]
        eval(targetCaches.flatMap { $0.innerState() } + draftCaches.flatMap { $0.innerState() } + [lastHidden])
        let initial = NeutrinoSpeculativeSession.InitialState(
            firstToken: firstToken, lastFusedHidden: lastHidden, fuseChWeight: fuseChWeight, draftRng: draftRng, verifyRng: verifyRng
        )
        return NeutrinoSpeculativeSession(
            model: model, draftHead: draftHead, options: validOptions,
            targetCaches: targetCaches, draftCaches: draftCaches, initialState: initial
        )
    }

    public static func generate(
        model: Inkling2Model,
        draftHead: NeutrinoEagle3DraftHead,
        promptTokens: [Int],
        options: NeutrinoSpeculativeOptions = NeutrinoSpeculativeOptions(),
        targetCache: [any KVCache]? = nil,
        fuseChWeight: MLXArray? = nil
    ) throws(NeutrinoSpeculativeError) -> NeutrinoSpeculativeRunResult {
        var session = try startSession(
            model: model, draftHead: draftHead, promptTokens: promptTokens,
            options: options, targetCache: targetCache, fuseChWeight: fuseChWeight
        )
        while !session.isFinished {
            let proposal = try session.draftNext()
            _ = try session.verifyAndRollback(proposal: proposal)
        }
        return session.buildResult()
    }
}

extension NeutrinoInkling2SpeculativeRunner {
    fileprivate static func validateCompatibility(
        model: Inkling2Model, draftHead: NeutrinoEagle3DraftHead, promptTokens: [Int], targetCache: [any KVCache]?
    ) throws(NeutrinoSpeculativeError) {
        guard !promptTokens.isEmpty else { throw .emptyPrompt }
        for token in promptTokens where token < 0 || token >= model.vocabularySize {
            throw .invalidTokenID(token, vocabSize: model.vocabularySize)
        }
        let expectedCacheCount = 2 * model.config.visitOrder.count
        if let targetCache, targetCache.count != expectedCacheCount {
            throw .runtime(.invalidGeometry("targetCache count \(targetCache.count) != expected \(expectedCacheCount)"))
        }
        let geometry: Inkling2NeutrinoGeometry
        do throws(Inkling2NeutrinoRuntimeError) { geometry = try Inkling2NeutrinoGeometry(model: model).validated() }
        catch { throw .runtime(error) }
        guard draftHead.header.hiddenSize == model.config.hiddenSize else {
            throw .incompatibleDraftHead("draft hiddenSize \(draftHead.header.hiddenSize) != model hiddenSize \(model.config.hiddenSize)")
        }
        guard draftHead.verifiedVocabSize == model.vocabularySize else {
            throw .incompatibleDraftHead("draft vocab \(draftHead.verifiedVocabSize) != model vocab \(model.vocabularySize)")
        }
        let expectedTaps = max(1, draftHead.header.attention.targetLayerIds.count)
        guard expectedTaps == 1 || expectedTaps == geometry.fourTapVisitIds.count else {
            throw .incompatibleDraftHead("draft expects \(expectedTaps) taps, model emits \(geometry.fourTapVisitIds.count)")
        }
    }

    fileprivate static func requiresSnapshotRollback(_ caches: [any KVCache], verifyCount: Int) -> Bool {
        caches.contains { cache in
            if let fermion = cache as? Inkling2Fermion4BitKVCache, fermion.hotTailTokens > 0 { return true }
            return !cache.isTrimmable(after: verifyCount)
        }
    }

    @discardableResult
    fileprivate static func trimAll(_ caches: [any KVCache], count: Int) -> Int {
        guard count > 0, !caches.isEmpty else { return 0 }
        var firstTrimmed = 0
        for idx in 0 ..< caches.count {
            let removed = caches[idx].trim(count)
            if idx == 0 { firstTrimmed = removed }
        }
        return firstTrimmed
    }

    fileprivate static func captureAndFuse(
        model: Inkling2Model, tokens: MLXArray, cache: [any KVCache],
        draftHead: NeutrinoEagle3DraftHead, fuseChWeight: MLXArray?
    ) throws(NeutrinoSpeculativeError) -> (logits: MLXArray, fused: MLXArray) {
        let captured: Inkling2NeutrinoCapturedTaps
        do throws(Inkling2NeutrinoRuntimeError) {
            captured = try Inkling2NeutrinoRuntime.captureFourTaps(model: model, tokens: tokens, cache: cache, includeLogits: true)
        } catch { throw .runtime(error) }
        guard let logits = captured.logits else { throw .runtime(.draftBridgeFailure("missing target logits from Inkling2 capture")) }
        let fused: MLXArray
        if let fuseChWeight {
            do throws(Inkling2NeutrinoRuntimeError) {
                fused = try Inkling2NeutrinoRuntime.fusePerChannel(taps: captured.taps, fuseChWeight: fuseChWeight)
            } catch { throw .runtime(error) }
        } else {
            let tapInput = max(1, draftHead.header.attention.targetLayerIds.count) == 1 ? [captured.finalHidden] : captured.taps
            do throws(NeutrinoEagle3Error) { fused = try draftHead.fuseTargetTaps(tapInput) }
            catch { throw .eagle3(error) }
        }
        return (logits, fused)
    }
}

extension NeutrinoInkling2SpeculativeRunner {
    fileprivate static func extractLogitRows(
        _ logits: MLXArray, expectedSteps: Int, vocabSize: Int
    ) throws(NeutrinoSpeculativeError) -> [[Float]] {
        let matrix = logits.ndim == 3 ? logits[0] : logits
        guard matrix.ndim == 2, matrix.dim(0) == expectedSteps, matrix.dim(1) == vocabSize else {
            throw .eagle3(.invalidVerificationInput("target logits shape \(logits.shape) != [1, \(expectedSteps), \(vocabSize)]"))
        }
        let f32 = MLX.contiguous(matrix.asType(.float32))
        eval(f32)
        let flat = f32.asArray(Float.self)
        var rows: [[Float]] = []
        rows.reserveCapacity(expectedSteps)
        for step in 0 ..< expectedSteps {
            let start = step * vocabSize
            rows.append(Array(flat[start ..< (start + vocabSize)]))
        }
        return rows
    }

    fileprivate static func extractLastLogitRow(_ logits: MLXArray, vocabSize: Int) throws(NeutrinoSpeculativeError) -> [Float] {
        let matrix = logits.ndim == 3 ? logits[0] : logits
        guard matrix.ndim == 2, matrix.dim(0) >= 1, matrix.dim(1) == vocabSize else {
            throw .eagle3(.invalidVerificationInput("prefill logits shape \(logits.shape) invalid"))
        }
        let last = MLX.contiguous(matrix[matrix.dim(0) - 1].asType(.float32))
        eval(last)
        return last.asArray(Float.self)
    }

    fileprivate static func sampleToken(
        logits: [Float], temperature: Float, rng: inout SplitMix64, position: Int
    ) throws(NeutrinoSpeculativeError) -> Int {
        do throws(NeutrinoEagle3Error) {
            return try NeutrinoRejectionSampler.sampleToken(logits: logits, temperature: temperature, rng: &rng, position: position)
        } catch { throw .eagle3(error) }
    }

    fileprivate static func verifyTokens(
        proposal: NeutrinoDraftProposal, targetRows: [[Float]], temperature: Float, rng: inout SplitMix64
    ) throws(NeutrinoSpeculativeError) -> NeutrinoVerificationResult {
        do throws(NeutrinoEagle3Error) {
            return try NeutrinoRejectionSampler.verify(
                draftTokens: proposal.tokens, draftLogits: proposal.draftLogits,
                targetLogits: targetRows, temperature: temperature, rng: &rng
            )
        } catch { throw .eagle3(error) }
    }

    fileprivate static func alignToTargetVocab(
        localToken: Int, localLogits: [Float], draftHead: NeutrinoEagle3DraftHead
    ) -> (Int, [Float]) {
        guard let shortlist = draftHead.shortlistVocabIds else { return (localToken, localLogits) }
        let globalToken = shortlist[localToken]
        var expanded = [Float](repeating: -.infinity, count: draftHead.header.vocabSize)
        for idx in 0 ..< shortlist.count { expanded[shortlist[idx]] = localLogits[idx] }
        return (globalToken, expanded)
    }
}
