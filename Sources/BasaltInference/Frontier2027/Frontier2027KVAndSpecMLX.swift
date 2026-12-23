import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public enum ClosedBookKVBridge {
    public static func pinRequests(
        for plan: ClosedBookSkipPlan,
        tokens: [Int],
        namespace: String,
        ttlSeconds: Double = 300
    ) -> [ProgrammaticPinRequest] {
        guard !tokens.isEmpty, !namespace.isEmpty else { return [] }
        var seenEnds = Set<Int>()
        var requests: [ProgrammaticPinRequest] = []
        for range in plan.pinTokenRanges {
            let clampedEnd = min(tokens.count, range.upperBound)
            guard clampedEnd > 0, range.lowerBound < clampedEnd, seenEnds.insert(clampedEnd).inserted else {
                continue
            }
            let priority: PrefixPinPriority = range.lowerBound == 0 ? .systemPrompt : .agentTool
            requests.append(ProgrammaticPinRequest(
                namespace: namespace,
                tokens: Array(tokens[0 ..< clampedEnd]),
                ttlSeconds: ttlSeconds,
                priority: priority
            ))
        }
        return requests
    }

    public static func pagedSkipRanges(
        for plan: ClosedBookSkipPlan,
        blockTokens: Int = KVBlockTable.defaultBlockTokens
    ) -> [Range<Int>] {
        let size = max(1, blockTokens)
        var raw: [Range<Int>] = []
        for range in plan.skipTokenRanges {
            let firstFull = (range.lowerBound + size - 1) / size
            let lastFullExclusive = range.upperBound / size
            if firstFull < lastFullExclusive {
                raw.append(firstFull ..< lastFullExclusive)
            }
        }
        return raw
    }

    static func validatedSkipRanges(
        for cache: PagedKVCache,
        plan: ClosedBookSkipPlan
    ) -> [Range<Int>] {
        let size = max(1, cache.pool.table.blockTokens)
        let totalBlocks = (cache.offset + size - 1) / size
        var clipped: [Range<Int>] = []
        for range in pagedSkipRanges(for: plan, blockTokens: size) {
            let lower = max(0, range.lowerBound)
            let upper = min(totalBlocks, range.upperBound)
            if lower < upper {
                clipped.append(lower ..< upper)
            }
        }
        return clipped
    }
}

public struct MZESpeculativeStepRequest: Sendable, Equatable {
    public let anchorToken: Int
    public let prefixTokens: [Int]
    public let mode: PHOTONDecodingMode?
    public let mzeConfig: MZEConfig
    public let maxDraftTokens: Int?

    public init(
        anchorToken: Int,
        prefixTokens: [Int] = [],
        mode: PHOTONDecodingMode? = nil,
        mzeConfig: MZEConfig = MZEConfig(),
        maxDraftTokens: Int? = nil
    ) {
        self.anchorToken = anchorToken
        self.prefixTokens = prefixTokens
        self.mode = mode
        self.mzeConfig = mzeConfig
        self.maxDraftTokens = maxDraftTokens
    }
}

public struct MZESpeculativeStepOutcome: Sendable, Equatable {
    public let verification: PHOTONDFlash4VerificationResult
    public let entropyDecision: MZEDecision?
    public let acceptanceSnapshot: DraftAcceptanceSnapshot
    public let usedDraftStep: Bool

    public init(
        verification: PHOTONDFlash4VerificationResult,
        entropyDecision: MZEDecision?,
        acceptanceSnapshot: DraftAcceptanceSnapshot,
        usedDraftStep: Bool
    ) {
        self.verification = verification
        self.entropyDecision = entropyDecision
        self.acceptanceSnapshot = acceptanceSnapshot
        self.usedDraftStep = usedDraftStep
    }
}

public enum MZESpeculativeVerifierMLX {
    public static func evaluateDraftLogits(
        _ draftLogits: MLXArray,
        slotIndex: Int = 0,
        config: MZEConfig = MZEConfig()
    ) throws(UncertaintyMathError) -> MZEDecision {
        guard draftLogits.size > 0 else { throw .emptyLogits }
        let row: MLXArray
        switch draftLogits.ndim {
        case 3:
            guard slotIndex >= 0, slotIndex < draftLogits.dim(1) else { throw .emptyLogits }
            row = draftLogits[0, slotIndex, 0...]
        case 2:
            guard slotIndex >= 0, slotIndex < draftLogits.dim(0) else { throw .emptyLogits }
            row = draftLogits[slotIndex, 0...]
        case 1:
            guard slotIndex == 0 else { throw .emptyLogits }
            row = draftLogits
        default:
            throw .emptyLogits
        }
        let f32 = row.asType(.float32)
        let topIdx = MLX.argMax(f32, axis: -1)
        let maxLogit = MLX.max(f32, axis: -1)
        let vocabCount = f32.dim(0)
        if vocabCount == 1 || config.temperature == 0.0 {
            let finiteCheck = MLX.all(MLX.isFinite(f32))
            eval(topIdx, finiteCheck)
            guard finiteCheck.item(Bool.self) else { throw .nonFiniteLogits }
            return MZEDecision(accepted: 0.0 <= config.maxNormalizedEntropy, entropy: 0.0, normalizedEntropy: 0.0, topTokenIndex: topIdx.item(Int.self), topProbability: 1.0)
        }
        let temp = Float(config.temperature)
        let scaled = (f32 - maxLogit) / temp
        let weights = MLX.exp(scaled)
        let sumExp = MLX.sum(weights)
        let probs = weights / sumExp
        let safeLog = MLX.where(probs .> Float(0), MLX.log(MLX.maximum(probs, MLXArray(Float.leastNormalMagnitude))), MLXArray(Float(0)))
        let entropyArr = MLX.maximum(-MLX.sum(probs * safeLog), MLXArray(Float(0)))
        let topProbArr = probs[topIdx]
        let finiteCheck = MLX.all(MLX.isFinite(f32)) .&& MLX.isFinite(sumExp) .&& MLX.isFinite(entropyArr)
        eval(topIdx, entropyArr, topProbArr, finiteCheck)
        guard finiteCheck.item(Bool.self), config.temperature.isFinite, config.temperature > 0.0 else { throw .nonFiniteLogits }
        let entropy = Double(entropyArr.item(Float.self))
        let normH = min(max(entropy / log(Double(vocabCount)), 0.0), 1.0)
        return MZEDecision(accepted: normH <= config.maxNormalizedEntropy, entropy: entropy, normalizedEntropy: normH, topTokenIndex: topIdx.item(Int.self), topProbability: Double(topProbArr.item(Float.self)))
    }

    public static func draftAndVerifyPHOTONStep(
        model: PHOTONModel,
        drafter: PHOTONLevel0DFlashDrafter,
        caches: [PHOTONLevelCache],
        request: MZESpeculativeStepRequest,
        tracker: inout DraftAcceptanceTracker
    ) throws(UncertaintyMathError) -> MZESpeculativeStepOutcome {
        guard !caches.isEmpty else { throw .emptyLogits }
        let chunkSize = max(1, model.configuration.chunkFactors.first ?? 1)
        let remaining = max(1, chunkSize - (caches[0].offset % chunkSize))
        let maxDrafts = remaining - 1
        let requestedCap = request.maxDraftTokens.map { max(0, $0) } ?? maxDrafts
        let draftCount = min(maxDrafts, requestedCap)
        guard draftCount >= 1 else {
            return verifyWithoutDraft(model: model, caches: caches, request: request, decision: nil, tracker: tracker)
        }
        let proposal = drafter.draftChunk(
            model: model,
            caches: caches,
            prefixTokens: request.prefixTokens,
            draftCount: draftCount
        )
        let decision = try evaluateDraftLogits(proposal.logits, slotIndex: 0, config: request.mzeConfig)
        guard decision.accepted else {
            return verifyWithoutDraft(model: model, caches: caches, request: request, decision: decision, tracker: tracker)
        }
        guard tracker.totalProposed < Int.max - max(1, draftCount) else { throw .invalidTemperature }
        let result = model.verifyDFlash4Chunk(
            anchorToken: request.anchorToken,
            draftTokens: proposal.tokens,
            caches: caches,
            mode: request.mode,
            sampling: .greedy,
            completeBoundary: true
        )
        try tracker.record(accepted: result.acceptedDraftCount, proposed: result.draftedCount)
        return MZESpeculativeStepOutcome(
            verification: result,
            entropyDecision: decision,
            acceptanceSnapshot: tracker.snapshot(),
            usedDraftStep: true
        )
    }

    private static func verifyWithoutDraft(
        model: PHOTONModel,
        caches: [PHOTONLevelCache],
        request: MZESpeculativeStepRequest,
        decision: MZEDecision?,
        tracker: DraftAcceptanceTracker
    ) -> MZESpeculativeStepOutcome {
        let fallback = model.verifyDFlash4Chunk(
            anchorToken: request.anchorToken,
            draftTokens: [],
            caches: caches,
            mode: request.mode,
            sampling: .greedy,
            completeBoundary: true
        )
        return MZESpeculativeStepOutcome(
            verification: fallback,
            entropyDecision: decision,
            acceptanceSnapshot: tracker.snapshot(),
            usedDraftStep: false
        )
    }
}
