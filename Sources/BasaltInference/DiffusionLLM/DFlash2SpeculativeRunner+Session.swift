import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension DFlash2SpeculativeRunner {
    struct SessionState {
        var cache: [any KVCache]
        var processor: (any LogitProcessor)?
        var anchor: Int
        var generated: [Int]
        var auxHidden: MLXArray
        var currentOffset: Int
        var rounds = 0
        var drafted = 0
        var accepted = 0
        var verified = 0
        var poolReleases = 0
    }

    static func beginSession(
        target: some DFlashTargetModel,
        request: Request
    ) throws -> SessionState {
        let cache = try request.initialCache ?? target.newCache()
        let startIdx = min(request.reusedPrefixTokens, max(0, request.promptTokens.count - 1))
        let suffixTokens = Array(request.promptTokens[startIdx...])
        let promptTensor = MLXArray(suffixTokens.map { Int32($0) })[.newAxis, 0...]
        var processor = request.logitProcessor
        processor?.prompt(MLXArray(request.promptTokens.map { Int32($0) }))
        let (prefillLogits, prefillHidden) = target.forwardWithHidden(tokens: promptTensor, cache: cache)
        let firstRow = applyProcessor(prefillLogits[0, -1, 0...].reshaped(1, -1), processor: processor)
        let firstTensor = MLX.argMax(firstRow[0], axis: -1)
        eval(cache.flatMap(\.state) + [firstTensor, prefillHidden])
        let firstToken = Int(firstTensor.item(Int32.self))
        processor?.didSample(token: MLXArray(Int32(firstToken)))
        return SessionState(
            cache: cache,
            processor: processor,
            anchor: firstToken,
            generated: [firstToken],
            auxHidden: prefillHidden,
            currentOffset: request.promptTokens.count
        )
    }

    static func stepDraftCycle(
        target: some DFlashTargetModel,
        drafter: DFlash2DraftModel,
        targetIO: some DFlashSharedTargetIO,
        state: inout SessionState,
        maxNewTokens: Int,
        eosTokenId: Int?
    ) -> Bool {
        let remaining = maxNewTokens - state.generated.count
        let blockLen = min(max(1, drafter.config.blockSize), remaining)
        let proposal = drafter.propose(
            anchorToken: state.anchor,
            auxHidden: state.auxHidden,
            targetIO: targetIO,
            queryOffset: state.currentOffset,
            draftCount: blockLen
        )
        let fed = [state.anchor] + proposal.tokens
        let fedTensor = MLXArray(fed.map { Int32($0) })[.newAxis, 0...]
        let needsSnapshotRollback = state.cache.contains {
            (!$0.isTrimmable && !$0.isTrimmable(after: blockLen + 1)) || $0.isSnapshotOnly
        }
        let checkpoint = needsSnapshotRollback ? state.cache.map { $0.copy() } : nil
        let (verifyLogits, verifyHidden) = target.forwardWithHidden(tokens: fedTensor, cache: state.cache)
        let (emitted, accepted, hitEOS) = verifyWithProcessor(
            draftTokens: proposal.tokens,
            targetLogits: verifyLogits,
            processor: &state.processor,
            remaining: remaining,
            eosTokenId: eosTokenId
        )
        let trimCount = max(0, proposal.tokens.count - accepted)
        if trimCount > 0 {
            if let checkpoint {
                state.cache = checkpoint
                let committed = Array(fed.prefix(accepted + 1))
                let replayTensor = MLXArray(committed.map { Int32($0) })[.newAxis, 0...]
                let (_, replayHidden) = target.forwardWithHidden(tokens: replayTensor, cache: state.cache)
                state.auxHidden = replayHidden
            } else {
                target.trimCache(state.cache, count: trimCount)
                state.auxHidden = verifyHidden[0..., 0 ... accepted, 0...]
            }
        } else {
            state.auxHidden = verifyHidden[0..., 0 ... accepted, 0...]
        }
        eval(state.cache.flatMap { $0.innerState() } + [state.auxHidden])
        state.currentOffset += accepted + 1
        state.generated.append(contentsOf: emitted)
        if let last = emitted.last { state.anchor = last }
        state.rounds += 1
        state.drafted += blockLen
        state.accepted += accepted
        state.verified += fed.count
        return hitEOS || state.generated.count >= maxNewTokens
    }
}

extension DFlash2SpeculativeRunner {
    private static func verifyWithProcessor(
        draftTokens: [Int],
        targetLogits: MLXArray,
        processor: inout (any LogitProcessor)?,
        remaining: Int,
        eosTokenId: Int?
    ) -> (emitted: [Int], accepted: Int, hitEOS: Bool) {
        let rows = targetLogits.ndim == 3 ? targetLogits[0] : targetLogits
        let limit = min(draftTokens.count, max(0, rows.dim(0) - 1))
        var emitted: [Int] = []
        emitted.reserveCapacity(min(remaining, limit + 1))
        var accepted = 0
        for index in 0 ..< limit {
            guard emitted.count < remaining else { return (emitted, accepted, false) }
            let row = applyProcessor(rows[index].reshaped(1, -1), processor: processor)
            let tokenTensor = MLX.argMax(row[0], axis: -1)
            eval(tokenTensor)
            let token = Int(tokenTensor.item(Int32.self))
            processor?.didSample(token: MLXArray(Int32(token)))
            emitted.append(token)
            if token == eosTokenId { return (emitted, accepted, true) }
            if token == draftTokens[index] {
                accepted += 1
            } else {
                return (emitted, accepted, false)
            }
        }
        if accepted == limit, limit < rows.dim(0), emitted.count < remaining {
            let bonusRow = applyProcessor(rows[limit].reshaped(1, -1), processor: processor)
            let bonusTensor = MLX.argMax(bonusRow[0], axis: -1)
            eval(bonusTensor)
            let bonus = Int(bonusTensor.item(Int32.self))
            processor?.didSample(token: MLXArray(Int32(bonus)))
            emitted.append(bonus)
            if bonus == eosTokenId { return (emitted, accepted, true) }
        }
        return (emitted, accepted, false)
    }

    static func applyProcessor(_ logits: MLXArray, processor: (any LogitProcessor)?) -> MLXArray {
        guard let processor else { return logits }
        return processor.process(logits: logits)
    }

    static func buildResult(
        promptTokens: [Int],
        reused: Int,
        state: SessionState
    ) -> DFlash2RunResult {
        DFlash2RunResult(
            tokens: promptTokens + state.generated,
            generatedTokens: state.generated,
            telemetry: SpeculativeDecodingTelemetry(
                roundCount: state.rounds,
                draftTokenCount: state.drafted,
                acceptedDraftTokenCount: state.accepted,
                targetModelCallCount: state.rounds,
                draftModelCallCount: state.rounds,
                targetVerifiedTokenCount: state.verified,
                emittedTokenCount: state.generated.count
            ),
            poolReleaseCount: state.poolReleases,
            reusedPrefixTokens: reused
        )
    }
}
