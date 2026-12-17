import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension BatchCore {
    func registerMTPSlot(slotId: Int, initialDraftToken: Int? = nil) throws {
        let draftCache = try model.newCache(parameters: nil)
        mtpSlots[slotId] = BatchMTPSlotState(
            slotId: slotId,
            draftKVCache: draftCache,
            pendingDraftToken: initialDraftToken
        )
    }

    func unregisterMTPSlot(slotId: Int) {
        if let existing = mtpSlots.removeValue(forKey: slotId) {
            existing.reset()
        }
    }

    func stepBatchMTP(
        keeping seated: [Bool],
        arrivals: [BatchRow],
        config: BatchMTPConfig,
        draftProposer: (Int, Int, [KVCache]) -> Int?
    ) -> [BatchMTPVerifyOutcome] {
        guard config.feasibility.isEnabled else { return [] }
        if keptNeedsRetain(keeping: seated) {
            let kept = rows.indices.filter { seated[$0] && !rows[$0].finished }
            _ = step(keeping: seated, admitting: arrivals)
            let activeIDs = Set(kept.map { rows[$0].id })
            for key in Array(mtpSlots.keys) where !activeIDs.contains(key) {
                unregisterMTPSlot(slotId: key)
            }
            return []
        }
        if !arrivals.isEmpty {
            _ = step(keeping: seated, admitting: arrivals)
            return []
        }
        guard let feed = pending, !rows.isEmpty else { return [] }
        let currentTokens = feed.asArray(Int.self)
        let windowIndices = mtpRotation.nextWindowIndices(activeCount: rows.count)
        guard windowIndices.count == rows.count else {
            return stepSingleSlotRotation(currentTokens: currentTokens, draftProposer: draftProposer)
        }
        return verifyAllRowsTwoTokenWindow(
            currentTokens: currentTokens,
            draftProposer: draftProposer
        )
    }

    private func keptNeedsRetain(keeping seated: [Bool]) -> Bool {
        let kept = rows.indices.filter { seated[$0] && !rows[$0].finished }
        return kept.count < rows.count
    }
}

extension BatchCore {
    private func verifyAllRowsTwoTokenWindow(
        currentTokens: [Int],
        draftProposer: (Int, Int, [KVCache]) -> Int?
    ) -> [BatchMTPVerifyOutcome] {
        let drafts = prepareDrafts(currentTokens: currentTokens, draftProposer: draftProposer)
        let pairs = zip(currentTokens, drafts).flatMap { [Int32($0), Int32($1)] }
        let logits = forwardStep(MLXArray(pairs, [rows.count, 2]), probe: nil)
        let next0 = argMax(logits[0..., 0, 0...], axis: -1)
        let next1 = argMax(logits[0..., 1, 0...], axis: -1)
        eval([next0, next1] + layers.flatMap { $0.innerState() })
        return commitVerifyOutcomes(
            target0: next0.asArray(Int.self),
            target1: next1.asArray(Int.self),
            drafts: drafts,
            draftProposer: draftProposer
        )
    }

    private func prepareDrafts(
        currentTokens: [Int],
        draftProposer: (Int, Int, [KVCache]) -> Int?
    ) -> [Int] {
        var drafts: [Int] = []
        drafts.reserveCapacity(rows.count)
        for (idx, row) in rows.enumerated() {
            let slotState = mtpSlots[row.id] ?? {
                let created = BatchMTPSlotState(slotId: row.id, draftKVCache: (try? model.newCache(parameters: nil)) ?? [])
                mtpSlots[row.id] = created
                return created
            }()
            let draft = slotState.pendingDraftToken
                ?? draftProposer(row.id, currentTokens[idx], slotState.draftKVCache)
                ?? currentTokens[idx]
            slotState.pendingDraftToken = draft
            slotState.proposedDrafts += 1
            drafts.append(draft)
        }
        return drafts
    }

    private func commitVerifyOutcomes(
        target0: [Int],
        target1: [Int],
        drafts: [Int],
        draftProposer: (Int, Int, [KVCache]) -> Int?
    ) -> [BatchMTPVerifyOutcome] {
        var nextFeed: [Int32] = []
        var outcomes: [BatchMTPVerifyOutcome] = []
        for (idx, row) in rows.enumerated() {
            let slotState = mtpSlots[row.id]!
            let committed = target0[idx]
            let draft = drafts[idx]
            if committed == draft {
                slotState.acceptedDrafts += 1
                let bonus = target1[idx]
                slotState.pendingDraftToken = draftProposer(row.id, bonus, slotState.draftKVCache)
                nextFeed.append(Int32(bonus))
                outcomes.append(BatchMTPVerifyOutcome(
                    slotId: row.id,
                    committedToken: committed,
                    acceptedDraftToken: bonus,
                    draftProposed: 1,
                    draftAccepted: 1
                ))
            } else {
                for case let batchKV as BatchKVCache in layers {
                    batchKV.rollbackRejectedSlot(rowIndex: idx, count: 1)
                }
                slotState.pendingDraftToken = draftProposer(row.id, committed, slotState.draftKVCache)
                nextFeed.append(Int32(committed))
                outcomes.append(BatchMTPVerifyOutcome(
                    slotId: row.id,
                    committedToken: committed,
                    acceptedDraftToken: nil,
                    draftProposed: 1,
                    draftAccepted: 0
                ))
            }
        }
        pending = MLXArray(nextFeed)
        steps += 1
        return outcomes
    }

    private func stepSingleSlotRotation(
        currentTokens: [Int],
        draftProposer: (Int, Int, [KVCache]) -> Int?
    ) -> [BatchMTPVerifyOutcome] {
        let feed = MLXArray(currentTokens.map(Int32.init), [rows.count, 1])
        let logits = forwardStep(feed, probe: nil)[0..., -1, 0...]
        let next = argMax(logits, axis: -1)
        eval([next] + layers.flatMap { $0.innerState() })
        let committed = next.asArray(Int.self)
        pending = next
        steps += 1
        return zip(rows, committed).map { row, tok in
            if let slotState = mtpSlots[row.id] {
                slotState.pendingDraftToken = draftProposer(row.id, tok, slotState.draftKVCache)
            }
            return BatchMTPVerifyOutcome(
                slotId: row.id,
                committedToken: tok,
                acceptedDraftToken: nil,
                draftProposed: 0,
                draftAccepted: 0
            )
        }
    }
}
