import Foundation

extension ModelOrchestratorActor {
    public func fairnessSnapshot() async -> ForwardFairnessState {
        await fairness.snapshot
    }

    public func rankPreemptionVictims(
        exclusiveBytesByID: [String: Int64] = [:],
        outputBlockedIDs: Set<String> = [],
        replayedTokensByID: [String: Int] = [:]
    ) async -> [PreemptionVictimCandidate] {
        let candidates = await fairness.victimCandidates(
            exclusiveBytesByID: exclusiveBytesByID,
            outputBlockedIDs: outputBlockedIDs,
            replayedTokensByID: replayedTokensByID
        )
        return PreemptionVictimScorer.rankVictims(candidates)
    }

    func finishFairness(_ ticket: Int) async {
        let id = String(ticket)
        await fairness.markFinished(id: id)
        await fairness.removeCompleted(id: id)
    }
}
