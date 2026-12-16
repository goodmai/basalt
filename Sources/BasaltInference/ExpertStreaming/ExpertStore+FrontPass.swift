import BasaltCore
import Foundation
import MLX

struct FrontPassSession: Sendable, Equatable {
    private(set) var acceptanceEMA: Double
    private(set) var ssdBandwidthBytesPerSecond: Double
    private(set) var issuedVerdicts = 0
    private(set) var prefetchedExperts = 0

    init(
        initialAcceptanceRate: Double = 0.55,
        initialBandwidthBytesPerSecond: Double = 4_000_000_000
    ) {
        self.acceptanceEMA = min(1, max(0, initialAcceptanceRate))
        self.ssdBandwidthBytesPerSecond = max(1, initialBandwidthBytesPerSecond)
    }

    mutating func observeStep(
        acceptedDrafts: Int,
        proposedDrafts: Int,
        promotedBytes: Int,
        promotionSeconds: Double
    ) {
        if proposedDrafts > 0 {
            let sample = min(1, max(0, Double(acceptedDrafts) / Double(proposedDrafts)))
            acceptanceEMA = acceptanceEMA * 0.8 + sample * 0.2
        }
        if promotedBytes > 0, promotionSeconds > 1e-6, promotionSeconds.isFinite {
            let instantBW = Double(promotedBytes) / promotionSeconds
            ssdBandwidthBytesPerSecond = ssdBandwidthBytesPerSecond * 0.7 + instantBW * 0.3
        }
    }

    mutating func recordScheduled(_ verdicts: [AheadVerdict]) {
        issuedVerdicts += verdicts.count
        prefetchedExperts += verdicts.reduce(0) { $0 + $1.expertIDs.count }
    }

    func makePlan(
        expertBytesPerStep: Int,
        stepComputeSeconds: Double,
        maxDraftDepth: Int,
        availableSlotHeadroom: Int
    ) -> FrontPassPlan {
        FrontPassPlan.plan(FrontPassBudgetInput(
            acceptanceRate: acceptanceEMA,
            ssdBandwidthBytesPerSecond: ssdBandwidthBytesPerSecond,
            expertBytesPerStep: expertBytesPerStep,
            stepComputeSeconds: stepComputeSeconds,
            maxDraftDepth: maxDraftDepth,
            availableSlotHeadroom: availableSlotHeadroom
        ))
    }
}

extension ExpertStore {
    func frontPassSlotHeadroom(for groupIndex: Int, topK: Int) -> Int {
        guard groupIndex >= 0, groupIndex < groups.count else { return 0 }
        let entry = groups[groupIndex].entry
        return max(0, modules[entry].table.capacity - max(0, topK))
    }

    func collectAheadVerdicts(
        from state: LayerState,
        frontHiddenRows: [MLXArray],
        topK: Int,
        plan: FrontPassPlan
    ) -> [AheadVerdict] {
        guard plan.admitSpeculativeStreaming, plan.frontDepth > 0, topK > 0, !frontHiddenRows.isEmpty else {
            return []
        }
        let maxSteps = min(plan.frontDepth, frontHiddenRows.count)
        var rawVerdicts: [AheadVerdict] = []
        rawVerdicts.reserveCapacity(maxSteps * 2)
        for stepOffset in 1 ... maxSteps {
            let hidden = frontHiddenRows[stepOffset - 1]
            guard let hiddens = lookaheadHiddens(for: hidden) else { continue }
            let baseGroup = state.group
            let nextGroup = min(groups.count - 1, baseGroup + 1)
            for g in baseGroup ... nextGroup {
                let target = groups[g]
                guard let router = target.router,
                      !hiddens.requiresHyperRouter || router.expectsHyperInput,
                      modules[target.entry].table.capacity >= topK * 2
                else { continue }
                let input = router.expectsHyperInput
                    ? hiddens.hyper
                    : (target.normWeight.map { LayerRouter.unnormForLookahead(hiddens.standard, weight: $0) } ?? hiddens.standard)
                guard let scores = router.scores(input) else { continue }
                let k = min(topK, scores.dim(-1))
                guard k > 0 else { continue }
                let idx = FusedMoERouterKernel.supports(scores, k: k)
                    ? FusedMoERouterKernel.route(scores, k: k).indices
                    : MLX.argSort(-scores, axis: -1)[0..., ..<k].asType(.int32)
                eval(idx)
                let ids = idx.asArray(Int32.self).map(Int.init)
                let confidence = max(0.1, 1.0 - 0.15 * Double(stepOffset - 1))
                rawVerdicts.append(AheadVerdict(
                    layer: target.layer,
                    group: g,
                    stepOffset: stepOffset,
                    expertIDs: ids,
                    confidence: confidence
                ))
            }
        }
        return FrontPassPlan.filterAheadVerdicts(rawVerdicts, plan: plan) { groupIndex, expertID in
            let entry = groups[groupIndex].entry
            return modules[entry].table.slot(of: expertID) != nil
        }
    }

    @discardableResult
    func scheduleAheadVerdicts(_ verdicts: [AheadVerdict]) -> Int {
        var byGroup: [Int: [Int]] = [:]
        for verdict in verdicts {
            var current = byGroup[verdict.group, default: []]
            for id in verdict.expertIDs where !current.contains(id) {
                current.append(id)
            }
            byGroup[verdict.group] = current
        }
        var scheduledCount = 0
        for (group, experts) in byGroup.sorted(by: { $0.key < $1.key }) where !experts.isEmpty {
            startPrefetch(group: group, predicted: experts)
            scheduledCount += experts.count
        }
        return scheduledCount
    }
}
