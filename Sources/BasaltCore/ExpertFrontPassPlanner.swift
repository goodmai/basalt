import Foundation

public struct AheadVerdict: Sendable, Equatable, Codable {
    public let layer: Int
    public let group: Int
    public let stepOffset: Int
    public let expertIDs: [Int]
    public let confidence: Double

    public init(layer: Int, group: Int, stepOffset: Int, expertIDs: [Int], confidence: Double = 1.0) {
        self.layer = layer
        self.group = group
        self.stepOffset = max(1, stepOffset)
        self.expertIDs = expertIDs
        self.confidence = confidence.isFinite ? min(1, max(0, confidence)) : 0
    }
}

public struct FrontPassBudgetInput: Sendable, Equatable {
    public let acceptanceRate: Double
    public let ssdBandwidthBytesPerSecond: Double
    public let expertBytesPerStep: Int
    public let stepComputeSeconds: Double
    public let maxDraftDepth: Int
    public let availableSlotHeadroom: Int

    public init(
        acceptanceRate: Double,
        ssdBandwidthBytesPerSecond: Double,
        expertBytesPerStep: Int,
        stepComputeSeconds: Double,
        maxDraftDepth: Int = 4,
        availableSlotHeadroom: Int = 16
    ) {
        self.acceptanceRate = acceptanceRate
        self.ssdBandwidthBytesPerSecond = ssdBandwidthBytesPerSecond
        self.expertBytesPerStep = expertBytesPerStep
        self.stepComputeSeconds = stepComputeSeconds
        self.maxDraftDepth = maxDraftDepth
        self.availableSlotHeadroom = availableSlotHeadroom
    }
}

public struct FrontPassPlan: Sendable, Equatable {
    public let frontDepth: Int
    public let admitSpeculativeStreaming: Bool
    public let maxPrefetchCandidatesPerGroup: Int
    public let expectedHiddenRatio: Double

    public init(
        frontDepth: Int,
        admitSpeculativeStreaming: Bool,
        maxPrefetchCandidatesPerGroup: Int,
        expectedHiddenRatio: Double
    ) {
        self.frontDepth = frontDepth
        self.admitSpeculativeStreaming = admitSpeculativeStreaming
        self.maxPrefetchCandidatesPerGroup = maxPrefetchCandidatesPerGroup
        self.expectedHiddenRatio = expectedHiddenRatio
    }

    public static let disabled = FrontPassPlan(
        frontDepth: 0,
        admitSpeculativeStreaming: false,
        maxPrefetchCandidatesPerGroup: 0,
        expectedHiddenRatio: 0
    )

    public static func plan(_ input: FrontPassBudgetInput) -> FrontPassPlan {
        let rate = input.acceptanceRate.isFinite ? min(1, max(0, input.acceptanceRate)) : 0
        let maxDepth = min(8, max(0, input.maxDraftDepth))
        let headroom = max(0, input.availableSlotHeadroom)
        guard maxDepth > 0, headroom > 0, rate >= 0.2 else { return .disabled }
        let bw = input.ssdBandwidthBytesPerSecond.isFinite ? max(0, input.ssdBandwidthBytesPerSecond) : 0
        let compute = input.stepComputeSeconds.isFinite ? max(0, input.stepComputeSeconds) : 0
        let stepBytes = max(0, input.expertBytesPerStep)
        let ioCapacitySteps = stepBytes > 0 ? Int(floor((bw * compute) / Double(stepBytes))) : maxDepth
        let acceptanceScaled = max(1, Int(floor(rate * Double(maxDepth) + 0.5)))
        let depth = min(maxDepth, min(headroom, min(acceptanceScaled, max(1, ioCapacitySteps))))
        guard depth > 0 else { return .disabled }
        let hiddenRatio = stepBytes > 0 ? min(1, (bw * compute) / Double(stepBytes * depth)) : 1
        return FrontPassPlan(
            frontDepth: depth,
            admitSpeculativeStreaming: true,
            maxPrefetchCandidatesPerGroup: min(headroom, depth * 4),
            expectedHiddenRatio: hiddenRatio
        )
    }

    public static func filterAheadVerdicts(
        _ verdicts: [AheadVerdict],
        plan: FrontPassPlan,
        residentCheck: (Int, Int) -> Bool
    ) -> [AheadVerdict] {
        guard plan.admitSpeculativeStreaming, plan.maxPrefetchCandidatesPerGroup > 0 else { return [] }
        let ordered = verdicts.sorted {
            ($0.stepOffset, $0.group, -$0.confidence) < ($1.stepOffset, $1.group, -$1.confidence)
        }
        var seenByGroup: [Int: Set<Int>] = [:]
        var emitted: [AheadVerdict] = []
        for verdict in ordered where verdict.stepOffset <= plan.frontDepth {
            var seen = seenByGroup[verdict.group, default: []]
            let remaining = max(0, plan.maxPrefetchCandidatesPerGroup - seen.count)
            guard remaining > 0 else { continue }
            var filtered: [Int] = []
            for expertID in verdict.expertIDs where !residentCheck(verdict.group, expertID) {
                if seen.insert(expertID).inserted {
                    filtered.append(expertID)
                    if filtered.count == remaining { break }
                }
            }
            seenByGroup[verdict.group] = seen
            if !filtered.isEmpty {
                emitted.append(AheadVerdict(
                    layer: verdict.layer,
                    group: verdict.group,
                    stepOffset: verdict.stepOffset,
                    expertIDs: filtered,
                    confidence: verdict.confidence
                ))
            }
        }
        return emitted
    }
}
