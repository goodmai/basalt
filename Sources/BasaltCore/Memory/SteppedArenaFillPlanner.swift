import Foundation

public struct SteppedFillPlan: Sendable, Equatable {
    public let filledCount: Int
    public let filledBytes: Int64
    public let retiredCount: Int
    public let stoppedEarly: Bool

    public init(filledCount: Int, filledBytes: Int64, retiredCount: Int, stoppedEarly: Bool) {
        self.filledCount = filledCount
        self.filledBytes = filledBytes
        self.retiredCount = retiredCount
        self.stoppedEarly = stoppedEarly
    }
}

public enum SteppedArenaFillPlanner {
    public static let defaultStepBytes: Int64 = 1_536 << 20
    public static let smallMacMinimumFreeBytes: Int64 = 1_000_000_000
    public static let defaultPLEReserveBytes: Int64 = 500_000_000

    public static func arenaGrow(
        totalRAMBytes: Int64,
        availableNowBytes: Int64,
        stepBytes: Int64,
        unfilledBytes: Int64 = 0,
        pleReserveBytes: Int64 = defaultPLEReserveBytes,
        explicitOverride: Bool = false
    ) -> Bool {
        if explicitOverride { return true }
        let step = max(0, stepBytes)
        let avail = max(0, availableNowBytes)
        let unfilled = max(0, unfilledBytes)
        let ple = max(0, pleReserveBytes)
        let (effectiveAvail, ov) = avail.addingReportingOverflow(unfilled)
        let headroom = ov ? Int64.max : effectiveAvail - step
        if totalRAMBytes >= ExpertArenaPlanner.tier64GB.rawValue {
            let keep = ExpertArenaPlanner.macOSReserve(for: ByteCount(totalRAMBytes)).rawValue
            let (target, ovT) = keep.addingReportingOverflow(ple)
            return headroom >= (ovT ? Int64.max : target)
        }
        let shareFloor = Int64((Double(max(0, totalRAMBytes)) * 0.0625).rounded(.towardZero))
        let baseFloor = max(2_000_000_000, shareFloor)
        let (floor, ovF) = baseFloor.addingReportingOverflow(ple)
        return headroom >= (ovF ? Int64.max : floor) && avail >= smallMacMinimumFreeBytes
    }

    public struct PlanConfig: Sendable {
        public let stepBytes: Int64
        public let reservedBytes: Int64
        public let totalRAMBytes: Int64
        public let minSlots: Int
        public let pleReserveBytes: Int64
        public let explicitOverride: Bool

        public init(
            stepBytes: Int64 = SteppedArenaFillPlanner.defaultStepBytes,
            reservedBytes: Int64 = 0,
            totalRAMBytes: Int64,
            minSlots: Int = 0,
            pleReserveBytes: Int64 = SteppedArenaFillPlanner.defaultPLEReserveBytes,
            explicitOverride: Bool = false
        ) {
            self.stepBytes = stepBytes
            self.reservedBytes = reservedBytes
            self.totalRAMBytes = totalRAMBytes
            self.minSlots = minSlots
            self.pleReserveBytes = pleReserveBytes
            self.explicitOverride = explicitOverride
        }
    }

    public static func planSteps(
        expertCosts: [Int64],
        config: PlanConfig,
        availableAfterFill: (Int64) -> Int64
    ) -> SteppedFillPlan {
        let clampedStep = max(1, config.stepBytes)
        var index = 0
        var filled: Int64 = 0
        var stopped = false
        while index < expertCosts.count {
            var batchBytes: Int64 = 0
            var nextIndex = index
            while nextIndex < expertCosts.count && (batchBytes < clampedStep || nextIndex == index) {
                batchBytes += max(0, expertCosts[nextIndex])
                nextIndex += 1
            }
            let unfilled = max(0, config.reservedBytes - filled)
            let avail = availableAfterFill(filled)
            guard arenaGrow(
                totalRAMBytes: config.totalRAMBytes,
                availableNowBytes: avail,
                stepBytes: batchBytes,
                unfilledBytes: unfilled,
                pleReserveBytes: config.pleReserveBytes,
                explicitOverride: config.explicitOverride
            ) else {
                stopped = true
                break
            }
            filled += batchBytes
            index = nextIndex
        }
        let retired = stopped ? max(0, expertCosts.count - max(index, max(0, config.minSlots))) : 0
        return SteppedFillPlan(
            filledCount: index,
            filledBytes: filled,
            retiredCount: retired,
            stoppedEarly: stopped
        )
    }
}
