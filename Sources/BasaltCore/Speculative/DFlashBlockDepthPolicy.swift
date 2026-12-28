import Foundation

public struct DFlashBlockDepthPolicy: Sendable, Equatable {
    public struct Configuration: Sendable, Equatable {
        public var minDepth: Int
        public var maxDepth: Int
        public var initialDepth: Int?
        public var ewmaAlpha: Double
        public var zeroBackoffHysteresis: Int
        public var preserveFullBlockForLargeBlockDrafter: Bool

        public init(
            minDepth: Int = 1,
            maxDepth: Int = 15,
            initialDepth: Int? = nil,
            ewmaAlpha: Double = 0.35,
            zeroBackoffHysteresis: Int = 2,
            preserveFullBlockForLargeBlockDrafter: Bool = false
        ) {
            self.minDepth = minDepth
            self.maxDepth = maxDepth
            self.initialDepth = initialDepth
            self.ewmaAlpha = ewmaAlpha
            self.zeroBackoffHysteresis = zeroBackoffHysteresis
            self.preserveFullBlockForLargeBlockDrafter = preserveFullBlockForLargeBlockDrafter
        }
    }

    public let minDepth: Int
    public let maxDepth: Int
    public let ewmaAlpha: Double
    public let zeroBackoffHysteresis: Int
    public let preserveFullBlockForLargeBlockDrafter: Bool

    public private(set) var currentDepth: Int
    public private(set) var ewmaAccepted: Double
    public private(set) var hasObservedRound: Bool
    public private(set) var consecutiveFullRounds: Int
    public private(set) var consecutiveZeroRounds: Int
    public private(set) var totalRounds: Int

    public init(configuration: Configuration) {
        let clampedMin = Swift.max(1, configuration.minDepth)
        let clampedMax = Swift.max(clampedMin, configuration.maxDepth)
        let start = configuration.initialDepth ?? clampedMax
        self.minDepth = clampedMin
        self.maxDepth = clampedMax
        self.ewmaAlpha = configuration.ewmaAlpha.isFinite
            ? Swift.min(Swift.max(configuration.ewmaAlpha, 0.05), 1.0)
            : 0.35
        self.zeroBackoffHysteresis = Swift.max(1, configuration.zeroBackoffHysteresis)
        self.preserveFullBlockForLargeBlockDrafter = configuration.preserveFullBlockForLargeBlockDrafter
        self.currentDepth = Swift.min(Swift.max(start, clampedMin), clampedMax)
        self.ewmaAccepted = 0.0
        self.hasObservedRound = false
        self.consecutiveFullRounds = 0
        self.consecutiveZeroRounds = 0
        self.totalRounds = 0
    }

    public init(
        minDepth: Int = 1,
        maxDepth: Int,
        initialDepth: Int? = nil,
        ewmaAlpha: Double = 0.35,
        zeroBackoffHysteresis: Int = 2,
        preserveFullBlockForLargeBlockDrafter: Bool = false
    ) {
        self.init(configuration: Configuration(
            minDepth: minDepth,
            maxDepth: maxDepth,
            initialDepth: initialDepth,
            ewmaAlpha: ewmaAlpha,
            zeroBackoffHysteresis: zeroBackoffHysteresis,
            preserveFullBlockForLargeBlockDrafter: preserveFullBlockForLargeBlockDrafter
        ))
    }

    public init(
        blockSize: Int,
        minDepth: Int = 1,
        initialDepth: Int? = nil,
        preserveFullBlockForLargeBlockDrafter: Bool = false
    ) {
        let maxDraft = Swift.max(2, blockSize) - 1
        self.init(
            minDepth: Swift.min(Swift.max(1, minDepth), maxDraft),
            maxDepth: maxDraft,
            initialDepth: initialDepth,
            preserveFullBlockForLargeBlockDrafter: preserveFullBlockForLargeBlockDrafter
        )
    }
}

extension DFlashBlockDepthPolicy {
    public func clamped(toBlockSize blockSize: Int) -> DFlashBlockDepthPolicy {
        let ceiling = Swift.max(2, blockSize) - 1
        let nextMax = Swift.min(maxDepth, ceiling)
        let nextMin = Swift.min(minDepth, nextMax)
        var copy = DFlashBlockDepthPolicy(
            minDepth: nextMin,
            maxDepth: nextMax,
            initialDepth: Swift.min(Swift.max(currentDepth, nextMin), nextMax),
            ewmaAlpha: ewmaAlpha,
            zeroBackoffHysteresis: zeroBackoffHysteresis,
            preserveFullBlockForLargeBlockDrafter: preserveFullBlockForLargeBlockDrafter
        )
        copy.ewmaAccepted = Swift.min(ewmaAccepted, Double(nextMax))
        copy.hasObservedRound = hasObservedRound
        copy.consecutiveFullRounds = consecutiveFullRounds
        copy.consecutiveZeroRounds = consecutiveZeroRounds
        copy.totalRounds = totalRounds
        return copy
    }

    @discardableResult
    public mutating func recordRound(proposed: Int, accepted: Int) -> Int {
        let safeProposed = Swift.max(0, proposed)
        totalRounds += 1
        guard safeProposed > 0 else {
            return recordZeroAcceptance()
        }
        let safeAccepted = Swift.min(Swift.max(0, accepted), safeProposed)
        updateEWMA(accepted: safeAccepted)
        if safeAccepted == safeProposed {
            return recordFullAcceptance()
        }
        if safeAccepted == 0 {
            return recordZeroAcceptance()
        }
        return recordPartialAcceptance(accepted: safeAccepted)
    }

    private mutating func updateEWMA(accepted: Int) {
        if !hasObservedRound {
            ewmaAccepted = Double(accepted)
            hasObservedRound = true
        } else {
            ewmaAccepted = ewmaAlpha * Double(accepted) + (1.0 - ewmaAlpha) * ewmaAccepted
        }
    }

    private mutating func recordFullAcceptance() -> Int {
        consecutiveFullRounds += 1
        consecutiveZeroRounds = 0
        if preserveFullBlockForLargeBlockDrafter && maxDepth >= 8 {
            currentDepth = maxDepth
            return currentDepth
        }
        let stepTarget = currentDepth >= maxDepth - 2 ? maxDepth : currentDepth + 2
        let scaled = ewmaAccepted * 1.5
        let ewmaTarget = scaled >= Double(maxDepth) ? maxDepth : Int(ceil(scaled))
        currentDepth = clampDepth(Swift.max(stepTarget, ewmaTarget))
        return currentDepth
    }

    private mutating func recordPartialAcceptance(accepted: Int) -> Int {
        consecutiveFullRounds = 0
        consecutiveZeroRounds = 0
        if preserveFullBlockForLargeBlockDrafter && maxDepth >= 8 {
            currentDepth = maxDepth
            return currentDepth
        }
        let stepTarget = accepted >= maxDepth - 2 ? maxDepth : accepted + 2
        let padded = ewmaAccepted + 1.5
        let ewmaTarget = padded >= Double(maxDepth) ? maxDepth : Int(ceil(padded))
        currentDepth = clampDepth(Swift.max(stepTarget, ewmaTarget))
        return currentDepth
    }

    private mutating func recordZeroAcceptance() -> Int {
        consecutiveFullRounds = 0
        consecutiveZeroRounds += 1
        if consecutiveZeroRounds >= zeroBackoffHysteresis {
            currentDepth = clampDepth(currentDepth / 2)
        }
        return currentDepth
    }

    private func clampDepth(_ candidate: Int) -> Int {
        Swift.min(Swift.max(candidate, minDepth), maxDepth)
    }
}
