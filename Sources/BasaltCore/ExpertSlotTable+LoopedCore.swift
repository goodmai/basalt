import Foundation

public struct CoreRangeEvictionBias: Sendable, Equatable {
    public let coreRange: Range<Int>
    public let corePassMultiplier: UInt64
    public let tailScanDepth: Int

    public init(coreRange: Range<Int>, corePassMultiplier: UInt64, tailScanDepth: Int = 24) {
        self.coreRange = coreRange
        self.corePassMultiplier = max(1, corePassMultiplier)
        self.tailScanDepth = max(1, tailScanDepth)
    }

    public func score(layer: Int, decayedFreq: UInt64) -> UInt64 {
        let base = decayedFreq == UInt64.max ? UInt64.max : decayedFreq + 1
        let weight = coreRange.contains(layer) ? corePassMultiplier : 1
        let (product, overflow) = base.multipliedReportingOverflow(by: weight)
        return overflow ? UInt64.max : product
    }
}

public struct LoopedCoreTableState: Sendable, Equatable {
    public var defaultLayer: Int
    public var bias: CoreRangeEvictionBias
    public var mode: ExpertIOMode
    public var decodeWindows: UInt64
    public var freq16: [Int: UInt16]
    public var slotLayers: [Int: Int]

    public init(
        defaultLayer: Int = 0,
        bias: CoreRangeEvictionBias,
        mode: ExpertIOMode = .decode
    ) {
        self.defaultLayer = defaultLayer
        self.bias = bias
        self.mode = mode
        self.decodeWindows = 0
        self.freq16 = [:]
        self.slotLayers = [:]
    }

    public mutating func recordHit(_ expert: Int) {
        let current = freq16[expert] ?? 0
        if current < UInt16.max {
            freq16[expert] = current + 1
        }
    }

    public mutating func advanceDecodeWindow() {
        decodeWindows &+= 1
        if (decodeWindows & 63) == 0 {
            for key in freq16.keys {
                if let val = freq16[key] {
                    freq16[key] = val >> 1
                }
            }
        }
    }
}

extension ExpertSlotTable {
    public mutating func configureCoreRange(
        layer: Int,
        bias: CoreRangeEvictionBias,
        mode: ExpertIOMode = .decode
    ) {
        if var existing = coreState {
            existing.defaultLayer = layer
            existing.bias = bias
            existing.mode = mode
            coreState = existing
        } else {
            coreState = LoopedCoreTableState(defaultLayer: layer, bias: bias, mode: mode)
        }
    }

    public mutating func setStreamingMode(_ mode: ExpertIOMode) {
        coreState?.mode = mode
    }

    public mutating func setSlotLayer(_ layer: Int, forSlot slot: Int) {
        coreState?.slotLayers[slot] = layer
    }

    public mutating func advanceCoreDecodeWindow() {
        coreState?.advanceDecodeWindow()
    }

    public mutating func seedSTRPPriors(rankedPairs: [(layer: Int, expert: Int)]) {
        let total = rankedPairs.count
        guard total > 0 else { return }
        let tableLayer = coreState?.defaultLayer
        for (index, pair) in rankedPairs.enumerated() {
            if let tableLayer, pair.layer != tableLayer { continue }
            let prior = UInt16(max(1, 16 - (index * 16) / max(1, total)))
            let existingPrior = coreState?.freq16[pair.expert] ?? 0
            coreState?.freq16[pair.expert] = max(existingPrior, prior)
            let currentEpochVal = currentEpoch
            let existing = frequencies[pair.expert]?.score ?? 0
            frequencies[pair.expert] = FrequencyEntry(score: max(existing, Double(prior)), epoch: currentEpochVal)
        }
    }

    public func coreFrequency(of expert: Int) -> UInt16 {
        coreState?.freq16[expert] ?? 0
    }

    mutating func selectCoreAwareVictim(
        excluding pinned: Set<Int>,
        protectRecent: Bool,
        state: LoopedCoreTableState
    ) -> Int? {
        let orderedTail = (0 ..< capacity).sorted { lastUse[$0] < lastUse[$1] }
        if state.mode == .prefill,
           state.bias.corePassMultiplier > 1,
           !state.bias.coreRange.isEmpty,
           let nonCoreSlot = selectPromptModeNonCoreVictim(
               tailSlots: orderedTail,
               excluding: pinned,
               protectRecent: protectRecent,
               state: state
           ) {
            return nonCoreSlot
        }
        return selectFrequencyWeightedVictim(
            tailSlots: orderedTail,
            excluding: pinned,
            protectRecent: protectRecent,
            state: state
        )
    }

    private func selectPromptModeNonCoreVictim(
        tailSlots: [Int],
        excluding pinned: Set<Int>,
        protectRecent: Bool,
        state: LoopedCoreTableState
    ) -> Int? {
        var bestSlot: Int?
        var bestScore = UInt64.max
        var seenNonCore = 0
        let maxNonCore = max(state.bias.tailScanDepth, 16)
        for (steps, slot) in tailSlots.enumerated() {
            if steps >= 768 || seenNonCore >= maxNonCore { break }
            guard let expert = expertIn[slot] else { return slot }
            if isBlocked(expert: expert, slot: slot, pinned: pinned, protectRecent: protectRecent) {
                continue
            }
            if prefetched.contains(expert) || speculative.contains(expert) {
                return slot
            }
            let slotLayer = state.slotLayers[slot] ?? state.defaultLayer
            if !state.bias.coreRange.contains(slotLayer) {
                let freq = UInt64(state.freq16[expert] ?? 0) + 1
                if freq < bestScore {
                    bestScore = freq
                    bestSlot = slot
                }
                seenNonCore += 1
            }
        }
        return bestSlot
    }

    private func selectFrequencyWeightedVictim(
        tailSlots: [Int],
        excluding pinned: Set<Int>,
        protectRecent: Bool,
        state: LoopedCoreTableState
    ) -> Int? {
        var bestSlot: Int?
        var bestScore = UInt64.max
        var seen = 0
        for slot in tailSlots {
            if seen >= state.bias.tailScanDepth { break }
            guard let expert = expertIn[slot] else { return slot }
            if isBlocked(expert: expert, slot: slot, pinned: pinned, protectRecent: protectRecent) {
                continue
            }
            if prefetched.contains(expert) || speculative.contains(expert) {
                return slot
            }
            let slotLayer = state.slotLayers[slot] ?? state.defaultLayer
            let freq = UInt64(state.freq16[expert] ?? 0)
            let score = state.bias.score(layer: slotLayer, decayedFreq: freq)
            if score < bestScore {
                bestScore = score
                bestSlot = slot
            }
            seen += 1
        }
        return bestSlot
    }
}
