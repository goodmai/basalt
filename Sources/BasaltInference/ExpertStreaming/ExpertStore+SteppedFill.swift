import BasaltCore
import Darwin
import Foundation

extension ModuleSlots {
    mutating func wireSlotRange(_ range: Range<Int>) -> Int {
        var locked = 0
        for index in 0 ..< buffers.count {
            locked += buffers[index].lockSlotRange(range)
        }
        return locked
    }

    mutating func unlockAllSlots() {
        for index in 0 ..< buffers.count {
            buffers[index].unlockMemory()
        }
    }
}

extension ExpertStore {
    struct RankedExpertPair: Sendable, Equatable {
        let group: Int
        let expert: Int
        let costBytes: Int64
        let fileOffset: Int64
    }

    struct SteppedFillOptions: Sendable {
        let wireSteps: Bool
        let minSlotsPerGroup: Int
        let stepBytes: Int64

        init(
            wireSteps: Bool,
            minSlotsPerGroup: Int = 0,
            stepBytes: Int64 = SteppedArenaFillPlanner.defaultStepBytes
        ) {
            self.wireSteps = wireSteps
            self.minSlotsPerGroup = minSlotsPerGroup
            self.stepBytes = stepBytes
        }
    }

    func steppedWarmFill(
        rankedPairs: [(group: Int, expert: Int)],
        host: ExpertArenaHost,
        options: SteppedFillOptions,
        availableNowProvider: (() -> Int64)? = nil
    ) -> SteppedFillPlan {
        let pairs = rankedPairs.compactMap { pair -> RankedExpertPair? in
            guard pair.group >= 0, pair.group < groups.count else { return nil }
            let state = groups[pair.group]
            let cost = state.modules.reduce(Int64(0)) { $0 + layouts[$1].expertBytes.rawValue }
            let off = layouts[state.entry].weight.location(expert: pair.expert).offset
            return RankedExpertPair(group: pair.group, expert: pair.expert, costBytes: cost, fileOffset: off)
        }
        let reservedTotal = slotBytes.rawValue
        var index = 0
        var filledBytes: Int64 = 0
        var stoppedEarly = false
        var wiredAnyStep = false
        let availProvider = availableNowProvider ?? {
            FileCacheAwareAvailability.liveCleanAvailableBytes(totalRAM: host.totalRAMBytes.rawValue)
        }
        while index < pairs.count {
            var batchCost: Int64 = 0
            var nextIndex = index
            while nextIndex < pairs.count && (batchCost < options.stepBytes || nextIndex == index) {
                batchCost += pairs[nextIndex].costBytes
                nextIndex += 1
            }
            let unfilled = max(0, reservedTotal - filledBytes)
            guard SteppedArenaFillPlanner.arenaGrow(
                totalRAMBytes: host.totalRAMBytes.rawValue,
                availableNowBytes: availProvider(),
                stepBytes: batchCost,
                unfilledBytes: unfilled,
                explicitOverride: budgetPlan?.usedExplicitOverride ?? false
            ) else {
                stoppedEarly = true
                break
            }
            let stepSlice = pairs[index ..< nextIndex].sorted { $0.fileOffset < $1.fileOffset }
            let wiredStep = fillAndWireStep(stepSlice, wireStep: options.wireSteps)
            if wiredStep > 0 { wiredAnyStep = true }
            filledBytes += batchCost
            index = nextIndex
        }
        if stoppedEarly && wiredAnyStep {
            for idx in 0 ..< modules.count { modules[idx].unlockAllSlots() }
            wiredBytes = .zero
        }
        let retired = stoppedEarly ? max(0, pairs.count - max(index, options.minSlotsPerGroup)) : 0
        return SteppedFillPlan(
            filledCount: index,
            filledBytes: filledBytes,
            retiredCount: retired,
            stoppedEarly: stoppedEarly
        )
    }

    private func fillAndWireStep(_ stepPairs: [RankedExpertPair], wireStep: Bool) -> Int {
        var stepRequests: [ExpertReader.Request] = []
        var stepLoadedBytes: Int64 = 0
        var wiredThisStep = 0
        for pair in stepPairs {
            let state = groups[pair.group]
            for member in state.modules {
                let loads = modules[member].table.fillEmpty([pair.expert])
                guard !loads.isEmpty else { continue }
                let reqs = requests(module: member, loads)
                stepRequests.append(contentsOf: reqs)
                let readSize = reqs.reduce(Int64(0)) { $0 + Int64($1.count) }
                stepLoadedBytes += readSize
                stats.warmed += loads.count
                if wireStep {
                    for load in loads {
                        wiredThisStep += modules[member].wireSlotRange(load.slot ..< (load.slot + 1))
                    }
                }
            }
        }
        if !stepRequests.isEmpty {
            ExpertReader.read(stepRequests)
            stats.recordIOCompletion(mode: .initialFill, deliveredBytes: stepLoadedBytes)
        }
        if wiredThisStep > 0 {
            wiredBytes += ByteCount(Int64(wiredThisStep))
        }
        return wiredThisStep
    }
}
