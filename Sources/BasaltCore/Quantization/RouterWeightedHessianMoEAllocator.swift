import Foundation

public struct MoEExpertSensitivityInput: Sendable, Codable, Equatable {
    public var layerIndex: Int
    public var expertIndex: Int
    public var parameterCount: UInt64
    public var routerActivationProb: Double
    public var meanRouterGateSquared: Double
    public var hessianTrace: Double
    public var isSharedExpert: Bool

    public init(
        layerIndex: Int,
        expertIndex: Int,
        parameterCount: UInt64,
        routerActivationProb: Double,
        meanRouterGateSquared: Double,
        hessianTrace: Double
    ) {
        self.layerIndex = layerIndex
        self.expertIndex = expertIndex
        self.parameterCount = parameterCount
        self.routerActivationProb = routerActivationProb
        self.meanRouterGateSquared = meanRouterGateSquared
        self.hessianTrace = hessianTrace
        self.isSharedExpert = false
    }

    public static func shared(
        layerIndex: Int,
        expertIndex: Int,
        parameterCount: UInt64,
        routerActivationProb: Double,
        meanRouterGateSquared: Double,
        hessianTrace: Double
    ) -> MoEExpertSensitivityInput {
        MoEExpertSensitivityInput(
            layerIndex: layerIndex, expertIndex: expertIndex, parameterCount: parameterCount,
            routerActivationProb: routerActivationProb, meanRouterGateSquared: meanRouterGateSquared,
            hessianTrace: hessianTrace
        ).withSharedExpert(true)
    }

    public func withSharedExpert(_ isShared: Bool = true) -> MoEExpertSensitivityInput {
        var copy = self
        copy.isSharedExpert = isShared
        return copy
    }

    public var weightedSensitivity: Double {
        RouterWeightedHessianMoEAllocator.sensitivity(for: self)
    }

    public func validate() throws(BasaltError) {
        guard layerIndex >= 0, expertIndex >= 0 else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: negative expert coordinate (\(layerIndex), \(expertIndex))")
        }
        guard parameterCount > 0 else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: parameterCount must be positive")
        }
        try Self.validateMetric(routerActivationProb, name: "routerActivationProb")
        try Self.validateMetric(meanRouterGateSquared, name: "meanRouterGateSquared")
        try Self.validateMetric(hessianTrace, name: "hessianTrace")
        guard (routerActivationProb * meanRouterGateSquared * hessianTrace).isFinite else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: sensitivity product overflows Double")
        }
    }

    private static func validateMetric(_ value: Double, name: String) throws(BasaltError) {
        guard value.isFinite, value >= 0.0 else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: \(name) must be finite and non-negative")
        }
    }
}

public struct RouterWeightedHessianMoEConfig: Sendable, Codable, Equatable {
    public static let defaultCandidateBits: [Int] = [2, 3, 4, 6, 8]

    public var targetAverageBits: Double
    public var candidateBits: [Int]
    public var groupSize: Int
    public var groupScaleOverheadBits: Int
    public var sharedExpertMinBits: Int
    public var boundaryLayerMinBits: Int
    public var protectBoundaryLayers: Bool
    public var explicitBudgetBytes: UInt64?

    public init(
        targetAverageBits: Double = 2.8,
        candidateBits: [Int] = Self.defaultCandidateBits,
        groupSize: Int = 128,
        groupScaleOverheadBits: Int = 32,
        sharedExpertMinBits: Int = 4,
        protectBoundaryLayers: Bool = true
    ) {
        self.targetAverageBits = targetAverageBits
        self.candidateBits = candidateBits
        self.groupSize = groupSize
        self.groupScaleOverheadBits = groupScaleOverheadBits
        self.sharedExpertMinBits = sharedExpertMinBits
        self.boundaryLayerMinBits = sharedExpertMinBits
        self.protectBoundaryLayers = protectBoundaryLayers
        self.explicitBudgetBytes = nil
    }

    public func withBoundaryLayerMinBits(_ bits: Int) -> RouterWeightedHessianMoEConfig {
        var copy = self
        copy.boundaryLayerMinBits = bits
        return copy
    }

    public func withExplicitBudgetBytes(_ bytes: UInt64?) -> RouterWeightedHessianMoEConfig {
        var copy = self
        copy.explicitBudgetBytes = bytes
        return copy
    }

    public func validate() throws(BasaltError) {
        guard targetAverageBits.isFinite, targetAverageBits >= 1.5, targetAverageBits <= 8.0 else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: targetAverageBits must be in 1.5...8.0")
        }
        guard groupSize >= 1, groupScaleOverheadBits >= 0 else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: groupSize >= 1 and groupScaleOverheadBits >= 0 required")
        }
        let maxCandidate = try validateCandidateBits()
        guard sharedExpertMinBits >= 1, sharedExpertMinBits <= maxCandidate else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: sharedExpertMinBits must be in 1...\(maxCandidate)")
        }
        guard boundaryLayerMinBits >= 1, !protectBoundaryLayers || boundaryLayerMinBits <= maxCandidate else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: boundaryLayerMinBits must be in 1...\(maxCandidate)")
        }
        if let explicitBudgetBytes, explicitBudgetBytes == 0 {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: explicitBudgetBytes must be positive")
        }
    }

    private func validateCandidateBits() throws(BasaltError) -> Int {
        guard let first = candidateBits.first, let last = candidateBits.last else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: candidateBits must not be empty")
        }
        guard first >= 1, last <= 16 else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: candidateBits must lie in 1...16")
        }
        for index in 1 ..< candidateBits.count {
            guard candidateBits[index] > candidateBits[index - 1] else {
                throw .invalidRequestStructure(details: "router-weighted MoE allocator: candidateBits must be strictly increasing")
            }
        }
        return last
    }
}

public struct MoEExpertBitAllocation: Sendable, Codable, Equatable {
    public var layerIndex: Int
    public var expertIndex: Int
    public var parameterCount: UInt64
    public var isSharedExpert: Bool
    public var isBoundaryProtected: Bool
    public var sensitivity: Double
    public var floorBits: Int
    public var allocatedBits: Int
    public var allocatedBytes: UInt64
    public var distortion: Double
}

public struct RouterWeightedHessianMoEPlan: Sendable, Codable, Equatable {
    public var allocations: [MoEExpertBitAllocation]
    public var totalParameters: UInt64
    public var budgetBytes: UInt64
    public var totalBytes: UInt64
    public var remainingBytes: UInt64
    public var baselineDistortion: Double
    public var totalDistortion: Double
    public var effectiveAverageBits: Double
    public var estimatedDistortionReductionRatio: Double
    public var bitwidthHistogram: [Int: Int]
    public var budgetUtilization: Double

    public func allocation(layerIndex: Int, expertIndex: Int) -> MoEExpertBitAllocation? {
        var low = 0
        var high = allocations.count
        while low < high {
            let mid = low + ((high - low) >> 1)
            let item = allocations[mid]
            if item.layerIndex == layerIndex && item.expertIndex == expertIndex { return item }
            if item.layerIndex < layerIndex || (item.layerIndex == layerIndex && item.expertIndex < expertIndex) {
                low = mid + 1
            } else {
                high = mid
            }
        }
        return nil
    }
}

public enum RouterWeightedHessianMoEAllocator: Sendable {
    public static func sensitivity(for input: MoEExpertSensitivityInput) -> Double {
        guard input.routerActivationProb.isFinite,
              input.meanRouterGateSquared.isFinite,
              input.hessianTrace.isFinite
        else { return 0.0 }
        let p = max(0.0, input.routerActivationProb)
        let g2 = max(0.0, input.meanRouterGateSquared)
        let trH = max(0.0, input.hessianTrace)
        let product = p * g2 * trH
        return product.isFinite ? product : 0.0
    }

    public static func distortion(sensitivity: Double, bits: Int) -> Double {
        guard sensitivity.isFinite, sensitivity > 0.0, bits >= 0 else { return 0.0 }
        let result = sensitivity * Foundation.pow(2.0, -2.0 * Double(bits))
        return result.isFinite ? result : 0.0
    }

    public static func effectiveBytes(
        parameterCount: UInt64,
        bits: Int,
        groupSize: Int,
        groupScaleOverheadBits: Int
    ) throws(BasaltError) -> UInt64 {
        guard bits >= 1, groupSize >= 1, groupScaleOverheadBits >= 0 else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: invalid byte-cost parameters")
        }
        guard parameterCount > 0 else { return 0 }
        let (weightBits, weightOverflow) = parameterCount.multipliedReportingOverflow(by: UInt64(bits))
        guard !weightOverflow else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: weight bit count overflows UInt64")
        }
        let groupCount = ((parameterCount - 1) / UInt64(groupSize)) + 1
        let (overheadBits, overheadOverflow) = groupCount.multipliedReportingOverflow(by: UInt64(groupScaleOverheadBits))
        guard !overheadOverflow else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: group-scale bit count overflows UInt64")
        }
        let (totalBits, sumOverflow) = weightBits.addingReportingOverflow(overheadBits)
        guard !sumOverflow else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: total bit count overflows UInt64")
        }
        return (totalBits / 8) + (totalBits % 8 == 0 ? 0 : 1)
    }

    public static func budgetBytes(totalParameters: UInt64, targetAverageBits: Double) throws(BasaltError) -> UInt64 {
        guard targetAverageBits.isFinite, targetAverageBits > 0.0 else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: targetAverageBits must be finite and positive")
        }
        let raw = (Double(totalParameters) * targetAverageBits / 8.0).rounded(.down)
        guard raw.isFinite, raw >= 0.0, raw < Double(UInt64.max) else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: byte budget overflows UInt64")
        }
        return UInt64(raw)
    }

    public static func rankBySensitivity(_ experts: [MoEExpertSensitivityInput]) -> [MoEExpertSensitivityInput] {
        let scored = experts.map { (expert: $0, score: sensitivity(for: $0)) }
        let ordered = scored.sorted { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            if lhs.expert.layerIndex != rhs.expert.layerIndex { return lhs.expert.layerIndex < rhs.expert.layerIndex }
            return lhs.expert.expertIndex < rhs.expert.expertIndex
        }
        return ordered.map(\.expert)
    }

    public static func allocate(
        experts: [MoEExpertSensitivityInput],
        config: RouterWeightedHessianMoEConfig = .init()
    ) throws(BasaltError) -> RouterWeightedHessianMoEPlan {
        try config.validate()
        let prepared = try validateAndPrepare(experts)
        let resolvedBudget: UInt64
        if let explicit = config.explicitBudgetBytes {
            resolvedBudget = explicit
        } else {
            resolvedBudget = try budgetBytes(totalParameters: prepared.totalParameters, targetAverageBits: config.targetAverageBits)
        }
        let table = try buildLadders(sorted: prepared.sorted, distinctLayers: prepared.distinctLayers, config: config)
        guard table.floorBytes <= resolvedBudget else {
            throw .invalidRequestStructure(
                details: "router-weighted MoE allocator: floor \(table.floorBytes) bytes exceeds budget \(resolvedBudget) bytes"
            )
        }
        var chosen = [Int](repeating: 0, count: table.ladders.count)
        let totalBytes = greedyUpgrade(table: table, chosen: &chosen, budgetBytes: resolvedBudget, usedBytes: table.floorBytes)
        return summarize(
            table: table, chosen: chosen, totalParameters: prepared.totalParameters,
            budgetBytes: resolvedBudget, totalBytes: totalBytes
        )
    }
}

extension RouterWeightedHessianMoEAllocator {
    private struct BitOption: Sendable { let bits: Int; let bytes: UInt64; let distortion: Double }

    private struct ExpertLadder: Sendable {
        let input: MoEExpertSensitivityInput
        let sensitivity: Double
        let floorBits: Int
        let isBoundaryProtected: Bool
        let optionStart: Int
        let optionCount: Int
    }

    private struct LadderTable: Sendable {
        let ladders: [ExpertLadder]
        let options: [BitOption]
        let floorBytes: UInt64
        let baselineDistortion: Double
    }

    private static func validateAndPrepare(
        _ experts: [MoEExpertSensitivityInput]
    ) throws(BasaltError) -> (sorted: [MoEExpertSensitivityInput], totalParameters: UInt64, distinctLayers: Int) {
        guard !experts.isEmpty else {
            throw .invalidRequestStructure(details: "router-weighted MoE allocator: experts must not be empty")
        }
        let sorted = experts.sorted { lhs, rhs in
            if lhs.layerIndex != rhs.layerIndex { return lhs.layerIndex < rhs.layerIndex }
            return lhs.expertIndex < rhs.expertIndex
        }
        var totalParameters: UInt64 = 0
        var distinctLayers = 0
        var previousLayer = -1
        var previousExpert = -1
        for expert in sorted {
            try expert.validate()
            if expert.layerIndex == previousLayer && expert.expertIndex == previousExpert {
                throw .invalidRequestStructure(details: "router-weighted MoE allocator: duplicate expert (\(expert.layerIndex), \(expert.expertIndex))")
            }
            if expert.layerIndex != previousLayer {
                distinctLayers += 1
                previousLayer = expert.layerIndex
            }
            previousExpert = expert.expertIndex
            let (nextTotal, overflow) = totalParameters.addingReportingOverflow(expert.parameterCount)
            guard !overflow else {
                throw .invalidRequestStructure(details: "router-weighted MoE allocator: total parameterCount overflows UInt64")
            }
            totalParameters = nextTotal
        }
        return (sorted, totalParameters, distinctLayers)
    }

    private static func requiredFloorBits(
        for input: MoEExpertSensitivityInput,
        isBoundary: Bool,
        config: RouterWeightedHessianMoEConfig
    ) -> Int {
        var floorBits = config.candidateBits[0]
        if input.isSharedExpert { floorBits = max(floorBits, config.sharedExpertMinBits) }
        if isBoundary { floorBits = max(floorBits, config.boundaryLayerMinBits) }
        return floorBits
    }

    private static func buildLadders(
        sorted: [MoEExpertSensitivityInput],
        distinctLayers: Int,
        config: RouterWeightedHessianMoEConfig
    ) throws(BasaltError) -> LadderTable {
        let minLayer = sorted[0].layerIndex
        let maxLayer = sorted[sorted.count - 1].layerIndex
        let applyBoundaryFloor = config.protectBoundaryLayers && distinctLayers >= 3
        let minCandidateBits = config.candidateBits[0]
        var ladders: [ExpertLadder] = []
        ladders.reserveCapacity(sorted.count)
        var options: [BitOption] = []
        options.reserveCapacity(sorted.count * config.candidateBits.count)
        var floorBytes: UInt64 = 0
        var baselineDistortion = 0.0
        for input in sorted {
            let isBoundary = applyBoundaryFloor && (input.layerIndex == minLayer || input.layerIndex == maxLayer)
            let requiredFloor = requiredFloorBits(for: input, isBoundary: isBoundary, config: config)
            let sens = sensitivity(for: input)
            baselineDistortion += distortion(sensitivity: sens, bits: minCandidateBits)
            guard baselineDistortion.isFinite else {
                throw .invalidRequestStructure(details: "router-weighted MoE allocator: aggregate distortion overflows Double")
            }
            let start = options.count
            try appendOptions(for: input, sensitivity: sens, floorBits: requiredFloor, config: config, into: &options)
            let count = options.count - start
            guard count > 0 else {
                throw .invalidRequestStructure(details: "router-weighted MoE allocator: no candidate satisfies floor \(requiredFloor)")
            }
            let (nextFloor, overflow) = floorBytes.addingReportingOverflow(options[start].bytes)
            guard !overflow else {
                throw .invalidRequestStructure(details: "router-weighted MoE allocator: minimum floor bytes overflow UInt64")
            }
            floorBytes = nextFloor
            ladders.append(
                ExpertLadder(
                    input: input, sensitivity: sens, floorBits: options[start].bits,
                    isBoundaryProtected: isBoundary, optionStart: start, optionCount: count
                )
            )
        }
        return LadderTable(ladders: ladders, options: options, floorBytes: floorBytes, baselineDistortion: baselineDistortion)
    }

    private static func appendOptions(
        for input: MoEExpertSensitivityInput,
        sensitivity: Double,
        floorBits: Int,
        config: RouterWeightedHessianMoEConfig,
        into options: inout [BitOption]
    ) throws(BasaltError) {
        var lastIndex: Int?
        for bits in config.candidateBits where bits >= floorBits {
            let bytes = try effectiveBytes(
                parameterCount: input.parameterCount, bits: bits,
                groupSize: config.groupSize, groupScaleOverheadBits: config.groupScaleOverheadBits
            )
            let option = BitOption(bits: bits, bytes: bytes, distortion: distortion(sensitivity: sensitivity, bits: bits))
            if let prev = lastIndex, options[prev].bytes == bytes {
                options[prev] = option
            } else {
                lastIndex = options.count
                options.append(option)
            }
        }
    }
}

extension RouterWeightedHessianMoEAllocator {
    private struct UpgradeCandidate: Sendable {
        let expertOffset: Int
        let nextOptionIndex: Int
        let marginalGainPerByte: Double
        let deltaBytes: UInt64
        let layerIndex: Int
        let expertIndex: Int

        func hasHigherPriority(than other: UpgradeCandidate) -> Bool {
            if marginalGainPerByte != other.marginalGainPerByte { return marginalGainPerByte > other.marginalGainPerByte }
            if layerIndex != other.layerIndex { return layerIndex < other.layerIndex }
            if expertIndex != other.expertIndex { return expertIndex < other.expertIndex }
            return nextOptionIndex < other.nextOptionIndex
        }
    }

    private struct UpgradeHeap: Sendable {
        private var items: [UpgradeCandidate] = []

        init(capacity: Int) { items.reserveCapacity(capacity) }

        mutating func push(_ candidate: UpgradeCandidate) {
            items.append(candidate)
            siftUp(from: items.count - 1)
        }

        mutating func pop() -> UpgradeCandidate? {
            guard !items.isEmpty else { return nil }
            let top = items[0]
            let last = items.removeLast()
            if !items.isEmpty {
                items[0] = last
                siftDown(from: 0)
            }
            return top
        }

        private mutating func siftUp(from start: Int) {
            var index = start
            while index > 0 {
                let parent = (index - 1) >> 1
                if items[index].hasHigherPriority(than: items[parent]) {
                    items.swapAt(index, parent)
                    index = parent
                } else {
                    break
                }
            }
        }

        private mutating func siftDown(from start: Int) {
            var index = start
            let count = items.count
            while true {
                let left = (index << 1) + 1
                guard left < count else { break }
                let right = left + 1
                let best = (right < count && items[right].hasHigherPriority(than: items[left])) ? right : left
                if items[best].hasHigherPriority(than: items[index]) {
                    items.swapAt(index, best)
                    index = best
                } else {
                    break
                }
            }
        }
    }
}

extension RouterWeightedHessianMoEAllocator {
    private static func makeCandidate(
        expertOffset: Int,
        currentOption: Int,
        table: LadderTable,
        remainingBytes: UInt64
    ) -> UpgradeCandidate? {
        let ladder = table.ladders[expertOffset]
        let nextOption = currentOption + 1
        guard nextOption < ladder.optionCount else { return nil }
        let cur = table.options[ladder.optionStart + currentOption]
        let nxt = table.options[ladder.optionStart + nextOption]
        guard nxt.bytes > cur.bytes else { return nil }
        let deltaBytes = nxt.bytes - cur.bytes
        guard deltaBytes <= remainingBytes else { return nil }
        let gain = cur.distortion - nxt.distortion
        guard gain > 0.0, gain.isFinite else { return nil }
        let density = gain / Double(deltaBytes)
        guard density > 0.0, density.isFinite else { return nil }
        return UpgradeCandidate(
            expertOffset: expertOffset, nextOptionIndex: nextOption, marginalGainPerByte: density,
            deltaBytes: deltaBytes, layerIndex: ladder.input.layerIndex, expertIndex: ladder.input.expertIndex
        )
    }

    private static func greedyUpgrade(
        table: LadderTable,
        chosen: inout [Int],
        budgetBytes: UInt64,
        usedBytes: UInt64
    ) -> UInt64 {
        var currentBytes = usedBytes
        var heap = UpgradeHeap(capacity: table.ladders.count)
        let initialRemaining = budgetBytes - currentBytes
        for offset in table.ladders.indices {
            if let candidate = makeCandidate(
                expertOffset: offset, currentOption: chosen[offset], table: table, remainingBytes: initialRemaining
            ) {
                heap.push(candidate)
            }
        }
        while let top = heap.pop() {
            let remaining = budgetBytes - currentBytes
            guard top.deltaBytes <= remaining else { continue }
            chosen[top.expertOffset] = top.nextOptionIndex
            currentBytes += top.deltaBytes
            let nextRemaining = budgetBytes - currentBytes
            if let next = makeCandidate(
                expertOffset: top.expertOffset, currentOption: top.nextOptionIndex, table: table, remainingBytes: nextRemaining
            ) {
                heap.push(next)
            }
        }
        return currentBytes
    }

    private static func summarize(
        table: LadderTable,
        chosen: [Int],
        totalParameters: UInt64,
        budgetBytes: UInt64,
        totalBytes: UInt64
    ) -> RouterWeightedHessianMoEPlan {
        var allocations: [MoEExpertBitAllocation] = []
        allocations.reserveCapacity(table.ladders.count)
        var histogram: [Int: Int] = [:]
        var totalDistortion = 0.0
        for index in table.ladders.indices {
            let ladder = table.ladders[index]
            let choice = table.options[ladder.optionStart + chosen[index]]
            totalDistortion += choice.distortion
            histogram[choice.bits, default: 0] += 1
            allocations.append(
                MoEExpertBitAllocation(
                    layerIndex: ladder.input.layerIndex, expertIndex: ladder.input.expertIndex,
                    parameterCount: ladder.input.parameterCount, isSharedExpert: ladder.input.isSharedExpert,
                    isBoundaryProtected: ladder.isBoundaryProtected, sensitivity: ladder.sensitivity,
                    floorBits: ladder.floorBits, allocatedBits: choice.bits,
                    allocatedBytes: choice.bytes, distortion: choice.distortion
                )
            )
        }
        let effectiveBits = totalParameters > 0 ? (Double(totalBytes) * 8.0) / Double(totalParameters) : 0.0
        let reduction: Double
        if table.baselineDistortion > 0.0 {
            let raw = (table.baselineDistortion - totalDistortion) / table.baselineDistortion
            reduction = raw.isFinite ? max(0.0, min(1.0, raw)) : 0.0
        } else {
            reduction = 0.0
        }
        let utilization = budgetBytes > 0 ? min(1.0, Double(totalBytes) / Double(budgetBytes)) : 0.0
        return RouterWeightedHessianMoEPlan(
            allocations: allocations, totalParameters: totalParameters, budgetBytes: budgetBytes,
            totalBytes: totalBytes, remainingBytes: budgetBytes - totalBytes,
            baselineDistortion: table.baselineDistortion, totalDistortion: totalDistortion,
            effectiveAverageBits: effectiveBits, estimatedDistortionReductionRatio: reduction,
            bitwidthHistogram: histogram, budgetUtilization: utilization
        )
    }
}
