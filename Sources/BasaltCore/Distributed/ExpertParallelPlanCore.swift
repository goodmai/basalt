import Foundation

public struct ExpertParallelTopology: Sendable, Equatable, Codable {
    public let numExperts: Int
    public let peerIDs: [String]
    public let capacityFactor: Double

    public init(numExperts: Int, peerIDs: [String], capacityFactor: Double = 2.0) {
        self.numExperts = numExperts
        self.peerIDs = peerIDs
        self.capacityFactor = capacityFactor
    }

    @discardableResult
    public func validated() throws(BasaltError) -> ExpertParallelTopology {
        guard numExperts >= 1 else {
            throw .invalidRequestStructure(details: "expert parallel topology requires numExperts >= 1, got \(numExperts)")
        }
        guard !peerIDs.isEmpty else {
            throw .invalidRequestStructure(details: "expert parallel topology requires at least one peerID")
        }
        var seen: Set<String> = []
        seen.reserveCapacity(peerIDs.count)
        for peerID in peerIDs {
            let trimmed = peerID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else {
                throw .invalidRequestStructure(details: "expert parallel topology peerID must not be empty")
            }
            guard seen.insert(peerID).inserted else {
                throw .invalidRequestStructure(details: "expert parallel topology contains duplicate peerID '\(peerID)'")
            }
        }
        guard capacityFactor.isFinite, capacityFactor >= 1.0 else {
            throw .invalidRequestStructure(details: "expert parallel capacityFactor must be finite and >= 1.0, got \(capacityFactor)")
        }
        return self
    }
}

public struct ExpertShardAssignment: Sendable, Equatable {
    public let topology: ExpertParallelTopology
    public let activeWorldSize: Int

    public init(topology: ExpertParallelTopology) throws(BasaltError) {
        let valid = try topology.validated()
        self.topology = valid
        self.activeWorldSize = max(1, min(valid.numExperts, valid.peerIDs.count))
    }

    public func ownerIndex(forExpert expert: Int) -> Int {
        let clamped = max(0, min(topology.numExperts - 1, expert))
        let product = UInt(clamped).multipliedFullWidth(by: UInt(activeWorldSize))
        let (quotient, _) = UInt(topology.numExperts).dividingFullWidth(product)
        return min(activeWorldSize - 1, Int(quotient))
    }

    public func ownerPeerID(forExpert expert: Int) -> String {
        topology.peerIDs[ownerIndex(forExpert: expert)]
    }

    public func experts(forPeerID peerID: String) -> [Int] {
        var owned: [Int] = []
        for expert in 0 ..< topology.numExperts where ownerPeerID(forExpert: expert) == peerID {
            owned.append(expert)
        }
        return owned
    }

    public func expertRange(forPeerID peerID: String) -> Range<Int> {
        let owned = experts(forPeerID: peerID)
        guard let first = owned.first, let last = owned.last else { return 0 ..< 0 }
        return first ..< (last + 1)
    }
}

public struct ExpertParallelRouteEntry: Sendable, Equatable, Codable {
    public let tokenIndex: Int
    public let slotIndex: Int
    public let expert: Int
    public let weight: Float

    public init(tokenIndex: Int, slotIndex: Int, expert: Int, weight: Float) {
        self.tokenIndex = tokenIndex
        self.slotIndex = slotIndex
        self.expert = expert
        self.weight = weight
    }
}

public struct ExpertParallelPeerBatch: Sendable, Equatable {
    public let peerID: String
    public let entries: [ExpertParallelRouteEntry]

    public init(peerID: String, entries: [ExpertParallelRouteEntry]) {
        self.peerID = peerID
        self.entries = entries
    }
}

public struct ExpertParallelPeerContribution: Sendable, Equatable {
    public let peerID: String
    public let entries: [ExpertParallelRouteEntry]
    public let outputs: [[Float]]

    public init(peerID: String, entries: [ExpertParallelRouteEntry], outputs: [[Float]]) {
        self.peerID = peerID
        self.entries = entries
        self.outputs = outputs
    }
}

public struct ExpertParallelDispatchPlan: Sendable, Equatable {
    public let topology: ExpertParallelTopology
    public let tokenCount: Int
    public let topK: Int
    public let expertCapacity: Int
    public let peerBatches: [ExpertParallelPeerBatch]
    public let batchesByPeer: [String: [ExpertParallelRouteEntry]]
    public let droppedOverflowCount: Int
    public let perPeerLoad: [String: Int]
    public let loadImbalanceRatio: Double

    public static func expertCapacity(
        numExperts: Int,
        tokenCount: Int,
        topK: Int,
        capacityFactor: Double
    ) -> Int {
        guard numExperts > 0, tokenCount > 0, topK > 0, capacityFactor.isFinite, capacityFactor > 0 else { return 0 }
        let maxSafeCap = Double(1 << 61)
        let (totalSlots, overflow) = tokenCount.multipliedReportingOverflow(by: topK)
        let capBound = overflow ? maxSafeCap : min(maxSafeCap, Double(totalSlots))
        let raw = min(capBound, ceil(capacityFactor * (Double(tokenCount) * Double(topK)) / Double(numExperts)))
        return max(1, Int(raw))
    }

    public static func build(
        topology: ExpertParallelTopology,
        topKIndices: [[Int]],
        topKWeights: [[Float]]
    ) throws(BasaltError) -> ExpertParallelDispatchPlan {
        let assignment = try ExpertShardAssignment(topology: topology)
        let validTop = assignment.topology
        let topK = try validateRoutingInputs(
            numExperts: validTop.numExperts, topKIndices: topKIndices, topKWeights: topKWeights
        )
        let tokenCount = topKIndices.count
        let cap = expertCapacity(
            numExperts: validTop.numExperts, tokenCount: tokenCount, topK: topK, capacityFactor: validTop.capacityFactor
        )
        var grouped: [String: [ExpertParallelRouteEntry]] = [:]
        for peerID in validTop.peerIDs { grouped[peerID] = [] }
        var expertUsage = [Int](repeating: 0, count: validTop.numExperts)
        var dropped = 0
        for tokenIdx in 0 ..< tokenCount {
            for slotIdx in 0 ..< topK {
                let expert = topKIndices[tokenIdx][slotIdx]
                if expertUsage[expert] >= cap {
                    dropped += 1
                    continue
                }
                expertUsage[expert] += 1
                let peerID = assignment.ownerPeerID(forExpert: expert)
                let entry = ExpertParallelRouteEntry(
                    tokenIndex: tokenIdx, slotIndex: slotIdx, expert: expert, weight: topKWeights[tokenIdx][slotIdx]
                )
                grouped[peerID, default: []].append(entry)
            }
        }
        return finalizePlan(
            topology: validTop, tokenCount: tokenCount, topK: topK, expertCapacity: cap, grouped: grouped, dropped: dropped
        )
    }

    public static func combineRemoteOutputs(
        tokenCount: Int,
        hiddenDim: Int,
        contributions: [ExpertParallelPeerContribution]
    ) throws(BasaltError) -> [[Float]] {
        guard tokenCount >= 0, hiddenDim >= 0 else {
            throw .invalidRequestStructure(details: "combineRemoteOutputs requires non-negative tokenCount and hiddenDim")
        }
        if tokenCount == 0 {
            for part in contributions where !part.entries.isEmpty || !part.outputs.isEmpty {
                throw .invalidRequestStructure(details: "combineRemoteOutputs received entries for empty token batch")
            }
            return []
        }
        var combined = Array(repeating: [Float](repeating: 0, count: hiddenDim), count: tokenCount)
        for part in contributions {
            guard part.entries.count == part.outputs.count else {
                throw .invalidRequestStructure(
                    details: "peer '\(part.peerID)' entry count \(part.entries.count) != output count \(part.outputs.count)"
                )
            }
            for idx in part.entries.indices {
                let entry = part.entries[idx]
                let vec = part.outputs[idx]
                guard entry.tokenIndex >= 0, entry.tokenIndex < tokenCount else {
                    throw .invalidRequestStructure(
                        details: "peer '\(part.peerID)' tokenIndex \(entry.tokenIndex) out of bounds 0..<\(tokenCount)"
                    )
                }
                guard vec.count == hiddenDim else {
                    throw .invalidRequestStructure(
                        details: "peer '\(part.peerID)' output dim \(vec.count) != hiddenDim \(hiddenDim)"
                    )
                }
                guard entry.weight.isFinite else {
                    throw .invalidRequestStructure(details: "peer '\(part.peerID)' non-finite routing weight")
                }
                let weight = entry.weight
                for dim in 0 ..< hiddenDim {
                    let value = vec[dim]
                    guard value.isFinite else {
                        throw .invalidRequestStructure(details: "peer '\(part.peerID)' non-finite expert output")
                    }
                    let next = combined[entry.tokenIndex][dim] + weight * value
                    guard next.isFinite else {
                        throw .invalidRequestStructure(details: "peer '\(part.peerID)' non-finite accumulated output")
                    }
                    combined[entry.tokenIndex][dim] = next
                }
            }
        }
        return combined
    }

    private static func validateRoutingInputs(
        numExperts: Int,
        topKIndices: [[Int]],
        topKWeights: [[Float]]
    ) throws(BasaltError) -> Int {
        guard topKIndices.count == topKWeights.count else {
            throw .invalidRequestStructure(
                details: "topKIndices count \(topKIndices.count) != topKWeights count \(topKWeights.count)"
            )
        }
        guard !topKIndices.isEmpty else { return 0 }
        let topK = topKIndices[0].count
        guard topK > 0 else {
            throw .invalidRequestStructure(details: "topK must be >= 1 for non-empty routing batch")
        }
        for tokenIdx in topKIndices.indices {
            guard topKIndices[tokenIdx].count == topK, topKWeights[tokenIdx].count == topK else {
                throw .invalidRequestStructure(details: "inconsistent topK row length at token \(tokenIdx)")
            }
            for slotIdx in 0 ..< topK {
                let expert = topKIndices[tokenIdx][slotIdx]
                guard expert >= 0, expert < numExperts else {
                    throw .invalidRequestStructure(details: "routed expert \(expert) out of bounds 0..<\(numExperts)")
                }
                guard topKWeights[tokenIdx][slotIdx].isFinite else {
                    throw .invalidRequestStructure(details: "non-finite routing weight at token \(tokenIdx) slot \(slotIdx)")
                }
            }
        }
        return topK
    }

    private static func finalizePlan(
        topology: ExpertParallelTopology,
        tokenCount: Int,
        topK: Int,
        expertCapacity: Int,
        grouped: [String: [ExpertParallelRouteEntry]],
        dropped: Int
    ) -> ExpertParallelDispatchPlan {
        var batches: [ExpertParallelPeerBatch] = []
        batches.reserveCapacity(topology.peerIDs.count)
        var perPeerLoad: [String: Int] = [:]
        var totalDispatched = 0
        var maxLoad = 0
        for peerID in topology.peerIDs {
            let entries = grouped[peerID] ?? []
            batches.append(ExpertParallelPeerBatch(peerID: peerID, entries: entries))
            perPeerLoad[peerID] = entries.count
            totalDispatched += entries.count
            if entries.count > maxLoad { maxLoad = entries.count }
        }
        let imbalance: Double
        if totalDispatched == 0 {
            imbalance = 1.0
        } else {
            let meanLoad = Double(totalDispatched) / Double(topology.peerIDs.count)
            imbalance = Double(maxLoad) / meanLoad
        }
        return ExpertParallelDispatchPlan(
            topology: topology,
            tokenCount: tokenCount,
            topK: topK,
            expertCapacity: expertCapacity,
            peerBatches: batches,
            batchesByPeer: grouped,
            droppedOverflowCount: dropped,
            perPeerLoad: perPeerLoad,
            loadImbalanceRatio: imbalance
        )
    }
}
