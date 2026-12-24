import Foundation

public struct BEVCell: Sendable, Codable, Equatable, Hashable {
    public let x: Int
    public let y: Int

    public init(x: Int, y: Int) {
        self.x = x
        self.y = y
    }

    public func manhattanDistanceDouble(to other: BEVCell) -> Double {
        abs(Double(x) - Double(other.x)) + abs(Double(y) - Double(other.y))
    }
}

public struct LSMSceneNode: Sendable, Codable, Equatable {
    public let id: String
    public let cell: BEVCell
    public let label: String
    public let embedding: [Double]
    public let confidence: Double

    public init(
        id: String,
        cell: BEVCell,
        label: String,
        embedding: [Double],
        confidence: Double
    ) throws(BasaltError) {
        guard FrontierVectorMath.isValidIdentifier(id) else {
            throw .invalidRequestStructure(details: "lsm_vlm node id invalid")
        }
        guard !embedding.isEmpty, embedding.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "lsm_vlm node embedding must be non-empty and finite")
        }
        guard confidence.isFinite, confidence >= 0.0, confidence <= 1.0 else {
            throw .invalidRequestStructure(details: "lsm_vlm node confidence must be finite in [0, 1]")
        }
        self.id = id
        self.cell = cell
        self.label = label
        self.embedding = embedding
        self.confidence = confidence
    }
}

public struct LSMSceneMemoryRouter: Sendable, Equatable {
    public let nodes: [LSMSceneNode]

    public init(nodes: [LSMSceneNode]) throws(BasaltError) {
        var seen: Set<String> = []
        seen.reserveCapacity(nodes.count)
        let expectedDim = nodes.first?.embedding.count
        for node in nodes {
            guard FrontierVectorMath.isValidIdentifier(node.id), seen.insert(node.id).inserted else {
                throw .invalidRequestStructure(details: "lsm_vlm invalid or duplicate node id '\(node.id)'")
            }
            guard !node.embedding.isEmpty, node.embedding.count == expectedDim, node.embedding.allSatisfy(\.isFinite),
                  node.confidence.isFinite, node.confidence >= 0.0, node.confidence <= 1.0
            else {
                throw .invalidRequestStructure(details: "lsm_vlm node '\(node.id)' failed embedding or confidence validation")
            }
        }
        self.nodes = nodes
    }

    public func route(
        queryEmbedding: [Double],
        anchorCell: BEVCell,
        radiusCells: Int,
        topK: Int
    ) throws(BasaltError) -> [LSMSceneNode] {
        guard radiusCells >= 0, topK > 0, !queryEmbedding.isEmpty, queryEmbedding.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "lsm_vlm route parameters invalid")
        }
        if let first = nodes.first, queryEmbedding.count != first.embedding.count {
            throw .invalidRequestStructure(details: "lsm_vlm queryEmbedding dim \(queryEmbedding.count) != \(first.embedding.count)")
        }
        let maxDist = Double(radiusCells)
        var scored: [(node: LSMSceneNode, score: Double)] = []
        for node in nodes where node.cell.manhattanDistanceDouble(to: anchorCell) <= maxDist {
            guard node.embedding.count == queryEmbedding.count,
                  let cosine = FrontierVectorMath.safeCosine(queryEmbedding, node.embedding)
            else {
                throw .invalidRequestStructure(details: "lsm_vlm embedding mismatch for node '\(node.id)'")
            }
            let sim = cosine.nonZeroPair ? (cosine.similarity + 1.0) * 0.5 : 0.0
            scored.append((node, sim * node.confidence))
        }
        scored.sort { $0.score != $1.score ? $0.score > $1.score : $0.node.id < $1.node.id }
        var result: [LSMSceneNode] = []
        result.reserveCapacity(min(topK, scored.count))
        for item in scored.prefix(topK) {
            result.append(item.node)
        }
        return result
    }
}

public enum VPitfallsDimension: String, Sendable, Codable, CaseIterable, Equatable, Hashable {
    case temporalOrdering = "temporal_ordering"
    case spatialGrounding = "spatial_grounding"
    case objectPersistence = "object_persistence"
    case causalConsistency = "causal_consistency"
    case hallucinationResistance = "hallucination_resistance"
    case cameraPoseAlignment = "camera_pose_alignment"
}

public struct VPitfallsJudgeSubmission: Sendable, Codable, Equatable {
    public let judgeID: String
    public let scores: [VPitfallsDimension: Double]

    public init(judgeID: String, scores: [VPitfallsDimension: Double]) throws(BasaltError) {
        guard FrontierVectorMath.isValidIdentifier(judgeID) else {
            throw .invalidRequestStructure(details: "v_pitfalls judgeID must be non-blank without control chars")
        }
        for dim in VPitfallsDimension.allCases {
            guard let value = scores[dim], value.isFinite, value >= 0.0, value <= 1.0 else {
                throw .invalidRequestStructure(details: "v_pitfalls judge '\(judgeID)' missing or invalid score for \(dim.rawValue)")
            }
        }
        self.judgeID = judgeID
        self.scores = scores
    }
}

public struct VPitfallsReport: Sendable, Codable, Equatable {
    public let dimensionMeans: [VPitfallsDimension: Double]
    public let overallScore: Double
    public let judgeCount: Int
    public let passed: Bool
}

public enum VPitfallsEvaluator: Sendable {
    public static func evaluate(
        submissions: [VPitfallsJudgeSubmission],
        minDimensionScore: Double = 0.5,
        minOverallScore: Double = 0.6
    ) throws(BasaltError) -> VPitfallsReport {
        guard minDimensionScore.isFinite, (0.0 ... 1.0).contains(minDimensionScore),
              minOverallScore.isFinite, (0.0 ... 1.0).contains(minOverallScore)
        else {
            throw .invalidRequestStructure(details: "v_pitfalls thresholds must be finite in [0, 1]")
        }
        guard !submissions.isEmpty else {
            throw .invalidRequestStructure(details: "v_pitfalls requires at least one judge submission")
        }
        var seenJudges: Set<String> = []
        seenJudges.reserveCapacity(submissions.count)
        var totals: [VPitfallsDimension: Double] = [:]
        for dim in VPitfallsDimension.allCases { totals[dim] = 0.0 }
        for sub in submissions {
            guard FrontierVectorMath.isValidIdentifier(sub.judgeID),
                  seenJudges.insert(sub.judgeID).inserted
            else {
                throw .invalidRequestStructure(details: "v_pitfalls duplicate or invalid judgeID '\(sub.judgeID)'")
            }
            for dim in VPitfallsDimension.allCases {
                guard let value = sub.scores[dim], value.isFinite, (0.0 ... 1.0).contains(value) else {
                    throw .invalidRequestStructure(details: "v_pitfalls judge '\(sub.judgeID)' missing or invalid score for \(dim.rawValue)")
                }
                totals[dim] = (totals[dim] ?? 0.0) + value
            }
        }
        let judgeCount = Double(submissions.count)
        var means: [VPitfallsDimension: Double] = [:]
        var overallSum = 0.0
        var passed = true
        for dim in VPitfallsDimension.allCases {
            let meanVal = (totals[dim] ?? 0.0) / judgeCount
            means[dim] = meanVal
            overallSum += meanVal
            if meanVal < minDimensionScore { passed = false }
        }
        let overall = overallSum / Double(VPitfallsDimension.allCases.count)
        if overall < minOverallScore { passed = false }
        return VPitfallsReport(dimensionMeans: means, overallScore: overall, judgeCount: submissions.count, passed: passed)
    }
}

public struct PixWorld4DGaussianState: Sendable, Codable, Equatable {
    public static let hardMaxGaussians: Int = 65_536

    public let positions: [WorldVec3]
    public let velocities: [WorldVec3]
    public let scales: [WorldVec3]
    public let opacities: [Double]
    public let timestamp: Double

    public var count: Int { positions.count }

    public init(
        positions: [WorldVec3],
        velocities: [WorldVec3],
        scales: [WorldVec3],
        opacities: [Double],
        timestamp: Double = 0.0
    ) throws(BasaltError) {
        guard !positions.isEmpty, positions.count <= Self.hardMaxGaussians else {
            throw .invalidRequestStructure(details: "pixworld4d gaussian count must be in 1...\(Self.hardMaxGaussians)")
        }
        guard velocities.count == positions.count,
              scales.count == positions.count,
              opacities.count == positions.count
        else {
            throw .invalidRequestStructure(details: "pixworld4d attribute array lengths must match positions count")
        }
        guard timestamp.isFinite else {
            throw .invalidRequestStructure(details: "pixworld4d timestamp must be finite")
        }
        for idx in positions.indices {
            guard positions[idx].isFinite, velocities[idx].isFinite else {
                throw .invalidRequestStructure(details: "pixworld4d non-finite position or velocity at index \(idx)")
            }
            let s = scales[idx]
            guard s.isFinite, s.x > 0.0, s.y > 0.0, s.z > 0.0 else {
                throw .invalidRequestStructure(details: "pixworld4d scale must be finite and positive at index \(idx)")
            }
            let alpha = opacities[idx]
            guard alpha.isFinite, (0.0 ... 1.0).contains(alpha) else {
                throw .invalidRequestStructure(details: "pixworld4d opacity must be finite in [0, 1] at index \(idx)")
            }
        }
        self.positions = positions
        self.velocities = velocities
        self.scales = scales
        self.opacities = opacities
        self.timestamp = timestamp
    }

    public func transportedCPU(deltaTime: Double) throws(BasaltError) -> PixWorld4DGaussianState {
        guard deltaTime.isFinite, (timestamp + deltaTime).isFinite else {
            throw .invalidRequestStructure(details: "pixworld4d deltaTime must produce a finite timestamp")
        }
        var nextPositions: [WorldVec3] = []
        nextPositions.reserveCapacity(positions.count)
        for idx in positions.indices {
            let moved = positions[idx].adding(velocities[idx].scaled(by: deltaTime))
            guard moved.isFinite else {
                throw .invalidRequestStructure(details: "pixworld4d non-finite transported position at index \(idx)")
            }
            nextPositions.append(moved)
        }
        return try PixWorld4DGaussianState(
            positions: nextPositions,
            velocities: velocities,
            scales: scales,
            opacities: opacities,
            timestamp: timestamp + deltaTime
        )
    }
}

public struct KinePartTrajectoryContract: Sendable, Codable, Equatable {
    public static let hardMaxKeyframes: Int = 16_384

    public let partID: String
    public let timestamps: [Double]
    public let positions: [WorldVec3]
    public let maxSpeed: Double

    public init(
        partID: String,
        timestamps: [Double],
        positions: [WorldVec3],
        maxSpeed: Double
    ) throws(BasaltError) {
        guard FrontierVectorMath.isValidIdentifier(partID) else {
            throw .invalidRequestStructure(details: "kinepart partID must be non-blank without control chars")
        }
        guard timestamps.count >= 2, timestamps.count <= Self.hardMaxKeyframes,
              timestamps.count == positions.count
        else {
            throw .invalidRequestStructure(details: "kinepart requires matching arrays of 2...\(Self.hardMaxKeyframes) keyframes")
        }
        guard maxSpeed.isFinite, maxSpeed > 0.0 else {
            throw .invalidRequestStructure(details: "kinepart maxSpeed must be finite and > 0")
        }
        guard timestamps[0].isFinite, positions[0].isFinite else {
            throw .invalidRequestStructure(details: "kinepart initial keyframe must be finite")
        }
        for idx in 1 ..< timestamps.count {
            let dt = timestamps[idx] - timestamps[idx - 1]
            guard timestamps[idx].isFinite, positions[idx].isFinite, dt.isFinite, dt > 0.0 else {
                throw .invalidRequestStructure(details: "kinepart timestamps must be finite and strictly increasing")
            }
            let speed = positions[idx].subtracting(positions[idx - 1]).norm / dt
            guard speed.isFinite, speed <= maxSpeed else {
                throw .invalidRequestStructure(details: "kinepart segment \(idx) speed \(speed) exceeds maxSpeed \(maxSpeed)")
            }
        }
        self.partID = partID
        self.timestamps = timestamps
        self.positions = positions
        self.maxSpeed = maxSpeed
    }

    public func sample(at time: Double) throws(BasaltError) -> WorldVec3 {
        guard time.isFinite, let first = timestamps.first, let last = timestamps.last,
              time >= first, time <= last
        else {
            throw .invalidRequestStructure(details: "kinepart sample time out of trajectory bounds")
        }
        if time == first { return positions[0] }
        if time == last { return positions[positions.count - 1] }
        for idx in 1 ..< timestamps.count where time <= timestamps[idx] {
            let t0 = timestamps[idx - 1]
            let t1 = timestamps[idx]
            let alpha = (time - t0) / (t1 - t0)
            let delta = positions[idx].subtracting(positions[idx - 1])
            return positions[idx - 1].adding(delta.scaled(by: alpha))
        }
        return positions[positions.count - 1]
    }
}

public struct UnifiedContinuousDiffusionContract: Sendable, Codable, Equatable {
    public static let hardMaxSteps: Int = 4_096

    public let stepCount: Int
    public let maxRepeat4GramRate: Double
    public let tolerance: Double

    public init(
        stepCount: Int = 16,
        maxRepeat4GramRate: Double = 0.05,
        tolerance: Double = 1e-5
    ) throws(BasaltError) {
        guard stepCount >= 1, stepCount <= Self.hardMaxSteps else {
            throw .invalidRequestStructure(details: "ucd stepCount must be in 1...\(Self.hardMaxSteps)")
        }
        guard maxRepeat4GramRate.isFinite, (0.0 ... 1.0).contains(maxRepeat4GramRate) else {
            throw .invalidRequestStructure(details: "ucd maxRepeat4GramRate must be finite in [0, 1]")
        }
        guard tolerance.isFinite, tolerance > 0.0 else {
            throw .invalidRequestStructure(details: "ucd tolerance must be finite and > 0")
        }
        self.stepCount = stepCount
        self.maxRepeat4GramRate = maxRepeat4GramRate
        self.tolerance = tolerance
    }

    public static func repeat4GramRate(tokens: [Int]) throws(BasaltError) -> Double {
        guard tokens.count >= 4 else { return 0.0 }
        let total = tokens.count - 3
        var seen: Set<FourGram> = []
        seen.reserveCapacity(total)
        for i in 0 ..< total {
            seen.insert(FourGram(a: tokens[i], b: tokens[i + 1], c: tokens[i + 2], d: tokens[i + 3]))
        }
        return Double(total - seen.count) / Double(total)
    }

    public func checkAntiCollapse(tokens: [Int]) throws(BasaltError) -> Bool {
        try Self.repeat4GramRate(tokens: tokens) <= maxRepeat4GramRate
    }

    public static func continuousEulerStep(
        state: [Double],
        velocity: [Double],
        dt: Double
    ) throws(BasaltError) -> [Double] {
        guard !state.isEmpty, state.count == velocity.count, dt.isFinite else {
            throw .invalidRequestStructure(details: "ucd continuousEulerStep requires matching non-empty arrays and finite dt")
        }
        var next: [Double] = []
        next.reserveCapacity(state.count)
        for i in state.indices {
            let s = state[i]
            let v = velocity[i]
            guard s.isFinite, v.isFinite else {
                throw .invalidRequestStructure(details: "ucd continuousEulerStep non-finite input at index \(i)")
            }
            let updated = s + dt * v
            guard updated.isFinite else {
                throw .invalidRequestStructure(details: "ucd continuousEulerStep non-finite output at index \(i)")
            }
            next.append(updated)
        }
        return next
    }

    public func integrateEulerCPU(
        initialState: [Double],
        constantVelocity: [Double],
        tStart: Double = 1.0,
        tEnd: Double = 0.0
    ) throws(BasaltError) -> [Double] {
        guard tStart.isFinite, tEnd.isFinite else {
            throw .invalidRequestStructure(details: "ucd integrateEulerCPU requires finite time bounds")
        }
        let dt = (tEnd - tStart) / Double(stepCount)
        var current = initialState
        for _ in 0 ..< stepCount {
            current = try Self.continuousEulerStep(state: current, velocity: constantVelocity, dt: dt)
        }
        return current
    }
}

private struct FourGram: Hashable {
    let a: Int
    let b: Int
    let c: Int
    let d: Int
}
