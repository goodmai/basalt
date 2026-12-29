import CryptoKit
import Foundation

public enum RSIEvolutionError: Error, Sendable, Equatable, Codable, CustomStringConvertible {
    case invalidConfiguration(String)
    case nonFiniteMetric(String)
    case emptyArchive
    case duplicateNodeID(String)
    case unknownParentID(String)
    case unverifiedReceipt(String)
    case cyclicDAG(String)
    case invalidStep(String)

    public var description: String {
        switch self {
        case .invalidConfiguration(let d): "invalid evolution configuration: \(d)"
        case .nonFiniteMetric(let f): "non-finite evolution metric: \(f)"
        case .emptyArchive: "evolution archive has no eligible verified nodes"
        case .duplicateNodeID(let id): "duplicate archive node id: \(id)"
        case .unknownParentID(let id): "unknown parent id: \(id)"
        case .unverifiedReceipt(let d): "unverified sandbox receipt: \(d)"
        case .cyclicDAG(let d): "cyclic skill DAG rejected: \(d)"
        case .invalidStep(let d): "invalid skill step: \(d)"
        }
    }
}

private func trimmedNonEmpty(_ raw: String, error: RSIEvolutionError) throws(RSIEvolutionError) -> String {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { throw error }
    return trimmed
}

public enum SIACyclePhase: String, Sendable, Codable, Equatable, CaseIterable {
    case harness = "SIA-H"
    case weightAndHarness = "SIA-W+H"
    public var opposite: SIACyclePhase { self == .harness ? .weightAndHarness : .harness }
}

public struct SIACoEvolutionConfig: Sendable, Codable, Equatable {
    public let minHoldoutGain: Double
    public let maxConsecutiveStagnation: Int
    public let initialPhase: SIACyclePhase
    public let requireSandboxVerified: Bool
    public init(
        minHoldoutGain: Double = 1e-4, maxConsecutiveStagnation: Int = 2,
        initialPhase: SIACyclePhase = .harness, requireSandboxVerified: Bool = true
    ) {
        (self.minHoldoutGain, self.maxConsecutiveStagnation) = (minHoldoutGain, maxConsecutiveStagnation)
        (self.initialPhase, self.requireSandboxVerified) = (initialPhase, requireSandboxVerified)
    }
    public func validate() throws(RSIEvolutionError) {
        guard minHoldoutGain.isFinite, minHoldoutGain >= 0.0 else { throw .invalidConfiguration("minHoldoutGain < 0") }
        guard maxConsecutiveStagnation >= 1 else { throw .invalidConfiguration("maxConsecutiveStagnation < 1") }
    }
}

public struct SIACycleProposal: Sendable, Codable, Equatable {
    public let candidateID, receiptDigest: String
    public let holdoutScore: Double
    public let sandboxVerified: Bool
    public init(candidateID: String, holdoutScore: Double, receiptDigest: String, sandboxVerified: Bool) {
        (self.candidateID, self.holdoutScore, self.receiptDigest, self.sandboxVerified) = (candidateID, holdoutScore, receiptDigest, sandboxVerified)
    }
}

public enum SIACycleAction: String, Sendable, Codable, Equatable { case commit, rejectAndStay, failClosedRollback }

public struct SIACycleDecision: Sendable, Codable, Equatable {
    public let stepIndex: Int
    public let phase, nextPhase: SIACyclePhase
    public let action: SIACycleAction
    public let activeBestID: String
    public let bestHoldoutScore: Double
    public init(stepIndex: Int, phase: SIACyclePhase, nextPhase: SIACyclePhase, action: SIACycleAction, activeBestID: String, bestHoldoutScore: Double) {
        (self.stepIndex, self.phase, self.nextPhase, self.action, self.activeBestID, self.bestHoldoutScore) = (stepIndex, phase, nextPhase, action, activeBestID, bestHoldoutScore)
    }
}

public struct SIACoEvolutionScheduler: Sendable, Codable, Equatable {
    public let config: SIACoEvolutionConfig
    public private(set) var currentPhase: SIACyclePhase
    public private(set) var bestCandidateID, rollbackTargetID: String
    public private(set) var bestHoldoutScore: Double
    public private(set) var stagnationCount, stepCount: Int
    public private(set) var history: [SIACycleDecision]
    public var isRolledBack: Bool { history.last?.action == .failClosedRollback }

    public init(
        baselineID: String, baselineHoldoutScore: Double, config: SIACoEvolutionConfig = .init()
    ) throws(RSIEvolutionError) {
        try config.validate()
        let anchor = try trimmedNonEmpty(baselineID, error: .invalidConfiguration("baselineID must be non-empty"))
        guard baselineHoldoutScore.isFinite else { throw .nonFiniteMetric("baselineHoldoutScore") }
        (self.config, self.currentPhase) = (config, config.initialPhase)
        (self.bestCandidateID, self.rollbackTargetID, self.bestHoldoutScore) = (anchor, anchor, baselineHoldoutScore)
        (self.stagnationCount, self.stepCount, self.history) = (0, 0, [])
    }

    @discardableResult
    public mutating func evaluate(_ proposal: SIACycleProposal) throws(RSIEvolutionError) -> SIACycleDecision {
        try config.validate()
        guard stepCount < .max, stagnationCount < .max else { throw .invalidConfiguration("SIA counters exhausted") }
        let candidate = try trimmedNonEmpty(proposal.candidateID, error: .invalidConfiguration("candidateID empty"))
        guard proposal.holdoutScore.isFinite else { throw .nonFiniteMetric("proposal.holdoutScore") }
        let executedPhase = currentPhase
        let gain = proposal.holdoutScore - bestHoldoutScore
        let digestOK = !proposal.receiptDigest.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let verifiedOK = !config.requireSandboxVerified || (proposal.sandboxVerified && digestOK)
        let action: SIACycleAction
        if verifiedOK, gain.isFinite, gain >= config.minHoldoutGain {
            (bestCandidateID, rollbackTargetID, bestHoldoutScore, stagnationCount) = (
                candidate, candidate, proposal.holdoutScore, 0
            )
            (currentPhase, action) = (executedPhase.opposite, .commit)
        } else {
            stagnationCount += 1
            if stagnationCount >= config.maxConsecutiveStagnation {
                (bestCandidateID, currentPhase, action) = (rollbackTargetID, .harness, .failClosedRollback)
            } else {
                (currentPhase, action) = (executedPhase.opposite, .rejectAndStay)
            }
        }
        let decision = SIACycleDecision(
            stepIndex: stepCount, phase: executedPhase, nextPhase: currentPhase,
            action: action, activeBestID: bestCandidateID, bestHoldoutScore: bestHoldoutScore
        )
        stepCount += 1
        history.append(decision)
        return decision
    }
}

public struct SandboxVerificationReceipt: Sendable, Codable, Equatable {
    public let receiptID, artifactSHA256: String
    public let passed: Bool
    public let holdoutScore: Double
    public let timestampEpochSeconds: Int64
    public init(receiptID: String, passed: Bool, holdoutScore: Double, artifactSHA256: String, timestampEpochSeconds: Int64) {
        (self.receiptID, self.passed, self.holdoutScore, self.artifactSHA256, self.timestampEpochSeconds) = (receiptID, passed, holdoutScore, artifactSHA256, timestampEpochSeconds)
    }
    public func validate() throws(RSIEvolutionError) {
        _ = try trimmedNonEmpty(receiptID, error: .unverifiedReceipt("receiptID must be non-empty"))
        _ = try trimmedNonEmpty(artifactSHA256, error: .unverifiedReceipt("artifactSHA256 must be non-empty"))
        guard holdoutScore.isFinite else { throw .nonFiniteMetric("receipt.holdoutScore") }
    }
}

public struct DGMLineageNode: Sendable, Codable, Equatable {
    public let id, skillID, metaRuleID: String
    public let parentID: String?
    public let phase: SIACyclePhase
    public let receipt: SandboxVerificationReceipt
    public internal(set) var visitCount: Int
    public internal(set) var childIDs: [String]
    public init(id: String, parentID: String?, phase: SIACyclePhase, skillID: String, metaRuleID: String, receipt: SandboxVerificationReceipt) {
        (self.id, self.parentID, self.phase, self.skillID, self.metaRuleID, self.receipt) = (id, parentID, phase, skillID, metaRuleID, receipt)
        (self.visitCount, self.childIDs) = (0, [])
    }
}

public struct MetaSkillArmStats: Sendable, Codable, Equatable {
    public let id: String
    public private(set) var pulls: Int
    public private(set) var meanGain, emaGain: Double
    public init(id: String, pulls: Int = 0, meanGain: Double = 0.0, emaGain: Double = 0.0) {
        (self.id, self.pulls, self.meanGain, self.emaGain) = (id, pulls, meanGain, emaGain)
    }
    public mutating func record(gain: Double, alpha: Double) {
        guard pulls >= 0, pulls < .max, gain.isFinite, alpha > 0, alpha <= 1 else { return }
        let next = pulls + 1
        let delta = gain - meanGain
        meanGain = delta.isFinite ? meanGain + delta / Double(next)
            : meanGain * (Double(pulls) / Double(next)) + gain / Double(next)
        emaGain = pulls == 0 ? gain : (1.0 - alpha) * emaGain + alpha * gain
        pulls = next
    }
}

public struct DGMSelectionConfig: Sendable, Codable, Equatable {
    public let explorationWeight, visitCoolingRate, fastSkillAlpha, slowMetaAlpha: Double
    public let metaUpdateInterval: Int
    public let requireVerifiedReceipt: Bool
    public init(
        explorationWeight: Double = 0.75, visitCoolingRate: Double = 0.5,
        fastSkillAlpha: Double = 0.4, slowMetaAlpha: Double = 0.15,
        metaUpdateInterval: Int = 3, requireVerifiedReceipt: Bool = true
    ) {
        (self.explorationWeight, self.visitCoolingRate, self.fastSkillAlpha, self.slowMetaAlpha) = (explorationWeight, visitCoolingRate, fastSkillAlpha, slowMetaAlpha)
        (self.metaUpdateInterval, self.requireVerifiedReceipt) = (metaUpdateInterval, requireVerifiedReceipt)
    }
    public func validate() throws(RSIEvolutionError) {
        guard explorationWeight.isFinite, explorationWeight >= 0.0, visitCoolingRate.isFinite, visitCoolingRate >= 0.0 else {
            throw .invalidConfiguration("explorationWeight and visitCoolingRate must be finite and >= 0")
        }
        guard fastSkillAlpha.isFinite, fastSkillAlpha > 0.0, fastSkillAlpha <= 1.0,
              slowMetaAlpha.isFinite, slowMetaAlpha > 0.0, slowMetaAlpha <= 1.0, metaUpdateInterval >= 1 else {
            throw .invalidConfiguration("alpha must be in (0, 1] and metaUpdateInterval >= 1")
        }
    }
}

public struct DGMBranchSelection: Sendable, Codable, Equatable {
    public let nodeID, selectedSkillID, selectedMetaRuleID: String
    public let ucbScore, coolingFactor: Double
    public let timescaleEpoch: Int
    public init(nodeID: String, ucbScore: Double, coolingFactor: Double, selectedSkillID: String, selectedMetaRuleID: String, timescaleEpoch: Int) {
        (self.nodeID, self.ucbScore, self.coolingFactor, self.selectedSkillID, self.selectedMetaRuleID, self.timescaleEpoch) = (nodeID, ucbScore, coolingFactor, selectedSkillID, selectedMetaRuleID, timescaleEpoch)
    }
}

public struct DGMArchiveCore: Sendable, Codable, Equatable {
    public let config: DGMSelectionConfig
    public private(set) var nodes: [String: DGMLineageNode]
    public private(set) var insertionOrder: [String]
    public private(set) var skillStats, metaRuleStats: [String: MetaSkillArmStats]
    private var pendingMetaGains: [String: [Double]]
    public private(set) var totalSelections, verifiedUpdates, metaTimescaleEpoch: Int

    public init(config: DGMSelectionConfig = .init()) throws(RSIEvolutionError) {
        try config.validate()
        (self.config, self.nodes, self.insertionOrder) = (config, [:], [])
        (self.skillStats, self.metaRuleStats, self.pendingMetaGains) = ([:], [:], [:])
        (self.totalSelections, self.verifiedUpdates, self.metaTimescaleEpoch) = (0, 0, 0)
    }

    @discardableResult
    public mutating func append(_ node: DGMLineageNode) throws(RSIEvolutionError) -> Double {
        try validateNodeForAppend(node)
        let gain = try resolveParentGain(for: node)
        nodes[node.id] = node
        insertionOrder.append(node.id)
        if !config.requireVerifiedReceipt || node.receipt.passed {
            if let parentID = node.parentID { nodes[parentID]?.childIDs.append(node.id) }
            recordDualTimescaleUpdate(skillID: node.skillID, metaRuleID: node.metaRuleID, gain: gain)
        }
        return gain
    }

    public mutating func selectNextBranch() throws(RSIEvolutionError) -> DGMBranchSelection {
        try config.validate()
        guard totalSelections >= 0, totalSelections < .max else { throw .invalidConfiguration("invalid selection count") }
        let eligible = insertionOrder.compactMap { nodes[$0] }.filter {
            !config.requireVerifiedReceipt || $0.receipt.passed
        }
        guard !eligible.isEmpty else { throw .emptyArchive }
        let bounds = scoreBounds(of: eligible)
        let totalN = Double(totalSelections) + Double(eligible.count)
        var bestNode = eligible[0], bestScore = -Double.infinity, bestCooling = 1.0
        for candidate in eligible {
            guard candidate.visitCount >= 0, candidate.visitCount < .max else { throw .invalidConfiguration("invalid visit count") }
            let ranked = branchUCB(candidate, bounds: bounds, totalN: totalN)
            guard ranked.score.isFinite else { throw .nonFiniteMetric("branch UCB") }
            if ranked.score > bestScore || (ranked.score == bestScore && candidate.id < bestNode.id) {
                (bestNode, bestScore, bestCooling) = (candidate, ranked.score, ranked.cooling)
            }
        }
        nodes[bestNode.id]?.visitCount += 1
        totalSelections += 1
        let skillID = selectArm(from: skillStats, totalPulls: totalSelections, fallback: bestNode.skillID)
        let metaID = selectArm(from: metaRuleStats, totalPulls: max(1, metaTimescaleEpoch), fallback: bestNode.metaRuleID)
        return DGMBranchSelection(
            nodeID: bestNode.id, ucbScore: bestScore, coolingFactor: bestCooling,
            selectedSkillID: skillID, selectedMetaRuleID: metaID, timescaleEpoch: metaTimescaleEpoch
        )
    }

    public func lineagePath(to nodeID: String) throws(RSIEvolutionError) -> [DGMLineageNode] {
        var path: [DGMLineageNode] = [], visited = Set<String>(), currentID: String? = nodeID
        while let id = currentID {
            guard visited.insert(id).inserted else { throw .cyclicDAG("cycle in lineage at \(id)") }
            guard let node = nodes[id] else { throw .unknownParentID(id) }
            path.append(node)
            currentID = node.parentID
        }
        return path.reversed()
    }

    public func empiricalGain(of nodeID: String) throws(RSIEvolutionError) -> Double {
        guard let node = nodes[nodeID] else { throw .unknownParentID(nodeID) }
        guard let parentID = node.parentID else { return 0.0 }
        guard let parent = nodes[parentID] else { throw .unknownParentID(parentID) }
        return node.receipt.holdoutScore - parent.receipt.holdoutScore
    }

    public var bestVerifiedNode: DGMLineageNode? {
        insertionOrder.compactMap { nodes[$0] }
            .filter { !config.requireVerifiedReceipt || $0.receipt.passed }
            .max { lhs, rhs in
                lhs.receipt.holdoutScore != rhs.receipt.holdoutScore
                    ? lhs.receipt.holdoutScore < rhs.receipt.holdoutScore
                    : lhs.id > rhs.id
            }
    }
}

extension DGMArchiveCore {
    private func validateNodeForAppend(_ node: DGMLineageNode) throws(RSIEvolutionError) {
        try config.validate()
        guard verifiedUpdates >= 0, verifiedUpdates < .max, metaTimescaleEpoch >= 0, metaTimescaleEpoch < .max else {
            throw .invalidConfiguration("invalid archive counters")
        }
        _ = try trimmedNonEmpty(node.id, error: .invalidConfiguration("node id must be non-empty"))
        _ = try trimmedNonEmpty(node.skillID, error: .invalidConfiguration("skillID must be non-empty"))
        _ = try trimmedNonEmpty(node.metaRuleID, error: .invalidConfiguration("metaRuleID must be non-empty"))
        guard nodes[node.id] == nil else { throw .duplicateNodeID(node.id) }
        try node.receipt.validate()
    }

    private func resolveParentGain(for node: DGMLineageNode) throws(RSIEvolutionError) -> Double {
        guard let parentID = node.parentID else { return 0.0 }
        guard let parent = nodes[parentID] else { throw .unknownParentID(parentID) }
        if config.requireVerifiedReceipt, !parent.receipt.passed {
            throw .unverifiedReceipt("parent \(parentID) is not sandbox-verified")
        }
        let gain = node.receipt.holdoutScore - parent.receipt.holdoutScore
        guard gain.isFinite else { throw .nonFiniteMetric("empiricalGain") }
        return gain
    }

    private mutating func recordDualTimescaleUpdate(skillID: String, metaRuleID: String, gain: Double) {
        var skill = skillStats[skillID] ?? MetaSkillArmStats(id: skillID)
        skill.record(gain: gain, alpha: config.fastSkillAlpha)
        skillStats[skillID] = skill
        if metaRuleStats[metaRuleID] == nil { metaRuleStats[metaRuleID] = MetaSkillArmStats(id: metaRuleID) }
        pendingMetaGains[metaRuleID, default: []].append(gain)
        verifiedUpdates += 1
        if verifiedUpdates % config.metaUpdateInterval == 0 {
            for key in pendingMetaGains.keys.sorted() {
                guard let batch = pendingMetaGains[key], !batch.isEmpty else { continue }
                var meta = metaRuleStats[key] ?? MetaSkillArmStats(id: key)
                let sum = batch.reduce(0.0, +)
                let n = Double(batch.count)
                let mean = sum.isFinite ? sum / n : batch.reduce(0.0) { $0 + $1 / n }
                meta.record(gain: mean, alpha: config.slowMetaAlpha)
                metaRuleStats[key] = meta
            }
            pendingMetaGains.removeAll()
            metaTimescaleEpoch += 1
        }
    }

    private func scoreBounds(of eligible: [DGMLineageNode]) -> (minScore: Double, maxScore: Double) {
        var lo = Double.infinity, hi = -Double.infinity
        for node in eligible { (lo, hi) = (min(lo, node.receipt.holdoutScore), max(hi, node.receipt.holdoutScore)) }
        return (lo, hi)
    }

    private func branchUCB(
        _ node: DGMLineageNode, bounds: (minScore: Double, maxScore: Double), totalN: Double
    ) -> (score: Double, cooling: Double) {
        let scale = (bounds.maxScore - bounds.minScore).isFinite ? 1.0 : 0.5
        let lower = bounds.minScore * scale
        let span = bounds.maxScore * scale - lower
        let normalized = span > 0.0 ? (node.receipt.holdoutScore * scale - lower) / span : 1.0
        let visits = Double(node.visitCount)
        let cooling = 1.0 / (1.0 + config.visitCoolingRate * (visits + Double(node.childIDs.count)))
        let explore = config.explorationWeight * (Foundation.log(totalN + 1.0) / (visits + 1.0)).squareRoot()
        return (normalized * cooling + explore, cooling)
    }

    private func selectArm(from stats: [String: MetaSkillArmStats], totalPulls: Int, fallback: String) -> String {
        guard !stats.isEmpty else { return fallback }
        let logN = Foundation.log(max(2.0, Double(totalPulls) + Double(stats.count)))
        var bestID = fallback, bestScore = -Double.infinity
        for key in stats.keys.sorted() {
            guard let arm = stats[key], arm.pulls >= 0 else { continue }
            let score = arm.emaGain + config.explorationWeight * (logN / (Double(arm.pulls) + 1.0)).squareRoot()
            if score > bestScore || (score == bestScore && key < bestID) { (bestScore, bestID) = (score, key) }
        }
        return bestID
    }
}

public struct R2FlowToolNode: Sendable, Codable, Equatable {
    public let id, toolName, argumentHash, agentRole: String
    public let dependsOn: [String]
    public let isCommutative: Bool
    public init(id: String, toolName: String, argumentHash: String, dependsOn: [String] = [], isCommutative: Bool = true, agentRole: String = "default") {
        (self.id, self.toolName, self.argumentHash, self.dependsOn, self.isCommutative, self.agentRole) = (id, toolName, argumentHash, dependsOn, isCommutative, agentRole)
    }
}

public struct R2FlowCanonicalDAG: Sendable, Codable, Equatable {
    public let canonicalHash: String
    public let nodeHashes, sinkHashes, roles: [String]
    public let nodeCount, commutativeCount: Int
    public init(canonicalHash: String, nodeHashes: [String], sinkHashes: [String], nodeCount: Int, commutativeCount: Int, roles: [String]) {
        (self.canonicalHash, self.nodeHashes, self.sinkHashes, self.nodeCount, self.commutativeCount, self.roles) = (canonicalHash, nodeHashes, sinkHashes, nodeCount, commutativeCount, roles)
    }
}

public struct R2FlowArchivedSkill: Sendable, Codable, Equatable {
    public let canonicalHash: String
    public internal(set) var occurrenceCount: Int
    public let nodeCount, commutativeCount: Int
    public let roles: [String]
    public init(canonicalHash: String, occurrenceCount: Int, nodeCount: Int, commutativeCount: Int, roles: [String]) {
        (self.canonicalHash, self.occurrenceCount, self.nodeCount, self.commutativeCount, self.roles) = (canonicalHash, occurrenceCount, nodeCount, commutativeCount, roles)
    }
}

public struct MASRoleDriftReport: Sendable, Codable, Equatable {
    public let perRoleDriftJSD: [String: Double]
    public let maxRoleDrift, meanInterRoleSeparation: Double
    public let driftedRoles: [String]
    public let roleCollapseDetected, isDriftDetected: Bool
    public init(perRoleDriftJSD: [String: Double], maxRoleDrift: Double, meanInterRoleSeparation: Double, driftedRoles: [String], roleCollapseDetected: Bool, isDriftDetected: Bool) {
        (self.perRoleDriftJSD, self.maxRoleDrift, self.meanInterRoleSeparation, self.driftedRoles, self.roleCollapseDetected, self.isDriftDetected) = (perRoleDriftJSD, maxRoleDrift, meanInterRoleSeparation, driftedRoles, roleCollapseDetected, isDriftDetected)
    }
}

public struct R2FlowSkillDAGCore: Sendable, Codable, Equatable {
    public let driftThreshold, minInterRoleSeparation: Double
    public private(set) var archivedSkills: [String: R2FlowArchivedSkill]
    public private(set) var baselineRoleDistributions: [String: [String: Double]]

    public init(driftThreshold: Double = 0.25, minInterRoleSeparation: Double = 0.15) throws(RSIEvolutionError) {
        guard driftThreshold.isFinite, driftThreshold >= 0.0, driftThreshold <= 1.0,
              minInterRoleSeparation.isFinite, minInterRoleSeparation >= 0.0, minInterRoleSeparation <= 1.0 else {
            throw .invalidConfiguration("driftThreshold and minInterRoleSeparation must be in [0, 1]")
        }
        (self.driftThreshold, self.minInterRoleSeparation) = (driftThreshold, minInterRoleSeparation)
        (self.archivedSkills, self.baselineRoleDistributions) = ([:], [:])
    }

    public static func buildDAG(fromChain steps: [R2FlowToolNode]) throws(RSIEvolutionError) -> [R2FlowToolNode] {
        guard !steps.isEmpty else { throw .invalidStep("chain must be non-empty") }
        var result: [R2FlowToolNode] = [], seen = Set<String>(), barrierDeps: [String] = [], frontier: [String] = []
        for step in steps {
            guard seen.insert(step.id).inserted else { throw .duplicateNodeID(step.id) }
            let deps = step.isCommutative ? barrierDeps : (frontier.isEmpty ? barrierDeps : frontier)
            result.append(R2FlowToolNode(
                id: step.id, toolName: step.toolName, argumentHash: step.argumentHash,
                dependsOn: deps, isCommutative: step.isCommutative, agentRole: step.agentRole
            ))
            if step.isCommutative { frontier.append(step.id) } else { (barrierDeps, frontier) = ([step.id], []) }
        }
        return result
    }

    public static func canonicalize(nodes: [R2FlowToolNode]) throws(RSIEvolutionError) -> R2FlowCanonicalDAG {
        guard !nodes.isEmpty else { throw .invalidStep("DAG must contain at least one node") }
        let byID = try indexNodes(nodes), topo = try topologicalOrder(nodes: nodes, byID: byID)
        var hashByID: [String: String] = [:], hasDependent = Set<String>()
        for id in topo {
            guard let node = byID[id] else { continue }
            var parentHashes: [String] = []
            var allParentsCommutative = true
            for dep in node.dependsOn {
                hasDependent.insert(dep)
                guard let depHash = hashByID[dep], let depNode = byID[dep] else { throw .unknownParentID(dep) }
                if !depNode.isCommutative { allParentsCommutative = false }
                parentHashes.append(depHash)
            }
            if node.isCommutative || allParentsCommutative { parentHashes.sort() }
            let mode = node.isCommutative ? "C" : "O"
            hashByID[id] = sha256Hex("r2n1|\(node.toolName)|\(node.argumentHash)|\(mode)|\(parentHashes.joined(separator: ","))")
        }
        let sinkHashes = topo.filter { !hasDependent.contains($0) }.compactMap { hashByID[$0] }.sorted()
        let nodeHashes = hashByID.values.sorted()
        let rootHash = sha256Hex("r2dag1|sinks:\(sinkHashes.joined(separator: ","))|all:\(nodeHashes.joined(separator: ","))")
        return R2FlowCanonicalDAG(
            canonicalHash: rootHash, nodeHashes: nodeHashes, sinkHashes: sinkHashes,
            nodeCount: nodes.count, commutativeCount: nodes.filter(\.isCommutative).count,
            roles: Array(Set(nodes.map(\.agentRole))).sorted()
        )
    }

    public mutating func register(nodes: [R2FlowToolNode]) throws(RSIEvolutionError) -> (dag: R2FlowCanonicalDAG, isDuplicate: Bool) {
        let dag = try Self.canonicalize(nodes: nodes)
        if var existing = archivedSkills[dag.canonicalHash] {
            if existing.occurrenceCount < .max { existing.occurrenceCount += 1 }
            archivedSkills[dag.canonicalHash] = existing
            return (dag, true)
        }
        archivedSkills[dag.canonicalHash] = R2FlowArchivedSkill(
            canonicalHash: dag.canonicalHash, occurrenceCount: 1,
            nodeCount: dag.nodeCount, commutativeCount: dag.commutativeCount, roles: dag.roles
        )
        return (dag, false)
    }

    public mutating func registerChain(steps: [R2FlowToolNode]) throws(RSIEvolutionError) -> (dag: R2FlowCanonicalDAG, isDuplicate: Bool) {
        try register(nodes: try Self.buildDAG(fromChain: steps))
    }

    public mutating func setRoleBaseline(from nodes: [R2FlowToolNode]) throws(RSIEvolutionError) {
        guard !nodes.isEmpty else { throw .invalidStep("baseline requires at least one tool node") }
        baselineRoleDistributions = Self.roleDistributions(from: nodes)
    }

    public func detectRoleDrift(observed nodes: [R2FlowToolNode]) throws(RSIEvolutionError) -> MASRoleDriftReport {
        guard !baselineRoleDistributions.isEmpty else { throw .invalidConfiguration("role baseline not set") }
        guard !nodes.isEmpty else { throw .invalidStep("observed nodes must be non-empty") }
        let observed = Self.roleDistributions(from: nodes)
        var perRole: [String: Double] = [:], drifted: [String] = [], maxDrift = 0.0
        for role in Set(baselineRoleDistributions.keys).union(observed.keys).sorted() {
            let drift = (baselineRoleDistributions[role] != nil && observed[role] != nil)
                ? Self.normalizedJSD(baselineRoleDistributions[role] ?? [:], observed[role] ?? [:])
                : 1.0
            perRole[role] = drift
            maxDrift = max(maxDrift, drift)
            if drift > driftThreshold { drifted.append(role) }
        }
        let separation = Self.meanPairwiseSeparation(observed)
        let collapse = observed.count >= 2 && separation < minInterRoleSeparation
        return MASRoleDriftReport(
            perRoleDriftJSD: perRole, maxRoleDrift: maxDrift, meanInterRoleSeparation: separation,
            driftedRoles: drifted, roleCollapseDetected: collapse, isDriftDetected: !drifted.isEmpty || collapse
        )
    }
}

extension R2FlowSkillDAGCore {
    public static func normalizedJSD(_ p: [String: Double], _ q: [String: Double]) -> Double {
        let keys = Set(p.keys).union(q.keys)
        guard !keys.isEmpty else { return 0.0 }
        var sum = 0.0
        for key in keys {
            let pv = max(0.0, p[key] ?? 0.0), qv = max(0.0, q[key] ?? 0.0), m = 0.5 * (pv + qv)
            if pv > 0.0, m > 0.0 { sum += 0.5 * pv * Foundation.log(pv / m) }
            if qv > 0.0, m > 0.0 { sum += 0.5 * qv * Foundation.log(qv / m) }
        }
        return min(1.0, max(0.0, sum / Foundation.log(2.0)))
    }

    private static func indexNodes(_ nodes: [R2FlowToolNode]) throws(RSIEvolutionError) -> [String: R2FlowToolNode] {
        var byID: [String: R2FlowToolNode] = [:]
        byID.reserveCapacity(nodes.count)
        for node in nodes {
            _ = try trimmedNonEmpty(node.id, error: .invalidStep("node id must be non-empty"))
            _ = try trimmedNonEmpty(node.toolName, error: .invalidStep("toolName must be non-empty"))
            guard byID[node.id] == nil else { throw .duplicateNodeID(node.id) }
            byID[node.id] = node
        }
        return byID
    }

    private static func topologicalOrder(
        nodes: [R2FlowToolNode], byID: [String: R2FlowToolNode]
    ) throws(RSIEvolutionError) -> [String] {
        var inDegree: [String: Int] = [:], dependents: [String: [String]] = [:]
        for node in nodes { inDegree[node.id] = 0 }
        for node in nodes {
            for dep in node.dependsOn {
                guard byID[dep] != nil else { throw .unknownParentID(dep) }
                dependents[dep, default: []].append(node.id)
                inDegree[node.id, default: 0] += 1
            }
        }
        var ready = inDegree.filter { $0.value == 0 }.map(\.key).sorted(), order: [String] = []
        order.reserveCapacity(nodes.count)
        while !ready.isEmpty {
            let current = ready.removeFirst()
            order.append(current)
            for child in (dependents[current] ?? []).sorted() {
                let next = (inDegree[child] ?? 1) - 1
                inDegree[child] = next
                if next == 0 { ready.append(child); ready.sort() }
            }
        }
        guard order.count == nodes.count else { throw .cyclicDAG("resolved \(order.count) of \(nodes.count) nodes") }
        return order
    }

    private static func roleDistributions(from nodes: [R2FlowToolNode]) -> [String: [String: Double]] {
        var counts: [String: [String: Int]] = [:], totals: [String: Int] = [:], dist: [String: [String: Double]] = [:]
        for node in nodes {
            counts[node.agentRole, default: [:]][node.toolName, default: 0] += 1
            totals[node.agentRole, default: 0] += 1
        }
        for (role, toolCounts) in counts {
            let total = Double(max(1, totals[role] ?? 1))
            dist[role] = toolCounts.mapValues { Double($0) / total }
        }
        return dist
    }

    private static func meanPairwiseSeparation(_ dist: [String: [String: Double]]) -> Double {
        let roles = dist.keys.sorted()
        guard roles.count >= 2 else { return 1.0 }
        var sum = 0.0, pairs = 0
        for i in 0 ..< roles.count {
            for j in (i + 1) ..< roles.count {
                if let p = dist[roles[i]], let q = dist[roles[j]] { sum += normalizedJSD(p, q); pairs += 1 }
            }
        }
        return pairs > 0 ? sum / Double(pairs) : 1.0
    }

    private static func sha256Hex(_ text: String) -> String {
        SHA256.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }
}
