import Foundation

public enum RSDGuardState: String, Sendable, Codable, Equatable { case active, haltedRSD }

public enum RSDHaltReason: String, Sendable, Codable, Equatable {
    case invalidConfig, nonFiniteMetric, negativeDriftMetric, driftBudgetBreached
    case feedbackBudgetExhausted, vaultDigestMismatch, dreamDepthExceeded
}

public struct RSDCircuitBreakerConfig: Sendable, Codable, Equatable {
    public let collapseThreshold: Double
    public let maxFeedbackBudget, maxDreamDepth: Int
    public let expectedVaultSHA256: String
    public init(collapseThreshold: Double, maxFeedbackBudget: Int, expectedVaultSHA256: String, maxDreamDepth: Int = 8) { (self.collapseThreshold, self.maxFeedbackBudget, self.expectedVaultSHA256, self.maxDreamDepth) = (collapseThreshold, maxFeedbackBudget, expectedVaultSHA256, maxDreamDepth) }
    public var isValid: Bool {
        collapseThreshold.isFinite && collapseThreshold > 0.0 && maxFeedbackBudget >= 0
            && maxDreamDepth >= 1 && RunAttestationManifest.isValidSHA256Hex(expectedVaultSHA256)
    }
}

public struct RSDTelemetrySample: Sendable, Codable, Equatable {
    public let dataDrift, evaluatorDrift, exogenousShift: Double
    public let feedbackSteps: Int
    public let observedVaultSHA256: String
    public init(dataDrift: Double, evaluatorDrift: Double, exogenousShift: Double, feedbackSteps: Int, observedVaultSHA256: String) {
        (self.dataDrift, self.evaluatorDrift, self.exogenousShift) = (dataDrift, evaluatorDrift, exogenousShift)
        (self.feedbackSteps, self.observedVaultSHA256) = (feedbackSteps, observedVaultSHA256)
    }
}

public struct RSDCheckDecision: Sendable, Codable, Equatable {
    public let state: RSDGuardState
    public let totalDrift, headroom: Double?
    public let reasons: [RSDHaltReason]
    public init(state: RSDGuardState, totalDrift: Double?, headroom: Double?, reasons: [RSDHaltReason]) { (self.state, self.totalDrift, self.headroom, self.reasons) = (state, totalDrift, headroom, reasons) }
}

public struct RSDCircuitBreakerCore: Sendable, Codable, Equatable {
    public let config: RSDCircuitBreakerConfig
    public private(set) var state: RSDGuardState
    public private(set) var haltReasons: [RSDHaltReason]
    public private(set) var observedFeedbackSteps: Int
    public private(set) var lastFiniteTotalDrift: Double?
    enum CodingKeys: String, CodingKey { case config, state, haltReasons, observedFeedbackSteps, lastFiniteTotalDrift }

    public init(config: RSDCircuitBreakerConfig) {
        self.config = config
        self.state = config.isValid ? .active : .haltedRSD
        self.haltReasons = config.isValid ? [] : [.invalidConfig]
        self.observedFeedbackSteps = 0
        self.lastFiniteTotalDrift = nil
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let config = try c.decode(RSDCircuitBreakerConfig.self, forKey: .config)
        let decodedState = try c.decode(RSDGuardState.self, forKey: .state)
        let decodedReasons = try c.decode([RSDHaltReason].self, forKey: .haltReasons)
        let steps = try c.decode(Int.self, forKey: .observedFeedbackSteps)
        let drift = try c.decodeIfPresent(Double.self, forKey: .lastFiniteTotalDrift)
        (self.config, self.observedFeedbackSteps, self.lastFiniteTotalDrift) = (config, steps, drift)
        let validated = Self.resolveDecodedState(config: config, decodedState: decodedState, decodedReasons: decodedReasons, steps: steps, drift: drift)
        (self.state, self.haltReasons) = (validated.state, validated.reasons)
    }

    public mutating func evaluate(_ sample: RSDTelemetrySample) -> RSDCheckDecision {
        if let halted = alreadyHaltedDecision() { return halted }
        let driftCheck = checkDrift(sample)
        var reasons: [RSDHaltReason] = []
        if let driftReason = driftCheck.reason { reasons.append(driftReason) }
        if sample.feedbackSteps < 0 || sample.feedbackSteps > config.maxFeedbackBudget { reasons.append(.feedbackBudgetExhausted) }
        if !Self.digestsMatchConstantTime(config.expectedVaultSHA256, sample.observedVaultSHA256) { reasons.append(.vaultDigestMismatch) }
        if !reasons.isEmpty { return latchHalt(reasons, totalDrift: driftCheck.total) }
        observedFeedbackSteps = max(observedFeedbackSteps, sample.feedbackSteps)
        lastFiniteTotalDrift = driftCheck.total
        return RSDCheckDecision(state: .active, totalDrift: driftCheck.total, headroom: driftCheck.total.map { config.collapseThreshold - $0 }, reasons: [])
    }

    public mutating func simulateDreamBranch(depth: Int, predictedDrift: Double, observedVaultSHA256: String) -> RSDCheckDecision {
        if let halted = alreadyHaltedDecision() { return halted }
        var reasons: [RSDHaltReason] = []
        if depth < 0 || depth > config.maxDreamDepth { reasons.append(.dreamDepthExceeded) }
        let driftCheck = checkSingleDrift(predictedDrift)
        if let reason = driftCheck.reason { reasons.append(reason) }
        if !Self.digestsMatchConstantTime(config.expectedVaultSHA256, observedVaultSHA256) { reasons.append(.vaultDigestMismatch) }
        if !reasons.isEmpty { return latchHalt(reasons, totalDrift: driftCheck.total) }
        return RSDCheckDecision(state: .active, totalDrift: driftCheck.total, headroom: driftCheck.total.map { config.collapseThreshold - $0 }, reasons: [])
    }

    public mutating func reset(verifiedVaultSHA256: String) -> Bool {
        guard config.isValid else {
            state = .haltedRSD; haltReasons = [.invalidConfig]
            return false
        }
        guard Self.digestsMatchConstantTime(config.expectedVaultSHA256, verifiedVaultSHA256) else {
            state = .haltedRSD; haltReasons = [.vaultDigestMismatch]
            return false
        }
        state = .active; haltReasons = []; observedFeedbackSteps = 0; lastFiniteTotalDrift = nil
        return true
    }

    private mutating func alreadyHaltedDecision() -> RSDCheckDecision? {
        if state == .haltedRSD {
            return RSDCheckDecision(state: .haltedRSD, totalDrift: nil, headroom: nil, reasons: haltReasons.isEmpty ? [.invalidConfig] : haltReasons)
        }
        return config.isValid ? nil : latchHalt([.invalidConfig], totalDrift: nil)
    }

    private mutating func latchHalt(_ reasons: [RSDHaltReason], totalDrift: Double?) -> RSDCheckDecision {
        state = .haltedRSD; haltReasons = reasons
        let headroom = totalDrift.flatMap { drift -> Double? in
            let delta = config.collapseThreshold - drift
            return delta.isFinite ? delta : nil
        }
        return RSDCheckDecision(state: .haltedRSD, totalDrift: totalDrift, headroom: headroom, reasons: reasons)
    }

    private func checkDrift(_ sample: RSDTelemetrySample) -> (total: Double?, reason: RSDHaltReason?) {
        guard sample.dataDrift.isFinite, sample.evaluatorDrift.isFinite, sample.exogenousShift.isFinite else {
            return (nil, .nonFiniteMetric)
        }
        guard sample.dataDrift >= 0.0, sample.evaluatorDrift >= 0.0, sample.exogenousShift >= 0.0 else {
            return (nil, .negativeDriftMetric)
        }
        return checkSingleDrift(sample.dataDrift + sample.evaluatorDrift + sample.exogenousShift)
    }

    private func checkSingleDrift(_ value: Double) -> (total: Double?, reason: RSDHaltReason?) {
        guard value.isFinite else { return (nil, .nonFiniteMetric) }
        guard value >= 0.0 else { return (nil, .negativeDriftMetric) }
        return value >= config.collapseThreshold ? (value, .driftBudgetBreached) : (value, nil)
    }

    private static func resolveDecodedState(
        config: RSDCircuitBreakerConfig, decodedState: RSDGuardState, decodedReasons: [RSDHaltReason], steps: Int, drift: Double?
    ) -> (state: RSDGuardState, reasons: [RSDHaltReason]) {
        var reasons = decodedReasons
        if !config.isValid, !reasons.contains(.invalidConfig) { reasons.append(.invalidConfig) }
        if decodedState == .active, config.isValid {
            if steps < 0 || steps > config.maxFeedbackBudget { reasons.append(.feedbackBudgetExhausted) }
            if let drift, !drift.isFinite || drift < 0.0 || drift >= config.collapseThreshold { reasons.append(.driftBudgetBreached) }
        }
        if decodedState == .haltedRSD || !reasons.isEmpty {
            return (.haltedRSD, reasons.isEmpty ? [.invalidConfig] : reasons)
        }
        return (.active, [])
    }

    private static func digestsMatchConstantTime(_ expected: String, _ observed: String) -> Bool {
        guard RunAttestationManifest.isValidSHA256Hex(expected),
              RunAttestationManifest.isValidSHA256Hex(observed) else { return false }
        let lhs = Array(expected.utf8), rhs = Array(observed.utf8)
        guard lhs.count == rhs.count else { return false }
        var diff: UInt8 = 0
        for idx in lhs.indices { diff |= lhs[idx] ^ rhs[idx] }
        return diff == 0
    }
}

public struct FleetRSISchedulerConfig: Sendable, Codable, Equatable {
    public let maxGPULanes, maxSpeculativePrefixLength: Int
    public let minPrefilterScore, minHoldoutMargin: Double
    public init(maxGPULanes: Int, minPrefilterScore: Double, minHoldoutMargin: Double = 0.0, maxSpeculativePrefixLength: Int = 4) { (self.maxGPULanes, self.minPrefilterScore, self.minHoldoutMargin, self.maxSpeculativePrefixLength) = (maxGPULanes, minPrefilterScore, minHoldoutMargin, maxSpeculativePrefixLength) }
    public var isValid: Bool {
        maxGPULanes >= 1 && minPrefilterScore.isFinite && minHoldoutMargin.isFinite
            && minHoldoutMargin >= 0.0 && maxSpeculativePrefixLength >= 1
    }
}

public struct FleetCandidateProposal: Sendable, Codable, Equatable {
    public let candidateID, predecessorID: String
    public let cpuPrefilterScore: Double
    public let prefixDepth: Int
    public init(candidateID: String, predecessorID: String, cpuPrefilterScore: Double, prefixDepth: Int = 1) { (self.candidateID, self.predecessorID, self.cpuPrefilterScore, self.prefixDepth) = (candidateID, predecessorID, cpuPrefilterScore, prefixDepth) }
}

public struct FleetGPULease: Sendable, Codable, Equatable {
    public let leaseID, epoch: UInt64
    public let candidateID, predecessorID, workerID: String
    public let laneIndex: Int
    public init(leaseID: UInt64, candidateID: String, predecessorID: String, workerID: String, epoch: UInt64, laneIndex: Int) {
        (self.leaseID, self.candidateID, self.predecessorID) = (leaseID, candidateID, predecessorID)
        (self.workerID, self.epoch, self.laneIndex) = (workerID, epoch, laneIndex)
    }
}

public struct FleetHoldoutVerification: Sendable, Codable, Equatable {
    public let lease: FleetGPULease
    public let candidateHoldoutScore, predecessorHoldoutScore: Double
    public init(lease: FleetGPULease, candidateHoldoutScore: Double, predecessorHoldoutScore: Double) { (self.lease, self.candidateHoldoutScore, self.predecessorHoldoutScore) = (lease, candidateHoldoutScore, predecessorHoldoutScore) }
}

public enum FleetAdmissionDecision: Sendable, Codable, Equatable {
    case admitted(FleetGPULease)
    case rejectedPrefilter, rejectedInvalidInput, rejectedCapacityFull, rejectedDuplicateCandidate
}

public enum FleetIntegrationDecision: Sendable, Codable, Equatable {
    case integrated(candidateID: String, epoch: UInt64, margin: Double), rejectedStaleEpoch(expected: UInt64, actual: UInt64)
    case rejectedUnknownLease, rejectedHoldoutRegression(margin: Double), rejectedInvalidScore
}

public struct FleetPrefixIntegrationResult: Sendable, Codable, Equatable {
    public let integratedIDs, rejectedIDs: [String]
    public let newEpoch: UInt64
    public let activeHeadID: String
    public init(integratedIDs: [String], rejectedIDs: [String], newEpoch: UInt64, activeHeadID: String) { (self.integratedIDs, self.rejectedIDs, self.newEpoch, self.activeHeadID) = (integratedIDs, rejectedIDs, newEpoch, activeHeadID) }
}

public struct FleetRSISchedulerCore: Sendable, Codable, Equatable {
    public let config: FleetRSISchedulerConfig
    public private(set) var currentEpoch, nextLeaseID: UInt64
    public private(set) var activeHeadID: String
    public private(set) var activeLeases: [FleetGPULease]
    public private(set) var integratedPrefixIDs: [String]

    public init(config: FleetRSISchedulerConfig, initialHeadID: String, initialEpoch: UInt64 = 1) {
        self.config = config; self.currentEpoch = max(1, initialEpoch); self.nextLeaseID = 1
        self.activeHeadID = initialHeadID; self.activeLeases = []; self.integratedPrefixIDs = []
    }

    public mutating func admitAndLease(proposal: FleetCandidateProposal, workerID: String) -> FleetAdmissionDecision {
        guard config.isValid, isValidProposal(proposal, workerID: workerID) else { return .rejectedInvalidInput }
        guard proposal.cpuPrefilterScore >= config.minPrefilterScore else { return .rejectedPrefilter }
        guard !activeLeases.contains(where: { $0.candidateID == proposal.candidateID }) else { return .rejectedDuplicateCandidate }
        guard currentEpoch < .max, nextLeaseID < .max, let lane = nextAvailableLane() else { return .rejectedCapacityFull }
        let lease = FleetGPULease(
            leaseID: nextLeaseID, candidateID: proposal.candidateID, predecessorID: proposal.predecessorID,
            workerID: workerID, epoch: currentEpoch, laneIndex: lane
        )
        nextLeaseID += 1
        activeLeases.append(lease)
        return .admitted(lease)
    }

    public mutating func integrateSpeculativePrefix(_ verification: FleetHoldoutVerification) -> FleetIntegrationDecision {
        guard verification.lease.epoch == currentEpoch else {
            return .rejectedStaleEpoch(expected: currentEpoch, actual: verification.lease.epoch)
        }
        guard activeLeases.contains(verification.lease), verification.lease.predecessorID == activeHeadID else {
            return .rejectedUnknownLease
        }
        guard let margin = validatedHoldoutMargin(verification) else {
            discardBranch(verification.lease.candidateID)
            return .rejectedInvalidScore
        }
        guard margin >= config.minHoldoutMargin else {
            discardBranch(verification.lease.candidateID)
            return .rejectedHoldoutRegression(margin: margin)
        }
        activeHeadID = verification.lease.candidateID
        integratedPrefixIDs.append(verification.lease.candidateID)
        return .integrated(candidateID: verification.lease.candidateID, epoch: advanceEpoch(), margin: margin)
    }

    public mutating func integrateSpeculativeChain(_ verifications: [FleetHoldoutVerification]) -> FleetPrefixIntegrationResult {
        var integrated: [String] = [], rejected: [String] = []
        for (offset, item) in verifications.enumerated() {
            guard item.lease.epoch == currentEpoch else {
                rejected.append(contentsOf: verifications[offset...].map(\.lease.candidateID))
                break
            }
            guard offset < config.maxSpeculativePrefixLength, let idx = activeLeases.firstIndex(of: item.lease),
                  item.lease.predecessorID == activeHeadID,
                  let margin = validatedHoldoutMargin(item), margin >= config.minHoldoutMargin else {
                dropCurrentEpochLeases(verifications[offset...])
                rejected.append(contentsOf: verifications[offset...].map(\.lease.candidateID))
                break
            }
            activeLeases.remove(at: idx)
            activeHeadID = item.lease.candidateID
            integratedPrefixIDs.append(item.lease.candidateID)
            integrated.append(item.lease.candidateID)
        }
        if !integrated.isEmpty { _ = advanceEpoch() }
        return FleetPrefixIntegrationResult(integratedIDs: integrated, rejectedIDs: rejected, newEpoch: currentEpoch, activeHeadID: activeHeadID)
    }

    public mutating func releaseLease(_ lease: FleetGPULease) -> Bool {
        guard lease.epoch == currentEpoch, activeLeases.contains(lease) else { return false }
        discardBranch(lease.candidateID)
        return true
    }

    @discardableResult
    public mutating func advanceEpoch() -> UInt64 {
        if currentEpoch < UInt64.max { currentEpoch += 1 }
        activeLeases.removeAll()
        return currentEpoch
    }

    private mutating func dropCurrentEpochLeases(_ slice: ArraySlice<FleetHoldoutVerification>) {
        for item in slice { _ = releaseLease(item.lease) }
    }

    private mutating func discardBranch(_ candidateID: String) {
        var discarded: Set = [candidateID]
        for lease in activeLeases where discarded.contains(lease.predecessorID) {
            discarded.insert(lease.candidateID)
        }
        activeLeases.removeAll { discarded.contains($0.candidateID) }
    }

    private func isValidProposal(_ proposal: FleetCandidateProposal, workerID: String) -> Bool {
        guard !proposal.candidateID.isEmpty, !workerID.isEmpty, proposal.cpuPrefilterScore.isFinite,
              proposal.prefixDepth >= 1, proposal.prefixDepth <= config.maxSpeculativePrefixLength else { return false }
        guard proposal.candidateID != activeHeadID else { return false }
        var predecessor = proposal.predecessorID
        var depth = proposal.prefixDepth
        for ancestor in activeLeases.reversed() where ancestor.candidateID == predecessor {
            guard ancestor.epoch == currentEpoch, depth > 1 else { return false }
            predecessor = ancestor.predecessorID
            depth -= 1
        }
        return predecessor == activeHeadID && depth == 1
    }

    private func validatedHoldoutMargin(_ item: FleetHoldoutVerification) -> Double? {
        guard config.isValid, item.candidateHoldoutScore.isFinite, item.predecessorHoldoutScore.isFinite else { return nil }
        let margin = item.candidateHoldoutScore - item.predecessorHoldoutScore
        return margin.isFinite ? margin : nil
    }

    private func nextAvailableLane() -> Int? {
        guard activeLeases.count < config.maxGPULanes else { return nil }
        let used = Set(activeLeases.map(\.laneIndex))
        return (0 ..< config.maxGPULanes).first { !used.contains($0) }
    }
}

public struct HierarchicalOutcomeTrajectory: Sendable, Codable, Equatable {
    public let trajectoryID, taskDomain, canonicalDigest: String
    public let hierarchyLevel: Int
    public let steps: [String]
    public let outcomeVerified: Bool
    public init(trajectoryID: String, taskDomain: String, hierarchyLevel: Int, steps: [String], outcomeVerified: Bool) {
        (self.trajectoryID, self.taskDomain, self.hierarchyLevel, self.steps, self.outcomeVerified) = (
            trajectoryID, taskDomain, hierarchyLevel, steps, outcomeVerified
        )
        self.canonicalDigest = Self.computeDigest(taskDomain: taskDomain, hierarchyLevel: hierarchyLevel, steps: steps)
    }
    fileprivate var validForReplay: Bool {
        !trajectoryID.isEmpty && !taskDomain.isEmpty && hierarchyLevel >= 0
            && !steps.isEmpty && steps.allSatisfy { !$0.isEmpty } && hasValidDigest
    }
    public var hasValidDigest: Bool {
        canonicalDigest == Self.computeDigest(taskDomain: taskDomain, hierarchyLevel: hierarchyLevel, steps: steps)
    }
    public static func computeDigest(taskDomain: String, hierarchyLevel: Int, steps: [String]) -> String {
        let framedDomain = "\(taskDomain.utf8.count):\(taskDomain)"
        let framedSteps = steps.map { "\($0.utf8.count):\($0)" }.joined(separator: ",")
        return CanonicalManifestDigest.sha256Hex(of: Data("mass-v1|\(hierarchyLevel)|\(framedDomain)|\(steps.count)|\(framedSteps)".utf8))
    }
}

public enum OutcomeBufferInsertStatus: String, Sendable, Codable, Equatable {
    case inserted, insertedEvictingOldest, rejectedUnverified, rejectedDuplicate, rejectedInvalid
}

public struct RewardFreeOutcomeBufferCore: Sendable, Codable, Equatable {
    public let capacity: Int
    private var slots: [HierarchicalOutcomeTrajectory]
    private var writeCursor: Int
    private var digestIndex: Set<String>
    public private(set) var totalEvicted, totalDeduplicated: Int
    enum CodingKeys: String, CodingKey { case capacity, slots, writeCursor, totalEvicted, totalDeduplicated }
    public var count: Int { slots.count }
    public var orderedEntries: [HierarchicalOutcomeTrajectory] {
        guard slots.count == capacity, writeCursor > 0 else { return slots }
        return Array(slots[writeCursor...]) + Array(slots[..<writeCursor])
    }

    public init(capacity: Int) {
        self.capacity = max(0, capacity); self.slots = []; self.writeCursor = 0
        self.digestIndex = []; self.totalEvicted = 0; self.totalDeduplicated = 0
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let capacity = try c.decode(Int.self, forKey: .capacity)
        let slots = try c.decode([HierarchicalOutcomeTrajectory].self, forKey: .slots)
        let writeCursor = try c.decode(Int.self, forKey: .writeCursor)
        let totalEvicted = try c.decode(Int.self, forKey: .totalEvicted)
        let totalDeduplicated = try c.decode(Int.self, forKey: .totalDeduplicated)
        guard capacity >= 0, slots.count <= capacity, totalEvicted >= 0, totalDeduplicated >= 0,
              (capacity > 0 && slots.count == capacity
                ? slots.indices.contains(writeCursor) : writeCursor == 0 && totalEvicted == 0) else {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "invalid ring buffer invariants"))
        }
        var rebuilt: Set<String> = []
        rebuilt.reserveCapacity(slots.count)
        for entry in slots {
            guard entry.outcomeVerified, entry.validForReplay, rebuilt.insert(entry.canonicalDigest).inserted else {
                throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "invalid or duplicate trajectory"))
            }
        }
        (self.capacity, self.slots, self.writeCursor) = (capacity, slots, writeCursor)
        (self.digestIndex, self.totalEvicted, self.totalDeduplicated) = (rebuilt, totalEvicted, totalDeduplicated)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(capacity, forKey: .capacity)
        try c.encode(slots, forKey: .slots)
        try c.encode(writeCursor, forKey: .writeCursor)
        try c.encode(totalEvicted, forKey: .totalEvicted)
        try c.encode(totalDeduplicated, forKey: .totalDeduplicated)
    }

    public mutating func insert(_ trajectory: HierarchicalOutcomeTrajectory) -> OutcomeBufferInsertStatus {
        guard capacity > 0, trajectory.validForReplay else { return .rejectedInvalid }
        guard trajectory.outcomeVerified else { return .rejectedUnverified }
        guard !digestIndex.contains(trajectory.canonicalDigest) else {
            if totalDeduplicated < .max { totalDeduplicated += 1 }
            return .rejectedDuplicate
        }
        if slots.count < capacity {
            slots.append(trajectory)
            digestIndex.insert(trajectory.canonicalDigest)
            return .inserted
        }
        digestIndex.remove(slots[writeCursor].canonicalDigest)
        slots[writeCursor] = trajectory
        digestIndex.insert(trajectory.canonicalDigest)
        writeCursor = (writeCursor + 1) % capacity
        if totalEvicted < .max { totalEvicted += 1 }
        return .insertedEvictingOldest
    }

    public func containsDigest(_ digest: String) -> Bool { digestIndex.contains(digest) }

    public func sampleReplayBatch(count: Int, seed: UInt64, hierarchyLevel: Int? = nil) -> [HierarchicalOutcomeTrajectory] {
        var pool = hierarchyLevel.map { level in orderedEntries.filter { $0.hierarchyLevel == level } } ?? orderedEntries
        guard count > 0, !pool.isEmpty else { return [] }
        let targetCount = min(count, pool.count)
        var rng = SplitMix64(seed: seed)
        for idx in 0 ..< targetCount {
            let offset = Int(rng.next() % UInt64(pool.count - idx))
            if offset != 0 { pool.swapAt(idx, idx + offset) }
        }
        return Array(pool.prefix(targetCount))
    }
}

public struct RRSIGoldenSnapshot: Sendable, Codable, Equatable {
    public let snapshotID, digestSHA256: String
    public let version: UInt64
    public let baselineScore: Double
    public init(snapshotID: String, version: UInt64, digestSHA256: String, baselineScore: Double) { (self.snapshotID, self.version, self.digestSHA256, self.baselineScore) = (snapshotID, version, digestSHA256, baselineScore) }
    public var isValid: Bool {
        !snapshotID.isEmpty && baselineScore.isFinite && RunAttestationManifest.isValidSHA256Hex(digestSHA256)
    }
}

public struct RRSIRegularizationConfig: Sendable, Codable, Equatable {
    public let lambdaC, lambdaD: Double
    public init(lambdaC: Double, lambdaD: Double) { (self.lambdaC, self.lambdaD) = (lambdaC, lambdaD) }
    public var isValid: Bool { lambdaC.isFinite && lambdaC >= 0.0 && lambdaD.isFinite && lambdaD >= 0.0 }
}

public struct RRSICandidateEvaluation: Sendable, Codable, Equatable {
    public let candidateSnapshot: RRSIGoldenSnapshot
    public let gain, complexityDelta, behavioralDrift: Double
    public init(candidateSnapshot: RRSIGoldenSnapshot, gain: Double, complexityDelta: Double, behavioralDrift: Double) { (self.candidateSnapshot, self.gain, self.complexityDelta, self.behavioralDrift) = (candidateSnapshot, gain, complexityDelta, behavioralDrift) }
}

public enum RRSIMode: String, Sendable, Codable, Equatable { case promoted, rolledBackToGolden }

public struct RRSISwitchDecision: Sendable, Codable, Equatable {
    public let mode: RRSIMode
    public let activeSnapshot: RRSIGoldenSnapshot
    public let regularizedObjective: Double?
    public let rolledBackFromID: String?
    public init(mode: RRSIMode, activeSnapshot: RRSIGoldenSnapshot, regularizedObjective: Double?, rolledBackFromID: String?) { (self.mode, self.activeSnapshot, self.regularizedObjective, self.rolledBackFromID) = (mode, activeSnapshot, regularizedObjective, rolledBackFromID) }
}

public struct RRSIRollbackController: Sendable, Codable, Equatable {
    public let config: RRSIRegularizationConfig
    public private(set) var goldenSnapshot, activeSnapshot: RRSIGoldenSnapshot
    public private(set) var mode: RRSIMode
    public private(set) var promotionCount, rollbackCount: Int

    public init(config: RRSIRegularizationConfig, initialGolden: RRSIGoldenSnapshot) {
        (self.config, self.goldenSnapshot, self.activeSnapshot) = (config, initialGolden, initialGolden)
        self.mode = .promoted; self.promotionCount = 0; self.rollbackCount = 0
    }

    public static func regularizedObjective(
        gain: Double, complexityDelta: Double, behavioralDrift: Double, config: RRSIRegularizationConfig
    ) -> Double? {
        guard config.isValid, gain.isFinite, complexityDelta.isFinite, behavioralDrift.isFinite, behavioralDrift >= 0.0 else { return nil }
        let objective = gain - config.lambdaC * complexityDelta - config.lambdaD * behavioralDrift
        return objective.isFinite ? objective : nil
    }

    public mutating func stageCandidate(_ snapshot: RRSIGoldenSnapshot) -> Bool {
        guard snapshot.isValid else { return false }
        activeSnapshot = snapshot
        return true
    }

    public mutating func evaluateAndSwitch(_ evaluation: RRSICandidateEvaluation) -> RRSISwitchDecision {
        let objective = Self.regularizedObjective(
            gain: evaluation.gain, complexityDelta: evaluation.complexityDelta,
            behavioralDrift: evaluation.behavioralDrift, config: config
        )
        guard evaluation.candidateSnapshot.isValid, let value = objective, value > 0.0 else {
            activeSnapshot = goldenSnapshot; mode = .rolledBackToGolden; if rollbackCount < .max { rollbackCount += 1 }
            return RRSISwitchDecision(mode: .rolledBackToGolden, activeSnapshot: goldenSnapshot, regularizedObjective: objective, rolledBackFromID: evaluation.candidateSnapshot.snapshotID)
        }
        goldenSnapshot = evaluation.candidateSnapshot; activeSnapshot = evaluation.candidateSnapshot
        mode = .promoted; if promotionCount < .max { promotionCount += 1 }
        return RRSISwitchDecision(mode: .promoted, activeSnapshot: activeSnapshot, regularizedObjective: value, rolledBackFromID: nil)
    }

    public mutating func forceRollbackToGolden(fromCandidateID: String? = nil) -> RRSISwitchDecision {
        let priorID = fromCandidateID ?? activeSnapshot.snapshotID
        activeSnapshot = goldenSnapshot; mode = .rolledBackToGolden; if rollbackCount < .max { rollbackCount += 1 }
        return RRSISwitchDecision(mode: .rolledBackToGolden, activeSnapshot: goldenSnapshot, regularizedObjective: nil, rolledBackFromID: priorID)
    }
}

public struct Agent0SymbioticEpisode: Sendable, Codable, Equatable {
    public let episodeID: String
    public let challengerDifficulty, executorPassRate: Double
    public let toolCallCount: Int
    public init(episodeID: String, challengerDifficulty: Double, executorPassRate: Double, toolCallCount: Int) { (self.episodeID, self.challengerDifficulty, self.executorPassRate, self.toolCallCount) = (episodeID, challengerDifficulty, executorPassRate, toolCallCount) }
}

public enum Agent0SymbioticVerdict: Sendable, Codable, Equatable {
    case frontierAligned(nextDifficulty: Double), steppedUp(nextDifficulty: Double), steppedDown(nextDifficulty: Double), rejectedInvalid
}

public struct Agent0CoEvolutionCore: Sendable, Codable, Equatable {
    public let targetPassRate, toleranceBand, stepSize: Double
    public private(set) var currentDifficulty: Double
    public private(set) var completedEpisodes, frontierHits: Int

    public init(targetPassRate: Double = 0.5, toleranceBand: Double = 0.2, initialDifficulty: Double = 0.5, stepSize: Double = 0.1) {
        (self.targetPassRate, self.toleranceBand, self.currentDifficulty, self.stepSize) = (targetPassRate, toleranceBand, initialDifficulty, stepSize)
        self.completedEpisodes = 0; self.frontierHits = 0
    }

    public mutating func step(_ episode: Agent0SymbioticEpisode) -> Agent0SymbioticVerdict {
        guard isValidConfig, completedEpisodes < .max, frontierHits < .max,
              !episode.episodeID.isEmpty, episode.challengerDifficulty.isFinite,
              (0.0 ... 1.0).contains(episode.challengerDifficulty), episode.executorPassRate.isFinite,
              (0.0 ... 1.0).contains(episode.executorPassRate), episode.toolCallCount >= 0 else { return .rejectedInvalid }
        completedEpisodes += 1
        let delta = episode.executorPassRate - targetPassRate
        if abs(delta) <= toleranceBand {
            frontierHits += 1
            return .frontierAligned(nextDifficulty: currentDifficulty)
        }
        if delta > 0.0 {
            currentDifficulty = min(0.95, currentDifficulty + stepSize)
            return .steppedUp(nextDifficulty: currentDifficulty)
        }
        currentDifficulty = max(0.05, currentDifficulty - stepSize)
        return .steppedDown(nextDifficulty: currentDifficulty)
    }

    private var isValidConfig: Bool {
        targetPassRate.isFinite && (0.0 ... 1.0).contains(targetPassRate) && toleranceBand.isFinite && toleranceBand >= 0.0
            && stepSize.isFinite && stepSize > 0.0 && currentDifficulty.isFinite && (0.0 ... 1.0).contains(currentDifficulty)
    }
}

public struct OperationalRSIGuardStepResult: Sendable, Codable, Equatable {
    public let breakerDecision: RSDCheckDecision
    public let switchDecision: RRSISwitchDecision
    public let epochAfterStep: UInt64
    public init(breakerDecision: RSDCheckDecision, switchDecision: RRSISwitchDecision, epochAfterStep: UInt64) { (self.breakerDecision, self.switchDecision, self.epochAfterStep) = (breakerDecision, switchDecision, epochAfterStep) }
}

public struct OperationalRSIGuardCore: Sendable, Codable, Equatable {
    public var circuitBreaker: RSDCircuitBreakerCore
    public var scheduler: FleetRSISchedulerCore
    public var outcomeBuffer: RewardFreeOutcomeBufferCore
    public var rollbackController: RRSIRollbackController
    public var agent0: Agent0CoEvolutionCore

    public init(circuitBreaker: RSDCircuitBreakerCore, scheduler: FleetRSISchedulerCore, outcomeBuffer: RewardFreeOutcomeBufferCore, rollbackController: RRSIRollbackController, agent0: Agent0CoEvolutionCore = Agent0CoEvolutionCore()) {
        (self.circuitBreaker, self.scheduler, self.outcomeBuffer, self.rollbackController, self.agent0) = (circuitBreaker, scheduler, outcomeBuffer, rollbackController, agent0)
    }

    public mutating func enforceStep(telemetry: RSDTelemetrySample, evaluation: RRSICandidateEvaluation) -> OperationalRSIGuardStepResult {
        let breaker = circuitBreaker.evaluate(telemetry)
        if breaker.state == .haltedRSD {
            let epoch = scheduler.advanceEpoch()
            let rollback = rollbackController.forceRollbackToGolden(fromCandidateID: evaluation.candidateSnapshot.snapshotID)
            return OperationalRSIGuardStepResult(breakerDecision: breaker, switchDecision: rollback, epochAfterStep: epoch)
        }
        let decision = rollbackController.evaluateAndSwitch(evaluation)
        let epoch = decision.mode == .rolledBackToGolden ? scheduler.advanceEpoch() : scheduler.currentEpoch
        return OperationalRSIGuardStepResult(breakerDecision: breaker, switchDecision: decision, epochAfterStep: epoch)
    }
}
