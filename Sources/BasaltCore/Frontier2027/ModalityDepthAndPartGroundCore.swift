import Foundation

public enum ModalityPartGroundError: Error, Sendable, Equatable {
    case invalidConfig(String)
    case nonFiniteValue(String)
    case dimensionMismatch(expected: String, actual: String)
    case emptyInput(String)
    case staleEpoch(expected: UInt64, actual: UInt64)
    case nonMonotonicTurn(expectedAfter: Int, actual: Int)
    case invalidPartID(String)
    case duplicatePartID(String)
    case unknownPartID(String)
    case partCountOutOfRange(Int)
    case sizeOutOfRange(partID: String, axis: String, value: Int)
    case centerOutOfRange(partID: String, axis: String, value: Int)
    case cyclicParentGraph(partID: String)
    case arithmeticOverflow(partID: String, axis: String)
    case planLimitExceeded(bytes: Int, limit: Int)
}

public struct ModalityDepthRouteConfig: Sendable, Equatable, Codable {
    public var totalLayers: Int
    public var basePerceptionWeight: Double
    public var depthBias: Double
    public var freezePerceptionThreshold: Double

    public init(
        totalLayers: Int,
        basePerceptionWeight: Double = 0.5,
        depthBias: Double = 0.4,
        freezePerceptionThreshold: Double = 0.85
    ) {
        self.totalLayers = totalLayers
        self.basePerceptionWeight = basePerceptionWeight
        self.depthBias = depthBias
        self.freezePerceptionThreshold = freezePerceptionThreshold
    }

    public func validate() throws(ModalityPartGroundError) {
        guard totalLayers >= 1 else {
            throw .invalidConfig("totalLayers must be >= 1")
        }
        guard basePerceptionWeight.isFinite, (0.0...1.0).contains(basePerceptionWeight) else {
            throw .invalidConfig("basePerceptionWeight must be finite and in [0, 1]")
        }
        guard depthBias.isFinite, depthBias >= 0.0 else {
            throw .invalidConfig("depthBias must be finite and >= 0")
        }
        guard freezePerceptionThreshold.isFinite, (0.0...1.0).contains(freezePerceptionThreshold) else {
            throw .invalidConfig("freezePerceptionThreshold must be finite and in [0, 1]")
        }
    }
}

public struct ModalityDepthGateOutput: Sendable, Equatable, Codable {
    public let layerIndex: Int
    public let depthRatio: Double
    public let visualRatio: Double
    public let perceptionWeight: Double
    public let reasoningWeight: Double
    public let isFrozen: Bool
}

public enum ModalityDepthRouterCore {
    public static func depthRatio(layerIndex: Int, totalLayers: Int) throws(ModalityPartGroundError) -> Double {
        guard totalLayers >= 1 else {
            throw .invalidConfig("totalLayers must be >= 1")
        }
        guard (0..<totalLayers).contains(layerIndex) else {
            throw .invalidConfig("layerIndex \(layerIndex) out of range 0..<\(totalLayers)")
        }
        if totalLayers == 1 {
            return 0.0
        }
        return Double(layerIndex) / Double(totalLayers - 1)
    }

    public static func routeWeights(
        layerIndex: Int,
        visualRatio: Double,
        config: ModalityDepthRouteConfig
    ) throws(ModalityPartGroundError) -> ModalityDepthGateOutput {
        try config.validate()
        guard visualRatio.isFinite else {
            throw .nonFiniteValue("visualRatio")
        }
        guard (0.0...1.0).contains(visualRatio) else {
            throw .invalidConfig("visualRatio must be in [0, 1]")
        }
        let d = try depthRatio(layerIndex: layerIndex, totalLayers: config.totalLayers)
        let rawPerception = config.basePerceptionWeight + config.depthBias * (1.0 - d) * visualRatio
        guard rawPerception.isFinite else {
            throw .nonFiniteValue("perceptionWeight")
        }
        let wPerc = min(1.0, max(0.0, rawPerception))
        let wReas = 1.0 - wPerc
        return ModalityDepthGateOutput(
            layerIndex: layerIndex,
            depthRatio: d,
            visualRatio: visualRatio,
            perceptionWeight: wPerc,
            reasoningWeight: wReas,
            isFrozen: wPerc >= config.freezePerceptionThreshold
        )
    }

    public static func layerFreezeMask(
        visualRatio: Double,
        config: ModalityDepthRouteConfig
    ) throws(ModalityPartGroundError) -> [Bool] {
        try config.validate()
        var mask: [Bool] = []
        mask.reserveCapacity(config.totalLayers)
        for index in 0..<config.totalLayers {
            let gate = try routeWeights(layerIndex: index, visualRatio: visualRatio, config: config)
            mask.append(gate.isFrozen)
        }
        return mask
    }
}

public enum OmniInteractionSkill: String, Sendable, Equatable, Codable, CaseIterable {
    case grounding
    case spatialTracking
    case audioVisualSync
    case interruptionRecovery
    case toolUse
    case sceneEditing
}

public enum OmniTurnModality: String, Sendable, Equatable, Codable, CaseIterable {
    case text
    case image
    case video
    case audio
    case omni
}

public struct OmniInteractionTurn: Sendable, Equatable, Codable {
    public let turnIndex: Int
    public let epoch: UInt64
    public let modality: OmniTurnModality
    public let skill: OmniInteractionSkill
    public let alignmentScore: Double
    public let succeeded: Bool

    public init(turnIndex: Int, epoch: UInt64, modality: OmniTurnModality, skill: OmniInteractionSkill, alignmentScore: Double, succeeded: Bool) {
        (self.turnIndex, self.epoch, self.modality, self.skill, self.alignmentScore, self.succeeded) = (turnIndex, epoch, modality, skill, alignmentScore, succeeded)
    }
}

public struct OmniSkillTrackerState: Sendable, Equatable, Codable {
    public private(set) var epoch: UInt64
    public private(set) var lastTurnIndex: Int?
    public let capacity: Int
    public private(set) var totalAcceptedTurns: Int
    public private(set) var turns: [OmniInteractionTurn]

    public init(capacity: Int = 64, initialEpoch: UInt64 = 0) throws(ModalityPartGroundError) {
        guard capacity >= 1 else {
            throw .invalidConfig("OmniSkillTrackerState capacity must be >= 1")
        }
        guard initialEpoch < UInt64.max else {
            throw .invalidConfig("OmniSkillTrackerState initialEpoch must be < UInt64.max")
        }
        self.epoch = initialEpoch
        self.lastTurnIndex = nil
        self.capacity = capacity
        self.totalAcceptedTurns = 0
        self.turns = []
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let cap = try c.decodeIfPresent(Int.self, forKey: .capacity) ?? 64
        let decodedEpoch = try c.decodeIfPresent(UInt64.self, forKey: .epoch) ?? 0
        try self.init(capacity: cap, initialEpoch: decodedEpoch)
        let decodedTurns = try c.decodeIfPresent([OmniInteractionTurn].self, forKey: .turns) ?? []
        let decodedTotal = try c.decodeIfPresent(Int.self, forKey: .totalAcceptedTurns) ?? decodedTurns.count
        let decodedLast = try c.decodeIfPresent(Int.self, forKey: .lastTurnIndex)
        guard decodedTurns.count <= cap, decodedTotal >= decodedTurns.count else {
            throw ModalityPartGroundError.invalidConfig("OmniSkillTrackerState decoded turn counts exceed capacity")
        }
        try Self.validateDecodedTurns(decodedTurns, capacity: cap, epoch: decodedEpoch, total: decodedTotal, lastTurnIndex: decodedLast)
        self.turns = decodedTurns; self.totalAcceptedTurns = decodedTotal; self.lastTurnIndex = decodedLast
    }

    public mutating func resetForInterruption() throws(ModalityPartGroundError) {
        let (nextEpoch, overflow) = epoch.addingReportingOverflow(1)
        guard !overflow, nextEpoch < UInt64.max else { throw .invalidConfig("OmniSkillTrackerState epoch overflow") }
        epoch = nextEpoch
        lastTurnIndex = nil
        totalAcceptedTurns = 0
        turns.removeAll(keepingCapacity: true)
    }

    fileprivate mutating func appendAccepted(_ turn: OmniInteractionTurn) throws(ModalityPartGroundError) {
        let (nextTotal, overflow) = totalAcceptedTurns.addingReportingOverflow(1)
        guard !overflow else { throw .invalidConfig("OmniSkillTrackerState totalAcceptedTurns overflow") }
        turns.append(turn)
        if turns.count > capacity { turns.removeFirst(turns.count - capacity) }
        lastTurnIndex = turn.turnIndex
        totalAcceptedTurns = nextTotal
    }

    private static func validateDecodedTurns(_ turns: [OmniInteractionTurn], capacity: Int, epoch: UInt64, total: Int, lastTurnIndex: Int?) throws(ModalityPartGroundError) {
        if turns.isEmpty {
            guard total == 0, lastTurnIndex == nil else {
                throw .invalidConfig("OmniSkillTrackerState empty turns must have zero total and nil lastTurnIndex")
            }
            return
        }
        var previous: Int?
        for turn in turns {
            guard turn.epoch == epoch else { throw .staleEpoch(expected: epoch, actual: turn.epoch) }
            guard turn.alignmentScore.isFinite, (-1.0...1.0).contains(turn.alignmentScore) else {
                throw .invalidConfig("OmniSkillTrackerState decoded alignmentScore must be finite in [-1, 1]")
            }
            guard turn.turnIndex >= 0, previous.map({ turn.turnIndex > $0 }) ?? true else {
                throw .nonMonotonicTurn(expectedAfter: previous ?? -1, actual: turn.turnIndex)
            }
            previous = turn.turnIndex
        }
        guard lastTurnIndex == previous else {
            throw .invalidConfig("OmniSkillTrackerState lastTurnIndex must match final turn")
        }
        if turns.count < capacity {
            guard total == turns.count else { throw .invalidConfig("OmniSkillTrackerState totalAcceptedTurns must equal turns.count when below capacity") }
        } else if let last = previous {
            guard last >= total - 1, turns[0].turnIndex >= total - turns.count else { throw .invalidConfig("OmniSkillTrackerState turn indices inconsistent with totalAcceptedTurns") }
        }
    }
}

public struct OmniSkillTransferReport: Sendable, Equatable, Codable {
    public let epoch: UInt64
    public let sourceSkill: OmniInteractionSkill
    public let targetSkill: OmniInteractionSkill
    public let sourceCount: Int
    public let targetCount: Int
    public let sourceMeanAlignment: Double
    public let targetMeanAlignment: Double
    public let sourceSuccessRate: Double
    public let targetSuccessRate: Double
    public let transferDelta: Double
    public let isPositiveTransfer: Bool
}

public enum OmniInteractionSkillCore {
    public static func recordTurn(
        _ turn: OmniInteractionTurn,
        into state: OmniSkillTrackerState
    ) throws(ModalityPartGroundError) -> OmniSkillTrackerState {
        guard turn.epoch == state.epoch else {
            throw .staleEpoch(expected: state.epoch, actual: turn.epoch)
        }
        guard turn.alignmentScore.isFinite else {
            throw .nonFiniteValue("alignmentScore")
        }
        guard (-1.0...1.0).contains(turn.alignmentScore) else {
            throw .invalidConfig("alignmentScore must be in [-1, 1]")
        }
        if let last = state.lastTurnIndex {
            guard turn.turnIndex > last else {
                throw .nonMonotonicTurn(expectedAfter: last, actual: turn.turnIndex)
            }
        } else if turn.turnIndex < 0 {
            throw .nonMonotonicTurn(expectedAfter: -1, actual: turn.turnIndex)
        }
        var next = state
        try next.appendAccepted(turn)
        return next
    }

    public static func resetForInterruption(_ state: OmniSkillTrackerState) throws(ModalityPartGroundError) -> OmniSkillTrackerState {
        var next = state
        try next.resetForInterruption()
        return next
    }

    public static func evaluateTransfer(
        state: OmniSkillTrackerState,
        sourceSkill: OmniInteractionSkill,
        targetSkill: OmniInteractionSkill,
        minSamples: Int = 1
    ) throws(ModalityPartGroundError) -> OmniSkillTransferReport {
        guard minSamples >= 1 else {
            throw .invalidConfig("minSamples must be >= 1")
        }
        let source = aggregate(turns: state.turns, skill: sourceSkill)
        let target = aggregate(turns: state.turns, skill: targetSkill)
        let delta = target.successRate - source.successRate
        let hasSamples = source.count >= minSamples && target.count >= minSamples
        let positive = hasSamples && delta >= 0.0 && target.meanAlignment >= source.meanAlignment
        return OmniSkillTransferReport(
            epoch: state.epoch,
            sourceSkill: sourceSkill,
            targetSkill: targetSkill,
            sourceCount: source.count,
            targetCount: target.count,
            sourceMeanAlignment: source.meanAlignment,
            targetMeanAlignment: target.meanAlignment,
            sourceSuccessRate: source.successRate,
            targetSuccessRate: target.successRate,
            transferDelta: delta,
            isPositiveTransfer: positive
        )
    }

    private static func aggregate(
        turns: [OmniInteractionTurn],
        skill: OmniInteractionSkill
    ) -> (count: Int, meanAlignment: Double, successRate: Double) {
        var count = 0
        var alignmentSum = 0.0
        var successes = 0
        for turn in turns where turn.skill == skill {
            count += 1
            alignmentSum += turn.alignmentScore
            if turn.succeeded {
                successes += 1
            }
        }
        guard count > 0 else {
            return (0, 0.0, 0.0)
        }
        return (count, alignmentSum / Double(count), Double(successes) / Double(count))
    }
}

public enum PartGroundPrimitive: Int, Sendable, Equatable, Codable, CaseIterable {
    case box = 0
    case cylinder = 1
    case ellipsoid = 2

    package var scultaKind: ScultaPlan.Kind {
        switch self {
        case .box: .box
        case .cylinder: .cylinder
        case .ellipsoid: .ellipsoid
        }
    }

    package init(scultaKind: ScultaPlan.Kind) {
        switch scultaKind {
        case .box: self = .box
        case .cylinder: self = .cylinder
        case .ellipsoid: self = .ellipsoid
        }
    }
}

public struct PartGroundPart: Sendable, Equatable, Codable {
    public let id: String
    public var primitive: PartGroundPrimitive
    public var size: SIMD3<Int>
    public var center: SIMD3<Int>
    public var parentID: String?

    public init(id: String, primitive: PartGroundPrimitive, size: SIMD3<Int>, center: SIMD3<Int>, parentID: String? = nil) {
        (self.id, self.primitive, self.size, self.center, self.parentID) = (id, primitive, size, center, parentID)
    }
}

public enum PartGroundEditOp: Sendable, Equatable, Codable {
    case add(PartGroundPart)
    case remove(id: String)
    case resize(id: String, size: SIMD3<Int>)
    case translate(id: String, delta: SIMD3<Int>)
    case moveTo(id: String, center: SIMD3<Int>)
    case reparent(id: String, parentID: String?)
    case replacePrimitive(id: String, primitive: PartGroundPrimitive)
}

public struct PartGroundProgram: Sendable, Equatable, Codable {
    public let parts: [PartGroundPart]

    public init(parts: [PartGroundPart]) {
        self.parts = parts
    }
}

public enum PartGroundCore {
    public static let maxParts = 32
    public static let sizeRange: ClosedRange<Int> = 1...1000
    public static let centerRange: ClosedRange<Int> = -10_000...10_000
    public static let maxIDLength = 32

    public static func isValidPartID(_ id: String) -> Bool {
        let bytes = Array(id.utf8)
        guard (1...maxIDLength).contains(bytes.count), let first = bytes.first else {
            return false
        }
        guard isASCIIAlpha(first) || first == 95 else {
            return false
        }
        return bytes.dropFirst().allSatisfy { isASCIIAlpha($0) || isASCIIDigit($0) || $0 == 95 }
    }

    private static func isASCIIAlpha(_ byte: UInt8) -> Bool {
        (65...90).contains(byte) || (97...122).contains(byte)
    }

    private static func isASCIIDigit(_ byte: UInt8) -> Bool {
        (48...57).contains(byte)
    }

    public static func validate(_ program: PartGroundProgram) throws(ModalityPartGroundError) {
        guard (1...maxParts).contains(program.parts.count) else {
            throw .partCountOutOfRange(program.parts.count)
        }
        var parentMap: [String: String?] = [:]
        parentMap.reserveCapacity(program.parts.count)
        for part in program.parts {
            try PartGroundValidator.validatePartFields(part)
            guard parentMap[part.id] == nil else {
                throw .duplicatePartID(part.id)
            }
            parentMap[part.id] = .some(part.parentID)
        }
        try PartGroundValidator.validateParentGraph(parentMap, orderedIDs: program.parts.map(\.id))
    }

    public static func apply(
        edits: [PartGroundEditOp],
        to program: PartGroundProgram
    ) throws(ModalityPartGroundError) -> PartGroundProgram {
        try validate(program)
        var working = program.parts
        for edit in edits {
            try applySingleEdit(edit, to: &working)
        }
        let candidate = PartGroundProgram(parts: working)
        try validate(candidate)
        return candidate
    }

    public static func renderScultaJSON(_ program: PartGroundProgram) throws(ModalityPartGroundError) -> Data {
        let plan = try toScultaPlan(program)
        let data = Data(plan.json.utf8)
        guard data.count <= ScultaScene.planLimit else {
            throw .planLimitExceeded(bytes: data.count, limit: ScultaScene.planLimit)
        }
        return data
    }

    package static func toScultaPlan(_ program: PartGroundProgram) throws(ModalityPartGroundError) -> ScultaPlan {
        try validate(program)
        var mapped: [ScultaPlan.Part] = []
        mapped.reserveCapacity(program.parts.count)
        for part in program.parts {
            mapped.append(ScultaPlan.Part(kind: part.primitive.scultaKind, size: part.size, center: part.center))
        }
        return ScultaPlan(parts: mapped)
    }

    package static func fromScultaPlan(_ plan: ScultaPlan) throws(ModalityPartGroundError) -> PartGroundProgram {
        var parts: [PartGroundPart] = []
        parts.reserveCapacity(plan.parts.count)
        for (index, item) in plan.parts.enumerated() {
            parts.append(PartGroundPart(
                id: "part\(index)",
                primitive: PartGroundPrimitive(scultaKind: item.kind),
                size: item.size,
                center: item.center
            ))
        }
        let program = PartGroundProgram(parts: parts)
        try validate(program)
        return program
    }

    private static func applySingleEdit(
        _ edit: PartGroundEditOp,
        to parts: inout [PartGroundPart]
    ) throws(ModalityPartGroundError) {
        switch edit {
        case .add(let part):
            try PartGroundValidator.validatePartFields(part)
            guard parts.count < maxParts else {
                throw .partCountOutOfRange(parts.count + 1)
            }
            guard !parts.contains(where: { $0.id == part.id }) else {
                throw .duplicatePartID(part.id)
            }
            parts.append(part)
        case .remove(let id):
            let index = try partIndex(id: id, in: parts)
            parts.remove(at: index)
        case .resize(let id, let size):
            let index = try partIndex(id: id, in: parts)
            try PartGroundValidator.validateSize(size, partID: id)
            parts[index].size = size
        case .translate(let id, let delta):
            let index = try partIndex(id: id, in: parts)
            parts[index].center = try checkedTranslate(part: parts[index], delta: delta)
        case .moveTo(let id, let center):
            let index = try partIndex(id: id, in: parts)
            try PartGroundValidator.validateCenter(center, partID: id)
            parts[index].center = center
        case .reparent(let id, let parentID):
            let index = try partIndex(id: id, in: parts)
            if let parentID, !isValidPartID(parentID) {
                throw .invalidPartID(parentID)
            }
            parts[index].parentID = parentID
        case .replacePrimitive(let id, let primitive):
            let index = try partIndex(id: id, in: parts)
            parts[index].primitive = primitive
        }
    }

    private static func partIndex(id: String, in parts: [PartGroundPart]) throws(ModalityPartGroundError) -> Int {
        guard isValidPartID(id) else {
            throw .invalidPartID(id)
        }
        guard let index = parts.firstIndex(where: { $0.id == id }) else {
            throw .unknownPartID(id)
        }
        return index
    }

    private static func checkedTranslate(
        part: PartGroundPart,
        delta: SIMD3<Int>
    ) throws(ModalityPartGroundError) -> SIMD3<Int> {
        let (nx, ox) = part.center.x.addingReportingOverflow(delta.x)
        let (ny, oy) = part.center.y.addingReportingOverflow(delta.y)
        let (nz, oz) = part.center.z.addingReportingOverflow(delta.z)
        guard !ox else { throw .arithmeticOverflow(partID: part.id, axis: "x") }
        guard !oy else { throw .arithmeticOverflow(partID: part.id, axis: "y") }
        guard !oz else { throw .arithmeticOverflow(partID: part.id, axis: "z") }
        let updated = SIMD3(nx, ny, nz)
        try PartGroundValidator.validateCenter(updated, partID: part.id)
        return updated
    }
}

private enum PartGroundValidator {
    static func validatePartFields(_ part: PartGroundPart) throws(ModalityPartGroundError) {
        guard PartGroundCore.isValidPartID(part.id) else {
            throw .invalidPartID(part.id)
        }
        if let parentID = part.parentID, !PartGroundCore.isValidPartID(parentID) {
            throw .invalidPartID(parentID)
        }
        try validateSize(part.size, partID: part.id)
        try validateCenter(part.center, partID: part.id)
    }

    static func validateSize(_ size: SIMD3<Int>, partID: String) throws(ModalityPartGroundError) {
        let checks = [("x", size.x), ("y", size.y), ("z", size.z)]
        for (axis, value) in checks where !PartGroundCore.sizeRange.contains(value) {
            throw .sizeOutOfRange(partID: partID, axis: axis, value: value)
        }
    }

    static func validateCenter(_ center: SIMD3<Int>, partID: String) throws(ModalityPartGroundError) {
        let checks = [("x", center.x), ("y", center.y), ("z", center.z)]
        for (axis, value) in checks where !PartGroundCore.centerRange.contains(value) {
            throw .centerOutOfRange(partID: partID, axis: axis, value: value)
        }
    }

    static func validateParentGraph(_ parentMap: [String: String?], orderedIDs: [String]) throws(ModalityPartGroundError) {
        for partID in orderedIDs {
            let maybeParent = parentMap[partID] ?? nil
            if let parentID = maybeParent {
                guard parentMap[parentID] != nil else {
                    throw .unknownPartID(parentID)
                }
                guard parentID != partID else {
                    throw .cyclicParentGraph(partID: partID)
                }
            }
            var visited: Set<String> = [partID]
            var cursor = maybeParent
            while let current = cursor {
                if !visited.insert(current).inserted {
                    throw .cyclicParentGraph(partID: current)
                }
                guard let next = parentMap[current] else {
                    throw .unknownPartID(current)
                }
                cursor = next
            }
        }
    }
}
