import Foundation

public enum AldersonOutputFormat: String, CaseIterable, Codable, Sendable, Equatable {
    case json
    case ocsf
}

public struct AldersonRawEventInput: Sendable, Equatable {
    public var text: String
    public var entityId: String?
    public var surface: String?
    public var timestamp: Double?
    public var httpStatus: Int?
    public var assetCriticality: Float?
    public var routeExpectedProse: Bool?
    public var allowPrefilterBypass: Bool?

    public init(
        text: String,
        entityId: String? = nil,
        surface: String? = nil,
        timestamp: Double? = nil
    ) {
        self.text = text
        self.entityId = entityId
        self.surface = surface
        self.timestamp = timestamp
        self.httpStatus = nil
        self.assetCriticality = nil
        self.routeExpectedProse = nil
        self.allowPrefilterBypass = nil
    }
}

public struct AldersonValidatedEvent: Sendable, Equatable {
    public let text: String
    public let meta: AldersonEventMetadata
    public let allowPrefilterBypass: Bool

    public init(text: String, meta: AldersonEventMetadata, allowPrefilterBypass: Bool = false) {
        self.text = text
        self.meta = meta
        self.allowPrefilterBypass = allowPrefilterBypass
    }
}

public enum AldersonGuardrailInputCore: Sendable {
    public static let maxBatchSize = 128
    public static let maxTextBytes = 64 * 1024
    public static let maxEntityIdLength = 256
    public static let validSurfaceHints: Set<String> = [
        "auto", "http_waf", "cloud_iam", "host_ebpf", "mcp_agent",
    ]

    public static func parseFormat(_ raw: String?) throws(BasaltError) -> AldersonOutputFormat {
        guard let raw else { return .json }
        guard let parsed = AldersonOutputFormat(rawValue: raw) else {
            throw .invalidRequestStructure(
                details: "alderson format '\(raw)' is invalid; expected json or ocsf"
            )
        }
        return parsed
    }

    public static func validateEvent(
        _ raw: AldersonRawEventInput,
        defaultAllowPrefilterBypass: Bool = false
    ) throws(BasaltError) -> AldersonValidatedEvent {
        guard !raw.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "alderson event requires non-empty text")
        }
        guard raw.text.utf8.count <= maxTextBytes else {
            throw .invalidRequestStructure(
                details: "alderson event text exceeds maximum \(maxTextBytes) UTF-8 bytes"
            )
        }
        let meta = try validateMetadata(AldersonEventMetadata(
            entityId: raw.entityId ?? "anon",
            surface: raw.surface ?? "auto",
            timestamp: raw.timestamp ?? 0.0,
            httpStatus: raw.httpStatus,
            assetCriticality: raw.assetCriticality ?? 0.5,
            routeExpectedProse: raw.routeExpectedProse ?? false
        ))
        return AldersonValidatedEvent(
            text: raw.text,
            meta: meta,
            allowPrefilterBypass: raw.allowPrefilterBypass ?? defaultAllowPrefilterBypass
        )
    }

    public static func validateMetadata(
        _ meta: AldersonEventMetadata
    ) throws(BasaltError) -> AldersonEventMetadata {
        AldersonEventMetadata(
            entityId: try validateEntityId(meta.entityId),
            surface: try validateSurface(meta.surface),
            timestamp: try validateTimestamp(meta.timestamp),
            httpStatus: try validateHTTPStatus(meta.httpStatus),
            assetCriticality: try validateCriticality(meta.assetCriticality),
            routeExpectedProse: meta.routeExpectedProse
        )
    }

    private static func validateEntityId(_ raw: String?) throws(BasaltError) -> String {
        guard let raw else { return "anon" }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.count <= maxEntityIdLength else {
            throw .invalidRequestStructure(
                details: "alderson entity_id must be 1...\(maxEntityIdLength) non-whitespace characters"
            )
        }
        return trimmed
    }

    private static func validateSurface(_ raw: String?) throws(BasaltError) -> String {
        let resolved = raw ?? "auto"
        guard validSurfaceHints.contains(resolved) else {
            throw .invalidRequestStructure(
                details: "alderson surface '\(resolved)' is invalid; expected auto, http_waf, cloud_iam, host_ebpf, or mcp_agent"
            )
        }
        return resolved
    }

    private static func validateTimestamp(_ raw: Double?) throws(BasaltError) -> Double {
        let resolved = raw ?? 0.0
        guard resolved.isFinite, resolved >= 0.0, (resolved * 1000.0).isFinite else {
            throw .invalidRequestStructure(details: "alderson timestamp must be a finite non-negative number")
        }
        return resolved
    }

    private static func validateHTTPStatus(_ raw: Int?) throws(BasaltError) -> Int? {
        guard let raw else { return nil }
        guard (100 ... 599).contains(raw) else {
            throw .invalidRequestStructure(details: "alderson http_status must be in 100...599")
        }
        return raw
    }

    private static func validateCriticality(_ raw: Float?) throws(BasaltError) -> Float {
        let resolved = raw ?? 0.5
        guard resolved.isFinite, resolved >= 0.0, resolved <= 1.0 else {
            throw .invalidRequestStructure(details: "alderson asset_criticality must be finite in 0...1")
        }
        return resolved
    }
}

public struct AldersonOCSFProduct: Codable, Sendable, Equatable {
    public let name: String
    public let vendorName: String
    public let version: String

    enum CodingKeys: String, CodingKey {
        case name, version
        case vendorName = "vendor_name"
    }

    public init(name: String, vendorName: String, version: String) {
        (self.name, self.vendorName, self.version) = (name, vendorName, version)
    }
}

public struct AldersonOCSFMetadata: Codable, Sendable, Equatable {
    public let version: String
    public let product: AldersonOCSFProduct

    public init(version: String, product: AldersonOCSFProduct) {
        (self.version, self.product) = (version, product)
    }
}

public struct AldersonOCSFAnalytic: Codable, Sendable, Equatable {
    public let name: String
    public let typeId: Int
    public let type: String
    public let version: String

    enum CodingKeys: String, CodingKey {
        case name, type, version
        case typeId = "type_id"
    }

    public init(name: String, typeId: Int, type: String, version: String) {
        (self.name, self.typeId, self.type, self.version) = (name, typeId, type, version)
    }
}

public struct AldersonOCSFFindingInfo: Codable, Sendable, Equatable {
    public let uid: String
    public let title: String
    public let types: [String]
    public let analytic: AldersonOCSFAnalytic

    public init(uid: String, title: String, types: [String], analytic: AldersonOCSFAnalytic) {
        (self.uid, self.title, self.types, self.analytic) = (uid, title, types, analytic)
    }
}

public struct AldersonOCSFUser: Codable, Sendable, Equatable {
    public let uid: String
    public init(uid: String) { self.uid = uid }
}

public struct AldersonOCSFActor: Codable, Sendable, Equatable {
    public let user: AldersonOCSFUser
    public init(user: AldersonOCSFUser) { self.user = user }
}

public struct AldersonOCSFObservable: Codable, Sendable, Equatable {
    public let name: String
    public let typeId: Int
    public let value: String

    enum CodingKeys: String, CodingKey {
        case name, value
        case typeId = "type_id"
    }

    public init(name: String, typeId: Int, value: String) {
        (self.name, self.typeId, self.value) = (name, typeId, value)
    }
}

public struct AldersonOCSFUnmapped: Codable, Sendable, Equatable {
    public let tier: String
    public let surface: String
    public let prefilterScore: Float?
    public let baseLogit: Float
    public let eventLogit: Float
    public let entityLogit: Float
    public let stageProbabilities: [String: Float]
    public let activeStages: [String]
    public let surpriseNorm: [Float]
    public let bypassedByPrefilter: Bool

    enum CodingKeys: String, CodingKey {
        case tier, surface
        case prefilterScore = "prefilter_score", baseLogit = "base_logit"
        case eventLogit = "event_logit", entityLogit = "entity_logit"
        case stageProbabilities = "stage_probabilities", activeStages = "active_stages"
        case surpriseNorm = "surprise_norm", bypassedByPrefilter = "bypassed_by_prefilter"
    }

    public init(result: AldersonScoreResult) {
        self.tier = result.tier.rawValue
        self.surface = result.surface
        self.prefilterScore = result.prefilterScore
        self.baseLogit = result.baseLogit
        self.eventLogit = result.eventLogit
        self.entityLogit = result.entityLogit
        self.stageProbabilities = result.stageProbabilities
        self.activeStages = result.activeStages
        self.surpriseNorm = result.surpriseNorm
        self.bypassedByPrefilter = result.bypassedByPrefilter
    }
}

public struct AldersonOCSFDetectionFinding: Codable, Sendable, Equatable {
    public static let ocsfSchemaVersion = "1.3.0"
    public static let detectionFindingClassUID = 2004
    public static let findingsCategoryUID = 2
    public static let createActivityID = 1
    public static let createTypeUID = 200_401

    public let activityId: Int
    public let activityName: String
    public let categoryUid: Int
    public let categoryName: String
    public let classUid: Int
    public let className: String
    public let typeUid: Int
    public let typeName: String
    public let time: Int64
    public let severityId: Int
    public let severity: String
    public let statusId: Int
    public let status: String
    public let actionId: Int
    public let action: String
    public let dispositionId: Int
    public let disposition: String
    public let confidenceScore: Int
    public let message: String
    public let metadata: AldersonOCSFMetadata
    public let findingInfo: AldersonOCSFFindingInfo
    public let actor: AldersonOCSFActor
    public let observables: [AldersonOCSFObservable]
    public let unmapped: AldersonOCSFUnmapped

    enum CodingKeys: String, CodingKey {
        case activityId = "activity_id", activityName = "activity_name"
        case categoryUid = "category_uid", categoryName = "category_name"
        case classUid = "class_uid", className = "class_name"
        case typeUid = "type_uid", typeName = "type_name"
        case time, severity, status, action, disposition, message, metadata, actor, observables, unmapped
        case severityId = "severity_id", statusId = "status_id"
        case actionId = "action_id", dispositionId = "disposition_id"
        case confidenceScore = "confidence_score", findingInfo = "finding_info"
    }

    public static func from(
        result: AldersonScoreResult,
        timestampSeconds: Double = 0.0,
        findingUID: String? = nil,
        modelVersion: String = "3.0.0"
    ) -> AldersonOCSFDetectionFinding {
        let timeMs = epochMilliseconds(from: timestampSeconds)
        let sev = severityMapping(for: result.tier)
        let enforcement = enforcementMapping(for: result.tier)
        return AldersonOCSFDetectionFinding(
            activityId: createActivityID,
            activityName: "Create",
            categoryUid: findingsCategoryUID,
            categoryName: "Findings",
            classUid: detectionFindingClassUID,
            className: "Detection Finding",
            typeUid: createTypeUID,
            typeName: "Detection Finding: Create",
            time: timeMs,
            severityId: sev.id,
            severity: sev.label,
            statusId: 1,
            status: "New",
            actionId: enforcement.actionId,
            action: enforcement.action,
            dispositionId: enforcement.dispositionId,
            disposition: enforcement.disposition,
            confidenceScore: confidenceScore(for: result),
            message: "Alderson tier=\(result.tier.rawValue) entity=\(result.entityId) surface=\(result.surface)",
            metadata: buildMetadata(modelVersion: modelVersion),
            findingInfo: buildFindingInfo(result: result, timeMs: timeMs, findingUID: findingUID, modelVersion: modelVersion),
            actor: AldersonOCSFActor(user: AldersonOCSFUser(uid: result.entityId)),
            observables: [
                AldersonOCSFObservable(name: "actor.user.uid", typeId: 4, value: result.entityId),
                AldersonOCSFObservable(name: "surface", typeId: 99, value: result.surface),
            ],
            unmapped: AldersonOCSFUnmapped(result: result)
        )
    }
}

private extension AldersonOCSFDetectionFinding {
    static func buildMetadata(modelVersion: String) -> AldersonOCSFMetadata {
        AldersonOCSFMetadata(
            version: ocsfSchemaVersion,
            product: AldersonOCSFProduct(
                name: "Basalt Alderson v3",
                vendorName: "Basalt",
                version: modelVersion
            )
        )
    }

    static func buildFindingInfo(
        result: AldersonScoreResult,
        timeMs: Int64,
        findingUID: String?,
        modelVersion: String
    ) -> AldersonOCSFFindingInfo {
        let uid = findingUID ?? "alderson:\(result.entityId):\(timeMs)"
        let types = result.activeStages.isEmpty ? [result.surface] : result.activeStages.sorted()
        let analytic = AldersonOCSFAnalytic(
            name: "alderson-v3",
            typeId: 4,
            type: "Learning (ML/DL)",
            version: modelVersion
        )
        return AldersonOCSFFindingInfo(
            uid: uid,
            title: "Alderson v3 \(result.tier.rawValue) detection on \(result.surface)",
            types: types,
            analytic: analytic
        )
    }

    static func epochMilliseconds(from timestampSeconds: Double) -> Int64 {
        guard timestampSeconds.isFinite else { return 0 }
        let scaled = (timestampSeconds * 1000.0).rounded()
        guard scaled.isFinite else { return 0 }
        let clamped = min(max(scaled, 0.0), Double(Int64.max / 2))
        return Int64(clamped)
    }

    static func severityMapping(for tier: AldersonTier) -> (id: Int, label: String) {
        switch tier {
        case .allow: (1, "Informational")
        case .verify: (3, "Medium")
        case .incidentPage: (4, "High")
        case .autoBlock: (5, "Critical")
        }
    }

    static func enforcementMapping(
        for tier: AldersonTier
    ) -> (actionId: Int, action: String, dispositionId: Int, disposition: String) {
        switch tier {
        case .allow: (1, "Allowed", 1, "Allowed")
        case .verify: (1, "Allowed", 15, "Detected")
        case .incidentPage: (1, "Allowed", 15, "Detected")
        case .autoBlock: (2, "Denied", 2, "Blocked")
        }
    }

    static func confidenceScore(for result: AldersonScoreResult) -> Int {
        let raw: Float
        if result.bypassedByPrefilter, let pf = result.prefilterScore {
            raw = pf
        } else {
            raw = max(result.baseLogit, max(result.eventLogit, result.entityLogit))
        }
        guard raw.isFinite else { return 0 }
        let clamped = min(max(Double(raw), -40.0), 40.0)
        let probability = 1.0 / (1.0 + Foundation.exp(-clamped))
        return min(100, max(0, Int((probability * 100.0).rounded())))
    }
}

public struct AldersonEnvoyDecision: Codable, Sendable, Equatable {
    public static let allowHTTPStatus = 200
    public static let blockHTTPStatus = 403

    public let allowed: Bool
    public let httpStatus: Int
    public let tier: AldersonTier
    public let surface: String
    public let entityId: String
    public let reason: String
    public let headers: [String: String]

    enum CodingKeys: String, CodingKey {
        case allowed, tier, surface, reason, headers
        case httpStatus = "http_status", entityId = "entity_id"
    }

    public static func evaluate(
        _ result: AldersonScoreResult,
        blockOnIncidentPage: Bool = false
    ) -> AldersonEnvoyDecision {
        let blocked = result.tier == .autoBlock || (blockOnIncidentPage && result.tier == .incidentPage)
        let allowed = !blocked
        let headers: [String: String] = [
            "x-alderson-decision": allowed ? "allow" : "block",
            "x-alderson-entity-id": sanitizeHeaderValue(result.entityId, fallback: "anon"),
            "x-alderson-surface": sanitizeHeaderValue(result.surface, fallback: "cloud_iam"),
            "x-alderson-tier": result.tier.rawValue,
        ]
        return AldersonEnvoyDecision(
            allowed: allowed,
            httpStatus: allowed ? allowHTTPStatus : blockHTTPStatus,
            tier: result.tier,
            surface: result.surface,
            entityId: result.entityId,
            reason: blocked ? "alderson_\(result.tier.rawValue)" : "alderson_\(result.tier.rawValue)_allow",
            headers: headers
        )
    }

    private static func sanitizeHeaderValue(_ raw: String, fallback: String) -> String {
        var cleaned = ""
        cleaned.reserveCapacity(min(raw.utf8.count, 256))
        var scalarCount = 0
        for scalar in raw.unicodeScalars {
            guard scalarCount < 256 else { break }
            if scalar.value >= 0x20 && scalar.value <= 0x7E {
                cleaned.unicodeScalars.append(scalar)
                scalarCount += 1
            }
        }
        let trimmed = cleaned.trimmingCharacters(in: .whitespaces)
        return trimmed.isEmpty ? fallback : trimmed
    }
}

public struct AldersonBatchItem: Sendable, Equatable {
    public let originalIndex: Int
    public let entityId: String
    public let timestamp: Double

    public init(originalIndex: Int, entityId: String, timestamp: Double) {
        (self.originalIndex, self.entityId, self.timestamp) = (originalIndex, entityId, timestamp)
    }
}

public struct AldersonEntityBatchGroup: Sendable, Equatable {
    public let entityId: String
    public let indices: [Int]

    public init(entityId: String, indices: [Int]) {
        (self.entityId, self.indices) = (entityId, indices)
    }
}

public struct AldersonBatchPlan: Sendable, Equatable {
    public let groups: [AldersonEntityBatchGroup]
    public let executionOrder: [Int]

    public init(groups: [AldersonEntityBatchGroup], executionOrder: [Int]) {
        self.groups = groups
        self.executionOrder = executionOrder
    }

    public func restoreOriginalOrder<T>(_ orderedResults: [T]) throws(BasaltError) -> [T] {
        guard orderedResults.count == executionOrder.count else {
            throw .invalidRequestStructure(
                details: "alderson batch result count \(orderedResults.count) does not match plan count \(executionOrder.count)"
            )
        }
        var slots = [T?](repeating: nil, count: executionOrder.count)
        for (execIdx, originalIdx) in executionOrder.enumerated() {
            guard originalIdx >= 0, originalIdx < slots.count else {
                throw .invalidRequestStructure(details: "alderson batch plan index out of bounds")
            }
            slots[originalIdx] = orderedResults[execIdx]
        }
        var restored: [T] = []
        restored.reserveCapacity(slots.count)
        for slot in slots {
            guard let value = slot else {
                throw .invalidRequestStructure(details: "alderson batch plan missing result slot")
            }
            restored.append(value)
        }
        return restored
    }
}

public enum AldersonBatchPlanCore: Sendable {
    public static let maxBatchSize = AldersonGuardrailInputCore.maxBatchSize

    public static func plan(
        _ items: [AldersonBatchItem],
        maxBatchSize: Int? = AldersonBatchPlanCore.maxBatchSize
    ) throws(BasaltError) -> AldersonBatchPlan {
        let grouped = try validateAndGroup(items, maxBatchSize: maxBatchSize)
        let sortedEntityIds = grouped.keys.sorted()
        var groups: [AldersonEntityBatchGroup] = []
        var executionOrder: [Int] = []
        groups.reserveCapacity(sortedEntityIds.count)
        executionOrder.reserveCapacity(items.count)
        for entityId in sortedEntityIds {
            guard let entityItems = grouped[entityId] else { continue }
            let ordered = entityItems.sorted { lhs, rhs in
                lhs.timestamp != rhs.timestamp
                    ? lhs.timestamp < rhs.timestamp
                    : lhs.originalIndex < rhs.originalIndex
            }
            let indices = ordered.map(\.originalIndex)
            groups.append(AldersonEntityBatchGroup(entityId: entityId, indices: indices))
            executionOrder.append(contentsOf: indices)
        }
        return AldersonBatchPlan(groups: groups, executionOrder: executionOrder)
    }

    private static func validateAndGroup(
        _ items: [AldersonBatchItem],
        maxBatchSize: Int?
    ) throws(BasaltError) -> [String: [AldersonBatchItem]] {
        guard !items.isEmpty else {
            throw .invalidRequestStructure(details: "alderson batch requires at least 1 event")
        }
        if let limit = maxBatchSize, items.count > limit {
            throw .invalidRequestStructure(
                details: "alderson batch size \(items.count) exceeds maximum \(limit)"
            )
        }
        var grouped: [String: [AldersonBatchItem]] = [:]
        var seenIndices: Set<Int> = []
        seenIndices.reserveCapacity(items.count)
        for item in items {
            guard item.originalIndex >= 0, item.originalIndex < items.count,
                  seenIndices.insert(item.originalIndex).inserted else {
                throw .invalidRequestStructure(
                    details: "alderson batch item has invalid or duplicate originalIndex \(item.originalIndex)"
                )
            }
            guard !item.entityId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw .invalidRequestStructure(details: "alderson batch item requires non-empty entity_id")
            }
            guard item.timestamp.isFinite, item.timestamp >= 0.0 else {
                throw .invalidRequestStructure(
                    details: "alderson batch item \(item.originalIndex) has non-finite or negative timestamp"
                )
            }
            grouped[item.entityId, default: []].append(item)
        }
        return grouped
    }
}
