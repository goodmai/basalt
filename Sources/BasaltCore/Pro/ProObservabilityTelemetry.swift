import Foundation

public struct TrustedPrincipal: Sendable, Codable, Equatable, Hashable {
    public let principalID: String
    public let serverSessionID: String
    public let isActive: Bool

    public init(principalID: String, serverSessionID: String, isActive: Bool) {
        self.principalID = principalID
        self.serverSessionID = serverSessionID
        self.isActive = isActive
    }

    public var scopedSessionID: String { "\(principalID)::\(serverSessionID)" }
}

public actor ProPrincipalRegistry {
    private var principals: [String: TrustedPrincipal] = [:]
    private var watchers: [String: [UUID: AsyncStream<Void>.Continuation]] = [:]
    private var watcherWaiters: [String: [CheckedContinuation<Void, Never>]] = [:]

    public init(principals: [TrustedPrincipal] = []) {
        for principal in principals {
            self.principals[principal.principalID] = principal
        }
    }

    public func register(_ principal: TrustedPrincipal) {
        let wasActive = principals[principal.principalID]?.isActive ?? true
        principals[principal.principalID] = principal
        if wasActive && !principal.isActive {
            notifyRevoked(principal.principalID)
        }
    }

    public func principal(for principalID: String) -> TrustedPrincipal? {
        principals[principalID]
    }

    public func isActive(_ principalID: String) -> Bool {
        principals[principalID]?.isActive == true
    }

    public func revoke(_ principalID: String) {
        if let existing = principals[principalID] {
            principals[principalID] = TrustedPrincipal(
                principalID: existing.principalID,
                serverSessionID: existing.serverSessionID,
                isActive: false
            )
        }
        notifyRevoked(principalID)
    }

    public func subscribeRevocation(principalID: String) -> (id: UUID, stream: AsyncStream<Void>) {
        let id = UUID()
        let (stream, continuation) = AsyncStream<Void>.makeStream(bufferingPolicy: .bufferingNewest(1))
        if principals[principalID]?.isActive != true {
            continuation.yield(())
            continuation.finish()
            return (id, stream)
        }
        watchers[principalID, default: [:]][id] = continuation
        if let waiters = watcherWaiters.removeValue(forKey: principalID) {
            for waiter in waiters { waiter.resume() }
        }
        return (id, stream)
    }

    package func waitForWatcher(principalID: String) async {
        if watchers[principalID]?.isEmpty == false || principals[principalID]?.isActive != true {
            return
        }
        await withCheckedContinuation { continuation in
            watcherWaiters[principalID, default: []].append(continuation)
        }
    }

    public func unsubscribeRevocation(principalID: String, id: UUID) {
        let removed = watchers[principalID]?.removeValue(forKey: id)
        if watchers[principalID]?.isEmpty == true {
            watchers.removeValue(forKey: principalID)
        }
        removed?.finish()
    }

    private func notifyRevoked(_ principalID: String) {
        guard let active = watchers.removeValue(forKey: principalID) else { return }
        for continuation in active.values {
            continuation.yield(())
            continuation.finish()
        }
    }
}

public enum ObservabilityCounterCategory: String, CaseIterable, Codable, Sendable, Equatable {
    case roofline
    case memoryTraffic = "memory_traffic"
    case expertRouting = "expert_routing"
    case prefixCache = "prefix_cache"
    case speculativeDecoding = "speculative_decoding"
    case streaming
}

public struct ObservabilityCounterValue: Sendable, Codable, Equatable {
    public let value: Double?
    public let available: Bool
    public let unavailableReason: String?

    public init(value: Double?, available: Bool, unavailableReason: String? = nil) {
        if available, let value, value.isFinite {
            self.value = value
            self.available = true
            self.unavailableReason = nil
        } else {
            self.value = nil
            self.available = false
            self.unavailableReason = unavailableReason ?? "counter_unavailable"
        }
    }
}

public struct ObservabilityCounter: Identifiable, Sendable, Codable, Equatable {
    public let id: String
    public let category: ObservabilityCounterCategory
    public let labelKey: String
    public let value: Double?
    public let unit: String
    public let available: Bool
    public let unavailableReason: String?

    public init(
        id: String,
        category: ObservabilityCounterCategory,
        labelKey: String,
        unit: String,
        measurement: ObservabilityCounterValue
    ) {
        self.id = id
        self.category = category
        self.labelKey = labelKey
        self.unit = unit
        self.value = measurement.value
        self.available = measurement.available
        self.unavailableReason = measurement.unavailableReason
    }

    public static func measured(
        id: String,
        category: ObservabilityCounterCategory,
        labelKey: String,
        value: Double,
        unit: String
    ) -> ObservabilityCounter {
        ObservabilityCounter(
            id: id,
            category: category,
            labelKey: labelKey,
            unit: unit,
            measurement: ObservabilityCounterValue(value: value, available: true)
        )
    }

    public static func unavailable(
        id: String,
        category: ObservabilityCounterCategory,
        labelKey: String,
        unit: String,
        reason: String = "counter_unavailable"
    ) -> ObservabilityCounter {
        ObservabilityCounter(
            id: id,
            category: category,
            labelKey: labelKey,
            unit: unit,
            measurement: ObservabilityCounterValue(value: nil, available: false, unavailableReason: reason)
        )
    }
}

public enum ProObservabilityRedactor {
    private static let redactedTag = "[REDACTED]"
    private static let secretPrefixes = ["bearer ", "sk-", "vk:", "hf_", "ghp_", "gho_"]
    private static let secretFlags: Set<String> = [
        "--api-key", "--token", "--bearer", "--prompt", "--system-prompt", "--messages", "--secret", "--key"
    ]
    private static let pathFlags: Set<String> = [
        "--model", "--model-path", "--adapter", "--compose", "--config", "--input", "--output", "--file"
    ]

    public static func redactCLIMirror(_ raw: String) -> String {
        let tokens = raw.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        var out: [String] = []
        out.reserveCapacity(tokens.count)
        var redactNext = false
        for token in tokens {
            if redactNext {
                out.append(redactedTag)
                redactNext = false
                continue
            }
            if let redacted = redactFlagToken(token, nextRequiresRedaction: &redactNext) {
                out.append(redacted)
                continue
            }
            out.append(redactStandaloneValue(token))
        }
        return out.joined(separator: " ")
    }

    private static func redactFlagToken(_ token: String, nextRequiresRedaction: inout Bool) -> String? {
        let lower = token.lowercased()
        if secretFlags.contains(lower) || pathFlags.contains(lower) {
            nextRequiresRedaction = true
            return token
        }
        if let eq = token.firstIndex(of: "=") {
            let key = String(token[..<eq]).lowercased()
            let val = String(token[token.index(after: eq)...])
            if secretFlags.contains(key) || pathFlags.contains(key) || isSecretKey(key) || looksLikeLocalPath(val) {
                return "\(token[..<eq])=\(redactedTag)"
            }
        }
        return nil
    }

    private static func redactStandaloneValue(_ token: String) -> String {
        let stripped = token.trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
        let lower = stripped.lowercased()
        if secretPrefixes.contains(where: { lower.hasPrefix($0) }) || looksLikeLocalPath(stripped) {
            return redactedTag
        }
        return token
    }

    private static func isSecretKey(_ key: String) -> Bool {
        key.contains("token") || key.contains("key") || key.contains("secret")
            || key.contains("password") || key.contains("prompt") || key.contains("auth")
    }

    private static func looksLikeLocalPath(_ value: String) -> Bool {
        let lower = value.lowercased()
        return value.hasPrefix("/") || value.hasPrefix("~/")
            || lower.hasPrefix("file:") || value.contains("/Users/") || value.contains("/private/")
    }
}

public struct ProObservabilityIdentity: Sendable, Codable, Equatable {
    public let principalID: String
    public let sessionID: String
    public let intervalID: UInt64
    public let intervalMs: Int
    public let timestampMs: Int64

    public init(
        principalID: String,
        sessionID: String,
        intervalID: UInt64,
        intervalMs: Int,
        timestampMs: Int64
    ) {
        self.principalID = principalID
        self.sessionID = sessionID
        self.intervalID = intervalID
        self.intervalMs = max(1, intervalMs)
        self.timestampMs = timestampMs
    }
}

public struct ProObservabilityModelState: Sendable, Codable, Equatable {
    public let modelID: String
    public let modelLoaded: Bool
    public let modelGeneration: UInt64
    public let baseWeightRevision: String
    public let currentOverlayID: UInt64?
    public let activeOverlays: [SurgeryOverlayEntry]

    public init(
        modelID: String,
        modelLoaded: Bool,
        modelGeneration: UInt64,
        baseWeightRevision: String,
        currentOverlayID: UInt64?,
        activeOverlays: [SurgeryOverlayEntry]
    ) {
        self.modelID = modelID
        self.modelLoaded = modelLoaded
        self.modelGeneration = modelGeneration
        self.baseWeightRevision = baseWeightRevision
        self.currentOverlayID = currentOverlayID
        self.activeOverlays = activeOverlays
    }
}

public struct ProObservabilityCapabilities: Sendable, Codable, Equatable {
    public let redactedCLIMirror: String
    public let researchToolsEnabled: Bool
    public let surgeryAvailable: Bool

    public init(redactedCLIMirror: String, researchToolsEnabled: Bool, surgeryAvailable: Bool) {
        self.redactedCLIMirror = ProObservabilityRedactor.redactCLIMirror(redactedCLIMirror)
        self.researchToolsEnabled = researchToolsEnabled
        self.surgeryAvailable = surgeryAvailable
    }
}

public struct ProObservabilitySnapshot: Sendable, Codable, Equatable {
    public let principalID: String
    public let sessionID: String
    public let intervalID: UInt64
    public let intervalMs: Int
    public let timestampMs: Int64
    public let modelID: String
    public let modelLoaded: Bool
    public let modelGeneration: UInt64
    public let baseWeightRevision: String
    public let currentOverlayID: UInt64?
    public let activeOverlays: [SurgeryOverlayEntry]
    public let counters: [ObservabilityCounter]
    public let routingFeed: TokenRoutingRibbonFeed
    public let redactedCLIMirror: String
    public let researchToolsEnabled: Bool
    public let surgeryAvailable: Bool

    public init(
        identity: ProObservabilityIdentity,
        model: ProObservabilityModelState,
        counters: [ObservabilityCounter],
        routingFeed: TokenRoutingRibbonFeed,
        capabilities: ProObservabilityCapabilities
    ) {
        self.principalID = identity.principalID
        self.sessionID = identity.sessionID
        self.intervalID = identity.intervalID
        self.intervalMs = identity.intervalMs
        self.timestampMs = identity.timestampMs
        self.modelID = model.modelID
        self.modelLoaded = model.modelLoaded
        self.modelGeneration = model.modelGeneration
        self.baseWeightRevision = model.baseWeightRevision
        self.currentOverlayID = model.currentOverlayID
        self.activeOverlays = model.activeOverlays
        self.counters = counters
        self.routingFeed = routingFeed
        self.redactedCLIMirror = capabilities.redactedCLIMirror
        self.researchToolsEnabled = capabilities.researchToolsEnabled
        self.surgeryAvailable = capabilities.surgeryAvailable
    }

    public var partitionKey: RibbonPartitionKey {
        RibbonPartitionKey(
            principalID: principalID,
            sessionID: sessionID,
            modelID: modelID,
            modelGeneration: modelGeneration
        )
    }
}

public enum ProObservabilityStreamEvent: Sendable, Codable, Equatable {
    case snapshot(ProObservabilitySnapshot)
    case routing(TokenRoutingRibbonFeed)
    case surgeryStatus(SurgeryReconciledStatus)

    public var eventName: String {
        switch self {
        case .snapshot: "snapshot"
        case .routing: "routing"
        case .surgeryStatus: "surgery_status"
        }
    }
}
