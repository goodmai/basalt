import Foundation

public struct FWEMEvictionPlan: Sendable, Equatable {
    public let evictedChunks: [Range<Int>]
    public let retainedWindow: Range<Int>

    public var evictedTokenCount: Int {
        evictedChunks.reduce(0) { $0 + $1.count }
    }

    public var hasEvictions: Bool {
        !evictedChunks.isEmpty
    }
}

public enum FWEMEvictionPlanner {
    public static func plan(
        tokenCount: Int,
        activeWindow: Int,
        evictChunkSize: Int
    ) -> FWEMEvictionPlan {
        let clampedCount = max(0, tokenCount)
        let window = max(1, activeWindow)
        let chunk = max(1, evictChunkSize)
        guard clampedCount > window else {
            return FWEMEvictionPlan(evictedChunks: [], retainedWindow: 0 ..< clampedCount)
        }
        let overflowCount = clampedCount - window
        let chunkCount = 1 + (overflowCount - 1) / chunk
        var chunks: [Range<Int>] = []
        chunks.reserveCapacity(min(chunkCount, 4096))
        var cursor = 0
        while cursor < overflowCount {
            let step = min(chunk, overflowCount - cursor)
            let end = cursor + step
            chunks.append(cursor ..< end)
            cursor = end
        }
        return FWEMEvictionPlan(evictedChunks: chunks, retainedWindow: overflowCount ..< clampedCount)
    }
}

public struct FWEMChunkFingerprint: Sendable, Equatable {
    public let tokenCount: Int
    public let hash: UInt64

    public static func compute(tokens: ArraySlice<Int>) -> FWEMChunkFingerprint {
        var h: UInt64 = 14_695_981_039_346_656_037
        for token in tokens {
            h ^= UInt64(bitPattern: Int64(token))
            h &*= 1_099_511_628_211
        }
        return FWEMChunkFingerprint(tokenCount: tokens.count, hash: h)
    }
}

public struct FWEMSessionIsolationInput: Sendable, Equatable {
    public var persistSessions: Bool
    public var allowStore: Bool
    public var isServiceRequest: Bool
    public var cacheKey: String?
    public var sessionId: String?
    public var budgetKey: String?

    public init(
        persistSessions: Bool,
        allowStore: Bool,
        isServiceRequest: Bool,
        cacheKey: String?,
        sessionId: String?,
        budgetKey: String?
    ) {
        self.persistSessions = persistSessions
        self.allowStore = allowStore
        self.isServiceRequest = isServiceRequest
        self.cacheKey = cacheKey
        self.sessionId = sessionId
        self.budgetKey = budgetKey
    }
}

public enum FWEMSessionKey {
    public static func resolve(_ input: FWEMSessionIsolationInput) -> String? {
        guard input.persistSessions, input.allowStore, !input.isServiceRequest else { return nil }
        guard let cacheKey = normalized(input.cacheKey), !cacheKey.isEmpty else { return nil }
        guard let principal = normalized(input.budgetKey) else { return nil }
        guard let sessionId = normalized(input.sessionId) else { return nil }
        return "p\(principal.utf8.count):\(principal)|s\(sessionId.utf8.count):\(sessionId)"
    }

    private static func normalized(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}

public enum FWEMGateAction: Sendable, Equatable {
    case emitTextToken
    case readMemoryToken
}

public struct FWEMReadGateState: Sendable, Equatable {
    public let maxConsecutiveReads: Int
    public let maxAnswerReads: Int
    public let gateThreshold: Float
    public private(set) var consecutiveReads: Int = 0
    public private(set) var totalReads: Int = 0
    public private(set) var totalDecisions: Int = 0

    public init(
        maxConsecutiveReads: Int,
        maxAnswerReads: Int,
        gateThreshold: Float = 0.0
    ) {
        self.maxConsecutiveReads = max(0, maxConsecutiveReads)
        self.maxAnswerReads = max(0, maxAnswerReads)
        self.gateThreshold = gateThreshold.isFinite ? gateThreshold : .greatestFiniteMagnitude
    }

    public mutating func step(gateLogit: Float) -> FWEMGateAction {
        totalDecisions += 1
        let canRead = consecutiveReads < maxConsecutiveReads && totalReads < maxAnswerReads
        if canRead && gateLogit.isFinite && gateLogit >= gateThreshold {
            consecutiveReads += 1
            totalReads += 1
            return .readMemoryToken
        }
        consecutiveReads = 0
        return .emitTextToken
    }

    public var gateOpenRate: Double {
        guard totalDecisions > 0 else { return 0 }
        return Double(totalReads) / Double(totalDecisions)
    }
}

public struct FWEMTelemetrySnapshot: Codable, Sendable, Equatable {
    public var activeSessions: Int = 0
    public var totalWrites: Int = 0
    public var totalReads: Int = 0
    public var totalEvictedTokens: Int = 0
    public var memoryBytes: Int = 0
    public var lastGateOpenRate: Double = 0
    public var maxWeightFrobeniusNorm: Double = 0
    public var allWeightsFinite: Bool = true

    public init() {}
}
