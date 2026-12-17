import CryptoKit
import Foundation

public struct SplitServeConfig: Codable, Sendable, Equatable {
    public var enabled: Bool
    public var prefillEndpoint: String?
    public var decodeEndpoint: String?
    public var minPromptTokens: Int
    public var sharedArena: Bool
    public var handoverDirectory: String

    public init(
        enabled: Bool = false,
        prefillEndpoint: String? = nil,
        decodeEndpoint: String? = nil,
        minPromptTokens: Int = 2048,
        sharedArena: Bool = true,
        handoverDirectory: String = "/dev/shm"
    ) {
        self.enabled = enabled
        self.prefillEndpoint = prefillEndpoint
        self.decodeEndpoint = decodeEndpoint
        self.minPromptTokens = max(1, minPromptTokens)
        self.sharedArena = sharedArena
        self.handoverDirectory = handoverDirectory.isEmpty ? "/dev/shm" : handoverDirectory
    }
}

public struct SessionHandoverFingerprint: Codable, Sendable, Equatable {
    public let modelSampleDigests: [String]
    public let engineVersion: String
    public let kvScheme: String
    public let maxContext: Int
    public let ropeSignature: String

    public init(
        modelSampleDigests: [String],
        engineVersion: String,
        kvScheme: String,
        maxContext: Int,
        ropeSignature: String
    ) {
        self.modelSampleDigests = modelSampleDigests
        self.engineVersion = engineVersion
        self.kvScheme = kvScheme
        self.maxContext = maxContext
        self.ropeSignature = ropeSignature
    }

    public static func sampleFileDigest(at url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let attrs = try FileManager.default.attributesOfItem(atPath: url.path)
        let size = (attrs[.size] as? NSNumber)?.int64Value ?? 0
        let sampleSize = 1_048_576
        var hasher = SHA256()
        var leSize = size.littleEndian
        withUnsafeBytes(of: &leSize) { hasher.update(bufferPointer: $0) }
        let head = try handle.read(upToCount: sampleSize) ?? Data()
        hasher.update(data: head)
        if size > Int64(sampleSize) {
            let tailOffset = UInt64(max(Int64(0), size - Int64(sampleSize)))
            try handle.seek(toOffset: tailOffset)
            let tail = try handle.read(upToCount: sampleSize) ?? Data()
            hasher.update(data: tail)
        }
        let hex = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        return "\(size):\(hex)"
    }

    public func isCompatible(with other: SessionHandoverFingerprint) -> Bool {
        self == other
    }
}

public struct SessionHandoverEnvelope: Codable, Sendable, Equatable {
    public let sessionId: String
    public let fingerprint: SessionHandoverFingerprint
    public let promptTokenCount: Int
    public let nextTokenId: Int32
    public let statePayload: Data
    public let createdAtEpoch: Double

    public init(
        sessionId: String,
        fingerprint: SessionHandoverFingerprint,
        promptTokenCount: Int,
        nextTokenId: Int32,
        statePayload: Data,
        createdAtEpoch: Double = Date().timeIntervalSince1970
    ) {
        self.sessionId = sessionId
        self.fingerprint = fingerprint
        self.promptTokenCount = promptTokenCount
        self.nextTokenId = nextTokenId
        self.statePayload = statePayload
        self.createdAtEpoch = createdAtEpoch
    }
}

public enum SplitServeRouteDecision: Sendable, Equatable {
    case inPlaceDecode(reason: String)
    case disaggregatedPrefillThenRestore(prefillEndpoint: String, uncachedTokens: Int)
}

public struct SplitServeMetrics: Codable, Sendable, Equatable {
    public var requests: Int = 0
    public var handovers: Int = 0
    public var fallbacks: Int = 0
    public var bytesMoved: Int64 = 0
    public var saveSeconds: Double = 0
    public var restoreSeconds: Double = 0

    public init() {}

    public mutating func recordHandover(bytes: Int64, saveS: Double, restoreS: Double) {
        requests += 1
        handovers += 1
        bytesMoved += max(0, bytes)
        saveSeconds += max(0, saveS)
        restoreSeconds += max(0, restoreS)
    }

    public mutating func recordFallback() {
        requests += 1
        fallbacks += 1
    }

    public mutating func recordInPlace() {
        requests += 1
    }
}

public enum SplitServePlanner {
    public static func decideRoute(
        config: SplitServeConfig,
        uncachedPromptTokens: Int
    ) -> SplitServeRouteDecision {
        guard config.enabled,
              let prefill = config.prefillEndpoint,
              !prefill.isEmpty else {
            return .inPlaceDecode(reason: "split_serve_disabled")
        }
        guard uncachedPromptTokens >= config.minPromptTokens else {
            return .inPlaceDecode(reason: "below_min_prompt_tokens")
        }
        return .disaggregatedPrefillThenRestore(
            prefillEndpoint: prefill,
            uncachedTokens: uncachedPromptTokens
        )
    }
}
