import CryptoKit
import Foundation

public struct DeterminismMode: Sendable, Codable, Equatable {
    public var enabled: Bool
    public var emitStateHash: Bool
    public var logitsDumpPath: String?
    public var fixedSpeculativeDepth: Int
    public var fixedSpeculativeWidth: Int

    public static let disabled = DeterminismMode(enabled: false)

    public init(
        enabled: Bool = false,
        emitStateHash: Bool = false,
        logitsDumpPath: String? = nil,
        fixedSpeculativeDepth: Int = 4,
        fixedSpeculativeWidth: Int = 1
    ) {
        self.enabled = enabled
        self.emitStateHash = emitStateHash
        self.logitsDumpPath = logitsDumpPath
        self.fixedSpeculativeDepth = max(1, min(6, fixedSpeculativeDepth))
        self.fixedSpeculativeWidth = max(1, min(4, fixedSpeculativeWidth))
    }

    public var freezeExpertSwaps: Bool { enabled }
    public var prefillCPUShare: Double { enabled ? 0.0 : 0.25 }
    public var pcieResidentFraction: Double? { enabled ? 1.0 : nil }
    public var disablePrefetchSteeredRouting: Bool { enabled }
    public var forceSingleOrderReduction: Bool { enabled }
    public var fixedSpeculativeWindow: Int? { enabled ? fixedSpeculativeDepth * fixedSpeculativeWidth : nil }

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> DeterminismMode {
        let enabled = env["BASALT_DETERMINISTIC"] == "1" || env["STRATA_DETERMINISTIC"] == "1"
        let stateHash = enabled && (env["BASALT_STATE_HASH"] == "1" || env["STRATA_STATE_HASH"] == "1")
        let dumpPath = env["BASALT_LOGITS_DUMP"] ?? env["STRATA_LOGITS_DUMP"]
        return DeterminismMode(
            enabled: enabled,
            emitStateHash: stateHash,
            logitsDumpPath: (dumpPath?.isEmpty == false) ? dumpPath : nil
        )
    }
}

public struct SessionStateDigest: Sendable, Codable, Equatable {
    public let kvDigestHex: String
    public let draftKVDigestHex: String
    public let logitsDigestHex: String
    public let combinedHex: String
    public let stepIndex: Int

    public static func compute(
        stepIndex: Int,
        kvBytes: [Data],
        draftKVBytes: [Data],
        logitsFloats: [Float]
    ) -> SessionStateDigest {
        let kvHex = sha256Hex(chunks: kvBytes)
        let draftHex = sha256Hex(chunks: draftKVBytes)
        var logitsHash = SHA256()
        for value in logitsFloats {
            var bits = value.bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { logitsHash.update(bufferPointer: $0) }
        }
        let logitsHex = logitsHash.finalize().map { String(format: "%02x", $0) }.joined()
        var combined = SHA256()
        combined.update(data: Data("step:\(stepIndex)|kv:\(kvHex)|draft:\(draftHex)|logits:\(logitsHex)".utf8))
        let combinedHex = combined.finalize().map { String(format: "%02x", $0) }.joined()
        return SessionStateDigest(
            kvDigestHex: kvHex,
            draftKVDigestHex: draftHex,
            logitsDigestHex: logitsHex,
            combinedHex: combinedHex,
            stepIndex: stepIndex
        )
    }

    private static func sha256Hex(chunks: [Data]) -> String {
        var hasher = SHA256()
        for chunk in chunks {
            var count = UInt64(chunk.count).littleEndian
            withUnsafeBytes(of: &count) { hasher.update(bufferPointer: $0) }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
