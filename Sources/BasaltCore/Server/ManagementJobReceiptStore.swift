import Darwin
import Foundation

extension ManagementIPCRequest {
    public static let maxPayloadBytes = 65_536
    private static let allowedTopLevelKeys: Set<String> = ["schema_version", "action", "profile", "params"]

    public static func parseStrict(data: Data) throws(ManagementIPCError) -> ManagementIPCRequest {
        guard data.count <= maxPayloadBytes else {
            throw .payloadTooLarge(data.count)
        }
        var parser = StrictJSONScanner(bytes: Array(data))
        let rootValue = try parser.parseDocument()
        guard case .object(let root) = rootValue else {
            throw .invalidJSON("root must be a JSON object")
        }
        for key in root.keys where !allowedTopLevelKeys.contains(key) {
            throw .unknownField(key)
        }
        guard case .int(1) = root["schema_version"] else {
            throw .invalidSchemaVersion
        }
        guard case .string(let rawAction) = root["action"],
              let action = ManagementActionKind(rawValue: rawAction) else {
            let name = root["action"]?.stringValue ?? ""
            throw .unsupportedAction(name)
        }
        let profile = root["profile"]?.stringValue
        if root["profile"] != nil, root["profile"] != .null, profile == nil {
            throw .invalidJSON("profile must be a string or null")
        }
        let params: [String: ManagementJSONValue]
        if let rawParams = root["params"] {
            guard case .object(let obj) = rawParams else {
                throw .invalidJSON("params must be an object")
            }
            params = obj
        } else {
            params = [:]
        }
        return ManagementIPCRequest(schemaVersion: 1, action: action, profile: profile, params: params)
    }

    public func preconditions() -> ManagementPreconditions {
        ManagementPreconditions(
            ifProfileRevision: params["if_profile_revision"]?.stringValue,
            ifSourceSHA256: params["if_source_sha256"]?.stringValue,
            ifOwnerID: params["if_owner_id"]?.stringValue,
            ifInstanceID: params["if_instance_id"]?.stringValue
        )
    }
}

struct StrictJSONScanner {
    let bytes: [UInt8]
    var index = 0
    var auditInput = false
    var pinnedDigestKeys: Set<String> = []

    mutating func parseDocument() throws(ManagementIPCError) -> ManagementJSONValue {
        skipWhitespace()
        let value = try parseValue()
        skipWhitespace()
        guard index == bytes.count else {
            throw .invalidJSON("trailing bytes after JSON document")
        }
        return value
    }

    private mutating func skipWhitespace() {
        while index < bytes.count {
            switch bytes[index] {
            case 0x20, 0x09, 0x0A, 0x0D:
                index += 1
            default:
                return
            }
        }
    }

    private mutating func parseValue(allowPinnedDigest: Bool = false) throws(ManagementIPCError) -> ManagementJSONValue {
        skipWhitespace()
        guard index < bytes.count else { throw .invalidJSON("unexpected end of input") }
        switch bytes[index] {
        case 0x7B: return try parseObject()
        case 0x5B: return try parseArray()
        case 0x22: return .string(try parseString(allowPinnedDigest: allowPinnedDigest))
        case 0x74: return try parseLiteral("true", .bool(true))
        case 0x66: return try parseLiteral("false", .bool(false))
        case 0x6E: return try parseLiteral("null", .null)
        default: return try parseNumber()
        }
    }

    private mutating func parseObject() throws(ManagementIPCError) -> ManagementJSONValue {
        index += 1
        skipWhitespace()
        var out: [String: ManagementJSONValue] = [:]
        if index < bytes.count, bytes[index] == 0x7D {
            index += 1
            return .object(out)
        }
        while true {
            skipWhitespace()
            guard index < bytes.count, bytes[index] == 0x22 else {
                throw .invalidJSON("expected object key string")
            }
            let key = try parseString(allowPinnedDigest: false)
            if out[key] != nil { throw .duplicateKey(key) }
            skipWhitespace()
            guard index < bytes.count, bytes[index] == 0x3A else {
                throw .invalidJSON("expected ':' after object key")
            }
            index += 1
            out[key] = try parseValue(allowPinnedDigest: pinnedDigestKeys.contains(key))
            skipWhitespace()
            guard index < bytes.count else { throw .invalidJSON("unterminated object") }
            if bytes[index] == 0x2C {
                index += 1
                continue
            }
            if bytes[index] == 0x7D {
                index += 1
                return .object(out)
            }
            throw .invalidJSON("expected ',' or '}' in object")
        }
    }

    private mutating func parseArray() throws(ManagementIPCError) -> ManagementJSONValue {
        index += 1
        skipWhitespace()
        var out: [ManagementJSONValue] = []
        if index < bytes.count, bytes[index] == 0x5D {
            index += 1
            return .array(out)
        }
        while true {
            out.append(try parseValue())
            skipWhitespace()
            guard index < bytes.count else { throw .invalidJSON("unterminated array") }
            if bytes[index] == 0x2C {
                index += 1
                continue
            }
            if bytes[index] == 0x5D {
                index += 1
                return .array(out)
            }
            throw .invalidJSON("expected ',' or ']' in array")
        }
    }

    private mutating func parseString(allowPinnedDigest: Bool) throws(ManagementIPCError) -> String {
        let start = index
        index += 1
        while index < bytes.count {
            let byte = bytes[index]
            index += 1
            if byte == 0x22 {
                let slice = Data(bytes[start ..< index])
                if let str = try? JSONDecoder().decode(String.self, from: slice) {
                    if auditInput, !validAuditLabel(str, allowPinnedDigest: allowPinnedDigest) {
                        throw .invalidJSON("invalid audit label")
                    }
                    return str
                }
                throw .invalidJSON("invalid UTF-8 or escape sequence in string")
            }
            if byte == 0x5C {
                guard index < bytes.count else { throw .invalidJSON("dangling escape in string") }
                index += 1
            } else if byte < 0x20 {
                throw .invalidJSON("unescaped control character in string")
            }
        }
        throw .invalidJSON("unterminated string")
    }

    private func validAuditLabel(_ label: String, allowPinnedDigest: Bool) -> Bool {
        if (1...96).contains(label.utf8.count),
           label.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || "-_.@".contains($0)) }) {
            return true
        }
        return allowPinnedDigest && validPinnedDigestLabel(label)
    }

    private func validPinnedDigestLabel(_ label: String) -> Bool {
        guard (73...232).contains(label.utf8.count) else { return false }
        let parts = label.split(separator: "@", omittingEmptySubsequences: false)
        guard parts.count == 2 else { return false }
        let name = parts[0]
        guard (1...96).contains(name.utf8.count),
              name.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber || "-_.".contains($0)) })
        else { return false }
        let lowered = parts[1].lowercased()
        if lowered.hasPrefix("sha256:") || lowered.hasPrefix("sha256-") {
            let digest = lowered.dropFirst(7)
            return digest.count == 64 && digest.allSatisfy { $0.isASCII && $0.isHexDigit }
        }
        if lowered.hasPrefix("sha512:") || lowered.hasPrefix("sha512-") {
            let digest = lowered.dropFirst(7)
            return digest.count == 128 && digest.allSatisfy { $0.isASCII && $0.isHexDigit }
        }
        return false
    }

    private mutating func parseLiteral(_ literal: StaticString, _ value: ManagementJSONValue) throws(ManagementIPCError) -> ManagementJSONValue {
        let expected = Array(UnsafeBufferPointer(start: literal.utf8Start, count: literal.utf8CodeUnitCount))
        guard index + expected.count <= bytes.count,
              Array(bytes[index ..< index + expected.count]) == expected else {
            throw .invalidJSON("invalid literal token")
        }
        index += expected.count
        return value
    }

    private mutating func parseNumber() throws(ManagementIPCError) -> ManagementJSONValue {
        let start = index
        while index < bytes.count {
            let b = bytes[index]
            if (b >= 0x30 && b <= 0x39) || b == 0x2D || b == 0x2B || b == 0x2E || b == 0x65 || b == 0x45 {
                index += 1
            } else {
                break
            }
        }
        guard index > start else { throw .invalidJSON("unexpected character in JSON") }
        if auditInput, (try? JSONDecoder().decode(Double.self, from: Data(bytes[start ..< index]))) == nil {
            throw .invalidJSON("invalid numeric syntax")
        }
        let raw = String(decoding: bytes[start ..< index], as: UTF8.self)
        if !raw.contains("."), !raw.contains("e"), !raw.contains("E") {
            if let i = Int64(raw) { return .int(i) }
            if auditInput { throw .invalidJSON("integer outside supported range") }
        }
        guard let d = Double(raw), d.isFinite else {
            throw .invalidJSON("non-finite or malformed number '\(raw)'")
        }
        return .double(d)
    }
}

public enum ManagementJobStatus: String, Codable, Sendable, Equatable {
    case running
    case succeeded
    case failed
    case cancelled
    case completionUnknown = "completion_unknown"
}

public struct ManagementJobReceipt: Codable, Sendable, Equatable {
    public let jobID: String
    public let action: String
    public let profile: String
    public let targetPath: String
    public var status: ManagementJobStatus
    public let createdAtEpoch: Double
    public var updatedAtEpoch: Double
    public var hasFinalReport: Bool
    public var preconditions: ManagementPreconditions

    public init(
        jobID: String,
        action: String,
        profile: String,
        targetPath: String,
        preconditions: ManagementPreconditions,
        nowEpoch: Double
    ) {
        self.jobID = jobID
        self.action = action
        self.profile = profile
        self.targetPath = targetPath
        self.status = .running
        self.createdAtEpoch = nowEpoch
        self.updatedAtEpoch = nowEpoch
        self.hasFinalReport = false
        self.preconditions = preconditions
    }

    public func reconciled(
        leaseActive: Bool,
        nowEpoch: Double,
        launchGraceSeconds: Double = 5.0
    ) -> ManagementJobReceipt {
        var copy = self
        guard copy.status == .running else { return copy }
        if copy.hasFinalReport {
            copy.status = .succeeded
            copy.updatedAtEpoch = nowEpoch
            return copy
        }
        if !leaseActive && (nowEpoch - copy.createdAtEpoch) > launchGraceSeconds {
            copy.status = .completionUnknown
            copy.updatedAtEpoch = nowEpoch
        }
        return copy
    }
}

public actor ManagementJobReceiptStore {
    private let rootDirectory: URL
    private var usedPlanTokens: Set<String> = []
    private var activePlans: [String: ManagementOwnerIdentity] = [:]

    public init(rootDirectory: URL) {
        self.rootDirectory = rootDirectory
    }

    public func issuePlanToken(identity: ManagementOwnerIdentity) -> String {
        let token = UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        activePlans[token] = identity
        return token
    }

    public func consumePlanToken(
        _ token: String,
        currentIdentity: ManagementOwnerIdentity,
        preconditions: ManagementPreconditions
    ) throws(ManagementIPCError) {
        guard !usedPlanTokens.contains(token), let planned = activePlans.removeValue(forKey: token) else {
            throw .planTokenInvalidOrUsed
        }
        usedPlanTokens.insert(token)
        try planned.verify(preconditions)
        try currentIdentity.verify(preconditions)
    }

    public func writeReceipt(_ receipt: ManagementJobReceipt) throws {
        try FileManager.default.createDirectory(
            at: rootDirectory,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        let url = receiptURL(jobID: receipt.jobID)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(receipt)
        try ServerConfig.writeOwnerOnly(data, to: url)
    }

    public func readReceipt(
        jobID: String,
        leaseActive: Bool,
        nowEpoch: Double = Date().timeIntervalSince1970
    ) throws -> ManagementJobReceipt? {
        let url = receiptURL(jobID: jobID)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let data = try Data(contentsOf: url)
        let decoded = try JSONDecoder().decode(ManagementJobReceipt.self, from: data)
        return decoded.reconciled(leaseActive: leaseActive, nowEpoch: nowEpoch)
    }

    private func receiptURL(jobID: String) -> URL {
        let safe = jobID.filter { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-" || $0 == "_") }
        return rootDirectory.appendingPathComponent("\(safe).job.json")
    }
}
