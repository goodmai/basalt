import CryptoKit
import Foundation

public struct ManagementPreconditions: Codable, Sendable, Equatable {
    public var ifProfileRevision: String?
    public var ifSourceSHA256: String?
    public var ifOwnerID: String?
    public var ifInstanceID: String?

    enum CodingKeys: String, CodingKey {
        case ifProfileRevision = "if_profile_revision"
        case ifSourceSHA256 = "if_source_sha256"
        case ifOwnerID = "if_owner_id"
        case ifInstanceID = "if_instance_id"
    }

    public init(
        ifProfileRevision: String? = nil,
        ifSourceSHA256: String? = nil,
        ifOwnerID: String? = nil,
        ifInstanceID: String? = nil
    ) {
        self.ifProfileRevision = ifProfileRevision
        self.ifSourceSHA256 = ifSourceSHA256
        self.ifOwnerID = ifOwnerID
        self.ifInstanceID = ifInstanceID
    }

    public static func isHex(_ value: String, length: Int) -> Bool {
        value.count == length && value.unicodeScalars.allSatisfy {
            ($0 >= "0" && $0 <= "9") || ($0 >= "a" && $0 <= "f")
        }
    }
}

public enum ManagementIPCError: Error, Sendable, Equatable, CustomStringConvertible {
    case payloadTooLarge(Int)
    case invalidJSON(String)
    case duplicateKey(String)
    case unknownField(String)
    case invalidSchemaVersion
    case unsupportedAction(String)
    case invalidPrecondition(String)
    case stalePrecondition(String)
    case planTokenInvalidOrUsed

    public var exitCode: Int32 {
        switch self {
        case .payloadTooLarge, .invalidJSON, .duplicateKey, .unknownField, .invalidSchemaVersion, .unsupportedAction, .invalidPrecondition:
            return 2
        case .stalePrecondition, .planTokenInvalidOrUsed:
            return 3
        }
    }

    public var description: String {
        switch self {
        case .payloadTooLarge(let n): return "IPC payload \(n) bytes exceeds 65536 byte cap"
        case .invalidJSON(let d): return "Invalid JSON: \(d)"
        case .duplicateKey(let k): return "Duplicate JSON key '\(k)'"
        case .unknownField(let k): return "Unknown JSON field '\(k)'"
        case .invalidSchemaVersion: return "schema_version must be integer 1"
        case .unsupportedAction(let a): return "Unsupported management action '\(a)'"
        case .invalidPrecondition(let d): return "Invalid precondition: \(d)"
        case .stalePrecondition(let code): return code
        case .planTokenInvalidOrUsed: return "Plan token is missing, expired, or already consumed"
        }
    }
}

public enum ManagementActionKind: String, Codable, Sendable, CaseIterable {
    case runtimeStatus = "runtime.status"
    case runtimeStartPlan = "runtime.start.plan"
    case runtimeStart = "runtime.start"
    case runtimeRestartPlan = "runtime.restart.plan"
    case runtimeRestart = "runtime.restart"
    case runtimeVerifyPlan = "runtime.verify.plan"
    case runtimeVerify = "runtime.verify"
    case runtimeStopPlan = "runtime.stop.plan"
    case runtimeStop = "runtime.stop"
    case profileInspect = "profile.inspect"
    case profileChangePlan = "profile.change.plan"
    case profileChange = "profile.change"
    case benchRunPlan = "bench.run.plan"
    case benchJobCreate = "bench.job.create"
    case benchJob = "bench.job"
    case benchRun = "bench.run"
    case calibrationPlan = "calibration.plan"
    case calibrationJobCreate = "calibration.job.create"
    case calibrationJob = "calibration.job"
    case calibrationMeasure = "calibration.measure"

    public var isMutating: Bool {
        switch self {
        case .runtimeStart, .runtimeRestart, .runtimeVerify, .runtimeStop,
             .profileChange, .benchJobCreate, .benchRun, .calibrationJobCreate, .calibrationMeasure:
            return true
        default:
            return false
        }
    }
}

public struct ManagementIPCRequest: Sendable, Equatable {
    public let schemaVersion: Int
    public let action: ManagementActionKind
    public let profile: String?
    public let params: [String: ManagementJSONValue]
}

public enum ManagementJSONValue: Sendable, Equatable {
    case null
    case bool(Bool)
    case int(Int64)
    case double(Double)
    case string(String)
    case array([ManagementJSONValue])
    case object([String: ManagementJSONValue])

    public var stringValue: String? {
        if case .string(let s) = self { return s }
        return nil
    }

    public var intValue: Int64? {
        if case .int(let n) = self { return n }
        return nil
    }

    public var doubleValue: Double? {
        switch self {
        case .int(let n): return Double(n)
        case .double(let d): return d
        default: return nil
        }
    }

    public var boolValue: Bool? {
        if case .bool(let b) = self { return b }
        return nil
    }
}

public struct ManagementOwnerIdentity: Sendable, Equatable {
    public var profileRevision: String
    public var sourceSHA256: String
    public var ownerID: String
    public var instanceID: String

    public init(
        profileRevision: String,
        sourceSHA256: String,
        ownerID: String,
        instanceID: String
    ) {
        self.profileRevision = profileRevision
        self.sourceSHA256 = sourceSHA256
        self.ownerID = ownerID
        self.instanceID = instanceID
    }

    public func verify(_ preconditions: ManagementPreconditions) throws(ManagementIPCError) {
        if let rev = preconditions.ifProfileRevision {
            guard ManagementPreconditions.isHex(rev, length: 16) else {
                throw .invalidPrecondition("if_profile_revision must be 16 lowercase hex chars")
            }
            guard rev == profileRevision else { throw .stalePrecondition("profile_revision_changed") }
        }
        if let sha = preconditions.ifSourceSHA256 {
            guard ManagementPreconditions.isHex(sha, length: 64) else {
                throw .invalidPrecondition("if_source_sha256 must be 64 lowercase hex chars")
            }
            guard sha == sourceSHA256 else { throw .stalePrecondition("source_sha256_changed") }
        }
        if let owner = preconditions.ifOwnerID {
            guard ManagementPreconditions.isHex(owner, length: 32) else {
                throw .invalidPrecondition("if_owner_id must be 32 lowercase hex chars")
            }
            guard owner == ownerID else { throw .stalePrecondition("owner_changed") }
        }
        if let instance = preconditions.ifInstanceID {
            guard ManagementPreconditions.isHex(instance, length: 32) else {
                throw .invalidPrecondition("if_instance_id must be 32 lowercase hex chars")
            }
            guard instance == instanceID else { throw .stalePrecondition("instance_changed_after_restart_plan") }
        }
    }
}
