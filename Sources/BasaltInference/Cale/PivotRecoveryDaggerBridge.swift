import BasaltCore
import Darwin
import Foundation
import MLX

public struct PivotLossWeightConfig: Sendable, Codable, Equatable {
    public static let defaultPivotMultiplier: Double = PivotRecoveryDAggerCore.defaultPivotMultiplier
    public static let defaultRecoveryTurnMultiplier: Double = 2.0
    public static let `default` = PivotLossWeightConfig(
        uncheckedPivot: defaultPivotMultiplier,
        recoveryTurn: defaultRecoveryTurnMultiplier,
        normalizeMean: true
    )

    public let pivotMultiplier: Double
    public let recoveryTurnMultiplier: Double
    public let normalizeMean: Bool

    private init(uncheckedPivot: Double, recoveryTurn: Double, normalizeMean: Bool) {
        self.pivotMultiplier = uncheckedPivot
        self.recoveryTurnMultiplier = recoveryTurn
        self.normalizeMean = normalizeMean
    }

    public init(
        pivotMultiplier: Double = Self.defaultPivotMultiplier,
        recoveryTurnMultiplier: Double = Self.defaultRecoveryTurnMultiplier,
        normalizeMean: Bool = true
    ) throws(BasaltError) {
        let maxMul = PivotRecoveryDAggerCore.maxPivotMultiplier
        guard pivotMultiplier.isFinite, pivotMultiplier >= 1.0, pivotMultiplier <= maxMul else {
            throw .invalidRequestStructure(details: "cale-p1: pivotMultiplier must be finite and in 1...\(maxMul)")
        }
        guard recoveryTurnMultiplier.isFinite, recoveryTurnMultiplier >= 1.0, recoveryTurnMultiplier <= maxMul else {
            throw .invalidRequestStructure(details: "cale-p1: recoveryTurnMultiplier must be finite and in 1...\(maxMul)")
        }
        guard (pivotMultiplier * recoveryTurnMultiplier).isFinite else {
            throw .invalidRequestStructure(details: "cale-p1: combined pivot and recovery multiplier overflows")
        }
        self.pivotMultiplier = pivotMultiplier
        self.recoveryTurnMultiplier = recoveryTurnMultiplier
        self.normalizeMean = normalizeMean
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let pivot = try c.decodeIfPresent(Double.self, forKey: .pivotMultiplier) ?? Self.defaultPivotMultiplier
        let recovery = try c.decodeIfPresent(Double.self, forKey: .recoveryTurnMultiplier) ?? Self.defaultRecoveryTurnMultiplier
        let normalize = try c.decodeIfPresent(Bool.self, forKey: .normalizeMean) ?? true
        try self.init(pivotMultiplier: pivot, recoveryTurnMultiplier: recovery, normalizeMean: normalize)
    }

    enum CodingKeys: String, CodingKey {
        case pivotMultiplier = "pivot_multiplier"
        case recoveryTurnMultiplier = "recovery_turn_multiplier"
        case normalizeMean = "normalize_mean"
    }
}

public struct PivotRecoverySampleInput: Sendable, Codable, Equatable {
    public let sampleID: String
    public let prefixTokens: [Int]
    public let studentErrorTokens: [Int]
    public let teacherRecoveryTokens: [Int]
    public let tokenKinds: [PivotTokenKind]?

    public init(
        sampleID: String,
        prefixTokens: [Int],
        studentErrorTokens: [Int],
        teacherRecoveryTokens: [Int],
        tokenKinds: [PivotTokenKind]? = nil
    ) {
        self.sampleID = sampleID
        self.prefixTokens = prefixTokens
        self.studentErrorTokens = studentErrorTokens
        self.teacherRecoveryTokens = teacherRecoveryTokens
        self.tokenKinds = tokenKinds
    }

    enum CodingKeys: String, CodingKey {
        case sampleID = "sample_id"
        case prefixTokens = "prefix_tokens"
        case studentErrorTokens = "student_error_tokens"
        case teacherRecoveryTokens = "teacher_recovery_tokens"
        case tokenKinds = "token_kinds"
    }
}

public struct PhotonRecoveryProvenance: Sendable, Codable, Equatable {
    public let prefixLength: Int
    public let recoveryTailCount: Int
    public let traceHash: String
    public let prefixHash: String
    public let pivotMultiplier: Double
    public let recoveryTurnMultiplier: Double

    public init(
        prefixLength: Int,
        recoveryTailCount: Int,
        traceHash: String,
        prefixHash: String,
        pivotMultiplier: Double,
        recoveryTurnMultiplier: Double
    ) {
        self.prefixLength = prefixLength
        self.recoveryTailCount = recoveryTailCount
        self.traceHash = traceHash
        self.prefixHash = prefixHash
        self.pivotMultiplier = pivotMultiplier
        self.recoveryTurnMultiplier = recoveryTurnMultiplier
    }
}

public struct PhotonRecoveryJSONLRecord: Sendable, Codable, Equatable {
    public static let currentSchemaVersion = 1

    public let schemaVersion: Int
    public let sampleID: String
    public let inputIDs: [Int]
    public let tokenKinds: [PivotTokenKind]
    public let lossWeights: [Double]
    public let recoveryMask: [Bool]
    public let prefixLength: Int
    public let recoveryTailCount: Int
    public let traceHash: String
    public let prefixHash: String
    public let pivotMultiplier: Double
    public let recoveryTurnMultiplier: Double

    public init(
        sampleID: String,
        inputIDs: [Int],
        tokenKinds: [PivotTokenKind],
        lossWeights: [Double],
        recoveryMask: [Bool],
        provenance: PhotonRecoveryProvenance
    ) {
        self.schemaVersion = Self.currentSchemaVersion
        self.sampleID = sampleID
        self.inputIDs = inputIDs
        self.tokenKinds = tokenKinds
        self.lossWeights = lossWeights
        self.recoveryMask = recoveryMask
        self.prefixLength = provenance.prefixLength
        self.recoveryTailCount = provenance.recoveryTailCount
        self.traceHash = provenance.traceHash
        self.prefixHash = provenance.prefixHash
        self.pivotMultiplier = provenance.pivotMultiplier
        self.recoveryTurnMultiplier = provenance.recoveryTurnMultiplier
    }

    enum CodingKeys: String, CodingKey {
        case schemaVersion = "schema_version"
        case sampleID = "sample_id"
        case inputIDs = "input_ids"
        case tokenKinds = "token_kinds"
        case lossWeights = "loss_weights"
        case recoveryMask = "recovery_mask"
        case prefixLength = "prefix_length"
        case recoveryTailCount = "recovery_tail_count"
        case traceHash = "trace_hash"
        case prefixHash = "prefix_hash"
        case pivotMultiplier = "pivot_multiplier"
        case recoveryTurnMultiplier = "recovery_turn_multiplier"
    }
}

public struct PivotRecoveryRejectedSample: Sendable, Codable, Equatable {
    public let sampleID: String
    public let verdict: RecoveryTraceVerdict

    public init(sampleID: String, verdict: RecoveryTraceVerdict) {
        self.sampleID = sampleID
        self.verdict = verdict
    }

    enum CodingKeys: String, CodingKey {
        case sampleID = "sample_id"
        case verdict
    }
}

public struct PivotRecoveryBatchResult: Sendable, Codable, Equatable {
    public let accepted: [PhotonRecoveryJSONLRecord]
    public let rejected: [PivotRecoveryRejectedSample]

    public init(accepted: [PhotonRecoveryJSONLRecord], rejected: [PivotRecoveryRejectedSample]) {
        self.accepted = accepted
        self.rejected = rejected
    }
}

public enum PivotRecoveryDaggerBridge: Sendable {
    public static let defaultMaxJSONLBytes = 32 * 1024 * 1024

    public static func computeLossWeights(
        tokenKinds: [PivotTokenKind],
        recoveryMask: [Bool]? = nil,
        config: PivotLossWeightConfig = .default
    ) throws(BasaltError) -> [Double] {
        guard !tokenKinds.isEmpty else {
            throw .invalidRequestStructure(details: "cale-p1: tokenKinds must be non-empty")
        }
        if let recoveryMask, recoveryMask.count != tokenKinds.count {
            throw .invalidRequestStructure(
                details: "cale-p1: recoveryMask count \(recoveryMask.count) does not match tokenKinds count \(tokenKinds.count)"
            )
        }
        var weights = PivotRecoveryDAggerCore.computePivotWeights(
            tokenKinds: tokenKinds,
            pivotMultiplier: config.pivotMultiplier,
            normalizeMean: false
        )
        if let recoveryMask {
            for index in weights.indices where recoveryMask[index] {
                let scaled = weights[index] * config.recoveryTurnMultiplier
                guard scaled.isFinite, scaled > 0.0 else {
                    throw .invalidRequestStructure(details: "cale-p1: scaled recovery weight overflowed")
                }
                weights[index] = scaled
            }
        }
        if config.normalizeMean {
            var sum = 0.0
            for value in weights { sum += value }
            let mean = sum / Double(weights.count)
            guard mean.isFinite, mean > 0.0 else {
                throw .invalidRequestStructure(details: "cale-p1: non-finite mean weight during normalization")
            }
            for index in weights.indices {
                let normalized = weights[index] / mean
                guard normalized.isFinite, normalized > 0.0 else {
                    throw .invalidRequestStructure(details: "cale-p1: non-finite normalized token weight")
                }
                weights[index] = normalized
            }
        }
        return weights
    }

    public static func tokenWeightArray(
        tokenKinds: [PivotTokenKind],
        recoveryMask: [Bool]? = nil,
        config: PivotLossWeightConfig = .default
    ) throws(BasaltError) -> MLXArray {
        let weights = try computeLossWeights(tokenKinds: tokenKinds, recoveryMask: recoveryMask, config: config)
        var floatWeights: [Float] = []
        floatWeights.reserveCapacity(weights.count)
        for value in weights {
            let scalar = Float(value)
            guard scalar.isFinite, scalar > 0.0 else {
                throw .invalidRequestStructure(details: "cale-p1: FP32 token weight underflowed or overflowed")
            }
            floatWeights.append(scalar)
        }
        return MLXArray(floatWeights)
    }

    public static func weightedTokenLoss(
        perTokenLoss: MLXArray,
        tokenKinds: [PivotTokenKind],
        recoveryMask: [Bool]? = nil,
        config: PivotLossWeightConfig = .default
    ) throws(BasaltError) -> MLXArray {
        guard perTokenLoss.ndim == 1 || perTokenLoss.ndim == 2,
              perTokenLoss.size > 0,
              perTokenLoss.shape.allSatisfy({ $0 > 0 }) else {
            throw .invalidRequestStructure(details: "cale-p1: perTokenLoss must be non-empty rank 1 or 2")
        }
        guard perTokenLoss.dtype == .float16 || perTokenLoss.dtype == .bfloat16 || perTokenLoss.dtype == .float32 else {
            throw .invalidRequestStructure(details: "cale-p1: perTokenLoss dtype must be float16, bfloat16, or float32")
        }
        guard perTokenLoss.shape.last == tokenKinds.count else {
            throw .invalidRequestStructure(
                details: "cale-p1: perTokenLoss trailing width \(perTokenLoss.shape.last ?? 0) does not match tokenKinds count \(tokenKinds.count)"
            )
        }
        let weights = try tokenWeightArray(tokenKinds: tokenKinds, recoveryMask: recoveryMask, config: config)
        let lossFP32 = perTokenLoss.dtype == .float32 ? perTokenLoss : perTokenLoss.asType(.float32)
        let finite = MLX.all(MLX.isFinite(lossFP32))
        let denom = MLX.maximum(MLX.sum(weights), MLXArray(Float(1e-12)))
        let seqLoss = MLX.sum(lossFP32 * weights, axis: -1) / denom
        let reduced = perTokenLoss.ndim == 2 ? MLX.mean(seqLoss) : seqLoss
        let outFinite = MLX.all(MLX.isFinite(reduced))
        MLX.eval(finite, outFinite, reduced)
        guard finite.item(Bool.self), outFinite.item(Bool.self) else {
            throw .invalidRequestStructure(details: "cale-p1: non-finite token loss detected")
        }
        return reduced
    }

    public static func buildRecoveryRecords(
        samples: [PivotRecoverySampleInput],
        devHashes: Set<String> = [],
        config: PivotLossWeightConfig = .default
    ) throws(BasaltError) -> PivotRecoveryBatchResult {
        var accepted: [PhotonRecoveryJSONLRecord] = []
        var rejected: [PivotRecoveryRejectedSample] = []
        accepted.reserveCapacity(samples.count)
        for sample in samples {
            let trimmedID = sample.sampleID.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedID.isEmpty else {
                throw .invalidRequestStructure(details: "cale-p1: sample_id must be non-empty")
            }
            let verdict = PivotRecoveryDAggerCore.validateRecoveryTrace(
                prefixTokens: sample.prefixTokens,
                studentErrorTokens: sample.studentErrorTokens,
                teacherRecoveryTokens: sample.teacherRecoveryTokens,
                devHashes: devHashes
            )
            guard verdict.isValid else {
                rejected.append(PivotRecoveryRejectedSample(sampleID: trimmedID, verdict: verdict))
                continue
            }
            let tokenCount = sample.teacherRecoveryTokens.count
            let prefixLen = sample.prefixTokens.count
            let kinds = try resolveTokenKinds(sample.tokenKinds, totalCount: tokenCount, prefixLength: prefixLen)
            let recoveryMask = Array(repeating: false, count: prefixLen)
                + Array(repeating: true, count: tokenCount - prefixLen)
            let weights = try computeLossWeights(tokenKinds: kinds, recoveryMask: recoveryMask, config: config)
            let provenance = PhotonRecoveryProvenance(
                prefixLength: prefixLen,
                recoveryTailCount: verdict.recoveryTailCount,
                traceHash: verdict.traceHash,
                prefixHash: verdict.prefixHash,
                pivotMultiplier: config.pivotMultiplier,
                recoveryTurnMultiplier: config.recoveryTurnMultiplier
            )
            accepted.append(PhotonRecoveryJSONLRecord(
                sampleID: trimmedID,
                inputIDs: sample.teacherRecoveryTokens,
                tokenKinds: kinds,
                lossWeights: weights,
                recoveryMask: recoveryMask,
                provenance: provenance
            ))
        }
        return PivotRecoveryBatchResult(accepted: accepted, rejected: rejected)
    }
}

public extension PivotRecoveryDaggerBridge {
    static func encodeJSONL(_ records: [PhotonRecoveryJSONLRecord]) throws(BasaltError) -> Data {
        guard !records.isEmpty else {
            throw .invalidRequestStructure(details: "cale-p1: cannot encode empty recovery JSONL")
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf",
            negativeInfinity: "-inf",
            nan: "nan"
        )
        var output = Data()
        for record in records {
            try validateRecord(record)
            let line: Data
            do {
                line = try encoder.encode(record)
            } catch {
                throw .invalidRequestStructure(details: "cale-p1: failed to encode recovery JSONL record: \(error.localizedDescription)")
            }
            output.append(line)
            output.append(0x0A)
        }
        return output
    }

    static func decodeJSONL(_ data: Data) throws(BasaltError) -> [PhotonRecoveryJSONLRecord] {
        guard let text = String(data: data, encoding: .utf8) else {
            throw .invalidRequestStructure(details: "cale-p1: recovery JSONL is not valid UTF-8")
        }
        let decoder = JSONDecoder()
        var records: [PhotonRecoveryJSONLRecord] = []
        for rawLine in text.split(whereSeparator: \.isNewline) {
            let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            let lineData = Data(trimmed.utf8)
            try ProbabilisticCircuitSpec.rejectDuplicateJSONKeys(in: lineData, prefix: "cale_recovery_jsonl")
            let record: PhotonRecoveryJSONLRecord
            do {
                record = try decoder.decode(PhotonRecoveryJSONLRecord.self, from: lineData)
            } catch {
                throw .invalidRequestStructure(details: "cale-p1: invalid recovery JSONL line: \(error.localizedDescription)")
            }
            try validateRecord(record)
            records.append(record)
        }
        guard !records.isEmpty else {
            throw .invalidRequestStructure(details: "cale-p1: recovery JSONL contained no records")
        }
        return records
    }

    static func exportJSONL(
        _ records: [PhotonRecoveryJSONLRecord],
        to fileURL: URL,
        allowedRoots: [URL]? = nil
    ) throws(BasaltError) {
        let encoded = try encodeJSONL(records)
        try RecoveryJSONLPathGuard.prepareExportPath(fileURL, allowedRoots: allowedRoots)
        try PosixIO.writeAtomic(data: encoded, to: fileURL, mode: S_IRUSR | S_IWUSR)
    }

    static func loadJSONL(
        from fileURL: URL,
        allowedRoots: [URL]? = nil,
        maxBytes: Int = defaultMaxJSONLBytes
    ) throws(BasaltError) -> [PhotonRecoveryJSONLRecord] {
        try RecoveryJSONLPathGuard.validateLoadPath(fileURL, allowedRoots: allowedRoots)
        let data = try PosixIO.readRegularFile(path: fileURL.path, maxBytes: maxBytes, allowSymlinks: false)
        return try decodeJSONL(data)
    }
}

private extension PivotRecoveryDaggerBridge {
    static func resolveTokenKinds(
        _ supplied: [PivotTokenKind]?,
        totalCount: Int,
        prefixLength: Int
    ) throws(BasaltError) -> [PivotTokenKind] {
        if let supplied {
            guard supplied.count == totalCount else {
                throw .invalidRequestStructure(
                    details: "cale-p1: token_kinds count \(supplied.count) must match teacher_recovery_tokens count \(totalCount)"
                )
            }
            return supplied
        }
        return Array(repeating: .regular, count: prefixLength)
            + Array(repeating: .recoveryCorrection, count: totalCount - prefixLength)
    }

    static func validateRecord(_ record: PhotonRecoveryJSONLRecord) throws(BasaltError) {
        guard record.schemaVersion == PhotonRecoveryJSONLRecord.currentSchemaVersion else {
            throw .invalidRequestStructure(details: "cale-p1: unsupported recovery schema_version \(record.schemaVersion)")
        }
        guard !record.sampleID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "cale-p1: record sample_id must be non-empty")
        }
        let count = record.inputIDs.count
        guard count > 0, record.inputIDs.allSatisfy({ $0 >= 0 }) else {
            throw .invalidRequestStructure(details: "cale-p1: record input_ids must be non-empty non-negative token IDs")
        }
        guard record.tokenKinds.count == count,
              record.lossWeights.count == count,
              record.recoveryMask.count == count else {
            throw .invalidRequestStructure(details: "cale-p1: record per-token arrays must match input_ids length \(count)")
        }
        guard record.lossWeights.allSatisfy({ $0.isFinite && $0 > 0.0 }) else {
            throw .invalidRequestStructure(details: "cale-p1: record loss_weights must be finite and > 0")
        }
        guard record.prefixLength > 0,
              record.recoveryTailCount > 0,
              record.prefixLength + record.recoveryTailCount == count else {
            throw .invalidRequestStructure(details: "cale-p1: record prefix_length + recovery_tail_count must equal input_ids length")
        }
        guard record.pivotMultiplier.isFinite, record.pivotMultiplier >= 1.0,
              record.recoveryTurnMultiplier.isFinite, record.recoveryTurnMultiplier >= 1.0 else {
            throw .invalidRequestStructure(details: "cale-p1: record multipliers must be finite and >= 1.0")
        }
    }
}

private enum RecoveryJSONLPathGuard {
    static func validateSyntax(_ url: URL) throws(BasaltError) {
        let raw = url.path
        guard !raw.isEmpty,
              !raw.contains("\0"),
              !raw.split(separator: "/", omittingEmptySubsequences: false).contains(".."),
              HubPathContainment.isSafePathComponent(url.lastPathComponent) else {
            throw .invalidRequestStructure(details: "cale-p1: unsafe file path '\(raw)'")
        }
    }

    static func prepareExportPath(_ fileURL: URL, allowedRoots: [URL]?) throws(BasaltError) {
        try validateSyntax(fileURL)
        if let existing = PosixIO.lstat(path: fileURL.path) {
            guard (existing.st_mode & S_IFMT) == S_IFREG else {
                throw .invalidRequestStructure(details: "cale-p1: export destination '\(fileURL.path)' must be a regular file")
            }
        }
        let parent = fileURL.deletingLastPathComponent()
        guard !PosixIO.isSymlink(path: parent.path) else {
            throw .invalidRequestStructure(details: "cale-p1: parent directory '\(parent.path)' must not be a symlink")
        }
        if let allowedRoots {
            guard !allowedRoots.isEmpty else {
                throw .invalidRequestStructure(details: "cale-p1: allowedRoots cannot be empty")
            }
            guard allowedRoots.contains(where: { isContainedForWrite(fileURL, under: $0) }) else {
                throw .invalidRequestStructure(details: "cale-p1: export path '\(fileURL.path)' escapes allowed roots")
            }
        }
        if PosixIO.lstat(path: parent.path) == nil {
            do {
                try FileManager.default.createDirectory(
                    at: parent,
                    withIntermediateDirectories: true,
                    attributes: [.posixPermissions: 0o700]
                )
            } catch {
                throw .invalidRequestStructure(details: "cale-p1: cannot create parent directory '\(parent.path)': \(error.localizedDescription)")
            }
        }
        if let allowedRoots {
            guard allowedRoots.contains(where: { HubPathContainment.isContainedDirectory(parent, under: $0) }) else {
                throw .invalidRequestStructure(details: "cale-p1: parent directory '\(parent.path)' escapes allowed roots")
            }
        }
    }

    static func validateLoadPath(_ fileURL: URL, allowedRoots: [URL]?) throws(BasaltError) {
        try validateSyntax(fileURL)
        guard let allowedRoots else { return }
        guard !allowedRoots.isEmpty else {
            throw .invalidRequestStructure(details: "cale-p1: allowedRoots cannot be empty")
        }
        guard let fileStat = PosixIO.lstat(path: fileURL.path),
              (fileStat.st_mode & S_IFMT) == S_IFREG else {
            throw .invalidRequestStructure(details: "cale-p1: source '\(fileURL.path)' must be an existing regular file")
        }
        let contained = allowedRoots.contains { root in
            guard HubPathContainment.hasRealIntermediateDirectories(fileURL, under: root),
                  let canonicalFile = HubPathContainment.canonicalPath(fileURL.path),
                  let canonicalRoot = HubPathContainment.canonicalPath(root.path) else {
                return false
            }
            let prefix = canonicalRoot.hasSuffix("/") ? canonicalRoot : canonicalRoot + "/"
            return canonicalFile.hasPrefix(prefix)
        }
        guard contained else {
            throw .invalidRequestStructure(details: "cale-p1: source path '\(fileURL.path)' escapes allowed roots")
        }
    }

    private static func isContainedForWrite(_ fileURL: URL, under root: URL) -> Bool {
        let rootStd = root.standardizedFileURL.path
        let fileStd = fileURL.standardizedFileURL.path
        let prefix = rootStd.hasSuffix("/") ? rootStd : rootStd + "/"
        guard fileStd.hasPrefix(prefix),
              let rootStat = PosixIO.lstat(path: rootStd),
              (rootStat.st_mode & S_IFMT) == S_IFDIR,
              HubPathContainment.canonicalPath(rootStd) != nil else {
            return false
        }
        let relative = String(fileStd.dropFirst(prefix.count))
        let components = relative.split(separator: "/")
        guard !components.isEmpty else { return false }
        var cursor = root.standardizedFileURL
        for component in components.dropLast() {
            cursor = cursor.appending(component: String(component))
            var st = Darwin.stat()
            if Darwin.lstat(cursor.path, &st) == 0 {
                guard (st.st_mode & S_IFMT) == S_IFDIR else { return false }
            } else if errno == ENOENT {
                break
            } else {
                return false
            }
        }
        return true
    }
}
