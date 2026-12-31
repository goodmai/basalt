import Foundation

public enum QuantGateCFormatCategory: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case affine = "affine"
    case mxfp4 = "mxfp4"
    case nvfp4 = "nvfp4"
    case nf4 = "nf4"
    case sinq = "sinq"
    case macaqAffine = "macaq_affine"
    case macaqLV = "macaq_lv"
    case macaqVQv2 = "macaq_vq_v2"
    case pvTuning = "pv_tuning"
    case ggufKQuant = "gguf_k_quant"
    case lamq = "lamq"
    case strataSK = "strata_sk"
    case aldersonMACaQ = "alderson_macaq"
    case kvQuant = "kv_quant"

    private static let displayNameTable: [QuantGateCFormatCategory: String] = [
        .affine: "Affine", .mxfp4: "MXFP4", .nvfp4: "NVFP4", .nf4: "NF4", .sinq: "SINQ",
        .macaqAffine: "MACaQ-Affine", .macaqLV: "MACaQ-LV", .macaqVQv2: "MACaQ-VQv2",
        .pvTuning: "PV-Tuning", .ggufKQuant: "GGUF-KQuant", .lamq: "LAMQ",
        .strataSK: "Strata-SK", .aldersonMACaQ: "Alderson-MACaQ", .kvQuant: "KV-Quant",
    ]

    public var displayName: String { Self.displayNameTable[self] ?? rawValue }
    public var sortOrder: Int { Self.allCases.firstIndex(of: self) ?? 0 }

    public var matrixCategory: QuantMatrixCategory {
        switch self {
        case .affine, .mxfp4, .nvfp4, .nf4: .nativeWeights
        case .macaqAffine, .macaqLV, .macaqVQv2, .lamq, .strataSK, .aldersonMACaQ: .sub4BitAndRotation
        case .ggufKQuant: .gguf
        case .sinq, .pvTuning: .ptqRecipes
        case .kvQuant: .kvCache
        }
    }

    public var paretoMethod: QuantizationParetoMethod? {
        switch self {
        case .affine: .affineRTN
        case .mxfp4: .mxfp4
        case .nvfp4: .nvfp4
        case .nf4: .nf4
        case .sinq: .sinq
        case .macaqAffine: .macaqHadamard
        case .macaqLV: .macaqLV
        case .macaqVQv2: .macaqVQ
        case .pvTuning: .pvTuning
        case .ggufKQuant, .lamq, .strataSK, .aldersonMACaQ, .kvQuant: nil
        }
    }

    public var canonicalTarget: QuantizationTarget? {
        switch self {
        case .affine: .affine(bits: 4, groupSize: 64)
        case .mxfp4: .mxfp4
        case .nvfp4: .nvfp4
        case .nf4: .nf4(groupSize: 64)
        case .macaqAffine: .macaqAffine(bits: 4, groupSize: 64)
        case .macaqLV: .macaqLearnedLevels(groupSize: 64)
        case .macaqVQv2: .macaqVectorCodebookV2(layout: .singleU8, groupSize: 64)
        case .ggufKQuant: .ggufKQuant(.q4_k_m)
        case .lamq: .lamqTrellis(bits: 4, variant: .rtr)
        case .strataSK: .strataSK(bpw: 3.0)
        case .sinq, .pvTuning, .aldersonMACaQ, .kvQuant: nil
        }
    }
}

public struct QuantGateCProvenance: Sendable, Codable, Equatable, Hashable {
    public let commitSHA: String
    public let measuredAtISO8601: String
    public let modelRepo: String
    public let artifactDigest: String

    public init(commitSHA: String, measuredAtISO8601: String, modelRepo: String, artifactDigest: String) {
        (self.commitSHA, self.measuredAtISO8601, self.modelRepo, self.artifactDigest) = (
            commitSHA, measuredAtISO8601, modelRepo, artifactDigest
        )
    }

    enum CodingKeys: String, CodingKey {
        case commitSHA = "commit_sha", measuredAtISO8601 = "measured_at_iso8601"
        case modelRepo = "model_repo", artifactDigest = "artifact_digest"
    }
}

public struct QuantGateCPerformanceMetrics: Sendable, Codable, Equatable {
    public let bitsPerWeight: Double
    public let decodeTokPerSec: Double
    public let prefillTokPerSec: Double
    public let peakMemoryGB: Double

    public init(bitsPerWeight: Double, decodeTokPerSec: Double, prefillTokPerSec: Double, peakMemoryGB: Double) {
        (self.bitsPerWeight, self.decodeTokPerSec, self.prefillTokPerSec, self.peakMemoryGB) = (
            bitsPerWeight, decodeTokPerSec, prefillTokPerSec, peakMemoryGB
        )
    }

    enum CodingKeys: String, CodingKey {
        case bitsPerWeight = "bits_per_weight", decodeTokPerSec = "decode_tok_per_sec"
        case prefillTokPerSec = "prefill_tok_per_sec", peakMemoryGB = "peak_memory_gb"
    }
}

public struct QuantGateCQualityMetrics: Sendable, Codable, Equatable {
    public let perplexity: Double
    public let passkeyAccuracy: Double
    public let nanCount: Int
    public let silentFallback: Bool

    public init(perplexity: Double, passkeyAccuracy: Double, nanCount: Int = 0, silentFallback: Bool = false) {
        (self.perplexity, self.passkeyAccuracy, self.nanCount, self.silentFallback) = (
            perplexity, passkeyAccuracy, nanCount, silentFallback
        )
    }

    enum CodingKeys: String, CodingKey {
        case perplexity, passkeyAccuracy = "passkey_accuracy"
        case nanCount = "nan_count", silentFallback = "silent_fallback"
    }
}

public struct QuantGateCEntry: Codable, Sendable, Equatable {
    public let commitSHA: String
    public let measuredAtISO8601: String
    public let modelRepo: String
    public let format: QuantGateCFormatCategory
    public let bitsPerWeight: Double
    public let decodeTokPerSec: Double
    public let prefillTokPerSec: Double
    public let perplexity: Double
    public let passkeyAccuracy: Double
    public let peakMemoryGB: Double
    public let nanCount: Int
    public let silentFallback: Bool
    public let artifactDigest: String

    public init(
        format: QuantGateCFormatCategory,
        provenance: QuantGateCProvenance,
        performance: QuantGateCPerformanceMetrics,
        quality: QuantGateCQualityMetrics
    ) {
        self.format = format
        (self.commitSHA, self.measuredAtISO8601) = (provenance.commitSHA, provenance.measuredAtISO8601)
        (self.modelRepo, self.artifactDigest) = (provenance.modelRepo, provenance.artifactDigest)
        (self.bitsPerWeight, self.decodeTokPerSec) = (performance.bitsPerWeight, performance.decodeTokPerSec)
        (self.prefillTokPerSec, self.peakMemoryGB) = (performance.prefillTokPerSec, performance.peakMemoryGB)
        (self.perplexity, self.passkeyAccuracy) = (quality.perplexity, quality.passkeyAccuracy)
        (self.nanCount, self.silentFallback) = (quality.nanCount, quality.silentFallback)
    }

    public func toQuantMatrixRow(logPath: String? = nil) -> QuantMatrixRow {
        let issues = QuantGateCMatrixLedger.violations(for: self)
        let valid = issues.isEmpty
        let resolvedLogPath = logPath.flatMap {
            $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : $0
        } ?? "digest:\(artifactDigest)"
        let ramMB = peakMemoryGB * 1024.0
        return QuantMatrixRow(
            formatID: format.canonicalTarget?.specString ?? format.rawValue,
            category: format.matrixCategory,
            status: valid ? .verified : .failed,
            provenance: QuantMatrixProvenance(
                modelRepo: modelRepo, commitSHA: commitSHA, runDateISO8601: measuredAtISO8601, logPath: resolvedLogPath
            ),
            measurements: QuantMatrixMeasurements(
                decodeTPS: decodeTokPerSec.isFinite && decodeTokPerSec > 0 ? decodeTokPerSec : nil,
                prefillTPS: prefillTokPerSec.isFinite && prefillTokPerSec > 0 ? prefillTokPerSec : nil,
                probeStatus: valid ? .pass : .fail,
                peakRAMMB: ramMB.isFinite && ramMB > 0 ? ramMB : nil,
                fallbackCount: silentFallback ? 1 : 0,
                notes: valid ? nil : issues.map(\.summary).joined(separator: "; ")
            )
        )
    }

    enum CodingKeys: String, CodingKey {
        case format, perplexity
        case commitSHA = "commit_sha", measuredAtISO8601 = "measured_at_iso8601"
        case modelRepo = "model_repo", bitsPerWeight = "bits_per_weight"
        case decodeTokPerSec = "decode_tok_per_sec", prefillTokPerSec = "prefill_tok_per_sec"
        case passkeyAccuracy = "passkey_accuracy", peakMemoryGB = "peak_memory_gb"
        case nanCount = "nan_count", silentFallback = "silent_fallback"
        case artifactDigest = "artifact_digest"
    }
}

public enum QuantGateCViolation: Sendable, Codable, Equatable, Hashable {
    case invalidCommitSHA(String)
    case invalidTimestamp(String)
    case invalidModelRepo(String)
    case invalidArtifactDigest(String)
    case nonFiniteMetric(field: String)
    case invalidMetricRange(field: String, detail: String)
    case nonZeroNaNCount(Int)
    case silentFallbackDetected

    public var summary: String {
        switch self {
        case .invalidCommitSHA(let value): "invalid commit_sha '\(value)'"
        case .invalidTimestamp(let value): "invalid measured_at_iso8601 '\(value)'"
        case .invalidModelRepo(let value): "invalid or synthetic model_repo '\(value)'"
        case .invalidArtifactDigest(let value): "invalid artifact_digest '\(value)'"
        case .nonFiniteMetric(let field): "non-finite metric '\(field)'"
        case .invalidMetricRange(let field, let detail): "metric '\(field)' \(detail)"
        case .nonZeroNaNCount(let count): "nan_count must be 0 (got \(count))"
        case .silentFallbackDetected: "silent_fallback must be false"
        }
    }
}

public struct QuantGateCRejectedEntry: Sendable, Codable, Equatable {
    public let entry: QuantGateCEntry
    public let violations: [QuantGateCViolation]

    public init(entry: QuantGateCEntry, violations: [QuantGateCViolation]) {
        (self.entry, self.violations) = (entry, violations)
    }
}

public struct QuantGateCFormatCoverage: Sendable, Codable, Equatable {
    public let format: QuantGateCFormatCategory
    public let validCount: Int
    public let rejectedCount: Int
    public let models: [String]

    public init(format: QuantGateCFormatCategory, validCount: Int, rejectedCount: Int, models: [String]) {
        (self.format, self.validCount, self.rejectedCount, self.models) = (format, validCount, rejectedCount, models)
    }

    public var isCovered: Bool { validCount > 0 }

    enum CodingKeys: String, CodingKey {
        case format, models, validCount = "valid_count", rejectedCount = "rejected_count"
    }
}

public struct QuantGateCCoverageReport: Sendable, Codable, Equatable {
    public let coveredFormats: [QuantGateCFormatCategory]
    public let missingFormats: [QuantGateCFormatCategory]
    public let formatDetails: [QuantGateCFormatCoverage]

    public init(
        coveredFormats: [QuantGateCFormatCategory],
        missingFormats: [QuantGateCFormatCategory],
        formatDetails: [QuantGateCFormatCoverage]
    ) {
        (self.coveredFormats, self.missingFormats, self.formatDetails) = (coveredFormats, missingFormats, formatDetails)
    }

    public var totalFormatCount: Int { QuantGateCFormatCategory.allCases.count }
    public var coveredCount: Int { coveredFormats.count }
    public var missingCount: Int { missingFormats.count }
    public var isComplete: Bool { missingFormats.isEmpty }
    public var coverageRatio: Double { totalFormatCount > 0 ? Double(coveredCount) / Double(totalFormatCount) : 0.0 }

    enum CodingKeys: String, CodingKey {
        case coveredFormats = "covered_formats", missingFormats = "missing_formats", formatDetails = "format_details"
    }
}

public struct QuantGateCMatrixLedger: Sendable, Codable, Equatable {
    public var entries: [QuantGateCEntry]

    public init(entries: [QuantGateCEntry] = []) {
        self.entries = entries
    }

    public mutating func record(_ entry: QuantGateCEntry) throws(BasaltError) {
        try Self.requireValid(entry)
        entries.append(entry)
    }
}

extension QuantGateCMatrixLedger {
    public static func violations(for entry: QuantGateCEntry) -> [QuantGateCViolation] {
        var found: [QuantGateCViolation] = []
        if !isValidCommitSHA(entry.commitSHA) { found.append(.invalidCommitSHA(entry.commitSHA)) }
        if !isValidISO8601(entry.measuredAtISO8601) { found.append(.invalidTimestamp(entry.measuredAtISO8601)) }
        if !isValidModelRepo(entry.modelRepo) { found.append(.invalidModelRepo(entry.modelRepo)) }
        if !isValidArtifactDigest(entry.artifactDigest) { found.append(.invalidArtifactDigest(entry.artifactDigest)) }
        appendMetricViolations(for: entry, into: &found)
        if entry.nanCount != 0 { found.append(.nonZeroNaNCount(entry.nanCount)) }
        if entry.silentFallback { found.append(.silentFallbackDetected) }
        return found
    }

    public static func isValid(_ entry: QuantGateCEntry) -> Bool {
        violations(for: entry).isEmpty
    }

    public static func requireValid(_ entry: QuantGateCEntry) throws(BasaltError) {
        let issues = violations(for: entry)
        guard issues.isEmpty else {
            let summary = issues.map(\.summary).joined(separator: "; ")
            throw .invalidRequestStructure(
                details: "quant gate-c: invalid entry for '\(entry.modelRepo)' (\(entry.format.rawValue)): \(summary)"
            )
        }
    }

    public func validatedEntries() -> [QuantGateCEntry] {
        Self.canonicalSort(entries.filter(Self.isValid))
    }

    public func rejectedEntries() -> [QuantGateCRejectedEntry] {
        entries.compactMap { entry in
            let issues = Self.violations(for: entry)
            return issues.isEmpty ? nil : QuantGateCRejectedEntry(entry: entry, violations: issues)
        }
    }

    public func validateAll() throws(BasaltError) {
        for entry in entries { try Self.requireValid(entry) }
    }

    private static func appendMetricViolations(for entry: QuantGateCEntry, into found: inout [QuantGateCViolation]) {
        let positiveMetrics: [(String, Double)] = [
            ("bits_per_weight", entry.bitsPerWeight), ("decode_tok_per_sec", entry.decodeTokPerSec),
            ("prefill_tok_per_sec", entry.prefillTokPerSec), ("perplexity", entry.perplexity),
            ("peak_memory_gb", entry.peakMemoryGB),
        ]
        for (field, value) in positiveMetrics {
            if !value.isFinite { found.append(.nonFiniteMetric(field: field)) }
            else if value <= 0 { found.append(.invalidMetricRange(field: field, detail: "must be > 0")) }
        }
        if !entry.passkeyAccuracy.isFinite {
            found.append(.nonFiniteMetric(field: "passkey_accuracy"))
        } else if !(0.0 ... 1.0).contains(entry.passkeyAccuracy) {
            found.append(.invalidMetricRange(field: "passkey_accuracy", detail: "must be in 0...1"))
        }
    }
}

extension QuantGateCMatrixLedger {
    private static let syntheticRepoTokens: Set<String> = [
        "tbd", "todo", "n/a", "na", "none", "unknown", "synthetic", "placeholder", "mock", "fake", "dummy",
    ]

    private static func isASCIIHex(_ byte: UInt8) -> Bool {
        (byte >= UInt8(ascii: "0") && byte <= UInt8(ascii: "9"))
            || (byte >= UInt8(ascii: "a") && byte <= UInt8(ascii: "f"))
            || (byte >= UInt8(ascii: "A") && byte <= UInt8(ascii: "F"))
    }

    private static func isValidCommitSHA(_ sha: String) -> Bool {
        let bytes = Array(sha.utf8)
        guard (7 ... 40).contains(bytes.count), bytes.allSatisfy(isASCIIHex) else { return false }
        return !bytes.allSatisfy { $0 == UInt8(ascii: "0") }
    }

    private static func isValidArtifactDigest(_ digest: String) -> Bool {
        let bytes = Array(digest.utf8)
        let prefix = Array("sha256:".utf8)
        let hasPrefix = bytes.count > prefix.count && zip(bytes, prefix).allSatisfy { byte, expected in
            ((byte >= UInt8(ascii: "A") && byte <= UInt8(ascii: "Z")) ? byte + 32 : byte) == expected
        }
        let hex = bytes[(hasPrefix ? prefix.count : 0)...]
        guard (8 ... 128).contains(hex.count), hex.allSatisfy(isASCIIHex) else { return false }
        return !hex.allSatisfy { $0 == UInt8(ascii: "0") }
    }

    private static func isValidModelRepo(_ repo: String) -> Bool {
        let trimmed = repo.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed == repo, repo.utf8.allSatisfy({ $0 >= 0x20 && $0 != 0x7F }) else { return false }
        let lower = trimmed.lowercased()
        if syntheticRepoTokens.contains(lower) { return false }
        return lower.split(separator: "/", omittingEmptySubsequences: false)
            .allSatisfy { !$0.isEmpty && !syntheticRepoTokens.contains(String($0)) }
    }

    private static func isValidISO8601(_ timestamp: String) -> Bool {
        let bytes = Array(timestamp.utf8)
        guard parseDatePrefix(bytes) else { return false }
        return bytes.count == 10 ? true : parseTimeSuffix(bytes)
    }

    private static func parseDatePrefix(_ bytes: [UInt8]) -> Bool {
        guard bytes.count >= 10, bytes[4] == UInt8(ascii: "-"), bytes[7] == UInt8(ascii: "-"),
              let century = parseTwoDigits(bytes, at: 0), let yearLow = parseTwoDigits(bytes, at: 2),
              let month = parseTwoDigits(bytes, at: 5), let day = parseTwoDigits(bytes, at: 8) else { return false }
        let year = century * 100 + yearLow
        guard (1970 ... 9999).contains(year), (1 ... 12).contains(month) else { return false }
        return (1 ... maxDaysInMonth(year: year, month: month)).contains(day)
    }

    private static func parseTimeSuffix(_ bytes: [UInt8]) -> Bool {
        guard bytes.count >= 20, bytes[10] == UInt8(ascii: "T") || bytes[10] == UInt8(ascii: "t"),
              bytes[13] == UInt8(ascii: ":"), bytes[16] == UInt8(ascii: ":"),
              let hour = parseTwoDigits(bytes, at: 11), let minute = parseTwoDigits(bytes, at: 14),
              let second = parseTwoDigits(bytes, at: 17),
              (0 ... 23).contains(hour), (0 ... 59).contains(minute), (0 ... 60).contains(second) else { return false }
        var cursor = 19
        if cursor < bytes.count, bytes[cursor] == UInt8(ascii: ".") {
            cursor += 1
            let start = cursor
            while cursor < bytes.count, bytes[cursor] >= UInt8(ascii: "0"), bytes[cursor] <= UInt8(ascii: "9") { cursor += 1 }
            guard cursor > start, cursor - start <= 9 else { return false }
        }
        return parseTimezoneSuffix(bytes, from: cursor)
    }

    private static func parseTimezoneSuffix(_ bytes: [UInt8], from index: Int) -> Bool {
        guard index < bytes.count else { return false }
        let tag = bytes[index]
        if tag == UInt8(ascii: "Z") || tag == UInt8(ascii: "z") { return index + 1 == bytes.count }
        guard tag == UInt8(ascii: "+") || tag == UInt8(ascii: "-") else { return false }
        let remaining = bytes.count - index
        let minuteIndex: Int
        if remaining == 6, bytes[index + 3] == UInt8(ascii: ":") { minuteIndex = index + 4 }
        else if remaining == 5 { minuteIndex = index + 3 }
        else { return false }
        guard let offH = parseTwoDigits(bytes, at: index + 1), let offM = parseTwoDigits(bytes, at: minuteIndex) else { return false }
        return (0 ... 23).contains(offH) && (0 ... 59).contains(offM)
    }

    private static func parseTwoDigits(_ bytes: [UInt8], at index: Int) -> Int? {
        guard index + 1 < bytes.count else { return nil }
        let hi = bytes[index], lo = bytes[index + 1]
        guard hi >= UInt8(ascii: "0"), hi <= UInt8(ascii: "9"), lo >= UInt8(ascii: "0"), lo <= UInt8(ascii: "9") else { return nil }
        return Int(hi - UInt8(ascii: "0")) * 10 + Int(lo - UInt8(ascii: "0"))
    }

    private static func maxDaysInMonth(year: Int, month: Int) -> Int {
        switch month {
        case 4, 6, 9, 11: return 30
        case 2: return ((year.isMultiple(of: 4) && !year.isMultiple(of: 100)) || year.isMultiple(of: 400)) ? 29 : 28
        default: return 31
        }
    }
}

extension QuantGateCMatrixLedger {
    public static func dominates(_ lhs: QuantGateCEntry, _ rhs: QuantGateCEntry) -> Bool {
        guard isValid(lhs), isValid(rhs) else { return false }
        let notWorse = lhs.bitsPerWeight <= rhs.bitsPerWeight
            && lhs.perplexity <= rhs.perplexity
            && lhs.decodeTokPerSec >= rhs.decodeTokPerSec
        let strictlyBetter = lhs.bitsPerWeight < rhs.bitsPerWeight
            || lhs.perplexity < rhs.perplexity
            || lhs.decodeTokPerSec > rhs.decodeTokPerSec
        return notWorse && strictlyBetter
    }

    public static func canonicalSort(_ entries: [QuantGateCEntry]) -> [QuantGateCEntry] {
        entries.sorted { lhs, rhs in
            if let ord = orderedDouble(lhs.bitsPerWeight, rhs.bitsPerWeight) { return ord }
            if let ord = orderedDouble(lhs.perplexity, rhs.perplexity) { return ord }
            if let ord = orderedDouble(lhs.decodeTokPerSec, rhs.decodeTokPerSec, descending: true) { return ord }
            if lhs.format.sortOrder != rhs.format.sortOrder { return lhs.format.sortOrder < rhs.format.sortOrder }
            if let ord = orderedDouble(lhs.peakMemoryGB, rhs.peakMemoryGB) { return ord }
            return (lhs.modelRepo, lhs.commitSHA, lhs.measuredAtISO8601, lhs.artifactDigest)
                < (rhs.modelRepo, rhs.commitSHA, rhs.measuredAtISO8601, rhs.artifactDigest)
        }
    }

    public func paretoFrontier(forModel modelRepo: String) -> [QuantGateCEntry] {
        let pool = Self.canonicalSort(entries.filter { $0.modelRepo == modelRepo && Self.isValid($0) })
        var unique: [QuantGateCEntry] = []
        unique.reserveCapacity(pool.count)
        for item in pool where !unique.contains(item) { unique.append(item) }
        return unique.enumerated().filter { idx, candidate in
            !unique.enumerated().contains { otherIdx, other in otherIdx != idx && Self.dominates(other, candidate) }
        }.map(\.element)
    }

    public func paretoFrontiersByModel() -> [String: [QuantGateCEntry]] {
        let models = Set(validatedEntries().map(\.modelRepo)).sorted()
        var result: [String: [QuantGateCEntry]] = [:]
        result.reserveCapacity(models.count)
        for model in models { result[model] = paretoFrontier(forModel: model) }
        return result
    }

    public func coverageGapReport(forModel modelRepo: String? = nil) -> QuantGateCCoverageReport {
        let scoped = modelRepo.map { repo in entries.filter { $0.modelRepo == repo } } ?? entries
        var covered: [QuantGateCFormatCategory] = [], missing: [QuantGateCFormatCategory] = []
        var details: [QuantGateCFormatCoverage] = []
        details.reserveCapacity(QuantGateCFormatCategory.allCases.count)
        for format in QuantGateCFormatCategory.allCases {
            let matching = scoped.filter { $0.format == format }
            let valid = matching.filter(Self.isValid)
            if valid.isEmpty { missing.append(format) } else { covered.append(format) }
            details.append(QuantGateCFormatCoverage(
                format: format, validCount: valid.count,
                rejectedCount: matching.count - valid.count, models: Set(valid.map(\.modelRepo)).sorted()
            ))
        }
        return QuantGateCCoverageReport(coveredFormats: covered, missingFormats: missing, formatDetails: details)
    }

    private static func orderedDouble(_ lhs: Double, _ rhs: Double, descending: Bool = false) -> Bool? {
        if lhs.isNaN && rhs.isNaN { return nil }
        if lhs.isNaN != rhs.isNaN { return rhs.isNaN }
        guard lhs != rhs else { return nil }
        return descending ? lhs > rhs : lhs < rhs
    }
}

extension QuantGateCMatrixLedger {
    public func renderMarkdown(
        title: String = "Universal Quantization Gate C Matrix & Pareto Frontier (#1779, #1214)",
        hardwareLabel: String = "Apple Silicon"
    ) -> String {
        let valid = validatedEntries(), rejected = rejectedEntries()
        let coverage = coverageGapReport(), frontiers = paretoFrontiersByModel()
        var lines = [
            "# \(Self.escapeCell(title))", "",
            "- Hardware: \(Self.escapeCell(hardwareLabel))",
            "- Format coverage: \(coverage.coveredCount)/\(coverage.totalFormatCount) (\(Self.fmt(coverage.coverageRatio * 100.0, 1))%) | Valid entries: \(valid.count) | Rejected entries: \(rejected.count)", "",
        ]
        lines.append(contentsOf: renderVerifiedSection(valid: valid, frontiers: frontiers))
        lines.append(contentsOf: renderParetoSection(frontiers: frontiers))
        lines.append(contentsOf: renderCoverageGapsSection(coverage: coverage))
        if !rejected.isEmpty { lines.append(contentsOf: renderRejectedSection(rejected: rejected)) }
        return lines.joined(separator: "\n")
    }

    private func renderVerifiedSection(valid: [QuantGateCEntry], frontiers: [String: [QuantGateCEntry]]) -> [String] {
        var lines = ["## Verified Gate C Matrix (#1779)", ""]
        guard !valid.isEmpty else { return lines + ["_No verified Gate C entries recorded._", ""] }
        lines.append("| Model | Format | BPW | Decode (tok/s) | Prefill (tok/s) | PPL | Passkey | Peak GB | Pareto | Commit | Measured | Digest |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | --- | --- | --- |")
        lines.append(contentsOf: valid.map { entry in
            renderEntryRow(entry, frontierLabel: frontiers[entry.modelRepo]?.contains(entry) == true ? "Frontier" : "Dominated")
        })
        lines.append("")
        return lines
    }

    private func renderParetoSection(frontiers: [String: [QuantGateCEntry]]) -> [String] {
        let models = frontiers.keys.sorted()
        guard !models.isEmpty else { return [] }
        var lines = ["## Empirical Pareto Frontier (#1214)", ""]
        for model in models {
            guard let points = frontiers[model], !points.isEmpty else { continue }
            lines.append(contentsOf: [
                "### `\(Self.escapeCell(model))`", "",
                "| Format | BPW | PPL | Decode (tok/s) | Passkey | Peak GB | Commit |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ])
            for e in points {
                lines.append("| `\(e.format.rawValue)` | \(Self.fmt(e.bitsPerWeight, 2)) | \(Self.fmt(e.perplexity, 4)) | \(Self.fmt(e.decodeTokPerSec, 2)) | \(Self.fmt(e.passkeyAccuracy, 3)) | \(Self.fmt(e.peakMemoryGB, 2)) | `\(Self.escapeCell(e.commitSHA))` |")
            }
            lines.append("")
        }
        return lines
    }

    private func renderCoverageGapsSection(coverage: QuantGateCCoverageReport) -> [String] {
        var lines = ["## Gate C Format Coverage Gaps (#1779)", ""]
        lines.append(contentsOf: coverage.isComplete
            ? ["_All \(coverage.totalFormatCount) Gate C format categories verified._"]
            : coverage.missingFormats.map { "- [ ] `\($0.rawValue)` (\($0.displayName))" })
        lines.append("")
        return lines
    }

    private func renderRejectedSection(rejected: [QuantGateCRejectedEntry]) -> [String] {
        let ordered = rejected.sorted { lhs, rhs in
            let lKey = (lhs.entry.modelRepo, lhs.entry.format.sortOrder, lhs.entry.commitSHA, lhs.entry.measuredAtISO8601, lhs.entry.artifactDigest)
            let rKey = (rhs.entry.modelRepo, rhs.entry.format.sortOrder, rhs.entry.commitSHA, rhs.entry.measuredAtISO8601, rhs.entry.artifactDigest)
            return lKey != rKey ? lKey < rKey : lhs.violations.map(\.summary).joined(separator: "; ") < rhs.violations.map(\.summary).joined(separator: "; ")
        }
        var lines = ["## Rejected Gate C Entries", "", "| Model | Format | Violations |", "| --- | --- | --- |"]
        lines.append(contentsOf: ordered.map { item in
            "| `\(Self.escapeCell(item.entry.modelRepo))` | `\(item.entry.format.rawValue)` | \(Self.escapeCell(item.violations.map(\.summary).joined(separator: "; "))) |"
        })
        lines.append("")
        return lines
    }

    private func renderEntryRow(_ e: QuantGateCEntry, frontierLabel: String) -> String {
        let cols = [
            "`\(Self.escapeCell(e.modelRepo))`", "`\(e.format.rawValue)`",
            Self.fmt(e.bitsPerWeight, 2), Self.fmt(e.decodeTokPerSec, 2), Self.fmt(e.prefillTokPerSec, 2),
            Self.fmt(e.perplexity, 4), Self.fmt(e.passkeyAccuracy, 3), Self.fmt(e.peakMemoryGB, 2),
            frontierLabel, "`\(Self.escapeCell(e.commitSHA))`", Self.escapeCell(e.measuredAtISO8601),
            "`\(Self.escapeCell(e.artifactDigest))`",
        ]
        return "| " + cols.joined(separator: " | ") + " |"
    }

    private static func fmt(_ value: Double, _ decimals: Int) -> String {
        value.isFinite ? String(format: "%.\(decimals)f", locale: Locale(identifier: "en_US_POSIX"), value) : "—"
    }

    private static func escapeCell(_ text: String) -> String {
        text.replacingOccurrences(of: "|", with: "\\|")
            .replacingOccurrences(of: "\r\n", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "\r", with: " ")
    }
}
