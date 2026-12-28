import Foundation

public enum QuantMatrixCategory: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case nativeWeights = "native_weights"
    case sub4BitAndRotation = "sub4bit_rotation"
    case gguf = "gguf"
    case externalImporters = "external_importers"
    case kvCache = "kv_cache"
    case ptqRecipes = "ptq_recipes"

    public var displayTitle: String {
        switch self {
        case .nativeWeights: "Native MLX, FP8 & Microscaling Weight Formats"
        case .sub4BitAndRotation: "Rotation, Trellis, Codebook & Sub-4-Bit Native Formats"
        case .gguf: "GGUF Importers, Kernels & Pure-Swift Writer"
        case .externalImporters: "Upstream Hugging Face External Quant Importers"
        case .kvCache: "KV-Cache Quantization Formats"
        case .ptqRecipes: "Calibration, PTQ & Quant-Aligned Adapter Recipes"
        }
    }

    public var sortOrder: Int {
        switch self {
        case .nativeWeights: 0
        case .sub4BitAndRotation: 1
        case .gguf: 2
        case .externalImporters: 3
        case .kvCache: 4
        case .ptqRecipes: 5
        }
    }
}

public enum QuantMatrixStatus: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case verified
    case pending
    case failed
    case warn

    public var checklistMark: String {
        switch self {
        case .verified: "[x]"
        case .pending, .failed, .warn: "[ ]"
        }
    }

    public var severityRank: Int {
        switch self {
        case .verified: 3
        case .warn: 2
        case .pending: 1
        case .failed: 0
        }
    }
}

public enum QuantProbeStatus: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case pass
    case warn
    case fail
    case notMeasured = "not_measured"

    public var qualityRank: Int {
        switch self {
        case .pass: 3
        case .warn: 2
        case .notMeasured: 1
        case .fail: 0
        }
    }
}

public struct QuantMatrixProvenance: Sendable, Codable, Equatable, Hashable {
    public let modelRepo: String
    public let commitSHA: String
    public let runDateISO8601: String
    public let logPath: String?

    public init(modelRepo: String, commitSHA: String, runDateISO8601: String, logPath: String? = nil) {
        self.modelRepo = modelRepo
        self.commitSHA = commitSHA
        self.runDateISO8601 = runDateISO8601
        self.logPath = logPath
    }

    enum CodingKeys: String, CodingKey {
        case modelRepo = "model_repo"
        case commitSHA = "commit_sha"
        case runDateISO8601 = "run_date_iso8601"
        case logPath = "log_path"
    }
}

public struct QuantMatrixMeasurements: Sendable, Codable, Equatable {
    public let decodeTPS: Double?
    public let prefillTPS: Double?
    public let probeStatus: QuantProbeStatus
    public let peakRAMMB: Double?
    public let fallbackCount: Int
    public let notes: String?

    public init(
        decodeTPS: Double? = nil, prefillTPS: Double? = nil, probeStatus: QuantProbeStatus = .notMeasured,
        peakRAMMB: Double? = nil, fallbackCount: Int = 0, notes: String? = nil
    ) {
        self.decodeTPS = decodeTPS
        self.prefillTPS = prefillTPS
        self.probeStatus = probeStatus
        self.peakRAMMB = peakRAMMB
        self.fallbackCount = fallbackCount
        self.notes = notes
    }

    enum CodingKeys: String, CodingKey {
        case notes
        case decodeTPS = "decode_tps"
        case prefillTPS = "prefill_tps"
        case probeStatus = "probe_status"
        case peakRAMMB = "peak_ram_mb"
        case fallbackCount = "fallback_count"
    }
}

public struct QuantMatrixRowKey: Sendable, Codable, Equatable, Hashable, Comparable {
    public let category: QuantMatrixCategory
    public let formatID: String
    public let modelRepo: String

    public init(category: QuantMatrixCategory, formatID: String, modelRepo: String) {
        self.category = category
        self.formatID = formatID
        self.modelRepo = modelRepo
    }

    public static func < (lhs: QuantMatrixRowKey, rhs: QuantMatrixRowKey) -> Bool {
        if lhs.category.sortOrder != rhs.category.sortOrder { return lhs.category.sortOrder < rhs.category.sortOrder }
        if lhs.formatID != rhs.formatID { return lhs.formatID < rhs.formatID }
        return lhs.modelRepo < rhs.modelRepo
    }

    enum CodingKeys: String, CodingKey {
        case category
        case formatID = "format_id"
        case modelRepo = "model_repo"
    }
}

public struct QuantMatrixRow: Sendable, Codable, Equatable {
    public let formatID: String
    public let category: QuantMatrixCategory
    public let status: QuantMatrixStatus
    public let provenance: QuantMatrixProvenance
    public let measurements: QuantMatrixMeasurements

    public init(
        formatID: String, category: QuantMatrixCategory, status: QuantMatrixStatus,
        provenance: QuantMatrixProvenance, measurements: QuantMatrixMeasurements
    ) {
        self.formatID = formatID
        self.category = category
        self.status = status
        self.provenance = provenance
        self.measurements = measurements
    }

    public var key: QuantMatrixRowKey {
        QuantMatrixRowKey(category: category, formatID: formatID, modelRepo: provenance.modelRepo)
    }

    public func gateCViolations() -> [String] {
        var violations: [String] = []
        if formatID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { violations.append("empty format_id") }
        if measurements.fallbackCount < 0 { violations.append("negative fallback_count") }
        appendOptionalMetricViolations(into: &violations)
        guard status == .verified else { return violations }
        if provenance.modelRepo.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { violations.append("verified row missing model_repo") }
        if provenance.commitSHA.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { violations.append("verified row missing commit_sha") }
        if provenance.runDateISO8601.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { violations.append("verified row missing run_date_iso8601") }
        if provenance.logPath?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty != false { violations.append("verified row missing log_path") }
        if measurements.fallbackCount != 0 { violations.append("verified row has non-zero fallback_count (\(measurements.fallbackCount))") }
        if measurements.probeStatus != .pass { violations.append("verified row probe_status must be pass (got \(measurements.probeStatus.rawValue))") }
        if measurements.decodeTPS == nil { violations.append("verified row missing decode_tps") }
        return violations
    }

    private func appendOptionalMetricViolations(into violations: inout [String]) {
        if let decode = measurements.decodeTPS, !decode.isFinite || decode <= 0 { violations.append("decode_tps must be finite and > 0") }
        if let prefill = measurements.prefillTPS, !prefill.isFinite || prefill <= 0 { violations.append("prefill_tps must be finite and > 0") }
        if let peak = measurements.peakRAMMB, !peak.isFinite || peak <= 0 { violations.append("peak_ram_mb must be finite and > 0") }
    }

    enum CodingKeys: String, CodingKey {
        case category, status, provenance, measurements
        case formatID = "format_id"
    }
}

public struct QuantMatrixCategorySummary: Sendable, Codable, Equatable {
    public let category: QuantMatrixCategory
    public let total: Int
    public let verified: Int
    public let pending: Int
    public let failed: Int
    public let warn: Int

    public init(category: QuantMatrixCategory, total: Int, verified: Int, pending: Int, failed: Int, warn: Int) {
        self.category = category
        self.total = total
        self.verified = verified
        self.pending = pending
        self.failed = failed
        self.warn = warn
    }

    public var completionRatio: Double { total > 0 ? Double(verified) / Double(total) : 0.0 }
}

public struct QuantMatrixSummary: Sendable, Codable, Equatable {
    public let total: Int
    public let verified: Int
    public let pending: Int
    public let failed: Int
    public let warn: Int
    public let byCategory: [QuantMatrixCategorySummary]

    public init(total: Int, verified: Int, pending: Int, failed: Int, warn: Int, byCategory: [QuantMatrixCategorySummary]) {
        self.total = total
        self.verified = verified
        self.pending = pending
        self.failed = failed
        self.warn = warn
        self.byCategory = byCategory
    }

    public var completionRatio: Double { total > 0 ? Double(verified) / Double(total) : 0.0 }

    public func stats(for category: QuantMatrixCategory) -> QuantMatrixCategorySummary {
        byCategory.first(where: { $0.category == category })
            ?? QuantMatrixCategorySummary(category: category, total: 0, verified: 0, pending: 0, failed: 0, warn: 0)
    }

    enum CodingKeys: String, CodingKey {
        case total, verified, pending, failed, warn
        case byCategory = "by_category"
    }
}

public enum QuantMatrixRegressionKind: String, Sendable, Codable, Equatable, Hashable, CaseIterable {
    case statusDowngraded = "status_downgraded"
    case decodeSpeedRegression = "decode_speed_regression"
    case prefillSpeedRegression = "prefill_speed_regression"
    case peakRAMRegression = "peak_ram_regression"
    case fallbackIntroduced = "fallback_introduced"
    case probeRegressed = "probe_regressed"
    case verifiedRowRemoved = "verified_row_removed"
    case invalidEvidence = "invalid_evidence"

    public var sortOrder: Int {
        switch self {
        case .statusDowngraded: 0
        case .decodeSpeedRegression: 1
        case .prefillSpeedRegression: 2
        case .peakRAMRegression: 3
        case .fallbackIntroduced: 4
        case .probeRegressed: 5
        case .verifiedRowRemoved: 6
        case .invalidEvidence: 7
        }
    }
}

public struct QuantMatrixRegression: Sendable, Codable, Equatable, Comparable {
    public let key: QuantMatrixRowKey
    public let kind: QuantMatrixRegressionKind
    public let detail: String

    public init(key: QuantMatrixRowKey, kind: QuantMatrixRegressionKind, detail: String) {
        self.key = key
        self.kind = kind
        self.detail = detail
    }

    public static func < (lhs: QuantMatrixRegression, rhs: QuantMatrixRegression) -> Bool {
        if lhs.key != rhs.key { return lhs.key < rhs.key }
        if lhs.kind.sortOrder != rhs.kind.sortOrder { return lhs.kind.sortOrder < rhs.kind.sortOrder }
        return lhs.detail < rhs.detail
    }
}

public struct QuantMatrixRegressionThresholds: Sendable, Codable, Equatable {
    public let maxDecodeDropFraction: Double
    public let maxPrefillDropFraction: Double
    public let maxPeakRAMIncreaseFraction: Double

    public init(
        maxDecodeDropFraction: Double = 0.05,
        maxPrefillDropFraction: Double = 0.05,
        maxPeakRAMIncreaseFraction: Double = 0.10
    ) {
        self.maxDecodeDropFraction = maxDecodeDropFraction
        self.maxPrefillDropFraction = maxPrefillDropFraction
        self.maxPeakRAMIncreaseFraction = maxPeakRAMIncreaseFraction
    }

    enum CodingKeys: String, CodingKey {
        case maxDecodeDropFraction = "max_decode_drop_fraction"
        case maxPrefillDropFraction = "max_prefill_drop_fraction"
        case maxPeakRAMIncreaseFraction = "max_peak_ram_increase_fraction"
    }
}

public struct QuantMatrixDiff: Sendable, Codable, Equatable {
    public let regressions: [QuantMatrixRegression]
    public let newlyVerified: [QuantMatrixRowKey]
    public let addedRows: [QuantMatrixRowKey]
    public let removedRows: [QuantMatrixRowKey]

    public init(
        regressions: [QuantMatrixRegression], newlyVerified: [QuantMatrixRowKey],
        addedRows: [QuantMatrixRowKey], removedRows: [QuantMatrixRowKey]
    ) {
        self.regressions = regressions
        self.newlyVerified = newlyVerified
        self.addedRows = addedRows
        self.removedRows = removedRows
    }

    public var hasRegressions: Bool { !regressions.isEmpty }

    enum CodingKeys: String, CodingKey {
        case regressions
        case newlyVerified = "newly_verified"
        case addedRows = "added_rows"
        case removedRows = "removed_rows"
    }
}

public struct QuantMatrixLedger: Sendable, Codable, Equatable {
    public let title: String
    public let updatedAtISO8601: String
    public let hardware: String
    public let rows: [QuantMatrixRow]

    public init(title: String, updatedAtISO8601: String, hardware: String, rows: [QuantMatrixRow]) {
        self.title = title
        self.updatedAtISO8601 = updatedAtISO8601
        self.hardware = hardware
        self.rows = rows
    }

    enum CodingKeys: String, CodingKey {
        case title, hardware, rows
        case updatedAtISO8601 = "updated_at_iso8601"
    }
}

extension QuantMatrixLedger {
    public func duplicateKeys() -> [QuantMatrixRowKey] {
        var seen: Set<QuantMatrixRowKey> = []
        var duplicates: Set<QuantMatrixRowKey> = []
        for row in rows where !seen.insert(row.key).inserted {
            duplicates.insert(row.key)
        }
        return duplicates.sorted()
    }

    private var invalidKeys: Set<QuantMatrixRowKey> {
        var invalid = Set(duplicateKeys())
        for row in rows where !row.gateCViolations().isEmpty { invalid.insert(row.key) }
        return invalid
    }

    private var assessedRows: [QuantMatrixRow] {
        let invalid = invalidKeys
        guard !invalid.isEmpty else { return rows }
        return rows.map { row in
            guard invalid.contains(row.key) else { return row }
            return QuantMatrixRow(
                formatID: row.formatID, category: row.category, status: .failed,
                provenance: row.provenance, measurements: row.measurements
            )
        }
    }

    public func summary() -> QuantMatrixSummary {
        summarize(assessedRows)
    }

    private func summarize(_ rows: [QuantMatrixRow]) -> QuantMatrixSummary {
        var byCategory: [QuantMatrixCategorySummary] = []
        var (total, verified, pending, failed, warn) = (0, 0, 0, 0, 0)
        for category in QuantMatrixCategory.allCases {
            let group = rows.filter { $0.category == category }
            guard !group.isEmpty else { continue }
            let catSummary = summarizeCategory(category, rows: group)
            byCategory.append(catSummary)
            total += catSummary.total
            verified += catSummary.verified
            pending += catSummary.pending
            failed += catSummary.failed
            warn += catSummary.warn
        }
        return QuantMatrixSummary(total: total, verified: verified, pending: pending, failed: failed, warn: warn, byCategory: byCategory)
    }

    private func summarizeCategory(_ category: QuantMatrixCategory, rows: [QuantMatrixRow]) -> QuantMatrixCategorySummary {
        var (verified, pending, failed, warn) = (0, 0, 0, 0)
        for row in rows {
            switch row.status {
            case .verified: verified += 1
            case .pending: pending += 1
            case .failed: failed += 1
            case .warn: warn += 1
            }
        }
        return QuantMatrixCategorySummary(category: category, total: rows.count, verified: verified, pending: pending, failed: failed, warn: warn)
    }
}

extension QuantMatrixLedger {
    public func diff(
        from baseline: QuantMatrixLedger,
        thresholds: QuantMatrixRegressionThresholds = QuantMatrixRegressionThresholds()
    ) -> QuantMatrixDiff {
        let baseIndex = indexRows(baseline.rows)
        let candIndex = indexRows(rows)
        let excluded = invalidKeys.union(baseline.invalidKeys)
        var regressions = excluded.map {
            QuantMatrixRegression(key: $0, kind: .invalidEvidence, detail: "duplicate key or invalid Gate C evidence")
        }
        var newlyVerified: [QuantMatrixRowKey] = []
        var addedRows: [QuantMatrixRowKey] = []
        var removedRows: [QuantMatrixRowKey] = []
        for (key, baseRow) in baseIndex where !excluded.contains(key) {
            guard let candRow = candIndex[key] else {
                removedRows.append(key)
                if baseRow.status == .verified {
                    regressions.append(QuantMatrixRegression(key: key, kind: .verifiedRowRemoved, detail: "previously verified row removed"))
                }
                continue
            }
            if baseRow.status != .verified && candRow.status == .verified { newlyVerified.append(key) }
            regressions.append(contentsOf: compareMatchedRow(baseline: baseRow, candidate: candRow, thresholds: thresholds))
        }
        for (key, candRow) in candIndex where baseIndex[key] == nil && !excluded.contains(key) {
            addedRows.append(key)
            if candRow.status == .verified { newlyVerified.append(key) }
        }
        return QuantMatrixDiff(
            regressions: regressions.sorted(), newlyVerified: newlyVerified.sorted(),
            addedRows: addedRows.sorted(), removedRows: removedRows.sorted()
        )
    }

    private func indexRows(_ list: [QuantMatrixRow]) -> [QuantMatrixRowKey: QuantMatrixRow] {
        var map: [QuantMatrixRowKey: QuantMatrixRow] = [:]
        map.reserveCapacity(list.count)
        for row in list { map[row.key] = row }
        return map
    }

    private func compareMatchedRow(
        baseline: QuantMatrixRow, candidate: QuantMatrixRow, thresholds: QuantMatrixRegressionThresholds
    ) -> [QuantMatrixRegression] {
        var found: [QuantMatrixRegression] = []
        let key = candidate.key
        if candidate.status.severityRank < baseline.status.severityRank {
            found.append(QuantMatrixRegression(key: key, kind: .statusDowngraded, detail: "\(baseline.status.rawValue) -> \(candidate.status.rawValue)"))
        }
        if candidate.measurements.fallbackCount > baseline.measurements.fallbackCount {
            found.append(QuantMatrixRegression(
                key: key, kind: .fallbackIntroduced,
                detail: "fallbacks \(baseline.measurements.fallbackCount) -> \(candidate.measurements.fallbackCount)"
            ))
        }
        if candidate.measurements.probeStatus.qualityRank < baseline.measurements.probeStatus.qualityRank {
            found.append(QuantMatrixRegression(
                key: key, kind: .probeRegressed,
                detail: "probe \(baseline.measurements.probeStatus.rawValue) -> \(candidate.measurements.probeStatus.rawValue)"
            ))
        }
        appendNumericRegressions(baseline: baseline, candidate: candidate, thresholds: thresholds, into: &found)
        return found
    }

    private func appendNumericRegressions(
        baseline: QuantMatrixRow, candidate: QuantMatrixRow,
        thresholds: QuantMatrixRegressionThresholds, into found: inout [QuantMatrixRegression]
    ) {
        let key = candidate.key
        let decodeLimit = sanitizedFraction(thresholds.maxDecodeDropFraction)
        if let baseDecode = baseline.measurements.decodeTPS, let candDecode = candidate.measurements.decodeTPS,
           baseDecode.isFinite, candDecode.isFinite, baseDecode > 0, candDecode < baseDecode * (1.0 - decodeLimit) {
            found.append(QuantMatrixRegression(key: key, kind: .decodeSpeedRegression, detail: "decode \(formatMetric(baseDecode)) -> \(formatMetric(candDecode)) tok/s"))
        }
        let prefillLimit = sanitizedFraction(thresholds.maxPrefillDropFraction)
        if let basePrefill = baseline.measurements.prefillTPS, let candPrefill = candidate.measurements.prefillTPS,
           basePrefill.isFinite, candPrefill.isFinite, basePrefill > 0, candPrefill < basePrefill * (1.0 - prefillLimit) {
            found.append(QuantMatrixRegression(key: key, kind: .prefillSpeedRegression, detail: "prefill \(formatMetric(basePrefill)) -> \(formatMetric(candPrefill)) tok/s"))
        }
        let ramLimit = sanitizedFraction(thresholds.maxPeakRAMIncreaseFraction)
        if let baseRAM = baseline.measurements.peakRAMMB, let candRAM = candidate.measurements.peakRAMMB,
           baseRAM.isFinite, candRAM.isFinite, baseRAM > 0, candRAM > baseRAM * (1.0 + ramLimit) {
            found.append(QuantMatrixRegression(key: key, kind: .peakRAMRegression, detail: "peak RAM \(formatMetric(baseRAM, oneDecimal: true)) -> \(formatMetric(candRAM, oneDecimal: true)) MB"))
        }
    }

    private func sanitizedFraction(_ value: Double) -> Double {
        value.isFinite ? max(0.0, value) : 0.0
    }
}

extension QuantMatrixLedger {
    public func renderMarkdown() -> String {
        let rows = assessedRows
        let stats = summarize(rows)
        var lines: [String] = [
            "## \(escapeCell(title)) (\(stats.verified)/\(stats.total) verified)",
            "",
            "- Hardware: \(escapeCell(hardware)) | Updated: `\(escapeCell(updatedAtISO8601))` | Status: \(stats.verified) verified, \(stats.pending) pending, \(stats.warn) warn, \(stats.failed) failed",
        ]
        if rows.isEmpty {
            lines.append("")
            lines.append("_No quantization matrix rows recorded._")
            return lines.joined(separator: "\n")
        }
        for category in QuantMatrixCategory.allCases {
            let group = rows.filter { $0.category == category }
            guard !group.isEmpty else { continue }
            let catStats = stats.stats(for: category)
            lines.append("")
            lines.append("### \(category.sortOrder + 1). \(category.displayTitle) (\(catStats.verified)/\(catStats.total) verified)")
            lines.append("")
            lines.append("| Done | Format | Model | Date | Commit | Status | Decode (tok/s) | Prefill (tok/s) | Probe | Peak RAM (MB) | Fallbacks | Log |")
            lines.append("| --- | --- | --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- |")
            lines.append(contentsOf: group.map(renderRow))
        }
        return lines.joined(separator: "\n")
    }

    private func renderRow(_ row: QuantMatrixRow) -> String {
        let commitText = row.provenance.commitSHA.isEmpty ? "—" : "`\(escapeCell(row.provenance.commitSHA))`"
        let dateText = row.provenance.runDateISO8601.isEmpty ? "—" : escapeCell(row.provenance.runDateISO8601)
        let logText = row.provenance.logPath.flatMap { $0.isEmpty ? nil : "`\(escapeCell($0))`" } ?? "—"
        let columns = [
            row.status.checklistMark,
            "`\(escapeCell(row.formatID))`",
            "`\(escapeCell(row.provenance.modelRepo))`",
            dateText,
            commitText,
            row.status.rawValue,
            row.measurements.decodeTPS.map { formatMetric($0) } ?? "—",
            row.measurements.prefillTPS.map { formatMetric($0) } ?? "—",
            row.measurements.probeStatus.rawValue,
            row.measurements.peakRAMMB.map { formatMetric($0, oneDecimal: true) } ?? "—",
            "\(row.measurements.fallbackCount)",
            logText,
        ]
        return "| " + columns.joined(separator: " | ") + " |"
    }

    private func formatMetric(_ value: Double, oneDecimal: Bool = false) -> String {
        guard value.isFinite else { return "—" }
        let locale = Locale(identifier: "en_US_POSIX")
        return oneDecimal ? String(format: "%.1f", locale: locale, value) : String(format: "%.2f", locale: locale, value)
    }

    private func escapeCell(_ text: String) -> String {
        text.replacingOccurrences(of: "|", with: "\\|")
            .replacingOccurrences(of: "\r\n", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
            .replacingOccurrences(of: "\r", with: " ")
    }
}
