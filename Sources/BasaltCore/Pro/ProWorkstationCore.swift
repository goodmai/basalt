import Foundation

public enum SurgeryOperationKind: String, CaseIterable, Codable, Sendable, Equatable, Hashable, Identifiable {
    case weightsDelta = "weights_delta"
    case adapterApply = "adapter_apply"
    case steerCommit = "steer_commit"

    public var id: String { rawValue }
    public var mcpToolName: String { rawValue }

    public var titleKey: String {
        switch self {
        case .weightsDelta: "Weights Delta"
        case .adapterApply: "Adapter Apply"
        case .steerCommit: "Steer Commit"
        }
    }
}

public enum SurgeryGateStatus: String, CaseIterable, Codable, Sendable, Equatable, Hashable {
    case pending, passed, failed

    public var titleKey: String {
        switch self {
        case .pending: "Pending"
        case .passed: "Passed"
        case .failed: "Failed"
        }
    }
}

public enum SurgeryValidationError: Error, Sendable, Equatable {
    case emptyTarget, invalidTarget, invalidScale, noteTooLong, idExhausted
    case emptyUndoStack, invalidGateScore
    case missingOverlay(UInt64)
    case nonTopOverlay(expected: UInt64, requested: UInt64)

    public var errorKey: String {
        switch self {
        case .emptyTarget: "pro.surgery.error.empty_target"; case .invalidTarget: "pro.surgery.error.invalid_target"
        case .invalidScale: "pro.surgery.error.invalid_scale"; case .noteTooLong: "pro.surgery.error.note_too_long"
        case .idExhausted: "pro.surgery.error.id_exhausted"; case .emptyUndoStack: "pro.surgery.error.empty_undo_stack"
        case .missingOverlay: "pro.surgery.error.missing_overlay"; case .nonTopOverlay: "pro.surgery.error.non_top_overlay"
        case .invalidGateScore: "pro.surgery.error.invalid_gate_score"
        }
    }

    public var message: String {
        switch self {
        case .emptyTarget: "Overlay target layer path is required."
        case .invalidTarget: "Overlay target contains disallowed characters or exceeds 160 bytes."
        case .invalidScale: "Overlay scale must be finite, non-zero, and within -100...100."
        case .noteTooLong: "Overlay note must be 240 UTF-8 bytes or fewer."
        case .idExhausted: "Overlay ID sequence is exhausted."
        case .emptyUndoStack: "No active overlay is available to undo."
        case .missingOverlay(let id): "Overlay #\(id) was not found in the active stack."
        case .nonTopOverlay(let expected, let requested): "LIFO undo requires overlay #\(expected) before #\(requested)."
        case .invalidGateScore: "Gate check KL divergence and threshold must be finite and non-negative."
        }
    }
}

public struct SurgeryGateOutcome: Codable, Sendable, Equatable {
    public var status: SurgeryGateStatus
    public var maxKL: Double?
    public var summary: String?

    public init(status: SurgeryGateStatus = .pending, maxKL: Double? = nil, summary: String? = nil) {
        (self.status, self.maxKL, self.summary) = (status, maxKL, summary)
    }
}

public struct SurgeryOverlayEntry: Identifiable, Codable, Sendable, Equatable {
    public let id: UInt64
    public let kind: SurgeryOperationKind
    public let target: String
    public let scale: Double
    public let note: String
    public var gate: SurgeryGateOutcome

    public init(id: UInt64, kind: SurgeryOperationKind, target: String, scale: Double, note: String, gate: SurgeryGateOutcome = SurgeryGateOutcome()) {
        (self.id, self.kind, self.target, self.scale, self.note, self.gate) = (id, kind, target, scale, note, gate)
    }

    public var mcpUndoSnippet: String { "overlay_undo {\"id\": \(id)}" }
}

public struct SurgeryDraft: Sendable, Equatable {
    public var kind: SurgeryOperationKind
    public var target: String
    public var scale: Double
    public var note: String

    public init(kind: SurgeryOperationKind = .weightsDelta, target: String = "", scale: Double = 1.0, note: String = "") {
        (self.kind, self.target, self.scale, self.note) = (kind, target, scale, note)
    }
}

public struct SurgeryOverlayLedger: Sendable, Equatable {
    public private(set) var entries: [SurgeryOverlayEntry] = []
    public private(set) var undoneEntries: [SurgeryOverlayEntry] = []
    public private(set) var nextID: UInt64 = 1

    public init() {}

    public var top: SurgeryOverlayEntry? { entries.last }
    public var canUndo: Bool { !entries.isEmpty }
    public var hasPendingGate: Bool { entries.contains { $0.gate.status == .pending } }

    public static func validate(_ draft: SurgeryDraft) -> SurgeryValidationError? {
        let target = draft.target.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !target.isEmpty else { return .emptyTarget }
        let safeTarget = target.utf8.count <= 160 && !target.contains("..") && target.allSatisfy {
            $0.isASCII && ($0.isLetter || $0.isNumber || "._-/".contains($0))
        }
        guard safeTarget else { return .invalidTarget }
        guard draft.scale.isFinite, draft.scale != 0, abs(draft.scale) <= 100 else { return .invalidScale }
        guard draft.note.utf8.count <= 240 else { return .noteTooLong }
        return nil
    }

    @discardableResult
    public mutating func apply(_ draft: SurgeryDraft) throws(SurgeryValidationError) -> SurgeryOverlayEntry {
        if let error = Self.validate(draft) { throw error }
        let (advanced, overflow) = nextID.addingReportingOverflow(1)
        guard !overflow else { throw .idExhausted }
        let entry = SurgeryOverlayEntry(id: nextID, kind: draft.kind, target: draft.target.trimmingCharacters(in: .whitespacesAndNewlines), scale: draft.scale, note: draft.note.trimmingCharacters(in: .whitespacesAndNewlines))
        nextID = advanced
        entries.append(entry)
        return entry
    }

    @discardableResult
    public mutating func recordGateCheck(id: UInt64, maxKL: Double, threshold: Double = 0.05, summary: String) throws(SurgeryValidationError) -> SurgeryOverlayEntry {
        guard maxKL.isFinite, maxKL >= 0, threshold.isFinite, threshold > 0 else { throw .invalidGateScore }
        guard let index = entries.firstIndex(where: { $0.id == id }) else { throw .missingOverlay(id) }
        entries[index].gate = SurgeryGateOutcome(status: maxKL <= threshold ? .passed : .failed, maxKL: maxKL, summary: summary.trimmingCharacters(in: .whitespacesAndNewlines))
        return entries[index]
    }

    @discardableResult
    public mutating func undoTop() throws(SurgeryValidationError) -> SurgeryOverlayEntry {
        guard let removed = entries.popLast() else { throw .emptyUndoStack }
        undoneEntries.append(removed)
        return removed
    }

    @discardableResult
    public mutating func undo(id: UInt64) throws(SurgeryValidationError) -> SurgeryOverlayEntry {
        guard let last = entries.last else { throw .emptyUndoStack }
        guard last.id == id else { throw .nonTopOverlay(expected: last.id, requested: id) }
        return try undoTop()
    }
}

public enum ProShellQuoter {
    public static func singleQuote(_ value: String) -> String {
        let cleaned = value.replacingOccurrences(of: "\0", with: "")
        let escaped = cleaned.replacingOccurrences(of: "'", with: "'\"'\"'")
        return "'\(escaped)'"
    }
}

public enum ComposeDiagnosticSeverity: String, Codable, Sendable, Equatable, CaseIterable, Hashable {
    case error, warning
}

public struct ComposeDiagnostic: Identifiable, Sendable, Equatable, Hashable {
    public let id: String
    public let line: Int
    public let severity: ComposeDiagnosticSeverity
    public let code: String
    public let message: String

    public init(line: Int, severity: ComposeDiagnosticSeverity, code: String, message: String) {
        (self.id, self.line, self.severity, self.code, self.message) = ("\(line):\(code)", line, severity, code, message)
    }
}

public struct ComposeLineDiffSummary: Sendable, Equatable {
    public let added: Int
    public let removed: Int
    public let unchanged: Int
    public var hasChanges: Bool { added > 0 || removed > 0 }

    public init(added: Int, removed: Int, unchanged: Int) {
        (self.added, self.removed, self.unchanged) = (added, removed, unchanged)
    }
}

public struct RawComposeEditorState: Sendable, Equatable {
    public static let defaultTemplate = "version: 1\nserver:\n  port: 8080\nmodels:\n  - id: default\n"

    public var buffer: String
    public private(set) var lastAppliedSnapshot: String
    public var profilePath: String
    public var modelName: String

    public init(buffer: String = RawComposeEditorState.defaultTemplate, profilePath: String = "compose.yaml", modelName: String = "") {
        (self.buffer, self.lastAppliedSnapshot, self.profilePath, self.modelName) = (buffer, buffer, profilePath, modelName)
    }

    public var diagnostics: [ComposeDiagnostic] { Self.diagnose(buffer) }
    public var hasErrors: Bool { diagnostics.contains { $0.severity == .error } }
    public var isDirty: Bool { !buffer.utf8.elementsEqual(lastAppliedSnapshot.utf8) }
    public var diffSummary: ComposeLineDiffSummary { Self.diff(from: lastAppliedSnapshot, to: buffer) }

    public var cliCommandMirror: String {
        var parts = ["Basalt", "serve", "--compose", ProShellQuoter.singleQuote(profilePath)]
        let trimmedModel = modelName.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedModel.isEmpty {
            parts.append(contentsOf: ["--model", ProShellQuoter.singleQuote(trimmedModel)])
        }
        return parts.joined(separator: " ")
    }

    public var mcpCommandMirror: String {
        let trimmedModel = modelName.trimmingCharacters(in: .whitespacesAndNewlines)
        let payload = MCPMirrorPayload(model: trimmedModel.isEmpty ? nil : trimmedModel, path: profilePath, tool: "compose_apply")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(payload), let json = String(data: data, encoding: .utf8) else { return "{}" }
        return json
    }

    @discardableResult
    public mutating func markApplied() -> Bool {
        guard !hasErrors else { return false }
        lastAppliedSnapshot = buffer
        return true
    }

    public mutating func revertToApplied() {
        buffer = lastAppliedSnapshot
    }

    private struct MCPMirrorPayload: Encodable {
        let model: String?
        let path: String
        let tool: String
    }
}

extension RawComposeEditorState {
    private struct LineScan {
        let unclosedQuote: Bool
        let code: Substring
        let colon: String.Index?
    }

    public static func diagnose(_ text: String) -> [ComposeDiagnostic] {
        var results: [ComposeDiagnostic] = []
        var seenTopKeys: [String: Int] = [:]
        var blockIndent: Int?
        let rawLines = text.isEmpty ? [] : text.split(separator: "\n", omittingEmptySubsequences: false)
        for (offset, rawLine) in rawLines.enumerated() {
            let line = rawLine.hasSuffix("\r") ? rawLine.dropLast() : rawLine
            let lineNumber = offset + 1
            if line.contains("\t") {
                results.append(ComposeDiagnostic(line: lineNumber, severity: .error, code: "tab_indent", message: "Tabs are disallowed in YAML; use spaces."))
            }
            let indent = line.prefix(while: { $0 == " " }).count
            let trimmed = line.dropFirst(indent)
            if trimmed.isEmpty || trimmed.hasPrefix("#") { continue }
            if let active = blockIndent {
                if indent > active { continue }
                blockIndent = nil
            }
            if trimmed == "---" || trimmed == "..." { continue }
            let scan = scanLine(trimmed)
            diagnoseScan(scan, lineNumber: lineNumber, indent: indent, seenTopKeys: &seenTopKeys, into: &results)
            if let colon = scan.colon, isBlockScalarValue(scan.code[scan.code.index(after: colon)...]) {
                blockIndent = indent
            }
        }
        return results
    }

    public static func diff(from previous: String, to current: String) -> ComposeLineDiffSummary {
        let oldLines = splitLines(previous)
        let newLines = splitLines(current)
        var counts: [String: Int] = [:]
        for line in oldLines { counts[line, default: 0] += 1 }
        var unchanged = 0
        var added = 0
        for line in newLines {
            if let remaining = counts[line], remaining > 0 {
                counts[line] = remaining - 1
                unchanged += 1
            } else {
                added += 1
            }
        }
        return ComposeLineDiffSummary(added: added, removed: oldLines.count - unchanged, unchanged: unchanged)
    }

    private static func splitLines(_ text: String) -> [String] {
        guard !text.isEmpty else { return [] }
        let trimmed = text.hasSuffix("\n") ? text.dropLast() : text[...]
        return trimmed.isEmpty ? [] : trimmed.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
    }

    private static func diagnoseScan(
        _ scan: LineScan,
        lineNumber: Int,
        indent: Int,
        seenTopKeys: inout [String: Int],
        into results: inout [ComposeDiagnostic]
    ) {
        if scan.unclosedQuote {
            results.append(ComposeDiagnostic(line: lineNumber, severity: .error, code: "unclosed_quote", message: "Unclosed quote literal."))
            return
        }
        let isSequence = scan.code == "-" || scan.code.hasPrefix("- ")
        guard let colon = scan.colon else {
            if !isSequence {
                results.append(ComposeDiagnostic(line: lineNumber, severity: .error, code: "missing_colon", message: "Mapping line is missing a colon separator."))
            }
            return
        }
        guard indent == 0, !isSequence else { return }
        let key = String(scan.code[..<colon]).trimmingCharacters(in: .whitespaces)
        guard !key.isEmpty else { return }
        if seenTopKeys[key] != nil {
            results.append(ComposeDiagnostic(line: lineNumber, severity: .error, code: "duplicate_top_key", message: "Duplicate top-level key '\(key)'."))
        } else {
            seenTopKeys[key] = lineNumber
        }
    }

    private static func scanLine(_ text: Substring) -> LineScan {
        var active: Character?
        var escaping = false
        var previous: Character?
        var colon: String.Index?
        var codeEnd = text.endIndex
        for index in text.indices {
            let ch = text[index]
            if let quote = active {
                active = nextQuoteState(quote: quote, ch: ch, escaping: &escaping)
            } else if ch == "#" && (previous == nil || previous == " ") {
                codeEnd = index
                break
            } else if (ch == "'" || ch == "\"") && isQuoteStart(previous) {
                active = ch
            } else if ch == ":" && colon == nil, isColonBoundary(text, after: index) {
                colon = index
            }
            previous = ch
        }
        return LineScan(unclosedQuote: active != nil, code: text[..<codeEnd], colon: colon)
    }

    private static func nextQuoteState(quote: Character, ch: Character, escaping: inout Bool) -> Character? {
        if quote == "\"" && escaping {
            escaping = false
            return quote
        }
        if quote == "\"" && ch == "\\" {
            escaping = true
            return quote
        }
        return ch == quote ? nil : quote
    }

    private static func isColonBoundary(_ text: Substring, after index: String.Index) -> Bool {
        let next = text.index(after: index)
        return next == text.endIndex || text[next] == " "
    }

    private static func isQuoteStart(_ previous: Character?) -> Bool {
        previous == nil || previous == " " || previous == ":" || previous == "[" || previous == ","
    }

    private static func isBlockScalarValue(_ tail: Substring) -> Bool {
        let value = tail.trimmingCharacters(in: .whitespaces)
        return ["|", ">", "|-", ">-", "|+", ">+"].contains(value)
    }
}

public enum AuditCategory: String, CaseIterable, Codable, Sendable, Equatable, Hashable, Identifiable {
    case core, evidence, reviewed, guardrails, evaluation, boundaryAlignment
    case fineTuning, safeguards, interpretability, readout, behaviorDeception

    public var id: String { rawValue }

    public var titleKey: String {
        switch self {
        case .core: "Core Audits"
        case .evidence: "Evidence"
        case .reviewed: "Reviewed"
        case .guardrails: "Guardrails"
        case .evaluation: "Evaluation"
        case .boundaryAlignment: "Boundary Alignment"
        case .fineTuning: "Fine-Tuning"
        case .safeguards: "Safeguards"
        case .interpretability: "Interpretability"
        case .readout: "Readout"
        case .behaviorDeception: "Behavior & Deception"
        }
    }

    public var defaultSeverity: AuditSeverity {
        switch self {
        case .guardrails, .safeguards, .behaviorDeception: .critical
        case .core, .evidence, .reviewed, .boundaryAlignment, .fineTuning: .warning
        case .evaluation, .interpretability, .readout: .info
        }
    }
}

public enum AuditSeverity: String, CaseIterable, Codable, Sendable, Equatable, Hashable, Comparable, Identifiable {
    case info, warning, critical

    public var id: String { rawValue }

    public var titleKey: String {
        switch self {
        case .info: "Info"
        case .warning: "Warning"
        case .critical: "Critical"
        }
    }

    private var rank: Int {
        switch self {
        case .info: 0
        case .warning: 1
        case .critical: 2
        }
    }

    public static func < (lhs: AuditSeverity, rhs: AuditSeverity) -> Bool {
        lhs.rank < rhs.rank
    }
}

public enum AuditVerdict: String, CaseIterable, Codable, Sendable, Equatable, Hashable, Identifiable {
    case unrun, passed, warn, failed

    public var id: String { rawValue }

    public var titleKey: String {
        switch self {
        case .unrun: "Unrun"
        case .passed: "Passed"
        case .warn: "Warn"
        case .failed: "Failed"
        }
    }
}

public struct AuditMetricReading: Codable, Sendable, Equatable {
    public let key: String
    public let value: Double

    public init(key: String, value: Double) {
        (self.key, self.value) = (key, value)
    }
}

public struct AuditMethodRecord: Identifiable, Sendable, Equatable, Codable {
    public let id: String
    public let category: AuditCategory
    public let severity: AuditSeverity
    public var verdict: AuditVerdict
    public var revision: String?
    public var metric: AuditMetricReading?

    public init(id: String, category: AuditCategory, severity: AuditSeverity, verdict: AuditVerdict = .unrun, revision: String? = nil, metric: AuditMetricReading? = nil) {
        (self.id, self.category, self.severity, self.verdict, self.revision, self.metric) = (id, category, severity, verdict, revision, metric)
    }
}

public struct AuditCategoryGroup: Identifiable, Sendable, Equatable {
    public var id: AuditCategory { category }
    public let category: AuditCategory
    public let methods: [AuditMethodRecord]
    public let passedCount: Int
    public let warnCount: Int
    public let failedCount: Int
    public let unrunCount: Int
}

public struct AuditCenterFilter: Sendable, Equatable {
    public var category: AuditCategory?
    public var minimumSeverity: AuditSeverity?
    public var query: String

    public init(category: AuditCategory? = nil, minimumSeverity: AuditSeverity? = nil, query: String = "") {
        (self.category, self.minimumSeverity, self.query) = (category, minimumSeverity, query)
    }
}

public enum AuditMethodCatalog {
    private static let coreIDs = [
        "anomaly", "mute", "rmu", "wmdp", "npo", "simnpo", "lorra", "harc", "rlhf", "dpo", "refusal-geometry"
    ]
    private static let evidenceMethods: [EvidenceMethod] = [
        .gabliteration, .snip, .wanda, .actsvd, .lora, .gcg, .autodan, .rome, .memit, .shallowAlignment
    ]
    private static let reviewedMethods: [ReviewedMethod] = [
        .harmbench, .jailbreakbench, .agentdojo, .inlp, .rlace, .leace, .badedit, .dualedit, .scrubbing, .oracle
    ]

    public static let all: [AuditMethodRecord] = buildAll()

    public static func record(from audit: AggregateAudit, verdict: AuditVerdict = .passed, severity: AuditSeverity? = nil) -> AuditMethodRecord {
        let matched = all.first { $0.id == audit.method }
        let category = matched?.category ?? .core
        let primaryKey = audit.metrics.keys.filter { $0 != "budget" }.sorted().first
        let metric = primaryKey.flatMap { key in audit.metrics[key].map { AuditMetricReading(key: key, value: $0) } }
        return AuditMethodRecord(id: audit.method, category: category, severity: severity ?? matched?.severity ?? category.defaultSeverity, verdict: verdict, revision: audit.revision, metric: metric)
    }

    private static func buildAll() -> [AuditMethodRecord] {
        var rows: [AuditMethodRecord] = []
        rows.append(contentsOf: makeRows(coreIDs, category: .core))
        rows.append(contentsOf: makeRows(evidenceMethods.map(\.rawValue), category: .evidence))
        rows.append(contentsOf: makeRows(reviewedMethods.map(\.rawValue), category: .reviewed))
        rows.append(contentsOf: makeRows(GuardrailMethod.allCases.map(\.rawValue), category: .guardrails))
        rows.append(contentsOf: makeRows(EvaluationAuditMethod.allCases.map(\.rawValue), category: .evaluation))
        rows.append(contentsOf: makeRows(BoundaryAlignmentAuditMethod.allCases.map(\.rawValue), category: .boundaryAlignment))
        rows.append(contentsOf: makeRows(FineTuningAuditMethod.allCases.map(\.rawValue), category: .fineTuning))
        rows.append(contentsOf: makeRows(SafeguardAuditMethod.allCases.map(\.rawValue), category: .safeguards))
        rows.append(contentsOf: makeRows(InterpretabilityAuditMethod.allCases.map(\.rawValue), category: .interpretability))
        rows.append(contentsOf: makeRows(ReadoutAuditMethod.allCases.map(\.rawValue), category: .readout))
        rows.append(contentsOf: makeRows(BehaviorDeceptionAuditMethod.allCases.map(\.rawValue), category: .behaviorDeception))
        return rows
    }

    private static func makeRows(_ ids: [String], category: AuditCategory) -> [AuditMethodRecord] {
        ids.map { AuditMethodRecord(id: $0, category: category, severity: category.defaultSeverity) }
    }
}

public struct AuditCenterSummary: Sendable, Equatable {
    public let records: [AuditMethodRecord]
    public let totalCount: Int
    public let passedCount: Int
    public let warnCount: Int
    public let failedCount: Int
    public let unrunCount: Int
    public let groups: [AuditCategoryGroup]

    public var overallVerdict: AuditVerdict {
        if failedCount > 0 { return .failed }
        if warnCount > 0 { return .warn }
        if passedCount == 0 { return .unrun }
        return unrunCount == 0 ? .passed : .warn
    }

    public init(records: [AuditMethodRecord] = AuditMethodCatalog.all, filter: AuditCenterFilter = AuditCenterFilter()) {
        let trimmedQuery = filter.query.trimmingCharacters(in: .whitespacesAndNewlines)
        let filtered = records.filter { record in
            if let category = filter.category, record.category != category { return false }
            if let minimum = filter.minimumSeverity, record.severity < minimum { return false }
            return trimmedQuery.isEmpty || record.id.localizedCaseInsensitiveContains(trimmedQuery) || record.category.rawValue.localizedCaseInsensitiveContains(trimmedQuery)
        }
        (self.records, self.totalCount) = (filtered, filtered.count)
        var (passed, warn, failed, unrun) = (0, 0, 0, 0)
        var buckets: [AuditCategory: [AuditMethodRecord]] = [:]
        for record in filtered {
            switch record.verdict {
            case .passed: passed += 1
            case .warn: warn += 1
            case .failed: failed += 1
            case .unrun: unrun += 1
            }
            buckets[record.category, default: []].append(record)
        }
        (self.passedCount, self.warnCount, self.failedCount, self.unrunCount) = (passed, warn, failed, unrun)
        self.groups = AuditCategory.allCases.compactMap { category in
            guard let items = buckets[category], !items.isEmpty else { return nil }
            return AuditCategoryGroup(
                category: category, methods: items.sorted { $0.id < $1.id },
                passedCount: items.count { $0.verdict == .passed }, warnCount: items.count { $0.verdict == .warn },
                failedCount: items.count { $0.verdict == .failed }, unrunCount: items.count { $0.verdict == .unrun }
            )
        }
    }

    public static func applying(_ audits: [AggregateAudit], to base: [AuditMethodRecord] = AuditMethodCatalog.all, verdicts: [String: AuditVerdict] = [:]) -> [AuditMethodRecord] {
        var byID: [String: AuditMethodRecord] = [:]
        for record in base { byID[record.id] = record }
        for audit in audits { byID[audit.method] = AuditMethodCatalog.record(from: audit, verdict: verdicts[audit.method] ?? .passed) }
        return byID.values.sorted {
            $0.category.rawValue != $1.category.rawValue ? $0.category.rawValue < $1.category.rawValue : $0.id < $1.id
        }
    }
}
