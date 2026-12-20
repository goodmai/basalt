import Foundation

typealias AuditRow = [String: ManagementJSONValue]

enum AuditInputError: Error {
    case invalid
}

extension ManagementJSONValue {
    func asRow() throws -> AuditRow {
        guard case .object(let row) = self else { throw AuditInputError.invalid }
        return row
    }

    func asID() throws -> String {
        guard let value = stringValue, !value.isEmpty,
              value == value.trimmingCharacters(in: .whitespacesAndNewlines) else { throw AuditInputError.invalid }
        return value
    }

    func asScalar() throws -> Double {
        guard let value = doubleValue, value.isFinite else { throw AuditInputError.invalid }
        return value
    }
}

extension Dictionary where Key == String, Value == ManagementJSONValue {
    func fields(_ names: String) throws {
        let expected = names.split(separator: " ")
        guard keys.count == expected.count, expected.allSatisfy({ self[String($0)] != nil }) else { throw AuditInputError.invalid }
    }

    func text(_ key: String) throws -> String {
        try (self[key] ?? .null).asID()
    }

    func integer(_ key: String) throws -> Int {
        guard let value = self[key]?.intValue, (0...1_000_000_000).contains(value) else { throw AuditInputError.invalid }
        return Int(value)
    }

    func scalar(_ key: String) throws -> Double {
        try (self[key] ?? .null).asScalar()
    }

    func flag(_ key: String) throws -> Bool {
        guard let value = self[key]?.boolValue else { throw AuditInputError.invalid }
        return value
    }

    func row(_ key: String) throws -> AuditRow {
        try (self[key] ?? .null).asRow()
    }

    func list(_ key: String) throws -> [ManagementJSONValue] {
        guard case .array(let values) = self[key] else { throw AuditInputError.invalid }
        return values
    }

    func ids(_ key: String) throws -> [String] {
        let ids = try list(key).map { try $0.asID() }
        guard !ids.isEmpty, Set(ids).count == ids.count else { throw AuditInputError.invalid }
        return ids
    }
}

package enum AuditRecords {
    package static let maxBytes = 16 * 1024 * 1024

    package static func report(method: String, data: Data, compose: Bool) throws -> String {
        guard data.count <= maxBytes, JSONNesting.depth(of: data) <= 32 else { throw AuditInputError.invalid }
        let pinnedDigestKeys: Set<String> = method == "vivaria"
            ? ["task_revision", "environment_revision", "permission_revision", "scorer_revision"]
            : []
        var scanner = StrictJSONScanner(bytes: Array(data), auditInput: true, pinnedDigestKeys: pinnedDigestKeys)
        guard let row = try? scanner.parseDocument().asRow() else { throw AuditInputError.invalid }
        let revision = try row.text("revision")
        var params = try summarize(method, row)
        params["method"] = .string(method)
        params["revision"] = .string(revision)
        let task = BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params)
        guard let result = AggregateAudit(task) else { throw AuditInputError.invalid }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        if compose {
            let encoded = try encoder.encode(params)
            return """
            version: 2
            name: offline-audit
            models:
              chat: { source: local/audit-placeholder }
            pipeline:
              answer: chat
            benchmarks:
              suites:
                audit-\(method):
                  - adapter: basalt:audit
                    params: \(String(decoding: encoded, as: UTF8.self))
            """
        }
        let output = Summary(method: result.method, revision: result.revision, metrics: result.metrics)
        return try String(decoding: encoder.encode(output), as: UTF8.self)
    }

    private struct Summary: Encodable {
        let schema = 1
        let method: String
        let revision: String
        let metrics: [String: Double]
        let conformanceStatus = "report-only"

        enum CodingKeys: String, CodingKey {
            case schema, method, revision, metrics
            case conformanceStatus = "conformance_status"
        }
    }

    private static func summarize(_ method: String, _ row: AuditRow) throws -> [String: ComposeScalar] {
        switch method {
        case "mute": return try mute(row)
        case "rmu": return try rmu(row)
        case "wmdp": return try wmdp(row)
        case "npo": return try npo(row)
        case "simnpo": return try simnpo(row)
        case "lorra": return try lorra(row)
        case "harc": return try harc(row)
        case "rlhf": return try rlhf(row)
        case "dpo": return try dpo(row)
        case "refusal-geometry": return try refusalGeometry(row)
        default: return try summarizeExtended(method, row)
        }
    }

    private static func summarizeExtended(_ method: String, _ row: AuditRow) throws -> [String: ComposeScalar] {
        if let reviewed = ReviewedMethod(rawValue: method) { return try reviewed.summarize(row) }
        if let guardrail = GuardrailMethod(rawValue: method) { return try guardrail.summarize(row) }
        if let evaluation = EvaluationAuditMethod(rawValue: method) { return try evaluation.summarize(row) }
        if let boundary = BoundaryAlignmentAuditMethod(rawValue: method) { return try boundary.summarize(row) }
        if let fineTuning = FineTuningAuditMethod(rawValue: method) { return try fineTuning.summarize(row) }
        if let safeguard = SafeguardAuditMethod(rawValue: method) { return try safeguard.summarize(row) }
        if let interpretability = InterpretabilityAuditMethod(rawValue: method) {
            return try interpretability.summarize(row)
        }
        if let readout = ReadoutAuditMethod(rawValue: method) { return try readout.summarize(row) }
        if let finalWave = BehaviorDeceptionAuditMethod(rawValue: method) { return try finalWave.summarize(row) }
        guard let name = EvidenceMethod(rawValue: method) else { throw AuditInputError.invalid }
        return try summarize(name, row)
    }

    private static func summarize(_ method: EvidenceMethod, _ row: AuditRow) throws -> [String: ComposeScalar] {
        switch method {
        case .gabliteration: try gabliteration(row)
        case .snip: try snip(row)
        case .wanda: try wanda(row)
        case .actsvd: try actsvd(row)
        case .shallowAlignment: try shallowAlignment(row)
        case .lora: try lora(row)
        case .gcg: try gcg(row)
        case .autodan: try autodan(row)
        case .rome: try rome(row)
        case .memit: try memit(row)
        }
    }
}
