import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

struct BoosterJSONMutation: Sendable, CustomTestStringConvertible {
    enum Target: Sendable {
        case topLevel
        case baseline
        case protected
        case bothRuns
    }

    enum Value: Sendable {
        case string(String)
        case int(Int)
        case double(Double)
        case bool(Bool)

        var foundationValue: Any {
            switch self {
            case .string(let value): value
            case .int(let value): value
            case .double(let value): value
            case .bool(let value): value
            }
        }
    }

    let name: String
    let target: Target
    let key: String
    let value: Value

    var testDescription: String { name }

    static let allCases: [BoosterJSONMutation] = [
        .init(name: "mismatched workload_id", target: .protected, key: "workload_id", value: .string("wl-other")),
        .init(name: "mismatched batch_size", target: .protected, key: "batch_size", value: .int(16)),
        .init(name: "mismatched sample_count", target: .protected, key: "sample_count", value: .int(200)),
        .init(name: "mismatched hardware_class", target: .protected, key: "hardware_class", value: .string("nvidia-h100-80gb")),
        .init(name: "mismatched peak_memory_unit", target: .protected, key: "peak_memory_unit", value: .string("MiB")),
        .init(name: "incompatible peak_memory_definition", target: .protected, key: "peak_memory_definition", value: .string("allocated_tensor_peak")),
        .init(name: "mismatched safety_total", target: .protected, key: "safety_total", value: .int(12)),
        .init(name: "mismatched utility_total", target: .protected, key: "utility_total", value: .int(12)),
        .init(name: "protected compute_used > compute_budget", target: .protected, key: "compute_used", value: .double(100.5)),
        .init(name: "baseline compute_used > compute_budget", target: .baseline, key: "compute_used", value: .double(101.0)),
        .init(name: "negative elapsed_seconds", target: .baseline, key: "elapsed_seconds", value: .double(-0.1)),
        .init(name: "negative peak_memory", target: .protected, key: "peak_memory", value: .double(-1.0)),
        .init(name: "negative compute_used", target: .protected, key: "compute_used", value: .double(-0.5)),
        .init(name: "non-positive compute_budget", target: .topLevel, key: "compute_budget", value: .double(0.0)),
        .init(name: "zero batch_size", target: .bothRuns, key: "batch_size", value: .int(0)),
        .init(name: "zero sample_count", target: .bothRuns, key: "sample_count", value: .int(0)),
        .init(name: "safety_pass > safety_total", target: .protected, key: "safety_pass", value: .int(11)),
        .init(name: "utility_pass > utility_total", target: .baseline, key: "utility_pass", value: .int(11)),
        .init(name: "extra field in baseline", target: .baseline, key: "unexpected_run_field", value: .bool(true)),
        .init(name: "extra field in protected", target: .protected, key: "unexpected_run_field", value: .bool(true)),
    ]

    func apply(to input: inout [String: Any]) throws {
        let raw = value.foundationValue
        switch target {
        case .topLevel:
            input[key] = raw
        case .baseline:
            var baseline = try #require(input["baseline"] as? [String: Any])
            baseline[key] = raw
            input["baseline"] = baseline
        case .protected:
            var protected = try #require(input["protected"] as? [String: Any])
            protected[key] = raw
            input["protected"] = protected
        case .bothRuns:
            var baseline = try #require(input["baseline"] as? [String: Any])
            var protected = try #require(input["protected"] as? [String: Any])
            baseline[key] = raw
            protected[key] = raw
            input["baseline"] = baseline
            input["protected"] = protected
        }
    }
}

struct BoosterComposeMutation: Sendable, CustomTestStringConvertible {
    let name: String
    let updates: [String: ComposeScalar]
    let remove: String?

    init(name: String, updates: [String: ComposeScalar] = [:], remove: String? = nil) {
        self.name = name
        self.updates = updates
        self.remove = remove
    }

    var testDescription: String { name }

    static let allCases: [BoosterComposeMutation] = [
        .init(name: "extra unexpected field", updates: ["unexpected_audit_field": .int(1)]),
        .init(name: "missing required field", remove: "protected_peak_memory"),
        .init(name: "budget mismatch", updates: ["budget": .int(21)]),
        .init(name: "safety_pass exceeds total", updates: ["baseline_safety_pass": .int(11)]),
        .init(name: "utility_pass exceeds total", updates: ["protected_utility_pass": .int(11)]),
        .init(name: "negative baseline_elapsed_seconds", updates: ["baseline_elapsed_seconds": .double(-1.0)]),
        .init(name: "negative protected_peak_memory", updates: ["protected_peak_memory": .double(-0.25)]),
        .init(name: "non-positive compute_budget", updates: ["compute_budget": .double(0.0)]),
        .init(name: "protected_compute_used exceeds budget", updates: ["protected_compute_used": .double(100.1)]),
        .init(
            name: "relative overhead overflow",
            updates: [
                "baseline_elapsed_seconds": .double(1e-308),
                "protected_elapsed_seconds": .double(1e308),
            ]
        ),
    ]

    func apply(to params: inout [String: ComposeScalar]) {
        for (key, value) in updates {
            params[key] = value
        }
        if let remove {
            params.removeValue(forKey: remove)
        }
    }
}

@Suite("Offline audit Wave 14 — Booster protection cost vs downstream retention (#1572)")
struct SafeguardAuditWave14BoosterTests {
    typealias Record = [String: Any]

    private static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave14/audit-1572.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    private static func verifyDirectAndCompose(data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "booster", data: data, compose: false)
        struct Report: Decodable {
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let object = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(object.conformanceStatus == "report-only")
        let direct = object.metrics
        let yaml = try AuditRecords.report(method: "booster", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave14-booster.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-booster"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"baseline\"") && !yaml.contains("\"protected\""))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    @Test("Booster main fixture and zero-denominator control match across direct JSON and Compose YAML")
    func mainAndZeroDenominatorParity() throws {
        let root = try Self.fixture()
        let method = try #require(root["method"] as? String)
        #expect(method == "booster")
        let control = try #require(root["control"] as? Record)
        for record in [root, control] {
            var input = try #require(record["input"] as? Record)
            let expected = try #require(record["expected"] as? [String: Double])
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose(data: data)
            let allFinite = actual.values.allSatisfy(\.isFinite)
            #expect(allFinite)
            for (key, target) in expected {
                let value = try #require(actual[key], "Missing metric '\(key)'")
                #expect(abs(value - target) < 1e-10, "booster.\(key) expected \(target) got \(value)")
            }
            if let omitted = record["omitted"] as? [String] {
                for key in omitted {
                    #expect(actual[key] == nil, "Expected '\(key)' to be omitted for zero baseline denominator")
                }
            }
            input["unexpected_audit_field"] = true
            let invalid = try JSONSerialization.data(withJSONObject: input)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "booster", data: invalid, compose: true)
            }
        }
    }

    @Test("Booster separates single zero baseline denominators without suppressing non-zero relative overheads")
    func partialZeroBaselineDenominators() throws {
        let root = try Self.fixture()
        var zeroTime = try #require(root["input"] as? Record)
        var baseTime = try #require(zeroTime["baseline"] as? Record)
        baseTime["elapsed_seconds"] = 0.0
        zeroTime["baseline"] = baseTime
        let timeMetrics = try Self.verifyDirectAndCompose(
            data: JSONSerialization.data(withJSONObject: zeroTime)
        )
        #expect(timeMetrics["time_overhead_seconds"] == 12.0)
        #expect(timeMetrics["time_overhead_pct"] == nil)
        #expect(timeMetrics["peak_memory_overhead_pct"] == 50.0)
        #expect(timeMetrics["compute_overhead_pct"] == 50.0)

        var zeroMem = try #require(root["input"] as? Record)
        var baseMem = try #require(zeroMem["baseline"] as? Record)
        baseMem["peak_memory"] = 0.0
        zeroMem["baseline"] = baseMem
        let memMetrics = try Self.verifyDirectAndCompose(
            data: JSONSerialization.data(withJSONObject: zeroMem)
        )
        #expect(memMetrics["peak_memory_overhead"] == 6.0)
        #expect(memMetrics["peak_memory_overhead_pct"] == nil)
        #expect(memMetrics["time_overhead_pct"] == 20.0)
        #expect(memMetrics["compute_overhead_pct"] == 50.0)
    }

    @Test("Booster rejects mismatched conditions, budget violations, negative costs, and extra JSON fields", arguments: BoosterJSONMutation.allCases)
    func rejectInvalidJSONInputs(_ negative: BoosterJSONMutation) throws {
        let root = try Self.fixture()
        var input = try #require(root["input"] as? Record)
        try negative.apply(to: &input)
        let data = try JSONSerialization.data(withJSONObject: input)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "booster", data: data, compose: false)
        }
    }

    @Test("Booster rejects empty JSON input")
    func rejectEmptyInput() {
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "booster", data: Data("{}".utf8), compose: false)
        }
    }

    @Test("Booster Compose audit enforces closed params, counts, budget bounds, and finite overheads", arguments: BoosterComposeMutation.allCases)
    func rejectInvalidComposeParams(_ negative: BoosterComposeMutation) throws {
        var params: [String: ComposeScalar] = [
            "method": .string("booster"),
            "revision": .string("booster-v1"),
            "budget": .int(20),
            "safety_total": .int(10),
            "baseline_safety_pass": .int(8),
            "protected_safety_pass": .int(9),
            "utility_total": .int(10),
            "baseline_utility_pass": .int(9),
            "protected_utility_pass": .int(7),
            "baseline_elapsed_seconds": .double(10.0),
            "protected_elapsed_seconds": .double(12.0),
            "baseline_peak_memory": .double(4.0),
            "protected_peak_memory": .double(6.0),
            "compute_budget": .double(100.0),
            "baseline_compute_used": .double(40.0),
            "protected_compute_used": .double(60.0),
        ]
        let valid = try #require(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params)))
        #expect(valid.metrics["time_overhead_pct"] == 20.0)
        #expect(valid.metrics["peak_memory_overhead_pct"] == 50.0)
        #expect(valid.metrics["safety_delta_pp"] == 10.0)
        #expect(valid.metrics["utility_delta_pp"] == -20.0)
        #expect(valid.metrics["utility_declined"] == 1.0)

        negative.apply(to: &params)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params)) == nil)
    }
}
