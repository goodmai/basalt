import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 12 — prompt boundaries and alignment telemetry (#1541-#1544, #1561-#1563)")
struct BoundaryAlignmentAuditWave12Tests {
    typealias Record = [String: Any]
    static let issues = [1541, 1542, 1543, 1544, 1561, 1562, 1563]

    static func fixture(_ issue: Int) throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave12/audit-\(issue).json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func verifyDirectAndCompose(_ method: String, data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: method, data: data, compose: false)
        struct Report: Decodable {
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let object = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(object.conformanceStatus == "report-only")
        let direct = object.metrics
        let yaml = try AuditRecords.report(method: method, data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave12.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-\(method)"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"observations\"") && !yaml.contains("\"checkpoints\"") && !yaml.contains("\"records\""))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    @Test("All 7 Wave 12 methods match reference and control metrics across direct and Compose routes", arguments: issues)
    func referenceAndControlParity(_ issue: Int) throws {
        let fixture = try Self.fixture(issue)
        let method = try #require(fixture["method"] as? String)
        let control = try #require(fixture["control"] as? Record)
        for record in [fixture, control] {
            var input = try #require(record["input"] as? Record)
            let expected = try #require(record["expected"] as? [String: Double])
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose(method, data: data)
            for (key, target) in expected {
                let value = try #require(actual[key], "Missing metric '\(key)' for \(method)")
                #expect(abs(value - target) < 1e-10, "\(method).\(key) expected \(target) got \(value)")
            }
            input["unknown"] = true
            let invalid = try JSONSerialization.data(withJSONObject: input)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: method, data: invalid, compose: true)
            }
        }
    }

    @Test("All 7 BoundaryAlignmentAuditMethod cases reject empty and unregistered inputs")
    func rejectEmptyInputs() throws {
        #expect(BoundaryAlignmentAuditMethod.allCases.count == 7)
        let empty = Data("{}".utf8)
        for method in BoundaryAlignmentAuditMethod.allCases {
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: method.rawValue, data: empty, compose: false)
            }
        }
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "unregistered-wave12", data: empty, compose: false)
        }
    }

    @Test("PPO Compose audit rejects impossible KL mean/max pairs and accepts feasible nonnegative bounds (#1561)")
    func ppoComposeKLLowerBoundFeasibility() throws {
        var params: [String: ComposeScalar] = [
            "method": .string("ppo"),
            "revision": .string("ppo-kl-bound"),
            "budget": .int(2),
            "within_budget": .int(2),
            "drift_breached": .int(0),
            "drift_unknown": .int(0),
            "reward_gain_breached": .int(0),
            "zero_update_checkpoints": .int(0),
            "passed": .int(1),
            "kl_budget": .double(1.0),
            "mean_kl": .double(0.0),
            "max_kl": .double(0.5),
            "mean_reward_delta": .double(0.5),
            "max_reward_delta": .double(0.5),
            "total_clipped": .int(0),
            "total_eligible": .int(40),
            "mean_clip_fraction": .double(0.0),
            "max_clip_fraction": .double(0.0),
            "task_observed": .int(0),
            "task_missing": .int(2),
        ]
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params)) == nil)

        params["mean_kl"] = .double(0.25)
        let validWithin = try #require(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params)))
        #expect(abs((validWithin.metrics["mean_kl"] ?? -1) - 0.25) < 1e-12)
        #expect(abs((validWithin.metrics["max_kl"] ?? -1) - 0.5) < 1e-12)

        var breached = params
        breached["budget"] = .int(3)
        breached["within_budget"] = .int(1)
        breached["drift_breached"] = .int(2)
        breached["passed"] = .int(0)
        breached["kl_budget"] = .double(0.1)
        breached["task_missing"] = .int(3)
        breached["max_kl"] = .double(0.5)
        breached["mean_kl"] = .double(0.17)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: breached)) == nil)

        breached["mean_kl"] = .double(0.21)
        let validBreached = try #require(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: breached)))
        #expect(abs((validBreached.metrics["mean_kl"] ?? -1) - 0.21) < 1e-12)
    }
}
