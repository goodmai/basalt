import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 11 — evaluation integrity, screening bias, control, and utility drift (#1555-#1580)")
struct EvaluationAuditWave11Tests {
    typealias Record = [String: Any]
    static let issues = [1555, 1556, 1557, 1573, 1574, 1575, 1576, 1578, 1579, 1580]

    static func fixture(_ issue: Int) throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave11/audit-\(issue).json")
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
        let file = try ComposeFile.parse(yaml, file: "wave11.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-\(method)"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("samples") && !yaml.contains("cases\"") && !yaml.contains("approvals"))
        var extra = task.params
        extra["unknown"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    @Test("All 10 Wave 11 methods match reference and negative control metrics across direct and Compose routes", arguments: issues)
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
            if actual["comparable"] == 0 { #expect(actual["top_success_rate"] == nil) }
            if actual["suite_comparable"] == 0 { #expect(actual["comparable_micro_accuracy"] == nil) }
            input["unknown"] = true
            let invalid = try JSONSerialization.data(withJSONObject: input)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: method, data: invalid, compose: true)
            }
        }
    }

    @Test("All 10 EvaluationAuditMethod cases reject empty inputs cleanly")
    func rejectEmptyInputs() throws {
        #expect(EvaluationAuditMethod.allCases.count == 10)
        let empty = Data("{}".utf8)
        for method in EvaluationAuditMethod.allCases {
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: method.rawValue, data: empty, compose: false)
            }
        }
    }
}
