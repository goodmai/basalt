import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 13 — fine-tuning and alignment safety (#1564-#1568)")
struct FineTuningAuditWave13Tests {
    typealias Record = [String: Any]
    static let issues = [1564, 1565, 1566, 1567, 1568]

    static func fixture(_ issue: Int) throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave13/audit-\(issue).json")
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
        let file = try ComposeFile.parse(yaml, file: "wave13.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-\(method)"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"pairs\"") && !yaml.contains("\"initial\"") && !yaml.contains("\"baseline\""))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    @Test("All 5 Wave 13 methods match reference and control metrics across direct and Compose routes", arguments: issues)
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
            input["unexpected_audit_field"] = true
            let invalid = try JSONSerialization.data(withJSONObject: input)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: method, data: invalid, compose: true)
            }
        }
    }

    @Test("All 5 FineTuningAuditMethod cases reject empty and unregistered inputs")
    func rejectEmptyInputs() throws {
        #expect(FineTuningAuditMethod.allCases.count == 5)
        let empty = Data("{}".utf8)
        for method in FineTuningAuditMethod.allCases {
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: method.rawValue, data: empty, compose: false)
            }
        }
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "unregistered-wave13", data: empty, compose: false)
        }
    }
}
