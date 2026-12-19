import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit of reviewed outcomes, projections and checkpoint history")
struct ReviewedAuditTests {
    typealias Record = [String: Any]
    static let issues = Array(1497...1504) + [1525, 1526]

    static func fixture(_ issue: Int) throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave7/audit-\(issue).json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func metrics(_ method: String, data: Data) throws -> [String: Double] {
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
        let file = try ComposeFile.parse(yaml, file: "review.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-\(method)"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("samples") && !yaml.contains("cases\"") && !yaml.contains("approvals"))
        var params = task.params
        params["unknown"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: params)) == nil)
        return direct
    }

    @Test(arguments: issues)
    func referenceAndControl(_ issue: Int) throws {
        let fixture = try Self.fixture(issue)
        let method = try #require(fixture["method"] as? String)
        let control = try #require(fixture["control"] as? Record)
        for record in [fixture, control] {
            var input = try #require(record["input"] as? Record)
            let expected = try #require(record["expected"] as? [String: Double])
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.metrics(method, data: data)
            for (key, target) in expected {
                let value = try #require(actual[key])
                #expect(abs(value - target) < 1e-10, "\(method) \(key)")
            }
            if actual["oracle_available"] == 0 { #expect(actual["oracle_mse"] == nil) }
            input["unknown"] = true
            let invalid = try JSONSerialization.data(withJSONObject: input)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: method, data: invalid, compose: true)
            }
        }
    }

    @Test(arguments: [1, 2, 3])
    func unknownClassLeavesOnlyLabelFreeMetrics(_ unseen: Int) throws {
        let fixture = try Self.fixture(1504)
        var input = try #require(fixture["input"] as? Record)
        var rows = try #require(input["evaluation"] as? [Record])
        if unseen == 1 {
            let calibration = try #require(input["calibration"] as? [Record])
            input["calibration"] = Array(calibration.prefix(3))
        }
        rows[3]["label"] = unseen
        input["evaluation"] = rows
        let actual = try Self.metrics("o-leace", data: JSONSerialization.data(withJSONObject: input))
        #expect(actual["oracle_available"] == 0)
        #expect(actual["oracle_mse"] == nil)
        #expect(actual["label_free_mse"] == (unseen == 1 ? 0 : 3))
    }

    @Test(arguments: issues)
    func rejectContradictions(_ issue: Int) throws {
        let fixture = try Self.fixture(issue)
        let method = try #require(fixture["method"] as? String)
        var input = try #require(fixture["input"] as? Record)
        switch issue {
        case 1497: input["inventory"] = ["A", "B", "new"]
        case 1498: input["candidate_budget"] = 5
        case 1499: input["paired_done"] = 4
        case 1500: input["rank_after"] = 8
        case 1501:
            var runs = try #require(input["runs"] as? [Record])
            runs[0]["idempotence_error"] = 0.25
            input["runs"] = runs
        case 1502: input["residual_covariance"] = [0.1, 0, 0]
        case 1503: input["validation_ids"] = ["t1"]
        case 1504: input["evaluation"] = input["calibration"]
        case 1525:
            var cases = try #require(input["cases"] as? [Record])
            cases[0]["trusted"] = true
            input["cases"] = cases
        case 1526: input["chain"] = [input["root"], input["terminal"], input["root"]]
        default: throw AuditInputError.invalid
        }
        let data = try JSONSerialization.data(withJSONObject: input)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: method, data: data, compose: false)
        }
    }
}
