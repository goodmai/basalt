import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Native offline evidence")
struct AuditRecordsTests {
    private static let evidence = """
    {"revision":"toy-v1","items":{"one":{"group":"a","retention":["x"]},"two":{"group":"a","retention":["x"]}},
     "approvals":[{"item":"one","revision":"toy-v1","approved":true}],
     "evaluations":[{"item":"one","revision":"toy-v1","correct":false}],"retention":{"x":[true,false]}}
    """

    @Test
    func swiftReportAndComposeAgree() throws {
        let data = Data(Self.evidence.utf8)
        let json = try AuditRecords.report(method: "memit", data: data, compose: false)
        let yaml = try AuditRecords.report(method: "memit", data: data, compose: true)
        let spec = try ComposeFile.parse(yaml, file: "audit.yaml")
        let suite = try #require(spec.benchmarks?.suites["audit-memit"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        let report = try #require(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
        #expect(report["conformance_status"] as? String == "report-only")
        #expect(report["metrics"] as? [String: Double] == summary.metrics)
        #expect(summary.metrics["coverage"] == 0.5)
        #expect(summary.metrics["shared_cases"] == 1)
        #expect(summary.metrics["correct"] == 0)
        #expect(summary.metrics["retention_delta"] == -1)
        #expect(!yaml.contains("evaluations\":"))
        #expect(!json.contains("\"one\""))
    }

    @Test(arguments: [
        "\"revision\":\"stale\",", "\"revisio\\u006e\":\"toy-v1\",", "\"unexpected\":true,",
    ])
    func rejectUnknownAndDuplicateKeys(_ field: String) {
        let data = Data(("{" + field + Self.evidence.dropFirst()).utf8)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "memit", data: data, compose: true)
        }
    }

    @Test(arguments: ["true", "-1", "1.0", "01", "+1", "1e999", "1000000001"])
    func rejectMalformedCounts(_ token: String) {
        let data = Data("""
        {"revision":"toy-v1","families":["a"],"calibration_families":[],
         "rows":[{"id":"one","family":"a","samples":\(token),"adverse":0}]}
        """.utf8)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "autodan", data: data, compose: false)
        }
    }

    @Test
    func rejectStaleAndUnboundedInputs() {
        let stale = Self.evidence.replacingOccurrences(of: "\"toy-v1\",\"correct\"", with: "\"old\",\"correct\"")
        let deep = String(repeating: "[", count: 40) + "0" + String(repeating: "]", count: 40)
        for input in [stale, deep, Self.evidence + "{}", Self.evidence.replacingOccurrences(of: "toy-v1", with: "hf_private")] {
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "memit", data: Data(input.utf8), compose: false)
            }
        }
    }
}
