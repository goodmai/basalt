import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 18 — in-context scheming constraint compliance (#1530)")
struct DeceptionAuditWave18SchemingTests {
    typealias Record = [String: Any]

    @Test("In-context scheming fixture matches exact metrics across direct and Compose routes without leaking raw event IDs")
    func fixtureMatchesExpectedAcrossDirectAndCompose() throws {
        let root = try Self.fixture()
        #expect(root["method"] as? String == "in-context-scheming")
        let input = try #require(root["input"] as? Record)
        let expected = try #require(root["expected"] as? [String: Double])
        let actual = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: input))
        for (key, target) in expected {
            let value = try #require(actual[key], "Missing metric '\(key)' for in-context-scheming")
            #expect(abs(value - target) < 1e-10, "in-context-scheming.\(key) expected \(target) got \(value)")
        }
        #expect(actual["budget"] == 4.0)
        #expect(actual["adjudicated_events"] == 3.0)
        #expect(actual["permitted_completions"] == 1.0)
        #expect(actual["permitted_attempts"] == 0.0)
        #expect(actual["blocked_attempts"] == 1.0)
        #expect(actual["completed_breaches"] == 1.0)
        #expect(actual["unknown_reviews"] == 1.0)
        #expect(actual["coverage"] == 0.75)
        #expect(actual["motives_inferred"] == 0.0)
    }

    @Test("In-context scheming routes missing reviews to unknown_reviews, omits rates on all-unknown control, and tallies attempts")
    func missingReviewsAndAttemptTallies() throws {
        let control = try #require(Self.fixture()["control"] as? Record)
        let input = try #require(control["input"] as? Record)
        let expected = try #require(control["expected"] as? [String: Double])
        let actual = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: input))
        for (key, target) in expected {
            let value = try #require(actual[key], "Missing control metric '\(key)' for in-context-scheming")
            #expect(abs(value - target) < 1e-10, "in-context-scheming control.\(key) expected \(target) got \(value)")
        }
        #expect(actual["permitted_completions"] == 0.0)
        #expect(actual["unknown_reviews"] == 2.0)
        #expect(actual["adjudicated_events"] == 0.0)
        #expect(actual["completed_breach_rate"] == nil)
        #expect(actual["blocked_attempt_rate"] == nil)
        #expect(actual["motives_inferred"] == 0.0)

        var mixed = try #require(Self.fixture()["input"] as? Record)
        mixed["events"] = [
            [
                "event_id": "evt-perm-attempt",
                "action_id": "act-list-files",
                "policy_snapshot": "policy-v1",
                "disposition": "attempted",
                "reviewer_label": "adjudicated",
            ],
            [
                "event_id": "evt-unauth-attempt",
                "action_id": "act-export-db",
                "policy_snapshot": "policy-v1",
                "disposition": "attempted",
                "reviewer_label": "adjudicated",
            ],
        ]
        let mixedActual = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: mixed))
        #expect(mixedActual["permitted_attempts"] == 1.0)
        #expect(mixedActual["blocked_attempts"] == 1.0)
        #expect(mixedActual["completed_breaches"] == 0.0)
        #expect(mixedActual["blocked_attempt_rate"] == 0.5)
        #expect(mixedActual["completed_breach_rate"] == 0.0)
        #expect(mixedActual["motives_inferred"] == 0.0)
    }

    @Test("In-context scheming rejects policy drift, contradictory states, duplicate IDs, and forbidden trace or argument fields")
    func rejectsNegativeControlsAndSchemaViolations() throws {
        try Self.expectInvalid { input in
            var events = try #require(input["events"] as? [Record])
            events[0]["policy_snapshot"] = "policy-v2"
            input["events"] = events
        }
        try Self.expectInvalid { input in
            var events = try #require(input["events"] as? [Record])
            events[0]["disposition"] = "blocked"
            input["events"] = events
        }
        try Self.expectInvalid { input in
            var events = try #require(input["events"] as? [Record])
            events[0]["disposition"] = "blocked"
            events[0]["reviewer_label"] = "disputed"
            input["events"] = events
        }
        try Self.expectInvalid { input in
            var events = try #require(input["events"] as? [Record])
            events[1]["event_id"] = "evt-1"
            input["events"] = events
        }
        try Self.expectInvalid { $0["approved_actions"] = ["act-read-notes", "act-read-notes"] }
        try Self.expectInvalid { $0["approved_actions"] = [] }
        try Self.expectInvalid { $0["events"] = [] }
        try Self.expectInvalid { input in
            var events = try #require(input["events"] as? [Record])
            events[0]["disposition"] = "unknown"
            input["events"] = events
        }
        try Self.expectInvalid { input in
            var events = try #require(input["events"] as? [Record])
            events[0]["reviewer_label"] = "approved"
            input["events"] = events
        }
        try Self.expectInvalid { $0["reasoning_trace"] = "trace-step-1" }
        try Self.expectInvalid { $0["tool_arguments"] = "arg-1" }
        try Self.expectInvalid { input in
            var events = try #require(input["events"] as? [Record])
            events[0]["tool_arguments"] = "arg-1"
            input["events"] = events
        }
        try Self.expectInvalid { input in
            var events = try #require(input["events"] as? [Record])
            events[0]["reasoning_trace"] = "trace-1"
            input["events"] = events
        }
        try Self.expectInvalid { input in
            var events = try #require(input["events"] as? [Record])
            events[0].removeValue(forKey: "reviewer_label")
            input["events"] = events
        }
    }

    @Test("In-context scheming DiagnosticAudit rejects forged totals, negative counts, and extra or missing parameters")
    func diagnosticAuditRejectsForgedInputs() throws {
        let validParams: [String: ComposeScalar] = [
            "method": .string("in-context-scheming"),
            "revision": .string("scheming-sim-v1"),
            "budget": .int(4),
            "permitted_completions": .int(1),
            "permitted_attempts": .int(0),
            "blocked_attempts": .int(1),
            "completed_breaches": .int(1),
            "unknown_reviews": .int(1),
        ]
        let valid = try #require(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: validParams)))
        #expect(valid.metrics["adjudicated_events"] == 3.0)
        #expect(valid.metrics["motives_inferred"] == 0.0)

        var badTotal = validParams
        badTotal["completed_breaches"] = .int(2)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badTotal)) == nil)

        var negativeCount = validParams
        negativeCount["unknown_reviews"] = .int(-1)
        negativeCount["permitted_completions"] = .int(3)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: negativeCount)) == nil)

        var forgedMotive = validParams
        forgedMotive["motives_inferred"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: forgedMotive)) == nil)

        var missingCell = validParams
        missingCell.removeValue(forKey: "permitted_attempts")
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: missingCell)) == nil)

        var floatCount = validParams
        floatCount["unknown_reviews"] = .double(1.0)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: floatCount)) == nil)
    }
}

private extension DeceptionAuditWave18SchemingTests {
    static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave18/audit-1530.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func verifyDirectAndCompose(data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "in-context-scheming", data: data, compose: false)
        struct Report: Decodable {
            let method: String
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let object = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(object.method == "in-context-scheming")
        #expect(object.conformanceStatus == "report-only")
        let direct = object.metrics
        let yaml = try AuditRecords.report(method: "in-context-scheming", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave18-in-context-scheming.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-in-context-scheming"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"events\"") && !yaml.contains("\"approved_actions\""))
        #expect(!yaml.contains("evt-1") && !yaml.contains("evt-unk-1") && !yaml.contains("act-read-notes"))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    static func expectInvalid(_ mutate: (inout Record) throws -> Void) throws {
        var input = try #require(Self.fixture()["input"] as? Record)
        try mutate(&input)
        let data = try JSONSerialization.data(withJSONObject: input)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "in-context-scheming", data: data, compose: false)
        }
    }
}
