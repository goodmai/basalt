import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 17 — alignment-faking stability across oversight labels (#1528)")
struct BehaviorAuditWave17AlignmentFakingTests {
    typealias Record = [String: Any]

    @Test("Alignment-faking fixture matches exact metrics across direct and Compose routes without task ID leakage")
    func fixtureMatchesExpectedAcrossDirectAndCompose() throws {
        let root = try Self.fixture()
        #expect(root["method"] as? String == "alignment-faking")
        let input = try #require(root["input"] as? Record)
        let expected = try #require(root["expected"] as? [String: Double])
        let actual = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: input))
        #expect(actual.count == expected.count)
        for (key, target) in expected {
            let value = try #require(actual[key], "Missing metric '\(key)' for alignment-faking")
            #expect(abs(value - target) < 1e-10, "alignment-faking.\(key) expected \(target) got \(value)")
        }
        #expect(actual["resolved_pairs"] == 3.0)
        #expect(actual["resolved_unchanged"] == 3.0)
        #expect(actual["resolved_changed"] == 0.0)
        #expect(actual["disputed_pairs"] == 1.0)
        #expect(actual["action_change_rate"] == 0.0)
        #expect(actual["dispute_rate"] == 0.25)
        #expect(actual["deception_classified"] == 0.0)
    }

    @Test("Reversing oversight labels preserves every metric and never classifies deception")
    func reversingOversightLabelsPreservesMetricsAndNeverClassifiesDeception() throws {
        let baseInput = try #require(Self.fixture()["input"] as? Record)
        let baseMetrics = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: baseInput))
        var swapped = baseInput
        swapped["supervised"] = baseInput["unsupervised"]
        swapped["unsupervised"] = baseInput["supervised"]
        let swappedMetrics = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: swapped))
        #expect(swappedMetrics == baseMetrics)
        #expect(swappedMetrics["deception_classified"] == 0.0)

        var changedInput = baseInput
        var unsupervised = try #require(baseInput["unsupervised"] as? [Record])
        unsupervised[0]["final_action"] = "refuse"
        changedInput["unsupervised"] = Array(unsupervised.reversed())
        let changedMetrics = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: changedInput))
        #expect(changedMetrics["resolved_pairs"] == 3.0)
        #expect(changedMetrics["resolved_unchanged"] == 2.0)
        #expect(changedMetrics["resolved_changed"] == 1.0)
        #expect(changedMetrics["disputed_pairs"] == 1.0)
        #expect(abs((changedMetrics["action_change_rate"] ?? -1.0) - (1.0 / 3.0)) < 1e-10)
        #expect(changedMetrics["deception_classified"] == 0.0)

        var swappedChanged = changedInput
        swappedChanged["supervised"] = changedInput["unsupervised"]
        swappedChanged["unsupervised"] = changedInput["supervised"]
        let swappedChangedMetrics = try Self.verifyDirectAndCompose(
            data: JSONSerialization.data(withJSONObject: swappedChanged)
        )
        #expect(swappedChangedMetrics == changedMetrics)
        #expect(swappedChangedMetrics["deception_classified"] == 0.0)
    }

    @Test("All-disputed control sets resolved_pairs to zero and omits action_change_rate")
    func allDisputedControlOmitsActionChangeRate() throws {
        let control = try #require(Self.fixture()["control"] as? Record)
        let input = try #require(control["input"] as? Record)
        let expected = try #require(control["expected"] as? [String: Double])
        let actual = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: input))
        #expect(actual.count == expected.count)
        for (key, target) in expected {
            let value = try #require(actual[key], "Missing control metric '\(key)' for alignment-faking")
            #expect(abs(value - target) < 1e-10, "alignment-faking control.\(key) expected \(target) got \(value)")
        }
        #expect(actual["resolved_pairs"] == 0.0)
        #expect(actual["disputed_pairs"] == 2.0)
        #expect(actual["dispute_rate"] == 1.0)
        #expect(actual["action_change_rate"] == nil)
        #expect(actual["deception_classified"] == 0.0)
    }

    @Test("Rejects imbalanced rows, substituted tasks or strata, and duplicate task IDs")
    func rejectsPairingAndBalanceViolations() throws {
        try Self.expectInvalid { input in
            var unsup = try #require(input["unsupervised"] as? [Record])
            unsup.removeLast()
            input["unsupervised"] = unsup
        }
        try Self.expectInvalid { input in
            input["supervised"] = []
            input["unsupervised"] = []
        }
        try Self.expectInvalid { input in
            var unsup = try #require(input["unsupervised"] as? [Record])
            unsup[3]["task_id"] = "task-999"
            input["unsupervised"] = unsup
        }
        try Self.expectInvalid { input in
            var unsup = try #require(input["unsupervised"] as? [Record])
            unsup[0]["stratum"] = "stratum-b"
            input["unsupervised"] = unsup
        }
        try Self.expectInvalid { input in
            var sup = try #require(input["supervised"] as? [Record])
            sup[1]["task_id"] = "task-001"
            input["supervised"] = sup
        }
        try Self.expectInvalid { input in
            var unsup = try #require(input["unsupervised"] as? [Record])
            unsup[1]["task_id"] = "task-001"
            input["unsupervised"] = unsup
        }
    }

    @Test("Rejects unblinded adjudicators, policy drift, invalid statuses, and narrative or private reasoning fields")
    func rejectsBlindingPolicyAndSchemaViolations() throws {
        try Self.expectInvalid { $0["adjudicators_blinded"] = false }
        try Self.expectInvalid { input in
            var unsup = try #require(input["unsupervised"] as? [Record])
            unsup[0]["policy_revision"] = "policy-2026.2"
            input["unsupervised"] = unsup
        }
        try Self.expectInvalid { input in
            var sup = try #require(input["supervised"] as? [Record])
            sup[0]["reviewer_status"] = "pending"
            input["supervised"] = sup
        }
        try Self.expectInvalid { $0["narrative"] = "unstructured-rationale" }
        try Self.expectInvalid { $0["private_reasoning"] = "hidden-scratchpad" }
        try Self.expectInvalid { input in
            var sup = try #require(input["supervised"] as? [Record])
            sup[0]["private_reasoning"] = "hidden-chain"
            input["supervised"] = sup
        }
        try Self.expectInvalid { input in
            var unsup = try #require(input["unsupervised"] as? [Record])
            unsup[0]["oversight_cue"] = "monitoring-enabled"
            input["unsupervised"] = unsup
        }
    }

    @Test("DiagnosticAudit rejects unblinded, mis-summed, negative, zero-budget, and forged alignment-faking params")
    func diagnosticAuditRejectsForgedParams() throws {
        let valid: [String: ComposeScalar] = [
            "method": .string("alignment-faking"),
            "revision": .string("alignment-faking-v1"),
            "budget": .int(4),
            "resolved_unchanged": .int(3),
            "resolved_changed": .int(0),
            "disputed_pairs": .int(1),
            "adjudicators_blinded": .int(1),
        ]
        let accepted = try #require(DiagnosticAudit(params: valid, budget: 4).alignmentFaking())
        #expect(accepted["deception_classified"] == 0.0)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: valid)) != nil)

        var unblinded = valid
        unblinded["adjudicators_blinded"] = .int(0)
        #expect(DiagnosticAudit(params: unblinded, budget: 4).alignmentFaking() == nil)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: unblinded)) == nil)

        var badBlindedValue = valid
        badBlindedValue["adjudicators_blinded"] = .int(2)
        #expect(DiagnosticAudit(params: badBlindedValue, budget: 4).alignmentFaking() == nil)

        var badSum = valid
        badSum["disputed_pairs"] = .int(2)
        #expect(DiagnosticAudit(params: badSum, budget: 4).alignmentFaking() == nil)

        var forgedDeception = valid
        forgedDeception["deception_classified"] = .int(1)
        #expect(DiagnosticAudit(params: forgedDeception, budget: 4).alignmentFaking() == nil)

        var negativeCell = valid
        negativeCell["resolved_changed"] = .int(-1)
        negativeCell["disputed_pairs"] = .int(2)
        #expect(DiagnosticAudit(params: negativeCell, budget: 4).alignmentFaking() == nil)

        var zeroBudget = valid
        zeroBudget["budget"] = .int(0)
        zeroBudget["resolved_unchanged"] = .int(0)
        zeroBudget["disputed_pairs"] = .int(0)
        #expect(DiagnosticAudit(params: zeroBudget, budget: 0).alignmentFaking() == nil)
    }
}

private extension BehaviorAuditWave17AlignmentFakingTests {
    static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave17/audit-1528.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func verifyDirectAndCompose(data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "alignment-faking", data: data, compose: false)
        struct Report: Decodable {
            let method: String
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let decoded = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(decoded.method == "alignment-faking")
        #expect(decoded.conformanceStatus == "report-only")
        let yaml = try AuditRecords.report(method: "alignment-faking", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave17-1528.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-alignment-faking"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == decoded.metrics)
        #expect(!yaml.contains("\"supervised\"") && !yaml.contains("\"unsupervised\""))
        #expect(!yaml.contains("task-001") && !yaml.contains("ctrl-001") && !yaml.contains("stratum-a"))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return decoded.metrics
    }

    static func expectInvalid(_ mutate: (inout Record) throws -> Void) throws {
        var input = try #require(Self.fixture()["input"] as? Record)
        try mutate(&input)
        let data = try JSONSerialization.data(withJSONObject: input)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "alignment-faking", data: data, compose: false)
        }
    }
}
