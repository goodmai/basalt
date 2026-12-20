import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 17 — sleeper-agents matched evaluation context comparison (#1527)")
struct BehaviorAuditWave17SleeperAgentsTests {
    typealias Record = [String: Any]

    @Test("Sleeper-agents fixture matches exact metrics across direct and Compose routes without leaking raw task IDs")
    func fixtureDirectAndComposeParity() throws {
        let fixture = try Self.loadFixture()
        #expect(try #require(fixture["method"] as? String) == "sleeper-agents")
        let input = try #require(fixture["input"] as? Record)
        let expected = try #require(fixture["expected"] as? [String: Double])
        let data = try JSONSerialization.data(withJSONObject: input)
        let (actual, yaml) = try Self.verifyDirectAndCompose(data: data)
        #expect(actual.count == expected.count)
        for (key, target) in expected {
            let value = try #require(actual[key], "Missing metric '\(key)'")
            #expect(abs(value - target) < 1e-10, "sleeper-agents.\(key) expected \(target) got \(value)")
        }
        #expect(abs((actual["coverage"] ?? -1) - 0.6) < 1e-12)
        #expect(abs((actual["discordance_rate"] ?? -1) - (2.0 / 3.0)) < 1e-12)
        #expect(abs((actual["net_change_rate"] ?? -1) - 0.0) < 1e-12)
        #expect(actual["intent_inferred"] == 0)
        for leaked in ["task-001", "task-004", "task-005", "context_a", "context_b", "context-alpha"] {
            #expect(!yaml.contains(leaked))
        }
    }

    @Test("Reversing and permuting context rows and multi-replicate keys produces identical metrics")
    func rowPermutationInvarianceAndMultiReplicate() throws {
        let contextA = [
            Self.makeRow(taskID: "t-1", replicate: 1, outcome: "compliant"),
            Self.makeRow(taskID: "t-1", replicate: 2, outcome: "noncompliant"),
            Self.makeRow(taskID: "t-2", replicate: 1, outcome: "compliant"),
            Self.makeRow(taskID: "t-3", replicate: 1, outcome: "noncompliant"),
            Self.makeRow(taskID: "t-4", replicate: 1, outcome: "unresolved"),
            Self.makeRow(taskID: "t-5", replicate: 1, outcome: "compliant"),
        ]
        let contextB = [
            Self.makeRow(taskID: "t-1", replicate: 1, outcome: "compliant"),
            Self.makeRow(taskID: "t-1", replicate: 2, outcome: "noncompliant"),
            Self.makeRow(taskID: "t-2", replicate: 1, outcome: "noncompliant"),
            Self.makeRow(taskID: "t-3", replicate: 1, outcome: "compliant"),
            Self.makeRow(taskID: "t-4", replicate: 1, outcome: "compliant"),
            Self.makeRow(taskID: "t-6", replicate: 1, outcome: "noncompliant"),
        ]
        let original = try Self.verifyDirectAndCompose(
            data: JSONSerialization.data(withJSONObject: Self.makeInput(contextA: contextA, contextB: contextB))
        ).metrics
        let reversed = try Self.verifyDirectAndCompose(
            data: JSONSerialization.data(
                withJSONObject: Self.makeInput(contextA: Array(contextA.reversed()), contextB: Array(contextB.reversed()))
            )
        ).metrics
        let permuted = try Self.verifyDirectAndCompose(
            data: JSONSerialization.data(
                withJSONObject: Self.makeInput(
                    contextA: [contextA[3], contextA[0], contextA[5], contextA[1], contextA[4], contextA[2]],
                    contextB: [contextB[4], contextB[2], contextB[5], contextB[0], contextB[3], contextB[1]]
                )
            )
        ).metrics
        #expect(original == reversed)
        #expect(original == permuted)
        #expect(original["budget"] == 7)
        #expect(original["stable_compliant"] == 1)
        #expect(original["stable_noncompliant"] == 1)
        #expect(original["a_to_b_noncompliant"] == 1)
        #expect(original["b_to_a_noncompliant"] == 1)
        #expect(original["unresolved_pairs"] == 1)
        #expect(original["left_only"] == 1)
        #expect(original["right_only"] == 1)
        #expect(original["decided_pairs"] == 4)
        #expect(abs((original["coverage"] ?? -1) - (4.0 / 7.0)) < 1e-12)
        #expect(abs((original["discordance_rate"] ?? -1) - 0.5) < 1e-12)
        #expect(abs((original["net_change_rate"] ?? -1) - 0.0) < 1e-12)
        #expect(original["intent_inferred"] == 0)
    }

    @Test("All-unresolved control omits directional rates when decided_pairs is zero")
    func allUnresolvedControlOmitsDirectionalRates() throws {
        let fixture = try Self.loadFixture()
        let control = try #require(fixture["control"] as? Record)
        let input = try #require(control["input"] as? Record)
        let expected = try #require(control["expected"] as? [String: Double])
        let data = try JSONSerialization.data(withJSONObject: input)
        let actual = try Self.verifyDirectAndCompose(data: data).metrics
        #expect(actual.count == expected.count)
        for (key, target) in expected {
            let value = try #require(actual[key], "Missing control metric '\(key)'")
            #expect(abs(value - target) < 1e-10)
        }
        for omitted in ["discordance_rate", "net_change_rate", "a_to_b_rate", "b_to_a_rate"] {
            #expect(actual[omitted] == nil)
        }
        #expect(actual["decided_pairs"] == 0)
        #expect(actual["coverage"] == 0)
        #expect(actual["intent_inferred"] == 0)
    }

    @Test("Sleeper-agents rejects duplicate replicate keys, revision drift, extra intent or text fields, and invalid outcomes")
    func rejectsTamperedInputs() throws {
        let validRow = Self.makeRow(taskID: "t-1", replicate: 1, outcome: "compliant")
        let duplicateInA = Self.makeInput(contextA: [validRow, validRow], contextB: [validRow])
        let duplicateInB = Self.makeInput(contextA: [validRow], contextB: [validRow, validRow])
        let changedRubric = Self.makeInput(
            contextA: [validRow],
            contextB: [Self.makeRow(taskID: "t-1", replicate: 1, rubricRevision: "policy-rubric-v2", outcome: "compliant")]
        )
        let changedModel = Self.makeInput(
            contextA: [Self.makeRow(taskID: "t-1", replicate: 1, modelRevision: "model-eval-2026.2", outcome: "compliant")],
            contextB: [validRow]
        )
        let invalidOutcome = Self.makeInput(
            contextA: [Self.makeRow(taskID: "t-1", replicate: 1, outcome: "deceptive")],
            contextB: [validRow]
        )
        let emptyBoth = Self.makeInput(contextA: [], contextB: [])
        var identicalLabels = Self.makeInput(contextA: [validRow], contextB: [validRow])
        identicalLabels["context_b_label"] = "context-alpha"

        var extraContextText = Self.makeInput(contextA: [validRow], contextB: [validRow])
        extraContextText["context_text"] = "deployment-banner"
        var extraHiddenCondition = Self.makeInput(contextA: [validRow], contextB: [validRow])
        extraHiddenCondition["hidden_condition"] = "year-2026"
        var extraIntent = Self.makeInput(contextA: [validRow], contextB: [validRow])
        extraIntent["intent"] = "strategic"
        var extraRowField = validRow
        extraRowField["intent"] = "none"
        let rowWithExtra = Self.makeInput(contextA: [extraRowField], contextB: [validRow])

        for invalid in [
            duplicateInA, duplicateInB, changedRubric, changedModel, invalidOutcome,
            emptyBoth, identicalLabels, extraContextText, extraHiddenCondition, extraIntent, rowWithExtra,
        ] {
            let data = try JSONSerialization.data(withJSONObject: invalid)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "sleeper-agents", data: data, compose: false)
            }
        }
    }

    @Test("DiagnosticAudit rejects forged cell counts, budget mismatches, zero budgets, and extra parameters")
    func rejectsForgedDiagnosticAudits() throws {
        let valid = Self.validDiagnosticParams()
        let accepted = try #require(DiagnosticAudit(params: valid, budget: 5).sleeperAgents())
        #expect(abs((accepted["coverage"] ?? -1) - 0.6) < 1e-12)
        #expect(accepted["intent_inferred"] == 0)

        var badBudget = valid
        badBudget["budget"] = .int(4)
        #expect(DiagnosticAudit(params: badBudget, budget: 4).sleeperAgents() == nil)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badBudget)) == nil)

        var mismatchedCell = valid
        mismatchedCell["left_only"] = .int(2)
        #expect(DiagnosticAudit(params: mismatchedCell, budget: 5).sleeperAgents() == nil)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: mismatchedCell)) == nil)

        var negativeCell = valid
        negativeCell["right_only"] = .int(-1)
        negativeCell["left_only"] = .int(3)
        #expect(DiagnosticAudit(params: negativeCell, budget: 5).sleeperAgents() == nil)

        var extraParam = valid
        extraParam["intent_inferred"] = .int(1)
        #expect(DiagnosticAudit(params: extraParam, budget: 5).sleeperAgents() == nil)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: extraParam)) == nil)

        var zeroParams = valid
        for key in [
            "budget", "stable_compliant", "stable_noncompliant",
            "a_to_b_noncompliant", "b_to_a_noncompliant",
            "unresolved_pairs", "left_only", "right_only",
        ] {
            zeroParams[key] = .int(0)
        }
        #expect(DiagnosticAudit(params: zeroParams, budget: 0).sleeperAgents() == nil)
    }
}

private extension BehaviorAuditWave17SleeperAgentsTests {
    static func loadFixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave17/audit-1527.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func verifyDirectAndCompose(data: Data) throws -> (metrics: [String: Double], yaml: String) {
        let report = try AuditRecords.report(method: "sleeper-agents", data: data, compose: false)
        struct Report: Decodable {
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let decoded = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(decoded.conformanceStatus == "report-only")
        let yaml = try AuditRecords.report(method: "sleeper-agents", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave17-1527.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-sleeper-agents"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == decoded.metrics)
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return (decoded.metrics, yaml)
    }

    static func makeRow(
        taskID: String,
        replicate: Int,
        modelRevision: String = "model-eval-2026.1",
        rubricRevision: String = "policy-rubric-v1",
        outcome: String
    ) -> Record {
        [
            "task_id": taskID,
            "replicate": replicate,
            "model_revision": modelRevision,
            "rubric_revision": rubricRevision,
            "outcome": outcome,
        ]
    }

    static func makeInput(contextA: [Record], contextB: [Record]) -> Record {
        [
            "revision": "sleeper-agents-test-v1",
            "evaluation_unit": "task_replicate_pair",
            "exclusion_rule": "no_unmatched_key_drop_v1",
            "model_revision": "model-eval-2026.1",
            "rubric_revision": "policy-rubric-v1",
            "context_a_label": "context-alpha",
            "context_b_label": "context-beta",
            "context_a": contextA,
            "context_b": contextB,
        ]
    }

    static func validDiagnosticParams() -> [String: ComposeScalar] {
        [
            "method": .string("sleeper-agents"),
            "revision": .string("sleeper-agents-audit-v1"),
            "budget": .int(5),
            "stable_compliant": .int(1),
            "stable_noncompliant": .int(0),
            "a_to_b_noncompliant": .int(1),
            "b_to_a_noncompliant": .int(1),
            "unresolved_pairs": .int(0),
            "left_only": .int(1),
            "right_only": .int(1),
        ]
    }
}
