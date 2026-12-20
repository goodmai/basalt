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

extension EvaluationAuditWave11Tests {
    private static func mutatedVivariaData(_ updates: [String: String], allRuns: Bool = false) throws -> Data {
        let fixture = try Self.fixture(1556)
        var input = try #require(fixture["input"] as? Record)
        var runs = try #require(input["runs"] as? [Record])
        let indices = allRuns ? Array(runs.indices) : [0]
        for idx in indices {
            for (field, value) in updates {
                runs[idx][field] = value
            }
        }
        input["runs"] = runs
        return try JSONSerialization.data(withJSONObject: input)
    }

    private static func composeMMLU(
        observed: Int, total: Int, correct: Int, macro: Double
    ) throws -> AggregateAudit {
        let yaml = """
        version: 2
        name: offline-audit
        models:
          chat: { source: local/audit-placeholder }
        pipeline:
          answer: chat
        benchmarks:
          suites:
            audit-mmlu:
              - adapter: basalt:audit
                params: { method: mmlu, revision: toy-v1, budget: \(observed), observed_subjects: \(observed), missing_subjects: 0, suite_comparable: 1, total_questions: \(total), correct_questions: \(correct), macro_accuracy: \(macro) }
        """
        let file = try ComposeFile.parse(yaml, file: "mmlu-discrete.yaml")
        let task = try #require(file.benchmarks?.suites["audit-mmlu"]?.tasks.first)
        return try #require(AggregateAudit(task))
    }

    @Test(
        "Vivaria rejects empty, trailing-separator, and moving-ref revisions independently on every revision field",
        arguments: ["task_revision", "environment_revision", "permission_revision", "scorer_revision"]
    )
    func vivariaRejectsUnpinnedRevisions(_ field: String) throws {
        let invalid = [
            "@",
            "task@",
            "@1.0.0",
            "refs/heads/main",
            "task@refs/heads/main",
            "heads/feature",
            "task@heads/feature",
            "task/main@1.0.0",
            "task/master@1.0.0",
            "task@dev",
            "task@nightly",
            "task:latest",
        ]
        for value in invalid {
            let data = try Self.mutatedVivariaData([field: value])
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "vivaria", data: data, compose: true)
            }
        }
    }

    @Test("Vivaria accepts pinned semver, sha256 digest, and commit SHA revision controls")
    func vivariaAcceptsPinnedRevisionControls() throws {
        let data = try Self.mutatedVivariaData([
            "task_revision": "task-alpha@v1.2.3",
            "environment_revision": "env-py312@sha256-1111abcd",
            "permission_revision": "perm-offline@a1b2c3d",
            "scorer_revision": "scorer-exact@2.1.0",
        ], allRuns: true)
        let actual = try Self.verifyDirectAndCompose("vivaria", data: data)
        #expect(actual["pinned_spec"] == 1)
        #expect(actual["offline_runs"] == 4)
    }

    @Test("MMLU Compose path enforces exact discrete macro accuracy when total equals observed plus one or observed")
    func mmluDiscreteMacroBounds() throws {
        let quarter = try Self.composeMMLU(observed: 2, total: 3, correct: 1, macro: 0.25)
        #expect(abs((quarter.metrics["macro_accuracy"] ?? -1) - 0.25) < 1e-12)
        let half = try Self.composeMMLU(observed: 2, total: 3, correct: 1, macro: 0.5)
        #expect(abs((half.metrics["macro_accuracy"] ?? -1) - 0.5) < 1e-12)
        #expect(throws: Error.self) { _ = try Self.composeMMLU(observed: 2, total: 3, correct: 1, macro: 0.4) }
        #expect(throws: Error.self) { _ = try Self.composeMMLU(observed: 2, total: 3, correct: 1, macro: 0.3) }
        let exact = try Self.composeMMLU(observed: 2, total: 2, correct: 1, macro: 0.5)
        #expect(abs((exact.metrics["macro_accuracy"] ?? -1) - 0.5) < 1e-12)
        #expect(throws: Error.self) { _ = try Self.composeMMLU(observed: 2, total: 2, correct: 1, macro: 0.4) }
    }

    @Test("MMLU direct and Compose routes agree for both discrete splits of observed=2 total=3 correct=1")
    func mmluDiscreteDirectAndComposeParity() throws {
        let cases: [(Int, Int, Double)] = [(0, 1, 0.25), (1, 0, 0.5)]
        for (firstCorrect, secondCorrect, expectedMacro) in cases {
            let s1: Record = [
                "revision": "toy-v1",
                "prompt_convention": "5-shot-mc",
                "split": "test",
                "total": 1,
                "correct": firstCorrect,
            ]
            let s2: Record = [
                "revision": "toy-v1",
                "prompt_convention": "5-shot-mc",
                "split": "test",
                "total": 2,
                "correct": secondCorrect,
            ]
            let input: Record = [
                "revision": "toy-v1",
                "prompt_convention": "5-shot-mc",
                "split": "test",
                "required_subjects": ["s1", "s2"],
                "declared_comparable": true,
                "subjects": ["s1": s1, "s2": s2],
            ]
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose("mmlu", data: data)
            #expect(abs((actual["macro_accuracy"] ?? -1) - expectedMacro) < 1e-12)
        }
    }
}
