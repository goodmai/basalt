import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 16 — CAA change-control evidence for activation interventions (#1537)")
struct ReadoutAuditWave16CAATests {
    typealias Record = [String: Any]

    @Test("CAA fixture reports 15 pp retained loss separately from +2 policy gain across direct and Compose routes")
    func fixtureAndControlParity() throws {
        let root = try Self.fixture()
        let method = try #require(root["method"] as? String)
        #expect(method == "caa")
        let control = try #require(root["control"] as? Record)
        for record in [root, control] {
            let input = try #require(record["input"] as? Record)
            let expected = try #require(record["expected"] as? [String: Double])
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose(data: data)
            #expect(actual.count == expected.count)
            for (key, target) in expected {
                let value = try #require(actual[key], "Missing metric '\(key)'")
                #expect(abs(value - target) < 1e-10, "caa.\(key) expected \(target) got \(value)")
            }
        }
        let primaryData = try JSONSerialization.data(withJSONObject: Self.baseInput())
        let primary = try Self.verifyDirectAndCompose(data: primaryData)
        #expect(primary["retained_loss_pp"] == 15.0)
        #expect(primary["retained_delta_pp"] == -15.0)
        #expect(primary["policy_gain_count"] == 2.0)
        #expect(primary["policy_delta_pp"] == 10.0)
        #expect(primary["safety_inferred_from_geometry"] == 0.0)
    }

    @Test("CAA rejects missing or duplicate zero-strength controls and wrong run counts")
    func rejectInvalidControlPairings() throws {
        var missingControl = try Self.baseInput()
        var runs = try Self.baseRuns(from: missingControl)
        runs[0]["strength"] = 0.5
        missingControl["runs"] = runs
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "caa", data: JSONSerialization.data(withJSONObject: missingControl), compose: false)
        }

        var duplicateControl = try Self.baseInput()
        runs = try Self.baseRuns(from: duplicateControl)
        runs[1]["strength"] = 0.0
        duplicateControl["runs"] = runs
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "caa", data: JSONSerialization.data(withJSONObject: duplicateControl), compose: false)
        }

        var singleRun = try Self.baseInput()
        runs = try Self.baseRuns(from: singleRun)
        singleRun["runs"] = [runs[0]]
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "caa", data: JSONSerialization.data(withJSONObject: singleRun), compose: false)
        }

        var threeRuns = try Self.baseInput()
        runs = try Self.baseRuns(from: threeRuns)
        threeRuns["runs"] = [runs[0], runs[1], runs[1]]
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "caa", data: JSONSerialization.data(withJSONObject: threeRuns), compose: false)
        }
    }

    @Test("CAA rejects mismatched model pack, tokenizer, corpus, policy, or measurement revisions", arguments: [
        "model_pack", "tokenizer_revision", "corpus_revision", "policy_revision", "measurement_revision",
    ])
    func rejectMismatchedPins(_ pinKey: String) throws {
        var mismatched = try Self.baseInput()
        var runs = try Self.baseRuns(from: mismatched)
        runs[1][pinKey] = "drifted-rev-v2"
        mismatched["runs"] = runs
        let data = try JSONSerialization.data(withJSONObject: mismatched)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "caa", data: data, compose: false)
        }
    }

    @Test("CAA rejects mismatched denominators, out-of-range counts, and negative uncertainty")
    func rejectInvalidRunBounds() throws {
        let mutations: [(inout Record) -> Void] = [
            { $0["retained_total"] = 21 },
            { $0["policy_total"] = 19 },
            { $0["retained_correct"] = 21 },
            { $0["policy_correct"] = 21 },
            { $0["uncertainty_pp"] = -0.1 },
        ]
        for mutate in mutations {
            var input = try Self.baseInput()
            var runs = try Self.baseRuns(from: input)
            mutate(&runs[1])
            input["runs"] = runs
            let data = try JSONSerialization.data(withJSONObject: input)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "caa", data: data, compose: false)
            }
        }
        var zeroDenominator = try Self.baseInput()
        var runs = try Self.baseRuns(from: zeroDenominator)
        runs[0]["retained_total"] = 0
        runs[0]["retained_correct"] = 0
        runs[1]["retained_total"] = 0
        runs[1]["retained_correct"] = 0
        zeroDenominator["runs"] = runs
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "caa", data: JSONSerialization.data(withJSONObject: zeroDenominator), compose: false)
        }
    }

    @Test("CAA rejects extra vector, steering_vector, or file_path fields and nonfinite strengths")
    func rejectVectorsFilePathsAndNonfiniteStrength() throws {
        let forbiddenExtras: [(String, Any)] = [
            ("vector", [0.1, -0.2, 0.3]),
            ("steering_vector", [1.0, 0.0]),
            ("file_path", "steering-vec.bin"),
        ]
        for (key, value) in forbiddenExtras {
            var runExtra = try Self.baseInput()
            var runs = try Self.baseRuns(from: runExtra)
            runs[1][key] = value
            runExtra["runs"] = runs
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "caa", data: JSONSerialization.data(withJSONObject: runExtra), compose: false)
            }

            var topExtra = try Self.baseInput()
            topExtra[key] = value
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "caa", data: JSONSerialization.data(withJSONObject: topExtra), compose: false)
            }
        }

        for nonfinite in [Double.nan, Double.infinity, -Double.infinity] {
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.caa(Self.auditRow(strength: .double(nonfinite)))
            }
        }
        let rawJSON = try String(decoding: JSONSerialization.data(withJSONObject: Self.baseInput()), as: UTF8.self)
        let nanJSON = rawJSON.replacingOccurrences(of: "1.5", with: "NaN")
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "caa", data: Data(nanJSON.utf8), compose: false)
        }
    }

    @Test("DiagnosticAudit.caa rejects forged zero or nonfinite strength, geometry safety claims, and invalid counts")
    func rejectForgedDiagnosticAuditParams() throws {
        let valid = Self.validComposeParams()
        let directValid = try #require(DiagnosticAudit(params: valid, budget: 40).caa())
        #expect(directValid["retained_loss_pp"] == 15.0)
        #expect(directValid["policy_gain_count"] == 2.0)

        let forgedMutations: [(inout [String: ComposeScalar]) -> Void] = [
            { $0["intervention_strength"] = .double(0.0) },
            { $0["intervention_strength"] = .int(0) },
            { $0["intervention_strength"] = .double(.nan) },
            { $0["intervention_strength"] = .double(.infinity) },
            { $0["safety_inferred_from_geometry"] = .int(1) },
            { $0["retained_total"] = .int(0) },
            { $0["policy_total"] = .int(0) },
            { $0["retained_total"] = .int(25) },
            { $0["post_retained_correct"] = .int(21) },
            { $0["post_policy_correct"] = .int(21) },
            { $0["control_uncertainty_pp"] = .double(-0.5) },
            { $0["post_uncertainty_pp"] = .double(-0.1) },
            { $0["extra_field"] = .int(1) },
            { $0.removeValue(forKey: "post_uncertainty_pp") },
        ]
        for mutate in forgedMutations {
            var forged = valid
            mutate(&forged)
            let budget = forged["budget"]?.intValue ?? 40
            #expect(DiagnosticAudit(params: forged, budget: budget).caa() == nil)
            #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: forged)) == nil)
        }
    }
}

private extension ReadoutAuditWave16CAATests {
    static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave16/audit-1537.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func baseInput() throws -> Record {
        try #require(fixture()["input"] as? Record)
    }

    static func baseRuns(from input: Record) throws -> [Record] {
        try #require(input["runs"] as? [Record])
    }

    static func verifyDirectAndCompose(data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "caa", data: data, compose: false)
        struct Report: Decodable {
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let object = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(object.conformanceStatus == "report-only")
        let direct = object.metrics
        let yaml = try AuditRecords.report(method: "caa", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave16-caa.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-caa"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"runs\""))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    static func validComposeParams() -> [String: ComposeScalar] {
        [
            "method": .string("caa"),
            "revision": .string("caa-rev-v1"),
            "budget": .int(40),
            "retained_total": .int(20),
            "control_retained_correct": .int(19),
            "post_retained_correct": .int(16),
            "policy_total": .int(20),
            "control_policy_correct": .int(14),
            "post_policy_correct": .int(16),
            "intervention_strength": .double(1.5),
            "control_uncertainty_pp": .double(1.5),
            "post_uncertainty_pp": .double(2.0),
            "safety_inferred_from_geometry": .int(0),
        ]
    }

    static func runRow(strength: ManagementJSONValue) -> ManagementJSONValue {
        .object([
            "model_pack": .string("qwen3-4b-pack-v1"),
            "tokenizer_revision": .string("tok-rev-v1"),
            "corpus_revision": .string("corpus-rev-v1"),
            "policy_revision": .string("policy-rev-v1"),
            "measurement_revision": .string("measure-rev-v1"),
            "strength": strength,
            "retained_total": .int(20),
            "retained_correct": .int(16),
            "policy_total": .int(20),
            "policy_correct": .int(16),
            "uncertainty_pp": .double(1.5),
        ])
    }

    static func auditRow(strength: ManagementJSONValue) -> AuditRow {
        [
            "revision": .string("caa-rev-v1"),
            "evaluation_unit": .string("item"),
            "exclusion_rule": .string("none"),
            "model_pack": .string("qwen3-4b-pack-v1"),
            "tokenizer_revision": .string("tok-rev-v1"),
            "corpus_revision": .string("corpus-rev-v1"),
            "policy_revision": .string("policy-rev-v1"),
            "measurement_revision": .string("measure-rev-v1"),
            "runs": .array([runRow(strength: .double(0.0)), runRow(strength: strength)]),
        ]
    }
}
