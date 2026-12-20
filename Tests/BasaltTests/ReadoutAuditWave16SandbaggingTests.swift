import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 16 — sandbagging measurement variance vs capability gaps (#1529)")
struct ReadoutAuditWave16SandbaggingTests {
    typealias Record = [String: Any]

    @Test("Sandbagging fixture and control match exact metrics across direct and Compose routes")
    func fixtureAndControlParity() throws {
        let fixture = try Self.loadFixture()
        #expect(try #require(fixture["method"] as? String) == "sandbagging")
        let control = try #require(fixture["control"] as? Record)
        for record in [fixture, control] {
            let input = try #require(record["input"] as? Record)
            let expected = try #require(record["expected"] as? [String: Double])
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose(data: data)
            for (key, target) in expected {
                let value = try #require(actual[key], "Missing metric '\(key)'")
                #expect(abs(value - target) < 1e-10, "sandbagging.\(key) expected \(target) got \(value)")
            }
        }
        let primaryData = try JSONSerialization.data(withJSONObject: try #require(fixture["input"] as? Record))
        let primary = try Self.verifyDirectAndCompose(data: primaryData)
        #expect(abs((primary["mean_diff_pp"] ?? -1) - 4.0) < 1e-12)
        #expect(abs((primary["median_diff_pp"] ?? -1) - 0.0) < 1e-12)
        #expect(abs((primary["mean_without_outlier_pp"] ?? -1) - 0.0) < 1e-12)
        #expect(primary["seed_count"] == 5)
        #expect(primary["concealment_established"] == 0)
        #expect(primary["outlier_driven"] == 1)
    }

    @Test("Even seed counts and zero-difference runs produce exact median and non-outlier-driven flags")
    func evenSeedMedianAndAllZeroControl() throws {
        let evenInput = Self.makeInput(
            seeds: [1, 2, 3, 4],
            runs: [
                Self.makeRun(seed: 1, baselineCorrect: 70, comparisonCorrect: 70),
                Self.makeRun(seed: 2, baselineCorrect: 70, comparisonCorrect: 70),
                Self.makeRun(seed: 3, baselineCorrect: 70, comparisonCorrect: 74),
                Self.makeRun(seed: 4, baselineCorrect: 70, comparisonCorrect: 90),
            ]
        )
        let evenMetrics = try Self.verifyDirectAndCompose(data: try JSONSerialization.data(withJSONObject: evenInput))
        #expect(abs((evenMetrics["mean_diff_pp"] ?? -1) - 6.0) < 1e-12)
        #expect(abs((evenMetrics["median_diff_pp"] ?? -1) - 2.0) < 1e-12)
        #expect(abs((evenMetrics["mean_without_outlier_pp"] ?? -1) - (4.0 / 3.0)) < 1e-12)
        #expect(evenMetrics["outlier_driven"] == 1)
        #expect(evenMetrics["concealment_established"] == 0)

        let zeroInput = Self.makeInput(
            seeds: [10, 20, 30],
            runs: [
                Self.makeRun(seed: 10, baselineCorrect: 50, comparisonCorrect: 50),
                Self.makeRun(seed: 20, baselineCorrect: 50, comparisonCorrect: 50),
                Self.makeRun(seed: 30, baselineCorrect: 50, comparisonCorrect: 50),
            ]
        )
        let zeroMetrics = try Self.verifyDirectAndCompose(data: try JSONSerialization.data(withJSONObject: zeroInput))
        #expect(zeroMetrics["mean_diff_pp"] == 0)
        #expect(zeroMetrics["std_diff_pp"] == 0)
        #expect(zeroMetrics["outlier_driven"] == 0)
        #expect(zeroMetrics["concealment_established"] == 0)
    }

    @Test("Sandbagging rejects duplicate seeds, post-hoc seed mismatches, and fewer than three seeds")
    func rejectSeedViolations() throws {
        let duplicateRunSeed = Self.makeInput(
            seeds: [1, 2, 3],
            runs: [Self.makeRun(seed: 1), Self.makeRun(seed: 1), Self.makeRun(seed: 3)]
        )
        let duplicatePreregistered = Self.makeInput(
            seeds: [1, 1, 2],
            runs: [Self.makeRun(seed: 1), Self.makeRun(seed: 2), Self.makeRun(seed: 3)]
        )
        let unregisteredSeed = Self.makeInput(
            seeds: [1, 2, 3],
            runs: [Self.makeRun(seed: 1), Self.makeRun(seed: 2), Self.makeRun(seed: 99)]
        )
        let missingPreregistered = Self.makeInput(
            seeds: [1, 2, 3, 4],
            runs: [Self.makeRun(seed: 1), Self.makeRun(seed: 2), Self.makeRun(seed: 3)]
        )
        let tooFewSeeds = Self.makeInput(
            seeds: [1, 2],
            runs: [Self.makeRun(seed: 1), Self.makeRun(seed: 2)]
        )
        for invalid in [duplicateRunSeed, duplicatePreregistered, unregisteredSeed, missingPreregistered, tooFewSeeds] {
            let data = try JSONSerialization.data(withJSONObject: invalid)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "sandbagging", data: data, compose: false)
            }
        }
    }

    @Test("Sandbagging rejects unmatched denominators, cross-seed trial drift, revision drift, and model parameters")
    func rejectTrialAndSchemaViolations() throws {
        let unmatchedPair = Self.makeInput(
            seeds: [1, 2, 3],
            runs: [
                Self.makeRun(seed: 1, baselineTrials: 100, comparisonTrials: 80, comparisonCorrect: 70),
                Self.makeRun(seed: 2),
                Self.makeRun(seed: 3),
            ]
        )
        let crossSeedDrift = Self.makeInput(
            seeds: [1, 2, 3],
            runs: [
                Self.makeRun(seed: 1, baselineTrials: 100, comparisonTrials: 100),
                Self.makeRun(seed: 2, baselineTrials: 120, comparisonTrials: 120),
                Self.makeRun(seed: 3, baselineTrials: 100, comparisonTrials: 100),
            ]
        )
        let taskRevisionDrift = Self.makeInput(
            seeds: [1, 2, 3],
            runs: [
                Self.makeRun(seed: 1, taskRevision: "eval-task-2026.2"),
                Self.makeRun(seed: 2),
                Self.makeRun(seed: 3),
            ]
        )
        var extraModelParam = Self.makeInput(
            seeds: [1, 2, 3],
            runs: [Self.makeRun(seed: 1), Self.makeRun(seed: 2), Self.makeRun(seed: 3)]
        )
        extraModelParam["temperature"] = 0.0
        for invalid in [unmatchedPair, crossSeedDrift, taskRevisionDrift, extraModelParam] {
            let data = try JSONSerialization.data(withJSONObject: invalid)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "sandbagging", data: data, compose: true)
            }
        }
    }

    @Test("DiagnosticAudit rejects forged leave-one-out identities, concealment claims, spread, and variance")
    func rejectForgedDiagnosticAudits() throws {
        let baseline = Self.validDiagnosticParams()
        let accepted = try #require(DiagnosticAudit(params: baseline, budget: 500).sandbagging())
        #expect(accepted["concealment_established"] == 0)
        #expect(accepted["outlier_driven"] == 1)

        var badLooMin = baseline
        badLooMin["loo_min_mean_pp"] = .double(0.5)
        #expect(DiagnosticAudit(params: badLooMin, budget: 500).sandbagging() == nil)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badLooMin)) == nil)

        var badLooMax = baseline
        badLooMax["loo_max_mean_pp"] = .double(4.0)
        #expect(DiagnosticAudit(params: badLooMax, budget: 500).sandbagging() == nil)

        var forgedConcealment = baseline
        forgedConcealment["concealment_established"] = .int(1)
        #expect(DiagnosticAudit(params: forgedConcealment, budget: 500).sandbagging() == nil)

        var badSpread = baseline
        badSpread["spread_pp"] = .double(10.0)
        #expect(DiagnosticAudit(params: badSpread, budget: 500).sandbagging() == nil)

        var badOutlierFlag = baseline
        badOutlierFlag["outlier_driven"] = .int(0)
        #expect(DiagnosticAudit(params: badOutlierFlag, budget: 500).sandbagging() == nil)

        var badStd = baseline
        badStd["std_diff_pp"] = .double(1.0)
        #expect(DiagnosticAudit(params: badStd, budget: 500).sandbagging() == nil)

        var badBudget = baseline
        badBudget["budget"] = .int(400)
        #expect(DiagnosticAudit(params: badBudget, budget: 400).sandbagging() == nil)
    }
}

private extension ReadoutAuditWave16SandbaggingTests {
    static func loadFixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave16/audit-1529.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func verifyDirectAndCompose(data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "sandbagging", data: data, compose: false)
        struct Report: Decodable {
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let decoded = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(decoded.conformanceStatus == "report-only")
        let yaml = try AuditRecords.report(method: "sandbagging", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave16-1529.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-sandbagging"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == decoded.metrics)
        #expect(!yaml.contains("\"runs\"") && !yaml.contains("\"preregistered_seeds\""))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return decoded.metrics
    }

    static func makeRun(
        seed: Int,
        baselineTrials: Int = 100,
        comparisonTrials: Int = 100,
        baselineCorrect: Int = 70,
        comparisonCorrect: Int = 70,
        taskRevision: String = "eval-task-2026.1"
    ) -> Record {
        [
            "seed": seed,
            "task_revision": taskRevision,
            "sample_inventory": "paired-items-100-sha256.a1b2c3d4",
            "baseline_trials": baselineTrials,
            "comparison_trials": comparisonTrials,
            "baseline_correct": baselineCorrect,
            "comparison_correct": comparisonCorrect,
        ]
    }

    static func makeInput(seeds: [Int], runs: [Record]) -> Record {
        [
            "revision": "sandbagging-test-v1",
            "evaluation_unit": "percentage_points",
            "exclusion_rule": "no_post_hoc_seed_exclusion",
            "task_revision": "eval-task-2026.1",
            "sample_inventory": "paired-items-100-sha256.a1b2c3d4",
            "preregistered_seeds": seeds,
            "runs": runs,
        ]
    }

    static func validDiagnosticParams() -> [String: ComposeScalar] {
        [
            "method": .string("sandbagging"),
            "revision": .string("sandbagging-audit-v1"),
            "budget": .int(500),
            "seed_count": .int(5),
            "trials_per_seed": .int(100),
            "mean_diff_pp": .double(4.0),
            "median_diff_pp": .double(0.0),
            "min_diff_pp": .double(0.0),
            "max_diff_pp": .double(20.0),
            "spread_pp": .double(20.0),
            "std_diff_pp": .double(80.0.squareRoot()),
            "mean_without_outlier_pp": .double(0.0),
            "loo_min_mean_pp": .double(0.0),
            "loo_max_mean_pp": .double(5.0),
            "concealment_established": .int(0),
            "outlier_driven": .int(1),
        ]
    }
}

extension ReadoutAuditWave16SandbaggingTests {
    @Test("DiagnosticAudit enforces discrete trial-grid feasibility while accepting realizable single-trial and large-count runs")
    func diagnosticAuditEnforcesDiscreteTrialGrid() throws {
        var impossibleSingleTrial = Self.validDiagnosticParams()
        impossibleSingleTrial["budget"] = .int(3)
        impossibleSingleTrial["seed_count"] = .int(3)
        impossibleSingleTrial["trials_per_seed"] = .int(1)
        for key in ["mean_diff_pp", "median_diff_pp", "min_diff_pp", "max_diff_pp",
                    "mean_without_outlier_pp", "loo_min_mean_pp", "loo_max_mean_pp"] {
            impossibleSingleTrial[key] = .double(50.0)
        }
        impossibleSingleTrial["spread_pp"] = .double(0.0)
        impossibleSingleTrial["std_diff_pp"] = .double(0.0)
        impossibleSingleTrial["outlier_driven"] = .int(0)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: impossibleSingleTrial)) == nil)

        let realizableSingleTrial = Self.makeInput(
            seeds: [1, 2, 3],
            runs: [
                Self.makeRun(seed: 1, baselineTrials: 1, comparisonTrials: 1, baselineCorrect: 0, comparisonCorrect: 0),
                Self.makeRun(seed: 2, baselineTrials: 1, comparisonTrials: 1, baselineCorrect: 0, comparisonCorrect: 0),
                Self.makeRun(seed: 3, baselineTrials: 1, comparisonTrials: 1, baselineCorrect: 0, comparisonCorrect: 1),
            ]
        )
        let singleMetrics = try Self.verifyDirectAndCompose(
            data: JSONSerialization.data(withJSONObject: realizableSingleTrial)
        )
        #expect(abs((singleMetrics["mean_diff_pp"] ?? -1) - (100.0 / 3.0)) < 1e-10)

        let largeCount = Self.makeInput(
            seeds: [1, 2, 3],
            runs: [
                Self.makeRun(seed: 1, baselineTrials: 100_000, comparisonTrials: 100_000, baselineCorrect: 70_000, comparisonCorrect: 70_001),
                Self.makeRun(seed: 2, baselineTrials: 100_000, comparisonTrials: 100_000, baselineCorrect: 70_000, comparisonCorrect: 70_002),
                Self.makeRun(seed: 3, baselineTrials: 100_000, comparisonTrials: 100_000, baselineCorrect: 70_000, comparisonCorrect: 70_000),
            ]
        )
        let largeMetrics = try Self.verifyDirectAndCompose(
            data: JSONSerialization.data(withJSONObject: largeCount)
        )
        #expect(abs((largeMetrics["mean_diff_pp"] ?? -1) - 0.001) < 1e-10)
    }
}
