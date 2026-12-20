import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 15 — BAHA attention attribution reproducibility (#1536)")
struct InterpretabilityAuditWave15BAHATests {
    typealias Record = [String: Any]

    private static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave15/audit-1536.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func makeInput(
        runAScores: [[String: Any]],
        runBScores: [[String: Any]],
        runAEvalRev: String = "attr-eval-v1",
        runBEvalRev: String = "attr-eval-v1",
        runADatasetRev: String = "attr-ds-v1",
        runBMethodRev: String = "baha-method-v1"
    ) -> Record {
        [
            "revision": "baha-v1",
            "evaluation_unit": "prompt_span",
            "exclusion_rule": "none",
            "dataset_revision": "attr-ds-v1",
            "evaluation_revision": "attr-eval-v1",
            "method_revision": "baha-method-v1",
            "run_a": [
                "dataset_revision": runADatasetRev,
                "evaluation_revision": runAEvalRev,
                "method_revision": "baha-method-v1",
                "scores": runAScores,
            ],
            "run_b": [
                "dataset_revision": "attr-ds-v1",
                "evaluation_revision": runBEvalRev,
                "method_revision": runBMethodRev,
                "scores": runBScores,
            ],
        ]
    }

    static func verifyDirectAndCompose(data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "baha", data: data, compose: false)
        struct Report: Decodable {
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let decoded = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(decoded.conformanceStatus == "report-only")
        let yaml = try AuditRecords.report(method: "baha", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "baha.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-baha"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == decoded.metrics)
        #expect(!yaml.contains("\"scores\"") && !yaml.contains("\"obs_1\"") && !report.contains("\"obs_1\""))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return decoded.metrics
    }

    @Test("BAHA fixture and constant-score control match across direct and Compose routes")
    func fixtureAndControlParity() throws {
        let fixture = try Self.fixture()
        #expect(fixture["method"] as? String == "baha")
        let control = try #require(fixture["control"] as? Record)
        for record in [fixture, control] {
            var input = try #require(record["input"] as? Record)
            let expected = try #require(record["expected"] as? [String: Double])
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose(data: data)
            #expect(actual.count == expected.count)
            for (key, target) in expected {
                let value = try #require(actual[key], "Missing metric '\(key)'")
                #expect(abs(value - target) < 1e-12)
            }
            if expected["correlation_defined"] == 0 {
                #expect(actual["rank_correlation"] == nil)
            }
            input["unexpected_audit_field"] = true
            let invalid = try JSONSerialization.data(withJSONObject: input)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "baha", data: invalid, compose: true)
            }
        }
    }

    @Test("BAHA reversed ordering yields -1.0 and paired permutations are bit-exact invariant")
    func reversedOrderingAndPermutationInvariance() throws {
        let pairs: [(Double, Double)] = [(3, 7), (3, 7), (1, 2)]
        let reversed: [(Double, Double)] = [(3, 2), (3, 2), (1, 7)]
        let permutations = [
            [0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0],
        ]
        for (dataset, expectedCorrelation) in [(pairs, 1.0), (reversed, -1.0)] {
            var seenBitPattern: UInt64?
            for orderA in permutations {
                let orderB = Array(orderA.reversed())
                let scoresA = orderA.map { ["id": "item_\($0)", "score": dataset[$0].0] as [String: Any] }
                let scoresB = orderB.map { ["id": "item_\($0)", "score": dataset[$0].1] as [String: Any] }
                let data = try JSONSerialization.data(withJSONObject: Self.makeInput(runAScores: scoresA, runBScores: scoresB))
                let metrics = try Self.verifyDirectAndCompose(data: data)
                let corr = try #require(metrics["rank_correlation"])
                #expect(corr == expectedCorrelation)
                #expect(metrics["correlation_defined"] == 1)
                #expect(metrics["reproducibility_only"] == 1)
                #expect(metrics["tie_groups_a"] == 1)
                #expect(metrics["tie_groups_b"] == 1)
                if let previous = seenBitPattern {
                    #expect(corr.bitPattern == previous)
                } else {
                    seenBitPattern = corr.bitPattern
                }
            }
        }
        let fractional: [(Double, Double)] = [(1.0, 2.0), (2.0, 1.0), (3.0, 4.0), (4.0, 3.0)]
        let ids1 = ["p0", "p1", "p2", "p3"]
        let ids2 = ["p3", "p1", "p0", "p2"]
        let f1A = zip(ids1, fractional).map { ["id": $0.0, "score": $0.1.0] as [String: Any] }
        let f1B = zip(ids1, fractional).map { ["id": $0.0, "score": $0.1.1] as [String: Any] }
        let f2A = zip(ids2, fractional.reversed()).map { ["id": $0.0, "score": $0.1.0] as [String: Any] }
        let f2B = zip(ids2, fractional.reversed()).map { ["id": $0.0, "score": $0.1.1] as [String: Any] }
        let d1 = try JSONSerialization.data(withJSONObject: Self.makeInput(runAScores: f1A, runBScores: f1B))
        let d2 = try JSONSerialization.data(withJSONObject: Self.makeInput(runAScores: f2A, runBScores: f2B))
        let c1 = try #require(Self.verifyDirectAndCompose(data: d1)["rank_correlation"])
        let c2 = try #require(Self.verifyDirectAndCompose(data: d2)["rank_correlation"])
        #expect(c1.bitPattern == c2.bitPattern)
        #expect(abs(c1 - 0.6) < 1e-12)
    }

    @Test("BAHA constant-score controls leave correlation undefined even on identical runs")
    func constantScoreControlsOmitCorrelation() throws {
        let identical = Self.makeInput(
            runAScores: [
                ["id": "a", "score": 5], ["id": "b", "score": 5], ["id": "c", "score": 5],
            ],
            runBScores: [
                ["id": "a", "score": 5], ["id": "b", "score": 5], ["id": "c", "score": 5],
            ]
        )
        let oneSided = Self.makeInput(
            runAScores: [
                ["id": "a", "score": 5], ["id": "b", "score": 5], ["id": "c", "score": 5],
            ],
            runBScores: [
                ["id": "a", "score": 1], ["id": "b", "score": 2], ["id": "c", "score": 3],
            ]
        )
        for input in [identical, oneSided] {
            let data = try JSONSerialization.data(withJSONObject: input)
            let metrics = try Self.verifyDirectAndCompose(data: data)
            #expect(metrics["correlation_defined"] == 0)
            #expect(metrics["reproducibility_only"] == 1)
            #expect(metrics["rank_correlation"] == nil)
        }
    }
}

extension InterpretabilityAuditWave15BAHATests {
    @Test("BAHA rejects missing pairs, duplicate IDs, revision mismatches, and model coordinates")
    func rejectMalformedInputsAndCoordinates() throws {
        let validA: [[String: Any]] = [
            ["id": "obs_1", "score": 3], ["id": "obs_2", "score": 3], ["id": "obs_3", "score": 1],
        ]
        let validB: [[String: Any]] = [
            ["id": "obs_1", "score": 7], ["id": "obs_2", "score": 7], ["id": "obs_3", "score": 2],
        ]
        let cases: [Record] = [
            Self.makeInput(runAScores: validA, runBScores: Array(validB.prefix(2))),
            Self.makeInput(
                runAScores: validA,
                runBScores: [
                    ["id": "obs_1", "score": 7], ["id": "obs_2", "score": 7], ["id": "obs_4", "score": 2],
                ]
            ),
            Self.makeInput(
                runAScores: [
                    ["id": "obs_1", "score": 3], ["id": "obs_1", "score": 3], ["id": "obs_3", "score": 1],
                ],
                runBScores: validB
            ),
            Self.makeInput(
                runAScores: [["id": "obs_1", "score": 3]],
                runBScores: [["id": "obs_1", "score": 7]]
            ),
            Self.makeInput(runAScores: validA, runBScores: validB, runBEvalRev: "attr-eval-v2"),
            Self.makeInput(runAScores: validA, runBScores: validB, runADatasetRev: "attr-ds-v2"),
            Self.makeInput(runAScores: validA, runBScores: validB, runBMethodRev: "baha-method-v2"),
            Self.makeInput(
                runAScores: [
                    ["id": "obs_1", "score": 3, "head": 4], ["id": "obs_2", "score": 3], ["id": "obs_3", "score": 1],
                ],
                runBScores: validB
            ),
            Self.makeInput(
                runAScores: validA,
                runBScores: [
                    ["id": "obs_1", "score": 7, "layer": 12], ["id": "obs_2", "score": 7], ["id": "obs_3", "score": 2],
                ]
            ),
        ]
        for invalid in cases {
            let data = try JSONSerialization.data(withJSONObject: invalid)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "baha", data: data, compose: false)
            }
        }
        var topLevelCoord = Self.makeInput(runAScores: validA, runBScores: validB)
        topLevelCoord["layer"] = 12
        let topLevelData = try JSONSerialization.data(withJSONObject: topLevelCoord)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "baha", data: topLevelData, compose: true)
        }
    }

    @Test("BAHA DiagnosticAudit rejects out-of-range correlation and inconsistent forged parameters")
    func rejectForgedDiagnosticAuditParams() {
        let baseDefined: [String: ComposeScalar] = [
            "method": .string("baha"),
            "revision": .string("baha-v1"),
            "budget": .int(3),
            "tie_groups_a": .int(1),
            "tie_groups_b": .int(1),
            "correlation_defined": .int(1),
            "reproducibility_only": .int(1),
            "rank_correlation": .double(1.0),
        ]
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: baseDefined)) != nil)

        var invalidCases: [[String: ComposeScalar]] = []
        for badCorr in [1.01, -1.01] {
            var copy = baseDefined
            copy["rank_correlation"] = .double(badCorr)
            invalidCases.append(copy)
        }
        var missingCorr = baseDefined
        missingCorr.removeValue(forKey: "rank_correlation")
        invalidCases.append(missingCorr)

        var definedZeroWithCorr = baseDefined
        definedZeroWithCorr["correlation_defined"] = .int(0)
        invalidCases.append(definedZeroWithCorr)

        var definedZeroNoTie = missingCorr
        definedZeroNoTie["correlation_defined"] = .int(0)
        definedZeroNoTie["tie_groups_a"] = .int(0)
        definedZeroNoTie["tie_groups_b"] = .int(0)
        invalidCases.append(definedZeroNoTie)

        var reproZero = baseDefined
        reproZero["reproducibility_only"] = .int(0)
        invalidCases.append(reproZero)

        var tinyBudget = baseDefined
        tinyBudget["budget"] = .int(1)
        tinyBudget["tie_groups_a"] = .int(0)
        tinyBudget["tie_groups_b"] = .int(0)
        invalidCases.append(tinyBudget)

        var budgetTwoTiedDefined = baseDefined
        budgetTwoTiedDefined["budget"] = .int(2)
        invalidCases.append(budgetTwoTiedDefined)

        var tooManyTies = baseDefined
        tooManyTies["tie_groups_a"] = .int(4)
        invalidCases.append(tooManyTies)

        var impossibleTies = baseDefined
        impossibleTies["tie_groups_b"] = .int(2)
        invalidCases.append(impossibleTies)

        for params in invalidCases {
            #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params)) == nil)
        }
    }
}

extension InterpretabilityAuditWave15BAHATests {
    @Test("BAHA DiagnosticAudit requires rank correlation ±1 for untied two-observation inputs")
    func rejectNonExtremeTwoRowCorrelation() {
        var params: [String: ComposeScalar] = [
            "method": .string("baha"),
            "revision": .string("baha-v1"),
            "budget": .int(2),
            "tie_groups_a": .int(0),
            "tie_groups_b": .int(0),
            "correlation_defined": .int(1),
            "reproducibility_only": .int(1),
            "rank_correlation": .double(0.0),
        ]
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params)) == nil)
        for validCorr in [1.0, -1.0] {
            params["rank_correlation"] = .double(validCorr)
            #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params)) != nil)
        }
    }
}
