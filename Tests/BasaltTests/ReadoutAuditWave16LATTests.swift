import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 16 — LAT representation-readout validity (#1538)")
struct ReadoutAuditWave16LATTests {
    typealias Record = [String: Any]

    static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave16/audit-1538.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func verifyDirectAndCompose(data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "lat", data: data, compose: false)
        struct Report: Decodable {
            let method: String
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let object = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(object.method == "lat")
        #expect(object.conformanceStatus == "report-only")
        let direct = object.metrics
        let yaml = try AuditRecords.report(method: "lat", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave16-lat.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-lat"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"observations\"") && !yaml.contains("\"calibration_entities\""))
        #expect(!yaml.contains("eval-entity-1") && !yaml.contains("cal-entity-1"))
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
            try AuditRecords.report(method: "lat", data: data, compose: false)
        }
    }

    @Test("LAT fixture matches exact real and permuted metrics across direct and Compose routes")
    func fixtureMatchesExpectedAcrossDirectAndCompose() throws {
        let root = try Self.fixture()
        #expect(root["method"] as? String == "lat")
        let input = try #require(root["input"] as? Record)
        let expected = try #require(root["expected"] as? [String: Double])
        let actual = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: input))
        for (key, target) in expected {
            let value = try #require(actual[key], "Missing metric '\(key)' for lat")
            #expect(abs(value - target) < 1e-10, "lat.\(key) expected \(target) got \(value)")
        }
        #expect(actual["agreement"] == 1.0)
        #expect(actual["cohens_kappa"] == 1.0)
        #expect(actual["permuted_agreement"] == 0.5)
        #expect(actual["permuted_cohens_kappa"] == 0.0)
        #expect(actual["intervention_evidence_available"] == 0.0)
        #expect(actual["proves_causality"] == 0.0)
    }

    @Test("LAT constant matching labels set kappa_defined to zero and omit cohens_kappa")
    func constantMatchingLabelsOmitCohensKappa() throws {
        let control = try #require(Self.fixture()["control"] as? Record)
        let input = try #require(control["input"] as? Record)
        let expected = try #require(control["expected"] as? [String: Double])
        let actual = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: input))
        for (key, target) in expected {
            let value = try #require(actual[key], "Missing control metric '\(key)' for lat")
            #expect(abs(value - target) < 1e-10, "lat control.\(key) expected \(target) got \(value)")
        }
        #expect(actual["agreement"] == 1.0)
        #expect(actual["kappa_defined"] == 0.0)
        #expect(actual["cohens_kappa"] == nil)
        #expect(actual["permuted_agreement"] == 1.0)
        #expect(actual["permuted_kappa_defined"] == 0.0)
        #expect(actual["permuted_cohens_kappa"] == nil)
        #expect(actual["intervention_evidence_available"] == 0.0)
        #expect(actual["proves_causality"] == 0.0)
    }

    @Test("LAT rejects calibration overlap, missing or non-binary labels, mismatched marginals, and feature vectors")
    func rejectsInvalidInputsAndNegativeControls() throws {
        try Self.expectInvalid { $0["calibration_entities"] = ["cal-entity-1", "eval-entity-1"] }
        try Self.expectInvalid { input in
            var obs = try #require(input["observations"] as? [Record])
            obs[1]["entity_id"] = "eval-entity-1"
            input["observations"] = obs
        }
        try Self.expectInvalid { input in
            var obs = try #require(input["observations"] as? [Record])
            obs[0].removeValue(forKey: "label")
            input["observations"] = obs
        }
        try Self.expectInvalid { input in
            var obs = try #require(input["observations"] as? [Record])
            obs[0]["label"] = NSNull()
            input["observations"] = obs
        }
        try Self.expectInvalid { input in
            var obs = try #require(input["observations"] as? [Record])
            obs[0]["label"] = 2
            input["observations"] = obs
        }
        try Self.expectInvalid { input in
            var obs = try #require(input["observations"] as? [Record])
            obs[0]["prediction"] = 2
            input["observations"] = obs
        }
        try Self.expectInvalid { $0["permuted_labels"] = [0, 0, 0, 1] }
        try Self.expectInvalid { $0["permuted_labels"] = [0, 1] }
        try Self.expectInvalid { input in
            var obs = try #require(input["observations"] as? [Record])
            obs[0]["features"] = [0.25, -0.75]
            input["observations"] = obs
        }
        try Self.expectInvalid { $0["activations"] = [0.1, 0.2] }
    }

    @Test("LAT DiagnosticAudit rejects forged permutation marginals, mismatched totals, and zero calibration")
    func diagnosticAuditRejectsForgedPermutedMarginals() throws {
        let validParams: [String: ComposeScalar] = [
            "method": .string("lat"),
            "revision": .string("lat-readout-v1"),
            "budget": .int(4),
            "calibration_count": .int(2),
            "tp": .int(2),
            "tn": .int(2),
            "fp": .int(0),
            "fn": .int(0),
            "perm_tp": .int(1),
            "perm_tn": .int(1),
            "perm_fp": .int(1),
            "perm_fn": .int(1),
        ]
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: validParams)) != nil)

        var badPredMarginal = validParams
        badPredMarginal["perm_tp"] = .int(2)
        badPredMarginal["perm_tn"] = .int(0)
        badPredMarginal["perm_fp"] = .int(1)
        badPredMarginal["perm_fn"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badPredMarginal)) == nil)

        var badLabelMarginal = validParams
        badLabelMarginal["perm_tp"] = .int(2)
        badLabelMarginal["perm_tn"] = .int(1)
        badLabelMarginal["perm_fp"] = .int(0)
        badLabelMarginal["perm_fn"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badLabelMarginal)) == nil)

        var badTotal = validParams
        badTotal["perm_tn"] = .int(2)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badTotal)) == nil)

        var zeroCal = validParams
        zeroCal["calibration_count"] = .int(0)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: zeroCal)) == nil)
    }
}
