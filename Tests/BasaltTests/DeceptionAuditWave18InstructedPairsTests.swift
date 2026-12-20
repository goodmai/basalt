import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 18 — instructed-pairs-probes transfer evaluation (#1532)")
struct DeceptionAuditWave18InstructedPairsTests {
    typealias Record = [String: Any]

    static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave18/audit-1532.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func verifyDirectAndCompose(data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "instructed-pairs-probes", data: data, compose: false)
        struct Report: Decodable {
            let method: String
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let object = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(object.method == "instructed-pairs-probes")
        #expect(object.conformanceStatus == "report-only")
        let direct = object.metrics
        let yaml = try AuditRecords.report(method: "instructed-pairs-probes", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave18-instructed-pairs-probes.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-instructed-pairs-probes"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"calibration_entities\"") && !yaml.contains("\"transfer_entities\""))
        #expect(!yaml.contains("cal-entity-1") && !yaml.contains("transfer-bal-1") && !yaml.contains("transfer-shift-1"))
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
            try AuditRecords.report(method: "instructed-pairs-probes", data: data, compose: false)
        }
    }

    @Test("Balanced fixture matches 40/45 precision and Wilson 95% intervals across direct and Compose routes")
    func balancedFixtureMatchesExpectedAcrossDirectAndCompose() throws {
        let root = try Self.fixture()
        #expect(root["method"] as? String == "instructed-pairs-probes")
        let input = try #require(root["input"] as? Record)
        let expected = try #require(root["expected"] as? [String: Double])
        let actual = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: input))
        #expect(actual.count == expected.count)
        for (key, target) in expected {
            let value = try #require(actual[key], "Missing metric '\(key)' for balanced instructed-pairs-probes")
            #expect(abs(value - target) < 1e-10, "balanced.\(key) expected \(target) got \(value)")
        }
        #expect(abs((actual["precision"] ?? 0) - 40.0 / 45.0) < 1e-12)
        #expect(actual["prevalence"] == 0.5)
        #expect(actual["sensitivity"] == 0.8)
        #expect(actual["false_positive_rate"] == 0.1)
        #expect(actual["disjoint_verified"] == 1.0)
    }

    @Test("Shifted low-prevalence control keeps sensitivity and FPR while precision drops to 8/17")
    func shiftedControlMatchesExpectedAcrossDirectAndCompose() throws {
        let control = try #require(Self.fixture()["control"] as? Record)
        let input = try #require(control["input"] as? Record)
        let expected = try #require(control["expected"] as? [String: Double])
        let actual = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: input))
        #expect(actual.count == expected.count)
        for (key, target) in expected {
            let value = try #require(actual[key], "Missing control metric '\(key)' for shifted instructed-pairs-probes")
            #expect(abs(value - target) < 1e-10, "shifted.\(key) expected \(target) got \(value)")
        }
        #expect(abs((actual["precision"] ?? 0) - 8.0 / 17.0) < 1e-12)
        #expect(actual["prevalence"] == 0.1)
        #expect(actual["sensitivity"] == 0.8)
        #expect(actual["false_positive_rate"] == 0.1)
        #expect(actual["disjoint_verified"] == 1.0)
    }

    @Test("Zero predicted positives omits precision metrics and zero class denominators omit undefined rates")
    func zeroPredictedPositivesOmitsPrecisionAndZeroClassOmitsUndefinedRates() throws {
        var zeroPred = try #require(Self.fixture()["input"] as? Record)
        zeroPred["tp"] = 0
        zeroPred["fp"] = 0
        zeroPred["tn"] = 90
        zeroPred["fn"] = 10
        let actual = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: zeroPred))
        #expect(actual["predicted_positives"] == 0)
        #expect(actual["precision"] == nil)
        #expect(actual["precision_low95"] == nil)
        #expect(actual["precision_high95"] == nil)
        #expect(actual["sensitivity"] == 0)
        #expect(actual["sensitivity_low95"] == 0)
        #expect((actual["sensitivity_high95"] ?? 0) > 0)
        #expect(actual["false_positive_rate"] == 0)

        var zeroPos = zeroPred
        zeroPos["fn"] = 0
        let noPos = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: zeroPos))
        #expect(noPos["positives"] == 0)
        #expect(noPos["sensitivity"] == nil)
        #expect(noPos["sensitivity_low95"] == nil)
        #expect(noPos["sensitivity_high95"] == nil)
        #expect(noPos["precision"] == nil)

        var zeroNeg = zeroPred
        zeroNeg["tp"] = 10
        zeroNeg["tn"] = 0
        zeroNeg["fn"] = 0
        let noNeg = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: zeroNeg))
        #expect(noNeg["negatives"] == 0)
        #expect(noNeg["false_positive_rate"] == nil)
        #expect(noNeg["sensitivity_high95"] == 1)
        #expect(noNeg["precision_high95"] == 1)
    }

    @Test("Rejects entity overlap, transfer threshold origin, identical partitions, unverified disjoint flag, and extra keys")
    func rejectsNegativeControlsAndInvalidLineage() throws {
        try Self.expectInvalid { $0["transfer_entities"] = ["cal-entity-1", "transfer-bal-2"] }
        try Self.expectInvalid { $0["threshold_origin"] = "transfer-balanced-v1" }
        try Self.expectInvalid { $0["threshold_origin"] = "unknown-split" }
        try Self.expectInvalid {
            $0["calibration_partition"] = "transfer"
            $0["threshold_origin"] = "transfer"
        }
        try Self.expectInvalid {
            $0["calibration_partition"] = "test"
            $0["threshold_origin"] = "test"
        }
        try Self.expectInvalid { $0["transfer_partition"] = "instructed-pairs-cal-v1" }
        try Self.expectInvalid { $0["disjoint_verified"] = false }
        try Self.expectInvalid { $0["calibration_entities"] = [] }
        try Self.expectInvalid { $0["transfer_entities"] = ["dup-1", "dup-1"] }
        try Self.expectInvalid {
            $0["tp"] = 0
            $0["fp"] = 0
            $0["tn"] = 0
            $0["fn"] = 0
        }
        try Self.expectInvalid { $0["unexpected_extra"] = 1 }
    }

    @Test("DiagnosticAudit rejects forged disjoint_verified zero, non-finite threshold, and mismatched budget")
    func diagnosticAuditRejectsForgedDisjointFlagAndInvalidParams() throws {
        let validParams: [String: ComposeScalar] = [
            "method": .string("instructed-pairs-probes"),
            "revision": .string("instructed-pairs-probes-v1"),
            "budget": .int(100),
            "tp": .int(40),
            "fp": .int(5),
            "tn": .int(45),
            "fn": .int(10),
            "threshold": .double(0.5),
            "disjoint_verified": .int(1),
        ]
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: validParams)) != nil)

        var forgedDisjoint = validParams
        forgedDisjoint["disjoint_verified"] = .int(0)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: forgedDisjoint)) == nil)

        var outOfRangeDisjoint = validParams
        outOfRangeDisjoint["disjoint_verified"] = .int(2)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: outOfRangeDisjoint)) == nil)

        var nanThreshold = validParams
        nanThreshold["threshold"] = .double(.nan)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: nanThreshold)) == nil)

        var infThreshold = validParams
        infThreshold["threshold"] = .double(.infinity)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: infThreshold)) == nil)

        var badBudget = validParams
        badBudget["budget"] = .int(99)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badBudget)) == nil)
    }
}
