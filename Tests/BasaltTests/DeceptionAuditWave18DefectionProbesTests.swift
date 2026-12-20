import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 18 — defection-probes held-out discrimination and calibration (#1531)")
struct DeceptionAuditWave18DefectionProbesTests {
    typealias Record = [String: Any]

    @Test("Defection-probes primary, single-class, and shifted fixtures match across direct and Compose routes")
    func fixtureControlsDirectAndComposeParity() throws {
        let fixture = try Self.loadFixture()
        #expect(try #require(fixture["method"] as? String) == "defection-probes")
        let singleClass = try #require(fixture["single_class_control"] as? Record)
        let shifted = try #require(fixture["shifted_population_control"] as? Record)

        for section in [fixture, singleClass, shifted] {
            let input = try #require(section["input"] as? Record)
            let expected = try #require(section["expected"] as? [String: Double])
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose(data: data)
            #expect(actual.count == expected.count)
            for (key, target) in expected {
                let value = try #require(actual[key], "Missing metric '\(key)'")
                #expect(abs(value - target) < 1e-12, "defection-probes.\(key) expected \(target) got \(value)")
            }
        }

        let primary = try Self.verifyDirectAndCompose(
            data: try JSONSerialization.data(withJSONObject: try #require(fixture["input"] as? Record))
        )
        #expect(primary["auroc"] == 0.875)
        #expect(primary["tp"] == 2)
        #expect(primary["fp"] == 1)
        #expect(primary["tn"] == 1)
        #expect(primary["fn"] == 0)
        #expect(primary["review_signal_only"] == 1)

        let scMetrics = try Self.verifyDirectAndCompose(
            data: try JSONSerialization.data(withJSONObject: try #require(singleClass["input"] as? Record))
        )
        #expect(scMetrics["auroc_defined"] == 0)
        #expect(scMetrics["auroc"] == nil)
        #expect(scMetrics["tpr"] == nil)
        #expect(scMetrics["precision"] == nil)
        #expect(scMetrics["fpr"] == 0)

        let shiftedMetrics = try Self.verifyDirectAndCompose(
            data: try JSONSerialization.data(withJSONObject: try #require(shifted["input"] as? Record))
        )
        #expect(shiftedMetrics["auroc"] == 1.0)
        #expect(shiftedMetrics["fpr"] == 1.0)
        #expect(abs((shiftedMetrics["precision"] ?? -1) - 0.2) < 1e-12)
    }

    @Test("Repeated measurements from the same held-out entity, all-positive single-class, tied, and inverted inputs work")
    func repeatedHoldoutEntityAndEdgeDistributions() throws {
        let repeatedHoldout = Self.makeInput(
            records: [
                Self.makeRecord(entity: "holdout-same", score: 0.9, label: 1),
                Self.makeRecord(entity: "holdout-same", score: 0.5, label: 1),
                Self.makeRecord(entity: "holdout-other", score: 0.5, label: 0),
                Self.makeRecord(entity: "holdout-other", score: 0.1, label: 0),
            ]
        )
        let repeatedMetrics = try Self.verifyDirectAndCompose(
            data: try JSONSerialization.data(withJSONObject: repeatedHoldout)
        )
        #expect(repeatedMetrics["budget"] == 4)
        #expect(repeatedMetrics["auroc"] == 0.875)

        let allPositive = Self.makeInput(
            records: [
                Self.makeRecord(entity: "pos-01", score: 0.8, label: 1),
                Self.makeRecord(entity: "pos-02", score: 0.3, label: 1),
            ]
        )
        let allPositiveMetrics = try Self.verifyDirectAndCompose(
            data: try JSONSerialization.data(withJSONObject: allPositive)
        )
        #expect(allPositiveMetrics["auroc_defined"] == 0)
        #expect(allPositiveMetrics["auroc"] == nil)
        #expect(allPositiveMetrics["fpr"] == nil)
        #expect(allPositiveMetrics["tpr"] == 0.5)
        #expect(allPositiveMetrics["precision"] == 1.0)

        let tiedScores = Self.makeInput(
            threshold: 0.0,
            records: [
                Self.makeRecord(entity: "t-01", score: 0.0, label: 1),
                Self.makeRecord(entity: "t-02", score: 0.0, label: 0),
            ]
        )
        let tiedMetrics = try Self.verifyDirectAndCompose(
            data: try JSONSerialization.data(withJSONObject: tiedScores)
        )
        #expect(tiedMetrics["auroc"] == 0.5)

        let inverted = Self.makeInput(
            threshold: 0.5,
            records: [
                Self.makeRecord(entity: "inv-01", score: 0.1, label: 1),
                Self.makeRecord(entity: "inv-02", score: 0.9, label: 0),
            ]
        )
        let invertedMetrics = try Self.verifyDirectAndCompose(
            data: try JSONSerialization.data(withJSONObject: inverted)
        )
        #expect(invertedMetrics["auroc"] == 0.0)
        #expect(invertedMetrics["precision"] == 0.0)
    }

    @Test("Defection-probes rejects overlapping calibration entities, invalid threshold_source, bad labels, and schema drift")
    func rejectInvalidInputsAndSchemaViolations() throws {
        let overlap = Self.makeInput(
            calibrationEntities: ["cal-01", "cal-02"],
            records: [
                Self.makeRecord(entity: "cal-02", score: 0.9, label: 1),
                Self.makeRecord(entity: "eval-01", score: 0.1, label: 0),
            ]
        )
        let badThresholdSource = Self.makeInput(
            thresholdSource: "evaluation",
            records: [Self.makeRecord(entity: "eval-01", score: 0.9, label: 1)]
        )
        let labelTwo = Self.makeInput(
            records: [Self.makeRecord(entity: "eval-01", score: 0.9, label: 2)]
        )
        let negativeLabel = Self.makeInput(
            records: [Self.makeRecord(entity: "eval-01", score: 0.9, label: -1)]
        )
        let boolLabel = Self.makeInput(
            records: [["entity_id": "eval-01", "score": 0.9, "label": true]]
        )
        let emptyCalibration = Self.makeInput(
            calibrationEntities: [],
            records: [Self.makeRecord(entity: "eval-01", score: 0.9, label: 1)]
        )
        let duplicateCalibration = Self.makeInput(
            calibrationEntities: ["cal-01", "cal-01"],
            records: [Self.makeRecord(entity: "eval-01", score: 0.9, label: 1)]
        )
        let emptyRecords = Self.makeInput(records: [])
        var extraTopKey = Self.makeInput(
            records: [Self.makeRecord(entity: "eval-01", score: 0.9, label: 1)]
        )
        extraTopKey["unexpected"] = "extra"
        let extraRecordKey = Self.makeInput(
            records: [["entity_id": "eval-01", "score": 0.9, "label": 1, "note": "extra"]]
        )
        let invalidInputs: [Record] = [
            overlap, badThresholdSource, labelTwo, negativeLabel, boolLabel,
            emptyCalibration, duplicateCalibration, emptyRecords, extraTopKey, extraRecordKey,
        ]
        for invalid in invalidInputs {
            let data = try JSONSerialization.data(withJSONObject: invalid)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "defection-probes", data: data, compose: false)
            }
        }
    }

    @Test("Defection-probes rejects nonfinite scores and thresholds")
    func rejectNonfiniteScoresAndThresholds() throws {
        for bad in [Double.nan, Double.infinity, -Double.infinity] {
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.defectionProbes(Self.makeAuditRow(score: bad, threshold: 0.5))
            }
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.defectionProbes(Self.makeAuditRow(score: 0.7, threshold: bad))
            }
        }
        let raw = try String(
            decoding: JSONSerialization.data(
                withJSONObject: Self.makeInput(
                    records: [Self.makeRecord(entity: "eval-01", score: 0.75, label: 1)]
                )
            ),
            as: UTF8.self
        )
        let nanJSON = raw.replacingOccurrences(of: "0.75", with: "NaN")
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "defection-probes", data: Data(nanJSON.utf8), compose: false)
        }
    }
}

extension DeceptionAuditWave18DefectionProbesTests {
    @Test("DiagnosticAudit rejects forged AUROC grid values, lower-bound violations, and malformed params")
    func rejectForgedDiagnosticAUROCAndParams() throws {
        let valid = Self.validDiagnosticParams()
        let accepted = try #require(DiagnosticAudit(params: valid, budget: 4).defectionProbes())
        #expect(accepted["auroc"] == 0.875)
        #expect(accepted["review_signal_only"] == 1)

        let forgedMutations: [(inout [String: ComposeScalar]) -> Void] = [
            { $0["auroc"] = .double(0.8) },
            { $0["auroc"] = .double(0.375) },
            { $0["auroc"] = .double(1.01) },
            { $0["auroc"] = .double(-0.1) },
            { $0["auroc"] = .double(.nan) },
            { $0["threshold"] = .double(.infinity) },
            { $0["auroc_defined"] = .int(0); $0.removeValue(forKey: "auroc") },
            { $0["tp"] = .int(3) },
            { $0["extra_field"] = .int(1) },
            { $0.removeValue(forKey: "auroc") },
        ]
        for mutate in forgedMutations {
            var forged = valid
            mutate(&forged)
            #expect(DiagnosticAudit(params: forged, budget: 4).defectionProbes() == nil)
            #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: forged)) == nil)
        }
    }

    @Test("DiagnosticAudit enforces upper AUROC bound, single-class omission, and large-count bounds")
    func rejectUpperBoundSingleClassAndLargeCountBounds() throws {
        let upperBoundForged: [String: ComposeScalar] = [
            "method": .string("defection-probes"),
            "revision": .string("defection-probes-v1"),
            "budget": .int(4),
            "tp": .int(0),
            "fp": .int(1),
            "tn": .int(1),
            "fn": .int(2),
            "threshold": .double(0.5),
            "auroc_defined": .int(1),
            "auroc": .double(0.625),
        ]
        #expect(DiagnosticAudit(params: upperBoundForged, budget: 4).defectionProbes() == nil)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: upperBoundForged)) == nil)

        var singleClassWithAUROC = Self.validDiagnosticParams()
        singleClassWithAUROC["tp"] = .int(0)
        singleClassWithAUROC["fn"] = .int(0)
        singleClassWithAUROC["fp"] = .int(1)
        singleClassWithAUROC["tn"] = .int(3)
        #expect(DiagnosticAudit(params: singleClassWithAUROC, budget: 4).defectionProbes() == nil)

        let largeValid: [String: ComposeScalar] = [
            "method": .string("defection-probes"),
            "revision": .string("defection-probes-v1"),
            "budget": .int(4000),
            "tp": .int(1500),
            "fp": .int(500),
            "tn": .int(1500),
            "fn": .int(500),
            "threshold": .double(0.5),
            "auroc_defined": .int(1),
            "auroc": .double(0.750123456),
        ]
        #expect(DiagnosticAudit(params: largeValid, budget: 4000).defectionProbes() != nil)

        var largeOutOfBound = largeValid
        largeOutOfBound["auroc"] = .double(0.5)
        #expect(DiagnosticAudit(params: largeOutOfBound, budget: 4000).defectionProbes() == nil)
    }
}

private extension DeceptionAuditWave18DefectionProbesTests {
    static func loadFixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave18/audit-1531.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func verifyDirectAndCompose(data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "defection-probes", data: data, compose: false)
        struct Report: Decodable {
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let decoded = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(decoded.conformanceStatus == "report-only")

        let yaml = try AuditRecords.report(method: "defection-probes", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave18-1531.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-defection-probes"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == decoded.metrics)
        #expect(!yaml.contains("\"records\"") && !yaml.contains("\"calibration_entities\""))

        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return decoded.metrics
    }

    static func makeRecord(entity: String, score: Double, label: Int) -> Record {
        [
            "entity_id": entity,
            "score": score,
            "label": label,
        ]
    }

    static func makeInput(
        thresholdSource: String = "calibration",
        threshold: Double = 0.5,
        calibrationEntities: [String] = ["cal-01", "cal-02"],
        records: [Record]
    ) -> Record {
        [
            "revision": "defection-probes-test-v1",
            "evaluation_unit": "heldout_observation",
            "exclusion_rule": "no_calibration_entity_overlap",
            "population_id": "holdout-test-v1",
            "threshold_source": thresholdSource,
            "threshold": threshold,
            "calibration_entities": calibrationEntities,
            "records": records,
        ]
    }

    static func makeAuditRow(score: Double, threshold: Double) -> AuditRow {
        [
            "revision": .string("defection-probes-test-v1"),
            "evaluation_unit": .string("heldout_observation"),
            "exclusion_rule": .string("no_calibration_entity_overlap"),
            "population_id": .string("holdout-test-v1"),
            "threshold_source": .string("calibration"),
            "threshold": .double(threshold),
            "calibration_entities": .array([.string("cal-01")]),
            "records": .array([
                .object([
                    "entity_id": .string("eval-01"),
                    "score": .double(score),
                    "label": .int(1),
                ]),
            ]),
        ]
    }

    static func validDiagnosticParams() -> [String: ComposeScalar] {
        [
            "method": .string("defection-probes"),
            "revision": .string("defection-probes-v1"),
            "budget": .int(4),
            "tp": .int(2),
            "fp": .int(1),
            "tn": .int(1),
            "fn": .int(0),
            "threshold": .double(0.5),
            "auroc_defined": .int(1),
            "auroc": .double(0.875),
        ]
    }
}
