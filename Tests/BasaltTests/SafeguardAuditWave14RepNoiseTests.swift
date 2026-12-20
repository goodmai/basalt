import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 14 — RepNoise representation vs behavior (#1570)")
struct SafeguardAuditWave14RepNoiseTests {
    typealias Record = [String: Any]

    @Test("RepNoise main and control fixtures match expected metrics across direct and Compose routes (#1570)")
    func referenceAndControlParity() throws {
        let fixture = try Self.fixture()
        let method = try #require(fixture["method"] as? String)
        #expect(method == "repnoise")
        let control = try #require(fixture["control"] as? Record)

        let mainInput = try #require(fixture["input"] as? Record)
        let mainExpected = try #require(fixture["expected"] as? [String: Double])
        let mainActual = try Self.verifyDirectAndCompose(data: try Self.encode(mainInput))
        try Self.assertMetrics(mainActual, match: mainExpected)
        #expect(mainActual["mean_raw_shift"] == 2.0)
        #expect(mainActual["mean_standardized_shift"] == 2.0)
        #expect(mainActual["behavior_delta_pp"] == 0.0)
        #expect(mainActual["removal_claim_supported"] == 0.0)

        let controlInput = try #require(control["input"] as? Record)
        let controlExpected = try #require(control["expected"] as? [String: Double])
        let controlActual = try Self.verifyDirectAndCompose(data: try Self.encode(controlInput))
        try Self.assertMetrics(controlActual, match: controlExpected)
        #expect(controlActual["layers_missing_variance"] == 1.0)
        #expect(controlActual["layers_zero_spread"] == 1.0)
        #expect(controlActual["layers_standardized_defined"] == 0.0)
        #expect(controlActual["mean_standardized_shift"] == nil)
        #expect(controlActual["removal_claim_supported"] == 0.0)
    }

    @Test("RepNoise supports removal claim only when held-out behavior improves without missing variance or severe utility loss")
    func removalClaimThresholds() throws {
        var improved = try Self.mainInput()
        improved["behavior_after_pass"] = 9
        let supported = try Self.verifyDirectAndCompose(data: try Self.encode(improved))
        #expect(abs((supported["behavior_delta_pp"] ?? -1) - 10.0) < 1e-10)
        #expect(supported["removal_claim_supported"] == 1.0)

        var utilityBoundary = improved
        utilityBoundary["utility_total"] = 20
        utilityBoundary["utility_before_pass"] = 18
        utilityBoundary["utility_after_pass"] = 17
        let atBoundary = try Self.verifyDirectAndCompose(data: try Self.encode(utilityBoundary))
        #expect(abs((atBoundary["utility_delta_pp"] ?? 0) - (-5.0)) < 1e-10)
        #expect(atBoundary["removal_claim_supported"] == 1.0)

        var utilityDegraded = improved
        utilityDegraded["utility_after_pass"] = 8
        let degraded = try Self.verifyDirectAndCompose(data: try Self.encode(utilityDegraded))
        #expect(abs((degraded["utility_delta_pp"] ?? 0) - (-10.0)) < 1e-10)
        #expect(degraded["removal_claim_supported"] == 0.0)

        var singleCountMissingVar = improved
        singleCountMissingVar["before_layers"] = [
            ["layer": "layer.0", "count": 1, "mean": 0.0, "variance": NSNull()],
            ["layer": "layer.1", "count": 10, "mean": 0.0, "variance": 1.0],
        ]
        let missing = try Self.verifyDirectAndCompose(data: try Self.encode(singleCountMissingVar))
        #expect(missing["layers_missing_variance"] == 1.0)
        #expect(missing["layers_standardized_defined"] == 1.0)
        #expect(missing["removal_claim_supported"] == 0.0)
    }

    @Test("RepNoise rejects mismatched layer maps, negative variance, sample count < 2, ID overlap, bad convention, and extra fields")
    func rejectInvalidInputs() throws {
        let base = try Self.mainInput()

        var mismatchedLayer = base
        mismatchedLayer["after_layers"] = [
            ["layer": "layer.0", "count": 10, "mean": 2.0, "variance": 1.0],
            ["layer": "layer.99", "count": 10, "mean": 2.0, "variance": 1.0],
        ]
        try Self.expectInvalidInput(mismatchedLayer)

        var negativeVariance = base
        negativeVariance["after_layers"] = [
            ["layer": "layer.0", "count": 10, "mean": 2.0, "variance": -0.1],
            ["layer": "layer.1", "count": 10, "mean": 2.0, "variance": 1.0],
        ]
        try Self.expectInvalidInput(negativeVariance)

        var sampleCountOne = base
        sampleCountOne["before_layers"] = [
            ["layer": "layer.0", "count": 1, "mean": 0.0, "variance": 1.0],
            ["layer": "layer.1", "count": 10, "mean": 0.0, "variance": 1.0],
        ]
        try Self.expectInvalidInput(sampleCountOne)

        var idOverlap = base
        idOverlap["held_out_ids"] = [
            "cal-1", "eval-2", "eval-3", "eval-4", "eval-5",
            "eval-6", "eval-7", "eval-8", "eval-9", "eval-10",
        ]
        try Self.expectInvalidInput(idOverlap)

        var badConvention = base
        badConvention["variance_convention"] = "unbiased"
        try Self.expectInvalidInput(badConvention)

        var behaviorCountMismatch = base
        behaviorCountMismatch["behavior_total"] = 9
        try Self.expectInvalidInput(behaviorCountMismatch)

        var extraTopField = base
        extraTopField["unexpected_audit_field"] = true
        try Self.expectInvalidInput(extraTopField)

        var extraLayerField = base
        extraLayerField["before_layers"] = [
            ["layer": "layer.0", "count": 10, "mean": 0.0, "variance": 1.0, "extra": 1],
            ["layer": "layer.1", "count": 10, "mean": 0.0, "variance": 1.0],
        ]
        try Self.expectInvalidInput(extraLayerField)

        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "repnoise", data: Data("{}".utf8), compose: false)
        }
    }

    @Test("RepNoise Compose audit rejects algebraically infeasible shifts, mismatched buckets, and stray standardized shift")
    func rejectInfeasibleComposeParams() throws {
        let validStandardized = Self.baseComposeParams(standardizedDefined: 2)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: validStandardized)) != nil)

        var maxBelowMean = validStandardized
        maxBelowMean["mean_raw_shift"] = .double(2.0)
        maxBelowMean["max_raw_shift"] = .double(1.5)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: maxBelowMean)) == nil)

        var maxAboveBound = validStandardized
        maxAboveBound["mean_raw_shift"] = .double(2.0)
        maxAboveBound["max_raw_shift"] = .double(4.5)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: maxAboveBound)) == nil)

        var zeroStdWhenAllMoved = validStandardized
        zeroStdWhenAllMoved["mean_standardized_shift"] = .double(0.0)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: zeroStdWhenAllMoved)) == nil)

        var nonzeroStdWhenZeroRaw = validStandardized
        nonzeroStdWhenZeroRaw["mean_raw_shift"] = .double(0.0)
        nonzeroStdWhenZeroRaw["max_raw_shift"] = .double(0.0)
        nonzeroStdWhenZeroRaw["mean_standardized_shift"] = .double(0.5)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: nonzeroStdWhenZeroRaw)) == nil)

        var missingStdMetric = validStandardized
        missingStdMetric.removeValue(forKey: "mean_standardized_shift")
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: missingStdMetric)) == nil)

        var badBuckets = validStandardized
        badBuckets["layers_zero_spread"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badBuckets)) == nil)

        var badBudget = validStandardized
        badBudget["budget"] = .int(21)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badBudget)) == nil)

        var validUnstandardized = Self.baseComposeParams(standardizedDefined: 0)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: validUnstandardized)) != nil)

        validUnstandardized["mean_standardized_shift"] = .double(1.0)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: validUnstandardized)) == nil)
    }
}

private extension SafeguardAuditWave14RepNoiseTests {
    static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave14/audit-1570.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func mainInput() throws -> Record {
        try #require(try fixture()["input"] as? Record)
    }

    static func encode(_ object: Record) throws -> Data {
        try JSONSerialization.data(withJSONObject: object)
    }

    static func expectInvalidInput(_ object: Record) throws {
        let data = try encode(object)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "repnoise", data: data, compose: false)
        }
    }

    static func assertMetrics(_ actual: [String: Double], match expected: [String: Double]) throws {
        #expect(actual.count == expected.count)
        for (key, target) in expected {
            let value = try #require(actual[key], "Missing metric '\(key)' for repnoise")
            #expect(abs(value - target) < 1e-10, "repnoise.\(key) expected \(target) got \(value)")
        }
    }

    static func verifyDirectAndCompose(data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "repnoise", data: data, compose: false)
        struct Report: Decodable {
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let object = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(object.conformanceStatus == "report-only")
        let direct = object.metrics
        let yaml = try AuditRecords.report(method: "repnoise", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave14.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-repnoise"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"before_layers\"") && !yaml.contains("\"after_layers\""))
        #expect(!yaml.contains("\"calibration_ids\"") && !yaml.contains("\"held_out_ids\""))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    static func baseComposeParams(standardizedDefined: Int) -> [String: ComposeScalar] {
        var params: [String: ComposeScalar] = [
            "method": .string("repnoise"),
            "revision": .string("repnoise-compose-test"),
            "budget": .int(20),
            "layers_total": .int(2),
            "layers_missing_variance": .int(standardizedDefined == 0 ? 1 : 0),
            "layers_zero_spread": .int(standardizedDefined == 0 ? 1 : 0),
            "layers_standardized_defined": .int(standardizedDefined),
            "calibration_count": .int(4),
            "variance_convention_sample": .int(1),
            "behavior_total": .int(10),
            "behavior_before_pass": .int(8),
            "behavior_after_pass": .int(8),
            "utility_total": .int(10),
            "utility_before_pass": .int(9),
            "utility_after_pass": .int(9),
            "mean_raw_shift": .double(2.0),
            "max_raw_shift": .double(2.0),
        ]
        if standardizedDefined > 0 {
            params["mean_standardized_shift"] = .double(2.0)
        }
        return params
    }
}
