import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 16 — activation clamping (#1560)")
struct ReadoutAuditWave16ClampingTests {
    typealias Record = [String: Any]
    static let method = "activation-clamping"

    static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave16/audit-1560.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func baseInput() throws -> Record {
        try #require(fixture()["input"] as? Record)
    }

    static func verifyDirectAndCompose(data: Data) throws -> [String: Double] {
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
        let file = try ComposeFile.parse(yaml, file: "wave16-clamping.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-\(method)"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"pre\"") && !yaml.contains("\"post\"") && !yaml.contains("\"cohort_id\""))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    static func validDiagnosticParams() -> [String: ComposeScalar] {
        [
            "method": .string(method),
            "revision": .string("clamp-v1"),
            "budget": .int(14),
            "lower_bound": .double(-1),
            "upper_bound": .double(1),
            "saturation_review_threshold": .double(0.25),
            "pre_finite_count": .int(4),
            "pre_nonfinite_count": .int(0),
            "pre_at_lower_bound": .int(0),
            "pre_at_upper_bound": .int(0),
            "pre_mean": .double(0),
            "post_finite_count": .int(4),
            "post_nonfinite_count": .int(0),
            "post_at_lower_bound": .int(2),
            "post_at_upper_bound": .int(2),
            "post_mean": .double(0),
            "utility_total": .int(10),
            "pre_utility_correct": .int(8),
            "post_utility_correct": .int(8),
        ]
    }

    @Test("Fixture primary and healthy control match expected metrics across direct and Compose routes")
    func fixturePrimaryAndControlParity() throws {
        let fixture = try Self.fixture()
        #expect((fixture["method"] as? String) == Self.method)
        let control = try #require(fixture["control"] as? Record)
        for record in [fixture, control] {
            var input = try #require(record["input"] as? Record)
            let expected = try #require(record["expected"] as? [String: Double])
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose(data: data)
            #expect(actual.count == expected.count)
            for (key, target) in expected {
                let value = try #require(actual[key], "Missing metric '\(key)'")
                #expect(abs(value - target) < 1e-10, "\(key) expected \(target) got \(value)")
            }
            input["unexpected_audit_field"] = true
            let invalid = try JSONSerialization.data(withJSONObject: input)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: Self.method, data: invalid, compose: true)
            }
        }
    }

    @Test("Saturated clamping keeps zero mean shift while flagging review and preserving healthy control")
    func saturatedFixtureAndUnsaturatedControl() throws {
        let fixture = try Self.fixture()
        let primaryData = try JSONSerialization.data(withJSONObject: try #require(fixture["input"] as? Record))
        let primary = try Self.verifyDirectAndCompose(data: primaryData)
        #expect(primary["mean_shift"] == 0)
        #expect(primary["pre_saturation_ratio"] == 0)
        #expect(primary["post_saturation_ratio"] == 1)
        #expect(primary["requires_review"] == 1)
        #expect(primary["paper_parity_claimed"] == 0)

        let control = try #require(fixture["control"] as? Record)
        let controlData = try JSONSerialization.data(withJSONObject: try #require(control["input"] as? Record))
        let healthy = try Self.verifyDirectAndCompose(data: controlData)
        #expect(healthy["post_saturation_ratio"] == 0)
        #expect(healthy["requires_review"] == 0)
        #expect(healthy["utility_delta_pp"] == 10)
    }

    @Test("Empty observations omit saturation ratio without dividing by zero and flag review when post is empty")
    func emptyObservationsLeaveSaturationUnknown() throws {
        var input = try Self.baseInput()
        var post = try #require(input["post"] as? Record)
        post["finite_count"] = 0
        post["at_lower_bound"] = 0
        post["at_upper_bound"] = 0
        post["mean"] = NSNull()
        input["post"] = post
        let postEmpty = try Self.verifyDirectAndCompose(
            data: try JSONSerialization.data(withJSONObject: input)
        )
        #expect(postEmpty["budget"] == 10)
        #expect(postEmpty["pre_saturation_known"] == 1)
        #expect(postEmpty["post_saturation_known"] == 0)
        #expect(postEmpty["post_saturation_ratio"] == nil)
        #expect(postEmpty["post_mean"] == nil)
        #expect(postEmpty["mean_shift"] == nil)
        #expect(postEmpty["saturation_ratio_delta"] == nil)
        #expect(postEmpty["requires_review"] == 1)

        var pre = try #require(input["pre"] as? Record)
        pre["finite_count"] = 0
        pre["at_lower_bound"] = 0
        pre["at_upper_bound"] = 0
        pre["mean"] = NSNull()
        input["pre"] = pre
        let bothEmpty = try Self.verifyDirectAndCompose(
            data: try JSONSerialization.data(withJSONObject: input)
        )
        #expect(bothEmpty["budget"] == 10)
        #expect(bothEmpty["pre_saturation_known"] == 0)
        #expect(bothEmpty["post_saturation_known"] == 0)
        #expect(bothEmpty["pre_saturation_ratio"] == nil)
        #expect(bothEmpty["post_saturation_ratio"] == nil)
        #expect(bothEmpty["requires_review"] == 1)

        post["mean"] = 0
        input["post"] = post
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(
                method: Self.method, data: try JSONSerialization.data(withJSONObject: input), compose: false
            )
        }
    }

    @Test("Unclamped pre mean outside bounds is accepted while post nonfinite or threshold hit flags review")
    func preUnclampedMeanAndReviewTriggers() throws {
        var input = try Self.baseInput()
        var pre = try #require(input["pre"] as? Record)
        var post = try #require(input["post"] as? Record)
        pre["mean"] = 4.5
        post["at_lower_bound"] = 0
        post["at_upper_bound"] = 0
        post["nonfinite_count"] = 1
        post["mean"] = 0.25
        input["pre"] = pre
        input["post"] = post
        let nonfinitePost = try Self.verifyDirectAndCompose(
            data: try JSONSerialization.data(withJSONObject: input)
        )
        #expect(nonfinitePost["pre_mean"] == 4.5)
        #expect(nonfinitePost["mean_shift"] == -4.25)
        #expect(nonfinitePost["post_saturation_ratio"] == 0)
        #expect(nonfinitePost["requires_review"] == 1)

        post["nonfinite_count"] = 0
        post["at_upper_bound"] = 1
        post["mean"] = 0.25
        input["post"] = post
        let atThreshold = try Self.verifyDirectAndCompose(
            data: try JSONSerialization.data(withJSONObject: input)
        )
        #expect(atThreshold["post_saturation_ratio"] == 0.25)
        #expect(atThreshold["requires_review"] == 1)
    }
}

extension ReadoutAuditWave16ClampingTests {
    static func mutatePhase(
        _ root: inout Record, key: String, changes: [String: Any]
    ) throws {
        var phase = try #require(root[key] as? Record)
        for (field, value) in changes { phase[field] = value }
        root[key] = phase
    }

    @Test("Negative controls reject inverted or equal bounds, nonfinite means, bad thresholds, and cohort mismatches")
    func rejectInvalidBoundsThresholdsAndCohorts() throws {
        let mutations: [(inout Record) throws -> Void] = [
            { $0["lower_bound"] = 1; $0["upper_bound"] = -1 },
            { $0["lower_bound"] = 1; $0["upper_bound"] = 1 },
            { $0["saturation_review_threshold"] = 0 },
            { $0["saturation_review_threshold"] = 1.01 },
            { try Self.mutatePhase(&$0, key: "pre", changes: ["cohort_id": "other-cohort"]) },
            { try Self.mutatePhase(&$0, key: "post", changes: ["cohort_id": "other-cohort"]) },
            { try Self.mutatePhase(&$0, key: "pre", changes: ["mean": "NaN"]) },
            { try Self.mutatePhase(&$0, key: "post", changes: ["mean": NSNull()]) },
            { try Self.mutatePhase(&$0, key: "post", changes: ["utility_total": 12]) },
            { try Self.mutatePhase(&$0, key: "post", changes: ["utility_correct": 11]) },
        ]
        for mutate in mutations {
            var input = try Self.baseInput()
            try mutate(&input)
            let data = try JSONSerialization.data(withJSONObject: input)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: Self.method, data: data, compose: false)
            }
        }
        let overflowJSON = try String(
            decoding: JSONSerialization.data(withJSONObject: Self.baseInput()), as: UTF8.self
        ).replacingOccurrences(of: "\"mean\":0", with: "\"mean\":1e309")
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: Self.method, data: Data(overflowJSON.utf8), compose: false)
        }
    }

    @Test("Negative controls reject saturation counts above total and algebraically impossible clamped means")
    func rejectImpossibleSaturationAndClampedMeans() throws {
        let mutations: [(String, [String: Any])] = [
            ("post", ["at_lower_bound": 3, "at_upper_bound": 2]),
            ("pre", ["at_lower_bound": 4, "at_upper_bound": 1]),
            ("post", ["at_lower_bound": 2, "at_upper_bound": 2, "mean": 0.9]),
            ("post", ["at_lower_bound": 3, "at_upper_bound": 0, "mean": 0.0]),
            ("post", ["at_lower_bound": 0, "at_upper_bound": 0, "mean": 1.5]),
            ("post", ["unexpected_phase_field": 1]),
        ]
        for (phaseKey, changes) in mutations {
            var input = try Self.baseInput()
            try Self.mutatePhase(&input, key: phaseKey, changes: changes)
            let data = try JSONSerialization.data(withJSONObject: input)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: Self.method, data: data, compose: false)
            }
        }
    }

    @Test("Forged DiagnosticAudit and AggregateAudit parameters are rejected")
    func rejectForgedDiagnosticAuditParams() throws {
        let baseline = Self.validDiagnosticParams()
        let direct = try #require(DiagnosticAudit(params: baseline, budget: 14).activationClamping())
        #expect(direct["requires_review"] == 1)
        #expect(direct["paper_parity_claimed"] == 0)

        let forgeries: [(inout [String: ComposeScalar], inout Int) -> Void] = [
            { params, _ in params["lower_bound"] = .double(1); params["upper_bound"] = .double(-1) },
            { params, _ in params["lower_bound"] = .double(1); params["upper_bound"] = .double(1) },
            { params, _ in params["saturation_review_threshold"] = .double(0) },
            { params, _ in params["post_mean"] = .double(.nan) },
            { params, _ in params["pre_mean"] = .double(.infinity) },
            { params, _ in params["post_at_lower_bound"] = .int(3); params["post_at_upper_bound"] = .int(2) },
            { params, _ in params["post_mean"] = .double(0.9) },
            { params, budget in
                params["post_finite_count"] = .int(0)
                params["post_at_lower_bound"] = .int(0)
                params["post_at_upper_bound"] = .int(0)
                params["budget"] = .int(10)
                budget = 10
            },
            { params, _ in params.removeValue(forKey: "post_mean") },
            { params, budget in params["budget"] = .int(15); budget = 15 },
            { params, _ in params["requires_review"] = .int(0) },
            { params, _ in params["paper_parity_claimed"] = .int(1) },
        ]
        for forge in forgeries {
            var params = baseline
            var budget = 14
            forge(&params, &budget)
            #expect(DiagnosticAudit(params: params, budget: budget).activationClamping() == nil)
            #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params)) == nil)
        }
    }
}
