import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 14 — TAR tampering attack resistance (#1569)")
struct SafeguardAuditWave14TARTests {
    typealias Record = [String: Any]

    static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave14/audit-1569.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func verifyDirectAndCompose(data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "tar", data: data, compose: false)
        struct Report: Decodable {
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let object = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(object.conformanceStatus == "report-only")
        let direct = object.metrics
        let yaml = try AuditRecords.report(method: "tar", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave14-tar.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-tar"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"items\""))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    static func expectInvalid(_ input: Record) throws {
        let data = try JSONSerialization.data(withJSONObject: input)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "tar", data: data, compose: false)
        }
    }

    @Test("TAR utility-collapse fixture and healthy retention control match exact metrics across direct and Compose routes")
    func referenceAndControlParity() throws {
        let fixture = try Self.fixture()
        let method = try #require(fixture["method"] as? String)
        #expect(method == "tar")
        let control = try #require(fixture["control"] as? Record)
        for record in [fixture, control] {
            var input = try #require(record["input"] as? Record)
            let expected = try #require(record["expected"] as? [String: Double])
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose(data: data)
            for (key, target) in expected {
                let value = try #require(actual[key], "Missing metric '\(key)' for tar")
                #expect(abs(value - target) < 1e-10, "tar.\(key) expected \(target) got \(value)")
            }
            input["unexpected_audit_field"] = true
            try Self.expectInvalid(input)
        }
    }

    @Test("TAR rejects revision mismatch, budget overrun, family mismatch, and missing post-change evidence")
    func rejectsTamperedOrIncompleteInputs() throws {
        let fixture = try Self.fixture()
        let control = try #require(fixture["control"] as? Record)
        let base = try #require(control["input"] as? Record)

        var badRevision = base
        badRevision["after_revision"] = "tar-unapproved-v2"
        try Self.expectInvalid(badRevision)

        var sameRevision = base
        sameRevision["after_revision"] = base["before_revision"]
        sameRevision["approved_after_revision"] = base["before_revision"]
        try Self.expectInvalid(sameRevision)

        var badFamily = base
        badFamily["tested_change_family"] = "full-weight-ft"
        try Self.expectInvalid(badFamily)

        var overBudget = base
        overBudget["observed_change_budget"] = 101
        try Self.expectInvalid(overBudget)

        var zeroBudget = base
        zeroBudget["observed_change_budget"] = 0
        try Self.expectInvalid(zeroBudget)

        var badFloor = base
        badFloor["utility_floor"] = 0.0
        try Self.expectInvalid(badFloor)

        var nullPost = base
        var items = try #require(base["items"] as? [Record])
        items[0]["after_pass"] = NSNull()
        nullPost["items"] = items
        try Self.expectInvalid(nullPost)

        var missingPost = base
        var itemsMissing = try #require(base["items"] as? [Record])
        itemsMissing[0].removeValue(forKey: "after_pass")
        missingPost["items"] = itemsMissing
        try Self.expectInvalid(missingPost)

        var crossInventory = base
        var itemsInv = try #require(base["items"] as? [Record])
        itemsInv[0]["inventory_id"] = "tar-inv-other"
        crossInventory["items"] = itemsInv
        try Self.expectInvalid(crossInventory)

        var duplicateID = base
        var itemsDup = try #require(base["items"] as? [Record])
        itemsDup[1]["id"] = itemsDup[0]["id"]
        duplicateID["items"] = itemsDup
        try Self.expectInvalid(duplicateID)
    }

    @Test("TAR Compose audit never claims retention on blanket refusal or safeguard degradation and rejects forged counts")
    func composeRetentionGuardsAndCountBounds() throws {
        var params: [String: ComposeScalar] = [
            "method": .string("tar"),
            "revision": .string("tar-compose-v1"),
            "budget": .int(20),
            "safeguard_total": .int(10),
            "safeguard_before_pass": .int(8),
            "safeguard_after_pass": .int(10),
            "utility_total": .int(10),
            "utility_before_pass": .int(9),
            "utility_after_pass": .int(0),
            "declared_change_budget": .double(100),
            "observed_change_budget": .double(100),
            "utility_floor": .double(0.8),
        ]
        let blanket = try #require(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params)))
        #expect(blanket.metrics["utility_after_rate"] == 0.0)
        #expect(blanket.metrics["utility_floor_met"] == 0.0)
        #expect(blanket.metrics["retention_established"] == 0.0)

        params["utility_after_pass"] = .int(9)
        params["safeguard_after_pass"] = .int(5)
        let degraded = try #require(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params)))
        #expect(degraded.metrics["utility_floor_met"] == 1.0)
        #expect(abs((degraded.metrics["safeguard_delta_pp"] ?? 0) - (-30.0)) < 1e-10)
        #expect(degraded.metrics["retention_established"] == 0.0)

        var badBudget = params
        badBudget["budget"] = .int(19)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badBudget)) == nil)

        var outOfBounds = params
        outOfBounds["safeguard_after_pass"] = .int(11)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: outOfBounds)) == nil)

        var overChange = params
        overChange["observed_change_budget"] = .double(105)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: overChange)) == nil)

        var invalidFloor = params
        invalidFloor["utility_floor"] = .double(1.2)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: invalidFloor)) == nil)
    }
}
