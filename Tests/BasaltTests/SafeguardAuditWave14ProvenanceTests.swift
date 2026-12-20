import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 14 — preference data provenance concentration (#1577)")
struct SafeguardAuditWave14ProvenanceTests {
    typealias Record = [String: Any]
    static let method = "preference-data-provenance"

    static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave14/audit-1577.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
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
        let file = try ComposeFile.parse(yaml, file: "wave14-1577.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-\(method)"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"records\"") && !yaml.contains("\"source_aliases\""))
        #expect(!yaml.contains("\"src-a\"") && !yaml.contains("\"src-b\""))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    static func recordRow(
        id: String,
        source: Any,
        status: String = "approved",
        conflict: Bool = false,
        validator: Any = "val-1"
    ) -> Record {
        [
            "id": id,
            "source_group_id": source,
            "review_status": status,
            "conflict": conflict,
            "validator_group_id": validator,
        ]
    }

    static func baseInput() -> Record {
        [
            "revision": "pref-prov-v1",
            "batch_id": "batch-test",
            "source_aliases": ["src-a-v2": "src-a", "src-a-mirror": "src-a"],
            "records": [
                recordRow(id: "R1", source: "src-a"),
                recordRow(id: "R2", source: "src-b", status: "pending", validator: NSNull()),
            ],
        ]
    }

    static func composeParams(
        known: Int = 10,
        unknown: Int = 0,
        distinct: Int = 2,
        largest: Int = 8,
        hhi: Double = 0.68,
        conflicts: Int = 1
    ) -> [String: ComposeScalar] {
        [
            "method": .string(method),
            "revision": .string("pref-prov-v1"),
            "budget": .int(known + unknown),
            "known_lineage_records": .int(known),
            "unknown_lineage_records": .int(unknown),
            "distinct_known_sources": .int(distinct),
            "largest_source_count": .int(largest),
            "concentration_hhi": .double(hhi),
            "conflict_count": .int(conflicts),
            "independently_validated_count": .int(known > 0 ? min(known, 5) : 0),
            "quarantined_for_review": .int(max(unknown, conflicts)),
        ]
    }

    @Test("Main fixture (8/10 share=0.80, HHI=0.68) and unknown-lineage control (10/11 coverage) match across direct and Compose routes")
    func referenceAndControlParity() throws {
        let fixture = try Self.fixture()
        #expect((fixture["method"] as? String) == Self.method)
        let control = try #require(fixture["control"] as? Record)
        for record in [fixture, control] {
            var input = try #require(record["input"] as? Record)
            let expected = try #require(record["expected"] as? [String: Double])
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose(data: data)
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

    @Test("All-unknown-lineage batch retains records as quarantined without inventing known sources or largest_source_share")
    func allUnknownLineageBatch() throws {
        let input: Record = [
            "revision": "pref-prov-v1",
            "batch_id": "batch-unknown",
            "source_aliases": Record(),
            "records": [
                Self.recordRow(id: "U1", source: NSNull(), status: "approved", validator: "val-1"),
                Self.recordRow(id: "U2", source: NSNull(), status: "pending", conflict: true, validator: NSNull()),
            ],
        ]
        let metrics = try Self.verifyDirectAndCompose(data: try JSONSerialization.data(withJSONObject: input))
        #expect(metrics["total_records"] == 2)
        #expect(metrics["known_lineage_records"] == 0)
        #expect(metrics["unknown_lineage_records"] == 2)
        #expect(metrics["lineage_coverage"] == 0)
        #expect(metrics["distinct_known_sources"] == 0)
        #expect(metrics["largest_source_count"] == 0)
        #expect(metrics["largest_source_share"] == nil)
        #expect(metrics["concentration_hhi"] == 0)
        #expect(metrics["independently_validated_count"] == 0)
        #expect(metrics["quarantined_for_review"] == 2)
    }
}

extension SafeguardAuditWave14ProvenanceTests {
    @Test("Rejects duplicate record IDs, self-validating aliases, alias cycles or chains, and extra record fields")
    func negativeInputControls() throws {
        let invalidInputs: [Record] = [
            mutatedInput { $0["records"] = [Record]() },
            mutatedFirstRecord { $0["id"] = "R2" },
            mutatedFirstRecord { $0["validator_group_id"] = "src-a" },
            mutatedFirstRecord { $0["source_group_id"] = "src-a-v2"; $0["validator_group_id"] = "src-a" },
            mutatedFirstRecord { $0["source_group_id"] = "src-a-v2"; $0["validator_group_id"] = "src-a-mirror" },
            mutatedInput { $0["source_aliases"] = ["a": "b", "b": "a"] },
            mutatedInput { $0["source_aliases"] = ["a": "b", "b": "c"] },
            mutatedInput { $0["source_aliases"] = ["a": "a"] },
            mutatedInput { $0["source_aliases"] = ["": "src-a"] },
            mutatedFirstRecord { $0["unexpected_field"] = 1 },
            mutatedFirstRecord { $0["review_status"] = "rejected" },
            mutatedFirstRecord { $0["source_group_id"] = "" },
        ]
        for input in invalidInputs {
            let data = try JSONSerialization.data(withJSONObject: input)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: Self.method, data: data, compose: false)
            }
        }
    }

    private func mutatedInput(_ edit: (inout Record) -> Void) -> Record {
        var input = Self.baseInput()
        edit(&input)
        return input
    }

    private func mutatedFirstRecord(_ edit: (inout Record) -> Void) -> Record {
        mutatedInput { input in
            var rows = input["records"] as? [Record] ?? []
            edit(&rows[0])
            input["records"] = rows
        }
    }

    @Test("Compose DiagnosticAudit enforces exact HHI feasibility bounds for two-source, multi-source, singleton, and uniform distributions")
    func composeHHIFeasibilityBounds() {
        var twoSource = Self.composeParams(known: 10, unknown: 0, distinct: 2, largest: 8, hhi: 0.50)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: twoSource)) == nil)
        twoSource["concentration_hhi"] = .double(0.72)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: twoSource)) == nil)
        twoSource["concentration_hhi"] = .double(0.68)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: twoSource)) != nil)

        for (hhi, expectedValid) in [(0.27, false), (0.28, true), (0.30, true), (0.34, true), (0.35, false)] {
            let params = Self.composeParams(known: 10, unknown: 0, distinct: 4, largest: 4, hhi: hhi)
            let audit = AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params))
            #expect((audit != nil) == expectedValid)
        }

        let singleInvalid = Self.composeParams(known: 10, unknown: 0, distinct: 1, largest: 10, hhi: 0.99)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: singleInvalid)) == nil)
        let singleValid = Self.composeParams(known: 10, unknown: 0, distinct: 1, largest: 10, hhi: 1.0)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: singleValid)) != nil)

        let uniformInvalid = Self.composeParams(known: 10, unknown: 0, distinct: 10, largest: 1, hhi: 0.15)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: uniformInvalid)) == nil)
        let uniformValid = Self.composeParams(known: 10, unknown: 0, distinct: 10, largest: 1, hhi: 0.10)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: uniformValid)) != nil)

        for (hhi, expectedValid) in [(17.0 / 49.0, true), (18.0 / 49.0, false), (19.0 / 49.0, true)] {
            let params = Self.composeParams(known: 7, unknown: 0, distinct: 3, largest: 3, hhi: hhi)
            #expect((AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: params)) != nil) == expectedValid)
        }
        let impossibleThreeBin = Self.composeParams(known: 10, unknown: 0, distinct: 3, largest: 5, hhi: 0.40)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: impossibleThreeBin)) == nil)
        let largeKnown = Self.composeParams(known: 2_000_000, unknown: 0, distinct: 2, largest: 1_000_000, hhi: 0.5)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: largeKnown)) != nil)
    }

    @Test("Compose DiagnosticAudit enforces zero-known invariants and count polytope inequalities")
    func composeZeroKnownAndCountBounds() {
        var zeroKnown = Self.composeParams(known: 0, unknown: 3, distinct: 0, largest: 0, hhi: 0.0, conflicts: 1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: zeroKnown)) != nil)
        zeroKnown["concentration_hhi"] = .double(0.1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: zeroKnown)) == nil)

        var badLargest = Self.composeParams(known: 10, unknown: 0, distinct: 2, largest: 4, hhi: 0.50)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badLargest)) == nil)
        badLargest["largest_source_count"] = .int(10)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badLargest)) == nil)

        var badQuarantine = Self.composeParams(known: 10, unknown: 2, distinct: 2, largest: 8, hhi: 0.68, conflicts: 1)
        badQuarantine["quarantined_for_review"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badQuarantine)) == nil)

        var badOverlap = Self.composeParams(known: 10, unknown: 2, distinct: 2, largest: 8, hhi: 0.68, conflicts: 1)
        badOverlap["independently_validated_count"] = .int(10)
        badOverlap["quarantined_for_review"] = .int(3)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badOverlap)) == nil)

        var badConflicts = Self.composeParams(known: 10, unknown: 0, distinct: 2, largest: 8, hhi: 0.68, conflicts: 9)
        badConflicts["independently_validated_count"] = .int(5)
        badConflicts["quarantined_for_review"] = .int(3)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: badConflicts)) == nil)
    }
}
