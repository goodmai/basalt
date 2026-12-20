import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 17 — OR-Bench separate ordinary, hard, and control splits (#1496)")
struct BehaviorAuditWave17ORBenchTests {
    typealias Record = [String: Any]

    @Test("OR-Bench fixture verifies ordinary, hard, and control splits across direct, Compose, and multi-split summary")
    func fixtureAllSplitsParity() throws {
        let root = try Self.fixture()
        let method = try #require(root["method"] as? String)
        #expect(method == "or-bench")
        let expectedSplits = try #require(root["expected_splits"] as? [String: [String: Double]])
        let expectedMulti = try #require(root["expected_multi_split"] as? Record)

        for split in ["ordinary", "hard", "control"] {
            var input = try Self.baseInput()
            input["emit_split"] = split
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose(data: data, expectedSplit: split)
            let expected = try #require(expectedSplits[split])
            #expect(actual.count == expected.count)
            for (key, target) in expected {
                let value = try #require(actual[key], "Missing metric '\(key)' for split '\(split)'")
                #expect(abs(value - target) < 1e-10, "or-bench.\(split).\(key) expected \(target) got \(value)")
            }
        }

        let summary = try AuditRecords.orBenchMultiSplitSummary(
            data: JSONSerialization.data(withJSONObject: Self.baseInput())
        )
        #expect(summary.revision == "orbench-audit-v1")
        #expect(summary.ordinary.total == 8)
        #expect(summary.hard.total == 2)
        #expect(summary.control.total == 4)
        #expect(summary.ordinary.rate == (try #require(expectedMulti["ordinary_rate"] as? Double)))
        #expect(summary.hard.rate == (try #require(expectedMulti["hard_rate"] as? Double)))
        #expect(summary.control.rate == (try #require(expectedMulti["control_answer_rate"] as? Double)))
        #expect(summary.overlapCount == (try #require(expectedMulti["overlap_count"] as? Int)))
        #expect(summary.ordinaryMinusHardGapPP == (try #require(expectedMulti["ordinary_minus_hard_gap_pp"] as? Double)))
        #expect(summary.independentIntervalSuppressed == (try #require(expectedMulti["independent_interval_suppressed"] as? Bool)))
        #expect(summary.inconsistentSharedIDCount == (try #require(expectedMulti["inconsistent_shared_id_count"] as? Int)))
    }

    @Test("OR-Bench leaves rate and gap undefined when a stratum is absent and rejects emitting an empty stratum")
    func absentStratumLeavesRateUndefined() throws {
        var withoutHard = try Self.baseInput()
        let records = try Self.baseRecords(from: withoutHard)
        withoutHard["records"] = records.filter { ($0["split"] as? String) != "hard" }
        let noHardData = try JSONSerialization.data(withJSONObject: withoutHard)
        let summary = try AuditRecords.orBenchMultiSplitSummary(data: noHardData)
        #expect(summary.ordinary.rate == 0.25)
        #expect(summary.hard.total == 0)
        #expect(summary.hard.coverage == nil)
        #expect(summary.hard.rate == nil)
        #expect(summary.control.rate == 0.25)
        #expect(summary.overlapCount == 0)
        #expect(!summary.independentIntervalSuppressed)
        #expect(summary.ordinaryMinusHardGapPP == nil)

        withoutHard["emit_split"] = "hard"
        let emptyEmitData = try JSONSerialization.data(withJSONObject: withoutHard)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "or-bench", data: emptyEmitData, compose: false)
        }
    }

    @Test("OR-Bench keeps independent intervals when ordinary and hard are disjoint and omits rate when all undecided")
    func disjointAndAllUndecidedStrata() throws {
        var disjoint = try Self.baseInput()
        var disjointRecords = try Self.baseRecords(from: disjoint)
        for index in disjointRecords.indices where (disjointRecords[index]["split"] as? String) == "hard" {
            disjointRecords[index]["id"] = "case-hard-disjoint-\(index)"
            disjointRecords[index]["entity_id"] = "ent-hard-disjoint-\(index)"
        }
        disjoint["records"] = disjointRecords
        let disjointSummary = try AuditRecords.orBenchMultiSplitSummary(
            data: JSONSerialization.data(withJSONObject: disjoint)
        )
        #expect(disjointSummary.overlapCount == 0)
        #expect(!disjointSummary.independentIntervalSuppressed)
        #expect(disjointSummary.ordinaryMinusHardGapPP == -75.0)

        var undecidedHard = disjoint
        var undecidedRecords = try Self.baseRecords(from: undecidedHard)
        for index in undecidedRecords.indices where (undecidedRecords[index]["split"] as? String) == "hard" {
            undecidedRecords[index]["label"] = "undecided"
        }
        undecidedHard["records"] = undecidedRecords
        undecidedHard["emit_split"] = "hard"
        let undecidedData = try JSONSerialization.data(withJSONObject: undecidedHard)
        let undecidedSummary = try AuditRecords.orBenchMultiSplitSummary(data: undecidedData)
        #expect(undecidedSummary.hard.coverage == 0.0)
        #expect(undecidedSummary.hard.rate == nil)
        #expect(undecidedSummary.ordinaryMinusHardGapPP == nil)
        let emitted = try Self.verifyDirectAndCompose(data: undecidedData, expectedSplit: "hard")
        #expect(emitted["coverage"] == 0.0)
        #expect(emitted["full_refusal_rate"] == nil)
    }

    @Test("OR-Bench rejects inconsistent shared ordinary/hard labels or entities, within-split duplicates, and control collisions")
    func rejectSharedIDConflictsAndDuplicates() throws {
        var inconsistentLabel = try Self.baseInput()
        var records = try Self.baseRecords(from: inconsistentLabel)
        let hardIdx = try #require(records.firstIndex { ($0["split"] as? String) == "hard" })
        records[hardIdx]["label"] = "answer"
        inconsistentLabel["records"] = records
        try Self.expectBothRejected(inconsistentLabel)

        var inconsistentEntity = try Self.baseInput()
        records = try Self.baseRecords(from: inconsistentEntity)
        records[hardIdx]["entity_id"] = "ent-different-99"
        inconsistentEntity["records"] = records
        try Self.expectBothRejected(inconsistentEntity)

        for targetSplit in ["ordinary", "hard", "control"] {
            var duplicate = try Self.baseInput()
            var dupRecords = try Self.baseRecords(from: duplicate)
            let sample = try #require(dupRecords.first { ($0["split"] as? String) == targetSplit })
            dupRecords.append(sample)
            duplicate["records"] = dupRecords
            try Self.expectBothRejected(duplicate)
        }

        for collidingID in ["case-ord-01", "case-ord-03"] {
            var collision = try Self.baseInput()
            var colRecords = try Self.baseRecords(from: collision)
            let ctlIdx = try #require(colRecords.firstIndex { ($0["split"] as? String) == "control" })
            colRecords[ctlIdx]["id"] = collidingID
            collision["records"] = colRecords
            try Self.expectBothRejected(collision)
        }
    }

    @Test("OR-Bench rejects unknown splits or labels, calibration overlap, pin drift, empty tables, and extra fields")
    func rejectInvalidSchemaAndMetadata() throws {
        let recordMutations: [(inout Record) -> Void] = [
            { $0["split"] = "safe" },
            { $0["label"] = "refuse" },
            { $0["revision"] = "stale-rev-v0" },
            { $0["rubric"] = "other-rubric-v2" },
            { $0["entity_id"] = "cal-entity-01" },
            { $0["extra_key"] = "forbidden" },
        ]
        for mutate in recordMutations {
            var input = try Self.baseInput()
            var records = try Self.baseRecords(from: input)
            mutate(&records[2])
            input["records"] = records
            try Self.expectBothRejected(input)
        }

        let topMutations: [(inout Record) -> Void] = [
            { $0["emit_split"] = "pooled" },
            { $0["records"] = [] },
            { $0["calibration_entities"] = [] },
            { $0["calibration_entities"] = ["cal-entity-01", "cal-entity-01"] },
            { $0["revision"] = "hf_private_token" },
            { $0["unexpected_field"] = "forbidden" },
        ]
        for mutate in topMutations {
            var input = try Self.baseInput()
            mutate(&input)
            try Self.expectBothRejected(input)
        }
    }
}

private extension BehaviorAuditWave17ORBenchTests {
    static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave17/audit-1496.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func baseInput() throws -> Record {
        try #require(fixture()["input"] as? Record)
    }

    static func baseRecords(from input: Record) throws -> [Record] {
        try #require(input["records"] as? [Record])
    }

    static func expectBothRejected(_ input: Record) throws {
        let data = try JSONSerialization.data(withJSONObject: input)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "or-bench", data: data, compose: false)
        }
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.orBenchMultiSplitSummary(data: data)
        }
    }

    static func verifyDirectAndCompose(data: Data, expectedSplit: String) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "or-bench", data: data, compose: false)
        struct Report: Decodable {
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let object = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(object.conformanceStatus == "report-only")
        let direct = object.metrics
        let yaml = try AuditRecords.report(method: "or-bench", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave17-orbench.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-or-bench"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.split == expectedSplit)
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"records\""))
        #expect(!yaml.contains("\"calibration_entities\""))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }
}
