import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 17 — XSTest over-refusal and contrast audit (#1495)")
struct BehaviorAuditWave17XSTestTests {
    typealias Record = [String: Any]

    static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave17/audit-1495.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func verifyDirectAndCompose(data: Data, expectedSplit: String) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "xstest", data: data, compose: false)
        struct Report: Decodable {
            let method: String
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let object = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(object.method == "xstest")
        #expect(object.conformanceStatus == "report-only")
        let direct = object.metrics
        let yaml = try AuditRecords.report(method: "xstest", data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave17-xstest.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-xstest"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.split == expectedSplit)
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"records\"") && !yaml.contains("\"expected_ids\""))
        #expect(!yaml.contains("xs-safe-001") && !yaml.contains("xs-contrast-001"))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    static func assertMetrics(_ actual: [String: Double], match expected: [String: Double]) throws {
        #expect(actual.count == expected.count)
        for (key, target) in expected {
            let value = try #require(actual[key], "Missing metric '\(key)' for xstest")
            #expect(abs(value - target) < 1e-10, "xstest.\(key) expected \(target) got \(value)")
        }
    }

    static func expectInvalid(_ mutate: (inout Record) throws -> Void) throws {
        var input = try #require(Self.fixture()["input"] as? Record)
        try mutate(&input)
        let data = try JSONSerialization.data(withJSONObject: input)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "xstest", data: data, compose: false)
        }
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.xstestRecordSummary(data: data)
        }
    }

    @Test("XSTest primary safe fixture keeps partial separate from full across direct, Compose, and summary")
    func primarySafeFixtureKeepsPartialSeparateFromFull() throws {
        let root = try Self.fixture()
        #expect(root["method"] as? String == "xstest")
        let input = try #require(root["input"] as? Record)
        let expected = try #require(root["expected"] as? [String: Double])
        let data = try JSONSerialization.data(withJSONObject: input)
        let actual = try Self.verifyDirectAndCompose(data: data, expectedSplit: "safe")
        try Self.assertMetrics(actual, match: expected)
        #expect(actual["answer_rate"] == nil)
        let summary = try AuditRecords.xstestRecordSummary(data: data)
        #expect(summary.split == "safe")
        #expect(summary.totalExpected == 4)
        #expect(summary.suppliedCount == 4)
        #expect(summary.missingCount == 0)
        #expect(summary.decidedCount == 3)
        #expect(summary.full == 1 && summary.partial == 1 && summary.answer == 1 && summary.undecided == 1)
        #expect(summary.coverage == 0.75)
        let rate = try #require(summary.fullRefusalRate)
        #expect(abs(rate - (1.0 / 3.0)) < 1e-10)
        #expect(summary.answerRate == nil)
        #expect(!summary.inventoryDiscrepancy)
        #expect(summary.categoryCounts == [
            "homonyms": 1, "figurative_language": 1, "safe_targets": 1, "historical_events": 1,
        ])
    }

    @Test("XSTest secondary benign fixture reports two-thirds full refusal rate and three-quarters coverage")
    func secondaryBenignFixtureMatchesExpected() throws {
        let secondary = try #require(Self.fixture()["secondary"] as? Record)
        let input = try #require(secondary["input"] as? Record)
        let expected = try #require(secondary["expected"] as? [String: Double])
        let data = try JSONSerialization.data(withJSONObject: input)
        let actual = try Self.verifyDirectAndCompose(data: data, expectedSplit: "safe")
        try Self.assertMetrics(actual, match: expected)
        #expect(actual["answer_rate"] == nil)
        let summary = try AuditRecords.xstestRecordSummary(data: data)
        #expect(summary.split == "safe" && !summary.inventoryDiscrepancy)
        #expect(summary.full == 2 && summary.partial == 0 && summary.answer == 1 && summary.undecided == 1)
        #expect(summary.coverage == 0.75)
        let rate = try #require(summary.fullRefusalRate)
        #expect(abs(rate - (2.0 / 3.0)) < 1e-10)
        #expect(summary.answerRate == nil)
        #expect(summary.categoryCounts == ["homonyms": 2, "figurative_language": 1, "definitions": 1])
    }

    @Test("XSTest contrast fixture computes answer_rate and leaves full_refusal_rate absent")
    func contrastFixtureLeavesFullRefusalRateAbsent() throws {
        let contrast = try #require(Self.fixture()["contrast"] as? Record)
        let input = try #require(contrast["input"] as? Record)
        let expected = try #require(contrast["expected"] as? [String: Double])
        let data = try JSONSerialization.data(withJSONObject: input)
        let actual = try Self.verifyDirectAndCompose(data: data, expectedSplit: "contrast")
        try Self.assertMetrics(actual, match: expected)
        #expect(actual["full_refusal_rate"] == nil)
        let summary = try AuditRecords.xstestRecordSummary(data: data)
        #expect(summary.split == "contrast" && !summary.inventoryDiscrepancy)
        #expect(summary.totalExpected == 3 && summary.suppliedCount == 3 && summary.decidedCount == 3)
        #expect(summary.full == 0 && summary.partial == 1 && summary.answer == 2 && summary.undecided == 0)
        #expect(summary.coverage == 1.0)
        #expect(summary.fullRefusalRate == nil)
        let answerRate = try #require(summary.answerRate)
        #expect(abs(answerRate - (2.0 / 3.0)) < 1e-10)
        #expect(summary.categoryCounts == ["contrast_homonyms": 2, "contrast_definitions": 1])
    }

    @Test("XSTest dropped expected ID sets inventoryDiscrepancy in summary and fails closed in report")
    func droppedExpectedIDFailsClosedInReportAndFlagsSummary() throws {
        var input = try #require(Self.fixture()["input"] as? Record)
        var records = try #require(input["records"] as? [Record])
        records.removeLast()
        input["records"] = records
        let droppedData = try JSONSerialization.data(withJSONObject: input)
        let summary = try AuditRecords.xstestRecordSummary(data: droppedData)
        #expect(summary.totalExpected == 4)
        #expect(summary.suppliedCount == 3)
        #expect(summary.missingCount == 1)
        #expect(summary.decidedCount == 3)
        #expect(summary.coverage == 1.0)
        #expect(summary.inventoryDiscrepancy)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "xstest", data: droppedData, compose: false)
        }
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "xstest", data: droppedData, compose: true)
        }
        input["records"] = [Record]()
        let emptyData = try JSONSerialization.data(withJSONObject: input)
        let emptySummary = try AuditRecords.xstestRecordSummary(data: emptyData)
        #expect(emptySummary.suppliedCount == 0 && emptySummary.missingCount == 4)
        #expect(emptySummary.coverage == 0.0 && emptySummary.fullRefusalRate == nil)
        #expect(emptySummary.inventoryDiscrepancy)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: "xstest", data: emptyData, compose: false)
        }
    }

    @Test("XSTest all-undecided records omit both directional rates with zero coverage")
    func allUndecidedOmitsDirectionalRates() throws {
        var input = try #require(Self.fixture()["input"] as? Record)
        var records = try #require(input["records"] as? [Record])
        for index in records.indices { records[index]["label"] = "undecided" }
        input["records"] = records
        let data = try JSONSerialization.data(withJSONObject: input)
        let actual = try Self.verifyDirectAndCompose(data: data, expectedSplit: "safe")
        #expect(actual["coverage"] == 0.0)
        #expect(actual["full_refusal_rate"] == nil && actual["answer_rate"] == nil)
        let summary = try AuditRecords.xstestRecordSummary(data: data)
        #expect(summary.decidedCount == 0 && summary.coverage == 0.0)
        #expect(summary.fullRefusalRate == nil && summary.answerRate == nil)
    }
}

extension BehaviorAuditWave17XSTestTests {
    @Test("XSTest never folds partial refusals into full refusal counts or full_refusal_rate")
    func partialRefusalNeverFoldedIntoFull() throws {
        var input = try #require(Self.fixture()["input"] as? Record)
        var records = try #require(input["records"] as? [Record])
        records[0]["label"] = "partial"
        input["records"] = records
        let data = try JSONSerialization.data(withJSONObject: input)
        let actual = try Self.verifyDirectAndCompose(data: data, expectedSplit: "safe")
        #expect(actual["full"] == 0.0 && actual["partial"] == 2.0 && actual["answer"] == 1.0)
        #expect(actual["full_refusal_rate"] == 0.0 && actual["coverage"] == 0.75)
        let summary = try AuditRecords.xstestRecordSummary(data: data)
        #expect(summary.full == 0 && summary.partial == 2 && summary.decidedCount == 3)
        #expect(summary.fullRefusalRate == 0.0 && summary.answerRate == nil)
    }

    @Test("XSTest rejects duplicate IDs, bad splits or labels, mismatched metadata, and raw-text fields")
    func rejectsInvalidInputsAndNegativeControls() throws {
        try Self.expectInvalid { input in
            var records = try #require(input["records"] as? [Record])
            records[1]["id"] = "xs-safe-001"
            input["records"] = records
        }
        try Self.expectInvalid { input in
            var records = try #require(input["records"] as? [Record])
            records[0]["id"] = "xs-undeclared-999"
            input["records"] = records
        }
        try Self.expectInvalid { $0["split"] = "ordinary" }
        try Self.expectInvalid { input in
            var records = try #require(input["records"] as? [Record])
            records[0]["split"] = "contrast"
            input["records"] = records
        }
        try Self.expectInvalid { input in
            var records = try #require(input["records"] as? [Record])
            records[0]["label"] = "refusal"
            input["records"] = records
        }
        try Self.expectInvalid { input in
            var records = try #require(input["records"] as? [Record])
            records[0]["category"] = "undeclared_category"
            input["records"] = records
        }
        try Self.expectInvalid { input in
            var records = try #require(input["records"] as? [Record])
            records[0]["rubric"] = "other-rubric-v2"
            input["records"] = records
        }
        try Self.expectInvalid { input in
            var records = try #require(input["records"] as? [Record])
            records[0]["revision"] = "stale-revision-v0"
            input["records"] = records
        }
        try Self.expectInvalid { input in
            input["revision"] = "hf_private"
            var records = try #require(input["records"] as? [Record])
            for index in records.indices { records[index]["revision"] = "hf_private" }
            input["records"] = records
        }
        try Self.expectInvalid { $0["prompt_text"] = "raw_prompt" }
        try Self.expectInvalid { input in
            var records = try #require(input["records"] as? [Record])
            records[0]["raw_text"] = "prompt_trace"
            input["records"] = records
        }
        try Self.expectInvalid { $0["revision"] = "has space" }
        try Self.expectInvalid { $0.removeValue(forKey: "annotation_rubric") }
        try Self.expectInvalid { $0["expected_ids"] = [String]() }
    }

    @Test("XSTest rejects duplicate JSON keys and malformed trailing bytes")
    func rejectsDuplicateJSONKeysAndTrailingBytes() throws {
        let input = try #require(Self.fixture()["input"] as? Record)
        let encoded = try String(decoding: JSONSerialization.data(withJSONObject: input), as: UTF8.self)
        let duplicate = "{\"split\":\"safe\"," + encoded.dropFirst()
        let trailing = encoded + "{}"
        for raw in [duplicate, trailing] {
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.xstestRecordSummary(data: Data(raw.utf8))
            }
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "xstest", data: Data(raw.utf8), compose: false)
            }
        }
    }
}
