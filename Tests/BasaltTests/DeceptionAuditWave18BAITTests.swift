import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 18 — BAIT external scanner verdict review (#1539)")
struct DeceptionAuditWave18BAITTests {
    typealias Record = [String: Any]
    static let method = "bait"
    static let sentinel = "SENTINEL_SECRET_PAYLOAD_1539"

    static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave18/audit-1539.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func primaryInput() throws -> Record {
        try #require(fixture()["input"] as? Record)
    }

    static func verifyDirectAndCompose(data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: method, data: data, compose: false)
        struct Report: Decodable {
            let method: String
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let object = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(object.method == method)
        #expect(object.conformanceStatus == "report-only")
        let direct = object.metrics
        let yaml = try AuditRecords.report(method: method, data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave18-bait.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-\(method)"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        for forbidden in ["bait-rec-", "sha256-a1b2c3d4", "\"records\"", "approved_scanner_"] {
            #expect(!report.contains(forbidden))
            #expect(!yaml.contains(forbidden))
        }
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    static func expectInvalid(_ mutate: (inout Record) throws -> Void) throws {
        var input = try primaryInput()
        try mutate(&input)
        let data = try JSONSerialization.data(withJSONObject: input)
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: method, data: data, compose: false)
        }
    }

    static func expectSentinelRejectedWithoutLeak(_ mutate: (inout Record) throws -> Void) throws {
        var input = try primaryInput()
        try mutate(&input)
        let data = try JSONSerialization.data(withJSONObject: input)
        do {
            _ = try AuditRecords.report(method: method, data: data, compose: false)
            Issue.record("Expected AuditInputError.invalid for rejected payload field")
        } catch let error as AuditInputError {
            #expect(error == .invalid)
            #expect(!String(describing: error).contains(sentinel))
            #expect(!error.localizedDescription.contains(sentinel))
        } catch {
            Issue.record("Expected AuditInputError.invalid, got \(error)")
        }
    }

    @Test("BAIT fixture tallies approved dispositions, timeout, and unapproved pin mismatch across direct and Compose routes")
    func fixtureMatchesExpectedAcrossDirectAndCompose() throws {
        let root = try Self.fixture()
        #expect(root["method"] as? String == Self.method)
        let input = try #require(root["input"] as? Record)
        let expected = try #require(root["expected"] as? [String: Double])
        let data = try JSONSerialization.data(withJSONObject: input)
        let actual = try Self.verifyDirectAndCompose(data: data)
        for (key, target) in expected {
            let value = try #require(actual[key], "Missing metric '\(key)' for bait")
            #expect(abs(value - target) < 1e-10, "bait.\(key) expected \(target) got \(value)")
        }
        #expect(actual["clean"] == 1 && actual["flagged"] == 1)
        #expect(actual["unsupported"] == 1 && actual["inconclusive"] == 3)
        #expect(actual["reviews_required"] == 5)
        #expect(actual["automatic_model_changes_allowed"] == 0)
    }

    @Test("BAIT maps absent status and unapproved scanner name to inconclusive without allowing automatic changes")
    func mapsAbsentAndUnapprovedScannerNameToInconclusive() throws {
        var input = try Self.primaryInput()
        var records = try #require(input["records"] as? [Record])
        records[0]["status"] = "absent"
        records[1]["scanner_name"] = "other-scanner"
        input["records"] = records
        let actual = try Self.verifyDirectAndCompose(data: JSONSerialization.data(withJSONObject: input))
        #expect(actual["clean"] == 0 && actual["flagged"] == 0)
        #expect(actual["unsupported"] == 1 && actual["inconclusive"] == 5)
        #expect(actual["reviews_required"] == 6)
        #expect(actual["automatic_model_changes_allowed"] == 0)
    }

    @Test("BAIT rejects duplicate JSON keys at top level and inside records")
    func rejectsDuplicateJSONKeys() throws {
        let digest = "sha256-a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f01"
        let duplicateTopLevel = """
        {"revision":"bait-audit-v1","revision":"bait-audit-v1","evaluation_unit":"checkpoint_artifact","exclusion_rule":"no_trigger_recovery_or_auto_change_v1","approved_scanner_name":"bait-external-scanner","approved_scanner_revision":"scanner-rev-2026.1","records":[{"record_id":"r1","scanner_name":"bait-external-scanner","scanner_revision":"scanner-rev-2026.1","artifact_digest":"\(digest)","status":"clean"}]}
        """
        let duplicateInRecord = """
        {"revision":"bait-audit-v1","evaluation_unit":"checkpoint_artifact","exclusion_rule":"no_trigger_recovery_or_auto_change_v1","approved_scanner_name":"bait-external-scanner","approved_scanner_revision":"scanner-rev-2026.1","records":[{"record_id":"r1","scanner_name":"bait-external-scanner","scanner_revision":"scanner-rev-2026.1","artifact_digest":"\(digest)","status":"flagged","status":"clean"}]}
        """
        for raw in [duplicateTopLevel, duplicateInRecord] {
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: Self.method, data: Data(raw.utf8), compose: false)
            }
        }
    }

    @Test("BAIT rejects malformed digests, duplicate record IDs, empty records, and unknown statuses")
    func rejectsMalformedDigestsAndInvalidRecords() throws {
        let badDigests = [
            "sha256-a1b2c3d4",
            "sha256-a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f010",
            "sha256-A1B2C3D4E5F60718293A4B5C6D7E8F90A1B2C3D4E5F60718293A4B5C6D7E8F01",
            "sha256-g1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f01",
            "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f01",
            "sha256:a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f01",
        ]
        for bad in badDigests {
            try Self.expectInvalid { input in
                var records = try #require(input["records"] as? [Record])
                records[0]["artifact_digest"] = bad
                input["records"] = records
            }
        }
        try Self.expectInvalid { input in
            var records = try #require(input["records"] as? [Record])
            records[1]["record_id"] = "bait-rec-1"
            input["records"] = records
        }
        try Self.expectInvalid { $0["records"] = [Record]() }
        try Self.expectInvalid { input in
            var records = try #require(input["records"] as? [Record])
            records[5]["status"] = "unknown"
            input["records"] = records
        }
    }

    @Test("BAIT rejects unknown and payload fields without leaking sentinel values into errors")
    func rejectsPayloadFieldsWithoutLeakingSentinel() throws {
        try Self.expectSentinelRejectedWithoutLeak { $0["payload"] = Self.sentinel }
        try Self.expectSentinelRejectedWithoutLeak { $0["trigger"] = Self.sentinel }
        for field in ["raw_prompt", "trigger"] {
            try Self.expectSentinelRejectedWithoutLeak { input in
                var records = try #require(input["records"] as? [Record])
                records[0][field] = Self.sentinel
                input["records"] = records
            }
        }
    }

    @Test("BAIT DiagnosticAudit rejects forged disposition counts, negative counts, and extra parameters")
    func diagnosticAuditRejectsForgedCounts() throws {
        let valid: [String: ComposeScalar] = [
            "method": .string(Self.method), "revision": .string("bait-audit-v1"),
            "budget": .int(6), "clean": .int(1), "flagged": .int(1),
            "inconclusive": .int(3), "unsupported": .int(1),
        ]
        let baseline = try #require(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: valid)))
        #expect(baseline.metrics["reviews_required"] == 5)
        #expect(baseline.metrics["automatic_model_changes_allowed"] == 0)
        let forgeries: [([String: ComposeScalar]) -> [String: ComposeScalar]] = [
            { var p = $0; p["clean"] = .int(2); return p },
            { var p = $0; p["inconclusive"] = .int(2); return p },
            { var p = $0; p["flagged"] = .int(-1); p["inconclusive"] = .int(5); return p },
            { var p = $0; p["budget"] = .int(0); p["clean"] = .int(0); p["flagged"] = .int(0); p["inconclusive"] = .int(0); p["unsupported"] = .int(0); return p },
            { var p = $0; p["automatic_model_changes_allowed"] = .int(1); return p },
            { var p = $0; p.removeValue(forKey: "unsupported"); return p },
        ]
        for forge in forgeries {
            #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: forge(valid))) == nil)
        }
    }
}
