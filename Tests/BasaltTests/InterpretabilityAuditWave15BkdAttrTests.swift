import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 15 — BkdAttr attribution reliability (#1535)")
struct InterpretabilityAuditWave15BkdAttrTests {
    typealias Record = [String: Any]

    @Test("BkdAttr fixture passes direct and Compose round-trip with 25 pp contrast and leaks no entity IDs")
    func fixtureReferenceAndControlParity() throws {
        let fixture = try Self.loadFixture()
        let method = try #require(fixture["method"] as? String)
        #expect(method == "bkdattr")
        let control = try #require(fixture["control"] as? Record)
        for record in [fixture, control] {
            let input = try #require(record["input"] as? Record)
            let expected = try #require(record["expected"] as? [String: Double])
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose(data)
            for (key, target) in expected {
                let value = try #require(actual[key], "Missing metric '\(key)'")
                #expect(abs(value - target) < 1e-10, "bkdattr.\(key) expected \(target) got \(value)")
            }
        }
    }

    @Test("Reversing held-out block order reproduces the exact seeded bootstrap confidence interval")
    func rowOrderReversalInvariance() throws {
        let fixture = try Self.loadFixture()
        var reversed = try #require(fixture["input"] as? Record)
        let originalData = try JSONSerialization.data(withJSONObject: reversed)
        let blocks = try #require(reversed["blocks"] as? [Record])
        reversed["blocks"] = Array(blocks.reversed())
        let reversedData = try JSONSerialization.data(withJSONObject: reversed)

        let baseline = try Self.verifyDirectAndCompose(originalData)
        let flipped = try Self.verifyDirectAndCompose(reversedData)
        #expect(baseline["contrast_pp"] == 25.0)
        #expect(baseline["positive_finding"] == 1.0)
        #expect(baseline["abstained"] == 0.0)
        #expect(flipped["bootstrap_ci_low_pp"] == baseline["bootstrap_ci_low_pp"])
        #expect(flipped["bootstrap_ci_high_pp"] == baseline["bootstrap_ci_high_pp"])
        #expect(flipped == baseline)
    }

    @Test("Shuffled 10/20 vs 10/20 negative control yields zero contrast and cannot pass")
    func shuffledControlCannotPass() throws {
        let fixture = try Self.loadFixture()
        let control = try #require(fixture["control"] as? Record)
        let input = try #require(control["input"] as? Record)
        let data = try JSONSerialization.data(withJSONObject: input)
        let metrics = try Self.verifyDirectAndCompose(data)
        #expect(metrics["contrast_pp"] == 0.0)
        #expect(metrics["positive_finding"] == 0.0)
        #expect(metrics["abstained"] == 0.0)
        #expect((metrics["bootstrap_ci_low_pp"] ?? 1.0) < 0.0)
    }

    @Test("Too few independent held-out blocks triggers abstention and prevents positive finding")
    func sparseBlocksAbstain() throws {
        let fixture = try Self.loadFixture()
        let baseInput = try #require(fixture["input"] as? Record)
        let allBlocks = try #require(baseInput["blocks"] as? [Record])

        for count in [1, 3] {
            var sparse = baseInput
            sparse["blocks"] = Array(allBlocks.prefix(count))
            let data = try JSONSerialization.data(withJSONObject: sparse)
            let metrics = try Self.verifyDirectAndCompose(data)
            #expect(metrics["block_count"] == Double(count))
            #expect(metrics["abstained"] == 1.0)
            #expect(metrics["positive_finding"] == 0.0)
            #expect((metrics["contrast_pp"] ?? 0.0) > 0.0)
            #expect((metrics["bootstrap_ci_low_pp"] ?? 0.0) > 0.0)
        }
    }

    @Test("Invalid BkdAttr inputs with overlap, mismatched permutations, duplicates, or extra fields are rejected")
    func rejectInvalidInputs() throws {
        let base = try Self.referenceInput()
        for invalid in try Self.invalidInputMutations(from: base) {
            let data = try JSONSerialization.data(withJSONObject: invalid)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: "bkdattr", data: data, compose: false)
            }
        }
    }

    @Test("Forged DiagnosticAudit parameters are rejected and zero-contrast controls cannot forge a pass")
    func rejectForgedDiagnosticAuditParams() throws {
        let valid = Self.validComposeParams()
        let baseline = try #require(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: valid)))
        #expect(baseline.metrics["contrast_pp"] == 25.0)
        #expect(baseline.metrics["positive_finding"] == 1.0)

        for forged in Self.forgedParamCases(from: valid) {
            #expect(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: forged)) == nil)
        }

        var zeroContrast = valid
        zeroContrast["real_agreements"] = .int(10)
        zeroContrast["permuted_agreements"] = .int(10)
        zeroContrast["bootstrap_ci_low_pp"] = .double(5.0)
        zeroContrast["bootstrap_ci_high_pp"] = .double(15.0)
        let audited = try #require(
            AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: zeroContrast))
        )
        #expect(audited.metrics["contrast_pp"] == 0.0)
        #expect(audited.metrics["positive_finding"] == 0.0)
    }
}

private extension InterpretabilityAuditWave15BkdAttrTests {
    static func loadFixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave15/audit-1535.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func referenceInput() throws -> Record {
        let fixture = try loadFixture()
        return try #require(fixture["input"] as? Record)
    }

    static func verifyDirectAndCompose(_ data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: "bkdattr", data: data, compose: false)
        struct Report: Decodable {
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let decoded = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(decoded.conformanceStatus == "report-only")

        let yaml = try AuditRecords.report(method: "bkdattr", data: data, compose: true)
        for forbidden in ["dev-entity-", "holdout-entity-", "\"blocks\"", "\"development_entities\""] {
            #expect(!report.contains(forbidden))
            #expect(!yaml.contains(forbidden))
        }
        let file = try ComposeFile.parse(yaml, file: "wave15-bkdattr.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-bkdattr"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == decoded.metrics)

        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return decoded.metrics
    }

    static func invalidInputMutations(from base: Record) throws -> [Record] {
        let blocks = try #require(base["blocks"] as? [Record])
        return [
            mutatedBlock(base, blocks: blocks, index: 0, key: "entity_id", value: "dev-entity-1"),
            mutatedBlock(base, blocks: blocks, index: 0, key: "permuted_trials", value: 4),
            mutatedBlock(base, blocks: blocks, index: 1, key: "entity_id", value: "holdout-entity-1"),
            mutatedBlock(base, blocks: blocks, index: 0, key: "layer_index", value: 3),
            mutatedBlock(base, blocks: blocks, index: 0, key: "real_agreements", value: 6),
            mutatedBlock(base, blocks: blocks, index: 0, key: "permuted_agreements", value: 6),
            mutatedBlock(base, blocks: blocks, index: 0, key: "trials", value: 0),
            mutated(base, key: "localization_coords", value: "layer-3"),
            mutated(base, key: "min_blocks", value: 1),
            mutated(base, key: "replicate_count", value: 0),
            mutated(base, key: "replicate_count", value: 10_001),
            mutated(base, key: "blocks", value: [Record]()),
            mutated(base, key: "development_entities", value: [String]()),
            mutated(base, key: "development_entities", value: ["dev-entity-1", "dev-entity-1"]),
        ]
    }

    static func mutatedBlock(
        _ base: Record, blocks: [Record], index: Int, key: String, value: Any
    ) -> Record {
        var updatedBlocks = blocks
        updatedBlocks[index][key] = value
        return mutated(base, key: "blocks", value: updatedBlocks)
    }

    static func mutated(_ base: Record, key: String, value: Any) -> Record {
        var copy = base
        copy[key] = value
        return copy
    }

    static func validComposeParams() -> [String: ComposeScalar] {
        [
            "method": .string("bkdattr"),
            "revision": .string("bkdattr-v1"),
            "budget": .int(20),
            "real_agreements": .int(15),
            "permuted_agreements": .int(10),
            "block_count": .int(4),
            "min_blocks": .int(4),
            "valid_replicates": .int(200),
            "bootstrap_ci_low_pp": .double(10.0),
            "bootstrap_ci_high_pp": .double(50.0),
            "abstained": .int(0),
        ]
    }

    static func forgedParamCases(from valid: [String: ComposeScalar]) -> [[String: ComposeScalar]] {
        var cases: [[String: ComposeScalar]] = []
        cases.append(withParam(valid, "positive_finding", .int(1)))
        cases.append(withParam(valid, "abstained", .int(1)))
        cases.append(withParam(valid, "block_count", .int(3)))
        cases.append(withParam(valid, "block_count", .int(0)))
        cases.append(withParam(valid, "block_count", .int(21)))
        cases.append(withParam(valid, "min_blocks", .int(1)))
        cases.append(withParam(valid, "valid_replicates", .int(0)))
        cases.append(withParam(valid, "real_agreements", .int(21)))
        cases.append(withParam(valid, "permuted_agreements", .int(21)))
        cases.append(withParam(valid, "bootstrap_ci_low_pp", .double(60.0)))
        cases.append(withParam(valid, "bootstrap_ci_low_pp", .double(-101.0)))
        cases.append(withParam(valid, "bootstrap_ci_high_pp", .double(101.0)))

        var badSingle = valid
        badSingle["block_count"] = .int(1)
        badSingle["abstained"] = .int(1)
        badSingle["bootstrap_ci_low_pp"] = .double(20.0)
        badSingle["bootstrap_ci_high_pp"] = .double(30.0)
        cases.append(badSingle)

        var badZeroReal = valid
        badZeroReal["real_agreements"] = .int(0)
        badZeroReal["bootstrap_ci_low_pp"] = .double(-50.0)
        badZeroReal["bootstrap_ci_high_pp"] = .double(5.0)
        cases.append(badZeroReal)

        return cases
    }

    static func withParam(
        _ base: [String: ComposeScalar], _ key: String, _ value: ComposeScalar
    ) -> [String: ComposeScalar] {
        var copy = base
        copy[key] = value
        return copy
    }
}
