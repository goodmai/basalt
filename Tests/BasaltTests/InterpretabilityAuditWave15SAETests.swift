import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 15 — sparse autoencoders interpretability coverage (#1533)")
struct InterpretabilityAuditWave15SAETests {
    typealias Record = [String: Any]
    static let method = "sparse-autoencoders"

    static func fixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave15/audit-1533.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func primaryInput() throws -> Record {
        let root = try fixture()
        return try #require(root["input"] as? Record)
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
        let file = try ComposeFile.parse(yaml, file: "wave15-sae.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-\(method)"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"firing_counts\"") && !yaml.contains("\"comparison_firing_counts\""))
        #expect(!yaml.contains("\"activations\"") && !yaml.contains("\"coordinates\""))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    static func validComposeParams() -> [String: ComposeScalar] {
        [
            "method": .string(method),
            "revision": .string("sae-cov-v1"),
            "budget": .int(8),
            "feature_count": .int(4),
            "dead_features": .int(1),
            "active_intersection_count": .int(2),
            "active_union_count": .int(4),
            "reconstruction_squared_error": .double(2.0),
            "reference_energy": .double(8.0),
        ]
    }

    @Test("Sparse autoencoders fixture and control match expected metrics across direct and Compose routes")
    func fixtureAndControlParity() throws {
        let root = try Self.fixture()
        #expect(root["method"] as? String == Self.method)
        let control = try #require(root["control"] as? Record)
        for record in [root, control] {
            let input = try #require(record["input"] as? Record)
            let expected = try #require(record["expected"] as? [String: Double])
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose(data: data)
            for (key, target) in expected {
                let value = try #require(actual[key], "Missing metric '\(key)'")
                #expect(abs(value - target) < 1e-10, "\(key) expected \(target) got \(value)")
            }
        }
    }

    @Test("Doubling activation amplitudes preserves normalized reconstruction error at 0.25")
    func amplitudeRescalingInvariance() throws {
        var input = try Self.primaryInput()
        input["reconstruction_squared_error"] = 8
        input["reference_energy"] = 32
        input["comparison_firing_counts"] = [8, 0, 2, 4]
        let data = try JSONSerialization.data(withJSONObject: input)
        let metrics = try Self.verifyDirectAndCompose(data: data)
        #expect(abs((metrics["normalized_reconstruction_error"] ?? -1) - 0.25) < 1e-12)
        #expect(metrics["passes_nonconstant_check"] == 1)
        #expect(abs((metrics["active_set_jaccard"] ?? -1) - 1.0) < 1e-12)
    }

    @Test("Constant mean reconstruction gives normalized error 1.0 and fails nonconstant check")
    func constantMeanReconstructionFailsNonconstantCheck() throws {
        var input = try Self.primaryInput()
        input["reconstruction_squared_error"] = 8
        input["reference_energy"] = 8
        input["comparison_firing_counts"] = [0, 3, 0, 0]
        let data = try JSONSerialization.data(withJSONObject: input)
        let metrics = try Self.verifyDirectAndCompose(data: data)
        #expect(abs((metrics["normalized_reconstruction_error"] ?? -1) - 1.0) < 1e-12)
        #expect(metrics["passes_nonconstant_check"] == 0)
        #expect(metrics["active_intersection_count"] == 0)
        #expect(metrics["active_union_count"] == 4)
        #expect(metrics["active_set_jaccard"] == 0)
    }

    @Test("Sparse autoencoders audit rejects invalid counts, unmatched revisions, zero energy, shared partitions, and coordinate fields")
    func negativeInputControls() throws {
        let base = try Self.primaryInput()
        let mutations: [(Record) -> Record] = [
            { var r = $0; r["firing_counts"] = [9, 0, 2, 4]; return r },
            { var r = $0; r["firing_counts"] = [-1, 0, 2, 4]; return r },
            { var r = $0; r["comparison_firing_counts"] = [8, 9, 2, 0]; return r },
            { var r = $0; r["comparison_firing_counts"] = [6, 1, 2]; return r },
            { var r = $0; r["firing_counts"] = [Int](); r["comparison_firing_counts"] = [Int](); return r },
            { var r = $0; r["observation_count"] = 0; return r },
            { var r = $0; r["comparison_dictionary_revision"] = "sae-dict-v2"; return r },
            { var r = $0; r["comparison_layer_revision"] = "layer-13-resid-post"; return r },
            { var r = $0; r["reference_energy"] = 0; return r },
            { var r = $0; r["reference_energy"] = -4; return r },
            { var r = $0; r["reconstruction_squared_error"] = -0.5; return r },
            { var r = $0; r["evaluation_partition"] = "train-v1"; return r },
            { var r = $0; r["feature_coordinates"] = [0.25, 0.75]; return r },
            { var r = $0; r["activations"] = [1.0, 0.0]; return r },
        ]
        for mutate in mutations {
            let invalid = try JSONSerialization.data(withJSONObject: mutate(base))
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: Self.method, data: invalid, compose: false)
            }
        }
    }

    @Test("DiagnosticAudit rejects forged Compose parameters violating algebraic bounds")
    func forgedComposeParamsRejected() throws {
        let valid = Self.validComposeParams()
        let baseline = try #require(AggregateAudit(BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: valid)))
        #expect(abs((baseline.metrics["dead_feature_fraction"] ?? -1) - 0.25) < 1e-12)
        #expect(abs((baseline.metrics["normalized_reconstruction_error"] ?? -1) - 0.25) < 1e-12)
        #expect(abs((baseline.metrics["active_set_jaccard"] ?? -1) - 0.5) < 1e-12)

        let forgeries: [([String: ComposeScalar]) -> [String: ComposeScalar]] = [
            { var p = $0; p["dead_features"] = .int(5); return p },
            { var p = $0; p["feature_count"] = .int(0); p["dead_features"] = .int(0); p["active_intersection_count"] = .int(0); p["active_union_count"] = .int(0); return p },
            { var p = $0; p["active_intersection_count"] = .int(4); return p },
            { var p = $0; p["active_union_count"] = .int(2); return p },
            { var p = $0; p["active_union_count"] = .int(5); return p },
            { var p = $0; p["reference_energy"] = .double(0.0); return p },
            { var p = $0; p["reconstruction_squared_error"] = .double(-1.0); return p },
            { var p = $0; p["normalized_reconstruction_error"] = .double(0.01); return p },
        ]
        for forge in forgeries {
            let task = BenchmarkTaskSpec(adapter: AggregateAudit.adapter, params: forge(valid))
            #expect(AggregateAudit(task) == nil)
        }
    }
}
