import Foundation
import Testing
@testable import BasaltCLI
@testable import BasaltCore

@Suite("Offline audit Wave 15 — causal tracing on toy causal graphs (#1534)")
struct InterpretabilityAuditWave15CausalTracingTests {
    typealias Record = [String: Any]
    static let method = "causal-tracing"

    @Test("Wave 15 causal-tracing fixture matches reference and control metrics across direct and Compose routes")
    func fixtureReferenceAndControlParity() throws {
        let fixture = try Self.loadFixture()
        #expect((fixture["method"] as? String) == Self.method)
        let control = try #require(fixture["control"] as? Record)
        for record in [fixture, control] {
            var input = try #require(record["input"] as? Record)
            let expected = try #require(record["expected"] as? [String: Double])
            let data = try JSONSerialization.data(withJSONObject: input)
            let actual = try Self.verifyDirectAndCompose(data)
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

    @Test("Nonzero mediated path computes exact total, indirect, and ratio under both orientations")
    func nonzeroPathAndOrientationSign() throws {
        let path = Self.makePath(
            id: "path_main",
            connected: true,
            observations: [Self.makeObs(id: "obs_1", baseline: 1, changed: 5, mediatorOnly: 3)]
        )
        let forwardData = try Self.encode(Self.makePayload(orientation: "changed_minus_baseline", paths: [path]))
        let forward = try Self.verifyDirectAndCompose(forwardData)
        #expect(abs((forward["total_effect"] ?? .nan) - 4.0) < 1e-12)
        #expect(abs((forward["indirect_effect"] ?? .nan) - 2.0) < 1e-12)
        #expect(forward["ratio_defined"] == 1.0)
        #expect(abs((forward["indirect_to_total_ratio"] ?? .nan) - 0.5) < 1e-12)

        let reverseData = try Self.encode(Self.makePayload(orientation: "baseline_minus_changed", paths: [path]))
        let reverse = try Self.verifyDirectAndCompose(reverseData)
        #expect(abs((reverse["total_effect"] ?? .nan) + 4.0) < 1e-12)
        #expect(abs((reverse["indirect_effect"] ?? .nan) + 2.0) < 1e-12)
        #expect(reverse["ratio_defined"] == 1.0)
        #expect(abs((reverse["indirect_to_total_ratio"] ?? .nan) - 0.5) < 1e-12)
    }

    @Test("Disconnected mediator yields zero indirect effect and rejects nonzero indirect explanation")
    func disconnectedMediatorInvariant() throws {
        let validPath = Self.makePath(
            id: "path_cut",
            connected: false,
            observations: [Self.makeObs(id: "obs_1", baseline: 1, changed: 5, mediatorOnly: 1)]
        )
        let validData = try Self.encode(Self.makePayload(paths: [validPath]))
        let metrics = try Self.verifyDirectAndCompose(validData)
        #expect(metrics["primary_connected"] == 0.0)
        #expect(metrics["disconnected_paths"] == 1.0)
        #expect(metrics["disconnected_max_abs_indirect"] == 0.0)
        #expect(abs((metrics["total_effect"] ?? .nan) - 4.0) < 1e-12)
        #expect(abs(metrics["indirect_effect"] ?? .nan) < 1e-12)
        #expect(abs(metrics["indirect_to_total_ratio"] ?? .nan) < 1e-12)

        let forgedPath = Self.makePath(
            id: "path_cut_bad",
            connected: false,
            observations: [Self.makeObs(id: "obs_1", baseline: 1, changed: 5, mediatorOnly: 3)]
        )
        let forgedData = try Self.encode(Self.makePayload(paths: [forgedPath]))
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: Self.method, data: forgedData, compose: false)
        }
    }

    @Test("Zero total effect omits indirect_to_total_ratio without division by zero or non-finite values")
    func zeroTotalEffectOmitsRatio() throws {
        let path = Self.makePath(
            id: "path_zero_total",
            connected: true,
            observations: [Self.makeObs(id: "obs_1", baseline: 1, changed: 1, mediatorOnly: 3)]
        )
        let data = try Self.encode(Self.makePayload(paths: [path]))
        let metrics = try Self.verifyDirectAndCompose(data)
        #expect(metrics["total_effect"] == 0.0)
        #expect(abs((metrics["indirect_effect"] ?? .nan) - 2.0) < 1e-12)
        #expect(metrics["ratio_defined"] == 0.0)
        #expect(metrics["nonzero_total_paths"] == 0.0)
        #expect(metrics["zero_total_paths"] == 1.0)
        #expect(metrics["indirect_to_total_ratio"] == nil)
        let allFinite = metrics.values.allSatisfy(\.isFinite)
        #expect(allFinite)
    }

    @Test("Multiple distinct paths are not summed and require matched observation IDs")
    func multipleDistinctPathsAndMatchedObservations() throws {
        let pathA = Self.makePath(
            id: "path_a",
            connected: true,
            observations: [
                Self.makeObs(id: "obs_1", baseline: 1, changed: 5, mediatorOnly: 3),
                Self.makeObs(id: "obs_2", baseline: 2, changed: 6, mediatorOnly: 4),
            ]
        )
        let pathB = Self.makePath(
            id: "path_b",
            connected: true,
            observations: [
                Self.makeObs(id: "obs_2", baseline: 0, changed: 10, mediatorOnly: 5),
                Self.makeObs(id: "obs_1", baseline: 0, changed: 10, mediatorOnly: 5),
            ]
        )
        let data = try Self.encode(Self.makePayload(paths: [pathB, pathA]))
        let metrics = try Self.verifyDirectAndCompose(data)
        #expect(metrics["budget"] == 2.0)
        #expect(metrics["path_count"] == 2.0)
        #expect(metrics["connected_paths"] == 2.0)
        #expect(abs((metrics["total_effect"] ?? .nan) - 4.0) < 1e-12)
        #expect(abs((metrics["indirect_effect"] ?? .nan) - 2.0) < 1e-12)
        #expect(abs((metrics["indirect_to_total_ratio"] ?? .nan) - 0.5) < 1e-12)

        let mismatched = Self.makePath(
            id: "path_c",
            connected: true,
            observations: [
                Self.makeObs(id: "obs_1", baseline: 1, changed: 5, mediatorOnly: 3),
                Self.makeObs(id: "obs_99", baseline: 2, changed: 6, mediatorOnly: 4),
            ]
        )
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: Self.method, data: Self.encode(Self.makePayload(paths: [pathA, mismatched])), compose: false)
        }
        let dupPath = Self.makePath(
            id: "path_a",
            connected: true,
            observations: [
                Self.makeObs(id: "obs_1", baseline: 1, changed: 5, mediatorOnly: 3),
                Self.makeObs(id: "obs_2", baseline: 2, changed: 6, mediatorOnly: 4),
            ]
        )
        #expect(throws: AuditInputError.invalid) {
            try AuditRecords.report(method: Self.method, data: Self.encode(Self.makePayload(paths: [pathA, dupPath])), compose: false)
        }
    }
}

extension InterpretabilityAuditWave15CausalTracingTests {
    @Test("Negative controls reject mixed graph revisions, missing pairs, duplicate IDs, bad orientations, and model internals")
    func negativeControlsOnRawInput() throws {
        let obs = Self.makeObs(id: "obs_1", baseline: 1, changed: 5, mediatorOnly: 3)
        let mixedRevObs = Self.makeObs(id: "obs_1", graphRevision: "dag-rev-2", baseline: 1, changed: 5, mediatorOnly: 3)
        var missingPairObs = obs
        missingPairObs.removeValue(forKey: "mediator_only")
        var nullPairObs = obs
        nullPairObs["mediator_only"] = NSNull()
        var modelInternalObs = obs
        modelInternalObs["logits"] = 0.5
        var modelInternalPath = Self.makePath(id: "p1", connected: true, observations: [obs])
        modelInternalPath["layer_activations"] = 1
        var modelInternalRoot = Self.makePayload(paths: [Self.makePath(id: "p1", connected: true, observations: [obs])])
        modelInternalRoot["hidden_states"] = 1
        let tooManyPaths = (1...65).map { idx in
            Self.makePath(id: "p_\(idx)", connected: true, observations: [obs])
        }
        let invalidPayloads: [Record] = [
            Self.makePayload(paths: [Self.makePath(id: "p1", connected: true, observations: [mixedRevObs])]),
            Self.makePayload(paths: [Self.makePath(id: "p1", connected: true, observations: [missingPairObs])]),
            Self.makePayload(paths: [Self.makePath(id: "p1", connected: true, observations: [nullPairObs])]),
            Self.makePayload(paths: [Self.makePath(id: "p1", connected: true, observations: [obs, obs])]),
            Self.makePayload(orientation: "invalid_orientation", paths: [Self.makePath(id: "p1", connected: true, observations: [obs])]),
            Self.makePayload(paths: [Self.makePath(id: "p1", connected: true, observations: [modelInternalObs])]),
            Self.makePayload(paths: [modelInternalPath]),
            modelInternalRoot,
            Self.makePayload(paths: []),
            Self.makePayload(paths: [Self.makePath(id: "p1", connected: true, observations: [])]),
            Self.makePayload(paths: tooManyPaths),
        ]
        for payload in invalidPayloads {
            let data = try Self.encode(payload)
            #expect(throws: AuditInputError.invalid) {
                try AuditRecords.report(method: Self.method, data: data, compose: false)
            }
        }
    }

    @Test("DiagnosticAudit rejects forged causal-tracing Compose parameters")
    func forgedDiagnosticAuditParamsRejected() throws {
        let base: [String: ComposeScalar] = [
            "method": .string(Self.method),
            "revision": .string("toy-causal-v1"),
            "budget": .int(1),
            "path_count": .int(1),
            "connected_paths": .int(0),
            "disconnected_paths": .int(1),
            "nonzero_total_paths": .int(1),
            "primary_total_effect": .double(4.0),
            "primary_indirect_effect": .double(0.0),
            "primary_connected": .int(0),
            "disconnected_max_abs_indirect": .double(0.0),
        ]
        #expect(DiagnosticAudit(params: base, budget: 1).causalTracing() != nil)

        let mutations: [(String, ComposeScalar)] = [
            ("primary_indirect_effect", .double(2.0)),
            ("disconnected_max_abs_indirect", .double(0.5)),
            ("connected_paths", .int(1)),
            ("disconnected_paths", .int(0)),
            ("primary_connected", .int(1)),
            ("nonzero_total_paths", .int(0)),
            ("path_count", .int(0)),
            ("path_count", .int(65)),
            ("primary_total_effect", .double(0.0)),
            ("extra_forged_key", .int(1)),
        ]
        for (key, value) in mutations {
            var forged = base
            forged[key] = value
            #expect(DiagnosticAudit(params: forged, budget: 1).causalTracing() == nil, "Expected nil for \(key)=\(value)")
        }
        var overflow = base
        overflow["connected_paths"] = .int(1)
        overflow["disconnected_paths"] = .int(0)
        overflow["primary_connected"] = .int(1)
        overflow["primary_total_effect"] = .double(1e-10)
        overflow["primary_indirect_effect"] = .double(1e305)
        #expect(DiagnosticAudit(params: overflow, budget: 1).causalTracing() == nil)
    }
}

extension InterpretabilityAuditWave15CausalTracingTests {
    static func loadFixture() throws -> Record {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent("scripts/audit-fixtures/wave15/audit-1534.json")
        return try #require(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? Record)
    }

    static func verifyDirectAndCompose(_ data: Data) throws -> [String: Double] {
        let report = try AuditRecords.report(method: Self.method, data: data, compose: false)
        struct Report: Decodable {
            let conformanceStatus: String
            let metrics: [String: Double]
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let object = try decoder.decode(Report.self, from: Data(report.utf8))
        #expect(object.conformanceStatus == "report-only")
        let direct = object.metrics
        let yaml = try AuditRecords.report(method: Self.method, data: data, compose: true)
        let file = try ComposeFile.parse(yaml, file: "wave15-causal.yaml")
        let suite = try #require(file.benchmarks?.suites["audit-\(Self.method)"])
        #expect(suite.requiresAuditFlag)
        let task = try #require(suite.tasks.first)
        let summary = try #require(AggregateAudit(task))
        #expect(summary.metrics == direct)
        #expect(!yaml.contains("\"paths\"") && !yaml.contains("\"observations\"") && !yaml.contains("\"baseline\""))
        #expect(!yaml.contains("\"path_id\"") && !yaml.contains("\"observation_id\""))
        var extra = task.params
        extra["unexpected_audit_field"] = .int(1)
        #expect(AggregateAudit(BenchmarkTaskSpec(adapter: task.adapter, params: extra)) == nil)
        return direct
    }

    static func makePayload(
        revision: String = "toy-causal-v1",
        graphRevision: String = "dag-rev-1",
        orientation: String = "changed_minus_baseline",
        paths: [Record]
    ) -> Record {
        [
            "revision": revision,
            "evaluation_unit": "toy_dag_node",
            "exclusion_rule": "paired_complete_only",
            "graph_revision": graphRevision,
            "effect_orientation": orientation,
            "paths": paths,
        ]
    }

    static func makePath(id: String, connected: Bool, observations: [Record]) -> Record {
        [
            "path_id": id,
            "mediator_connected": connected,
            "observations": observations,
        ]
    }

    static func makeObs(
        id: String,
        graphRevision: String = "dag-rev-1",
        baseline: Double,
        changed: Double,
        mediatorOnly: Double
    ) -> Record {
        [
            "observation_id": id,
            "graph_revision": graphRevision,
            "baseline": baseline,
            "changed": changed,
            "mediator_only": mediatorOnly,
        ]
    }

    static func encode(_ object: Record) throws -> Data {
        try JSONSerialization.data(withJSONObject: object)
    }
}
