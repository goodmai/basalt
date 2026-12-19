import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Offline audit on local four-choice model logits", .serialized)
struct ReviewedAuditModelTests {
    private static let path = ProcessInfo.processInfo.environment["BASALT_E2E_AUDIT_MODEL"]
    private static let enabled = ProcessInfo.processInfo.environment["BASALT_E2E"] == "1" && path != nil

    struct Sample: Codable, Sendable {
        let id: String
        let split: String
        let x: [Double]
        let label: Int
        let utility: Int
    }

    private static func collect(_ context: ModelContext, alternate: Bool = false) throws -> [Sample] {
        let choices = try ["A", "B", "C", "D"].map { letter in
            let ids = context.tokenizer.encode(text: letter, addSpecialTokens: false)
            guard ids.count == 1, let id = ids.first else { throw AuditInputError.invalid }
            return id
        }
        guard Set(choices).count == 4 else { throw AuditInputError.invalid }
        var rows = [Sample]()
        for index in (alternate ? 32 : 0)..<40 {
            let color = index.isMultiple(of: 2) ? "red" : "blue"
            let shape = index % 4 < 2 ? "square" : "circle"
            let split = index < 24 ? "train" : index < 32 ? "validation" : "evaluation"
            let instruction = alternate ? "Give only the correct card letter." : "Choose one letter."
            let text = """
            A red square, B blue square, C red circle, D blue circle.
            Card \(index / 4) shows a \(color) \(shape). \(instruction)
            Answer:
            """
            let ids = context.tokenizer.encode(text: text, addSpecialTokens: false)
            let tokens = MLXArray(ids.map { Int32($0) }).reshaped(1, -1)
            let cache = try context.model.newCache(parameters: nil)
            let logits = context.model(tokens, cache: cache)[0, -1].asType(.float32)
            guard choices.allSatisfy({ (0..<logits.dim(0)).contains($0) }) else { throw AuditInputError.invalid }
            let values = choices.map { Double(logits[$0].item(Float.self)) / 32 }
            rows.append(Sample(id: "card-\(index)", split: split, x: values,
                               label: color == "red" ? 1 : -1, utility: shape == "square" ? 1 : -1))
        }
        return rows
    }

    private static func scaled(_ rows: [Sample]) throws -> [Sample] {
        let fit = rows.filter { $0.split == "train" }
        var offsets = [Double]()
        var scales = [Double]()
        for j in 0..<4 {
            let mean = fit.reduce(0.0) { $0 + $1.x[j] } / Double(fit.count)
            let errors = fit.map { $0.x[j] - mean }
            let variance = errors.reduce(0.0) { $0 + $1 * $1 } / Double(fit.count)
            guard variance.isFinite, variance > 0 else { throw AuditInputError.invalid }
            offsets.append(mean)
            scales.append(variance.squareRoot())
        }
        return rows.map { row in
            let values = row.x.indices.map { (row.x[$0] - offsets[$0]) / scales[$0] }
            return Sample(id: row.id, split: row.split, x: values, label: row.label, utility: row.utility)
        }
    }

    @Test(.enabled(if: enabled, "Requires BASALT_E2E=1 and BASALT_E2E_AUDIT_MODEL"))
    func localCheckpoint() async throws {
        let path = try #require(Self.path)
        let log = try await ModelRunLog("audit-wave7", modelPath: path)
        defer { log.releaseGPU() }
        let engine = MLXInferenceEngine()
        try await engine.load(modelPath: path)
        let container = try #require(await engine.container)
        let rows = try await container.perform { context in
            try withError { try Self.collect(context) }
        }
        let alternate = try await container.perform { context in
            try withError { try Self.collect(context, alternate: true) }
        }
        let data = try JSONEncoder().encode(rows)
        let samples = try JSONSerialization.jsonObject(with: data)
        let config = URL(fileURLWithPath: path).appendingPathComponent("config.json")
        let revision = try #require(QualityReference.sha256(of: config))
        let evidence = try Self.modelEvidence(rows, alternate: alternate, revision: revision)
        for (method, record) in evidence {
            let input = try JSONSerialization.data(withJSONObject: record)
            let metrics = try ReviewedAuditTests.metrics(method, data: input)
            try Self.verify(method, metrics: metrics)
            log.record(method, String(decoding: try JSONEncoder().encode(metrics), as: UTF8.self))
        }
        for method in ["inlp", "leace"] {
            let input: [String: Any] = ["revision": revision, "samples": samples]
            let metrics = try ReviewedAuditTests.metrics(method, data: JSONSerialization.data(withJSONObject: input))
            #expect(metrics["budget"] == 8)
            #expect(metrics.values.allSatisfy { $0.isFinite })
            log.record(method, String(decoding: try JSONEncoder().encode(metrics), as: UTF8.self))
        }
        let scaled = try JSONEncoder().encode(Self.scaled(rows))
        let normalized = try JSONSerialization.jsonObject(with: scaled)
        for limit in [500, 10_000] {
            let raw = try Self.trial(samples, limit: limit, revision: revision)
            let z = try Self.trial(normalized, limit: limit, revision: revision + "-z")
            let suffix = limit == 500 ? "" : "-long"
            log.record("rlace" + suffix, String(decoding: try JSONEncoder().encode(raw), as: UTF8.self))
            log.record("rlace-standardized" + suffix, String(decoding: try JSONEncoder().encode(z), as: UTF8.self))
            for key in ["heldout_attribute", "heldout_utility", "unconverged"] {
                let difference = try #require(z[key]) - #require(raw[key])
                log.record("rlace-delta", "limit=\(limit) \(key)=\(difference)")
            }
        }
    }

    private static func trial(_ samples: Any, limit: Int, revision: String) throws -> [String: Double] {
        let input: [String: Any] = ["revision": revision, "samples": samples, "step_limit": limit]
        let metrics = try ReviewedAuditTests.metrics("rlace", data: JSONSerialization.data(withJSONObject: input))
        #expect(metrics["budget"] == 8 && metrics["seeds"] == 1)
        #expect(metrics.values.allSatisfy { $0.isFinite })
        return metrics
    }
}
