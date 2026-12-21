import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("Real packed MLA validation and decode parity (#1640)", .serialized)
struct MLAAdmissionModelTests {
    private static let env = ProcessInfo.processInfo.environment
    private static let path = env["BASALT_E2E"] == "1" ? env["BASALT_MLA_REPLAY_MODEL"] : nil

    @Test(.enabled(if: path != nil, "Requires BASALT_E2E=1 and BASALT_MLA_REPLAY_MODEL"))
    func compareStockAndBasalt() async throws {
        let path = try #require(Self.path)
        let log = try await ModelRunLog("mla-admission", modelPath: path)
        defer { log.releaseGPU() }
        let directory = URL(fileURLWithPath: path)
        let reference = try await log.step("stock") {
            try withError { try Self.decode(directory, basalt: false) }
        }
        Memory.clearCache()
        let sample = try await log.step("basalt") {
            try withError { try Self.decode(directory, basalt: true) }
        }
        try #require(reference.count == 3 && sample.count == reference.count)
        for (index, pair) in zip(sample, reference).enumerated() {
            try #require(!pair.0.isEmpty && pair.0.count == pair.1.count)
            try #require(pair.0.allSatisfy(\.isFinite) && pair.1.allSatisfy(\.isFinite))
            let score = MLXArray(pair.0)
            let control = MLXArray(pair.1)
            let gap = BatchProbe.maxAbs(score, control)
            let scale = max(1, abs(control).max().item(Float.self))
            let sameID = argMax(score).item(Int.self) == argMax(control).item(Int.self)
            log.record("step \(index)", "maxAbs \(gap) normalized \(gap / scale) sameID \(sameID)")
            #expect(gap / scale <= 1e-3)
            #expect(sameID)
        }
    }

    private static func decode(_ directory: URL, basalt: Bool) throws -> [[Float]] {
        let data = try Data(contentsOf: directory.appending(path: "config.json"))
        let decoder = JSONDecoder.json5()
        let base = try decoder.decode(BaseConfiguration.self, from: data)
        try #require(base.modelType == "deepseek_v3")
        let model: any LanguageModel
        if basalt {
            let config = try decoder.decode(BasaltDeepseekV3Configuration.self, from: data)
            try config.validateModelConfiguration()
            model = BasaltDeepseekV3Model(config)
        } else {
            let config = try decoder.decode(DeepseekV3Configuration.self, from: data)
            try config.validateModelConfiguration()
            model = DeepseekV3Model(config)
        }
        try loadWeights(modelDirectory: directory, model: model, perLayerQuantization: base.perLayerQuantization)
        try MLXInferenceEngine.validateLoadedModel(model, modelPath: directory.lastPathComponent)
        model.train(false)
        let cache = try model.newCache(parameters: nil)
        return [[5, 19, 42, 7, 88, 13, 200], [7], [42]].map { ids in
            let inputs = MLXArray(ids.map(Int32.init)).expandedDimensions(axis: 0)
            return model(inputs, cache: cache)[0, -1].asType(.float32).asArray(Float.self)
        }
    }
}
