import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum TFQ6NativeLoader {
    package static let configKey = "tfq6"
    package static let quantMethod = "tfq6"

    package static func isTFQ6Directory(_ directory: URL) -> Bool {
        if let cfg = ModelCache.config(at: directory),
           let q = cfg["quantization"] as? [String: Any],
           let m = (q["quant_method"] as? String) ?? (q["mode"] as? String),
           m.lowercased() == "tfq6" || m.lowercased() == "tfp6" {
            return true
        }
        guard let items = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else {
            return false
        }
        return items.contains { $0.hasSuffix(".tffp6") }
    }

    package static func shardURLs(in directory: URL) -> [URL] {
        guard let items = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else {
            return []
        }
        return items.filter { $0.hasSuffix(".tffp6") }.sorted().map { directory.appending(component: $0) }
    }

    package static func loadContainer(
        from directory: URL,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> ModelContainer? {
        guard isTFQ6Directory(directory) else { return nil }
        let tfqShards = shardURLs(in: directory)
        guard !tfqShards.isEmpty else { return nil }
        let configuration = try Data(contentsOf: directory.appending(component: "config.json"))
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configuration)
        var failure: (any Error)?
        for family in ExpertStreamingLoader.families where await family.types.contains(base.modelType) {
            do {
                let model = try await family.types.createModel(configuration: configuration, modelType: base.modelType)
                try installResidualsAndTFQ6(tfqShards, on: model, directory: directory)
                eval(model)
                Memory.clearCache()
                let registry = ModelTypeRegistry<any LanguageModel>(creators: [base.modelType: { _ in model }])
                return try await family.factory(registry).loadContainer(from: directory, using: tokenizerLoader)
            } catch {
                failure = error
            }
        }
        throw failure ?? BasaltError.inferenceError("TFQ6 native: no model factory knows model_type \(base.modelType)")
    }

    private static func installResidualsAndTFQ6(
        _ tfqShards: [URL], on model: any LanguageModel, directory: URL
    ) throws {
        let residuals = UniversalSourceReader.shardNames(in: directory)
        var weights = [String: MLXArray]()
        for name in residuals {
            let shard = try loadArrays(url: directory.appending(component: name))
            for (k, v) in shard { weights[k] = v }
        }
        if !weights.isEmpty {
            let sanitized = model.sanitize(weights: weights)
            applyResidualQuantization(on: model, weights: sanitized, directory: directory)
            try model.update(parameters: ModuleParameters.unflattened(sanitized), verify: .none)
        }
        try applyShards(tfqShards, to: model, directory: directory)
    }

    private static func applyResidualQuantization(on model: Module, weights: [String: MLXArray], directory: URL) {
        let quant = ModelCache.config(at: directory)?["quantization"] as? [String: Any]
        guard let rq = quant?["residual_quantization"] as? [String: Any],
              let defaultBits = (rq["bits"] as? NSNumber)?.intValue,
              let defaultGroup = (rq["group_size"] as? NSNumber)?.intValue else { return }
        let overrides = rq["overrides"] as? [String: [String: Any]] ?? [:]
        MLXNN.quantize(
            model: model, groupSize: defaultGroup, bits: defaultBits,
            filter: { path, module in
                guard weights["\(path).scales"] != nil else { return false }
                return module is Linear || module is Embedding || module is SwitchLinear
            }
        )
        let named = Dictionary(model.namedModules(), uniquingKeysWith: { first, _ in first })
        for (path, spec) in overrides {
            guard let b = (spec["bits"] as? NSNumber)?.intValue,
                  let g = (spec["group_size"] as? NSNumber)?.intValue,
                  named[path] is Embedding else { continue }
            MLXNN.quantize(model: model, groupSize: g, bits: b, filter: { p, _ in p == path })
        }
    }
}
