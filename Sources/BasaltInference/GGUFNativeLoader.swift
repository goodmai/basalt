import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum GGUFNativeLoader {
    package struct Entry: Codable, Sendable, Equatable {
        let type: String
        var inputOrder: Bool? = nil
        var dtype: String? = nil
        var hadamardBlock: Int? = nil
        var preScale: Bool? = nil

        enum CodingKeys: String, CodingKey {
            case type, dtype
            case inputOrder = "input_order"
            case hadamardBlock = "hadamard_block"
            case preScale = "pre_scale"
        }

        var activationType: DType { DType.allCases.first { "\($0)" == dtype } ?? .bfloat16 }
    }

    struct Configuration: Decodable {
        let ggufQuantization: [String: Entry]?

        enum CodingKeys: String, CodingKey { case ggufQuantization = "gguf_quantization" }
    }

    static func entries(in directory: URL) -> [String: Entry]? {
        guard let data = try? Data(contentsOf: directory.appending(component: "config.json")) else { return nil }
        return (try? JSONDecoder().decode(Configuration.self, from: data))?.ggufQuantization
    }

    struct LoadSpec {
        let directory: URL
        let configuration: Data
        let modelType: String
        let entries: [String: Entry]
    }

    enum PlannedReplacement {
        case linear(path: String, type: GGMLType, outputs: Int, inputs: Int, options: GGUFLinear.Options)
        case embedding(path: String, type: GGMLType, count: Int, dimensions: Int, dtype: DType)
        case switchLinear(path: String, spec: GSQRCOSwitchSpec, hasBias: Bool, biasDType: DType)

        var path: String {
            switch self {
            case .linear(let path, _, _, _, _),
                 .embedding(let path, _, _, _, _),
                 .switchLinear(let path, _, _, _):
                path
            }
        }
    }

    static func loadContainer(from directory: URL, tokenizerLoader: any TokenizerLoader) async throws -> ModelContainer? {
        guard let entries = entries(in: directory) else { return nil }
        await MLXInferenceEngine.registerAliases()
        let configuration = try Data(contentsOf: directory.appending(component: "config.json"))
        let base = try JSONDecoder.json5().decode(BaseConfiguration.self, from: configuration)
        let spec = LoadSpec(directory: directory, configuration: configuration, modelType: base.modelType, entries: entries)
        var failure: (any Error)?
        for family in ExpertStreamingLoader.families where await family.types.contains(base.modelType) {
            do {
                let loaded = try await loadFamilyContainer(family: family, spec: spec, tokenizerLoader: tokenizerLoader)
                Memory.clearCache()
                if loaded.needsGlimmerPrepare {
                    try await finishDeferredGlimmerPrepare(in: loaded.container)
                    Memory.clearCache()
                }
                return loaded.container
            } catch {
                Memory.clearCache()
                failure = error
            }
        }
        throw failure ?? BasaltError.inferenceError("GGUF native: no model factory knows model_type \(base.modelType)")
    }

    static func install(_ entries: [String: Entry], in model: Module) throws(BasaltError) {
        guard !entries.isEmpty else { return }
        let plans = try planReplacements(entries, in: model)
        try applyReplacements(plans, in: model)
    }
}

private extension GGUFNativeLoader {
    static func glimmerTextModel(in model: any LanguageModel) -> MuseGlimmerTextModel? {
        (model as? MuseGlimmerTextModel) ?? (model as? MuseGlimmerVLM)?.languageModel
    }

    static func loadFamilyContainer(
        family: ExpertStreamingLoader.Family,
        spec: LoadSpec,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> (container: ModelContainer, needsGlimmerPrepare: Bool) {
        let model = try await family.types.createModel(configuration: spec.configuration, modelType: spec.modelType)
        try install(spec.entries, in: model)
        let needsGlimmerPrepare: Bool
        if let glimmer = glimmerTextModel(in: model) {
            glimmer.defersNativeGGUFPreparation = true
            needsGlimmerPrepare = true
        } else {
            needsGlimmerPrepare = false
        }
        let registry = ModelTypeRegistry<any LanguageModel>(creators: [spec.modelType: { _ in model }])
        let container = try await family.factory(registry).loadContainer(from: spec.directory, using: tokenizerLoader)
        return (container, needsGlimmerPrepare)
    }

    static func finishDeferredGlimmerPrepare(in container: ModelContainer) async throws {
        try await container.perform { context in
            guard let text = glimmerTextModel(in: context.model), text.defersNativeGGUFPreparation else {
                throw BasaltError.inferenceError("GGUF native: missing deferred Muse Glimmer model")
            }
            text.defersNativeGGUFPreparation = false
            try text.prepare()
        }
    }
}

private extension GGUFNativeLoader {
    static let cacheClearInterval = 8

    static func planReplacements(
        _ entries: [String: Entry],
        in model: Module
    ) throws(BasaltError) -> [PlannedReplacement] {
        var plans: [PlannedReplacement] = []
        plans.reserveCapacity(entries.count)
        for (path, entry) in entries.sorted(by: { $0.key < $1.key }) {
            plans.append(try planSingleReplacement(path: path, entry: entry, in: model))
        }
        return plans
    }

    static func planSingleReplacement(
        path: String,
        entry: Entry,
        in model: Module
    ) throws(BasaltError) -> PlannedReplacement {
        guard let type = GGMLType(name: entry.type), type.block.elements > 1 else {
            throw .inferenceError("GGUF native: \(path) has type \(entry.type), which has no basalt kernel")
        }
        let target = autoreleasepool { MLXInferenceEngine.resolveModule(at: path, in: model) }
        switch target {
        case let linear as Linear:
            let (outputs, inputs) = linear.shape
            return .linear(
                path: path,
                type: type,
                outputs: outputs,
                inputs: inputs,
                options: .init(
                    permutedInput: entry.inputOrder ?? false,
                    hadamardBlock: entry.hadamardBlock,
                    hasPreScale: entry.preScale ?? false
                )
            )
        case let embedding as Embedding:
            return .embedding(
                path: path,
                type: type,
                count: embedding.weight.dim(0),
                dimensions: embedding.weight.dim(1),
                dtype: entry.activationType
            )
        case let switchLinear as SwitchLinear:
            let params = Dictionary(uniqueKeysWithValues: switchLinear.parameters().flattened())
            guard let w = params["weight"], w.ndim == 3 else {
                throw .inferenceError("GGUF native: \(path) SwitchLinear missing 3D weight parameter")
            }
            let inputDims = (switchLinear as? QuantizedSwitchLinear).map { w.dim(2) * 32 / $0.bits } ?? w.dim(2)
            let spec = try GSQRCOSwitchSpec(numExperts: w.dim(0), outputDims: w.dim(1), inputDims: inputDims, type: type)
            let biasParam = params["bias"]
            return .switchLinear(
                path: path,
                spec: spec,
                hasBias: biasParam != nil,
                biasDType: biasParam?.dtype ?? entry.activationType
            )
        default:
            throw .inferenceError("GGUF native: \(path) is not a linear, switch_linear, or embedding layer of this model")
        }
    }

    static func applyReplacements(_ plans: [PlannedReplacement], in model: Module) throws(BasaltError) {
        var arrayUpdates: [(String, Module)] = []
        for (index, plan) in plans.enumerated() {
            let outcome: Result<Void, BasaltError> = autoreleasepool {
                do throws(BasaltError) {
                    try applySingle(plan, in: model, deferredArrayUpdates: &arrayUpdates)
                    return .success(())
                } catch {
                    return .failure(error)
                }
            }
            if case .failure(let error) = outcome { throw error }
            if (index + 1).isMultiple(of: cacheClearInterval) { Memory.clearCache() }
        }
        if !arrayUpdates.isEmpty {
            autoreleasepool { FlintModel.applyLeafModuleUpdates(arrayUpdates, in: model) }
        }
        model.invalidateCompiledTraces()
        Memory.clearCache()
    }

    static func applySingle(
        _ plan: PlannedReplacement,
        in model: Module,
        deferredArrayUpdates: inout [(String, Module)]
    ) throws(BasaltError) {
        let path = plan.path
        let (parentPath, leafKey) = splitLastComponent(path)
        let replacement = try buildReplacement(plan, in: model)
        if Int(leafKey) == nil, let parent = MLXInferenceEngine.resolveModule(at: parentPath, in: model) {
            do {
                try parent.update(modules: ModuleChildren.unflattened([(leafKey, replacement)]), verify: .none)
                model.invalidateCompiledTraces()
            } catch {
                throw .inferenceError("GGUF native: failed swapping \(path): \(error.localizedDescription)")
            }
        } else {
            deferredArrayUpdates.append((path, replacement))
        }
    }

    static func buildReplacement(_ plan: PlannedReplacement, in model: Module) throws(BasaltError) -> Module {
        switch plan {
        case .linear(let path, let type, let outputs, let inputs, let options):
            let bias = (MLXInferenceEngine.resolveModule(at: path, in: model) as? Linear)?.bias
            return GGUFLinear(type: type, outputs: outputs, inputs: inputs, bias: bias, options: options)
        case .embedding(_, let type, let count, let dimensions, let dtype):
            return GGUFEmbedding(type: type, count: count, dimensions: dimensions, dtype: dtype)
        case .switchLinear(_, let spec, let hasBias, let biasDType):
            return try GSQRCOSwitchLinear(spec: spec, hasBias: hasBias, biasDType: biasDType)
        }
    }

    static func splitLastComponent(_ path: String) -> (parent: String, leaf: String) {
        guard let cut = path.lastIndex(of: ".") else { return ("", path) }
        return (String(path[..<cut]), String(path[path.index(after: cut)...]))
    }
}
