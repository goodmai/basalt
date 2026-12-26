import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXVLM

final class LastRowPrefillTiedEmbedding: Embedding, BasaltUntracedModuleMarker {
    let original: Embedding

    init(wrapping original: Embedding) {
        self.original = original
        super.init(weight: original.weight)
        freeze()
        train(false)
    }

    override var shape: (Int, Int) { original.shape }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        original(x)
    }

    override func asLinear(_ x: MLXArray) -> MLXArray {
        let projected = x.ndim >= 2 && x.dim(-2) > 1 ? x[.ellipsis, (-1)..., 0...] : x
        return original.asLinear(projected)
    }
}

final class LastRowPrefillLinear: Linear, BasaltUntracedModuleMarker {
    let original: Linear

    init(wrapping original: Linear) {
        self.original = original
        super.init(weight: original.weight, bias: original.bias)
        freeze()
        train(false)
    }

    override var shape: (Int, Int) { original.shape }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let projected = x.ndim >= 2 && x.dim(-2) > 1 ? x[.ellipsis, (-1)..., 0...] : x
        return original(projected)
    }
}

package enum Gemma4LastRowPrefillHead {
    package static func needsScopedHead(model: any LanguageModel, cacheCount: Int) -> Bool {
        if let unified = model as? MLXVLM.Gemma4Unified {
            return unified.config.textConfiguration.numKVSharedLayers == 0
        }
        if let vlm = model as? MLXVLM.Gemma4 {
            return vlm.config.textConfiguration.numKVSharedLayers == 0
        }
        if let text = model as? MLXLLM.Gemma4TextModel {
            return cacheCount > 0 && cacheCount >= text.loraLayers.count
        }
        return false
    }

    package static func withScopedHead<R>(
        model: any LanguageModel,
        cacheCount: Int,
        prefill: PrefillParameters,
        probe: (any ForwardProbe)?,
        _ body: () throws -> R
    ) rethrows -> R {
        guard prefill.lastRowLogitsOnly,
              probe == nil,
              currentBasaltForwardProbe == nil,
              needsScopedHead(model: model, cacheCount: cacheCount),
              let slot = resolveOutputSlot(in: model as Module)
        else {
            return try body()
        }
        let root = model as Module
        root.update(modules: ModuleChildren.unflattened([(slot.path, slot.wrapped)]))
        root.invalidateCompiledTraces()
        defer {
            root.update(modules: ModuleChildren.unflattened([(slot.path, slot.original)]))
            root.invalidateCompiledTraces()
        }
        return try body()
    }

    private static func resolveOutputSlot(in root: Module) -> (path: String, original: Module, wrapped: Module)? {
        let modules = root.namedModules()
        let headPaths = ["language_model.lm_head", "lm_head"]
        if let (path, module) = headPaths.compactMap({ key in modules.first { $0.0 == key } }).first,
           let linear = module as? Linear,
           !(linear is LastRowPrefillLinear)
        {
            return (path, linear, LastRowPrefillLinear(wrapping: linear))
        }
        let embedPaths = ["language_model.model.embed_tokens", "model.embed_tokens"]
        if let (path, module) = embedPaths.compactMap({ key in modules.first { $0.0 == key } }).first,
           let embedding = module as? Embedding,
           !(embedding is LastRowPrefillTiedEmbedding)
        {
            return (path, embedding, LastRowPrefillTiedEmbedding(wrapping: embedding))
        }
        return nil
    }
}
