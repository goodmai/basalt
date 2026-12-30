import BasaltCore
import Foundation
import MLX
import MLXNN

extension Qwen4ExpTextModel {
    func rotaryDType(_ dtype: DType) -> DType {
        dtype == .bfloat16 && embedTokens is CaleCompactEmbedding && Device.defaultDevice() == .cpu ? .float32 : dtype
    }
}

extension Qwen4ExpModel {
    func installRawCore(
        _ payload: CaleLoadedPayload, from directory: URL
    ) throws(BasaltError) -> CaleAttachmentSummary {
        let manifest = try CaleRawManifest.read(payload.layout, in: directory)
        try manifest.validate(payload, config: configuration)
        var weights = try normalizedRawWeights(payload)
        let replacements = try rawReplacements(manifest, weights: &weights)
        do {
            try update(modules: .unflattened(replacements), verify: .noUnusedKeys)
            for layer in model.layers {
                layer.compiledDecode.nextVerifyGate = nil
                try layer.selfAttn?.update(modules: ModuleChildren(values: ["indexer": .none]), verify: .noUnusedKeys)
            }
        } catch {
            throw weights.corrupt("cannot install Cale core modules: \(error)")
        }
        try loadRawBackbone(replacements, weights: &weights)
        invalidateCompiledTraces()
        return CaleAttachmentSummary(
            format: payload.layout.format, attachedLayerIndices: Array(model.layers.indices),
            pleAttachedLayerIndices: [], pleDetachedLayerIndices: [], invalidatedCompiledTraces: true
        )
    }

    private func normalizedRawWeights(_ payload: CaleLoadedPayload) throws(BasaltError) -> CaleRawTensorStore {
        let path = payload.layout.manifestURL.path
        let prefix = "model.language_model."
        let base = payload.backboneWeights.filter { $0.key.hasPrefix(prefix) }
        var normalized = Qwen4Checkpoint.sanitizeText(base, config: configuration.base)
        guard normalized.count == base.count else {
            throw .weightsCorrupted(path: path, reason: "unexpected or aliased Cale backbone keys")
        }
        for (key, tensor) in payload.backboneWeights where !key.hasPrefix(prefix) {
            guard !key.hasPrefix("model."), normalized.updateValue(tensor, forKey: key) == nil else {
                throw .weightsCorrupted(path: path, reason: "ambiguous Cale weight \(key)")
            }
        }
        return CaleRawTensorStore(path: path, tensors: normalized)
    }

    private func rawReplacements(
        _ manifest: CaleRawManifest, weights: inout CaleRawTensorStore
    ) throws(BasaltError) -> [(String, Module)] {
        let vocab = try weights.vocabulary(
            size: configuration.base.vocabSize, compact: manifest.vSub, hidden: configuration.base.hiddenSize
        )
        var result: [(String, Module)] = [("model.embed_tokens", vocab.0), ("lm_head", vocab.1)]
        for (name, module) in namedModules() {
            if let linear = module as? Linear, Self.isCaleFactorized(name) {
                result.append((name, try weights.factorized(name, replacing: linear)))
            }
        }
        for (i, layer) in model.layers.enumerated() {
            guard let donor = layer.mlp as? Qwen4ExpSparseMoeBlock else {
                throw weights.corrupt("expected a sparse MoE at Cale layer \(i)")
            }
            let core = try CaleHybridMoE(&weights, index: i, manifest: manifest, config: configuration, replacing: donor)
            result.append(("model.layers.\(i).mlp", core))
        }
        return result
    }

    private static func isCaleFactorized(_ path: String) -> Bool {
        path.hasSuffix(".input_mix_weight_down") || path.hasSuffix(".input_mix_weight_up")
            || path.hasSuffix(".linear_attn.in_proj_z")
    }

    private func loadRawBackbone(
        _ installed: [(String, Module)], weights: inout CaleRawTensorStore
    ) throws(BasaltError) {
        var bound: Set<String> = []
        for (name, module) in installed {
            for (key, _) in module.parameters().flattened() where !key.hasPrefix("shared_expert") {
                bound.insert("\(name).\(key)")
            }
        }
        var backbone: [String: MLXArray] = [:]
        for (key, parameter) in parameters().flattened() where !bound.contains(key) {
            let fp32 = key.hasSuffix(".A_log") || key.hasSuffix(".dt_bias")
            backbone[key] = try weights.take(key, parameter.shape, fp32 ? .float32 : .bfloat16)
        }
        if let key = weights.tensors.keys.sorted().first {
            throw weights.corrupt("unused Cale tensor \(key)")
        }
        do {
            try update(parameters: .unflattened(backbone), verify: [.noUnusedKeys, .shapeMismatch])
        } catch {
            throw weights.corrupt("cannot install Cale backbone: \(error)")
        }
    }
}
