import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension MoEHardExcision {
    static func compactAllMoELayers(
        in model: Module,
        switchPaths: [String],
        totalExperts: Int,
        retainedIndices: [Int],
        ewuDownProjections: [String: MLXArray]?
    ) throws(HardExcisionError) -> (compactedBlocks: Int, appliedEWU: Bool) {
        let routerPaths = collectRouterGatePaths(in: model, expectedExperts: totalExperts)
        var compactedBlocks = 0
        var appliedEWU = false
        for path in switchPaths {
            guard let sw = resolveModule(at: path, in: model) as? SwitchLinear else { continue }
            let weight = try switchWeightAndBias(of: sw).weight
            guard weight.dim(0) == totalExperts else { continue }
            let ewuWeight = ewuDownProjections?[path]
            if ewuWeight != nil { appliedEWU = true }
            let compacted = try compactSwitchLinear(sw, retainedIndices: retainedIndices, updatedWeights: ewuWeight)
            try replaceModule(at: path, with: compacted, in: model)
            compactedBlocks += 1
        }
        for path in routerPaths {
            guard let gate = resolveModule(at: path, in: model) as? Linear else { continue }
            let compactedGate = try compactRouterLinear(gate, retainedIndices: retainedIndices)
            try replaceModule(at: path, with: compactedGate, in: model)
        }
        return (compactedBlocks, appliedEWU)
    }

    static func settleCompactedModel(_ model: Module) throws(HardExcisionError) {
        model.invalidateCompiledTraces()
        if let lm = model as? any LanguageModel {
            do {
                try lm.prepare()
            } catch {
                throw .evaluationFailed(details: "model.prepare() failed after excision: \(error)")
            }
        }
        eval(model)
    }

    static func collectSwitchLinearPaths(in model: Module) -> [String] {
        model.namedModules().compactMap { path, module in
            module is SwitchLinear ? path : nil
        }
    }

    static func collectRouterGatePaths(in model: Module, expectedExperts: Int) -> [String] {
        model.namedModules().compactMap { path, module in
            guard let linear = module as? Linear,
                  !(module is SwitchLinear),
                  path.hasSuffix(".gate") || path.hasSuffix(".router")
            else {
                return nil
            }
            return linear.weight.dim(0) == expectedExperts ? path : nil
        }
    }

    public static func switchWeightAndBias(
        of layer: SwitchLinear
    ) throws(HardExcisionError) -> (weight: MLXArray, bias: MLXArray?, params: [String: MLXArray]) {
        let params = Dictionary(uniqueKeysWithValues: layer.parameters().flattened())
        guard let weight = params["weight"] else {
            throw .evaluationFailed(details: "SwitchLinear missing weight parameter")
        }
        return (weight, params["bias"], params)
    }

    static func resolveModule(at path: String, in root: Module) -> Module? {
        MLXInferenceEngine.resolveModule(at: path, in: root)
    }

    static func replaceModule(at path: String, with replacement: Module, in root: Module) throws(HardExcisionError) {
        var parts = path.split(separator: ".").map(String.init)
        guard let key = parts.popLast(),
              let parent = resolveModule(at: parts.joined(separator: "."), in: root)
        else {
            throw .evaluationFailed(details: "could not locate parent module for \(path)")
        }
        do {
            try parent.update(modules: ModuleChildren.unflattened([(key, replacement)]), verify: .noUnusedKeys)
            root.invalidateCompiledTraces()
        } catch {
            root.invalidateCompiledTraces()
            throw .evaluationFailed(details: "failed replacing module at \(path): \(error)")
        }
    }
}
