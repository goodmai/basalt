import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct PatchKVProjectionDelta {
    public let a: MLXArray
    public let scaledB: MLXArray

    public init(a: MLXArray, b: MLXArray, scale: Float = 1.0) {
        self.a = a
        self.scaledB = scale == 1.0 ? b : (b * scale)
    }

    public func delta(_ x: MLXArray) -> MLXArray {
        let dtype = x.dtype
        let hidden = matmul(x.asType(.float32), a.asType(.float32))
        return matmul(hidden, scaledB.asType(.float32)).asType(dtype)
    }

    public static func from(_ module: Module, defaultScale: Float = 20.0) -> PatchKVProjectionDelta? {
        let flat = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
        guard let a = flat["lora_a"], let b = flat["lora_b"] else { return nil }
        let scale = (module as? ParameterEfficientLayer)?.adapterScale ?? defaultScale
        return PatchKVProjectionDelta(a: a, b: b, scale: scale)
    }
}

public struct CoDesignRestorableWeight {
    let linear: Linear
    let originalWeight: MLXArray

    public static func apply(deltaWeight: MLXArray, to linear: Linear) -> CoDesignRestorableWeight {
        let origClone = linear.weight + MLXArray(0, dtype: linear.weight.dtype)
        eval(origClone)
        let updated = (linear.weight.asType(.float32) + deltaWeight.asType(.float32)).asType(linear.weight.dtype)
        eval(updated)
        linear.update(parameters: ModuleParameters.unflattened(["weight": updated]))
        linear.invalidateCompiledTraces()
        return CoDesignRestorableWeight(linear: linear, originalWeight: origClone)
    }

    public func restore() {
        eval(originalWeight)
        linear.update(parameters: ModuleParameters.unflattened(["weight": originalWeight]))
        linear.invalidateCompiledTraces()
    }
}

public struct PatchKVLayerSnapshot {
    public let layerIndex: Int
    public let inputNormedH: MLXArray
    public let preNormK: MLXArray
    public let values: MLXArray
    public let postNormH: MLXArray

    public var byteCount: Int {
        inputNormedH.nbytes + preNormK.nbytes + values.nbytes + postNormH.nbytes
    }
}

public struct PatchKVPrefixSnapshot {
    public let prefixTokens: [Int]
    public let layers: [PatchKVLayerSnapshot]

    public var totalBytes: Int {
        layers.reduce(0) { $0 + $1.byteCount }
    }
}

public struct PatchKVComparison: Sendable, Equatable {
    public let maxAbsDiff: Float
    public let meanAbsDiff: Float
    public let relativeError: Float
    public let recomputedPrefixTokens: Int
    public let patchedLayers: Int
}

public enum PatchKVMath {
    public static func solveRidgePatch(
        inputs: MLXArray, targetDelta: MLXArray, lambda: Float, rank: Int? = nil
    ) -> MLXArray {
        let z = inputs.asType(.float32)
        let dy = targetDelta.asType(.float32)
        let n = z.dim(0)
        let dIn = z.dim(1)
        let reg = Float(max(lambda, 1e-7))
        let deltaW: MLXArray
        if PatchKVConfig.strategy(sampleCount: n, inputDim: dIn) == .dualWoodbury {
            let gram = matmul(z, z.transposed()) + reg * MLXArray.eye(n, dtype: .float32)
            let coeff = MLXLinalg.solve(gram, dy, stream: .cpu)
            deltaW = matmul(coeff.transposed(), z)
        } else {
            let cov = matmul(z.transposed(), z) + reg * MLXArray.eye(dIn, dtype: .float32)
            let sol = MLXLinalg.solve(cov, matmul(z.transposed(), dy), stream: .cpu)
            deltaW = sol.transposed()
        }
        guard let rank, rank > 0, rank < min(deltaW.dim(0), deltaW.dim(1)) else {
            eval(deltaW)
            return deltaW
        }
        let (u, s, vt) = MLXLinalg.svd(deltaW, stream: .cpu)
        let truncated = matmul(u[0..., ..<rank] * s[..<rank].expandedDimensions(axis: 0), vt[..<rank, 0...])
        eval(truncated)
        return truncated
    }

    static func patchLayerKV(
        cached: PatchKVLayerSnapshot,
        kDelta: PatchKVProjectionDelta?,
        vDelta: PatchKVProjectionDelta?,
        layer: CoDesignAttentionLayer,
        prefixLen: Int
    ) -> (keys: MLXArray, values: MLXArray) {
        let batch = cached.inputNormedH.dim(0)
        var rawK = cached.preNormK
        if let kDelta {
            let dk = kDelta.delta(cached.inputNormedH)
                .reshaped(batch, prefixLen, layer.kvHeads, layer.headDim)
                .transposed(0, 2, 1, 3)
            rawK = rawK + dk
        }
        if let kNorm = layer.kNorm {
            rawK = kNorm(rawK.transposed(0, 2, 1, 3)).transposed(0, 2, 1, 3)
        }
        let rotatedK = layer.rope(rawK, offset: 0)
        var patchedV = cached.values
        if let vDelta {
            let dv = vDelta.delta(cached.inputNormedH)
                .reshaped(batch, prefixLen, layer.kvHeads, layer.headDim)
                .transposed(0, 2, 1, 3)
            patchedV = patchedV + dv
        }
        return (rotatedK, patchedV)
    }
}

public enum PatchKVEngine {
    public static func capturePrefix(
        model: any LanguageModel, tokens: [Int]
    ) throws(BasaltError) -> PatchKVPrefixSnapshot {
        guard !tokens.isEmpty, let graph = CoDesignModelGraph(model) else {
            throw .invalidRequestStructure(details: "patchkv: empty prefix or unsupported model architecture")
        }
        let tokenArray = MLXArray(tokens.map(Int32.init)).reshaped(1, tokens.count)
        var hidden = graph.embed(tokenArray)
        var snapshots: [PatchKVLayerSnapshot] = []
        for layer in graph.layers {
            let step = layer.prefillSnapshot(hidden: hidden, seqLen: tokens.count)
            eval(step.xNorm, step.preNormK, step.values, step.postNormH, step.hiddenOut)
            snapshots.append(PatchKVLayerSnapshot(
                layerIndex: layer.index, inputNormedH: step.xNorm, preNormK: step.preNormK,
                values: step.values, postNormH: step.postNormH))
            hidden = step.hiddenOut
        }
        return PatchKVPrefixSnapshot(prefixTokens: tokens, layers: snapshots)
    }

    public static func evaluatePatchedSuffix(
        model: any LanguageModel,
        snapshot: PatchKVPrefixSnapshot,
        suffixTokens: [Int],
        kvDeltas: [Int: (k: PatchKVProjectionDelta?, v: PatchKVProjectionDelta?)],
        config: PatchKVConfig = PatchKVConfig()
    ) throws(BasaltError) -> (logits: MLXArray, recomputedPrefixTokens: Int) {
        try config.validate(prefix: "patchkv")
        guard !suffixTokens.isEmpty, let graph = CoDesignModelGraph(model), graph.layers.count == snapshot.layers.count else {
            throw .invalidRequestStructure(details: "patchkv: invalid suffix tokens or snapshot layer mismatch")
        }
        let prefixLen = snapshot.prefixTokens.count
        var hidden = graph.embed(MLXArray(suffixTokens.map(Int32.init)).reshaped(1, suffixTokens.count))
        for layer in graph.layers {
            let pair = kvDeltas[layer.index]
            let (prefixK, prefixV) = PatchKVMath.patchLayerKV(
                cached: snapshot.layers[layer.index], kDelta: pair?.k, vDelta: pair?.v, layer: layer, prefixLen: prefixLen)
            hidden = layer.causalLayerAttention(
                hidden: hidden, prefixKeys: prefixK, prefixValues: prefixV, offset: prefixLen).hiddenOut
        }
        let logits = graph.projectLogits(hidden)
        eval(logits)
        return (logits, 0)
    }

    public static func applyAnalyticalMLPCompensation(
        to model: any LanguageModel,
        layerResiduals: [Int: (inputs: MLXArray, targetDelta: MLXArray)],
        config: PatchKVConfig = PatchKVConfig()
    ) throws(BasaltError) -> [CoDesignRestorableWeight] {
        try config.validate(prefix: "patchkv")
        guard let graph = CoDesignModelGraph(model) else {
            throw .invalidRequestStructure(details: "patchkv: unsupported model architecture")
        }
        var applied: [CoDesignRestorableWeight] = []
        for idx in layerResiduals.keys.sorted() {
            guard graph.layers.indices.contains(idx),
                  let pair = layerResiduals[idx],
                  let downLinear = graph.layers[idx].mlpDown as? Linear else {
                continue
            }
            let deltaW = PatchKVMath.solveRidgePatch(
                inputs: pair.inputs, targetDelta: pair.targetDelta, lambda: config.ridgeLambda, rank: config.patchRank)
            applied.append(CoDesignRestorableWeight.apply(deltaWeight: deltaW, to: downLinear))
        }
        return applied
    }

    public static func compareLogits(
        _ candidate: MLXArray,
        against reference: MLXArray,
        recomputedPrefixTokens: Int,
        patchedLayers: Int
    ) -> PatchKVComparison {
        let diff = abs(candidate.asType(.float32) - reference.asType(.float32))
        let refNorm = sqrt(reference.asType(.float32).square().sum()).item(Float.self)
        let errNorm = sqrt(diff.square().sum()).item(Float.self)
        let maxAbs = diff.max().item(Float.self)
        let meanAbs = diff.mean().item(Float.self)
        return PatchKVComparison(
            maxAbsDiff: maxAbs,
            meanAbsDiff: meanAbs,
            relativeError: errNorm / max(refNorm, 1e-8),
            recomputedPrefixTokens: recomputedPrefixTokens,
            patchedLayers: patchedLayers
        )
    }
}
