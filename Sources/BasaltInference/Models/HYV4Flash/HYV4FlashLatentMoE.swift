import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum HYV4FlashActivation {
    package static func clampedSwiGLU(gate: MLXArray, up: MLXArray, limit: Float) -> MLXArray {
        let inputDType = gate.dtype
        let gateF32 = inputDType == .float32 ? gate : gate.asType(.float32)
        let upF32 = up.dtype == .float32 ? up : up.asType(.float32)
        let out: MLXArray
        if limit.isFinite, limit > 0 {
            let clampedGate = minimum(gateF32, MLXArray(limit, dtype: .float32))
            let clampedUp = clip(upF32, min: -limit, max: limit)
            out = MLXNN.silu(clampedGate) * clampedUp
        } else {
            out = MLXNN.silu(gateF32) * upF32
        }
        return out.dtype == inputDType ? out : out.asType(inputDType)
    }
}

package final class HYV4FlashDenseMLP: Module, UnaryLayer {
    package let swigluLimit: Float
    @ModuleInfo(key: "gate_proj") package var gateProj: Linear
    @ModuleInfo(key: "up_proj") package var upProj: Linear
    @ModuleInfo(key: "down_proj") package var downProj: Linear
    @ModuleInfo(key: "post_fc2_norm") package var postFC2Norm: RMSNorm?

    package init(config: HYV4FlashConfiguration) {
        self.swigluLimit = config.swigluLimit
        self._gateProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
        self._postFC2Norm.wrappedValue = config.sandwichNorm
            ? RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
            : nil
    }

    package init(
        hiddenSize: Int,
        intermediateSize: Int,
        swigluLimit: Float,
        sandwichNorm: Bool,
        rmsNormEps: Float
    ) {
        self.swigluLimit = swigluLimit
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
        self._postFC2Norm.wrappedValue = sandwichNorm ? RMSNorm(dimensions: hiddenSize, eps: rmsNormEps) : nil
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let activated = HYV4FlashActivation.clampedSwiGLU(
            gate: gateProj(x),
            up: upProj(x),
            limit: swigluLimit
        )
        let out = downProj(activated)
        return postFC2Norm?(out) ?? out
    }
}

package final class HYV4FlashRouter: Module {
    package let numExperts: Int
    package let numExpertsPerTok: Int
    package let normTopkProb: Bool
    package let routedScalingFactor: Float
    @ModuleInfo(key: "gate") package var gate: Linear
    @ParameterInfo(key: "e_score_correction_bias") package var eScoreCorrectionBias: MLXArray

    package init(config: HYV4FlashConfiguration) {
        self.numExperts = config.nRoutedExperts
        self.numExpertsPerTok = config.numExpertsPerTok
        self.normTopkProb = config.normTopkProb
        self.routedScalingFactor = config.routedScalingFactor
        self._gate.wrappedValue = Linear(config.hiddenSize, config.nRoutedExperts, bias: false)
        self._eScoreCorrectionBias.wrappedValue = MLXArray.zeros([config.nRoutedExperts], dtype: .float32)
    }

    package init(
        hiddenSize: Int,
        nRoutedExperts: Int,
        numExpertsPerTok: Int,
        normTopkProb: Bool = true,
        routedScalingFactor: Float = 1.0
    ) {
        self.numExperts = nRoutedExperts
        self.numExpertsPerTok = numExpertsPerTok
        self.normTopkProb = normTopkProb
        self.routedScalingFactor = routedScalingFactor
        self._gate.wrappedValue = Linear(hiddenSize, nRoutedExperts, bias: false)
        self._eScoreCorrectionBias.wrappedValue = MLXArray.zeros([nRoutedExperts], dtype: .float32)
    }

    package func callAsFunction(
        _ x: MLXArray,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> FusedMoERouterOutput {
        let rawLogits = computeLogitsFP32(x)
        probe?.routerLogits(layer: layerIdx, rawLogits)
        let k = min(max(1, numExpertsPerTok), max(1, rawLogits.dim(-1)))
        if rawLogits.size == 0 {
            let emptyShape = Array(rawLogits.shape.dropLast()) + [k]
            return FusedMoERouterOutput(
                indices: MLXArray.zeros(emptyShape, dtype: .int32),
                weights: MLXArray.zeros(emptyShape, dtype: .float32)
            )
        }
        let safeLogits = MLX.where(isNaN(rawLogits), MLXArray(-Float.infinity, dtype: .float32), rawLogits)
        var scores = sigmoid(safeLogits)
        let biasF32 = eScoreCorrectionBias.asType(.float32)
        let safeBias = MLX.where(isFinite(biasF32), biasF32, MLXArray(Float(0), dtype: .float32))
        var choice = scores + safeBias
        if let expertMask = probe?.expertMask(layer: layerIdx) {
            let keep = expertMask .> 0
            scores = MLX.where(keep, scores, MLXArray(Float(0), dtype: .float32))
            choice = MLX.where(keep, choice, MLXArray(-Float.infinity, dtype: .float32))
        }
        let indices = stopGradient(argSort(-choice, axis: -1)[.ellipsis, ..<k]).asType(.int32)
        var selected = takeAlong(scores, indices, axis: -1)
        if normTopkProb {
            let denom = maximum(selected.sum(axis: -1, keepDims: true), MLXArray(Float(1e-12), dtype: .float32))
            selected = selected / denom
        }
        let weights = routedScalingFactor == 1.0 ? selected : (selected * routedScalingFactor)
        probe?.routerTopK(layer: layerIdx, indices: indices, gates: weights)
        return FusedMoERouterOutput(indices: indices, weights: weights)
    }

    private func computeLogitsFP32(_ x: MLXArray) -> MLXArray {
        guard type(of: gate) == Linear.self else {
            return gate(x).asType(.float32)
        }
        var logits = matmul(x.asType(.float32), gate.weight.asType(.float32).T)
        if let bias = gate.bias {
            logits = logits + bias.asType(.float32)
        }
        return logits
    }
}

package final class HYV4FlashLatentMoE: Module, UnaryLayer {
    private static let quantParts = ["weight", "scales", "biases", "bias", "global_scale"]

    package let swigluLimit: Float
    @ModuleInfo(key: "router") package var router: HYV4FlashRouter
    @ModuleInfo(key: "routed_expert_down_proj") package var routedExpertDownProj: Linear
    @ModuleInfo(key: "routed_expert_up_proj") package var routedExpertUpProj: Linear
    @ModuleInfo(key: "experts_gate_proj") package var expertsGateProj: SwitchLinear
    @ModuleInfo(key: "experts_up_proj") package var expertsUpProj: SwitchLinear
    @ModuleInfo(key: "experts_down_proj") package var expertsDownProj: SwitchLinear
    @ModuleInfo(key: "shared_experts") package var sharedExperts: HYV4FlashDenseMLP?
    @ModuleInfo(key: "combine_output_norm") package var combineOutputNorm: RMSNorm?

    package init(config: HYV4FlashConfiguration) {
        self.swigluLimit = config.swigluLimit
        self._router.wrappedValue = HYV4FlashRouter(config: config)
        self._routedExpertDownProj.wrappedValue = Linear(config.hiddenSize, config.moeLatentSize, bias: false)
        self._routedExpertUpProj.wrappedValue = Linear(config.moeLatentSize, config.hiddenSize, bias: false)
        self._expertsGateProj.wrappedValue = SwitchLinear(
            inputDims: config.moeLatentSize,
            outputDims: config.moeIntermediateSize,
            numExperts: config.nRoutedExperts,
            bias: false
        )
        self._expertsUpProj.wrappedValue = SwitchLinear(
            inputDims: config.moeLatentSize,
            outputDims: config.moeIntermediateSize,
            numExperts: config.nRoutedExperts,
            bias: false
        )
        self._expertsDownProj.wrappedValue = SwitchLinear(
            inputDims: config.moeIntermediateSize,
            outputDims: config.moeLatentSize,
            numExperts: config.nRoutedExperts,
            bias: false
        )
        if config.nSharedExperts > 0 {
            self._sharedExperts.wrappedValue = HYV4FlashDenseMLP(
                hiddenSize: config.hiddenSize,
                intermediateSize: config.moeIntermediateSize * config.nSharedExperts,
                swigluLimit: config.swigluLimit,
                sandwichNorm: false,
                rmsNormEps: config.rmsNormEps
            )
        }
        self._combineOutputNorm.wrappedValue = config.sandwichNorm
            ? RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
            : nil
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        forward(x, layerIdx: 0, probe: nil)
    }

    package func forward(
        _ x: MLXArray,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        if x.size == 0 {
            return x
        }
        let routed = router(x, layerIdx: layerIdx, probe: probe)
        let latent = routedExpertDownProj(x)
        let expertOut = runExperts(latent, indices: routed.indices)
        let combinedLatent = (expertOut.asType(.float32) * routed.weights.expandedDimensions(axis: -1))
            .sum(axis: -2)
            .asType(x.dtype)
        var out = routedExpertUpProj(combinedLatent)
        if let sharedExperts {
            out = out + sharedExperts(x)
        }
        return combineOutputNorm?(out) ?? out
    }

    private func runExperts(_ latent: MLXArray, indices: MLXArray) -> MLXArray {
        var input = latent
        if type(of: expertsGateProj) == SwitchLinear.self,
           let weight = expertsGateProj.parameters().flattened().first(where: { $0.0 == "weight" })?.1,
           weight.dtype.isFloatingPoint,
           input.dtype != weight.dtype
        {
            input = input.asType(weight.dtype)
        }
        var expanded = MLX.expandedDimensions(input, axes: [-2, -3])
        let doSort = indices.size >= 64
        var idx = indices
        var inverseOrder = MLXArray()
        if doSort {
            (expanded, idx, inverseOrder) = gatherSort(x: expanded, indices: indices)
        }
        let gate = expertsGateProj(expanded, idx, sortedIndices: doSort)
        let up = expertsUpProj(expanded, idx, sortedIndices: doSort)
        let activated = HYV4FlashActivation.clampedSwiGLU(gate: gate, up: up, limit: swigluLimit)
        var out = expertsDownProj(activated, idx, sortedIndices: doSort)
        if doSort {
            out = scatterUnsort(x: out, invOrder: inverseOrder, shape: indices.shape)
        }
        return out.squeezed(axis: -2)
    }

    package static func splitStackedExpertWeights(
        _ weights: [String: MLXArray],
        prefix: String
    ) -> [String: MLXArray] {
        let base = prefix.hasSuffix(".") ? String(prefix.dropLast()) : prefix
        let scoped = base.isEmpty ? "" : "\(base)."
        var out = weights
        if let bareGateUp = out.removeValue(forKey: "\(scoped)experts.gate_up_proj") {
            let (gate, up) = splitGateUp(bareGateUp, part: "weight")
            out["\(scoped)experts_gate_proj.weight"] = gate
            out["\(scoped)experts_up_proj.weight"] = up
        }
        if let bareDown = out.removeValue(forKey: "\(scoped)experts.down_proj") {
            out["\(scoped)experts_down_proj.weight"] = bareDown
        }
        for part in quantParts {
            if let gateUp = out.removeValue(forKey: "\(scoped)experts.gate_up_proj.\(part)") {
                let (gate, up) = splitGateUp(gateUp, part: part)
                out["\(scoped)experts_gate_proj.\(part)"] = gate
                out["\(scoped)experts_up_proj.\(part)"] = up
            }
            if let down = out.removeValue(forKey: "\(scoped)experts.down_proj.\(part)") {
                out["\(scoped)experts_down_proj.\(part)"] = down
            }
        }
        return out
    }

    private static func splitGateUp(_ arr: MLXArray, part: String) -> (gate: MLXArray, up: MLXArray) {
        if (part == "global_scale" && arr.ndim < 3) || arr.ndim < 2 {
            return (arr, stopGradient(arr))
        }
        if arr.ndim == 2 {
            let mid = arr.dim(-1) / 2
            return (arr[.ellipsis, ..<mid], arr[.ellipsis, mid...])
        }
        let mid = arr.dim(-2) / 2
        return (arr[.ellipsis, ..<mid, 0...], arr[.ellipsis, mid..., 0...])
    }
}
