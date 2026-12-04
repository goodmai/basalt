import MLX
import MLXLMCommon
import MLXNN

private let compiledSiTUWithUp: @Sendable (MLXArray, MLXArray, MLXArray, MLXArray) -> MLXArray = MLX.compile(
    shapeless: true
) { up, gate, gateBeta, upBeta in
    let g = gate.asType(.float32)
    let u = up.asType(.float32)
    let activatedGate = gateBeta * tanh(g / gateBeta) * sigmoid(g)
    let boundedUp = upBeta * tanh(u / upBeta)
    return (activatedGate * boundedUp).asType(up.dtype)
}

private let compiledSiTUNoUp: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = MLX.compile(
    shapeless: true
) { up, gate, gateBeta in
    let g = gate.asType(.float32)
    let u = up.asType(.float32)
    let activatedGate = gateBeta * tanh(g / gateBeta) * sigmoid(g)
    return (activatedGate * u).asType(up.dtype)
}

private let compiledWeightedMoESum: @Sendable (MLXArray, MLXArray) -> MLXArray = MLX.compile(
    shapeless: true
) { routed, weights in
    (routed.asType(.float32) * weights.expandedDimensions(axis: -1))
        .sum(axis: -2)
        .asType(routed.dtype)
}

package struct Raon1SiTU: Sendable, Equatable {
    package let gateBeta: Float
    package let upBeta: Float?

    package init(gateBeta: Float = 4.0, upBeta: Float? = 25.0) {
        self.gateBeta = gateBeta
        self.upBeta = upBeta
    }

    package func callAsFunction(up: MLXArray, gate: MLXArray) -> MLXArray {
        if Device.defaultDevice() == .gpu && up.dtype != .float64 && gate.dtype != .float64 {
            let gb = MLXArray(gateBeta, dtype: .float32)
            if let upBeta {
                return compiledSiTUWithUp(up, gate, gb, MLXArray(upBeta, dtype: .float32))
            }
            return compiledSiTUNoUp(up, gate, gb)
        }
        let dtype = up.dtype
        let g = gate.asType(.float32)
        var u = up.asType(.float32)
        let activatedGate = gateBeta * tanh(g / gateBeta) * sigmoid(g)
        if let upBeta {
            u = upBeta * tanh(u / upBeta)
        }
        return (activatedGate * u).asType(dtype)
    }
}

package final class Raon1DenseMLP: Module, UnaryLayer {
    let useSiTU: Bool
    let situ: Raon1SiTU

    @ModuleInfo(key: "gate_proj") var gateProj: Linear
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    package init(
        hiddenSize: Int,
        intermediateSize: Int,
        useSiTU: Bool,
        situ: Raon1SiTU = Raon1SiTU()
    ) {
        self.useSiTU = useSiTU
        self.situ = situ
        self._gateProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._upProj.wrappedValue = Linear(hiddenSize, intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(intermediateSize, hiddenSize, bias: false)
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let gate = gateProj(x)
        let up = upProj(x)
        let activated = useSiTU ? situ(up: up, gate: gate) : (silu(gate) * up)
        return downProj(activated)
    }
}

package final class Raon1SwitchGLU: Module {
    package let situ: Raon1SiTU

    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    package init(
        inputDims: Int,
        hiddenDims: Int,
        numExperts: Int,
        situ: Raon1SiTU = Raon1SiTU(),
        bias: Bool = false
    ) {
        self.situ = situ
        self._upProj.wrappedValue = SwitchLinear(
            inputDims: inputDims,
            outputDims: hiddenDims,
            numExperts: numExperts,
            bias: bias
        )
        self._gateProj.wrappedValue = SwitchLinear(
            inputDims: inputDims,
            outputDims: hiddenDims,
            numExperts: numExperts,
            bias: bias
        )
        self._downProj.wrappedValue = SwitchLinear(
            inputDims: hiddenDims,
            outputDims: inputDims,
            numExperts: numExperts,
            bias: bias
        )
    }

    package func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        var expanded = MLX.expandedDimensions(x, axes: [-2, -3])
        let doSort = indices.size >= 64
        var idx = indices
        var inverseOrder = MLXArray()
        if doSort {
            (expanded, idx, inverseOrder) = gatherSort(x: expanded, indices: indices)
        }
        let up = upProj(expanded, idx, sortedIndices: doSort)
        let gate = gateProj(expanded, idx, sortedIndices: doSort)
        var out = downProj(situ(up: up, gate: gate), idx, sortedIndices: doSort)
        if doSort {
            out = scatterUnsort(x: out, invOrder: inverseOrder, shape: indices.shape)
        }
        return out.squeezed(axis: -2)
    }
}

package final class Raon1SigmoidRouter: Module {
    package let topK: Int
    package let renormalize: Bool
    package let routedScalingFactor: Float

    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "e_score_correction_bias") var bias: MLXArray

    package init(
        hiddenSize: Int,
        numExperts: Int,
        topK: Int = 6,
        renormalize: Bool = true,
        routedScalingFactor: Float = 1.0
    ) {
        self.topK = topK
        self.renormalize = renormalize
        self.routedScalingFactor = routedScalingFactor
        self._weight.wrappedValue = MLXArray.zeros([numExperts, hiddenSize], dtype: .float32)
        self._bias.wrappedValue = MLXArray.zeros([numExperts], dtype: .float32)
    }

    package func callAsFunction(
        _ x: MLXArray,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> (indices: MLXArray, weights: MLXArray) {
        let logits = matmul(x.asType(.float32), weight.asType(.float32).T)
        var scores = sigmoid(logits)
        var ranked = scores + bias.asType(.float32)
        if let probe {
            probe.routerLogits(layer: layerIdx, logits)
            if let mask = probe.expertMask(layer: layerIdx) {
                let active = mask .> 0
                scores = MLX.where(active, scores, MLXArray(Float(0), dtype: .float32))
                ranked = MLX.where(active, ranked, MLXArray(-Float.infinity, dtype: .float32))
            }
        }
        let k = min(topK, ranked.dim(-1))
        let indices = stopGradient(argSort(-ranked, axis: -1)[.ellipsis, ..<k]).asType(.int32)
        var selected = takeAlong(scores, indices, axis: -1)
        if renormalize {
            let denominator = selected.sum(axis: -1, keepDims: true) + MLXArray(Float(1e-20), dtype: .float32)
            selected = selected / denominator
        }
        let weights = selected * routedScalingFactor
        probe?.routerTopK(layer: layerIdx, indices: indices, gates: weights)
        return (indices, weights)
    }
}

package struct Raon1MoESpec: Sendable, Equatable {
    package var hiddenSize: Int
    package var moeIntermediateSize: Int
    package var numExperts: Int
    package var numExpertsPerToken: Int
    package var numSharedExperts: Int
    package var routedScalingFactor: Float
    package var renormalize: Bool
    package var isSteeringLayer: Bool
    package var situ: Raon1SiTU

    package init(
        hiddenSize: Int,
        moeIntermediateSize: Int,
        numExperts: Int,
        numExpertsPerToken: Int = 6,
        numSharedExperts: Int = 1,
        routedScalingFactor: Float = 1.0
    ) {
        self.hiddenSize = hiddenSize
        self.moeIntermediateSize = moeIntermediateSize
        self.numExperts = numExperts
        self.numExpertsPerToken = numExpertsPerToken
        self.numSharedExperts = numSharedExperts
        self.routedScalingFactor = routedScalingFactor
        self.renormalize = true
        self.isSteeringLayer = false
        self.situ = Raon1SiTU()
    }

    package func with(
        renormalize: Bool,
        isSteeringLayer: Bool,
        situ: Raon1SiTU = Raon1SiTU()
    ) -> Self {
        var copy = self
        copy.renormalize = renormalize
        copy.isSteeringLayer = isSteeringLayer
        copy.situ = situ
        return copy
    }
}

package final class Raon1MoEBlock: Module, UnaryLayer {
    package let layerIdx: Int

    @ModuleInfo(key: "gate") var gate: Raon1SigmoidRouter
    @ModuleInfo(key: "experts") var experts: Raon1SwitchGLU
    @ModuleInfo(key: "shared_experts") var sharedExperts: Raon1DenseMLP?
    @ParameterInfo(key: "reasoning_effort_steering") var steering: MLXArray?

    package init(_ spec: Raon1MoESpec, layerIdx: Int = 0) {
        self.layerIdx = layerIdx
        self._gate.wrappedValue = Raon1SigmoidRouter(
            hiddenSize: spec.hiddenSize,
            numExperts: spec.numExperts,
            topK: spec.numExpertsPerToken,
            renormalize: spec.renormalize,
            routedScalingFactor: spec.routedScalingFactor
        )
        self._experts.wrappedValue = Raon1SwitchGLU(
            inputDims: spec.hiddenSize,
            hiddenDims: spec.moeIntermediateSize,
            numExperts: spec.numExperts,
            situ: spec.situ,
            bias: false
        )
        if spec.numSharedExperts > 0 {
            self._sharedExperts.wrappedValue = Raon1DenseMLP(
                hiddenSize: spec.hiddenSize,
                intermediateSize: spec.moeIntermediateSize * spec.numSharedExperts,
                useSiTU: true,
                situ: spec.situ
            )
        }
        if spec.isSteeringLayer {
            self._steering.wrappedValue = MLXArray.zeros([spec.hiddenSize], dtype: .float32)
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        callAsFunction(x, alpha: nil, probe: nil)
    }

    package func callAsFunction(
        _ x: MLXArray,
        alpha: MLXArray?,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let (indices, weights) = gate(x, layerIdx: layerIdx, probe: probe)
        let routed = experts(x, indices)
        var out = (Device.defaultDevice() == .gpu && routed.dtype != .float64)
            ? compiledWeightedMoESum(routed, weights)
            : (routed.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(x.dtype)
        if let sharedExperts {
            out = out + sharedExperts(x)
        }
        guard let alpha, let steering else {
            return out
        }
        let alphaF32 = alpha.asType(.float32)
        let alphaBroadcast: MLXArray = switch alphaF32.ndim {
        case 0, out.ndim:
            alphaF32
        default:
            alphaF32.reshaped([alphaF32.dim(0)] + Array(repeating: 1, count: max(1, out.ndim - 1)))
        }
        let steered = (out.asType(.float32) + alphaBroadcast * steering.asType(.float32)).asType(out.dtype)
        return MLX.where(alphaBroadcast .!= 0, steered, out)
    }
}
