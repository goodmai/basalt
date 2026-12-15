import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package enum GigaChat4Activation {
    package static func clampedSwiGLU(gate: MLXArray, up: MLXArray, limit: Float) -> MLXArray {
        guard limit > 0 else { return silu(gate) * up }
        let clampedGate = minimum(gate, MLXArray(limit, dtype: gate.dtype))
        let clampedUp = clip(up, min: -limit, max: limit)
        return silu(clampedGate) * clampedUp
    }
}

package final class GigaChat4Norm: Module, UnaryLayer {
    let eps: Float
    let zeroCentered: Bool
    let gatingWeight: Float
    let scale: Float

    @ParameterInfo(key: "weight") var weight: MLXArray
    @ModuleInfo(key: "gate_up_projection") var gateUp: Linear?
    @ModuleInfo(key: "gate_down_projection") var gateDown: Linear?

    package init(dimensions: Int, config: GigaChat4Configuration, scale: Float = 1.0) {
        self.eps = config.rmsNormEps
        self.zeroCentered = config.usesZeroCenteredNorm
        self.gatingWeight = config.layernormGatingWeight
        self.scale = scale
        self._weight.wrappedValue = self.zeroCentered ? MLXArray.zeros([dimensions]) : MLXArray.ones([dimensions])
        if config.usesGatedNorm {
            self._gateUp.wrappedValue = Linear(dimensions, config.normLowRank, bias: false)
            self._gateDown.wrappedValue = Linear(config.normLowRank, dimensions, bias: false)
        }
    }

    package func callAsFunction(_ x: MLXArray) -> MLXArray {
        var normed: MLXArray
        if zeroCentered {
            let f = x.asType(.float32)
            let invRms = rsqrt(mean(f * f, axis: -1, keepDims: true) + eps)
            normed = (f * invRms * (Float(1.0) + weight.asType(.float32))).asType(x.dtype)
        } else {
            normed = MLXFast.rmsNorm(x, weight: weight, eps: eps)
        }
        if let gateUp, let gateDown {
            let gateHidden = silu(gateUp(normed).asType(.float32)).asType(normed.dtype)
            let gate = sigmoid(gateDown(gateHidden).asType(.float32)).asType(normed.dtype)
            normed = (normed * gatingWeight * gate).asType(x.dtype)
        }
        return scale == 1.0 ? normed : (normed * scale).asType(x.dtype)
    }
}

package final class GigaChat4ClampedSwitchGLU: Module {
    let swigluLimit: Float
    @ModuleInfo(key: "gate_proj") var gateProj: SwitchLinear
    @ModuleInfo(key: "up_proj") var upProj: SwitchLinear
    @ModuleInfo(key: "down_proj") var downProj: SwitchLinear

    package init(inputDims: Int, hiddenDims: Int, numExperts: Int, swigluLimit: Float) {
        self.swigluLimit = swigluLimit
        self._gateProj.wrappedValue = SwitchLinear(inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: false)
        self._upProj.wrappedValue = SwitchLinear(inputDims: inputDims, outputDims: hiddenDims, numExperts: numExperts, bias: false)
        self._downProj.wrappedValue = SwitchLinear(inputDims: hiddenDims, outputDims: inputDims, numExperts: numExperts, bias: false)
    }

    package func callAsFunction(_ x: MLXArray, _ indices: MLXArray) -> MLXArray {
        var expanded = MLX.expandedDimensions(x, axes: [-2, -3])
        let doSort = indices.size >= 64
        var idx = indices
        var inverseOrder = MLXArray()
        if doSort {
            (expanded, idx, inverseOrder) = gatherSort(x: expanded, indices: indices)
        }
        let xUp = upProj(expanded, idx, sortedIndices: doSort)
        let xGate = gateProj(expanded, idx, sortedIndices: doSort)
        let activated = GigaChat4Activation.clampedSwiGLU(gate: xGate, up: xUp, limit: swigluLimit)
        var out = downProj(activated, idx, sortedIndices: doSort)
        if doSort {
            out = scatterUnsort(x: out, invOrder: inverseOrder, shape: indices.shape)
        }
        return out.squeezed(axis: -2)
    }
}

package struct GigaChat4AttendContext {
    let qNope: MLXArray
    let qPe: MLXArray
    let qLatent: MLXArray?
    let kvLatent: MLXArray
    let kPe: MLXArray
    let x: MLXArray
    let mask: MLXFast.ScaledDotProductAttentionMaskMode
    let prevOffset: Int
    let cache: KVCache?
    let projections: BasaltMLAProjections
}
