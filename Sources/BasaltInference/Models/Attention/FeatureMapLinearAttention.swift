import BasaltCore
import Foundation
import MLX
import MLXNN

public struct LinearAttentionState {
    public let kvSum: MLXArray
    public let kSum: MLXArray

    public init(kvSum: MLXArray, kSum: MLXArray) {
        self.kvSum = kvSum
        self.kSum = kSum
    }
}

public final class FeatureMapLinearAttention: Module {
    public let config: LinearAttentionConfiguration
    public let numHeads: Int
    public let headDim: Int
    private let _projectionMatrix: MLXArray?

    public var projectionMatrix: MLXArray? { _projectionMatrix }

    @ModuleInfo(key: "q_proj") public var qProj: Linear
    @ModuleInfo(key: "k_proj") public var kProj: Linear
    @ModuleInfo(key: "v_proj") public var vProj: Linear
    @ModuleInfo(key: "o_proj") public var oProj: Linear

    public init(config: LinearAttentionConfiguration, bias: Bool = false) throws(BasaltError) {
        let valid = try config.validated()
        self.config = valid
        self.numHeads = valid.numHeads
        self.headDim = valid.headDim
        if valid.featureMap == .favorPlus {
            let weights = try LinearAttentionCore.orthogonalRandomFeatures(
                numFeatures: valid.randomFeatures,
                headDim: valid.headDim,
                seed: valid.seed
            )
            self._projectionMatrix = MLXArray(weights, [valid.randomFeatures, valid.headDim])
        } else {
            self._projectionMatrix = nil
        }
        let dim = valid.hiddenSize
        self._qProj.wrappedValue = Linear(dim, dim, bias: bias)
        self._kProj.wrappedValue = Linear(dim, dim, bias: bias)
        self._vProj.wrappedValue = Linear(dim, dim, bias: bias)
        self._oProj.wrappedValue = Linear(dim, dim, bias: bias)
    }
}

extension FeatureMapLinearAttention {
    public func applyFeatureMap(_ x: MLXArray) -> MLXArray {
        let x32 = x.dtype == .float32 ? x : x.asType(.float32)
        let floor = MLXArray(config.eps, dtype: .float32)
        switch config.featureMap {
        case .eluPlusOne:
            return maximum(MLXNN.elu(x32) + Float(1.0), floor)
        case .favorPlus:
            guard let matrix = projectionMatrix else {
                return maximum(MLXNN.elu(x32) + Float(1.0), floor)
            }
            let scale = Float(Foundation.pow(Double(headDim), -0.25))
            let scaled = x32 * scale
            let projected = matmul(scaled, matrix.transposed())
            let halfNormSq = (scaled * scaled).sum(axis: -1, keepDims: true) * Float(0.5)
            let invSqrtM = Float(1.0) / Float(config.randomFeatures).squareRoot()
            let raw = exp(projected - halfNormSq) * invSqrtM
            return maximum(raw, floor)
        }
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        let seqLen = x.dim(1)
        let (q, k, v) = projectSequence(x, batch: batch, seqLen: seqLen)
        let phiQ = applyFeatureMap(q)
        let phiK = applyFeatureMap(k)
        let v32 = v.dtype == .float32 ? v : v.asType(.float32)
        let kv = phiK.expandedDimensions(axis: -1) * v32.expandedDimensions(axis: -2)
        let kvCumSum = cumsum(kv, axis: 2)
        let kCumSum = cumsum(phiK, axis: 2)
        let numerator = matmul(phiQ.expandedDimensions(axis: -2), kvCumSum).squeezed(axis: -2)
        let denominator = (phiQ * kCumSum).sum(axis: -1, keepDims: true) + config.eps
        let context = (numerator / denominator)
            .transposed(0, 2, 1, 3)
            .reshaped(batch, seqLen, config.hiddenSize)
        return oProj(context.asType(x.dtype))
    }

    public func step(
        _ x: MLXArray,
        state: LinearAttentionState? = nil
    ) -> (output: MLXArray, state: LinearAttentionState) {
        if x.ndim == 2 {
            let expanded = x.expandedDimensions(axis: 1)
            let (out, nextState) = stepSingleToken(expanded, state: state)
            return (output: out.squeezed(axis: 1), state: nextState)
        }
        if x.dim(1) == 1 {
            return stepSingleToken(x, state: state)
        }
        return stepMultiToken(x, state: state)
    }

    private func projectSequence(
        _ x: MLXArray,
        batch: Int,
        seqLen: Int
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray) {
        let q = qProj(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(x).reshaped(batch, seqLen, numHeads, headDim).transposed(0, 2, 1, 3)
        return (q, k, v)
    }

    private func stepSingleToken(
        _ x: MLXArray,
        state: LinearAttentionState?
    ) -> (output: MLXArray, state: LinearAttentionState) {
        let batch = x.dim(0)
        let q = qProj(x).reshaped(batch, numHeads, headDim)
        let k = kProj(x).reshaped(batch, numHeads, headDim)
        let v = vProj(x).reshaped(batch, numHeads, headDim)
        let phiQ = applyFeatureMap(q)
        let phiK = applyFeatureMap(k)
        let v32 = v.dtype == .float32 ? v : v.asType(.float32)
        let kvStep = phiK.expandedDimensions(axis: -1) * v32.expandedDimensions(axis: -2)
        let nextKV = state.map { $0.kvSum + kvStep } ?? kvStep
        let nextK = state.map { $0.kSum + phiK } ?? phiK
        let numerator = matmul(phiQ.expandedDimensions(axis: -2), nextKV).squeezed(axis: -2)
        let denominator = (phiQ * nextK).sum(axis: -1, keepDims: true) + config.eps
        let context = (numerator / denominator).reshaped(batch, 1, config.hiddenSize)
        let output = oProj(context.asType(x.dtype))
        return (output: output, state: LinearAttentionState(kvSum: nextKV, kSum: nextK))
    }

    private func stepMultiToken(
        _ x: MLXArray,
        state: LinearAttentionState?
    ) -> (output: MLXArray, state: LinearAttentionState) {
        let batch = x.dim(0)
        let seqLen = x.dim(1)
        guard seqLen > 0 else {
            let emptyState = state ?? LinearAttentionState(
                kvSum: MLXArray.zeros([batch, numHeads, config.featureDim, headDim], dtype: .float32),
                kSum: MLXArray.zeros([batch, numHeads, config.featureDim], dtype: .float32)
            )
            return (output: MLXArray.zeros([batch, 0, config.hiddenSize], dtype: x.dtype), state: emptyState)
        }
        let (q, k, v) = projectSequence(x, batch: batch, seqLen: seqLen)
        let phiQ = applyFeatureMap(q)
        let phiK = applyFeatureMap(k)
        let v32 = v.dtype == .float32 ? v : v.asType(.float32)
        let kv = phiK.expandedDimensions(axis: -1) * v32.expandedDimensions(axis: -2)
        var kvCumSum = cumsum(kv, axis: 2)
        var kCumSum = cumsum(phiK, axis: 2)
        if let prev = state {
            kvCumSum = kvCumSum + prev.kvSum.expandedDimensions(axis: 2)
            kCumSum = kCumSum + prev.kSum.expandedDimensions(axis: 2)
        }
        let numerator = matmul(phiQ.expandedDimensions(axis: -2), kvCumSum).squeezed(axis: -2)
        let denominator = (phiQ * kCumSum).sum(axis: -1, keepDims: true) + config.eps
        let context = (numerator / denominator)
            .transposed(0, 2, 1, 3)
            .reshaped(batch, seqLen, config.hiddenSize)
        let finalKV = kvCumSum[0..., 0..., seqLen - 1, 0..., 0...]
        let finalK = kCumSum[0..., 0..., seqLen - 1, 0...]
        return (
            output: oProj(context.asType(x.dtype)),
            state: LinearAttentionState(kvSum: finalKV, kSum: finalK)
        )
    }
}
