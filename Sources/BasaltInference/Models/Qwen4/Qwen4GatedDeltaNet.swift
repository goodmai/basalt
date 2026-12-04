import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class Qwen4GatedDeltaNet: Module {
    let hiddenSize: Int
    let numVHeads: Int
    let numKHeads: Int
    let headKDim: Int
    let headVDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelSize: Int
    let convDim: Int

    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ModuleInfo(key: "in_proj_qkv") var inProjQKV: Linear
    @ModuleInfo(key: "in_proj_z") var inProjZ: Linear
    @ModuleInfo(key: "in_proj_b") var inProjB: Linear
    @ModuleInfo(key: "in_proj_a") var inProjA: Linear
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: Qwen4RMSNormGated
    @ModuleInfo(key: "out_proj") var outProj: Linear

    package init(_ config: Qwen4Configuration) {
        self.hiddenSize = config.hiddenSize
        self.numVHeads = config.linearNumValueHeads
        self.numKHeads = config.linearNumKeyHeads
        self.headKDim = config.linearKeyHeadDim
        self.headVDim = config.linearValueHeadDim
        self.keyDim = headKDim * numKHeads
        self.valueDim = headVDim * numVHeads
        self.convKernelSize = config.linearConvKernelDim
        self.convDim = keyDim * 2 + valueDim

        self._conv1d.wrappedValue = Conv1d(
            inputChannels: convDim,
            outputChannels: convDim,
            kernelSize: convKernelSize,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: convDim,
            bias: false
        )
        self._inProjQKV.wrappedValue = Linear(hiddenSize, convDim, bias: false)
        self._inProjZ.wrappedValue = Linear(hiddenSize, valueDim, bias: false)
        self._inProjB.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        self._inProjA.wrappedValue = Linear(hiddenSize, numVHeads, bias: false)
        self._dtBias.wrappedValue = MLXArray.ones([numVHeads])
        self._aLog.wrappedValue = log(MLXRandom.uniform(low: 0.01, high: 16.0, [numVHeads]))
        self._norm.wrappedValue = Qwen4RMSNormGated(
            dimensions: headVDim,
            eps: config.rmsNormEps,
            activation: config.effectiveOutputGateType
        )
        self._outProj.wrappedValue = Linear(valueDim, hiddenSize, bias: false)
        super.init()
    }

    package func callAsFunction(
        _ x: MLXArray,
        cache: MambaCache? = nil,
        mask: MLXArray? = nil,
        useKernel: Bool? = nil
    ) -> MLXArray {
        let b = x.dim(0)
        let s = x.dim(1)
        let dtype = x.dtype

        var qkv = inProjQKV(x)
        let z = inProjZ(x).reshaped(b, s, numVHeads, headVDim)
        let betaIn = inProjB(x)
        let aIn = inProjA(x)

        let effectiveMask = mask ?? cache?.makeMask(N: s)
        if let effectiveMask {
            qkv = MLX.where(effectiveMask[.ellipsis, .newAxis], qkv, 0)
        }

        let (convOut, newConvState) = applyConv(qkv: qkv, convState: cache?[0], batch: b, dtype: dtype)
        let parts = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let qRaw = parts[0].reshaped(b, s, numKHeads, headKDim)
        let kRaw = parts[1].reshaped(b, s, numKHeads, headKDim)
        let v = parts[2].reshaped(b, s, numVHeads, headVDim)

        let invScale = pow(Float(headKDim), -0.5)
        let qNorm = (Self.l2Norm(qRaw) * invScale).asType(dtype)
        let kNorm = Self.l2Norm(kRaw).asType(dtype)

        let (y, newRecState) = gatedDeltaUpdate(
            q: qNorm,
            k: kNorm,
            v: v,
            a: aIn,
            b: betaIn,
            aLog: aLog,
            dtBias: dtBias,
            state: cache?[1],
            mask: effectiveMask,
            useKernel: useKernel ?? !training
        )

        if let cache {
            cache[0] = newConvState
            cache[1] = newRecState
            cache.offset += s
            cache.advance(s)
        }

        let normed = norm(y, gate: z).reshaped(b, s, valueDim)
        return outProj(normed)
    }

    private func applyConv(
        qkv: MLXArray,
        convState: MLXArray?,
        batch: Int,
        dtype: DType
    ) -> (out: MLXArray, nextState: MLXArray) {
        let stateLen = max(0, convKernelSize - 1)
        guard stateLen > 0 else {
            let out = silu(conv1d(qkv))
            return (out, MLXArray.zeros([batch, 0, convDim], dtype: dtype))
        }
        let prior = convState ?? MLXArray.zeros([batch, stateLen, convDim], dtype: dtype)
        let combined = concatenated([prior, qkv], axis: 1)
        let nextState = contiguous(combined[0..., (combined.dim(1) - stateLen)..., 0...])
        let out = silu(conv1d(combined))
        return (out, nextState)
    }

    private static func l2Norm(_ x: MLXArray) -> MLXArray {
        let fp = x.asType(.float32)
        return fp * rsqrt((fp * fp).sum(axis: -1, keepDims: true) + 1e-6)
    }
}
