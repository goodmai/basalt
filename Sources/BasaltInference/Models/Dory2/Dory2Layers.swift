import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

final class Dory2SiLUModule: Module, UnaryLayer {
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        silu(x)
    }
}

final class Dory2LoopConditioner: Module {
    let condDim: Int
    @ModuleInfo(key: "mlp") var mlp: [Module]

    init(condDim: Int) {
        self.condDim = condDim
        self._mlp.wrappedValue = [
            Linear(2 * condDim, condDim, bias: true),
            Dory2SiLUModule(),
            Linear(condDim, condDim, bias: true),
        ]
    }

    func conditions(numLoops: Int, maxLoops: Int) -> MLXArray {
        var progressValues: [Float] = []
        progressValues.reserveCapacity(numLoops + 1)
        for loop in 0 ..< numLoops {
            progressValues.append(Float(loop + 1) / Float(numLoops))
        }
        progressValues.append(1.0)
        let budgetScalar = Float(min(numLoops, maxLoops)) / Float(maxLoops)
        let progress = MLXArray(progressValues, [numLoops + 1]).asType(.float32)
        let budget = MLXArray(Array(repeating: budgetScalar, count: numLoops + 1), [numLoops + 1]).asType(.float32)
        let embedded = concatenated([
            Self.sinusoidal(progress, dim: condDim),
            Self.sinusoidal(budget, dim: condDim),
        ], axis: -1).asType(parameterDType)
        var current = embedded
        for layer in mlp {
            if let unary = layer as? any UnaryLayer {
                current = unary(current)
            }
        }
        return current
    }

    private var parameterDType: DType {
        if let quantized = mlp.first as? QuantizedLinear {
            if let biasDType = quantized.bias?.dtype, Self.isRealInferenceFloat(biasDType) {
                return biasDType
            }
            return Self.isRealInferenceFloat(quantized.scales.dtype) ? quantized.scales.dtype : .float32
        }
        if let linear = mlp.first as? Linear {
            let candidate = linear.bias?.dtype ?? linear.weight.dtype
            return Self.isRealInferenceFloat(candidate) ? candidate : .float32
        }
        return .float32
    }

    private static func isRealInferenceFloat(_ dtype: DType) -> Bool {
        dtype == .float16 || dtype == .bfloat16 || dtype == .float32
    }

    private static func sinusoidal(_ values: MLXArray, dim: Int) -> MLXArray {
        let half = dim / 2
        let indices = MLXArray(0 ..< half).asType(.float32)
        let freqs = exp((-Float(Foundation.log(100.0)) / Float(half)) * indices)
        let args = values.expandedDimensions(axis: -1) * freqs * Float(100.0)
        return concatenated([cos(args), sin(args)], axis: -1)
    }
}

final class Dory2LoopConditioning: Module {
    @ModuleInfo(key: "gamma_head") var gammaHead: Linear
    @ModuleInfo(key: "beta_head") var betaHead: Linear
    @ModuleInfo(key: "gate_head") var gateHead: Linear
    @ModuleInfo(key: "adapter_gate") var adapterGate: Linear?
    @ModuleInfo(key: "down_proj") var downProj: Linear?
    @ModuleInfo(key: "up_proj") var upProj: Linear?

    init(_ config: Dory2Configuration) {
        let hidden = config.hiddenSize
        let cond = config.loopConditioningHiddenSize
        let rank = config.loopAdapterRank
        self._gammaHead.wrappedValue = Linear(cond, hidden, bias: true)
        self._betaHead.wrappedValue = Linear(cond, hidden, bias: true)
        self._gateHead.wrappedValue = Linear(cond, hidden, bias: true)
        if rank > 0 {
            self._adapterGate.wrappedValue = Linear(cond, rank, bias: true)
            self._downProj.wrappedValue = Linear(hidden, rank, bias: false)
            self._upProj.wrappedValue = Linear(rank, hidden, bias: false)
        }
    }

    func modulate(_ normed: MLXArray, cond: MLXArray) -> (modulated: MLXArray, gate: MLXArray) {
        let dtype = normed.dtype
        let c = cond.asType(dtype)
        let one = MLXArray(Float(1)).asType(dtype)
        let scale = one + gammaHead(c).asType(dtype)
        let shift = betaHead(c).asType(dtype)
        var hidden = scale * normed + shift
        if let adapterGate, let downProj, let upProj {
            let adapterWeight = adapterGate(c).asType(dtype)
            hidden = hidden + upProj(adapterWeight * downProj(hidden))
        }
        let gate = one + gateHead(c).asType(dtype)
        return (hidden, gate)
    }
}

final class Dory2LoopSeam: Module {
    @ModuleInfo(key: "entry_norm") var entryNorm: RMSNorm
    @ModuleInfo(key: "entry_gamma") var entryGamma: Linear
    @ModuleInfo(key: "entry_beta") var entryBeta: Linear
    @ModuleInfo(key: "exit_gate") var exitGate: Linear
    @ModuleInfo(key: "input_mix") var inputMix: Linear?

    init(_ config: Dory2Configuration) {
        let hidden = config.hiddenSize
        let cond = config.loopConditioningHiddenSize
        self._entryNorm.wrappedValue = RMSNorm(dimensions: hidden, eps: config.rmsNormEps)
        self._entryGamma.wrappedValue = Linear(cond, hidden, bias: true)
        self._entryBeta.wrappedValue = Linear(cond, hidden, bias: true)
        self._exitGate.wrappedValue = Linear(cond, hidden, bias: true)
        if config.loopInputMixing {
            self._inputMix.wrappedValue = Linear(cond, hidden, bias: true)
        }
    }

    func entry(loopInput: MLXArray, inputH: MLXArray, cond: MLXArray) -> MLXArray {
        let dtype = loopInput.dtype
        let c = cond.asType(dtype)
        let one = MLXArray(Float(1)).asType(dtype)
        var out = (one + entryGamma(c).asType(dtype)) * entryNorm(loopInput) + entryBeta(c).asType(dtype)
        if let inputMix {
            out = out + inputMix(c).asType(dtype) * inputH
        }
        return out
    }

    func exit(state: MLXArray, newState: MLXArray, cond: MLXArray, loop: Int) -> MLXArray {
        let dtype = state.dtype
        let c = cond.asType(dtype)
        let prior = MLXArray(loop == 0 ? Float(1) : Float(0)).asType(dtype)
        let gate = prior + exitGate(c).asType(dtype)
        return state + gate * (newState - state)
    }
}

final class Dory2StateUpdate: Module {
    @ModuleInfo(key: "proj") var proj: Linear
    @ParameterInfo(key: "base_alpha_raw") var baseAlphaRaw: MLXArray

    init(_ config: Dory2Configuration) {
        self._proj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize, bias: true)
        self._baseAlphaRaw.wrappedValue = MLXArray.zeros([config.hiddenSize], dtype: .float32)
    }

    func callAsFunction(state: MLXArray, newState: MLXArray, loopInput: MLXArray) -> MLXArray {
        let logits = proj(loopInput).asType(.float32)
        let step = (sigmoid(logits) * softplus(baseAlphaRaw.asType(.float32))).asType(state.dtype)
        return state + step * (newState - state)
    }
}

final class Dory2GatedGroupRMSNorm: Module {
    let numGroups: Int
    let groupSize: Int
    let eps: Float
    @ParameterInfo(key: "weight") var weight: MLXArray

    init(dimensions: Int, numGroups: Int, eps: Float) {
        self.numGroups = numGroups
        self.groupSize = dimensions / numGroups
        self.eps = eps
        self._weight.wrappedValue = MLXArray.ones([dimensions], dtype: .float32)
    }

    func callAsFunction(_ x: MLXArray, gate: MLXArray) -> MLXArray {
        let batch = x.dim(0)
        let steps = x.dim(1)
        let gated = x.asType(.float32) * silu(gate.asType(.float32))
        let grouped = gated.reshaped(batch, steps, numGroups, groupSize)
        let normed = MLXFast.rmsNorm(grouped, weight: MLXArray.mlxNone, eps: eps)
            .reshaped(batch, steps, numGroups * groupSize)
        return (normed * weight.asType(.float32)).asType(x.dtype)
    }
}

final class Dory2LinearAttention: Module {
    let numKHeads: Int
    let numVHeads: Int
    let headKDim: Int
    let headVDim: Int
    let keyDim: Int
    let valueDim: Int
    let convKernelDim: Int
    let convDim: Int
    let numHouseholder: Int

    @ModuleInfo(key: "z_proj") var zProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "b_proj") var bProj: Linear
    @ModuleInfo(key: "a_proj") var aProj: Linear
    @ModuleInfo(key: "conv1d") var conv1d: Conv1d
    @ParameterInfo(key: "dt_bias") var dtBias: MLXArray
    @ParameterInfo(key: "A_log") var aLog: MLXArray
    @ModuleInfo(key: "norm") var norm: Dory2GatedGroupRMSNorm
    @ModuleInfo(key: "out_proj") var outProj: Linear

    init(_ config: Dory2Configuration) {
        self.numKHeads = config.linearNumKeyHeads
        self.numVHeads = config.linearNumValueHeads
        self.headKDim = config.linearKeyHeadDim
        self.headVDim = config.linearValueHeadDim
        self.keyDim = config.linearKeyDim
        self.valueDim = config.linearValueDim
        self.convKernelDim = config.linearConvKernelDim
        self.numHouseholder = config.linearNumHouseholder
        self.convDim = config.linearConvDim

        let hidden = config.hiddenSize
        self._zProj.wrappedValue = Linear(hidden, valueDim, bias: false)
        self._vProj.wrappedValue = Linear(hidden, numHouseholder * valueDim, bias: false)
        self._kProj.wrappedValue = Linear(hidden, numHouseholder * keyDim, bias: false)
        self._qProj.wrappedValue = Linear(hidden, keyDim, bias: false)
        self._bProj.wrappedValue = Linear(hidden, numHouseholder * numVHeads, bias: false)
        self._aProj.wrappedValue = Linear(hidden, numVHeads, bias: false)
        self._conv1d.wrappedValue = Conv1d(
            inputChannels: convDim,
            outputChannels: convDim,
            kernelSize: convKernelDim,
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: convDim,
            bias: false
        )
        self._dtBias.wrappedValue = MLXArray.ones([numVHeads], dtype: .float32)
        self._aLog.wrappedValue = MLXArray.zeros([numVHeads], dtype: .float32)
        self._norm.wrappedValue = Dory2GatedGroupRMSNorm(
            dimensions: valueDim,
            numGroups: numKHeads,
            eps: config.rmsNormEps
        )
        self._outProj.wrappedValue = Linear(valueDim, hidden, bias: false)
    }

    func callAsFunction(_ x: MLXArray, cache: ArraysCache?) -> MLXArray {
        let batch = x.dim(0)
        let steps = x.dim(1)
        let dtype = x.dtype
        guard batch > 0, steps > 0 else {
            return MLXArray.zeros([batch, steps, x.dim(2)], dtype: dtype)
        }
        let ssmMask = cache?.makeMask(N: steps)
        let gateZ = zProj(x)
        var mixed = concatenated([vProj(x), kProj(x), qProj(x)], axis: -1)
        if let ssmMask {
            mixed = MLX.where(ssmMask[.ellipsis, .newAxis], mixed, 0)
        }
        let (convOut, nextConvState) = applyCausalConv(mixed, priorConv: cache?[0], batch: batch)
        let (qVirtual, kVirtual, vVirtual) = prepareVirtualQKV(convOut, batch: batch, steps: steps, dtype: dtype)
        let (gammaVirtual, betaVirtual, maskVirtual) = prepareVirtualGates(
            a: aProj(x), b: bProj(x), ssmMask: ssmMask, batch: batch, steps: steps
        )
        let inputs = GatedDeltaInputs(
            queries: qVirtual,
            keys: kVirtual,
            values: vVirtual,
            gamma: gammaVirtual,
            beta: betaVirtual
        ).withInitialState(cache?[1]).withMask(maskVirtual)
        let (recOut, nextRecState) = runRecurrence(inputs)
        if let cache {
            cache[0] = nextConvState
            cache[1] = nextRecState
            cache.offset += steps
            cache.advance(steps)
        }
        let tokenOut = numHouseholder == 1
            ? recOut
            : recOut.reshaped(batch, steps, numHouseholder, numVHeads, headVDim)[0..., 0..., numHouseholder - 1, 0..., 0...]
        let flatOut = tokenOut.reshaped(batch, steps, valueDim)
        return outProj(norm(flatOut, gate: gateZ))
    }
}

extension Dory2LinearAttention {
    private func applyCausalConv(_ mixed: MLXArray, priorConv: MLXArray?, batch: Int) -> (MLXArray, MLXArray) {
        let history = max(convKernelDim - 1, 0)
        guard history > 0 else {
            return (silu(conv1d(mixed)), MLXArray.zeros([batch, 0, convDim], dtype: mixed.dtype))
        }
        let prior = priorConv ?? MLXArray.zeros([batch, history, convDim], dtype: mixed.dtype)
        let combined = concatenated([prior, mixed], axis: 1)
        let nextState = contiguous(combined[0..., (combined.dim(1) - history)..., 0...])
        return (silu(conv1d(combined)), nextState)
    }

    private func prepareVirtualQKV(
        _ convOut: MLXArray,
        batch: Int,
        steps: Int,
        dtype: DType
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray) {
        let vWidth = numHouseholder * valueDim
        let kWidth = numHouseholder * keyDim
        let parts = MLX.split(convOut, indices: [vWidth, vWidth + kWidth], axis: -1)
        let virtualSteps = steps * numHouseholder
        let vVirtual = parts[0].reshaped(batch, virtualSteps, numVHeads, headVDim)
        let kRaw = parts[1].reshaped(batch, virtualSteps, numKHeads, headKDim)
        let qRaw = parts[2].reshaped(batch, steps, numKHeads, headKDim)
        let qScale = Float(1.0) / Float(headKDim).squareRoot()
        let qNorm = (Self.l2Normalize(qRaw) * qScale).asType(dtype)
        let kVirtual = Self.l2Normalize(kRaw).asType(dtype)
        let qVirtual = numHouseholder == 1
            ? qNorm
            : broadcast(qNorm.expandedDimensions(axis: 2), to: [batch, steps, numHouseholder, numKHeads, headKDim])
                .reshaped(batch, virtualSteps, numKHeads, headKDim)
        return (qVirtual, kVirtual, vVirtual)
    }

    private func prepareVirtualGates(
        a: MLXArray,
        b: MLXArray,
        ssmMask: MLXArray?,
        batch: Int,
        steps: Int
    ) -> (gamma: MLXArray, beta: MLXArray, mask: MLXArray?) {
        let virtualSteps = steps * numHouseholder
        let logDecay = -exp(aLog.asType(.float32)) * softplus(a.asType(.float32) + dtBias.asType(.float32))
        let tokenGamma = exp(logDecay)
        let gammaVirtual: MLXArray
        if numHouseholder == 1 {
            gammaVirtual = tokenGamma
        } else {
            let tailOnes = MLXArray.ones([batch, steps, numHouseholder - 1, numVHeads], dtype: .float32)
            gammaVirtual = concatenated([tokenGamma.expandedDimensions(axis: 2), tailOnes], axis: 2)
                .reshaped(batch, virtualSteps, numVHeads)
        }
        let betaVirtual = sigmoid(b.asType(.float32)).reshaped(batch, virtualSteps, numVHeads)
        let maskVirtual = ssmMask.map { mask in
            numHouseholder == 1
                ? mask
                : broadcast(mask.expandedDimensions(axis: 2), to: [batch, steps, numHouseholder])
                    .reshaped(batch, virtualSteps)
        }
        return (gammaVirtual, betaVirtual, maskVirtual)
    }

    private func runRecurrence(_ inputs: GatedDeltaInputs) -> (MLXArray, MLXArray) {
        if !training, let fast = try? GatedDeltaFastPath.update(inputs) {
            return fast
        }
        if let ref = try? GatedDeltaFastPath.gatedDeltaStepReference(inputs) {
            return ref
        }
        return MLXFast.gatedDeltaUpdate(
            queries: inputs.queries,
            keys: inputs.keys,
            values: inputs.values,
            gamma: inputs.gamma,
            beta: inputs.beta,
            initialState: inputs.initialState,
            mask: inputs.mask
        )
    }

    private static func l2Normalize(_ x: MLXArray) -> MLXArray {
        let fp = x.asType(.float32)
        return fp * rsqrt((fp * fp).sum(axis: -1, keepDims: true) + Float(1e-6))
    }
}

final class Dory2FullAttention: Module {
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear

    init(_ config: Dory2Configuration) {
        self.numHeads = config.numAttentionHeads
        self.numKVHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.scale = Float(1.0) / Float(config.headDim).squareRoot()
        let qDim = numHeads * headDim
        let kvDim = numKVHeads * headDim
        self._qProj.wrappedValue = Linear(config.hiddenSize, qDim, bias: false)
        self._kProj.wrappedValue = Linear(config.hiddenSize, kvDim, bias: false)
        self._vProj.wrappedValue = Linear(config.hiddenSize, kvDim, bias: false)
        self._oProj.wrappedValue = Linear(qDim, config.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray, cache: (any KVCache)?) -> MLXArray {
        let batch = x.dim(0)
        let steps = x.dim(1)
        guard batch > 0, steps > 0 else {
            return MLXArray.zeros([batch, steps, x.dim(2)], dtype: x.dtype)
        }
        let queries = qProj(x).reshaped(batch, steps, numHeads, headDim).transposed(0, 2, 1, 3)
        let keys = kProj(x).reshaped(batch, steps, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let values = vProj(x).reshaped(batch, steps, numKVHeads, headDim).transposed(0, 2, 1, 3)
        let mask = createAttentionMask(h: x, cache: cache)
        let output = attentionWithCacheUpdate(
            queries: queries,
            keys: keys,
            values: values,
            cache: cache,
            scale: scale,
            mask: mask
        )
        return oProj(output.transposed(0, 2, 1, 3).reshaped(batch, steps, -1))
    }
}

final class Dory2Relu2MLP: Module, UnaryLayer {
    @ModuleInfo(key: "up_proj") var upProj: Linear
    @ModuleInfo(key: "down_proj") var downProj: Linear

    init(_ config: Dory2Configuration) {
        self._upProj.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: false)
        self._downProj.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: false)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let activated = relu(upProj(x))
        return downProj(activated * activated)
    }
}
