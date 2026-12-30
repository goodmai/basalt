import BasaltCore
import Foundation
import MLX
import MLXNN

public final class AldersonFilmNet: Module {
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear

    public init(_ config: AldersonConfiguration) {
        self._fc1.wrappedValue = Linear(config.ctxDim, config.filmHiddenSize, bias: true)
        self._fc2.wrappedValue = Linear(config.filmHiddenSize, 2 * config.hiddenSize, bias: true)
    }

    public func callAsFunction(_ f: MLXArray) -> MLXArray {
        fc2(MLXNN.gelu(fc1(f)))
    }
}

public final class AldersonFilm: Module {
    @ModuleInfo(key: "net") public var net: AldersonFilmNet
    @ModuleInfo(key: "norm") public var norm: LayerNorm

    public init(_ config: AldersonConfiguration) {
        self._net.wrappedValue = AldersonFilmNet(config)
        self._norm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.normEps, affine: true, bias: true)
    }

    public func callAsFunction(_ u: MLXArray, context f: MLXArray) -> MLXArray {
        let parts = split(net(f), parts: 2, axis: -1)
        return norm((Float(1.0) + tanh(parts[0])) * u + parts[1])
    }
}

public final class AldersonPreEventDelta: Module {
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "fc2") public var fc2: Linear

    public init(_ config: AldersonConfiguration) {
        self._fc1.wrappedValue = Linear(config.stepInputDim, config.preEventHiddenSize, bias: true)
        self._fc2.wrappedValue = Linear(config.preEventHiddenSize, 1, bias: true)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(MLXNN.gelu(fc1(x))).squeezed(axis: -1)
    }
}

public final class AldersonFuseMLP: Module {
    @ModuleInfo(key: "fc1") public var fc1: Linear
    @ModuleInfo(key: "norm1") public var norm1: LayerNorm
    @ModuleInfo(key: "fc2") public var fc2: Linear
    @ModuleInfo(key: "norm2") public var norm2: LayerNorm

    public init(_ config: AldersonConfiguration) {
        self._fc1.wrappedValue = Linear(config.fuseInputDim, config.fuseHidden1, bias: true)
        self._norm1.wrappedValue = LayerNorm(dimensions: config.fuseHidden1, eps: config.normEps, affine: true, bias: true)
        self._fc2.wrappedValue = Linear(config.fuseHidden1, config.fuseHidden2, bias: true)
        self._norm2.wrappedValue = LayerNorm(dimensions: config.fuseHidden2, eps: config.normEps, affine: true, bias: true)
    }

    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h1 = MLXNN.gelu(norm1(fc1(x)))
        return MLXNN.gelu(norm2(fc2(h1)))
    }
}

public struct AldersonStepOutputs {
    public let eventLogit: MLXArray
    public let entityLogit: MLXArray
    public let stageLogits: MLXArray
    public let surpriseNorm: MLXArray
    public let nextState: MLXArray
}

public final class AldersonStateStep: Module {
    public let configuration: AldersonConfiguration

    @ModuleInfo(key: "film") public var film: AldersonFilm
    @ModuleInfo(key: "pre_event_delta") public var preEventDelta: AldersonPreEventDelta
    @ModuleInfo(key: "tau_delta_proj") public var tauDeltaProj: Linear
    @ModuleInfo(key: "q_proj") public var qProj: Linear
    @ModuleInfo(key: "k_proj") public var kProj: Linear
    @ModuleInfo(key: "v_proj") public var vProj: Linear
    @ModuleInfo(key: "beta_proj") public var betaProj: Linear
    @ModuleInfo(key: "write_proj") public var writeProj: Linear
    @ModuleInfo(key: "out_gate_proj") public var outGateProj: Linear
    @ModuleInfo(key: "reg_write_gate") public var regWriteGate: Linear
    @ModuleInfo(key: "reg2_event_gate") public var reg2EventGate: Linear
    @ParameterInfo(key: "reg2_prior_weight") public var reg2PriorWeight: MLXArray
    @ModuleInfo(key: "fuse") public var fuse: AldersonFuseMLP
    @ModuleInfo(key: "event_refine_head") public var eventRefineHead: Linear
    @ModuleInfo(key: "chain_gate_head") public var chainGateHead: Linear
    @ModuleInfo(key: "chain_delta_head") public var chainDeltaHead: Linear
    @ModuleInfo(key: "stage_head") public var stageHead: Linear
    @ParameterInfo(key: "base_scale_raw") public var baseScaleRaw: MLXArray
    @ParameterInfo(key: "base_bias") public var baseBias: MLXArray
    @ParameterInfo(key: "mdyn_scale") public var mdynScale: MLXArray
    @ParameterInfo(key: "log_tau_base") public var logTauBase: MLXArray

    public init(_ config: AldersonConfiguration) {
        self.configuration = config
        let inDim = config.stepInputDim
        let h = config.stateHeads
        let dk = config.assocKeyDim
        let dv = config.assocValueDim
        let reg = config.registerSlots
        self._film.wrappedValue = AldersonFilm(config)
        self._preEventDelta.wrappedValue = AldersonPreEventDelta(config)
        self._tauDeltaProj.wrappedValue = Linear(inDim, h, bias: true)
        self._qProj.wrappedValue = Linear(inDim, h * dk, bias: true)
        self._kProj.wrappedValue = Linear(inDim, h * dk, bias: true)
        self._vProj.wrappedValue = Linear(inDim, h * dv, bias: true)
        self._betaProj.wrappedValue = Linear(inDim, h * dv, bias: true)
        self._writeProj.wrappedValue = Linear(inDim, h * dv, bias: true)
        self._outGateProj.wrappedValue = Linear(inDim, h * dv, bias: true)
        self._regWriteGate.wrappedValue = Linear(inDim, h * reg, bias: true)
        self._reg2EventGate.wrappedValue = Linear(inDim, h * reg, bias: true)
        self._reg2PriorWeight.wrappedValue = MLXArray.zeros([h, reg, reg], dtype: .float32)
        self._fuse.wrappedValue = AldersonFuseMLP(config)
        self._eventRefineHead.wrappedValue = Linear(config.fuseHidden2, 1, bias: true)
        self._chainGateHead.wrappedValue = Linear(config.fuseHidden2, 1, bias: true)
        self._chainDeltaHead.wrappedValue = Linear(config.fuseHidden2, 1, bias: true)
        self._stageHead.wrappedValue = Linear(config.fuseHidden2, config.numStages, bias: true)
        self._baseScaleRaw.wrappedValue = MLXArray(Float(0.54132485))
        self._baseBias.wrappedValue = MLXArray(Float(0.0))
        self._mdynScale.wrappedValue = MLXArray(Float(0.25))
        self._logTauBase.wrappedValue = MLXArray.zeros([1, h], dtype: .float32)
    }

    public func callAsFunction(
        eventEmb: MLXArray,
        contextFeatures: MLXArray,
        dtSeconds: MLXArray,
        statePrev: MLXArray,
        baseLogit: MLXArray
    ) -> AldersonStepOutputs {
        let u = eventEmb.asType(.float32)
        let f = alignContextFeatures(contextFeatures.asType(.float32))
        let z = baseLogit.asType(.float32).reshaped(-1)
        let dt = dtSeconds.asType(.float32).reshaped(-1)
        let prev = statePrev.asType(.float32)
        let x = concatenated([film(u, context: f), f, z.expandedDimensions(axis: -1)], axis: -1)
        let preLogit = computePreEventLogit(x: x, baseLogit: z)
        let pPre = sigmoid(preLogit)
        let decay = computeDecay(x: x, dt: dt)
        let headGate = buildHeadGate(batch: u.dim(0), pPre: pPre)
        let assoc = updateAssociativeMemory(x: x, prev: prev, decay: decay, headGate: headGate)
        let regs = updateRegisters(x: x, prev: prev, decay: decay, headGate: headGate)
        let nextState = concatenated([assoc.mNextFlat, regs.r1Next, regs.r2Next], axis: -1)
        return fuseAndScore(
            x: x, preLogit: preLogit, assoc: assoc, regs: regs, nextState: nextState)
    }
}

private extension AldersonStateStep {
    struct AssociativeOutput {
        let mNextFlat: MLXArray
        let readout: MLXArray
        let surpriseNorm: MLXArray
    }

    struct RegisterOutput {
        let r1Next: MLXArray
        let r2Next: MLXArray
    }
    func alignContextFeatures(_ f: MLXArray) -> MLXArray {
        let target = configuration.ctxDim
        let cur = f.dim(-1)
        if cur == target { return f }
        if cur > target { return f[0..., ..<target] }
        let pad = MLXArray.zeros([f.dim(0), target - cur], dtype: .float32)
        return concatenated([f, pad], axis: -1)
    }

    func computePreEventLogit(x: MLXArray, baseLogit: MLXArray) -> MLXArray {
        let raw = baseScaleRaw.asType(.float32)
        let sp = log1p(exp(-abs(raw))) + maximum(raw, Float(0.0))
        let bScale = clip(sp, min: Float(0.35), max: Float(2.5))
        let delta = Float(5.0) * tanh(preEventDelta(x) / Float(3.0))
        return bScale * baseLogit + baseBias.asType(.float32) + delta
    }

    func computeDecay(x: MLXArray, dt: MLXArray) -> MLXArray {
        let logTau = logTauBase.asType(.float32) + Float(1.2) * tanh(tauDeltaProj(x))
        let dtClamped = clip(dt, min: Float(0.0), max: Float(2_592_000.0)).expandedDimensions(axis: -1)
        let exponent = minimum(Float(log(2.0)) * exp(-logTau) * dtClamped, Float(40.0))
        return exp(-exponent)
    }

    func buildHeadGate(batch: Int, pPre: MLXArray) -> MLXArray {
        let heads = configuration.stateHeads
        if heads == 1 { return (Float(1.0) - pPre).expandedDimensions(axis: -1) }
        let ones = MLXArray.ones([batch, heads - 1], dtype: .float32)
        let benign = (Float(1.0) - pPre).expandedDimensions(axis: -1)
        return concatenated([ones, benign], axis: -1)
    }

    func updateAssociativeMemory(
        x: MLXArray,
        prev: MLXArray,
        decay: MLXArray,
        headGate: MLXArray
    ) -> AssociativeOutput {
        let batch = x.dim(0)
        let h = configuration.stateHeads
        let dk = configuration.assocKeyDim
        let dv = configuration.assocValueDim
        let mSize = configuration.assocMatrixSize
        let mPrev = prev[0..., 0..., ..<mSize].reshaped(batch, h, dk, dv)
        let qRaw = qProj(x).reshaped(batch, h, dk)
        let kRaw = kProj(x).reshaped(batch, h, dk)
        let q = qRaw / maximum(sqrt((qRaw * qRaw).sum(axis: -1, keepDims: true)), Float(1e-6))
        let k = kRaw / maximum(sqrt((kRaw * kRaw).sum(axis: -1, keepDims: true)), Float(1e-6))
        let v = tanh(vProj(x).reshaped(batch, h, dv))
        let mDec = mPrev * decay.expandedDimensions(axis: -1).expandedDimensions(axis: -1)
        let vPred = matmul(k.expandedDimensions(axis: -2), mDec).squeezed(axis: -2)
        let vpNorm = sqrt((vPred * vPred).sum(axis: -1))
        let vNorm = sqrt((v * v).sum(axis: -1))
        let cosSim = (v * vPred).sum(axis: -1) / (maximum(vNorm, Float(1e-6)) * maximum(vpNorm, Float(1e-6)))
        let surprise = which(vpNorm .> Float(1e-4), Float(1.0) - cosSim, MLXArray.zeros([batch, h], dtype: .float32))
        let betaMaxValues = (0 ..< h).map { $0 == h - 1 ? Float(1.0) : Float(1.8) }
        let betaMax = MLXArray(betaMaxValues).reshaped(1, h, 1)
        let hg = headGate.expandedDimensions(axis: -1)
        let beta = sigmoid(betaProj(x).reshaped(batch, h, dv)) * betaMax * hg
        let writeRaw = (maximum(sigmoid(writeProj(x).reshaped(batch, h, dv)) - Float(0.1), Float(0.0)) / Float(0.9)) * hg
        let writeCap = maximum(Float(1.0) - abs(Float(1.0) - beta), Float(0.0))
        let write = minimum(writeRaw, writeCap)
        let kCol = k.expandedDimensions(axis: -1)
        let erase = kCol * (beta * vPred).expandedDimensions(axis: -2)
        let insert = kCol * (write * v).expandedDimensions(axis: -2)
        let mNext = mDec - erase + insert
        let outGate = sigmoid(outGateProj(x).reshaped(batch, h, dv))
        let readout = outGate * matmul(q.expandedDimensions(axis: -2), mNext).squeezed(axis: -2)
        return AssociativeOutput(mNextFlat: mNext.reshaped(batch, h, mSize), readout: readout, surpriseNorm: surprise)
    }

    func updateRegisters(
        x: MLXArray,
        prev: MLXArray,
        decay: MLXArray,
        headGate: MLXArray
    ) -> RegisterOutput {
        let batch = x.dim(0)
        let h = configuration.stateHeads
        let reg = configuration.registerSlots
        let mSize = configuration.assocMatrixSize
        let r1End = mSize + reg
        let r2End = r1End + reg
        let r1Prev = prev[0..., 0..., mSize ..< r1End]
        let r2Prev = prev[0..., 0..., r1End ..< r2End]
        let dec = decay.expandedDimensions(axis: -1)
        let hg = headGate.expandedDimensions(axis: -1)
        let r1Dec = r1Prev * dec
        let rw = (maximum(sigmoid(regWriteGate(x).reshaped(batch, h, reg)) - Float(0.1), Float(0.0)) / Float(0.9)) * hg
        let r1Next = maximum(r1Dec, rw)
        let r2Dec = r2Prev * dec
        let r2e = (maximum(sigmoid(reg2EventGate(x).reshaped(batch, h, reg)) - Float(0.1), Float(0.0)) / Float(0.9)) * hg
        let priorW = sigmoid(reg2PriorWeight.asType(.float32)).expandedDimensions(axis: 0)
        let r1Prior = (r1Dec.expandedDimensions(axis: -1) * priorW).max(axis: 2)
        let r2Next = maximum(r2Dec, r2e * r1Prior)
        return RegisterOutput(r1Next: r1Next, r2Next: r2Next)
    }

    func fuseAndScore(
        x: MLXArray,
        preLogit: MLXArray,
        assoc: AssociativeOutput,
        regs: RegisterOutput,
        nextState: MLXArray
    ) -> AldersonStepOutputs {
        let batch = x.dim(0)
        let mFlat = mdynScale.asType(.float32) * assoc.readout.reshaped(batch, -1)
        let rFlat = concatenated([regs.r1Next, regs.r2Next], axis: -1).reshaped(batch, -1)
        let fuseIn = concatenated([x, mFlat, rFlat, assoc.surpriseNorm], axis: -1)
        let h2 = fuse(fuseIn)
        let evRefine = eventRefineHead(h2).squeezed(axis: -1)
        let eventLogit = preLogit + Float(0.35) * evRefine
        let cGate = sigmoid(chainGateHead(h2).squeezed(axis: -1))
        let cDelta = sigmoid(chainDeltaHead(h2).squeezed(axis: -1))
        let entityLogit = preLogit + Float(8.0) * cGate * cDelta
        let stageLogits = stageHead(h2)
        return AldersonStepOutputs(
            eventLogit: eventLogit,
            entityLogit: entityLogit,
            stageLogits: stageLogits,
            surpriseNorm: assoc.surpriseNorm,
            nextState: nextState)
    }
}
