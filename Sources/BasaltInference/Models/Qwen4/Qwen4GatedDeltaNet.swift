import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class Qwen4GDNCache: KVCache, Qwen4PLEHistoryCache {
    public static let maximumRewind = 16

    fileprivate struct Checkpoint {
        let slots: [MLXArray?]
        let offset: Int
        let engramHostHistory: [Int64]?
    }

    private var slots: [MLXArray?] = [nil, nil, nil, nil]
    private var checkpoints: [Checkpoint] = []
    package var engramHostHistory: [Int64]? = nil
    package var pleHistory = Qwen4PLETokenHistory()
    package var suppressMultiStepCheckpoints = false
    package var verifyWindow: Qwen4GDNVerifyWindow?
    package var loopPhaseTracker: LoopThinkingPhaseTracker? = nil
    public var offset: Int = 0
    public var maxSize: Int? { nil }

    public init() {}

    public var isTrimmable: Bool { false }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        (keys, values)
    }

    public func isTrimmable(after positions: Int) -> Bool {
        positions >= 0 && positions <= Self.maximumRewind
    }

    public subscript(_ index: Int) -> MLXArray? {
        get { slots[index] }
        set {
            slots[index] = newValue
            if index == 3 { engramHostHistory = nil }
        }
    }

    package func setEngramSlot(_ encoded: MLXArray, hostHistory: [Int64]) {
        slots[3] = encoded
        engramHostHistory = hostHistory
    }

    public func advance(_ steps: Int) {
        offset += steps
    }

    public var hasCheckpoints: Bool { !checkpoints.isEmpty }

    public func resetCheckpoints(savingCurrent: Bool) {
        verifyWindow = nil
        checkpoints.removeAll(keepingCapacity: true)
        if savingCurrent {
            checkpoints.append(Checkpoint(slots: slots, offset: offset, engramHostHistory: engramHostHistory))
        }
    }

    public func pushCheckpoint() {
        verifyWindow = nil
        checkpoints.append(Checkpoint(slots: slots, offset: offset, engramHostHistory: engramHostHistory))
        let limit = Self.maximumRewind + 1
        if checkpoints.count > limit {
            checkpoints.removeFirst(checkpoints.count - limit)
        }
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        if let trimmed = trimVerifyWindow(n) { return trimmed }
        guard n > 0, checkpoints.count > n else { return 0 }
        checkpoints.removeLast(n)
        guard let restored = checkpoints.last else { return 0 }
        slots = restored.slots
        offset = restored.offset
        engramHostHistory = restored.engramHostHistory
        pleHistory.trim(n)
        loopPhaseTracker?.rewind(to: offset)
        return n
    }

    public func innerState() -> [MLXArray] {
        slots.compactMap { $0 }
    }

    public var state: [MLXArray] {
        get { slots.compactMap { $0 } }
        set {
            slots = [nil, nil, nil, nil]
            for index in 0 ..< min(4, newValue.count) {
                slots[index] = newValue[index]
            }
            engramHostHistory = nil
            checkpoints.removeAll()
        }
    }

    public var metaState: [String] {
        get { [String(offset)] + (pleHistory.encodedMeta().map { [$0] } ?? []) }
        set {
            if let first = newValue.first, let parsed = Int(first) {
                offset = parsed
            }
            pleHistory.decodeMeta(from: newValue)
        }
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        .none
    }

    package struct DecodeSnapshot {
        let slots: [MLXArray?]
        let offset: Int
        fileprivate let checkpoints: [Checkpoint]
        let pleHistory: Qwen4PLETokenHistory
        let engramHostHistory: [Int64]?
    }

    package func takeDecodeSnapshot() -> DecodeSnapshot {
        DecodeSnapshot(
            slots: slots, offset: offset, checkpoints: checkpoints,
            pleHistory: pleHistory, engramHostHistory: engramHostHistory
        )
    }

    package func restoreDecodeSnapshot(_ snapshot: DecodeSnapshot) {
        slots = snapshot.slots
        offset = snapshot.offset
        checkpoints = snapshot.checkpoints
        pleHistory = snapshot.pleHistory
        engramHostHistory = snapshot.engramHostHistory
    }

    public func copy() -> any KVCache {
        let copied = Qwen4GDNCache()
        copied.slots = slots.map { $0?[.ellipsis] }
        copied.offset = offset
        copied.engramHostHistory = engramHostHistory
        copied.pleHistory = pleHistory
        copied.verifyWindow = verifyWindow
        copied.loopPhaseTracker = loopPhaseTracker
        return copied
    }
}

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
        cache: (any KVCache)? = nil,
        mask: MLXArray? = nil,
        useKernel: Bool? = nil,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let steps = x.dim(1)
        if let gdnCache = cache as? Qwen4GDNCache,
           !gdnCache.suppressMultiStepCheckpoints,
           steps > 1,
           steps <= Qwen4GDNCache.maximumRewind,
           gdnCache.offset > 0
        {
            if mask == nil,
               let fused = forwardVerifyWindow(x, gdnCache: gdnCache, useKernel: useKernel, layerIdx: layerIdx, probe: probe)
            {
                return fused
            }
            return forwardVerifyLoopFallback(x, gdnCache: gdnCache, useKernel: useKernel, layerIdx: layerIdx, probe: probe)
        }
        if let gdnCache = cache as? Qwen4GDNCache {
            if steps == 1 {
                if !gdnCache.hasCheckpoints {
                    gdnCache.resetCheckpoints(savingCurrent: true)
                }
            } else {
                gdnCache.resetCheckpoints(savingCurrent: false)
            }
        }
        let out = forwardStep(x, cache: cache, mask: mask, useKernel: useKernel, layerIdx: layerIdx, probe: probe)
        if let gdnCache = cache as? Qwen4GDNCache, steps == 1 {
            gdnCache.pushCheckpoint()
        }
        return out
    }

    package func forwardStep(
        _ x: MLXArray,
        cache: (any KVCache)?,
        mask: MLXArray?,
        useKernel: Bool?,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let (b, s) = (x.dim(0), x.dim(1))
        let arraysCache = cache as? ArraysCache
        let gdnCache = cache as? Qwen4GDNCache
        let effectiveMask = mask ?? arraysCache?.makeMask(N: s)
        let allowKernel = (useKernel ?? !training) && Device.defaultDevice() == .gpu
        if s == 1, effectiveMask == nil, allowKernel,
           let batchCache = cache as? BatchQwen4GDNCache,
           let batched = forwardBatchedStep(x, batchCache: batchCache) {
            return finishOutput(batched, batch: b, steps: s, layerIdx: layerIdx, probe: probe)
        }
        if s > 1, effectiveMask == nil, allowKernel,
           let fusedPrefill = forwardPrefillFused(x, gdnCache: gdnCache, arraysCache: arraysCache) {
            return finishOutput(fusedPrefill, batch: b, steps: s, layerIdx: layerIdx, probe: probe)
        }
        return forwardStepStandard(
            x, cache: cache, effectiveMask: effectiveMask, allowKernel: allowKernel,
            layerIdx: layerIdx, probe: probe
        )
    }

    package func runGDNRecurrence(
        _ inputs: Qwen4GDNChunkedInputs,
        mask: MLXArray?,
        allowKernel: Bool,
        steps: Int
    ) -> (MLXArray, MLXArray) {
        if steps > 1, mask == nil, allowKernel,
           let chunked = Qwen4GDNUzuKernels.chunkedPrefill(inputs)
        {
            return chunked
        }
        return gatedDeltaUpdate(
            q: inputs.q, k: inputs.k, v: inputs.v, a: inputs.a, b: inputs.b,
            aLog: inputs.aLog, dtBias: inputs.dtBias, state: inputs.state,
            mask: mask, useKernel: allowKernel
        )
    }

    package func projectInputs(
        _ x: MLXArray,
        batch b: Int,
        steps s: Int
    ) -> (qkv: MLXArray, z: MLXArray, a: MLXArray, b: MLXArray) {
        if !training, s == 1, b == 1,
           let qkvM = inProjQKV as? MACaQQuantizedLinear,
           let zM = inProjZ as? MACaQQuantizedLinear,
           Self.isStandardMACaQ(qkvM), Self.isStandardMACaQ(zM),
           type(of: inProjA) == Linear.self, type(of: inProjB) == Linear.self,
           inProjA.bias == nil, inProjB.bias == nil,
           let pre = Qwen4TierB2Kernels.gdnPreWHTAB(Qwen4GDNPreInputs(
               x: x, preQKV: qkvM.preScale, preZ: zM.preScale,
               weightA: inProjA.weight, weightB: inProjB.weight
           ))
        {
            let qkv = MLX.quantizedMM(
                pre.rotQKV, qkvM.weight, scales: qkvM.scales, biases: qkvM.biases,
                transpose: true, groupSize: qkvM.groupSize, bits: qkvM.bits, mode: qkvM.mode
            )
            let z = MLX.quantizedMM(
                pre.rotZ, zM.weight, scales: zM.scales, biases: zM.biases,
                transpose: true, groupSize: zM.groupSize, bits: zM.bits, mode: zM.mode
            ).reshaped(b, s, numVHeads, headVDim)
            return (qkv, z, pre.a, pre.b)
        }
        return (inProjQKV(x), inProjZ(x).reshaped(b, s, numVHeads, headVDim), inProjA(x), inProjB(x))
    }

    private static func isStandardMACaQ(_ layer: MACaQQuantizedLinear) -> Bool {
        layer.hadamardBlock == 64 && layer.mode == .affine && layer.bias == nil
            && layer.rowScale == nil && layer.levels == nil && layer.codebook == nil
            && layer.activationMode == .fp16 && layer.biases != nil
    }
}

extension Qwen4GatedDeltaNet {
    package func computeConvAndQKV(
        qkv: MLXArray,
        convState: MLXArray?,
        batch b: Int,
        seqLen s: Int,
        dtype: DType
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray, nextState: MLXArray) {
        if !training, b == 1, s == 1, conv1d.bias == nil, conv1d.groups == convDim,
           conv1d.padding == 0, conv1d.stride == 1, conv1d.dilation == 1,
           let fused = Qwen4FusedOps.gdnConvL2NormStepGPU(
               prior: convState,
               qkv: qkv,
               weight: conv1d.weight,
               spec: Qwen4FusedOps.GDNConvNormSpec(
                   numKHeads: numKHeads, headKDim: headKDim,
                   numVHeads: numVHeads, headVDim: headVDim, kernelSize: convKernelSize
               )
           )
        {
            return fused
        }
        let (convOut, newConvState) = applyConv(qkv: qkv, convState: convState, batch: b, dtype: dtype)
        let parts = MLX.split(convOut, indices: [keyDim, 2 * keyDim], axis: -1)
        let qRaw = parts[0].reshaped(b, s, numKHeads, headKDim)
        let kRaw = parts[1].reshaped(b, s, numKHeads, headKDim)
        let v = parts[2].reshaped(b, s, numVHeads, headVDim)
        if usesCaleRounding(dtype) {
            let q = Self.l2Norm(qRaw).asType(dtype) * (1 / Float(headKDim).squareRoot())
            return (q, Self.l2Norm(kRaw).asType(dtype), v, newConvState)
        }
        let qScale = pow(Float(headKDim), -0.5)
        let qNorm = Qwen4FusedOps.l2NormScaledGPU(qRaw, scale: qScale, outDType: dtype)
            ?? (Self.l2Norm(qRaw) * qScale).asType(dtype)
        let kNorm = Qwen4FusedOps.l2NormScaledGPU(kRaw, scale: 1.0, outDType: dtype)
            ?? Self.l2Norm(kRaw).asType(dtype)
        return (qNorm, kNorm, v, newConvState)
    }

    private func usesCaleRounding(_ dtype: DType) -> Bool {
        dtype == .bfloat16 && inProjZ is CaleFactorizedLinear && Device.defaultDevice() == .cpu
    }

    private func activatedConv(_ input: MLXArray) -> MLXArray {
        if usesCaleRounding(input.dtype) {
            return CaleRawWeights.activateDepthwise(input, weight: conv1d.weight)
        }
        return silu(conv1d(input))
    }

    private func applyConv(
        qkv: MLXArray,
        convState: MLXArray?,
        batch: Int,
        dtype: DType
    ) -> (out: MLXArray, nextState: MLXArray) {
        let stateLen = max(0, convKernelSize - 1)
        guard stateLen > 0 else {
            let out = activatedConv(qkv)
            return (out, MLXArray.zeros([batch, 0, convDim], dtype: dtype))
        }
        if !training, qkv.dim(1) == 1, conv1d.bias == nil, conv1d.groups == convDim,
           conv1d.padding == 0, conv1d.stride == 1, conv1d.dilation == 1,
           let step = Qwen4FusedOps.depthwiseConv1dStepGPU(
               prior: convState, stepInput: qkv, weight: conv1d.weight,
               kernelSize: convKernelSize, dilation: 1, applySilu: true
           ) {
            return (step.out, step.nextState)
        }
        let prior = convState ?? MLXArray.zeros([batch, stateLen, convDim], dtype: dtype)
        let combined = concatenated([prior, qkv], axis: 1)
        let nextState = contiguous(combined[0..., (combined.dim(1) - stateLen)..., 0...])
        let out = activatedConv(combined)
        return (out, nextState)
    }

    private static func l2Norm(_ x: MLXArray) -> MLXArray {
        let fp = x.asType(.float32)
        return fp * rsqrt((fp * fp).sum(axis: -1, keepDims: true) + 1e-6)
    }
}

extension Qwen4GatedDeltaNet {
    package var gdnGeometry: Qwen4GDNGeometry {
        Qwen4GDNGeometry(
            numKHeads: numKHeads,
            numVHeads: numVHeads,
            headKDim: headKDim,
            headVDim: headVDim,
            convKernelSize: convKernelSize
        )
    }

    package func tryFusedDecodeStep(
        qkv: MLXArray,
        z: MLXArray,
        a: MLXArray,
        b: MLXArray,
        gdnCache: Qwen4GDNCache?,
        arraysCache: ArraysCache?
    ) -> MLXArray? {
        guard conv1d.bias == nil,
              conv1d.groups == convDim,
              conv1d.padding == 0,
              conv1d.stride == 1,
              conv1d.dilation == 1
        else { return nil }
        let inputs = Qwen4GDNDecodeInputs(
            qkv: qkv,
            z: z,
            a: a,
            b: b,
            convWeight: conv1d.weight,
            aLog: aLog,
            dtBias: dtBias,
            normWeight: norm.weight,
            priorConv: gdnCache?[0] ?? arraysCache?[0],
            recState: gdnCache?[1] ?? arraysCache?[1],
            eps: norm.eps,
            useSigmoid: norm.useSigmoid
        )
        guard let result = Qwen4GDNMetalKernel.step(inputs, geometry: gdnGeometry) else {
            return nil
        }
        storeCacheState(
            convState: result.nextConvState,
            recState: result.nextRecState,
            steps: 1,
            gdnCache: gdnCache,
            arraysCache: arraysCache
        )
        return result.gated
    }

    package func storeCacheState(
        convState: MLXArray,
        recState: MLXArray,
        steps: Int,
        gdnCache: Qwen4GDNCache?,
        arraysCache: ArraysCache?
    ) {
        if let gdnCache {
            gdnCache[0] = convState
            gdnCache[1] = recState
            gdnCache.advance(steps)
        } else if let arraysCache {
            arraysCache[0] = convState
            arraysCache[1] = recState
            arraysCache.offset += steps
            arraysCache.advance(steps)
        }
    }

    package func compiledSingleTokenStep(
        _ x: MLXArray,
        convState: MLXArray,
        recState: MLXArray
    ) -> (out: MLXArray, nextConv: MLXArray, nextRec: MLXArray)? {
        guard !training, x.ndim == 3, x.dim(0) == 1, x.dim(1) == 1,
              conv1d.bias == nil, conv1d.groups == convDim,
              conv1d.padding == 0, conv1d.stride == 1, conv1d.dilation == 1
        else { return nil }
        let (qkv, z, aIn, betaIn) = projectInputs(x, batch: 1, steps: 1)
        let inputs = Qwen4GDNDecodeInputs(
            qkv: qkv, z: z, a: aIn, b: betaIn,
            convWeight: conv1d.weight, aLog: aLog, dtBias: dtBias, normWeight: norm.weight,
            priorConv: convState, recState: recState, eps: norm.eps, useSigmoid: norm.useSigmoid
        )
        guard let result = Qwen4GDNMetalKernel.step(inputs, geometry: gdnGeometry) else {
            return nil
        }
        return (outProj(result.gated.reshaped(1, 1, valueDim)), result.nextConvState, result.nextRecState)
    }

    package func finishOutput(
        _ gated: MLXArray,
        batch: Int,
        steps: Int,
        layerIdx: Int,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        var finalGated = gated
        if let probe {
            let perHead = Qwen4ForwardProbe.applyHeadMask(
                finalGated.transposed(0, 2, 1, 3),
                layerIdx: layerIdx,
                probe: probe
            )
            finalGated = perHead.transposed(0, 2, 1, 3)
        }
        return outProj(finalGated.reshaped(batch, steps, valueDim))
    }

    package func treeVerifyForward(
        _ x: MLXArray,
        parents: MLXArray,
        trieStart: MLXArray,
        trieEnd: MLXArray,
        cache: (any KVCache)?
    ) -> (output: MLXArray, verify: Qwen4GDNTreeVerifyResult, qkv: MLXArray)? {
        guard !training, conv1d.bias == nil, conv1d.groups == convDim,
              conv1d.padding == 0, conv1d.stride == 1, conv1d.dilation == 1
        else { return nil }
        let (b, s) = (x.dim(0), x.dim(1))
        let (qkv, z, aIn, betaIn) = projectInputs(x, batch: b, steps: s)
        let arraysCache = cache as? ArraysCache
        let gdnCache = cache as? Qwen4GDNCache
        let inputs = Qwen4GDNTreeVerifyInputs(
            qkv: qkv, z: z, a: aIn, b: betaIn, convWeight: conv1d.weight,
            aLog: aLog, dtBias: dtBias, normWeight: norm.weight,
            priorConv: gdnCache?[0] ?? arraysCache?[0], recState: gdnCache?[1] ?? arraysCache?[1],
            parents: parents, trieStart: trieStart, trieEnd: trieEnd,
            eps: norm.eps, useSigmoid: norm.useSigmoid
        )
        guard let res = Qwen4GDNUzuKernels.treeVerify(inputs, geometry: gdnGeometry) else { return nil }
        return (outProj(res.gated.reshaped(b, s, valueDim)), res, qkv)
    }

    package func commitTreeVerify(
        _ verify: Qwen4GDNTreeVerifyResult,
        qkv: MLXArray,
        acceptedIndices: MLXArray,
        cache: (any KVCache)?
    ) -> Bool {
        let arraysCache = cache as? ArraysCache
        let gdnCache = cache as? Qwen4GDNCache
        let inputs = Qwen4GDNStateAdvanceInputs(
            k: verify.k, v: verify.v, logDecay: verify.logDecay, beta: verify.beta,
            acceptedIndices: acceptedIndices, recState: gdnCache?[1] ?? arraysCache?[1],
            qkv: qkv, convState: gdnCache?[0] ?? arraysCache?[0], convKernelSize: convKernelSize
        )
        guard let adv = Qwen4GDNUzuKernels.stateAdvance(inputs) else { return false }
        storeCacheState(
            convState: adv.nextConvState, recState: adv.nextRecState,
            steps: acceptedIndices.size, gdnCache: gdnCache, arraysCache: arraysCache
        )
        return true
    }
}
