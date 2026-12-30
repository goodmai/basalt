import Foundation
import MLX
import MLXLMCommon
import MLXNN

public final class Qwen4QSACache: KVCache, Qwen4PLEHistoryCache {
    public static let maximumRewind = 16

    fileprivate struct Checkpoint {
        let offset: Int
        let compressedKeys: MLXArray?
        let tailKeys: MLXArray?
        let tailCos: MLXArray?
        let tailSin: MLXArray?
    }

    public let compressRatio: Int
    public let kvQuantMode: Qwen4QSAKVQuantMode
    public var offset: Int = 0
    public var maxSize: Int? { nil }
    private var kv: KVCacheSimple
    package var quantKV: Qwen4QuantizedKVStorage?
    package(set) public var compressedKeys: MLXArray?
    package(set) public var tailKeys: MLXArray?
    package(set) public var tailCos: MLXArray?
    package(set) public var tailSin: MLXArray?
    private var checkpoints: [Checkpoint] = []
    package var pleHistory = Qwen4PLETokenHistory()
    package var loopPhaseTracker: LoopThinkingPhaseTracker? = nil

    public init(compressRatio: Int = 16, kvQuantMode: Qwen4QSAKVQuantMode = .fp16) {
        self.compressRatio = max(1, compressRatio)
        self.kvQuantMode = kvQuantMode
        self.kv = KVCacheSimple()
    }

    public func innerState() -> [MLXArray] {
        (quantKV?.innerState() ?? kv.innerState()) + [compressedKeys, tailKeys, tailCos, tailSin].compactMap { $0 }
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        if kvQuantMode != .fp16, updateQuantized(keys: keys, values: values) {
            return (keys, values)
        }
        let pair = kv.update(keys: keys, values: values)
        self.offset = kv.offset
        return pair
    }

    public var isTrimmable: Bool { false }

    public func isTrimmable(after positions: Int) -> Bool {
        positions >= 0 && positions <= Self.maximumRewind
    }

    func prepareStepCheckpoints(tokenCount: Int, pastOffset: Int) {
        if tokenCount == 1 {
            if checkpoints.isEmpty {
                resetCheckpoints(savingCurrent: true)
            }
            return
        }
        let recordStep = tokenCount <= Self.maximumRewind && pastOffset > 0
        resetCheckpoints(savingCurrent: recordStep)
    }

    func resetCheckpoints(savingCurrent: Bool) {
        checkpoints.removeAll(keepingCapacity: true)
        if savingCurrent {
            checkpoints.append(Checkpoint(
                offset: offset,
                compressedKeys: compressedKeys,
                tailKeys: tailKeys,
                tailCos: tailCos,
                tailSin: tailSin
            ))
        }
    }

    func pushCheckpoint(at stepOffset: Int? = nil) {
        checkpoints.append(Checkpoint(
            offset: stepOffset ?? offset,
            compressedKeys: compressedKeys,
            tailKeys: tailKeys,
            tailCos: tailCos,
            tailSin: tailSin
        ))
        let limit = Self.maximumRewind + 1
        if checkpoints.count > limit {
            checkpoints.removeFirst(checkpoints.count - limit)
        }
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        guard n > 0, checkpoints.count > n else { return 0 }
        let trimmed = kvQuantMode != .fp16 ? (quantKV?.trim(n) ?? 0) : kv.trim(n)
        guard trimmed == n else { return 0 }
        checkpoints.removeLast(n)
        guard let restored = checkpoints.last else { return 0 }
        offset = restored.offset
        compressedKeys = restored.compressedKeys
        tailKeys = restored.tailKeys
        tailCos = restored.tailCos
        tailSin = restored.tailSin
        pleHistory.trim(trimmed)
        loopPhaseTracker?.rewind(to: offset)
        return trimmed
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        kv.makeMask(n: n, windowSize: windowSize, returnArray: returnArray)
    }

    package struct DecodeSnapshot {
        let offset: Int
        let kvOffset: Int
        let compressedKeys: MLXArray?
        let tailKeys: MLXArray?
        let tailCos: MLXArray?
        let tailSin: MLXArray?
        fileprivate let checkpoints: [Checkpoint]
        let pleHistory: Qwen4PLETokenHistory
    }

    package func takeDecodeSnapshot() -> DecodeSnapshot {
        DecodeSnapshot(
            offset: offset, kvOffset: kvQuantMode != .fp16 ? offset : kv.offset,
            compressedKeys: compressedKeys, tailKeys: tailKeys, tailCos: tailCos, tailSin: tailSin,
            checkpoints: checkpoints, pleHistory: pleHistory
        )
    }

    package func restoreDecodeSnapshot(_ snapshot: DecodeSnapshot) {
        let curKVOffset = kvQuantMode != .fp16 ? (quantKV?.length ?? offset) : kv.offset
        let delta = curKVOffset - snapshot.kvOffset
        if delta > 0 { _ = kvQuantMode != .fp16 ? (quantKV?.trim(delta) ?? 0) : kv.trim(delta) }
        offset = snapshot.offset
        compressedKeys = snapshot.compressedKeys
        tailKeys = snapshot.tailKeys
        tailCos = snapshot.tailCos
        tailSin = snapshot.tailSin
        checkpoints = snapshot.checkpoints
        pleHistory = snapshot.pleHistory
    }

    public func copy() -> any KVCache {
        let cloned = Qwen4QSACache(compressRatio: compressRatio, kvQuantMode: kvQuantMode)
        copyStorage(into: cloned, kv: kv, clonedKV: cloned.kv)
        cloned.loopPhaseTracker = loopPhaseTracker
        return cloned
    }

    public var state: [MLXArray] {
        get {
            kv.state + [compressedKeys, tailKeys, tailCos, tailSin].compactMap { $0 }
        }
        set {
            guard newValue.count >= 2 else {
                kv = KVCacheSimple()
                offset = 0
                (compressedKeys, tailKeys, tailCos, tailSin) = (nil, nil, nil, nil)
                return
            }
            kv.state = [newValue[0], newValue[1]]
            offset = kv.offset
            let tailCount = newValue.count - 2
            compressedKeys = (tailCount == 1 || tailCount == 4) ? newValue[2] : nil
            let tailStart = (tailCount == 4) ? 3 : 2
            if tailCount >= 3 {
                tailKeys = newValue[tailStart]
                tailCos = newValue[tailStart + 1]
                tailSin = newValue[tailStart + 2]
            } else {
                (tailKeys, tailCos, tailSin) = (nil, nil, nil)
            }
            checkpoints.removeAll()
        }
    }

    public var metaState: [String] {
        get {
            ["\(offset)", "\(compressRatio)", compressedKeys != nil ? "1" : "0", tailKeys != nil ? "1" : "0"]
                + (pleHistory.encodedMeta().map { [$0] } ?? [])
        }
        set {
            if newValue.count >= 2, let ratio = Int(newValue[1]), ratio != compressRatio {
                assertionFailure("Mismatched Qwen4QSACache compressRatio in metaState")
            }
            pleHistory.decodeMeta(from: newValue)
        }
    }

    func appendIndexerStates(
        keys: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        compressBlock: (MLXArray, MLXArray, MLXArray) -> MLXArray
    ) -> MLXArray? {
        if let baseCheckpoint = checkpoints.last, !checkpoints.isEmpty {
            let steps = keys.dim(1)
            for idx in 0 ..< steps {
                let kSlice = keys[0..., idx ..< (idx + 1), 0...]
                let cSlice = cos[0..., idx ..< (idx + 1), 0...]
                let sSlice = sin[0..., idx ..< (idx + 1), 0...]
                _ = appendIndexerChunk(keys: kSlice, cos: cSlice, sin: sSlice, compressBlock: compressBlock)
                pushCheckpoint(at: baseCheckpoint.offset + idx + 1)
            }
            return compressedKeys
        }
        return appendIndexerChunk(keys: keys, cos: cos, sin: sin, compressBlock: compressBlock)
    }
}

extension Qwen4QSACache {
    private func appendIndexerChunk(
        keys: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        compressBlock: (MLXArray, MLXArray, MLXArray) -> MLXArray
    ) -> MLXArray? {
        let (allK, allCos, allSin) = Self.mergeTail(
            tail: (tailKeys, tailCos, tailSin),
            incoming: (keys, cos, sin)
        )
        let total = allK.dim(1)
        let newGroups = total / compressRatio
        let completeCount = newGroups * compressRatio
        if newGroups > 0 {
            let blocksK = allK[0..., ..<completeCount, 0...]
                .reshaped(allK.dim(0), newGroups, compressRatio, allK.dim(2))
            let blocksCos = allCos[0..., ..<completeCount, 0...]
                .reshaped(allCos.dim(0), newGroups, compressRatio, allCos.dim(2))[0..., 0..., 0, 0...]
            let blocksSin = allSin[0..., ..<completeCount, 0...]
                .reshaped(allSin.dim(0), newGroups, compressRatio, allSin.dim(2))[0..., 0..., 0, 0...]
            let compressed = compressBlock(blocksK, blocksCos, blocksSin)
            compressedKeys = compressedKeys.map { concatenated([$0, compressed], axis: 1) } ?? compressed
        }
        if total > completeCount {
            tailKeys = contiguous(allK[0..., completeCount..., 0...])
            tailCos = contiguous(allCos[0..., completeCount..., 0...])
            tailSin = contiguous(allSin[0..., completeCount..., 0...])
        } else {
            (tailKeys, tailCos, tailSin) = (nil, nil, nil)
        }
        return compressedKeys
    }

    private static func mergeTail(
        tail: (MLXArray?, MLXArray?, MLXArray?),
        incoming: (MLXArray, MLXArray, MLXArray)
    ) -> (MLXArray, MLXArray, MLXArray) {
        let b = incoming.0.dim(0)
        let cosExpanded = incoming.1.dim(0) == b ? incoming.1 : broadcast(incoming.1, to: [b, incoming.1.dim(1), incoming.1.dim(2)])
        let sinExpanded = incoming.2.dim(0) == b ? incoming.2 : broadcast(incoming.2, to: [b, incoming.2.dim(1), incoming.2.dim(2)])
        guard let tk = tail.0, let tc = tail.1, let ts = tail.2 else {
            return (incoming.0, cosExpanded, sinExpanded)
        }
        return (
            concatenated([tk, incoming.0], axis: 1),
            concatenated([tc, cosExpanded], axis: 1),
            concatenated([ts, sinExpanded], axis: 1)
        )
    }
}

package final class Qwen4QSAIndexer: Module {
    let nHeads: Int
    let kvHeads: Int
    let headDim: Int
    let tokenBudget: Int
    let compressRatio: Int

    @ModuleInfo(key: "index_qk_proj") var indexQKProj: Linear
    @ModuleInfo(key: "q_layernorm") var qLayerNorm: Qwen4RMSNorm
    @ModuleInfo(key: "k_layernorm") var kLayerNorm: Qwen4RMSNorm

    package init(_ config: Qwen4Configuration) {
        self.nHeads = config.indexerNHeads
        self.kvHeads = config.indexerKVHeads
        self.headDim = config.indexerHeadDim
        self.tokenBudget = config.indexerBudget
        self.compressRatio = config.indexerCompressRatio
        self._indexQKProj.wrappedValue = Linear(
            config.hiddenSize,
            (nHeads + kvHeads) * headDim,
            bias: false
        )
        self._qLayerNorm.wrappedValue = Qwen4RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        self._kLayerNorm.wrappedValue = Qwen4RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        super.init()
    }

    package func projectQK(_ hiddenStates: MLXArray, preRotated: MLXArray? = nil) -> MLXArray {
        if let preRotated, let idxM = indexQKProj as? MACaQQuantizedLinear {
            return MLX.quantizedMM(
                preRotated, idxM.weight, scales: idxM.scales, biases: idxM.biases,
                transpose: true, groupSize: idxM.groupSize, bits: idxM.bits, mode: idxM.mode
            )
        }
        return indexQKProj(hiddenStates)
    }

    package func selectMask(
        hiddenStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        pastOffset: Int,
        kvLength: Int,
        cache: Qwen4QSACache?
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        selectMask(qk: indexQKProj(hiddenStates), cos: cos, sin: sin, pastOffset: pastOffset, kvLength: kvLength, cache: cache)
    }

    package func selectMask(
        qk: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        pastOffset: Int,
        kvLength: Int,
        cache: Qwen4QSACache?
    ) -> MLXFast.ScaledDotProductAttentionMaskMode {
        let b = qk.dim(0)
        let s = qk.dim(1)
        let qDim = nHeads * headDim
        let kRaw = qk[0..., 0..., qDim...]
        let compressed = compressedBlocks(kRaw: kRaw, cos: cos, sin: sin, batch: b, cache: cache)
        let totalPositions = pastOffset + s
        guard totalPositions > tokenBudget + compressRatio - 1, let compressed else {
            return s == 1 ? .none : .causal
        }
        let qRaw = qk[0..., 0..., ..<qDim].reshaped(b, s, nHeads, headDim)
        let qRot = Qwen4RotaryEmbedding.apply(to: qLayerNorm(qRaw), cos: cos, sin: sin, unsqueezeAxis: 2)
        let boolMask = sparseMask(
            queries: qRot,
            compressedKeys: compressed,
            pastOffset: pastOffset,
            kvLength: kvLength
        )
        return .array(boolMask)
    }

    package func compressedBlocks(
        kRaw: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        batch: Int,
        cache: Qwen4QSACache?
    ) -> MLXArray? {
        if let cache {
            return cache.appendIndexerStates(keys: kRaw, cos: cos, sin: sin) { blocks, gCos, gSin in
                compressGroupTensor(blocks, groupCos: gCos, groupSin: gSin)
            }
        }
        let complete = (kRaw.dim(1) / compressRatio) * compressRatio
        guard complete > 0 else { return nil }
        let g = complete / compressRatio
        let blocks = kRaw[0..., ..<complete, 0...].reshaped(batch, g, compressRatio, headDim)
        let cosExp = cos.dim(0) == batch ? cos : broadcast(cos, to: [batch, cos.dim(1), cos.dim(2)])
        let sinExp = sin.dim(0) == batch ? sin : broadcast(sin, to: [batch, sin.dim(1), sin.dim(2)])
        let gCos = cosExp[0..., ..<complete, 0...].reshaped(batch, g, compressRatio, cos.dim(2))[0..., 0..., 0, 0...]
        let gSin = sinExp[0..., ..<complete, 0...].reshaped(batch, g, compressRatio, sin.dim(2))[0..., 0..., 0, 0...]
        return compressGroupTensor(blocks, groupCos: gCos, groupSin: gSin)
    }

    package func compressGroupTensor(_ blocks: MLXArray, groupCos: MLXArray, groupSin: MLXArray) -> MLXArray {
        let pooled = blocks.asType(.float32).mean(axis: 2).asType(blocks.dtype)
        let normed = kLayerNorm(pooled)
        let rotated = Qwen4RotaryEmbedding.apply(
            to: normed.expandedDimensions(axis: 2),
            cos: groupCos,
            sin: groupSin,
            unsqueezeAxis: 2
        )
        return rotated.squeezed(axis: 2).asType(.float16)
    }

    private func sparseMask(
        queries: MLXArray,
        compressedKeys: MLXArray,
        pastOffset: Int,
        kvLength: Int
    ) -> MLXArray {
        let b = queries.dim(0)
        let s = queries.dim(1)
        let gTotal = compressedKeys.dim(1)
        let scale = 1.0 / Float(headDim).squareRoot()
        let rawScores = matmul(
            queries.asType(.float32),
            compressedKeys.asType(.float32).swappedAxes(-1, -2).expandedDimensions(axis: 1)
        )
        let scores = maximum(rawScores, 0).sum(axis: -2) * scale

        let linds = MLXArray(Int32(pastOffset) ..< Int32(pastOffset + s)).reshaped(1, s, 1)
        let queryCounts = linds + 1
        let completeGroups = MLX.floorDivide(queryCounts, Int32(compressRatio))
        let groupIds = MLXArray(Int32(0) ..< Int32(gTotal)).reshaped(1, 1, gTotal)
        let validGroups = broadcast(groupIds .< completeGroups, to: [b, s, gTotal])
        let maskedScores = MLX.where(validGroups, scores, MLXArray(-Float.infinity))

        let groupBudget = min(max(1, tokenBudget / compressRatio), gTotal)
        let topIdx = argSort(-maskedScores, axis: -1)[0..., 0..., ..<groupBudget]
        let validSelected = takeAlong(validGroups, topIdx, axis: -1)
        let selectedGroups = putAlong(
            MLXArray.zeros([b, s, gTotal], dtype: .bool),
            topIdx,
            values: validSelected,
            axis: -1
        )
        let expandedBlocks = repeated(selectedGroups, count: compressRatio, axis: -1)
        let blockCover = gTotal * compressRatio
        let paddedBlocks: MLXArray
        if blockCover < kvLength {
            let tailPad = MLXArray.zeros([b, s, kvLength - blockCover], dtype: .bool)
            paddedBlocks = concatenated([expandedBlocks, tailPad], axis: -1)
        } else {
            paddedBlocks = expandedBlocks[0..., 0..., ..<kvLength]
        }

        let kPos = MLXArray(Int32(0) ..< Int32(kvLength)).reshaped(1, 1, kvLength)
        let tailStart = completeGroups * Int32(compressRatio)
        let tailMask = (kPos .>= tailStart) & (kPos .< queryCounts)
        return (paddedBlocks | tailMask).expandedDimensions(axis: 1)
    }
}

package final class Qwen4Attention: Module {
    let numHeads: Int
    let numKVHeads: Int
    let headDim: Int
    let scale: Float

    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: Qwen4RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: Qwen4RMSNorm
    @ModuleInfo(key: "indexer") var indexer: Qwen4QSAIndexer?

    package init(_ config: Qwen4Configuration) {
        self.numHeads = config.numAttentionHeads
        self.numKVHeads = config.numKeyValueHeads
        self.headDim = config.headDim
        self.scale = pow(Float(headDim), -0.5)

        self._qProj.wrappedValue = Linear(config.hiddenSize, numHeads * headDim * 2, bias: config.attentionBias)
        self._kProj.wrappedValue = Linear(config.hiddenSize, numKVHeads * headDim, bias: config.attentionBias)
        self._vProj.wrappedValue = Linear(config.hiddenSize, numKVHeads * headDim, bias: config.attentionBias)
        self._oProj.wrappedValue = Linear(numHeads * headDim, config.hiddenSize, bias: config.attentionBias)
        self._qNorm.wrappedValue = Qwen4RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        self._kNorm.wrappedValue = Qwen4RMSNorm(dimensions: headDim, eps: config.rmsNormEps)
        self._indexer.wrappedValue = Qwen4QSAIndexer(config)
        super.init()
    }

    package func callAsFunction(
        _ hiddenStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        cache: KVCache?,
        layerIdx: Int = 0,
        probe: (any ForwardProbe)? = nil
    ) -> MLXArray {
        let s = hiddenStates.dim(1)
        let (qRot, kRot, v, gate, preIdxRot) = projectQKV(hiddenStates, cos: cos, sin: sin)

        let pastOffset = cache?.offset ?? 0
        if let qsaCache = cache as? Qwen4QSACache {
            qsaCache.prepareStepCheckpoints(tokenCount: s, pastOffset: pastOffset)
        }
        let (keys, values) = cache?.update(keys: kRot, values: v) ?? (kRot, v)
        if !training, probe == nil,
           let sparseOut = sparseMetalForward(Qwen4QSASparseForwardInputs(
               hiddenStates: hiddenStates, qRot: qRot, keys: keys, values: values,
               gate: gate, preIdxRot: preIdxRot, cos: cos, sin: sin,
               pastOffset: pastOffset, cache: cache as? Qwen4QSACache
           ))
        {
            return oProj(sparseOut)
        }
        return denseAttentionForward(Qwen4QSADenseForwardInputs(
            hiddenStates: hiddenStates, qRot: qRot, keys: keys, values: values,
            gate: gate, preIdxRot: preIdxRot, cos: cos, sin: sin,
            pastOffset: pastOffset, cache: cache as? Qwen4QSACache, layerIdx: layerIdx, probe: probe
        ))
    }

    private func projectQKV(
        _ hiddenStates: MLXArray,
        cos: MLXArray,
        sin: MLXArray
    ) -> (q: MLXArray, k: MLXArray, v: MLXArray, gate: MLXArray, preIdxRot: MLXArray?) {
        let (b, s) = (hiddenStates.dim(0), hiddenStates.dim(1))
        let (qOut, kOut, vOut, preIdxRot): (MLXArray, MLXArray, MLXArray, MLXArray?)
        if !training, b == 1, s == 1,
           let qM = qProj as? MACaQQuantizedLinear,
           let kM = kProj as? MACaQQuantizedLinear,
           let vM = vProj as? MACaQQuantizedLinear,
           let iM = indexer?.indexQKProj as? MACaQQuantizedLinear,
           Self.isStandardMACaQ(qM), Self.isStandardMACaQ(kM), Self.isStandardMACaQ(vM), Self.isStandardMACaQ(iM),
           let rots = Qwen4TierB2Kernels.quadWHT64(
               hiddenStates, preQ: qM.preScale, preK: kM.preScale, preV: vM.preScale, preI: iM.preScale
           )
        {
            qOut = MLX.quantizedMM(rots.q, qM.weight, scales: qM.scales, biases: qM.biases, transpose: true, groupSize: qM.groupSize, bits: qM.bits, mode: qM.mode)
            kOut = MLX.quantizedMM(rots.k, kM.weight, scales: kM.scales, biases: kM.biases, transpose: true, groupSize: kM.groupSize, bits: kM.bits, mode: kM.mode)
            vOut = MLX.quantizedMM(rots.v, vM.weight, scales: vM.scales, biases: vM.biases, transpose: true, groupSize: vM.groupSize, bits: vM.bits, mode: vM.mode)
            preIdxRot = rots.i
        } else {
            (qOut, kOut, vOut, preIdxRot) = (qProj(hiddenStates), kProj(hiddenStates), vProj(hiddenStates), nil)
        }
        let qGate = qOut.reshaped(b, s, numHeads, headDim * 2)
        let qNormed = qNorm(qGate[0..., 0..., 0..., ..<headDim]).transposed(0, 2, 1, 3)
        let gate = qGate[0..., 0..., 0..., headDim...].reshaped(b, s, numHeads * headDim)
        let kNormed = kNorm(kOut.reshaped(b, s, numKVHeads, headDim)).transposed(0, 2, 1, 3)
        let v = vOut.reshaped(b, s, numKVHeads, headDim).transposed(0, 2, 1, 3)
        func rotate(_ input: MLXArray) -> MLXArray {
            if indexer == nil, cos.dtype == .float32, input.dtype == .bfloat16, Device.defaultDevice() == .cpu {
                return Qwen4RotaryEmbedding.apply(
                    to: input.asType(.float32), cos: cos, sin: sin, unsqueezeAxis: 1
                ).asType(input.dtype)
            }
            return Qwen4RotaryEmbedding.apply(to: input, cos: cos, sin: sin, unsqueezeAxis: 1)
        }
        return (rotate(qNormed), rotate(kNormed), v, gate, preIdxRot)
    }

    private static func isStandardMACaQ(_ layer: MACaQQuantizedLinear) -> Bool {
        layer.hadamardBlock == 64 && layer.mode == .affine && layer.bias == nil
            && layer.rowScale == nil && layer.levels == nil && layer.codebook == nil
            && layer.activationMode == .fp16 && layer.biases != nil
    }
}
