import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

package final class CSAHCAKVCache: KVCache {
    package let config: CSAHCAConfiguration
    package private(set) var localLatent: MLXArray?
    package private(set) var localKPe: MLXArray?
    package private(set) var coarseLatent: MLXArray?
    package private(set) var coarseKPe: MLXArray?
    package private(set) var stateMachine: CSAHCACacheState
    private var pendingRestore: CSAHCAPendingRestore?
    private var pendingMeta: [String]?

    package init(config: CSAHCAConfiguration) {
        self.config = config
        self.stateMachine = CSAHCACacheState(
            mode: config.mode, localWindow: config.localWindow, chunkSize: config.chunkSize)
    }

    package var offset: Int { stateMachine.totalTokens }
    package var maxSize: Int? { nil }
    package var isTrimmable: Bool { stateMachine.coarseChunks == 0 }
    package var memoryBytes: Int { innerState().reduce(0) { $0 + $1.nbytes } }

    package func isTrimmable(after positions: Int) -> Bool {
        positions >= 0 && stateMachine.coarseChunks == 0
    }

    package func innerState() -> [MLXArray] {
        [localLatent, localKPe, coarseLatent, coarseKPe].compactMap { $0 }
    }

    package var state: [MLXArray] {
        get { innerState() }
        set {
            if let meta = pendingMeta {
                (pendingRestore, pendingMeta) = (nil, nil)
                if let parsed = CSAHCASnapshotParser.parseSnapshot(arrays: newValue, meta: meta, config: config) {
                    apply(parsed)
                }
            } else {
                let previous = pendingRestore?.previous ?? captureSnapshot()
                pendingRestore = CSAHCAPendingRestore(previous: previous, arrays: newValue)
                if let legacy = CSAHCASnapshotParser.parseLegacy(arrays: newValue, config: config) {
                    apply(legacy)
                } else {
                    apply(previous)
                }
            }
        }
    }

    package var metaState: [String] {
        get {
            [config.mode.rawValue, String(stateMachine.totalTokens), String(stateMachine.localTokens),
             String(stateMachine.coarseChunks), localLatent != nil ? "1" : "0", localKPe != nil ? "1" : "0",
             coarseLatent != nil ? "1" : "0", coarseKPe != nil ? "1" : "0"]
        }
        set {
            if let pending = pendingRestore {
                (pendingRestore, pendingMeta) = (nil, nil)
                if let parsed = CSAHCASnapshotParser.parseSnapshot(arrays: pending.arrays, meta: newValue, config: config) {
                    apply(parsed)
                } else {
                    apply(pending.previous)
                }
            } else {
                pendingMeta = newValue
            }
        }
    }

    private func captureSnapshot() -> CSAHCASnapshot {
        CSAHCASnapshot(
            localLatent: localLatent,
            localKPe: localKPe,
            coarseLatent: coarseLatent,
            coarseKPe: coarseKPe,
            stateMachine: stateMachine
        )
    }

    private func apply(_ snapshot: CSAHCASnapshot) {
        (localLatent, localKPe, coarseLatent, coarseKPe) = (
            snapshot.localLatent, snapshot.localKPe, snapshot.coarseLatent, snapshot.coarseKPe
        )
        stateMachine = snapshot.stateMachine
    }

    package func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        (pendingRestore, pendingMeta) = (nil, nil)
        let pe: MLXArray? = values.dim(-1) > 0 ? values : nil
        let merged = appendLocal(latent: keys, kPe: pe)
        stateMachine = CSAHCACacheState.reduce(stateMachine, event: .append(tokens: keys.dim(2)))
        return (merged.latent, merged.kPe ?? values)
    }

    package func updateCompressed(
        latent: MLXArray, kPe: MLXArray?,
        compressCoarse: (MLXArray, MLXArray?, Int) -> (MLXArray, MLXArray?)
    ) {
        (pendingRestore, pendingMeta) = (nil, nil)
        let added = latent.dim(2)
        let merged = appendLocal(latent: latent, kPe: kPe)
        let prevChunks = stateMachine.coarseChunks
        let nextState = CSAHCACacheState.reduce(stateMachine, event: .append(tokens: added))
        let newChunks = nextState.coarseChunks - prevChunks
        if newChunks > 0 {
            let migrateTokens = newChunks * config.chunkSize
            let (cLatent, cPe) = compressCoarse(
                merged.latent[0..., 0..., 0 ..< migrateTokens, 0...],
                merged.kPe?[0..., 0..., 0 ..< migrateTokens, 0...],
                prevChunks * config.chunkSize)
            coarseLatent = coarseLatent.map { concatenated([$0, cLatent], axis: 2) } ?? cLatent
            if let cPe { coarseKPe = coarseKPe.map { concatenated([$0, cPe], axis: 2) } ?? cPe }
            let remaining = merged.latent.dim(2) - migrateTokens
            localLatent = remaining > 0 ? merged.latent[0..., 0..., migrateTokens..., 0...] : nil
            localKPe = remaining > 0 ? merged.kPe?[0..., 0..., migrateTokens..., 0...] : nil
        }
        stateMachine = nextState
    }

    @discardableResult
    package func trim(_ n: Int) -> Int {
        (pendingRestore, pendingMeta) = (nil, nil)
        guard n > 0, stateMachine.localTokens > 0 else { return 0 }
        let removable = min(n, stateMachine.localTokens)
        let remaining = stateMachine.localTokens - removable
        if remaining == 0 {
            localLatent = nil
            localKPe = nil
        } else {
            localLatent = localLatent?[0..., 0..., ..<remaining, 0...]
            localKPe = localKPe?[0..., 0..., ..<remaining, 0...]
        }
        stateMachine = CSAHCACacheState.reduce(stateMachine, event: .trimLocal(tokens: removable))
        return removable
    }

    package func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        n > 1 ? .causal : .none
    }

    package func copy() -> any KVCache {
        let copied = CSAHCAKVCache(config: config)
        copied.localLatent = localLatent
        copied.localKPe = localKPe
        copied.coarseLatent = coarseLatent
        copied.coarseKPe = coarseKPe
        copied.stateMachine = stateMachine
        return copied
    }

    package func phaseAlignmentDiagnostics() -> PhaseAlignmentDiagnostics? {
        let dim = config.qkRopeHeadDim > 0 ? config.qkRopeHeadDim : config.qkHeadDim
        guard dim >= 2 else { return nil }
        let diagCfg = PhaseAlignmentConfig(
            ropeHeadDim: dim,
            ropeTheta: Double(config.ropeTheta),
            chunkSize: config.chunkSize,
            boundaryOffset: stateMachine.evictedToCoarseTokens)
        return PhaseAwareKVAnalyzer.analyze(diagCfg, source: "csa_hca")
    }

    private func appendLocal(latent: MLXArray, kPe: MLXArray?) -> (latent: MLXArray, kPe: MLXArray?) {
        let mergedLatent = localLatent.map { concatenated([$0, latent], axis: 2) } ?? latent
        localLatent = mergedLatent
        let mergedPe: MLXArray?
        if let kPe {
            let next = localKPe.map { concatenated([$0, kPe], axis: 2) } ?? kPe
            localKPe = next
            mergedPe = next
        } else {
            mergedPe = localKPe
        }
        return (mergedLatent, mergedPe)
    }
}

package final class CSAHCAAttention: Module {
    package let config: CSAHCAConfiguration
    package let scale: Float
    let rope: (any RoPELayer)?

    @ModuleInfo(key: "q_proj") package var qProj: Linear
    @ModuleInfo(key: "kv_down_proj") package var kvDownProj: Linear
    @ModuleInfo(key: "kv_norm") package var kvNorm: RMSNorm?
    @ModuleInfo(key: "kv_up_proj") package var kvUpProj: Linear
    @ModuleInfo(key: "coarse_down_proj") package var coarseDownProj: Linear?
    @ModuleInfo(key: "coarse_up_proj") package var coarseUpProj: Linear?
    @ModuleInfo(key: "o_proj") package var oProj: Linear

    package init(_ config: CSAHCAConfiguration) throws(BasaltError) {
        let valid = try config.validated()
        self.config = valid
        self.scale = pow(Float(valid.qkHeadDim), -0.5)
        self._qProj.wrappedValue = Linear(valid.hiddenSize, valid.numHeads * valid.qkHeadDim, bias: false)
        self._kvDownProj.wrappedValue = Linear(valid.hiddenSize, valid.kvCompressRank + valid.qkRopeHeadDim, bias: false)
        self._kvNorm.wrappedValue = valid.useLatentNorm ? RMSNorm(dimensions: valid.kvCompressRank, eps: valid.rmsNormEps) : nil
        self._kvUpProj.wrappedValue = Linear(valid.kvCompressRank, valid.fullKVProjectionDim, bias: false)
        if valid.mode == .hca {
            self._coarseDownProj.wrappedValue = Linear(valid.kvCompressRank, valid.coarseRank, bias: false)
            self._coarseUpProj.wrappedValue = Linear(valid.coarseRank, valid.kvCompressRank, bias: false)
        } else {
            self._coarseDownProj.wrappedValue = nil
            self._coarseUpProj.wrappedValue = nil
        }
        self._oProj.wrappedValue = Linear(valid.numHeads * valid.vHeadDim, valid.hiddenSize, bias: false)
        if valid.qkRopeHeadDim > 0 {
            self.rope = initializeRope(
                dims: valid.qkRopeHeadDim,
                base: valid.ropeTheta,
                traditional: valid.ropeInterleave,
                scalingConfig: nil,
                maxPositionEmbeddings: valid.maxPositionEmbeddings)
        } else {
            self.rope = nil
        }
    }

    package func callAsFunction(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode = .causal,
        cache: CSAHCAKVCache? = nil
    ) -> MLXArray {
        let prep = prepareStep(x, cache: cache)
        let attended = attendAbsorbed(prep, mask: mask)
        return finalize(attended, batch: x.dim(0), length: x.dim(1))
    }

    package func forwardExpandedReference(
        _ x: MLXArray,
        mask: MLXFast.ScaledDotProductAttentionMaskMode = .causal,
        cache: CSAHCAKVCache? = nil
    ) -> MLXArray {
        let prep = prepareStep(x, cache: cache)
        let attended = attendExpandedReference(prep, mask: mask)
        return finalize(attended, batch: x.dim(0), length: x.dim(1))
    }
}

extension CSAHCAAttention {
    struct PreparedStep {
        let qNope: MLXArray?
        let qPe: MLXArray?
        let localLatent: MLXArray?
        let localKPe: MLXArray?
        let coarseLatent: MLXArray?
        let coarseKPe: MLXArray?
        let coarseChunkEnds: [Int]
        let localStart: Int
        let qOffset: Int
    }

    func prepareStep(_ x: MLXArray, cache: CSAHCAKVCache?) -> PreparedStep {
        let batch = x.dim(0)
        let length = x.dim(1)
        let prevOffset = cache?.offset ?? 0
        let ropeOffset: RoPEOffset? = prevOffset > 0 ? .scalar(prevOffset) : nil
        let (qNope, qPe) = projectQuery(x, batch: batch, length: length, offset: ropeOffset)
        let (latent, kPe) = projectKV(x, batch: batch, length: length, offset: ropeOffset)
        if let cache {
            cache.updateCompressed(latent: latent, kPe: kPe) { [self] oldL, oldP, startPos in
                compressCoarseChunk(latent: oldL, kPe: oldP, startPosition: startPos)
            }
            return PreparedStep(
                qNope: qNope, qPe: qPe,
                localLatent: cache.localLatent, localKPe: cache.localKPe,
                coarseLatent: cache.coarseLatent, coarseKPe: cache.coarseKPe,
                coarseChunkEnds: cache.stateMachine.coarseChunkEnds,
                localStart: cache.stateMachine.evictedToCoarseTokens,
                qOffset: prevOffset)
        }
        return buildUncachedStep(qNope: qNope, qPe: qPe, latent: latent, kPe: kPe, length: length)
    }

    private func buildUncachedStep(
        qNope: MLXArray?,
        qPe: MLXArray?,
        latent: MLXArray,
        kPe: MLXArray?,
        length: Int
    ) -> PreparedStep {
        var state = CSAHCACacheState(
            mode: config.mode, localWindow: config.localWindow, chunkSize: config.chunkSize)
        state = CSAHCACacheState.reduce(state, event: .append(tokens: length))
        guard state.coarseChunks > 0 else {
            return PreparedStep(
                qNope: qNope, qPe: qPe, localLatent: latent, localKPe: kPe,
                coarseLatent: nil, coarseKPe: nil, coarseChunkEnds: [],
                localStart: 0, qOffset: 0)
        }
        let migrate = state.evictedToCoarseTokens
        let (cLatent, cPe) = compressCoarseChunk(
            latent: latent[0..., 0..., 0 ..< migrate, 0...],
            kPe: kPe?[0..., 0..., 0 ..< migrate, 0...],
            startPosition: 0)
        let locLatent: MLXArray? = state.localTokens > 0 ? latent[0..., 0..., migrate..., 0...] : nil
        let locPe: MLXArray? = state.localTokens > 0 ? kPe?[0..., 0..., migrate..., 0...] : nil
        return PreparedStep(
            qNope: qNope, qPe: qPe, localLatent: locLatent, localKPe: locPe,
            coarseLatent: cLatent, coarseKPe: cPe,
            coarseChunkEnds: state.coarseChunkEnds,
            localStart: migrate, qOffset: 0)
    }

    private func projectQuery(
        _ x: MLXArray,
        batch: Int,
        length: Int,
        offset: RoPEOffset?
    ) -> (MLXArray?, MLXArray?) {
        let shaped = qProj(x)
            .reshaped(batch, length, config.numHeads, config.qkHeadDim)
            .transposed(0, 2, 1, 3)
        if config.qkRopeHeadDim == 0 {
            return (shaped, nil)
        }
        guard let rope else { preconditionFailure("CSAHCAAttention RoPE missing for positive qkRopeHeadDim") }
        if config.qkNopeHeadDim == 0 {
            return (nil, applyRotaryPosition(rope, to: shaped, offset: offset))
        }
        let parts = split(shaped, indices: [config.qkNopeHeadDim], axis: -1)
        return (parts[0], applyRotaryPosition(rope, to: parts[1], offset: offset))
    }

    private func projectKV(
        _ x: MLXArray,
        batch: Int,
        length: Int,
        offset: RoPEOffset?
    ) -> (MLXArray, MLXArray?) {
        let down = kvDownProj(x)
        let rawLatent: MLXArray
        let kPe: MLXArray?
        if config.qkRopeHeadDim == 0 {
            rawLatent = down
            kPe = nil
        } else {
            guard let rope else { preconditionFailure("CSAHCAAttention RoPE missing for positive qkRopeHeadDim") }
            let parts = split(down, indices: [config.kvCompressRank], axis: -1)
            rawLatent = parts[0]
            let rawPe = parts[1].reshaped(batch, length, 1, config.qkRopeHeadDim).transposed(0, 2, 1, 3)
            kPe = applyRotaryPosition(rope, to: rawPe, offset: offset)
        }
        let normed = kvNorm.map { $0(rawLatent) } ?? rawLatent
        let latent = normed.reshaped(batch, length, 1, config.kvCompressRank).transposed(0, 2, 1, 3)
        return (latent, kPe)
    }

    private func compressCoarseChunk(
        latent: MLXArray,
        kPe: MLXArray?,
        startPosition: Int
    ) -> (MLXArray, MLXArray?) {
        let pooledLatent = PhaseAwareKVCompression.naiveCompressChunks(
            keys: latent, values: nil, chunkSize: config.chunkSize).keys
        let coarse = coarseDownProj.map { $0(pooledLatent) } ?? pooledLatent
        guard let kPe else { return (coarse, nil) }
        if config.phaseAlignedCoarse {
            let opts = PhaseAwareKVCompression.Options(
                chunkSize: config.chunkSize,
                startPosition: startPosition,
                ropeHeadDim: config.qkRopeHeadDim,
                ropeTheta: config.ropeTheta,
                traditional: config.ropeInterleave,
                source: "csa_hca")
            let compressed = PhaseAwareKVCompression.compressChunks(keys: kPe, values: nil, options: opts)
            return (coarse, compressed.keys)
        }
        let naivePe = PhaseAwareKVCompression.naiveCompressChunks(
            keys: kPe, values: nil, chunkSize: config.chunkSize).keys
        return (coarse, naivePe)
    }

    private func finalize(_ attended: MLXArray, batch: Int, length: Int) -> MLXArray {
        let merged = attended.transposed(0, 2, 1, 3).reshaped(batch, length, config.numHeads * config.vHeadDim)
        return oProj(merged)
    }
}

extension CSAHCAAttention {
    private func splitKVUpWeights() -> (wUK: MLXArray, wUV: MLXArray) {
        let w = kvUpProj.weight.reshaped(config.numHeads, config.qkNopeHeadDim + config.vHeadDim, config.kvCompressRank)
        let wUK = w[0..., 0 ..< config.qkNopeHeadDim, 0...]
        let wUV = w[0..., config.qkNopeHeadDim ..< (config.qkNopeHeadDim + config.vHeadDim), 0...]
        return (wUK, wUV)
    }

    private func attendAbsorbed(
        _ prep: PreparedStep,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let origType = (prep.qNope ?? prep.qPe)?.dtype ?? .float32
        let (wUK, wUV) = splitKVUpWeights()
        let qAbs = embedAbsorbedQuery(qNope: prep.qNope, qPe: prep.qPe, wUK: wUK)
        let isCausal = Self.isCausal(mask)
        let (allLogits, allValid, coarseCount) = computeAbsorbedLogits(
            prep: prep, qAbs: qAbs, isCausal: isCausal)
        let probs = Self.maskedSparseSoftmax(logits: allLogits, valid: allValid, topK: config.topK)
        let latentOut = combineAbsorbedValues(
            probs: probs, coarseCount: coarseCount, coarseLatent: prep.coarseLatent, localLatent: prep.localLatent)
        return matmul(latentOut, wUV.asType(.float32).swappedAxes(-1, -2).expandedDimensions(axis: 0)).asType(origType)
    }

    private func computeAbsorbedLogits(
        prep: PreparedStep,
        qAbs: MLXArray,
        isCausal: Bool
    ) -> (logits: MLXArray, valid: MLXArray, coarseCount: Int) {
        let lQ = qAbs.dim(2)
        let qPos = MLXArray(Int32(prep.qOffset) ..< Int32(prep.qOffset + lQ)).reshaped(1, 1, lQ, 1)
        var logitParts: [MLXArray] = []
        var validParts: [MLXArray] = []
        var coarseCount = 0
        if let cLatent = prep.coarseLatent, cLatent.dim(2) > 0 {
            coarseCount = cLatent.dim(2)
            let qCoarse = coarseUpProj.map { matmul(qAbs, $0.weight.asType(.float32)) } ?? qAbs
            let cLogits = scoreTerm(q: qCoarse, k: cLatent, qPe: prep.qPe, kPe: prep.coarseKPe)
            logitParts.append(cLogits)
            let ends = MLXArray(prep.coarseChunkEnds.map(Int32.init)).reshaped(1, 1, 1, coarseCount)
            validParts.append(isCausal ? (ends .<= qPos) : MLXArray.ones([1, 1, lQ, coarseCount], dtype: .bool))
        }
        if let lLatent = prep.localLatent, lLatent.dim(2) > 0 {
            let localCount = lLatent.dim(2)
            let lLogits = scoreTerm(q: qAbs, k: lLatent, qPe: prep.qPe, kPe: prep.localKPe)
            logitParts.append(lLogits)
            let lPos = MLXArray(Int32(prep.localStart) ..< Int32(prep.localStart + localCount)).reshaped(1, 1, 1, localCount)
            validParts.append(isCausal ? (lPos .<= qPos) : MLXArray.ones([1, 1, lQ, localCount], dtype: .bool))
        }
        let allLogits = logitParts.count == 1 ? logitParts[0] : concatenated(logitParts, axis: -1)
        let allValid = validParts.count == 1 ? validParts[0] : concatenated(validParts, axis: -1)
        return (allLogits, allValid, coarseCount)
    }

    private func scoreTerm(q: MLXArray, k: MLXArray, qPe: MLXArray?, kPe: MLXArray?) -> MLXArray {
        var logits = matmul(q, k.asType(.float32).swappedAxes(-1, -2))
        if let qPe, let kPe {
            logits = logits + matmul(qPe.asType(.float32), kPe.asType(.float32).swappedAxes(-1, -2))
        }
        return logits * scale
    }

    private func embedAbsorbedQuery(qNope: MLXArray?, qPe: MLXArray?, wUK: MLXArray) -> MLXArray {
        if let qNope, config.qkNopeHeadDim > 0 {
            return matmul(qNope.asType(.float32), wUK.asType(.float32).expandedDimensions(axis: 0))
        }
        guard let qPe else { preconditionFailure("CSAHCAAttention requires qNope or qPe") }
        return MLXArray.zeros([qPe.dim(0), qPe.dim(1), qPe.dim(2), config.kvCompressRank], dtype: .float32)
    }

    private func combineAbsorbedValues(
        probs: MLXArray,
        coarseCount: Int,
        coarseLatent: MLXArray?,
        localLatent: MLXArray?
    ) -> MLXArray {
        var result: MLXArray?
        if coarseCount > 0, let cLatent = coarseLatent {
            let pCoarse = probs[0..., 0..., 0..., 0 ..< coarseCount]
            let cWeighted = matmul(pCoarse, cLatent.asType(.float32))
            let lifted = coarseUpProj.map { matmul(cWeighted, $0.weight.asType(.float32).T) } ?? cWeighted
            result = lifted
        }
        if let lLatent = localLatent, lLatent.dim(2) > 0 {
            let pLocal = probs[0..., 0..., 0..., coarseCount...]
            let lWeighted = matmul(pLocal, lLatent.asType(.float32))
            result = result.map { $0 + lWeighted } ?? lWeighted
        }
        guard let result else {
            return MLXArray.zeros([probs.dim(0), probs.dim(1), probs.dim(2), config.kvCompressRank], dtype: .float32)
        }
        return result
    }
}

extension CSAHCAAttention {
    private func attendExpandedReference(
        _ prep: PreparedStep,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        let origType = (prep.qNope ?? prep.qPe)?.dtype ?? .float32
        let (fullLatent, fullPe, positions) = reconstructFullLatent(prep)
        let batch = fullLatent.dim(0)
        let total = fullLatent.dim(2)
        let expanded = kvUpProj(fullLatent.squeezed(axis: 1))
            .reshaped(batch, total, config.numHeads, config.qkNopeHeadDim + config.vHeadDim)
            .transposed(0, 2, 1, 3)
        let (kNope, values) = splitExpandedKV(expanded)
        let (queries, keys) = assembleQK(qNope: prep.qNope, qPe: prep.qPe, kNope: kNope, kPe: fullPe, batch: batch, total: total)
        let isCausal = Self.isCausal(mask)
        if config.topK == nil, prep.coarseLatent == nil {
            let sdpaMask: MLXFast.ScaledDotProductAttentionMaskMode = switch mask {
            case .array, .arrays: mask
            case .causal: queries.dim(2) > 1 ? .causal : .none
            case .none: .none
            }
            return MLXFast.scaledDotProductAttention(
                queries: queries, keys: keys, values: values, scale: scale, mask: sdpaMask)
        }
        let lQ = queries.dim(2)
        let logits = matmul(queries.asType(.float32), keys.asType(.float32).swappedAxes(-1, -2)) * scale
        let valid: MLXArray
        if isCausal {
            let qPos = MLXArray(Int32(prep.qOffset) ..< Int32(prep.qOffset + lQ)).reshaped(1, 1, lQ, 1)
            valid = positions.reshaped(1, 1, 1, total) .<= qPos
        } else {
            valid = MLXArray.ones([1, 1, lQ, total], dtype: .bool)
        }
        let probs = Self.maskedSparseSoftmax(logits: logits, valid: valid, topK: config.topK)
        return matmul(probs, values.asType(.float32)).asType(origType)
    }

    private func reconstructFullLatent(_ prep: PreparedStep) -> (MLXArray, MLXArray?, MLXArray) {
        var latents: [MLXArray] = []
        var pes: [MLXArray] = []
        var posList: [Int32] = []
        if let cLatent = prep.coarseLatent, cLatent.dim(2) > 0 {
            let lifted = coarseUpProj.map { $0(cLatent) } ?? cLatent
            latents.append(lifted)
            if let cPe = prep.coarseKPe { pes.append(cPe) }
            posList.append(contentsOf: prep.coarseChunkEnds.map(Int32.init))
        }
        if let lLatent = prep.localLatent, lLatent.dim(2) > 0 {
            latents.append(lLatent)
            if let lPe = prep.localKPe { pes.append(lPe) }
            posList.append(contentsOf: (prep.localStart ..< (prep.localStart + lLatent.dim(2))).map(Int32.init))
        }
        let mergedLatent = latents.count == 1 ? latents[0] : concatenated(latents, axis: 2)
        let mergedPe: MLXArray? = pes.isEmpty ? nil : (pes.count == 1 ? pes[0] : concatenated(pes, axis: 2))
        return (mergedLatent, mergedPe, MLXArray(posList))
    }

    private func splitExpandedKV(_ expanded: MLXArray) -> (MLXArray?, MLXArray) {
        guard config.qkNopeHeadDim > 0 else { return (nil, expanded) }
        let parts = split(expanded, indices: [config.qkNopeHeadDim], axis: -1)
        return (parts[0], parts[1])
    }

    private func assembleQK(
        qNope: MLXArray?,
        qPe: MLXArray?,
        kNope: MLXArray?,
        kPe: MLXArray?,
        batch: Int,
        total: Int
    ) -> (MLXArray, MLXArray) {
        if let qPe, let kPe {
            let kPeB = broadcast(kPe, to: [batch, config.numHeads, total, config.qkRopeHeadDim])
            if let qNope, let kNope {
                return (concatenated([qNope, qPe], axis: -1), concatenated([kNope, kPeB], axis: -1))
            }
            return (qPe, kPeB)
        }
        guard let qNope, let kNope else {
            preconditionFailure("CSAHCAAttention requires positive qkNopeHeadDim or qkRopeHeadDim")
        }
        return (qNope, kNope)
    }

    private static func maskedSparseSoftmax(
        logits: MLXArray,
        valid: MLXArray,
        topK: Int?
    ) -> MLXArray {
        let masked = MLX.where(valid, logits, MLXArray(-Float.infinity))
        var active = valid .&& (masked .!= MLXArray(-Float.infinity))
        if let topK, topK < logits.dim(-1) {
            let picked = BlockSparseRoutingMetal.deterministicTopIndices(masked, k: topK)
            let cols = MLXArray(Int32(0) ..< Int32(logits.dim(-1))).reshaped(1, 1, 1, logits.dim(-1), 1)
            let inTopK = (cols .== picked.expandedDimensions(axis: -2)).any(axis: -1)
            active = active .&& inTopK
        }
        let hasValid = active.any(axis: -1, keepDims: true)
        let filtered = MLX.where(active, masked, MLXArray(-Float.infinity))
        let safe = MLX.where(hasValid, filtered, MLXArray(Float(0)))
        return MLX.where(hasValid, softmax(safe, axis: -1), MLXArray(Float(0)))
    }

    private static func isCausal(_ mask: MLXFast.ScaledDotProductAttentionMaskMode) -> Bool {
        switch mask {
        case .causal, .array: true
        case .none: false
        case .arrays(let list): !list.isEmpty
        }
    }
}
