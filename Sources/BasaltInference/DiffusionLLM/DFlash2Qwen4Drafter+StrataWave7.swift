import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct DFlash2PlanKey: Hashable, Sendable {
    public let nNew: Int
    public let ndraft: Int
    public let causalWithinBlock: Bool

    public init(nNew: Int, ndraft: Int, causalWithinBlock: Bool) {
        self.nNew = nNew
        self.ndraft = ndraft
        self.causalWithinBlock = causalWithinBlock
    }
}

public final class DFlash2PerWidthPlanCache: CompiledTraceInvalidating {
    public private(set) var ndraftCap: Int
    private var compiledByKey: [DFlash2PlanKey: ([MLXArray]) -> [MLXArray]] = [:]

    public init(ndraftCap: Int = 7) {
        self.ndraftCap = max(1, ndraftCap)
    }

    public var cachedPlanCount: Int { compiledByKey.count }

    public func hasPlan(for key: DFlash2PlanKey) -> Bool {
        compiledByKey[key] != nil
    }

    public func setDraftCap(_ newCap: Int) {
        let clamped = max(1, newCap)
        guard clamped != ndraftCap else { return }
        ndraftCap = clamped
        compiledByKey.removeAll()
    }

    public func invalidate() {
        compiledByKey.removeAll()
    }

    public func plan(
        for key: DFlash2PlanKey,
        weights: [MLXArray],
        build: @escaping ([MLXArray]) -> [MLXArray]
    ) -> ([MLXArray]) -> [MLXArray] {
        if let cached = compiledByKey[key] { return cached }
        let compiled = MLX.compile(inputs: [weights], build)
        compiledByKey[key] = compiled
        return compiled
    }
}

public struct DFlash2MMAPack {
    public var headMatrix: DFlash2FragmentMatrix?
    public var layerMatrices: [String: DFlash2FragmentMatrix]

    public init(headMatrix: DFlash2FragmentMatrix? = nil, layerMatrices: [String: DFlash2FragmentMatrix] = [:]) {
        self.headMatrix = headMatrix
        self.layerMatrices = layerMatrices
    }
}

extension DFlash2DraftModel {
    public func makeRingCache() -> DFlashRingKVCache {
        let layerCfg = config.toLayerConfig()
        var ringCfg = DFlashRingKVCache.Configuration(
            layers: config.numHiddenLayers,
            ringSize: config.ringSize,
            kvHeads: layerCfg.numKeyValueHeads,
            headDim: layerCfg.headDim,
            hiddenSize: config.hiddenSize,
            window: config.attentionWindow
        )
        ringCfg.fullAttentionLayers = Set((config.layerTypes ?? []).enumerated().compactMap { idx, kind in
            kind == "full_attention" ? idx : nil
        })
        return DFlashRingKVCache(ringCfg)
    }

    public func ingestContext(
        auxHidden: MLXArray,
        startPos: Int,
        ringCache: DFlashRingKVCache,
        recordRowLog: Bool = true
    ) {
        let count = auxHidden.dim(1)
        guard count > 0 else { return }
        if ingestContextCompiled(
            auxHidden: auxHidden, startPos: startPos, ringCache: ringCache, recordRowLog: recordRowLog
        ) {
            return
        }
        let actDType: DType = (fc as? QuantizedLinear)?.scales.dtype
            ?? (fc.weight.dtype.isFloatingPoint ? fc.weight.dtype : .bfloat16)
        let fcOut = fc(auxHidden.asType(actDType))
        let hNorm = hiddenNorm(fcOut)
        if recordRowLog {
            ringCache.writeRowLog(hiddenNormRows: hNorm[0], startPos: startPos)
        }
        projectContextRowsFromHiddenNorm(hNorm, startPos: startPos, ringCache: ringCache)
        ringCache.advancePosition(to: startPos + count)
    }

    public func projectContextRowsFromHiddenNorm(
        _ hiddenNormRows: MLXArray,
        startPos: Int,
        ringCache: DFlashRingKVCache
    ) {
        let rows3D = hiddenNormRows.ndim == 2 ? hiddenNormRows[.newAxis] : hiddenNormRows
        for (idx, layer) in layers.enumerated() {
            layer.attention.projectContextKV(rows3D, startPos: startPos, ringCache: ringCache, layerIndex: idx)
        }
    }

    public func encodeDraftHiddenIncremental(
        anchorTokens: MLXArray,
        ringCache: DFlashRingKVCache,
        targetIO: some DFlashSharedTargetIO,
        queryOffset: Int,
        draftCount: Int? = nil,
        useMetalAttention: Bool = true
    ) -> MLXArray {
        let count = max(1, min(planCache.ndraftCap, draftCount ?? max(1, config.blockSize - 1)))
        let maskCount = max(count, min(planCache.ndraftCap, max(1, config.blockSize - 1)))
        let anchor = anchorTokens.ndim == 1 ? anchorTokens.reshaped(-1, 1) : anchorTokens
        let masks = MLXArray.full([anchor.dim(0), maskCount], values: MLXArray(Int32(config.maskTokenId)))
        let blockInput = concatenated([anchor.asType(.int32), masks], axis: 1)
        if let compiled = encodeDraftHiddenIncrementalCompiled(
            DFlash2CompiledStepRequest(
                blockInput: blockInput, ringCache: ringCache,
                queryOffset: queryOffset, draftCount: count, useMetalAttention: useMetalAttention
            ),
            targetIO: targetIO
        ) {
            return compiled
        }
        var hidden = targetIO.embedTokens(blockInput)
        let sharedMasks = sharedMasksForDraftStep(
            blockLen: blockInput.dim(1), queryOffset: queryOffset,
            ringCache: ringCache, dtype: hidden.dtype
        )
        for (idx, layer) in layers.enumerated() {
            let layerMask = layer.attention.isFullAttention ? sharedMasks.full : sharedMasks.sliding
            hidden = layer.forwardWithRing(
                hidden,
                ringCache: ringCache,
                layerIndex: idx,
                queryOffset: queryOffset,
                useMetalAttention: useMetalAttention,
                sharedMask: layerMask
            )
        }
        return norm(hidden[0..., 1 ..< (1 + count), 0...])
    }

    public func preparePerWidthPlans(
        widths: ClosedRange<Int> = 1 ... 8,
        targetIO: some DFlashSharedTargetIO
    ) {
        let embedWeights = [targetIO.embedTokens(MLXArray([Int32(config.maskTokenId)]).reshaped(1, 1))]
        let weights = innerState() + embedWeights
        let ndraft = min(planCache.ndraftCap, config.blockSize)
        for nNew in widths {
            let key = DFlash2PlanKey(nNew: nNew, ndraft: ndraft, causalWithinBlock: config.causalWithinBlock)
            _ = planCache.plan(for: key, weights: weights) { [weak self] args in
                guard let self, args.count >= 2 else { return [] }
                let draftHidden = self.encodeDraftHidden(
                    anchorTokens: args[0],
                    auxHidden: args[1],
                    targetIO: targetIO,
                    queryOffset: 0,
                    draftCount: ndraft
                )
                return [draftHidden]
            }
        }
    }

    public func setDraftCap(_ cap: Int) {
        planCache.setDraftCap(cap)
    }

    public func selectProposal(
        anchor: MLXArray,
        draftHidden: MLXArray,
        targetIO: some DFlashSharedTargetIO
    ) -> DFlashProposal {
        let qwenIO = targetIO as? Qwen4SharedTargetIO
        let draftLogits: MLXArray
        let vmap: MLXArray?
        if let qwenIO {
            let projected = qwenIO.projectDraftLogits(draftHidden)
            draftLogits = projected.logits
            vmap = projected.shortlistToGlobal
        } else {
            draftLogits = targetIO.projectLogits(draftHidden)
            vmap = nil
        }
        if let candidateSelector {
            let selected = candidateSelector.select(
                seedToken: anchor,
                hidden: draftHidden,
                unaryLogits: draftLogits,
                vocabMap: vmap
            )
            eval(draftLogits, selected.tokens)
            return DFlashProposal(
                tokens: selected.tokens[0].asArray(Int32.self).map { Int($0) },
                logits: draftLogits
            )
        }
        let localArgMax = MLX.argMax(draftLogits[0], axis: -1)
        let globalArgMax = vmap.map { $0.take(localArgMax, axis: 0) } ?? localArgMax
        eval(draftLogits, globalArgMax)
        return DFlashProposal(
            tokens: globalArgMax.asArray(Int32.self).map { Int($0) },
            logits: draftLogits
        )
    }
}
