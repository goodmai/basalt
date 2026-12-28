import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension Qwen4ExpTextModel {
    @TaskLocal static var loopPrefillPassOverride: Int? = nil

    static func withLoopPrefillPasses<R>(_ passes: Int?, operation: () throws -> R) rethrows -> R {
        try $loopPrefillPassOverride.withValue(passes, operation: operation)
    }

    func preparePLEChunkPrefetchPipeline(
        nextTokens: MLXArray,
        cache: [KVCache]?
    ) {
        let flat = nextTokens.flattened().asType(.int64)
        eval(flat)
        let ids = flat.asArray(Int64.self)
        guard !ids.isEmpty else { return }
        for (idx, layer) in layers.enumerated() {
            guard let engram = layer.ple as? Qwen4MoePLEBlock,
                  engram.hasAttachedRowStore else { continue }
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            let prev = engram.pleEmbedding.readEngramHostHistory(cache: layerCache)
            _ = engram.pleEmbedding.startNextChunkPrefetch(tokens: ids, previousHistory: prev)
        }
    }

    func beginEngramForwardPrefetch(
        tokenIds: MLXArray?,
        batch: Int,
        cache: [KVCache]?
    ) -> Set<Int> {
        guard !training, batch == 1, hasAttachedNGramRowStore, let tokenIds else { return [] }
        var prefetched: Set<Int> = []
        for idx in attachedRowStoreLayers where idx >= 0 && idx < layers.count {
            guard let engram = layers[idx].ple as? Qwen4MoePLEBlock,
                  engram.hasAttachedRowStore
            else { continue }
            let layerCache = cache.flatMap { idx < $0.count ? $0[idx] : nil }
            if engram.pleEmbedding.beginForwardPrefetch(tokenIds: tokenIds, cache: layerCache) {
                prefetched.insert(idx)
            }
        }
        return prefetched
    }

    func flushPrefixBeforePLEPrefetch(
        hyper: MLXArray,
        cache: [KVCache]?,
        beforeLayer limit: Int
    ) {
        var toFlush: [MLXArray] = [hyper]
        if let cache {
            let bound = min(limit, cache.count)
            for idx in 0 ..< bound {
                toFlush.append(contentsOf: cache[idx].innerState())
            }
        }
        asyncEval(toFlush)
    }
}

extension Qwen4ExpTextModel {
    package func attachNGramRowStore(_ store: NGramRowStore?, layerIdx: Int? = nil) {
        if let layerIdx {
            attachRowStore(store, atLayerIdx: layerIdx)
            return
        }
        if configuration.pleMode == .engramMultiHead {
            let indices = configuration.engramPLELayerIndices
            if store == nil {
                for idx in indices { attachRowStore(nil, atLayerIdx: idx) }
                return
            }
            precondition(
                indices.count <= 1,
                "Qwen4ExpTextModel.attachNGramRowStore requires an explicit layerIdx when pleLayerIds has \(indices.count) layers"
            )
            if let idx = indices.first {
                attachRowStore(store, atLayerIdx: idx)
            }
            return
        }
        attachRowStore(store, atLayerIdx: configuration.pleLayerIdx)
    }

    private func attachRowStore(_ store: NGramRowStore?, atLayerIdx targetIdx: Int) {
        guard targetIdx >= 0, targetIdx < layers.count else { return }
        if let engram = layers[targetIdx].ple as? Qwen4MoePLEBlock {
            engram.attachRowStore(store)
        } else if let legacy = layers[targetIdx].ple as? Qwen4ExpPLEBlock {
            legacy.attachRowStore(store)
        } else {
            return
        }
        if store != nil {
            attachedRowStoreLayers.insert(targetIdx)
        } else {
            attachedRowStoreLayers.remove(targetIdx)
        }
    }
}

extension Qwen4ExpDecoderLayer {
    func applyPLE(_ hyperStates: MLXArray, tokenIds: MLXArray?, dtype: DType, cache: KVCache?) -> MLXArray {
        if let engramPLE = ple as? Qwen4MoePLEBlock, let tokenIds {
            prepareSingleOrPrefillCheckpoint(steps: hyperStates.dim(1), cache: cache)
            return hyperStates + engramPLE(hyperStates, tokenIds: tokenIds, cache: cache)
        }
        if let legacyPLE = ple as? Qwen4ExpPLEBlock, let tokenIds {
            let pleHistory = (cache as? any Qwen4PLEHistoryCache)?.pleHistory
            let previousTokens = legacyPLE.hasAttachedRowStore ? (pleHistory?.rows ?? []) : []
            let gpuHistory = legacyPLE.hasAttachedRowStore ? nil : pleHistory?.gpuHistoryArray()
            let pleOut = legacyPLE(tokenIds, previousTokens: previousTokens, gpuHistory: gpuHistory, dtype: dtype)
            return hyperStates + MLX.tiled(pleOut, repetitions: [1, 1, hcCount])
        }
        return hyperStates
    }

    func applyMLP(_ afterAttn: MLXArray, probe: (any ForwardProbe)?) -> MLXArray {
        let mlpMix = mlpHyperConnection.mixRawInjection(afterAttn)
        let mlpOut: MLXArray
        if (probe == nil || probe is DFlash2AuxHiddenProbe),
           let moe = mlp as? Qwen4ExpSparseMoeBlock,
           let fast = moe.forwardVerifyWithNextGate(mlpMix.mixed, nextGate: compiledDecode.nextVerifyGate) {
            mlpOut = fast
        } else {
            mlpOut = Qwen4ForwardProbe.forwardMLP(mlp, input: mlpMix.mixed, layerIdx: layerIdx, probe: probe)
        }
        return Qwen4GatedResidual.combineRaw(
            hyperInput: afterAttn,
            sublayerOutput: mlpOut,
            rawInjection: mlpMix.rawInjection!,
            hcCount: hcCount
        )
    }

    func forwardMultiStepEngramVectorized(
        _ hyperStates: MLXArray,
        engramPLE: Qwen4MoePLEBlock,
        tokenIds: MLXArray,
        linearAttn: Qwen4GatedDeltaNet,
        gdnCache: Qwen4GDNCache,
        probe: (any ForwardProbe)?
    ) -> MLXArray {
        let steps = hyperStates.dim(1)
        let savedConv = gdnCache[2]
        let savedNgram = gdnCache[3]
        gdnCache.resetCheckpoints(savingCurrent: true)
        let (hWithPLE, convInput) = engramPLE.forwardWindow(
            hyperStates, tokenIds: tokenIds, cache: gdnCache, residual: hyperStates
        )
        let endConv = gdnCache[2]
        let endNgram = gdnCache[3]
        let convLength = engramPLE.shortConvStateLen
        let embedding = engramPLE.pleEmbedding
        let tokenLength = embedding.contextLen
        let priorConv = savedConv ?? MLXArray.zeros([convInput.dim(0), convLength, convInput.dim(2)], dtype: convInput.dtype)
        let priorTokens = savedNgram ?? MLXArray.zeros([convInput.dim(0), tokenLength], dtype: .int64)
        let encoded = MLX.bitwiseXOr(tokenIds.reshaped(-1, steps).asType(.int64), MLXArray(embedding.eosTokenId))
        let convHistory = concatenated([priorConv, convInput], axis: 1)
        let tokenHistory = concatenated([priorTokens, encoded], axis: 1)
        var afterAttnPieces: [MLXArray] = []
        afterAttnPieces.reserveCapacity(steps)
        for idx in 0 ..< steps {
            let hSlice = hWithPLE[0..., idx ..< (idx + 1), 0...]
            let attnMix = attnHyperConnection.mix(hSlice)
            let attnOut = linearAttn.forwardStep(attnMix.mixed, cache: gdnCache, mask: nil, useKernel: nil)
            afterAttnPieces.append(
                Qwen4GatedResidual.combine(
                    hyperInput: hSlice,
                    sublayerOutput: attnOut,
                    injectionWeights: attnMix.injectionWeights!
                )
            )
            if idx == steps - 1 {
                gdnCache[2] = endConv
                gdnCache[3] = endNgram
            } else {
                let start = idx + 1
                if convLength > 0 {
                    gdnCache[2] = contiguous(convHistory[0..., start ..< (start + convLength), 0...])
                }
                gdnCache[3] = contiguous(tokenHistory[0..., start ..< (start + tokenLength)])
            }
            gdnCache.pushCheckpoint()
        }
        let afterAttn = concatenated(afterAttnPieces, axis: 1)
        let mlpMix = mlpHyperConnection.mixRawInjection(afterAttn)
        let mlpOut = Qwen4ForwardProbe.forwardMLP(mlp, input: mlpMix.mixed, layerIdx: layerIdx, probe: probe)
        return Qwen4GatedResidual.combineRaw(
            hyperInput: afterAttn,
            sublayerOutput: mlpOut,
            rawInjection: mlpMix.rawInjection!,
            hcCount: hcCount
        )
    }
}

extension Qwen4ExpModel {
    func buildPrefillChunkRanges(
        total: Int,
        stepSize: Int,
        reserved: Int,
        tailTokens: Int,
        tailStart: Int,
        preserveTrailingSplit: Bool = false
    ) -> [Range<Int>] {
        if total <= stepSize {
            if preserveTrailingSplit, tailTokens == 0, total > reserved {
                return [0 ..< (total - reserved)]
            }
            return (tailTokens > 0 && tailStart > 0 && tailStart < total - 1) ? [0 ..< tailStart] : []
        }
        var ranges: [Range<Int>] = []
        var cursor = 0
        while total - cursor > reserved {
            let nextEnd = min(cursor + stepSize, total - reserved)
            if tailTokens > 0, cursor < tailStart, nextEnd > tailStart {
                ranges.append(cursor ..< tailStart)
                ranges.append(tailStart ..< nextEnd)
            } else {
                ranges.append(cursor ..< nextEnd)
            }
            cursor = nextEnd
        }
        return ranges
    }

    private struct UnpackedPrefillText {
        let flatTokens: MLXArray
        let flatMask: MLXArray?
        let singleRow: Bool
        let total: Int

        init(_ text: LMInput.Text) {
            let single = text.tokens.ndim <= 1 || (text.tokens.ndim == 2 && text.tokens.dim(0) == 1)
            self.singleRow = single
            self.flatTokens = text.tokens.ndim == 2 && single ? text.tokens[0] : text.tokens
            self.flatMask = text.mask.map { $0.ndim >= 2 && single ? $0[0] : $0 }
            self.total = flatTokens.ndim == 0 ? 0 : flatTokens.dim(-1)
        }
    }

    func runChunkedPrefillWave8(
        text: LMInput.Text,
        cache: [any KVCache],
        prefill: PrefillParameters,
        preserveTrailingSplit: Bool = false,
        didChunk: (Int) -> Void = { _ in }
    ) throws -> Int {
        let unpacked = UnpackedPrefillText(text)
        let (total, stepSize) = (unpacked.total, prefill.resolvedStepSize())
        let activeCache = cache.isEmpty ? nil : cache
        let tailTokens = model.loopBridge.flatMap { $0.config.numPasses > 1 ? $0.config.prefillTailTokens : nil } ?? 0
        let tailStart = (tailTokens > 0 && total > tailTokens) ? (total - tailTokens) : total
        let reserved = prefill.chunking == .remainder ? stepSize : 1
        let ranges = buildPrefillChunkRanges(
            total: total, stepSize: stepSize, reserved: reserved,
            tailTokens: tailTokens, tailStart: tailStart, preserveTrailingSplit: preserveTrailingSplit
        )
        guard !ranges.isEmpty else { return 0 }
        var cloned = false
        var processed = 0
        for (idx, range) in ranges.enumerated() {
            let isT1Prefix = tailTokens > 0 && range.upperBound <= tailStart
            if !isT1Prefix && !cloned && tailTokens > 0 && total > tailTokens, let bridge = model.loopBridge {
                model.clonePass0State(bridge: bridge, cache: activeCache)
                cloned = true
            }
            let chunkSlice = PrefillChunkSlice(
                range: range,
                nextRange: idx + 1 < ranges.count ? ranges[idx + 1] : nil,
                flatTokens: unpacked.flatTokens,
                flatMask: unpacked.flatMask,
                singleRow: unpacked.singleRow,
                isT1Prefix: isT1Prefix
            )
            processPrefillChunk(chunkSlice, activeCache: activeCache, cache: cache)
            processed = range.upperBound
            prefill.progress?(processed, total)
            didChunk(processed)
        }
        if tailTokens > 0, total > tailTokens, !cloned, processed >= tailStart, let bridge = model.loopBridge {
            model.clonePass0State(bridge: bridge, cache: activeCache)
        }
        return processed
    }

    private struct PrefillChunkSlice {
        let range: Range<Int>
        let nextRange: Range<Int>?
        let flatTokens: MLXArray
        let flatMask: MLXArray?
        let singleRow: Bool
        let isT1Prefix: Bool
    }

    private func processPrefillChunk(
        _ slice: PrefillChunkSlice,
        activeCache: [any KVCache]?,
        cache: [any KVCache]
    ) {
        let chunk = Qwen4Model.slicedTextInput(
            tokens: slice.flatTokens, mask: slice.flatMask, singleRow: slice.singleRow, range: slice.range
        ).batchedForForward
        _ = Qwen4ExpTextModel.withLoopPrefillPasses(slice.isT1Prefix ? 1 : nil) {
            model(chunk.tokens, cache: activeCache, probe: currentBasaltForwardProbe)
        }
        asyncEval(cache)
        if let nextRange = slice.nextRange, slice.singleRow {
            let nextChunk = Qwen4Model.slicedTextInput(
                tokens: slice.flatTokens, mask: slice.flatMask, singleRow: slice.singleRow, range: nextRange
            ).batchedForForward
            model.preparePLEChunkPrefetchPipeline(nextTokens: nextChunk.tokens, cache: activeCache)
        }
    }
}
