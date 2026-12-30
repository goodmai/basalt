import Foundation
import MLX
import MLXLMCommon

extension Qwen4QSAIndexer {
    var sparseGeometryBase: (indexerHeads: Int, indexerHeadDim: Int, tokenBudget: Int, compressRatio: Int) {
        (nHeads, headDim, tokenBudget, compressRatio)
    }

    func prepareIndexerInputs(
        qk: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        cache: Qwen4QSACache?
    ) -> (qRot: MLXArray, compressedKeys: MLXArray?) {
        let (b, s) = (qk.dim(0), qk.dim(1))
        let qDim = nHeads * headDim
        let kRaw = qk[0..., 0..., qDim...]
        let compressed = compressedBlocks(kRaw: kRaw, cos: cos, sin: sin, batch: b, cache: cache)
        let qRaw = qk[0..., 0..., ..<qDim].reshaped(b, s, nHeads, headDim)
        let qRot = Qwen4RotaryEmbedding.apply(to: qLayerNorm(qRaw), cos: cos, sin: sin, unsqueezeAxis: 2)
        return (qRot, compressed)
    }

    func selectSparseMetal(
        qk: MLXArray,
        cos: MLXArray,
        sin: MLXArray,
        pastOffset: Int,
        geometry: Qwen4QSASparseGeometry,
        cache: Qwen4QSACache?
    ) -> Qwen4QSATopKSelection? {
        let (b, s) = (qk.dim(0), qk.dim(1))
        let totalPositions = pastOffset + s
        let (qRot, compressed) = prepareIndexerInputs(qk: qk, cos: cos, sin: sin, cache: cache)
        guard totalPositions > tokenBudget + compressRatio - 1 else {
            return causalSelection(batch: b, steps: s, pastOffset: pastOffset)
        }
        guard let compressed,
              let scores = Qwen4QSAMetalKernel.score(
                  queries: qRot,
                  compressedKeys: compressed,
                  pastOffset: pastOffset,
                  geometry: geometry
              ),
              let sel = Qwen4QSAMetalKernel.topK(
                  scores: scores,
                  pastOffset: pastOffset,
                  geometry: geometry
              )
        else { return nil }
        return sel
    }

    private func causalSelection(batch: Int, steps: Int, pastOffset: Int) -> Qwen4QSATopKSelection {
        let maxLen = pastOffset + steps
        let row = MLXArray(Int32(0) ..< Int32(maxLen))
        let ids = broadcast(row.reshaped(1, 1, maxLen), to: [batch, steps, maxLen])
        var cnts: [Int32] = []
        cnts.reserveCapacity(batch * steps)
        for _ in 0 ..< batch {
            for t in 0 ..< steps {
                cnts.append(Int32(pastOffset + t + 1))
            }
        }
        return Qwen4QSATopKSelection(
            ids: ids,
            counts: MLXArray(cnts).reshaped(batch, steps),
            maxBudget: maxLen
        )
    }
}

package struct Qwen4QSASparseForwardInputs {
    let hiddenStates: MLXArray
    let qRot: MLXArray
    let keys: MLXArray
    let values: MLXArray
    let gate: MLXArray
    let preIdxRot: MLXArray?
    let cos: MLXArray
    let sin: MLXArray
    let pastOffset: Int
    let cache: Qwen4QSACache?
}

package struct Qwen4QSADenseForwardInputs {
    let hiddenStates: MLXArray
    let qRot: MLXArray
    let keys: MLXArray
    let values: MLXArray
    let gate: MLXArray
    let preIdxRot: MLXArray?
    let cos: MLXArray
    let sin: MLXArray
    let pastOffset: Int
    let cache: Qwen4QSACache?
    let layerIdx: Int
    let probe: (any ForwardProbe)?
}

extension Qwen4Attention {
    private func qsaSparseGeometry(_ indexer: Qwen4QSAIndexer) -> Qwen4QSASparseGeometry {
        let idx = indexer.sparseGeometryBase
        return Qwen4QSASparseGeometry(
            numHeads: numHeads,
            numKVHeads: numKVHeads,
            headDim: headDim,
            indexerHeads: idx.indexerHeads,
            indexerHeadDim: idx.indexerHeadDim,
            tokenBudget: idx.tokenBudget,
            compressRatio: idx.compressRatio
        )
    }

    func sparseMetalForward(_ inp: Qwen4QSASparseForwardInputs) -> MLXArray? {
        guard let indexer else { return nil }
        let s = inp.hiddenStates.dim(1)
        let quantMode = inp.cache?.kvQuantMode ?? .fp16
        let totalPositions = inp.pastOffset + s
        let isSparse = totalPositions > indexer.tokenBudget + indexer.compressRatio - 1
        guard isSparse || quantMode != .fp16 else { return nil }
        let qk = indexer.projectQK(inp.hiddenStates, preRotated: inp.preIdxRot)
        let geom = qsaSparseGeometry(indexer)
        guard let selection = indexer.selectSparseMetal(
            qk: qk, cos: inp.cos, sin: inp.sin, pastOffset: inp.pastOffset, geometry: geom, cache: inp.cache
        ) else { return nil }
        let qSlice = inp.cache?.quantKV?.activeArrays()
        if quantMode != .fp16 && qSlice == nil { return nil }
        return Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
            queries: inp.qRot,
            keys: inp.keys,
            values: inp.values,
            quantizedKV: qSlice,
            quantMode: quantMode,
            selection: selection,
            gate: inp.gate,
            geometry: geom,
            scale: scale
        ))
    }

    func denseAttentionForward(_ inp: Qwen4QSADenseForwardInputs) -> MLXArray {
        let (effKeys, effValues) = inp.cache?.dequantizedKV(outDType: inp.qRot.dtype) ?? (inp.keys, inp.values)
        let qsaMask = indexer.map {
            $0.selectMask(
                qk: $0.projectQK(inp.hiddenStates, preRotated: inp.preIdxRot),
                cos: inp.cos, sin: inp.sin, pastOffset: inp.pastOffset,
                kvLength: effKeys.dim(2), cache: inp.cache
            )
        } ?? (inp.qRot.dim(2) == 1 ? .none : .causal)
        var attended: MLXArray
        if let probe = inp.probe, probe.wantsAttention(layer: inp.layerIdx) {
            attended = Qwen4ForwardProbe.explicitAttention(
                Qwen4ForwardProbe.AttentionInputs(
                    queries: inp.qRot, keys: effKeys, values: effValues, scale: scale, mask: qsaMask
                ),
                layerIdx: inp.layerIdx,
                probe: probe
            )
        } else {
            attended = MLXFast.scaledDotProductAttention(
                queries: inp.qRot, keys: effKeys, values: effValues, scale: scale, mask: qsaMask
            )
        }
        if let probe = inp.probe {
            attended = Qwen4ForwardProbe.applyHeadMask(attended, layerIdx: inp.layerIdx, probe: probe)
        }
        let b = inp.hiddenStates.dim(0)
        let s = inp.hiddenStates.dim(1)
        let out = attended.transposed(0, 2, 1, 3).reshaped(b, s, numHeads * headDim)
        if indexer == nil, out.dtype == .bfloat16, Device.defaultDevice() == .cpu {
            let gated = out.asType(.float32) * sigmoid(inp.gate.asType(.float32))
            return oProj(gated.asType(out.dtype))
        }
        let gated = training ? (out * sigmoid(inp.gate)) : compiledQwen4MulSigmoid(out, inp.gate)
        return oProj(gated)
    }
}
