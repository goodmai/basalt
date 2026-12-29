import BasaltCore
import Foundation
import MLX
import MLXNN

package enum HYV4FlashMRoPE {
    package static func defaultPositions(batchSize: Int, seqLen: Int, offset: Int) -> MLXArray {
        guard batchSize > 0, seqLen > 0 else {
            return MLXArray.zeros([max(0, batchSize), max(0, seqLen)], type: Int32.self)
        }
        let row = MLXArray(Int32(offset) ..< Int32(offset + seqLen)).reshaped(1, seqLen)
        return batchSize == 1 ? row : broadcast(row, to: [batchSize, seqLen])
    }

    package static func apply(
        _ x: MLXArray,
        positions: MLXArray,
        mropeSection: [Int],
        theta: Float
    ) -> MLXArray {
        guard x.size > 0, x.ndim >= 2, x.dim(-1) >= 2 else { return x }
        let halfDim = x.dim(-1) / 2
        let ropeDim = halfDim * 2
        let angles = computeAngles(
            positions: positions,
            mropeSection: mropeSection,
            halfDim: halfDim,
            theta: theta
        )
        let cosRaw = MLX.cos(angles)
        let sinRaw = MLX.sin(angles)
        let (cosAligned, sinAligned) = alignTrig(cos: cosRaw, sin: sinRaw, targetNDim: x.ndim)
        let xf = x.asType(.float32)
        let x1 = xf[.ellipsis, ..<halfDim]
        let x2 = xf[.ellipsis, halfDim ..< ropeDim]
        let rotated = concatenated(
            [x1 * cosAligned - x2 * sinAligned, x2 * cosAligned + x1 * sinAligned],
            axis: -1
        )
        if ropeDim < x.dim(-1) {
            return concatenated([rotated, xf[.ellipsis, ropeDim...]], axis: -1).asType(x.dtype)
        }
        return rotated.asType(x.dtype)
    }

    private static func computeAngles(
        positions: MLXArray,
        mropeSection: [Int],
        halfDim: Int,
        theta: Float
    ) -> MLXArray {
        let ropeDim = halfDim * 2
        let base = Double(max(Float(1.0), theta))
        let invFreqs = (0 ..< halfDim).map { idx in
            Float(1.0 / pow(base, Double(2 * idx) / Double(ropeDim)))
        }
        let invFreq = MLXArray(invFreqs).reshaped(1, 1, halfDim)
        if positions.ndim == 3 && positions.dim(0) >= 3 {
            let p3 = positions.asType(.float32)
            let freqsT = p3[0].expandedDimensions(axis: -1) * invFreq
            let freqsH = p3[1].expandedDimensions(axis: -1) * invFreq
            let freqsW = p3[2].expandedDimensions(axis: -1) * invFreq
            let (maskH, maskW) = interleavedAxisMasks(mropeSection: mropeSection, halfDim: halfDim)
            return MLX.where(maskW, freqsW, MLX.where(maskH, freqsH, freqsT))
        }
        let pos2 = normalize1DPositions(positions)
        return pos2.asType(.float32).expandedDimensions(axis: -1) * invFreq
    }

    private static func normalize1DPositions(_ positions: MLXArray) -> MLXArray {
        if positions.ndim == 1 {
            return positions.reshaped(1, positions.dim(0))
        }
        if positions.ndim == 3 {
            return positions[0]
        }
        return positions
    }

    private static func alignTrig(
        cos: MLXArray,
        sin: MLXArray,
        targetNDim: Int
    ) -> (MLXArray, MLXArray) {
        if targetNDim == 4 {
            return (cos.expandedDimensions(axis: 1), sin.expandedDimensions(axis: 1))
        }
        if targetNDim == 2 {
            return (cos[0], sin[0])
        }
        return (cos, sin)
    }

    private static func interleavedAxisMasks(
        mropeSection: [Int],
        halfDim: Int
    ) -> (MLXArray, MLXArray) {
        var isH = [Bool](repeating: false, count: halfDim)
        var isW = [Bool](repeating: false, count: halfDim)
        let hCount = mropeSection.count >= 2 ? max(0, mropeSection[1]) : halfDim / 3
        let wCount = mropeSection.count >= 3 ? max(0, mropeSection[2]) : halfDim / 3
        for idx in 0 ..< hCount {
            let slot = 3 * idx + 1
            if slot < halfDim { isH[slot] = true }
        }
        for idx in 0 ..< wCount {
            let slot = 3 * idx + 2
            if slot < halfDim { isW[slot] = true }
        }
        return (MLXArray(isH).reshaped(1, 1, halfDim), MLXArray(isW).reshaped(1, 1, halfDim))
    }
}

package final class HYV4FlashCompressedIndexer: Module {
    package static let defaultMRoPESection: [Int] = [12, 10, 10]

    package let hiddenSize: Int
    package let config: HYV4FlashCompressedIndexerConfig
    package let numHeads: Int
    package let headDim: Int
    package let compressRatio: Int
    package let ropeHeadDim: Int
    package let ropeTheta: Float
    package let mropeSection: [Int]
    package let weightScale: Float

    @ModuleInfo(key: "query_projection") package var queryProjection: Linear
    @ModuleInfo(key: "key_gate_projection") package var keyGateProjection: Linear
    @ModuleInfo(key: "key_value_projection") package var keyValueProjection: Linear
    @ModuleInfo(key: "head_weight_projection") package var headWeightProjection: Linear
    @ModuleInfo(key: "token_key_projection") package var tokenKeyProjection: Linear
    @ModuleInfo(key: "token_key_norm") package var tokenKeyNorm: RMSNorm
    @ParameterInfo(key: "intra_group_ape") package var intraGroupAPE: MLXArray

    package init(
        hiddenSize: Int,
        config: HYV4FlashCompressedIndexerConfig,
        ropeTheta: Float = 10_000_000,
        mropeSection: [Int] = HYV4FlashCompressedIndexer.defaultMRoPESection,
        rmsNormEps: Float = 1e-5
    ) {
        let heads = max(1, config.numHeads)
        let dim = max(1, config.headDim)
        let ratio = max(1, config.compressRatio)
        self.hiddenSize = hiddenSize
        self.config = config
        self.numHeads = heads
        self.headDim = dim
        self.compressRatio = ratio
        self.ropeHeadDim = min(max(0, config.ropeHeadDim), dim)
        self.ropeTheta = ropeTheta
        self.mropeSection = mropeSection
        self.weightScale = 1.0 / Float(dim).squareRoot()
        self._queryProjection.wrappedValue = Linear(hiddenSize, heads * dim, bias: false)
        self._keyGateProjection.wrappedValue = Linear(hiddenSize, dim, bias: false)
        self._keyValueProjection.wrappedValue = Linear(hiddenSize, dim, bias: false)
        self._headWeightProjection.wrappedValue = Linear(hiddenSize, heads, bias: false)
        self._tokenKeyProjection.wrappedValue = Linear(hiddenSize, dim, bias: false)
        self._tokenKeyNorm.wrappedValue = RMSNorm(dimensions: dim, eps: rmsNormEps)
        self._intraGroupAPE.wrappedValue = MLXArray.zeros([ratio, dim], dtype: .float32)
        super.init()
    }
}

package struct HYV4FlashIndexerOutput {
    package let candidateIndices: MLXArray
    package let candidateMask: MLXArray

    package init(candidateIndices: MLXArray, candidateMask: MLXArray) {
        self.candidateIndices = candidateIndices
        self.candidateMask = candidateMask
    }
}

extension HYV4FlashCompressedIndexer {
    package func selectCandidates(
        queriesHidden: MLXArray,
        keysHidden: MLXArray,
        queryOffset: Int,
        positions: MLXArray? = nil
    ) -> HYV4FlashIndexerOutput {
        let batch = queriesHidden.dim(0)
        let tq = queriesHidden.dim(1)
        let tk = keysHidden.dim(1)
        guard batch > 0, tq > 0, tk > 0 else {
            return HYV4FlashIndexerOutput(
                candidateIndices: MLXArray.zeros([batch, tq, 0], type: Int32.self),
                candidateMask: MLXArray.zeros([batch, 1, tq, tk], dtype: .float32)
            )
        }
        guard config.candidateTopK > 0 else {
            return HYV4FlashIndexerOutput(
                candidateIndices: MLXArray.zeros([batch, tq, 0], type: Int32.self),
                candidateMask: MLXArray.zeros([batch, 1, tq, tk], dtype: .float32) + Float(-1e9)
            )
        }
        let resolvedPositions = resolvePositions(
            positions,
            batch: batch,
            tq: tq,
            tk: tk,
            queryOffset: queryOffset
        )
        let qRot = projectQueries(queriesHidden, positions: resolvedPositions.q)
        let headWeights = headWeightProjection(queriesHidden).asType(.float32) * weightScale
        let groupKeys = compressGroupKeys(keysHidden, positions: resolvedPositions.k)
        let selectedGroups = selectTopGroups(
            qRot: qRot,
            headWeights: headWeights,
            groupKeys: groupKeys,
            tk: tk,
            queryOffset: queryOffset
        )
        let tokenKeys = projectTokenKeys(keysHidden, positions: resolvedPositions.k)
        return selectTopTokens(
            qRot: qRot,
            headWeights: headWeights,
            tokenKeys: tokenKeys,
            selectedGroups: selectedGroups,
            queryOffset: queryOffset
        )
    }

    private func resolvePositions(
        _ positions: MLXArray?,
        batch: Int,
        tq: Int,
        tk: Int,
        queryOffset: Int
    ) -> (q: MLXArray, k: MLXArray) {
        guard let positions else {
            return (
                HYV4FlashMRoPE.defaultPositions(batchSize: batch, seqLen: tq, offset: queryOffset),
                HYV4FlashMRoPE.defaultPositions(batchSize: batch, seqLen: tk, offset: 0)
            )
        }
        let posLen = positions.dim(-1)
        if posLen == tk {
            if tq == tk && queryOffset == 0 {
                return (positions, positions)
            }
            if queryOffset >= 0 && queryOffset + tq <= tk {
                return (positions[.ellipsis, queryOffset ..< (queryOffset + tq)], positions)
            }
        }
        if posLen == tq {
            return (
                positions,
                HYV4FlashMRoPE.defaultPositions(batchSize: batch, seqLen: tk, offset: 0)
            )
        }
        return (
            HYV4FlashMRoPE.defaultPositions(batchSize: batch, seqLen: tq, offset: queryOffset),
            HYV4FlashMRoPE.defaultPositions(batchSize: batch, seqLen: tk, offset: 0)
        )
    }

    private func applyPartialMRoPE(_ x: MLXArray, positions: MLXArray) -> MLXArray {
        let ropeDim = (min(ropeHeadDim, x.dim(-1)) / 2) * 2
        guard ropeDim >= 2 else { return x }
        if ropeDim >= x.dim(-1) {
            return HYV4FlashMRoPE.apply(x, positions: positions, mropeSection: mropeSection, theta: ropeTheta)
        }
        let rotated = HYV4FlashMRoPE.apply(
            x[.ellipsis, ..<ropeDim],
            positions: positions,
            mropeSection: mropeSection,
            theta: ropeTheta
        )
        return concatenated([rotated, x[.ellipsis, ropeDim...]], axis: -1)
    }
}

extension HYV4FlashCompressedIndexer {
    private func projectQueries(_ queriesHidden: MLXArray, positions: MLXArray) -> MLXArray {
        let batch = queriesHidden.dim(0)
        let tq = queriesHidden.dim(1)
        let raw = queryProjection(queriesHidden)
            .reshaped(batch, tq, numHeads, headDim)
            .transposed(0, 2, 1, 3)
        return applyPartialMRoPE(raw, positions: positions)
            .transposed(0, 2, 1, 3)
            .asType(.float32)
    }

    private func compressGroupKeys(_ keysHidden: MLXArray, positions: MLXArray) -> MLXArray {
        let batch = keysHidden.dim(0)
        let tk = keysHidden.dim(1)
        let numGroups = (tk + compressRatio - 1) / compressRatio
        let padCount = numGroups * compressRatio - tk
        var values = keyValueProjection(keysHidden).asType(.float32)
        var gates = config.keyPooling.lowercased() == "mean"
            ? MLXArray.ones([batch, tk, headDim], dtype: .float32)
            : sigmoid(keyGateProjection(keysHidden).asType(.float32))
        if padCount > 0 {
            let valuePad = MLXArray.zeros([batch, padCount, headDim], dtype: .float32)
            let gatePad = MLXArray.zeros([batch, padCount, headDim], dtype: .float32)
            values = concatenated([values, valuePad], axis: 1)
            gates = concatenated([gates, gatePad], axis: 1)
        }
        let groupedValues = values.reshaped(batch, numGroups, compressRatio, headDim)
        let groupedGates = gates.reshaped(batch, numGroups, compressRatio, headDim)
        let enriched = config.intraGroupAPE
            ? (groupedValues + intraGroupAPE.asType(.float32).reshaped(1, 1, compressRatio, headDim))
            : groupedValues
        let numerator = (groupedGates * enriched).sum(axis: 2)
        let denominator = maximum(groupedGates.sum(axis: 2), MLXArray(Float(1e-6)))
        let pooled = numerator / denominator
        let groupStarts = MLXArray((0 ..< numGroups).map { Int32($0 * compressRatio) })
        let groupPositions = take(positions, groupStarts, axis: -1)
        return applyPartialMRoPE(pooled.expandedDimensions(axis: 1), positions: groupPositions)
            .squeezed(axis: 1)
            .asType(.float32)
    }

    private func projectTokenKeys(_ keysHidden: MLXArray, positions: MLXArray) -> MLXArray {
        let normed = tokenKeyNorm(tokenKeyProjection(keysHidden))
        return applyPartialMRoPE(normed.expandedDimensions(axis: 1), positions: positions)
            .squeezed(axis: 1)
            .asType(.float32)
    }

    private func selectTopGroups(
        qRot: MLXArray,
        headWeights: MLXArray,
        groupKeys: MLXArray,
        tk: Int,
        queryOffset: Int
    ) -> MLXArray {
        let batch = qRot.dim(0)
        let tq = qRot.dim(1)
        let numGroups = groupKeys.dim(1)
        let qFlat = qRot.reshaped(batch, tq * numHeads, headDim)
        let dots = matmul(qFlat, groupKeys.swappedAxes(-1, -2))
            .reshaped(batch, tq, numHeads, numGroups)
        let rawScores = (dots * headWeights.expandedDimensions(axis: -1)).sum(axis: 2)
        let finiteScores = MLX.where(MLX.isFinite(rawScores), rawScores, MLXArray(Float(0)))
        let qPos = MLXArray(Int32(queryOffset) ..< Int32(queryOffset + tq)).reshaped(1, tq, 1)
        let groupStarts = MLXArray(Int32(0) ..< Int32(numGroups)).reshaped(1, 1, numGroups) * Int32(compressRatio)
        let reachable = broadcast(groupStarts .<= qPos, to: [batch, tq, numGroups])
        let maskedScores = MLX.where(reachable, finiteScores, MLXArray(-Float.infinity))
        let requiredGroups = config.candidateTopK >= tk ? numGroups : max(1, config.groupTopK)
        let kGroups = min(requiredGroups, numGroups)
        return BlockSparseRoutingMetal.deterministicTopIndices(maskedScores, k: kGroups)
    }

    private func selectTopTokens(
        qRot: MLXArray,
        headWeights: MLXArray,
        tokenKeys: MLXArray,
        selectedGroups: MLXArray,
        queryOffset: Int
    ) -> HYV4FlashIndexerOutput {
        let batch = qRot.dim(0)
        let tq = qRot.dim(1)
        let tk = tokenKeys.dim(1)
        let kGroups = selectedGroups.dim(2)
        let expandedCount = kGroups * compressRatio
        let intraOffsets = MLXArray(Int32(0) ..< Int32(compressRatio)).reshaped(1, 1, 1, compressRatio)
        let candTokIdx = (selectedGroups.expandedDimensions(axis: -1) * Int32(compressRatio) + intraOffsets)
            .reshaped(batch, tq, expandedCount)
        let qPos = MLXArray(Int32(queryOffset) ..< Int32(queryOffset + tq)).reshaped(1, tq, 1)
        let candValid = (candTokIdx .>= Int32(0)) .&& (candTokIdx .< Int32(tk)) .&& (candTokIdx .<= qPos)
        let safeCandIdx = MLX.where(candValid, candTokIdx, MLXArray(Int32(0)))
        let gatherIdx = stopGradient(safeCandIdx.reshaped(batch, tq * expandedCount, 1))
        let gatheredK = takeAlong(tokenKeys, gatherIdx, axis: 1)
            .reshaped(batch, tq, expandedCount, headDim)
        let tokenDots = matmul(qRot, gatheredK.swappedAxes(-1, -2))
        let rawScores = (tokenDots * headWeights.expandedDimensions(axis: -1)).sum(axis: 2)
        let finiteScores = MLX.where(MLX.isFinite(rawScores), rawScores, MLXArray(Float(0)))
        let maskedScores = MLX.where(candValid, finiteScores, MLXArray(-Float.infinity))
        let kFinal = min(max(0, config.candidateTopK), min(tk, expandedCount))
        let topLocal = BlockSparseRoutingMetal.deterministicTopIndices(maskedScores, k: kFinal)
        let chosenTokIdx = takeAlong(candTokIdx, topLocal, axis: -1)
        let chosenValid = takeAlong(candValid, topLocal, axis: -1)
        let candidateIndices = MLX.where(chosenValid, chosenTokIdx, MLXArray(Int32(-1)))
        let candidateMask = buildAdditiveMask(
            chosenTokIdx: chosenTokIdx,
            chosenValid: chosenValid,
            tk: tk,
            qPos: qPos
        )
        return HYV4FlashIndexerOutput(candidateIndices: candidateIndices, candidateMask: candidateMask)
    }

    private func buildAdditiveMask(
        chosenTokIdx: MLXArray,
        chosenValid: MLXArray,
        tk: Int,
        qPos: MLXArray
    ) -> MLXArray {
        let batch = chosenTokIdx.dim(0)
        let tq = chosenTokIdx.dim(1)
        guard chosenTokIdx.dim(2) > 0 else {
            return MLXArray.zeros([batch, 1, tq, tk], dtype: .float32) + Float(-1e9)
        }
        let scatterIdx = MLX.where(chosenValid, chosenTokIdx, MLXArray(Int32(tk)))
        let selectedPadded = MLXArray.zeros([batch, tq, tk + 1], dtype: .bool)
        let selected = putAlong(selectedPadded, scatterIdx, values: chosenValid, axis: -1)[0..., 0..., ..<tk]
        let kPos = MLXArray(Int32(0) ..< Int32(tk)).reshaped(1, 1, tk)
        let causalValid = selected .&& (kPos .<= qPos)
        return MLX.where(causalValid, MLXArray(Float(0)), MLXArray(Float(-1e9)))
            .expandedDimensions(axis: 1)
    }
}
