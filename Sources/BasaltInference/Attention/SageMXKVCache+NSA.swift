import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension SageMXKVCache {
    static func canRunNSA(keys: MLXArray, topBlocks: Int, indexedBlocks: Int) -> Bool {
        keys.dim(2) >= Self.minTokensForKernel && topBlocks > 0 && indexedBlocks > topBlocks + 2
    }

    func indexNSACentroids(keys: MLXArray, values: MLXArray) {
        let complete = offset / Self.blockTokens
        guard complete > indexedBlocks else { return }
        let newBlocks = complete - indexedBlocks
        let start = indexedBlocks * Self.blockTokens
        let end = complete * Self.blockTokens
        let kSlice = keys[.ellipsis, start ..< end, 0...]
            .asType(.float32)
            .reshaped(keys.dim(0), keys.dim(1), newBlocks, Self.blockTokens, keys.dim(3))
        let vSlice = values[.ellipsis, start ..< end, 0...]
            .asType(.float32)
            .reshaped(values.dim(0), values.dim(1), newBlocks, Self.blockTokens, values.dim(3))
        let kMean = mean(kSlice, axis: 3)
        let vMean = mean(vSlice, axis: 3)
        centroids = centroids.map { concatenated([$0, kMean], axis: 2) } ?? kMean
        valueCentroids = valueCentroids.map { concatenated([$0, vMean], axis: 2) } ?? vMean
        indexedBlocks = complete
    }

    func nsaAttention(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        config: BlockSparseRoutingMetal.Config,
        learnedCompression: NSACompressionMLP? = nil,
        branchGates: MLXArray? = nil
    ) -> MLXArray {
        let qOffset = max(0, keys.dim(2) - queries.dim(2))
        if let learnedCompression {
            precondition(learnedCompression.headDim == keys.dim(-1))
            if learnedCompression.blockStride < learnedCompression.blockSize {
                return nsaStridedLearnedAttention(
                    queries: queries,
                    keys: keys,
                    values: values,
                    config: config,
                    learnedCompression: learnedCompression,
                    branchGates: branchGates
                )
            }
            let (kComp, vComp) = learnedCompression.compressUnchecked(keys: keys, values: values)
            let precomputed = BlockSparseRoutingMetal.PrecomputedCentroids(
                keys: kComp,
                values: vComp,
                blockSize: learnedCompression.blockSize,
                qOffset: qOffset)
            return BlockSparseRoutingMetal.nsaThreeBranchAttentionWithCentroids(
                q: queries,
                k: keys,
                v: values,
                centroids: precomputed,
                config: config,
                gateTensor: branchGates)
        }
        let (kComp, vComp) = nsaCentroidsWithTail(keys: keys, values: values)
        let precomputed = BlockSparseRoutingMetal.PrecomputedCentroids(
            keys: kComp,
            values: vComp,
            blockSize: Self.blockTokens,
            qOffset: qOffset)
        return BlockSparseRoutingMetal.nsaThreeBranchAttentionWithCentroids(
            q: queries,
            k: keys,
            v: values,
            centroids: precomputed,
            config: config,
            gateTensor: branchGates)
    }

    func nsaCentroidsWithTail(keys: MLXArray, values: MLXArray) -> (keys: MLXArray, values: MLXArray) {
        let fullEnd = indexedBlocks * Self.blockTokens
        guard let kFull = centroids, let vFull = valueCentroids else {
            let kAll = BlockSparseRoutingMetal.blockCentroids(
                keys.asType(.float32).reshaped(keys.dim(0) * keys.dim(1), keys.dim(2), keys.dim(3)),
                blockSize: Self.blockTokens)
            let vAll = BlockSparseRoutingMetal.blockCentroids(
                values.asType(.float32).reshaped(values.dim(0) * values.dim(1), values.dim(2), values.dim(3)),
                blockSize: Self.blockTokens)
            return (kAll, vAll)
        }
        guard offset > fullEnd else {
            return (kFull, vFull)
        }
        let kTail = mean(keys[.ellipsis, fullEnd ..< offset, 0...].asType(.float32), axis: 2, keepDims: true)
        let vTail = mean(values[.ellipsis, fullEnd ..< offset, 0...].asType(.float32), axis: 2, keepDims: true)
        return (concatenated([kFull, kTail], axis: 2), concatenated([vFull, vTail], axis: 2))
    }
}

extension SageMXKVCache {
    private func nsaStridedLearnedAttention(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        config: BlockSparseRoutingMetal.Config,
        learnedCompression: NSACompressionMLP,
        branchGates: MLXArray?
    ) -> MLXArray {
        let origType = queries.dtype
        let batch = queries.dim(0)
        let qHeads = queries.dim(1)
        let kvHeads = keys.dim(1)
        let lQ = queries.dim(2)
        let lK = keys.dim(2)
        let d = queries.dim(3)
        guard lQ > 0, lK > 0 else { return MLXArray.zeros(queries.shape, dtype: origType) }
        let qOffset = max(0, lK - lQ)
        let totalKV = batch * kvHeads
        let qGrouped = queries.asType(.float32).reshaped(totalKV, qHeads / kvHeads, lQ, d)
        let (kComp, vComp) = learnedCompression.compressUnchecked(keys: keys, values: values)
        let (outComp, pCmp, hasComp) = stridedCompressedBranch(
            qGrouped: qGrouped,
            kComp: kComp.asType(.float32).reshaped(totalKV, -1, d),
            vComp: vComp.asType(.float32).reshaped(totalKV, -1, d),
            compression: learnedCompression,
            config: config,
            lK: lK
        )
        let selWeights = mapStridedSelectionWeights(pCmp: pCmp, lK: lK, compression: learnedCompression)
        let selected = BlockSparseRoutingMetal.selectNSABlocks(
            compWeights: selWeights,
            blockSize: learnedCompression.blockSize,
            topBlocks: config.topBlocks,
            lK: lK,
            causal: config.causal,
            qOffset: qOffset
        )
        let outSel = BlockSparseRoutingMetal.sparseSelectedAttention(
            q: queries,
            k: keys,
            v: values,
            selectedBlocks: selected,
            options: BlockSparseRoutingMetal.SparseOptions(
                blockSize: learnedCompression.blockSize,
                scale: config.scale,
                causal: config.causal,
                qOffset: qOffset
            )
        ).asType(.float32).reshaped(batch * qHeads, lQ, d)
        let outWin = BlockSparseRoutingMetal.windowBranch(
            qGrouped: qGrouped, k: keys, v: values, config: config, qOffset: qOffset)
        return BlockSparseRoutingMetal.combineBranches(
            comp: outComp, sel: outSel, win: outWin,
            hasCompressed: hasComp, config: config, gateTensor: branchGates
        ).reshaped(queries.shape).asType(origType)
    }

    private func mapStridedSelectionWeights(
        pCmp: MLXArray,
        lK: Int,
        compression: NSACompressionMLP
    ) -> MLXArray {
        let numComp = pCmp.dim(3)
        let numSel = (lK + compression.blockSize - 1) / compression.blockSize
        guard let overlapHost = try? NSALearnedCore.blockOverlapWeights(
            seqLen: lK, blockSize: compression.blockSize, stride: compression.blockStride
        ), overlapHost.count == numComp * numSel else {
            return pCmp
        }
        return matmul(stopGradient(pCmp), MLXArray(overlapHost, [numComp, numSel]))
    }

    private func stridedCompressedBranch(
        qGrouped: MLXArray,
        kComp: MLXArray,
        vComp: MLXArray,
        compression: NSACompressionMLP,
        config: BlockSparseRoutingMetal.Config,
        lK: Int
    ) -> (output: MLXArray, weights: MLXArray, hasCompressed: MLXArray) {
        let totalQ = qGrouped.dim(0) * qGrouped.dim(1)
        let lQ = qGrouped.dim(2)
        let d = qGrouped.dim(3)
        let numBlocks = kComp.dim(1)
        let qOffset = max(0, lK - lQ)
        let logits = matmul(qGrouped, kComp.expandedDimensions(axis: 1).swappedAxes(-1, -2)) * config.scale
        let weights: MLXArray
        let hasCompressed: MLXArray
        if config.causal {
            let qPos = MLXArray(Int32(qOffset) ..< Int32(qOffset + lQ)).reshaped(1, 1, lQ, 1)
            let blockIds = MLXArray(Int32(0) ..< Int32(numBlocks)).reshaped(1, 1, 1, numBlocks)
            let blockEnd = MLX.minimum(
                blockIds * Int32(compression.blockStride) + Int32(compression.blockSize),
                MLXArray(Int32(lK))
            ) - Int32(1)
            let valid = blockEnd .<= qPos
            hasCompressed = valid.any(axis: -1, keepDims: true).reshaped(1, lQ, 1)
            weights = NSALearnedAttention.maskedSoftmax(logits, valid: valid)
        } else {
            hasCompressed = MLXArray(numBlocks > 0).reshaped(1, 1, 1)
            weights = NSALearnedAttention.maskedSoftmax(logits, valid: logits .!= MLXArray(-Float.infinity))
        }
        let output = matmul(weights, vComp.expandedDimensions(axis: 1)).reshaped(totalQ, lQ, d)
        return (output, weights, hasCompressed)
    }
}
