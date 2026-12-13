import BasaltCore
import Foundation
import MLX

package struct NSADSALongContextConfig: Sendable, Codable, Equatable {
    package var queryChunkSize: Int
    package var scoreElementBudget: Int
    package var qOffset: Int?

    package init(queryChunkSize: Int = 256, scoreElementBudget: Int = 2_097_152, qOffset: Int? = nil) {
        self.queryChunkSize = max(1, queryChunkSize)
        self.scoreElementBudget = max(1, scoreElementBudget)
        self.qOffset = qOffset
    }
}

package enum DSALongContextIndexer {
    package static func selectTopKChunked(
        q: MLXArray,
        k: MLXArray,
        weights: MLXArray,
        topK: Int,
        options: DSALightningIndexerMetal.ScoreOptions = .init(),
        chunkConfig: NSADSALongContextConfig = .init()
    ) -> (indices: MLXArray, scores: MLXArray?) {
        let batch = q.dim(0)
        let lQ = q.dim(1)
        let lK = k.dim(1)
        let kSel = min(max(0, topK), lK)
        guard batch > 0, lQ > 0, lK > 0, kSel > 0 else {
            return (MLXArray.zeros([batch, lQ, kSel], type: Int32.self), nil)
        }
        let baseOffset = options.qOffset ?? max(0, lK - lQ)
        let elements = batch * lQ * lK
        if elements <= chunkConfig.scoreElementBudget || lQ <= chunkConfig.queryChunkSize {
            let scores = DSALightningIndexerMetal.score(q: q, k: k, weights: weights, options: options)
            let idx = DSALightningIndexerMetal.selectTopK(
                scores: scores, topK: topK, causal: options.causal, qOffset: baseOffset)
            return (idx, scores)
        }
        let tile = chunkConfig.queryChunkSize
        var parts: [MLXArray] = []
        parts.reserveCapacity((lQ + tile - 1) / tile)
        var start = 0
        while start < lQ {
            let end = min(start + tile, lQ)
            let qSlice = q[0..., start ..< end, 0..., 0...]
            let wSlice = weights[0..., start ..< end, 0...]
            let tileOpts = DSALightningIndexerMetal.ScoreOptions(
                causal: options.causal, qOffset: baseOffset + start, useMetal: options.useMetal)
            let tileScores = DSALightningIndexerMetal.score(q: qSlice, k: k, weights: wSlice, options: tileOpts)
            let tileIdx = DSALightningIndexerMetal.selectTopK(
                scores: tileScores, topK: topK, causal: options.causal, qOffset: baseOffset + start)
            parts.append(tileIdx)
            start = end
        }
        return (concatenated(parts, axis: 1), nil)
    }
}

package enum NSALongContextRouter {
    package struct BranchOutputs {
        package let compressed: MLXArray
        package let selected: MLXArray
        package let window: MLXArray
        package let combined: MLXArray
    }

    package static func threeBranchAttentionChunked(
        q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        config: BlockSparseRoutingMetal.Config,
        gateTensor: MLXArray? = nil,
        chunkConfig: NSADSALongContextConfig = .init()
    ) -> MLXArray {
        let lQ = q.dim(-2)
        let lK = k.dim(-2)
        guard lQ > 0, lK > 0 else {
            return MLXArray.zeros(q.shape, dtype: q.dtype)
        }
        let baseOffset = chunkConfig.qOffset ?? max(0, lK - lQ)
        let tile = chunkConfig.queryChunkSize
        let numBlocks = (lK + config.blockSize - 1) / max(1, config.blockSize)
        if lQ <= tile || lQ * max(numBlocks, config.slidingWindow) <= chunkConfig.scoreElementBudget {
            return BlockSparseRoutingMetal.nsaThreeBranchAttention(
                q: q, k: k, v: v, config: config, gateTensor: gateTensor, qOffset: baseOffset)
        }
        let is4D = q.ndim == 4
        let batch = is4D ? q.dim(0) : 1
        let kvHeads = k.ndim == 4 ? k.dim(1) : k.dim(0)
        let d = q.dim(-1)
        let kCent = BlockSparseRoutingMetal.blockCentroids(
            k.asType(.float32).reshaped(batch * kvHeads, lK, d), blockSize: config.blockSize)
        let vCent = BlockSparseRoutingMetal.blockCentroids(
            v.asType(.float32).reshaped(batch * kvHeads, lK, d), blockSize: config.blockSize)
        var outputs: [MLXArray] = []
        outputs.reserveCapacity((lQ + tile - 1) / tile)
        var start = 0
        while start < lQ {
            let end = min(start + tile, lQ)
            let qTile = sliceQuery(q, range: start ..< end)
            let gateTile = gateTensor.map { sliceGate($0, range: start ..< end) }
            let centroids = BlockSparseRoutingMetal.PrecomputedCentroids(
                keys: kCent, values: vCent, blockSize: config.blockSize, qOffset: baseOffset + start)
            outputs.append(BlockSparseRoutingMetal.nsaThreeBranchAttentionWithCentroids(
                q: qTile, k: k, v: v, centroids: centroids, config: config, gateTensor: gateTile))
            start = end
        }
        return concatenated(outputs, axis: -2)
    }

    package static func branchOutputs(
        q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        config: BlockSparseRoutingMetal.Config,
        qOffset: Int? = nil
    ) -> BranchOutputs {
        let baseOffset = qOffset ?? max(0, k.dim(-2) - q.dim(-2))
        var compCfg = config
        compCfg.compressionGate = 1
        compCfg.selectionGate = 0
        compCfg.windowGate = 0
        var selCfg = config
        selCfg.compressionGate = 0
        selCfg.selectionGate = 1
        selCfg.windowGate = 0
        var winCfg = config
        winCfg.compressionGate = 0
        winCfg.selectionGate = 0
        winCfg.windowGate = 1
        return BranchOutputs(
            compressed: BlockSparseRoutingMetal.nsaThreeBranchAttention(q: q, k: k, v: v, config: compCfg, qOffset: baseOffset),
            selected: BlockSparseRoutingMetal.nsaThreeBranchAttention(q: q, k: k, v: v, config: selCfg, qOffset: baseOffset),
            window: BlockSparseRoutingMetal.nsaThreeBranchAttention(q: q, k: k, v: v, config: winCfg, qOffset: baseOffset),
            combined: BlockSparseRoutingMetal.nsaThreeBranchAttention(q: q, k: k, v: v, config: config, qOffset: baseOffset))
    }

    private static func sliceQuery(_ q: MLXArray, range: Range<Int>) -> MLXArray {
        q.ndim == 4 ? q[0..., 0..., range, 0...] : q[0..., range, 0...]
    }

    private static func sliceGate(_ gate: MLXArray, range: Range<Int>) -> MLXArray {
        gate.ndim == 4 ? gate[0..., 0..., range, 0...] : gate[0..., range, 0...]
    }
}
