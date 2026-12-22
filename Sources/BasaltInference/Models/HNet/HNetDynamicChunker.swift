import BasaltCore
import Foundation
import MLX
import MLXNN

public struct HNetRoutingOutput {
    public let boundaryProbabilities: MLXArray
    public let hardMask: MLXArray
    public let lastKey: MLXArray
    public let ratioLoss: MLXArray
    public let boundaryFraction: MLXArray

    public init(
        boundaryProbabilities: MLXArray,
        hardMask: MLXArray,
        lastKey: MLXArray,
        ratioLoss: MLXArray,
        boundaryFraction: MLXArray
    ) {
        self.boundaryProbabilities = boundaryProbabilities
        self.hardMask = hardMask
        self.lastKey = lastKey
        self.ratioLoss = ratioLoss
        self.boundaryFraction = boundaryFraction
    }
}

public struct HNetChunkedSequence {
    public let selectedHidden: MLXArray
    public let selectedProbabilities: MLXArray
    public let tokenToChunkIndex: MLXArray
    public let selectedCount: Int
    public let perBatchCounts: [Int]

    public init(
        selectedHidden: MLXArray,
        selectedProbabilities: MLXArray,
        tokenToChunkIndex: MLXArray,
        selectedCount: Int,
        perBatchCounts: [Int]
    ) {
        self.selectedHidden = selectedHidden
        self.selectedProbabilities = selectedProbabilities
        self.tokenToChunkIndex = tokenToChunkIndex
        self.selectedCount = selectedCount
        self.perBatchCounts = perBatchCounts
    }
}

public struct HNetDeChunkState {
    public var emaState: MLXArray?
    public var selectedOutput: MLXArray?

    public init(emaState: MLXArray? = nil, selectedOutput: MLXArray? = nil) {
        self.emaState = emaState
        self.selectedOutput = selectedOutput
    }
}

public struct HNetDeChunkResult {
    public let output: MLXArray
    public let nextState: HNetDeChunkState

    public init(output: MLXArray, nextState: HNetDeChunkState) {
        self.output = output
        self.nextState = nextState
    }
}

public final class HNetRoutingModule: Module {
    public let dModel: Int
    public let targetRatio: Double

    @ModuleInfo(key: "q_proj_layer") public var qProj: Linear
    @ModuleInfo(key: "k_proj_layer") public var kProj: Linear

    public init(dModel: Int, targetRatio: Double = 4.0) {
        self.dModel = dModel
        self.targetRatio = targetRatio
        self._qProj.wrappedValue = Linear(dModel, dModel, bias: false)
        self._kProj.wrappedValue = Linear(dModel, dModel, bias: false)
        super.init()
    }

    public func callAsFunction(
        _ hiddenStates: MLXArray,
        previousKey: MLXArray? = nil,
        forceFirstBoundary: Bool = true
    ) -> HNetRoutingOutput {
        let batch = hiddenStates.dim(0)
        let seqLen = hiddenStates.dim(1)
        let dim = hiddenStates.dim(2)
        guard seqLen > 0 else {
            return emptyRouting(batch: batch, dim: dim, previousKey: previousKey)
        }
        let q = Self.l2Normalize(qProj(hiddenStates).asType(.float32))
        let k = Self.l2Normalize(kProj(hiddenStates).asType(.float32))
        let lastKey = k[0..., (seqLen - 1) ..< seqLen, 0...]
        let probs = computeBoundaryProbabilities(
            q: q,
            k: k,
            previousKey: previousKey,
            forceFirstBoundary: forceFirstBoundary
        )
        let hardMask = probs .>= Float(0.5)
        let f = stopGradient(hardMask.asType(.float32)).mean()
        let g = probs.mean()
        let ratioLoss = Self.computeRatioLossTensor(
            boundaryFraction: f,
            meanProbability: g,
            targetRatio: targetRatio
        )
        return HNetRoutingOutput(
            boundaryProbabilities: probs,
            hardMask: hardMask,
            lastKey: lastKey,
            ratioLoss: ratioLoss,
            boundaryFraction: f
        )
    }

    private func computeBoundaryProbabilities(
        q: MLXArray,
        k: MLXArray,
        previousKey: MLXArray?,
        forceFirstBoundary: Bool
    ) -> MLXArray {
        let batch = q.dim(0)
        let seqLen = q.dim(1)
        if let previousKey {
            let prev = previousKey.asType(.float32)
            let shifted = seqLen > 1
                ? concatenated([prev, k[0..., ..<(seqLen - 1), 0...]], axis: 1)
                : prev
            let cosSim = (q * shifted).sum(axis: -1)
            return MLX.clip(Float(0.5) * (Float(1.0) - cosSim), min: Float(0.0), max: Float(1.0))
        }
        let firstVal: Float = forceFirstBoundary ? 1.0 : 0.5
        let firstProb = MLXArray.full([batch, 1], values: MLXArray(firstVal))
        guard seqLen > 1 else { return firstProb }
        let cosTail = (q[0..., 1..., 0...] * k[0..., ..<(seqLen - 1), 0...]).sum(axis: -1)
        let tailProbs = MLX.clip(Float(0.5) * (Float(1.0) - cosTail), min: Float(0.0), max: Float(1.0))
        return concatenated([firstProb, tailProbs], axis: 1)
    }

    private func emptyRouting(batch: Int, dim: Int, previousKey: MLXArray?) -> HNetRoutingOutput {
        let fallbackKey = previousKey ?? MLXArray.zeros([batch, 1, dim], dtype: .float32)
        return HNetRoutingOutput(
            boundaryProbabilities: MLXArray.zeros([batch, 0], dtype: .float32),
            hardMask: MLXArray.zeros([batch, 0], dtype: .bool),
            lastKey: fallbackKey,
            ratioLoss: MLXArray(Float(0.0)),
            boundaryFraction: MLXArray(Float(0.0))
        )
    }

    package static func l2Normalize(_ tensor: MLXArray) -> MLXArray {
        let normSq = (tensor * tensor).sum(axis: -1, keepDims: true)
        let denom = sqrt(MLX.maximum(normSq, MLXArray(Float(1e-12))))
        return tensor / denom
    }

    package static func computeRatioLossTensor(
        boundaryFraction: MLXArray,
        meanProbability: MLXArray,
        targetRatio: Double
    ) -> MLXArray {
        guard HNetRoutingCore.isSupportedRatio(targetRatio) else {
            return MLXArray(Float(0.0))
        }
        let excess = targetRatio - 1
        let scale = Float(targetRatio / excess)
        let termA = Float(excess) * boundaryFraction * meanProbability
        let termB = (Float(1.0) - boundaryFraction) * (Float(1.0) - meanProbability)
        return scale * (termA + termB)
    }
}

public final class HNetChunkLayer: Module {
    public override init() {
        super.init()
    }

    public func callAsFunction(
        _ hiddenStates: MLXArray,
        routing: HNetRoutingOutput
    ) -> HNetChunkedSequence {
        let batch = hiddenStates.dim(0)
        let seqLen = hiddenStates.dim(1)
        let dim = hiddenStates.dim(2)
        guard seqLen > 0 else {
            return emptyChunked(batch: batch, seqLen: 0, dim: dim, dtype: hiddenStates.dtype)
        }
        let maskInts = routing.hardMask.asType(.int32)
        eval(maskInts)
        let flatMask = maskInts.asArray(Int32.self)
        let plan = buildSelectionPlan(flatMask: flatMask, batch: batch, seqLen: seqLen)
        guard plan.maxSelected > 0 else {
            return emptyChunked(batch: batch, seqLen: seqLen, dim: dim, dtype: hiddenStates.dtype)
        }
        let gatherIdx2D = MLXArray(plan.paddedSelectedIndices).reshaped(batch, plan.maxSelected)
        let gatherIdx3D = broadcast(
            gatherIdx2D.expandedDimensions(axis: -1),
            to: [batch, plan.maxSelected, dim]
        )
        let selectedHidden = takeAlong(hiddenStates, gatherIdx3D, axis: 1)
        let selectedProbs = takeAlong(routing.boundaryProbabilities, gatherIdx2D, axis: 1)
        let tokenToChunk = MLXArray(plan.tokenToChunk).reshaped(batch, seqLen)
        return HNetChunkedSequence(
            selectedHidden: selectedHidden,
            selectedProbabilities: selectedProbs,
            tokenToChunkIndex: tokenToChunk,
            selectedCount: plan.maxSelected,
            perBatchCounts: plan.perBatchCounts
        )
    }

    private struct SelectionPlan {
        let maxSelected: Int
        let perBatchCounts: [Int]
        let paddedSelectedIndices: [Int32]
        let tokenToChunk: [Int32]
    }

    private func buildSelectionPlan(
        flatMask: [Int32],
        batch: Int,
        seqLen: Int
    ) -> SelectionPlan {
        var perBatchSelected: [[Int32]] = []
        var tokenToChunk: [Int32] = []
        perBatchSelected.reserveCapacity(batch)
        tokenToChunk.reserveCapacity(batch * seqLen)
        var maxSelected = 0
        for bi in 0 ..< batch {
            let rowBase = bi * seqLen
            var indices: [Int32] = []
            var chunkCursor: Int32 = -1
            for ti in 0 ..< seqLen {
                if flatMask[rowBase + ti] != 0 {
                    chunkCursor += 1
                    indices.append(Int32(ti))
                }
                tokenToChunk.append(chunkCursor)
            }
            if indices.count > maxSelected {
                maxSelected = indices.count
            }
            perBatchSelected.append(indices)
        }
        var padded: [Int32] = []
        padded.reserveCapacity(batch * maxSelected)
        for indices in perBatchSelected {
            let fallback: Int32 = indices.last ?? 0
            for slot in 0 ..< maxSelected {
                padded.append(slot < indices.count ? indices[slot] : fallback)
            }
        }
        return SelectionPlan(
            maxSelected: maxSelected,
            perBatchCounts: perBatchSelected.map(\.count),
            paddedSelectedIndices: padded,
            tokenToChunk: tokenToChunk
        )
    }

    private func emptyChunked(
        batch: Int,
        seqLen: Int,
        dim: Int,
        dtype: DType
    ) -> HNetChunkedSequence {
        HNetChunkedSequence(
            selectedHidden: MLXArray.zeros([batch, 0, dim], dtype: dtype),
            selectedProbabilities: MLXArray.zeros([batch, 0], dtype: .float32),
            tokenToChunkIndex: MLXArray.full([batch, seqLen], values: MLXArray(Int32(-1))),
            selectedCount: 0,
            perBatchCounts: Array(repeating: 0, count: batch)
        )
    }
}

public final class HNetDeChunkLayer: Module {
    public let dModel: Int

    @ModuleInfo(key: "residual_proj") public var residualProj: Linear

    public init(dModel: Int) {
        self.dModel = dModel
        self._residualProj.wrappedValue = Linear(dModel, dModel, bias: false)
        super.init()
    }

    public func callAsFunction(
        chunkOutputs: MLXArray,
        chunked: HNetChunkedSequence,
        routing: HNetRoutingOutput,
        residual: MLXArray,
        state: HNetDeChunkState = HNetDeChunkState()
    ) -> HNetDeChunkResult {
        let batch = residual.dim(0)
        let seqLen = residual.dim(1)
        guard seqLen > 0 else {
            return HNetDeChunkResult(output: residual, nextState: state)
        }
        let prevSelected = state.selectedOutput ?? MLXArray.zeros([batch, 1, dModel], dtype: residual.dtype)
        let table = chunked.selectedCount > 0
            ? concatenated([prevSelected.asType(residual.dtype), chunkOutputs.asType(residual.dtype)], axis: 1)
            : prevSelected.asType(residual.dtype)
        let shiftedIdx = (chunked.tokenToChunkIndex + Int32(1)).expandedDimensions(axis: -1)
        let expandedSelected = takeAlong(table, broadcast(shiftedIdx, to: [batch, seqLen, dModel]), axis: 1)
        let lastIdx = MLXArray(chunked.perBatchCounts.map(Int32.init)).reshaped(batch, 1, 1)
        let nextSelected = takeAlong(table, broadcast(lastIdx, to: [batch, 1, dModel]), axis: 1)
        let (upsampled, nextEMA) = HNetBoundaryEMA.apply(
            selected: expandedSelected, probabilities: routing.boundaryProbabilities,
            boundaries: HNetBoundaryEMA.boundaries(chunked.tokenToChunkIndex), initial: state.emaState
        )
        let output = residualProj(residual) + upsampled.asType(residual.dtype)
        let nextState = HNetDeChunkState(
            emaState: stopGradient(nextEMA),
            selectedOutput: stopGradient(nextSelected)
        )
        return HNetDeChunkResult(output: output, nextState: nextState)
    }
}

enum HNetBoundaryEMA {
    static func boundaries(_ indices: MLXArray) -> MLXArray {
        let count = indices.dim(1)
        guard count > 0 else { return MLXArray.zeros(indices.shape, dtype: .bool) }
        let first = indices[0..., 0 ..< 1] .>= Int32(0)
        guard count > 1 else { return first }
        let advances = indices[0..., 1...] .> indices[0..., ..<(count - 1)]
        return concatenated([first, advances], axis: 1)
    }

    static func apply(
        selected: MLXArray, probabilities: MLXArray, boundaries: MLXArray, initial: MLXArray? = nil
    ) -> (upsampled: MLXArray, finalEMA: MLXArray) {
        var ema = initial?.asType(.float32) ?? MLXArray.zeros([selected.dim(0), 1, selected.dim(2)], dtype: .float32)
        let length = selected.dim(1)
        guard length > 0 else { return (MLXArray.zeros(selected.shape, dtype: .float32), ema) }
        let p = probabilities.asType(.float32)
        let confidence = MLX.where(boundaries, p, Float(1) - p)
        let steScale = (confidence + stopGradient(Float(1) - confidence)).expandedDimensions(axis: -1)
        let active = boundaries.expandedDimensions(axis: -1)
        let values = MLX.where(active, selected.asType(.float32), MLXArray(Float(0)))
        let weights = MLX.clip(p, min: Float(1e-4), max: Float(0.9999)).expandedDimensions(axis: -1)
        if length == 1 {
            ema = MLX.where(active, weights * values + (Float(1) - weights) * ema, ema)
            return (ema * steScale, ema)
        }
        var steps: [MLXArray] = []
        steps.reserveCapacity(length)
        for t in 0 ..< length {
            let slot = t ..< (t + 1)
            let w = weights[0..., slot, 0...]
            let value = values[0..., slot, 0...]
            ema = MLX.where(active[0..., slot, 0...], w * value + (Float(1) - w) * ema, ema)
            steps.append(ema)
        }
        return (concatenated(steps, axis: 1) * steScale, ema)
    }
}
