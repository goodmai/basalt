import BasaltCore
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public struct HNetSpatialAxisLosses {
    public let spatial: MLXArray
    public let temporal: MLXArray

    public init(spatial: MLXArray, temporal: MLXArray) {
        self.spatial = spatial
        self.temporal = temporal
    }
}

public struct HNetSpatialRoutingOutput {
    public let topology: HNetSpatialTopology
    public let boundaryProbabilities: MLXArray
    public let hardMask: MLXArray
    public let ratioLoss: MLXArray
    public let boundaryFraction: MLXArray
    public let axisLosses: HNetSpatialAxisLosses

    public var spatialRatioLoss: MLXArray { axisLosses.spatial }
    public var temporalRatioLoss: MLXArray { axisLosses.temporal }

    public init(
        topology: HNetSpatialTopology,
        boundaryProbabilities: MLXArray,
        hardMask: MLXArray,
        ratioLoss: MLXArray,
        boundaryFraction: MLXArray,
        axisLosses: HNetSpatialAxisLosses
    ) {
        self.topology = topology
        self.boundaryProbabilities = boundaryProbabilities
        self.hardMask = hardMask
        self.ratioLoss = ratioLoss
        self.boundaryFraction = boundaryFraction
        self.axisLosses = axisLosses
    }
}

public struct HNetSpatialChunkedSequence {
    public let topology: HNetSpatialTopology
    public let selectedHidden: MLXArray
    public let selectedProbabilities: MLXArray
    public let tokenToChunkIndex: MLXArray
    public let selectedCount: Int
    public let perBatchCounts: [Int]

    public init(
        topology: HNetSpatialTopology,
        selectedHidden: MLXArray,
        selectedProbabilities: MLXArray,
        tokenToChunkIndex: MLXArray,
        selectedCount: Int,
        perBatchCounts: [Int]
    ) {
        self.topology = topology
        self.selectedHidden = selectedHidden
        self.selectedProbabilities = selectedProbabilities
        self.tokenToChunkIndex = tokenToChunkIndex
        self.selectedCount = selectedCount
        self.perBatchCounts = perBatchCounts
    }
}

public struct HNetSpatialStageOutput {
    public let output: MLXArray
    public let routing: HNetSpatialRoutingOutput
    public let chunked: HNetSpatialChunkedSequence

    public init(
        output: MLXArray,
        routing: HNetSpatialRoutingOutput,
        chunked: HNetSpatialChunkedSequence
    ) {
        self.output = output
        self.routing = routing
        self.chunked = chunked
    }
}

public struct HNetSpatialTrainStepResult: Sendable, Equatable {
    public let totalLoss: Float
    public let taskLoss: Float
    public let ratioLoss: Float
    public let boundaryFraction: Float
    public let selectedCount: Int

    public init(
        totalLoss: Float,
        taskLoss: Float,
        ratioLoss: Float,
        boundaryFraction: Float,
        selectedCount: Int
    ) {
        self.totalLoss = totalLoss
        self.taskLoss = taskLoss
        self.ratioLoss = ratioLoss
        self.boundaryFraction = boundaryFraction
        self.selectedCount = selectedCount
    }
}

public final class HNetSpatialRoutingModule: Module {
    public let config: HNetSpatialConfig

    @ModuleInfo(key: "q_proj") public var qProj: Linear
    @ModuleInfo(key: "k_proj") public var kProj: Linear

    public init(config: HNetSpatialConfig) {
        self.config = config
        self._qProj.wrappedValue = Linear(config.dModel, config.dModel, bias: false)
        self._kProj.wrappedValue = Linear(config.dModel, config.dModel, bias: false)
        super.init()
    }

    public func callAsFunction(
        _ hiddenStates: MLXArray,
        forceOriginBoundary: Bool = true
    ) throws(BasaltError) -> HNetSpatialRoutingOutput {
        _ = try config.validated()
        let topology = try Self.inferTopology(for: hiddenStates, expectedDim: config.dModel)
        return forwardUnchecked(hiddenStates, topology: topology, forceOriginBoundary: forceOriginBoundary)
    }

    package func forwardUnchecked(
        _ hiddenStates: MLXArray,
        topology: HNetSpatialTopology,
        forceOriginBoundary: Bool
    ) -> HNetSpatialRoutingOutput {
        let batch = hiddenStates.dim(0)
        let elementCount = topology.frames * topology.height * topology.width
        let q = Self.l2Normalize(qProj(hiddenStates).asType(.float32))
        let k = Self.l2Normalize(kProj(hiddenStates).asType(.float32))
        let q5 = q.reshaped(batch, topology.frames, topology.height, topology.width, config.dModel)
        let k5 = k.reshaped(batch, topology.frames, topology.height, topology.width, config.dModel)
        let computed = config.axisOrder == .separable
            ? computeSeparable(q5: q5, k5: k5, topology: topology, forceOriginBoundary: forceOriginBoundary)
            : computeRaster(qFlat: q5.reshaped(batch, elementCount, config.dModel), kFlat: k5.reshaped(batch, elementCount, config.dModel), topology: topology, forceOriginBoundary: forceOriginBoundary)
        let hardMask = computed.probs .>= config.boundaryThreshold
        let boundaryFraction = stopGradient(hardMask.asType(.float32)).mean()
        return HNetSpatialRoutingOutput(
            topology: topology,
            boundaryProbabilities: computed.probs,
            hardMask: hardMask,
            ratioLoss: computed.totalLoss,
            boundaryFraction: boundaryFraction,
            axisLosses: HNetSpatialAxisLosses(spatial: computed.spatialLoss, temporal: computed.temporalLoss)
        )
    }

    package static func inferTopology(
        for tensor: MLXArray,
        expectedDim: Int
    ) throws(BasaltError) -> HNetSpatialTopology {
        guard tensor.ndim == 4 || tensor.ndim == 5 else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: expected 4D [B, H, W, D] or 5D [B, T, H, W, D] tensor, got ndim \(tensor.ndim)"
            )
        }
        let batch = tensor.dim(0)
        guard batch > 0 else {
            throw BasaltError.invalidRequestStructure(details: "hnet_spatial: batch dimension must be positive")
        }
        let lastDim = tensor.dim(tensor.ndim - 1)
        guard lastDim == expectedDim else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: channel dim \(lastDim) does not match config dModel \(expectedDim)"
            )
        }
        let topology: HNetSpatialTopology = tensor.ndim == 4
            ? .grid2D(height: tensor.dim(1), width: tensor.dim(2))
            : .grid3D(frames: tensor.dim(1), height: tensor.dim(2), width: tensor.dim(3))
        let count = try topology.validatedElementCount()
        let (batchedCount, overflow) = batch.multipliedReportingOverflow(by: count)
        guard !overflow, batchedCount <= HNetSpatialTopology.maxGridElements else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: batched grid elements exceed maximum \(HNetSpatialTopology.maxGridElements)"
            )
        }
        return topology
    }

    package static func l2Normalize(_ tensor: MLXArray) -> MLXArray {
        let normSq = (tensor * tensor).sum(axis: -1, keepDims: true)
        return tensor / sqrt(MLX.maximum(normSq, MLXArray(Float(1e-12))))
    }
}

extension HNetSpatialRoutingModule {
    private func computeSeparable(
        q5: MLXArray,
        k5: MLXArray,
        topology: HNetSpatialTopology,
        forceOriginBoundary: Bool
    ) -> (probs: MLXArray, spatialLoss: MLXArray, temporalLoss: MLXArray, totalLoss: MLXArray) {
        let batch = q5.dim(0)
        let elementCount = topology.frames * topology.height * topology.width
        let originVal: Float = forceOriginBoundary ? 1.0 : 0.5
        let (cosX, hasX) = Self.axisNeighborCosine(q5: q5, k5: k5, axis: 3)
        let (cosY, hasY) = Self.axisNeighborCosine(q5: q5, k5: k5, axis: 2)
        let spatialSum = cosX + cosY
        let spatialCount = hasX + hasY
        let spatialProbs = Self.probabilitiesFrom(sumCos: spatialSum, count: spatialCount, originVal: originVal)
            .reshaped(batch, elementCount)
        if topology.is3D && topology.frames > 1 {
            let (cosT, hasT) = Self.axisNeighborCosine(q5: q5, k5: k5, axis: 1)
            let combinedProbs = Self.probabilitiesFrom(sumCos: spatialSum + cosT, count: spatialCount + hasT, originVal: originVal)
                .reshaped(batch, elementCount)
            let temporalProbs = Self.probabilitiesFrom(sumCos: cosT, count: hasT, originVal: originVal)
                .reshaped(batch, elementCount)
            let sLoss = ratioLoss(for: spatialProbs, targetRatio: config.targetSpatialRatio)
            let tLoss = ratioLoss(for: temporalProbs, targetRatio: config.targetTemporalRatio)
            return (combinedProbs, sLoss, tLoss, Float(0.5) * (sLoss + tLoss))
        }
        let sLoss = ratioLoss(for: spatialProbs, targetRatio: config.targetSpatialRatio)
        return (spatialProbs, sLoss, MLXArray(Float(0.0)), sLoss)
    }

    private func computeRaster(
        qFlat: MLXArray,
        kFlat: MLXArray,
        topology: HNetSpatialTopology,
        forceOriginBoundary: Bool
    ) -> (probs: MLXArray, spatialLoss: MLXArray, temporalLoss: MLXArray, totalLoss: MLXArray) {
        let batch = qFlat.dim(0)
        let count = qFlat.dim(1)
        let firstProb = MLXArray.full([batch, 1], values: MLXArray(Float(forceOriginBoundary ? 1.0 : 0.5)))
        let probs: MLXArray
        if count > 1 {
            let cosTail = (qFlat[0..., 1..., 0...] * kFlat[0..., ..<(count - 1), 0...]).sum(axis: -1)
            probs = concatenated([firstProb, MLX.clip(Float(0.5) * (Float(1.0) - cosTail), min: Float(0.0), max: Float(1.0))], axis: 1)
        } else {
            probs = firstProb
        }
        let target = (topology.is3D && topology.frames > 1)
            ? config.targetSpatialRatio * config.targetTemporalRatio
            : config.targetSpatialRatio
        let loss = ratioLoss(for: probs, targetRatio: target)
        return (probs, loss, MLXArray(Float(0.0)), loss)
    }

    private func ratioLoss(for probs: MLXArray, targetRatio: Double) -> MLXArray {
        let f = stopGradient((probs .>= config.boundaryThreshold).asType(.float32)).mean()
        return HNetRoutingModule.computeRatioLossTensor(boundaryFraction: f, meanProbability: probs.mean(), targetRatio: targetRatio)
    }

    private static func axisNeighborCosine(q5: MLXArray, k5: MLXArray, axis: Int) -> (cos: MLXArray, hasNeighbor: MLXArray) {
        let (batch, t, h, w) = (q5.dim(0), q5.dim(1), q5.dim(2), q5.dim(3))
        let axisSize = q5.dim(axis)
        guard axisSize > 1 else {
            return (MLXArray.zeros([batch, t, h, w], dtype: .float32), MLXArray.zeros([1, 1, 1, 1], dtype: .float32))
        }
        let cosTail: MLXArray
        let zeroPad: MLXArray
        var maskShape = [1, 1, 1, 1]
        maskShape[axis] = axisSize - 1
        switch axis {
        case 1:
            cosTail = (q5[0..., 1..., 0..., 0..., 0...] * k5[0..., ..<(t - 1), 0..., 0..., 0...]).sum(axis: -1)
            zeroPad = MLXArray.zeros([batch, 1, h, w], dtype: .float32)
        case 2:
            cosTail = (q5[0..., 0..., 1..., 0..., 0...] * k5[0..., 0..., ..<(h - 1), 0..., 0...]).sum(axis: -1)
            zeroPad = MLXArray.zeros([batch, t, 1, w], dtype: .float32)
        default:
            cosTail = (q5[0..., 0..., 0..., 1..., 0...] * k5[0..., 0..., 0..., ..<(w - 1), 0...]).sum(axis: -1)
            zeroPad = MLXArray.zeros([batch, t, h, 1], dtype: .float32)
        }
        let hasMask = concatenated([MLXArray.zeros([1, 1, 1, 1], dtype: .float32), MLXArray.ones(maskShape, dtype: .float32)], axis: axis)
        return (concatenated([zeroPad, cosTail], axis: axis), hasMask)
    }

    private static func probabilitiesFrom(sumCos: MLXArray, count: MLXArray, originVal: Float) -> MLXArray {
        let meanCos = sumCos / MLX.maximum(count, MLXArray(Float(1.0)))
        let rawProb = MLX.clip(Float(0.5) * (Float(1.0) - meanCos), min: Float(0.0), max: Float(1.0))
        return MLX.where(count .> Float(0.0), rawProb, MLXArray(originVal))
    }
}

public final class HNetSpatialChunkLayer: Module {
    public override init() {
        super.init()
    }

    public func callAsFunction(
        _ hiddenStates: MLXArray,
        routing: HNetSpatialRoutingOutput
    ) throws(BasaltError) -> HNetSpatialChunkedSequence {
        guard hiddenStates.ndim == 4 || hiddenStates.ndim == 5 else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: expected 4D or 5D hidden states, got rank \(hiddenStates.ndim)"
            )
        }
        let dim = hiddenStates.dim(hiddenStates.ndim - 1)
        let inferred = try HNetSpatialRoutingModule.inferTopology(for: hiddenStates, expectedDim: dim)
        guard inferred == routing.topology else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: chunk hidden topology \(inferred.spatialShape) does not match routing \(routing.topology.spatialShape)"
            )
        }
        let batch = hiddenStates.dim(0)
        let elementCount = try inferred.validatedElementCount()
        guard routing.hardMask.shape == [batch, elementCount],
              routing.hardMask.dtype == .bool,
              routing.boundaryProbabilities.shape == [batch, elementCount] else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: routing mask (bool) or probabilities shape/dtype mismatch for batch \(batch) and \(elementCount) elements"
            )
        }
        let maskInts = routing.hardMask.asType(.int32)
        eval(maskInts)
        let flatMask = maskInts.asArray(Int32.self).map { $0 != 0 }
        let plan = try HNetSpatialCore.buildSelectionPlan(
            hardMask: flatMask,
            batchSize: batch,
            topology: routing.topology
        )
        return applyPlanUnchecked(hiddenStates, routing: routing, plan: plan)
    }

    public func applyPlan(
        _ hiddenStates: MLXArray,
        routing: HNetSpatialRoutingOutput,
        plan: HNetSpatialSelectionPlan
    ) throws(BasaltError) -> HNetSpatialChunkedSequence {
        guard hiddenStates.ndim == 4 || hiddenStates.ndim == 5 else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: expected 4D or 5D hidden states, got rank \(hiddenStates.ndim)"
            )
        }
        let dim = hiddenStates.dim(hiddenStates.ndim - 1)
        let inferred = try HNetSpatialRoutingModule.inferTopology(for: hiddenStates, expectedDim: dim)
        guard inferred == plan.topology, plan.topology == routing.topology else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: applyPlan topology mismatch between hidden, routing, and selection plan"
            )
        }
        let batch = hiddenStates.dim(0)
        let elementCount = try inferred.validatedElementCount()
        try validatePlanContract(plan: plan, routing: routing, batch: batch, elementCount: elementCount)
        return applyPlanUnchecked(hiddenStates, routing: routing, plan: plan)
    }

    private func validatePlanContract(
        plan: HNetSpatialSelectionPlan,
        routing: HNetSpatialRoutingOutput,
        batch: Int,
        elementCount: Int
    ) throws(BasaltError) {
        guard routing.boundaryProbabilities.shape == [batch, elementCount],
              plan.perBatchCounts.count == batch,
              plan.maxSelected >= 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: applyPlan batch or routing shape mismatch"
            )
        }
        let (expectedTokens, tokOverflow) = batch.multipliedReportingOverflow(by: elementCount)
        let (expectedSelected, selOverflow) = batch.multipliedReportingOverflow(by: plan.maxSelected)
        guard !tokOverflow, !selOverflow,
              plan.tokenToChunkIndex.count == expectedTokens,
              plan.paddedSelectedIndices.count == expectedSelected else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: applyPlan index buffer sizes do not match batch/topology"
            )
        }
        for idx in plan.paddedSelectedIndices where idx < 0 || Int(idx) >= elementCount {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: selected index \(idx) out of bounds 0..<\(elementCount)"
            )
        }
        for mapIdx in plan.tokenToChunkIndex where mapIdx < -1 || Int(mapIdx) >= plan.maxSelected {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: tokenToChunkIndex \(mapIdx) out of bounds -1..<\(plan.maxSelected)"
            )
        }
    }

    package func applyPlanUnchecked(
        _ hiddenStates: MLXArray,
        routing: HNetSpatialRoutingOutput,
        plan: HNetSpatialSelectionPlan
    ) -> HNetSpatialChunkedSequence {
        let batch = hiddenStates.dim(0)
        let dim = hiddenStates.dim(hiddenStates.ndim - 1)
        let elementCount = plan.topology.frames * plan.topology.height * plan.topology.width
        let flatHidden = hiddenStates.reshaped(batch, elementCount, dim)
        let tokenToChunk = MLXArray(plan.tokenToChunkIndex).reshaped(batch, elementCount)
        guard plan.maxSelected > 0 else {
            return HNetSpatialChunkedSequence(
                topology: plan.topology,
                selectedHidden: MLXArray.zeros([batch, 0, dim], dtype: hiddenStates.dtype),
                selectedProbabilities: MLXArray.zeros([batch, 0], dtype: .float32),
                tokenToChunkIndex: tokenToChunk,
                selectedCount: 0,
                perBatchCounts: plan.perBatchCounts
            )
        }
        let gatherIdx2D = MLXArray(plan.paddedSelectedIndices).reshaped(batch, plan.maxSelected)
        let gatherIdx3D = broadcast(gatherIdx2D.expandedDimensions(axis: -1), to: [batch, plan.maxSelected, dim])
        let selectedHidden = takeAlong(flatHidden, gatherIdx3D, axis: 1)
        let selectedProbs = takeAlong(routing.boundaryProbabilities, gatherIdx2D, axis: 1)
        return HNetSpatialChunkedSequence(
            topology: plan.topology,
            selectedHidden: selectedHidden,
            selectedProbabilities: selectedProbs,
            tokenToChunkIndex: tokenToChunk,
            selectedCount: plan.maxSelected,
            perBatchCounts: plan.perBatchCounts
        )
    }
}

public final class HNetSpatialDeChunkLayer: Module {
    public let dModel: Int

    @ModuleInfo(key: "residual_proj") public var residualProj: Linear

    public init(dModel: Int) {
        self.dModel = dModel
        self._residualProj.wrappedValue = Linear(dModel, dModel, bias: false)
        super.init()
    }

    public func callAsFunction(
        chunkOutputs: MLXArray,
        chunked: HNetSpatialChunkedSequence,
        routing: HNetSpatialRoutingOutput,
        residual: MLXArray
    ) throws(BasaltError) -> MLXArray {
        let inferred = try HNetSpatialRoutingModule.inferTopology(for: residual, expectedDim: dModel)
        guard inferred == routing.topology, chunked.topology == routing.topology else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: dechunk residual/chunked topology does not match routing topology"
            )
        }
        let batch = residual.dim(0)
        let elementCount = try inferred.validatedElementCount()
        guard routing.boundaryProbabilities.shape == [batch, elementCount],
              routing.hardMask.shape == [batch, elementCount],
              routing.hardMask.dtype == .bool,
              chunked.selectedCount >= 0,
              chunked.tokenToChunkIndex.shape == [batch, elementCount],
              chunked.tokenToChunkIndex.dtype == .int32,
              chunkOutputs.shape == [batch, chunked.selectedCount, dModel] else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: dechunk tensor shapes or dtypes mismatch expected [\(batch), \(chunked.selectedCount), \(dModel)]"
            )
        }
        eval(chunked.tokenToChunkIndex)
        for mapIdx in chunked.tokenToChunkIndex.asArray(Int32.self) where mapIdx < -1 || Int(mapIdx) >= chunked.selectedCount {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: dechunk tokenToChunkIndex \(mapIdx) out of bounds -1..<\(chunked.selectedCount)"
            )
        }
        return forwardUnchecked(chunkOutputs: chunkOutputs, chunked: chunked, routing: routing, residual: residual)
    }

    package func forwardUnchecked(
        chunkOutputs: MLXArray,
        chunked: HNetSpatialChunkedSequence,
        routing: HNetSpatialRoutingOutput,
        residual: MLXArray
    ) -> MLXArray {
        let batch = residual.dim(0)
        let elementCount = routing.boundaryProbabilities.dim(1)
        let zeroSlot = MLXArray.zeros([batch, 1, dModel], dtype: residual.dtype)
        let table = chunked.selectedCount > 0
            ? concatenated([zeroSlot, chunkOutputs.asType(residual.dtype)], axis: 1)
            : zeroSlot
        let shiftedIdx = (chunked.tokenToChunkIndex + Int32(1)).expandedDimensions(axis: -1)
        let expandedSelected = takeAlong(table, broadcast(shiftedIdx, to: [batch, elementCount, dModel]), axis: 1)
        let zBar = applyEMASmoothing(selected: expandedSelected, probabilities: routing.boundaryProbabilities)
        let p = routing.boundaryProbabilities.asType(.float32)
        let confidence = MLX.where(routing.hardMask, p, Float(1.0) - p)
        let steScale = (confidence + stopGradient(Float(1.0) - confidence)).expandedDimensions(axis: -1)
        let upsampled = (zBar * steScale).asType(residual.dtype).reshaped(residual.shape)
        return residualProj(residual) + upsampled
    }

    private func applyEMASmoothing(selected: MLXArray, probabilities: MLXArray) -> MLXArray {
        let batch = selected.dim(0)
        let seqLen = selected.dim(1)
        let selected32 = selected.asType(.float32)
        let probs32 = probabilities.asType(.float32).expandedDimensions(axis: -1)
        var ema = MLXArray.zeros([batch, 1, dModel], dtype: .float32)
        if seqLen == 1 {
            return probs32 * selected32 + (Float(1.0) - probs32) * ema
        }
        var steps: [MLXArray] = []
        steps.reserveCapacity(seqLen)
        for ti in 0 ..< seqLen {
            let pStep = probs32[0..., ti ..< (ti + 1), 0...]
            let xStep = selected32[0..., ti ..< (ti + 1), 0...]
            ema = pStep * xStep + (Float(1.0) - pStep) * ema
            steps.append(ema)
        }
        return concatenated(steps, axis: 1)
    }
}
