import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct SPLoRAFactorizeRequest {
    public let deltaWeight: MLXArray
    public let stableBasis: MLXArray
    public let rank: Int
    public let seed: UInt64
    public let minNormFloor: Float

    public init(
        deltaWeight: MLXArray,
        stableBasis: MLXArray,
        rank: Int,
        seed: UInt64 = 42,
        minNormFloor: Float = 1e-6
    ) {
        self.deltaWeight = deltaWeight
        self.stableBasis = stableBasis
        self.rank = rank
        self.seed = seed
        self.minNormFloor = minNormFloor
    }
}

public struct SPLoRAFactorizeResult {
    public let loraA: MLXArray
    public let loraB: MLXArray
    public let projectedDeltaWeight: MLXArray
    public let stableLeakNorm: Float
}

public struct SPLoRAApplyRequest {
    public let linear: Linear
    public let loraA: MLXArray
    public let loraB: MLXArray
    public let scale: Float
    public let seed: UInt64

    public init(
        linear: Linear,
        loraA: MLXArray,
        loraB: MLXArray,
        scale: Float = 1.0,
        seed: UInt64 = 42
    ) {
        self.linear = linear
        self.loraA = loraA
        self.loraB = loraB
        self.scale = scale
        self.seed = seed
    }
}

public enum SPLoRAMLX {
    public static func projectAndFactorize(
        _ request: SPLoRAFactorizeRequest
    ) throws(BasaltError) -> SPLoRAFactorizeResult {
        guard request.rank > 0 else {
            throw .invalidRequestStructure(details: "sp_lora: rank must be positive")
        }
        guard request.minNormFloor.isFinite, request.minNormFloor > 0 else {
            throw .invalidRequestStructure(details: "sp_lora: minNormFloor must be finite and positive")
        }
        guard request.deltaWeight.ndim == 2 else {
            throw .invalidRequestStructure(details: "sp_lora: deltaWeight must be 2D [outDim, inDim]")
        }
        let (outDim, inDim) = (request.deltaWeight.dim(0), request.deltaWeight.dim(1))
        guard outDim > 0, inDim > 0 else {
            throw .invalidRequestStructure(details: "sp_lora: deltaWeight must be non-empty")
        }
        guard request.stableBasis.ndim == 2, request.stableBasis.dim(1) == inDim else {
            throw .invalidRequestStructure(details: "sp_lora: stableBasis must be 2D [k, inDim]")
        }
        let delta32 = request.deltaWeight.asType(.float32)
        guard isAllFinite(delta32) else {
            throw .invalidRequestStructure(details: "sp_lora: deltaWeight contains non-finite values")
        }
        let basis32 = request.stableBasis.asType(.float32)
        if basis32.dim(0) > 0, !isAllFinite(basis32) {
            throw .invalidRequestStructure(details: "sp_lora: stableBasis contains non-finite values")
        }
        var projected = delta32
        var leakNorm: Float = 0.0
        if let ortho = orthonormalizeBasisFP32(basis32, minNormFloor: request.minNormFloor) {
            for _ in 0 ..< 2 {
                let coeffs = MLX.matmul(projected, ortho.T)
                projected = projected - MLX.matmul(coeffs, ortho)
            }
            let leakMatrix = MLX.matmul(projected, ortho.T)
            leakNorm = safeVectorNormFP32(leakMatrix.reshaped([-1]))
        }
        guard leakNorm.isFinite, isAllFinite(projected) else {
            throw .invalidRequestStructure(details: "sp_lora: projection produced non-finite values")
        }
        let (rawA, rawB) = try AdapterMergeComposer.factorizeDeltaToLoRA(
            projected.transposed(),
            rank: request.rank,
            seed: request.seed
        )
        let loraA = PALNGSupport.snapshot(rawA)
        let loraB = PALNGSupport.snapshot(rawB)
        guard isAllFinite(loraA), isAllFinite(loraB) else {
            throw .invalidRequestStructure(details: "sp_lora: factorization produced non-finite values")
        }
        return SPLoRAFactorizeResult(
            loraA: loraA,
            loraB: loraB,
            projectedDeltaWeight: PALNGSupport.snapshot(projected),
            stableLeakNorm: leakNorm
        )
    }

    public static func applyToLayer(
        _ request: SPLoRAApplyRequest
    ) throws(BasaltError) -> any NGLoRAAdapterLayer {
        guard request.scale.isFinite else {
            throw .invalidRequestStructure(details: "sp_lora: scale must be finite")
        }
        guard request.loraA.ndim == 2, request.loraB.ndim == 2 else {
            throw .invalidRequestStructure(details: "sp_lora: loraA and loraB must be 2D matrices")
        }
        let (outDim, inDim) = request.linear.shape
        let rank = request.loraA.dim(1)
        guard rank > 0,
              request.loraA.dim(0) == inDim,
              request.loraB.dim(0) == rank,
              request.loraB.dim(1) == outDim
        else {
            throw .invalidRequestStructure(details: "sp_lora: factor shapes do not match layer [\(outDim), \(inDim)]")
        }
        guard isAllFinite(request.loraA), isAllFinite(request.loraB) else {
            throw .invalidRequestStructure(details: "sp_lora: factors contain non-finite values")
        }
        let adapter = try PALNGSupport.makeNGLoRA(
            linear: request.linear,
            rank: rank,
            scale: request.scale,
            seed: request.seed
        )
        let nextA = PALNGSupport.snapshot(request.loraA.asType(adapter.loraA.dtype))
        let nextB = PALNGSupport.snapshot(request.loraB.asType(adapter.loraB.dtype))
        adapter.update(parameters: .unflattened(["lora_a": nextA, "lora_b": nextB]))
        eval(adapter.loraA, adapter.loraB)
        return adapter
    }

    private static func orthonormalizeBasisFP32(_ basis: MLXArray, minNormFloor: Float) -> MLXArray? {
        let rows = basis.dim(0)
        let cols = basis.dim(1)
        if rows == 0 {
            return nil
        }
        var ortho: [MLXArray] = []
        ortho.reserveCapacity(min(rows, cols))
        for idx in 0 ..< rows {
            if ortho.count >= cols {
                break
            }
            var vec = basis[idx, 0...]
            let n0 = safeVectorNormFP32(vec)
            if !n0.isFinite || n0 <= minNormFloor {
                continue
            }
            vec = vec / MLXArray(n0)
            for _ in 0 ..< 2 {
                for bVec in ortho {
                    let dot = MLX.sum(vec * bVec)
                    vec = vec - dot * bVec
                }
            }
            let n1 = safeVectorNormFP32(vec)
            if !n1.isFinite || n1 <= minNormFloor {
                continue
            }
            ortho.append(PALNGSupport.snapshot(vec / MLXArray(n1)))
        }
        if ortho.isEmpty {
            return nil
        }
        let stacked = MLX.stacked(ortho, axis: 0)
        eval(stacked)
        return stacked
    }

    private static func safeVectorNormFP32(_ vec: MLXArray) -> Float {
        let maxAbsArr = MLX.abs(vec).max()
        eval(maxAbsArr)
        let maxAbs = maxAbsArr.item(Float.self)
        if !maxAbs.isFinite {
            return maxAbs
        }
        if maxAbs == 0.0 {
            return 0.0
        }
        let scaled = vec / MLXArray(maxAbs)
        let normArr = MLX.sqrt(MLX.sum(MLX.square(scaled)))
        eval(normArr)
        return maxAbs * normArr.item(Float.self)
    }

    fileprivate static func isAllFinite(_ array: MLXArray) -> Bool {
        let flag = MLX.all(MLX.isFinite(array))
        eval(flag)
        return flag.item(Bool.self)
    }
}

public struct STAGELoRATarget: Sendable, Equatable {
    public let outDim: Int
    public let inDim: Int
    public let rank: Int
    public let seed: UInt64

    public init(outDim: Int, inDim: Int, rank: Int, seed: UInt64 = 42) {
        self.outDim = outDim
        self.inDim = inDim
        self.rank = rank
        self.seed = seed
    }
}

public struct STAGESynthesisRequest: Sendable, Equatable {
    public let queryEmbedding: [Double]
    public let support: [STAGESupportExample]
    public let target: STAGELoRATarget
    public let config: STAGEConfig

    public init(
        queryEmbedding: [Double],
        support: [STAGESupportExample],
        target: STAGELoRATarget,
        config: STAGEConfig = STAGEConfig()
    ) {
        self.queryEmbedding = queryEmbedding
        self.support = support
        self.target = target
        self.config = config
    }
}

public struct STAGESynthesisMLXResult {
    public let loraA: MLXArray
    public let loraB: MLXArray
    public let deltaWeight: MLXArray
    public let coreResult: STAGESynthesisResult
}

public enum STAGEMLX {
    private static let maxElems = 67_108_864

    private static func validateTarget(_ target: STAGELoRATarget) throws(BasaltError) -> Int {
        guard target.outDim > 0, target.inDim > 0, target.rank > 0,
              target.outDim <= Int32.max, target.inDim <= Int32.max, target.rank <= Int32.max else {
            throw .invalidRequestStructure(details: "stage: target dimensions and rank must be positive Int32 values")
        }
        let (expectedSize, overflow) = target.outDim.multipliedReportingOverflow(by: target.inDim)
        let (aSize, aOverflow) = target.inDim.multipliedReportingOverflow(by: target.rank)
        let (bSize, bOverflow) = target.rank.multipliedReportingOverflow(by: target.outDim)
        let (abSum, sumOverflow) = aSize.addingReportingOverflow(bSize)
        let (totalElems, totalOverflow) = abSum.addingReportingOverflow(expectedSize)
        guard !overflow, !aOverflow, !bOverflow, !sumOverflow, !totalOverflow,
              expectedSize <= maxElems, aSize <= maxElems, bSize <= maxElems, totalElems <= maxElems else {
            throw .invalidRequestStructure(details: "stage: target matrix dimensions overflow or exceed \(maxElems) elements")
        }
        return expectedSize
    }

    public static func synthesizeLoRA(
        _ request: STAGESynthesisRequest
    ) throws(BasaltError) -> STAGESynthesisMLXResult {
        let target = request.target
        let expectedSize = try validateTarget(target)
        for example in request.support where example.adapterDelta.count != expectedSize {
            throw .invalidRequestStructure(details: "stage: adapterDelta size does not match outDim * inDim")
        }
        let coreResult: STAGESynthesisResult
        do {
            coreResult = try STAGECore.synthesizeWeights(
                query: request.queryEmbedding,
                support: request.support,
                config: request.config
            )
        } catch {
            throw .invalidRequestStructure(details: "stage: \(error.localizedDescription)")
        }
        if coreResult.zeroSupportFallback {
            return STAGESynthesisMLXResult(
                loraA: PALNGSupport.snapshot(MLXArray.zeros([target.inDim, target.rank], dtype: .float32)),
                loraB: PALNGSupport.snapshot(MLXArray.zeros([target.rank, target.outDim], dtype: .float32)),
                deltaWeight: PALNGSupport.snapshot(MLXArray.zeros([target.outDim, target.inDim], dtype: .float32)),
                coreResult: coreResult
            )
        }
        var floats = Array(repeating: Float(0), count: coreResult.synthesizedDelta.count)
        for index in coreResult.synthesizedDelta.indices {
            let narrowed = Float(coreResult.synthesizedDelta[index])
            guard narrowed.isFinite else {
                throw .invalidRequestStructure(details: "stage: synthesized delta overflowed float32")
            }
            floats[index] = narrowed
        }
        let deltaWeight = PALNGSupport.snapshot(MLXArray(floats, [target.outDim, target.inDim]))
        let (rawA, rawB) = try AdapterMergeComposer.factorizeDeltaToLoRA(
            deltaWeight.transposed(),
            rank: target.rank,
            seed: target.seed
        )
        let loraA = PALNGSupport.snapshot(rawA)
        let loraB = PALNGSupport.snapshot(rawB)
        guard SPLoRAMLX.isAllFinite(loraA), SPLoRAMLX.isAllFinite(loraB) else {
            throw .invalidRequestStructure(details: "stage: factorized LoRA contains non-finite values")
        }
        return STAGESynthesisMLXResult(
            loraA: loraA,
            loraB: loraB,
            deltaWeight: deltaWeight,
            coreResult: coreResult
        )
    }
}

public struct STADistillStepRequest {
    public let inputs: MLXArray
    public let teacherLogits: MLXArray
    public let turns: [STATurnSpan]
    public let schedule: STAScheduleConfig
    public let padTokenId: Int32
    public let alignment: Int?

    public init(
        inputs: MLXArray,
        teacherLogits: MLXArray,
        turns: [STATurnSpan],
        schedule: STAScheduleConfig,
        padTokenId: Int32 = 0,
        alignment: Int? = nil
    ) {
        self.inputs = inputs
        self.teacherLogits = teacherLogits
        self.turns = turns
        self.schedule = schedule
        self.padTokenId = padTokenId
        self.alignment = alignment
    }
}

public enum STADistillMLX {
    public static func buildTurnWeights(
        batchSize: Int,
        seqLen: Int,
        turns: [STATurnSpan],
        schedule: STAScheduleConfig
    ) throws(DistillationMathError) -> MLXArray {
        guard batchSize > 0, seqLen > 0 else {
            throw .emptyInput(context: "STA turn weights")
        }
        let rowValues = try STAScheduleCore.turnTokenWeights(
            sequenceLength: seqLen,
            turns: turns,
            config: schedule
        )
        var floats = Array(repeating: Float(0), count: rowValues.count)
        for index in rowValues.indices {
            let narrowed = Float(rowValues[index])
            guard narrowed.isFinite else {
                throw .nonFiniteInput(name: "staTurnWeightFloat32Overflow")
            }
            floats[index] = narrowed
        }
        let row = MLXArray(floats, [1, seqLen])
        let tiled = MLX.broadcast(row, to: [batchSize, seqLen])
        eval(tiled)
        return tiled
    }

    public static func step(
        model: any LanguageModel,
        request: STADistillStepRequest
    ) throws(DistillationMathError) -> Frontier2027DistillationStepResult {
        guard request.inputs.ndim == 2 else {
            throw .shapeMismatch(expected: "2D [B, S] inputs", actual: "\(request.inputs.shape)")
        }
        let batchSize = request.inputs.dim(0)
        let seqLen = request.inputs.dim(1)
        guard batchSize > 0, seqLen > 0 else {
            throw .emptyInput(context: "STA distillation inputs")
        }
        let rawWeights = try buildTurnWeights(
            batchSize: batchSize,
            seqLen: seqLen,
            turns: request.turns,
            schedule: request.schedule
        )
        let batch = Frontier2027DistillationBatch(
            inputs: request.inputs,
            teacherLogits: request.teacherLogits,
            rawWeights: rawWeights,
            padTokenId: request.padTokenId,
            alignment: request.alignment
        )
        return try Frontier2027DistillationMLX.distillationStep(model: model, batch: batch)
    }
}

public enum WitnessPlayMLX {
    public static func normalizeRewards(
        _ rewards: MLXArray,
        config: WitnessPlayConfig = WitnessPlayConfig()
    ) throws(RLTrajectoryMathError) -> (normalized: MLXArray, mean: Double, variance: Double, std: Double, skipped: Bool) {
        guard rewards.ndim == 1, rewards.dim(0) > 0 else {
            throw .dimensionMismatch(expected: "1D non-empty reward tensor", actual: "\(rewards.shape)")
        }
        let hostRewards = Stream.withNewDefaultStream(device: .cpu) {
            let f64 = rewards.asType(.float64, stream: .cpu)
            eval(f64)
            return f64.asArray(Double.self)
        }
        let result = try WitnessPlayCore.groupRewards(hostRewards, config: config)
        var floats = Array(repeating: Float(0), count: result.normalized.count)
        for index in result.normalized.indices {
            let narrowed = Float(result.normalized[index])
            guard narrowed.isFinite else {
                throw .nonFiniteInput("float32Overflow")
            }
            floats[index] = narrowed
        }
        return (MLXArray(floats, [floats.count]), result.mean, result.variance, result.std, result.skipped)
    }
}
