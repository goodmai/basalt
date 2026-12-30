import BasaltEnvs
import BasaltSolver
import Darwin
import Foundation
import MLX
import MLXNN
import MLXOptimizers

public enum DraughtsNNUETrainerError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidConfig(String)
    case emptyDataset(String)
    case featureMismatch(expected: Int, actual: Int)
    case invalidSample(String)
    case nonFiniteValue(String)
    case quantizationOverflow(String)
    case invalidExportPath(String)
    case ioFailure(String)

    public var description: String {
        switch self {
        case .invalidConfig(let msg): "Invalid draughts NNUE trainer config: \(msg)"
        case .emptyDataset(let variant): "Cannot train draughts NNUE with empty dataset for \(variant)"
        case .featureMismatch(let expected, let actual): "Feature mismatch: expected \(expected), got \(actual)"
        case .invalidSample(let msg): "Invalid draughts NNUE sample: \(msg)"
        case .nonFiniteValue(let msg): "Non-finite value detected: \(msg)"
        case .quantizationOverflow(let msg): "Quantization overflow: \(msg)"
        case .invalidExportPath(let msg): "Invalid safetensors export path: \(msg)"
        case .ioFailure(let msg): "Safetensors I/O failure: \(msg)"
        }
    }
}

public struct DraughtsNNUEFeatures: Sendable, Equatable {
    public let variant: DraughtsBoardVariant
    public let featureCount: Int
    public let stm: [Int]
    public let nstm: [Int]
    public let totalPieces: Int

    public init(variant: DraughtsBoardVariant, featureCount: Int, stm: [Int], nstm: [Int], totalPieces: Int) {
        self.variant = variant; self.featureCount = featureCount
        self.stm = stm; self.nstm = nstm; self.totalPieces = totalPieces
    }

    public static func encode(variant: DraughtsBoardVariant, planes: DraughtsBoardPlanes) -> DraughtsNNUEFeatures {
        let spec = variant == .draughts100 ? DraughtsVariantSpec.draughts100 : DraughtsVariantSpec.checkers
        let mask = spec.boardMask
        var stm: [Int] = []
        var nstm: [Int] = []
        stm.reserveCapacity(planes.totalPieces)
        nstm.reserveCapacity(planes.totalPieces)
        appendPlane(planes.ownMen & mask, sqCount: spec.squareCount, planes: (0, 2), stm: &stm, nstm: &nstm)
        appendPlane(planes.ownKings & mask, sqCount: spec.squareCount, planes: (1, 3), stm: &stm, nstm: &nstm)
        appendPlane(planes.oppMen & mask, sqCount: spec.squareCount, planes: (2, 0), stm: &stm, nstm: &nstm)
        appendPlane(planes.oppKings & mask, sqCount: spec.squareCount, planes: (3, 1), stm: &stm, nstm: &nstm)
        return DraughtsNNUEFeatures(variant: variant, featureCount: spec.featureCount, stm: stm, nstm: nstm, totalPieces: stm.count)
    }

    private static func appendPlane(_ bits: UInt64, sqCount: Int, planes: (Int, Int), stm: inout [Int], nstm: inout [Int]) {
        var remaining = bits
        let (stmOffset, nstmOffset) = (planes.0 * sqCount, planes.1 * sqCount)
        while remaining != 0 {
            let sq = remaining.trailingZeroBitCount
            remaining &= remaining - 1
            stm.append(stmOffset + sq)
            nstm.append(nstmOffset + (sqCount - 1 - sq))
        }
    }
}

public struct DraughtsNNUETarget: Sendable, Equatable {
    public let teacherEvalCp: Float
    public let outcomeZ: Float
    public let weight: Float

    public init(teacherEvalCp: Float, outcomeZ: Float, weight: Float = 1.0) {
        self.teacherEvalCp = teacherEvalCp; self.outcomeZ = outcomeZ; self.weight = weight
    }
}

public struct DraughtsNNUETrainSample: Sendable, Equatable {
    public let features: DraughtsNNUEFeatures
    public let target: DraughtsNNUETarget

    public init(features: DraughtsNNUEFeatures, target: DraughtsNNUETarget) {
        self.features = features; self.target = target
    }

    public static func from(position: Draughts100, teacherEvalCp: Float, outcomeZ: Float, weight: Float = 1.0) -> DraughtsNNUETrainSample {
        DraughtsNNUETrainSample(
            features: .encode(variant: .draughts100, planes: DraughtsBoardPlanes(position)),
            target: DraughtsNNUETarget(teacherEvalCp: teacherEvalCp, outcomeZ: outcomeZ, weight: weight)
        )
    }

    public static func from(position: Checkers, teacherEvalCp: Float, outcomeZ: Float, weight: Float = 1.0) -> DraughtsNNUETrainSample {
        DraughtsNNUETrainSample(
            features: .encode(variant: .checkers, planes: DraughtsBoardPlanes(position)),
            target: DraughtsNNUETarget(teacherEvalCp: teacherEvalCp, outcomeZ: outcomeZ, weight: weight)
        )
    }
}

public struct DraughtsNNUETrainConfig: Sendable, Equatable {
    public var epochs: Int = 10
    public var batchSize: Int = 32
    public var learningRate: Float = 0.01
    public var minLearningRateRatio: Float = 0.10
    public var weightDecay: Float = 1e-4
    public var maxGradNorm: Float = 10.0
    public var seed: UInt64 = 2026
    public var lossConfig: NNUELossConfig = NNUELossConfig()
    public var checkersCpScale: Float = 240.0
    public var quantizationAwareRounding: Bool = true
    public var tierWeights: DraughtsCorpusTierWeights = .default
    public var qa: Int32 = 255
    public var qb: Int32 = 64
    public var scale: Int32 = 400
    public var draughts100Spec: DraughtsVariantSpec = .draughts100
    public var checkersSpec: DraughtsVariantSpec = .checkers

    public init() {}

    public func quantization() throws(DraughtsNNUETrainerError) -> DraughtsNNUEQuantization {
        do { return try DraughtsNNUEQuantization(qa: qa, qb: qb, scale: scale) }
        catch { throw .invalidConfig("qa, qb, and scale must be positive") }
    }

    public func effectiveLossConfig(for spec: DraughtsVariantSpec) -> NNUELossConfig {
        var adjusted = lossConfig
        if spec.prefix == "checkers" {
            adjusted.cpScale = max(1.0, checkersCpScale)
        }
        return adjusted
    }

    public func scheduledLearningRate(epoch: Int) -> Float {
        guard epochs > 1, minLearningRateRatio < 1.0 else { return learningRate }
        let clamped = max(0, min(epochs - 1, epoch))
        let holdEnd = (epochs - 1) / 2
        guard clamped > holdEnd else { return learningRate }
        let span = max(1, (epochs - 1) - holdEnd)
        let progress = Double(clamped - holdEnd) / Double(span)
        let cosine = 0.5 * (1.0 + cos(Double.pi * progress))
        let ratio = Double(minLearningRateRatio) + (1.0 - Double(minLearningRateRatio)) * cosine
        return Float(Double(learningRate) * ratio)
    }

    public func safeFeatureWeightLimit(for spec: DraughtsVariantSpec, requested: Float) -> Float {
        let denom = Double(max(1, (spec.maxPieces + 1) * Int(qa)))
        let maxSafe = Float(Double(Int16.max - 1) / denom)
        return min(requested, maxSafe)
    }

    public func safeOutputWeightLimit(requested: Float) -> Float {
        let maxSafe = Float(Double(Int16.max - 1) / Double(max(1, Int(qb))))
        return min(maxSafe, max(requested * 4.0, 8.0))
    }

    public func validate() throws(DraughtsNNUETrainerError) {
        try validateHyperparameters()
        _ = try quantization()
        let maxQaSquared = Int64(Int32.max) / Int64(Int16.max)
        let qaSq = Int64(qa).multipliedReportingOverflow(by: Int64(qa))
        let qaQb = Int64(qa).multipliedReportingOverflow(by: Int64(qb))
        guard !qaSq.overflow, qaSq.partialValue <= maxQaSquared,
              !qaQb.overflow, qaQb.partialValue <= Int64(Int32.max) else {
            throw .invalidConfig("qa and qb exceed safe INT32 accumulator bounds")
        }
        try Self.validateSpec(draughts100Spec, prefix: "draughts100", squares: 50)
        try Self.validateSpec(checkersSpec, prefix: "checkers", squares: 32)
    }

    private func validateHyperparameters() throws(DraughtsNNUETrainerError) {
        guard epochs >= 1, batchSize >= 1 else { throw .invalidConfig("epochs and batchSize must be positive") }
        guard learningRate.isFinite, learningRate > 0, weightDecay.isFinite, weightDecay >= 0 else {
            throw .invalidConfig("learningRate must be > 0 and weightDecay >= 0")
        }
        guard minLearningRateRatio.isFinite, (0 ... 1).contains(minLearningRateRatio) else {
            throw .invalidConfig("minLearningRateRatio must be finite within 0...1")
        }
        guard maxGradNorm.isFinite, maxGradNorm > 0 else { throw .invalidConfig("maxGradNorm must be finite and positive") }
        guard checkersCpScale.isFinite, checkersCpScale > 0 else {
            throw .invalidConfig("checkersCpScale must be finite and positive")
        }
        guard lossConfig.lambda.isFinite, lossConfig.gamma.isFinite, lossConfig.cpScale.isFinite, lossConfig.wdlWeight.isFinite else {
            throw .invalidConfig("lossConfig scalars must be finite")
        }
        if let limit = lossConfig.quantWeightLimit, (!limit.isFinite || limit <= 0) {
            throw .invalidConfig("quantWeightLimit must be finite and positive")
        }
        do { try tierWeights.validate() } catch { throw .invalidConfig(error.description) }
    }

    private static func validateSpec(_ spec: DraughtsVariantSpec, prefix: String, squares: Int) throws(DraughtsNNUETrainerError) {
        guard spec.prefix == prefix, spec.squareCount == squares, spec.featureCount == squares * 4,
              (8 ... 512).contains(spec.hiddenDims), spec.hiddenDims % 8 == 0,
              (1 ... 16).contains(spec.phaseBucketCount), (1 ... 40).contains(spec.piecesPerBucketDivisor) else {
            throw .invalidConfig("Invalid variant spec for \(prefix)")
        }
    }
}

public struct DraughtsNNUEEpochMetrics: Sendable, Codable, Equatable {
    public let epoch: Int
    public let totalLoss: Float
    public let scoreLoss: Float
    public let wdlLoss: Float
}

public struct DraughtsNNUETrainResult: Sendable, Codable, Equatable {
    public let draughts100Metrics: [DraughtsNNUEEpochMetrics]
    public let checkersMetrics: [DraughtsNNUEEpochMetrics]
    public let draughts100SampleCount: Int
    public let checkersSampleCount: Int
    public let exportedPath: String?
    public let exportedSHA256: String?
    public let verification: DraughtsNNUEVerificationReport?
    public let draughts100MaxQuantErrorCp: Float?
    public let checkersMaxQuantErrorCp: Float?
    public let architecture: String
}

public final class DraughtsVariantNNUEModel: Module {
    public let spec: DraughtsVariantSpec
    public let scoreScale: Float

    @ParameterInfo(key: "ft_weight") public var ftWeight: MLXArray
    @ParameterInfo(key: "ft_bias") public var ftBias: MLXArray
    @ParameterInfo(key: "out_weight") public var outWeight: MLXArray
    @ParameterInfo(key: "out_bias") public var outBias: MLXArray
    @ModuleInfo(key: "wdl_head") public var wdlHead: Linear

    public init(spec: DraughtsVariantSpec, scoreScale: Float, seed: UInt64 = 2026) {
        self.spec = spec
        self.scoreScale = scoreScale
        let ftStd = Float(0.08 / sqrt(Double(max(1, spec.hiddenDims))))
        let outStd = Float(0.08 / sqrt(Double(max(1, spec.hiddenDims * 2))))
        _ftWeight.wrappedValue = MLXRandom.normal([spec.featureCount, spec.hiddenDims], dtype: .float32, key: MLXRandom.key(seed)) * MLXArray(ftStd)
        _ftBias.wrappedValue = MLXArray([Float](repeating: 0.15, count: spec.hiddenDims), [spec.hiddenDims])
        _outWeight.wrappedValue = MLXRandom.normal([spec.phaseBucketCount, spec.hiddenDims * 2], dtype: .float32, key: MLXRandom.key(seed &+ 1)) * MLXArray(outStd)
        _outBias.wrappedValue = MLXArray.zeros([spec.phaseBucketCount], dtype: .float32)
        _wdlHead.wrappedValue = Linear(spec.hiddenDims * 2, 3)
        super.init()
        let wdlInit = MLXRandom.normal([3, spec.hiddenDims * 2], dtype: .float32, key: MLXRandom.key(seed &+ 2)) * MLXArray(outStd)
        wdlHead.update(parameters: ModuleParameters.unflattened(["weight": wdlInit, "bias": MLXArray.zeros([3], dtype: .float32)]))
        eval(self)
    }

    public init(dequantizedFrom variant: DraughtsVariantNNUE) {
        self.spec = variant.spec
        self.scoreScale = Float(variant.scale)
        let (qa, qb) = (Double(variant.qa), Double(variant.qb))
        let qab = qa * qb
        _ftWeight.wrappedValue = MLXArray(DraughtsNNUECodec.dequantize(variant.featureWeights, scale: qa), [variant.spec.featureCount, variant.spec.hiddenDims])
        _ftBias.wrappedValue = MLXArray(DraughtsNNUECodec.dequantize(variant.featureBias, scale: qa), [variant.spec.hiddenDims])
        _outWeight.wrappedValue = MLXArray(DraughtsNNUECodec.dequantize(variant.outputWeights, scale: qb), [variant.spec.phaseBucketCount, variant.spec.hiddenDims * 2])
        _outBias.wrappedValue = MLXArray(variant.outputBias.map { Float(Double($0) / qab) }, [variant.spec.phaseBucketCount])
        _wdlHead.wrappedValue = Linear(variant.spec.hiddenDims * 2, 3)
        super.init()
    }

    public func forward(
        stmMatrix: MLXArray,
        nstmMatrix: MLXArray,
        bucketIndices: MLXArray,
        quantization: DraughtsNNUEQuantization? = nil
    ) -> (scoreCp: MLXArray, wdlLogits: MLXArray) {
        let wFt: MLXArray
        let bFt: MLXArray
        let wOut: MLXArray
        let bOut: MLXArray
        if let quantization {
            let qaF = Float(quantization.qa)
            let qbF = Float(quantization.qb)
            wFt = Self.fakeQuantize(ftWeight, scale: qaF)
            bFt = Self.fakeQuantize(ftBias, scale: qaF)
            wOut = Self.fakeQuantize(outWeight, scale: qbF)
            bOut = Self.fakeQuantize(outBias, scale: qaF * qbF)
        } else {
            wFt = ftWeight; bFt = ftBias; wOut = outWeight; bOut = outBias
        }
        let stmAct = SolverMath.screlu(matmul(stmMatrix, wFt) + bFt)
        let nstmAct = SolverMath.screlu(matmul(nstmMatrix, wFt) + bFt)
        let features = concatenated([stmAct, nstmAct], axis: -1)
        let wBucket = wOut.take(bucketIndices, axis: 0)
        let bBucket = bOut.take(bucketIndices, axis: 0)
        let scoreCp = (MLX.sum(features * wBucket, axis: -1) + bBucket) * MLXArray(scoreScale)
        return (scoreCp, wdlHead(features))
    }

    public func clampWeights(limit: Float) {
        clampWeights(featureLimit: limit, outputLimit: max(limit * 4.0, 8.0))
    }

    public func clampWeights(featureLimit: Float, outputLimit: Float) {
        update(parameters: ModuleParameters.unflattened([
            "ft_weight": SolverMath.clampQuantizationAware(ftWeight, limit: featureLimit),
            "ft_bias": SolverMath.clampQuantizationAware(ftBias, limit: featureLimit),
            "out_weight": SolverMath.clampQuantizationAware(outWeight, limit: outputLimit),
            "out_bias": SolverMath.clampQuantizationAware(outBias, limit: 64.0),
        ]))
    }

    private static func fakeQuantize(_ x: MLXArray, scale: Float) -> MLXArray {
        let s = MLXArray(scale)
        let q = MLX.round(x * s) / s
        return x + stopGradient(q - x)
    }

    public func evaluateFloatCp(samples: [DraughtsNNUETrainSample]) throws(DraughtsNNUETrainerError) -> [Float] {
        let batch = try DraughtsNNUETrainer.buildBatch(spec: spec, samples: samples)
        let out = forward(stmMatrix: batch.stmMatrix, nstmMatrix: batch.nstmMatrix, bucketIndices: batch.bucketIndices)
        eval(out.scoreCp)
        let scores = out.scoreCp.asType(.float32).asArray(Float.self)
        for (idx, value) in scores.enumerated() where !value.isFinite { throw .nonFiniteValue("scoreCp[\(idx)]") }
        return scores
    }

    public func quantize(quantization: DraughtsNNUEQuantization) throws(DraughtsNNUETrainerError) -> DraughtsVariantNNUE {
        let ftW = try DraughtsNNUECodec.quantizeInt16Vecs(ftWeight, scale: Double(quantization.qa), expectedCount: spec.featureCount * spec.hiddenDims, name: "\(spec.prefix).ft.weight")
        let ftB = try DraughtsNNUECodec.quantizeInt16Vecs(ftBias, scale: Double(quantization.qa), expectedCount: spec.hiddenDims, name: "\(spec.prefix).ft.bias")
        let outW = try DraughtsNNUECodec.quantizeInt16Vecs(outWeight, scale: Double(quantization.qb), expectedCount: spec.phaseBucketCount * spec.hiddenDims * 2, name: "\(spec.prefix).out.weight")
        let outB = try DraughtsNNUECodec.quantizeInt32(outBias, scale: Double(quantization.qa) * Double(quantization.qb), expectedCount: spec.phaseBucketCount, name: "\(spec.prefix).out.bias")
        do {
            return try DraughtsVariantNNUE(spec: spec, quantization: quantization, featureWeights: ftW, featureBias: ftB, outputWeights: outW, outputBias: outB)
        } catch { throw .invalidConfig("Quantized tensor validation failed for \(spec.prefix)") }
    }
}

struct NNUEBatchTensors {
    let stmMatrix, nstmMatrix, bucketIndices, teacherEvalCp, outcomeZ, mask: MLXArray
    let totalWeight: Float
}

public enum DraughtsNNUETrainer {
    public static let architectureName = "DualBitboardNNUE-v2-SCReLU-INT16"

    public static func train(
        draughts100Samples: [DraughtsNNUETrainSample],
        checkersSamples: [DraughtsNNUETrainSample],
        config: DraughtsNNUETrainConfig = DraughtsNNUETrainConfig(),
        exportURL: URL? = nil
    ) throws(DraughtsNNUETrainerError) -> (nnue: DraughtsNNUE, result: DraughtsNNUETrainResult) {
        try config.validate()
        let quantization = try config.quantization()
        if let exportURL { try DraughtsNNUECodec.validateExportURL(exportURL) }
        let d100Run = try trainVariant(spec: config.draughts100Spec, samples: draughts100Samples, config: config, seedOffset: 0)
        let chkRun = try trainVariant(spec: config.checkersSpec, samples: checkersSamples, config: config, seedOffset: 1009)
        let d100Variant = try d100Run.model.quantize(quantization: quantization)
        let chkVariant = try chkRun.model.quantize(quantization: quantization)
        let nnue: DraughtsNNUE
        do { nnue = try DraughtsNNUE(draughts100: d100Variant, checkers: chkVariant) }
        catch { throw .invalidConfig("Failed to construct DraughtsNNUE bundle") }
        let d100QuantErr = try maxQuantErrorCp(model: d100Run.model, variant: d100Variant, samples: draughts100Samples)
        let chkQuantErr = try maxQuantErrorCp(model: chkRun.model, variant: chkVariant, samples: checkersSamples)
        let verification: DraughtsNNUEVerificationReport
        if let exportURL {
            verification = try exportAndVerifySafetensors(nnue, to: exportURL)
        } else {
            let encoded = try encodeSafetensors(nnue)
            do {
                verification = try DraughtsNNUE.verifySafetensorsData(encoded).report
            } catch {
                throw .invalidConfig("In-memory safetensors verification failed: \(error)")
            }
        }
        guard verification.draughts100.int16AccumulatorSafe, verification.checkers.int16AccumulatorSafe else {
            throw .quantizationOverflow("Quantized weights exceed safe INT16 accumulator bounds")
        }
        let result = DraughtsNNUETrainResult(
            draughts100Metrics: d100Run.metrics, checkersMetrics: chkRun.metrics,
            draughts100SampleCount: draughts100Samples.count, checkersSampleCount: checkersSamples.count,
            exportedPath: exportURL?.path, exportedSHA256: verification.sha256, verification: verification,
            draughts100MaxQuantErrorCp: d100QuantErr, checkersMaxQuantErrorCp: chkQuantErr,
            architecture: architectureName
        )
        return (nnue, result)
    }

    public static func trainVariant(
        spec: DraughtsVariantSpec,
        samples: [DraughtsNNUETrainSample],
        config: DraughtsNNUETrainConfig = DraughtsNNUETrainConfig(),
        seedOffset: UInt64 = 0
    ) throws(DraughtsNNUETrainerError) -> (model: DraughtsVariantNNUEModel, metrics: [DraughtsNNUEEpochMetrics]) {
        try config.validate()
        guard !samples.isEmpty else { throw .emptyDataset(spec.prefix) }
        try validateSamples(samples, for: spec)
        let model = DraughtsVariantNNUEModel(spec: spec, scoreScale: Float(config.scale), seed: config.seed &+ seedOffset)
        let optimizer = AdamW(learningRate: config.learningRate, weightDecay: config.weightDecay)
        var metrics: [DraughtsNNUEEpochMetrics] = []
        metrics.reserveCapacity(config.epochs)
        for epoch in 0 ..< config.epochs {
            optimizer.learningRate = config.scheduledLearningRate(epoch: epoch)
            let order = shuffledIndices(count: samples.count, seed: config.seed &+ seedOffset &+ UInt64(epoch) &* 0x9E37_79B9_7F4A_7C15)
            metrics.append(try runEpoch(model: model, optimizer: optimizer, samples: samples, order: order, config: config, epochIndex: epoch))
        }
        return (model, metrics)
    }

    private static func runEpoch(
        model: DraughtsVariantNNUEModel, optimizer: AdamW, samples: [DraughtsNNUETrainSample],
        order: [Int], config: DraughtsNNUETrainConfig, epochIndex: Int
    ) throws(DraughtsNNUETrainerError) -> DraughtsNNUEEpochMetrics {
        let qatQuant: DraughtsNNUEQuantization? = if config.quantizationAwareRounding {
            try config.quantization()
        } else {
            nil
        }
        var (totalSum, scoreSum, wdlSum, weightSum) = (0.0, 0.0, 0.0, 0.0)
        var start = 0
        while start < order.count {
            let end = min(order.count, start + config.batchSize)
            var slice: [DraughtsNNUETrainSample] = []
            slice.reserveCapacity(end - start)
            for idx in start ..< end { slice.append(samples[order[idx]]) }
            let batch = try buildBatch(spec: model.spec, samples: slice)
            if batch.totalWeight <= 0 {
                start = end
                continue
            }
            let step = try trainStep(model: model, optimizer: optimizer, batch: batch, config: config, quantization: qatQuant)
            let w = Double(batch.totalWeight)
            totalSum += Double(step.total) * w; scoreSum += Double(step.score) * w
            wdlSum += Double(step.wdl) * w; weightSum += w
            start = end
        }
        guard weightSum > 0 else { throw .invalidSample("Zero total weight in epoch \(epochIndex + 1)") }
        return DraughtsNNUEEpochMetrics(
            epoch: epochIndex + 1, totalLoss: Float(totalSum / weightSum),
            scoreLoss: Float(scoreSum / weightSum), wdlLoss: Float(wdlSum / weightSum)
        )
    }

    private static func trainStep(
        model: DraughtsVariantNNUEModel, optimizer: AdamW, batch: NNUEBatchTensors,
        config: DraughtsNNUETrainConfig, quantization: DraughtsNNUEQuantization?
    ) throws(DraughtsNNUETrainerError) -> (total: Float, score: Float, wdl: Float) {
        let lossCfg = config.effectiveLossConfig(for: model.spec)
        let vg = valueAndGrad(model: model) { mod, _ -> [MLXArray] in
            let out = mod.forward(
                stmMatrix: batch.stmMatrix, nstmMatrix: batch.nstmMatrix,
                bucketIndices: batch.bucketIndices, quantization: quantization
            )
            let losses = SolverLosses.nnueCombinedLoss(
                scorePredCp: out.scoreCp, wdlLogits: out.wdlLogits,
                teacherEvalCp: batch.teacherEvalCp, outcomeZ: batch.outcomeZ,
                mask: batch.mask, config: lossCfg
            )
            return [losses.total, losses.score, losses.wdl]
        }
        let (vals, grads) = vg(model, [])
        let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: config.maxGradNorm)
        optimizer.update(model: model, gradients: clipped)
        if let limit = config.lossConfig.quantWeightLimit {
            model.clampWeights(
                featureLimit: config.safeFeatureWeightLimit(for: model.spec, requested: limit),
                outputLimit: config.safeOutputWeightLimit(requested: limit)
            )
        }
        eval(vals, optimizer, model.parameters())
        let (total, score, wdl) = (vals[0].item(Float.self), vals[1].item(Float.self), vals[2].item(Float.self))
        guard total.isFinite, score.isFinite, wdl.isFinite else {
            throw .nonFiniteValue("loss(total=\(total), score=\(score), wdl=\(wdl))")
        }
        return (total, score, wdl)
    }

    public static func encodeSafetensors(_ nnue: DraughtsNNUE) throws(DraughtsNNUETrainerError) -> Data {
        try DraughtsNNUECodec.encodeSafetensors(nnue, architecture: architectureName)
    }

    public static func exportSafetensors(_ nnue: DraughtsNNUE, to url: URL) throws(DraughtsNNUETrainerError) {
        _ = try exportAndVerifySafetensors(nnue, to: url)
    }

    public static func exportAndVerifySafetensors(
        _ nnue: DraughtsNNUE,
        to url: URL
    ) throws(DraughtsNNUETrainerError) -> DraughtsNNUEVerificationReport {
        try DraughtsNNUECodec.exportSafetensors(nnue, to: url, architecture: architectureName)
    }
}

extension DraughtsNNUETrainer {
    static func validateSamples(_ samples: [DraughtsNNUETrainSample], for spec: DraughtsVariantSpec) throws(DraughtsNNUETrainerError) {
        var totalWeight = 0.0
        for sample in samples {
            totalWeight += try validateSample(sample, for: spec)
        }
        guard totalWeight > 0 else { throw .invalidSample("Dataset total weight must be positive") }
    }

    private static func validateSample(_ sample: DraughtsNNUETrainSample, for spec: DraughtsVariantSpec) throws(DraughtsNNUETrainerError) -> Double {
        let (f, t) = (sample.features, sample.target)
        guard f.variant.rawValue == spec.prefix else { throw .invalidSample("Expected variant \(spec.prefix), got \(f.variant.rawValue)") }
        guard f.featureCount == spec.featureCount else { throw .featureMismatch(expected: spec.featureCount, actual: f.featureCount) }
        guard f.totalPieces > 0, !f.stm.isEmpty, f.stm.count == f.nstm.count, f.totalPieces == f.stm.count else {
            throw .invalidSample("Sample must have positive balanced features matching totalPieces")
        }
        for idx in f.stm where !(0 ..< spec.featureCount).contains(idx) {
            throw .invalidSample("Feature index \(idx) out of bounds 0..<\(spec.featureCount)")
        }
        for idx in f.nstm where !(0 ..< spec.featureCount).contains(idx) {
            throw .invalidSample("Feature index \(idx) out of bounds 0..<\(spec.featureCount)")
        }
        guard t.teacherEvalCp.isFinite, t.outcomeZ.isFinite, t.weight.isFinite else { throw .nonFiniteValue("sample target") }
        guard (0 ... 1).contains(t.outcomeZ), t.weight >= 0 else { throw .invalidSample("outcomeZ must be in 0...1 and weight >= 0") }
        return Double(t.weight)
    }

    static func buildBatch(spec: DraughtsVariantSpec, samples: [DraughtsNNUETrainSample]) throws(DraughtsNNUETrainerError) -> NNUEBatchTensors {
        guard !samples.isEmpty else { throw .emptyDataset(spec.prefix) }
        try validateSamples(samples, for: spec)
        let (n, fCount) = (samples.count, spec.featureCount)
        var stmFlat = [Float](repeating: 0, count: n * fCount)
        var nstmFlat = [Float](repeating: 0, count: n * fCount)
        var buckets = [Int32](repeating: 0, count: n)
        var teachers = [Float](repeating: 0, count: n)
        var outcomes = [Float](repeating: 0, count: n)
        var weights = [Float](repeating: 0, count: n)
        var weightSum: Float = 0
        for row in 0 ..< n {
            let s = samples[row]
            let rowBase = row * fCount
            for idx in s.features.stm { stmFlat[rowBase + idx] += 1 }
            for idx in s.features.nstm { nstmFlat[rowBase + idx] += 1 }
            let clamped = max(1, s.features.totalPieces)
            buckets[row] = Int32(max(0, min(spec.phaseBucketCount - 1, (clamped - 1) / spec.piecesPerBucketDivisor)))
            teachers[row] = s.target.teacherEvalCp; outcomes[row] = s.target.outcomeZ
            weights[row] = s.target.weight; weightSum += s.target.weight
        }
        return NNUEBatchTensors(
            stmMatrix: MLXArray(stmFlat, [n, fCount]), nstmMatrix: MLXArray(nstmFlat, [n, fCount]),
            bucketIndices: MLXArray(buckets), teacherEvalCp: MLXArray(teachers),
            outcomeZ: MLXArray(outcomes), mask: MLXArray(weights), totalWeight: weightSum
        )
    }

    private static func shuffledIndices(count: Int, seed: UInt64) -> [Int] {
        var order = Array(0 ..< count)
        guard count > 1 else { return order }
        var rng = EnvRNG(seed: seed)
        for i in stride(from: count - 1, through: 1, by: -1) {
            let j = Int(rng.next() % UInt64(i + 1))
            if i != j { order.swapAt(i, j) }
        }
        return order
    }
}
