import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class TinySteerDistillProbeModule: Module {
    @ModuleInfo(key: "proj") var proj: Linear
    @ModuleInfo(key: "head") var head: Linear
    var sawTrainingMode = false

    init(hiddenDim: Int, vocabSize: Int, seed: UInt64) {
        let projLayer = Linear(hiddenDim, hiddenDim, bias: true)
        let headLayer = Linear(hiddenDim, vocabSize, bias: true)
        projLayer.update(parameters: ModuleParameters.unflattened([
            "weight": MLXRandom.normal([hiddenDim, hiddenDim], dtype: .float32, key: MLXRandom.key(seed)) * Float(0.35),
            "bias": MLXRandom.normal([hiddenDim], dtype: .float32, key: MLXRandom.key(seed + 1)) * Float(0.1),
        ]))
        headLayer.update(parameters: ModuleParameters.unflattened([
            "weight": MLXRandom.normal([vocabSize, hiddenDim], dtype: .float32, key: MLXRandom.key(seed + 2)) * Float(0.35),
            "bias": MLXRandom.normal([vocabSize], dtype: .float32, key: MLXRandom.key(seed + 3)) * Float(0.1),
        ]))
        self._proj.wrappedValue = projLayer
        self._head.wrappedValue = headLayer
        super.init()
        eval(self)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        sawTrainingMode = training
        return head(silu(proj(x)))
    }
}

private func referenceForwardKLDouble(steered: [Double], student: [Double]) -> Double {
    func logSoftmax(_ values: [Double]) -> [Double] {
        let maxVal = values.max() ?? 0.0
        let sumExp = values.reduce(0.0) { $0 + exp($1 - maxVal) }
        let lse = maxVal + log(sumExp)
        return values.map { $0 - lse }
    }
    let lp = logSoftmax(steered)
    let lq = logSoftmax(student)
    var total = 0.0
    for idx in 0 ..< lp.count { total += exp(lp[idx]) * (lp[idx] - lq[idx]) }
    return total
}

private func forwardTotalLoss(
    model: TinySteerDistillProbeModule, batch: SteerDistillBatch, config: SteerDistillLossConfig
) -> Float {
    let wasTraining = model.training
    model.train(true)
    defer { model.train(wasTraining) }
    let logits = model(batch.inputs)
    let loss = MLXSteerDistillLoss.compute(
        studentLogits: logits, targets: batch.targets, masks: batch.masks, teachers: batch.teachers, config: config
    ).totalLoss
    eval(loss)
    return loss.item(Float.self)
}

private func maxCentralDiffGradientError(
    model: TinySteerDistillProbeModule, batch: SteerDistillBatch,
    config: SteerDistillLossConfig, analytical: ModuleParameters, epsilon: Float = 1e-3
) throws -> Float {
    let flatAnalytical = Dictionary(uniqueKeysWithValues: analytical.flattened())
    let snapshot: [(key: String, shape: [Int], values: [Float])] = model.trainableParameters().flattened().map {
        ($0.0, $0.1.shape, $0.1.asType(.float32).asArray(Float.self))
    }
    var maxErr: Float = 0
    for entry in snapshot {
        let analyticGrad = try #require(flatAnalytical[entry.key]).asType(.float32).asArray(Float.self)
        for idx in 0 ..< entry.values.count {
            var plus = entry.values
            plus[idx] += epsilon
            model.update(parameters: ModuleParameters.unflattened([entry.key: MLXArray(plus).reshaped(entry.shape)]))
            let lossPlus = forwardTotalLoss(model: model, batch: batch, config: config)

            var minus = entry.values
            minus[idx] -= epsilon
            model.update(parameters: ModuleParameters.unflattened([entry.key: MLXArray(minus).reshaped(entry.shape)]))
            let lossMinus = forwardTotalLoss(model: model, batch: batch, config: config)

            let numerical = (lossPlus - lossMinus) / (2 * epsilon)
            maxErr = Swift.max(maxErr, abs(numerical - analyticGrad[idx]))
        }
        model.update(parameters: ModuleParameters.unflattened([entry.key: MLXArray(entry.values).reshaped(entry.shape)]))
        eval(model)
    }
    return maxErr
}

@Suite("W47SteerDistillMLXTests", .serialized)
struct W47SteerDistillMLXTests {
    @Test("Central finite-difference gradient parity holds within 1e-3 for FKL branch in train(true) mode")
    func fklBranchFiniteDifferenceGradientParity() throws {
        let model = TinySteerDistillProbeModule(hiddenDim: 3, vocabSize: 5, seed: 4701)
        model.train(false)
        let inputs = MLXRandom.normal([2, 4, 3], dtype: .float32, key: MLXRandom.key(4710))
        let steered = MLXRandom.normal([2, 4, 5], dtype: .float32, key: MLXRandom.key(4711))
        eval(inputs, steered)
        let turn0Mask = try SteerDistillMasks.assistantSpanMask(sequenceLength: 4, assistantStart: 1, terminatorIndex: 3)
        let turn1Mask = try SteerDistillMasks.assistantSpanMask(sequenceLength: 4, assistantStart: 2, terminatorIndex: 3)
        let assistantMask = MLXArray(turn0Mask + turn1Mask).reshaped(2, 4)
        let steeredMask = MLXArray([Float(1), 1, 1, 1, 0, 0, 0, 0]).reshaped(2, 4)
        let ceMask = MLXArray.zeros([2, 4], dtype: .float32)
        let targets = MLXArray([Int32(0), 2, 4, 1, 0, 0, 3, 2]).reshaped(2, 4)
        let batch = SteerDistillBatch(
            inputs: inputs, targets: targets,
            masks: SteerDistillMasks(assistantMask: assistantMask, steeredMask: steeredMask, ceMask: ceMask),
            teachers: SteerDistillTeacherLogits(steeredLogits: steered)
        )
        let config = SteerDistillLossConfig(fklWeight: 1.25, ceWeight: 1.0, uncorrectedMode: .goldCE)
        let step = try SteerDistillStepRunner.runStep(model: model, batch: batch, config: config) { $0($1) }
        #expect(model.sawTrainingMode && !model.training)
        #expect(step.fklTurnsUsed == 1 && step.tokenCounts.fkl == 3 && step.tokenCounts.ce == 0)
        #expect(step.ceLoss == 0 && step.retentionKLLoss == 0 && step.fklLoss > 0)
        #expect(abs(step.totalLoss - 1.25 * step.fklLoss) < 1e-5)
        let maxError = try maxCentralDiffGradientError(
            model: model, batch: batch, config: config, analytical: step.gradients
        )
        #expect(maxError < 1e-3, "FKL max finite-difference gradient error was \(maxError)")
    }

    @Test("Central finite-difference gradient parity holds within 1e-3 for CE branch in train(true) mode")
    func ceBranchFiniteDifferenceGradientParity() throws {
        let model = TinySteerDistillProbeModule(hiddenDim: 3, vocabSize: 5, seed: 4702)
        model.train(false)
        let inputs = MLXRandom.normal([2, 4, 3], dtype: .float32, key: MLXRandom.key(4720))
        eval(inputs)
        let assistantMask = MLXArray([Float(0), 1, 1, 1, 0, 0, 1, 1]).reshaped(2, 4)
        let steeredMask = MLXArray.zeros([2, 4], dtype: .float32)
        let ceMask = MLXArray([Float(1), 1, 1, 1, 1, 1, 1, 1]).reshaped(2, 4)
        let targets = MLXArray([Int32(-100), 1, 3, 4, -100, -100, 2, 0]).reshaped(2, 4)
        let batch = SteerDistillBatch(
            inputs: inputs, targets: targets,
            masks: SteerDistillMasks(assistantMask: assistantMask, steeredMask: steeredMask, ceMask: ceMask)
        )
        let config = SteerDistillLossConfig(fklWeight: 1.0, ceWeight: 0.8, uncorrectedMode: .goldCE)
        let step = try SteerDistillStepRunner.runStep(model: model, batch: batch, config: config) { $0($1) }
        #expect(model.sawTrainingMode && !model.training)
        #expect(step.fklTurnsUsed == 0 && step.fklLoss == 0 && step.retentionKLLoss == 0)
        #expect(step.tokenCounts.ce == 5 && step.ceLoss > 0)
        #expect(abs(step.totalLoss - 0.8 * step.ceLoss) < 1e-5)
        let maxError = try maxCentralDiffGradientError(
            model: model, batch: batch, config: config, analytical: step.gradients
        )
        #expect(maxError < 1e-3, "CE max finite-difference gradient error was \(maxError)")
    }

    @Test("Piecewise FKL plus retention KL and CE matches central differences and normalizes branches independently")
    func combinedPiecewiseAndSeparateNormalization() throws {
        let model = TinySteerDistillProbeModule(hiddenDim: 3, vocabSize: 5, seed: 4703)
        model.train(false)
        let inputs = MLXRandom.normal([2, 4, 3], dtype: .float32, key: MLXRandom.key(4730))
        let steered = MLXRandom.normal([2, 4, 5], dtype: .float32, key: MLXRandom.key(4731))
        let reference = MLXRandom.normal([2, 4, 5], dtype: .float32, key: MLXRandom.key(4732))
        eval(inputs, steered, reference)
        let assistantMask = MLXArray([Float(0), 1, 1, 1, 0, 1, 1, 1]).reshaped(2, 4)
        let steeredMask = MLXArray([Float(1), 1, 1, 1, 0, 0, 0, 0]).reshaped(2, 4)
        let ceMask = MLXArray([Float(0), 0, 0, 0, 1, 1, 1, 1]).reshaped(2, 4)
        let targets = MLXArray([Int32(0), 1, 2, 3, 0, 4, 2, 1]).reshaped(2, 4)
        let batch = SteerDistillBatch(
            inputs: inputs, targets: targets,
            masks: SteerDistillMasks(assistantMask: assistantMask, steeredMask: steeredMask, ceMask: ceMask),
            teachers: SteerDistillTeacherLogits(steeredLogits: steered, referenceLogits: reference)
        )
        let config = SteerDistillLossConfig(
            fklWeight: 1.5, ceWeight: 0.7, retentionKLWeight: 0.4, uncorrectedMode: .goldCEPlusRetentionKL
        )
        let step = try SteerDistillStepRunner.runStep(model: model, batch: batch, config: config) { $0($1) }
        #expect(step.fklTurnsUsed == 1 && step.fklLoss > 0 && step.ceLoss > 0 && step.retentionKLLoss > 0)
        #expect(abs(step.totalLoss - (1.5 * step.fklLoss + 0.7 * step.ceLoss + 0.4 * step.retentionKLLoss)) < 1e-5)
        let maxError = try maxCentralDiffGradientError(
            model: model, batch: batch, config: config, analytical: step.gradients
        )
        #expect(maxError < 1e-3)
        let fewerCEMask = MLXArray([Float(0), 0, 0, 0, 0, 1, 0, 0]).reshaped(2, 4)
        let batchFewerCE = SteerDistillBatch(
            inputs: inputs, targets: targets,
            masks: SteerDistillMasks(assistantMask: assistantMask, steeredMask: steeredMask, ceMask: fewerCEMask),
            teachers: SteerDistillTeacherLogits(steeredLogits: steered, referenceLogits: reference)
        )
        let stepFewerCE = try SteerDistillStepRunner.runStep(model: model, batch: batchFewerCE, config: config) { $0($1) }
        #expect(abs(stepFewerCE.fklLoss - step.fklLoss) < 1e-6)
    }
}

extension W47SteerDistillMLXTests {
    @Test("Full-vocab forward KL satisfies FKL(p || p) == 0, FKL(p || q) > 0, keeps tail mass, and enforces DJ-5 numerics")
    func fullVocabForwardKLProperties() {
        let pLogits = MLXArray([Float(2.0), -0.5, 1.25, -3.5, -6.0]).reshaped(1, 5)
        let qLogits = MLXArray([Float(1.1), 0.75, -0.4, -2.0, -4.5]).reshaped(1, 5)
        let shiftedP = pLogits + MLXArray(Float(7.5))
        let selfKL = MLXSteerDistillLoss.fullVocabForwardKL(steeredLogits: pLogits, studentLogits: pLogits)
        let shiftedKL = MLXSteerDistillLoss.fullVocabForwardKL(steeredLogits: pLogits, studentLogits: shiftedP)
        let diffKL = MLXSteerDistillLoss.fullVocabForwardKL(steeredLogits: pLogits, studentLogits: qLogits)
        eval(selfKL, shiftedKL, diffKL)
        #expect(selfKL.item(Float.self) == 0.0)
        #expect(abs(shiftedKL.item(Float.self)) < 1e-6)
        let oracle = referenceForwardKLDouble(
            steered: [2.0, -0.5, 1.25, -3.5, -6.0], student: [1.1, 0.75, -0.4, -2.0, -4.5]
        )
        #expect(diffKL.item(Float.self) > 0.0 && abs(Double(diffKL.item(Float.self)) - oracle) < 1e-5)

        let perturbedTail = MLXArray([Float(1.1), 0.75, -0.4, -2.0, -9.5]).reshaped(1, 5)
        let tailKL = MLXSteerDistillLoss.fullVocabForwardKL(steeredLogits: pLogits, studentLogits: perturbedTail)
        eval(tailKL)
        let tailOracle = referenceForwardKLDouble(
            steered: [2.0, -0.5, 1.25, -3.5, -6.0], student: [1.1, 0.75, -0.4, -2.0, -9.5]
        )
        #expect(abs(Double(tailKL.item(Float.self)) - tailOracle) < 1e-5)
        #expect(abs(tailOracle - oracle) > 1e-4)
        #expect(abs(Double(tailKL.item(Float.self) - diffKL.item(Float.self)) - (tailOracle - oracle)) < 2e-5)

        let bf16Self = MLXSteerDistillLoss.fullVocabForwardKL(
            steeredLogits: pLogits.asType(.bfloat16), studentLogits: pLogits.asType(.bfloat16)
        )
        let nanKL = MLXSteerDistillLoss.fullVocabForwardKL(
            steeredLogits: MLXArray([Float.nan, 0.0, 1.0]).reshaped(1, 3),
            studentLogits: MLXArray([Float(0.0), 1.0, 2.0]).reshaped(1, 3)
        )
        eval(bf16Self, nanKL)
        #expect(bf16Self.dtype == .float32 && bf16Self.item(Float.self) == 0.0)
        #expect(nanKL.item(Float.self).isNaN)
    }

    @Test("Signed A_ONLY_FALLBACK receipt verifies round-trip integrity and rejects any tampering or foreign key")
    func signedFallbackReceiptVerificationAndTamperDetection() throws {
        let signingKey = Curve25519.Signing.PrivateKey()
        let otherKey = Curve25519.Signing.PrivateKey()
        let decision = try SteerDistillPrelabelGate.evaluateBatch(
            runID: "p202-empty", turns: [], controlTokenIDs: [100, 101], signingKey: signingKey
        )
        #expect(decision.mode == .aOnlyFallback && !decision.armBAllowed && decision.eligibleCorrections == 0)
        let receipt = try #require(decision.fallbackReceipt)
        #expect(receipt.status == SteerDistillFallbackReceipt.fallbackStatus)
        #expect(!receipt.armBAllowed && receipt.eligibleCorrections == 0)
        #expect(receipt.verifySignature(expectedPublicKey: signingKey.publicKey))
        #expect(!receipt.verifySignature(expectedPublicKey: otherKey.publicKey))

        let encoded = try JSONEncoder().encode(receipt)
        let decoded = try JSONDecoder().decode(SteerDistillFallbackReceipt.self, from: encoded)
        #expect(decoded == receipt && decoded.verifySignature(expectedPublicKey: signingKey.publicKey))

        var tampered = receipt
        tampered.armBAllowed = true
        #expect(!tampered.verifySignature(expectedPublicKey: signingKey.publicKey))
    }

    @Test("Zero eligible turns emit A_ONLY_FALLBACK and block Arm B trainer before mutating weights")
    func zeroEligibleTurnsBlockArmBStep() throws {
        let controlIDs: Set<Int32> = [100, 101, 102]
        let signingKey = Curve25519.Signing.PrivateKey()
        let nativeAlreadyRight = SteerDistillPrelabelTurn(
            turnID: "t0",
            native: SteerDistillTurnBranch(prefixTokens: [100, 5, 101], logits: MLXArray([Float(0.1), 2.5, 0.2]), verifiedCorrect: true),
            guided: SteerDistillTurnBranch(prefixTokens: [100, 5, 101], logits: MLXArray([Float(2.5), 0.1, 0.2]), verifiedCorrect: true)
        )
        let noDivergence = SteerDistillPrelabelTurn(
            turnID: "t1",
            native: SteerDistillTurnBranch(prefixTokens: [100, 6, 101], logits: MLXArray([Float(0.1), 2.5, 0.2]), verifiedCorrect: false),
            guided: SteerDistillTurnBranch(prefixTokens: [100, 6, 101], logits: MLXArray([Float(0.2), 2.6, 0.1]), verifiedCorrect: true)
        )
        let decision = try SteerDistillPrelabelGate.evaluateBatch(
            runID: "p202-zero-eligible", turns: [nativeAlreadyRight, noDivergence],
            controlTokenIDs: controlIDs, signingKey: signingKey
        )
        #expect(decision.mode == .aOnlyFallback && !decision.armBAllowed && decision.eligibleCorrections == 0)
        let receipt = try #require(decision.fallbackReceipt)
        #expect(receipt.status == "A_ONLY_FALLBACK")
        #expect(receipt.rejectionCounts[SteerDistillTurnRejection.nativeAlreadyCorrect.rawValue] == 1)
        #expect(receipt.rejectionCounts[SteerDistillTurnRejection.noArgMaxDivergence.rawValue] == 1)
        #expect(receipt.verifySignature(expectedPublicKey: signingKey.publicKey))

        let model = TinySteerDistillProbeModule(hiddenDim: 2, vocabSize: 3, seed: 4740)
        let beforeWeights = model.head.weight.asType(.float32).asArray(Float.self)
        let batch = SteerDistillBatch(
            inputs: MLXArray.ones([1, 2, 2], dtype: .float32),
            targets: MLXArray([Int32(0), 1]).reshaped(1, 2),
            masks: SteerDistillMasks(
                assistantMask: MLXArray.ones([1, 2], dtype: .float32),
                steeredMask: MLXArray.zeros([1, 2], dtype: .float32),
                ceMask: MLXArray.ones([1, 2], dtype: .float32)
            ),
            prelabelDecision: decision
        )
        #expect(throws: SteerDistillError.fallbackRequired(receipt: receipt)) {
            _ = try SteerDistillStepRunner.runStep(model: model, batch: batch, optimizer: SGD(learningRate: 0.1)) { $0($1) }
        }
        #expect(model.head.weight.asType(.float32).asArray(Float.self) == beforeWeights)
    }
}

extension W47SteerDistillMLXTests {
    @Test("Non-finite NaN/Inf logits fail closed before argmax across FP32 and BF16")
    func nonFiniteLogitsFailClosedBeforeArgMax() throws {
        let controlIDs: Set<Int32> = [100, 101]
        for badVector in [[Float.nan, 1.0, 2.0], [Float.infinity, 1.0, 2.0], [-Float.infinity, 1.0, 2.0]] {
            let fp32 = MLXArray(badVector)
            #expect(throws: SteerDistillError.nonFiniteLogits(stage: "step")) {
                _ = try SteerDistillPrelabelGate.verifiedArgMax(fp32, stage: "step")
            }
            #expect(throws: SteerDistillError.nonFiniteLogits(stage: "bf16")) {
                _ = try SteerDistillPrelabelGate.verifiedArgMax(fp32.asType(.bfloat16), stage: "bf16")
            }
        }
        let ok = try SteerDistillPrelabelGate.verifiedArgMax(MLXArray([Float(0.2), 3.1, 1.4]), stage: "step")
        #expect(ok.item(Int32.self) == 1)

        let nanNative = SteerDistillPrelabelTurn(
            turnID: "nan-native",
            native: SteerDistillTurnBranch(prefixTokens: [100, 7, 101], logits: MLXArray([Float.nan, 0.5, 1.0]), verifiedCorrect: false),
            guided: SteerDistillTurnBranch(prefixTokens: [100, 7, 101], logits: MLXArray([Float(0.2), 2.0, 0.1]), verifiedCorrect: true)
        )
        let nanVerdict = SteerDistillPrelabelGate.evaluateTurn(nanNative, controlTokenIDs: controlIDs)
        #expect(!nanVerdict.eligible && nanVerdict.rejection == .nonFiniteNativeLogits)
        #expect(nanVerdict.nativeArgMaxTokens == nil && nanVerdict.guidedArgMaxTokens == nil)

        let infGuided = SteerDistillPrelabelTurn(
            turnID: "inf-guided",
            native: SteerDistillTurnBranch(prefixTokens: [100, 7, 101], logits: MLXArray([Float(0.2), 0.5, 1.0]), verifiedCorrect: false),
            guided: SteerDistillTurnBranch(prefixTokens: [100, 7, 101], logits: MLXArray([Float(0.2), Float.infinity, 0.1]), verifiedCorrect: true)
        )
        let infVerdict = SteerDistillPrelabelGate.evaluateTurn(infGuided, controlTokenIDs: controlIDs)
        #expect(!infVerdict.eligible && infVerdict.rejection == .nonFiniteGuidedLogits)
        #expect(infVerdict.nativeArgMaxTokens == nil && infVerdict.guidedArgMaxTokens == nil)
    }

    @Test("Ordered control-token parity rejects injected, dropped, or reordered control tokens and admits clean corrections")
    func controlTokenParityGate() throws {
        let controlIDs: Set<Int32> = [100, 101, 102]
        #expect(throws: SteerDistillError.controlTokenParityMismatch(nativeControlTokens: [100, 101], guidedControlTokens: [100, 102, 101])) {
            try SteerDistillPrelabelGate.verifyControlTokenParity(
                nativePrefixTokens: [100, 10, 11, 101], guidedPrefixTokens: [100, 10, 102, 11, 101], controlTokenIDs: controlIDs
            )
        }
        #expect(throws: SteerDistillError.controlTokenParityMismatch(nativeControlTokens: [100, 101], guidedControlTokens: [101, 100])) {
            try SteerDistillPrelabelGate.verifyControlTokenParity(
                nativePrefixTokens: [100, 10, 101], guidedPrefixTokens: [101, 10, 100], controlTokenIDs: controlIDs
            )
        }
        let mismatched = SteerDistillPrelabelTurn(
            turnID: "mismatch",
            native: SteerDistillTurnBranch(prefixTokens: [100, 12, 101], logits: MLXArray([Float(2.0), 0.1, 0.0]), verifiedCorrect: false),
            guided: SteerDistillTurnBranch(prefixTokens: [100, 102, 12, 101], logits: MLXArray([Float(0.1), 2.5, 0.0]), verifiedCorrect: true)
        )
        let valid = SteerDistillPrelabelTurn(
            turnID: "valid-correction",
            native: SteerDistillTurnBranch(
                prefixTokens: [100, 12, 13, 101],
                logits: MLXArray([Float(2.0), 0.1, 0.0, 0.1, 1.8, 0.2]).reshaped(2, 3),
                verifiedCorrect: false
            ),
            guided: SteerDistillTurnBranch(
                prefixTokens: [100, 44, 101],
                logits: MLXArray([Float(0.1), 2.5, 0.0, 0.1, 1.8, 0.2]).reshaped(2, 3),
                verifiedCorrect: true
            )
        )
        let decision = try SteerDistillPrelabelGate.evaluateBatch(
            runID: "p202-eligible", turns: [mismatched, valid], controlTokenIDs: controlIDs
        )
        #expect(decision.mode == .armBSteerDistill && decision.armBAllowed)
        #expect(decision.eligibleCorrections == 1 && decision.eligibleTurnIDs == ["valid-correction"])
        #expect(decision.fallbackReceipt == nil)
    }

    @Test("TinyModel Qwen3Small and PHOTON steps preserve training mode, update safely, and fail closed on invalid inputs")
    func tinyModelStepAndFailClosedGuards() throws {
        let model = try TinyModel.make(.qwen3Small)
        let module = model as Module
        module.train(false)
        let inputs = MLXArray([Int32(1), 2, 3, 4, 5, 6, 6, 5, 4, 3, 2, 1]).reshaped(2, 6)
        let targets = MLXArray([Int32(2), 3, 4, 5, 6, 7, 5, 4, 3, 2, 1, 8]).reshaped(2, 6)
        let steered = MLXRandom.normal([2, 6, 256], dtype: .float32, key: MLXRandom.key(4750))
        let reference = MLXRandom.normal([2, 6, 256], dtype: .float32, key: MLXRandom.key(4751))
        eval(steered, reference)
        let turn0 = try SteerDistillMasks.assistantSpanMask(sequenceLength: 6, assistantStart: 2, terminatorIndex: 5)
        let turn1 = try SteerDistillMasks.assistantSpanMask(sequenceLength: 6, assistantStart: 3, terminatorIndex: 5)
        let assistantMask = MLXArray(turn0 + turn1).reshaped(2, 6)
        let steeredMask = MLXArray([Float(1), 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]).reshaped(2, 6)
        let ceMask = MLXArray([Float(0), 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]).reshaped(2, 6)
        let batch = SteerDistillBatch(
            inputs: inputs, targets: targets,
            masks: SteerDistillMasks(assistantMask: assistantMask, steeredMask: steeredMask, ceMask: ceMask),
            teachers: SteerDistillTeacherLogits(steeredLogits: steered, referenceLogits: reference)
        )
        let config = SteerDistillLossConfig(fklWeight: 1.0, ceWeight: 0.0, retentionKLWeight: 0.5, uncorrectedMode: .retentionKL)
        let result = try SteerDistillStepRunner.runLanguageModelStep(
            model: model, batch: batch, config: config, optimizer: SGD(learningRate: 1e-3)
        )
        #expect(!module.training && result.didApplyOptimizerUpdate && result.hasFiniteGradients)
        #expect(result.fklTurnsUsed == 1 && result.tokenCounts.fkl == 4 && result.tokenCounts.retention == 3 && result.tokenCounts.ce == 0)
        #expect(result.fklLoss.isFinite && result.retentionKLLoss.isFinite && result.totalLoss.isFinite)

        let photon = try #require(try TinyModel.make(.photon) as? PHOTONModel)
        photon.train(false)
        let pSteered = MLXRandom.normal([1, 5, photon.vocabularySize], dtype: .float32, key: MLXRandom.key(4755))
        eval(pSteered)
        let pBatch = SteerDistillBatch(
            inputs: MLXArray([Int32(1), 2, 3, 4, 5]).reshaped(1, 5),
            targets: MLXArray([Int32(2), 3, 4, 5, 6]).reshaped(1, 5),
            masks: SteerDistillMasks(
                assistantMask: MLXArray([Float(0), 0, 1, 1, 1]).reshaped(1, 5),
                steeredMask: MLXArray.ones([1, 5], dtype: .float32),
                ceMask: MLXArray.zeros([1, 5], dtype: .float32)
            ),
            teachers: SteerDistillTeacherLogits(steeredLogits: pSteered)
        )
        let pRes = try SteerDistillStepRunner.runLanguageModelStep(model: photon, batch: pBatch)
        #expect(!photon.training && pRes.hasFiniteGradients && pRes.fklTurnsUsed == 1 && pRes.totalLoss.isFinite)

        let overlapBatch = SteerDistillBatch(
            inputs: inputs, targets: targets,
            masks: SteerDistillMasks(assistantMask: assistantMask, steeredMask: assistantMask, ceMask: assistantMask),
            teachers: SteerDistillTeacherLogits(steeredLogits: steered, referenceLogits: reference)
        )
        #expect(throws: SteerDistillError.self) {
            _ = try SteerDistillStepRunner.runLanguageModelStep(model: model, batch: overlapBatch, config: config)
        }
        let nanSteered = MLXArray(Array(repeating: Float.nan, count: 2 * 6 * 256)).reshaped(2, 6, 256)
        let nanBatch = SteerDistillBatch(
            inputs: inputs, targets: targets,
            masks: SteerDistillMasks(assistantMask: assistantMask, steeredMask: steeredMask, ceMask: ceMask),
            teachers: SteerDistillTeacherLogits(steeredLogits: nanSteered, referenceLogits: reference)
        )
        #expect(throws: SteerDistillError.nonFiniteLogits(stage: "steered_teacher")) {
            _ = try SteerDistillStepRunner.runLanguageModelStep(model: model, batch: nanBatch, config: config)
        }
    }
}

extension W47SteerDistillMLXTests {
    @Test
    func outOfRangeTargetCannotWrapIntoVocabulary() throws {
        let model = TinySteerDistillProbeModule(hiddenDim: 3, vocabSize: 5, seed: 4790)
        let inputs = MLXArray.ones([1, 2, 3], dtype: .float32)
        let mask = MLXArray([Float(1), 0]).reshaped(1, 2)
        let masks = SteerDistillMasks(assistantMask: mask, steeredMask: MLXArray.zeros(like: mask), ceMask: mask)
        let before = model.proj.weight.asArray(Float.self)
        let optimizer = SGD(learningRate: 0.1, weightDecay: 0.5)
        for targets in [
            MLXArray([Int64(4_294_967_297), 1]), MLXArray([Int64(-4_294_967_295), 1]),
            MLXArray([UInt64(4_294_967_297), 1]), MLXArray([Float(1.5), 1])
        ] {
            let batch = SteerDistillBatch(inputs: inputs, targets: targets.reshaped(1, 2), masks: masks)
            #expect(throws: SteerDistillError.self) {
                _ = try SteerDistillStepRunner.runStep(model: model, batch: batch, optimizer: optimizer) { $0($1) }
            }
            #expect(model.proj.weight.asArray(Float.self) == before)
        }
        let targets = MLXArray([Int64(1), 4_294_967_297]).reshaped(1, 2)
        let valid = SteerDistillBatch(inputs: inputs, targets: targets, masks: masks)
        let step = try SteerDistillStepRunner.runStep(model: model, batch: valid, optimizer: optimizer) { $0($1) }
        #expect(step.didApplyOptimizerUpdate && step.tokenCounts.ce == 1)
    }

    @Test
    func emptySupervisionDoesNotApplyMomentumOrWeightDecay() throws {
        let model = TinySteerDistillProbeModule(hiddenDim: 3, vocabSize: 5, seed: 4791)
        let optim = SGD(learningRate: 0.1, momentum: 0.9, weightDecay: 0.3)
        let zeros = MLXArray.zeros([1, 2], dtype: .float32)
        let ones = MLXArray.ones([1, 2], dtype: .float32)
        func run(_ mask: MLXArray, _ weight: Float) throws -> SteerDistillStepResult {
            let batch = SteerDistillBatch(
                inputs: MLXArray.ones([1, 2, 3], dtype: .float32), targets: MLXArray([Int32(2), 3]).reshaped(1, 2),
                masks: SteerDistillMasks(assistantMask: mask, steeredMask: zeros, ceMask: ones)
            )
            return try SteerDistillStepRunner.runStep(
                model: model, batch: batch, config: SteerDistillLossConfig(ceWeight: weight), optimizer: optim
            ) { $0($1) }
        }
        let first = try run(ones, 1)
        #expect(first.didApplyOptimizerUpdate && first.tokenCounts.ce == 2)
        func snapshot() -> [String: [Float]] {
            Dictionary(uniqueKeysWithValues: model.parameters().flattened().map { ($0.0, $0.1.asArray(Float.self)) })
        }
        let before = snapshot()
        let empty = try run(zeros, 1)
        #expect(!empty.didApplyOptimizerUpdate && empty.tokenCounts.ce == 0 && empty.totalLoss == 0)
        let disabled = try run(ones, 0)
        #expect(!disabled.didApplyOptimizerUpdate && disabled.tokenCounts.ce == 2 && disabled.totalLoss == 0)
        #expect(snapshot() == before)
    }
}
