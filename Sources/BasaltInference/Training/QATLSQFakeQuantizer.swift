import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers

public struct LSQQuantConfig: Sendable, Equatable, Codable {
    public var bits: Int
    public var groupSize: Int
    public var signed: Bool
    public var gradScaleEnabled: Bool
    public var minStepSize: Float

    public init(
        bits: Int = 4,
        groupSize: Int = 32,
        signed: Bool = true,
        gradScaleEnabled: Bool = true,
        minStepSize: Float = 1e-6
    ) {
        self.bits = [2, 3, 4, 8].contains(bits) ? bits : 4
        self.groupSize = max(1, groupSize)
        self.signed = signed
        self.gradScaleEnabled = gradScaleEnabled
        self.minStepSize = max(1e-7, minStepSize)
    }

    public var qMin: Float {
        signed ? -Float(1 << (bits - 1)) : 0
    }

    public var qMax: Float {
        signed ? Float((1 << (bits - 1)) - 1) : Float((1 << bits) - 1)
    }
}

public struct QATPromotionReport: Sendable, Equatable {
    public let initialLoss: Float
    public let finalLoss: Float
    public let losses: [Float]
    public let gradNorms: [Float]
    public let allFinite: Bool
    public let strictlyDecreasing: Bool

    public init(
        initialLoss: Float,
        finalLoss: Float,
        losses: [Float],
        gradNorms: [Float],
        allFinite: Bool,
        strictlyDecreasing: Bool
    ) {
        self.initialLoss = initialLoss
        self.finalLoss = finalLoss
        self.losses = losses
        self.gradNorms = gradNorms
        self.allFinite = allFinite
        self.strictlyDecreasing = strictlyDecreasing
    }
}

public enum QATLSQFakeQuantizer {
    public static func initialStepSize(
        for weight: MLXArray,
        config: LSQQuantConfig = LSQQuantConfig()
    ) -> MLXArray {
        let wf = weight.asType(.float32)
        let cols = max(1, wf.dim(-1))
        let group = cols.isMultiple(of: config.groupSize) ? config.groupSize : cols
        let groups = cols / max(1, group)
        let grouped = wf.reshaped([-1, groups, group])
        let meanAbs = mean(abs(grouped), axis: -1, keepDims: true)
        let denom = max(Float(1.0), config.qMax.squareRoot())
        let initS = maximum(Float(2.0) * meanAbs / denom, MLXArray(config.minStepSize))
        return stopGradient(initS)
    }

    public static func fakeQuantize(
        weight: MLXArray,
        stepSize: MLXArray,
        config: LSQQuantConfig = LSQQuantConfig()
    ) -> MLXArray {
        let origShape = weight.shape
        let wf = weight.asType(.float32)
        let cols = max(1, wf.dim(-1))
        let group = cols.isMultiple(of: config.groupSize) ? config.groupSize : cols
        let groups = cols / max(1, group)
        let grouped = wf.reshaped([-1, groups, group])
        let rawStep = maximum(abs(stepSize.asType(.float32)), MLXArray(config.minStepSize))
        let scaledStep: MLXArray
        if config.gradScaleEnabled {
            let invSqrt = Float(1.0) / Float(max(1, group) * Int(max(1, config.qMax))).squareRoot()
            scaledStep = rawStep * invSqrt + stopGradient(rawStep * (Float(1.0) - invSqrt))
        } else {
            scaledStep = rawStep
        }
        let normalized = grouped / scaledStep
        let clamped = clip(normalized, min: config.qMin, max: config.qMax)
        let rounded = clamped + stopGradient(round(clamped) - clamped)
        return (rounded * scaledStep).reshaped(origShape).asType(weight.dtype)
    }

    public static func lsqStep(
        weight: MLXArray,
        stepSize: MLXArray,
        input: MLXArray,
        target: MLXArray,
        config: LSQQuantConfig = LSQQuantConfig(),
        learningRate: Float = 1e-2
    ) -> (updatedWeight: MLXArray, updatedStepSize: MLXArray, loss: Float, weightGradNorm: Float, stepGradNorm: Float) {
        let xF = input.asType(.float32)
        let yF = target.asType(.float32)
        let lossAndGrad = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            let wHat = fakeQuantize(weight: params[0], stepSize: params[1], config: config)
            let pred = matmul(xF, wHat.transposed())
            return [mean(square(pred - yF))]
        }, argumentNumbers: [0, 1])
        let (losses, grads) = lossAndGrad([weight.asType(.float32), stepSize.asType(.float32)])
        let nextW = (weight.asType(.float32) - MLXArray(learningRate) * grads[0]).asType(weight.dtype)
        let nextS = maximum(
            stepSize.asType(.float32) - MLXArray(learningRate) * grads[1],
            MLXArray(config.minStepSize)
        )
        let wNorm = sqrt(sum(square(grads[0])))
        let sNorm = sqrt(sum(square(grads[1])))
        eval(losses[0], nextW, nextS, wNorm, sNorm)
        return (nextW, nextS, losses[0].item(Float.self), wNorm.item(Float.self), sNorm.item(Float.self))
    }
}

public final class QATLSQLinear: Linear {
    @ParameterInfo(key: "step_size") public var stepSize: MLXArray
    public let config: LSQQuantConfig

    public init(wrapping linear: Linear, config: LSQQuantConfig = LSQQuantConfig()) {
        self.config = config
        let clonedWeight = linear.weight.asType(.float32) + MLXArray(Float(0))
        let clonedBias = linear.bias.map { $0.asType(.float32) + MLXArray(Float(0)) }
        let initStep = QATLSQFakeQuantizer.initialStepSize(for: clonedWeight, config: config)
        self._stepSize.wrappedValue = initStep
        super.init(weight: clonedWeight, bias: clonedBias)
        eval(weight, stepSize)
    }

    override public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let wHat = QATLSQFakeQuantizer.fakeQuantize(weight: weight, stepSize: stepSize, config: config)
        var y = matmul(x.asType(.float32), wHat.asType(.float32).transposed()).asType(x.dtype)
        if let bias {
            y = y + bias.asType(x.dtype)
        }
        return y
    }
}

public enum QATPromotionRunner {
    public static func runTinyModelQAT(
        model: any LanguageModel,
        tokens: [Int32],
        steps: Int = 6,
        learningRate: Float = 5e-4,
        config: LSQQuantConfig = LSQQuantConfig(bits: 4, groupSize: 32)
    ) throws -> QATPromotionReport {
        guard tokens.count >= 9 else {
            throw BasaltError.invalidRequestStructure(details: "qat: tiny model promotion requires at least 9 tokens")
        }
        let root = model as Module
        let wrappedCount = try attachLSQLinears(in: root, config: config)
        guard wrappedCount > 0 else {
            throw BasaltError.invalidRequestStructure(details: "qat: no eligible Linear layers found for LSQ QAT")
        }
        root.freeze()
        for (_, mod) in root.namedModules() where mod is QATLSQLinear {
            try mod.unfreeze(keys: ["weight", "step_size"], strict: false)
        }
        let wasTraining = root.training
        root.train(true)
        defer { root.train(wasTraining) }
        MLXInferenceEngine.settle(root)
        let inputIds = MLXArray(Array(tokens.dropLast()))[.newAxis]
        let targetIds = MLXArray(Array(tokens.dropFirst()))[.newAxis]
        let optimizer = AdamW(learningRate: learningRate)
        let stepFn = valueAndGrad(model: root) { (_: Module, _: [MLXArray]) -> [MLXArray] in
            let logits = model(LMInput.Text(tokens: inputIds), cache: nil, state: nil).logits.asType(.float32)
            return [crossEntropy(logits: logits, targets: targetIds, reduction: .mean)]
        }
        var losses: [Float] = []
        var gradNorms: [Float] = []
        for _ in 0 ..< max(1, steps) {
            let (vals, grads) = stepFn(root, [])
            let norm = computeGradNorm(grads)
            let (clipped, _) = clipGradNorm(gradients: grads, maxNorm: 1.0)
            optimizer.update(model: root, gradients: clipped)
            eval(root, optimizer, vals[0], norm)
            losses.append(vals[0].item(Float.self))
            gradNorms.append(norm.item(Float.self))
        }
        let allFinite = losses.allSatisfy(\.isFinite) && gradNorms.allSatisfy(\.isFinite)
        let strictlyDecreasing = zip(losses, losses.dropFirst()).allSatisfy { $1 < $0 }
        return QATPromotionReport(
            initialLoss: losses.first ?? .nan,
            finalLoss: losses.last ?? .nan,
            losses: losses,
            gradNorms: gradNorms,
            allFinite: allFinite,
            strictlyDecreasing: strictlyDecreasing
        )
    }

    private static func attachLSQLinears(in root: Module, config: LSQQuantConfig) throws -> Int {
        var swaps: [(String, Module)] = []
        for (path, mod) in root.namedModules() {
            guard PVTuner.textBlockIndex(path) != nil,
                  let linear = mod as? Linear,
                  !FullRankTrainer.isQuantizedModule(mod),
                  !(mod is QATLSQLinear),
                  linear.shape.1.isMultiple(of: config.groupSize) else {
                continue
            }
            swaps.append((path, QATLSQLinear(wrapping: linear, config: config)))
        }
        for (path, wrapper) in swaps {
            try PVTuner.swapModule(path, with: wrapper, in: root)
        }
        return swaps.count
    }

    private static func computeGradNorm(_ grads: ModuleParameters) -> MLXArray {
        var sumSq = MLXArray(Float(0))
        for (_, g) in grads.flattened() {
            sumSq = sumSq + sum(square(g.asType(.float32)))
        }
        return sqrt(sumSq)
    }
}
