import BasaltCore
import Foundation
import MLX
import MLXNN

public enum SAECognitiveSparsity: Sendable, Codable, Equatable {
    case relu
    case topK(Int)

    public func validate(latentDim: Int) throws(BasaltError) {
        guard case .topK(let k) = self else { return }
        guard k >= 1, k <= latentDim else {
            throw .invalidRequestStructure(details: "sae-steer: topK \(k) must be within 1...\(latentDim)")
        }
    }
}

public struct SAEFeatureIntervention: Sendable, Codable, Equatable {
    public var featureIndex: Int
    public var weight: Float

    public init(featureIndex: Int, weight: Float) {
        self.featureIndex = featureIndex
        self.weight = weight
    }
}

public struct SAEStrategyProfile: Sendable, Codable, Equatable {
    public var strategyID: String
    public var interventions: [SAEFeatureIntervention]

    public init(strategyID: String, interventions: [SAEFeatureIntervention]) {
        self.strategyID = strategyID
        self.interventions = interventions
    }

    public func validate(latentDim: Int) throws(BasaltError) {
        guard !strategyID.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "sae-steer: strategyID must not be empty")
        }
        try SAESteeringMath.validateInterventions(interventions, latentDim: latentDim)
    }
}

public struct SAECognitiveConfig: Sendable, Codable, Equatable {
    public var hiddenDim: Int
    public var latentDim: Int
    public var sparsity: SAECognitiveSparsity
    public var maxDeltaNorm: Float

    private enum CodingKeys: String, CodingKey {
        case hiddenDim, latentDim, sparsity, maxDeltaNorm
    }

    public init(hiddenDim: Int, latentDim: Int, sparsity: SAECognitiveSparsity = .relu, maxDeltaNorm: Float = 1.0) throws(BasaltError) {
        self.hiddenDim = hiddenDim
        self.latentDim = latentDim
        self.sparsity = sparsity
        self.maxDeltaNorm = maxDeltaNorm
        try validate()
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenDim = try c.decode(Int.self, forKey: .hiddenDim)
        latentDim = try c.decode(Int.self, forKey: .latentDim)
        sparsity = try c.decode(SAECognitiveSparsity.self, forKey: .sparsity)
        maxDeltaNorm = try c.decode(Float.self, forKey: .maxDeltaNorm)
        try validate()
    }

    public func validate() throws(BasaltError) {
        guard SAESteeringMath.isValidProjection(hiddenDim, latentDim) else {
            throw .invalidRequestStructure(details: "sae-steer: invalid or oversized hidden and latent dimensions")
        }
        try SAESteeringMath.validateMaxDeltaNorm(maxDeltaNorm, prefix: "sae-steer")
        try sparsity.validate(latentDim: latentDim)
    }
}

public struct StepwiseContextSSAEConfig: Sendable, Codable, Equatable {
    public var hiddenDim: Int
    public var latentDim: Int
    public var contextDim: Int
    public var kMin: Int
    public var kMax: Int
    public var maxDeltaNorm: Float

    private enum CodingKeys: String, CodingKey {
        case hiddenDim, latentDim, contextDim, kMin, kMax, maxDeltaNorm
    }

    public init(hiddenDim: Int, latentDim: Int, contextDim: Int, kMin: Int, kMax: Int, maxDeltaNorm: Float = 1.0) throws(BasaltError) {
        self.hiddenDim = hiddenDim
        self.latentDim = latentDim
        self.contextDim = contextDim
        self.kMin = kMin
        self.kMax = kMax
        self.maxDeltaNorm = maxDeltaNorm
        try validate()
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenDim = try c.decode(Int.self, forKey: .hiddenDim)
        latentDim = try c.decode(Int.self, forKey: .latentDim)
        contextDim = try c.decode(Int.self, forKey: .contextDim)
        kMin = try c.decode(Int.self, forKey: .kMin)
        kMax = try c.decode(Int.self, forKey: .kMax)
        maxDeltaNorm = try c.decode(Float.self, forKey: .maxDeltaNorm)
        try validate()
    }

    public func validate() throws(BasaltError) {
        guard SAESteeringMath.isValidProjection(hiddenDim, latentDim),
              SAESteeringMath.isValidProjection(contextDim, latentDim) else {
            throw .invalidRequestStructure(details: "ssae-steer: invalid or oversized hidden, latent or context dimensions")
        }
        guard kMin >= 1, kMax >= kMin, kMax <= latentDim else {
            throw .invalidRequestStructure(details: "ssae-steer: require 1 <= kMin <= kMax <= latentDim")
        }
        try SAESteeringMath.validateMaxDeltaNorm(maxDeltaNorm, prefix: "ssae-steer")
    }
}

public struct StepwiseContextSSAEOutput {
    public let steered: MLXArray
    public let latents: MLXArray
    public let gates: MLXArray
    public let activeK: MLXArray
    public let appliedMask: MLXArray

    public init(steered: MLXArray, latents: MLXArray, gates: MLXArray, activeK: MLXArray, appliedMask: MLXArray) {
        self.steered = steered
        self.latents = latents
        self.gates = gates
        self.activeK = activeK
        self.appliedMask = appliedMask
    }
}

private enum SAESteeringMath {
    static func isValidProjection(_ inputs: Int, _ outputs: Int) -> Bool {
        let limit = 1 ... Int(Int32.max)
        return limit.contains(inputs) && limit.contains(outputs) && inputs * outputs <= Int.max / MemoryLayout<Float>.stride
    }

    static func detachedFloat32(_ array: MLXArray) -> MLXArray {
        stopGradient(array.steeringCast(.float32) + MLXArray(Float(0)))
    }

    static func unitColumns(_ matrix: MLXArray) -> MLXArray {
        let w = matrix.asType(.float32)
        return w / maximum(sqrt(sum(w * w, axis: 0, keepDims: true)), MLXArray(Float(1e-12)))
    }

    static func sanitize(_ array: MLXArray) -> MLXArray {
        let f32 = array.steeringCast(.float32)
        return which(MLX.isFinite(f32), f32, MLXArray(Float(0)))
    }

    static func isBroadcastCompatible(sourceLeading: [Int], targetLeading: [Int]) -> Bool {
        guard sourceLeading.count <= targetLeading.count else { return false }
        let offset = targetLeading.count - sourceLeading.count
        for index in sourceLeading.indices {
            let src = sourceLeading[index]
            let dst = targetLeading[offset + index]
            if src != dst && src != 1 { return false }
        }
        return true
    }

    static func validateLastDim(_ tensor: MLXArray, dim: Int, label: String, prefix: String) throws(BasaltError) {
        guard tensor.ndim >= 1, tensor.size > 0, tensor.dim(-1) == dim else {
            throw .invalidRequestStructure(details: "\(prefix): expected non-empty \(label) ending in \(dim)")
        }
    }

    static func validateAligned(_ tensor: MLXArray, matching hidden: MLXArray, dim: Int, label: String, prefix: String) throws(BasaltError) {
        try validateLastDim(tensor, dim: dim, label: label, prefix: prefix)
        let ok = isBroadcastCompatible(sourceLeading: Array(tensor.shape.dropLast()), targetLeading: Array(hidden.shape.dropLast()))
        guard ok else {
            throw .invalidRequestStructure(details: "\(prefix): \(label) shape \(tensor.shape) incompatible with \(hidden.shape)")
        }
    }

    static func validateMaxDeltaNorm(_ value: Float, prefix: String) throws(BasaltError) {
        guard value.isFinite, value >= 0 else {
            throw .invalidRequestStructure(details: "\(prefix): maxDeltaNorm must be finite and non-negative")
        }
    }

    static func validateInterventions(_ interventions: [SAEFeatureIntervention], latentDim: Int) throws(BasaltError) {
        var seen = Set<Int>()
        seen.reserveCapacity(interventions.count)
        for item in interventions {
            guard (0 ..< latentDim).contains(item.featureIndex), item.weight.isFinite else {
                throw .invalidRequestStructure(details: "sae-steer: invalid featureIndex or non-finite weight")
            }
            guard seen.insert(item.featureIndex).inserted else {
                throw .invalidRequestStructure(details: "sae-steer: duplicate featureIndex \(item.featureIndex)")
            }
        }
    }

    static func buildDeltaVector(interventions: [SAEFeatureIntervention], latentDim: Int) throws(BasaltError) -> (vector: MLXArray, isAllZero: Bool) {
        try validateInterventions(interventions, latentDim: latentDim)
        var values = [Float](repeating: 0, count: latentDim)
        var allZero = true
        for item in interventions {
            values[item.featureIndex] = item.weight
            if item.weight != 0 { allZero = false }
        }
        return (MLXArray(values, [latentDim]), allZero)
    }

    static func applyFixedTopK(_ preAct: MLXArray, k: Int, latentDim: Int) -> MLXArray {
        let safePre = sanitize(preAct)
        let clampedK = Swift.max(1, Swift.min(k, latentDim))
        guard clampedK < latentDim else { return safePre }
        let topIdx = stopGradient(argPartition(-safePre, kth: clampedK - 1, axis: -1)[.ellipsis, ..<clampedK])
        let zeros = MLXArray.zeros(safePre.shape, dtype: .float32)
        let mask = stopGradient(putAlong(zeros, topIdx, values: MLXArray.ones(topIdx.shape, dtype: .float32), axis: -1))
        return safePre * mask
    }

    static func applyDynamicTopK(_ preAct: MLXArray, kPerToken: MLXArray, latentDim: Int) -> MLXArray {
        let safePre = sanitize(preAct)
        let order = stopGradient(argSort(-safePre, axis: -1))
        let ranks = MLXArray.arange(latentDim, dtype: .int32)
        let keep = MLX.broadcast((ranks .< kPerToken.asType(.int32)).asType(.float32), to: safePre.shape)
        let mask = stopGradient(putAlong(MLXArray.zeros(safePre.shape, dtype: .float32), order, values: keep, axis: -1))
        return safePre * mask
    }

    static func normalizedContextEntropy(_ c32: MLXArray, contextDim: Int) -> MLXArray {
        guard contextDim > 1 else { return MLXArray.zeros(Array(c32.shape.dropLast()) + [1], dtype: .float32) }
        let magnitudes = abs(c32)
        let maxAbs = MLX.max(magnitudes, axis: -1, keepDims: true)
        let unitScale = magnitudes / maximum(maxAbs, MLXArray(Float(1e-30)))
        let probs = unitScale / maximum(sum(unitScale, axis: -1, keepDims: true), MLXArray(Float(1e-12)))
        let safeProbs = maximum(probs, MLXArray(Float(1e-12)))
        let term = which(probs .> Float(0), probs * MLX.log(safeProbs), MLXArray(Float(0)))
        let invLogDim = Float(1.0 / Foundation.log(Double(contextDim)))
        let scaled = clip((-sum(term, axis: -1, keepDims: true)) * invLogDim, min: Float(0), max: Float(1))
        return which(maxAbs .> Float(0), scaled, MLXArray(Float(0)))
    }

    static func applyNormClampedDelta(hidden: MLXArray, h32: MLXArray, rawDeltaH: MLXArray, maxDeltaNorm: Float) -> MLXArray {
        let eps = MLXArray(Float(1e-12))
        let limit = MLXArray(maxDeltaNorm)
        let rawNorm = sqrt(sum(square(rawDeltaH), axis: -1, keepDims: true))
        var delta = rawDeltaH * minimum(MLXArray(Float(1)), limit / maximum(rawNorm, eps))
        if hidden.dtype == .float64 {
            return Stream.withNewDefaultStream(device: .cpu) {
                let candidate = hidden + delta.asType(.float64)
                let norm = sqrt(sum(square(candidate - hidden), axis: -1, keepDims: true))
                return which(MLX.isFinite(norm) .&& (norm .<= MLXArray(float64: Double(maxDeltaNorm))), candidate, hidden)
            }
        }
        var candidate = (h32 + delta).asType(hidden.dtype)
        var realizedNorm = sqrt(sum(square(candidate.asType(.float32) - h32), axis: -1, keepDims: true))
        var ok = MLX.isFinite(realizedNorm) .&& (realizedNorm .<= limit)
        let factors: [Float] = hidden.dtype == .float32 ? [0.9999] : [0.95, 0.85, 0.70, 0.50]
        for factor in factors {
            let ratio = minimum(MLXArray(factor), MLXArray(maxDeltaNorm * factor) / maximum(realizedNorm, eps))
            delta = which(ok, delta, delta * ratio)
            candidate = which(ok, candidate, (h32 + delta).asType(hidden.dtype))
            realizedNorm = sqrt(sum(square(candidate.asType(.float32) - h32), axis: -1, keepDims: true))
            ok = MLX.isFinite(realizedNorm) .&& (realizedNorm .<= limit)
        }
        return which(ok, candidate, hidden)
    }
}

public final class CognitiveStrategySAE: Module {
    @ParameterInfo(key: "W_enc") public var wEnc: MLXArray
    @ParameterInfo(key: "b_enc") public var bEnc: MLXArray
    @ParameterInfo(key: "W_dec") public var wDec: MLXArray
    @ParameterInfo(key: "b_dec") public var bDec: MLXArray

    public let config: SAECognitiveConfig
    public private(set) var strategies: [String: [SAEFeatureIntervention]]

    public var hiddenDim: Int { config.hiddenDim }
    public var latentDim: Int { config.latentDim }
    public var sparsity: SAECognitiveSparsity { config.sparsity }

    public init(config: SAECognitiveConfig, seed: UInt64 = 42, strategies: [SAEStrategyProfile] = []) throws(BasaltError) {
        try config.validate()
        let encScale = Float(1.0 / Double(config.hiddenDim)).squareRoot()
        let rawEnc = MLXRandom.normal([config.latentDim, config.hiddenDim], dtype: .float32, key: MLXRandom.key(seed)) * encScale
        let rawDec = SAESteeringMath.unitColumns(
            MLXRandom.normal([config.hiddenDim, config.latentDim], dtype: .float32, key: MLXRandom.key(seed &+ 1))
        )
        self.config = config
        self.strategies = [:]
        _wEnc.wrappedValue = SAESteeringMath.detachedFloat32(rawEnc)
        _bEnc.wrappedValue = MLXArray.zeros([config.latentDim], dtype: .float32)
        _wDec.wrappedValue = SAESteeringMath.detachedFloat32(rawDec)
        _bDec.wrappedValue = MLXArray.zeros([config.hiddenDim], dtype: .float32)
        super.init()
        try finishInit(strategies: strategies)
    }

    public init(
        config: SAECognitiveConfig,
        wEnc: MLXArray,
        bEnc: MLXArray,
        wDec: MLXArray,
        bDec: MLXArray,
        strategies: [SAEStrategyProfile] = []
    ) throws(BasaltError) {
        try config.validate()
        guard wEnc.shape == [config.latentDim, config.hiddenDim], bEnc.shape == [config.latentDim],
              wDec.shape == [config.hiddenDim, config.latentDim], bDec.shape == [config.hiddenDim] else {
            throw .invalidRequestStructure(details: "sae-steer: parameter shapes do not match config dimensions")
        }
        self.config = config
        self.strategies = [:]
        _wEnc.wrappedValue = SAESteeringMath.detachedFloat32(wEnc)
        _bEnc.wrappedValue = SAESteeringMath.detachedFloat32(bEnc)
        _wDec.wrappedValue = SAESteeringMath.detachedFloat32(wDec)
        _bDec.wrappedValue = SAESteeringMath.detachedFloat32(bDec)
        super.init()
        try finishInit(strategies: strategies)
    }

    public func registerStrategy(_ profile: SAEStrategyProfile) throws(BasaltError) {
        try profile.validate(latentDim: latentDim)
        strategies[profile.strategyID] = profile.interventions
    }

    private func finishInit(strategies: [SAEStrategyProfile]) throws(BasaltError) {
        for profile in strategies {
            try registerStrategy(profile)
        }
        train(false)
        eval(self)
    }
}

extension CognitiveStrategySAE {
    public func encode(_ hidden: MLXArray) throws(BasaltError) -> MLXArray {
        try SAESteeringMath.validateLastDim(hidden, dim: hiddenDim, label: "hidden", prefix: "sae-steer")
        let h32 = hidden.steeringCast(.float32)
        let valid = allParametersFinite() .&& MLX.all(MLX.isFinite(h32), axis: -1, keepDims: true)
        let sparse = sparsify(preActivationFP32(safeHidden: SAESteeringMath.sanitize(h32)))
        return which(valid, sparse, MLXArray.zeros(sparse.shape, dtype: .float32))
    }

    public func decode(_ latents: MLXArray) throws(BasaltError) -> MLXArray {
        try SAESteeringMath.validateLastDim(latents, dim: latentDim, label: "latents", prefix: "sae-steer")
        let z32 = latents.steeringCast(.float32)
        let valid = allParametersFinite() .&& MLX.all(MLX.isFinite(z32), axis: -1, keepDims: true)
        let decoded = decodeFP32Unchecked(SAESteeringMath.sanitize(z32))
        return which(valid, decoded, MLXArray.zeros(decoded.shape, dtype: .float32))
    }

    public func callAsFunction(_ hidden: MLXArray) throws(BasaltError) -> (latents: MLXArray, reconstruction: MLXArray) {
        let latents = try encode(hidden)
        return (latents, try decode(latents))
    }

    public func steer(hidden: MLXArray, strategyID: String, alpha: Float, maxDeltaNorm: Float? = nil) throws(BasaltError) -> MLXArray {
        guard let interventions = strategies[strategyID] else {
            throw .invalidRequestStructure(details: "sae-steer: unknown strategyID '\(strategyID)'")
        }
        return try steer(hidden: hidden, interventions: interventions, alpha: alpha, maxDeltaNorm: maxDeltaNorm)
    }

    public func steer(hidden: MLXArray, interventions: [SAEFeatureIntervention], alpha: Float, maxDeltaNorm: Float? = nil) throws(BasaltError) -> MLXArray {
        let built = try SAESteeringMath.buildDeltaVector(interventions: interventions, latentDim: latentDim)
        return try steer(hidden: hidden, deltaZ: built.vector, alpha: built.isAllZero ? 0 : alpha, maxDeltaNorm: maxDeltaNorm)
    }

    public func steer(hidden: MLXArray, deltaZ: MLXArray, alpha: Float = 1.0, maxDeltaNorm: Float? = nil) throws(BasaltError) -> MLXArray {
        try SAESteeringMath.validateLastDim(hidden, dim: hiddenDim, label: "hidden", prefix: "sae-steer")
        try SAESteeringMath.validateAligned(deltaZ, matching: hidden, dim: latentDim, label: "deltaZ", prefix: "sae-steer")
        let limit = maxDeltaNorm ?? config.maxDeltaNorm
        try SAESteeringMath.validateMaxDeltaNorm(limit, prefix: "sae-steer")
        if !alpha.isFinite || alpha == 0 || limit == 0 { return hidden }
        let h32 = hidden.steeringCast(.float32)
        let dz32 = deltaZ.steeringCast(.float32) * MLXArray(alpha)
        let z = sparsify(preActivationFP32(safeHidden: SAESteeringMath.sanitize(h32)))
        let safeDz = SAESteeringMath.sanitize(dz32)
        let rawDeltaH = decodeFP32Unchecked(z + safeDz) - decodeFP32Unchecked(z)
        let valid = allParametersFinite()
            .&& MLX.all(MLX.isFinite(h32), axis: -1, keepDims: true)
            .&& MLX.all(MLX.isFinite(dz32), axis: -1, keepDims: true)
            .&& MLX.all(MLX.isFinite(rawDeltaH), axis: -1, keepDims: true)
        let hasDelta = MLX.any(safeDz .!= Float(0), axis: -1, keepDims: true)
        let candidate = SAESteeringMath.applyNormClampedDelta(hidden: hidden, h32: h32, rawDeltaH: rawDeltaH, maxDeltaNorm: limit)
        return which(valid .&& hasDelta, candidate, hidden, stream: hidden.steeringStream)
    }

    func preActivationFP32(safeHidden: MLXArray) -> MLXArray {
        let centered = safeHidden - SAESteeringMath.sanitize(bDec)
        return relu(matmul(centered, SAESteeringMath.sanitize(wEnc).T) + SAESteeringMath.sanitize(bEnc))
    }

    func decodeFP32Unchecked(_ z32: MLXArray) -> MLXArray {
        matmul(z32, SAESteeringMath.sanitize(wDec).T) + SAESteeringMath.sanitize(bDec)
    }

    func allParametersFinite() -> MLXArray {
        MLX.all(MLX.isFinite(wEnc)) .&& MLX.all(MLX.isFinite(bEnc)) .&& MLX.all(MLX.isFinite(wDec)) .&& MLX.all(MLX.isFinite(bDec))
    }

    private func sparsify(_ preAct: MLXArray) -> MLXArray {
        switch sparsity {
        case .relu: SAESteeringMath.sanitize(preAct)
        case .topK(let k): SAESteeringMath.applyFixedTopK(preAct, k: k, latentDim: latentDim)
        }
    }
}

public final class StepwiseContextSSAE: Module {
    @ModuleInfo(key: "sae") public var sae: CognitiveStrategySAE
    @ParameterInfo(key: "W_gate") public var wGate: MLXArray
    @ParameterInfo(key: "b_gate") public var bGate: MLXArray
    @ParameterInfo(key: "W_k") public var wK: MLXArray
    @ParameterInfo(key: "b_k") public var bK: MLXArray

    public let config: StepwiseContextSSAEConfig

    public init(config: StepwiseContextSSAEConfig, seed: UInt64 = 42, strategies: [SAEStrategyProfile] = []) throws(BasaltError) {
        try config.validate()
        let saeConfig = try SAECognitiveConfig(
            hiddenDim: config.hiddenDim, latentDim: config.latentDim, sparsity: .topK(config.kMax), maxDeltaNorm: config.maxDeltaNorm
        )
        let gateScale = Float(1.0 / Double(config.contextDim)).squareRoot()
        let rawGate = MLXRandom.normal([config.latentDim, config.contextDim], dtype: .float32, key: MLXRandom.key(seed &+ 10)) * gateScale
        self.config = config
        _sae.wrappedValue = try CognitiveStrategySAE(config: saeConfig, seed: seed, strategies: strategies)
        _wGate.wrappedValue = SAESteeringMath.detachedFloat32(rawGate)
        _bGate.wrappedValue = MLXArray.zeros([config.latentDim], dtype: .float32)
        _wK.wrappedValue = MLXArray.zeros([1, config.contextDim], dtype: .float32)
        _bK.wrappedValue = MLXArray.zeros([1], dtype: .float32)
        super.init()
        train(false)
        eval(self)
    }

    public init(
        config: StepwiseContextSSAEConfig,
        sae: CognitiveStrategySAE,
        wGate: MLXArray,
        bGate: MLXArray,
        wK: MLXArray,
        bK: MLXArray
    ) throws(BasaltError) {
        try config.validate()
        guard sae.hiddenDim == config.hiddenDim, sae.latentDim == config.latentDim,
              wGate.shape == [config.latentDim, config.contextDim], bGate.shape == [config.latentDim],
              wK.shape == [1, config.contextDim], bK.shape == [1] else {
            throw .invalidRequestStructure(details: "ssae-steer: SAE or controller shapes do not match config")
        }
        self.config = config
        _sae.wrappedValue = sae
        _wGate.wrappedValue = SAESteeringMath.detachedFloat32(wGate)
        _bGate.wrappedValue = SAESteeringMath.detachedFloat32(bGate)
        _wK.wrappedValue = SAESteeringMath.detachedFloat32(wK)
        _bK.wrappedValue = SAESteeringMath.detachedFloat32(bK)
        super.init()
        train(false)
        eval(self)
    }

    public func registerStrategy(_ profile: SAEStrategyProfile) throws(BasaltError) {
        try sae.registerStrategy(profile)
    }

    public func dynamicSparsityK(for context: MLXArray) throws(BasaltError) -> MLXArray {
        try SAESteeringMath.validateLastDim(context, dim: config.contextDim, label: "context", prefix: "ssae-steer")
        let c32 = context.steeringCast(.float32)
        let cFinite = MLX.all(MLX.isFinite(c32), axis: -1, keepDims: true)
        let ctrlFinite = MLX.all(MLX.isFinite(wK)) .&& MLX.all(MLX.isFinite(bK))
        let safeC = SAESteeringMath.sanitize(c32)
        let logit = matmul(safeC, SAESteeringMath.sanitize(wK).T) + SAESteeringMath.sanitize(bK)
        let score = config.contextDim > 1
            ? clip(SAESteeringMath.normalizedContextEntropy(safeC, contextDim: config.contextDim) + tanh(logit), min: Float(0), max: Float(1))
            : sigmoid(logit)
        let rawK = MLX.round(MLXArray(Float(config.kMin)) + score * Float(config.kMax - config.kMin)).asType(.int32)
        let boundedK = clip(rawK, min: MLXArray(Int32(config.kMin)), max: MLXArray(Int32(config.kMax)))
        return which(cFinite .&& ctrlFinite, boundedK, MLXArray(Int32(config.kMin)))
    }

    public func featureGates(for context: MLXArray) throws(BasaltError) -> MLXArray {
        try SAESteeringMath.validateLastDim(context, dim: config.contextDim, label: "context", prefix: "ssae-steer")
        let c32 = context.steeringCast(.float32)
        let cFinite = MLX.all(MLX.isFinite(c32), axis: -1, keepDims: true)
        let gateFinite = MLX.all(MLX.isFinite(wGate)) .&& MLX.all(MLX.isFinite(bGate))
        let gates = sigmoid(matmul(SAESteeringMath.sanitize(c32), SAESteeringMath.sanitize(wGate).T) + SAESteeringMath.sanitize(bGate))
        return which(cFinite .&& gateFinite, gates, MLXArray.zeros(gates.shape, dtype: .float32))
    }
}

extension StepwiseContextSSAE {
    public func encode(_ hidden: MLXArray, context: MLXArray) throws(BasaltError) -> (latents: MLXArray, gates: MLXArray, activeK: MLXArray) {
        try SAESteeringMath.validateLastDim(hidden, dim: config.hiddenDim, label: "hidden", prefix: "ssae-steer")
        try SAESteeringMath.validateAligned(context, matching: hidden, dim: config.contextDim, label: "context", prefix: "ssae-steer")
        let leading = Array(hidden.shape.dropLast())
        let activeK = MLX.broadcast(try dynamicSparsityK(for: context), to: leading + [1])
        let gates = MLX.broadcast(try featureGates(for: context), to: leading + [config.latentDim])
        let h32 = hidden.steeringCast(.float32)
        let c32 = context.steeringCast(.float32)
        let valid = allParametersFinite()
            .&& MLX.all(MLX.isFinite(h32), axis: -1, keepDims: true)
            .&& MLX.all(MLX.isFinite(c32), axis: -1, keepDims: true)
        let preAct = sae.preActivationFP32(safeHidden: SAESteeringMath.sanitize(h32)) * gates
        let sparse = SAESteeringMath.applyDynamicTopK(preAct, kPerToken: activeK, latentDim: config.latentDim)
        return (which(valid, sparse, MLXArray.zeros(sparse.shape, dtype: .float32)), gates, activeK)
    }

    public func steer(hidden: MLXArray, context: MLXArray, strategyID: String, alpha: Float, maxDeltaNorm: Float? = nil) throws(BasaltError) -> StepwiseContextSSAEOutput {
        guard let interventions = sae.strategies[strategyID] else {
            throw .invalidRequestStructure(details: "ssae-steer: unknown strategyID '\(strategyID)'")
        }
        return try steer(hidden: hidden, context: context, interventions: interventions, alpha: alpha, maxDeltaNorm: maxDeltaNorm)
    }

    public func steer(hidden: MLXArray, context: MLXArray, interventions: [SAEFeatureIntervention], alpha: Float, maxDeltaNorm: Float? = nil) throws(BasaltError) -> StepwiseContextSSAEOutput {
        let built = try SAESteeringMath.buildDeltaVector(interventions: interventions, latentDim: config.latentDim)
        return try steer(hidden: hidden, context: context, deltaZ: built.vector, alpha: built.isAllZero ? 0 : alpha, maxDeltaNorm: maxDeltaNorm)
    }

    public func steer(hidden: MLXArray, context: MLXArray, deltaZ: MLXArray, alpha: Float = 1.0, maxDeltaNorm: Float? = nil) throws(BasaltError) -> StepwiseContextSSAEOutput {
        let encoded = try encode(hidden, context: context)
        try SAESteeringMath.validateAligned(deltaZ, matching: hidden, dim: config.latentDim, label: "deltaZ", prefix: "ssae-steer")
        let limit = maxDeltaNorm ?? config.maxDeltaNorm
        try SAESteeringMath.validateMaxDeltaNorm(limit, prefix: "ssae-steer")
        let leading = Array(hidden.shape.dropLast())
        if !alpha.isFinite || alpha == 0 || limit == 0 {
            return StepwiseContextSSAEOutput(
                steered: hidden, latents: encoded.latents, gates: encoded.gates, activeK: encoded.activeK,
                appliedMask: MLXArray.zeros(leading + [1], dtype: .bool)
            )
        }
        let h32 = hidden.steeringCast(.float32)
        let c32 = context.steeringCast(.float32)
        let dz32 = deltaZ.steeringCast(.float32) * MLXArray(alpha)
        let gatedDeltaZ = SAESteeringMath.sanitize(dz32) * encoded.gates
        let rawDeltaH = sae.decodeFP32Unchecked(encoded.latents + gatedDeltaZ) - sae.decodeFP32Unchecked(encoded.latents)
        let valid = allParametersFinite()
            .&& MLX.all(MLX.isFinite(h32), axis: -1, keepDims: true)
            .&& MLX.all(MLX.isFinite(c32), axis: -1, keepDims: true)
            .&& MLX.all(MLX.isFinite(dz32), axis: -1, keepDims: true)
            .&& MLX.all(MLX.isFinite(rawDeltaH), axis: -1, keepDims: true)
        let hasDelta = MLX.any(gatedDeltaZ .!= Float(0), axis: -1, keepDims: true)
        let appliedMask = MLX.broadcast(valid .&& hasDelta, to: leading + [1])
        let candidate = SAESteeringMath.applyNormClampedDelta(hidden: hidden, h32: h32, rawDeltaH: rawDeltaH, maxDeltaNorm: limit)
        return StepwiseContextSSAEOutput(
            steered: which(appliedMask, candidate, hidden, stream: hidden.steeringStream), latents: encoded.latents, gates: encoded.gates,
            activeK: encoded.activeK, appliedMask: appliedMask
        )
    }

    private func allParametersFinite() -> MLXArray {
        sae.allParametersFinite()
            .&& MLX.all(MLX.isFinite(wGate)) .&& MLX.all(MLX.isFinite(bGate))
            .&& MLX.all(MLX.isFinite(wK)) .&& MLX.all(MLX.isFinite(bK))
    }
}
