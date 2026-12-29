import CryptoKit
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import BasaltCore

public enum SelfWriteError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidConfiguration(String)
    case targetNotFound(String)
    case unsupportedLayerType(path: String, actualType: String)
    case unsupportedDType(path: String, dtype: String)
    case shapeMismatch(expected: [Int], actual: [Int])
    case nonFiniteValue(String)
    case frobeniusNormExceeded(actual: Float, limit: Float)
    case spectralNormExceeded(actual: Float, limit: Float)
    case invalidReceiptSignature(String)
    case rollbackMismatch(String)

    public var description: String {
        switch self {
        case .invalidConfiguration(let detail): "invalid SELFWRITE config: \(detail)"
        case .targetNotFound(let path): "SELFWRITE target not found: \(path)"
        case .unsupportedLayerType(let path, let actual): "unsupported layer at \(path): \(actual)"
        case .unsupportedDType(let path, let dtype): "unsupported dtype at \(path): \(dtype)"
        case .shapeMismatch(let expected, let actual): "shape mismatch: expected \(expected), got \(actual)"
        case .nonFiniteValue(let detail): "non-finite value rejected: \(detail)"
        case .frobeniusNormExceeded(let actual, let limit): "Frobenius norm \(actual) exceeds limit \(limit)"
        case .spectralNormExceeded(let actual, let limit): "spectral norm \(actual) exceeds limit \(limit)"
        case .invalidReceiptSignature(let detail): "invalid receipt signature: \(detail)"
        case .rollbackMismatch(let detail): "SELFWRITE rollback mismatch: \(detail)"
        }
    }
}

public struct SelfWriteConfig: Sendable, Codable, Equatable {
    public static let defaultSigningKey = "basalt.selfwrite.v1"

    public let maxFrobeniusNorm: Float
    public let maxSpectralNorm: Float
    public let powerIterations: Int
    public let signingKey: String
    public let requireFloatDType: Bool

    public init(
        maxFrobeniusNorm: Float = 1.0,
        maxSpectralNorm: Float = 0.5,
        powerIterations: Int = 24,
        signingKey: String = SelfWriteConfig.defaultSigningKey,
        requireFloatDType: Bool = true
    ) {
        self.maxFrobeniusNorm = maxFrobeniusNorm
        self.maxSpectralNorm = maxSpectralNorm
        self.powerIterations = powerIterations
        self.signingKey = signingKey
        self.requireFloatDType = requireFloatDType
    }

    public func validate() throws(SelfWriteError) {
        guard maxFrobeniusNorm.isFinite, maxFrobeniusNorm >= 0 else {
            throw .invalidConfiguration("maxFrobeniusNorm must be finite and >= 0")
        }
        guard maxSpectralNorm.isFinite, maxSpectralNorm >= 0 else {
            throw .invalidConfiguration("maxSpectralNorm must be finite and >= 0")
        }
        guard powerIterations >= 4 else {
            throw .invalidConfiguration("powerIterations must be >= 4")
        }
        guard !signingKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidConfiguration("signingKey must be non-empty")
        }
    }
}

public struct SelfWriteNormMetrics: Sendable, Codable, Equatable {
    public let scale: Float
    public let frobeniusNorm: Float
    public let spectralNorm: Float

    public init(scale: Float, frobeniusNorm: Float, spectralNorm: Float) {
        (self.scale, self.frobeniusNorm, self.spectralNorm) = (scale, frobeniusNorm, spectralNorm)
    }
}

public struct SelfWriteTensorDigests: Sendable, Codable, Equatable {
    public let preWeightSHA256: String
    public let postWeightSHA256: String
    public let biasSHA256: String?
    public let dtypeName: String
    public let shape: [Int]

    public init(
        preWeightSHA256: String,
        postWeightSHA256: String,
        biasSHA256: String?,
        dtypeName: String,
        shape: [Int]
    ) {
        self.preWeightSHA256 = preWeightSHA256
        self.postWeightSHA256 = postWeightSHA256
        self.biasSHA256 = biasSHA256
        self.dtypeName = dtypeName
        self.shape = shape
    }
}

public struct SelfWriteReceipt: Sendable {
    public let receiptID: String
    public let layerPath: String
    public let metrics: SelfWriteNormMetrics
    public let digests: SelfWriteTensorDigests
    public let signatureHMACSHA256: String
    package let preEditWeight: MaterializedArray
    package let preEditBias: MaterializedArray?

    public func verifySignature(signingKey: String = SelfWriteConfig.defaultSigningKey) -> Bool {
        guard !signingKey.isEmpty, let macBytes = SelfWriteOperator.decodeHex(signatureHMACSHA256) else {
            return false
        }
        let payload = SelfWriteOperator.canonicalSigningPayload(
            receiptID: receiptID,
            layerPath: layerPath,
            metrics: metrics,
            digests: digests
        )
        let key = SymmetricKey(data: Data(signingKey.utf8))
        return HMAC<SHA256>.isValidAuthenticationCode(macBytes, authenticating: payload, using: key)
    }

    public func toSandboxReceipt(
        passed: Bool,
        holdoutScore: Double,
        timestampEpochSeconds: Int64
    ) -> SandboxVerificationReceipt {
        SandboxVerificationReceipt(
            receiptID: receiptID,
            passed: passed,
            holdoutScore: holdoutScore,
            artifactSHA256: digests.postWeightSHA256,
            timestampEpochSeconds: timestampEpochSeconds
        )
    }
}

public enum SelfWriteOperator {
    private static let supportedFloatDTypes: Set<DType> = [.float16, .bfloat16, .float32]

    public static func apply(
        delta: MLXArray,
        scale: Float = 1.0,
        at layerPath: String,
        in root: Module,
        config: SelfWriteConfig = .init()
    ) throws(SelfWriteError) -> SelfWriteReceipt {
        let linear = try resolveDenseLinear(at: layerPath, in: root)
        let receipt = try apply(delta: delta, scale: scale, to: linear, layerPath: layerPath, config: config)
        root.invalidateCompiledTraces()
        return receipt
    }

    public static func apply(
        delta: MLXArray,
        scale: Float = 1.0,
        to linear: Linear,
        layerPath: String = "linear",
        config: SelfWriteConfig = .init()
    ) throws(SelfWriteError) -> SelfWriteReceipt {
        try config.validate()
        try validateDenseLinear(linear, path: layerPath, requireFloatDType: config.requireFloatDType)
        guard delta.shape == linear.weight.shape else {
            throw .shapeMismatch(expected: linear.weight.shape, actual: delta.shape)
        }
        let metrics = try validateDelta(delta, scale: scale, config: config)
        let originalDType = linear.weight.dtype
        let updatedWeight = try computeUpdatedWeight(
            baseWeight: linear.weight,
            delta: delta,
            scale: scale,
            targetDType: originalDType
        )
        let preWeightSnapshot = materialize(MLX.stopGradient(linear.weight))
        let preBiasSnapshot = linear.bias.map { materialize(MLX.stopGradient($0)) }
        try commitWeight(updatedWeight, into: linear)
        linear.invalidateCompiledTraces()
        eval(linear)
        return buildSignedReceipt(
            layerPath: layerPath,
            metrics: metrics,
            preWeight: preWeightSnapshot,
            preBias: preBiasSnapshot,
            postWeight: linear.weight,
            signingKey: config.signingKey
        )
    }

    public static func rollback(
        receipt: SelfWriteReceipt,
        into root: Module,
        signingKey: String = SelfWriteConfig.defaultSigningKey
    ) throws(SelfWriteError) {
        let linear = try resolveDenseLinear(at: receipt.layerPath, in: root)
        try rollback(receipt: receipt, into: linear, signingKey: signingKey)
        root.invalidateCompiledTraces()
    }

    public static func rollback(
        receipt: SelfWriteReceipt,
        into linear: Linear,
        signingKey: String = SelfWriteConfig.defaultSigningKey
    ) throws(SelfWriteError) {
        guard receipt.verifySignature(signingKey: signingKey) else {
            throw .invalidReceiptSignature("HMAC-SHA256 verification failed for \(receipt.receiptID)")
        }
        guard ObjectIdentifier(type(of: linear)) == ObjectIdentifier(Linear.self) else {
            throw .unsupportedLayerType(path: receipt.layerPath, actualType: "\(type(of: linear))")
        }
        try validateRollbackState(receipt, linear: linear)
        let restoredWeight = MLX.stopGradient(receipt.preEditWeight.reshaped(receipt.preEditWeight.shape))
        var updates: [(String, MLXArray)] = [("weight", restoredWeight)]
        if let savedBias = receipt.preEditBias {
            updates.append(("bias", MLX.stopGradient(savedBias.reshaped(savedBias.shape))))
        }
        eval(updates.map(\.1))
        do {
            try linear.update(parameters: ModuleParameters.unflattened(updates), verify: [.noUnusedKeys, .shapeMismatch])
        } catch {
            throw .rollbackMismatch("failed to restore parameters: \(error)")
        }
        linear.invalidateCompiledTraces()
        eval(linear)
        guard sha256OfArray(linear.weight) == receipt.digests.preWeightSHA256 else {
            throw .rollbackMismatch("restored weight hash mismatch")
        }
        if let expectedBias = receipt.digests.biasSHA256, let currentBias = linear.bias {
            guard sha256OfArray(currentBias) == expectedBias else {
                throw .rollbackMismatch("restored bias hash mismatch")
            }
        }
    }

    public static func measureDeltaNorms(
        delta: MLXArray,
        scale: Float = 1.0,
        powerIterations: Int = 24
    ) throws(SelfWriteError) -> SelfWriteNormMetrics {
        guard scale.isFinite else { throw .nonFiniteValue("scale must be finite") }
        guard powerIterations >= 4 else { throw .invalidConfiguration("powerIterations must be >= 4") }
        guard delta.ndim == 2, delta.dim(0) > 0, delta.dim(1) > 0 else {
            throw .shapeMismatch(expected: [-1, -1], actual: delta.shape)
        }
        let deltaFP32 = detachedFloat32(delta)
        let scaled = deltaFP32 * MLXArray(scale)
        eval(deltaFP32, scaled)
        try requireFinite(deltaFP32, label: "delta")
        try requireFinite(scaled, label: "scaled delta")
        let maxAbs = MLX.abs(scaled).max().item(Float.self)
        guard maxAbs.isFinite else { throw .nonFiniteValue("delta maxAbs") }
        if maxAbs == 0 {
            return SelfWriteNormMetrics(scale: scale, frobeniusNorm: 0, spectralNorm: 0)
        }
        let normalized = scaled / MLXArray(maxAbs)
        let sumSq = MLX.sum(normalized * normalized).item(Float.self)
        let frobenius = maxAbs * max(sumSq, Float(0)).squareRoot()
        guard frobenius.isFinite else { throw .nonFiniteValue("frobeniusNorm") }
        let spectral = try powerIterationSpectralNorm(
            normalized: normalized,
            maxAbs: maxAbs,
            iterations: powerIterations
        )
        return SelfWriteNormMetrics(scale: scale, frobeniusNorm: frobenius, spectralNorm: spectral)
    }
}

extension SelfWriteOperator {
    private static func resolveDenseLinear(at path: String, in root: Module) throws(SelfWriteError) -> Linear {
        guard !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .targetNotFound("empty layerPath")
        }
        guard let resolved = MLXInferenceEngine.resolveModule(at: path, in: root) else {
            throw .targetNotFound(path)
        }
        guard let linear = resolved as? Linear else {
            throw .unsupportedLayerType(path: path, actualType: "\(type(of: resolved))")
        }
        return linear
    }

    private static func validateDenseLinear(
        _ linear: Linear,
        path: String,
        requireFloatDType: Bool
    ) throws(SelfWriteError) {
        guard ObjectIdentifier(type(of: linear)) == ObjectIdentifier(Linear.self) else {
            throw .unsupportedLayerType(path: path, actualType: "\(type(of: linear))")
        }
        guard linear.weight.ndim == 2, linear.weight.dim(0) > 0, linear.weight.dim(1) > 0 else {
            throw .shapeMismatch(expected: [-1, -1], actual: linear.weight.shape)
        }
        if let bias = linear.bias, bias.dtype == .float64 {
            throw .unsupportedDType(path: path + ".bias", dtype: "\(bias.dtype)")
        }
        if linear.weight.dtype == .float64 || (requireFloatDType && !supportedFloatDTypes.contains(linear.weight.dtype)) {
            throw .unsupportedDType(path: path, dtype: "\(linear.weight.dtype)")
        }
    }

    private static func computeUpdatedWeight(
        baseWeight: MLXArray,
        delta: MLXArray,
        scale: Float,
        targetDType: DType
    ) throws(SelfWriteError) -> MLXArray {
        let weightFP32 = MLX.stopGradient(baseWeight).asType(.float32)
        let scaledDelta = detachedFloat32(delta) * MLXArray(scale)
        eval(weightFP32, scaledDelta)
        try requireFinite(weightFP32, label: "base weight")
        try requireFinite(scaledDelta, label: "scaled delta")
        let updatedWeight = (weightFP32 + scaledDelta).asType(targetDType)
        eval(updatedWeight)
        try requireFinite(updatedWeight, label: "updated weight in \(targetDType)")
        return updatedWeight
    }

    private static func commitWeight(_ updated: MLXArray, into linear: Linear) throws(SelfWriteError) {
        do {
            try linear.update(
                parameters: ModuleParameters.unflattened([("weight", updated)]),
                verify: [.noUnusedKeys, .shapeMismatch]
            )
        } catch {
            throw .invalidConfiguration("weight update failed: \(error)")
        }
    }

    private static func requireFinite(_ array: MLXArray, label: String) throws(SelfWriteError) {
        let nonFinite = MLX.isNaN(array).any().item(Bool.self) || MLX.isInf(array).any().item(Bool.self)
        if nonFinite { throw .nonFiniteValue(label) }
    }

    private static func powerIterationSpectralNorm(
        normalized: MLXArray,
        maxAbs: Float,
        iterations: Int
    ) throws(SelfWriteError) -> Float {
        let cols = normalized.dim(1)
        let eps = MLXArray(Float(1e-12))
        let rowSq = MLX.sum(normalized * normalized, axis: 1)
        let bestRow = MLX.argMax(rowSq, axis: 0).item(Int.self)
        let bestRowVec = normalized[bestRow].reshaped([cols, 1])
        let unitBest = bestRowVec / MLX.maximum(MLX.sqrt(MLX.sum(bestRowVec * bestRowVec)), eps)
        let seedValues: [Float] = (0 ..< cols).map { idx in
            Float(1.0 + 0.13 * Foundation.sin(Double(idx + 1) * 1.618033988749895))
        }
        let seedRaw = MLXArray(seedValues, [cols, 1])
        let seedUnit = seedRaw / MLX.maximum(MLX.sqrt(MLX.sum(seedRaw * seedRaw)), eps)
        let mixed = unitBest * Float(0.85) + seedUnit * Float(0.15)
        var v = mixed / MLX.maximum(MLX.sqrt(MLX.sum(mixed * mixed)), eps)
        let probe = MLX.matmul(normalized, v)
        eval(probe)
        if MLX.sum(probe * probe).item(Float.self) <= 1e-24 { v = unitBest }
        let transposed = normalized.T
        for _ in 0 ..< iterations {
            let uRaw = MLX.matmul(normalized, v)
            let u = uRaw / MLX.maximum(MLX.sqrt(MLX.sum(uRaw * uRaw)), eps)
            let vRaw = MLX.matmul(transposed, u)
            v = vRaw / MLX.maximum(MLX.sqrt(MLX.sum(vRaw * vRaw)), eps)
        }
        let mv = MLX.matmul(normalized, v)
        let sigmaTensor = MLX.sqrt(MLX.sum(mv * mv))
        eval(sigmaTensor)
        let spectral = sigmaTensor.item(Float.self) * maxAbs
        guard spectral.isFinite else { throw .nonFiniteValue("spectralNorm") }
        return spectral
    }
}

extension SelfWriteOperator {
    private static func buildSignedReceipt(
        layerPath: String,
        metrics: SelfWriteNormMetrics,
        preWeight: MaterializedArray,
        preBias: MaterializedArray?,
        postWeight: MLXArray,
        signingKey: String
    ) -> SelfWriteReceipt {
        let preWeightHash = sha256OfArray(preWeight)
        let postWeightHash = sha256OfArray(postWeight)
        let digests = SelfWriteTensorDigests(
            preWeightSHA256: preWeightHash,
            postWeightSHA256: postWeightHash,
            biasSHA256: preBias.map { sha256OfArray($0) },
            dtypeName: "\(postWeight.dtype)",
            shape: postWeight.shape
        )
        let receiptID = "sw-\(preWeightHash.prefix(12))-\(postWeightHash.prefix(12))"
        let payload = canonicalSigningPayload(
            receiptID: receiptID,
            layerPath: layerPath,
            metrics: metrics,
            digests: digests
        )
        let mac = HMAC<SHA256>.authenticationCode(for: payload, using: SymmetricKey(data: Data(signingKey.utf8)))
        let signature = Data(mac).map { String(format: "%02x", $0) }.joined()
        return SelfWriteReceipt(
            receiptID: receiptID,
            layerPath: layerPath,
            metrics: metrics,
            digests: digests,
            signatureHMACSHA256: signature,
            preEditWeight: preWeight,
            preEditBias: preBias
        )
    }

    static func sha256OfArray(_ array: MLXArray) -> String {
        let dense = MLX.contiguous(array)
        eval(dense)
        let raw = dense.asData(access: .noCopyIfContiguous)
        return withExtendedLifetime(dense) {
            SHA256.hash(data: raw.data).map { String(format: "%02x", $0) }.joined()
        }
    }

    static func canonicalSigningPayload(
        receiptID: String,
        layerPath: String,
        metrics: SelfWriteNormMetrics,
        digests: SelfWriteTensorDigests
    ) -> Data {
        let shapeText = digests.shape.map(String.init).joined(separator: "x")
        let biasText = digests.biasSHA256 ?? "none"
        let scaleBits = String(metrics.scale.bitPattern, radix: 16)
        let frobBits = String(metrics.frobeniusNorm.bitPattern, radix: 16)
        let specBits = String(metrics.spectralNorm.bitPattern, radix: 16)
        let canonical = [
            "sw1", receiptID, layerPath, digests.dtypeName, shapeText,
            scaleBits, frobBits, specBits,
            digests.preWeightSHA256, digests.postWeightSHA256, biasText
        ].joined(separator: "|")
        return Data(canonical.utf8)
    }

    static func decodeHex(_ hex: String) -> Data? {
        let bytes = Array(hex.utf8)
        guard bytes.count.isMultiple(of: 2), !bytes.isEmpty else { return nil }
        var out = Data()
        out.reserveCapacity(bytes.count / 2)
        var idx = 0
        while idx < bytes.count {
            guard let hi = hexNibble(bytes[idx]), let lo = hexNibble(bytes[idx + 1]) else { return nil }
            out.append((hi << 4) | lo)
            idx += 2
        }
        return out
    }

    private static func hexNibble(_ ascii: UInt8) -> UInt8? {
        switch ascii {
        case 48 ... 57: return ascii - 48
        case 97 ... 102: return ascii - 87
        case 65 ... 70: return ascii - 55
        default: return nil
        }
    }
}

extension SelfWriteOperator {
    private static func validateRollbackState(
        _ receipt: SelfWriteReceipt,
        linear: Linear
    ) throws(SelfWriteError) {
        guard linear.weight.shape == receipt.digests.shape else {
            throw .rollbackMismatch("shape changed from \(receipt.digests.shape) to \(linear.weight.shape)")
        }
        guard "\(linear.weight.dtype)" == receipt.digests.dtypeName else {
            throw .rollbackMismatch("dtype changed from \(receipt.digests.dtypeName) to \(linear.weight.dtype)")
        }
        guard receipt.preEditWeight.shape == linear.weight.shape,
              receipt.preEditWeight.dtype == linear.weight.dtype,
              sha256OfArray(receipt.preEditWeight) == receipt.digests.preWeightSHA256 else {
            throw .rollbackMismatch("invalid saved weight")
        }
        guard sha256OfArray(linear.weight) == receipt.digests.postWeightSHA256 else {
            throw .rollbackMismatch("weight changed after edit")
        }
        guard linear.bias?.shape == receipt.preEditBias?.shape,
              linear.bias?.dtype == receipt.preEditBias?.dtype,
              linear.bias.map(sha256OfArray) == receipt.digests.biasSHA256,
              receipt.preEditBias.map({ sha256OfArray($0) }) == receipt.digests.biasSHA256 else {
            throw .rollbackMismatch("bias changed after edit or invalid saved bias")
        }
    }
}

extension SelfWriteOperator {
    private static func detachedFloat32(_ delta: MLXArray) -> MLXArray {
        MLX.stopGradient(delta.asType(.float32, stream: delta.dtype == .float64 ? .cpu : .default))
    }

    private static func validateDelta(
        _ delta: MLXArray,
        scale: Float,
        config: SelfWriteConfig
    ) throws(SelfWriteError) -> SelfWriteNormMetrics {
        let metrics = try measureDeltaNorms(delta: delta, scale: scale, powerIterations: config.powerIterations)
        guard metrics.frobeniusNorm <= config.maxFrobeniusNorm else {
            throw .frobeniusNormExceeded(actual: metrics.frobeniusNorm, limit: config.maxFrobeniusNorm)
        }
        guard metrics.spectralNorm <= config.maxSpectralNorm else {
            throw .spectralNormExceeded(actual: metrics.spectralNorm, limit: config.maxSpectralNorm)
        }
        guard metrics.frobeniusNorm > config.maxSpectralNorm else { return metrics }
        guard delta.size <= Int(Int32.max) else {
            throw .invalidConfiguration("SELFWRITE SVD requires a matrix within Int32 indexing limits")
        }
        let scaled = detachedFloat32(delta) * MLXArray(scale)
        let values: MLXArray = MLXLinalg.svd(scaled.asType(.float64, stream: .cpu), stream: .cpu)
        let spectral = values.max(stream: .cpu).item(Double.self)
        guard spectral.isFinite else { throw .nonFiniteValue("spectralNorm") }
        guard spectral <= Double(config.maxSpectralNorm) else {
            throw .spectralNormExceeded(actual: Float(spectral), limit: config.maxSpectralNorm)
        }
        return SelfWriteNormMetrics(scale: scale, frobeniusNorm: metrics.frobeniusNorm, spectralNorm: Float(spectral))
    }
}
