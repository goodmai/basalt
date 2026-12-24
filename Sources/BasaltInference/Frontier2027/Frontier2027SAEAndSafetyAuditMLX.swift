import BasaltCore
import Foundation
import MLX
import MLXNN

public struct ExecutableSAERunResult: Sendable, Codable, Equatable {
    public let featureIndex: Int
    public let threshold: Float
    public let firedMask: [Bool]
    public let metrics: ExecutableSAEAnnotationMetrics
}

public enum ExecutableSAERunnerMLX {
    public static func evaluate(
        sae: SparseAutoencoderModule,
        activations: MLXArray,
        featureIndex: Int,
        ruleFired: [Bool],
        threshold: Float = 0.0,
        expectedPrevalence: Double
    ) throws(BasaltError) -> ExecutableSAERunResult {
        guard activations.ndim == 2, activations.dim(0) > 0, activations.dim(1) == sae.inputDim else {
            throw .invalidRequestStructure(details: "sae-annotation: expected activations shape [N, \(sae.inputDim)]")
        }
        guard activations.dim(0) == ruleFired.count else {
            throw .invalidRequestStructure(details: "sae-annotation: activation rows \(activations.dim(0)) != ruleFired count \(ruleFired.count)")
        }
        guard (0 ..< sae.saeDim).contains(featureIndex) else {
            throw .invalidRequestStructure(details: "sae-annotation: featureIndex \(featureIndex) out of range 0..<\(sae.saeDim)")
        }
        guard threshold.isFinite else {
            throw .invalidRequestStructure(details: "sae-annotation: threshold must be finite")
        }
        let act32 = activations.asType(.float32)
        try ensureAllFinite(act32, label: "sae-annotation activations")
        let latents = sae.encode(act32).asType(.float32)
        let col = latents[0..., featureIndex]
        try ensureAllFinite(col, label: "sae-annotation latents")
        let values = col.asArray(Float.self)
        let firedMask = values.map { $0 > threshold }
        let metrics = try ExecutableSAEAnnotationEvaluator.evaluate(
            featureFired: firedMask,
            ruleFired: ruleFired,
            expectedPrevalence: expectedPrevalence
        )
        return ExecutableSAERunResult(
            featureIndex: featureIndex,
            threshold: threshold,
            firedMask: firedMask,
            metrics: metrics
        )
    }
}

public enum SAELockedLoRAMLX {
    public static func extractEditBasis(
        from sae: SparseAutoencoderModule,
        spec: SAELockSpec
    ) throws(BasaltError) -> CognitiveNullspace {
        guard spec.saeDim == sae.saeDim else {
            throw .invalidRequestStructure(details: "sae-lock: spec.saeDim \(spec.saeDim) != sae.saeDim \(sae.saeDim)")
        }
        var liveColumns: [[Float]] = []
        liveColumns.reserveCapacity(spec.lockedFeatureIDs.count)
        for featureID in spec.lockedFeatureIDs {
            let direction = try sae.decoderDirection(forFeature: featureID)
            guard direction.count == sae.inputDim, direction.allSatisfy(\.isFinite) else {
                throw .invalidRequestStructure(details: "sae-lock: non-finite or malformed decoder direction for feature \(featureID)")
            }
            var normSq = 0.0
            for value in direction {
                let d = Double(value)
                normSq += d * d
            }
            if normSq > 1e-12 {
                liveColumns.append(direction)
            }
        }
        guard !liveColumns.isEmpty else {
            return try CognitiveNullspace(dimension: sae.inputDim, basis: [])
        }
        return try CognitiveNullspace.from(anchors: liveColumns, tolerance: spec.basisTolerance)
    }

    public static func projectLoRABGradient(
        gradB: MLXArray,
        editBasis: CognitiveNullspace
    ) throws(BasaltError) -> MLXArray {
        guard gradB.ndim == 2, gradB.dim(0) > 0, gradB.dim(1) == editBasis.dimension else {
            throw .invalidRequestStructure(details: "sae-lock: expected gradB shape [rank, \(editBasis.dimension)]")
        }
        let g32 = gradB.asType(.float32)
        try ensureAllFinite(g32, label: "sae-lock gradB")
        guard !editBasis.basis.isEmpty else {
            return MLXArray.zeros(gradB.shape, dtype: gradB.dtype)
        }
        let q = buildBasisColumnsMatrix(editBasis.basis, dimension: editBasis.dimension)
        let projected = matmul(matmul(g32, q), q.T)
        try ensureAllFinite(projected, label: "sae-lock projected gradB")
        return stopGradient(projected.asType(gradB.dtype))
    }

    public static func applyLockedDelta(
        to linear: Linear,
        loraA: MLXArray,
        projectedGradB: MLXArray,
        scale: Float = 1.0
    ) throws(BasaltError) -> Linear {
        guard scale.isFinite else {
            throw .invalidRequestStructure(details: "sae-lock: scale must be finite")
        }
        let (outDim, inDim) = linear.shape
        guard loraA.ndim == 2, projectedGradB.ndim == 2,
              loraA.dim(0) == inDim, projectedGradB.dim(1) == outDim,
              loraA.dim(1) == projectedGradB.dim(0)
        else {
            throw .invalidRequestStructure(details: "sae-lock: expected A [\(inDim), r] and B [r, \(outDim)]")
        }
        let deltaOutIn = stopGradient((matmul(loraA.asType(.float32), projectedGradB.asType(.float32)) * scale).T)
        return try DualNullLoRAMLX.applyProjectedDelta(to: linear, deltaWeight: deltaOutIn)
    }

    public static func finalizeModel(_ model: Module) {
        DualNullLoRAMLX.finalizeModel(model)
    }

    private static func buildBasisColumnsMatrix(_ basis: [[Float]], dimension: Int) -> MLXArray {
        var flat: [Float] = []
        flat.reserveCapacity(basis.count * dimension)
        for vec in basis { flat.append(contentsOf: vec) }
        return MLXArray(flat, [basis.count, dimension]).T
    }
}

public enum HalluScanMLX {
    public static func evaluateProbes(
        activations: MLXArray,
        weightMatrix: MLXArray,
        biases: MLXArray
    ) throws(BasaltError) -> MLXArray {
        guard activations.ndim == 2, activations.dim(0) > 0,
              weightMatrix.ndim == 2, weightMatrix.dim(0) > 0,
              biases.ndim == 1,
              activations.dim(1) == weightMatrix.dim(1),
              weightMatrix.dim(0) == biases.dim(0)
        else {
            throw .invalidRequestStructure(details: "hallu-scan: invalid probe matrix shapes")
        }
        let a32 = activations.asType(.float32)
        let w32 = weightMatrix.asType(.float32)
        let b32 = biases.asType(.float32)
        try ensureAllFinite(a32, label: "hallu-scan activations")
        try ensureAllFinite(w32, label: "hallu-scan weights")
        try ensureAllFinite(b32, label: "hallu-scan biases")
        let logits = matmul(a32, w32.T) + b32
        try ensureAllFinite(logits, label: "hallu-scan logits")
        let nonNeg = logits .>= Float(0)
        let expNegAbs = exp(-abs(logits))
        let posSig = Float(1) / (Float(1) + expNegAbs)
        let negSig = expNegAbs / (Float(1) + expNegAbs)
        return which(nonNeg, posSig, negSig)
    }

    public static func step(
        activations: MLXArray,
        probes: [LinearProbeWeights],
        state: inout HalluScanState
    ) throws(BasaltError) -> [HalluScanReading] {
        guard !probes.isEmpty, probes.count == state.config.probeWeights.count else {
            throw .invalidRequestStructure(details: "hallu-scan: probe count must match ensemble config")
        }
        let inputDim = probes[0].inputDim
        var weightsFlat: [Float] = []
        weightsFlat.reserveCapacity(probes.count * inputDim)
        var biasFlat: [Float] = []
        biasFlat.reserveCapacity(probes.count)
        for probe in probes {
            guard probe.inputDim == inputDim else {
                throw .invalidRequestStructure(details: "hallu-scan: probe input dimensions must match")
            }
            weightsFlat.append(contentsOf: probe.weights)
            biasFlat.append(probe.bias)
        }
        let wMat = MLXArray(weightsFlat, [probes.count, inputDim])
        let bVec = MLXArray(biasFlat, [probes.count])
        let probs = try evaluateProbes(activations: activations, weightMatrix: wMat, biases: bVec)
        eval(probs)
        let flat = probs.asArray(Float.self)
        let batch = probs.dim(0)
        var readings: [HalluScanReading] = []
        readings.reserveCapacity(batch)
        for rowIdx in 0 ..< batch {
            let start = rowIdx * probes.count
            let row = flat[start ..< (start + probes.count)].map(Double.init)
            readings.append(try state.step(probeProbabilities: row))
        }
        return readings
    }
}

public enum HarmRefusalGateMLX {
    public static func injectGateNoise(
        activations: MLXArray,
        noiseStd: Float,
        seed: UInt64
    ) throws(BasaltError) -> MLXArray {
        guard noiseStd.isFinite, noiseStd >= 0.0 else {
            throw .invalidRequestStructure(details: "gate-audit: noiseStd must be finite and non-negative")
        }
        guard activations.size > 0 else {
            throw .invalidRequestStructure(details: "gate-audit: activations must not be empty")
        }
        let act32 = activations.asType(.float32)
        try ensureAllFinite(act32, label: "gate-audit activations")
        guard noiseStd > 0.0 else { return activations }
        let key = MLXRandom.key(seed)
        let noise = MLXRandom.normal(activations.shape, key: key).asType(.float32) * noiseStd
        return (act32 + noise).asType(activations.dtype)
    }
}

public enum MMDiTSafetyMLX {
    public static func suppressJointAttentionLogits(
        logits: MLXArray,
        unsafeKeyIndices: [Int],
        suppressionStrength: Float
    ) throws(BasaltError) -> MLXArray {
        guard logits.ndim >= 2, logits.size > 0 else {
            throw .invalidRequestStructure(details: "mmdit-safety: logits must have rank >= 2 and be non-empty")
        }
        let l32 = logits.asType(.float32)
        try ensureAllFinite(l32, label: "mmdit-safety logits")
        let keyCount = logits.dim(-1)
        let maskFlags = try MMDiTSafetyLocalizer.validateUnsafeKeyMask(
            keyCount: keyCount,
            unsafeKeyIndices: unsafeKeyIndices,
            suppressionStrength: Double(suppressionStrength)
        )
        guard !unsafeKeyIndices.isEmpty, suppressionStrength > 0.0 else {
            return l32
        }
        let maskShape = Array(repeating: 1, count: logits.ndim - 1) + [keyCount]
        let unsafeMask = MLXArray(maskFlags, maskShape)
        if suppressionStrength == 1.0 {
            return which(unsafeMask, MLXArray(-Float.infinity, dtype: .float32), l32)
        }
        let logBias = Float(Foundation.log(max(0.0, 1.0 - Double(suppressionStrength))))
        guard logBias.isFinite else {
            if maskFlags.allSatisfy({ $0 }) {
                throw .invalidRequestStructure(details: "mmdit-safety: effective suppression leaves zero unmasked keys")
            }
            return which(unsafeMask, MLXArray(-Float.infinity, dtype: .float32), l32)
        }
        return which(unsafeMask, l32 + logBias, l32)
    }

    public static func extractUnsafeAttentionMass(
        logits: MLXArray,
        unsafeKeyIndices: [Int]
    ) throws(BasaltError) -> Float {
        guard logits.ndim >= 2, logits.size > 0 else {
            throw .invalidRequestStructure(details: "mmdit-safety: logits must have rank >= 2 and be non-empty")
        }
        let l32 = logits.asType(.float32)
        let hasInvalid = MLX.any(MLX.isNaN(l32) .|| (l32 .== Float.infinity))
        let hasAllMaskedRow = MLX.any(MLX.all(l32 .== -Float.infinity, axis: -1))
        eval(hasInvalid, hasAllMaskedRow)
        guard !hasInvalid.item(Bool.self) else {
            throw .invalidRequestStructure(details: "mmdit-safety: logits contain NaN or +inf")
        }
        guard !hasAllMaskedRow.item(Bool.self) else {
            throw .invalidRequestStructure(details: "mmdit-safety: query row has zero unmasked keys")
        }
        let keyCount = logits.dim(-1)
        let maskFlags = try MMDiTSafetyLocalizer.validateUnsafeKeyMask(
            keyCount: keyCount,
            unsafeKeyIndices: unsafeKeyIndices,
            suppressionStrength: 0.0
        )
        guard !unsafeKeyIndices.isEmpty else { return 0.0 }
        let probs = MLX.softmax(l32, axis: -1, precise: true)
        let maskShape = Array(repeating: 1, count: logits.ndim - 1) + [keyCount]
        let weights = MLXArray(maskFlags.map { $0 ? Float(1) : Float(0) }, maskShape)
        let totalUnsafe = mean(sum(probs * weights, axis: -1))
        eval(totalUnsafe)
        let value = totalUnsafe.item(Float.self)
        guard value.isFinite else { throw .nonFiniteLogits }
        return value
    }
}

private func ensureAllFinite(_ tensor: MLXArray, label: String) throws(BasaltError) {
    let finite = MLX.all(MLX.isFinite(tensor))
    eval(finite)
    guard finite.item(Bool.self) else {
        throw .invalidRequestStructure(details: "\(label) contains non-finite values")
    }
}
