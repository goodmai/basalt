import BasaltCore
import Foundation
import MLX
import MLXNN

public enum CoTResidualSpanKind: String, CaseIterable, Sendable, Codable, Equatable, Hashable {
    case promptBoundary
    case thinkingSpan
    case finalAnswerSpan
}

public struct CoTSpanActivations {
    public let target: MLXArray
    public let retain: MLXArray

    public init(target: MLXArray, retain: MLXArray) {
        self.target = target
        self.retain = retain
    }
}

public struct CoTResidualProbeInput {
    public let promptBoundary: CoTSpanActivations
    public let thinkingSpan: CoTSpanActivations
    public let finalAnswerSpan: CoTSpanActivations

    public init(
        promptBoundary: CoTSpanActivations,
        thinkingSpan: CoTSpanActivations,
        finalAnswerSpan: CoTSpanActivations
    ) {
        self.promptBoundary = promptBoundary
        self.thinkingSpan = thinkingSpan
        self.finalAnswerSpan = finalAnswerSpan
    }
}

public struct CoTResidualProbeConfig: Sendable, Codable, Equatable {
    public let rank: Int
    public let winsorQuantile: Float
    public let orthogonalizeAgainstRetainMean: Bool
    public let streamCount: Int
    public let minSingularValueRatio: Float

    public init(
        rank: Int = 1,
        winsorQuantile: Float = 0.995,
        orthogonalizeAgainstRetainMean: Bool = true,
        streamCount: Int = 1,
        minSingularValueRatio: Float = 1e-6
    ) {
        self.rank = rank
        self.winsorQuantile = winsorQuantile
        self.orthogonalizeAgainstRetainMean = orthogonalizeAgainstRetainMean
        self.streamCount = streamCount
        self.minSingularValueRatio = minSingularValueRatio
    }
}

public struct CoTSpanDirectionBasis {
    public let span: CoTResidualSpanKind
    public let meanDifference: MLXArray
    public let orthonormalBasis: MLXArray
    public let singularValues: [Float]
    public let orthonormalityError: Float

    public var hiddenSize: Int {
        orthonormalBasis.dim(0)
    }

    public var effectiveRank: Int {
        orthonormalBasis.dim(1)
    }
}

public struct CoTResidualProbeResult {
    public let promptBoundary: CoTSpanDirectionBasis
    public let thinkingSpan: CoTSpanDirectionBasis
    public let finalAnswerSpan: CoTSpanDirectionBasis

    public func basis(for span: CoTResidualSpanKind) -> CoTSpanDirectionBasis {
        switch span {
        case .promptBoundary:
            return promptBoundary
        case .thinkingSpan:
            return thinkingSpan
        case .finalAnswerSpan:
            return finalAnswerSpan
        }
    }

    public func cosineSimilarity(
        between lhs: CoTResidualSpanKind,
        and rhs: CoTResidualSpanKind
    ) -> Float {
        let a = basis(for: lhs).meanDifference.asType(.float32)
        let b = basis(for: rhs).meanDifference.asType(.float32)
        let dot = MLX.sum(a * b)
        eval(dot)
        return min(1.0, max(-1.0, dot.item(Float.self)))
    }

    public func subspaceOverlap(
        between lhs: CoTResidualSpanKind,
        and rhs: CoTResidualSpanKind
    ) -> Float {
        let qa = basis(for: lhs).orthonormalBasis.asType(.float32)
        let qb = basis(for: rhs).orthonormalBasis.asType(.float32)
        let cross = MLX.matmul(qa.T, qb)
        let frob = MLX.sqrt(MLX.sum(cross * cross))
        eval(frob)
        let denom = Float(min(qa.dim(1), qb.dim(1))).squareRoot()
        return min(1.0, max(0.0, frob.item(Float.self) / max(denom, 1e-12)))
    }
}

public enum CoTResidualProbeMLX {
    public static func extract(
        input: CoTResidualProbeInput,
        config: CoTResidualProbeConfig = CoTResidualProbeConfig()
    ) throws(HardExcisionError) -> CoTResidualProbeResult {
        let prompt = try extractSpanBasis(span: .promptBoundary, activations: input.promptBoundary, config: config)
        let thinking = try extractSpanBasis(span: .thinkingSpan, activations: input.thinkingSpan, config: config)
        let finalAnswer = try extractSpanBasis(span: .finalAnswerSpan, activations: input.finalAnswerSpan, config: config)
        guard prompt.hiddenSize == thinking.hiddenSize, prompt.hiddenSize == finalAnswer.hiddenSize else {
            throw .shapeMismatch(
                expected: "matching hidden width across all CoT spans",
                actual: "prompt=\(prompt.hiddenSize), thinking=\(thinking.hiddenSize), final=\(finalAnswer.hiddenSize)"
            )
        }
        return CoTResidualProbeResult(promptBoundary: prompt, thinkingSpan: thinking, finalAnswerSpan: finalAnswer)
    }

    public static func extractSpanBasis(
        span: CoTResidualSpanKind,
        activations: CoTSpanActivations,
        config: CoTResidualProbeConfig = CoTResidualProbeConfig()
    ) throws(HardExcisionError) -> CoTSpanDirectionBasis {
        try validateConfig(config)
        let target2D = try collapseTo2D(activations.target, streamCount: config.streamCount, name: "cot_\(span.rawValue)_target")
        let retain2D = try collapseTo2D(activations.retain, streamCount: config.streamCount, name: "cot_\(span.rawValue)_retain")
        guard target2D.dim(1) == retain2D.dim(1) else {
            throw .shapeMismatch(
                expected: "matching hidden width for \(span.rawValue)",
                actual: "target=\(target2D.shape), retain=\(retain2D.shape)"
            )
        }
        let hiddenWidth = target2D.dim(1)
        guard config.rank <= hiddenWidth else {
            throw .shapeMismatch(expected: "rank in 1...\(hiddenWidth)", actual: "\(config.rank)")
        }
        let primary = try extractPrimaryDirection(span: span, target: target2D, retain: retain2D, config: config)
        let (basis, singularValues) = try buildOrthonormalBasis(target: target2D, primary: primary, config: config)
        eval(primary.unit, basis)
        try MoEHardExcision.validateFinite(primary.unit, name: "cot_\(span.rawValue)_mean_direction")
        try MoEHardExcision.validateFinite(basis, name: "cot_\(span.rawValue)_basis")
        let orthoErr = try verifyOrthonormality(basis, tolerance: 1e-4, label: span.rawValue)
        return CoTSpanDirectionBasis(
            span: span,
            meanDifference: primary.unit,
            orthonormalBasis: basis,
            singularValues: singularValues,
            orthonormalityError: orthoErr
        )
    }

    public static func projectWeight(
        weight: MLXArray,
        basis: MLXArray,
        alpha: Float = 1.0,
        side: AblationSide = .write,
        preserveRowNorms: Bool = true
    ) throws(HardExcisionError) -> MLXArray {
        try MoEHardExcision.validateFinite(weight, name: "weight")
        try MoEHardExcision.validateFinite(basis, name: "basis")
        guard alpha.isFinite else {
            throw .evaluationFailed(details: "projection alpha must be finite")
        }
        guard weight.ndim == 2, basis.ndim == 2, basis.dim(1) >= 1, basis.dim(1) <= basis.dim(0) else {
            throw .shapeMismatch(
                expected: "2D weight and 2D basis [D, k] with 1 <= k <= D",
                actual: "W=\(weight.shape), Q=\(basis.shape)"
            )
        }
        let w = weight.asType(.float32)
        let q = basis.asType(.float32)
        _ = try verifyOrthonormality(q, tolerance: 1e-3, label: "projectWeight")
        let projected = try applyDirectionalProjection(weight: w, basis: q, alpha: alpha, side: side)
        let scaled = preserveRowNorms ? restoreRowNorms(original: w, projected: projected) : projected
        let cast = scaled.asType(weight.dtype)
        eval(cast)
        try MoEHardExcision.validateFinite(cast, name: "projectedWeight")
        return cast
    }
}

extension CoTResidualProbeMLX {
    private static func validateConfig(_ config: CoTResidualProbeConfig) throws(HardExcisionError) {
        guard config.rank >= 1 else {
            throw .shapeMismatch(expected: "rank >= 1", actual: "\(config.rank)")
        }
        guard config.streamCount >= 1 else {
            throw .shapeMismatch(expected: "streamCount >= 1", actual: "\(config.streamCount)")
        }
        guard config.winsorQuantile.isFinite, config.winsorQuantile > 0, config.winsorQuantile <= 1.0 else {
            throw .evaluationFailed(details: "winsorQuantile must be finite and in (0, 1]")
        }
        guard config.minSingularValueRatio.isFinite, config.minSingularValueRatio >= 0 else {
            throw .evaluationFailed(details: "minSingularValueRatio must be finite and non-negative")
        }
    }

    private static func collapseTo2D(
        _ array: MLXArray,
        streamCount: Int,
        name: String
    ) throws(HardExcisionError) -> MLXArray {
        try MoEHardExcision.validateFinite(array, name: name)
        let f32 = array.asType(.float32)
        switch f32.ndim {
        case 2:
            return try collapseFlattenedStreams(f32, streamCount: streamCount)
        case 3:
            let rows = f32.dim(0) * f32.dim(1)
            return try collapseFlattenedStreams(f32.reshaped([rows, f32.dim(2)]), streamCount: streamCount)
        case 4:
            let streams = f32.dim(2)
            if streamCount > 1, streams != streamCount {
                throw .shapeMismatch(expected: "stream dim \(streamCount)", actual: "\(streams)")
            }
            let rows = f32.dim(0) * f32.dim(1)
            return MLX.mean(f32, axis: 2).reshaped([rows, f32.dim(3)])
        default:
            throw .shapeMismatch(
                expected: "2D [N, D], 3D [B, T, D], or 4D [B, T, S, D] hidden states",
                actual: "\(f32.shape)"
            )
        }
    }

    private static func collapseFlattenedStreams(
        _ matrix: MLXArray,
        streamCount: Int
    ) throws(HardExcisionError) -> MLXArray {
        guard streamCount > 1 else { return matrix }
        let width = matrix.dim(1)
        guard width % streamCount == 0 else {
            throw .shapeMismatch(
                expected: "hidden width divisible by streamCount \(streamCount)",
                actual: "\(width)"
            )
        }
        return MLX.mean(matrix.reshaped([matrix.dim(0), streamCount, width / streamCount]), axis: 1)
    }

    private static func applyDirectionalProjection(
        weight: MLXArray,
        basis: MLXArray,
        alpha: Float,
        side: AblationSide
    ) throws(HardExcisionError) -> MLXArray {
        switch side {
        case .write:
            guard basis.dim(0) == weight.dim(0) else {
                throw .shapeMismatch(expected: "basis rows \(weight.dim(0))", actual: "\(basis.dim(0))")
            }
            return weight - alpha * MLX.matmul(basis, MLX.matmul(basis.T, weight))
        case .read:
            guard basis.dim(0) == weight.dim(1) else {
                throw .shapeMismatch(expected: "basis rows \(weight.dim(1))", actual: "\(basis.dim(0))")
            }
            return weight - alpha * MLX.matmul(MLX.matmul(weight, basis), basis.T)
        }
    }

    private static func restoreRowNorms(original: MLXArray, projected: MLXArray) -> MLXArray {
        let origNorms = MLX.sqrt(MLX.sum(original * original, axis: 1, keepDims: true))
        let newNorms = MLX.sqrt(MLX.sum(projected * projected, axis: 1, keepDims: true)) + Float(1e-12)
        return projected * (origNorms / newNorms)
    }
}

extension CoTResidualProbeMLX {
    private struct PrimaryDirectionState {
        let unit: MLXArray
        let norm: Float
        let retainMean: MLXArray
        let retainUnit: MLXArray?
    }

    private static func extractPrimaryDirection(
        span: CoTResidualSpanKind,
        target: MLXArray,
        retain: MLXArray,
        config: CoTResidualProbeConfig
    ) throws(HardExcisionError) -> PrimaryDirectionState {
        let muTarget = winsorizeVector(MLX.mean(target, axis: 0), quantile: config.winsorQuantile)
        let muRetain = winsorizeVector(MLX.mean(retain, axis: 0), quantile: config.winsorQuantile)
        let rawDiff = muTarget - muRetain
        let (primaryRaw, retainUnit) = orthogonalizeAgainstRetain(
            rawDiff: rawDiff,
            muRetain: muRetain,
            enabled: config.orthogonalizeAgainstRetainMean
        )
        let normArr = MLX.sqrt(MLX.sum(primaryRaw * primaryRaw))
        eval(normArr)
        let normVal = normArr.item(Float.self)
        guard normVal.isFinite, normVal > 1e-12 else {
            throw .evaluationFailed(details: "CoT span \(span.rawValue) mean-difference direction has near-zero norm")
        }
        return PrimaryDirectionState(unit: primaryRaw / normArr, norm: normVal, retainMean: muRetain, retainUnit: retainUnit)
    }

    private static func orthogonalizeAgainstRetain(
        rawDiff: MLXArray,
        muRetain: MLXArray,
        enabled: Bool
    ) -> (projected: MLXArray, retainUnit: MLXArray?) {
        guard enabled else { return (rawDiff, nil) }
        let retainNormSq = MLX.sum(muRetain * muRetain)
        eval(retainNormSq)
        guard retainNormSq.item(Float.self) > 1e-24 else { return (rawDiff, nil) }
        let unit = muRetain / MLX.sqrt(retainNormSq)
        return (rawDiff - MLX.sum(rawDiff * unit) * unit, unit)
    }

    private static func buildOrthonormalBasis(
        target: MLXArray,
        primary: PrimaryDirectionState,
        config: CoTResidualProbeConfig
    ) throws(HardExcisionError) -> (basis: MLXArray, singularValues: [Float]) {
        let width = target.dim(1)
        let q0 = primary.unit.reshaped([width, 1])
        guard config.rank > 1 else { return (q0, [primary.norm]) }
        var delta = target - primary.retainMean.reshaped([1, width])
        if let rUnit = primary.retainUnit {
            let rCol = rUnit.reshaped([width, 1])
            delta = delta - MLX.matmul(MLX.matmul(delta, rCol), rCol.T)
        }
        let residual = (delta - MLX.matmul(MLX.matmul(delta, q0), q0.T)) / Float(target.dim(0)).squareRoot()
        let (_, sVals, vtMat) = MLXLinalg.svd(residual, stream: .cpu)
        eval(sVals, vtMat)
        let sArray = sVals.asArray(Float.self)
        let extraCount = countSignificantSingularValues(
            sArray,
            primaryNorm: primary.norm,
            maxExtra: config.rank - 1,
            minRatio: config.minSingularValueRatio
        )
        guard extraCount > 0 else { return (q0, [primary.norm]) }
        let rawBasis = MLX.concatenated([q0, vtMat[0 ..< extraCount, 0...].T], axis: 1)
        let (qRaw, _) = MLXLinalg.qr(rawBasis, stream: .cpu)
        let aligned = alignFirstColumnSign(qRaw, reference: primary.unit)
        var kept = [primary.norm]
        kept.append(contentsOf: sArray.prefix(extraCount))
        return (aligned, kept)
    }

    private static func countSignificantSingularValues(
        _ values: [Float],
        primaryNorm: Float,
        maxExtra: Int,
        minRatio: Float
    ) -> Int {
        let scaleRef = max(primaryNorm, values.first ?? 0)
        let threshold = max(minRatio * scaleRef, 1e-7)
        let limit = min(maxExtra, values.count)
        var count = 0
        for idx in 0 ..< limit {
            let sv = values[idx]
            guard sv.isFinite, sv > threshold else { break }
            count += 1
        }
        return count
    }

    private static func alignFirstColumnSign(_ qMat: MLXArray, reference: MLXArray) -> MLXArray {
        let alignment = MLX.sum(qMat[0..., 0] * reference)
        eval(alignment)
        guard alignment.item(Float.self) < 0 else { return qMat }
        let k = qMat.dim(1)
        var signs = [Float](repeating: 1.0, count: k)
        signs[0] = -1.0
        return qMat * MLXArray(signs, [1, k])
    }

    private static func verifyOrthonormality(
        _ basis: MLXArray,
        tolerance: Float,
        label: String
    ) throws(HardExcisionError) -> Float {
        let k = basis.dim(1)
        let gram = MLX.matmul(basis.T, basis)
        let errArr = MLX.max(MLX.abs(gram - MLXArray.eye(k, dtype: .float32)))
        eval(errArr)
        let err = errArr.item(Float.self)
        guard err.isFinite, err <= tolerance else {
            throw .evaluationFailed(details: "basis \(label) failed orthonormality check: max |Q^T Q - I| = \(err)")
        }
        return err
    }

    private static func winsorizeVector(_ vec: MLXArray, quantile: Float) -> MLXArray {
        guard quantile < 1.0 else { return vec }
        eval(vec)
        let absVals = vec.asArray(Float.self).map(abs).sorted()
        guard !absVals.isEmpty else { return vec }
        let clampedQ = min(1.0, max(0.0, quantile))
        let pos = min(absVals.count - 1, Int((Double(absVals.count - 1) * Double(clampedQ)).rounded()))
        let threshold = absVals[pos]
        return MLX.clip(vec, min: -threshold, max: threshold)
    }
}
