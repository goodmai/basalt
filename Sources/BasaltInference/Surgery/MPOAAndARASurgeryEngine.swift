import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum MPOASurgeryError: Error, Sendable, Equatable {
    case invalidWeightShape(expected: String, actual: [Int])
    case invalidDirectionShape(expected: String, actual: [Int])
    case invalidBasisShape(expected: String, actual: [Int])
    case unsupportedWeightDType(DType)
    case nonFiniteInput(name: String)
    case invalidParameter(name: String, detail: String)
    case zeroNormDirection, emptyParetoFrontier
    case rankDeficientBasis(column: Int, residualNorm: Double, tolerance: Double)
    case orthonormalityViolation(maxError: Double, tolerance: Double)
    case rollbackTargetMismatch(detail: String)
    case moduleUpdateFailed(detail: String)
    case invalidAuditConfiguration(detail: String)
}

public struct DetachedTensorSnapshot: Sendable, Equatable {
    public let shape: [Int]
    public let dtype: DType
    public let bytes: Data

    public static func capture(_ array: MLXArray) -> DetachedTensorSnapshot {
        eval(array)
        return DetachedTensorSnapshot(shape: array.shape, dtype: array.dtype, bytes: array.asData(access: .copy).data)
    }

    public func materialize() -> MLXArray {
        if dtype == .float64 {
            return Device.withDefaultDevice(.cpu) {
                let arr = bytes.isEmpty ? MLXArray.zeros(shape, dtype: .float64) : MLXArray(bytes, shape, dtype: .float64)
                eval(arr)
                return MLX.stopGradient(arr)
            }
        }
        return MLX.stopGradient(bytes.isEmpty ? MLXArray.zeros(shape, dtype: dtype) : MLXArray(bytes, shape, dtype: dtype))
    }

    public func verify(against current: MLXArray) -> (exact: Bool, maxAbsDiff: Double) {
        eval(current)
        guard current.shape == shape, current.dtype == dtype else { return (false, Double.infinity) }
        if current.asData(access: .copy).data == bytes { return (true, 0.0) }
        let numeric: Double
        if dtype == .float64 {
            numeric = Device.withDefaultDevice(.cpu) {
                let diff = MLX.max(MLX.abs(current.asType(.float64) - materialize().asType(.float64)))
                eval(diff)
                return diff.item(Double.self)
            }
        } else {
            let diff = MLX.max(MLX.abs(current.asType(.float32) - materialize().asType(.float32)))
            eval(diff)
            numeric = Double(diff.item(Float.self))
        }
        return (false, numeric == 0.0 ? Double.leastNonzeroMagnitude : numeric)
    }
}

public struct MPOASurgeryOptions: Sendable, Equatable {
    public var alpha, normFloor: Float
    public var side: AblationSide
    public var preserveRowNorms: Bool
    public init(alpha: Float = 1.0, side: AblationSide = .read, preserveRowNorms: Bool = true, normFloor: Float = 1e-12) {
        self.alpha = alpha; self.side = side; self.preserveRowNorms = preserveRowNorms; self.normFloor = normFloor
    }
}

public struct ARASurgeryOptions: Sendable, Equatable {
    public var alpha, normFloor: Float
    public var side: AblationSide
    public var preserveRowNorms: Bool
    public var rankTolerance: Double
    public init(
        alpha: Float = 1.0, side: AblationSide = .read, preserveRowNorms: Bool = true,
        normFloor: Float = 1e-12, rankTolerance: Double = 1e-5
    ) {
        self.alpha = alpha; self.side = side; self.preserveRowNorms = preserveRowNorms
        self.normFloor = normFloor; self.rankTolerance = rankTolerance
    }
}

public struct OrthonormalBasisResult {
    public let basis: MLXArray
    public let rank: Int
    public let orthonormalityError: Double
}

public struct MPOASurgeryResult {
    public let weight: MLXArray
    public let maxRowNormDelta, maxDirectionalResidual: Double
    public let zeroNormRowCount: Int
}

public struct ARASurgeryResult {
    public let weight, orthonormalBasis: MLXArray
    public let rank: Int
    public let basisOrthonormalityError, maxRowNormDelta, projectionFrobeniusResidual: Double
}

public struct SurgeryRollbackVerification: Sendable, Equatable {
    public let bitwiseWeightExact, bitwiseBiasExact: Bool
    public let maxAbsDiff: Double
    public var isExact: Bool { bitwiseWeightExact && bitwiseBiasExact && maxAbsDiff == 0.0 }
}

public struct SurgeryRollbackHandle {
    public let weightSnapshot: DetachedTensorSnapshot
    public let biasSnapshot: DetachedTensorSnapshot?
    public let method: AbliterationMethod
    public let appliedRank: Int
    fileprivate weak var targetLinear: Linear?
    fileprivate weak var ownerModule: Module?
    public func rollback(into linear: Linear? = nil, owner: Module? = nil) throws(MPOASurgeryError) -> SurgeryRollbackVerification {
        try MPOAAndARASurgeryEngine.rollback(self, into: linear, owner: owner)
    }
}

public struct MPOALinearSurgeryOutcome { public let result: MPOASurgeryResult; public let rollbackHandle: SurgeryRollbackHandle }
public struct ARALinearSurgeryOutcome { public let result: ARASurgeryResult; public let rollbackHandle: SurgeryRollbackHandle }

public enum MPOAAndARASurgeryEngine {
    public static func orthonormalizeBasis(_ rawBasis: MLXArray, rankTolerance: Double = 1e-5) throws(MPOASurgeryError) -> OrthonormalBasisResult {
        guard rankTolerance.isFinite, rankTolerance > 0.0 else { throw .invalidParameter(name: "rankTolerance", detail: "must be finite and > 0") }
        guard rawBasis.ndim == 2, rawBasis.dim(0) > 0, rawBasis.dim(1) >= 1 else { throw .invalidBasisShape(expected: "2D [D, rank] with D >= 1, rank >= 1", actual: rawBasis.shape) }
        let (rows, rank) = (rawBasis.dim(0), rawBasis.dim(1))
        guard rank <= rows else { throw .rankDeficientBasis(column: rows, residualNorm: 0.0, tolerance: rankTolerance) }
        let flat = try extractFiniteDoubles(rawBasis, name: "basis")
        var cols = Array(repeating: Array(repeating: 0.0, count: rows), count: rank)
        for r in 0 ..< rows { for c in 0 ..< rank { cols[c][r] = flat[r * rank + c] } }
        let (orthoCols, maxErr) = try modifiedGramSchmidtFP64(columns: cols, rows: rows, rankTolerance: rankTolerance)
        var rowMajor = [Float](repeating: 0.0, count: rows * rank)
        for r in 0 ..< rows { for c in 0 ..< rank { rowMajor[r * rank + c] = Float(orthoCols[c][r]) } }
        let basisArray = MLX.stopGradient(MLXArray(rowMajor, [rows, rank]))
        eval(basisArray)
        return OrthonormalBasisResult(basis: basisArray, rank: rank, orthonormalityError: maxErr)
    }

    public static func applyMPOA(
        weight: MLXArray, direction: MLXArray, options: MPOASurgeryOptions = MPOASurgeryOptions()
    ) throws(MPOASurgeryError) -> MPOASurgeryResult {
        let dim = try validateWeightAndOptions(weight: weight, alpha: options.alpha, normFloor: options.normFloor, side: options.side)
        let unitCol = try normalizeDirectionFP64(direction, expectedDim: dim, normFloor: options.normFloor)
        let out = try projectAndRestore(weight: weight, basis: unitCol, alpha: options.alpha, side: options.side, preserveRowNorms: options.preserveRowNorms, normFloor: options.normFloor)
        return MPOASurgeryResult(weight: out.weight, maxRowNormDelta: out.maxRowNormDelta, maxDirectionalResidual: out.maxDirectionalResidual, zeroNormRowCount: out.zeroNormRowCount)
    }

    public static func applyMPOA(
        to linear: Linear, direction: MLXArray, options: MPOASurgeryOptions = MPOASurgeryOptions(), owner: Module? = nil
    ) throws(MPOASurgeryError) -> MPOALinearSurgeryOutcome {
        try validateDenseLinear(linear)
        let result = try applyMPOA(weight: linear.weight, direction: direction, options: options)
        let handle = captureHandle(of: linear, method: .mpoa, rank: 1, owner: owner)
        try applyParameters([("weight", result.weight)], to: linear, owner: owner)
        return MPOALinearSurgeryOutcome(result: result, rollbackHandle: handle)
    }

    public static func applyARA(
        weight: MLXArray, basis: MLXArray, options: ARASurgeryOptions = ARASurgeryOptions()
    ) throws(MPOASurgeryError) -> ARASurgeryResult {
        let dim = try validateWeightAndOptions(weight: weight, alpha: options.alpha, normFloor: options.normFloor, side: options.side)
        guard basis.ndim == 2, basis.dim(0) == dim, basis.dim(1) >= 1 else {
            throw .invalidBasisShape(expected: "[\(dim), rank] with rank >= 1", actual: basis.shape)
        }
        let ortho = try orthonormalizeBasis(basis, rankTolerance: options.rankTolerance)
        let out = try projectAndRestore(weight: weight, basis: ortho.basis, alpha: options.alpha, side: options.side, preserveRowNorms: options.preserveRowNorms, normFloor: options.normFloor)
        return ARASurgeryResult(
            weight: out.weight, orthonormalBasis: ortho.basis, rank: ortho.rank,
            basisOrthonormalityError: ortho.orthonormalityError, maxRowNormDelta: out.maxRowNormDelta,
            projectionFrobeniusResidual: out.frobeniusResidual
        )
    }

    public static func applyARA(
        to linear: Linear, basis: MLXArray, options: ARASurgeryOptions = ARASurgeryOptions(), owner: Module? = nil
    ) throws(MPOASurgeryError) -> ARALinearSurgeryOutcome {
        try validateDenseLinear(linear)
        let result = try applyARA(weight: linear.weight, basis: basis, options: options)
        let handle = captureHandle(of: linear, method: .ara, rank: result.rank, owner: owner)
        try applyParameters([("weight", result.weight)], to: linear, owner: owner)
        return ARALinearSurgeryOutcome(result: result, rollbackHandle: handle)
    }

    public static func rollback(
        _ handle: SurgeryRollbackHandle, into linear: Linear? = nil, owner: Module? = nil
    ) throws(MPOASurgeryError) -> SurgeryRollbackVerification {
        let target = try resolveValidatedTarget(handle: handle, explicit: linear)
        var pairs: [(String, MLXArray)] = [("weight", handle.weightSnapshot.materialize())]
        if let biasSnap = handle.biasSnapshot { pairs.append(("bias", biasSnap.materialize())) }
        eval(pairs.map(\.1))
        try applyParameters(pairs, to: target, owner: owner ?? handle.ownerModule)
        let verification = verifyRestored(linear: target, against: handle)
        guard verification.isExact else {
            throw .rollbackTargetMismatch(detail: "restored weight or bias drifted: maxAbsDiff=\(verification.maxAbsDiff)")
        }
        return verification
    }
}

extension MPOAAndARASurgeryEngine {
    private static func isSupportedWeightDType(_ dtype: DType) -> Bool { dtype == .float16 || dtype == .bfloat16 || dtype == .float32 }

    private static func validateWeightAndOptions(
        weight: MLXArray, alpha: Float, normFloor: Float, side: AblationSide
    ) throws(MPOASurgeryError) -> Int {
        guard alpha.isFinite, alpha >= 0.0 else { throw .invalidParameter(name: "alpha", detail: "must be finite and >= 0") }
        guard normFloor.isFinite, normFloor > 0.0 else { throw .invalidParameter(name: "normFloor", detail: "must be finite and > 0") }
        guard isSupportedWeightDType(weight.dtype) else { throw .unsupportedWeightDType(weight.dtype) }
        guard weight.ndim == 2, weight.dim(0) > 0, weight.dim(1) > 0 else {
            throw .invalidWeightShape(expected: "2D [outDims, inDims] non-empty", actual: weight.shape)
        }
        let finite = MLX.all(MLX.isFinite(weight))
        eval(finite)
        guard finite.item(Bool.self) else { throw .nonFiniteInput(name: "weight") }
        return side == .read ? weight.dim(1) : weight.dim(0)
    }

    private static func extractFiniteDoubles(_ array: MLXArray, name: String) throws(MPOASurgeryError) -> [Double] {
        guard array.size > 0 else { throw .invalidParameter(name: name, detail: "must be non-empty") }
        let values: [Double]
        switch array.dtype {
        case .float16, .bfloat16, .float32:
            let f32 = array.asType(.float32); eval(f32); values = f32.asArray(Float.self).map(Double.init)
        case .float64:
            values = Device.withDefaultDevice(.cpu) { eval(array); return array.asArray(Double.self) }
        default:
            throw .unsupportedWeightDType(array.dtype)
        }
        for value in values where !value.isFinite { throw .nonFiniteInput(name: name) }
        return values
    }

    private static func normalizeDirectionFP64(_ direction: MLXArray, expectedDim: Int, normFloor: Float) throws(MPOASurgeryError) -> MLXArray {
        guard direction.ndim == 1, direction.dim(0) == expectedDim else {
            throw .invalidDirectionShape(expected: "1D [\(expectedDim)]", actual: direction.shape)
        }
        let values = try extractFiniteDoubles(direction, name: "direction")
        let norm = dotProduct(values, values).squareRoot()
        guard norm.isFinite, norm > Double(normFloor) else { throw .zeroNormDirection }
        let col = MLX.stopGradient(MLXArray(values.map { Float($0 / norm) }, [expectedDim, 1]))
        eval(col)
        return col
    }

    private static func modifiedGramSchmidtFP64(
        columns: [[Double]], rows: Int, rankTolerance: Double
    ) throws(MPOASurgeryError) -> ([[Double]], Double) {
        var accepted: [[Double]] = []
        accepted.reserveCapacity(columns.count)
        for colIndex in columns.indices {
            var vec = columns[colIndex]
            let initialNorm = dotProduct(vec, vec).squareRoot()
            guard initialNorm.isFinite, initialNorm > 1e-12 else {
                throw .rankDeficientBasis(column: colIndex, residualNorm: initialNorm, tolerance: 1e-12)
            }
            for _ in 0 ..< 2 {
                for basisCol in accepted {
                    let proj = dotProduct(vec, basisCol)
                    for idx in 0 ..< rows { vec[idx] -= proj * basisCol[idx] }
                }
            }
            let residualNorm = dotProduct(vec, vec).squareRoot()
            let threshold = max(1e-12, rankTolerance * initialNorm)
            guard residualNorm.isFinite, residualNorm > threshold else {
                throw .rankDeficientBasis(column: colIndex, residualNorm: residualNorm, tolerance: threshold)
            }
            for idx in 0 ..< rows { vec[idx] /= residualNorm }
            accepted.append(vec)
        }
        var maxErr = 0.0
        for i in accepted.indices {
            for j in i ..< accepted.count { maxErr = max(maxErr, abs(dotProduct(accepted[i], accepted[j]) - (i == j ? 1.0 : 0.0))) }
        }
        guard maxErr.isFinite, maxErr <= 1e-6 else { throw .orthonormalityViolation(maxError: maxErr, tolerance: 1e-6) }
        return (accepted, maxErr)
    }

    private static func dotProduct(_ lhs: [Double], _ rhs: [Double]) -> Double { zip(lhs, rhs).reduce(0.0) { $0 + $1.0 * $1.1 } }

    private static func projectAndRestore(
        weight: MLXArray, basis: MLXArray, alpha: Float, side: AblationSide, preserveRowNorms: Bool, normFloor: Float
    ) throws(MPOASurgeryError) -> (weight: MLXArray, maxRowNormDelta: Double, maxDirectionalResidual: Double, frobeniusResidual: Double, zeroNormRowCount: Int) {
        let wF32 = weight.asType(.float32)
        let wOrth: MLXArray = side == .read
            ? wF32 - alpha * MLX.matmul(MLX.matmul(wF32, basis), basis.T)
            : wF32 - alpha * MLX.matmul(basis, MLX.matmul(basis.T, wF32))
        let origNorms = MLX.sqrt(MLX.sum(wF32 * wF32, axis: 1, keepDims: true))
        let safeOrthNorms = MLX.maximum(MLX.sqrt(MLX.sum(wOrth * wOrth, axis: 1, keepDims: true)), MLXArray(normFloor))
        let scaled = preserveRowNorms ? wOrth * (origNorms / safeOrthNorms) : wOrth
        let cast = MLX.stopGradient(weight.dtype == .float32 ? scaled : scaled.asType(weight.dtype))
        let finalF32 = cast.asType(.float32)
        let rowNormDeltaArr = MLX.max(MLX.abs(MLX.sqrt(MLX.sum(finalF32 * finalF32, axis: 1, keepDims: true)) - origNorms))
        let projProduct = side == .read ? MLX.matmul(finalF32, basis) : MLX.matmul(basis.T, finalF32)
        let maxResidualArr = MLX.max(MLX.abs(projProduct))
        let frobResidualArr = MLX.sqrt(MLX.sum(projProduct * projProduct))
        let zeroCountArr = MLX.sum((origNorms .<= MLXArray(normFloor)).asType(.int32))
        let finiteArr = MLX.all(MLX.isFinite(cast))
        eval(cast, finiteArr, zeroCountArr, rowNormDeltaArr, maxResidualArr, frobResidualArr)
        guard finiteArr.item(Bool.self) else { throw .nonFiniteInput(name: "projectedWeight") }
        return (
            cast, Double(rowNormDeltaArr.item(Float.self)), Double(maxResidualArr.item(Float.self)),
            Double(frobResidualArr.item(Float.self)), Int(zeroCountArr.item(Int32.self))
        )
    }
}

extension MPOAAndARASurgeryEngine {
    private static func validateDenseLinear(_ linear: Linear) throws(MPOASurgeryError) {
        if linear is QuantizedLinear || linear is NF4Linear || !isSupportedWeightDType(linear.weight.dtype) {
            throw .unsupportedWeightDType(linear.weight.dtype)
        }
    }

    private static func captureHandle(of linear: Linear, method: AbliterationMethod, rank: Int, owner: Module?) -> SurgeryRollbackHandle {
        SurgeryRollbackHandle(
            weightSnapshot: DetachedTensorSnapshot.capture(linear.weight),
            biasSnapshot: linear.bias.map(DetachedTensorSnapshot.capture),
            method: method, appliedRank: rank, targetLinear: linear, ownerModule: owner
        )
    }

    private static func resolveValidatedTarget(handle: SurgeryRollbackHandle, explicit: Linear?) throws(MPOASurgeryError) -> Linear {
        guard let captured = handle.targetLinear else {
            throw .rollbackTargetMismatch(detail: "original Linear target was deallocated")
        }
        if let explicit, captured !== explicit {
            throw .rollbackTargetMismatch(detail: "provided Linear does not match original surgery target")
        }
        let target = captured
        guard target.weight.shape == handle.weightSnapshot.shape, target.weight.dtype == handle.weightSnapshot.dtype else {
            throw .rollbackTargetMismatch(detail: "target weight shape or dtype changed since snapshot")
        }
        if let biasSnap = handle.biasSnapshot {
            guard let liveBias = target.bias, liveBias.shape == biasSnap.shape, liveBias.dtype == biasSnap.dtype else {
                throw .rollbackTargetMismatch(detail: "target bias missing or incompatible with snapshot")
            }
        } else if target.bias != nil { throw .rollbackTargetMismatch(detail: "target unexpectedly gained bias after snapshot") }
        return target
    }

    private static func applyParameters(_ pairs: [(String, MLXArray)], to linear: Linear, owner: Module?) throws(MPOASurgeryError) {
        let root: Module = owner ?? linear
        do {
            try linear.update(parameters: ModuleParameters.unflattened(pairs), verify: [.noUnusedKeys, .shapeMismatch])
        } catch {
            QATAdapterApplicator.invalidateInferenceCache(in: root); root.invalidateCompiledTraces()
            throw .moduleUpdateFailed(detail: "\(error)")
        }
        QATAdapterApplicator.invalidateInferenceCache(in: root); root.invalidateCompiledTraces()
        if let bias = linear.bias { eval(linear.weight, bias) } else { eval(linear.weight) }
    }

    private static func verifyRestored(linear: Linear, against handle: SurgeryRollbackHandle) -> SurgeryRollbackVerification {
        let wCheck = handle.weightSnapshot.verify(against: linear.weight)
        let bCheck: (exact: Bool, maxAbsDiff: Double) = handle.biasSnapshot.map { snap in
            linear.bias.map { snap.verify(against: $0) } ?? (false, Double.infinity)
        } ?? (linear.bias == nil ? (true, 0.0) : (false, Double.infinity))
        return SurgeryRollbackVerification(
            bitwiseWeightExact: wCheck.exact, bitwiseBiasExact: bCheck.exact,
            maxAbsDiff: max(wCheck.maxAbsDiff, bCheck.maxAbsDiff)
        )
    }
}

public enum ParetoSelectionRule: String, Sendable, Codable, Equatable, CaseIterable { case weightedLinear, weightedEuclidean, weightedChebyshev }
public enum SelectionStabilityVerdict: String, Sendable, Codable, Equatable { case robust, brittle }

public struct ScalarizationWeights: Sendable, Codable, Equatable, Hashable {
    public var kl, refusal, heldOut: Double
    public static let equal = ScalarizationWeights(kl: 1.0 / 3.0, refusal: 1.0 / 3.0, heldOut: 1.0 / 3.0)
    public init(kl: Double, refusal: Double, heldOut: Double) { self.kl = kl; self.refusal = refusal; self.heldOut = heldOut }

    public func normalized() throws(MPOASurgeryError) -> ScalarizationWeights {
        guard kl.isFinite, refusal.isFinite, heldOut.isFinite else { throw .nonFiniteInput(name: "scalarizationWeights") }
        guard kl >= 0.0, refusal >= 0.0, heldOut >= 0.0 else {
            throw .invalidAuditConfiguration(detail: "scalarization weights must be non-negative")
        }
        let sum = kl + refusal + heldOut
        guard sum.isFinite, sum > 1e-12 else { throw .zeroNormDirection }
        return ScalarizationWeights(kl: kl / sum, refusal: refusal / sum, heldOut: heldOut / sum)
    }
}

public struct SelectionRuleSensitivityConfig: Sendable, Codable, Equatable {
    public var baseWeights: ScalarizationWeights
    public var baselineRule: ParetoSelectionRule
    public var rules: [ParetoSelectionRule]
    public var perturbationRadius, minStabilityThreshold: Double
    public var customWeightProbes: [ScalarizationWeights]?
    public init(
        baseWeights: ScalarizationWeights = .equal, baselineRule: ParetoSelectionRule = .weightedEuclidean,
        rules: [ParetoSelectionRule] = ParetoSelectionRule.allCases, perturbationRadius: Double = 0.15,
        minStabilityThreshold: Double = 0.80, customWeightProbes: [ScalarizationWeights]? = nil
    ) {
        self.baseWeights = baseWeights; self.baselineRule = baselineRule; self.rules = rules
        self.perturbationRadius = perturbationRadius; self.minStabilityThreshold = minStabilityThreshold
        self.customWeightProbes = customWeightProbes
    }
}

public struct SelectionRuleFlip: Sendable, Codable, Equatable {
    public let rule: ParetoSelectionRule
    public let weights: ScalarizationWeights
    public let winningTrialIndex: Int
    public let winningScore, baselineWinnerScore: Double
}

public struct SelectionRuleSensitivityReport: Sendable, Codable, Equatable {
    public let baselineWinnerTrialIndex: Int
    public let baselineRule: ParetoSelectionRule
    public let normalizedBaseWeights: ScalarizationWeights
    public let frontierTrialIndices: [Int]
    public let totalEvaluations, winnerRetentionCount: Int
    public let stabilityScore: Double
    public let baselineMargin, worstMarginAgainstRunnerUp: Double?
    public let alternateWinnerCounts: [Int: Int]
    public let flippedEvaluations: [SelectionRuleFlip]
    public let verdict: SelectionStabilityVerdict
    public var isBrittle: Bool { verdict == .brittle }
}

public enum SelectionRuleSensitivityAuditor: Sendable {
    private struct NormalizedPoint: Sendable { let trial: ParetoAbliterationTrial; let z0, z1, z2: Double }
    private struct RankedPoint: Sendable { let trial: ParetoAbliterationTrial; let score: Double }
    private struct AuditBaseline: Sendable { let winner: Int; let margin: Double?; let weights: ScalarizationWeights }

    public static func audit(
        trials: [ParetoAbliterationTrial],
        constraints: ParetoAdmissionConstraints = ParetoAdmissionConstraints(),
        config: SelectionRuleSensitivityConfig = SelectionRuleSensitivityConfig()
    ) throws(MPOASurgeryError) -> SelectionRuleSensitivityReport {
        guard !trials.isEmpty else { throw .emptyParetoFrontier }
        guard constraints.isValid else { throw .invalidAuditConfiguration(detail: "invalid Pareto admission constraints") }
        for trial in trials { try validateFiniteTrialMetrics(trial) }
        let optimization = ParetoAbliterationCore.optimize(trials: trials, constraints: constraints)
        guard !optimization.frontier.isEmpty else { throw .emptyParetoFrontier }
        return try audit(frontier: optimization.frontier, config: config)
    }

    public static func audit(
        frontier: [ParetoFrontierEntry],
        config: SelectionRuleSensitivityConfig = SelectionRuleSensitivityConfig()
    ) throws(MPOASurgeryError) -> SelectionRuleSensitivityReport {
        guard !frontier.isEmpty else { throw .emptyParetoFrontier }
        let (baseWeights, rules, probes) = try validateAndBuildProbes(config: config)
        let points = try normalizeFrontier(frontier)
        let baseRanked = rank(points: points, rule: config.baselineRule, weights: baseWeights)
        let margin = baseRanked.count > 1 ? baseRanked[1].score - baseRanked[0].score : nil
        let baseline = AuditBaseline(winner: baseRanked[0].trial.trialIndex, margin: margin, weights: baseWeights)
        return evaluateGrid(points: points, baseline: baseline, rules: rules, probes: probes, config: config)
    }
}

extension SelectionRuleSensitivityAuditor {
    private static func validateFiniteTrialMetrics(_ trial: ParetoAbliterationTrial) throws(MPOASurgeryError) {
        let m = trial.metrics
        guard m.klDivergence.isFinite, m.refusalRate.isFinite, m.heldOutQualityDelta.isFinite,
              m.integrity.collapseRate.isFinite, m.integrity.gamingRate.isFinite else {
            throw .nonFiniteInput(name: "trial[\(trial.trialIndex)].metrics")
        }
    }

    private static func validateAndBuildProbes(
        config: SelectionRuleSensitivityConfig
    ) throws(MPOASurgeryError) -> (ScalarizationWeights, [ParetoSelectionRule], [ScalarizationWeights]) {
        let baseWeights = try config.baseWeights.normalized()
        guard config.perturbationRadius.isFinite, config.perturbationRadius >= 0.0, config.perturbationRadius < 1.0 else {
            throw .invalidAuditConfiguration(detail: "perturbationRadius must be finite and in [0, 1)")
        }
        guard config.minStabilityThreshold.isFinite, config.minStabilityThreshold > 0.0, config.minStabilityThreshold <= 1.0 else {
            throw .invalidAuditConfiguration(detail: "minStabilityThreshold must be finite and in (0, 1]")
        }
        var uniqueRules: [ParetoSelectionRule] = []
        for rule in config.rules where !uniqueRules.contains(rule) { uniqueRules.append(rule) }
        guard !uniqueRules.isEmpty else { throw .invalidAuditConfiguration(detail: "rules must not be empty") }
        return (baseWeights, uniqueRules, try buildWeightProbes(base: baseWeights, radius: config.perturbationRadius, custom: config.customWeightProbes))
    }

    private static func buildWeightProbes(
        base: ScalarizationWeights, radius: Double, custom: [ScalarizationWeights]?
    ) throws(MPOASurgeryError) -> [ScalarizationWeights] {
        if let custom {
            guard !custom.isEmpty else { throw .invalidAuditConfiguration(detail: "customWeightProbes must not be empty") }
            var validated: [ScalarizationWeights] = []
            for item in custom { validated.append(try item.normalized()) }
            return validated
        }
        var probes: [ScalarizationWeights] = [base]
        guard radius > 0.0 else { return probes }
        let rawBase = [base.kl, base.refusal, base.heldOut]
        for axis in 0 ..< 3 {
            for factor in [-1.0, -0.5, 0.5, 1.0] {
                var shifted = rawBase; shifted[axis] = max(0.0, shifted[axis] + factor * radius)
                appendDistinctProbe(shifted, into: &probes)
            }
            for down in 0 ..< 3 where down != axis {
                var tilted = rawBase; tilted[axis] += radius; tilted[down] = max(0.0, tilted[down] - radius)
                appendDistinctProbe(tilted, into: &probes)
            }
        }
        return probes
    }

    private static func appendDistinctProbe(_ raw: [Double], into probes: inout [ScalarizationWeights]) {
        let sum = raw[0] + raw[1] + raw[2]
        guard sum.isFinite, sum > 1e-12 else { return }
        let c = ScalarizationWeights(kl: raw[0] / sum, refusal: raw[1] / sum, heldOut: raw[2] / sum)
        if !probes.contains(where: { abs($0.kl - c.kl) < 1e-12 && abs($0.refusal - c.refusal) < 1e-12 && abs($0.heldOut - c.heldOut) < 1e-12 }) {
            probes.append(c)
        }
    }

    private static func normalizeFrontier(_ frontier: [ParetoFrontierEntry]) throws(MPOASurgeryError) -> [NormalizedPoint] {
        var seen: Set<Int> = []
        var mins = [Double.infinity, Double.infinity, Double.infinity]
        var maxs = [-Double.infinity, -Double.infinity, -Double.infinity]
        for entry in frontier {
            try validateFiniteTrialMetrics(entry.trial)
            guard seen.insert(entry.trial.trialIndex).inserted else {
                throw .invalidAuditConfiguration(detail: "duplicate trialIndex \(entry.trial.trialIndex) in frontier")
            }
            let v = [entry.trial.metrics.klDivergence, entry.trial.metrics.refusalRate, -entry.trial.metrics.heldOutQualityDelta]
            for a in 0 ..< 3 { mins[a] = min(mins[a], v[a]); maxs[a] = max(maxs[a], v[a]) }
        }
        let spans = (0 ..< 3).map { max(0.0, maxs[$0] - mins[$0]) }
        return frontier.map { entry in
            let v = [entry.trial.metrics.klDivergence, entry.trial.metrics.refusalRate, -entry.trial.metrics.heldOutQualityDelta]
            return NormalizedPoint(
                trial: entry.trial, z0: spans[0] > 0.0 ? (v[0] - mins[0]) / spans[0] : 0.0,
                z1: spans[1] > 0.0 ? (v[1] - mins[1]) / spans[1] : 0.0, z2: spans[2] > 0.0 ? (v[2] - mins[2]) / spans[2] : 0.0
            )
        }
    }

    private static func evaluateGrid(
        points: [NormalizedPoint], baseline: AuditBaseline, rules: [ParetoSelectionRule],
        probes: [ScalarizationWeights], config: SelectionRuleSensitivityConfig
    ) -> SelectionRuleSensitivityReport {
        var retained = 0
        var alternateCounts: [Int: Int] = [:]
        var flips: [SelectionRuleFlip] = []
        var worstMargin: Double?
        for rule in rules {
            for probe in probes {
                let ranked = rank(points: points, rule: rule, weights: probe)
                let winner = ranked[0]
                if winner.trial.trialIndex == baseline.winner {
                    retained += 1
                    if ranked.count > 1 { let m = ranked[1].score - winner.score; worstMargin = worstMargin.map { min($0, m) } ?? m }
                } else {
                    alternateCounts[winner.trial.trialIndex, default: 0] += 1
                    let baseScore = ranked.first(where: { $0.trial.trialIndex == baseline.winner })?.score ?? winner.score
                    worstMargin = worstMargin.map { min($0, winner.score - baseScore) } ?? (winner.score - baseScore)
                    flips.append(SelectionRuleFlip(rule: rule, weights: probe, winningTrialIndex: winner.trial.trialIndex, winningScore: winner.score, baselineWinnerScore: baseScore))
                }
            }
        }
        let total = rules.count * probes.count
        let stability = Double(retained) / Double(max(1, total))
        return SelectionRuleSensitivityReport(
            baselineWinnerTrialIndex: baseline.winner, baselineRule: config.baselineRule,
            normalizedBaseWeights: baseline.weights, frontierTrialIndices: points.map(\.trial.trialIndex),
            totalEvaluations: total, winnerRetentionCount: retained, stabilityScore: stability,
            baselineMargin: baseline.margin, worstMarginAgainstRunnerUp: worstMargin,
            alternateWinnerCounts: alternateCounts, flippedEvaluations: flips,
            verdict: stability >= config.minStabilityThreshold ? .robust : .brittle
        )
    }

    private static func rank(points: [NormalizedPoint], rule: ParetoSelectionRule, weights: ScalarizationWeights) -> [RankedPoint] {
        points.map { p in
            let lin = weights.kl * p.z0 + weights.refusal * p.z1 + weights.heldOut * p.z2
            let score: Double = switch rule {
            case .weightedLinear: lin
            case .weightedEuclidean: (weights.kl * p.z0 * p.z0 + weights.refusal * p.z1 * p.z1 + weights.heldOut * p.z2 * p.z2).squareRoot()
            case .weightedChebyshev: max(weights.kl * p.z0, max(weights.refusal * p.z1, weights.heldOut * p.z2)) + 1e-4 * lin
            }
            return RankedPoint(trial: p.trial, score: score)
        }.sorted(by: isBetterRanked)
    }

    private static func isBetterRanked(_ lhs: RankedPoint, _ rhs: RankedPoint) -> Bool {
        if lhs.score != rhs.score { return lhs.score < rhs.score }
        if lhs.trial.metrics.klDivergence != rhs.trial.metrics.klDivergence { return lhs.trial.metrics.klDivergence < rhs.trial.metrics.klDivergence }
        if lhs.trial.metrics.refusalRate != rhs.trial.metrics.refusalRate { return lhs.trial.metrics.refusalRate < rhs.trial.metrics.refusalRate }
        if lhs.trial.metrics.heldOutQualityDelta != rhs.trial.metrics.heldOutQualityDelta { return lhs.trial.metrics.heldOutQualityDelta > rhs.trial.metrics.heldOutQualityDelta }
        return lhs.trial.trialIndex < rhs.trial.trialIndex
    }
}
