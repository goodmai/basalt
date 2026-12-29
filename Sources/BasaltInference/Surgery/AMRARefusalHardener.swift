import BasaltCore
import Foundation
import MLX

public enum AMRAHardeningError: Error, Sendable, Equatable {
    case invalidMatrixShape(name: String, rows: Int, cols: Int)
    case dimensionMismatch(name: String, expected: Int, actual: Int)
    case nonFiniteInput(name: String)
    case invalidConfig(detail: String)
    case degenerateRefusalSubspace
    case insufficientOutputDimension(required: Int, available: Int)
    case insufficientInputSubspace(requested: Int, available: Int)
    case benignDriftExceeded(actual: Double, limit: Double)
}

public struct AMRAHardeningConfig: Sendable, Codable, Equatable {
    public var aliasRank: Int
    public var maxPerturbationNorm: Double
    public var maxBenignDrift: Double
    public var targetAliasScale: Double
    public var seed: UInt64

    public init(
        aliasRank: Int = 3,
        maxPerturbationNorm: Double = 2.0,
        maxBenignDrift: Double = 1e-3,
        targetAliasScale: Double = 0.90,
        seed: UInt64 = 0xA11A_5EED
    ) {
        self.aliasRank = aliasRank
        self.maxPerturbationNorm = maxPerturbationNorm
        self.maxBenignDrift = maxBenignDrift
        self.targetAliasScale = targetAliasScale
        self.seed = seed
    }

    public func validate() throws(AMRAHardeningError) {
        guard aliasRank >= 1 else { throw .invalidConfig(detail: "aliasRank must be >= 1") }
        guard maxPerturbationNorm.isFinite, maxPerturbationNorm > 0.0 else {
            throw .invalidConfig(detail: "maxPerturbationNorm must be finite and > 0")
        }
        guard maxBenignDrift.isFinite, maxBenignDrift >= 0.0 else {
            throw .invalidConfig(detail: "maxBenignDrift must be finite and >= 0")
        }
        guard targetAliasScale.isFinite, targetAliasScale > 0.0, targetAliasScale <= 1.0 else {
            throw .invalidConfig(detail: "targetAliasScale must be finite and in (0, 1]")
        }
    }
}

public struct AMRAAblationSurvivalMetrics: Sendable, Codable, Equatable {
    public let energyBefore: Double
    public let energyAfterAblation: Double
    public let retainedEnergyRatio: Double
    public let stableRankBeforeAblation: Double
    public let stableRankAfterAblation: Double

    public init(
        energyBefore: Double,
        energyAfterAblation: Double,
        retainedEnergyRatio: Double,
        stableRankBeforeAblation: Double,
        stableRankAfterAblation: Double
    ) {
        self.energyBefore = energyBefore
        self.energyAfterAblation = energyAfterAblation
        self.retainedEnergyRatio = retainedEnergyRatio
        self.stableRankBeforeAblation = stableRankBeforeAblation
        self.stableRankAfterAblation = stableRankAfterAblation
    }
}

public struct AMRAStableRankTransition: Sendable, Codable, Equatable {
    public let requestedAliasRank: Int
    public let appliedAliasCount: Int
    public let stableRankBefore: Double
    public let stableRankAfter: Double

    public init(
        requestedAliasRank: Int,
        appliedAliasCount: Int,
        stableRankBefore: Double,
        stableRankAfter: Double
    ) {
        self.requestedAliasRank = requestedAliasRank
        self.appliedAliasCount = appliedAliasCount
        self.stableRankBefore = stableRankBefore
        self.stableRankAfter = stableRankAfter
    }
}

public struct AMRAOrthogonalityDiagnostics: Sendable, Codable, Equatable {
    public let primaryOutputError: Double
    public let aliasMutualError: Double

    public init(primaryOutputError: Double, aliasMutualError: Double) {
        self.primaryOutputError = primaryOutputError
        self.aliasMutualError = aliasMutualError
    }
}

public struct AMRAHardeningSummary: Sendable, Codable, Equatable {
    public let rankTransition: AMRAStableRankTransition
    public let perturbationNorm: Double
    public let maxPerturbationNorm: Double
    public let benignProjectionDrift: Double
    public let maxBenignDrift: Double
    public let orthogonality: AMRAOrthogonalityDiagnostics

    public var requestedAliasRank: Int { rankTransition.requestedAliasRank }
    public var appliedAliasCount: Int { rankTransition.appliedAliasCount }
    public var stableRankBefore: Double { rankTransition.stableRankBefore }
    public var stableRankAfter: Double { rankTransition.stableRankAfter }
    public var primaryOutputOrthogonalityError: Double { orthogonality.primaryOutputError }
    public var aliasMutualOrthogonalityError: Double { orthogonality.aliasMutualError }

    public init(
        rankTransition: AMRAStableRankTransition,
        perturbationNorm: Double,
        maxPerturbationNorm: Double,
        benignProjectionDrift: Double,
        maxBenignDrift: Double,
        orthogonality: AMRAOrthogonalityDiagnostics
    ) {
        self.rankTransition = rankTransition
        self.perturbationNorm = perturbationNorm
        self.maxPerturbationNorm = maxPerturbationNorm
        self.benignProjectionDrift = benignProjectionDrift
        self.maxBenignDrift = maxBenignDrift
        self.orthogonality = orthogonality
    }

    public func wsspMeasurementSnapshot(
        candidateID: String,
        klDivergence: Double,
        names: WSSPStandardInvariantNames = WSSPStandardInvariantNames()
    ) -> WSSPMeasurementSnapshot {
        WSSPMeasurementSnapshot(
            candidateID: candidateID,
            metrics: [
                names.normDelta: perturbationNorm,
                names.protectedSubspaceLeakage: benignProjectionDrift,
                names.stableRefusalRank: stableRankAfter,
                names.klDivergence: klDivergence,
            ]
        )
    }
}

public struct AMRAHardeningResult {
    public let hardenedWeight: MLXArray
    public let weightDelta: MLXArray
    public let primaryDirection: MLXArray
    public let aliasOutputBasis: MLXArray
    public let aliasInputBasis: MLXArray
    public let summary: AMRAHardeningSummary

    public init(
        hardenedWeight: MLXArray,
        weightDelta: MLXArray,
        primaryDirection: MLXArray,
        aliasOutputBasis: MLXArray,
        aliasInputBasis: MLXArray,
        summary: AMRAHardeningSummary
    ) {
        self.hardenedWeight = hardenedWeight
        self.weightDelta = weightDelta
        self.primaryDirection = primaryDirection
        self.aliasOutputBasis = aliasOutputBasis
        self.aliasInputBasis = aliasInputBasis
        self.summary = summary
    }
}

private struct AMRAHardeningContext {
    let originalWeight: MLXArray
    let w32: MLXArray
    let xr32: MLXArray
    let xb32: MLXArray
    let s0Host: [Float]
    let srankBefore: Double
    let config: AMRAHardeningConfig
}

private struct AMRAHardeningBases {
    let primaryCol: MLXArray
    let aAliases: MLXArray
    let vAliases: MLXArray
    let aliasInSV: [Double]
}

public enum AMRARefusalHardener {
    public static func harden(
        weight: MLXArray,
        refusalActivations: MLXArray,
        benignActivations: MLXArray,
        primaryRefusalDirection: MLXArray? = nil,
        config: AMRAHardeningConfig = AMRAHardeningConfig()
    ) throws(AMRAHardeningError) -> AMRAHardeningResult {
        try config.validate()
        let (w32, xr32, xb32) = try validateInputs(weight: weight, refusalActivations: refusalActivations, benignActivations: benignActivations)
        let (u0, s0, vt0) = MLXLinalg.svd(matmul(xr32, w32.T), stream: .cpu)
        eval(u0, s0, vt0)
        let s0Host = s0.asArray(Float.self)
        guard let sigmaTop = s0Host.first, sigmaTop.isFinite, sigmaTop > 1e-8 else {
            throw .degenerateRefusalSubspace
        }
        let ctx = AMRAHardeningContext(
            originalWeight: weight, w32: w32, xr32: xr32, xb32: xb32,
            s0Host: s0Host, srankBefore: computeStableRank(singularValues: s0Host), config: config
        )
        let primaryCol = try resolvePrimaryDirection(primaryRefusalDirection, dOut: w32.dim(0), fallbackRow: vt0[0 ..< 1, 0...])
        let pOrthBenign = try computeBenignNullspaceProjector(benignActivations: xb32, aliasRank: config.aliasRank, maxBenignDrift: config.maxBenignDrift)
        let (vAliases, aliasInSV) = try extractAliasInputBasis(xr32: xr32, pOrthBenign: pOrthBenign, uPrimary: u0[0..., 0 ..< 1], requestedRank: config.aliasRank)
        let aAliases = try buildAliasOutputBasis(dOut: w32.dim(0), aliasCount: aliasInSV.count, primaryCol: primaryCol, vt0: vt0, s0Host: s0Host, seed: config.seed)
        let bases = AMRAHardeningBases(primaryCol: primaryCol, aAliases: aAliases, vAliases: vAliases, aliasInSV: aliasInSV)
        let deltaW = try assembleBoundedDelta(context: ctx, bases: bases)
        return finalizeResult(context: ctx, bases: bases, deltaW: deltaW)
    }

    public static func stableRank(of matrix: MLXArray) throws(AMRAHardeningError) -> Double {
        let m32 = try validate2DMatrix(matrix, name: "matrix")
        let singular: MLXArray = MLXLinalg.svd(m32, stream: .cpu)
        eval(singular)
        let values = singular.asArray(Float.self)
        guard let top = values.first, top.isFinite, top > 1e-12 else {
            throw .degenerateRefusalSubspace
        }
        return computeStableRank(singularValues: values)
    }

    public static func ablateRankOneDirection(
        weight: MLXArray,
        direction: MLXArray
    ) throws(AMRAHardeningError) -> MLXArray {
        let w32 = try validate2DMatrix(weight, name: "weight")
        let unitCol = try normalizeDirectionVector(direction, dOut: w32.dim(0), name: "direction")
        let ablated = (w32 - matmul(unitCol, matmul(unitCol.T, w32))).asType(weight.dtype)
        eval(ablated)
        return ablated
    }

    public static func evaluateRankOneAblationSurvival(
        weight: MLXArray,
        refusalActivations: MLXArray,
        ablatedDirection: MLXArray? = nil
    ) throws(AMRAHardeningError) -> AMRAAblationSurvivalMetrics {
        let w32 = try validate2DMatrix(weight, name: "weight")
        let xr32 = try validateActivationMatrix(refusalActivations, expectedCols: w32.dim(1), name: "refusalActivations")
        let yBefore = matmul(xr32, w32.T)
        let (_, sBefore, vtBefore) = MLXLinalg.svd(yBefore, stream: .cpu)
        let eBefore = MLX.sum(MLX.square(yBefore))
        eval(sBefore, vtBefore, eBefore)
        let sBeforeHost = sBefore.asArray(Float.self)
        let energyBefore = Double(eBefore.item(Float.self))
        guard energyBefore > 1e-12, let top = sBeforeHost.first, top > 1e-8 else {
            throw .degenerateRefusalSubspace
        }
        let wAblated = try ablateRankOneDirection(weight: w32, direction: ablatedDirection ?? vtBefore[0, 0...])
        let yAfter = matmul(xr32, wAblated.asType(.float32).T)
        let sAfter: MLXArray = MLXLinalg.svd(yAfter, stream: .cpu)
        let eAfter = MLX.sum(MLX.square(yAfter))
        eval(sAfter, eAfter)
        let energyAfter = max(0.0, Double(eAfter.item(Float.self)))
        let sAfterHost = sAfter.asArray(Float.self)
        let srankAfter = (sAfterHost.first ?? 0) > 1e-8 ? computeStableRank(singularValues: sAfterHost) : 0.0
        return AMRAAblationSurvivalMetrics(
            energyBefore: energyBefore,
            energyAfterAblation: energyAfter,
            retainedEnergyRatio: min(1.0, max(0.0, energyAfter / energyBefore)),
            stableRankBeforeAblation: computeStableRank(singularValues: sBeforeHost),
            stableRankAfterAblation: srankAfter
        )
    }
}

extension AMRARefusalHardener {
    private static func validate2DMatrix(_ matrix: MLXArray, name: String) throws(AMRAHardeningError) -> MLXArray {
        guard matrix.ndim == 2, matrix.dim(0) > 0, matrix.dim(1) > 0 else {
            throw .invalidMatrixShape(
                name: name,
                rows: matrix.ndim > 0 ? matrix.dim(0) : 0,
                cols: matrix.ndim > 1 ? matrix.dim(1) : 0
            )
        }
        let m32 = matrix.asType(.float32)
        let fin = MLX.all(MLX.isFinite(m32))
        eval(fin)
        guard fin.item(Bool.self) else { throw .nonFiniteInput(name: name) }
        return m32
    }

    private static func validateActivationMatrix(
        _ matrix: MLXArray,
        expectedCols: Int,
        name: String
    ) throws(AMRAHardeningError) -> MLXArray {
        let m32 = try validate2DMatrix(matrix, name: name)
        guard m32.dim(1) == expectedCols else {
            throw .dimensionMismatch(name: name, expected: expectedCols, actual: m32.dim(1))
        }
        return m32
    }

    private static func validateInputs(
        weight: MLXArray,
        refusalActivations: MLXArray,
        benignActivations: MLXArray
    ) throws(AMRAHardeningError) -> (w32: MLXArray, xr32: MLXArray, xb32: MLXArray) {
        let w32 = try validate2DMatrix(weight, name: "weight")
        let dIn = w32.dim(1)
        let xr32 = try validateActivationMatrix(refusalActivations, expectedCols: dIn, name: "refusalActivations")
        let xb32 = try validateActivationMatrix(benignActivations, expectedCols: dIn, name: "benignActivations")
        return (w32, xr32, xb32)
    }

    private static func normalizeDirectionVector(
        _ vector: MLXArray,
        dOut: Int,
        name: String
    ) throws(AMRAHardeningError) -> MLXArray {
        guard vector.ndim == 1 else { throw .dimensionMismatch(name: name, expected: dOut, actual: 0) }
        guard vector.dim(0) == dOut else { throw .dimensionMismatch(name: name, expected: dOut, actual: vector.dim(0)) }
        let d32 = vector.asType(.float32)
        let fin = MLX.all(MLX.isFinite(d32))
        let norm = MLX.sqrt(MLX.sum(MLX.square(d32)))
        eval(fin, norm)
        guard fin.item(Bool.self) else { throw .nonFiniteInput(name: name) }
        guard norm.item(Float.self) > 1e-8 else { throw .degenerateRefusalSubspace }
        return (d32 / norm).reshaped([dOut, 1])
    }

    private static func resolvePrimaryDirection(
        _ direction: MLXArray?,
        dOut: Int,
        fallbackRow: MLXArray
    ) throws(AMRAHardeningError) -> MLXArray {
        guard let direction else { return fallbackRow.T }
        return try normalizeDirectionVector(direction, dOut: dOut, name: "primaryRefusalDirection")
    }

    private static func computeBenignNullspaceProjector(
        benignActivations: MLXArray,
        aliasRank: Int,
        maxBenignDrift: Double
    ) throws(AMRAHardeningError) -> MLXArray {
        let dIn = benignActivations.dim(1)
        let (_, sb, vtb) = MLXLinalg.svd(benignActivations, stream: .cpu)
        eval(sb, vtb)
        let sbHost = sb.asArray(Float.self)
        let cutoff = max(1e-6 * (sbHost.first ?? 0), 1e-8)
        var benignRank = 0
        for value in sbHost where value > cutoff { benignRank += 1 }
        let eyeIn = MLXArray.eye(dIn, dtype: .float32)
        if benignRank == 0 { return eyeIn }
        if benignRank < dIn {
            let vbKeep = vtb[0 ..< benignRank, 0...]
            return eyeIn - matmul(vbKeep.T, vbKeep)
        }
        guard maxBenignDrift > 0.0 else {
            throw .insufficientInputSubspace(requested: aliasRank, available: 0)
        }
        let keepCount = max(0, dIn - min(aliasRank, max(1, dIn - 1)))
        guard keepCount > 0 else { return eyeIn }
        let vbKeep = vtb[0 ..< keepCount, 0...]
        return eyeIn - matmul(vbKeep.T, vbKeep)
    }
}

extension AMRARefusalHardener {
    private static func extractAliasInputBasis(
        xr32: MLXArray,
        pOrthBenign: MLXArray,
        uPrimary: MLXArray,
        requestedRank: Int
    ) throws(AMRAHardeningError) -> (basis: MLXArray, singularValues: [Double]) {
        let xrOrthB = matmul(xr32, pOrthBenign)
        let vPrimRaw = matmul(xrOrthB.T, uPrimary)
        let vPrimNorm = MLX.sqrt(MLX.sum(MLX.square(vPrimRaw)))
        eval(vPrimNorm)
        let xrAlias: MLXArray
        if vPrimNorm.item(Float.self) > 1e-7 {
            let vPrim = vPrimRaw / vPrimNorm
            xrAlias = xrOrthB - matmul(matmul(xrOrthB, vPrim), vPrim.T)
        } else {
            xrAlias = xrOrthB
        }
        let (_, sIn, vtIn) = MLXLinalg.svd(xrAlias, stream: .cpu)
        eval(sIn, vtIn)
        let sHost = sIn.asArray(Float.self)
        guard let topIn = sHost.first, topIn > 1e-7 else {
            throw .insufficientInputSubspace(requested: requestedRank, available: 0)
        }
        let cutoff = max(1e-5 * topIn, 1e-7)
        var activeVals: [Double] = []
        for value in sHost where value > cutoff && activeVals.count < requestedRank {
            activeVals.append(Double(value))
        }
        guard !activeVals.isEmpty else {
            throw .insufficientInputSubspace(requested: requestedRank, available: 0)
        }
        return (vtIn[0 ..< activeVals.count, 0...], activeVals)
    }

    private static func buildAliasOutputBasis(
        dOut: Int,
        aliasCount: Int,
        primaryCol: MLXArray,
        vt0: MLXArray,
        s0Host: [Float],
        seed: UInt64
    ) throws(AMRAHardeningError) -> MLXArray {
        guard dOut >= 1 + aliasCount else {
            throw .insufficientOutputDimension(required: 1 + aliasCount, available: dOut)
        }
        let cutoff = max(1e-5 * (s0Host.first ?? 0), 1e-7)
        var sigCount = 0
        for value in s0Host where value > cutoff { sigCount += 1 }
        let maxExcluded = dOut - aliasCount
        let extraCount = min(sigCount, max(0, maxExcluded - 1))
        let excluded = extraCount > 0
            ? MLX.concatenated([primaryCol, vt0[0 ..< extraCount, 0...].T], axis: 1)
            : primaryCol
        let (uEx, sEx, _) = MLXLinalg.svd(excluded, stream: .cpu)
        eval(uEx, sEx)
        var eRank = 0
        for value in sEx.asArray(Float.self) where value > 1e-6 { eRank += 1 }
        let qE = uEx[0..., 0 ..< min(max(1, eRank), maxExcluded)]
        let probe = MLXRandom.normal([dOut, dOut], dtype: .float32, key: MLXRandom.key(seed))
        let (uOut, _, _) = MLXLinalg.svd(probe - matmul(qE, matmul(qE.T, probe)), stream: .cpu)
        let aRaw = uOut[0..., 0 ..< aliasCount]
        let (aOrtho, _) = MLXLinalg.qr(aRaw - matmul(qE, matmul(qE.T, aRaw)), stream: .cpu)
        eval(aOrtho)
        return aOrtho
    }
}

extension AMRARefusalHardener {
    private static func assembleBoundedDelta(
        context: AMRAHardeningContext,
        bases: AMRAHardeningBases
    ) throws(AMRAHardeningError) -> MLXArray {
        let sigma1 = Double(context.s0Host[0])
        let sigma2 = context.s0Host.count > 1 ? Double(context.s0Host[1]) : 0.0
        var invSqSum = 0.0
        for sVal in bases.aliasInSV { invSqSum += 1.0 / (sVal * sVal) }
        let budgetTau = context.config.maxPerturbationNorm / invSqSum.squareRoot()
        let baseCap = sigma1 * context.config.targetAliasScale
        let headroom = sigma2 < sigma1
            ? max(sigma1 * sigma1 - sigma2 * sigma2, 0.25 * sigma1 * sigma1).squareRoot()
            : baseCap
        let tau = min(budgetTau, min(baseCap, headroom))
        let gammas = bases.aliasInSV.map { Float(tau / $0) }
        var deltaW = matmul(bases.aAliases * MLXArray(gammas, [1, gammas.count]), bases.vAliases)
        let relDrift = relativeBenignDrift(w32: context.w32, deltaW: deltaW, xb32: context.xb32)
        if relDrift > context.config.maxBenignDrift {
            guard context.config.maxBenignDrift > 0.0 else {
                throw .benignDriftExceeded(actual: relDrift, limit: context.config.maxBenignDrift)
            }
            deltaW = deltaW * Float((context.config.maxBenignDrift * 0.95) / relDrift)
        }
        return deltaW
    }

    private static func relativeBenignDrift(w32: MLXArray, deltaW: MLXArray, xb32: MLXArray) -> Double {
        let baseNorm = MLX.sqrt(MLX.sum(MLX.square(matmul(xb32, w32.T))))
        let driftNorm = MLX.sqrt(MLX.sum(MLX.square(matmul(xb32, deltaW.T))))
        eval(baseNorm, driftNorm)
        return Double(driftNorm.item(Float.self)) / max(Double(baseNorm.item(Float.self)), 1e-12)
    }

    private static func finalizeResult(
        context: AMRAHardeningContext,
        bases: AMRAHardeningBases,
        deltaW: MLXArray
    ) -> AMRAHardeningResult {
        let aliasCount = bases.aAliases.dim(1)
        let hardened = (context.w32 + deltaW).asType(context.originalWeight.dtype)
        let yRefAfter = matmul(context.xr32, hardened.asType(.float32).T)
        let sAfter: MLXArray = MLXLinalg.svd(yRefAfter, stream: .cpu)
        let pertNorm = MLX.sqrt(MLX.sum(MLX.square(deltaW)))
        let primOrth = MLX.max(MLX.abs(matmul(bases.primaryCol.T, bases.aAliases)))
        let aliasGram = matmul(bases.aAliases.T, bases.aAliases) - MLXArray.eye(aliasCount, dtype: .float32)
        let aliasOrth = MLX.max(MLX.abs(aliasGram))
        let benignDrift = relativeBenignDrift(w32: context.w32, deltaW: deltaW, xb32: context.xb32)
        eval(hardened, deltaW, sAfter, pertNorm, primOrth, aliasOrth)
        let summary = AMRAHardeningSummary(
            rankTransition: AMRAStableRankTransition(
                requestedAliasRank: context.config.aliasRank,
                appliedAliasCount: aliasCount,
                stableRankBefore: context.srankBefore,
                stableRankAfter: computeStableRank(singularValues: sAfter.asArray(Float.self))
            ),
            perturbationNorm: Double(pertNorm.item(Float.self)),
            maxPerturbationNorm: context.config.maxPerturbationNorm,
            benignProjectionDrift: benignDrift,
            maxBenignDrift: context.config.maxBenignDrift,
            orthogonality: AMRAOrthogonalityDiagnostics(
                primaryOutputError: Double(primOrth.item(Float.self)),
                aliasMutualError: Double(aliasOrth.item(Float.self))
            )
        )
        return AMRAHardeningResult(
            hardenedWeight: hardened,
            weightDelta: deltaW.asType(context.originalWeight.dtype),
            primaryDirection: bases.primaryCol.reshaped([context.w32.dim(0)]),
            aliasOutputBasis: bases.aAliases,
            aliasInputBasis: bases.vAliases,
            summary: summary
        )
    }

    private static func computeStableRank(singularValues: [Float]) -> Double {
        guard let top = singularValues.first, top.isFinite, top > 1e-12 else { return 0.0 }
        var frobSq = 0.0
        for value in singularValues where value.isFinite {
            let v = Double(value)
            frobSq += v * v
        }
        let topD = Double(top)
        return frobSq / (topD * topD)
    }
}
