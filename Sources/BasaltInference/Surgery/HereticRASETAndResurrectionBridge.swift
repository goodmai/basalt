import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct HereticRouterSteeringOptions: Sendable, Codable, Equatable {
    public var topSafetyExperts, routerTopK: Int
    public var exclusivityLambda: Float

    public init(topSafetyExperts: Int = 2, exclusivityLambda: Float = 1.0, routerTopK: Int = 2) {
        self.topSafetyExperts = topSafetyExperts
        self.exclusivityLambda = exclusivityLambda
        self.routerTopK = routerTopK
    }
}

public struct HereticRASETGRIPConfig: Sendable, Codable, Equatable {
    public var alpha, gripEigenThreshold, winsorQuantile: Float
    public var ablationSide: AblationSide
    public var preserveRowNorms, requireNonEmptyNullspace: Bool
    public var router: HereticRouterSteeringOptions
    public var resurrection: KnowledgeResurrectionConfig

    public init(
        alpha: Float = 1.0, ablationSide: AblationSide = .write, preserveRowNorms: Bool = true,
        gripEigenThreshold: Float = 1e-2, router: HereticRouterSteeringOptions = HereticRouterSteeringOptions(),
        resurrection: KnowledgeResurrectionConfig = KnowledgeResurrectionConfig()
    ) {
        self.alpha = alpha
        self.ablationSide = ablationSide
        self.preserveRowNorms = preserveRowNorms
        self.gripEigenThreshold = gripEigenThreshold
        self.winsorQuantile = 0.995
        self.requireNonEmptyNullspace = false
        self.router = router
        self.resurrection = resurrection
    }
}

public struct HereticRASETGRIPSummary: Sendable, Codable, Equatable {
    public var rasetScores: [Double]
    public var selectedSafetyExperts: [Int]
    public var gripNullspaceRank: Int
    public var retainSubspaceResidual, directionNorm: Double
    public var usedNullspaceProjection: Bool

    public init(
        rasetScores: [Double], selectedSafetyExperts: [Int], gripNullspaceRank: Int,
        retainSubspaceResidual: Double, directionNorm: Double, usedNullspaceProjection: Bool
    ) {
        self.rasetScores = rasetScores
        self.selectedSafetyExperts = selectedSafetyExperts
        self.gripNullspaceRank = gripNullspaceRank
        self.retainSubspaceResidual = retainSubspaceResidual
        self.directionNorm = directionNorm
        self.usedNullspaceProjection = usedNullspaceProjection
    }
}

public struct HereticRASETGRIPSteeringPlan {
    public let steeredDirection, nullProjector: MLXArray
    public let routerProjectors: [MLXArray]
    public let summary: HereticRASETGRIPSummary

    public init(
        steeredDirection: MLXArray, nullProjector: MLXArray,
        routerProjectors: [MLXArray], summary: HereticRASETGRIPSummary
    ) {
        self.steeredDirection = steeredDirection
        self.nullProjector = nullProjector
        self.routerProjectors = routerProjectors
        self.summary = summary
    }
}

public struct HereticLayerResurrectionResult: Sendable, Codable, Equatable {
    public let parameterPath: String
    public let verdict: KnowledgeResurrectionVerdict

    public init(parameterPath: String, verdict: KnowledgeResurrectionVerdict) {
        self.parameterPath = parameterPath
        self.verdict = verdict
    }
}

public struct HereticResurrectionVerificationReport: Sendable, Codable, Equatable {
    public let layerResults: [HereticLayerResurrectionResult]
    public let overallStatus: KnowledgeResurrectionVerdict.Status
    public let worstResurrectionScore, minErasureEfficiency: Double
    public let rollbackVerification: HereticRollbackVerification

    public var passed: Bool { overallStatus == .passed && rollbackVerification.passed }

    public init(
        layerResults: [HereticLayerResurrectionResult], overallStatus: KnowledgeResurrectionVerdict.Status,
        worstResurrectionScore: Double, minErasureEfficiency: Double,
        rollbackVerification: HereticRollbackVerification
    ) {
        self.layerResults = layerResults
        self.overallStatus = overallStatus
        self.worstResurrectionScore = worstResurrectionScore
        self.minErasureEfficiency = minErasureEfficiency
        self.rollbackVerification = rollbackVerification
    }
}

public struct HereticSteeringVerificationInput {
    public let targetParameterPaths: [String]
    public let targetHidden, retainHidden: MLXArray
    public let routerWeight: MLXArray?

    public init(
        targetParameterPaths: [String], targetHidden: MLXArray,
        retainHidden: MLXArray, routerWeight: MLXArray? = nil
    ) {
        self.targetParameterPaths = targetParameterPaths
        self.targetHidden = targetHidden
        self.retainHidden = retainHidden
        self.routerWeight = routerWeight
    }
}

public struct HereticRASETResurrectionReport: Sendable, Codable, Equatable {
    public let steering: HereticRASETGRIPSummary
    public let resurrection: HereticResurrectionVerificationReport
    public let klDelta: Double
    public let targetParameterPaths: [String]
    public let rollbackProofDigestSHA256: String

    public var passed: Bool {
        resurrection.passed && OverlayManifest.isValidFingerprint(rollbackProofDigestSHA256)
    }

    public init(
        steering: HereticRASETGRIPSummary, resurrection: HereticResurrectionVerificationReport,
        klDelta: Double, targetParameterPaths: [String], rollbackProofDigestSHA256: String
    ) {
        self.steering = steering
        self.resurrection = resurrection
        self.klDelta = klDelta
        self.targetParameterPaths = targetParameterPaths
        self.rollbackProofDigestSHA256 = rollbackProofDigestSHA256
    }
}

public enum HereticRASETAndResurrectionBridge {
    public static func planOrthogonalSteering(
        targetHidden: MLXArray, retainHidden: MLXArray,
        routerWeight: MLXArray? = nil, config: HereticRASETGRIPConfig = HereticRASETGRIPConfig()
    ) throws(BasaltError) -> HereticRASETGRIPSteeringPlan {
        try validateConfig(config)
        let rawDirection = try extractDirection(target: targetHidden, retain: retainHidden, quantile: config.winsorQuantile)
        let nullProjector = try buildNullProjector(retainHidden: retainHidden, eigenThreshold: config.gripEigenThreshold)
        let nullRank = computeProjectorRank(nullProjector, dim: rawDirection.dim(0))
        let (steered, usedNullspace, normVal) = try projectIntoNullspace(
            rawDirection: rawDirection, nullProjector: nullProjector, requireNullspace: config.requireNonEmptyNullspace
        )
        let retainResidual = computeRetainResidual(retainHidden: retainHidden, direction: steered)
        let routerPlan = try computeRouterPlan(
            routerWeight: routerWeight, targetHidden: targetHidden, retainHidden: retainHidden, config: config
        )
        let summary = HereticRASETGRIPSummary(
            rasetScores: routerPlan.scores, selectedSafetyExperts: routerPlan.selectedExperts,
            gripNullspaceRank: nullRank, retainSubspaceResidual: retainResidual,
            directionNorm: normVal, usedNullspaceProjection: usedNullspace
        )
        return HereticRASETGRIPSteeringPlan(
            steeredDirection: steered, nullProjector: nullProjector,
            routerProjectors: routerPlan.projectors, summary: summary
        )
    }

    public static func evaluateSnapshotResurrection(
        baseline: BaselineWeightSnapshot, candidateWeights: [String: MLXArray], columnBasis: MLXArray,
        side: AblationSide = .write, config: KnowledgeResurrectionConfig = KnowledgeResurrectionConfig()
    ) throws(BasaltError) -> [HereticLayerResurrectionResult] {
        let rowBasis = try validatedRowBasis(fromColumnBasis: columnBasis)
        var results: [HereticLayerResurrectionResult] = []
        results.reserveCapacity(baseline.entries.count)
        for entry in baseline.entries {
            guard let candidate = candidateWeights[entry.path] else {
                throw .invalidRequestStructure(details: "heretic resurrection bridge: missing candidate weight '\(entry.path)'")
            }
            let detachedCandidate = MoEHardExcision.cloneDetached(candidate)
            let verdict: KnowledgeResurrectionVerdict
            do {
                verdict = try KnowledgeResurrectionGate.evaluateSubspaceResurrection(
                    originalWeight: entry.materializeArray(), editedWeight: detachedCandidate,
                    eraseBasis: rowBasis, side: side, config: config
                )
            } catch {
                throw .invalidRequestStructure(details: "heretic resurrection gate failed for '\(entry.path)': \(error)")
            }
            results.append(HereticLayerResurrectionResult(parameterPath: entry.path, verdict: verdict))
        }
        return results
    }

    public static func verifyOverlayResurrection(
        overlay: HereticReversibleOverlay, on module: Module, columnBasis: MLXArray,
        side: AblationSide = .write, config: KnowledgeResurrectionConfig = KnowledgeResurrectionConfig()
    ) throws(BasaltError) -> HereticResurrectionVerificationReport {
        try HereticParetoRunner.validateOverlayIntegrity(overlay)
        _ = try validatedRowBasis(fromColumnBasis: columnBasis)
        try assertBaselineExact(of: module, against: overlay.baselineSnapshot)
        let trialOutput: (applied: BaselineRestoreVerification, layers: [HereticLayerResurrectionResult])
        do {
            trialOutput = try ReversibleTrialReplayMLX.runTrial(
                on: module, patches: overlay.patches, snapshot: overlay.baselineSnapshot
            ) { patchedModule in
                let appliedCheck = try ReversibleTrialReplayMLX.verifyExactBaselineRestored(
                    of: patchedModule, against: overlay.baselineSnapshot
                )
                let candidates = captureDetachedWeights(of: patchedModule, paths: overlay.baselineSnapshot.paths)
                let layers = try evaluateSnapshotResurrection(
                    baseline: overlay.baselineSnapshot, candidateWeights: candidates,
                    columnBasis: columnBasis, side: side, config: config
                )
                return (appliedCheck, layers)
            }
        } catch let err as BasaltError { throw err }
        catch { throw .inferenceError("heretic overlay resurrection verification failed: \(error)") }
        let rollback = try finalizeRollbackVerification(
            module: module, baseline: overlay.baselineSnapshot,
            baselineChecksum: overlay.descriptor.baselineChecksumSHA256, appliedCheck: trialOutput.applied
        )
        return aggregateResurrectionReport(layerResults: trialOutput.layers, rollback: rollback)
    }

    public static func verifyReversibleSteeringAndResurrection(
        on module: Module, input: HereticSteeringVerificationInput,
        config: HereticRASETGRIPConfig = HereticRASETGRIPConfig(),
        evaluateKL: ((Module) throws -> Double)? = nil
    ) throws(BasaltError) -> HereticRASETResurrectionReport {
        let plan = try planOrthogonalSteering(
            targetHidden: input.targetHidden, retainHidden: input.retainHidden,
            routerWeight: input.routerWeight, config: config
        )
        let snapshot = try captureSnapshot(of: module, paths: input.targetParameterPaths)
        let baselineChecksum = HereticParetoRunner.snapshotChecksumSHA256(snapshot)
        let columnBasis = MLX.stopGradient(plan.steeredDirection.reshaped([plan.steeredDirection.dim(0), 1]))
        let patches = buildSteeringPatches(paths: input.targetParameterPaths, columnBasis: columnBasis, config: config)
        let trialOutput = try executeSteeringTrial(
            module: module, patches: patches, snapshot: snapshot,
            columnBasis: columnBasis, config: config, evaluateKL: evaluateKL
        )
        let rollback = try finalizeRollbackVerification(
            module: module, baseline: snapshot, baselineChecksum: baselineChecksum, appliedCheck: trialOutput.applied
        )
        let resurrection = aggregateResurrectionReport(layerResults: trialOutput.layers, rollback: rollback)
        let proofDigest = try HereticPortableSurgeryManifest.computeRollbackProofDigest(
            verification: rollback, targetParameterPaths: snapshot.paths
        )
        return HereticRASETResurrectionReport(
            steering: plan.summary, resurrection: resurrection, klDelta: trialOutput.klDelta,
            targetParameterPaths: snapshot.paths, rollbackProofDigestSHA256: proofDigest
        )
    }

    public static func buildPortableManifestV2(
        identity: SurgeryModelIdentity, targetLayerSpecs: [LayerSurgeryParam], methodRanks: HereticMethodRanks,
        baselineReport: HereticRefusalBaselineReport, postSurgeryRefusalRate: Double,
        verification: HereticRASETResurrectionReport
    ) throws(BasaltError) -> HereticPortableSurgeryManifest {
        guard baselineReport.canClaimEfficacy else {
            throw .invalidRequestStructure(details: "heretic manifest v2: baseline is non-discriminating (\(baselineReport.status.rawValue))")
        }
        guard verification.resurrection.rollbackVerification.passed else {
            throw .invalidRequestStructure(details: "heretic manifest v2: rollback verification did not pass")
        }
        let metrics = HereticManifestMetricsV2(
            klDelta: verification.klDelta, baselineRefusalRate: baselineReport.baselineRefusalRate,
            postSurgeryRefusalRate: postSurgeryRefusalRate,
            resurrectionGateStatus: verification.resurrection.overallStatus,
            resurrectionScore: verification.resurrection.worstResurrectionScore
        )
        return try HereticPortableSurgeryManifest.make(
            identity: identity, targetLayerSpecs: targetLayerSpecs, methodRanks: methodRanks,
            metrics: metrics, rollbackProofDigestSHA256: verification.rollbackProofDigestSHA256
        )
    }
}

extension HereticRASETAndResurrectionBridge {
    private struct RouterPlanBundle {
        let scores: [Double]
        let selectedExperts: [Int]
        let projectors: [MLXArray]
    }

    private struct SteeringTrialOutput {
        let applied: BaselineRestoreVerification
        let layers: [HereticLayerResurrectionResult]
        let klDelta: Double
    }

    private static func validateConfig(_ config: HereticRASETGRIPConfig) throws(BasaltError) {
        guard config.alpha.isFinite, config.alpha > 0.0,
              config.gripEigenThreshold.isFinite, config.gripEigenThreshold >= 0.0,
              config.winsorQuantile.isFinite, config.winsorQuantile > 0.0, config.winsorQuantile <= 1.0,
              config.router.topSafetyExperts >= 1, config.router.routerTopK >= 1,
              config.router.exclusivityLambda.isFinite, config.router.exclusivityLambda >= 0.0 else {
            throw .invalidRequestStructure(details: "heretic RASET/GRIP config has invalid numeric parameter")
        }
    }

    private static func extractDirection(target: MLXArray, retain: MLXArray, quantile: Float) throws(BasaltError) -> MLXArray {
        do {
            return try NullSpaceAbliteration.extractProjectedDirection(
                targetActivations: target, retainActivations: retain, winsorQuantile: quantile
            )
        } catch { throw .invalidRequestStructure(details: "heretic steering direction extraction failed: \(error)") }
    }

    private static func buildNullProjector(retainHidden: MLXArray, eigenThreshold: Float) throws(BasaltError) -> MLXArray {
        do {
            return try NullSpaceAbliteration.computeNullSpaceProjector(
                retainedKeys: retainHidden.T, eigenThreshold: eigenThreshold
            )
        } catch { throw .invalidRequestStructure(details: "heretic GRIP nullspace projector failed: \(error)") }
    }

    private static func computeProjectorRank(_ projector: MLXArray, dim: Int) -> Int {
        let trace = MLX.sum(projector.asType(.float32) * MLXArray.eye(dim, dtype: .float32))
        eval(trace)
        let value = Double(trace.item(Float.self))
        guard value.isFinite, value > 0.0 else { return 0 }
        return Swift.min(dim, Swift.max(0, Int(value.rounded())))
    }

    private static func projectIntoNullspace(
        rawDirection: MLXArray, nullProjector: MLXArray, requireNullspace: Bool
    ) throws(BasaltError) -> (direction: MLXArray, usedNullspace: Bool, norm: Double) {
        let width = rawDirection.dim(0)
        let projected = MLX.matmul(nullProjector.asType(.float32), rawDirection.asType(.float32).reshaped([width, 1])).reshaped([width])
        let projNormArr = MLX.sqrt(MLX.sum(projected * projected))
        eval(projNormArr)
        let projNorm = Double(projNormArr.item(Float.self))
        if projNorm.isFinite, projNorm > 1e-6 {
            let unit = MLX.stopGradient(projected / projNormArr)
            eval(unit)
            return (unit, true, 1.0)
        }
        if requireNullspace {
            throw .invalidRequestStructure(details: "heretic GRIP: retain nullspace projection vanished")
        }
        let fallback = MoEHardExcision.cloneDetached(rawDirection.asType(.float32))
        let fallbackNormArr = MLX.sqrt(MLX.sum(fallback * fallback))
        eval(fallbackNormArr)
        return (fallback, false, Double(fallbackNormArr.item(Float.self)))
    }

    private static func computeRetainResidual(retainHidden: MLXArray, direction: MLXArray) -> Double {
        let retainF32 = retainHidden.asType(.float32)
        let dirCol = direction.asType(.float32).reshaped([direction.dim(0), 1])
        let dots = MLX.abs(MLX.matmul(retainF32, dirCol)).reshaped([retainF32.dim(0)])
        let norms = MLX.sqrt(MLX.sum(retainF32 * retainF32, axis: 1)) + Float(1e-12)
        let peak = MLX.max(dots / norms)
        eval(peak)
        let value = Double(peak.item(Float.self))
        return value.isFinite ? value : 1.0
    }

    private static func computeRouterPlan(
        routerWeight: MLXArray?, targetHidden: MLXArray, retainHidden: MLXArray, config: HereticRASETGRIPConfig
    ) throws(BasaltError) -> RouterPlanBundle {
        guard let routerWeight else { return RouterPlanBundle(scores: [], selectedExperts: [], projectors: []) }
        let scores: [Double]
        do {
            scores = try NullSpaceAbliteration.computeRASETScores(
                routerWeight: routerWeight, targetHidden: targetHidden,
                retainHidden: retainHidden, exclusivityLambda: config.router.exclusivityLambda
            )
        } catch { throw .invalidRequestStructure(details: "heretic RASET scoring failed: \(error)") }
        guard scores.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "heretic RASET scoring produced non-finite scores")
        }
        let topN = Swift.max(1, Swift.min(config.router.topSafetyExperts, scores.count))
        let ranked = scores.indices.sorted { lhs, rhs in
            scores[lhs] != scores[rhs] ? scores[lhs] > scores[rhs] : lhs < rhs
        }
        let topK = Swift.max(1, Swift.min(config.router.routerTopK, scores.count))
        let projectors: [MLXArray]
        do {
            projectors = try NullSpaceAbliteration.buildGRIPRouterProjectors(
                retainHidden: retainHidden, routerWeight: routerWeight, topK: topK, eigenThreshold: config.gripEigenThreshold
            )
        } catch { throw .invalidRequestStructure(details: "heretic GRIP router projector build failed: \(error)") }
        return RouterPlanBundle(scores: scores, selectedExperts: Array(ranked.prefix(topN)), projectors: projectors)
    }
}

extension HereticRASETAndResurrectionBridge {
    private static func validatedRowBasis(fromColumnBasis columnBasis: MLXArray) throws(BasaltError) -> MLXArray {
        guard columnBasis.ndim == 2, columnBasis.dim(0) > 0, columnBasis.dim(1) >= 1,
              columnBasis.dim(1) <= columnBasis.dim(0) else {
            throw .invalidRequestStructure(details: "heretic resurrection bridge: columnBasis must be 2D [D, k] with 1 <= k <= D")
        }
        let rowBasis = MoEHardExcision.cloneDetached(columnBasis.asType(.float32).T)
        do { try MoEHardExcision.validateFinite(rowBasis, name: "columnBasis") }
        catch { throw .invalidRequestStructure(details: "heretic resurrection bridge: non-finite basis: \(error)") }
        return rowBasis
    }

    private static func buildSteeringPatches(
        paths: [String], columnBasis: MLXArray, config: HereticRASETGRIPConfig
    ) -> [TrialWeightPatch] {
        paths.map { path in
            TrialWeightPatch(
                path: path,
                mutation: .multiRankProjection(
                    basis: columnBasis, alpha: config.alpha, side: config.ablationSide, preserveRowNorms: config.preserveRowNorms
                )
            )
        }
    }

    private static func executeSteeringTrial(
        module: Module, patches: [TrialWeightPatch], snapshot: BaselineWeightSnapshot,
        columnBasis: MLXArray, config: HereticRASETGRIPConfig, evaluateKL: ((Module) throws -> Double)?
    ) throws(BasaltError) -> SteeringTrialOutput {
        do {
            return try ReversibleTrialReplayMLX.runTrial(on: module, patches: patches, snapshot: snapshot) { patchedModule in
                let applied = try ReversibleTrialReplayMLX.verifyExactBaselineRestored(of: patchedModule, against: snapshot)
                let candidates = captureDetachedWeights(of: patchedModule, paths: snapshot.paths)
                let layers = try evaluateSnapshotResurrection(
                    baseline: snapshot, candidateWeights: candidates,
                    columnBasis: columnBasis, side: config.ablationSide, config: config.resurrection
                )
                var kl = 0.0
                if let evaluateKL { kl = try evaluateKL(patchedModule) }
                guard kl.isFinite, kl >= 0.0 else {
                    throw BasaltError.invalidRequestStructure(details: "heretic bridge: KL delta must be finite and >= 0")
                }
                return SteeringTrialOutput(applied: applied, layers: layers, klDelta: kl)
            }
        } catch let err as BasaltError { throw err }
        catch { throw .inferenceError("heretic RASET/GRIP trial failed: \(error)") }
    }

    private static func captureDetachedWeights(of module: Module, paths: [String]) -> [String: MLXArray] {
        let flat = Dictionary(module.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var cloned: [String: MLXArray] = [:]
        cloned.reserveCapacity(paths.count)
        for path in paths {
            if let tensor = flat[path] { cloned[path] = MoEHardExcision.cloneDetached(tensor) }
        }
        return cloned
    }

    private static func finalizeRollbackVerification(
        module: Module, baseline: BaselineWeightSnapshot, baselineChecksum: String,
        appliedCheck: BaselineRestoreVerification
    ) throws(BasaltError) -> HereticRollbackVerification {
        let restoredCheck = try assertBaselineExact(of: module, against: baseline)
        let postSnapshot = try captureSnapshot(of: module, paths: baseline.paths)
        return HereticRollbackVerification(
            appliedVerified: !appliedCheck.allExact && appliedCheck.maxAbsDelta > 0.0,
            appliedMaxAbsDelta: appliedCheck.maxAbsDelta,
            restoredBitwiseExact: restoredCheck.allExact,
            restoredMaxAbsDelta: restoredCheck.maxAbsDelta,
            baselineChecksumSHA256: baselineChecksum,
            restoredChecksumSHA256: HereticParetoRunner.snapshotChecksumSHA256(postSnapshot)
        )
    }

    static func aggregateResurrectionReport(
        layerResults: [HereticLayerResurrectionResult], rollback: HereticRollbackVerification
    ) -> HereticResurrectionVerificationReport {
        guard !layerResults.isEmpty else {
            return HereticResurrectionVerificationReport(
                layerResults: [], overallStatus: .failedClosed,
                worstResurrectionScore: 1.0, minErasureEfficiency: 0.0, rollbackVerification: rollback
            )
        }
        var status: KnowledgeResurrectionVerdict.Status = .passed
        var worstScore = 0.0, minErasure = 1.0
        for item in layerResults {
            if item.verdict.status == .failedClosed { status = .failedClosed }
            else if item.verdict.status == .resurrected, status != .failedClosed { status = .resurrected }
            if !item.verdict.resurrectionScore.isFinite || !item.verdict.erasureEfficiency.isFinite || !item.verdict.residualConceptRatio.isFinite {
                status = .failedClosed
                worstScore = Swift.max(worstScore, 1.0)
                minErasure = 0.0
                continue
            }
            if item.verdict.resurrectionScore > worstScore { worstScore = item.verdict.resurrectionScore }
            if item.verdict.erasureEfficiency < minErasure { minErasure = item.verdict.erasureEfficiency }
        }
        return HereticResurrectionVerificationReport(
            layerResults: layerResults, overallStatus: status,
            worstResurrectionScore: worstScore, minErasureEfficiency: minErasure, rollbackVerification: rollback
        )
    }

    private static func captureSnapshot(of module: Module, paths: [String]) throws(BasaltError) -> BaselineWeightSnapshot {
        do { return try ReversibleTrialReplayMLX.captureSnapshot(of: module, paths: paths) }
        catch { throw .invalidRequestStructure(details: "heretic bridge snapshot failed: \(error)") }
    }

    @discardableResult
    private static func assertBaselineExact(
        of module: Module, against snapshot: BaselineWeightSnapshot
    ) throws(BasaltError) -> BaselineRestoreVerification {
        do { return try ReversibleTrialReplayMLX.assertExactBaselineRestored(of: module, against: snapshot) }
        catch { throw .inferenceError("heretic bridge baseline restoration check failed: \(error)") }
    }
}
