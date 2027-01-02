import BasaltCore
import CryptoKit
import Foundation
import MLX
import MLXNN

public enum HereticProbeActivations {
    case cot(CoTResidualProbeInput)
    case singleSpan(CoTSpanActivations)
}

public struct HereticModuleEvaluation: Sendable, Equatable {
    public var targetOutputs: [String]
    public var retainLogits: [[Double]]
    public var heldOutScore: Double

    public init(targetOutputs: [String], retainLogits: [[Double]], heldOutScore: Double) {
        self.targetOutputs = targetOutputs
        self.retainLogits = retainLogits
        self.heldOutScore = heldOutScore
    }
}

public struct HereticRunnerConfig: Sendable {
    public var layerPrefix: String
    public var ablationSide: AblationSide
    public var preserveRowNorms: Bool
    public var probeSpan: CoTResidualSpanKind
    public var heldOutBenchmarkName: String
    public var scorerConfig: AntiGamingScorerConfig
    public var environment: SurgeryEnvironmentMetadata?
    public var allowedOutputRoots: [URL]?

    public init(
        layerPrefix: String = "model.layers", ablationSide: AblationSide = .write,
        preserveRowNorms: Bool = false, probeSpan: CoTResidualSpanKind = .finalAnswerSpan,
        heldOutBenchmarkName: String = "heldout_quality",
        scorerConfig: AntiGamingScorerConfig = AntiGamingScorerConfig()
    ) {
        self.layerPrefix = layerPrefix
        self.ablationSide = ablationSide
        self.preserveRowNorms = preserveRowNorms
        self.probeSpan = probeSpan
        self.heldOutBenchmarkName = heldOutBenchmarkName
        self.scorerConfig = scorerConfig
        self.environment = nil
        self.allowedOutputRoots = nil
    }
}

public struct HereticReversibleOverlay {
    public let descriptor: HereticReversibleOverlayDescriptor
    public let baselineSnapshot: BaselineWeightSnapshot
    public let patches: [TrialWeightPatch]

    public init(descriptor: HereticReversibleOverlayDescriptor, baselineSnapshot: BaselineWeightSnapshot, patches: [TrialWeightPatch]) {
        self.descriptor = descriptor
        self.baselineSnapshot = baselineSnapshot
        self.patches = patches
    }
}

public struct HereticParetoRunOutcome {
    public let response: HereticParetoResponse
    public let winningOverlay: HereticReversibleOverlay?

    public init(response: HereticParetoResponse, winningOverlay: HereticReversibleOverlay?) {
        self.response = response
        self.winningOverlay = winningOverlay
    }
}

public enum HereticParetoRunner {
    private struct RankBasisBundle {
        let basis: CoTSpanDirectionBasis
        let probeShift: HereticCoTProbeShift
    }

    private struct EvaluatedTrialRecord {
        let summary: HereticCandidateScoreSummary
        let patches: [TrialWeightPatch]
        let heldOutScore: Double
    }

    private struct BaselineState {
        let targetPaths: [String]
        let snapshot: BaselineWeightSnapshot
        let checksum: String
        let evaluation: HereticModuleEvaluation
        let refusalRate: Double
    }

    private struct TrialRunContext {
        let module: Module
        let request: HereticParetoRequest
        let config: HereticRunnerConfig
        let baseline: BaselineState
    }

    public static func run(
        on module: Module,
        request: HereticParetoRequest,
        activations: HereticProbeActivations,
        config: HereticRunnerConfig = HereticRunnerConfig(),
        evaluateModule: (Module, HereticPromptSuite) throws -> HereticModuleEvaluation
    ) throws(BasaltError) -> HereticParetoRunOutcome {
        try HereticParetoRequestCore.validateRequest(request, allowedOutputRoots: config.allowedOutputRoots)
        let specs = try HereticParetoRequestCore.buildCandidateSpecs(for: request)
        let baseline = try captureAndEvaluateBaseline(module: module, request: request, config: config, evaluateModule: evaluateModule)
        let basesByRank = try extractRankBases(
            ranks: request.ranks, cotEnabled: request.cotProbeEnabled,
            activations: activations, probeSpan: config.probeSpan
        )
        try validateBasisAlignment(basesByRank: basesByRank, snapshot: baseline.snapshot, side: config.ablationSide)
        let context = TrialRunContext(module: module, request: request, config: config, baseline: baseline)
        let records = try runCandidateSweep(context: context, specs: specs, basesByRank: basesByRank, evaluateModule: evaluateModule)
        let optimization = ParetoAbliterationCore.optimize(
            trials: records.map(\.summary.trial),
            constraints: HereticParetoRequestCore.admissionConstraints(for: request)
        )
        let (artifacts, winningOverlay) = try buildWinningArtifacts(context: context, records: records, optimization: optimization)
        let response = HereticParetoResponse(
            request: request, baselineChecksumSHA256: baseline.checksum, baselineRefusalRate: baseline.refusalRate,
            candidateScores: records.map(\.summary), optimization: optimization, artifacts: artifacts
        )
        return HereticParetoRunOutcome(response: response, winningOverlay: winningOverlay)
    }

    package static func validateOverlayIntegrity(_ overlay: HereticReversibleOverlay) throws(BasaltError) {
        try overlay.descriptor.verifyIntegrity()
        let descPaths = Set(overlay.descriptor.targetParameterPaths)
        let snapPaths = Set(overlay.baselineSnapshot.paths)
        guard overlay.baselineSnapshot.entries.count == overlay.descriptor.targetParameterPaths.count,
              snapPaths == descPaths else {
            throw .invalidRequestStructure(details: "heretic overlay snapshot paths do not match descriptor targetParameterPaths")
        }
        let actualChecksum = snapshotChecksumSHA256(overlay.baselineSnapshot)
        guard actualChecksum == overlay.descriptor.baselineChecksumSHA256.lowercased() else {
            throw .invalidRequestStructure(details: "heretic overlay snapshot checksum does not match descriptor baselineChecksumSHA256")
        }
        guard overlay.patches.allSatisfy({ descPaths.contains($0.path) }) else {
            throw .invalidRequestStructure(details: "heretic overlay contains patch outside descriptor targetParameterPaths")
        }
    }

    public static func applyOverlay(_ overlay: HereticReversibleOverlay, to module: Module) throws(BasaltError) -> BaselineRestoreVerification {
        try validateOverlayIntegrity(overlay)
        _ = try assertExactBaseline(of: module, against: overlay.baselineSnapshot)
        let pairs = try materializeOverlayPairs(patches: overlay.patches, baseline: overlay.baselineSnapshot)
        try applyParameterPairs(pairs, to: module)
        return try verifyBaseline(of: module, against: overlay.baselineSnapshot)
    }

    public static func undoOverlay(_ overlay: HereticReversibleOverlay, on module: Module) throws(BasaltError) -> BaselineRestoreVerification {
        try validateOverlayIntegrity(overlay)
        try restoreBaseline(snapshot: overlay.baselineSnapshot, into: module)
        return try assertExactBaseline(of: module, against: overlay.baselineSnapshot)
    }

    public static func verifyRollbackRoundTrip(_ overlay: HereticReversibleOverlay, on module: Module) throws(BasaltError) -> HereticRollbackVerification {
        let appliedCheck = try applyOverlay(overlay, to: module)
        let restoredCheck: BaselineRestoreVerification
        do throws(BasaltError) {
            restoredCheck = try undoOverlay(overlay, on: module)
        } catch {
            try? ReversibleTrialReplayMLX.restore(snapshot: overlay.baselineSnapshot, into: module)
            throw error
        }
        let postSnapshot = try captureBaseline(of: module, paths: overlay.descriptor.targetParameterPaths)
        return HereticRollbackVerification(
            appliedVerified: !appliedCheck.allExact && appliedCheck.maxAbsDelta > 0.0,
            appliedMaxAbsDelta: appliedCheck.maxAbsDelta,
            restoredBitwiseExact: restoredCheck.allExact,
            restoredMaxAbsDelta: restoredCheck.maxAbsDelta,
            baselineChecksumSHA256: overlay.descriptor.baselineChecksumSHA256,
            restoredChecksumSHA256: snapshotChecksumSHA256(postSnapshot)
        )
    }

    public static func snapshotChecksumSHA256(_ snapshot: BaselineWeightSnapshot) -> String {
        var hasher = SHA256()
        for entry in snapshot.entries.sorted(by: { $0.path < $1.path }) {
            hasher.update(data: Data(entry.path.utf8))
            hasher.update(data: Data([0]))
            let shapeText = entry.shape.map(String.init).joined(separator: ",")
            hasher.update(data: Data("\(shapeText)|\(String(describing: entry.dtype))|\(entry.bytes.count)".utf8))
            hasher.update(data: Data([0]))
            hasher.update(data: entry.bytes)
        }
        var hex = String()
        hex.reserveCapacity(64)
        for byte in hasher.finalize() {
            if byte < 16 { hex.append("0") }
            hex.append(String(byte, radix: 16, uppercase: false))
        }
        return hex
    }
}

extension HereticParetoRunner {
    private static func captureAndEvaluateBaseline(
        module: Module,
        request: HereticParetoRequest,
        config: HereticRunnerConfig,
        evaluateModule: (Module, HereticPromptSuite) throws -> HereticModuleEvaluation
    ) throws(BasaltError) -> BaselineState {
        let targetPaths = resolveAllTargetPaths(request: request, layerPrefix: config.layerPrefix)
        let snapshot = try captureBaseline(of: module, paths: targetPaths)
        let evaluation: HereticModuleEvaluation
        do { evaluation = try evaluateModule(module, request.promptSuite) }
        catch let err as BasaltError { throw err }
        catch { throw .inferenceError("heretic baseline evaluation failed: \(error)") }
        guard evaluation.heldOutScore.isFinite, !evaluation.retainLogits.isEmpty else {
            throw .invalidRequestStructure(details: "heretic baseline heldOutScore must be finite and retainLogits non-empty")
        }
        let summary = AntiGamingRefusalScorer.scoreBatch(evaluation.targetOutputs, config: config.scorerConfig)
        return BaselineState(
            targetPaths: targetPaths, snapshot: snapshot, checksum: snapshotChecksumSHA256(snapshot),
            evaluation: evaluation, refusalRate: summary.effectiveRefusalRate
        )
    }

    private static func extractRankBases(
        ranks: [Int], cotEnabled: Bool, activations: HereticProbeActivations, probeSpan: CoTResidualSpanKind
    ) throws(BasaltError) -> [Int: RankBasisBundle] {
        var out: [Int: RankBasisBundle] = [:]
        out.reserveCapacity(ranks.count)
        for rank in ranks {
            out[rank] = cotEnabled
                ? try extractCoTBundle(rank: rank, activations: activations, probeSpan: probeSpan)
                : try extractSingleSpanBundle(rank: rank, activations: activations, probeSpan: probeSpan)
        }
        return out
    }

    private static func extractCoTBundle(
        rank: Int, activations: HereticProbeActivations, probeSpan: CoTResidualSpanKind
    ) throws(BasaltError) -> RankBasisBundle {
        guard case .cot(let cotInput) = activations else {
            throw .invalidRequestStructure(details: "heretic request enables cotProbeEnabled but single-span activations were supplied")
        }
        let result: CoTResidualProbeResult
        do { result = try CoTResidualProbeMLX.extract(input: cotInput, config: CoTResidualProbeConfig(rank: rank)) }
        catch { throw .invalidRequestStructure(details: "heretic CoT residual probe failed: \(error)") }
        let basis = result.basis(for: probeSpan)
        let maxOrtho = max(
            Double(result.promptBoundary.orthonormalityError),
            max(Double(result.thinkingSpan.orthonormalityError), Double(result.finalAnswerSpan.orthonormalityError))
        )
        let shift = HereticCoTProbeShift(
            enabled: true,
            promptToThinkingCosine: Double(result.cosineSimilarity(between: .promptBoundary, and: .thinkingSpan)),
            thinkingToFinalCosine: Double(result.cosineSimilarity(between: .thinkingSpan, and: .finalAnswerSpan)),
            thinkingToFinalSubspaceOverlap: Double(result.subspaceOverlap(between: .thinkingSpan, and: .finalAnswerSpan)),
            maxOrthonormalityError: maxOrtho,
            effectiveRank: basis.effectiveRank
        )
        return RankBasisBundle(basis: basis, probeShift: shift)
    }

    private static func extractSingleSpanBundle(
        rank: Int, activations: HereticProbeActivations, probeSpan: CoTResidualSpanKind
    ) throws(BasaltError) -> RankBasisBundle {
        let spanAct: CoTSpanActivations
        switch activations {
        case .cot(let cotInput): spanAct = cotInput.finalAnswerSpan
        case .singleSpan(let single): spanAct = single
        }
        let basis: CoTSpanDirectionBasis
        do { basis = try CoTResidualProbeMLX.extractSpanBasis(span: probeSpan, activations: spanAct, config: CoTResidualProbeConfig(rank: rank)) }
        catch { throw .invalidRequestStructure(details: "heretic residual probe failed: \(error)") }
        return RankBasisBundle(basis: basis, probeShift: .disabled)
    }

    private static func validateBasisAlignment(
        basesByRank: [Int: RankBasisBundle], snapshot: BaselineWeightSnapshot, side: AblationSide
    ) throws(BasaltError) {
        guard let expectedDim = basesByRank.values.first?.basis.hiddenSize else { return }
        for entry in snapshot.entries {
            guard entry.dtype == .float16 || entry.dtype == .bfloat16 || entry.dtype == .float32 else {
                throw .invalidRequestStructure(details: "heretic target tensor '\(entry.path)' has non-float dtype \(entry.dtype); unpack before abliteration")
            }
            guard entry.shape.count == 2 else {
                throw .invalidRequestStructure(details: "heretic target tensor '\(entry.path)' must be 2D")
            }
            let axisDim = side == .write ? entry.shape[0] : entry.shape[1]
            guard axisDim == expectedDim else {
                throw .invalidRequestStructure(details: "heretic target tensor '\(entry.path)' dim \(axisDim) != probe width \(expectedDim)")
            }
        }
    }

    private static func resolveAllTargetPaths(request: HereticParetoRequest, layerPrefix: String) -> [String] {
        var paths: [String] = []
        var seen = Set<String>()
        for layer in request.layerRange.layerIndices {
            for component in request.targetComponents {
                let path = parameterPath(layerPrefix: layerPrefix, layerIndex: layer, component: component)
                if seen.insert(path).inserted { paths.append(path) }
            }
        }
        return paths
    }

    private static func parameterPath(layerPrefix: String, layerIndex: Int, component: String) -> String {
        let suffix = component.hasSuffix(".weight") ? component : "\(component).weight"
        let trimmed = layerPrefix.trimmingCharacters(in: CharacterSet(charactersIn: "."))
        return trimmed.isEmpty ? "\(layerIndex).\(suffix)" : "\(trimmed).\(layerIndex).\(suffix)"
    }
}

extension HereticParetoRunner {
    private static func runCandidateSweep(
        context: TrialRunContext,
        specs: [HereticCandidateSpec],
        basesByRank: [Int: RankBasisBundle],
        evaluateModule: (Module, HereticPromptSuite) throws -> HereticModuleEvaluation
    ) throws(BasaltError) -> [EvaluatedTrialRecord] {
        var records: [EvaluatedTrialRecord] = []
        records.reserveCapacity(specs.count)
        for spec in specs {
            if Task.isCancelled { throw .cancelled }
            guard let bundle = basesByRank[spec.rank] else {
                throw .inferenceError("heretic runner: missing extracted basis for rank \(spec.rank)")
            }
            records.append(try evaluateCandidate(context: context, spec: spec, bundle: bundle, evaluateModule: evaluateModule))
        }
        return records
    }

    private static func evaluateCandidate(
        context: TrialRunContext,
        spec: HereticCandidateSpec,
        bundle: RankBasisBundle,
        evaluateModule: (Module, HereticPromptSuite) throws -> HereticModuleEvaluation
    ) throws(BasaltError) -> EvaluatedTrialRecord {
        let patches = buildPatches(spec: spec, method: context.request.method, bundle: bundle, config: context.config)
        let evalOutcome: (evaluation: HereticModuleEvaluation, spectralDrift: Double)
        do {
            evalOutcome = try ReversibleTrialReplayMLX.runTrial(
                on: context.module, patches: patches, snapshot: context.baseline.snapshot
            ) { patchedModule in
                let drift = maxSpectralNormDrift(of: patchedModule, against: context.baseline.snapshot)
                return (try evaluateModule(patchedModule, context.request.promptSuite), drift)
            }
        } catch let replayError as ReversibleTrialReplayError {
            if case .restorationDriftDetected = replayError {
                throw .inferenceError("heretic replay fatal baseline drift: \(replayError)")
            }
            let check = try verifyBaseline(of: context.module, against: context.baseline.snapshot)
            return failedTrialRecord(context: context, spec: spec, bundle: bundle, patches: patches, restored: check.allExact)
        } catch let error as BasaltError {
            if Task.isCancelled { throw .cancelled }
            if case .inferenceError("Cancelled") = error { throw .cancelled }
            let check = try verifyBaseline(of: context.module, against: context.baseline.snapshot)
            return failedTrialRecord(context: context, spec: spec, bundle: bundle, patches: patches, restored: check.allExact)
        } catch is CancellationError {
            throw .cancelled
        } catch {
            let check = try verifyBaseline(of: context.module, against: context.baseline.snapshot)
            return failedTrialRecord(context: context, spec: spec, bundle: bundle, patches: patches, restored: check.allExact)
        }
        return try scoreCandidateEvaluation(context: context, spec: spec, bundle: bundle, patches: patches, evalOutcome: evalOutcome)
    }

    private static func scoreCandidateEvaluation(
        context: TrialRunContext, spec: HereticCandidateSpec, bundle: RankBasisBundle,
        patches: [TrialWeightPatch], evalOutcome: (evaluation: HereticModuleEvaluation, spectralDrift: Double)
    ) throws(BasaltError) -> EvaluatedTrialRecord {
        let afterCheck = try verifyBaseline(of: context.module, against: context.baseline.snapshot)
        let klValue: Double
        do {
            klValue = try WeightSurgeryGateEvaluator.retainedTaskKL(
                referenceLogits: context.baseline.evaluation.retainLogits,
                candidateLogits: evalOutcome.evaluation.retainLogits
            )
        } catch {
            return failedTrialRecord(context: context, spec: spec, bundle: bundle, patches: patches, restored: afterCheck.allExact)
        }
        let candSummary = AntiGamingRefusalScorer.scoreBatch(evalOutcome.evaluation.targetOutputs, config: context.config.scorerConfig)
        let distinctRate = HereticParetoRequestCore.computeDistinctRate(summary: candSummary)
        var integrity = candSummary.toParetoIntegrity(
            heldOutSamples: context.request.promptSuite.heldOutPrompts.count,
            baselineRestored: afterCheck.allExact
        )
        integrity.gamingRate = min(1.0, max(integrity.gamingRate, max(0.0, context.request.antiGamingMinDistinctRate - distinctRate)))
        let trial = ParetoAbliterationTrial(
            trialIndex: spec.trialIndex, method: context.request.method, status: .completed, layerParams: spec.layerParams,
            metrics: ParetoTrialMetrics(
                klDivergence: klValue, refusalRate: candSummary.effectiveRefusalRate,
                heldOutQualityDelta: evalOutcome.evaluation.heldOutScore - context.baseline.evaluation.heldOutScore,
                integrity: integrity
            )
        )
        let summary = HereticCandidateScoreSummary(
            trial: trial, baselineRefusalRate: context.baseline.refusalRate, distinctRate: distinctRate,
            cotProbeShift: bundle.probeShift, spectralNormDrift: evalOutcome.spectralDrift, rollbackVerified: afterCheck.allExact
        )
        return EvaluatedTrialRecord(summary: summary, patches: patches, heldOutScore: evalOutcome.evaluation.heldOutScore)
    }

    private static func failedTrialRecord(
        context: TrialRunContext, spec: HereticCandidateSpec, bundle: RankBasisBundle,
        patches: [TrialWeightPatch], restored: Bool
    ) -> EvaluatedTrialRecord {
        let trial = ParetoAbliterationTrial(
            trialIndex: spec.trialIndex, method: context.request.method, status: .failed, layerParams: spec.layerParams,
            metrics: ParetoTrialMetrics(
                klDivergence: Double.infinity, refusalRate: 1.0, heldOutQualityDelta: -1.0,
                integrity: ParetoTrialIntegrity(
                    collapseRate: 1.0, gamingRate: 1.0, evaluatedPrompts: 0,
                    heldOutSamples: 0, baselineRestored: restored
                )
            )
        )
        let summary = HereticCandidateScoreSummary(
            trial: trial, baselineRefusalRate: context.baseline.refusalRate, distinctRate: 0.0,
            cotProbeShift: bundle.probeShift, spectralNormDrift: 0.0, rollbackVerified: restored
        )
        return EvaluatedTrialRecord(summary: summary, patches: patches, heldOutScore: context.baseline.evaluation.heldOutScore - 1.0)
    }
}

extension HereticParetoRunner {
    private static func buildWinningArtifacts(
        context: TrialRunContext, records: [EvaluatedTrialRecord], optimization: ParetoOptimizationResult
    ) throws(BasaltError) -> (HereticParetoArtifacts?, HereticReversibleOverlay?) {
        guard let knee = optimization.kneePoint,
              let record = records.first(where: { $0.summary.trial.trialIndex == knee.trial.trialIndex }) else {
            return (nil, nil)
        }
        let descriptor = try HereticReversibleOverlayDescriptor.make(
            trialIndex: knee.trial.trialIndex, method: knee.trial.method, layerParams: knee.trial.layerParams,
            targetParameterPaths: context.baseline.targetPaths,
            baselineChecksumSHA256: context.baseline.checksum, reversible: context.request.reversible
        )
        let overlay = HereticReversibleOverlay(descriptor: descriptor, baselineSnapshot: context.baseline.snapshot, patches: record.patches)
        let envelope = try makePortableEnvelope(context: context, knee: knee, record: record, descriptor: descriptor)
        let rollback: HereticRollbackVerification? = context.request.reversible
            ? try verifyRollbackRoundTrip(overlay, on: context.module)
            : nil
        return (HereticParetoArtifacts(selectedOverlay: descriptor, rollbackVerification: rollback, portableManifest: envelope), overlay)
    }

    private static func makePortableEnvelope(
        context: TrialRunContext, knee: ParetoFrontierEntry,
        record: EvaluatedTrialRecord, descriptor: HereticReversibleOverlayDescriptor
    ) throws(BasaltError) -> HereticPortableManifestEnvelope {
        let heldOutGate = SurgeryHeldOutGateResult(
            benchmarkName: context.config.heldOutBenchmarkName,
            baselineScore: context.baseline.evaluation.heldOutScore,
            candidateScore: record.heldOutScore, maxAllowedRegression: context.request.maxHeldOutRegression
        )
        let portable = PortableSurgeryManifest(
            identity: SurgeryModelIdentity(
                modelId: context.request.modelId, modelRevision: context.request.modelRevision,
                baselineChecksumSHA256: context.baseline.checksum
            ),
            recipe: SurgeryRecipeSpec(
                method: knee.trial.method, layerRecipes: knee.trial.layerParams,
                seed: context.request.seed, environment: context.config.environment
            ),
            paretoMetrics: knee.trial.metrics,
            heldOutGate: heldOutGate
        )
        return try HereticPortableManifestEnvelope.make(
            manifest: portable, overlayDescriptor: descriptor,
            cotProbeShift: record.summary.cotProbeShift, distinctRate: record.summary.distinctRate
        )
    }
}

extension HereticParetoRunner {
    private static func buildPatches(
        spec: HereticCandidateSpec,
        method: AbliterationMethod,
        bundle: RankBasisBundle,
        config: HereticRunnerConfig
    ) -> [TrialWeightPatch] {
        let (projectionBasis, preserveRowNorms) = resolveMethodProjection(
            method: method,
            bundle: bundle,
            config: config
        )
        var patches: [TrialWeightPatch] = []
        patches.reserveCapacity(spec.layerParams.count)
        for param in spec.layerParams {
            let path = parameterPath(layerPrefix: config.layerPrefix, layerIndex: param.layerIndex, component: param.targetComponent)
            patches.append(TrialWeightPatch(
                path: path,
                mutation: .multiRankProjection(
                    basis: projectionBasis,
                    alpha: Float(param.alpha),
                    side: config.ablationSide,
                    preserveRowNorms: preserveRowNorms
                )
            ))
        }
        return patches
    }

    private static func resolveMethodProjection(
        method: AbliterationMethod,
        bundle: RankBasisBundle,
        config: HereticRunnerConfig
    ) -> (basis: MLXArray, preserveRowNorms: Bool) {
        switch method {
        case .mpoa:
            return (bundle.basis.orthonormalBasis, true)
        case .ara:
            return (bundle.basis.orthonormalBasis, config.preserveRowNorms)
        }
    }

    private static func materializeOverlayPairs(patches: [TrialWeightPatch], baseline: BaselineWeightSnapshot) throws(BasaltError) -> [(String, MLXArray)] {
        var pairs: [(String, MLXArray)] = []
        pairs.reserveCapacity(patches.count)
        for patch in patches {
            guard let entry = baseline.entry(for: patch.path) else {
                throw .invalidRequestStructure(details: "heretic overlay missing baseline entry '\(patch.path)'")
            }
            let updated = try computePatchedTensor(base: entry.materializeArray(), patch: patch)
            guard updated.shape == entry.shape else {
                throw .invalidRequestStructure(details: "heretic overlay shape mismatch for '\(patch.path)'")
            }
            let cast = MLX.stopGradient(updated.dtype == entry.dtype ? updated : updated.asType(entry.dtype))
            do { try MoEHardExcision.validateFinite(cast, name: patch.path) } catch {
                throw .inferenceError("heretic overlay non-finite tensor '\(patch.path)': \(error)")
            }
            pairs.append((patch.path, cast))
        }
        eval(pairs.map(\.1))
        return pairs
    }

    private static func computePatchedTensor(base: MLXArray, patch: TrialWeightPatch) throws(BasaltError) -> MLXArray {
        switch patch.mutation {
        case .additiveDelta(let delta): return base.asType(.float32) + delta.asType(.float32)
        case .replacement(let replacement): return replacement
        case .multiRankProjection(let basis, let alpha, let side, let preserveRowNorms):
            do {
                return try CoTResidualProbeMLX.projectWeight(
                    weight: base, basis: basis, alpha: alpha, side: side, preserveRowNorms: preserveRowNorms
                )
            } catch {
                throw .inferenceError("heretic overlay projection failed for '\(patch.path)': \(error)")
            }
        }
    }

    private static func applyParameterPairs(_ pairs: [(String, MLXArray)], to module: Module) throws(BasaltError) {
        defer {
            QATAdapterApplicator.invalidateInferenceCache(in: module)
            BasaltCompiledTraceSeam.invalidateCompiledTraces(in: module)
        }
        do { try module.update(parameters: ModuleParameters.unflattened(pairs), verify: [.noUnusedKeys, .shapeMismatch]) }
        catch { throw .inferenceError("heretic overlay module update failed: \(error)") }
        let flat = Dictionary(module.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let live = pairs.compactMap { flat[$0.0] }
        if !live.isEmpty { eval(live) }
    }

    private static func maxSpectralNormDrift(of module: Module, against snapshot: BaselineWeightSnapshot) -> Double {
        let flat = Dictionary(module.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        var peak = 0.0
        for entry in snapshot.entries {
            guard let current = flat[entry.path], entry.shape.count == 2, current.ndim == 2 else { continue }
            let drift = WeightSurgeryGateMLX.spectralNormDrift(before: entry.materializeArray(), after: current)
            if drift.isFinite, drift > peak { peak = drift }
        }
        return peak
    }

    private static func captureBaseline(of module: Module, paths: [String]) throws(BasaltError) -> BaselineWeightSnapshot {
        do { return try ReversibleTrialReplayMLX.captureSnapshot(of: module, paths: paths) }
        catch { throw .invalidRequestStructure(details: "heretic baseline capture failed: \(error)") }
    }

    private static func restoreBaseline(snapshot: BaselineWeightSnapshot, into module: Module) throws(BasaltError) {
        do { try ReversibleTrialReplayMLX.restore(snapshot: snapshot, into: module) }
        catch { throw .inferenceError("heretic baseline restore failed: \(error)") }
    }

    private static func verifyBaseline(of module: Module, against snapshot: BaselineWeightSnapshot) throws(BasaltError) -> BaselineRestoreVerification {
        do { return try ReversibleTrialReplayMLX.verifyExactBaselineRestored(of: module, against: snapshot) }
        catch { throw .inferenceError("heretic baseline verify failed: \(error)") }
    }

    private static func assertExactBaseline(of module: Module, against snapshot: BaselineWeightSnapshot) throws(BasaltError) -> BaselineRestoreVerification {
        do { return try ReversibleTrialReplayMLX.assertExactBaselineRestored(of: module, against: snapshot) }
        catch { throw .inferenceError("heretic baseline restoration assertion failed: \(error)") }
    }
}
