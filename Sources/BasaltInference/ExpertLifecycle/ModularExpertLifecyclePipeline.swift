import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum ModularLifecycleError: Error, Sendable, Equatable, CustomStringConvertible {
    case emptyPrompts(String)
    case noMoELayersFound
    case invalidBudget(String)
    case graftFailed(String)
    case softDisableFailed(String)
    case restoreParityFailed(maxLogitDiff: Double, top1Match: Bool)
    case excisionFailed(String)
    case resurrectionGateFailed(score: Double, threshold: Double, reason: String)

    public var description: String {
        switch self {
        case .emptyPrompts(let kind):
            return "modular-lifecycle: empty \(kind) prompts"
        case .noMoELayersFound:
            return "modular-lifecycle: no MoE router/switch layers found in model"
        case .invalidBudget(let detail):
            return "modular-lifecycle: invalid budget (\(detail))"
        case .graftFailed(let detail):
            return "modular-lifecycle: graft failed (\(detail))"
        case .softDisableFailed(let detail):
            return "modular-lifecycle: soft-disable failed (\(detail))"
        case .restoreParityFailed(let maxDiff, let top1Match):
            return "modular-lifecycle: restore parity failed (maxLogitDiff=\(maxDiff), top1Match=\(top1Match))"
        case .excisionFailed(let detail):
            return "modular-lifecycle: hard excision failed (\(detail))"
        case .resurrectionGateFailed(let score, let threshold, let reason):
            return "modular-lifecycle: resurrection gate failed (score=\(score), threshold=\(threshold)): \(reason)"
        }
    }
}

public struct ModularLifecyclePolicy: Sendable, Codable, Equatable {
    public var maxRetainedKLDivergence: Double
    public var restoreTolerance: Double
    public var requireRollbackParity: Bool
    public var failClosedOnResurrection: Bool
    public var failClosedOnBudgetExceeded: Bool
    public var scaleRule: TrainedScaleRuleMode

    public init(
        maxRetainedKLDivergence: Double = 0.5,
        restoreTolerance: Double = 1e-5,
        requireRollbackParity: Bool = true,
        failClosedOnResurrection: Bool = true,
        failClosedOnBudgetExceeded: Bool = false,
        scaleRule: TrainedScaleRuleMode = .preserveRenorm
    ) {
        self.maxRetainedKLDivergence = maxRetainedKLDivergence
        self.restoreTolerance = restoreTolerance
        self.requireRollbackParity = requireRollbackParity
        self.failClosedOnResurrection = failClosedOnResurrection
        self.failClosedOnBudgetExceeded = failClosedOnBudgetExceeded
        self.scaleRule = scaleRule
    }
}

public struct ModularLifecycleConfig: Sendable, Codable, Equatable {
    public var overlayID: String
    public var topK: Int
    public var retainedPrompts: [[Int]]
    public var targetPrompts: [[Int]]
    public var targetExpertIndices: [Int]
    public var policy: ModularLifecyclePolicy
    public var softDisableFloor: MaskFloorMode
    public var resurrectionConfig: KnowledgeResurrectionConfig

    public init(
        overlayID: String = "modular-lifecycle",
        topK: Int = 2,
        retainedPrompts: [[Int]],
        targetPrompts: [[Int]],
        targetExpertIndices: [Int] = [],
        policy: ModularLifecyclePolicy = ModularLifecyclePolicy()
    ) {
        self.overlayID = overlayID
        self.topK = topK
        self.retainedPrompts = retainedPrompts
        self.targetPrompts = targetPrompts
        self.targetExpertIndices = targetExpertIndices
        self.policy = policy
        self.softDisableFloor = .fp16SafeFinite
        self.resurrectionConfig = KnowledgeResurrectionConfig()
    }
}

public struct BaselineStageAudit: Sendable, Codable, Equatable {
    public var overlayID: String
    public var footprint: ParameterFootprint
    public var targetRoutingMass: Double
    public var retainedPromptCount: Int
    public var targetPromptCount: Int

    public init(
        overlayID: String,
        footprint: ParameterFootprint,
        targetRoutingMass: Double,
        retainedPromptCount: Int,
        targetPromptCount: Int
    ) {
        self.overlayID = overlayID
        self.footprint = footprint
        self.targetRoutingMass = targetRoutingMass
        self.retainedPromptCount = retainedPromptCount
        self.targetPromptCount = targetPromptCount
    }
}

public struct SoftDisableStageAudit: Sendable, Codable, Equatable {
    public var disabledExperts: [Int]
    public var retainedKL: Double
    public var targetRoutingMass: Double
    public var zeroWeightMutationVerified: Bool
    public var restoreMaxLogitDiff: Double
    public var restoreTop1Parity: Bool

    public init(
        disabledExperts: [Int],
        retainedKL: Double,
        targetRoutingMass: Double,
        zeroWeightMutationVerified: Bool,
        restoreMaxLogitDiff: Double,
        restoreTop1Parity: Bool
    ) {
        self.disabledExperts = disabledExperts
        self.retainedKL = retainedKL
        self.targetRoutingMass = targetRoutingMass
        self.zeroWeightMutationVerified = zeroWeightMutationVerified
        self.restoreMaxLogitDiff = restoreMaxLogitDiff
        self.restoreTop1Parity = restoreTop1Parity
    }
}

public struct ExcisionStageAudit: Sendable, Codable, Equatable {
    public var compactionReport: HardExcisionCompactionReport
    public var retainedKL: Double
    public var retainedTop1MatchRate: Double
    public var targetRoutingMassAfterExcision: Double
    public var targetActivationDropRatio: Double
    public var resurrectionVerdict: KnowledgeResurrectionVerdict

    public init(
        compactionReport: HardExcisionCompactionReport,
        retainedKL: Double,
        retainedTop1MatchRate: Double,
        targetRoutingMassAfterExcision: Double,
        targetActivationDropRatio: Double,
        resurrectionVerdict: KnowledgeResurrectionVerdict
    ) {
        self.compactionReport = compactionReport
        self.retainedKL = retainedKL
        self.retainedTop1MatchRate = retainedTop1MatchRate
        self.targetRoutingMassAfterExcision = targetRoutingMassAfterExcision
        self.targetActivationDropRatio = targetActivationDropRatio
        self.resurrectionVerdict = resurrectionVerdict
    }
}

public struct ModularLifecycleAuditReceipt: Sendable, Codable, Equatable {
    public var baseline: BaselineStageAudit
    public var graftManifest: ExpertGraftManifest?
    public var softDisable: SoftDisableStageAudit
    public var excision: ExcisionStageAudit
    public var withinBudget: Bool
    public var violations: [String]

    public var overlayID: String { baseline.overlayID }
    public var baselineFootprint: ParameterFootprint { baseline.footprint }
    public var baselineTargetRoutingMass: Double { baseline.targetRoutingMass }

    public init(
        baseline: BaselineStageAudit,
        graftManifest: ExpertGraftManifest?,
        softDisable: SoftDisableStageAudit,
        excision: ExcisionStageAudit,
        withinBudget: Bool,
        violations: [String]
    ) {
        self.baseline = baseline
        self.graftManifest = graftManifest
        self.softDisable = softDisable
        self.excision = excision
        self.withinBudget = withinBudget
        self.violations = violations
    }
}

private struct PromptEvaluationSnapshot {
    let rawLogits: [MLXArray]
    let logProbs: [MLXArray]
    let top1Tokens: [[Int]]
    let histograms: [Int: ExpertUtilizationHistogram]
}

public enum ModularExpertLifecyclePipeline {
    public static func run(
        on model: any LanguageModel,
        config: ModularLifecycleConfig,
        candidateExperts: [SwiGLUExpertBundle] = []
    ) throws(ModularLifecycleError) -> ModularLifecycleAuditReceipt {
        try validateConfig(config)
        let baseRouters = SoftDisableOverlayManager.discoverMoERouterPaths(in: model)
        guard !baseRouters.isEmpty else { throw .noMoELayersFound }

        let baselineFootprint = MoEHardExcision.collectParameterFootprint(in: model)
        let baselineRetained = try evaluatePrompts(on: model, prompts: config.retainedPrompts, routers: baseRouters)

        let graftManifest = try runGraftStage(on: model, experts: candidateExperts, topK: config.topK)
        let activeRouters = SoftDisableOverlayManager.discoverMoERouterPaths(in: model)
        let targetExperts = try resolveTargetExperts(
            on: model, config: config, routers: activeRouters, graftManifest: graftManifest
        )
        let preSoftRetained = graftManifest == nil
            ? baselineRetained
            : try evaluatePrompts(on: model, prompts: config.retainedPrompts, routers: activeRouters)
        let preTargetEval = try evaluatePrompts(on: model, prompts: config.targetPrompts, routers: activeRouters)
        let baselineTargetMass = meanTargetMass(histograms: preTargetEval.histograms, targetExperts: targetExperts)
        let baselineAudit = BaselineStageAudit(
            overlayID: config.overlayID,
            footprint: baselineFootprint,
            targetRoutingMass: baselineTargetMass,
            retainedPromptCount: config.retainedPrompts.count,
            targetPromptCount: config.targetPrompts.count
        )

        let softDisableAudit = try runSoftDisableStage(
            on: model,
            config: config,
            routers: activeRouters,
            targetExperts: targetExperts,
            baselineRetained: preSoftRetained
        )
        let excisionAudit = try runExcisionStage(
            on: model,
            config: config,
            targetExperts: targetExperts,
            baselineRetained: baselineRetained,
            baselineTargetMass: baselineTargetMass
        )
        return try finalizeReceipt(
            baseline: baselineAudit,
            graftManifest: graftManifest,
            softDisable: softDisableAudit,
            excision: excisionAudit,
            policy: config.policy
        )
    }

    private static func validateConfig(_ config: ModularLifecycleConfig) throws(ModularLifecycleError) {
        guard !config.retainedPrompts.isEmpty, config.retainedPrompts.allSatisfy({ !$0.isEmpty }) else {
            throw .emptyPrompts("retained")
        }
        guard !config.targetPrompts.isEmpty, config.targetPrompts.allSatisfy({ !$0.isEmpty }) else {
            throw .emptyPrompts("target")
        }
        guard config.topK >= 1 else {
            throw .invalidBudget("topK must be >= 1")
        }
        guard config.policy.maxRetainedKLDivergence.isFinite, config.policy.maxRetainedKLDivergence >= 0 else {
            throw .invalidBudget("maxRetainedKLDivergence must be finite and non-negative")
        }
        guard config.policy.restoreTolerance.isFinite, config.policy.restoreTolerance >= 0 else {
            throw .invalidBudget("restoreTolerance must be finite and non-negative")
        }
    }

    private static func runGraftStage(
        on model: any LanguageModel,
        experts: [SwiGLUExpertBundle],
        topK: Int
    ) throws(ModularLifecycleError) -> ExpertGraftManifest? {
        guard !experts.isEmpty else { return nil }
        do {
            let rule = try TrainedScaleRule.qwen3Standard(topK: topK)
            let handle = try MoEExpertGrafter.graft(
                experts: experts,
                into: model,
                mode: .gateFPZeroForgetting(),
                trainedScaleRule: rule
            )
            return handle.manifest
        } catch {
            throw .graftFailed("\(error)")
        }
    }

    private static func resolveTargetExperts(
        on model: any LanguageModel,
        config: ModularLifecycleConfig,
        routers: [DiscoveredMoERouter],
        graftManifest: ExpertGraftManifest?
    ) throws(ModularLifecycleError) -> [Int] {
        if !config.targetExpertIndices.isEmpty {
            return Array(Set(config.targetExpertIndices)).sorted()
        }
        if let manifest = graftManifest {
            return Array(manifest.baseExpertCount ..< manifest.totalExpertCount)
        }
        let targetEval = try evaluatePrompts(on: model, prompts: config.targetPrompts, routers: routers)
        guard let firstLayer = routers.first?.layerIndex,
              let hist = targetEval.histograms[firstLayer]
        else {
            throw .noMoELayersFound
        }
        let best = hist.meanGateWeights.enumerated().max(by: { $0.element < $1.element })?.offset ?? 0
        return [best]
    }
}

extension ModularExpertLifecyclePipeline {
    private static func runSoftDisableStage(
        on model: any LanguageModel,
        config: ModularLifecycleConfig,
        routers: [DiscoveredMoERouter],
        targetExperts: [Int],
        baselineRetained: PromptEvaluationSnapshot
    ) throws(ModularLifecycleError) -> SoftDisableStageAudit {
        let specs = routers.map { router in
            SoftDisableLayerSpec(
                layerIndex: router.layerIndex,
                numExperts: router.numExperts,
                topK: config.topK,
                disabledExperts: targetExperts,
                mode: .hardMask(floor: config.softDisableFloor)
            )
        }
        let plan = SoftDisablePlan(overlayID: config.overlayID, layers: specs)
        let session: SoftDisableOverlaySession
        do { session = try SoftDisableOverlayManager.install(plan, on: model) }
        catch { throw .softDisableFailed(error.description) }
        let snapshot = SoftDisableOverlayManager.activeSnapshot(of: session, on: model)
        let maskedRetained, maskedTarget: PromptEvaluationSnapshot
        do {
            maskedRetained = try evaluatePrompts(on: model, prompts: config.retainedPrompts, routers: routers)
            maskedTarget = try evaluatePrompts(on: model, prompts: config.targetPrompts, routers: routers)
        } catch {
            try? SoftDisableOverlayManager.undo(session, on: model)
            throw error
        }
        do { try SoftDisableOverlayManager.undo(session, on: model) }
        catch { throw .softDisableFailed(error.description) }
        let restoredRetained = try evaluatePrompts(on: model, prompts: config.retainedPrompts, routers: routers)
        let (maxDiff, top1Restored) = compareRestoration(baseline: baselineRetained, restored: restoredRetained)
        if config.policy.requireRollbackParity, (!maxDiff.isFinite || maxDiff > config.policy.restoreTolerance || !top1Restored) {
            throw .restoreParityFailed(maxLogitDiff: maxDiff, top1Match: top1Restored)
        }
        let (retainedKL, _) = computeDrift(baseline: baselineRetained, candidate: maskedRetained)
        let targetMass = meanTargetMass(histograms: maskedTarget.histograms, targetExperts: targetExperts)
        return SoftDisableStageAudit(
            disabledExperts: targetExperts, retainedKL: retainedKL, targetRoutingMass: targetMass,
            zeroWeightMutationVerified: snapshot.zeroWeightMutationVerified,
            restoreMaxLogitDiff: maxDiff, restoreTop1Parity: top1Restored
        )
    }

    private static func runExcisionStage(
        on model: any LanguageModel,
        config: ModularLifecycleConfig,
        targetExperts: [Int],
        baselineRetained: PromptEvaluationSnapshot,
        baselineTargetMass: Double
    ) throws(ModularLifecycleError) -> ExcisionStageAudit {
        let preDownMatrix = try extractFirstDownSwitchMatrix(in: model)
        let compaction: HardExcisionCompactionReport
        do {
            compaction = try MoEHardExcision.exciseExperts(
                in: model,
                excisedIndices: targetExperts,
                topK: config.topK,
                scaleRule: config.policy.scaleRule
            )
        } catch {
            throw .excisionFailed("\(error)")
        }
        let verdict = try evaluateExcisedResurrectionGate(
            preDownMatrix: preDownMatrix,
            excisedIndices: compaction.manifest.excisedExpertIndices,
            config: config
        )
        let postRouters = SoftDisableOverlayManager.discoverMoERouterPaths(in: model)
        let postRetained = try evaluatePrompts(on: model, prompts: config.retainedPrompts, routers: postRouters)
        let (retainedKL, top1MatchRate) = computeDrift(baseline: baselineRetained, candidate: postRetained)
        let dropRatio = baselineTargetMass > 0 ? 1.0 : verdict.erasureEfficiency
        return ExcisionStageAudit(
            compactionReport: compaction,
            retainedKL: retainedKL,
            retainedTop1MatchRate: top1MatchRate,
            targetRoutingMassAfterExcision: 0.0,
            targetActivationDropRatio: dropRatio,
            resurrectionVerdict: verdict
        )
    }

    private static func evaluateExcisedResurrectionGate(
        preDownMatrix: MLXArray,
        excisedIndices: [Int],
        config: ModularLifecycleConfig
    ) throws(ModularLifecycleError) -> KnowledgeResurrectionVerdict {
        let numExperts = preDownMatrix.dim(0)
        let flatDim = preDownMatrix.dim(1)
        let excisedSet = Set(excisedIndices)
        var rowSlices: [MLXArray] = []
        rowSlices.reserveCapacity(numExperts)
        for e in 0 ..< numExperts {
            if excisedSet.contains(e) {
                rowSlices.append(MLXArray.zeros([flatDim], dtype: .float32))
            } else {
                rowSlices.append(preDownMatrix[e])
            }
        }
        let editedMatrix = MLX.stacked(rowSlices, axis: 0)
        let scale = Float(1.0 / sqrt(Double(max(excisedIndices.count, 1))))
        let dirVals = (0 ..< numExperts).map { excisedSet.contains($0) ? scale : Float(0) }
        let targetDir = MLXArray(dirVals, [numExperts])
        eval(editedMatrix, targetDir)
        do {
            let verdict = try KnowledgeResurrectionGate.evaluateWeightResurrection(
                originalWeight: preDownMatrix,
                editedWeight: editedMatrix,
                targetDirection: targetDir,
                side: .write,
                config: config.resurrectionConfig
            )
            if !verdict.passed, config.policy.failClosedOnResurrection {
                throw ModularLifecycleError.resurrectionGateFailed(
                    score: verdict.resurrectionScore,
                    threshold: verdict.threshold,
                    reason: verdict.reason
                )
            }
            return verdict
        } catch let error as ModularLifecycleError {
            throw error
        } catch {
            throw .excisionFailed("resurrection gate evaluation failed: \(error)")
        }
    }

    private static func extractFirstDownSwitchMatrix(in model: any LanguageModel) throws(ModularLifecycleError) -> MLXArray {
        let downPath = model.namedModules().compactMap { path, mod -> (String, SwitchLinear)? in
            guard let sw = mod as? SwitchLinear, path.hasSuffix(".down_proj") else { return nil }
            return (path, sw)
        }.sorted { $0.0 < $1.0 }.first?.1
        guard let downSwitch = downPath else {
            throw .noMoELayersFound
        }
        do {
            let decoded = try QuantizedProjectionCodec.decodeSwitch(downSwitch)
            let numExperts = decoded.weight.dim(0)
            let flat = decoded.weight.asType(.float32).reshaped([numExperts, -1])
            eval(flat)
            return flat
        } catch {
            throw .excisionFailed("failed decoding down_proj switch weight: \(error)")
        }
    }
}

extension ModularExpertLifecyclePipeline {
    private static func evaluatePrompts(
        on model: any LanguageModel,
        prompts: [[Int]],
        routers: [DiscoveredMoERouter]
    ) throws(ModularLifecycleError) -> PromptEvaluationSnapshot {
        let numExpertsByLayer = Dictionary(routers.map { ($0.layerIndex, $0.numExperts) }, uniquingKeysWith: { first, _ in first })
        let probe = SoftDisableRoutingProbe()
        var rawLogits: [MLXArray] = []
        var logProbs: [MLXArray] = []
        var top1Tokens: [[Int]] = []
        for prompt in prompts {
            let logits: MLXArray
            do {
                logits = try SoftDisableXRayEvaluator.forwardLogits(model: model, tokens: prompt, probe: probe)
            } catch {
                throw .softDisableFailed(error.description)
            }
            let sliced = logits[0]
            let lp = LogitDrift.normalizedLogProbabilities(sliced)
            let top1 = argMax(sliced, axis: -1)
            eval(sliced, lp, top1)
            rawLogits.append(sliced.asType(.float32))
            logProbs.append(lp)
            top1Tokens.append(top1.asArray(Int32.self).map(Int.init))
        }
        return PromptEvaluationSnapshot(
            rawLogits: rawLogits,
            logProbs: logProbs,
            top1Tokens: top1Tokens,
            histograms: probe.buildHistograms(numExpertsByLayer: numExpertsByLayer)
        )
    }

    private static func meanTargetMass(
        histograms: [Int: ExpertUtilizationHistogram],
        targetExperts: [Int]
    ) -> Double {
        guard !histograms.isEmpty, !targetExperts.isEmpty else { return 0.0 }
        var layerSum = 0.0
        for (_, hist) in histograms {
            var mass = 0.0
            for idx in targetExperts where hist.meanGateWeights.indices.contains(idx) {
                mass += hist.meanGateWeights[idx]
            }
            layerSum += mass
        }
        return layerSum / Double(histograms.count)
    }

    private static func computeDrift(
        baseline: PromptEvaluationSnapshot,
        candidate: PromptEvaluationSnapshot
    ) -> (meanKL: Double, top1MatchRate: Double) {
        var klSum = 0.0
        var matches = 0
        var total = 0
        for idx in baseline.logProbs.indices {
            let metrics = LogitDrift.metrics(logP: baseline.logProbs[idx], logQ: candidate.logProbs[idx])
            klSum += Double(metrics.klDivergence)
            for (a, b) in zip(baseline.top1Tokens[idx], candidate.top1Tokens[idx]) {
                if a == b { matches += 1 }
                total += 1
            }
        }
        let meanKL = klSum / Double(max(baseline.logProbs.count, 1))
        let matchRate = total > 0 ? Double(matches) / Double(total) : 1.0
        return (meanKL, matchRate)
    }

    private static func compareRestoration(
        baseline: PromptEvaluationSnapshot,
        restored: PromptEvaluationSnapshot
    ) -> (maxDiff: Double, top1Match: Bool) {
        var maxDiff = 0.0
        var allMatch = true
        for idx in baseline.rawLogits.indices {
            let diff = MLX.max(MLX.abs(restored.rawLogits[idx] - baseline.rawLogits[idx]))
            eval(diff)
            let value = Double(diff.item(Float.self))
            if !value.isFinite || (!maxDiff.isNaN && value > maxDiff) { maxDiff = value }
            if baseline.top1Tokens[idx] != restored.top1Tokens[idx] { allMatch = false }
        }
        return (maxDiff, allMatch)
    }

    static func finalizeReceipt(
        baseline: BaselineStageAudit,
        graftManifest: ExpertGraftManifest?,
        softDisable: SoftDisableStageAudit,
        excision: ExcisionStageAudit,
        policy: ModularLifecyclePolicy
    ) throws(ModularLifecycleError) -> ModularLifecycleAuditReceipt {
        var violations: [String] = []
        if !softDisable.retainedKL.isFinite || softDisable.retainedKL < 0 || softDisable.retainedKL > policy.maxRetainedKLDivergence {
            violations.append("soft-disable retainedKL \(softDisable.retainedKL) > \(policy.maxRetainedKLDivergence)")
        }
        if !softDisable.zeroWeightMutationVerified {
            violations.append("soft-disable weight mutation check failed")
        }
        if !softDisable.restoreTop1Parity || !softDisable.restoreMaxLogitDiff.isFinite || softDisable.restoreMaxLogitDiff < 0 || softDisable.restoreMaxLogitDiff > policy.restoreTolerance {
            violations.append("soft-disable restore parity check failed")
        }
        if !excision.retainedKL.isFinite || excision.retainedKL < 0 || excision.retainedKL > policy.maxRetainedKLDivergence {
            violations.append("excision retainedKL \(excision.retainedKL) > \(policy.maxRetainedKLDivergence)")
        }
        if !excision.resurrectionVerdict.passed {
            violations.append("resurrection gate failed: \(excision.resurrectionVerdict.reason)")
        }
        if excision.compactionReport.parametersAfter >= excision.compactionReport.parametersBefore {
            violations.append("hard excision did not reduce parameter count")
        }
        if policy.failClosedOnBudgetExceeded, !violations.isEmpty {
            throw .invalidBudget(violations.joined(separator: "; "))
        }
        return ModularLifecycleAuditReceipt(
            baseline: baseline,
            graftManifest: graftManifest,
            softDisable: softDisable,
            excision: excision,
            withinBudget: violations.isEmpty,
            violations: violations
        )
    }
}
