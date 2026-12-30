import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import Foundation

struct SpecializerRunContext {
    let runID: String
    let modelPath: String
    let dataset: String
    let iterations: Int
    let output: String?
    let options: SpecializerTrainingOptions
    let config: SpecializerConfiguration
    let stagingDirectory: String
}

struct SpecializerValidationOutcome {
    let validationBaseNLL: Double
    let validationCandNLL: Double
    let report: CorpusTrainReport
}

struct SpecializerSealedOutcome {
    let sealedBaseNLLByID: [String: Double]
    let sealedCandNLLByID: [String: Double]
}

struct SpecializerGPUInput: Sendable {
    let runID: String
    let modelID: String
    let modelPath: String
    let rawRecords: [SpecializerRecord]
    let detectedGroup: String?
    let baseLR: Float
    let request: CorpusTrainRequest
    let config: SpecializerConfiguration
    let stagingDir: URL
}

enum SpecializerCLIRunner {
    static func canonicalPath(_ raw: String) -> String {
        URL(fileURLWithPath: (raw as NSString).expandingTildeInPath).standardizedFileURL.resolvingSymlinksInPath().path
    }

    static func pathsOverlapOrNest(_ a: String, _ b: String) -> Bool {
        let ca = canonicalPath(a)
        let cb = canonicalPath(b)
        return ca == cb || ca.hasPrefix(cb + "/") || cb.hasPrefix(ca + "/")
    }

    static func validateNoPathCollision(reportOut: String, against targets: [(label: String, path: String?)]) throws {
        for target in targets {
            if let path = target.path, !path.isEmpty, pathsOverlapOrNest(reportOut, path) {
                throw ValidationError("--specialize-report-out must not equal, nest inside, or contain \(target.label)")
            }
        }
    }

    static func validateTrainingOutcome(_ report: CorpusTrainReport) throws -> SpecializerValidationOutcome {
        let tooLong = report.rejected["too_long"] ?? 0
        guard tooLong == 0 else {
            throw ValidationError("specializer: trainer silently dropped \(tooLong) overlength row(s); failing closed")
        }
        guard let base = report.nllBefore, let cand = report.nllAfter, base.isFinite, cand.isFinite else {
            throw ValidationError("specializer: trainer did not emit finite validation nllBefore/nllAfter receipts")
        }
        return SpecializerValidationOutcome(validationBaseNLL: Double(base), validationCandNLL: Double(cand), report: report)
    }

    static func auditStage(
        _ stage: SpecializerStage,
        plan: SpecializationPlan,
        profile: CorpusEDAProfile,
        config: SpecializerConfiguration,
        machine: inout SpecializerStateMachine
    ) throws {
        guard config.auditorEnabled else { return }
        let text = buildAuditText(stage: stage, plan: plan, receipts: machine.receipts)
        var ctx = AuditorContext(stage: stage, receipts: machine.receipts, proposedText: text, plan: plan, profile: profile)
        ctx.claimedNumbers = [Double(plan.effectiveLearningRate)]
        let verdict = SpecializerAuditor.audit(ctx)
        machine.appendAuditorVerdict(verdict)
        guard verdict.approved else {
            let reasons = verdict.violations.map { "\($0.heuristic.rawValue): \($0.detail)" }.joined(separator: "; ")
            throw ValidationError("specializer auditor veto at \(stage.rawValue): \(reasons)")
        }
    }

    static func buildAuditText(
        stage: SpecializerStage,
        plan: SpecializationPlan,
        receipts: SpecializerStageReceipts
    ) -> String {
        var parts = [
            "Stage \(stage.rawValue): strategy=\(plan.resolvedStrategy.rawValue) metric=\(plan.resolvedMetric.rawValue) lr=\(plan.effectiveLearningRate)"
        ]
        let sealedCount = receipts.splitSummary?.testCount ?? 0
        let needsHoldoutDisclaimer = sealedCount < 100 || (receipts.bootstrapCI?.isExploratory ?? true)
        if let ci = receipts.bootstrapCI {
            parts.append("bootstrap_95ci=[\(String(format: "%.4f", ci.ciLower)),\(String(format: "%.4f", ci.ciUpper))] groups=\(ci.independentGroupCount)")
        }
        if stage == .finalEval && (needsHoldoutDisclaimer || plan.requireStatisticalVarianceDisclaimer) {
            parts.append("Statistical Variance Disclaimer: exploratory sealed holdout (\(sealedCount) rows).")
        }
        return parts.joined(separator: " ")
    }

    static func lockValidationSelection(
        outcome: SpecializerValidationOutcome,
        split: CorpusSplitResult,
        plan: SpecializationPlan,
        eda: CorpusEDAProfile,
        ctx: SpecializerRunContext,
        machine: inout SpecializerStateMachine
    ) throws {
        var baseReceipt = SpecializerEvaluationReceipt(
            metricKind: .nll, primaryScore: outcome.validationBaseNLL, evaluatedCount: split.validation.count,
            holdoutSHA256: split.validationSHA256, splitKind: .validation, runID: ctx.runID
        )
        baseReceipt.secondaryNLL = outcome.validationBaseNLL
        try machine.recordBaselineEval(baseReceipt)
        var candReceipt = SpecializerEvaluationReceipt(
            metricKind: .nll, primaryScore: outcome.validationCandNLL, evaluatedCount: split.validation.count,
            holdoutSHA256: split.validationSHA256, splitKind: .validation, runID: ctx.runID
        )
        candReceipt.secondaryNLL = outcome.validationCandNLL
        try machine.recordStrategyExecution(
            "Pre-split SFT iterations=\(ctx.iterations) lr=\(plan.effectiveLearningRate)",
            validationCandidate: candReceipt
        )
        try auditStage(.strategyExecution, plan: plan, profile: eda, config: ctx.config, machine: &machine)
    }

    static func withOwnedStaging<T>(
        stagingDirectory: String,
        preserveOnSuccess: (T) -> Bool = { _ in false },
        _ body: () async throws -> T
    ) async throws -> T {
        var keep = false
        defer {
            if !keep { try? FileManager.default.removeItem(atPath: stagingDirectory) }
        }
        let value = try await body()
        keep = preserveOnSuccess(value)
        return value
    }

    @discardableResult
    static func finalizeSealedReportAndPublish(
        sealed: SpecializerSealedOutcome,
        split: CorpusSplitResult,
        plan: SpecializationPlan,
        eda: CorpusEDAProfile,
        ctx: SpecializerRunContext,
        machine: inout SpecializerStateMachine
    ) throws -> String? {
        let paired = try buildPairedExamples(split: split, sealed: sealed)
        let uniqueGroups = Set(paired.map(\.groupKey)).count
        let ci: BootstrapCIResult? = if uniqueGroups >= 2 {
            try SpecializerBootstrap.pairedClusteredCI(
                examples: paired, draws: ctx.config.bootstrapDraws, seed: ctx.config.seed,
                direction: .lowerIsBetter, minIndependentGroups: 2
            )
        } else {
            nil
        }
        let baseMean = paired.map(\.baselineScore).reduce(0, +) / Double(max(1, paired.count))
        let candMean = paired.map(\.optimizedScore).reduce(0, +) / Double(max(1, paired.count))
        var finalReceipt = SpecializerEvaluationReceipt(
            metricKind: .nll, primaryScore: candMean, evaluatedCount: split.test.count,
            holdoutSHA256: split.holdoutSHA256, splitKind: .sealedTest, runID: ctx.runID
        )
        finalReceipt.ciLower = ci?.ciLower
        finalReceipt.ciUpper = ci?.ciUpper
        try machine.recordFinalEval(finalReceipt, baselineOnSealedTest: baseMean, bootstrapCI: ci)
        do {
            try auditStage(.finalEval, plan: plan, profile: eda, config: ctx.config, machine: &machine)
            let publishedPath = try persistReceiptsAndPublish(receipts: machine.receipts, ctx: ctx)
            printSummary(machine.receipts, publishedAdapter: publishedPath, sealedGroups: uniqueGroups)
            return publishedPath
        } catch {
            try? FileManager.default.removeItem(atPath: ctx.stagingDirectory)
            throw error
        }
    }

    static func buildPairedExamples(
        split: CorpusSplitResult,
        sealed: SpecializerSealedOutcome
    ) throws -> [PairedScoredExample] {
        var paired: [PairedScoredExample] = []
        paired.reserveCapacity(split.test.count)
        for rec in split.test {
            guard let bNLL = sealed.sealedBaseNLLByID[rec.exampleID],
                  let cNLL = sealed.sealedCandNLLByID[rec.exampleID] else {
                throw ValidationError("specializer: missing sealed test score for exampleID '\(rec.exampleID)'")
            }
            let compID = split.componentIDByExampleID[rec.exampleID] ?? rec.exampleID
            paired.append(PairedScoredExample(
                exampleID: rec.exampleID, groupKey: compID, baselineScore: bNLL, optimizedScore: cNLL
            ))
        }
        return paired
    }
}

extension SpecializerCLIRunner {
    static func persistReceiptsAndPublish(
        receipts: SpecializerStageReceipts,
        ctx: SpecializerRunContext
    ) throws -> String? {
        let stagingURL = URL(fileURLWithPath: ctx.stagingDirectory)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let receiptData = try encoder.encode(receipts)
        if let explicit = ctx.options.reportOut {
            let dest = URL(fileURLWithPath: (explicit as NSString).expandingTildeInPath).standardizedFileURL
            try PosixIO.writeExclusive(data: receiptData, to: dest, mode: 0o600)
        }
        if receipts.retainedBaseline {
            try? FileManager.default.removeItem(at: stagingURL)
            if ctx.options.reportOut == nil {
                let fallback = FileManager.default.homeDirectoryForCurrentUser
                    .appendingPathComponent(".basalt/specializer-receipts/\(ctx.runID).json")
                try PosixIO.writeExclusive(data: receiptData, to: fallback, mode: 0o600)
            }
            return nil
        }
        let stagedReceipt = stagingURL.appendingPathComponent("specializer-receipts.json")
        try PosixIO.writeExclusive(data: receiptData, to: stagedReceipt, mode: 0o600)
        guard let destRaw = ctx.output else { return ctx.stagingDirectory }
        let destURL = URL(fileURLWithPath: (destRaw as NSString).expandingTildeInPath).standardizedFileURL
        guard !FileManager.default.fileExists(atPath: destURL.path) else {
            throw ValidationError("specializer: destination --output '\(destURL.path)' already exists; refusing to overwrite")
        }
        try FileManager.default.createDirectory(at: destURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try FileManager.default.moveItem(at: stagingURL, to: destURL)
        return destURL.path
    }

    static func printSummary(_ receipts: SpecializerStageReceipts, publishedAdapter: String?, sealedGroups: Int) {
        let strat = receipts.plan?.resolvedStrategy.rawValue ?? "-"
        let metric = receipts.plan?.resolvedMetric.rawValue ?? "-"
        let valBase = receipts.validationSelectionComparison?.baseline ?? 0
        let valCand = receipts.validationSelectionComparison?.candidate ?? 0
        let testBase = receipts.sealedComparison?.baseline ?? 0
        let testCand = receipts.sealedComparison?.candidate ?? 0
        let oriented = receipts.orientedDelta ?? 0
        print("specializer: strategy=\(strat) metric=\(metric) val=\(String(format: "%.4f", valBase))->\(String(format: "%.4f", valCand)) sealed_test=\(String(format: "%.4f", testBase))->\(String(format: "%.4f", testCand)) oriented_delta=\(String(format: "%+.4f", oriented))")
        if let ci = receipts.bootstrapCI {
            let tag = ci.isExploratory ? "exploratory" : (ci.statisticallySignificant ? "significant" : "not-significant")
            print("specializer ci95: [\(String(format: "%.4f", ci.ciLower)), \(String(format: "%.4f", ci.ciUpper))] groups=\(ci.independentGroupCount) draws=\(ci.validDrawCount)/\(ci.draws) (\(tag))")
        } else {
            print("specializer ci95: unavailable (sealed holdout has \(sealedGroups) independent group; requires >=2)")
        }
        let sealedRows = receipts.splitSummary?.testCount ?? 0
        if sealedRows < 100 || sealedGroups < 30 {
            print("specializer notice: Statistical Variance Disclaimer — sealed holdout has \(sealedRows) rows / \(sealedGroups) independent group(s); treat interval as exploratory.")
        }
        print(receipts.retainedBaseline ? "specializer: baseline retained per validation gate (staged adapter discarded)" : "adapter: \(publishedAdapter ?? "-")")
    }
}

extension TrainSubcommand {
    func validateSpecializer() throws {
        guard specializerOptions.specialize else {
            if specializerOptions.hasImpliedFlags { throw ValidationError("--specialize-* options require --specialize") }
            return
        }
        guard let dataset, !dataset.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("--specialize requires a local .jsonl --dataset")
        }
        if dataset.hasPrefix("hf:") || dataset.hasPrefix("nemotron:") {
            throw ValidationError("--specialize currently requires a local .jsonl --dataset file")
        }
        let hasConflictingMode = preferencePath != nil || grpoOptions.isEnabled || ppoOptions.isEnabled
            || distributedOptions.isEnabled || sarmOptions.isEnabled || resume
        if hasConflictingMode {
            throw ValidationError("--specialize cannot be combined with --dpo-pairs, --kto-data, --grpo/--dapo, --ppo, --distributed, --sarm-pairs, or --resume")
        }
        if let reportOut = specializerOptions.reportOut {
            let resolvedModel = FileManager.default.fileExists(atPath: model) ? model : ModelCache.resolve(repoId: model)?.path
            try SpecializerCLIRunner.validateNoPathCollision(
                reportOut: reportOut,
                against: [("--dataset", dataset), ("--output", output), ("model directory", resolvedModel)]
            )
        }
        _ = try specializerOptions.buildConfiguration(seed: seed, maxSeqLen: maxSeqLen)
    }

    func runSpecializedCorpusSFT(modelPath: String, dataset: String, method: AdapterMethod?) async throws {
        let runID = "spec-\(UUID().uuidString.prefix(12))"
        let config = try specializerOptions.buildConfiguration(seed: seed, maxSeqLen: maxSeqLen)
        let expanded = (dataset as NSString).expandingTildeInPath
        let (rawRecords, detectedGroup) = try CorpusProfiler.loadJSONL(
            at: URL(fileURLWithPath: expanded), maxBytes: config.maxCorpusBytes, explicitGroupColumn: config.explicitGroupColumn
        )
        let baseLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: learningRate, weightBits: quantizedBaseBits)
        let stagingDir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt-specializer-stage-\(runID)", isDirectory: true)
        let request = buildCorpusRequest(dataset: expanded, method: method, effectiveLR: baseLR, outputPath: stagingDir.path, applyOverlay: false)
        let gpuInput = SpecializerGPUInput(
            runID: runID, modelID: model, modelPath: modelPath, rawRecords: rawRecords,
            detectedGroup: detectedGroup, baseLR: baseLR, request: request, config: config, stagingDir: stagingDir
        )
        let ctx = SpecializerRunContext(
            runID: runID, modelPath: modelPath, dataset: expanded, iterations: iterations,
            output: output, options: specializerOptions, config: config, stagingDirectory: stagingDir.path
        )
        try await GPULock.withLock(timeout: .seconds(300)) { [gpuInput, ctx] in
            try await Self.executeSpecializedPipelineOnGPU(gpuInput, ctx: ctx)
        }
    }

    private static func prepareSplitAndPlan(
        input: SpecializerGPUInput,
        engine: MLXInferenceEngine
    ) async throws -> (split: CorpusSplitResult, eda: CorpusEDAProfile, plan: SpecializationPlan) {
        let tokenLengths = try await engine.measureSpecializerTokenLengths(records: input.rawRecords, systemPromptOverride: nil)
        var splitOpts = SplitExecutionOptions()
        splitOpts.ratios = input.config.splitRatios
        splitOpts.seed = input.config.seed
        splitOpts.groupColumn = input.detectedGroup
        splitOpts.dedupThreshold = input.config.dedupThreshold
        splitOpts.externalHoldoutPolicy = input.config.externalHoldoutPolicy
        splitOpts.runID = input.runID
        splitOpts.maxSeqLen = input.config.maxSeqLen
        let split = try CorpusSplitter.split(records: input.rawRecords, options: splitOpts, tokenLengthsByID: tokenLengths)
        let trainEDA = CorpusProfiler.profile(records: split.train, maxSeqLen: input.config.maxSeqLen, groupColumn: input.detectedGroup)
        let plan = try SpecializationRouter.plan(profile: trainEDA, config: input.config, baseLearningRate: input.baseLR)
        if let override = plan.systemPromptOverride {
            let remeasured = try await engine.measureSpecializerTokenLengths(
                records: split.train + split.validation + split.test, systemPromptOverride: override
            )
            for (id, len) in remeasured where len > input.config.maxSeqLen {
                throw ValidationError("specializer: admitted record '\(id)' (\(len) tokens) exceeds maxSeqLen \(input.config.maxSeqLen) after system prompt override")
            }
        }
        return (split, trainEDA, plan)
    }

    private static func executeSpecializedPipelineOnGPU(_ input: SpecializerGPUInput, ctx: SpecializerRunContext) async throws {
        var engineCfg = EngineConfiguration.standard
        engineCfg.promptCacheBytes = 0
        let engine = MLXInferenceEngine(engineCfg)
        let orchestrator = ModelOrchestratorActor(engine: engine)
        defer { await withTaskCancellationShield { await orchestrator.shutdown() } }
        try await orchestrator.loadModel(path: input.modelPath)
        _ = try await executeSpecializedPipeline(engine: engine, input: input, ctx: ctx)
    }

    @discardableResult
    static func executeSpecializedPipeline(
        engine: MLXInferenceEngine,
        input: SpecializerGPUInput,
        ctx: SpecializerRunContext,
        sampler: @escaping UMAOracleTrainingHook.Sampler = UMAOracleTrainingHook.systemSampler
    ) async throws -> SpecializerStageReceipts {
        let (split, trainEDA, plan) = try await prepareSplitAndPlan(input: input, engine: engine)
        let prov = SpecializerRunProvenance(
            runID: input.runID, modelID: input.modelID,
            tokenizerRevision: MLXInferenceEngine.tokenizerRevisionFingerprint(modelPath: input.modelPath),
            corpusSHA256: split.manifest.corpusSHA256, plan: plan, config: input.config
        )
        var machine = SpecializerStateMachine(provenance: prov, tiePolicy: input.config.tiePolicy)
        try machine.recordIntakeEDA(trainEDA)
        try machine.recordResearchFeasibility("Train-only EDA on \(split.train.count) admitted rows; hazards=\(trainEDA.hazards.count)")
        try machine.recordStrategyPitch(plan)
        try SpecializerCLIRunner.auditStage(.strategyPitch, plan: plan, profile: trainEDA, config: input.config, machine: &machine)
        try machine.recordDataSplitting(split)
        try machine.recordEvaluationSetup(verified: true)
        _ = try await SpecializerCLIRunner.withOwnedStaging(
            stagingDirectory: input.stagingDir.path,
            preserveOnSuccess: { published in published == input.stagingDir.path }
        ) {
            let report = try await engine.trainPreSplitSpecializer(
                input.request, train: split.train, validation: split.validation,
                systemPromptOverride: plan.systemPromptOverride, sampler: sampler
            )
            let valOutcome = try SpecializerCLIRunner.validateTrainingOutcome(report)
            try SpecializerCLIRunner.lockValidationSelection(
                outcome: valOutcome, split: split, plan: plan, eda: trainEDA, ctx: ctx, machine: &machine
            )
            let sealedBase = try await engine.evaluateSpecializerSplitNLL(
                records: split.test, systemPromptOverride: plan.systemPromptOverride, maxSeqLen: input.config.maxSeqLen
            )
            let sealedCand = try await engine.evaluateStagedAdapterOnSealedSplit(
                adapterDirectory: input.stagingDir, request: input.request, sealedTest: split.test,
                systemPromptOverride: plan.systemPromptOverride, maxSeqLen: input.config.maxSeqLen
            )
            return try SpecializerCLIRunner.finalizeSealedReportAndPublish(
                sealed: SpecializerSealedOutcome(sealedBaseNLLByID: sealedBase, sealedCandNLLByID: sealedCand),
                split: split, plan: plan, eda: trainEDA, ctx: ctx, machine: &machine
            )
        }
        return machine.receipts
    }
}
