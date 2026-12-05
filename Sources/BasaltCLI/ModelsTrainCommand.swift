import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import Foundation

extension GRPOLossType: ExpressibleByArgument {}

struct TrainSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "train",
        abstract: "Train a LoRA, DoRA, AdaLoRA, PHM or OFT adapter with SFT (--dataset), offline DPO (--dpo-pairs), or GRPO (--grpo) (#510, #822)"
    )

    @Argument(help: "Model repo id from the local cache, or a local model directory")
    var model: String

    @Option(
        name: .long,
        help: "Dataset preset (nemotron:post-v2, nemotron:post-v1, nemotron:code, nemotron:math, nemotron:crossthink, nemotron:personas), hf:<org>/<repo>, or a local .jsonl file"
    )
    var dataset: String?

    @Option(name: .long, help: "Optional Hugging Face dataset subset/config name")
    var subset: String?

    @Option(name: .long, help: "Optional dataset split name (defaults to preset split or auto-detected split)")
    var split: String?

    @Option(name: .long, help: "Maximum corpus examples to sample deterministically (2...50000)")
    var maxRows: Int = 512

    @Option(name: .long, help: "Minimum pass_rate / score filter in [0, 1] for verified code or math traces")
    var minPassRate: Double?

    @Flag(name: .long, inversion: .prefixedNo, help: "Keep <think> reasoning spans in target completions")
    var includeReasoning = true

    @Option(name: .long, help: "Deterministic SplitMix64 sampling seed")
    var seed: UInt64 = 42

    @Option(name: .long, help: "Training iterations")
    var iterations: Int = 200

    @Option(name: .long, help: "Batch size (1...64)")
    var batchSize: Int = 2

    @Option(name: .long, help: "Optimizer learning rate")
    var learningRate: Float = 1e-4

    @OptionGroup
    var optimizerOptions: OptimizerTrainingOptions

    var optimizer: TrainingOptimizerKind { optimizerOptions.optimizer }

    @Option(name: .long, help: "Maximum tokenized sequence length (16...32768)")
    var maxSeqLen: Int = 2048

    @OptionGroup
    var longLoRA: LongLoRACoDesignOptions

    @Option(name: .long, help: "LoRA rank (or PHM factor rank)")
    var rank: Int = 16

    @OptionGroup
    var adapter: AdapterTrainingOptions

    @OptionGroup
    var spectral: SpectralVeRATrainingOptions

    @Option(name: .long, help: "Output adapter directory (default ~/.basalt/adapters/<model fingerprint>/<timestamp>)")
    var output: String?

    @Option(name: .long, help: "Write resumable checkpoint every N steps; 0 disables")
    var checkpointEvery: Int = 50

    @Flag(name: .long, help: "Resume an interrupted SFT training run from --output/checkpoint")
    var resume = false

    @Flag(name: .long, help: "Run quality gate check after saving")
    var checkGate = false

    @Option(name: .customLong("dpo-pairs"), help: "Preference pairs JSONL for standalone offline DPO or two-stage SFT -> DPO refinement (#822)")
    var dpoPairs: String?

    @Option(name: .customLong("dpo-beta"), help: "DPO inverse temperature beta (> 0, default 0.1)")
    var dpoBeta: Float = 0.1

    @Option(name: .customLong("max-sharpening-tax"), help: "Maximum relative entropy drop 1 - H/H0 allowed during DPO before aborting (in (0, 1], default 0.8)")
    var maxSharpeningTax: Float = 0.8

    @Option(name: .customLong("min-entropy"), help: "Minimum policy entropy floor in nats allowed during DPO before aborting (>= 0, default 0.05)")
    var minEntropy: Float = 0.05

    @OptionGroup
    var preference: PreferenceTrainingOptions

    @Flag(name: .customLong("grpo"), help: "Train a LoRA adapter with DeepSeekMath GRPO on verifiable tasks (#822)")
    var grpo = false

    @Option(name: .customLong("grpo-group-size"), help: "Rollouts per prompt for GRPO (2...64, default 4)")
    var grpoGroupSize: Int = 4

    @Option(name: .customLong("grpo-beta-kl"), help: "Schulman KL penalty weight for GRPO (>= 0, default 0.04)")
    var grpoBetaKL: Float = 0.04

    @Option(name: .customLong("grpo-rounds"), help: "Number of GRPO rollout/update rounds (1...10000, default 8)")
    var grpoRounds: Int = 8

    @Option(name: .customLong("grpo-tasks"), help: "Number of verifiable arithmetic tasks for GRPO (2...10000, default 8)")
    var grpoTasks: Int = 8

    @Flag(name: .customLong("dapo"), help: "Enable DAPO RLVR upgrades (Clip-Higher 0.28, dynamic sampling, token-level loss, beta-kl 0, overlong shaping) (#1075)")
    var dapo = false

    @Option(name: .customLong("grpo-loss-type"), help: "Policy loss formulation for GRPO: grpo or dapo")
    var grpoLossType: GRPOLossType?

    @Option(name: .customLong("grpo-clip-low"), help: "Lower PPO clip epsilon for GRPO/DAPO in (0, 1) (default 0.2)")
    var grpoClipLow: Float = 0.2

    @Option(name: .customLong("grpo-clip-high"), help: "Upper PPO clip epsilon for Clip-Higher in (0, 1) (defaults to 0.28 under DAPO)")
    var grpoClipHigh: Float?

    @Flag(name: .customLong("grpo-dynamic-sampling"), help: "Resample zero-variance reward groups during GRPO/DAPO")
    var grpoDynamicSampling = false

    @Option(name: .customLong("grpo-overlong-cache"), help: "Soft overlong reward shaping buffer tokens (0 disables)")
    var grpoOverlongCache: Int?

    @Option(name: .customLong("quantized-base-bits"), help: "Quantized base weight bit-width (e.g. 4 or 8) to apply 40x LR scaling policy (#617)")
    var quantizedBaseBits: Int?

    @Option(name: .customLong("adalora-target-rank"), help: "Optional AdaLoRA target average rank for importance-based rank pruning (#617)")
    var adaLoRATargetRank: Int?

    @Option(name: .customLong("stability-telemetry-every"), help: "Sample training stability telemetry every N steps; 0 disables (#861)")
    var stabilityTelemetryEvery: Int = 0

    func validate() throws {
        try optimizerOptions.validate()
        try longLoRA.validate()
        if longLoRA.longLoRAGroupSize != nil && (dataset == nil || dpoPairs != nil || grpo) {
            throw ValidationError("--longlora-group-size requires --dataset without --dpo-pairs or --grpo")
        }
        try validateModes()
        try validatePostTrainingOptions()
        try validateAdaLoRAOptions()
        try validateDAPOOptions()
        try spectral.validate(adapter: adapter, fallbackRank: rank, isPreferenceOrRL: preferencePath != nil || grpo || dapo)
    }

    private var preferencePath: String? { dpoPairs ?? preference.ktoData }

    mutating func run() async throws {
        guard let modelPath = FileManager.default.fileExists(atPath: model) ? model : ModelCache.resolve(repoId: model)?.path else {
            throw ValidationError("Model '\(model)' is not in the local cache; run `basalt models download \(model)` first")
        }
        let resolvedMethod = try adapter.resolveMethod(fallbackRank: rank, adaLoRATargetRank: adaLoRATargetRank)
        if let longLoRAConfig = try longLoRA.resolveConfig(), let dataset {
            try await runLongLoRACorpus(modelPath: modelPath, dataset: dataset, longLoRA: longLoRAConfig, method: resolvedMethod)
            return
        }
        if let customMode = try spectral.resolveCustomMode(adapter: adapter, fallbackRank: rank), let dataset {
            try await runSpectralOrVeRACorpus(modelPath: modelPath, dataset: dataset, mode: customMode)
            return
        }
        if grpo || dapo {
            try await runGRPO(modelPath: modelPath, method: resolvedMethod)
        } else if let dataset, let pairsPath = preferencePath {
            try await runTwoStageSFTDPO(modelPath: modelPath, dataset: dataset, pairsPath: pairsPath, method: resolvedMethod)
        } else if let pairsPath = preferencePath {
            try await runOfflineDPO(modelPath: modelPath, pairsPath: pairsPath, method: resolvedMethod)
        } else if let dataset {
            try await runCorpusSFT(modelPath: modelPath, dataset: dataset, method: resolvedMethod)
        }
    }
}

extension TrainSubcommand {
    private func validateModes() throws {
        let hasPreference = preferencePath != nil
        let useGRPO = grpo || dapo
        if dataset == nil && !hasPreference && !useGRPO {
            throw ValidationError("Provide at least one training mode: --dataset, --dpo-pairs, --kto-data, --grpo, or --dapo")
        }
        if useGRPO && (dataset != nil || hasPreference) {
            throw ValidationError("--grpo/--dapo cannot be combined with --dataset, --dpo-pairs, or --kto-data")
        }
        if resume && dataset == nil {
            throw ValidationError("--resume requires --dataset")
        }
    }

    private func validatePostTrainingOptions() throws {
        try requireValid(dpoBeta.isFinite && dpoBeta > 0 && dpoBeta <= 100, "--dpo-beta must be finite and in (0, 100]")
        try requireValid(maxSharpeningTax.isFinite && maxSharpeningTax > 0 && maxSharpeningTax <= 1, "--max-sharpening-tax must be finite and in (0, 1]")
        try requireValid(minEntropy.isFinite && minEntropy >= 0, "--min-entropy must be finite and >= 0")
        try requireValid((2 ... 64).contains(grpoGroupSize), "--grpo-group-size must be in 2...64")
        try requireValid(grpoBetaKL.isFinite && grpoBetaKL >= 0 && grpoBetaKL <= 100, "--grpo-beta-kl must be finite and in [0, 100]")
        try requireValid((1 ... 10_000).contains(grpoRounds), "--grpo-rounds must be in 1...10000")
        try requireValid((2 ... 10_000).contains(grpoTasks), "--grpo-tasks must be in 2...10000")
        try requireValid(stabilityTelemetryEvery >= 0, "--stability-telemetry-every must be 0 or positive")
        try preference.validate(dpoPairs: dpoPairs)
    }

    private func requireValid(_ condition: Bool, _ message: String) throws {
        guard condition else { throw ValidationError(message) }
    }

    private func validateAdaLoRAOptions() throws {
        if let targetRank = adaLoRATargetRank {
            guard dataset != nil else {
                throw ValidationError("--adalora-target-rank requires --dataset")
            }
            _ = try adapter.resolveMethod(fallbackRank: rank, adaLoRATargetRank: targetRank)
        } else if adapter.adapterMethod == "adalora" {
            guard dataset != nil else {
                throw ValidationError("--adapter-method adalora requires --dataset")
            }
            _ = try adapter.resolveMethod(fallbackRank: rank)
        }
    }

    private func validateDAPOOptions() throws {
        try requireValid(grpoClipLow.isFinite && grpoClipLow > 0 && grpoClipLow < 1, "--grpo-clip-low must be in (0, 1)")
        if let high = grpoClipHigh {
            try requireValid(high.isFinite && high > 0 && high < 1, "--grpo-clip-high must be in (0, 1)")
            try requireValid(high >= grpoClipLow, "--grpo-clip-high must be >= --grpo-clip-low")
        }
        if let cache = grpoOverlongCache {
            try requireValid((0 ... 64).contains(cache), "--grpo-overlong-cache must be in 0...64")
        }
    }

    func buildCorpusRequest(
        dataset: String,
        method: AdapterMethod?,
        effectiveLR: Float,
        outputPath: String?,
        applyOverlay: Bool
    ) -> CorpusTrainRequest {
        var corpus = CorpusSourceSpec(source: dataset, subset: subset, split: split, maxRows: maxRows, includeReasoning: includeReasoning)
        corpus.minPassRate = minPassRate
        corpus.seed = seed
        var request = CorpusTrainRequest(corpus: corpus)
        request.rank = rank
        request.method = method
        request.optimizer = optimizer
        request.optimizerOptions = optimizerOptions.buildOptions()
        (request.iterations, request.batchSize, request.learningRate, request.maxSeqLen) = (iterations, batchSize, effectiveLR, maxSeqLen)
        (request.output, request.checkpointEvery, request.resume, request.applyOverlay) = (outputPath, checkpointEvery, resume, applyOverlay)
        request.dpoPairsPath = preferencePath
        request.quantizedBaseBits = quantizedBaseBits
        request.adaLoRATargetRank = adaLoRATargetRank
        request.stabilityTelemetryEvery = stabilityTelemetryEvery > 0 ? stabilityTelemetryEvery : nil
        return request
    }

    func buildDPOConfig(
        pairsPath: String,
        method: AdapterMethod?,
        effectiveLR: Float,
        outputPath: String?,
        initialAdapterPath: String?
    ) -> OfflineDPOConfig {
        let algorithm = (try? preference.resolvedAlgorithm()) ?? (preference.ktoData != nil ? .kto : .dpo)
        var config = OfflineDPOConfig(
            pairsPath: pairsPath,
            beta: preference.resolvedBeta(defaultBeta: dpoBeta, algorithm: algorithm),
            iterations: iterations,
            learningRate: effectiveLR,
            batchSize: batchSize,
            maxSeqLen: maxSeqLen
        )
        config.algorithm = algorithm
        config.referenceFree = algorithm.isReferenceFree
        config.simpoGamma = preference.simpoGamma
        config.ktoDesirableWeight = preference.ktoDesirableWeight
        config.ktoUndesirableWeight = preference.ktoUndesirableWeight
        config.rank = rank
        config.method = method
        config.optimizer = optimizer
        config.optimizerOptions = optimizerOptions.buildOptions(weightDecay: config.weightDecay)
        config.seed = seed
        config.initialAdapterPath = initialAdapterPath
        config.output = outputPath
        config.applyOverlay = checkGate
        config.gate = checkGate ? GateRequest(heldOut: CorpusTrainRequest.defaultHeldOutPrompts) : nil
        config.stabilityTelemetryEvery = stabilityTelemetryEvery > 0 ? stabilityTelemetryEvery : nil
        config.maxSharpeningTax = maxSharpeningTax
        config.minEntropy = minEntropy
        return config
    }

    func buildGRPOConfig(method: AdapterMethod?, effectiveLR: Float) -> GRPOConfig {
        let resolvedLossType: GRPOLossType = grpoLossType ?? (dapo ? .dapo : .grpo)
        let isDAPO = dapo || resolvedLossType == .dapo
        let resolvedBetaKL = (dapo && grpoBetaKL == 0.04) ? Float(0.0) : grpoBetaKL
        var config = GRPOConfig(
            groupSize: grpoGroupSize,
            betaKL: resolvedBetaKL,
            clipEpsilon: grpoClipLow,
            rounds: grpoRounds,
            learningRate: effectiveLR,
            seed: seed
        )
        config.lossType = resolvedLossType
        config.clipEpsilonHigh = grpoClipHigh ?? (isDAPO ? max(grpoClipLow, 0.28) : nil)
        config.dynamicSampling = grpoDynamicSampling || dapo
        config.overlongCacheLength = grpoOverlongCache ?? (isDAPO ? 16 : 0)
        config.optimizer = optimizer
        config.optimizerOptions = optimizerOptions.buildOptions(weightDecay: config.weightDecay)
        config.tasks = .arithmetic(count: grpoTasks, seed: seed)
        config.rank = rank
        config.method = method
        config.output = output
        config.applyOverlay = checkGate
        config.stabilityTelemetryEvery = stabilityTelemetryEvery > 0 ? stabilityTelemetryEvery : nil
        return config
    }
}

extension TrainSubcommand {
    private func runCorpusSFT(modelPath: String, dataset: String, method: AdapterMethod?) async throws {
        let effectiveLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: learningRate, weightBits: quantizedBaseBits)
        let request = buildCorpusRequest(dataset: dataset, method: method, effectiveLR: effectiveLR, outputPath: output, applyOverlay: checkGate)
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, request] in
            let engine = MLXInferenceEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.trainCorpus(request, lease: nil)
        }
        printCorpusSummary(report)
    }

    private func runOfflineDPO(modelPath: String, pairsPath: String, method: AdapterMethod?) async throws {
        let effectiveLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: learningRate, weightBits: quantizedBaseBits)
        let config = buildDPOConfig(pairsPath: pairsPath, method: method, effectiveLR: effectiveLR, outputPath: output, initialAdapterPath: nil)
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, config] in
            let engine = MLXInferenceEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.trainOfflineDPO(config)
        }
        printDPOSummary(report)
    }

    private func runTwoStageSFTDPO(
        modelPath: String,
        dataset: String,
        pairsPath: String,
        method: AdapterMethod?
    ) async throws {
        let policy = TwoStageSFTDPOPolicy(baseLearningRate: learningRate, dpoLearningRateRatio: 0.2, dpoBeta: dpoBeta, dpoPairsPath: pairsPath)
        let stages = try policy.resolvedStages(weightBits: quantizedBaseBits)
        let sftOutput = output.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath).standardizedFileURL.path + "-sft" }
        let sftRequest = buildCorpusRequest(dataset: dataset, method: method, effectiveLR: stages.sftLR, outputPath: sftOutput, applyOverlay: false)
        let dpoTemplate = buildDPOConfig(pairsPath: pairsPath, method: method, effectiveLR: stages.dpoLR, outputPath: output, initialAdapterPath: nil)
        let (sftReport, dpoReport) = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, sftRequest, dpoTemplate] in
            let engine = MLXInferenceEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            let sft = try await engine.trainCorpus(sftRequest, lease: nil)
            var dpoConfig = dpoTemplate
            dpoConfig.initialAdapterPath = sft.adapterDirectory
            if dpoConfig.output == nil { dpoConfig.output = sft.adapterDirectory.map { "\($0)-dpo" } }
            let dpo = try await engine.trainOfflineDPO(dpoConfig)
            return (sft, dpo)
        }
        printCorpusSummary(sftReport)
        printDPOSummary(dpoReport)
    }

    private func runGRPO(modelPath: String, method: AdapterMethod?) async throws {
        let effectiveLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: learningRate, weightBits: quantizedBaseBits)
        let config = buildGRPOConfig(method: method, effectiveLR: effectiveLR)
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, config] in
            let engine = MLXInferenceEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.trainGRPO(config)
        }
        print("grpo accuracy: \(String(format: "%.3f", report.accuracyBefore)) -> \(String(format: "%.3f", report.accuracyAfter)), updates: \(report.updatesApplied), skipped: \(report.skippedGroups), resamples: \(report.dynamicResamples), mean KL: \(String(format: "%.4f", report.meanKL)), gate: \(report.gatePassed ? "passed" : "failed")")
        if let stability = report.stabilitySummary { print(stability.formattedSummaryLine()) }
        print("adapter: \(report.outputPath)")
    }

    private func printCorpusSummary(_ report: CorpusTrainReport) {
        print("corpus: \(report.fetchedRows) fetched, \(report.keptRows) train, \(report.heldOutRows) held-out")
        print("held-out NLL: \(report.nllBefore.map { String(format: "%.3f", $0) } ?? "-") -> \(report.nllAfter.map { String(format: "%.3f", $0) } ?? "-")")
        if let step = report.resumedAt { print("resumed at step \(step) of \(iterations)") }
        if let stability = report.provenance?.stabilitySummary { print(stability.formattedSummaryLine()) }
        if let curve = report.provenance?.qkClipCurve, let first = curve.first, let last = curve.last {
            let peak = curve.map(\.maxLogit).max() ?? 0
            let clipped = curve.filter { $0.clippedLayers > 0 }.count
            print("qk-clip: steps=\(curve.count) maxLogit=\(String(format: "%.2f", first.maxLogit))->\(String(format: "%.2f", last.maxLogit)) peak=\(String(format: "%.2f", peak)) clippedSteps=\(clipped)")
        }
        if let ranks = report.provenance?.adaLoRARanks, !ranks.isEmpty {
            let values = Array(ranks.values)
            let avg = Double(values.reduce(0, +)) / Double(values.count)
            print("adalora ranks: matrices=\(values.count) avg=\(String(format: "%.2f", avg)) range=\(values.min() ?? 0)...\(values.max() ?? 0)")
        }
        print("adapter: \(report.adapterDirectory ?? "-")")
    }

    private func printDPOSummary(_ report: OfflineDPOReport) {
        let label = ((try? preference.resolvedAlgorithm()) ?? (preference.ktoData != nil ? .kto : .dpo)).rawValue
        print("\(label) margin: \(String(format: "%.3f", report.meanMarginBefore)) -> \(String(format: "%.3f", report.meanMarginAfter)), accuracy: \(String(format: "%.3f", report.preferenceAccuracyBefore)) -> \(String(format: "%.3f", report.preferenceAccuracyAfter)), KL: \(String(format: "%.4f", report.klDivergence))")
        if let before = report.entropyBefore, let after = report.entropyAfter, let tax = report.sharpeningTax {
            print("\(label) entropy: \(String(format: "%.3f", before)) -> \(String(format: "%.3f", after)), sharpening tax: \(String(format: "%.3f", tax))")
        }
        if let stability = report.stabilitySummary { print(stability.formattedSummaryLine()) }
        print("adapter: \(report.outputPath)")
    }
}
