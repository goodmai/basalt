import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import Foundation

extension AdapterInitMethod: ExpressibleByArgument {}

struct SpectralVeRATrainingOptions: ParsableArguments {
    @Option(name: .customLong("adapter-init"), help: "LoRA initialization method: standard, pissa or olora")
    var adapterInit: AdapterInitMethod = .standard

    @Option(name: .customLong("vera-rank"), help: "VeRA shared random projection rank r (requires --adapter-method vera or implies vera)")
    var veraRank: Int?

    @Option(name: .customLong("vera-d-initial"), help: "VeRA initial scaling vector d value (default 0.1)")
    var veraDInitial: Float = 0.1

    @Option(name: .customLong("vera-seed"), help: "Deterministic seed for shared frozen VeRA random projections")
    var veraSeed: UInt64 = 42

    var requestsVeRA: Bool {
        veraRank != nil || veraDInitial != 0.1 || veraSeed != 42
    }

    func isVeRAMethod(_ adapter: AdapterTrainingOptions) -> Bool {
        adapter.adapterMethod == "vera" || (adapter.adapterMethod == nil && requestsVeRA)
    }

    func validate(adapter: AdapterTrainingOptions, fallbackRank: Int, isPreferenceOrRL: Bool) throws {
        if isVeRAMethod(adapter) {
            try validateVeRA(adapter: adapter, fallbackRank: fallbackRank, isPreferenceOrRL: isPreferenceOrRL)
            return
        }
        if adapterInit != .standard {
            try validateSpectralInit(adapter: adapter, isPreferenceOrRL: isPreferenceOrRL)
        }
    }

    private func validateVeRA(adapter: AdapterTrainingOptions, fallbackRank: Int, isPreferenceOrRL: Bool) throws {
        if let method = adapter.adapterMethod, method != "vera" {
            throw ValidationError("--vera-* options require --adapter-method vera")
        }
        try rejectPHMAndOFT(adapter: adapter, prefix: "--adapter-method vera")
        if adapterInit != .standard {
            throw ValidationError("--adapter-method vera cannot be combined with --adapter-init \(adapterInit.rawValue)")
        }
        if isPreferenceOrRL {
            throw ValidationError("--adapter-method vera is supported for SFT (--dataset) training only")
        }
        if adapter.hasImpliedLoRA {
            throw ValidationError("--lora-alpha and --rslora cannot be combined with --adapter-method vera")
        }
        let config = resolvedVeRAConfig(fallbackRank: fallbackRank)
        do {
            try config.validate(prefix: "vera")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
    }

    private func validateSpectralInit(adapter: AdapterTrainingOptions, isPreferenceOrRL: Bool) throws {
        let prefix = "--adapter-init \(adapterInit.rawValue)"
        if let method = adapter.adapterMethod, method != "lora" {
            throw ValidationError("\(prefix) requires lora adapter method")
        }
        try rejectPHMAndOFT(adapter: adapter, prefix: prefix)
        if isPreferenceOrRL {
            throw ValidationError("\(prefix) is supported for SFT (--dataset) training only")
        }
    }

    private func rejectPHMAndOFT(adapter: AdapterTrainingOptions, prefix: String) throws {
        let hasOFT = adapter.oftBlockShared || adapter.oftBlockSize != 16
            || adapter.oftParameterization != OrthogonalParameterization.cayley.rawValue
        if hasOFT {
            throw ValidationError("\(prefix) cannot be combined with OFT options")
        }
        if adapter.phmIndependentBasis || adapter.phmDim != 8 {
            throw ValidationError("\(prefix) cannot be combined with PHM options")
        }
    }

    func resolvedVeRAConfig(fallbackRank: Int) -> VeRAConfig {
        VeRAConfig(
            rank: veraRank ?? fallbackRank,
            dInitial: veraDInitial,
            scale: 1.0,
            seed: veraSeed
        )
    }

    func resolveCustomMode(adapter: AdapterTrainingOptions, fallbackRank: Int) throws -> SpectralVeRATrainMode? {
        if isVeRAMethod(adapter) {
            let config = resolvedVeRAConfig(fallbackRank: fallbackRank)
            do {
                try config.validate(prefix: "vera")
            } catch {
                throw ValidationError(error.localizedDescription)
            }
            return .vera(config)
        }
        if adapterInit != .standard {
            let scale = try adapter.resolvedLoRAScale(rank: fallbackRank)
            return .spectral(rank: fallbackRank, scale: scale, initMethod: adapterInit, layers: nil)
        }
        return nil
    }
}

extension TrainSubcommand {
    func runSpectralOrVeRACorpus(modelPath: String, dataset: String, mode: SpectralVeRATrainMode) async throws {
        let effectiveLR = try QuantizedLRPolicy.effectiveLearningRate(baseLR: learningRate, weightBits: quantizedBaseBits)
        var request = buildCorpusRequest(
            dataset: dataset,
            method: mode.adapterMethod,
            effectiveLR: effectiveLR,
            outputPath: output,
            applyOverlay: checkGate
        )
        switch mode {
        case .spectral(_, _, let initMethod, _):
            request.adapterInit = initMethod
        case .vera(let config):
            request.veraConfig = config
        }
        let report = try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, request, mode] in
            let engine = MLXInferenceEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            return try await engine.trainCorpusSpectralOrVeRA(request, mode: mode, lease: nil)
        }
        print("corpus: \(report.fetchedRows) fetched, \(report.keptRows) train, \(report.heldOutRows) held-out")
        print("held-out NLL: \(report.nllBefore.map { String(format: "%.3f", $0) } ?? "-") -> \(report.nllAfter.map { String(format: "%.3f", $0) } ?? "-")")
        if let stability = report.provenance?.stabilitySummary { print(stability.formattedSummaryLine()) }
        print("adapter: \(report.adapterDirectory ?? "-")")
    }
}
