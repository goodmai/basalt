import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct TrainStepJepaSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "train-stepjepa",
        abstract: "Train single-backbone StepJEPA latent reasoning roles, step predictor, and halting gate"
    )

    @Argument(help: "Model repo id from the local cache, or a local model directory")
    var model: String

    @Option(name: .long, help: "JSONL file with {\"context\": ..., \"steps\": [...], \"answer\": ...} rows")
    var dataset: String

    @Option(name: .long, help: "Output directory for adapters.safetensors, stepjepa_config.json, and stepjepa_weights.safetensors")
    var output: String?

    @Option(name: .long, help: "Training iterations")
    var iterations: Int = 50

    @Option(name: .long, help: "LoRA rank")
    var rank: Int = 8

    @Option(name: .customLong("max-latent-steps"), help: "Maximum latent prediction steps per sample")
    var maxLatentSteps: Int = 8

    @Option(name: .customLong("max-seq-len"), help: "Maximum tokens per segment")
    var maxSeqLen: Int = 128

    @Option(name: .customLong("lambda-jepa"), help: "StepJEPA transition loss weight")
    var lambdaJEPA: Float = 1.0

    @Option(name: .customLong("lambda-sigreg"), help: "SIGReg anti-collapse loss weight")
    var lambdaSigReg: Float = 0.04

    @Option(name: .customLong("ema-decay"), help: "EMA target step-encoder decay in [0, 1)")
    var emaDecay: Float = 0.99

    @Option(name: .customLong("photon-transition-weight"), help: "PHOTON-16x hierarchical transition loss weight")
    var photonTransitionWeight: Float = 0.0

    @OptionGroup
    var optimizerOptions: OptimizerTrainingOptions

    func validate() throws {
        _ = try makeRequest().validated()
    }

    mutating func run() async throws {
        let modelPath = try PlatonicCLIHelper.resolveModelPath(model)
        let engine = MLXInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        defer { await orchestrator.shutdown() }
        try await orchestrator.loadModel(path: modelPath)
        let report = try await engine.trainStepJEPA(makeRequest())
        print("adapter: \(report.adapterDirectory ?? "-")")
        print("config: \(report.configPath ?? "-")")
        print("weights: \(report.weightsPath ?? "-")")
        print("loss: \(report.losses.first ?? .nan) -> \(report.losses.last ?? .nan)")
        print("sigreg: \(report.sigRegLosses.first ?? .nan) -> \(report.sigRegLosses.last ?? .nan)")
        print("mean halt p: \(String(format: "%.3f", report.meanHaltProbability))")
        if let before = report.effectiveRankBefore, let after = report.effectiveRankAfter {
            print("effective rank: \(String(format: "%.2f", before)) -> \(String(format: "%.2f", after))")
        }
        print("rank-collapse guard: \(report.rankCollapseGuardTriggered ? "triggered" : "ok")")
    }

    private func makeRequest() throws -> StepJEPATrainRequest {
        var req = StepJEPATrainRequest(datasetPath: dataset, iterations: iterations)
        req.output = output
        req.rank = rank
        req.maxLatentSteps = maxLatentSteps
        req.maxSeqLen = maxSeqLen
        req.lambdaJEPA = lambdaJEPA
        req.lambdaSigReg = lambdaSigReg
        req.emaDecay = emaDecay
        req.photonTransitionWeight = photonTransitionWeight
        req.optimizer = optimizerOptions.optimizer
        req.optimizerOptions = try optimizerOptions.resolve(weightDecay: req.weightDecay)
        return req
    }
}
