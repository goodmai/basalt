import ArgumentParser
import BasaltCore
import BasaltInference
import Foundation

struct TrainJepaSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "train-jepa",
        abstract: "Train a JEPA LoRA adapter and projector on a multi-view dataset"
    )

    @Argument(help: "Model repo id from the local cache, or a local model directory")
    var model: String

    @Option(name: .long, help: "JSONL file: one scene per line, a string array or {\"views\": [...]} with at least two views")
    var dataset: String?

    @Option(name: .long, help: "BEIR directory (corpus.jsonl, queries.jsonl, qrels/train.tsv): train on one [query, passage] scene per positive train qrel instead of --dataset")
    var viewsFromQrels: String?

    @Option(name: .long, help: "New output directory for adapters.safetensors and jepa_projector.safetensors (default: ~/.basalt/adapters)")
    var output: String?

    @Option(name: .long, help: "Training iterations")
    var iterations: Int = 100

    @Option(name: .long, help: "LoRA rank")
    var rank: Int = 16

    @Option(name: .long, help: "Maximum tokens per view")
    var maxSeqLen: Int = 64

    @Option(name: .long, help: "Scenes per batch, eight views each")
    var batchSize: Int = 256

    @Option(name: .long, help: "LoRA on the top N transformer layers only (default: every layer)")
    var loraTopLayers: Int?

    @Option(name: .long, help: "Weight of SIGReg on the served embedding (mean-pooled, L2-normalized, centred and scaled per batch); 0 leaves it off")
    var servedSigreg: Float = 0

    @OptionGroup
    var optimizerOptions: OptimizerTrainingOptions

    var optimizer: TrainingOptimizerKind { optimizerOptions.optimizer }

    func validate() throws {
        guard (dataset == nil) != (viewsFromQrels == nil) else { throw ValidationError("Pass exactly one of --dataset and --views-from-qrels") }
    }

    static func writeViews(beir directory: String) throws -> String {
        let root = URL(fileURLWithPath: (directory as NSString).expandingTildeInPath)
        func read(_ path: String) throws -> String { try String(contentsOf: root.appending(path: path), encoding: .utf8) }
        let pairs = BEIRData.viewPairs(
            queries: BEIRData.texts(jsonl: try read("queries.jsonl")), corpus: BEIRData.texts(jsonl: try read("corpus.jsonl")),
            qrels: BEIRData.qrels(tsv: try read("qrels/train.tsv")))
        guard !pairs.isEmpty else { throw ValidationError("\(directory)/qrels/train.tsv names no query and passage found in queries.jsonl and corpus.jsonl") }
        let url = FileManager.default.temporaryDirectory.appending(path: "basalt-jepa-views-\(UUID().uuidString).jsonl")
        try BEIRData.jsonLines(pairs).write(to: url, atomically: true, encoding: .utf8)
        print("views: \(pairs.count) query-passage scenes from \(directory) in \(url.path)")
        return url.path
    }

    mutating func run() async throws {
        guard let modelPath = FileManager.default.fileExists(atPath: model) ? model : ModelCache.resolve(repoId: model)?.path else {
            throw ValidationError("Model '\(model)' is not in the local cache; run `basalt models download \(model)` first")
        }
        let views = try viewsFromQrels.map(Self.writeViews)
        defer { if let views { try? FileManager.default.removeItem(atPath: views) } }
        let datasetPath = views ?? dataset ?? ""
        let engine = MLXInferenceEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        defer { await orchestrator.shutdown() }
        try await orchestrator.loadModel(path: modelPath)
        var request = LeJEPATrainRequest(datasetPath: datasetPath, iterations: iterations)
        (request.output, request.rank, request.batchSize, request.maxSeqLen, request.optimizer) = (output, rank, batchSize, maxSeqLen, optimizer)
        (request.loraTopLayers, request.servedSigReg) = (loraTopLayers, servedSigreg)
        request.optimizerOptions = try optimizerOptions.resolve(weightDecay: request.weightDecay)
        let report = try await engine.trainJEPA(request)
        print("adapter: \(report.adapterDirectory ?? "-")")
        print("projector: \(report.projectorPath ?? "-")")
        print("loss: \(report.losses.first ?? .nan) -> \(report.losses.last ?? .nan)")
        if let served = report.servedSigRegLosses { print("served SIGReg: \(served.first ?? .nan) -> \(served.last ?? .nan)") }
        print("embedding rank: \(report.embeddingRankBefore.map(String.init) ?? "-") -> \(report.embeddingRankAfter.map(String.init) ?? "-")")
    }
}
