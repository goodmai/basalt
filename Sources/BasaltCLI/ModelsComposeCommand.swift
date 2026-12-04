import ArgumentParser
import BasaltBench
import BasaltCore
import BasaltInference
import Foundation

enum AdapterComposeMode: String, ExpressibleByArgument, CaseIterable, Sendable {
    case blockStack = "block-stack"
    case taskArithmetic = "task-arithmetic"
    case ties
    case dareLinear = "dare-linear"
    case dareTies = "dare-ties"
    case cat
    case moe
}

struct ComposeAdaptersSubcommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "compose",
        abstract: "Compose or merge LoRA adapters (block-stack, task-arithmetic, TIES, DARE-TIES, CAT LoRA Soups, MoE-LoRA) (#1075)"
    )

    @Argument(help: "Model repo id from the local cache, or a local model directory")
    var model: String

    @Option(name: .customLong("adapter"), help: "Adapter spec as [name=]<path>[:weight] (repeatable)")
    var adapters: [String] = []

    @Option(name: .long, help: "Composition mode: block-stack, task-arithmetic, ties, dare-linear, dare-ties, cat, or moe")
    var mode: AdapterComposeMode = .blockStack

    @Option(name: .long, help: "TIES top-k magnitude density in (0, 1] (default 0.2)")
    var density: Float = 0.2

    @Option(name: .customLong("dare-drop-rate"), help: "DARE random drop rate in [0, 1) (default 0.5)")
    var dareDropRate: Float = 0.5

    @Option(name: .long, help: "Post-merge scaling lambda (default 1.0)")
    var lambda: Float = 1.0

    @Option(name: .customLong("svd-rank"), help: "Optional SVD projection rank for merged LoRA adapters")
    var svdRank: Int?

    @Option(name: .customLong("cat-dataset"), help: "Calibration JSONL file for --mode cat")
    var catDataset: String?

    @Option(name: .customLong("cat-iterations"), help: "CAT calibration iterations (default 20)")
    var catIterations: Int = 20

    @Option(name: .customLong("moe-top-k"), help: "Active experts per token for --mode moe")
    var moeTopK: Int?

    @Option(name: .long, help: "Deterministic seed for DARE masks, CAT batching, and MoE router init")
    var seed: UInt64 = 42

    @Option(name: .long, help: "Output directory for the composed adapter")
    var output: String

    func validate() throws {
        let minSources = mode == .moe ? 2 : 1
        guard adapters.count >= minSources else {
            throw ValidationError("--mode \(mode.rawValue) requires at least \(minSources) --adapter entry")
        }
        let parsed = try resolveSources()
        var names = Set<String>()
        for source in parsed where !names.insert(source.name).inserted {
            throw ValidationError("duplicate adapter name '\(source.name)'")
        }
        try validateModeOptions(sourceCount: parsed.count)
    }

    func resolveSources() throws -> [SuperAdapterSpec.Source] {
        try adapters.enumerated().map { index, raw in
            try Self.parseSource(raw, index: index)
        }
    }

    func resolveMergeStrategy() -> AdapterMergeStrategy {
        switch mode {
        case .blockStack, .cat, .moe: .blockStack
        case .taskArithmetic: .taskArithmetic(scale: lambda, svdRank: svdRank)
        case .ties: .ties(density: density, scalingLambda: lambda, svdRank: svdRank)
        case .dareLinear: .dareLinear(dropRate: dareDropRate, scalingLambda: lambda, seed: seed, svdRank: svdRank)
        case .dareTies: .dareTies(density: density, dropRate: dareDropRate, scalingLambda: lambda, seed: seed, svdRank: svdRank)
        }
    }

    mutating func run() async throws {
        guard let modelPath = FileManager.default.fileExists(atPath: model) ? model : ModelCache.resolve(repoId: model)?.path else {
            throw ValidationError("Model '\(model)' is not in the local cache; run `basalt models download \(model)` first")
        }
        let sources = try resolveSources()
        let outDir = URL(fileURLWithPath: (output as NSString).expandingTildeInPath)
        let plan = ComposePlan(
            mode: mode,
            strategy: resolveMergeStrategy(),
            catDataset: catDataset,
            catConfig: CATSoupConfig(iterations: catIterations, seed: seed),
            moeTopK: moeTopK,
            seed: seed
        )
        try await GPULock.withLock(timeout: .seconds(300)) { [modelPath, sources, outDir, plan] in
            let engine = MLXInferenceEngine()
            let orchestrator = ModelOrchestratorActor(engine: engine)
            defer { await orchestrator.shutdown() }
            try await orchestrator.loadModel(path: modelPath)
            try await Self.executeComposition(engine: engine, plan: plan, sources: sources, outDir: outDir)
        }
        print("composed (\(mode.rawValue)) adapter saved to \(outDir.path)")
    }
}

private struct ComposePlan: Sendable {
    let mode: AdapterComposeMode
    let strategy: AdapterMergeStrategy
    let catDataset: String?
    let catConfig: CATSoupConfig
    let moeTopK: Int?
    let seed: UInt64
}

extension ComposeAdaptersSubcommand {
    private func validateModeOptions(sourceCount: Int) throws {
        do {
            try resolveMergeStrategy().validate(prefix: "compose")
        } catch {
            throw ValidationError(error.localizedDescription)
        }
        if mode == .cat {
            guard catDataset != nil else { throw ValidationError("--mode cat requires --cat-dataset <jsonl>") }
            do {
                try CATSoupConfig(iterations: catIterations, seed: seed).validate(prefix: "cat")
            } catch {
                throw ValidationError(error.localizedDescription)
            }
        }
        if let moeTopK {
            guard (1 ... sourceCount).contains(moeTopK) else {
                throw ValidationError("--moe-top-k must be in 1...\(sourceCount)")
            }
        }
    }

    static func parseSource(_ raw: String, index: Int) throws -> SuperAdapterSpec.Source {
        let name: String
        let remainder: String
        if let eq = raw.firstIndex(of: "=") {
            name = String(raw[..<eq]).trimmingCharacters(in: .whitespacesAndNewlines)
            remainder = String(raw[raw.index(after: eq)...])
        } else {
            name = "adapter-\(index)"
            remainder = raw
        }
        var pathPart = remainder
        var weight: Float = 1.0
        if let colon = remainder.lastIndex(of: ":"),
           let parsedWeight = Float(remainder[remainder.index(after: colon)...]),
           parsedWeight.isFinite {
            pathPart = String(remainder[..<colon])
            weight = parsedWeight
        }
        let expanded = (pathPart as NSString).expandingTildeInPath
        guard !name.isEmpty, !expanded.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw ValidationError("Invalid --adapter '\(raw)'; expected [name=]<path>[:weight]")
        }
        return SuperAdapterSpec.Source(name: name, directory: URL(fileURLWithPath: expanded), weight: weight)
    }

    private static func executeComposition(
        engine: MLXInferenceEngine,
        plan: ComposePlan,
        sources: [SuperAdapterSpec.Source],
        outDir: URL
    ) async throws {
        switch plan.mode {
        case .blockStack, .taskArithmetic, .ties, .dareLinear, .dareTies:
            try await engine.composeAdapters(sources: sources, strategy: plan.strategy, outputDirectory: outDir)
        case .cat:
            guard let catPath = plan.catDataset else {
                throw BasaltError.invalidRequestStructure(details: "cat: missing calibration dataset")
            }
            let examples = try AdapterCalibrationLoader.load(from: catPath)
            _ = try await engine.calibrateCATAdapters(
                sources: sources, calibrationExamples: examples, config: plan.catConfig, outputDirectory: outDir
            )
        case .moe:
            try await engine.composeMoELoRA(sources: sources, topK: plan.moeTopK, seed: plan.seed, outputDirectory: outDir)
        }
    }
}
