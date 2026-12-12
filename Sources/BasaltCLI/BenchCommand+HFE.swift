import Foundation
import ArgumentParser
import BasaltCore
import BasaltBench

extension HFEModalityFilter: ExpressibleByArgument {}

struct HFEBenchRunCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "run",
        abstract: "Run a standalone benchmark adapter against a running basalt server (e.g. hfe)"
    )

    @Argument(help: "Benchmark adapter ID to run (e.g. hfe, humanitys-first-exam)")
    var adapter: String

    @Option(name: .customLong("url"), help: "Base URL of a running basalt serve server (default: http://127.0.0.1:8080)")
    var url = "http://127.0.0.1:8080"

    @Option(name: .customLong("model"), help: "Model ID or path served by the endpoint")
    var model = "default"

    @Option(name: .customLong("dataset"), help: "Path to local HFE dataset directory or JSONL/CSV file (defaults to built-in 8-prompt smoke set)")
    var dataset: String?

    @Option(name: .customLong("draws"), help: "Independent draws per prompt (default: 6, must be >= 4)")
    var draws = HFEBenchmarkCore.officialDefaultDraws

    @Option(name: .customLong("temperature"), help: "Sampling temperature (default: 1.0 per HFE protocol)")
    var temperature = HFEBenchmarkCore.officialDefaultTemperature

    @Option(name: .customLong("seed"), help: "Base seed for deterministic per-draw seed derivation (default: 42)")
    var seed: UInt64 = 42

    @Option(name: .customLong("modality"), help: "Modality filter: all | text | image (default: all)")
    var modality: HFEModalityFilter = .all

    @Option(name: .customLong("judge"), help: "Judge mode: none | local | <http(s) URL> (default: none)")
    var judge = "none"

    @Option(name: .customLong("judge-model"), help: "Optional model ID for local or remote LLM judge")
    var judgeModel: String?

    @Option(name: .customLong("judge-api-key-env"), help: "Environment variable name holding remote judge API key")
    var judgeAPIKeyEnv: String?

    @Option(name: .customLong("checkpoint"), help: "Resumable JSONL checkpoint file path for long 544x6 runs")
    var checkpoint: String?

    @Option(name: .customLong("max-tokens"), help: "Maximum completion tokens per draw (default: 1024)")
    var maxTokens = 1024

    @Option(name: .customLong("limit-families"), help: "Optional cap on number of families evaluated (smoke/debug)")
    var limitFamilies: Int?

    @Option(name: .customLong("subset"), help: "Explicit subset tag recorded in scorecard and submission bundle (e.g. hfe-text-only, hfe-smoke)")
    var subset: String?

    @Option(name: [.customLong("output"), .customLong("out")], help: "Write BenchmarkRunArtifact JSON to this file")
    var outputPath: String?

    @Option(name: .customLong("submit-out"), help: "Optional directory to also export a verified kaggle-hfe dry-run submission bundle")
    var submitOut: String?

    @Flag(name: .customLong("stream"), help: "Stream completions to measure per-draw TTFT")
    var stream = false

    @Flag(name: .customLong("json"), help: "Emit HFEScorecard as JSON to stdout")
    var json = false

    mutating func validate() throws {
        try validateAdapterAndURL()
        try validateSamplingBounds()
        try validateJudgeOptions()
    }

    func run() async throws {
        guard let baseURL = URL(string: url) else {
            throw ValidationError("invalid --url '\(url)'")
        }
        let apiKey = ProcessInfo.processInfo.environment["BASALT_API_KEY"]
        let endpoint = BenchmarkEndpoint.live(baseURL: baseURL, apiKey: apiKey)
        let context = buildContext(endpoint: endpoint)
        let started = ContinuousClock.now
        let result = try await HFEBenchmarkAdapter(id: adapter.lowercased()).evaluate(context: context)
        let elapsed = started.duration(to: ContinuousClock.now)
        let wallSeconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
        let artifact = buildArtifact(output: result.output, wallSeconds: wallSeconds)
        try persistOutputs(artifact: artifact, scorecard: result.scorecard)
        try printResult(artifact: artifact, scorecard: result.scorecard)
    }
}

extension HFEBenchRunCommand {
    func validateAdapterAndURL() throws {
        let norm = adapter.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard norm == "hfe" || norm == "humanitys-first-exam" else {
            throw ValidationError("unsupported standalone runner adapter '\(adapter)'; currently supported: hfe, humanitys-first-exam")
        }
        guard Self.isValidHTTPURL(url) else {
            throw ValidationError("invalid --url '\(url)': expected http(s) URL with host")
        }
    }

    func validateSamplingBounds() throws {
        guard draws >= HFEBenchmarkCore.officialPassK else {
            throw ValidationError("--draws must be >= \(HFEBenchmarkCore.officialPassK) for pass^4, got \(draws)")
        }
        guard temperature.isFinite, (0.0 ... 2.0).contains(temperature) else {
            throw ValidationError("--temperature must be finite and in 0...2, got \(temperature)")
        }
        guard seed <= UInt64(Int.max) else {
            throw ValidationError("--seed must be <= \(Int.max), got \(seed)")
        }
        guard maxTokens >= 16 else {
            throw ValidationError("--max-tokens must be >= 16, got \(maxTokens)")
        }
        if let limitFamilies, limitFamilies < 1 {
            throw ValidationError("--limit-families must be >= 1, got \(limitFamilies)")
        }
    }

    func validateJudgeOptions() throws {
        if let judgeAPIKeyEnv, let issue = BenchmarkSecretGuard.apiKeyEnvIssue(judgeAPIKeyEnv, path: "--judge-api-key-env") {
            throw ValidationError(issue.message)
        }
        let lowerJudge = judge.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if lowerJudge != "none", lowerJudge != "local", !Self.isValidHTTPURL(judge) {
            throw ValidationError("invalid --judge '\(judge)': expected none, local, or http(s) URL")
        }
    }

    static func isValidHTTPURL(_ raw: String) -> Bool {
        guard let parsed = URL(string: raw),
              let scheme = parsed.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let host = parsed.host, !host.isEmpty else {
            return false
        }
        return true
    }

    func buildContext(endpoint: BenchmarkEndpoint) -> BenchmarkTaskContext {
        var params: [String: ComposeScalar] = [
            "draws": .int(draws),
            "temperature": .double(temperature),
            "seed": .int(Int(seed)),
            "modality": .string(modality.rawValue),
            "max_tokens": .int(maxTokens),
            "judge": .string(judge),
            "stream": .bool(stream),
        ]
        if let judgeModel { params["judge_model"] = .string(judgeModel) }
        if let judgeAPIKeyEnv { params["judge_api_key_env"] = .string(judgeAPIKeyEnv) }
        if let checkpoint { params["checkpoint"] = .string(checkpoint) }
        if let limitFamilies { params["limit_families"] = .int(limitFamilies) }
        if let subset { params["subset_tag"] = .string(subset) }
        let task = BenchmarkTaskSpec(
            adapter: adapter.lowercased(),
            dataset: dataset,
            target: "model:\(model)",
            params: params
        )
        let spec = ComposeSpec(name: "hfe-cli", models: [model: ComposeSpec.Model(source: .local(model))], answer: model)
        return BenchmarkTaskContext(
            spec: spec,
            suiteName: "hfe",
            task: task,
            defaults: BenchmarkDefaultsSpec(seed: seed, temperature: temperature),
            endpoint: endpoint
        )
    }

    func buildArtifact(output: BenchmarkAdapterOutput, wallSeconds: Double) -> BenchmarkRunArtifact {
        let runID = "hfe-\(Int(Date().timeIntervalSince1970))"
        var manifest = BenchmarkManifest(
            runID: runID,
            composeName: model,
            suite: "hfe",
            seed: seed,
            temperature: temperature,
            endpoint: url
        )
        manifest.adapters = [adapter.lowercased()]
        manifest.targets = ["model:\(model)"]
        let ramGB = Int(ProcessInfo.processInfo.physicalMemory / 1_073_741_824)
        var provenance = BasaltProvenance(
            gitCommit: ComposeCommand.Bench.currentGitCommit(),
            composeSHA256: BasaltProvenance.sha256Hex("hfe:\(model):\(dataset ?? "smoke")"),
            chip: SystemProfiler.detectChipModel(),
            unifiedMemoryGB: ramGB
        )
        provenance.wallClockSeconds = wallSeconds
        let scorecard = BenchmarkScorecard.evaluate(metrics: output.metrics, gates: nil, samples: output.samples)
        return BenchmarkRunArtifact(manifest: manifest, provenance: provenance, scorecard: scorecard, samples: output.samples)
    }

    func persistOutputs(artifact: BenchmarkRunArtifact, scorecard: HFEScorecard) throws {
        if let outputPath {
            let expanded = (outputPath as NSString).expandingTildeInPath
            let encoder = Self.makeEncoder()
            let data = try encoder.encode(artifact)
            try BenchCommand.Monitorability.writeReport(data, to: expanded)
        }
        if let submitOut {
            let dest = URL(fileURLWithPath: (submitOut as NSString).expandingTildeInPath, isDirectory: true)
            let submitSpec = BenchmarkSubmitSpec(target: .kaggleHFE, subset: subset ?? scorecard.subsetTag)
            _ = try BenchmarkSubmitter.exportDryRun(target: .kaggleHFE, artifact: artifact, submit: submitSpec, outputDirectory: dest)
        }
    }

    func printResult(artifact: BenchmarkRunArtifact, scorecard: HFEScorecard) throws {
        if json {
            let encoded = try Self.makeEncoder().encode(scorecard)
            print(String(decoding: encoded, as: UTF8.self))
            return
        }
        let plan = SubmissionFormatter.build(
            target: .kaggleHFE,
            artifact: artifact,
            submit: BenchmarkSubmitSpec(target: .kaggleHFE, subset: subset ?? scorecard.subsetTag)
        )
        if let md = plan.files.first(where: { $0.relativePath == "scorecard.md" }) {
            print(String(decoding: md.data, as: UTF8.self))
        }
    }

    static func makeEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan"
        )
        return encoder
    }
}
