import Foundation
import BasaltCore

public struct HFERunOptions: Sendable, Equatable {
    public var draws: Int
    public var passK: Int
    public var temperature: Double
    public var seed: UInt64
    public var modality: HFEModalityFilter
    public var maxTokens: Int
    public var judgeMode: HFEJudgeMode
    public var checkpointPath: String?
    public var explicitSubsetTag: String?
    public var limitFamilies: Int?
    public var stream: Bool

    public init(
        draws: Int = HFEBenchmarkCore.officialDefaultDraws,
        passK: Int = HFEBenchmarkCore.officialPassK,
        temperature: Double = HFEBenchmarkCore.officialDefaultTemperature,
        seed: UInt64 = 42,
        modality: HFEModalityFilter = .all
    ) {
        self.draws = draws
        self.passK = passK
        self.temperature = temperature
        self.seed = seed
        self.modality = modality
        self.maxTokens = 1024
        self.judgeMode = .none
        self.checkpointPath = nil
        self.explicitSubsetTag = nil
        self.limitFamilies = nil
        self.stream = false
    }

    public static func from(context: BenchmarkTaskContext) throws -> HFERunOptions {
        let params = context.task.params
        let draws = params["draws"]?.intValue ?? HFEBenchmarkCore.officialDefaultDraws
        let passK = params["pass_k"]?.intValue ?? HFEBenchmarkCore.officialPassK
        guard draws >= passK, passK >= 1 else {
            throw BenchmarkError.invalidResponse("HFE requires draws >= pass_k >= 1, got draws=\(draws), pass_k=\(passK)")
        }
        let temperature = params["temperature"]?.doubleValue ?? HFEBenchmarkCore.officialDefaultTemperature
        guard temperature.isFinite, (0.0 ... 2.0).contains(temperature) else {
            throw BenchmarkError.invalidResponse("HFE temperature must be finite in 0...2, got \(temperature)")
        }
        let rawModality = params["modality"]?.stringValue?.lowercased() ?? "all"
        guard let modality = HFEModalityFilter(rawValue: rawModality) else {
            throw BenchmarkError.invalidResponse("invalid HFE modality '\(rawModality)'; expected all, text, or image")
        }
        let maxTokens = max(16, params["max_tokens"]?.intValue ?? 1024)
        let judgeMode = try resolveJudgeMode(params: params, fallbackModel: context.resolvedModelName)
        let checkpoint = params["checkpoint"]?.stringValue
        let subsetTag = params["subset_tag"]?.stringValue ?? (modality == .text ? "hfe-text-only" : nil)
        let limitFamilies = params["limit_families"]?.intValue
        let stream = params["stream"]?.boolValue ?? false
        var opts = HFERunOptions(
            draws: draws,
            passK: passK,
            temperature: temperature,
            seed: context.seed,
            modality: modality
        )
        opts.maxTokens = maxTokens
        opts.judgeMode = judgeMode
        opts.checkpointPath = checkpoint
        opts.explicitSubsetTag = subsetTag
        opts.limitFamilies = limitFamilies
        opts.stream = stream
        return opts
    }

    private static func resolveJudgeMode(params: [String: ComposeScalar], fallbackModel: String) throws -> HFEJudgeMode {
        let raw = params["judge"]?.stringValue?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "none"
        let lower = raw.lowercased()
        if lower.isEmpty || lower == "none" { return .none }
        if lower == "local" {
            let model = params["judge_model"]?.stringValue ?? fallbackModel
            return .local(model: model)
        }
        guard let url = URL(string: raw),
              let scheme = url.scheme?.lowercased(),
              (scheme == "http" || scheme == "https"),
              let host = url.host, !host.isEmpty else {
            throw BenchmarkError.invalidResponse("invalid HFE judge '\(raw)'; expected none, local, or http(s) URL")
        }
        var apiKey: String?
        if let envName = params["judge_api_key_env"]?.stringValue, !envName.isEmpty {
            if let issue = BenchmarkSecretGuard.apiKeyEnvIssue(envName, path: "judge_api_key_env") {
                throw BenchmarkError.invalidResponse(issue.message)
            }
            apiKey = ProcessInfo.processInfo.environment[envName]
        }
        let model = params["judge_model"]?.stringValue ?? fallbackModel
        return .remote(url: url, model: model, apiKey: apiKey)
    }
}

public struct HFEBenchmarkAdapter: BenchmarkAdapter {
    public let id: String
    public let tier = BenchmarkAdapterTier.pureSwift
    public let summary = "Humanity's First Exam (HFE) multimodal pass^4 reliability-floor benchmark (6 draws @ T=1.0, zero system prompt/tools)"
    public var defaultSubmissionTarget: SubmissionTarget? { .kaggleHFE }

    public init(id: String = "hfe") {
        self.id = id
    }

    public func run(context: BenchmarkTaskContext) async throws -> BenchmarkAdapterOutput {
        try await evaluate(context: context).output
    }

    public func evaluate(
        context: BenchmarkTaskContext,
        judgeEndpointOverride: BenchmarkEndpoint? = nil
    ) async throws -> (scorecard: HFEScorecard, output: BenchmarkAdapterOutput) {
        let options = try HFERunOptions.from(context: context)
        let (prompts, datasetRoot) = try HFEDatasetLoader.load(
            from: context.task.dataset,
            modality: options.modality,
            limitFamilies: options.limitFamilies
        )
        let checkpoint = options.checkpointPath.map { HFECheckpointStore(fileURL: URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath)) }
        if let checkpoint { _ = try await checkpoint.loadExisting() }
        let judge: HFEJudgeClient
        if let judgeEndpointOverride {
            judge = HFEJudgeClient(mode: options.judgeMode, endpoint: judgeEndpointOverride)
        } else {
            judge = HFEJudgeClient(mode: options.judgeMode, localEndpoint: context.endpoint)
        }
        let runtime = HFERuntimeContext(
            datasetRoot: datasetRoot,
            options: options,
            taskContext: context,
            checkpoint: checkpoint,
            judge: judge
        )
        let draws = try await executeDraws(prompts: prompts, runtime: runtime)
        let scorecard = HFEBenchmarkCore.score(
            draws: draws,
            k: options.passK,
            expectedDrawsPerPrompt: options.draws,
            explicitSubsetTag: options.explicitSubsetTag
        )
        let samples = buildSampleRecords(draws: draws, prompts: prompts, context: context, scorecard: scorecard)
        var metrics = HFEBenchmarkCore.metricsDictionary(from: scorecard)
        metrics["p50_ms"] = BenchmarkStats.percentile(draws.map(\.latencyMs), 0.5)
        let ttfts = draws.compactMap(\.ttftMs)
        if !ttfts.isEmpty { metrics["ttft_ms"] = BenchmarkStats.percentile(ttfts, 0.5) }
        if let peakGB = await fetchPeakGB(endpoint: context.endpoint) { metrics["peak_gb"] = peakGB }
        return (scorecard, BenchmarkAdapterOutput(samples: samples, metrics: metrics))
    }

    public static func buildDrawPayload(
        item: HFEPromptItem,
        model: String,
        options: HFERunOptions,
        seed: UInt64,
        imageDataURI: String?
    ) -> [String: Any] {
        let userContent: Any
        if let imageDataURI {
            userContent = [
                ["type": "text", "text": item.prompt],
                ["type": "image_url", "image_url": ["url": imageDataURI]],
            ]
        } else {
            userContent = item.prompt
        }
        var payload: [String: Any] = [
            "model": model,
            "messages": [["role": "user", "content": userContent]],
            "max_tokens": options.maxTokens,
            "temperature": options.temperature,
            "seed": seed,
        ]
        if options.stream {
            payload["stream"] = true
            payload["stream_options"] = ["include_usage": true]
        }
        return payload
    }
}

private extension HFEBenchmarkAdapter {
    struct HFERuntimeContext {
        var datasetRoot: URL?
        var options: HFERunOptions
        var taskContext: BenchmarkTaskContext
        var checkpoint: HFECheckpointStore?
        var judge: HFEJudgeClient
    }

    func executeDraws(prompts: [HFEPromptItem], runtime: HFERuntimeContext) async throws -> [HFEDrawResult] {
        var draws: [HFEDrawResult] = []
        draws.reserveCapacity(prompts.count * runtime.options.draws)
        for (promptIdx, item) in prompts.enumerated() {
            let imageDataURI: String?
            if item.modality == .image {
                guard let imagePath = item.imagePath else {
                    throw BenchmarkError.invalidResponse("HFE image prompt '\(item.promptID)' is missing image_path")
                }
                imageDataURI = try HFEDatasetLoader.loadImageDataURI(imagePath: imagePath, datasetRoot: runtime.datasetRoot)
            } else {
                imageDataURI = nil
            }
            for drawIdx in 0 ..< runtime.options.draws {
                try Task.checkCancellation()
                if let cached = await runtime.checkpoint?.existingResult(promptID: item.promptID, drawIndex: drawIdx) {
                    draws.append(cached)
                    continue
                }
                let drawSeed = HFEBenchmarkCore.drawSeed(baseSeed: runtime.options.seed, promptIndex: promptIdx, drawIndex: drawIdx)
                let result = try await runSingleDraw(
                    item: item,
                    drawIndex: drawIdx,
                    seed: drawSeed,
                    imageDataURI: imageDataURI,
                    runtime: runtime
                )
                if let checkpoint = runtime.checkpoint { try await checkpoint.append(result) }
                draws.append(result)
            }
        }
        return draws
    }

    func runSingleDraw(
        item: HFEPromptItem,
        drawIndex: Int,
        seed: UInt64,
        imageDataURI: String?,
        runtime: HFERuntimeContext
    ) async throws -> HFEDrawResult {
        let payload = Self.buildDrawPayload(
            item: item,
            model: runtime.taskContext.resolvedModelName,
            options: runtime.options,
            seed: seed,
            imageDataURI: imageDataURI
        )
        let (json, reply) = try await runtime.taskContext.endpoint.postJSON("/v1/chat/completions", payload: payload)
        let rawText = BenchmarkStats.extractChatContent(json)
        let usage = BenchmarkStats.extractUsage(json)
        let verdict: HFEGradeVerdict
        if item.gradingKind == .llmJudge {
            let split = HFEGrader.splitReasoningAndFinalAnswer(rawText)
            verdict = try await runtime.judge.grade(
                item: item,
                finalAnswer: split.finalAnswer,
                reasoningTrace: split.reasoning,
                seed: seed
            )
        } else {
            verdict = HFEGrader.gradeDeterministic(item: item, rawResponse: rawText)
        }
        var draw = HFEDrawResult(
            promptID: item.promptID,
            familyID: item.familyID,
            modality: item.modality,
            drawIndex: drawIndex,
            seed: seed,
            passed: verdict.passed
        )
        draw.variantIndex = item.variantIndex
        draw.capability = item.capability
        draw.rawResponse = rawText
        draw.finalAnswer = verdict.finalAnswer
        draw.reasoningTrace = verdict.reasoningTrace
        draw.gradeSource = verdict.gradeSource
        draw.latencyMs = reply.totalMs
        draw.ttftMs = reply.ttftMs ?? (json["ttft_ms"] as? Double)
        draw.promptTokens = usage.prompt
        draw.completionTokens = usage.completion
        return draw
    }

    func buildSampleRecords(
        draws: [HFEDrawResult],
        prompts: [HFEPromptItem],
        context: BenchmarkTaskContext,
        scorecard: HFEScorecard
    ) -> [BenchmarkSampleRecord] {
        let promptByID = Dictionary(prompts.map { ($0.promptID, $0) }, uniquingKeysWith: { first, _ in first })
        return draws.map { draw in
            let item = promptByID[draw.promptID]
            var record = BenchmarkSampleRecord(
                id: "\(draw.promptID)#draw\(draw.drawIndex)",
                adapter: id,
                model: context.resolvedModelName,
                prompt: item?.prompt ?? "",
                answer: draw.finalAnswer,
                score: draw.passed ? 1.0 : 0.0
            )
            record.dataset = context.task.dataset ?? "hfe-smoke"
            record.category = draw.capability
            record.reasoningTrace = draw.reasoningTrace
            record.latencyMs = draw.latencyMs
            record.ttftMs = draw.ttftMs
            record.promptTokens = draw.promptTokens
            record.completionTokens = draw.completionTokens
            record.expected = item?.expectedAnswer
            record.passed = draw.passed
            record.metadata = [
                "hfe_prompt_id": draw.promptID,
                "hfe_family_id": draw.familyID,
                "hfe_variant_index": String(draw.variantIndex),
                "hfe_modality": draw.modality.rawValue,
                "hfe_capability": draw.capability,
                "hfe_draw_index": String(draw.drawIndex),
                "hfe_seed": String(draw.seed),
                "hfe_grade_source": draw.gradeSource,
                "hfe_subset_tag": scorecard.subsetTag,
                "hfe_completeness": scorecard.completeness.rawValue,
            ]
            return record
        }
    }

    func fetchPeakGB(endpoint: BenchmarkEndpoint) async -> Double? {
        guard let (json, _) = try? await endpoint.getJSON("/api/v1/stats") else { return nil }
        if let peak = json["peak_memory_gb"] as? Double, peak.isFinite { return peak }
        if let bytes = json["peak_memory_bytes"] as? Double, bytes.isFinite { return bytes / 1_073_741_824.0 }
        return nil
    }
}
