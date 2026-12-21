import Foundation
import Testing
import MLX
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

enum PromptCacheParityProbe {
    struct HitReport: CustomStringConvertible {
        var reusedTokens: Int
        var suffixTokens: Int
        var sliceMaxAbs: Float
        var independentPrefixKVMaxAbs: Float
        var splitLogitsMaxAbs: Float
        var splitKL: Float
        var fullLogitsMaxAbs: Float
        var fullKL: Float
        var splitGreedyMatches: Bool
        var fullGreedyMatches: Bool
        var firstDivergentStep: Int?
        var coldMarginAtDivergence: Float?
        var warmMarginAtDivergence: Float?

        var description: String {
            let div = firstDivergentStep.map {
                "firstDiff=\($0) coldMargin=\(coldMarginAtDivergence ?? 0) warmMargin=\(warmMarginAtDivergence ?? 0)"
            } ?? "greedyExact=true"
            return "reused=\(reusedTokens) suffix=\(suffixTokens) sliceMaxAbs=\(sliceMaxAbs) indepKVMaxAbs=\(independentPrefixKVMaxAbs) splitMaxAbs=\(splitLogitsMaxAbs) splitKL=\(splitKL) fullMaxAbs=\(fullLogitsMaxAbs) fullKL=\(fullKL) splitGreedy=\(splitGreedyMatches) \(div)"
        }
    }

    static func prefillState(_ model: any LanguageModel, tokens: [Int]) throws -> ([KVCache], LMOutput.State?, MLXArray) {
        let layers = try model.newCache(parameters: nil)
        let input = LMInput.Text(tokens: MLXArray(tokens.map(Int32.init))[.newAxis])
        let out = model(input, cache: layers, state: nil)
        let logits = out.logits[0, -1].asType(.float32)
        eval([logits] + layers.flatMap { $0.innerState() })
        return (layers, out.state, logits)
    }

    static func continueStep(_ model: any LanguageModel, suffix: [Int], layers: [KVCache], state: LMOutput.State?) -> (LMOutput.State?, MLXArray) {
        let input = LMInput.Text(tokens: MLXArray(suffix.map(Int32.init))[.newAxis])
        let out = model(input, cache: layers, state: state)
        let logits = out.logits[0, -1].asType(.float32)
        eval([logits] + layers.flatMap { $0.innerState() })
        return (out.state, logits)
    }

    static func greedyRollout(
        _ model: any LanguageModel,
        firstLogits: MLXArray,
        layers: [KVCache],
        initialState: LMOutput.State?,
        steps: Int
    ) -> [(token: Int, margin: Float)] {
        guard steps > 0 else { return [] }
        var state = initialState
        var logits = firstLogits
        var trace: [(token: Int, margin: Float)] = []
        for step in 0 ..< steps {
            let picked = BatchProbe.topTwoMargin(logits)
            trace.append((picked.top1, picked.margin))
            guard step + 1 < steps else { break }
            let next = continueStep(model, suffix: [picked.top1], layers: layers, state: state)
            state = next.0
            logits = next.1
        }
        return trace
    }

    static func maxKVDelta(_ lhs: [KVCache], _ rhs: [KVCache], prefixLength: Int) -> Float {
        guard lhs.count == rhs.count else { return .infinity }
        var worst: Float = 0
        for (a, b) in zip(lhs, rhs) {
            let (sa, sb) = (a.innerState(), b.innerState())
            guard sa.count == sb.count else { return .infinity }
            for (ta, tb) in zip(sa, sb) {
                guard ta.ndim == tb.ndim else { return .infinity }
                let delta: Float
                if ta.ndim == 4
                    && ta.dim(0) == tb.dim(0)
                    && ta.dim(1) == tb.dim(1)
                    && ta.dim(3) == tb.dim(3)
                    && ta.dim(2) >= prefixLength
                    && tb.dim(2) >= prefixLength
                {
                    delta = BatchProbe.maxAbs(
                        ta[.ellipsis, ..<prefixLength, 0...].asType(.float32),
                        tb[.ellipsis, ..<prefixLength, 0...].asType(.float32))
                } else if ta.shape == tb.shape {
                    delta = BatchProbe.maxAbs(ta.asType(.float32), tb.asType(.float32))
                } else {
                    return .infinity
                }
                worst = Swift.max(worst, delta)
            }
        }
        return worst
    }

    static func populateTree(
        _ model: any LanguageModel,
        prompt: [Int],
        snapshotBoundary: Int
    ) throws -> (tree: PromptCacheTree, sourceLayers: [KVCache]) {
        var tree = PromptCacheTree(byteBudget: ByteCount(256 * 1024 * 1024))
        let probe = PromptCache(try model.newCache(parameters: nil))
        let storedTokens = probe.isSharable ? prompt : Array(prompt.prefix(snapshotBoundary))
        let (layers, state, _) = try prefillState(model, tokens: storedTokens)
        let raw = PromptCache(layers)
        raw.state = state
        let stored = raw.isHybrid ? raw.snapshot(at: storedTokens.count, state: state, alreadyEvaluated: true) : raw
        tree.store("default", tokens: storedTokens, cache: stored)
        return (tree, layers)
    }

    static func probeHit(
        _ model: any LanguageModel,
        prompt: [Int],
        queryPrompt: [Int],
        snapshotBoundary: Int,
        greedySteps: Int
    ) throws -> HitReport {
        var (tree, sourceLayers) = try populateTree(model, prompt: prompt, snapshotBoundary: snapshotBoundary)
        guard let lease = tree.lease("default", for: queryPrompt) else {
            throw BasaltError.inferenceError("expected prompt cache lease")
        }
        let reused = lease.reusedTokens
        let suffix = Array(queryPrompt.dropFirst(reused))
        let sliceDelta = maxKVDelta(lease.cache.layers, sourceLayers, prefixLength: reused)
        let (refPrefixLayers, refPrefixState, _) = try prefillState(model, tokens: Array(queryPrompt.prefix(reused)))
        let indepKVDelta = maxKVDelta(lease.cache.layers, refPrefixLayers, prefixLength: reused)

        let (warmState, warmLogits) = continueStep(model, suffix: suffix, layers: lease.cache.layers, state: lease.cache.state)
        let (splitState, splitLogits) = continueStep(model, suffix: suffix, layers: refPrefixLayers, state: refPrefixState)
        let (fullLayers, fullState, fullLogits) = try prefillState(model, tokens: queryPrompt)

        let warmTrace = greedyRollout(model, firstLogits: warmLogits, layers: lease.cache.layers, initialState: warmState, steps: greedySteps)
        let splitTrace = greedyRollout(model, firstLogits: splitLogits, layers: refPrefixLayers, initialState: splitState, steps: greedySteps)
        let fullTrace = greedyRollout(model, firstLogits: fullLogits, layers: fullLayers, initialState: fullState, steps: greedySteps)

        let firstDiff = zip(fullTrace, warmTrace).enumerated().first { $0.element.0.token != $0.element.1.token }?.offset
        return HitReport(
            reusedTokens: reused,
            suffixTokens: suffix.count,
            sliceMaxAbs: sliceDelta,
            independentPrefixKVMaxAbs: indepKVDelta,
            splitLogitsMaxAbs: BatchProbe.maxAbs(warmLogits, splitLogits),
            splitKL: BatchProbe.kl(splitLogits, warmLogits),
            fullLogitsMaxAbs: BatchProbe.maxAbs(warmLogits, fullLogits),
            fullKL: BatchProbe.kl(fullLogits, warmLogits),
            splitGreedyMatches: warmTrace.map { $0.token } == splitTrace.map { $0.token },
            fullGreedyMatches: firstDiff == nil,
            firstDivergentStep: firstDiff,
            coldMarginAtDivergence: firstDiff.map { fullTrace[$0].margin },
            warmMarginAtDivergence: firstDiff.map { warmTrace[$0].margin }
        )
    }
}

@Suite("Prompt cache exact and partial hit parity against independent split and full prefill (#1590)", .serialized)
struct PromptCacheParityTests {
    @Test("Tiny qwen35, lfm2, gemma4 and gemma4Moe: exact and partial prompt-cache hits match independent split prefill bit-for-bit and full prefill greedily",
          arguments: [TinyModel.Family.qwen35, .lfm2, .gemma4, .gemma4Moe])
    func tinyExactAndPartialParity(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let prompt = Array(1 ... 24)
        let exact = try PromptCacheParityProbe.probeHit(
            model, prompt: prompt, queryPrompt: prompt, snapshotBoundary: prompt.count - 1, greedySteps: 12)
        #expect(exact.reusedTokens == prompt.count - 1, "\(exact)")
        #expect(exact.sliceMaxAbs == 0, "\(exact)")
        #expect(exact.independentPrefixKVMaxAbs == 0, "\(exact)")
        #expect(exact.splitLogitsMaxAbs == 0, "\(exact)")
        #expect(exact.splitGreedyMatches, "\(exact)")
        #expect(exact.fullKL < 1e-4, "\(exact)")
        #expect(exact.fullGreedyMatches, "\(exact)")

        let partialQuery = Array(prompt.prefix(12)) + Array(40 ... 49)
        let partial = try PromptCacheParityProbe.probeHit(
            model, prompt: prompt, queryPrompt: partialQuery, snapshotBoundary: 12, greedySteps: 12)
        #expect(partial.reusedTokens == 12, "\(partial)")
        #expect(partial.sliceMaxAbs == 0, "\(partial)")
        #expect(partial.independentPrefixKVMaxAbs == 0, "\(partial)")
        #expect(partial.splitLogitsMaxAbs == 0, "\(partial)")
        #expect(partial.splitGreedyMatches, "\(partial)")
        #expect(partial.fullKL < 1e-4, "\(partial)")
        #expect(partial.fullGreedyMatches, "\(partial)")
    }
}

@Suite("Real-model prompt cache exact and partial hit parity (#1590)", .serialized)
struct PromptCacheRealModelParityTests {
    static var modelPaths: [String] {
        let env = ProcessInfo.processInfo.environment
        guard env["BASALT_E2E"] == "1" else { return [] }
        return (env["BASALT_E2E_CACHE_MODELS"] ?? "").split(separator: ",").map(String.init)
    }

    static let prompt = "Explain in two sentences why the sky is blue, and then give one everyday example that shows the same effect at work. /no_think"

    @Test("Cached KV slices and same-M split continuation match bit-for-bit, while single-shot cold prefill stays within tight KL",
          .enabled(if: !modelPaths.isEmpty, "set BASALT_E2E=1 and BASALT_E2E_CACHE_MODELS"), arguments: modelPaths)
    func realModelCacheParity(path: String) async throws {
        let log = try await ModelRunLog("prompt-cache-parity", modelPath: path)
        defer { log.releaseGPU() }
        let prior = Memory.cacheLimit
        defer { Memory.cacheLimit = prior }
        let engine = MLXInferenceEngine()
        defer { await withTaskCancellationShield { await engine.unload() } }
        try await log.step("load") { try await engine.load(modelPath: path) }
        let container = try #require(await engine.container)
        let promptTokens = try await container.prepare(input: UserInput(chat: [.user(Self.prompt)]))
            .text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
        let splitAt = max(8, promptTokens.count / 2)
        let partialTokens = Array(promptTokens.prefix(splitAt)) + Array(promptTokens.suffix(max(4, promptTokens.count - splitAt)).reversed())
        let (exact, partial) = try await container.perform { context -> (PromptCacheParityProbe.HitReport, PromptCacheParityProbe.HitReport) in
            let exact = try withError {
                try PromptCacheParityProbe.probeHit(
                    context.model, prompt: promptTokens, queryPrompt: promptTokens,
                    snapshotBoundary: promptTokens.count - 1, greedySteps: 48)
            }
            let partial = try withError {
                try PromptCacheParityProbe.probeHit(
                    context.model, prompt: promptTokens, queryPrompt: partialTokens,
                    snapshotBoundary: splitAt, greedySteps: 24)
            }
            return (exact, partial)
        }
        log.record("exact", "\(exact)")
        log.record("partial", "\(partial)")
        #expect(exact.sliceMaxAbs == 0, "\(exact)")
        #expect(exact.splitKL < 0.02, "\(exact)")
        #expect(exact.fullKL < 0.02, "\(exact)")
        #expect(partial.sliceMaxAbs == 0, "\(partial)")
        #expect(partial.splitKL < 0.02, "\(partial)")
        #expect(partial.fullKL < 0.02, "\(partial)")
    }

    private static var pressurePath: String? {
        let env = ProcessInfo.processInfo.environment
        return env["BASALT_E2E"] == "1" ? env["BASALT_E2E_CACHE_PRESSURE_PATH"] : nil
    }

    @Test("An exact hit is evicted at critical pressure and can be rebuilt after release",
          .enabled(if: pressurePath != nil, "set BASALT_E2E=1 and BASALT_E2E_CACHE_PRESSURE_PATH"))
    func loadedCachePressure() async throws {
        let path = try #require(Self.pressurePath)
        let log = try await ModelRunLog("prompt-cache-pressure", modelPath: path)
        defer { log.releaseGPU() }
        let prior = Memory.cacheLimit
        defer { Memory.cacheLimit = prior }
        let engine = MLXInferenceEngine(EngineConfiguration(gpuCacheLimit: 512 << 20, promptCacheBytes: 64 << 20))
        defer { await withTaskCancellationShield { await engine.unload() } }
        try await log.step("load") { try await engine.load(modelPath: path) }
        let request = greedy(Self.prompt, key: UUID().uuidString, maxTokens: 24)
        let report = try await engine.renderedCacheParity(request)
        log.record("rendered", "\(report)")
        #expect(report.sliceMaxAbs == 0)
        #expect(abs(report.splitKL) < 0.001 && abs(report.fullKL) < 0.001)
        #expect(report.splitGreedyMatches)
        let cold = try await engine.generate(request: request)
        let hit = try await engine.generate(request: request)
        try #require(cold.completionTokens > 0 && cold.cachedPromptTokens == 0 && hit.cachedPromptTokens > 0)
        let tight = try #require(await engine.apply(.tight))
        let directive = await engine.appliedMemoryDirective
        let (working, active) = await engine.currentWorkingSetAndActive()
        let snapshot = await engine.observedSnapshotBytes
        log.record("tight", "applied \(directive) working \(working) active \(active) snapshot \(snapshot)")
        let critical = try #require(await engine.apply(.critical))
        let relaxed = try #require(await engine.apply(.relaxed))
        log.record("budgets", "tight \(tight) critical \(critical) relaxed \(relaxed)")
        #expect(directive == .tight)
        #expect(tight.cacheLimitBytes == 128 << 20)
        #expect(tight.promptCacheBudgetBytes == 16 << 20)
        #expect(critical.cacheLimitBytes == 64 << 20)
        #expect(critical.promptCacheBudgetBytes == 0 && critical.promptCacheBytes == 0)
        #expect(critical.promptCacheEvictions > 0)
        #expect(relaxed.cacheLimitBytes == 512 << 20 && relaxed.promptCacheBudgetBytes == 64 << 20)
        let fresh = try await engine.generate(request: request)
        let again = try await engine.generate(request: request)
        let uncached = try await engine.generate(request: request.withCacheKey(nil))
        log.record("reuse", "before \(cold.cachedPromptTokens),\(hit.cachedPromptTokens) after \(fresh.cachedPromptTokens),\(again.cachedPromptTokens) of \(cold.promptTokens)")
        #expect(fresh.cachedPromptTokens == 0)
        #expect(again.cachedPromptTokens == hit.cachedPromptTokens)
        #expect(hit.cachedPromptTokens == report.reusedTokens)
        #expect(uncached.cachedPromptTokens == 0)
        log.record("cold-vs-hit", "same UTF-8 \(cold.generatedText.utf8.elementsEqual(hit.generatedText.utf8))")
        for (response, reference) in [(fresh, cold), (again, hit), (uncached, cold)] {
            #expect(response.promptTokens == reference.promptTokens)
            #expect(response.completionTokens == reference.completionTokens)
            #expect(response.finishReason == reference.finishReason)
            #expect(response.generatedText.utf8.elementsEqual(reference.generatedText.utf8))
            #expect(response.reasoningTokens == reference.reasoningTokens)
            #expect((response.reasoningText == nil) == (reference.reasoningText == nil))
            #expect((response.reasoningText ?? "").utf8.elementsEqual((reference.reasoningText ?? "").utf8))
        }
    }
}

private extension MLXInferenceEngine {
    func renderedCacheParity(_ request: GenerationRequest) async throws -> PromptCacheParityProbe.HitReport {
        let epoch = modelEpoch
        guard let container else { throw CancellationError() }
        let rendered = try await render(request, tools: nil, images: [:], container: container)
        guard modelEpoch == epoch, self.container === container else { throw CancellationError() }
        let tokens = rendered.input.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
        let report = try await container.perform { context in
            try withError {
                try PromptCacheParityProbe.probeHit(
                    context.model, prompt: tokens, queryPrompt: tokens,
                    snapshotBoundary: tokens.count - 1, greedySteps: 48)
            }
        }
        guard modelEpoch == epoch, self.container === container else { throw CancellationError() }
        return report
    }
}
