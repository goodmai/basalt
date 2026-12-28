import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct HybridTestLogitProcessor: LogitProcessor {
    mutating func prompt(_ prompt: MLXArray) {}
    func process(logits: MLXArray) -> MLXArray { logits }
    mutating func didSample(token: MLXArray) {}
}

private final class HybridTestForwardProbe: ForwardProbe {
    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray { hidden }
    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
}

@Suite("Hybrid recurrent repeatBoundary promotion and deferFirst lookahead across cache families (#1792, #1769)", .serialized)
struct HybridRepeatAndDeferFirstTests {
    static let hybridFamilies: [TinyModel.Family] = [
        .qwen4Moe, .qwen35, .qwen3Next, .nemotronH, .lfm2, .bailingHybrid,
    ]

    @Test("Eligibility matches all hybrid recurrent cache types while excluding KVCacheSimple, RotatingKVCache, and attention-only caches")
    func eligibilityMatrix() {
        let eligible: [any KVCache] = [
            ArraysCache(size: 4),
            MambaCache(),
            ConvolutionStatesCache(slots: 4, stateLength: 3),
            Qwen4GDNCache(),
            NemotronMambaCache(),
            GigaChat4LinearCache(),
            AliceAIKDACache(),
            RWKV7LayerCache(),
            XLSTMLayerCache(kind: .mlstm),
            XLSTMLayerCache(kind: .slstm),
            FastWeightLayerCache(chunkSize: 4, slotCount: 2),
        ]
        for layer in eligible {
            #expect(HybridRecurrentCacheEligibility.isEligibleRecurrentLayer(layer))
            #expect(HybridRecurrentCacheEligibility.containsEligibleRecurrentLayer([KVCacheSimple(), layer]))
            #expect(HybridRecurrentCacheEligibility.containsEligibleRecurrentLayer([RotatingKVCache(maxSize: 8), layer]))
        }

        let excluded: [any KVCache] = [
            KVCacheSimple(),
            RotatingKVCache(maxSize: 8),
            Qwen4QSACache(),
        ]
        #expect(!HybridRecurrentCacheEligibility.containsEligibleRecurrentLayer([]))
        for layer in excluded {
            #expect(!HybridRecurrentCacheEligibility.isEligibleRecurrentLayer(layer))
            #expect(!HybridRecurrentCacheEligibility.containsEligibleRecurrentLayer([layer]))
        }
        #expect(!HybridRecurrentCacheEligibility.containsEligibleRecurrentLayer([KVCacheSimple(), RotatingKVCache(maxSize: 8)]))
    }

    @Test("Repeated prompts promote the template boundary across Qwen4GDNCache, MambaCache, and ArraysCache hybrid models only when hybrid anchors are enabled",
          arguments: hybridFamilies, [8, 0])
    func repeatBoundaryPromotionAcrossHybridFamilies(family: TinyModel.Family, hybridAnchors: Int) async throws {
        let container = try TinyModel.container(family, processor: SuffixedInputProcessor())
        try await Self.runRepeatPromotion(
            container: container,
            key: "hybrid-repeat-\(family.rawValue)-\(hybridAnchors)",
            hybridAnchors: hybridAnchors,
            expectPromotion: hybridAnchors > 0)
    }

    @Test("Pure KVCacheSimple and RotatingKVCache models do not trigger hybrid repeat-boundary promotion")
    func repeatBoundaryExcludesRotatingAndSimpleCaches() async throws {
        try await Self.runRepeatPromotion(
            container: try TinyModel.container(.gemma3, processor: SuffixedInputProcessor()),
            key: "gemma3-repeat",
            hybridAnchors: 8,
            expectPromotion: false)

        let simpleEngine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 26, hybridAnchors: 8))
        await simpleEngine.setHeadroomProbe { (ByteCount(16 << 30), ByteCount(1 << 30)) }
        await simpleEngine.attach(try TinyModel.container(.qwen3, processor: SuffixedInputProcessor()))
        let simpleReq = greedy(Conversation.firstTurn, key: "qwen3-repeat", maxTokens: 3)
        let simpleCold = try await simpleEngine.generate(request: simpleReq)
        let simpleSecond = try await simpleEngine.generate(request: simpleReq)
        #expect(simpleCold.cachedPromptTokens == 0)
        #expect(simpleSecond.cachedPromptTokens == simpleCold.promptTokens - 1)
        #expect(simpleSecond.generatedText == simpleCold.generatedText)
        #expect(await simpleEngine.readPromptCaches { $0.snapshotByteCount } == .zero)
        let simpleReport = await simpleEngine.promptCacheReport(namespace: nil)
        #expect(simpleReport.namespaces.map(\.tokens) == [simpleCold.promptTokens])
        await simpleEngine.unload()
    }

    @Test("Eligible hybrid recurrent caches defer initial lookahead on abandonment and continuation while maxTokens == 1 stays eager",
          arguments: hybridFamilies, [1, 2])
    func deferFirstLookaheadSubmissions(family: TinyModel.Family, stopAfter: Int) throws {
        let model = try TinyModel.make(family)
        let probeCache = try model.newCache(parameters: nil)
        try #require(HybridRecurrentCacheEligibility.containsEligibleRecurrentLayer(probeCache))

        let input = LMInput(tokens: MLXArray([Int32(1), 2, 3, 4]))
        let eager = try Self.recordLookahead(
            model: model, input: input,
            decoding: DecodingSettings(processor: nil, sampler: ArgMaxSampler(), prefill: .init(), maxTokens: 1),
            steps: 1)
        #expect(eager.countsPerStep == [1])

        let deferred = try Self.recordLookahead(
            model: model, input: input,
            decoding: DecodingSettings(processor: nil, sampler: ArgMaxSampler(), prefill: .init(), maxTokens: 3),
            steps: stopAfter)
        #expect(eager.tokens.first == deferred.tokens.first)
        #expect(deferred.countsPerStep == (stopAfter == 1 ? [0] : [0, 2]))
        #expect(deferred.submissions.allSatisfy { $0 > 1 })
    }

    @Test("Deferred first lookahead preserves stock greedy tokens and recurrent state across unlimited maxTokens while processor and probe stay eager",
          arguments: hybridFamilies)
    func deferFirstParityAndGuards(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        let input = LMInput(tokens: MLXArray((0 ..< 24).map { Int32(1 + $0 % 20) }))

        try Self.verifyUnlimitedAndParity(model: model, input: input)
        try Self.verifyProcessorAndProbeStayEager(model: model, input: input)
    }

    @Test("NemotronLightningModel with NemotronMambaCache promotes repeat boundaries and defers initial lookahead")
    func nemotronLightningRepeatAndDeferFirst() async throws {
        try Self.verifyNemotronLightningDeferFirst()
        try await Self.runRepeatPromotion(
            container: try Self.makeNemotronLightningContainer(),
            key: "nemotron-lightning-repeat",
            hybridAnchors: 8,
            expectPromotion: true)
    }

    @Test("Pure KVCacheSimple and wrapped RotatingKVCache stay eager in ProbedTokenIterator and never defer lookahead")
    func pureAttentionAndWrappedRotatingStayEager() throws {
        let qwen3 = try TinyModel.make(.qwen3)
        let shortInput = LMInput(tokens: MLXArray([Int32(1), 2, 3, 4]))
        let simpleCache = try qwen3.newCache(parameters: nil)
        #expect(!HybridRecurrentCacheEligibility.containsEligibleRecurrentLayer(simpleCache))
        let simpleRun = try Self.recordLookahead(
            model: qwen3, input: shortInput, cache: simpleCache,
            decoding: DecodingSettings(processor: nil, sampler: ArgMaxSampler(), prefill: .init(), maxTokens: 3),
            steps: 2)
        #expect(simpleRun.countsPerStep == [1, 2])

        let gemma3 = try TinyModel.make(.gemma3)
        let wrappedInput = LMInput(tokens: MLXArray((0 ..< (TinyModel.slidingWindow * 2)).map { Int32(1 + $0 % 20) }))
        let rotatingCache = try gemma3.newCache(parameters: nil)
        try #require(rotatingCache.contains { $0 is RotatingKVCache })
        #expect(!HybridRecurrentCacheEligibility.containsEligibleRecurrentLayer(rotatingCache))
        let rotatingRun = try Self.recordLookahead(
            model: gemma3, input: wrappedInput, cache: rotatingCache,
            decoding: DecodingSettings(processor: nil, sampler: ArgMaxSampler(), prefill: .init(), maxTokens: 3),
            steps: 2)
        #expect(rotatingCache.contains { ($0 is RotatingKVCache) && !$0.isTrimmable })
        #expect(!HybridRecurrentCacheEligibility.containsEligibleRecurrentLayer(rotatingCache))
        #expect(rotatingRun.countsPerStep == [1, 2])
    }
}

private extension HybridRepeatAndDeferFirstTests {
    static func runRepeatPromotion(
        container: ModelContainer,
        key: String,
        hybridAnchors: Int,
        expectPromotion: Bool
    ) async throws {
        let engine = MLXInferenceEngine(EngineConfiguration(promptCacheBytes: 1 << 26, hybridAnchors: hybridAnchors))
        await engine.setHeadroomProbe { (ByteCount(16 << 30), ByteCount(1 << 30)) }
        await engine.attach(container)

        let request = greedy(Conversation.firstTurn, key: key, maxTokens: 3)
        let cold = try await engine.generate(request: request)
        let boundary = cold.promptTokens - SuffixedInputProcessor.suffix.count
        let exact = cold.promptTokens - 1
        try #require(boundary > 0 && boundary < exact)
        #expect(cold.cachedPromptTokens == 0)

        let second = try await engine.generate(request: request)
        #expect(second.cachedPromptTokens == boundary)
        #expect(second.generatedText == cold.generatedText)

        let expected = expectPromotion ? exact : boundary
        let report = await engine.promptCacheReport(namespace: nil)
        #expect(report.namespaces.map(\.tokens) == [expected])
        let third = try await engine.generate(request: request)
        #expect(third.cachedPromptTokens == expected)
        #expect(third.generatedText == cold.generatedText)
        await engine.unload()
    }

    static func recordLookahead(
        model: any LanguageModel,
        input: LMInput,
        cache: [any KVCache]? = nil,
        decoding: DecodingSettings,
        steps: Int
    ) throws -> (tokens: [Int], submissions: [Int], countsPerStep: [Int]) {
        let resolvedCache = try cache ?? model.newCache(parameters: nil)
        var iterator = try ProbedTokenIterator(input: input, model: model, cache: resolvedCache, decoding: decoding)
        var tokens = [Int]()
        var submissions = [Int]()
        var countsPerStep = [Int]()
        for _ in 0 ..< steps {
            let token = iterator.next { targets in
                submissions.append(targets.count)
                asyncEval(targets)
            }
            tokens.append(try #require(token))
            countsPerStep.append(submissions.count)
        }
        return (tokens, submissions, countsPerStep)
    }

    static func verifyUnlimitedAndParity(model: any LanguageModel, input: LMInput) throws {
        let params = GenerateParameters(maxTokens: 3, temperature: 0, prefill: .init(stepSize: 16))
        let unlimited = try recordLookahead(
            model: model, input: input,
            decoding: DecodingSettings(processor: nil, sampler: ArgMaxSampler(), prefill: params.prefill, maxTokens: nil),
            steps: 3)
        #expect(unlimited.countsPerStep == [0, 2, 3])

        let stockCache = try model.newCache(parameters: params)
        let expected = Array(try TokenIterator(input: input, model: model, cache: stockCache, parameters: params))
        #expect(unlimited.tokens == expected)

        var actual = try ProbedTokenIterator(input: input, model: model, parameters: params)
        var actualTokens = [Int]()
        while let token = actual.next() {
            actualTokens.append(token)
        }
        #expect(actualTokens == expected)
        try #require(actual.cache.count == stockCache.count)
        for (lhs, rhs) in zip(actual.cache, stockCache) {
            #expect(lhs.offset == rhs.offset)
            guard HybridRecurrentCacheEligibility.isEligibleRecurrentLayer(lhs) else { continue }
            let lhsState = lhs.state
            let rhsState = rhs.state
            try #require(!lhsState.isEmpty && lhsState.count == rhsState.count)
            for (a, b) in zip(lhsState, rhsState) {
                try #require(a.shape == b.shape)
                #expect(arrayEqual(a, b).item(Bool.self))
            }
        }
    }

    static func verifyProcessorAndProbeStayEager(model: any LanguageModel, input: LMInput) throws {
        let withProc = try recordLookahead(
            model: model, input: input,
            decoding: DecodingSettings(
                processor: HybridTestLogitProcessor(), sampler: ArgMaxSampler(), prefill: .init(), maxTokens: 3),
            steps: 1)
        #expect(withProc.countsPerStep == [1])

        let withProbe = try recordLookahead(
            model: model, input: input,
            decoding: DecodingSettings(
                processor: nil, sampler: ArgMaxSampler(), prefill: .init(), maxTokens: 3,
                forwardProbe: HybridTestForwardProbe()),
            steps: 1)
        #expect(withProbe.countsPerStep == [1])
    }

    static func makeNemotronLightningModel() throws -> NemotronLightningModel {
        let model = try withRandomState(MLXRandom.RandomState(seed: 30)) {
            try NemotronLightningModel(configurationData: Data(TinyModel.Family.nemotronH.config.utf8))
        }
        try model.prepare()
        eval(model)
        return model
    }

    static func makeNemotronLightningContainer() throws -> ModelContainer {
        ModelContainer(context: ModelContext(
            configuration: ModelConfiguration(id: "tiny-nemotron-lightning"),
            model: try makeNemotronLightningModel(),
            processor: SuffixedInputProcessor(),
            tokenizer: ByteTokenizer()))
    }

    static func verifyNemotronLightningDeferFirst() throws {
        let model = try makeNemotronLightningModel()
        let cache = try model.newCache(parameters: nil)
        try #require(cache.contains { $0 is NemotronMambaCache })
        #expect(HybridRecurrentCacheEligibility.containsEligibleRecurrentLayer(cache))

        let input = LMInput(tokens: MLXArray([Int32(1), 2, 3, 4]))
        let deferred = try recordLookahead(
            model: model, input: input,
            decoding: DecodingSettings(processor: nil, sampler: ArgMaxSampler(), prefill: .init(), maxTokens: nil),
            steps: 2)
        #expect(deferred.countsPerStep == [0, 2])
        let stock = Array(try TokenIterator(
            input: input, model: model, cache: try model.newCache(parameters: nil),
            parameters: GenerateParameters(maxTokens: 2, temperature: 0)))
        #expect(deferred.tokens == stock)
    }
}
