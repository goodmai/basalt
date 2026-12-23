import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Prompt lookup hybrid overhead and native rewind", .serialized)
struct PromptLookupHybridOverheadTests {
    private static func makeCascade3(bits: Int?) throws -> NemotronLightningModel {
        let model = try TinyModel.makeNemotronCascade3(seed: 16860)
        if let bits {
            MLXNN.quantize(model: model, groupSize: 32, bits: bits, mode: .affine)
        }
        model.train(false)
        eval(model)
        return model
    }

    private static func runLookup(
        _ model: any LanguageModel,
        prompt: [Int] = LookupFixture.prompt,
        maxTokens: Int = 48,
        sampler: LogitSampler = ArgMaxSampler(),
        recycling: Bool = false,
        maxDraftTokens: Int? = nil
    ) throws -> (tokens: [Int], iterator: PromptLookupTokenIterator, cache: [KVCache]) {
        let cache = try model.newCache(parameters: nil)
        var options = LookupOptions(speculative: true, recycling: recycling, draftConditions: .nominal)
        options.maxDraftTokens = maxDraftTokens
        var iterator = try PromptLookupTokenIterator(
            prompt: PromptLookupTokenIterator.Prompt(
                input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
                history: prompt
            ),
            model: model,
            cache: cache,
            decoding: DecodingSettings(processor: nil, sampler: sampler, prefill: .init(), maxTokens: maxTokens),
            lookup: options
        )
        var tokens: [Int] = []
        while let token = iterator.next() {
            tokens.append(token)
        }
        return (tokens, iterator, cache)
    }

    @Test("minNGram threshold ignores 3-gram-only matches while accepting 4-gram and longer matches")
    func minNGramFiltering() {
        let threeGramOnly = [10, 20, 30, 40, 50, 99, 10, 20, 30]
        #expect(PromptLookupTokenIterator.draft(after: threeGramOnly, limit: 4) == [40, 50, 99, 10])
        #expect(PromptLookupTokenIterator.draft(after: threeGramOnly, limit: 4, minNGram: 3) == [40, 50, 99, 10])
        #expect(PromptLookupTokenIterator.draft(after: threeGramOnly, limit: 4, minNGram: 4).isEmpty)

        let fourGram = [10, 20, 30, 40, 50, 60, 99, 10, 20, 30, 40]
        #expect(PromptLookupTokenIterator.draft(after: fourGram, limit: 4, minNGram: 4) == [50, 60, 99, 10])
        #expect(PromptLookupTokenIterator.effectiveMinNGram(replaysRejections: true, routesExperts: true) == 4)
        #expect(PromptLookupTokenIterator.effectiveMinNGram(replaysRejections: true, routesExperts: false) == 3)
        #expect(PromptLookupTokenIterator.effectiveMinNGram(replaysRejections: false, routesExperts: true) == 3)
    }

    @Test("NemotronCascade3 greedy lookup matches stock TokenIterator across dense and quantized weights with zero replay rounds",
          arguments: [Optional<Int>.none, 2, 4])
    func cascade3GreedyParityAcrossQuants(bits: Int?) throws {
        let model = try Self.makeCascade3(bits: bits)
        if bits != nil {
            #expect(model.modules().contains { $0 is QuantizedSwitchLinear })
        }
        let probeCache = try model.newCache(parameters: nil)
        #expect(PromptLookupTokenIterator.routesExperts(model))
        #expect(!PromptLookupTokenIterator.supports(probeCache, routesExperts: true))
        #expect(PromptLookupTokenIterator.supports(probeCache, routesExperts: false))

        let unit = LookupFixture.unit
        let scripted = Array(unit[4 ..< unit.count]) + unit + unit + unit + unit
        let expected = try LookupFixture.baseline(model, maxTokens: 32, sampler: ScriptedSampler(scripted))
        let run = try Self.runLookup(model, maxTokens: 32, sampler: ScriptedSampler(scripted))
        expectTokenSequence(run.tokens, expected)

        #expect(run.iterator.nativeRewindLimit == NemotronMambaCache.maximumRewind)
        #expect(!run.iterator.replaysRejections)
        #expect(run.iterator.replayRounds == 0)
        #expect(run.iterator.minNGram == 3)
        let telemetry = try #require(run.iterator.speculativeDecodingTelemetry)
        #expect(telemetry.acceptedDraftTokenCount > 0)
        #expect(telemetry.emittedTokenCount == run.tokens.count)
        #expect(telemetry.targetVerifiedTokenCount == telemetry.draftTokenCount + telemetry.targetModelCallCount - run.iterator.replayRounds)

        let mambas = run.cache.compactMap { $0 as? NemotronMambaCache }
        #expect(!mambas.isEmpty)
        #expect(mambas.allSatisfy { !$0.isRewindArmed && $0.checkpointCount == 0 })
    }

    @Test("NemotronCascade3 native rewind handles rejected drafts with zero replay rounds and exact cache state")
    func cascade3RejectedDraftsZeroReplayAndExactState() throws {
        let model = try Self.makeCascade3(bits: nil)
        let unit = LookupFixture.unit
        let script = (0 ..< 6).flatMap { round in Array(unit[4 ..< 8]) + [240 + round] + Array(unit[0 ..< 4]) }
        let run = try Self.runLookup(model, maxTokens: script.count, sampler: ScriptedSampler(script))
        expectTokenSequence(run.tokens, script)
        #expect(run.iterator.replayRounds == 0)
        let telemetry = try #require(run.iterator.speculativeDecodingTelemetry)
        #expect(telemetry.rejectedDraftTokenCount > 0)
        #expect(telemetry.targetVerifiedTokenCount == telemetry.draftTokenCount + telemetry.targetModelCallCount)

        let reference = try model.newCache(parameters: nil)
        eval(model(MLXArray(LookupFixture.prompt.map(Int32.init))[.newAxis], cache: reference))
        for token in run.tokens.dropLast() {
            eval(model(MLXArray([Int32(token)])[.newAxis], cache: reference))
        }
        for (live, plain) in zip(run.cache, reference) {
            #expect(live.offset == plain.offset)
            guard let lm = live as? NemotronMambaCache, let rm = plain as? NemotronMambaCache else { continue }
            #expect(!lm.isRewindArmed && lm.checkpointCount == 0)
            let l0 = try #require(lm[0])
            let r0 = try #require(rm[0])
            let l1 = try #require(lm[1])
            let r1 = try #require(rm[1])
            eval(l0, r0, l1, r1)
            #expect(abs(l0.asType(.float32) - r0.asType(.float32)).max().item(Float.self) <= 1e-5)
            #expect(abs(l1.asType(.float32) - r1.asType(.float32)).max().item(Float.self) <= 1e-5)
        }
    }

    @Test("Non-rewind hybrid MoE raises minNGram to 4, disables recycling, and preserves exact greedy parity")
    func nonRewindHybridMoeRaisesThresholdAndSkipsRecycling() throws {
        let model = try TinyModel.make(.lfm2Moe)
        let threeGramPrompt = [1, 2, 3, 40, 50, 60, 70, 80, 1, 2, 3]
        let nonRepeating = Array(200 ..< 216)
        let expected = try LookupFixture.baseline(model, prompt: threeGramPrompt, maxTokens: 16, sampler: ScriptedSampler(nonRepeating))
        let run = try Self.runLookup(model, prompt: threeGramPrompt, maxTokens: 16, sampler: ScriptedSampler(nonRepeating), recycling: true)
        expectTokenSequence(run.tokens, expected)
        #expect(run.iterator.nativeRewindLimit == 0)
        #expect(run.iterator.replaysRejections)
        #expect(run.iterator.minNGram == 4)
        #expect(!run.iterator.recyclesTokens)
        #expect(run.iterator.replayRounds == 0)
        #expect(run.iterator.speculativeDecodingTelemetry == nil)

        let fullExpected = try LookupFixture.baseline(model, maxTokens: 48)
        let fullRun = try Self.runLookup(model, maxTokens: 48, recycling: true)
        expectTokenSequence(fullRun.tokens, fullExpected)
        let telemetry = try #require(fullRun.iterator.speculativeDecodingTelemetry)
        #expect(fullRun.iterator.replayRounds <= telemetry.roundCount)
    }

    @Test("Single-token draft cap preserves exact greedy parity and cache offsets without breaking the pipeline")
    func singleTokenDraftCapAndPipelineParity() throws {
        let model = try Self.makeCascade3(bits: 4)
        let expected = try LookupFixture.baseline(model, maxTokens: 32)
        let run = try Self.runLookup(model, maxTokens: 32, maxDraftTokens: 1)
        expectTokenSequence(run.tokens, expected)
        #expect(run.cache.allSatisfy { $0.offset == LookupFixture.prompt.count + run.tokens.count - 1 })
        #expect(run.iterator.replayRounds == 0)
    }

    @Test("commitSpeculatedCache replay asyncEval includes cache layer state arrays alongside the lookahead token")
    func commitSpeculatedCacheEvaluatesLayerStates() throws {
        let model = try TinyModel.make(.qwen35)
        let unit = LookupFixture.unit
        let script = (0 ..< 6).flatMap { round in Array(unit[4 ..< 8]) + [240 + round] + Array(unit[0 ..< 4]) }
        let run = try Self.runLookup(model, maxTokens: script.count, sampler: ScriptedSampler(script), recycling: true)
        expectTokenSequence(run.tokens, script)
        #expect(run.iterator.replayRounds > 0)
        let stateCount = run.cache.reduce(0) { $0 + $1.state.count }
        #expect(stateCount > 0)
        #expect(run.iterator.evalTargets.count >= stateCount + 1)
    }

    @Test("consumeDraft keeps lookahead warm across mismatching drafts on dense and native-rewind models",
          arguments: [false, true])
    func consumeDraftMismatchKeepsPipelineConsistent(useCascade3: Bool) throws {
        let model: any LanguageModel = useCascade3 ? try Self.makeCascade3(bits: nil) : try TinyModel.make(.qwen3)
        let trigger = Array(LookupFixture.unit[0 ..< 3])
        let script = [210, 211] + trigger + [220, 221, 222] + trigger + [223, 224, 225]
        let run = try Self.runLookup(model, maxTokens: script.count, sampler: ScriptedSampler(script))
        expectTokenSequence(run.tokens, script)
        #expect(run.cache.allSatisfy { $0.offset == LookupFixture.prompt.count + run.tokens.count - 1 })
        #expect(run.iterator.replayRounds == 0)
    }
}
