import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class OracleGreedyDrafter: Module, MTPDrafterModel {
    let tokens: [Int32]
    let maximumBlockSize: Int? = 4
    let requiresSharedTargetKV = false
    let requiresPromptPrefill = false
    let requiresGreedySampling = false

    init(tokens: [Int32]) {
        self.tokens = tokens
        super.init()
    }

    func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] { weights }

    func draftBlock(target _: any LanguageModel, input: MTPDraftInput, sampler _: any LogitSampler) -> MLXArray {
        let count = max(1, input.blockSize - 1)
        return MLXArray(Array(tokens.prefix(count))).reshaped(1, count)
    }
}

@Suite("NemotronMTPSpeculativeIterator full lifecycle, greedy parity, lookahead rewind and probe refusal (#1692)", .serialized)
struct NemotronMTPSpeculativeIteratorTests {
    private static func plainGreedy(
        model: NemotronLightningModel,
        prompt: [Int32],
        count: Int
    ) throws -> (tokens: [Int], cache: [any KVCache]) {
        let cache = try model.newCache(parameters: nil)
        var logits = model(MLXArray(prompt).reshaped(1, prompt.count), cache: cache)
        var out: [Int] = []
        out.reserveCapacity(count)
        for _ in 0 ..< count {
            let tok = argMax(logits[0..., -1, 0...], axis: -1).item(Int.self)
            out.append(tok)
            if out.count < count {
                logits = model(MLXArray([Int32(tok)]).reshaped(1, 1), cache: cache)
            }
        }
        return (out, cache)
    }

    private static func mambasDisarmed(in cache: [any KVCache]) -> Bool {
        let mambas = cache.compactMap { $0 as? NemotronMambaCache }
        return !mambas.isEmpty && mambas.allSatisfy { !$0.isRewindArmed && $0.checkpointCount == 0 }
    }

    @Test("Real NemotronHMTPDraftModel runs prompt >16 and multi-round >16 generated tokens with exact greedy parity and clean disarm")
    func fullLifecycleMatchesPlainGreedy() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16925, pattern: "ME*EM")
        let prompt: [Int32] = (0 ..< 24).map { Int32(2 + ($0 * 7) % 100) }
        let expected = try Self.plainGreedy(model: model, prompt: prompt, count: 22).tokens

        let rawDrafter = NemotronHMTPDraftModel(model.configuration, moeLatentSize: model.moeLatentSize)
        eval(rawDrafter)
        let drafter = GreedyDraftingMTPDrafter(rawDrafter)
        let cache = try model.newCache(parameters: nil)
        let params = GenerateParameters(maxTokens: 22, temperature: 0)
        var iterator = try NemotronMTPSpeculativeIterator(
            input: LMInput(tokens: MLXArray(prompt)),
            mainModel: model,
            drafter: drafter,
            mainCache: cache,
            parameters: params,
            options: NemotronMTPOptions(blockSize: 2)
        )
        var generated: [Int] = []
        while let tok = iterator.next() {
            generated.append(tok)
        }
        #expect(generated == expected)
        #expect(iterator.proposedDraftTokens > 0)
        #expect(iterator.passthroughReason == nil)
        #expect(iterator.speculativeDecodingTelemetry != nil)
        #expect(Self.mambasDisarmed(in: cache))
    }
}

extension NemotronMTPSpeculativeIteratorTests {
    @Test("Early stop via discardGeneratedToken and finalize rewinds unconsumed lookahead to exact reference cache state")
    func earlyStopAndFinalizeRewindLookahead() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16927, pattern: "ME*EM")
        let prompt: [Int32] = (0 ..< 20).map { Int32(3 + ($0 * 5) % 90) }
        let full = try Self.plainGreedy(model: model, prompt: prompt, count: 6).tokens
        let oracle = OracleGreedyDrafter(tokens: Array(full[1 ... 3]).map(Int32.init))

        for useDiscard in [true, false] {
            let cache = try model.newCache(parameters: nil)
            let params = GenerateParameters(maxTokens: 10, temperature: 0)
            var iterator = try NemotronMTPSpeculativeIterator(
                input: LMInput(tokens: MLXArray(prompt)),
                mainModel: model,
                drafter: oracle,
                mainCache: cache,
                parameters: params,
                options: NemotronMTPOptions(blockSize: 4)
            )
            let first = try #require(iterator.next())
            #expect(first == full[0])
            let second = try #require(iterator.next())
            #expect(second == full[1])
            #expect(iterator.acceptedDraftTokens >= 2)
            #expect(iterator.committedPendingTokenCount >= 2)

            if useDiscard {
                iterator.discardGeneratedToken()
            } else {
                iterator.finalize()
            }
            #expect(Self.mambasDisarmed(in: cache))
            let expectedOffset = prompt.count + 2
            #expect(cache.allSatisfy { $0.offset == expectedOffset })

            let refCache = try model.newCache(parameters: nil)
            let refInput = prompt + [Int32(full[0]), Int32(full[1])]
            eval(model(MLXArray(refInput).reshaped(1, refInput.count), cache: refCache))
            let continuation = MLXArray([Int32(full[2])]).reshaped(1, 1)
            try NemotronMambaRewindContractTests.assertCachesMatch(cache, refCache, model: model, continuation: continuation)
        }
    }

    @Test("Non-greedy temperature with requiresGreedySampling runs passthrough >16 tokens while keeping cache disarmed")
    func passthroughKeepsCacheDisarmed() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16928, pattern: "ME*EM")
        let prompt: [Int32] = (0 ..< 18).map { Int32(4 + ($0 * 3) % 80) }
        let drafter = NemotronHMTPDraftModel(model.configuration, moeLatentSize: model.moeLatentSize)
        eval(drafter)
        let cache = try model.newCache(parameters: nil)
        let params = GenerateParameters(maxTokens: 20, temperature: 0.7)
        var iterator = try NemotronMTPSpeculativeIterator(
            input: LMInput(tokens: MLXArray(prompt)),
            mainModel: model,
            drafter: drafter,
            mainCache: cache,
            parameters: params,
            options: NemotronMTPOptions(blockSize: 2)
        )
        #expect(iterator.passthroughReason != nil)
        var emitted = 0
        while iterator.next() != nil {
            emitted += 1
            #expect(Self.mambasDisarmed(in: cache))
        }
        #expect(emitted == 20)
        #expect(cache.allSatisfy { $0.offset == prompt.count + 19 })
        #expect(Self.mambasDisarmed(in: cache))
    }

    @Test("Startup probe fails closed with NemotronMTPError.nonStageableCache on masked Mamba or non-stageable layer and leaves cache disarmed")
    func startupProbeFailsClosedAndDisarms() throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16929, pattern: "ME*EM")
        let drafter = NemotronHMTPDraftModel(model.configuration, moeLatentSize: model.moeLatentSize)
        eval(drafter)
        let prompt = MLXArray([Int32(1), 2, 3, 4])

        let maskedCache = try model.newCache(parameters: nil)
        if let mamba = maskedCache.first(where: { $0 is NemotronMambaCache }) as? NemotronMambaCache {
            mamba.prepare(lengths: [2])
        }
        #expect(throws: NemotronMTPError.nonStageableCache) {
            _ = try NemotronMTPSpeculativeIterator(
                input: LMInput(tokens: prompt),
                mainModel: model,
                drafter: drafter,
                mainCache: maskedCache,
                parameters: GenerateParameters(maxTokens: 4, temperature: 0),
                options: NemotronMTPOptions(blockSize: 2)
            )
        }
        #expect(Self.mambasDisarmed(in: maskedCache))

        var mixedCache = try model.newCache(parameters: nil)
        mixedCache.append(FastWeightLayerCache(chunkSize: 4, slotCount: 2))
        #expect(throws: NemotronMTPError.nonStageableCache) {
            _ = try NemotronMTPSpeculativeIterator(
                input: LMInput(tokens: prompt),
                mainModel: model,
                drafter: drafter,
                mainCache: mixedCache,
                parameters: GenerateParameters(maxTokens: 4, temperature: 0),
                options: NemotronMTPOptions(blockSize: 2)
            )
        }
        #expect(Self.mambasDisarmed(in: mixedCache))
    }
}
