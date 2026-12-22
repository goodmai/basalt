import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference

private final class CancelTaskBox: Sendable {
    let task = Mutex<Task<Void, Never>?>(nil)
}

private struct ProducerCancelIterator: TokenIteratorProtocol {
    var base: NemotronMTPSpeculativeIterator
    let taskBox: CancelTaskBox
    let triggerCount: Int

    var maxTokens: Int? { base.maxTokens }
    var tokenCount: Int { base.tokenCount }
    var promptPrefillTime: TimeInterval { base.promptPrefillTime }
    var state: LMOutput.State? { base.state }
    var evaluatedModel: (any LanguageModel)? { base.evaluatedModel }
    var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? { base.speculativeDecodingTelemetry }

    mutating func discardGeneratedToken() {
        base.discardGeneratedToken()
    }

    mutating func next() -> Int? {
        if base.tokenCount >= triggerCount, let task = taskBox.task.withLock({ $0 }) {
            task.cancel()
            return nil
        }
        return base.next()
    }
}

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
    @Test("Real generateTask cancellation leaves zero lookahead and disarms cache for emitted prefix (#1692)")
    func cancellationViaGenerateTaskLeavesNoLookaheadAndDisarms() async throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16927, pattern: "ME*EM")
        let prompt: [Int32] = (0 ..< 20).map { Int32(3 + ($0 * 5) % 90) }
        let maxTokens = 30
        let full = try Self.plainGreedy(model: model, prompt: prompt, count: maxTokens + 1).tokens
        let oracle = OracleGreedyDrafter(tokens: Array(full[1 ... 3]).map(Int32.init))
        let cache = try model.newCache(parameters: nil)
        let iterator = try NemotronMTPSpeculativeIterator(
            input: LMInput(tokens: MLXArray(prompt)),
            mainModel: model,
            drafter: oracle,
            mainCache: cache,
            parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0),
            options: NemotronMTPOptions(blockSize: 4)
        )
        let taskBox = CancelTaskBox()
        let wrapped = ProducerCancelIterator(base: iterator, taskBox: taskBox, triggerCount: 2)
        let (stream, task) = generateTask(
            promptTokenCount: prompt.count,
            modelConfiguration: ModelConfiguration(id: "nemotron-cancel"),
            tokenizer: ByteTokenizer(),
            iterator: wrapped
        )
        taskBox.task.withLock { $0 = task }
        var emitted = ""
        var completion: GenerateCompletionInfo?
        for await event in stream {
            switch event {
            case .chunk(let text):
                emitted.append(text)
                if emitted.unicodeScalars.count >= 2 { task.cancel() }
            case .info(let info): completion = info
            case .toolCall, .rejectedToolCall: Issue.record("Unexpected tool call event")
            }
        }
        await task.value
        let info = try #require(completion)
        #expect(info.stopReason == .cancelled)
        let count = info.generationTokenCount
        #expect(count >= 2 && count <= maxTokens)
        #expect(emitted == ByteTokenizer().decode(tokenIds: Array(full.prefix(count)), skipSpecialTokens: false))
        #expect(Self.mambasDisarmed(in: cache))
        let refCount = try #require(cache.first).offset - prompt.count
        #expect(refCount == count || refCount == count - 1)
        #expect(cache.allSatisfy { $0.offset == prompt.count + refCount })
        try #require(full.indices.contains(refCount))
        let refCache = try model.newCache(parameters: nil)
        let refInput = prompt + full.prefix(refCount).map(Int32.init)
        eval(model(MLXArray(refInput).reshaped(1, refInput.count), cache: refCache))
        let continuation = MLXArray([Int32(full[refCount])]).reshaped(1, 1)
        try NemotronMambaRewindContractTests.assertCachesMatch(cache, refCache, model: model, continuation: continuation)
    }

    @Test("Real generateTask stop-token exit leaves zero lookahead and disarms cache (#1692)")
    func stopTokenViaGenerateTaskLeavesNoLookaheadAndDisarms() async throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16927, pattern: "ME*EM")
        let prompt: [Int32] = (0 ..< 20).map { Int32(3 + ($0 * 5) % 90) }
        let full = try Self.plainGreedy(model: model, prompt: prompt, count: 6).tokens
        try #require(full[0] != full[1])
        let oracle = OracleGreedyDrafter(tokens: Array(full[1 ... 3]).map(Int32.init))
        let cache = try model.newCache(parameters: nil)
        let iterator = try NemotronMTPSpeculativeIterator(
            input: LMInput(tokens: MLXArray(prompt)),
            mainModel: model,
            drafter: oracle,
            mainCache: cache,
            parameters: GenerateParameters(maxTokens: 10, temperature: 0),
            options: NemotronMTPOptions(blockSize: 4)
        )
        let (stream, task) = generateTask(
            promptTokenCount: prompt.count,
            modelConfiguration: ModelConfiguration(id: "nemotron-stop", eosTokenIds: [full[1]]),
            tokenizer: ByteTokenizer(),
            iterator: iterator
        )
        var completion: GenerateCompletionInfo?
        for await event in stream {
            if case .info(let info) = event { completion = info }
        }
        await task.value
        #expect(completion?.stopReason == .stop)
        #expect(Self.mambasDisarmed(in: cache))
        #expect(cache.allSatisfy { $0.offset == prompt.count + 2 })
        let refCache = try model.newCache(parameters: nil)
        let refInput = prompt + [Int32(full[0]), Int32(full[1])]
        eval(model(MLXArray(refInput).reshaped(1, refInput.count), cache: refCache))
        let continuation = MLXArray([Int32(full[2])]).reshaped(1, 1)
        try NemotronMambaRewindContractTests.assertCachesMatch(cache, refCache, model: model, continuation: continuation)
    }
}

extension NemotronMTPSpeculativeIteratorTests {
    @Test("GenerationLauncher.handOffMTP falls back to ordinary TokenIterator on RotatingKVCache with exact parity and nil telemetry (#1692)", arguments: [0, 2])
    func handOffMTPFallbackForRotatingKV(keep: Int) async throws {
        let model = try TinyModel.makeNemotronCascade3(seed: 16926, pattern: "ME*EM")
        let prompt: [Int32] = (0 ..< 8).map { Int32(2 + ($0 * 3) % 90) }
        let drafter = NemotronHMTPDraftModel(model.configuration, moeLatentSize: model.moeLatentSize)
        eval(drafter)

        func makeRotating() throws -> [any KVCache] {
            try model.newCache(parameters: nil).map { layer -> any KVCache in
                layer is NemotronMambaCache ? layer : RotatingKVCache(maxSize: 6, keep: keep)
            }
        }

        let refCache = try makeRotating()
        var logits = model(MLXArray(prompt).reshaped(1, prompt.count), cache: refCache)
        var expected: [Int] = []
        for _ in 0 ..< 6 {
            let tok = argMax(logits[0..., -1, 0...], axis: -1).item(Int.self)
            expected.append(tok)
            if expected.count < 6 {
                logits = model(MLXArray([Int32(tok)]).reshaped(1, 1), cache: refCache)
            }
        }

        let cache = try makeRotating()
        let context = ModelContext(
            configuration: ModelConfiguration(id: "nemotron-rot"),
            model: model,
            processor: ByteInputProcessor(),
            tokenizer: ByteTokenizer()
        )
        let params = GenerateParameters(maxTokens: 6, temperature: 0)
        let launcher = GenerationLauncher(
            input: LMInput(tokens: MLXArray(prompt)),
            params: params,
            components: GenerationComponents(),
            tools: nil,
            context: context,
            started: .now
        )
        let (stream, task, _, _) = try launcher.handOffMTP(
            input: LMInput(tokens: MLXArray(prompt)),
            target: model,
            drafter: drafter,
            mainCache: cache,
            drafterState: nil,
            options: MTPHandoffOptions(blockSize: 4, promptTokens: prompt.count, parameters: params)
        )
        var output = ""
        var completion: GenerateCompletionInfo?
        for await event in stream {
            switch event {
            case .chunk(let text): output.append(text)
            case .info(let info): completion = info
            case .toolCall, .rejectedToolCall: Issue.record("Unexpected tool call event")
            }
        }
        await task.value
        let info = try #require(completion)
        #expect(output == ByteTokenizer().decode(tokenIds: expected, skipSpecialTokens: false))
        #expect(info.speculativeDecodingTelemetry == nil)
        #expect(info.proposedDraftTokens == nil)
        #expect(info.acceptedDraftTokens == nil)
        #expect(Self.mambasDisarmed(in: cache))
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

    @Test("Startup probe fails closed with NemotronMTPError.nonStageableCache on masked Mamba, rotating KV, or non-stageable layer and leaves cache disarmed")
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

        for keep in [0, 2] {
            let rotatingCache = try model.newCache(parameters: nil).map { layer -> any KVCache in
                layer is NemotronMambaCache ? layer : RotatingKVCache(maxSize: 6, keep: keep)
            }
            #expect(throws: NemotronMTPError.nonStageableCache) {
                _ = try NemotronMTPSpeculativeIterator(
                    input: LMInput(tokens: prompt),
                    mainModel: model,
                    drafter: drafter,
                    mainCache: rotatingCache,
                    parameters: GenerateParameters(maxTokens: 4, temperature: 0),
                    options: NemotronMTPOptions(blockSize: 2)
                )
            }
            #expect(rotatingCache.allSatisfy { $0.offset == 0 })
            #expect(Self.mambasDisarmed(in: rotatingCache))
        }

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
