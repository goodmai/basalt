import ArgumentParser
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("W49LastKVEngineWiringTests", .serialized)
struct W49LastKVEngineWiringTests {
    private static func assertSendable<T: Sendable>(_: T.Type) {}

    private static func makeTokenBatch(start: Int, count: Int, vocabSize: Int) -> MLXArray {
        let ids = (0 ..< count).map { idx in
            Int32(2 + ((start + idx) * 13 + 5) % max(1, vocabSize - 4))
        }
        return MLXArray(ids, [1, count])
    }

    private static func allFinite(_ tensor: MLXArray) -> Bool {
        let values = tensor.asType(.float32).asArray(Float.self)
        return !values.isEmpty && values.allSatisfy { $0.isFinite }
    }

    private static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        abs(lhs.asType(.float32) - rhs.asType(.float32)).max().item(Float.self)
    }

    @Test("LastKVRetentionOptions parses defaults and explicit CLI flags and resolves valid configs")
    func cliParsingAndRuntimeOptionResolution() throws {
        Self.assertSendable(LastKVRetentionOptions.self)
        Self.assertSendable(LastKVRetentionRuntimeOptions.self)
        Self.assertSendable(LastKVRetentionTelemetrySnapshot.self)
        Self.assertSendable(LastKVRetentionCacheFactory.self)

        let modelConfig = try LastKVCacheTests.makeConfig(layers: 3, chunkSize: 4, maxPositionEmbeddings: 128)

        let defaults = try LastKVRetentionOptions.parse([])
        #expect(defaults.budget == nil)
        #expect(defaults.sinkTokens == 4)
        #expect(defaults.recentWindow == nil)
        #expect(defaults.observationWindow == 1)
        let defaultRuntime = try defaults.makeRuntimeOptions()
        #expect(!defaultRuntime.isEnabled)
        #expect(try defaultRuntime.validated(for: modelConfig) == nil)
        #expect(try defaults.resolvedConfig(for: modelConfig) == nil)

        let explicit = try LastKVRetentionOptions.parse([
            "--lastkv-retention-budget", "16",
            "--lastkv-sink-tokens", "2",
            "--lastkv-recent-window", "4",
            "--lastkv-observation-window", "3",
        ])
        let runtime = try explicit.makeRuntimeOptions()
        #expect(runtime == LastKVRetentionRuntimeOptions(budget: 16, sinkTokens: 2, recentWindow: 4, observationWindow: 3))
        let resolved = try #require(try runtime.validated(for: modelConfig))
        #expect(resolved == (try LastKVSelectiveRetentionConfig(sinkCount: 2, recentWindow: 4, maxBudget: 16, observationWindow: 3)))
        #expect(resolved.middleBudget == 10)

        let autoRecent = try LastKVRetentionOptions.parse(["--lastkv-retention-budget", "10", "--lastkv-sink-tokens", "2"])
        let derived = try #require(try autoRecent.resolvedConfig(for: modelConfig))
        #expect(derived.sinkCount == 2)
        #expect(derived.recentWindow == 4)
        #expect(derived.maxBudget == 10)
        #expect(derived.middleBudget == 4)

        let tightAutoRecent = try LastKVRetentionOptions.parse(["--lastkv-retention-budget", "5", "--lastkv-sink-tokens", "3"])
        let tightDerived = try #require(try tightAutoRecent.resolvedConfig(for: modelConfig))
        #expect(tightDerived.sinkCount == 3)
        #expect(tightDerived.recentWindow == 2)
        #expect(tightDerived.middleBudget == 0)

        let encoded = try JSONEncoder().encode(runtime)
        let decoded = try JSONDecoder().decode(LastKVRetentionRuntimeOptions.self, from: encoded)
        #expect(decoded == runtime)
        let minimalJSON = Data("{\"budget\":12}".utf8)
        let minimalDecoded = try JSONDecoder().decode(LastKVRetentionRuntimeOptions.self, from: minimalJSON)
        #expect(minimalDecoded == LastKVRetentionRuntimeOptions(budget: 12, sinkTokens: 4, recentWindow: nil, observationWindow: 1))
    }

    @Test(
        "LastKVRetentionOptions rejects invalid CLI flags fail-closed",
        arguments: [
            ["--lastkv-sink-tokens=-1"],
            ["--lastkv-retention-budget", "16", "--lastkv-sink-tokens=-2"],
            ["--lastkv-retention-budget", "8", "--lastkv-sink-tokens", "5", "--lastkv-recent-window", "4"],
            ["--lastkv-retention-budget", "3", "--lastkv-sink-tokens", "4"],
            ["--lastkv-observation-window", "0"],
            ["--lastkv-retention-budget", "16", "--lastkv-observation-window", "0"],
            ["--lastkv-retention-budget", "16", "--lastkv-observation-window=-1"],
            ["--lastkv-retention-budget", "0"],
            ["--lastkv-retention-budget=-8"],
            ["--lastkv-retention-budget", "16", "--lastkv-recent-window=-1"],
            ["--lastkv-recent-window", "4"],
        ]
    )
    func cliRejectsInvalidOptionsFailClosed(arguments: [String]) {
        #expect(throws: (any Error).self) {
            _ = try LastKVRetentionOptions.parse(arguments)
        }
    }

    @Test("Direct validate, makeRuntimeOptions, validated(for:), and ServeCommand compatibility enforce fail-closed guards")
    func directValidationOverflowAndServeCommandConflicts() throws {
        let modelConfig = try LastKVCacheTests.makeConfig(layers: 3, chunkSize: 4, maxPositionEmbeddings: 128)
        let badCases: [LastKVRetentionRuntimeOptions] = [
            LastKVRetentionRuntimeOptions(budget: nil, sinkTokens: -1, recentWindow: nil, observationWindow: 1),
            LastKVRetentionRuntimeOptions(budget: 8, sinkTokens: 4, recentWindow: 5, observationWindow: 1),
            LastKVRetentionRuntimeOptions(budget: 12, sinkTokens: 2, recentWindow: 4, observationWindow: 0),
            LastKVRetentionRuntimeOptions(budget: 0, sinkTokens: 0, recentWindow: nil, observationWindow: 1),
            LastKVRetentionRuntimeOptions(budget: Int.min, sinkTokens: 0, recentWindow: nil, observationWindow: 1),
            LastKVRetentionRuntimeOptions(budget: Int.max, sinkTokens: 0, recentWindow: nil, observationWindow: 1),
            LastKVRetentionRuntimeOptions(budget: Int(Int32.max), sinkTokens: Int(Int32.max), recentWindow: 1, observationWindow: 1),
            LastKVRetentionRuntimeOptions(budget: 16, sinkTokens: 2, recentWindow: 4, observationWindow: Int.max),
            LastKVRetentionRuntimeOptions(budget: nil, sinkTokens: 4, recentWindow: 4, observationWindow: 1),
        ]
        for bad in badCases {
            #expect(throws: BasaltError.self) {
                _ = try bad.validated(for: modelConfig)
            }
            var cli = LastKVRetentionOptions()
            cli.budget = bad.budget
            cli.sinkTokens = bad.sinkTokens
            cli.recentWindow = bad.recentWindow
            cli.observationWindow = bad.observationWindow
            #expect(throws: ValidationError.self) {
                try cli.validate()
            }
            #expect(throws: ValidationError.self) {
                _ = try cli.makeRuntimeOptions()
            }
        }

        let active = try LastKVRetentionOptions.parse(["--lastkv-retention-budget", "16", "--lastkv-sink-tokens", "2"])
        let inactive = try LastKVRetentionOptions.parse([])
        for conflicting in [
            ["--experimental-paged-kv"],
            ["--experimental-ring-attention", "2"],
            ["--kv-bits", "4"],
            ["--attention-backend", "moba"],
        ] {
            let serve = try ServeCommand.parse(conflicting)
            #expect(throws: ValidationError.self) {
                try serve.validateLastKVRetention(active)
            }
            #expect(throws: Never.self) {
                try serve.validateLastKVRetention(inactive)
            }
        }
    }
}

extension W49LastKVEngineWiringTests {
    @Test("LastKVRetentionCacheFactory constructs stock or retention caches on TinyModel LastKV with chunk-0 parity and fail-closed guards")
    func factoryConstructionParityAndFailClosedGuards() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178899)
        model.train(false)

        let inactiveCaches = try LastKVRetentionCacheFactory.makeCaches(
            for: model,
            options: LastKVRetentionRuntimeOptions()
        )
        #expect(inactiveCaches.count == model.config.numHiddenLayers)
        #expect(!LastKVRetentionCacheFactory.isRetentionActive(in: inactiveCaches))
        #expect(inactiveCaches.allSatisfy { $0 is LastKVLayerCacheAdapter })
        let inactiveSnap = LastKVRetentionCacheFactory.telemetry(for: inactiveCaches)
        #expect(inactiveSnap == LastKVRetentionTelemetrySnapshot())
        #expect(!inactiveSnap.isActive)

        let activeOptions = LastKVRetentionRuntimeOptions(budget: 10, sinkTokens: 2, recentWindow: 4, observationWindow: 2)
        let retentionCaches = try LastKVRetentionCacheFactory.makeCaches(for: model, options: activeOptions)
        #expect(retentionCaches.count == model.config.numHiddenLayers)
        #expect(LastKVRetentionCacheFactory.isRetentionActive(in: retentionCaches))
        let typedLayers = retentionCaches.compactMap { $0 as? LastKVSelectiveRetentionCache }
        #expect(typedLayers.count == model.config.numHiddenLayers)
        #expect(Set(typedLayers.map { ObjectIdentifier($0) }).count == model.config.numHiddenLayers)
        #expect(typedLayers.allSatisfy { $0.offset == 0 && $0.isTrimmable && $0.maxSize == 10 })
        let initialSnap = LastKVRetentionCacheFactory.telemetry(for: retentionCaches)
        #expect(initialSnap == LastKVRetentionTelemetrySnapshot(compactionCount: 0, evictedTokens: 0, residentTokens: 0, maxBudget: 10))
        #expect(initialSnap.isActive)

        let chunk0 = Self.makeTokenBatch(start: 0, count: model.config.chunkSize, vocabSize: model.vocabularySize)
        let stockLogits = try LastKVRetentionCacheFactory.forward(model: model, inputIds: chunk0, caches: inactiveCaches)
        let retentionLogits = try LastKVRetentionCacheFactory.forward(model: model, inputIds: chunk0, caches: retentionCaches)
        eval(stockLogits, retentionLogits)
        #expect(Self.allFinite(stockLogits))
        #expect(Self.allFinite(retentionLogits))
        #expect(Self.maxAbsDiff(retentionLogits, stockLogits) <= 1e-4)
        let exactGreedy = arrayEqual(argMax(retentionLogits, axis: -1), argMax(stockLogits, axis: -1)).item(Bool.self)
        #expect(exactGreedy)
        #expect(typedLayers.allSatisfy { $0.offset == 4 && $0.isTrimmable })

        let trimmed = retentionCaches.map { $0.trim(1) }
        #expect(trimmed == Array(repeating: 1, count: model.config.numHiddenLayers))
        let afterTrimSnap = LastKVRetentionCacheFactory.telemetry(for: retentionCaches)
        #expect(afterTrimSnap == LastKVRetentionTelemetrySnapshot(compactionCount: 0, evictedTokens: 0, residentTokens: 3, maxBudget: 10))

        let alternateConfig = try LastKVSelectiveRetentionConfig(sinkCount: 1, recentWindow: 3, maxBudget: 8)
        let rewrapped = LastKVRetentionCacheFactory.wrap(retentionCaches, config: alternateConfig)
        let rewrappedTyped = rewrapped.compactMap { $0 as? LastKVSelectiveRetentionCache }
        #expect(rewrappedTyped.count == model.config.numHiddenLayers)
        #expect(rewrappedTyped.allSatisfy { $0.config == alternateConfig && $0.offset == 0 })

        #expect(throws: BasaltError.self) {
            _ = try LastKVRetentionCacheFactory.makeCaches(
                for: model,
                options: activeOptions,
                parameters: GenerateParameters(kvBits: 4)
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try LastKVRetentionCacheFactory.makeCaches(
                for: model,
                options: activeOptions,
                parameters: GenerateParameters(maxKVSize: 16)
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try LastKVRetentionCacheFactory.forward(
                model: model,
                inputIds: chunk0,
                caches: [retentionCaches[0], retentionCaches[0], retentionCaches[2]]
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try LastKVRetentionCacheFactory.forward(
                model: model,
                inputIds: MLXArray.zeros([1, 2], dtype: .float32),
                caches: retentionCaches
            )
        }
    }
}

extension W49LastKVEngineWiringTests {
    private static func assertCompactedLayerState(
        _ layers: [LastKVSelectiveRetentionCache],
        caches: [any KVCache],
        totalSeen: Int,
        expectedCompactions: Int,
        maxBudget: Int
    ) {
        let expectedEvicted = totalSeen - maxBudget
        #expect(layers.allSatisfy { $0.offset == totalSeen && !$0.isTrimmable && $0.storedCount == maxBudget && $0.evictedCount == expectedEvicted })
        for layer in layers {
            #expect(Array(layer.retainedPositions.prefix(2)) == [0, 1])
            #expect(Array(layer.retainedPositions.suffix(4)) == Array((totalSeen - 4) ..< totalSeen))
            #expect(zip(layer.retainedPositions, layer.retainedPositions.dropFirst()).allSatisfy { $0 < $1 })
        }
        let snap = LastKVRetentionCacheFactory.telemetry(for: caches)
        #expect(snap == LastKVRetentionTelemetrySnapshot(
            compactionCount: expectedCompactions,
            evictedTokens: expectedEvicted,
            residentTokens: maxBudget,
            maxBudget: maxBudget
        ))
        #expect(snap.logicalTokens == totalSeen)
    }

    @Test("Multi-step prefill and decode beyond maxBudget triggers compaction, keeps offset monotonic, emits finite logits and exact telemetry")
    func multiStepPrefillAndDecodeBeyondMaxBudget() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178901)
        model.train(false)
        let options = LastKVRetentionRuntimeOptions(budget: 10, sinkTokens: 2, recentWindow: 4, observationWindow: 2)
        let caches = try LastKVRetentionCacheFactory.makeCaches(for: model, options: options)
        let layers = caches.compactMap { $0 as? LastKVSelectiveRetentionCache }
        try #require(layers.count == model.config.numHiddenLayers)

        let prefillA = Self.makeTokenBatch(start: 0, count: 6, vocabSize: model.vocabularySize)
        let logitsA = try LastKVRetentionCacheFactory.forward(model: model, inputIds: prefillA, caches: caches)
        eval(logitsA)
        #expect(logitsA.shape == [1, 6, model.vocabularySize])
        #expect(Self.allFinite(logitsA))
        #expect(layers.allSatisfy { $0.offset == 6 && $0.isTrimmable && $0.storedCount == 6 })
        #expect(LastKVRetentionCacheFactory.telemetry(for: caches) == LastKVRetentionTelemetrySnapshot(
            compactionCount: 0, evictedTokens: 0, residentTokens: 6, maxBudget: 10
        ))

        let prefillB = Self.makeTokenBatch(start: 6, count: 6, vocabSize: model.vocabularySize)
        let logitsB = try LastKVRetentionCacheFactory.forward(model: model, inputIds: prefillB, caches: caches)
        eval(logitsB)
        #expect(logitsB.shape == [1, 6, model.vocabularySize])
        #expect(Self.allFinite(logitsB))
        Self.assertCompactedLayerState(layers, caches: caches, totalSeen: 12, expectedCompactions: 1, maxBudget: 10)

        var lastLogits = logitsB
        var totalSeen = 12
        var expectedCompactions = 1
        for _ in 0 ..< 6 {
            let nextToken = argMax(lastLogits[0, -1], axis: -1).item(Int.self)
            #expect((0 ..< model.vocabularySize).contains(nextToken))
            let stepLogits = try LastKVRetentionCacheFactory.forward(model: model, inputIds: MLXArray([Int32(nextToken)], [1, 1]), caches: caches)
            eval(stepLogits)
            totalSeen += 1
            expectedCompactions += 1
            #expect(stepLogits.shape == [1, 1, model.vocabularySize])
            #expect(Self.allFinite(stepLogits))
            Self.assertCompactedLayerState(layers, caches: caches, totalSeen: totalSeen, expectedCompactions: expectedCompactions, maxBudget: 10)
            lastLogits = stepLogits
        }
    }

    @Test("LastKVRetentionModel drives TokenIterator chunked prefill and decode beyond maxBudget with isolated forks")
    func tokenIteratorAdapterAndForkIsolation() throws {
        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178902)
        model.train(false)
        let options = LastKVRetentionRuntimeOptions(budget: 10, sinkTokens: 2, recentWindow: 4, observationWindow: 2)
        let wrapped = try LastKVRetentionCacheFactory.makeModelAdapter(for: model, options: options)
        let prompt = (0 ..< 12).map { Int32(2 + ($0 * 11 + 3) % (model.vocabularySize - 4)) }
        let params = GenerateParameters(maxTokens: 6, temperature: 0, prefill: .init(stepSize: 4))
        let cache = try wrapped.newCache(parameters: params)
        let generated = Array(try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt)),
            model: wrapped,
            cache: cache,
            parameters: params
        ))
        try #require(generated.count == 6)
        #expect(generated.allSatisfy { (0 ..< model.vocabularySize).contains($0) })
        let expectedSeen = prompt.count + generated.count
        #expect(cache.allSatisfy { $0.offset == expectedSeen && !$0.isTrimmable })
        let snap = LastKVRetentionCacheFactory.telemetry(for: cache)
        #expect(snap.maxBudget == 10)
        #expect(snap.residentTokens == 10)
        #expect(snap.evictedTokens == expectedSeen - 10)
        #expect(snap.compactionCount > 0)
        #expect(snap.logicalTokens == expectedSeen)

        let forkA = cache.map { $0.copy() }
        let forkB = cache.map { $0.copy() }
        let outA = try LastKVRetentionCacheFactory.forward(model: model, inputIds: MLXArray([Int32(5)], [1, 1]), caches: forkA)
        let outB = try LastKVRetentionCacheFactory.forward(model: model, inputIds: MLXArray([Int32(25)], [1, 1]), caches: forkB)
        eval(outA, outB)
        #expect(Self.allFinite(outA))
        #expect(Self.allFinite(outB))
        #expect(forkA.allSatisfy { $0.offset == expectedSeen + 1 })
        #expect(forkB.allSatisfy { $0.offset == expectedSeen + 1 })
        #expect(cache.allSatisfy { $0.offset == expectedSeen })
        #expect(Self.maxAbsDiff(outA, outB) > 0)
    }
}

extension W49LastKVEngineWiringTests {
    @Test("ServeCommand parses LastKV retention flags, validates conflicts, and wires EngineConfiguration")
    func serveCommandEndToEndWiringAndValidation() async throws {
        let parsed = try ServeCommand.parse([
            "--lastkv-retention-budget", "16",
            "--lastkv-sink-tokens", "2",
            "--lastkv-recent-window", "4",
            "--lastkv-observation-window", "3",
        ])
        #expect(throws: Never.self) {
            try parsed.validate()
        }
        let engine = try parsed.makeEngine()
        let config = await engine.configuration
        #expect(config.lastKVRetention == LastKVRetentionRuntimeOptions(
            budget: 16,
            sinkTokens: 2,
            recentWindow: 4,
            observationWindow: 3
        ))
        #expect(!config.allowsAutoSpeculative)

        let defaults = try ServeCommand.parse([])
        #expect(throws: Never.self) {
            try defaults.validate()
        }
        let defaultEngine = try defaults.makeEngine()
        let defaultConfig = await defaultEngine.configuration
        #expect(!defaultConfig.lastKVRetention.isEnabled)

        for conflicting in [
            ["--lastkv-retention-budget", "16", "--kv-bits", "4"],
            ["--lastkv-retention-budget", "16", "--experimental-paged-kv"],
            ["--lastkv-retention-budget", "16", "--experimental-ring-attention", "2"],
            ["--lastkv-retention-budget", "16", "--attention-backend", "moba"],
            ["--lastkv-retention-budget", "16", "--experimental-kv-shared-row"],
            ["--lastkv-retention-budget", "16", "--experimental-kv-unrotated-key"],
        ] {
            #expect(throws: (any Error).self) {
                _ = try ServeCommand.parse(conflicting)
            }
        }
        for conflictingBase in [
            ["--kv-bits", "4"],
            ["--experimental-paged-kv"],
            ["--experimental-ring-attention", "2"],
            ["--attention-backend", "moba"],
            ["--experimental-kv-shared-row"],
            ["--experimental-kv-unrotated-key"],
        ] {
            var cmd = try ServeCommand.parse(conflictingBase)
            cmd.kvCache.lastKVRetention.budget = 16
            #expect(throws: ValidationError.self) {
                try cmd.validate()
            }
            #expect(throws: ValidationError.self) {
                _ = try cmd.makeEngine()
            }
        }
    }

    @Test("LastKVRetentionCacheFactory configures LastKVModel directly and rejects non-LastKV models fail-closed")
    func directModelConfigurationAndFailClosedNonLastKV() throws {
        let active = LastKVRetentionRuntimeOptions(budget: 10, sinkTokens: 2, recentWindow: 4, observationWindow: 2)
        #expect(throws: BasaltError.self) {
            try LastKVRetentionCacheFactory.validateModelType("qwen3", options: active)
        }
        #expect(throws: BasaltError.self) {
            try LastKVRetentionCacheFactory.validateModelType(nil, options: active)
        }
        #expect(throws: Never.self) {
            try LastKVRetentionCacheFactory.validateModelType(LastKVModel.modelType, options: active)
        }
        #expect(throws: Never.self) {
            try LastKVRetentionCacheFactory.validateModelType("qwen3", options: LastKVRetentionRuntimeOptions())
        }

        let qwen = try TinyModel.make(.qwen3Small)
        #expect(throws: BasaltError.self) {
            try LastKVRetentionCacheFactory.configureLoadedModel(qwen, options: active)
        }

        let model = try TinyModel.make(.lastKV, useLlama3Scaling: true, seed: 178905)
        model.train(false)
        try LastKVRetentionCacheFactory.configureLoadedModel(model, options: active)
        let prompt = (0 ..< 12).map { Int32(2 + ($0 * 7 + 5) % (model.vocabularySize - 4)) }
        let params = GenerateParameters(maxTokens: 5, temperature: 0, prefill: .init(stepSize: 4))
        let cache = try model.newCache(parameters: params)
        #expect(LastKVRetentionCacheFactory.isRetentionActive(in: cache))
        let generated = Array(try TokenIterator(
            input: LMInput(tokens: MLXArray(prompt)),
            model: model,
            cache: cache,
            parameters: params
        ))
        try #require(generated.count == 5)
        let snap = LastKVRetentionCacheFactory.telemetry(for: cache)
        #expect(snap.maxBudget == 10)
        #expect(snap.residentTokens == 10)
        #expect(snap.evictedTokens == prompt.count + generated.count - 10)
        #expect(snap.compactionCount > 0)

        try LastKVRetentionCacheFactory.configureLoadedModel(model, options: LastKVRetentionRuntimeOptions())
        let stockCache = try model.newCache(parameters: params)
        #expect(!LastKVRetentionCacheFactory.isRetentionActive(in: stockCache))
    }

    @Test("ServeCommand.load fails closed on non-LastKV checkpoint when --lastkv-retention-budget is set")
    func serveCommandLoadFailsClosedOnNonLastKV() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "w49-lastkv-nonlastkv-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data("{\"model_type\":\"qwen3\"}".utf8).write(to: dir.appending(component: "config.json"))

        let cmd = try ServeCommand.parse(["--lastkv-retention-budget", "16", "--no-model-probe"])
        let engine = try cmd.makeEngine()
        let orchestrator = ModelOrchestratorActor(engine: engine)
        await #expect(throws: BasaltError.self) {
            try await cmd.load(orchestrator, from: dir.path)
        }
        let loaded = await engine.isLoaded
        #expect(!loaded)
    }
}
