import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("W49PrefillTailIntegrationTests", .serialized)
struct W49PrefillTailIntegrationTests {
    struct GreedySummary: Sendable {
        let prefillLogits: [Float]
        let decodeLogits: [[Float]]
        let greedyTokenIDs: [Int]
    }

    struct FamilyCase: Sendable {
        let tinyFamily: TinyModel.Family
        let tailFamily: PrefillTailModelFamily
        let prefix: [Int]
        let editedSuffix: [Int]
        let expectedLayerKind: String
    }

    static let fixedStride4 = PrefillTailScheduleOptions(
        isBalanced: true, hasExplicitStepSize: false, defaultStep: 4, strideKind: .fixedStep
    )

    static let defaultConfig = PrefillTailRuntimeConfig(
        enabled: true, budget: PrefillTailBudget(byteBudget: 64 * 1024 * 1024), schedule: fixedStride4
    )

    static let multiFamilyCases: [FamilyCase] = [
        FamilyCase(
            tinyFamily: .qwen3Small, tailFamily: .swaHybrid,
            prefix: [11, 22, 33, 44, 55, 66, 77, 88], editedSuffix: [99, 110, 121],
            expectedLayerKind: "KVCacheSimple"
        ),
        FamilyCase(
            tinyFamily: .gemma4, tailFamily: .swaHybrid,
            prefix: [5, 13, 21, 29, 37, 45, 53, 61, 69, 77, 85, 93], editedSuffix: [101, 109, 117],
            expectedLayerKind: "RotatingKVCache"
        ),
        FamilyCase(
            tinyFamily: .gdn2, tailFamily: .arraysCacheGDN,
            prefix: [7, 14, 21, 28, 35, 42, 49, 56], editedSuffix: [63, 70, 77],
            expectedLayerKind: "ArraysCache"
        ),
        FamilyCase(
            tinyFamily: .qwen35, tailFamily: .arraysCacheGDN,
            prefix: [7, 14, 21, 28, 35, 42, 49, 56], editedSuffix: [63, 70, 77],
            expectedLayerKind: "MambaCache"
        ),
    ]

    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) -> Float {
        guard lhs.count == rhs.count else { return .infinity }
        var worst: Float = 0
        for index in lhs.indices {
            worst = max(worst, abs(lhs[index] - rhs[index]))
        }
        return worst
    }

    static func greedyToken(from logits: MLXArray) -> Int {
        let token = argMax(logits, axis: -1).asType(.int32)
        eval(token)
        return Int(token.item(Int32.self))
    }

    static func summarizeDecode(
        model: any LanguageModel, cache: [any KVCache], initialState: LMOutput.State?,
        prefillLogits: MLXArray, decodeSteps: Int
    ) -> GreedySummary {
        var state = initialState
        var nextToken = greedyToken(from: prefillLogits)
        var tokenIDs = [nextToken]
        var stepLogits: [[Float]] = []
        stepLogits.reserveCapacity(decodeSteps)
        for _ in 0 ..< decodeSteps {
            let input = LMInput.Text(tokens: MLXArray([Int32(nextToken)])[.newAxis, 0...])
            let stepOut = model(input, cache: cache, state: state)
            state = stepOut.state ?? state
            let logits = stepOut.logits[0, -1, 0...].asType(.float32)
            eval(logits)
            stepLogits.append(logits.asArray(Float.self))
            nextToken = greedyToken(from: logits)
            tokenIDs.append(nextToken)
        }
        let prefillVector = prefillLogits.asType(.float32)
        eval(prefillVector)
        return GreedySummary(prefillLogits: prefillVector.asArray(Float.self), decodeLogits: stepLogits, greedyTokenIDs: tokenIDs)
    }

    static func runColdPrefillAndDecode(model: any LanguageModel, tokens: [Int], decodeSteps: Int) throws -> GreedySummary {
        let cache = try model.newCache(parameters: nil)
        let input = LMInput.Text(tokens: MLXArray(tokens.map(Int32.init))[.newAxis, 0...])
        let out = model(input, cache: cache, state: nil)
        let lastLogits = out.logits[0, -1, 0...]
        eval(lastLogits)
        return summarizeDecode(model: model, cache: cache, initialState: out.state, prefillLogits: lastLogits, decodeSteps: decodeSteps)
    }

    static func runRestoredSuffixAndDecode(
        model: any LanguageModel, restored: PrefillTailRestoreResult, decodeSteps: Int
    ) -> GreedySummary {
        let suffixInput = LMInput.Text(tokens: MLXArray(restored.deltaSuffixTokens.map(Int32.init))[.newAxis, 0...])
        let out = model(suffixInput, cache: restored.layers, state: restored.modelState)
        let lastLogits = out.logits[0, -1, 0...]
        eval(lastLogits)
        return summarizeDecode(
            model: model, cache: restored.layers, initialState: out.state ?? restored.modelState,
            prefillLogits: lastLogits, decodeSteps: decodeSteps
        )
    }

    static func expectSummaryParity(_ actual: GreedySummary, _ expected: GreedySummary, tolerance: Float = 1e-4) {
        #expect(maxAbsDiff(actual.prefillLogits, expected.prefillLogits) < tolerance)
        #expect(actual.greedyTokenIDs == expected.greedyTokenIDs)
        #expect(actual.decodeLogits.count == expected.decodeLogits.count)
        for index in actual.decodeLogits.indices {
            #expect(maxAbsDiff(actual.decodeLogits[index], expected.decodeLogits[index]) < tolerance)
        }
    }

    static func prefillWarmPrefix(model: any LanguageModel, prefix: [Int]) throws -> [any KVCache] {
        let cache = try model.newCache(parameters: nil)
        _ = model(LMInput.Text(tokens: MLXArray(prefix.map(Int32.init))[.newAxis, 0...]), cache: cache, state: nil)
        eval(cache.flatMap { $0.innerState() })
        return cache
    }

    static func prefillChunkedAndCapture(
        coordinator: PrefillTailRuntimeCoordinator, model: any LanguageModel,
        promptTokens: [Int], identity: PrefillTailSlotIdentity, storePolicy: PromptCacheStorePolicy = .store
    ) throws -> PrefillTailCheckpointReceipt? {
        let cache = try model.newCache(parameters: nil)
        let boundary = try #require(coordinator.planBoundary(
            promptLength: promptTokens.count, family: identity.family,
            strideKind: identity.strideKind, slidingWindow: cache.compactMap(\.maxSize).min()
        ))
        var state: LMOutput.State?
        var cursor = 0
        var receipt: PrefillTailCheckpointReceipt?
        while cursor < promptTokens.count {
            let nextEnd = min(cursor + boundary.stride, promptTokens.count)
            let chunk = Array(promptTokens[cursor ..< nextEnd])
            let out = model(LMInput.Text(tokens: MLXArray(chunk.map(Int32.init))[.newAxis, 0...]), cache: cache, state: state)
            state = out.state ?? state
            eval(cache.flatMap { $0.innerState() })
            cursor = nextEnd
            if cursor == boundary.offset {
                receipt = try coordinator.captureAtBoundary(
                    identity: identity, promptTokens: promptTokens, boundary: boundary,
                    cache: cache, modelState: state, storePolicy: storePolicy
                )
            }
        }
        return receipt
    }
}

private actor SerializedPrefillHarness {
    let model: any LanguageModel
    let coordinator: PrefillTailRuntimeCoordinator

    init(family: TinyModel.Family, configuration: PrefillTailRuntimeConfig) throws {
        let loaded = try TinyModel.make(family)
        loaded.train(false)
        self.model = loaded
        self.coordinator = PrefillTailRuntimeCoordinator(configuration: configuration)
    }

    func seedBoundary(identity: PrefillTailSlotIdentity, promptTokens: [Int]) throws -> PrefillTailCheckpointReceipt {
        let receipt = try W49PrefillTailIntegrationTests.prefillChunkedAndCapture(
            coordinator: coordinator, model: model, promptTokens: promptTokens, identity: identity
        )
        return try #require(receipt)
    }

    func replayRestored(
        identity: PrefillTailSlotIdentity, promptTokens: [Int],
        storePolicy: PromptCacheStorePolicy = .store, decodeSteps: Int = 3
    ) throws -> (deltaSuffix: [Int], summary: W49PrefillTailIntegrationTests.GreedySummary)? {
        let template = try model.newCache(parameters: nil)
        guard let restored = try coordinator.prepareRestore(
            identity: identity, promptTokens: promptTokens, templateCache: template, storePolicy: storePolicy
        ) else { return nil }
        let summary = W49PrefillTailIntegrationTests.runRestoredSuffixAndDecode(
            model: model, restored: restored, decodeSteps: decodeSteps
        )
        return (restored.deltaSuffixTokens, summary)
    }

    func coldReference(promptTokens: [Int], decodeSteps: Int = 3) throws -> W49PrefillTailIntegrationTests.GreedySummary {
        try W49PrefillTailIntegrationTests.runColdPrefillAndDecode(model: model, tokens: promptTokens, decodeSteps: decodeSteps)
    }

    func telemetry() -> PrefillTailBridgeTelemetry {
        coordinator.telemetrySnapshot()
    }
}

extension W49PrefillTailIntegrationTests {
    @Test(
        "Multi-family KVCacheSimple, RotatingKVCache, and hybrid ArraysCache capture at chunk boundary and restore edited tails with exact delta suffix replay parity (#1808, #228)",
        arguments: multiFamilyCases
    )
    func multiFamilyChunkedCaptureAndEditedTailParity(testCase: FamilyCase) throws {
        let model = try TinyModel.make(testCase.tinyFamily)
        model.train(false)
        let coordinator = PrefillTailRuntimeCoordinator(configuration: Self.defaultConfig)
        let initialPrompt = testCase.prefix + [201, 202, 203]
        let editedPrompt = testCase.prefix + testCase.editedSuffix
        let identity = PrefillTailSlotIdentity(
            namespace: "w49-\(testCase.tinyFamily.rawValue)", epoch: 1, cacheFence: 0,
            family: testCase.tailFamily, strideKind: .fixedStep
        )
        let receipt = try #require(try Self.prefillChunkedAndCapture(
            coordinator: coordinator, model: model, promptTokens: initialPrompt, identity: identity
        ))
        #expect(receipt.generationID == 1 && receipt.metadata.offset == testCase.prefix.count)
        #expect(receipt.layerSignatures.contains { $0.kind == testCase.expectedLayerKind })

        let restored = try #require(try coordinator.prepareRestore(
            identity: identity, promptTokens: editedPrompt,
            templateCache: try model.newCache(parameters: nil), storePolicy: .store
        ))
        #expect(restored.reusedTokens == testCase.prefix.count)
        #expect(restored.deltaSuffixTokens == testCase.editedSuffix)
        Self.expectSummaryParity(
            Self.runRestoredSuffixAndDecode(model: model, restored: restored, decodeSteps: 3),
            try Self.runColdPrefillAndDecode(model: model, tokens: editedPrompt, decodeSteps: 3)
        )
        let telemetry = coordinator.telemetrySnapshot()
        #expect(telemetry.hits == 1 && telemetry.misses == 0)
        #expect(telemetry.tailBytes == receipt.metadata.bytes && telemetry.activeGenerationID == 1)
    }

    @Test("X-Cache-Store off and Cache-Control no-store refuse boundary capture with zero resident bytes and block restore reuse (DJ-19)")
    func noStorePolicyLeavesZeroBytesAndBlocksRestore() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let coordinator = PrefillTailRuntimeCoordinator(configuration: Self.defaultConfig)
        let prefix = [10, 20, 30, 40, 50, 60, 70, 80]
        let prompt = prefix + [91, 92, 93]
        let identity = PrefillTailSlotIdentity(namespace: "privacy-ns", epoch: 2, cacheFence: 0, family: .swaHybrid, strideKind: .fixedStep)
        let warmCache = try Self.prefillWarmPrefix(model: model, prefix: prefix)
        let headerOff = PromptCacheStorePolicy.resolve(xCacheStoreHeader: "off", cacheControlHeader: nil)
        let noStoreHeader = PromptCacheStorePolicy.resolve(xCacheStoreHeader: nil, cacheControlHeader: "private, no-store")
        let boundary = PrefillTailBoundary(offset: 8, stride: 4)
        #expect(!headerOff.allowsBoundaryStore && !noStoreHeader.allowsBoundaryStore)

        #expect(throws: PrefillTailBridgeError.storePolicyDenied) {
            _ = try coordinator.captureAtBoundary(
                identity: identity, promptTokens: prompt, boundary: boundary, cache: warmCache, storePolicy: headerOff
            )
        }
        let outcome = coordinator.tryCaptureAtBoundary(
            PrefillTailCaptureRequest(identity: identity, promptTokens: prompt, boundary: boundary, cache: warmCache),
            storePolicy: noStoreHeader
        )
        #expect(outcome == .declined(.storePolicyDenied))
        let deniedStats = coordinator.telemetrySnapshot()
        #expect(deniedStats.tailBytes == 0 && deniedStats.tailSnapshotBytes == 0 && deniedStats.activeGenerationID == nil)

        let stored = try #require(try coordinator.captureAtBoundary(
            identity: identity, promptTokens: prompt, boundary: boundary, cache: warmCache, storePolicy: .store
        ))
        #expect(stored.metadata.bytes > 0)
        let blocked = try coordinator.prepareRestore(
            identity: identity, promptTokens: prefix + [99, 100, 101],
            templateCache: try model.newCache(parameters: nil), storePolicy: headerOff
        )
        #expect(blocked == nil)
    }
}

extension W49PrefillTailIntegrationTests {
    @Test(
        "Concurrent 2-secret isolation guarantees zero cross-prompt bleed between SECRET_A and SECRET_B and refuses cross-tenant prefixes (DJ-21)",
        arguments: [TinyModel.Family.qwen3Small, .gemma4]
    )
    func concurrentTwoSecretIsolationZeroBleed(family: TinyModel.Family) async throws {
        let harness = try SerializedPrefillHarness(family: family, configuration: Self.defaultConfig)
        let commonPrefix = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
        let secretASuffix = [13, 27, 41]
        let secretBSuffix = [211, 223, 239]
        let promptA = commonPrefix + secretASuffix
        let promptB = commonPrefix + secretBSuffix
        let shared = PrefillTailSlotIdentity(namespace: "concurrent-shared", epoch: 3, cacheFence: 1, family: .swaHybrid, strideKind: .fixedStep)
        _ = try await harness.seedBoundary(identity: shared, promptTokens: commonPrefix + [1, 2, 3])
        let coldA = try await harness.coldReference(promptTokens: promptA)
        let coldB = try await harness.coldReference(promptTokens: promptB)
        #expect(Self.maxAbsDiff(coldA.prefillLogits, coldB.prefillLogits) > 1e-3)

        let results = try await withThrowingTaskGroup(of: (isA: Bool, delta: [Int], summary: GreedySummary).self) { group in
            for round in 0 ..< 6 {
                let isA = round.isMultiple(of: 2)
                let tokens = isA ? promptA : promptB
                group.addTask {
                    let hit = try #require(try await harness.replayRestored(identity: shared, promptTokens: tokens))
                    return (isA, hit.deltaSuffix, hit.summary)
                }
            }
            var collected: [(isA: Bool, delta: [Int], summary: GreedySummary)] = []
            for try await item in group { collected.append(item) }
            return collected
        }
        #expect(results.count == 6)
        for item in results {
            #expect(item.delta == (item.isA ? secretASuffix : secretBSuffix))
            Self.expectSummaryParity(item.summary, item.isA ? coldA : coldB)
        }
        let otherTenant = PrefillTailSlotIdentity(namespace: "tenant-other", epoch: 3, cacheFence: 1, family: .swaHybrid, strideKind: .fixedStep)
        let crossHit = try await harness.replayRestored(identity: otherTenant, promptTokens: promptA)
        let mismatchHit = try await harness.replayRestored(identity: shared, promptTokens: [99] + Array(commonPrefix.dropFirst()) + secretASuffix)
        #expect(crossHit == nil && mismatchHit == nil)
        let stats = await harness.telemetry()
        #expect(stats.hits == 6 && stats.misses == 2)
    }

    @Test("Non-nil modelState and budget overflow rejections preserve existing slot uncorrupted, while invalidateAll resets resident bytes to zero (DJ-6)")
    func nonNilModelStateRejectionAndInvalidateAllLifecycle() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let coordinator = PrefillTailRuntimeCoordinator(configuration: Self.defaultConfig)
        let prefix = [3, 6, 9, 12, 15, 18, 21, 24]
        let editedPrompt = prefix + [27, 30, 33]
        let identity = PrefillTailSlotIdentity(namespace: "lifecycle-ns", epoch: 1, cacheFence: 0, family: .swaHybrid, strideKind: .fixedStep)
        let warmCache = try Self.prefillWarmPrefix(model: model, prefix: prefix)
        let boundary = PrefillTailBoundary(offset: 8, stride: 4)
        let first = try #require(try coordinator.captureAtBoundary(
            identity: identity, promptTokens: prefix + [99, 100, 101], boundary: boundary, cache: warmCache
        ))
        let snapshotBefore = coordinator.telemetrySnapshot()
        #expect(first.generationID == 1 && snapshotBefore.tailBytes > 0)

        var nonNilState = LMOutput.State()
        nonNilState[LMOutput.Key<MLXArray>("rope_deltas")] = MLXArray.ones([1, 4])
        #expect(throws: PrefillTailBridgeError.unsupportedModelState) {
            _ = try coordinator.captureAtBoundary(
                identity: identity, promptTokens: editedPrompt, boundary: boundary, cache: warmCache, modelState: nonNilState
            )
        }
        #expect(throws: PrefillTailBridgeError.budgetExceeded(neededBytes: first.metadata.bytes, availableBytes: 1)) {
            _ = try coordinator.captureAtBoundary(
                PrefillTailCaptureRequest(identity: identity, promptTokens: editedPrompt, boundary: boundary, cache: warmCache),
                budget: PrefillTailBudget(byteBudget: 1)
            )
        }
        #expect(coordinator.telemetrySnapshot() == snapshotBefore)

        let restored = try #require(try coordinator.prepareRestore(
            identity: identity, promptTokens: editedPrompt, templateCache: try model.newCache(parameters: nil)
        ))
        #expect(restored.generationID == first.generationID)
        Self.expectSummaryParity(
            Self.runRestoredSuffixAndDecode(model: model, restored: restored, decodeSteps: 2),
            try Self.runColdPrefillAndDecode(model: model, tokens: editedPrompt, decodeSteps: 2)
        )

        coordinator.invalidateAll()
        let cleared = coordinator.telemetrySnapshot()
        #expect(cleared.tailBytes == 0 && cleared.tailSnapshotBytes == 0 && cleared.activeGenerationID == nil)
        #expect(coordinator.residentBytes == 0)
        let postClear = try coordinator.prepareRestore(
            identity: identity, promptTokens: editedPrompt, templateCache: try model.newCache(parameters: nil)
        )
        #expect(postClear == nil)
        let second = try #require(try coordinator.captureAtBoundary(
            identity: identity, promptTokens: editedPrompt, boundary: boundary, cache: warmCache
        ))
        #expect(second.generationID == first.generationID + 1)
    }
}

extension W49PrefillTailIntegrationTests {
    static func makeEngine(tailEnabled: Bool) async throws -> MLXInferenceEngine {
        var config = EngineConfiguration(promptCacheBytes: 1 << 24, hybridAnchors: 4)
        config.promptCacheTail = tailEnabled
        let engine = MLXInferenceEngine(config)
        await engine.setHeadroomProbe { (ByteCount(16 << 30), ByteCount(1 << 30)) }
        await engine.attach(try TinyModel.container(.gemma4))
        return engine
    }

    @Test("MLXInferenceEngine binding acts as a zero-side-effect no-op when promptCacheTail is disabled")
    func engineBindingNoOpWhenDisabled() async throws {
        let engine = try await Self.makeEngine(tailEnabled: false)
        defer { await engine.unload() }
        let binding = await engine.prefillTailRuntimeBinding(namespace: "off-ns", family: .swaHybrid, strideKind: .fixedStep)
        #expect(!binding.enabled)
        let coordinator = PrefillTailRuntimeCoordinator(
            configuration: await engine.prefillTailRuntimeConfig(schedule: Self.fixedStride4)
        )
        let model = try TinyModel.make(.gemma4)
        model.train(false)
        let prefix = [5, 13, 21, 29, 37, 45, 53, 61, 69, 77, 85, 93]
        let warmCache = try Self.prefillWarmPrefix(model: model, prefix: prefix)

        let captured = try coordinator.captureAtBoundary(
            using: binding, promptTokens: prefix + [101, 102, 103],
            boundary: PrefillTailBoundary(offset: 12, stride: 4), cache: warmCache
        )
        let restored = try coordinator.prepareRestore(
            using: binding, promptTokens: prefix + [104, 105, 106],
            templateCache: try model.newCache(parameters: nil)
        )
        let stats = coordinator.telemetrySnapshot()
        #expect(!coordinator.isEnabled)
        #expect(coordinator.planBoundary(promptLength: 16, family: .swaHybrid, strideKind: .fixedStep) == nil)
        #expect(coordinator.tryCaptureAtBoundary(
            PrefillTailCaptureRequest(
                identity: binding.identity, promptTokens: prefix + [101, 102, 103],
                boundary: PrefillTailBoundary(offset: 12, stride: 4), cache: warmCache
            )
        ) == .disabled)
        #expect(captured == nil && restored == nil)
        #expect(stats.tailBytes == 0 && stats.hits == 0 && stats.misses == 0)
    }

    @Test("MLXInferenceEngine binding enables budgeted capture and invalidates resident tail bytes on model unload epoch bump (DJ-6)")
    func engineBindingCapturesAndInvalidatesOnUnloadEpochBump() async throws {
        let engine = try await Self.makeEngine(tailEnabled: true)
        defer { await engine.unload() }
        let binding = await engine.prefillTailRuntimeBinding(namespace: "on-ns", family: .swaHybrid, strideKind: .fixedStep)
        #expect(binding.enabled && binding.budget.byteBudget > 0)
        let coordinator = PrefillTailRuntimeCoordinator(
            configuration: await engine.prefillTailRuntimeConfig(schedule: Self.fixedStride4)
        )
        let model = try TinyModel.make(.gemma4)
        model.train(false)
        let prefix = [5, 13, 21, 29, 37, 45, 53, 61, 69, 77, 85, 93]
        let warmCache = try Self.prefillWarmPrefix(model: model, prefix: prefix)

        let captured = try #require(try coordinator.captureAtBoundary(
            using: binding, promptTokens: prefix + [101, 102, 103],
            boundary: PrefillTailBoundary(offset: 12, stride: 4), cache: warmCache
        ))
        #expect(captured.metadata.bytes > 0 && coordinator.residentBytes == captured.metadata.bytes)
        let restored = try #require(try coordinator.prepareRestore(
            using: binding, promptTokens: prefix + [104, 105, 106],
            templateCache: try model.newCache(parameters: nil)
        ))
        #expect(restored.deltaSuffixTokens == [104, 105, 106])

        await engine.unload()
        let postUnload = await engine.prefillTailRuntimeBinding(namespace: "on-ns", family: .swaHybrid, strideKind: .fixedStep)
        #expect(postUnload.identity.epoch > binding.identity.epoch)
        coordinator.invalidateIfEpochChanged(to: postUnload.identity.epoch, cacheFence: postUnload.identity.cacheFence)
        #expect(coordinator.residentBytes == 0 && coordinator.telemetrySnapshot().activeGenerationID == nil)
    }

    @Test("Coordinator enforces tightened budget eviction, namespace eviction, and cacheFence invalidation")
    func budgetTighteningNamespaceEvictionAndFenceInvalidation() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let coordinator = PrefillTailRuntimeCoordinator(configuration: Self.defaultConfig)
        let prefix = [2, 4, 6, 8, 10, 12, 14, 16]
        let warmCache = try Self.prefillWarmPrefix(model: model, prefix: prefix)
        let identity = PrefillTailSlotIdentity(namespace: "budget-ns", epoch: 1, cacheFence: 2, family: .swaHybrid, strideKind: .fixedStep)
        let req = PrefillTailCaptureRequest(
            identity: identity, promptTokens: prefix + [18, 20, 22],
            boundary: PrefillTailBoundary(offset: 8, stride: 4), cache: warmCache
        )
        guard case .captured(let r1) = coordinator.tryCaptureAtBoundary(req) else {
            Issue.record("Expected initial tryCaptureAtBoundary to succeed")
            return
        }
        #expect(coordinator.isEnabled && coordinator.currentGenerationID == r1.generationID)
        #expect(coordinator.activeMetadata?.offset == 8)

        coordinator.invalidateIfEpochChanged(to: 1, cacheFence: 3)
        #expect(coordinator.residentBytes == 0)

        let r2 = try #require(try coordinator.captureAtBoundary(req))
        #expect(coordinator.evictNamespace("budget-ns") == r2.metadata.bytes)
        #expect(coordinator.residentBytes == 0)

        _ = try coordinator.captureAtBoundary(req)
        coordinator.updateBudget(PrefillTailBudget(byteBudget: 1))
        #expect(coordinator.residentBytes == 0 && coordinator.currentGenerationID == nil)
    }
}
