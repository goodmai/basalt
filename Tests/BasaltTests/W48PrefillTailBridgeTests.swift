import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltInference

@Suite("W48PrefillTailBridgeTests", .serialized)
struct W48PrefillTailBridgeTests {
    struct GreedyTrace {
        let prefillLogits: MLXArray
        let decodeLogits: [MLXArray]
        let greedyTokenIDs: [Int]
    }

    static let generousBudget = PrefillTailBudget(byteBudget: 64 * 1024 * 1024)
    static let fixedStride4 = PrefillTailScheduleOptions(
        isBalanced: true, hasExplicitStepSize: false, defaultStep: 4, strideKind: .fixedStep
    )

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func greedyToken(from logits: MLXArray) -> Int {
        let token = argMax(logits, axis: -1).asType(.int32)
        eval(token)
        return Int(token.item(Int32.self))
    }

    static func runColdPrefillAndDecode(model: any LanguageModel, tokens: [Int], decodeSteps: Int) throws -> GreedyTrace {
        let cache = try model.newCache(parameters: nil)
        let prefillOut = model(LMInput.Text(tokens: MLXArray(tokens.map(Int32.init))[.newAxis, 0...]), cache: cache, state: nil)
        let lastLogits = prefillOut.logits[0, -1, 0...]
        eval(lastLogits)
        return runDecodeLoop(model: model, cache: cache, initialState: prefillOut.state, prefillLogits: lastLogits, decodeSteps: decodeSteps)
    }

    static func runRestoredSuffixAndDecode(model: any LanguageModel, restored: PrefillTailRestoreResult, decodeSteps: Int) -> GreedyTrace {
        let suffixOut = model(
            LMInput.Text(tokens: MLXArray(restored.deltaSuffixTokens.map(Int32.init))[.newAxis, 0...]),
            cache: restored.layers,
            state: restored.modelState
        )
        let lastLogits = suffixOut.logits[0, -1, 0...]
        eval(lastLogits)
        return runDecodeLoop(
            model: model, cache: restored.layers,
            initialState: suffixOut.state ?? restored.modelState,
            prefillLogits: lastLogits, decodeSteps: decodeSteps
        )
    }

    static func runDecodeLoop(
        model: any LanguageModel, cache: [any KVCache], initialState: LMOutput.State?,
        prefillLogits: MLXArray, decodeSteps: Int
    ) -> GreedyTrace {
        var state = initialState
        var nextToken = greedyToken(from: prefillLogits)
        var greedyIDs = [nextToken]
        var stepLogits: [MLXArray] = []
        stepLogits.reserveCapacity(decodeSteps)
        for _ in 0 ..< decodeSteps {
            let stepOut = model(LMInput.Text(tokens: MLXArray([Int32(nextToken)])[.newAxis, 0...]), cache: cache, state: state)
            state = stepOut.state ?? state
            let logits = stepOut.logits[0, -1, 0...]
            eval(logits)
            stepLogits.append(logits)
            nextToken = greedyToken(from: logits)
            greedyIDs.append(nextToken)
        }
        return GreedyTrace(prefillLogits: prefillLogits, decodeLogits: stepLogits, greedyTokenIDs: greedyIDs)
    }

    static func expectTraceParity(_ actual: GreedyTrace, _ expected: GreedyTrace, tolerance: Float = 1e-4) {
        #expect(maxAbsDiff(actual.prefillLogits, expected.prefillLogits) < tolerance)
        #expect(actual.greedyTokenIDs == expected.greedyTokenIDs)
        #expect(actual.decodeLogits.count == expected.decodeLogits.count)
        for index in actual.decodeLogits.indices {
            #expect(maxAbsDiff(actual.decodeLogits[index], expected.decodeLogits[index]) < tolerance)
        }
    }

    static func capturePrefixCheckpoint(
        bridge: PrefillTailCheckpointBridge, model: any LanguageModel,
        prefixTokens: [Int], identity: PrefillTailSlotIdentity, stride: Int
    ) throws -> PrefillTailCheckpointReceipt {
        let warmCache = try model.newCache(parameters: nil)
        let warmOut = model(LMInput.Text(tokens: MLXArray(prefixTokens.map(Int32.init))[.newAxis, 0...]), cache: warmCache, state: nil)
        eval(warmCache.flatMap { $0.innerState() })
        let receipt = try bridge.capture(
            PrefillTailCaptureRequest(
                identity: identity, promptTokens: prefixTokens,
                boundary: PrefillTailBoundary(offset: prefixTokens.count, stride: stride),
                cache: warmCache, modelState: warmOut.state
            ),
            policy: PrefillTailCapturePolicy(budget: generousBudget)
        )
        _ = model(LMInput.Text(tokens: MLXArray([Int32(250), Int32(251)])[.newAxis, 0...]), cache: warmCache, state: warmOut.state)
        eval(warmCache.flatMap { $0.innerState() })
        return receipt
    }

    static func makeHeterogeneousCaches() -> (layers: [any KVCache], sparse: ArraysCache, sparseTensor: MLXArray) {
        let simple = KVCacheSimple()
        let k = MLXArray.ones([1, 2, 8, 16], dtype: .float32) * 1.5
        let v = MLXArray.ones([1, 2, 8, 16], dtype: .float32) * 2.5
        _ = simple.update(keys: k, values: v)
        let rotating = RotatingKVCache(maxSize: 8)
        _ = rotating.update(keys: k, values: v)
        let sparse = ArraysCache(size: 3)
        let sparseTensor = MLXArray.ones([1, 4, 8], dtype: .float32) * 3.25
        sparse[1] = sparseTensor
        let dsa = DSALatentKVCache()
        _ = dsa.updateLatent(
            latent: MLXArray.ones([1, 1, 8, 16], dtype: .float32) * 0.75,
            kPe: MLXArray.ones([1, 1, 8, 8], dtype: .float32) * 0.5
        )
        eval(simple.innerState() + rotating.innerState() + sparse.innerState() + dsa.innerState())
        return ([simple, rotating, sparse, dsa], sparse, sparseTensor)
    }
}

extension W48PrefillTailBridgeTests {
    @Test("Qwen3Small restores tail checkpoint and replays non-multiple suffix with exact prefill-then-decode parity (#228)")
    func qwen3SmallPrefillThenDecodeParity() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let bridge = PrefillTailCheckpointBridge()
        let prefix = [11, 22, 33, 44, 55, 66, 77, 88]
        let divergentPrompt = prefix + [99, 110, 121]
        #expect(divergentPrompt.count % 4 != 0)

        let planned = try #require(PrefillTailCheckpointBridge.planCaptureBoundary(
            promptLength: divergentPrompt.count, schedule: Self.fixedStride4, family: .swaHybrid, slidingWindow: nil
        ))
        #expect(planned == PrefillTailBoundary(offset: 8, stride: 4))

        let identity = PrefillTailSlotIdentity(namespace: "qwen3-parity", epoch: 1, cacheFence: 2, family: .swaHybrid, strideKind: .fixedStep)
        let receipt = try Self.capturePrefixCheckpoint(bridge: bridge, model: model, prefixTokens: prefix, identity: identity, stride: planned.stride)
        #expect(receipt.generationID == 1 && receipt.layerSignatures.count == 2)

        let template = try model.newCache(parameters: nil)
        let lookup = PrefillTailLookupRequest(
            namespace: "qwen3-parity", promptTokens: divergentPrompt,
            context: PrefillTailExecutionContext(epoch: 1, cacheFence: 2, family: .swaHybrid),
            schedule: Self.fixedStride4
        )
        let restored = try #require(try bridge.restore(
            for: lookup,
            expectation: PrefillTailRestoreExpectation(matchingTemplate: template, expectedOffset: 8, expectedGenerationID: 1)
        ))
        #expect(restored.reusedTokens == 8 && restored.deltaSuffixTokens == [99, 110, 121])
        #expect(bridge.telemetry.hits == 1 && bridge.telemetry.misses == 0)

        let resumedTrace = Self.runRestoredSuffixAndDecode(model: model, restored: restored, decodeSteps: 3)
        let coldTrace = try Self.runColdPrefillAndDecode(model: model, tokens: divergentPrompt, decodeSteps: 3)
        Self.expectTraceParity(resumedTrace, coldTrace)
    }

    @Test("Gemma4 SWA+Full hybrid restores wrapped RotatingKVCache tail checkpoint with exact prefill-then-decode parity (#228)")
    func gemma4HybridSWAFullPrefillThenDecodeParity() throws {
        let model = try TinyModel.make(.gemma4)
        model.train(false)
        let bridge = PrefillTailCheckpointBridge()
        let prefix12 = [5, 13, 21, 29, 37, 45, 53, 61, 69, 77, 85, 93]
        let prompts = [prefix12 + [101, 109, 117], prefix12 + [202]]
        #expect(prompts[0].count % 4 == 3 && prompts[1].count % 4 == 1)

        let template = try model.newCache(parameters: nil)
        let planned = try #require(PrefillTailCheckpointBridge.planCaptureBoundary(
            promptLength: prompts[0].count, schedule: Self.fixedStride4,
            family: .swaHybrid, slidingWindow: template.compactMap(\.maxSize).min()
        ))
        #expect(planned == PrefillTailBoundary(offset: 12, stride: 4))

        let identity = PrefillTailSlotIdentity(namespace: "gemma4-swa", epoch: 4, cacheFence: 1, family: .swaHybrid, strideKind: .fixedStep)
        let receipt = try Self.capturePrefixCheckpoint(bridge: bridge, model: model, prefixTokens: prefix12, identity: identity, stride: planned.stride)
        #expect(receipt.layerSignatures.map(\.kind) == ["RotatingKVCache", "KVCacheSimple"])
        #expect(receipt.metadata.snapshotBytes > 0 && receipt.metadata.snapshotBytes < receipt.metadata.bytes)

        for prompt in prompts {
            let lookup = PrefillTailLookupRequest(
                namespace: "gemma4-swa", promptTokens: prompt,
                context: PrefillTailExecutionContext(epoch: 4, cacheFence: 1, family: .swaHybrid),
                schedule: Self.fixedStride4
            )
            let restored = try #require(try bridge.restore(
                for: lookup,
                expectation: PrefillTailRestoreExpectation(matchingTemplate: template, expectedOffset: 12, expectedGenerationID: receipt.generationID)
            ))
            #expect(restored.deltaSuffixTokens == Array(prompt.dropFirst(12)))
            let resumed = Self.runRestoredSuffixAndDecode(model: model, restored: restored, decodeSteps: 3)
            let cold = try Self.runColdPrefillAndDecode(model: model, tokens: prompt, decodeSteps: 3)
            Self.expectTraceParity(resumed, cold)
        }
    }

    @Test("Qwen35 ArraysCache+KVCacheSimple hybrid restores tail checkpoint with exact prefill-then-decode parity (#228)")
    func qwen35ArraysCacheHybridParity() throws {
        let model = try TinyModel.make(.qwen35)
        model.train(false)
        let bridge = PrefillTailCheckpointBridge()
        let prefix = [7, 14, 21, 28, 35, 42, 49, 56]
        let prompt = prefix + [63, 70, 77]
        let identity = PrefillTailSlotIdentity(namespace: "qwen35-gdn", epoch: 2, cacheFence: 0, family: .arraysCacheGDN, strideKind: .fixedStep)
        let receipt = try Self.capturePrefixCheckpoint(bridge: bridge, model: model, prefixTokens: prefix, identity: identity, stride: 4)
        #expect(receipt.layerSignatures.contains { $0.sparseLayout != nil })

        let lookup = PrefillTailLookupRequest(
            namespace: "qwen35-gdn", promptTokens: prompt,
            context: PrefillTailExecutionContext(epoch: 2, cacheFence: 0, family: .arraysCacheGDN),
            schedule: Self.fixedStride4
        )
        let restored = try #require(try bridge.restore(
            for: lookup,
            expectation: PrefillTailRestoreExpectation(matchingTemplate: try model.newCache(parameters: nil), expectedOffset: 8)
        ))
        let resumed = Self.runRestoredSuffixAndDecode(model: model, restored: restored, decodeSteps: 2)
        let cold = try Self.runColdPrefillAndDecode(model: model, tokens: prompt, decodeSteps: 2)
        Self.expectTraceParity(resumed, cold)
    }
}

extension W48PrefillTailBridgeTests {
    @Test(
        "DJ-21 two-secret isolation guarantees zero cross-prompt bleed for SECRET_A and SECRET_B sharing a prefix checkpoint",
        arguments: [TinyModel.Family.qwen3Small, .gemma4]
    )
    func twoSecretIsolationSharedPrefixZeroBleed(family: TinyModel.Family) throws {
        let model = try TinyModel.make(family)
        model.train(false)
        let bridge = PrefillTailCheckpointBridge()
        let commonPrefix = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
        let promptA = commonPrefix + [13, 27, 41]
        let promptB = commonPrefix + [211, 223, 239]

        let identity = PrefillTailSlotIdentity(namespace: "shared-prefix-ns", epoch: 7, cacheFence: 3, family: .swaHybrid, strideKind: .fixedStep)
        let receipt = try Self.capturePrefixCheckpoint(bridge: bridge, model: model, prefixTokens: commonPrefix, identity: identity, stride: 4)
        let context = PrefillTailExecutionContext(epoch: 7, cacheFence: 3, family: .swaHybrid)
        let expectation = PrefillTailRestoreExpectation(
            matchingTemplate: try model.newCache(parameters: nil), expectedOffset: 12, expectedGenerationID: receipt.generationID
        )
        let lookupA = PrefillTailLookupRequest(namespace: "shared-prefix-ns", promptTokens: promptA, context: context, schedule: Self.fixedStride4)
        let lookupB = PrefillTailLookupRequest(namespace: "shared-prefix-ns", promptTokens: promptB, context: context, schedule: Self.fixedStride4)

        let restoredA1 = try #require(try bridge.restore(for: lookupA, expectation: expectation))
        let traceA1 = Self.runRestoredSuffixAndDecode(model: model, restored: restoredA1, decodeSteps: 3)
        let restoredB = try #require(try bridge.restore(for: lookupB, expectation: expectation))
        let traceB = Self.runRestoredSuffixAndDecode(model: model, restored: restoredB, decodeSteps: 3)
        let restoredA2 = try #require(try bridge.restore(for: lookupA, expectation: expectation))
        let traceA2 = Self.runRestoredSuffixAndDecode(model: model, restored: restoredA2, decodeSteps: 3)

        let coldA = try Self.runColdPrefillAndDecode(model: model, tokens: promptA, decodeSteps: 3)
        let coldB = try Self.runColdPrefillAndDecode(model: model, tokens: promptB, decodeSteps: 3)
        Self.expectTraceParity(traceA1, coldA)
        Self.expectTraceParity(traceB, coldB)
        Self.expectTraceParity(traceA2, coldA)
        #expect(Self.maxAbsDiff(traceA1.prefillLogits, traceB.prefillLogits) > 1e-3)
    }

    @Test("Cross-namespace lookups, bumped cacheFence, modelModified, and X-Cache-Store off refuse checkpoint reuse")
    func crossNamespaceFenceAndNoStoreRefusal() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let bridge = PrefillTailCheckpointBridge()
        let prefix = [10, 20, 30, 40, 50, 60, 70, 80]
        let prompt = prefix + [91, 92, 93]
        let identity = PrefillTailSlotIdentity(namespace: "tenant-a", epoch: 5, cacheFence: 2, family: .swaHybrid, strideKind: .fixedStep)
        _ = try Self.capturePrefixCheckpoint(bridge: bridge, model: model, prefixTokens: prefix, identity: identity, stride: 4)

        let validContext = PrefillTailExecutionContext(epoch: 5, cacheFence: 2, family: .swaHybrid)
        let wrongTenant = PrefillTailLookupRequest(namespace: "tenant-b", promptTokens: prompt, context: validContext, schedule: Self.fixedStride4)
        let bumpedFence = PrefillTailLookupRequest(
            namespace: "tenant-a", promptTokens: prompt,
            context: PrefillTailExecutionContext(epoch: 5, cacheFence: 3, family: .swaHybrid), schedule: Self.fixedStride4
        )
        let modified = PrefillTailLookupRequest(
            namespace: "tenant-a", promptTokens: prompt,
            context: PrefillTailExecutionContext(epoch: 5, cacheFence: 2, family: .swaHybrid, modelModified: true), schedule: Self.fixedStride4
        )
        let noStore = PromptCacheStorePolicy.resolve(xCacheStoreHeader: "off", cacheControlHeader: nil)
        let noStoreLookup = PrefillTailLookupRequest(
            namespace: "tenant-a", promptTokens: prompt,
            context: PrefillTailExecutionContext(epoch: 5, cacheFence: 2, family: .swaHybrid, storePolicy: noStore), schedule: Self.fixedStride4
        )
        for request in [wrongTenant, bumpedFence, modified, noStoreLookup] {
            let hit = try bridge.restore(for: request)
            #expect(hit == nil)
        }
        #expect(bridge.telemetry.misses == 4 && bridge.telemetry.hits == 0)
    }
}

extension W48PrefillTailBridgeTests {
    @Test("Non-multiple tail lengths T % 4 != 0 preserve sparse ArraysCache nil slots and MLA DSALatentKVCache state without aliasing")
    func nonMultipleTailLengthsAndSparseArraysDetachment() throws {
        let bridge = PrefillTailCheckpointBridge()
        let fixture = Self.makeHeterogeneousCaches()
        let identity = PrefillTailSlotIdentity(namespace: "hetero", epoch: 1, cacheFence: 0, family: .ssmLinearHybrid, strideKind: .fixedStep)
        let prefix = Array(1 ... 8)
        let receipt = try bridge.capture(
            PrefillTailCaptureRequest(
                identity: identity, promptTokens: prefix,
                boundary: PrefillTailBoundary(offset: 8, stride: 4), cache: fixture.layers
            ),
            policy: PrefillTailCapturePolicy(budget: Self.generousBudget)
        )
        #expect(receipt.layerSignatures[2].sparseLayout == PrefillTailSparseLayout(slotCount: 3, presentSlots: [1]))

        fixture.sparse[0] = MLXArray.ones([1, 4, 8], dtype: .float32) * 99.0
        fixture.sparse[1] = MLXArray.zeros([1, 4, 8], dtype: .float32)
        eval(fixture.sparse.innerState())

        for tailLength in [1, 2, 3, 5] {
            let suffix = (0 ..< tailLength).map { 100 + $0 }
            let prompt = prefix + suffix
            #expect(prompt.count % 4 != 0)
            let lookup = PrefillTailLookupRequest(
                namespace: "hetero", promptTokens: prompt,
                context: PrefillTailExecutionContext(epoch: 1, cacheFence: 0, family: .ssmLinearHybrid),
                schedule: Self.fixedStride4
            )
            let restored = try #require(try bridge.restore(for: lookup))
            #expect(restored.deltaSuffixTokens == suffix)
            let restoredSparse = try #require(restored.layers[2] as? ArraysCache)
            #expect(restoredSparse[0] == nil && restoredSparse[2] == nil)
            let slot1 = try #require(restoredSparse[1])
            #expect(Self.maxAbsDiff(slot1, fixture.sparseTensor) == 0)
            #expect((restored.layers[3] as? DSALatentKVCache)?.offset == 8)
        }
    }

    @Test("Monotonic UInt64 generation IDs advance strictly across eviction and recapture, and detachedTensor stops gradients (DJ-12, DJ-17)")
    func monotonicGenerationIDsAndStopGradientDetachment() throws {
        let bridge = PrefillTailCheckpointBridge()
        let fixture = Self.makeHeterogeneousCaches()
        let identity = PrefillTailSlotIdentity(namespace: "gen-id", epoch: 1, cacheFence: 0, family: .ssmLinearHybrid, strideKind: .fixedStep)
        let req = PrefillTailCaptureRequest(
            identity: identity, promptTokens: Array(1 ... 8),
            boundary: PrefillTailBoundary(offset: 8, stride: 4), cache: fixture.layers
        )
        let policy = PrefillTailCapturePolicy(budget: Self.generousBudget)

        let r1 = try bridge.capture(req, policy: policy)
        #expect(r1.generationID == 1 && bridge.currentGenerationID == 1)
        #expect(bridge.evictNamespace("gen-id") == r1.metadata.bytes)
        #expect(bridge.currentGenerationID == nil)

        let r2 = try bridge.capture(req, policy: policy)
        let r3 = try bridge.capture(req, policy: policy)
        #expect(r2.generationID == 2 && r3.generationID == 3)
        #expect(r1.generationID < r2.generationID && r2.generationID < r3.generationID)

        let probe = MLXArray([Float(1.0), Float(2.0), Float(3.0), Float(4.0)])
        let (_, grads) = valueAndGrad({ (arrays: [MLXArray]) -> [MLXArray] in
            [PrefillTailCheckpointBridge.detachedTensor(arrays[0]).sum()]
        }, argumentNumbers: [0])([probe])
        eval(grads[0])
        #expect(abs(grads[0]).sum().item(Float.self) == 0)
    }
}

extension W48PrefillTailBridgeTests {
    @Test("Fail-closed capture validation rejects denied store policies, unaligned boundaries, empty caches, bad offsets, and budget overflows")
    func failClosedCaptureRejections() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let bridge = PrefillTailCheckpointBridge()
        let prefix = [1, 2, 3, 4, 5, 6, 7, 8]
        let identity = PrefillTailSlotIdentity(namespace: "capture-fail", epoch: 3, cacheFence: 0, family: .swaHybrid, strideKind: .fixedStep)
        let warmCache = try model.newCache(parameters: nil)
        _ = model(LMInput.Text(tokens: MLXArray(prefix.map(Int32.init))[.newAxis, 0...]), cache: warmCache, state: nil)
        eval(warmCache.flatMap { $0.innerState() })

        let validReq = PrefillTailCaptureRequest(
            identity: identity, promptTokens: prefix,
            boundary: PrefillTailBoundary(offset: 8, stride: 4), cache: warmCache
        )
        #expect(throws: PrefillTailBridgeError.storePolicyDenied) {
            _ = try bridge.capture(validReq, policy: PrefillTailCapturePolicy(budget: Self.generousBudget, allowStore: false))
        }
        #expect(throws: PrefillTailBridgeError.unalignedBoundary(offset: 7, stride: 4)) {
            _ = try bridge.capture(
                PrefillTailCaptureRequest(identity: identity, promptTokens: prefix, boundary: PrefillTailBoundary(offset: 7, stride: 4), cache: warmCache),
                policy: PrefillTailCapturePolicy(budget: Self.generousBudget)
            )
        }
        #expect(throws: PrefillTailBridgeError.emptyCache) {
            _ = try bridge.capture(
                PrefillTailCaptureRequest(identity: identity, promptTokens: prefix, boundary: PrefillTailBoundary(offset: 8, stride: 4), cache: []),
                policy: PrefillTailCapturePolicy(budget: Self.generousBudget)
            )
        }
        let receipt = try bridge.capture(validReq, policy: PrefillTailCapturePolicy(budget: Self.generousBudget))
        #expect(throws: PrefillTailBridgeError.budgetExceeded(neededBytes: receipt.metadata.bytes, availableBytes: 1)) {
            _ = try bridge.capture(validReq, policy: PrefillTailCapturePolicy(budget: PrefillTailBudget(byteBudget: 1)))
        }
        #expect(bridge.currentGenerationID == receipt.generationID)
    }

    @Test("Fail-closed restore validation rejects mismatched layer count, kind, shape, offset, generation ID, and short/mismatched suffixes (DJ-10)")
    func failClosedRestoreRejections() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let bridge = PrefillTailCheckpointBridge()
        let prefix = [1, 2, 3, 4, 5, 6, 7, 8]
        let prompt = prefix + [9, 10, 11]
        let identity = PrefillTailSlotIdentity(namespace: "restore-fail", epoch: 3, cacheFence: 0, family: .swaHybrid, strideKind: .fixedStep)
        let receipt = try Self.capturePrefixCheckpoint(bridge: bridge, model: model, prefixTokens: prefix, identity: identity, stride: 4)

        let lookup = PrefillTailLookupRequest(
            namespace: "restore-fail", promptTokens: prompt,
            context: PrefillTailExecutionContext(epoch: 3, cacheFence: 0, family: .swaHybrid),
            schedule: Self.fixedStride4
        )
        #expect(throws: PrefillTailBridgeError.layerCountMismatch(expected: 4, actual: 2)) {
            _ = try bridge.restore(for: lookup, expectation: PrefillTailRestoreExpectation(expectedLayerCount: 4))
        }
        #expect(throws: PrefillTailBridgeError.layerKindMismatch(layer: 0, expected: "RotatingKVCache", actual: "KVCacheSimple")) {
            _ = try bridge.restore(for: lookup, expectation: PrefillTailRestoreExpectation(expectedLayerKinds: ["RotatingKVCache", "KVCacheSimple"]))
        }
        #expect(throws: PrefillTailBridgeError.invalidBoundaryOffset(expected: 12, actual: 8)) {
            _ = try bridge.restore(for: lookup, expectation: PrefillTailRestoreExpectation(expectedOffset: 12))
        }
        #expect(throws: PrefillTailBridgeError.generationMismatch(expected: 99, actual: 1)) {
            _ = try bridge.restore(for: lookup, expectation: PrefillTailRestoreExpectation(expectedGenerationID: 99))
        }
        let wrongShapes = [[[1, 99, 8, 16], [1, 99, 8, 16]], receipt.layerSignatures[1].shapes]
        #expect(throws: PrefillTailBridgeError.layerShapeMismatch(layer: 0, expected: wrongShapes[0], actual: receipt.layerSignatures[0].shapes)) {
            _ = try bridge.restore(for: lookup, expectation: PrefillTailRestoreExpectation(expectedLayerShapes: wrongShapes))
        }
        #expect(throws: PrefillTailBridgeError.promptShorterThanCheckpoint(promptLength: 8, checkpointOffset: 8)) {
            _ = try PrefillTailCheckpointBridge.deltaSuffixTokens(for: prefix, checkpointOffset: 8, checkpointPrefix: prefix)
        }
        #expect(throws: PrefillTailBridgeError.prefixMismatch(checkpointOffset: 8)) {
            _ = try PrefillTailCheckpointBridge.deltaSuffixTokens(for: [99] + Array(prompt.dropFirst()), checkpointOffset: 8, checkpointPrefix: prefix)
        }
    }
}

extension W48PrefillTailBridgeTests {
    @Test("Opaque model state cannot bypass the byte budget or replace the last valid checkpoint")
    func rejectOpaqueStateBeforeInstall() throws {
        let bridge = PrefillTailCheckpointBridge()
        let identity = PrefillTailSlotIdentity(
            namespace: "state", epoch: 1, cacheFence: 2, family: .swaHybrid, strideKind: .fixedStep
        )
        let prefix = Array(1 ... 8)
        let boundary = PrefillTailBoundary(offset: 8, stride: 4)
        let cache = KVCacheSimple()
        cache.state = [MLXArray.ones([1, 1, 8, 2]), MLXArray.ones([1, 1, 8, 2])]
        let policy = PrefillTailCapturePolicy(budget: PrefillTailBudget(byteBudget: 512))
        let request = PrefillTailCaptureRequest(identity: identity, promptTokens: prefix, boundary: boundary, cache: [cache])
        let first = try bridge.capture(request, policy: policy)
        let telemetry = bridge.telemetry
        #expect(telemetry.tailBytes == 128)
        let key = LMOutput.Key<MLXArray>("handoff")
        var state = LMOutput.State()
        let tensor = MLXArray.ones([65_536])
        state[key] = tensor
        let unsafe = PrefillTailCaptureRequest(
            identity: identity, promptTokens: prefix, boundary: boundary, cache: [cache], modelState: state
        )
        #expect(throws: PrefillTailBridgeError.unsupportedModelState) {
            _ = try bridge.capture(unsafe, policy: policy)
        }
        tensor[0] = MLXArray(Float(42))
        #expect(bridge.telemetry == telemetry)
        let lookup = PrefillTailLookupRequest(
            namespace: "state", promptTokens: prefix + [9, 10, 11],
            context: PrefillTailExecutionContext(epoch: 1, cacheFence: 2, family: .swaHybrid),
            schedule: Self.fixedStride4
        )
        let restored = try #require(try bridge.restore(for: lookup))
        #expect(restored.receipt == first)
        #expect(restored.modelState == nil)
        let next = try bridge.capture(request, policy: policy)
        #expect(next.generationID == first.generationID + 1)
    }
}
