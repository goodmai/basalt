import BasaltCore
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM
import Testing
@testable import BasaltInference

private struct BatchedSuffixInputProcessor: UserInputProcessor {
    let suffix: [Int]
    let twoDimensional: Bool
    let includeAllOnesMask: Bool

    init(suffix: [Int], twoDimensional: Bool = false, includeAllOnesMask: Bool = false) {
        self.suffix = suffix
        self.twoDimensional = twoDimensional
        self.includeAllOnesMask = includeAllOnesMask
    }

    func prepare(input: UserInput) throws -> LMInput {
        let text = DefaultMessageGenerator().generate(from: input).compactMap { $0["content"] as? String }.joined()
        let tokens = ByteTokenizer().encode(text: text, addSpecialTokens: false) + suffix
        let raw = MLXArray(tokens.map(Int32.init))
        let shaped = twoDimensional ? raw.reshaped(1, tokens.count) : raw
        let mask: MLXArray? = includeAllOnesMask ? MLXArray.ones(shaped.shape, dtype: .int32) : nil
        return LMInput(text: LMInput.Text(tokens: shaped, mask: mask))
    }
}

private struct ParityTriple {
    let tail: MLXInferenceEngine
    let coldOn: MLXInferenceEngine
    let coldOff: MLXInferenceEngine

    func unloadAll() async {
        await tail.unload()
        await coldOn.unload()
        await coldOff.unload()
    }
}

@Suite("W50PrefillTailParityFixesTests", .serialized)
struct W50PrefillTailParityFixesTests {
    static let qwen35Suffix = [252, 253, 254, 0, 1, 2, 3, 4, 5]
    static let nemotronSuffix = [252, 253, 254, 0, 1, 2, 3, 4]
    static let gemma4Suffix = [252, 253, 254, 0, 1, 2, 3, 4, 5]

    static func expectStrictParity(
        _ actual: GenerationResponse,
        _ reference: GenerationResponse,
        tolerance: Float = 1e-3,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        #expect(actual.finishReason == reference.finishReason, sourceLocation: sourceLocation)
        #expect(actual.completionTokens == reference.completionTokens, sourceLocation: sourceLocation)
        #expect(actual.generatedText == reference.generatedText, sourceLocation: sourceLocation)
        let seen = try #require(actual.tokenTelemetry, sourceLocation: sourceLocation)
        let wanted = try #require(reference.tokenTelemetry, sourceLocation: sourceLocation)
        #expect(seen.count == actual.completionTokens, sourceLocation: sourceLocation)
        #expect(wanted.count == reference.completionTokens, sourceLocation: sourceLocation)
        #expect(seen.map(\.tokenId) == wanted.map(\.tokenId), sourceLocation: sourceLocation)
        for (step, (lhs, rhs)) in zip(seen, wanted).enumerated() {
            #expect(
                abs(lhs.logprob - rhs.logprob) < tolerance,
                "step \(step): logprob \(lhs.logprob) vs \(rhs.logprob)",
                sourceLocation: sourceLocation
            )
            #expect(lhs.topLogprobs.count == rhs.topLogprobs.count, sourceLocation: sourceLocation)
            for (aTop, bTop) in zip(lhs.topLogprobs, rhs.topLogprobs) {
                #expect(abs(aTop.logprob - bTop.logprob) < tolerance, sourceLocation: sourceLocation)
            }
        }
    }

    static func assertNoLeakedMasks(
        in layers: [any KVCache],
        sourceLocation: SourceLocation = #_sourceLocation
    ) {
        for layer in layers {
            if let arrays = layer as? ArraysCache {
                #expect(arrays.currentLengths == nil, sourceLocation: sourceLocation)
                #expect(arrays.makeMask(N: 16) == nil, sourceLocation: sourceLocation)
            }
            if let mamba = layer as? NemotronMambaCache {
                #expect(mamba.inner.currentLengths == nil, sourceLocation: sourceLocation)
                #expect(mamba.makeSSMMask(N: 16) == nil, sourceLocation: sourceLocation)
            }
        }
    }

    static func greedyDecode(
        model: MLXVLM::Qwen35,
        firstLogits: MLXArray,
        cache: [any KVCache],
        state: LMOutput.State?,
        steps: Int
    ) -> (ids: [Int], logprobs: [Float]) {
        var ids: [Int] = []
        var logprobs: [Float] = []
        var currentLogits = firstLogits
        var currentState = state
        for step in 0 ..< steps {
            let row = currentLogits[0, -1, 0...].asType(.float32)
            let token = argMax(row).item(Int.self)
            let lp = row[token].item(Float.self) - logSumExp(row).item(Float.self)
            ids.append(token)
            logprobs.append(lp)
            if step + 1 < steps {
                let nextIn = LMInput.Text(tokens: MLXArray([Int32(token)]).reshaped(1, 1))
                let out = model(nextIn, cache: cache, state: currentState)
                currentLogits = out.logits
                currentState = out.state ?? currentState
            }
        }
        return (ids, logprobs)
    }

    static func logitsFromPrepare(
        _ prepared: PrepareResult,
        model: MLXVLM::Qwen35,
        cache: [any KVCache],
        state: LMOutput.State?
    ) -> (logits: MLXArray, state: LMOutput.State?) {
        switch prepared {
        case .logits(let out):
            return (out.logits, out.state ?? state)
        case .tokens(let rest):
            let out = model(rest.batchedForForward, cache: cache, state: state)
            return (out.logits, out.state ?? state)
        }
    }

    private static func makeParityTriple(
        makeContainer: () throws -> ModelContainer,
        promptCacheBytes: Int,
        hybridAnchors: Int = 8
    ) async throws -> ParityTriple {
        let tail = await W42MultiFamilyTailCheckpointTests.makeEngine(
            container: try makeContainer(), promptCacheBytes: promptCacheBytes, tailEnabled: true, hybridAnchors: hybridAnchors
        )
        let coldOn = await W42MultiFamilyTailCheckpointTests.makeEngine(
            container: try makeContainer(), promptCacheBytes: promptCacheBytes, tailEnabled: true, hybridAnchors: hybridAnchors
        )
        let coldOff = await W42MultiFamilyTailCheckpointTests.makeEngine(
            container: try makeContainer(), promptCacheBytes: 0, tailEnabled: false, hybridAnchors: hybridAnchors
        )
        return ParityTriple(tail: tail, coldOn: coldOn, coldOff: coldOff)
    }

    private static func verifyEditRepeatColdParity(
        engines: ParityTriple,
        editedPrompt: String,
        key: String,
        expectedCached: (edit: Int, repeatHit: Int),
        sourceLocation: SourceLocation = #_sourceLocation
    ) async throws {
        let editReq = W42MultiFamilyTailCheckpointTests.greedyWithLogprobs(editedPrompt, key: key, maxTokens: 4)
        let editOut = try await engines.tail.generate(request: editReq)
        let repeatOut = try await engines.tail.generate(request: editReq)
        let coldOnOut = try await engines.coldOn.generate(request: editReq)
        let coldOffOut = try await engines.coldOff.generate(
            request: W42MultiFamilyTailCheckpointTests.greedyWithLogprobs(editedPrompt, key: nil, maxTokens: 4)
        )
        #expect(editOut.cachedPromptTokens == expectedCached.edit, sourceLocation: sourceLocation)
        #expect(repeatOut.cachedPromptTokens == expectedCached.repeatHit, sourceLocation: sourceLocation)
        try expectStrictParity(editOut, coldOnOut, sourceLocation: sourceLocation)
        try expectStrictParity(editOut, coldOffOut, sourceLocation: sourceLocation)
        try expectStrictParity(editOut, repeatOut, sourceLocation: sourceLocation)
        #expect(await engines.tail.checkInvariants(idle: true).isEmpty, sourceLocation: sourceLocation)
    }
}

extension W50PrefillTailParityFixesTests {
    private static func captureQwen35UnderPreparedCache(
        model: MLXVLM::Qwen35,
        promptA: [Int],
        promptB: [Int]
    ) throws -> (tail: PromptCache, snap: PromptCache, bridged: [any KVCache], state: LMOutput.State?) {
        let cacheA = PromptCache(try model.newCache(parameters: nil))
        let rowA = MLXArray(promptA.prefix(1_569).map(Int32.init)).reshaped(1, 1_569)
        var stateA: LMOutput.State? = nil
        var capturedTail: PromptCache?
        var capturedSnap: PromptCache?
        let bridge = PrefillTailCheckpointBridge()
        var bridgeRestored: [any KVCache]?
        try withPreparedCache(cacheA.layers, lengths: [1_569]) {
            for start in [0, 392, 784] {
                let chunk = LMInput.Text(tokens: rowA[0..., start ..< (start + 392)])
                stateA = model(chunk, cache: cacheA.layers, state: stateA).state ?? stateA
                eval(cacheA.layers.flatMap { $0.innerState() })
            }
            let liveMamba = try #require(cacheA.layers.first(where: { $0 is MambaCache }) as? MambaCache)
            #expect(liveMamba.currentLengths != nil)
            #expect(liveMamba.makeMask(N: 16) != nil)
            capturedTail = HybridTailCheckpointAdapter.captureDetachedTailSnapshot(
                from: cacheA, at: 1_176, budget: ByteCount(1 << 24)
            )
            capturedSnap = cacheA.snapshot(at: 1_176, state: stateA, alreadyEvaluated: true)
            let identity = PrefillTailSlotIdentity(
                namespace: "qwen35-vlm", epoch: 1, cacheFence: 0, family: .arraysCacheGDN, strideKind: .balanced
            )
            _ = try bridge.capture(
                PrefillTailCaptureRequest(
                    identity: identity, promptTokens: Array(promptA.prefix(1_569)),
                    boundary: PrefillTailBoundary(offset: 1_176, stride: 392),
                    cache: cacheA.layers, modelState: nil
                ),
                policy: PrefillTailCapturePolicy(budget: PrefillTailBudget(byteBudget: 1 << 24))
            )
            let lookup = PrefillTailLookupRequest(
                namespace: "qwen35-vlm", promptTokens: promptB, forkIndex: 1_568,
                context: PrefillTailExecutionContext(epoch: 1, cacheFence: 0, family: .arraysCacheGDN),
                schedule: PrefillTailScheduleOptions(strideKind: .balanced)
            )
            bridgeRestored = try bridge.restore(for: lookup)?.layers
        }
        return (
            try #require(capturedTail), try #require(capturedSnap), try #require(bridgeRestored), stateA
        )
    }

    @Test("MLXVLM::Qwen35 tail capture inside 2D withPreparedCache clears MambaCache lengths and preserves exact resume parity")
    func qwen35VLMDetachedTailClearsLengthsAndMatchesColdControl() throws {
        let model = try TinyHybrid.makeVision()
        model.train(false)
        let prefix = (0 ..< 1_568).map { 1 + ($0 % 200) }
        let promptA = prefix + [201] + Self.qwen35Suffix
        let promptB = prefix + [202] + Self.qwen35Suffix
        let captured = try Self.captureQwen35UnderPreparedCache(model: model, promptA: promptA, promptB: promptB)
        Self.assertNoLeakedMasks(in: captured.tail.layers)
        Self.assertNoLeakedMasks(in: captured.snap.layers)
        Self.assertNoLeakedMasks(in: captured.bridged)

        let rowB = MLXArray(promptB.map(Int32.init)).reshaped(1, promptB.count)
        let resumedLayers = captured.tail.layers.map { $0.copy() }
        let prefill = PrefillParameters()
        var replay = prefill
        replay.stepSize = 392
        let headPrepared = try model.prepare(
            LMInput(text: LMInput.Text(tokens: rowB[0..., 1_176 ..< 1_569])),
            cache: resumedLayers, state: captured.state, prefill: replay
        )
        let headOut = Self.logitsFromPrepare(headPrepared, model: model, cache: resumedLayers, state: captured.state)
        let suffixPrepared = try model.prepare(
            LMInput(text: LMInput.Text(tokens: rowB[0..., 1_569 ..< promptB.count])),
            cache: resumedLayers, state: headOut.state, prefill: prefill
        )
        let resumedFirst = Self.logitsFromPrepare(suffixPrepared, model: model, cache: resumedLayers, state: headOut.state)
        let resumedDecoded = Self.greedyDecode(
            model: model, firstLogits: resumedFirst.logits, cache: resumedLayers, state: resumedFirst.state, steps: 4
        )
        let resumedMamba = try #require(resumedLayers.first(where: { $0 is MambaCache }) as? MambaCache)
        let convState = try #require(resumedMamba[0])
        #expect(MLX.abs(convState).max().item(Float.self) > 1e-4)

        let coldLayers = try model.newCache(parameters: nil)
        let coldHead = try model.prepare(
            LMInput(text: LMInput.Text(tokens: rowB[0..., 0 ..< 1_569])),
            cache: coldLayers, state: nil, prefill: prefill
        )
        let coldMid = Self.logitsFromPrepare(coldHead, model: model, cache: coldLayers, state: nil)
        let coldTail = try model.prepare(
            LMInput(text: LMInput.Text(tokens: rowB[0..., 1_569 ..< promptB.count])),
            cache: coldLayers, state: coldMid.state, prefill: prefill
        )
        let coldFirst = Self.logitsFromPrepare(coldTail, model: model, cache: coldLayers, state: coldMid.state)
        let coldDecoded = Self.greedyDecode(
            model: model, firstLogits: coldFirst.logits, cache: coldLayers, state: coldFirst.state, steps: 4
        )
        #expect(resumedDecoded.ids == coldDecoded.ids)
        for (a, b) in zip(resumedDecoded.logprobs, coldDecoded.logprobs) {
            #expect(abs(a - b) < 1e-3)
        }
    }

    @Test(
        "MLXVLM::Qwen35 engine with 2D processor and optional all-ones mask replays 1176-token tail without lengths leak and matches cold and repeat",
        arguments: [false, true]
    )
    func qwen35Engine2DProcessorTailReplayParity(includeMask: Bool) async throws {
        let processor = BatchedSuffixInputProcessor(
            suffix: Self.qwen35Suffix, twoDimensional: true, includeAllOnesMask: includeMask
        )
        let engines = try await Self.makeParityTriple(
            makeContainer: {
                ModelContainer(context: ModelContext(
                    configuration: ModelConfiguration(id: "tiny-qwen35-vlm-2d"),
                    model: try TinyHybrid.makeVision(),
                    processor: processor,
                    tokenizer: ByteTokenizer()
                ))
            },
            promptCacheBytes: 1 << 28
        )
        defer { await engines.unloadAll() }
        let stem = String(repeating: "ab", count: 784)
        let key = "w50-qwen35-2d-\(includeMask)"
        let initialOut = try await engines.tail.generate(
            request: W42MultiFamilyTailCheckpointTests.greedyWithLogprobs(stem + "x", key: key, maxTokens: 4)
        )
        #expect(initialOut.promptTokens == 1_578)
        #expect(initialOut.cachedPromptTokens == 0)
        let storedCount = await engines.tail.readPromptCaches { tree -> Int in
            let layers = tree.qwenTail?.cache.layers ?? []
            Self.assertNoLeakedMasks(in: layers)
            return layers.count
        }
        #expect(storedCount > 0)
        try await Self.verifyEditRepeatColdParity(
            engines: engines, editedPrompt: stem + "y", key: key,
            expectedCached: (edit: 1_176, repeatHit: 1_569)
        )
    }
}

extension W50PrefillTailParityFixesTests {
    @Test("Nemotron Lightning replays the original balanced suffix across a one-token edit")
    func nemotronLightningReplaysOriginalBalancedSuffix() async throws {
        let balancedDeadZone = try #require(PrefillTailScheduleCore.captureBoundary(
            promptLength: 1_602, hasExistingCut: false,
            schedule: PrefillTailScheduleOptions(strideKind: .balanced)
        ))
        #expect(balancedDeadZone.offset == 1_203 && balancedDeadZone.stride == 401)
        #expect(!PrefillTailScheduleCore.canReuseWithoutCopy(
            checkpointOffset: 1_203, checkpointStride: 401, forkIndex: 1_601,
            schedule: PrefillTailScheduleOptions(strideKind: .balanced)
        ))

        let processor = BatchedSuffixInputProcessor(suffix: Self.nemotronSuffix)
        let engines = try await Self.makeParityTriple(
            makeContainer: { try W42MultiFamilyTailCheckpointTests.makeNemotronLightningContainer(processor: processor) },
            promptCacheBytes: 1 << 28
        )
        defer { await engines.unloadAll() }
        let stem = String(repeating: "ab", count: 800) + "a"
        let key = "w50-nemotron-1602"
        let initialOut = try await engines.tail.generate(
            request: W42MultiFamilyTailCheckpointTests.greedyWithLogprobs(stem + "x", key: key, maxTokens: 4)
        )
        #expect(initialOut.promptTokens == 1_610)
        #expect(initialOut.cachedPromptTokens == 0)
        let tailInfo = await engines.tail.readPromptCaches { tree in
            (
                count: tree.qwenTail?.tokens.count,
                stride: tree.qwenTail?.cache.tailStride,
                schedule: tree.qwenTail?.cache.tailSchedule,
                family: tree.qwenTail?.family
            )
        }
        #expect(tailInfo.count == 1_203 && tailInfo.stride == 401)
        #expect(tailInfo.schedule == .balanced && tailInfo.family == .ssmLinearHybrid)
        try await Self.verifyEditRepeatColdParity(
            engines: engines, editedPrompt: stem + "y", key: key,
            expectedCached: (edit: 1_203, repeatHit: 1_602)
        )
    }

    @Test("NemotronLightningModel balanced tail hits multi-token edits, clears 2D masks, and declines explicit stepSize")
    func nemotronLightningMultiTokenTailEditsAnd2DMaskFree() async throws {
        let processor = BatchedSuffixInputProcessor(suffix: Self.nemotronSuffix, twoDimensional: true)
        let engine = await W42MultiFamilyTailCheckpointTests.makeEngine(
            container: try W42MultiFamilyTailCheckpointTests.makeNemotronLightningContainer(processor: processor),
            promptCacheBytes: 1 << 28, tailEnabled: true
        )
        let cold = await W42MultiFamilyTailCheckpointTests.makeEngine(
            container: try W42MultiFamilyTailCheckpointTests.makeNemotronLightningContainer(processor: processor),
            promptCacheBytes: 0, tailEnabled: false
        )
        defer {
            await engine.unload()
            await cold.unload()
        }
        let shared1540 = String(repeating: "cd", count: 770)
        let tailA = String(repeating: "a", count: 62)
        let tailB = String(repeating: "z", count: 62)
        let key = "w50-nemotron-multi"
        _ = try await engine.generate(
            request: W42MultiFamilyTailCheckpointTests.greedyWithLogprobs(shared1540 + tailA, key: key, maxTokens: 4)
        )
        let tailCount = await engine.readPromptCaches { tree -> Int in
            let layers = tree.qwenTail?.cache.layers ?? []
            Self.assertNoLeakedMasks(in: layers)
            return layers.count
        }
        #expect(tailCount > 0)

        let multiEditOut = try await engine.generate(
            request: W42MultiFamilyTailCheckpointTests.greedyWithLogprobs(shared1540 + tailB, key: key, maxTokens: 4)
        )
        let coldOut = try await cold.generate(
            request: W42MultiFamilyTailCheckpointTests.greedyWithLogprobs(shared1540 + tailB, key: nil, maxTokens: 4)
        )
        #expect(multiEditOut.cachedPromptTokens == 1_203)
        try Self.expectStrictParity(multiEditOut, coldOut)
        #expect(!HybridTailCheckpointAdapter.matchesSchedule(
            offset: 1_203, stride: 401, first: 1_602,
            prefill: PrefillParameters(stepSize: 256), schedule: .balanced
        ))
        #expect(!HybridTailCheckpointAdapter.matchesSchedule(
            offset: 1_203, stride: 401, first: 1_602,
            prefill: PrefillParameters(), hasPacer: true, schedule: .balanced
        ))
        #expect(await engine.checkInvariants(idle: true).isEmpty)
    }
}

extension W50PrefillTailParityFixesTests {
    private static func probeGemma4TightBudget(
        processor: BatchedSuffixInputProcessor,
        stem: String
    ) async throws -> (fullBudget: Int, tailBytes: ByteCount) {
        let probe = await W42MultiFamilyTailCheckpointTests.makeEngine(
            container: try TinyModel.container(.gemma4, processor: processor),
            promptCacheBytes: 1 << 28, tailEnabled: true
        )
        defer { await probe.unload() }
        _ = try await probe.generate(
            request: W42MultiFamilyTailCheckpointTests.greedyWithLogprobs(stem + "x", key: "probe", maxTokens: 2)
        )
        let measured = await probe.readPromptCaches { tree in
            (total: tree.byteCount, tail: tree.qwenTail?.bytes ?? .zero)
        }
        try #require(measured.tail > .zero)
        let keptBytes = measured.total - measured.tail
        let tightPromptBudget = max(measured.tail.rawValue * 2, keptBytes.rawValue + measured.tail.rawValue) + 65_536
        return (Int(tightPromptBudget * 4), measured.tail)
    }

    @Test("Tight-headroom snapshot budget charges only snapshot-only layers for tail, evicts tail first, and refuses critical")
    func tightHeadroomSnapshotBudgetSeparationAndEviction() throws {
        let model = try TinyModel.make(.gemma4)
        model.train(false)
        let ids = (0 ..< 1_614).map { 1 + ($0 % 200) }
        let keptTokens = Array(ids.prefix(1_605))
        let head = try HybridPrefixSnapshot.prefillHead(
            MLXArray(ids.map(Int32.init)),
            into: PromptCache(try model.newCache(parameters: nil)),
            plan: CachedPrompt(tailBudget: ByteCount(1 << 28), boundary: 1_605),
            model: model,
            prefill: PrefillParameters()
        )
        let tail = try #require(head.anchors.first)
        let kept = try #require(head.kept)
        #expect(tail.tokenCount == 1_203)
        let snapBytes = try #require(RecurrentSnapshot(of: tail)?.bytes)
        let tailKVBytes = tail.byteCount - snapBytes
        #expect(snapBytes > .zero && tailKVBytes > .zero)

        let tightSnapBudget = ByteCount(snapBytes.rawValue * 2 + max(1, min(tailKVBytes.rawValue - 1, snapBytes.rawValue - 1)))
        let byteBudget = max(ByteCount(tightSnapBudget.rawValue * 2), ByteCount((kept.byteCount.rawValue + tail.byteCount.rawValue) * 2))
        var tree = PromptCacheTree(byteBudget: byteBudget, anchorLimit: 1, snapshotByteBudget: tightSnapBudget)
        tree.tailEvictFirst = true
        #expect(HybridTailCheckpointAdapter.coldStartBudget(tree: tree, observedSnapshotBytes: .zero) >= tail.byteCount)

        let identity = PrefillTailSlotIdentity(
            namespace: "gemma4-tight", epoch: 1, cacheFence: 0, family: .swaHybrid, strideKind: .balanced
        )
        tree.store("gemma4-tight", tokens: keptTokens, cache: kept)
        let keptStoredBytes = tree.byteCount
        tree.storeObservedTail(tail, tokens: keptTokens, identity: identity)
        let storedTail = try #require(tree.qwenTail)
        #expect(storedTail.snapshotBytes == snapBytes)
        #expect(tree.snapshotByteCount == ByteCount(snapBytes.rawValue * 2))
        #expect(tree.snapshotByteCount <= tightSnapBudget)
        #expect(tree.byteCount == keptStoredBytes + tail.byteCount)
        #expect(tree.checkInvariants(leases: 0).isEmpty)

        tree.store("gemma4-other", tokens: Array(ids.prefix(1_604)) + [240], cache: kept)
        #expect(tree.qwenTail == nil && tree.snapshotByteCount <= tightSnapBudget)
        #expect(tree.checkInvariants(leases: 0).isEmpty)

        let oneSnapOnly = PromptCacheTree(byteBudget: byteBudget, anchorLimit: 1, snapshotByteBudget: snapBytes)
        #expect(HybridTailCheckpointAdapter.coldStartBudget(tree: oneSnapOnly, observedSnapshotBytes: snapBytes) == .zero)
        let criticalTree = PromptCacheTree(byteBudget: .zero, anchorLimit: 1, snapshotByteBudget: nil)
        #expect(HybridTailCheckpointAdapter.coldStartBudget(tree: criticalTree, observedSnapshotBytes: .zero) == .zero)
    }

    @Test("Gemma4 engine captures and reuses tail checkpoint under tight headroom and drops cleanly under critical")
    func gemma4EngineTightDirectiveTailCaptureAndCriticalDrop() async throws {
        let processor = BatchedSuffixInputProcessor(suffix: Self.gemma4Suffix)
        let stem = String(repeating: "ab", count: 802)
        let probed = try await Self.probeGemma4TightBudget(processor: processor, stem: stem)
        let engines = try await Self.makeParityTriple(
            makeContainer: { try TinyModel.container(.gemma4, processor: processor) },
            promptCacheBytes: probed.fullBudget, hybridAnchors: 4
        )
        defer { await engines.unloadAll() }
        _ = await engines.tail.apply(.tight)
        _ = await engines.coldOn.apply(.tight)
        #expect(await engines.tail.budgetAudit.isTight)
        let snapBudget = try #require(await engines.tail.readPromptCaches { $0.snapshotByteBudget })
        #expect(snapBudget / 2 < probed.tailBytes)

        let key = "w50-gemma4-tight"
        let initialOut = try await engines.tail.generate(
            request: W42MultiFamilyTailCheckpointTests.greedyWithLogprobs(stem + "x", key: key, maxTokens: 4)
        )
        #expect(initialOut.promptTokens == 1_614)
        #expect(await engines.tail.readPromptCaches { $0.qwenTail?.tokens.count } == 1_203)
        #expect(await engines.tail.readPromptCaches { $0.snapshotByteCount <= snapBudget })
        try await Self.verifyEditRepeatColdParity(
            engines: engines, editedPrompt: stem + "y", key: key,
            expectedCached: (edit: 1_203, repeatHit: 1_605)
        )

        _ = await engines.tail.apply(.critical)
        #expect(await engines.tail.readPromptCaches { $0.qwenTail == nil })
        #expect(await engines.tail.readPromptCaches {
            HybridTailCheckpointAdapter.coldStartBudget(tree: $0, observedSnapshotBytes: .zero) == .zero
        })
        #expect(await engines.tail.checkInvariants(idle: true).isEmpty)
    }
}
