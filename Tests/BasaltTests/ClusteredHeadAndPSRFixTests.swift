import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("ClusteredOutputHead fast path, Qwen4 PSR lookahead on 4-stream HC, and tight-headroom snapshot floor (#1075, #228)", .serialized)
struct ClusteredHeadAndPSRFixTests {
    private let mib = ByteCount(1 << 20)

    @Test("ClusteredOutputHead single-slot fast path matches candidate and dense argMax and sparseLogits in float32 and bfloat16 (#228)")
    func singleSlotFastPathParity() throws {
        var rng = SplitMix64(seed: 1075)
        let topics = ClusteredHeadFixture.topics(8, dimensions: 64, rng: &rng)
        let rows = ClusteredHeadFixture.vocabulary(topics: topics, perTopic: 32, normSpread: 0.25, rng: &rng)
        let queries = ClusteredHeadFixture.queries(topics: topics, count: 4, rng: &rng)
        let assignments = (0 ..< rows.dim(0)).map { Int32($0 / 32) }
        let layout = ClusteredVocabularyLayout(assignments: assignments, clusters: 8)
        let centroids = stacked(topics.map { MLXArray($0) }, axis: 0)
        var head = ClusteredOutputHead(
            weight: ClusteredHeadWeight(dense: rows), centroids: centroids, layout: layout, probes: 1
        )
        #expect(head.allSingleSlot)
        #expect(head.allNonEmpty)

        for probeCount in [1, 3, head.slotCount] {
            head.probes = probeCount
            for query in queries {
                let (candTokens, candLogits) = head.candidates(query)
                let sparseF32 = head.sparseLogits(query).reshaped(-1)
                let sparseBF16 = head.sparseLogits(query.asType(.bfloat16), dtype: .bfloat16).reshaped(-1)
                eval(candTokens, candLogits, sparseF32, sparseBF16)
                #expect(sparseF32.dtype == .float32)
                #expect(sparseBF16.dtype == .bfloat16)
                let candMax = candTokens[candLogits.argMax()].item(Int32.self)
                #expect(head.argMax(query).item(Int32.self) == candMax)
                #expect(Int32(sparseF32.argMax().item(UInt32.self)) == candMax)
                if probeCount == head.slotCount {
                    let full = matmul(query, rows.T).reshaped(-1)
                    eval(full)
                    #expect(head.argMax(query).item(Int32.self) == Int32(full.argMax().item(UInt32.self)))
                    #expect(sparseF32.allClose(full, rtol: 1e-4, atol: 1e-4).item(Bool.self))
                    #expect(sparseBF16.asType(.float32).allClose(full.asType(.bfloat16).asType(.float32), rtol: 2e-2, atol: 2e-2).item(Bool.self))
                }
            }
        }
    }

    @Test("ClusteredOutputHead multi-slot fast path, draft wrappers, and fastArgMax match candidate and dense references (#228)")
    func multiSlotAndDraftHeadParity() throws {
        var rng = SplitMix64(seed: 2075)
        let topics = ClusteredHeadFixture.topics(8, dimensions: 64, rng: &rng)
        let rows = ClusteredHeadFixture.vocabulary(topics: topics, perTopic: 32, normSpread: 0.25, rng: &rng)
        let query = ClusteredHeadFixture.queries(topics: topics, count: 1, rng: &rng)[0]
        let assignments = (0 ..< rows.dim(0)).map { Int32($0 < 80 ? 0 : (($0 - 80) % 7) + 1) }
        let layout = ClusteredVocabularyLayout(assignments: assignments, clusters: 8)
        let centroids = stacked(topics.map { MLXArray($0) }, axis: 0)
        var head = ClusteredOutputHead(
            weight: ClusteredHeadWeight(dense: rows), centroids: centroids, layout: layout, probes: 3
        )
        #expect(!head.allSingleSlot)
        #expect(head.allNonEmpty)

        for probeCount in [1, 3, head.slotCount] {
            head.probes = probeCount
            let (candTokens, candLogits) = head.candidates(query)
            let sparseF32 = head.sparseLogits(query).reshaped(-1)
            let draftLinear = ClusteredDraftHeadLinear(head)
            let draftOut = draftLinear(query.asType(.bfloat16)).reshaped(-1)
            let draftEmb = ClusteredDraftEmbedding(wrapping: Embedding(weight: rows.asType(.bfloat16)), clusteredHead: head)
            let embOut = draftEmb.asLinear(query.asType(.bfloat16)).reshaped(-1)
            eval(candTokens, candLogits, sparseF32, draftOut, embOut)
            #expect(draftOut.dtype == .bfloat16 && embOut.dtype == .bfloat16)
            let expectedTok = candTokens[candLogits.argMax()].item(Int32.self)
            #expect(head.argMax(query).item(Int32.self) == expectedTok)
            #expect(Int32(sparseF32.argMax().item(UInt32.self)) == expectedTok)
            #expect(ClusteredOutputHead.fastArgMax(hidden: query, head: draftLinear, embedding: nil, sampler: ArgMaxSampler())?.item(Int32.self) == expectedTok)
            #expect(ClusteredOutputHead.fastArgMax(hidden: query, head: nil, embedding: draftEmb, sampler: ArgMaxSampler())?.item(Int32.self) == expectedTok)
            #expect(ClusteredOutputHead.fastArgMax(hidden: query, head: draftLinear, embedding: nil, sampler: TopPSampler(temperature: 0.7)) == nil)
            if probeCount == head.slotCount {
                let full = matmul(query, rows.T).reshaped(-1)
                eval(full)
                #expect(sparseF32.allClose(full, rtol: 1e-4, atol: 1e-4).item(Bool.self))
            }
        }
    }

    @Test("ClusteredOutputHead preserves target CompiledTraces in withDraftModule and matches Qwen4ExpMTP greedy decode bitwise (#228)")
    func qwen4ClusteredMTPParityAndTracePreservation() throws {
        let target = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let drafter = withRandomState(MLXRandom.RandomState(seed: 404)) {
            Qwen4ExpMTPDraftModel(target.configuration)
        }
        eval(drafter.parameters())
        let greedy = GreedyDraftingMTPDrafter(drafter)
        let resolved = try #require(ClusteredOutputHead.draftOutputHead(for: greedy, target: target))
        let weight = try #require(resolved.weight)
        let head = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 16, probes: 2, seed: 9))
        let wrapped = try #require(ClusteredOutputHead.wrap(drafter: greedy, head: head, target: target))

        let installed = target.model.layers[0].compiledDecode.gdnCompiled { { $0 } }
        #expect(installed != nil)
        resolved.withDraftModule(resolved.makeDraftModule(head), target: target) {
            #expect(resolved.liveModule() !== resolved.originalModule)
        }
        #expect(target.model.layers[0].compiledDecode.gdnCompiled { nil } != nil)

        let promptTokens: [Int32] = [3, 12, 27, 8]
        let params = GenerateParameters(maxTokens: 10, temperature: 0)
        let plain = Array(IteratorSequence(try TokenIterator(input: LMInput(tokens: MLXArray(promptTokens)), model: target, parameters: params)))
        var iterator = try MTPSpeculativeTokenIterator(
            input: LMInput(tokens: MLXArray(promptTokens)),
            mainModel: target,
            drafter: wrapped,
            parameters: params,
            blockSize: 4
        )
        var actual: [Int] = []
        while let tok = iterator.next() { actual.append(tok) }
        #expect(actual == plain)
        #expect(iterator.proposedCount > 0)
    }

    @Test("Only a clustered wrapper around the live projection preserves Qwen4 traces on throw", arguments: [false, true])
    func draftRestoresTraceOnThrow(tied: Bool) throws {
        enum Stop: Error { case expected }
        let target = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let owner: Module = tied ? target.model : target
        let resolved = try #require(ResolvedOutputHead.resolve(in: owner, isTargetHead: true))
        let weight = try #require(resolved.weight)
        let head = try ClusteredOutputHead.build(weight, config: ClusteredHeadConfig(clusters: 16, probes: 2, seed: 3))
        let draft = resolved.makeDraftModule(head)
        let trace = target.model.layers[0].compiledDecode
        let original = resolved.originalModule
        let warm = try #require(trace.gdnCompiled { { $0 } })
        #expect(warm([]).isEmpty)
        #expect(throws: Stop.self) {
            try resolved.withDraftModule(draft) {
                #expect(resolved.liveModule() === draft)
                #expect(trace.gdnCompiled { nil } != nil)
                throw Stop.expected
            }
        }
        #expect(resolved.liveModule() === original)
        #expect(trace.gdnCompiled { nil } != nil)

        let other: Module
        if let embedding = original as? Embedding {
            other = ClusteredDraftEmbedding(wrapping: Embedding(weight: embedding.weight), clusteredHead: head)
        } else {
            other = ClusteredDraftHeadLinear(head, original: Linear(weight: weight.weight, bias: nil))
        }
        owner.update(modules: ModuleChildren.unflattened([(resolved.path, other)]))
        #expect(resolved.liveModule() === other)
        #expect(trace.gdnCompiled { nil } == nil)
    }

    @Test("ExpertStore PSR steering enables nextLayerPrefetch and 4-stream (1, 4, D) HC inputs fire lookahead on Qwen4 while staying gated on non-HC models")
    func psrEnablesPrefetchAndHandlesFourStreamHyperInput() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "psr-hc-lookahead-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let shard = dir.appending(component: "weights.safetensors")
        try Data(repeating: 0, count: 65_536).write(to: shard)

        let q4 = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        let q4Layouts = (0 ..< 3).map { layer in
            ExpertLayout(
                path: "model.layers.\(layer).mlp.switch_mlp.up_proj",
                numExperts: q4.configuration.numExperts,
                weight: ExpertTensor(file: 0, offset: 0, expertBytes: 64, shape: [4, 4], dtype: .float32)
            )
        }
        let q4Store = try ExpertStore(files: [shard], layouts: q4Layouts, capacity: ByteCount(64 * 3 * 2))
        q4Store.attachRouters(in: q4)
        q4Store.nextLayerPrefetch = false
        #expect(q4Store.lookaheadPredictions(from: q4Store.groups[0], x: MLXArray.ones([1, 4, q4.configuration.base.hiddenSize]), topK: 1).isEmpty)

        try q4Store.applyRoutingSteering(ExpertRouteSteering(prefetchSteeredRouting: true, prefetchDepth: 2), in: q4)
        #expect(q4Store.nextLayerPrefetch)

        let hcInput = MLXRandom.normal([1, q4.configuration.base.hcCount, q4.configuration.base.hiddenSize], key: MLXRandom.key(7))
        let directRouter = try #require(q4Store.groups[1].router)
        #expect(directRouter.expectsHyperInput)
        #expect(directRouter.scores(hcInput) != nil)

        let predictions = q4Store.lookaheadPredictions(from: q4Store.groups[0], x: hcInput, topK: 1)
        #expect(predictions.map(\.group) == [1, 2])
        q4Store.scheduleLookaheadPrefetches(predictions)
        #expect(q4Store.stats.prefetched > 0)
        q4Store.drainAllInFlight()

        let nonHC = try TinyModel.make(.qwen3Next)
        let nonHCLayouts = (0 ..< 2).map { layer in
            ExpertLayout(
                path: "model.layers.\(layer).mlp.switch_mlp.up_proj",
                numExperts: 16,
                weight: ExpertTensor(file: 0, offset: 0, expertBytes: 64, shape: [4, 4], dtype: .float32)
            )
        }
        let nonHCStore = try ExpertStore(files: [shard], layouts: nonHCLayouts, capacity: ByteCount(64 * 4))
        nonHCStore.attachRouters(in: nonHC as Module)
        let multiToken = MLXArray.ones([1, 4, 64], dtype: .float32)
        #expect(nonHCStore.lookaheadPredictions(from: nonHCStore.groups[0], x: multiToken, topK: 1).isEmpty)
    }
}

extension ClusteredHeadAndPSRFixTests {
    @Test("HeadroomPolicy preserves a single recurrent snapshot under tight headroom when safe above reserves and never violates critical or MoESlabAntiEvictionShield")
    func tightHeadroomPreservesSingleSnapshotWithinSafetyBounds() {
        let workingSet = mib * 18_186
        let snapshot = ByteCount(71_722_598)
        let fullBudget = mib * 256
        func makePolicy(
            activeMiB: Int64,
            full: ByteCount = fullBudget,
            current: MemoryDirective = .relaxed,
            shieldMiB: Int64 = 0
        ) -> HeadroomPolicy {
            HeadroomPolicy(
                workingSet: workingSet,
                activeMemory: mib * activeMiB,
                promptCacheBytes: 0,
                fullPromptCacheBudget: full,
                configuredGPUCacheLimit: Int((mib * 512).rawValue),
                configuredHybridAnchors: 8,
                wiresWorkingSet: true,
                coordinatorDirective: .relaxed,
                currentDirective: current,
                observedSnapshotBytes: snapshot,
                moESlabShieldBytes: mib * shieldMiB
            )
        }

        let fittingTight = makePolicy(activeMiB: 16_936)
        #expect(fittingTight.effectiveDirective == .tight)
        #expect(fittingTight.promptCacheByteBudget == snapshot)
        #expect(fittingTight.snapshotByteBudget == snapshot)

        #expect(makePolicy(activeMiB: 16_936, full: 0).promptCacheByteBudget == 0)

        let starvedTight = makePolicy(activeMiB: 17_506)
        #expect(starvedTight.effectiveDirective == .tight)
        #expect(starvedTight.promptCacheByteBudget == mib * 40)

        let shieldedTight = makePolicy(activeMiB: 16_936, shieldMiB: 17_400)
        let shield = MoESlabAntiEvictionShield(protectedSlabBytes: mib * 17_400)
        #expect(shieldedTight.effectiveDirective == .tight)
        #expect(shieldedTight.promptCacheByteBudget <= workingSet - shield.totalReservedBytes)
        #expect(shieldedTight.promptCacheByteBudget < snapshot)

        let critical = makePolicy(activeMiB: 17_800, current: .tight)
        #expect(critical.effectiveDirective == .critical)
        #expect(critical.promptCacheByteBudget == 0)
    }

    @Test("ClusteredDraft and CacheAwareRouter wrappers conform to BasaltUntracedModuleMarker and ModelFacts carries moESlabShieldBytes")
    func untracedMarkersAndShieldWiring() throws {
        var rng = SplitMix64(seed: 42)
        let topics = ClusteredHeadFixture.topics(4, dimensions: 16, rng: &rng)
        let rows = ClusteredHeadFixture.vocabulary(topics: topics, perTopic: 8, normSpread: 0.2, rng: &rng)
        let assignments = (0 ..< rows.dim(0)).map { Int32($0 / 8) }
        let head = ClusteredOutputHead(
            weight: ClusteredHeadWeight(dense: rows),
            centroids: stacked(topics.map { MLXArray($0) }, axis: 0),
            layout: ClusteredVocabularyLayout(assignments: assignments, clusters: 4),
            probes: 2
        )
        let draftLinear = ClusteredDraftHeadLinear(head)
        let draftEmb = ClusteredDraftEmbedding(wrapping: Embedding(embeddingCount: rows.dim(0), dimensions: 16), clusteredHead: head)
        #expect(BasaltCompiledTraceSeam.containsUntracedModule(in: draftLinear))
        #expect(BasaltCompiledTraceSeam.containsUntracedModule(in: draftEmb))

        let dir = FileManager.default.temporaryDirectory.appending(component: "untraced-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let shard = dir.appending(component: "weights.safetensors")
        try Data(repeating: 0, count: 4096).write(to: shard)
        let layouts = [
            ExpertLayout(
                path: "model.layers.0.mlp.switch_mlp.up_proj",
                numExperts: 4,
                weight: ExpertTensor(file: 0, offset: 0, expertBytes: 64, shape: [4, 4], dtype: .float32)
            ),
        ]
        let store = try ExpertStore(files: [shard], layouts: layouts, capacity: ByteCount(64 * 2))
        let router = CacheAwareRouterLinear(wrapping: Linear(16, 4), store: store, group: 0)
        #expect(BasaltCompiledTraceSeam.containsUntracedModule(in: router))

        var facts = ModelFacts()
        facts.moESlabShieldBytes = mib * 512
        #expect(facts.moESlabShieldBytes == mib * 512)
    }
}
