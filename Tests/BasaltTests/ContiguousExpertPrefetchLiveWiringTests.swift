import Foundation
import MLX
import MLXLMCommon
import Synchronization
import Testing
@testable import BasaltCore
@testable import BasaltInference

private actor LivePrefetchBarrierGate {
    private var arrived = false
    private var released = false
    private var arriveWaiters: [CheckedContinuation<Void, Never>] = []
    private var releaseWaiters: [CheckedContinuation<Void, Never>] = []

    func enterAndWaitForRelease() async {
        arrived = true
        let waiters = arriveWaiters
        arriveWaiters.removeAll(keepingCapacity: true)
        for waiter in waiters { waiter.resume() }
        if released { return }
        await withCheckedContinuation { continuation in
            if released { continuation.resume() } else { releaseWaiters.append(continuation) }
        }
    }

    func waitUntilArrived() async {
        if arrived { return }
        await withCheckedContinuation { continuation in
            if arrived { continuation.resume() } else { arriveWaiters.append(continuation) }
        }
    }

    func release() {
        released = true
        let waiters = releaseWaiters
        releaseWaiters.removeAll(keepingCapacity: true)
        for waiter in waiters { waiter.resume() }
    }
}

private final class RecordedReadSpans: Sendable {
    private let storage = Synchronization::Mutex<[(epoch: UInt64, span: ExpertContiguousSpan)]>([])

    func record(epoch: UInt64, span: ExpertContiguousSpan) {
        storage.withLock { $0.append((epoch: epoch, span: span)) }
    }

    var snapshot: [(epoch: UInt64, span: ExpertContiguousSpan)] {
        storage.withLock { $0 }
    }
}

private struct DecodeParitySummary: Sendable {
    let tokens: [Int]
    let logits: [Float]
    let stats: ExpertCacheStats
    let liveStats: LiveContiguousPrefetchStats
    let invariants: String?
    let hasPrefetcher: Bool
    let handle: ContiguousPrefetchHandle?
}

private enum LivePrefetchTestFixtures {
    static let rows = 64
    static let cols = 128
    static let expertBytes = rows * cols * 2
    static let slotHost = ExpertArenaHost(
        totalRAMBytes: ByteCount(16 << 30),
        availableMemoryBytes: ByteCount(12 << 30),
        metalWorkingSetBytes: ByteCount(10 << 30)
    )

    static func makeTwoLayerStore(
        numExperts: Int = 8,
        slotsPerLayer: Int = 6
    ) throws -> (dir: URL, shardURL: URL, store: ExpertStore, references: [[MLXArray]]) {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "contiguous-live-wiring-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var arrays: [String: MLXArray] = [:]
        var refs: [[MLXArray]] = []
        for layer in 0 ..< 2 {
            var slices: [MLXArray] = []
            for expert in 0 ..< numExperts {
                let value = Float32(layer * 32 + expert + 1) * 0.125
                slices.append(MLXArray.full([rows, cols], values: MLXArray(value)).asType(.bfloat16))
            }
            let bank = MLX.stacked(slices, axis: 0)
            eval(bank)
            arrays["model.layers.\(layer).mlp.switch_mlp.up_proj.weight"] = bank
            refs.append(slices)
        }
        let shardURL = dir.appending(component: "experts.safetensors")
        try MLX.save(arrays: arrays, url: shardURL)
        let shard = try SafetensorsShard(url: shardURL)
        var layouts: [ExpertLayout] = []
        for layer in 0 ..< 2 {
            let path = "model.layers.\(layer).mlp.switch_mlp.up_proj"
            let span = try #require(shard.span(of: "\(path).weight"))
            let tensor = ExpertTensor(
                file: 0,
                offset: span.offset,
                expertBytes: expertBytes,
                shape: [rows, cols],
                dtype: .bfloat16
            )
            layouts.append(ExpertLayout(path: path, numExperts: numExperts, weight: tensor))
        }
        let capacity = ByteCount(Int64(2 * slotsPerLayer * expertBytes))
        let store = try ExpertStore(files: [shardURL], layouts: layouts, capacity: capacity)
        return (dir, shardURL, store, refs)
    }

    static func makeQwen3NextFixtureDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "contiguous-live-qwen3next-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(TinyModel.Family.qwen3Next.config.utf8).write(to: dir.appending(component: "config.json"))
        let model = try TinyModel.make(.qwen3Next)
        try MLX.save(
            arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()),
            url: dir.appending(component: "model.safetensors")
        )
        return dir
    }

    static func assertSlotParity(
        store: ExpertStore,
        module: Int,
        slots: [Int],
        expected: [MLXArray]
    ) throws {
        let weight = try #require(store.modules[module].arrays?.weight)
        let bank = weight[MLXArray(slots.map(Int32.init))].asType(.float32)
        eval(bank)
        for (index, reference) in expected.enumerated() {
            let ref32 = reference.asType(.float32)
            eval(ref32)
            let maxDiff = abs(bank[index] - ref32).max().item(Float.self)
            #expect(maxDiff == 0)
        }
    }

    static func runSingleTokenDecode(
        directory: URL,
        cache: ByteCount,
        prefetch: Bool
    ) async throws -> (summary: DecodeParitySummary, actorMetrics: ContiguousPrefetchIOMetrics?) {
        let container = try #require(try await ExpertStreamingLoader.loadContainer(
            from: directory,
            streaming: ExpertStreaming(cacheBytes: cache),
            host: slotHost,
            tokenizerLoader: ByteTokenizerLoader()
        ))
        let summary: DecodeParitySummary = try await container.perform { context in
            let store = try #require(ExpertStreamingLoader.store(in: context.model))
            store.nextLayerPrefetch = prefetch
            let hasPrefetcher = store.contiguousPrefetcher != nil
            let kvCache = try context.model.newCache(parameters: nil)
            let seedTokens = [17, 29, 43, 61, 79, 97, 113, 131]
            var current = seedTokens[0]
            var generated: [Int] = []
            var lastLogits: [Float] = []
            for step in 0 ..< 16 {
                let inputToken = step < seedTokens.count ? seedTokens[step] : current
                let logits = context.model(MLXArray([Int32(inputToken)]).reshaped(1, 1), cache: kvCache)
                current = logits[0, -1].argMax().item(Int.self)
                generated.append(current)
                if step == 15 { lastLogits = logits[0, -1].asType(.float32).asArray(Float.self) }
            }
            return DecodeParitySummary(
                tokens: generated,
                logits: lastLogits,
                stats: store.stats,
                liveStats: store.contiguousPrefetchStats,
                invariants: store.checkInvariants(),
                hasPrefetcher: hasPrefetcher,
                handle: store.detachContiguousPrefetcher()
            )
        }
        var actorMetrics: ContiguousPrefetchIOMetrics?
        if let handle = summary.handle {
            await handle.drain()
            if let prefetcher = handle.primaryPrefetcher {
                actorMetrics = await prefetcher.ioMetrics
            }
            await handle.shutdown()
        }
        return (summary, actorMetrics)
    }
}

@Suite("Live-wired ContiguousExpertPrefetcher lookahead, coalescing, parity, and teardown (#1777)", .serialized)
struct ContiguousExpertPrefetchLiveWiringTests {
    @Test("An aligned prefetch needs at least one full page of read budget")
    func coalescingReadBudget() throws {
        let page = ExpertPrefetchByteRange.pageAlignment
        let key = ExpertKey(layer: 0, expert: 0)
        let range = try #require(ExpertPrefetchByteRange.aligned(key: key, offset: 0, length: page))
        let entry = ExpertPrefetchPlanEntry(key: key, score: 1, byteRange: range, estimatedBytes: ByteCount(Int64(page)))
        for cap in [Int.min, -1, 0, Int(page) - 1, Int(page), Int.max] {
            let spans = ContiguousExpertPrefetcher.coalesceExpertSpans(entries: [entry], fileSize: page, maxReadBytes: cap)
            let expected = ExpertContiguousSpan(alignedOffset: 0, alignedLength: page, entries: [entry])
            #expect(spans == (cap < Int(page) ? [] : [expected]))
        }
    }

    @Test("Live lookahead hook invokes ContiguousExpertPrefetcher, coalesces adjacent experts on one shard into contiguous spans, and cuts I/O request count")
    func liveLookaheadCoalescesAdjacentExpertsAndReducesIOCount() async throws {
        let fixture = try LivePrefetchTestFixtures.makeTwoLayerStore(numExperts: 8, slotsPerLayer: 6)
        defer { try? FileManager.default.removeItem(at: fixture.dir) }
        let store = fixture.store
        let recorder = RecordedReadSpans()
        let configured = store.configureContiguousPrefetcher(
            options: ContiguousExpertPrefetcherOptions(ioMode: .madviseAndPread),
            beforeReadHook: { epoch, span in recorder.record(epoch: epoch, span: span) }
        )
        #expect(configured)
        let prefetcher = try #require(store.contiguousPrefetcher)
        _ = try #require(store.slots(module: 0, [0, 1]))

        let spans = store.recordLayerRoutingAndPrefetch(
            group: 0,
            selectedExperts: [0, 1],
            predictedByGroup: [1: [2, 3, 4, 5]]
        )
        try #require(spans.count == 1)
        #expect(spans[0].entries.count == 2)

        let liveStats = store.contiguousPrefetchStats
        #expect(liveStats.routingEventsRecorded == 1)
        #expect(liveStats.coalescedPlansExecuted == 1)
        #expect(liveStats.coalescedIORequests == 1)
        #expect(liveStats.uncoalescedIORequests == 2)
        #expect(liveStats.coalescedIORequests < liveStats.uncoalescedIORequests)
        #expect(liveStats.ioRequestsSaved == 1)

        await store.drainContiguousPrefetcher()
        let actorMetrics = await prefetcher.ioMetrics
        #expect(actorMetrics.routingDecisionsRecorded == 1)
        #expect(actorMetrics.coalescedSpanRequests == 1)
        #expect(actorMetrics.uncoalescedExpertRequests == 4)
        #expect(actorMetrics.coalescedSpanRequests < actorMetrics.uncoalescedExpertRequests)
        #expect(actorMetrics.ioRequestsSaved == 3)
        let recorded = recorder.snapshot
        #expect(recorded.contains { $0.span.entries.count == 4 })

        let layer1Slots = try #require(store.slots(module: 1, [2, 3]))
        #expect(store.stats.prefetchHits == 2)
        try LivePrefetchTestFixtures.assertSlotParity(
            store: store,
            module: 1,
            slots: layer1Slots,
            expected: [fixture.references[1][2], fixture.references[1][3]]
        )
        #expect(store.checkInvariants() == nil)

        await store.shutdownContiguousPrefetcher()
        let closed = await prefetcher.isClosed
        #expect(store.contiguousPrefetcher == nil)
        #expect(closed)
    }

    @Test("Transition-driven lookahead predicts next-layer adjacent experts from live routing history without an explicit router")
    func transitionPlannerLookaheadCoalescesWithoutExplicitRouter() async throws {
        let fixture = try LivePrefetchTestFixtures.makeTwoLayerStore(numExperts: 8, slotsPerLayer: 6)
        defer { try? FileManager.default.removeItem(at: fixture.dir) }
        let store = fixture.store
        #expect(store.configureContiguousPrefetcher(options: ContiguousExpertPrefetcherOptions(ioMode: .madviseAndPread)))
        let prefetcher = try #require(store.contiguousPrefetcher)

        _ = store.recordLayerRoutingAndPrefetch(group: 0, selectedExperts: [0, 1])
        _ = store.recordLayerRoutingAndPrefetch(group: 1, selectedExperts: [2, 3, 4, 5])
        let spans = store.recordLayerRoutingAndPrefetch(group: 0, selectedExperts: [0, 1])
        try #require(spans.count == 1)
        #expect(spans[0].entries.count == 2)

        let liveStats = store.contiguousPrefetchStats
        #expect(liveStats.coalescedIORequests == 1)
        #expect(liveStats.uncoalescedIORequests == 2)
        #expect(liveStats.ioRequestsSaved == 1)

        await store.drainContiguousPrefetcher()
        let actorMetrics = await prefetcher.ioMetrics
        let actorStats = await prefetcher.stats
        #expect(actorStats.predictionsIssued >= 1)
        #expect(actorStats.madviseHintsIssued >= 1)
        #expect(actorMetrics.coalescedSpanRequests < actorMetrics.uncoalescedExpertRequests)
        #expect(actorMetrics.ioRequestsSaved > 0)

        let layer1Slots = try #require(store.slots(module: 1, [2, 3]))
        #expect(store.stats.prefetchHits == 2)
        try LivePrefetchTestFixtures.assertSlotParity(
            store: store,
            module: 1,
            slots: layer1Slots,
            expected: [fixture.references[1][2], fixture.references[1][3]]
        )
        #expect(store.checkInvariants() == nil)
        await store.shutdownContiguousPrefetcher()
    }
}

extension ContiguousExpertPrefetchLiveWiringTests {
    @Test("ExpertStreamingLoader live-wires ContiguousExpertPrefetcher and preserves exact token, logit, and eviction parity vs non-prefetched reads (#228)")
    func streamedMoEDecodeParityMatchesNonPrefetchedReadsAcrossCacheRegimes() async throws {
        let directory = try LivePrefetchTestFixtures.makeQwen3NextFixtureDir()
        defer { try? FileManager.default.removeItem(at: directory) }

        let probeContainer = try #require(try await ExpertStreamingLoader.loadContainer(
            from: directory,
            streaming: ExpertStreaming(cacheBytes: ByteCount(1 << 30)),
            host: LivePrefetchTestFixtures.slotHost,
            tokenizerLoader: ByteTokenizerLoader()
        ))
        let probe: (total: ByteCount, handle: ContiguousPrefetchHandle?) = try await probeContainer.perform { context in
            let store = try #require(ExpertStreamingLoader.store(in: context.model))
            return (store.expertBytes, store.detachContiguousPrefetcher())
        }
        await probe.handle?.shutdown()

        for (index, cache) in [ByteCount(1 << 30), probe.total / 2].enumerated() {
            let plain = try await LivePrefetchTestFixtures.runSingleTokenDecode(
                directory: directory,
                cache: cache,
                prefetch: false
            )
            let prefetched = try await LivePrefetchTestFixtures.runSingleTokenDecode(
                directory: directory,
                cache: cache,
                prefetch: true
            )
            #expect(prefetched.summary.hasPrefetcher)
            #expect(prefetched.summary.tokens == plain.summary.tokens)
            #expect(prefetched.summary.logits == plain.summary.logits)
            #expect(prefetched.summary.stats.prefetched > 0)
            #expect(plain.summary.stats.prefetched == 0)
            #expect(prefetched.summary.liveStats.routingEventsRecorded > 0)
            #expect(prefetched.summary.liveStats.coalescedPlansExecuted > 0)
            #expect((prefetched.actorMetrics?.routingDecisionsRecorded ?? 0) > 0)
            #expect(prefetched.summary.invariants == nil)
            #expect(plain.summary.invariants == nil)
            if index == 1 {
                #expect(prefetched.summary.stats.evictions > 0)
                #expect(plain.summary.stats.evictions > 0)
            }
        }
    }
}

extension ContiguousExpertPrefetchLiveWiringTests {
    @Test("Engine unload closes the retired prefetcher even when the caller is cancelled and retains the container")
    func engineUnloadClosesRetainedPrefetcher() async throws {
        let directory = try LivePrefetchTestFixtures.makeQwen3NextFixtureDir()
        defer { try? FileManager.default.removeItem(at: directory) }
        let container = try #require(try await ExpertStreamingLoader.loadContainer(
            from: directory, streaming: ExpertStreaming(cacheBytes: ByteCount(1 << 30)),
            host: LivePrefetchTestFixtures.slotHost, tokenizerLoader: ByteTokenizerLoader()
        ))
        let engine = MLXInferenceEngine()
        await engine.attach(container)
        let current = await container.perform { ExpertStreamingLoader.store(in: $0.model)?.contiguousPrefetcher }
        let prefetcher = try #require(current)
        try #require(await !prefetcher.isClosed)
        let gate = LivePrefetchBarrierGate()
        let retire = Task {
            await gate.enterAndWaitForRelease()
            await engine.unload()
        }
        await gate.waitUntilArrived()
        retire.cancel()
        await gate.release()
        await retire.value
        #expect(await prefetcher.isClosed)
        withExtendedLifetime(container) {}
    }

    @Test("In-flight epoch invalidation and cancellation-shielded shutdown tear down safely without leaks or post-shutdown mutation")
    func cancellationAndEpochInvalidationTeardownSafety() async throws {
        let fixture = try LivePrefetchTestFixtures.makeTwoLayerStore(numExperts: 8, slotsPerLayer: 6)
        defer { try? FileManager.default.removeItem(at: fixture.dir) }
        let store = fixture.store
        let readGate = LivePrefetchBarrierGate()
        let startShutdownGate = LivePrefetchBarrierGate()
        let configured = store.configureContiguousPrefetcher(
            options: ContiguousExpertPrefetcherOptions(ioMode: .pread),
            beforeReadHook: { _, _ in await readGate.enterAndWaitForRelease() }
        )
        #expect(configured)
        let prefetcher = try #require(store.contiguousPrefetcher)

        _ = store.recordLayerRoutingAndPrefetch(
            group: 0,
            selectedExperts: [0],
            predictedByGroup: [1: [2, 3, 4, 5]]
        )
        await readGate.waitUntilArrived()
        await store.invalidateContiguousPrefetchEpoch(countCompletedAsWasted: true)

        let handle = try #require(store.detachContiguousPrefetcher())
        let cancelledShutdown = Task {
            await startShutdownGate.enterAndWaitForRelease()
            await handle.shutdown()
        }
        await startShutdownGate.waitUntilArrived()
        cancelledShutdown.cancel()
        await startShutdownGate.release()
        await readGate.release()
        await cancelledShutdown.value

        let closed = await prefetcher.isClosed
        #expect(closed)
        #expect(store.contiguousPrefetcher == nil)
        let afterShutdown = store.recordLayerRoutingAndPrefetch(
            group: 0,
            selectedExperts: [0],
            predictedByGroup: [1: [2, 3]]
        )
        #expect(afterShutdown.isEmpty)
        #expect(store.checkInvariants() == nil)
    }

    @Test("Empty and out-of-range routing inputs are dropped safely across ExpertStore and ContiguousExpertPrefetcher")
    func emptyAndOutOfRangeRoutingInputsNeverCrashOrCorruptState() async throws {
        let fixture = try LivePrefetchTestFixtures.makeTwoLayerStore(numExperts: 8, slotsPerLayer: 6)
        defer { try? FileManager.default.removeItem(at: fixture.dir) }
        let store = fixture.store
        #expect(store.configureContiguousPrefetcher(options: ContiguousExpertPrefetcherOptions(ioMode: .madviseWillNeed)))
        let prefetcher = try #require(store.contiguousPrefetcher)

        for invalidGroup in [-1, -99, Int.min, 2, 99, Int.max] {
            let spans = store.recordLayerRoutingAndPrefetch(group: invalidGroup, selectedExperts: [0, 1])
            #expect(spans.isEmpty)
        }
        #expect(store.recordLayerRoutingAndPrefetch(group: 0, selectedExperts: []).isEmpty)
        #expect(store.recordLayerRoutingAndPrefetch(group: 0, selectedExperts: [-5, -1, 8, 999, Int.max]).isEmpty)
        let badPredictions = store.recordLayerRoutingAndPrefetch(
            group: 0,
            selectedExperts: [0],
            predictedByGroup: [-1: [0], 99: [1], 1: [-3, 100, Int.max]]
        )
        #expect(badPredictions.isEmpty)

        for invalidLayer in [-1, Int.min, 2, Int.max] {
            let step = await prefetcher.recordRoutingAndScheduleLookahead(
                layer: invalidLayer,
                selectedExperts: [0, 1],
                predictedByLayer: [1: [2, 3]],
                lookaheadDepth: 0
            )
            #expect(step.spans.isEmpty)
            #expect(step.plan.entries.isEmpty)
        }
        let emptyStep = await prefetcher.recordRoutingAndScheduleLookahead(
            layer: 0,
            selectedExperts: [],
            predictedByLayer: [1: [-2, 999]],
            lookaheadDepth: -3
        )
        #expect(emptyStep.spans.isEmpty)
        #expect(emptyStep.plan.entries.isEmpty)

        await store.drainContiguousPrefetcher()
        #expect(store.contiguousPrefetchStats.emptyOrOutOfRangeDropped >= 8)
        #expect(store.stats.prefetched == 0)
        #expect(store.checkInvariants() == nil)
        await store.shutdownContiguousPrefetcher()
    }
}
