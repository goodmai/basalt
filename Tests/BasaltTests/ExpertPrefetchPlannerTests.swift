import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

private actor PrefetchBarrierGate {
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

@Suite("ExpertPrefetchPlannerCore predictive transition ranking, hot-cache deduplication, budget protection, and telemetry (#1777)")
struct ExpertPrefetchPlannerCoreTests {
    private static let page = Int64(ExpertPrefetchByteRange.pageAlignment)

    private static func makePlanner(
        layers: Int = 4,
        experts: Int = 16,
        topK: Int = 4,
        budget: ExpertPrefetchBudget? = nil
    ) -> ExpertPrefetchPlannerCore {
        let effectiveBudget = budget ?? ExpertPrefetchBudget(
            maxSlots: 4,
            maxBytes: ByteCount(4 * page),
            cacheSlotCapacity: 8,
            protectCurrentLayerSlots: true
        )
        return ExpertPrefetchPlannerCore(
            config: ExpertPrefetchConfig(
                layerCount: layers,
                expertsPerLayer: experts,
                defaultTopK: topK,
                defaultExpertBytes: ByteCount(page),
                budget: effectiveBudget
            )
        )
    }

    @Test("Deterministic co-activation transition frequencies rank top-K next-layer experts with lowest-ID tie-break")
    func deterministicTransitionPredictionAndTieBreaking() {
        var planner = Self.makePlanner(layers: 4, experts: 16, topK: 3)
        for _ in 0 ..< 5 { planner.observeTransition(fromLayer: 0, sourceExperts: [2], nextLayerExperts: [9]) }
        for _ in 0 ..< 3 { planner.observeTransition(fromLayer: 0, sourceExperts: [2], nextLayerExperts: [4, 1]) }
        planner.observeTransition(fromLayer: 0, sourceExperts: [2], nextLayerExperts: [7])

        let predicted = planner.predictNextLayerCandidates(fromLayer: 0, activeExperts: [2], topK: 3)
        #expect(predicted.map(\.key) == [
            ExpertKey(layer: 1, expert: 9),
            ExpertKey(layer: 1, expert: 1),
            ExpertKey(layer: 1, expert: 4),
        ])
        #expect(predicted.map(\.score) == [5, 3, 3])
        #expect(planner.transitionFrequency(fromLayer: 0, source: 2, target: 9) == 5)
    }

    @Test("Per-layer InlineArray transition ring enforces fixed capacity under heavy distinct-pair churn while keeping hot pairs")
    func boundedTransitionRingNeverGrowsPastCapacity() {
        var planner = Self.makePlanner(layers: 3, experts: 128, topK: 2)
        for _ in 0 ..< 20 { planner.observeTransition(fromLayer: 0, sourceExperts: [0], nextLayerExperts: [42]) }
        for step in 0 ..< 300 {
            planner.observeTransition(fromLayer: 0, sourceExperts: [(step % 32) + 1], nextLayerExperts: [(step * 7 + 3) % 120])
        }
        #expect(planner.transitionCount(forLayer: 0) == ExpertTransitionRing.capacity)
        #expect(planner.transitionFrequency(fromLayer: 0, source: 0, target: 42) == 20)
        #expect(planner.predictNextLayerCandidates(fromLayer: 0, activeExperts: [0], topK: 1).first?.key == ExpertKey(layer: 1, expert: 42))
    }

    @Test("Out-of-bounds layers and negative or duplicate expert IDs are safely ignored without corruption")
    func invalidLayersAndDuplicateExpertsAreSafelyFiltered() {
        var planner = Self.makePlanner(layers: 2, experts: 8, topK: 2)
        planner.observeTransition(fromLayer: -1, sourceExperts: [0], nextLayerExperts: [1])
        planner.observeTransition(fromLayer: 1, sourceExperts: [0], nextLayerExperts: [1])
        planner.observeTransition(fromLayer: 99, sourceExperts: [0], nextLayerExperts: [1])
        planner.observeTransition(fromLayer: 0, sourceExperts: [-3, 2, 2, 99], nextLayerExperts: [-1, 5, 5, 8])
        #expect(planner.transitionCount(forLayer: 0) == 1)
        #expect(planner.transitionFrequency(fromLayer: 0, source: 2, target: 5) == 1)
        #expect(planner.planNextLayerPrefetch(ExpertPrefetchRequest(fromLayer: 1, activeExperts: [0])).entries.isEmpty)
    }

    @Test("Hot LRU cache deduplication skips already-resident experts and tracks bytesSavedByHotCache")
    func hotCacheDeduplicationFiltersResidentExperts() {
        var planner = Self.makePlanner(
            layers: 4,
            experts: 16,
            topK: 3,
            budget: ExpertPrefetchBudget(maxSlots: 3, maxBytes: ByteCount(4 * Self.page), cacheSlotCapacity: 8)
        )
        for _ in 0 ..< 4 { planner.observeTransition(fromLayer: 0, sourceExperts: [1], nextLayerExperts: [3]) }
        for _ in 0 ..< 3 { planner.observeTransition(fromLayer: 0, sourceExperts: [1], nextLayerExperts: [5]) }
        for _ in 0 ..< 2 { planner.observeTransition(fromLayer: 0, sourceExperts: [1], nextLayerExperts: [7]) }

        let hotResident: Set<ExpertKey> = [ExpertKey(layer: 1, expert: 3), ExpertKey(layer: 1, expert: 7)]
        let plan = planner.planNextLayerPrefetch(
            ExpertPrefetchRequest(fromLayer: 0, activeExperts: [1], residentHotExperts: hotResident)
        )
        #expect(plan.entries.map(\.key) == [ExpertKey(layer: 1, expert: 5)])
        #expect(plan.deduplicatedHotCount == 2)
        #expect(plan.totalBytes == ByteCount(Self.page))
        #expect(planner.stats.deduplicatedHotSkips == 2)
        #expect(planner.stats.bytesSavedByHotCache == ByteCount(2 * Self.page))
    }
}

extension ExpertPrefetchPlannerCoreTests {
    @Test("Strict slot and byte budgets never evict active current-layer experts")
    func budgetAndActiveCurrentLayerProtection() {
        var tight = Self.makePlanner(
            budget: ExpertPrefetchBudget(maxSlots: 4, maxBytes: ByteCount(8 * Self.page), cacheSlotCapacity: 2)
        )
        for target in [4, 5, 6] { tight.observeTransition(fromLayer: 0, sourceExperts: [0, 1], nextLayerExperts: [target]) }
        let blocked = tight.planNextLayerPrefetch(ExpertPrefetchRequest(fromLayer: 0, activeExperts: [0, 1]))
        #expect(blocked.entries.isEmpty)
        #expect(blocked.protectedSlotCount == 2)
        #expect(blocked.budgetCappedCount == 3)

        var partial = Self.makePlanner(
            budget: ExpertPrefetchBudget(maxSlots: 4, maxBytes: ByteCount(2 * Self.page), cacheSlotCapacity: 4)
        )
        for _ in 0 ..< 5 { partial.observeTransition(fromLayer: 0, sourceExperts: [0, 1], nextLayerExperts: [4]) }
        for _ in 0 ..< 4 { partial.observeTransition(fromLayer: 0, sourceExperts: [0, 1], nextLayerExperts: [5]) }
        for _ in 0 ..< 3 { partial.observeTransition(fromLayer: 0, sourceExperts: [0, 1], nextLayerExperts: [6]) }
        let capped = partial.planNextLayerPrefetch(
            ExpertPrefetchRequest(fromLayer: 0, activeExperts: [0, 1], activeProtectedExperts: [ExpertKey(layer: 1, expert: 9)])
        )
        #expect(capped.entries.map(\.key) == [ExpertKey(layer: 1, expert: 4)])
        #expect(capped.protectedSlotCount == 3)
        #expect(capped.budgetCappedCount == 2)

        var zeroByte = Self.makePlanner(budget: ExpertPrefetchBudget(maxSlots: 4, maxBytes: .zero, cacheSlotCapacity: 16))
        zeroByte.observeTransition(fromLayer: 0, sourceExperts: [0], nextLayerExperts: [2])
        let zeroPlan = zeroByte.planNextLayerPrefetch(ExpertPrefetchRequest(fromLayer: 0, activeExperts: [0]))
        #expect(zeroPlan.entries.isEmpty)
        #expect(zeroPlan.budgetCappedCount == 1)
    }

    @Test("Telemetry computes exact hitRate, wastedPrefetchRate, prefetchPrecision, bytesRead, and stale-epoch drops")
    func telemetryAccountingAndStaleEpochRejection() {
        var planner = Self.makePlanner(
            topK: 3,
            budget: ExpertPrefetchBudget(maxSlots: 3, maxBytes: ByteCount(4 * Self.page), cacheSlotCapacity: 8)
        )
        for _ in 0 ..< 4 { planner.observeTransition(fromLayer: 0, sourceExperts: [0], nextLayerExperts: [2]) }
        for _ in 0 ..< 3 { planner.observeTransition(fromLayer: 0, sourceExperts: [0], nextLayerExperts: [3]) }

        let plan1 = planner.planNextLayerPrefetch(ExpertPrefetchRequest(fromLayer: 0, activeExperts: [0]))
        let plan2 = planner.planNextLayerPrefetch(ExpertPrefetchRequest(fromLayer: 0, activeExperts: [0]))
        #expect(plan2.epoch == plan1.epoch + 1)

        let staleAccepted = planner.recordPrefetchCompletion(
            epoch: plan1.epoch,
            completed: [ExpertPrefetchCompletionItem(key: ExpertKey(layer: 1, expert: 2), bytesRead: ByteCount(Self.page))]
        )
        #expect(!staleAccepted)
        #expect(planner.stats.staleEpochDrops == 1)
        #expect(planner.stats.bytesRead == ByteCount(Self.page))
        #expect(planner.stats.bytesWasted == ByteCount(Self.page))

        let currentAccepted = planner.recordPrefetchCompletion(
            epoch: plan2.epoch,
            completed: [
                ExpertPrefetchCompletionItem(key: ExpertKey(layer: 1, expert: 2), bytesRead: ByteCount(Self.page)),
                ExpertPrefetchCompletionItem(key: ExpertKey(layer: 1, expert: 3), bytesRead: ByteCount(Self.page)),
            ]
        )
        #expect(currentAccepted)
        let resolution = planner.observeLayerRouting(layer: 1, routedExperts: [2, 9], residentHotExperts: [])
        #expect(resolution.hits == [ExpertKey(layer: 1, expert: 2)])
        #expect(resolution.wasted == [ExpertKey(layer: 1, expert: 3)])
        #expect(resolution.misses == [ExpertKey(layer: 1, expert: 9)])
        #expect(abs(planner.stats.hitRate - 0.5) < 1e-9)
        #expect(abs(planner.stats.wastedPrefetchRate - 0.5) < 1e-9)
        #expect(abs(planner.stats.prefetchPrecision - 0.5) < 1e-9)
        #expect(planner.stats.bytesRead == ByteCount(3 * Self.page))
        #expect(planner.stats.bytesWasted == ByteCount(2 * Self.page))
        #expect(abs(planner.stats.wastedByteRate - (2.0 / 3.0)) < 1e-9)
    }

    @Test("16 KiB byte-range alignment, pack header range helpers, and contiguous span coalescing")
    func alignmentPackHelpersAndContiguousSpanCoalescing() throws {
        let p = ExpertPrefetchByteRange.pageAlignment
        let r0 = try #require(ExpertPrefetchByteRange.aligned(key: ExpertKey(layer: 1, expert: 0), offset: p, length: p))
        let r1 = try #require(ExpertPrefetchByteRange.aligned(key: ExpertKey(layer: 1, expert: 1), offset: 2 * p, length: 4096))
        let r2 = try #require(ExpertPrefetchByteRange.aligned(key: ExpertKey(layer: 1, expert: 2), offset: 5 * p, length: p))

        #expect(r0.isPageAligned && r1.isPageAligned && r2.isPageAligned)
        #expect(r1.alignedOffset == 2 * p && r1.alignedLength == p)
        #expect(ExpertPrefetchByteRange.aligned(key: ExpertKey(layer: 1, expert: 0), offset: 0, length: 0) == nil)
        #expect(ExpertPrefetchByteRange.aligned(key: ExpertKey(layer: 1, expert: 0), offset: UInt64.max - 8, length: 64) == nil)

        let fields = [FixedRecordFieldDescriptor(kind: .gateWeight, byteOffset: 0, byteCount: Int(p))]
        let layout = try #require(FixedRecordExpertPackHeader.RecordLayout.aligned(fields: fields, alignment: Int(p)))
        let fixedHeader = FixedRecordExpertPackHeader(
            geometry: FixedRecordExpertPackHeader.Geometry(layerCount: 2, expertsPerLayer: 4),
            layout: layout,
            quantization: FixedRecordExpertPackHeader.QuantizationSpec(bits: 4, groupSize: 64)
        )
        let fixedRange = try #require(ExpertPrefetchByteRange.fromFixedRecord(header: fixedHeader, layer: 1, expert: 2))
        #expect(fixedRange.isPageAligned && fixedRange.offset == UInt64(fixedHeader.headerBytes + 6 * Int(p)))

        let strx = StrxPackHeader(
            expertsPerLayer: 4,
            sourceTotalBytes: 8 * p,
            layers: [StrxLayerEntry(fileOffset: p, gateBytes: p, upBytes: 0, downBytes: 0)]
        )
        let strxRange = try #require(ExpertPrefetchByteRange.fromStrx(header: strx, layer: 0, expert: 3))
        #expect(strxRange.isPageAligned && strxRange.offset == 4 * p && strxRange.length == p)

        let entries = [
            ExpertPrefetchPlanEntry(key: r2.key, score: 1, byteRange: r2, estimatedBytes: ByteCount(Int64(r2.alignedLength))),
            ExpertPrefetchPlanEntry(key: r0.key, score: 3, byteRange: r0, estimatedBytes: ByteCount(Int64(r0.alignedLength))),
            ExpertPrefetchPlanEntry(key: r1.key, score: 2, byteRange: r1, estimatedBytes: ByteCount(Int64(r1.alignedLength))),
        ]
        let spans = ExpertPrefetchPlannerCore.coalesceContiguousSpans(entries, maxSpanBytes: 4 * p)
        try #require(spans.count == 2)
        #expect(spans[0].alignedOffset == p && spans[0].alignedLength == 2 * p)
        #expect(spans[0].entries.map(\.key) == [r0.key, r1.key])
        #expect(spans[1].alignedOffset == 5 * p && spans[1].alignedLength == p)
    }
}

@Suite("ContiguousExpertPrefetcher actor real-file byte-range pread, madvise, epoch cancellation, and shutdown (#1777)")
struct ContiguousExpertPrefetcherTests {
    private static let page = Int(ExpertPrefetchByteRange.pageAlignment)

    private static func makeTempPackFile(pages: Int) throws -> (dir: URL, file: URL, expectedPages: [[UInt8]]) {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "contiguous-expert-prefetch-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let file = dir.appending(component: "experts.bslt")
        var payload = Data()
        payload.reserveCapacity(pages * page)
        var expected: [[UInt8]] = []
        expected.reserveCapacity(pages)
        for idx in 0 ..< pages {
            let fill = UInt8((idx * 37 + 11) & 0xFF)
            var chunk = [UInt8](repeating: fill, count: page)
            chunk[0] = UInt8(idx & 0xFF)
            chunk[page - 1] = UInt8((idx ^ 0xA5) & 0xFF)
            expected.append(chunk)
            payload.append(contentsOf: chunk)
        }
        try payload.write(to: file)
        return (dir, file, expected)
    }

    private static func makeConfig(maxSlots: Int = 4, maxBytesPages: Int = 4, cacheCapacity: Int = 8) -> ExpertPrefetchConfig {
        ExpertPrefetchConfig(
            layerCount: 4,
            expertsPerLayer: 8,
            defaultTopK: 4,
            defaultExpertBytes: ByteCount(Int64(page)),
            budget: ExpertPrefetchBudget(
                maxSlots: maxSlots,
                maxBytes: ByteCount(Int64(maxBytesPages * page)),
                cacheSlotCapacity: cacheCapacity,
                protectCurrentLayerSlots: true
            )
        )
    }

    @Test("Real temporary-file madviseAndPread prefetches contiguous 16 KiB-aligned ranges byte-for-byte")
    func realFileContiguousPreadAndMadviseVerification() async throws {
        let (dir, file, expectedPages) = try Self.makeTempPackFile(pages: 8)
        defer { try? FileManager.default.removeItem(at: dir) }

        let p = ExpertPrefetchByteRange.pageAlignment
        let (k1, k2, k5) = (ExpertKey(layer: 1, expert: 1), ExpertKey(layer: 1, expert: 2), ExpertKey(layer: 1, expert: 5))
        let ranges: [ExpertKey: ExpertPrefetchByteRange] = [
            k1: try #require(ExpertPrefetchByteRange.aligned(key: k1, offset: 1 * p, length: p)),
            k2: try #require(ExpertPrefetchByteRange.aligned(key: k2, offset: 2 * p, length: p)),
            k5: try #require(ExpertPrefetchByteRange.aligned(key: k5, offset: 5 * p, length: 4096)),
        ]
        let prefetcher = try ContiguousExpertPrefetcher(
            fileURL: file,
            config: Self.makeConfig(maxSlots: 3, maxBytesPages: 4),
            ranges: ranges,
            options: ContiguousExpertPrefetcherOptions(ioMode: .madviseAndPread)
        )
        for _ in 0 ..< 4 { await prefetcher.observeTransition(fromLayer: 0, sourceExperts: [0], nextLayerExperts: [1, 2]) }
        await prefetcher.observeTransition(fromLayer: 0, sourceExperts: [0], nextLayerExperts: [5])

        let plan = await prefetcher.scheduleNextLayerPrefetch(ExpertPrefetchRequest(fromLayer: 0, activeExperts: [0]))
        #expect(plan.entries.count == 3)
        await prefetcher.drainInFlight()

        let preStats = await prefetcher.stats
        #expect(preStats.madviseHintsIssued == 2)
        #expect(preStats.prefetchesCompleted == 3)
        #expect(preStats.bytesRead == ByteCount(Int64(3 * Self.page)))

        let resolution = await prefetcher.observeLayerRouting(layer: 1, routedExperts: [1, 5])
        #expect(resolution.hits == [k1, k5])
        #expect(resolution.wasted == [k2])
        #expect(resolution.misses.isEmpty)

        let bytes1 = try #require(await prefetcher.takePrefetchedBytes(for: k1))
        let bytes5 = try #require(await prefetcher.takePrefetchedBytes(for: k5))
        #expect(bytes1 == expectedPages[1])
        #expect(bytes5 == Array(expectedPages[5].prefix(4096)))
        #expect(await prefetcher.takePrefetchedBytes(for: k2) == nil)

        let finalStats = await prefetcher.stats
        #expect(abs(finalStats.hitRate - 1.0) < 1e-9)
        #expect(abs(finalStats.wastedPrefetchRate - (1.0 / 3.0)) < 1e-9)

        await prefetcher.shutdown()
        #expect(await prefetcher.isClosed)
    }
}

extension ContiguousExpertPrefetcherTests {
    @Test("Superseded in-flight prefetch epoch is deterministically cancelled without polluting newer epoch staged bytes")
    func staleEpochCancellationSafetyWithDeterministicGate() async throws {
        let (dir, file, expectedPages) = try Self.makeTempPackFile(pages: 6)
        defer { try? FileManager.default.removeItem(at: dir) }

        let p = ExpertPrefetchByteRange.pageAlignment
        let (k1, k3) = (ExpertKey(layer: 1, expert: 1), ExpertKey(layer: 1, expert: 3))
        let ranges: [ExpertKey: ExpertPrefetchByteRange] = [
            k1: try #require(ExpertPrefetchByteRange.aligned(key: k1, offset: 1 * p, length: p)),
            k3: try #require(ExpertPrefetchByteRange.aligned(key: k3, offset: 3 * p, length: p)),
        ]
        let gate = PrefetchBarrierGate()
        let prefetcher = try ContiguousExpertPrefetcher(
            fileURL: file,
            config: Self.makeConfig(maxSlots: 2, maxBytesPages: 2),
            ranges: ranges,
            options: ContiguousExpertPrefetcherOptions(ioMode: .pread),
            beforeReadHook: { epoch, _ in
                if epoch == 1 { await gate.enterAndWaitForRelease() }
            }
        )
        await prefetcher.observeTransition(fromLayer: 0, sourceExperts: [0], nextLayerExperts: [1])
        await prefetcher.observeTransition(fromLayer: 0, sourceExperts: [2], nextLayerExperts: [3])

        let plan1 = await prefetcher.scheduleNextLayerPrefetch(ExpertPrefetchRequest(fromLayer: 0, activeExperts: [0]))
        #expect(plan1.epoch == 1)
        await gate.waitUntilArrived()

        let plan2 = await prefetcher.scheduleNextLayerPrefetch(ExpertPrefetchRequest(fromLayer: 0, activeExperts: [2]))
        #expect(plan2.epoch == 2)
        await gate.release()
        await prefetcher.drainInFlight()

        #expect(await prefetcher.stagedKeys == [k3])
        #expect(await prefetcher.takePrefetchedBytes(for: k1) == nil)
        let bytes3 = try #require(await prefetcher.takePrefetchedBytes(for: k3))
        #expect(bytes3 == expectedPages[3])
        let stats = await prefetcher.stats
        #expect(stats.cancelledDrops == 1)
        #expect(stats.prefetchesCompleted == 1)
        #expect(stats.bytesRead == ByteCount(Int64(Self.page)))
        await prefetcher.shutdown()
    }

    @Test("madviseWillNeed mode warms mapped pages without user-space pread copies and resolves routing hits")
    func madviseOnlyModeIssuesKernelHintsWithoutPread() async throws {
        let (dir, file, _) = try Self.makeTempPackFile(pages: 4)
        defer { try? FileManager.default.removeItem(at: dir) }

        let p = ExpertPrefetchByteRange.pageAlignment
        let k2 = ExpertKey(layer: 1, expert: 2)
        let prefetcher = try ContiguousExpertPrefetcher(
            fileURL: file,
            config: Self.makeConfig(maxSlots: 2, maxBytesPages: 2),
            ranges: [k2: try #require(ExpertPrefetchByteRange.aligned(key: k2, offset: 2 * p, length: p))],
            options: ContiguousExpertPrefetcherOptions(ioMode: .madviseWillNeed)
        )
        await prefetcher.observeTransition(fromLayer: 0, sourceExperts: [0], nextLayerExperts: [2])
        let plan = await prefetcher.scheduleNextLayerPrefetch(ExpertPrefetchRequest(fromLayer: 0, activeExperts: [0]))
        #expect(plan.entries.map(\.key) == [k2])
        let stats = await prefetcher.stats
        #expect(stats.madviseHintsIssued == 1 && stats.prefetchesCompleted == 1 && stats.bytesRead == .zero)
        #expect(await prefetcher.observeLayerRouting(layer: 1, routedExperts: [2]).hits == [k2])
        await prefetcher.shutdown()
    }

    @Test("Consuming shutdown completes under cancelled caller task and rejects post-shutdown scheduling")
    func cancellationShieldedShutdownDrainsAndClosesCleanly() async throws {
        let (dir, file, _) = try Self.makeTempPackFile(pages: 4)
        defer { try? FileManager.default.removeItem(at: dir) }

        let p = ExpertPrefetchByteRange.pageAlignment
        let k1 = ExpertKey(layer: 1, expert: 1)
        let readGate = PrefetchBarrierGate()
        let startShutdownGate = PrefetchBarrierGate()
        let prefetcher = try ContiguousExpertPrefetcher(
            fileURL: file,
            config: Self.makeConfig(maxSlots: 2, maxBytesPages: 2),
            ranges: [k1: try #require(ExpertPrefetchByteRange.aligned(key: k1, offset: p, length: p))],
            options: ContiguousExpertPrefetcherOptions(ioMode: .pread),
            beforeReadHook: { _, _ in await readGate.enterAndWaitForRelease() }
        )
        await prefetcher.observeTransition(fromLayer: 0, sourceExperts: [0], nextLayerExperts: [1])
        _ = await prefetcher.scheduleNextLayerPrefetch(ExpertPrefetchRequest(fromLayer: 0, activeExperts: [0]))
        await readGate.waitUntilArrived()

        let cancelledShutdown = Task {
            await startShutdownGate.enterAndWaitForRelease()
            await prefetcher.shutdown()
        }
        await startShutdownGate.waitUntilArrived()
        cancelledShutdown.cancel()
        await startShutdownGate.release()
        await readGate.release()
        await cancelledShutdown.value

        #expect(await prefetcher.isClosed)
        #expect(await prefetcher.scheduleNextLayerPrefetch(ExpertPrefetchRequest(fromLayer: 0, activeExperts: [0])).entries.isEmpty)
    }

    @Test("ContiguousExpertPrefetcher rejects symlinks and directories at file admission")
    func rejectsSymlinksAndDirectoriesAtOpen() throws {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "contiguous-expert-reject-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let realFile = dir.appending(component: "real.bslt")
        try Data(repeating: 1, count: Self.page).write(to: realFile)
        let linkFile = dir.appending(component: "link.bslt")
        try FileManager.default.createSymbolicLink(at: linkFile, withDestinationURL: realFile)

        #expect(throws: BasaltError.self) {
            _ = try ContiguousExpertPrefetcher(fileURL: linkFile, config: Self.makeConfig())
        }
        #expect(throws: BasaltError.self) {
            _ = try ContiguousExpertPrefetcher(fileURL: dir, config: Self.makeConfig())
        }
    }
}

extension ExpertPrefetchPlannerCoreTests {
    @Test("An invalid last layer cannot advance the layer index", arguments: [Int.max, Int.min, -1, 1, 2])
    func outOfRangeTransition(from: Int) {
        var planner = Self.makePlanner(layers: 2)
        planner.observeTransition(fromLayer: from, sourceExperts: [0], nextLayerExperts: [1])
        let plan = planner.planNextLayerPrefetch(.init(fromLayer: from, activeExperts: [0]))
        #expect(plan.entries.isEmpty)
        #expect(plan.targetLayer == (from == .max ? Int.max : from + 1))
        #expect(planner.transitionCount(forLayer: 0) == 0)
    }

    @Test("Prefetch files reject invalid counts and byte ranges at decode time")
    func validatedPrefetchInputs() throws {
        let config = Self.makePlanner().config
        let key = ExpertKey(layer: 1, expert: 1)
        let range = try #require(ExpertPrefetchByteRange.aligned(key: key, offset: 1, length: 32, alignment: 16))
        try Self.verifyRoundTrip(config, invalid: [
            ("layerCount", -1), ("layerCount", ExpertPrefetchConfig.maxSupportedLayers + 1),
            ("expertsPerLayer", -1), ("defaultTopK", -1)
        ])
        try Self.verifyRoundTrip(config.budget, invalid: [("maxSlots", -1), ("cacheSlotCapacity", -1)])
        try Self.verifyRoundTrip(range, invalid: [
            ("alignedOffset", UInt64.max - UInt64(Self.page) + 1), ("alignedLength", UInt64.max),
            ("offset", UInt64.max), ("length", UInt64.max), ("length", 0), ("alignedLength", 32)
        ])
    }

    private static func verifyRoundTrip<T: Codable & Equatable>(_ value: T, invalid: [(String, Any)]) throws {
        let data = try JSONEncoder().encode(value)
        let decoder = JSONDecoder()
        #expect(try decoder.decode(T.self, from: data) == value)
        let original = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        for (key, field) in invalid {
            var json = original
            json[key] = field
            let changed = try JSONSerialization.data(withJSONObject: json)
            #expect(throws: DecodingError.self) {
                try decoder.decode(T.self, from: changed)
            }
        }
    }

    @Test("Coalescing caps every span and rejects payloads for a different expert")
    func boundedSingletonAndExpertIdentity() throws {
        let key = ExpertKey(layer: 1, expert: 1)
        let other = ExpertKey(layer: 1, expert: 2)
        let page = UInt64(Self.page)
        let wide = try #require(ExpertPrefetchByteRange.aligned(key: key, offset: 1, length: page))
        let legal = try #require(ExpertPrefetchByteRange.aligned(key: other, offset: 3 * page, length: 1))
        let entries = [
            ExpertPrefetchPlanEntry(key: key, score: 2, byteRange: wide, estimatedBytes: ByteCount(2 * Self.page)),
            ExpertPrefetchPlanEntry(key: key, score: 2, byteRange: legal, estimatedBytes: ByteCount(Self.page)),
            ExpertPrefetchPlanEntry(key: other, score: 1, byteRange: legal, estimatedBytes: ByteCount(Self.page)),
        ]
        let spans = ExpertPrefetchPlannerCore.coalesceContiguousSpans(entries, maxSpanBytes: page)
        try #require(spans.count == 1)
        #expect(spans[0].alignedLength == page)
        #expect(spans[0].entries.map(\.key) == [other])
        #expect(ExpertPrefetchPlannerCore.coalesceContiguousSpans(entries, maxSpanBytes: 1).isEmpty)
        var planner = Self.makePlanner()
        planner.observeTransition(fromLayer: 0, sourceExperts: [0], nextLayerExperts: [1, 2])
        let request = ExpertPrefetchRequest(fromLayer: 0, activeExperts: [0], byteRanges: [key: legal, other: legal])
        #expect(planner.planNextLayerPrefetch(request).entries.map(\.key) == [other])
    }
}

extension ContiguousExpertPrefetcherTests {
    @Test("Changing an expert range discards staged and in-flight reads from the old offset")
    func registeringNewLocation() async throws {
        let (dir, file, pages) = try Self.makeTempPackFile(pages: 2)
        defer { try? FileManager.default.removeItem(at: dir) }
        let page = ExpertPrefetchByteRange.pageAlignment
        let key = ExpertKey(layer: 1, expert: 1)
        let first = try #require(ExpertPrefetchByteRange.aligned(key: key, offset: 0, length: page))
        let second = try #require(ExpertPrefetchByteRange.aligned(key: key, offset: page, length: page))
        let gate = PrefetchBarrierGate()
        let prefetcher = try ContiguousExpertPrefetcher(
            fileURL: file, config: Self.makeConfig(), ranges: [key: first],
            options: ContiguousExpertPrefetcherOptions(ioMode: .pread),
            beforeReadHook: { _, _ in await gate.enterAndWaitForRelease() }
        )
        defer {
            await gate.release()
            await prefetcher.shutdown()
        }
        let request = ExpertPrefetchRequest(fromLayer: 0, activeExperts: [0])
        await prefetcher.observeTransition(fromLayer: 0, sourceExperts: [0], nextLayerExperts: [1])
        let plan = await prefetcher.scheduleNextLayerPrefetch(request)
        try #require(plan.entries.map(\.key) == [key])
        await gate.waitUntilArrived()
        await prefetcher.registerRange(second)
        await gate.release()
        await prefetcher.drainInFlight()
        #expect(await prefetcher.takePrefetchedBytes(for: key) == nil)

        _ = await prefetcher.scheduleNextLayerPrefetch(request)
        await prefetcher.drainInFlight()
        await prefetcher.registerRanges([second])
        #expect(await prefetcher.takePrefetchedBytes(for: key) == pages[1])
        _ = await prefetcher.observeLayerRouting(layer: 1, routedExperts: [1])
        _ = await prefetcher.scheduleNextLayerPrefetch(request)
        await prefetcher.drainInFlight()
        try #require(await prefetcher.stagedKeys == [key])
        await prefetcher.registerRanges([first])
        #expect(await prefetcher.takePrefetchedBytes(for: key) == nil)
        _ = await prefetcher.scheduleNextLayerPrefetch(request)
        await prefetcher.drainInFlight()
        #expect(await prefetcher.takePrefetchedBytes(for: key) == pages[0])
    }
}
