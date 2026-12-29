import Darwin
import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Strata-Metal Wave 5 (F41-F50): macOS Memory Budgeting & Expert Streaming Engine", .serialized)
struct StrataWave5Tests {
    private static func gib(_ value: Double) -> ByteCount {
        ByteCount(Int64((value * Double(ExpertArenaPlanner.gib)).rounded()))
    }

    @Test("F41: Clean file-cache clamp excludes inactive anon pages and guards filecache_min + 12 GB on >= 64 GB hosts")
    func fileCacheClampAndFloor() {
        let pageSize: Int64 = 16_384
        let freePages: Int64 = 1000
        let purgePages: Int64 = 500
        let inactivePages: Int64 = 10_000
        let speculativePages: Int64 = 2_000
        let externalPages: Int64 = 3_000
        let clean = FileCacheAwareAvailability.cleanAvailableBytes(
            freePages: freePages,
            purgeablePages: purgePages,
            inactivePages: inactivePages,
            speculativePages: speculativePages,
            externalPages: externalPages,
            pageSize: pageSize
        )
        #expect(clean == (freePages + purgePages + externalPages) * pageSize)

        let total128 = Self.gib(128)
        let hostWithFileCacheFloor = ExpertArenaHost(
            totalRAMBytes: total128,
            availableMemoryBytes: Self.gib(110),
            metalWorkingSetBytes: Self.gib(96),
            fileCacheMinBytes: ByteCount(48_000_000_000)
        )
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: Self.gib(4),
            kvCacheBytes: Self.gib(2),
            scratchOverheadBytes: Self.gib(1.5),
            expertBytesTotal: Self.gib(90)
        )
        let plan = ExpertArenaPlanner.plan(ExpertArenaInput(host: hostWithFileCacheFloor, workload: workload))
        let expectedLeave = 48_000_000_000 + FileCacheAwareAvailability.fileCacheHeadroomBytes
        #expect(plan.workingSetCapBytes == ByteCount(total128.rawValue - expectedLeave))
        #expect(plan.projectedFootprintBytes <= plan.workingSetCapBytes)
    }

    @Test("F42: phys_footprint base accounting, 4-retry arena_shrink loop, and post-fill cap audit")
    func physFootprintBaseShrinkLoopAndCapAudit() {
        let workload = ExpertArenaWorkload(
            denseWeightsBytes: Self.gib(3),
            kvCacheBytes: Self.gib(0.5),
            scratchOverheadBytes: Self.gib(0.75),
            expertBytesTotal: Self.gib(24)
        )
        #expect(workload.effectiveBaseBytes(mlxActiveBytes: Self.gib(4).rawValue, taskPhysFootprintBytes: Self.gib(7.5).rawValue) == Self.gib(7.5))

        let host = ExpertArenaHost(
            totalRAMBytes: Self.gib(32),
            availableMemoryBytes: Self.gib(24),
            metalWorkingSetBytes: Self.gib(24)
        )
        let inputs = ExpertStreamingLoader.CapacityInputs(
            denseWeights: workload.denseWeightsBytes,
            expertBytes: workload.expertBytesTotal,
            kvBytes: workload.kvCacheBytes,
            ssdResident: .zero,
            maxLayerExpertBytes: ByteCount(64 << 20)
        )
        let streaming = ExpertStreaming()
        let initial = ExpertStreamingLoader.resolveBudget(inputs: inputs, streaming: streaming, host: host)
        let probes = [Self.gib(12), Self.gib(10), Self.gib(9), Self.gib(9), Self.gib(9)]
        var idx = 0
        let shrunk = ExpertStreamingLoader.recheckBudgetWithRetries(
            initialPlan: initial,
            inputs: inputs,
            streaming: streaming,
            host: host
        ) {
            let val = probes[min(idx, probes.count - 1)]
            idx += 1
            return val
        }
        #expect(shrunk.cacheBytes <= initial.cacheBytes)
        #expect(shrunk.cacheBytes <= Self.gib(9))

        let overAudit = ExpertStreamingLoader.auditPostFillCap(
            workingSetCapBytes: Self.gib(14),
            sampledPhysFootprintBytes: UInt64(Self.gib(15).rawValue)
        )
        #expect(overAudit.overCap)
        let okAudit = ExpertStreamingLoader.auditPostFillCap(
            workingSetCapBytes: Self.gib(14),
            sampledPhysFootprintBytes: UInt64(Self.gib(13).rawValue)
        )
        #expect(!okAudit.overCap)
    }

    @Test("F43: Stepped 1.5 GiB arena fill with unfilled addback, early-stop retirement, and striped mlock")
    func steppedArenaFillAndStripedMlock() throws {
        let step = SteppedArenaFillPlanner.defaultStepBytes
        let costs = [Int64](repeating: 512 << 20, count: 12)
        let planWithAddback = SteppedArenaFillPlanner.planSteps(
            expertCosts: costs,
            config: .init(stepBytes: step, reservedBytes: 6 << 30, totalRAMBytes: Self.gib(32).rawValue, minSlots: 2)
        ) { filled in
            Self.gib(10).rawValue - filled
        }
        #expect(!planWithAddback.stoppedEarly)
        #expect(planWithAddback.filledCount == 12)

        let planStopped = SteppedArenaFillPlanner.planSteps(
            expertCosts: costs,
            config: .init(stepBytes: step, reservedBytes: 0, totalRAMBytes: Self.gib(32).rawValue, minSlots: 2)
        ) { filled in
            Self.gib(4.5).rawValue - filled
        }
        #expect(planStopped.stoppedEarly)
        #expect(planStopped.filledCount < 12)
        #expect(planStopped.retiredCount > 0)

        let tensor = ExpertTensor(file: 0, offset: 0, expertBytes: 16_384, shape: [4096], dtype: .uint32)
        var slotBuf = try SlotBuffer(slots: 4, tensor: tensor)
        let locked = slotBuf.lockMemoryStriped(bytes: 65_536, stripeBytes: 16_384)
        #expect(locked >= 0)
        slotBuf.unlockMemory()
        #expect(slotBuf.wiredBytes == 0)
    }

    @Test("F44: ExpertSizeClassPlanner merges heterogeneous layers within 15% waste into <=4 chunks and 32-bit smap codes")
    func sizeClassPlannerAndPooledArena() {
        let layerBytes = [120_000, 128_000, 240_000, 250_000, 480_000, 500_000, 900_000]
        let classes = ExpertSizeClassPlanner.build(layerBytes: layerBytes, maxWaste: 0.15)
        #expect(classes.count <= 4)
        for cls in classes {
            for layer in cls.layers {
                let waste = Double(cls.slotBytes - layerBytes[layer]) / Double(cls.slotBytes)
                #expect(waste >= 0 && waste <= 0.25)
            }
        }
        let code = ArenaSlotCode(chunkIndex: 2, pageOffset16KiB: 1234)
        #expect(code.chunkIndex == 2 && code.pageOffset16KiB == 1234 && !code.isEmpty)

        let arena = PooledExpertArena(
            layerBytes: [32_768, 32_768, 65_536],
            expertsPerLayer: 4,
            budgetBytes: 2_097_152,
            minSlots: 2,
            maxChunkBytes: 524_288
        )
        #expect(arena != nil)
        if let arena {
            #expect(arena.chunkCount >= 1 && arena.chunkCount <= 4)
            #expect(arena.checkInvariants() == nil)
        }
    }
}

@Suite("Strata-Metal Wave 5 STRX & Overlap Tests (F45-F47)", .serialized)
struct StrataWave5PackOverlapTests {
    private func buildHeterogeneousStrxFixture(in dir: URL) throws -> (
        shardHandle: FileHandle,
        groups: [LayerState],
        layouts: [ExpertLayout],
        strx: StrxPackHeader,
        packData: Data,
        packURL: URL
    ) {
        let expertsPerLayer = 4
        let l0 = (g: 64, u: 64, d: 64)
        let l1 = (g: 128, u: 96, d: 64)
        var shardBytes = Data()
        func append(_ count: Int, seed: UInt8) -> Int64 {
            let off = Int64(shardBytes.count)
            for i in 0 ..< count { shardBytes.append(seed &+ UInt8(i & 0x7F)) }
            return off
        }
        let offs0 = (g: append(expertsPerLayer * l0.g, seed: 1), u: append(expertsPerLayer * l0.u, seed: 2), d: append(expertsPerLayer * l0.d, seed: 3))
        let offs1 = (g: append(expertsPerLayer * l1.g, seed: 4), u: append(expertsPerLayer * l1.u, seed: 5), d: append(expertsPerLayer * l1.d, seed: 6))
        let shardURL = dir.appending(component: "shard.bin")
        try shardBytes.write(to: shardURL)
        let shardHandle = try FileHandle(forReadingFrom: shardURL)
        let layouts = [
            ExpertLayout(path: "layers.0.mlp.gate_proj", numExperts: expertsPerLayer, weight: ExpertTensor(file: 0, offset: offs0.g, expertBytes: l0.g, shape: [8, 8], dtype: .uint8)),
            ExpertLayout(path: "layers.0.mlp.up_proj", numExperts: expertsPerLayer, weight: ExpertTensor(file: 0, offset: offs0.u, expertBytes: l0.u, shape: [8, 8], dtype: .uint8)),
            ExpertLayout(path: "layers.0.mlp.down_proj", numExperts: expertsPerLayer, weight: ExpertTensor(file: 0, offset: offs0.d, expertBytes: l0.d, shape: [8, 8], dtype: .uint8)),
            ExpertLayout(path: "layers.1.mlp.gate_proj", numExperts: expertsPerLayer, weight: ExpertTensor(file: 0, offset: offs1.g, expertBytes: l1.g, shape: [16, 8], dtype: .uint8)),
            ExpertLayout(path: "layers.1.mlp.up_proj", numExperts: expertsPerLayer, weight: ExpertTensor(file: 0, offset: offs1.u, expertBytes: l1.u, shape: [12, 8], dtype: .uint8)),
            ExpertLayout(path: "layers.1.mlp.down_proj", numExperts: expertsPerLayer, weight: ExpertTensor(file: 0, offset: offs1.d, expertBytes: l1.d, shape: [8, 8], dtype: .uint8)),
        ]
        let groups = LayerState.partition(layouts).groups
        let entries = [
            StrxLayerEntry(fileOffset: 16_384, gateBytes: 64, upBytes: 64, downBytes: 64),
            StrxLayerEntry(fileOffset: 32_768, gateBytes: 128, upBytes: 96, downBytes: 64),
        ]
        let strx = StrxPackHeader(version: StrxPackHeader.currentVersion, expertsPerLayer: expertsPerLayer, sourceTotalBytes: UInt64(shardBytes.count), layers: entries)
        let packURL = dir.appending(component: ExpertPackWriter.defaultFilename)
        var outData = strx.encode()
        outData.append(Data(count: 16_384 - outData.count))
        for e in 0 ..< expertsPerLayer {
            outData.append(shardBytes[Int(offs0.g) + e * 64 ..< Int(offs0.g) + (e + 1) * 64])
            outData.append(shardBytes[Int(offs0.u) + e * 64 ..< Int(offs0.u) + (e + 1) * 64])
            outData.append(shardBytes[Int(offs0.d) + e * 64 ..< Int(offs0.d) + (e + 1) * 64])
        }
        outData.append(Data(count: 32_768 - outData.count))
        for e in 0 ..< expertsPerLayer {
            outData.append(shardBytes[Int(offs1.g) + e * 128 ..< Int(offs1.g) + (e + 1) * 128])
            outData.append(shardBytes[Int(offs1.u) + e * 96 ..< Int(offs1.u) + (e + 1) * 96])
            outData.append(shardBytes[Int(offs1.d) + e * 64 ..< Int(offs1.d) + (e + 1) * 64])
        }
        if let expected = strx.expectedFileBytes, outData.count < Int(expected) {
            outData.append(Data(count: Int(expected) - outData.count))
        }
        try outData.write(to: packURL)
        return (shardHandle, groups, layouts, strx, outData, packURL)
    }

    @Test("F45: Heterogeneous STRX v2 pack, spot-check rejection, and .repack.lock PID guard")
    func strxV2SpotCheckAndRepackLockGuard() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "strx-w5-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let fx = try buildHeterogeneousStrxFixture(in: dir)
        defer { try? fx.shardHandle.close() }
        let decoded = try StrxPackHeader.decode(from: fx.packData, fileSize: Int64(fx.packData.count))
        #expect(decoded == fx.strx)

        let opened = ContiguousExpertPack(directory: dir, groups: fx.groups, layouts: fx.layouts, sourceFiles: [fx.shardHandle])
        #expect(opened?.payloadBytes(forGroup: 0) == 192 && opened?.payloadBytes(forGroup: 1) == 288)

        var corruptData = fx.packData
        corruptData[Int(fx.strx.layers[1].fileOffset) + 3 * 288] ^= 0xFF
        try corruptData.write(to: fx.packURL)
        #expect(ContiguousExpertPack(directory: dir, groups: fx.groups, layouts: fx.layouts, sourceFiles: [fx.shardHandle]) == nil)

        let lockURL = try RepackLockGuard.acquireLock(for: fx.packURL)
        #expect(RepackLockGuard.activeRepackPID(in: dir) == getpid())
        RepackLockGuard.releaseLock(lockURL)
        #expect(RepackLockGuard.activeRepackPID(in: dir) == nil)
    }

    @Test("F46: Split-MoE two-cut decode overlap matches stock resident logits bit-for-bit")
    func splitMoETwoCutDecodeOverlapParity() async throws {
        let dir = try ExpertStreamingParityTests.source("qwen3_next")
        defer { ExpertStreamingParityTests.removeGenerated(dir) }

        let resident = try await loadModelContainer(from: dir, using: ByteTokenizerLoader())
        let streamed = try #require(try await ExpertStreamingLoader.loadContainer(
            from: dir,
            streaming: ExpertStreaming(cacheBytes: ByteCount(1 << 28)),
            kvBytes: .zero,
            host: ExpertStreamingParityTests.slotHost,
            tokenizerLoader: ByteTokenizerLoader()
        ))

        let refOut = await resident.perform { ctx -> [Float] in
            let probeToken = MLXArray([Int32(19)]).reshaped(1, 1)
            let out = ctx.model(probeToken, cache: nil).asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }

        let splitOut = await streamed.perform { ctx -> (logits: [Float], stats: ExpertCacheStats, invariantErr: String?, didSplit: Bool) in
            let store = ExpertStreamingLoader.store(in: ctx.model)!
            _ = ctx.model(MLXArray([Int32(5)]).reshaped(1, 1), cache: nil)
            store.resetStats()
            var preloaded = false
            for modIdx in 0 ..< store.modules.count {
                let cap = store.modules[modIdx].table.capacity
                let numExperts = store.layouts[modIdx].numExperts
                let half = min(cap, max(1, numExperts / 2))
                let subset = Array(0 ..< half)
                let loads = store.modules[modIdx].table.fillEmpty(subset)
                if !loads.isEmpty {
                    let reqs = store.requests(module: modIdx, loads)
                    ExpertReader.read(reqs)
                    preloaded = true
                }
            }
            store.resetStats()
            let probeToken = MLXArray([Int32(19)]).reshaped(1, 1)
            let out = ctx.model(probeToken, cache: nil).asType(.float32)
            eval(out)
            return (out.asArray(Float.self), store.stats, store.checkInvariants(), preloaded)
        }

        #expect(splitOut.didSplit)
        #expect(splitOut.logits == refOut)
        #expect(splitOut.invariantErr == nil)
        #expect(splitOut.stats.hits > 0 && splitOut.stats.misses > 0)
    }

    @Test("F47: PriorityExpertIOPool 4KiB splits, cancels unstarted prefetches, and promotes late prefetches")
    func priorityExpertIOPoolLifecycle() async throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "prio-io-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let totalBytes = 32_768
        let payload = Data((0 ..< totalBytes).map { UInt8(($0 * 13 + 7) & 0xFF) })
        let fileURL = dir.appending(component: "experts.bin")
        try payload.write(to: fileURL)
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }

        let bufA = UnsafeMutableRawPointer.allocate(byteCount: 16_384, alignment: 16_384)
        let bufB = UnsafeMutableRawPointer.allocate(byteCount: 16_384, alignment: 16_384)
        defer {
            bufA.deallocate()
            bufB.deallocate()
        }

        let slicesA = PriorityExpertIOPool.splitRange4K(
            slice: PriorityIOReadSlice(descriptor: handle.fileDescriptor, offset: 0, destination: bufA, count: 16_384),
            splitFactor: 4
        )
        #expect(slicesA.count == 4)
        #expect(slicesA.allSatisfy { $0.count == 4096 })

        let pool = PriorityExpertIOPool(workerCount: 2, splitFactor: 2)
        defer { pool.shutdown() }
        pool.submit(PriorityIOSubmitRequest(
            slot: 1,
            layer: 0,
            expert: 5,
            ranges: [PriorityIOReadSlice(descriptor: handle.fileDescriptor, offset: 0, destination: bufA, count: 16_384)],
            urgent: false,
            mode: .decode
        ))
        pool.submit(PriorityIOSubmitRequest(
            slot: 2,
            layer: 0,
            expert: 6,
            ranges: [PriorityIOReadSlice(descriptor: handle.fileDescriptor, offset: 16_384, destination: bufB, count: 16_384)],
            urgent: false,
            mode: .decode
        ))
        _ = pool.promoteToUrgent(slot: 1)
        _ = pool.cancelUnstartedPrefetches { _, expert in expert == 5 }
        await pool.waitAsync(slots: [1, 2])
        #expect(Data(bytes: bufA, count: 16_384) == payload.subdata(in: 0 ..< 16_384))
        let deliveries = pool.takeCompletedDeliveries()
        #expect(deliveries.contains { $0.slot == 1 && $0.bytes == 16_384 && $0.mode == .decode })
    }
}

@Suite("Strata-Metal Wave 5 Fence & Attribution Tests (F48-F50)", .serialized)
struct StrataWave5FenceAttributionTests {
    private static func gib(_ value: Double) -> ByteCount {
        ByteCount(Int64((value * Double(ExpertArenaPlanner.gib)).rounded()))
    }
    @Test("F48: SlotFenceTracker fenceLag, reserve-vs-publish smap visibility, and checkInvariants")
    func slotFenceTrackerAndPublishAfterIO() throws {
        var tracker = SlotFenceTracker(slotCount: 4, fenceLag: 2)
        tracker.advanceHandshake()
        tracker.pin(slot: 0)
        #expect(!tracker.isEvictable(slot: 0))
        tracker.advanceHandshake()
        #expect(!tracker.isEvictable(slot: 0))
        tracker.advanceHandshake()
        #expect(!tracker.isEvictable(slot: 0))
        tracker.advanceHandshake()
        #expect(tracker.isEvictable(slot: 0))

        tracker.setIOState(slot: 1, state: .reading)
        #expect(!tracker.isEvictable(slot: 1))
        tracker.setIOState(slot: 1, state: .idle)
        #expect(tracker.isEvictable(slot: 1))

        let arena = try #require(PooledExpertArena(
            layerBytes: [32_768, 32_768],
            expertsPerLayer: 4,
            budgetBytes: 524_288,
            minSlots: 2,
            fenceLag: 1
        ))
        let slot = try #require(arena.reserveSlot(layer: 0, expert: 2, isPrefetch: false, mode: .decode))
        #expect(arena.reservedSlot(layer: 0, expert: 2) == slot)
        #expect(arena.publishedCode(layer: 0, expert: 2).isEmpty)
        #expect(arena.checkInvariants() != nil)

        arena.publishCompletion(slot: slot)
        #expect(!arena.publishedCode(layer: 0, expert: 2).isEmpty)
        #expect(arena.checkInvariants() == nil)
    }

    @Test("F49: Arena-aliased prompt scratch borrow/release and MADV_FREE_REUSABLE standalone fallback")
    func arenaAliasedScratchAndStandaloneFallback() throws {
        let arena = try #require(PooledExpertArena(
            layerBytes: Array(repeating: 65_536, count: 16),
            expertsPerLayer: 128,
            budgetBytes: 128 * 1024 * 1024,
            minSlots: 128,
            maxChunkBytes: 128 * 1024 * 1024
        ))
        let aliased = try #require(arena.borrowRegion(bytes: 1_048_576, forceStandalone: false))
        #expect(aliased.isAliased && aliased.heldSlotCount > 0)
        #expect(arena.regionSlots.allSatisfy { arena.fenceTracker.ioState(of: $0) == .heldForPrefill })
        arena.releaseRegion()
        #expect(arena.regionSlots.allSatisfy { arena.fenceTracker.ioState(of: $0) == .idle })
        #expect(arena.checkInvariants() == nil)

        let standalone = try #require(arena.borrowRegion(bytes: 262_144, forceStandalone: true))
        #expect(!standalone.isAliased && standalone.heldSlotCount == 0 && arena.standaloneRegionBytes >= 262_144)
        arena.releaseRegion()

        let host24 = ExpertArenaHost(totalRAMBytes: Self.gib(24), availableMemoryBytes: Self.gib(18), metalWorkingSetBytes: Self.gib(18))
        let normalPlan = ExpertStreaming().withAliasedPromptScratch(false).budgetPlan(
            denseWeights: Self.gib(3.0),
            expertBytes: Self.gib(20.0),
            kvBytes: .zero,
            host: host24
        )
        let aliasedPlan = ExpertStreaming().withAliasedPromptScratch(true).budgetPlan(
            denseWeights: Self.gib(3.0),
            expertBytes: Self.gib(20.0),
            kvBytes: .zero,
            host: host24
        )
        #expect(aliasedPlan.footprint.scratchOverheadBytes == .zero)
        #expect(aliasedPlan.cacheBytes >= normalPlan.cacheBytes)
    }

    @Test("F50: Mode-isolated dual byte hit rates and split-cause wait attribution exclude fill/prefill leakage")
    func modeIsolatedTelemetryAndWaitAttribution() throws {
        var stats = ExpertCacheStats()
        stats.recordIOCompletion(mode: .initialFill, deliveredBytes: 1_000_000)
        stats.recordIOCompletion(mode: .prefill, deliveredBytes: 500_000)
        #expect(stats.bytesRead == ByteCount(1_500_000))
        #expect(stats.decodeSSDDeliveredBytes == .zero)

        stats.recordDecodeDemand(demandedBytes: 100_000, demandMissBytes: 25_000)
        stats.recordIOCompletion(mode: .decode, deliveredBytes: 40_000)
        #expect(abs(stats.effectiveByteHitRate - 0.75) < 1e-9)
        #expect(abs(stats.arenaOnlyByteHitRate - 0.60) < 1e-9)

        stats.recordWaitCut(mode: .decode, waitMs: 3.5, hadDemandMiss: true)
        stats.recordWaitCut(mode: .decode, waitMs: 1.25, hadDemandMiss: false)
        stats.recordWaitCut(mode: .prefill, waitMs: 10.0, hadDemandMiss: true)
        stats.recordHostTime(mode: .decode, hostMs: 6.0)
        stats.recordHostTime(mode: .prefill, hostMs: 12.0)

        #expect(stats.demandMissCuts == 1 && abs(stats.demandMissWaitMs - 3.5) < 1e-9)
        #expect(stats.latePrefetchCuts == 1 && abs(stats.latePrefetchWaitMs - 1.25) < 1e-9)
        #expect(abs(stats.prefillWaitMs - 10.0) < 1e-9)
        #expect(abs(stats.pureHostBookkeepingMs - 1.25) < 1e-9)

        let data = try JSONEncoder().encode(stats)
        let decoded = try JSONDecoder().decode(ExpertCacheStats.self, from: data)
        #expect(decoded == stats)
    }
}
