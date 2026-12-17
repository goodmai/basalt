import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Strata-Metal Wave 6 Scheduling, Looped Core, Disjointness & Rotation (F51-F54)", .serialized)
struct StrataWave6Tests {
    @Test("F51: SpeculativeSSDMissCapPolicy preserves row 0 losslessly, caps draft misses by aggregate weight, and enforces tailKeepMin")
    func speculativeSSDMissCapPolicy() throws {
        let policy = SpeculativeSSDMissCapPolicy(maxDraftOnlyMissesPerLayer: 1, minKeptWeightMass: 0.5)
        let resident: Set<Int> = [0, 1]
        let routedIDs = [
            [0, 5],
            [1, 6, 7],
            [1, 6, 8],
            [9, 10],
        ]
        let weights: [[Float]] = [
            [0.7, 0.3],
            [0.5, 0.3, 0.2],
            [0.45, 0.35, 0.2],
            [0.5, 0.5],
        ]
        let result = policy.filterDraftRows(routedIDs: routedIDs, weights: weights) { resident.contains($0) }
        #expect(result.ids[0] == [0, 5])
        #expect(result.weights[0] == [0.7, 0.3])
        #expect(result.ids[1] == [1, 6, -1])
        #expect(result.ids[2] == [1, 6, -1])
        #expect(abs(result.weights[1].reduce(0, +) - 1.0) < 1e-5)
        #expect(abs(result.weights[2].reduce(0, +) - 1.0) < 1e-5)
        #expect(result.ids[3] == [9, 10])
        #expect(result.skippedCount == 2)

        let steering = ExpertRouteSteering().withSpeculativeCap(2, tailKeepMin: 0.4)
        try steering.validate()
        #expect(steering.isActive)
        #expect(steering.speculativeSSDMissPolicy?.maxDraftOnlyMissesPerLayer == 2)
    }

    @Test("F52: Looped-core eviction bias protects core layers in prompt mode, seeds STRP priors, and atomically dumps STRP v1")
    func loopedCoreEvictionAndSTRPDump() throws {
        let bias = CoreRangeEvictionBias(coreRange: 4 ..< 12, corePassMultiplier: 6, tailScanDepth: 24)
        #expect(bias.score(layer: 6, decayedFreq: 2) == 18)
        #expect(bias.score(layer: 1, decayedFreq: 2) == 3)

        var table = ExpertSlotTable(slots: 4, evictionPolicy: .lru)
        table.configureCoreRange(layer: 6, bias: bias, mode: .prefill)
        table.seedSTRPPriors(rankedPairs: [(layer: 6, expert: 0), (layer: 6, expert: 1), (layer: 6, expert: 2)])
        #expect(table.coreFrequency(of: 0) == 16)
        _ = table.place([0, 1, 2, 3])
        table.setSlotLayer(6, forSlot: 0)
        table.setSlotLayer(6, forSlot: 1)
        table.setSlotLayer(1, forSlot: 2)
        table.setSlotLayer(1, forSlot: 3)
        let evictResult = table.place([4])
        #expect(evictResult != nil)
        #expect(table.contains(0) && table.contains(1))

        let dir = FileManager.default.temporaryDirectory.appending(component: "strp-w6-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let shardURL = dir.appending(component: "weights.bin")
        try Data(count: 16_384).write(to: shardURL)
        let layouts = [
            ExpertLayout(path: "layers.0.mlp.gate_proj", numExperts: 4, weight: ExpertTensor(file: 0, offset: 0, expertBytes: 64, shape: [8, 8], dtype: .uint8)),
            ExpertLayout(path: "layers.1.mlp.gate_proj", numExperts: 4, weight: ExpertTensor(file: 0, offset: 256, expertBytes: 64, shape: [8, 8], dtype: .uint8)),
        ]
        let store = try ExpertStore(files: [shardURL], layouts: layouts, capacity: ByteCount(512))
        store.setCoreRange(1 ..< 2, passes: 4)
        _ = store.slots(module: 0, [2, 3])
        _ = store.slots(module: 1, [0, 1])
        let profileURL = dir.appending(component: "live_profile.bin")
        try store.dumpSTRPProfile(to: profileURL)
        let parsed = try Edge0RoutingProfileFormat.parse(Data(contentsOf: profileURL), expectedLayers: 2, expectedExperts: 4)
        #expect(parsed.profile.layers.count == 2)
    }

    @Test("F53: Disjoint two-tier and peer ownership guard prevents duplicate GPU/RAM and peer-held expert promotions")
    func disjointMultiTierAndPeerOwnershipGuard() throws {
        var core = TwoTierExpertCacheCore(gpuSlots: 2, ramSlots: 2, evictionPolicy: .lru)
        _ = core.step([0, 1])
        _ = core.step([0, 2])
        #expect(core.tier(of: 1) == .ram(slot: 0))
        let stepPromo = core.step([0, 1])
        let promo = try #require(stepPromo)
        #expect(promo.ramPromotions.count == 1)
        #expect(core.tier(of: 1) == .gpu(slot: promo.gpuSlots[1]))
        #expect(core.tier(of: 2) == .ram(slot: 0))
        #expect(core.ramResidentCount == 1)

        let peer = PeerExpertOwnershipRegistry()
        peer.setResidents([3], forLayer: 0)
        var counts = ExpertRoutingCounts(layers: [0], experts: [5], decay: 0.97)
        for _ in 0 ..< 5 {
            counts.record(group: 0, [3, 4])
        }
        let swaps = counts.swaps(resident: [[0, 1]], pinned: [[]], limit: 1) { _, expert in
            peer.holds(layer: 0, expert: expert)
        }
        #expect(swaps.count == 1)
        #expect(swaps[0].promote == 4)
    }

    @Test("F54: ExchangeSlotRing and UnifiedUMASlabPool rotate heterogeneous size-class slots with zero memcpy bytes")
    func zeroMemcpyExchangeSlotRotation() throws {
        var ring = ExchangeSlotRing(sparesByClass: [[10, 11], [20, 21]])
        let s0 = ring.rotate(sizeClass: 0, incomingSlot: 2, evictedSlot: 0, payloadBytes: 4096)
        let s1 = ring.rotate(sizeClass: 1, incomingSlot: 5, evictedSlot: 3, payloadBytes: 8192)
        #expect(s0 == 10 && s1 == 20)
        #expect(ring.rotatedCount == 2 && ring.avoidedMemcpyBytes == 12_288)

        let dir = FileManager.default.temporaryDirectory.appending(component: "uma-rot-w6-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appending(component: "experts.bin")
        var payload = Data()
        for expert in 0 ..< 4 {
            for elem in 0 ..< 16 {
                var val = Float(expert * 100 + elem)
                withUnsafeBytes(of: &val) { payload.append(contentsOf: $0) }
            }
        }
        try payload.write(to: fileURL)
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }
        let tensor = ExpertTensor(file: 0, offset: 0, expertBytes: 64, shape: [4, 4], dtype: .float32)
        var pool = try UnifiedUMASlabPool(tensor: tensor, gpuSlots: 2, ramSlots: 2, spareSlots: 2, evictionPolicy: .lru)
        _ = try pool.fetchZeroMemcpy(experts: [0, 1], descriptors: [handle.fileDescriptor])
        _ = try pool.fetchZeroMemcpy(experts: [0, 2], descriptors: [handle.fileDescriptor])
        let d3 = try pool.fetchZeroMemcpy(experts: [0, 1], descriptors: [handle.fileDescriptor])
        #expect(d3.ramHits == 1 && d3.diskMisses == 0)
        #expect(pool.diskReadsCount == 3)
        #expect(pool.rotatedExchangeCount >= 2 && pool.avoidedMemcpyBytes >= 128)
        let phys = pool.physicalGPUSlot(for: d3.gpuSlots[1])
        let values = pool.poolBuffer.array[phys].asType(.float32).flattened().asArray(Float.self)
        #expect(values == (0 ..< 16).map { Float(100 + $0) })
    }
}
