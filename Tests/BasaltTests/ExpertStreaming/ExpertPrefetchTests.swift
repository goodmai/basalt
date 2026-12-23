import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Hybrid MoE cross-layer prefetch, speculative verify protection, and wait accounting (#1686, #1692)", .serialized)
struct ExpertPrefetchTests {
    private static let expertBytes = 128
    private static let numExperts = 8

    private static func makeTempShard(bytes: Int) throws -> (dir: URL, shard: URL) {
        let dir = FileManager.default.temporaryDirectory.appending(component: "expert-prefetch-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let shard = dir.appending(component: "model.safetensors")
        try Data(repeating: 0, count: bytes).write(to: shard)
        return (dir, shard)
    }

    private static func makeHybridLayouts(layers: [Int], projections: [String] = ["fc1"]) -> [ExpertLayout] {
        var layouts: [ExpertLayout] = []
        let tensor = ExpertTensor(file: 0, offset: 0, expertBytes: expertBytes, shape: [8, 8], dtype: .bfloat16)
        for layer in layers {
            for proj in projections {
                layouts.append(ExpertLayout(
                    path: "backbone.layers.\(layer).mixer.switch_mlp.\(proj)",
                    numExperts: numExperts,
                    weight: tensor
                ))
            }
        }
        return layouts
    }

    @Test("Cross-layer lookahead fires across non-consecutive hybrid MoE layers and increments prefetched")
    func hybridLookaheadFiresAcrossInterleavedLayers() throws {
        let target = try TinyModel.makeNemotronCascade3(seed: 16920, pattern: "MEMEM*E")
        let (dir, shard) = try Self.makeTempShard(bytes: Self.numExperts * Self.expertBytes * 4)
        defer { try? FileManager.default.removeItem(at: dir) }

        let layouts = Self.makeHybridLayouts(layers: [1, 3, 6])
        let capacity = ByteCount(4 * layouts.count * Self.expertBytes)
        let store = try ExpertStore(files: [shard], layouts: layouts, capacity: capacity)
        defer { store.drainAllInFlight() }
        store.attachRouters(in: target)
        #expect(store.groups.map { $0.layer } == [1, 3, 6])
        #expect(store.groups.allSatisfy { $0.router != nil })

        let hidden = MLXArray.ones([target.configuration.hiddenSize], dtype: .float32)
        store.routingSteering.prefetchDepth = 1
        let depth1 = store.lookaheadPredictions(from: store.groups[0], x: hidden, topK: 2)
        #expect(depth1.map { $0.group } == [1])

        store.routingSteering.prefetchDepth = 2
        let depth2 = store.lookaheadPredictions(from: store.groups[0], x: hidden, topK: 2)
        #expect(depth2.map { $0.group } == [1, 2])

        store.scheduleLookaheadPrefetches(depth1)
        #expect(store.stats.prefetched > 0)
        let predicted = store.groups[1].lastPredicted
        #expect(!predicted.isEmpty)
        let demand = Array(store.groups[1].gate.select(predicted))
        #expect(!demand.isEmpty)
        store.drainAllInFlight()
        _ = store.slots(module: 1, demand)
        #expect(store.stats.prefetchHits > 0)
    }

    @Test("Full-capacity verify batch keeps all active-batch experts resident without intra-step eviction")
    func verifyBatchProtectsActiveExpertsAcrossPolicies() {
        let batch = [0, 2, 4, 6]
        for policy in [ExpertEvictionPolicy.s3fifo, .sieve, .lru, .lfu, .frequencyDecayLRU] {
            var table = ExpertSlotTable(slots: batch.count, evictionPolicy: policy)
            _ = table.place([1, 3, 5, 7])
            let placed = table.place(batch)
            #expect(placed != nil)
            #expect(placed?.misses == batch.count)
            #expect(placed?.evictions == batch.count)
            for expert in batch {
                #expect(table.slot(of: expert) != nil)
            }
            #expect(table.checkInvariants() == nil)
        }
    }

    @Test("beginNextLayerVerifyPrefetch uses speculative protection, tracks prefetchHits, and avoids double-counting bytesRead")
    func verifyPrefetchProtectsRecentAndCountsBytesOnce() throws {
        let (dir, shard) = try Self.makeTempShard(bytes: Self.numExperts * Self.expertBytes * 2)
        defer { try? FileManager.default.removeItem(at: dir) }

        let layouts = Self.makeHybridLayouts(layers: [1])
        let capacity = ByteCount(4 * Self.expertBytes)
        let store = try ExpertStore(files: [shard], layouts: layouts, capacity: capacity)
        defer { store.drainAllInFlight() }

        _ = store.slots(module: 0, [0, 1, 2, 3])
        store.resetStats()
        store.beginNextLayerVerifyPrefetch(group: 0, predicted: [4, 4, 5, 5], maxMissing: 2, minVotes: 2)
        #expect(store.stats.prefetched == 0)
        #expect(store.stats.evictions == 0)
        for expert in [0, 1, 2, 3] {
            #expect(store.modules[0].table.slot(of: expert) != nil)
        }

        let (staleDir, staleShard) = try Self.makeTempShard(bytes: Self.numExperts * Self.expertBytes * 2)
        defer { try? FileManager.default.removeItem(at: staleDir) }
        let staleStore = try ExpertStore(files: [staleShard], layouts: layouts, capacity: capacity)
        defer { staleStore.drainAllInFlight() }

        _ = staleStore.slots(module: 0, [0, 1])
        staleStore.resetStats()
        staleStore.beginNextLayerVerifyPrefetch(group: 0, predicted: [4, 4, 5, 5], maxMissing: 2, minVotes: 2)
        #expect(staleStore.stats.prefetched == 2)
        #expect(staleStore.stats.bytesRead == ByteCount(2 * Self.expertBytes))
        staleStore.drainAllInFlight()
        _ = staleStore.slots(module: 0, [4, 5])
        #expect(staleStore.stats.prefetchHits == 2)
    }

    @Test("Out-of-bounds groups and invalid expert IDs are rejected without cross-layer corruption")
    func rejectsOutOfBoundsGroupsAndExpertIDs() throws {
        let (dir, shard) = try Self.makeTempShard(bytes: Self.numExperts * Self.expertBytes * 2)
        defer { try? FileManager.default.removeItem(at: dir) }

        let layouts = Self.makeHybridLayouts(layers: [1, 3])
        let capacity = ByteCount(4 * layouts.count * Self.expertBytes)
        let store = try ExpertStore(files: [shard], layouts: layouts, capacity: capacity)
        defer { store.drainAllInFlight() }

        store.startPrefetch(group: -1, predicted: [0, 1])
        store.startPrefetch(group: 99, predicted: [0, 1])
        store.startPrefetch(group: 1, predicted: [-5, Self.numExperts, 999])
        let scheduled = store.scheduleAheadVerdicts([
            AheadVerdict(layer: 9, group: -1, stepOffset: 1, expertIDs: [0, 1]),
            AheadVerdict(layer: 9, group: 50, stepOffset: 1, expertIDs: [2, 3]),
        ])
        #expect(scheduled == 0)
        #expect(store.stats.prefetched == 0)
        #expect(store.groups[1].lastPredicted.isEmpty)
        #expect(store.checkInvariants() == nil)
    }

    @Test("Timed sibling in-flight drain records blocking SSD wait in latePrefetchWaitMs")
    func siblingInFlightWaitRecordedAsLatePrefetchWait() throws {
        let (dir, shard) = try Self.makeTempShard(bytes: Self.numExperts * Self.expertBytes * 2)
        defer { try? FileManager.default.removeItem(at: dir) }

        let layouts = Self.makeHybridLayouts(layers: [1], projections: ["fc1", "fc2"])
        let capacity = ByteCount(4 * layouts.count * Self.expertBytes)
        let store = try ExpertStore(files: [shard], layouts: layouts, capacity: capacity)
        defer { store.drainAllInFlight() }

        let group = try #require(store.groups.first)
        group.singleToken = true
        let req = ExpertReader.Request(
            descriptor: store.files[0].fileDescriptor,
            offset: 0,
            destination: store.modules[group.exit].buffers[0].destination(slot: 0),
            count: Self.expertBytes
        )
        group.inFlight = ExpertReader.InFlight([req])
        let hidden = MLXArray.ones([1, 1, 8], dtype: .float32)
        let idx = MLXArray([Int32(0), Int32(1)], [1, 2])
        _ = store.stepRouted(module: group.exit, x: hidden, indices: idx)
        #expect(store.stats.latePrefetchCuts == 1)
        #expect(store.stats.latePrefetchWaitMs >= 0)
    }
}
