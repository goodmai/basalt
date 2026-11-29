import Foundation
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Expert arena sizing: reclaimable file-cache invariance, KV agreement, and tight-headroom cap (#925)")
struct ExpertArenaStabilizationTests {
    private static func gib(_ value: Double) -> ByteCount {
        ByteCount(Int64((value * Double(ExpertArenaPlanner.gib)).rounded()))
    }

    @Test("Reclaimable memory excludes non-purgeable app, wired, and compressed pages while counting active file cache as available")
    func reclaimableMemoryInvariantToFileCache() {
        let pageSize: Int64 = 16_384
        let totalRAM = 24 * ExpertArenaPlanner.gib
        let pagesPerGiB = ExpertArenaPlanner.gib / pageSize
        let pages = ExpertArenaHost.VMPageCounts(
            internalPages: 4 * pagesPerGiB,
            purgeablePages: pagesPerGiB / 2,
            wiredPages: 2 * pagesPerGiB,
            compressedPages: pagesPerGiB / 2
        )
        let reclaimable = ExpertArenaHost.reclaimableBytes(totalRAM: totalRAM, pageSize: pageSize, pages: pages)
        #expect(reclaimable == 18 * ExpertArenaPlanner.gib)

        let hyHost = ExpertArenaHost(
            totalRAMBytes: ByteCount(totalRAM),
            availableMemoryBytes: ByteCount(reclaimable),
            metalWorkingSetBytes: gib(18)
        )
        let cache = ExpertStreamingLoader.automaticCache(denseWeights: gib(2.34), expertBytes: gib(14.9), host: hyHost)
        #expect(cache == gib(10.5))
    }

    @Test("Reclaimable memory clamps overflow, negative counts, and purgeable exceeding internal pages safely")
    func reclaimableMemoryEdgeCases() {
        let pageSize: Int64 = 16_384
        let totalRAM = 24 * ExpertArenaPlanner.gib
        let purgeExceedsInternal = ExpertArenaHost.VMPageCounts(
            internalPages: 100, purgeablePages: 500, wiredPages: 0, compressedPages: 0
        )
        #expect(ExpertArenaHost.reclaimableBytes(totalRAM: totalRAM, pageSize: pageSize, pages: purgeExceedsInternal) == totalRAM)

        let saturated = ExpertArenaHost.VMPageCounts(
            internalPages: Int64.max / 2, purgeablePages: 0, wiredPages: Int64.max / 2, compressedPages: 10
        )
        #expect(ExpertArenaHost.reclaimableBytes(totalRAM: totalRAM, pageSize: pageSize, pages: saturated) == 0)
        #expect(ExpertArenaHost.reclaimableBytes(totalRAM: 0, pageSize: pageSize, pages: purgeExceedsInternal) == 0)
        #expect(ExpertArenaHost.reclaimableBytes(totalRAM: totalRAM, pageSize: 0, pages: purgeExceedsInternal) == 0)
    }

    @Test("When stepped arena is zero under tight headroom, resolvedCacheBytes never falls back to an uncapped 25% share")
    func plannedZeroNeverFallsBackToUncappedShare() {
        let host = ExpertArenaHost(totalRAMBytes: gib(24), availableMemoryBytes: gib(18), metalWorkingSetBytes: gib(18))
        let dense = gib(12.25)
        let experts = gib(76.0)
        let resolved = ExpertStreaming().resolvedCacheBytes(denseWeights: dense, expertBytes: experts, kvBytes: .zero, host: host)
        let expectedHeadroom = gib(14.0) - dense - ExpertStreaming.defaultStreamingScratchBytes
        #expect(resolved == expectedHeadroom)
        #expect(resolved < ExpertStreaming().cache(forExperts: experts))

        let overCap = ExpertStreaming().resolvedCacheBytes(denseWeights: gib(14.0), expertBytes: experts, kvBytes: .zero, host: host)
        #expect(overCap == .zero)
    }

    @Test("Loader automaticCache and admission ExpertStreamingFootprint agree when non-zero KV bytes are estimated from config.json")
    func loaderAndAdmissionAgreeWithNonZeroKV() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "arena-kv-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let configJSON = Data(#"{"model_type":"qwen3_moe","num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"hidden_size":4096,"head_dim":128}"#.utf8)
        try configJSON.write(to: dir.appending(component: "config.json"))

        let kvBytes = ModelFitAnalyzer.estimatedKVBytes(directory: dir)
        #expect(kvBytes > .zero)
        let kvQ4 = ModelFitAnalyzer.estimatedKVBytes(directory: dir, kvPrecision: .q4)
        #expect(kvQ4 > .zero && kvQ4 < kvBytes)

        let host = ExpertArenaHost(totalRAMBytes: gib(24), availableMemoryBytes: gib(18), metalWorkingSetBytes: gib(18))
        let loaderCache = ExpertStreamingLoader.automaticCache(
            denseWeights: gib(2.34), expertBytes: gib(30.0), kvBytes: kvBytes, host: host
        )
        let footprint = try #require(ExpertStreamingFootprint(
            residentWeights: gib(2.34), expertBytes: gib(30.0), kv: kvBytes, host: host, streaming: ExpertStreaming()
        ))
        #expect(loaderCache == footprint.expertCache)
        #expect(loaderCache + gib(2.34) + kvBytes <= gib(14.0))
    }
}
