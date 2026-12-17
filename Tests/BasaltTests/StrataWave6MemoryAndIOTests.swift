import Foundation
import HTTPTypes
import Hummingbird
import HummingbirdTesting
import MLX
import NIOCore
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Strata-Metal Wave 6 Elastic VRAM & Batched Metal IO DMA (F55-F56)", .serialized)
struct StrataWave6MemoryAndIOTests {
    @Test("F55: Elastic VRAM policy, MemoryCapController /v1/vram validation, and vision idle regrow")
    func elasticVRAMControllerAndVisionBorrow() async throws {
        let engine = MockInferenceEngine()
        let orch = ModelOrchestratorActor(engine: engine, telemetry: TelemetryTracker())
        let router = Router(context: BasicRequestContext.self)
        MemoryCapController(orchestrator: orch).add(to: router.group("/v1"))
        let app = Application(router: router)

        try await app.test(.router) { client in
            var headers = HTTPFields()
            headers[.contentType] = "application/json"
            try await client.execute(
                uri: "/v1/vram",
                method: .post,
                headers: headers,
                body: ByteBuffer(string: #"{"reserve_mib": 2048}"#)
            ) { res in
                #expect(res.status == .ok)
                let decoded = try JSONDecoder().decode(ElasticVRAMStatus.self, from: Data(buffer: res.body))
                #expect(decoded.status == "not loaded" && decoded.reserveMiB == 2048)
            }
            try await client.execute(
                uri: "/v1/vram",
                method: .post,
                headers: headers,
                body: ByteBuffer(string: #"{"reserve_mib": -5}"#)
            ) { res in
                #expect(res.status == .badRequest)
            }
            try await client.execute(
                uri: "/v1/vram",
                method: .post,
                headers: headers,
                body: ByteBuffer(string: #"{"reserve_mib": null, "device": 0}"#)
            ) { res in
                #expect(res.status == .badRequest)
            }
        }

        var borrow = ElasticVisionBorrowState(baseReserveMiB: 512, defaultBorrowMiB: 2048, idleTimeoutSeconds: 120)
        #expect(borrow.beginVisionEncode(nowNanos: 1_000_000_000) == 2560)
        #expect(borrow.tickIdle(nowNanos: 60_000_000_000) == nil)
        #expect(borrow.tickIdle(nowNanos: 122_000_000_000) == 512)
    }

    @Test("F55: Segmented elastic ExpertStore arena shrinks to floor and refills exact slots byte-for-byte on grow")
    func elasticArenaExactSlotShrinkAndGrow() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "elastic-w6-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appending(component: "experts.bin")
        var bytes = Data()
        for expert in 0 ..< 8 {
            bytes.append(Data(repeating: UInt8(10 + expert), count: 64))
        }
        try bytes.write(to: fileURL)
        let layouts = [
            ExpertLayout(path: "layers.0.mlp.gate_proj", numExperts: 8, weight: ExpertTensor(file: 0, offset: 0, expertBytes: 64, shape: [8, 8], dtype: .uint8)),
        ]
        let store = try ExpertStore(files: [fileURL], layouts: layouts, capacity: ByteCount(256))
        store.enableElasticArena(floorSlots: 2, customSegmentBytes: 128)
        _ = store.slots(module: 0, [0, 1, 2, 3])
        #expect(store.modules[0].table.slot(of: 3) == 3)

        let shrunk = store.adjustElasticVRAM(reserveMiB: 1024, freeMemoryBytes: 896 << 20)
        #expect(shrunk.activeSegments < shrunk.totalSegments)
        #expect(shrunk.expertSlots == 2)
        #expect(store.modules[0].table.slot(of: 2) == nil && store.modules[0].table.slot(of: 3) == nil)

        let grown = store.adjustElasticVRAM(reserveMiB: nil, freeMemoryBytes: 4096 << 20)
        #expect(grown.activeSegments == grown.totalSegments)
        #expect(grown.expertSlots == 4)
        #expect(grown.exactSlotRefills == 2)
        #expect(store.modules[0].table.slot(of: 2) == 2 && store.modules[0].table.slot(of: 3) == 3)
        let arr2 = store.modules[0].arrays!.weight[2].asArray(UInt8.self)
        let arr3 = store.modules[0].arrays!.weight[3].asArray(UInt8.self)
        #expect(arr2 == [UInt8](repeating: 12, count: 64))
        #expect(arr3 == [UInt8](repeating: 13, count: 64))
    }

    @Test("F56: Batched MTLIOCommandQueue direct file-to-buffer DMA and single-request fallback match exact file bytes")
    func batchedMetalIOAndFallbackParity() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "mtlio-w6-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let fileURL = dir.appending(component: "dma.bin")
        var source = Data()
        for idx in 0 ..< 16 {
            source.append(Data(repeating: UInt8(0x20 + idx), count: 256))
        }
        try source.write(to: fileURL)
        let handle = try FileHandle(forReadingFrom: fileURL)
        defer { try? handle.close() }

        let dstCount = 8
        let dstSize = 256
        let ptr = UnsafeMutableRawPointer.allocate(byteCount: dstCount * dstSize, alignment: 16_384)
        defer { ptr.deallocate() }
        let requests = (0 ..< dstCount).map { idx in
            ExpertReader.Request(
                descriptor: handle.fileDescriptor,
                offset: Int64(idx * 2 * dstSize),
                destination: ptr + idx * dstSize,
                count: dstSize,
                fileURL: fileURL
            )
        }
        let queue = MetalIOBatchQueue()
        queue.resetStats()
        try ExpertReader.readBatchedDMA(requests, mode: .batchedOverlapCompute, queue: queue)
        for idx in 0 ..< dstCount {
            let actual = Data(bytes: ptr + idx * dstSize, count: dstSize)
            #expect(actual == Data(repeating: UInt8(0x20 + idx * 2), count: dstSize))
        }
        if queue.isAvailable {
            #expect(queue.statsSnapshot().submissions >= 1)
        }

        let singlePtr = UnsafeMutableRawPointer.allocate(byteCount: dstSize, alignment: 16_384)
        defer { singlePtr.deallocate() }
        let singleReq = [ExpertReader.Request(descriptor: handle.fileDescriptor, offset: 256, destination: singlePtr, count: dstSize, fileURL: fileURL)]
        try ExpertReader.readBatchedDMA(singleReq, mode: .batched, queue: queue)
        #expect(Data(bytes: singlePtr, count: dstSize) == Data(repeating: UInt8(0x21), count: dstSize))
        #expect(queue.statsSnapshot().fallbacks >= 1)
    }
}
