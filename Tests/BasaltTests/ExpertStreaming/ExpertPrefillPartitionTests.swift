import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

extension ExpertStreamingParityTests {
    @Test("Sorted quantized prefill preserves the resident kernel when either expert partition is small")
    func quantizedPrefillPartitions() async throws {
        let source = try Self.source("qwen3_next")
        defer { Self.removeGenerated(source) }
        let directory = try await Self.quantized(source)
        defer { Self.removeGenerated(directory) }
        let container = try await Self.streamed(directory, cache: ByteCount(1 << 30))
        try await container.perform { context in
            context.model.train(false)
            let store = try #require(ExpertStreamingLoader.store(in: context.model))
            let module = try #require(store.groups.first?.entry)
            try #require(store.layouts[module].numExperts == 16)
            try store.configureSlots(capacity: store.expertBytes / 2)
            let slots = try #require(store.slots(module: module, Array(0 ..< 8)))
            try #require(slots.count == 8)
            let projection = StreamedSwitchLinear(store: store, module: module)
            projection.train(false)
            try Self.checkPrefill(projection, cached: 31, missing: 33, experts: 8, split: false)
            try Self.checkPrefill(projection, cached: 33, missing: 31, experts: 8, split: false)
            try Self.checkPrefill(projection, cached: 49, missing: 15, experts: 2, split: false)
            try Self.checkPrefill(projection, cached: 48, missing: 16, experts: 2, split: true)
            try Self.checkPrefill(projection, cached: 32, missing: 32, experts: 8, split: true)
            try Self.checkPrefill(projection, cached: 31, missing: 32, experts: 8, split: true)
            try Self.checkPrefill(projection, cached: 33, missing: 31, experts: 8, sorted: false, split: true)
        }
    }

    private static func checkPrefill(
        _ projection: StreamedSwitchLinear, cached: Int, missing: Int, experts: Int,
        sorted: Bool = true, split: Bool
    ) throws {
        let store = projection.store
        let module = projection.module
        let layout = store.layouts[module]
        try #require(layout.bias == nil)
        let quantization = try #require(layout.quantization)
        let resident = store.read(module: module, Array(0 ..< layout.numExperts))
        let scales = try #require(resident.scales)
        let hits = (0 ..< cached).map { UInt32($0 * 8 / cached) }
        let misses = (0 ..< missing).map { UInt32(8 + $0 * experts / missing) }
        let ids = MLXArray(hits + misses)
        let width = layout.dimensions.input
        let values = (0 ..< (cached + missing) * width).map { Float(($0 * 37 + 11) % 251 - 125) / 128 }
        let x = MLXArray(values, [cached + missing, 1, width]).asType(scales.dtype)
        let expected = MLX.gatherQuantizedMM(
            x, resident.weight, scales: scales, biases: resident.biases, rhsIndices: ids, transpose: true,
            groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode, sortedIndices: sorted
        )
        let before = store.stats.misses
        let actual = projection(x, ids, sortedIndices: sorted)
        let detail = "cached=\(cached) missing=\(missing) experts=\(experts) sorted=\(sorted)"
        #expect(MLX.arrayEqual(actual, expected).item(Bool.self), "\(detail)")
        #expect(store.stats.misses - before == (split ? experts : 8 + experts), "\(detail)")
    }
}
