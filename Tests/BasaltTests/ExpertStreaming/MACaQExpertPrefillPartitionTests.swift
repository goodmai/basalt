import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference

extension ExpertStreamingParityTests {
    @Test("Sorted affine MACaQ prefill preserves the resident kernel across slot partitions")
    func macaqPrefillPartitions() async throws {
        let source = try withRandomState(MLXRandom.RandomState(seed: 1492)) {
            try Self.source("qwen3_next")
        }
        defer { Self.removeGenerated(source) }
        let directory = try await Self.quantized(source)
        defer { Self.removeGenerated(directory) }
        let container = try await Self.streamed(directory, cache: ByteCount(1 << 30))
        try await container.perform { context in
            context.model.train(false)
            let base = try #require(ExpertStreamingLoader.store(in: context.model))
            let entry = try #require(base.groups.first?.entry)
            var layout = base.layouts[entry]
            try #require(layout.numExperts == 16 && base.files.count == 1)
            layout.macaq = MACaQExpertLayout(
                hadamardBlock: 32, preScale: nil, levels: nil, codebook: nil,
                scalesDTypeIsBFloat16: layout.scales?.dtype == .bfloat16)
            let shard = directory.appendingPathComponent("model.safetensors")
            let store = try ExpertStore(files: [shard], layouts: [layout], capacity: .zero)
            try store.configureSlots(capacity: layout.expertBytes * 8)
            try #require(store.modules[0].table.capacity == 8)
            let slots = try #require(store.slots(module: 0, Array(0 ..< 8)))
            try #require(slots.count == 8)
            for dtype in [DType.float32, .float16, .bfloat16] {
                try Self.checkMACaQPartitions(store, dtype: dtype)
            }
        }
    }

    private static func checkMACaQPartitions(_ store: ExpertStore, dtype: DType) throws {
        let layout = store.layouts[0]
        let streamed = MACaQStreamedSwitchLinear(store: store, module: 0)
        let q = try #require(layout.quantization)
        try #require(layout.bias == nil && q.bits == 4 && q.groupSize == 32)
        let arrays = store.read(module: 0, Array(0 ..< 16))
        let scales = try #require(arrays.scales)
        let width = layout.dimensions.input
        let resident = MACaQSwitchLinear(
            geometry: MACaQSwitchGeometry(experts: 16, outputs: layout.dimensions.output, inputs: width),
            packed: MACaQPackedWeights(weight: arrays.weight, scales: scales, biases: arrays.biases),
            bias: nil, preScale: MLXArray.ones([width], dtype: dtype),
            spec: MACaQLayerSpec(bits: q.bits, groupSize: q.groupSize, mode: q.mode, hadamardBlock: 32))
        streamed.train(false)
        resident.train(false)
        let partitions = [
            (31, 33, 8, false), (33, 31, 8, false), (49, 15, 2, false),
            (48, 16, 2, true), (32, 32, 8, true), (31, 32, 8, true),
        ]
        for (cached, missing, experts, split) in partitions {
            let hits = (0 ..< cached).map { UInt32($0 * 8 / cached) }
            let misses = (0 ..< missing).map { UInt32(8 + $0 * experts / missing) }
            let ids = MLXArray(hits + misses)
            let values = (0 ..< ((cached + missing) * width)).map { Float(($0 * 37 + 11) % 251 - 125) / 128 }
            let x = MLXArray(values, [cached + missing, 1, width]).asType(dtype)
            let expected = resident(x, ids, sortedIndices: true)
            let before = store.stats.misses
            let actual = streamed(x, ids, sortedIndices: true)
            let detail = "cached=\(cached) missing=\(missing) experts=\(experts) dtype=\(dtype)"
            #expect(MLX.arrayEqual(actual, expected).item(Bool.self), "\(detail)")
            #expect(store.stats.misses - before == (split ? experts : experts + 8), "\(detail)")
        }
    }
}
