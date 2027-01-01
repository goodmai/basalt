import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite(.serialized)
struct HYV4FlashExpertStreamingTests {
    @Test func sortedCutsAndSlotReuse() throws {
        let url = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: url) }
        let count = 67
        let words = (0..<(count * 128 * 16)).map { UInt32(($0 / 2048 + $0 % 13) % 16) * 0x1111_1111 }
        let weight = MLXArray(words, [count, 128, 16])
        let scales = MLXArray((0..<(count * 128)).map { Float($0 % 17 + 1) / 256 }, [count, 128, 1]).asType(.bfloat16)
        try MLX.save(arrays: ["weight": weight, "scale": scales], url: url)
        let shard = try SafetensorsShard(url: url)
        let layout = ExpertLayout(
            path: "model.layers.11.mlp.experts_down_proj", numExperts: count,
            weight: ExpertTensor(file: 0, offset: try #require(shard.span(of: "weight")).offset,
                                 expertBytes: 8192, shape: [128, 16], dtype: .uint32),
            scales: ExpertTensor(file: 0, offset: try #require(shard.span(of: "scale")).offset,
                                 expertBytes: 256, shape: [128, 1], dtype: .bfloat16),
            quantization: (128, 4, .affine), affineZeroPoint: 8
        )
        let store = try ExpertStore(files: [url], layouts: [layout], capacity: layout.expertBytes * 2)
        store.warmStart = false
        let streamed = StreamedSwitchLinear(store: store, module: 0)
        let resident = QuantizedSwitchLinear(
            weight: weight, scales: scales, biases: (scales * Float(-8)).asType(.bfloat16), bias: nil,
            inputDims: 128, outputDims: 128, numExperts: count, groupSize: 128, bits: 4, mode: .affine
        )
        let prompt = (0..<count).flatMap { [Int32($0), Int32($0)] }
        var initialEvictions = 0
        for ids in [prompt, [66, 0, 1], [66, 0], [0, 66], [1, 0], [2, 1], [66, 2]] {
            let sorted = ids.count >= 64
            let rows = (0..<(ids.count * 128)).map { Float(1 + $0 / 128) / 128 }
            let x = MLXArray(rows, [ids.count, 1, 128]).asType(.bfloat16)
            let indices = MLXArray(ids)
            let actual = streamed(x, indices, sortedIndices: sorted)
            let expected = resident(x, indices, sortedIndices: sorted)
            #expect(MLX.all(actual .== expected).item(Bool.self))
            if sorted { #expect(store.stats.bytesRead == layout.totalBytes) }
            if ids.count == 3 {
                #expect(store.stats.bytesRead == layout.totalBytes + layout.expertBytes * 3)
                initialEvictions = store.stats.evictions
            }
        }
        #expect(store.stats.hits >= 2)
        #expect(store.stats.evictions > initialEvictions)
    }
}
