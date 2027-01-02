import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import Testing

@Suite(.serialized)
struct HYV4FlashExpertStreamingTests {
    @Test(arguments: [(2, 2), (4, 4), (5, 1), (3, 26)])
    func sortedCutsAndSlotReuse(first: Int, tail: Int) throws {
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
        streamed.train(false)
        resident.train(false)
        let prompt = (0 ..< count).flatMap { Array(repeating: Int32($0), count: $0 < 64 ? first : tail) }
        var initialEvictions = 0
        for ids in [prompt, [66, 0, 1], [66, 0], [0, 66], [1, 0], [2, 1], [66, 2]] {
            let sorted = ids.count >= 64
            let rows = (0 ..< (ids.count * 128)).map { Float(($0 * 139) % 521 - 260) / 257 }
            let x = MLXArray(rows, [ids.count, 1, 128]).asType(.bfloat16)
            let indices = MLXArray(ids)
            let actual = streamed(x, indices, sortedIndices: sorted)
            let expected = resident(x, indices, sortedIndices: sorted)
            try #require(actual.shape == expected.shape)
            #expect(MLX.all(actual .== expected).item(Bool.self))
            if sorted { #expect(store.stats.bytesRead == layout.totalBytes) }
            if ids.count == 3 {
                #expect(store.stats.bytesRead == layout.totalBytes + layout.expertBytes * 3)
                initialEvictions = store.stats.evictions
            }
        }
        #expect(store.stats.hits >= 2)
        #expect(store.stats.evictions > initialEvictions)
        try checkKernelSelection(streamed, prompt: prompt, count: count)
    }

    private func checkKernelSelection(_ projection: StreamedSwitchLinear, prompt: [Int32], count: Int) throws {
        let rows = (0 ..< (prompt.count * 128)).map { Float($0 % 251) }
        let x = MLXArray(rows, [prompt.count, 1, 128]).asType(.bfloat16)
        let input = StreamedForwardInput(
            module: projection.module, x: x, indices: MLXArray(prompt), sortedIndices: true, quantized: true
        )
        var cuts = 0
        let result = projection.store.forwardOffsetAffine(
            input, routed: prompt.map(Int.init), ids: Array(0 ..< count)
        ) { call in
            cuts += 1
            let rows = call.x.dim(0)
            let experts = call.experts.weight.dim(0)
            let usesQMM = call.sorted && rows >= 16 && rows / experts >= 4
            #expect(usesQMM == (prompt.count / count >= 4))
            #expect(call.slotIndices.size == rows)
            #expect(experts <= 64)
            return call.x
        }
        #expect(cuts == 2)
        try #require(result.shape == x.shape)
        #expect(MLX.all(result .== x).item(Bool.self))
    }
}
