import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXNN
import Testing

@Suite("Cale 3B raw BF16 execution (#1816, #228)", .serialized)
struct CaleRawRuntimeTests {
    private static let env = ProcessInfo.processInfo.environment
    private static let path = env["BASALT_E2E"] == "1" ? env["BASALT_CALE_3B_MODEL"] : nil
    private static let golden = env["BASALT_CALE_3B_REFERENCE"]
    private static let longer = env["BASALT_CALE_3B_LONG_REFERENCE"]
    private static let donor = env["BASALT_CALE_3B_TOKENIZER"]

    private struct Step: Decodable {
        let ids: [Int]
        let logits: [[Float]]
        let routes: [[[Int]]]
    }

    @Test("Short BF16 prefill uses FP32 routing across both SIMD widths")
    func shortRouter() throws {
        let model = try TinyModel.make(.qwen4Moe)
        model.train(false)
        let block = try #require(model.namedModules().compactMap { $0.1 as? Qwen4ExpSparseMoeBlock }.first)
        let base = block.gate.weight.asType(.float32)
        let router = (tiled(base, repetitions: [32, 32]) + MLXRandom.normal([256, 2048], key: MLXRandom.key(1816)) * 0.05).asType(.bfloat16)
        let inputs = MLXRandom.normal([2048, 13], key: MLXRandom.key(228)).asType(.bfloat16).T
        let remap = MLXArray(0 ..< 256)
        for n in 1 ... 13 {
            let x = inputs[..<n]
            let expected = matmul(x.asType(.float32), router.asType(.float32).T)
            let actual = CaleRawRouter.logits(x, router)
            let reference = argPartition(-expected, kth: 7, axis: -1)[0..., ..<8]
            let selected = CaleRawWeights.route(x, router: router, remap: remap, topK: 8)
            let scores = softmax(takeAlong(expected, reference, axis: -1), axis: -1)
            #expect(abs(actual - expected).max().item(Float.self) <= 1e-4)
            #expect(actual.argMax(axis: -1).asArray(Int32.self) == expected.argMax(axis: -1).asArray(Int32.self))
            #expect(selected.original.asArray(UInt32.self) == reference.asArray(UInt32.self))
            #expect(abs(selected.scores - scores).max().item(Float.self) <= 1e-5)
        }
    }

    @Test("Pruning every selected expert retains dense, W0 and optional shared outputs")
    func hybridContributions() throws {
        let model = try TinyModel.make(.qwen4Moe)
        let block = try #require(model.namedModules().compactMap { $0.1 as? Qwen4ExpSparseMoeBlock }.first)
        let shared = try #require(block.sharedExpert)
        let scale = try #require(block.sharedExpertGate)
        let x = MLXRandom.normal([7, 64], key: MLXRandom.key(1816)) * 0.25
        let a = shared.upProj.weight.asType(.float32), b = shared.downProj.weight.asType(.float32)
        let gate = shared.gateProj.weight.asType(.float32)
        let core = "core_ops.L00.", mlp = "model.language_model.layers.0.mlp."
        var arrays = [mlp + "gate.weight": block.gate.weight, core + "sh_gate": gate,
                      core + "sh_up": a, core + "sh_down": b, core + "w0_A": a, core + "w0_B": b,
                      core + "gate_up": concatenated([gate, a], axis: 0).expandedDimensions(axis: 0),
                      core + "down": b.expandedDimensions(axis: 0)]
        let remap = -MLXArray.ones([8], dtype: .int32)
        func run() throws -> MLXArray {
            try CaleRawWeights(arrays: arrays).hybrid(x, layer: 0, remap: remap, topK: 8, observe: nil)
        }
        let dense = shared(x)
        let expected = dense + shared.downProj(shared.upProj(x))
        #expect(try abs(run() - expected).max().item(Float.self) <= 1e-5)
        arrays[mlp + "shared_expert.gate_proj.weight"] = gate
        arrays[mlp + "shared_expert.up_proj.weight"] = a
        arrays[mlp + "shared_expert.down_proj.weight"] = b
        arrays[mlp + "shared_expert_gate.weight"] = scale.weight.asType(.float32)
        let gated = expected + dense * sigmoid(scale(x))
        #expect(try abs(run() - gated).max().item(Float.self) <= 1e-5)
    }

    @Test("Original top-k probabilities survive local pruning and permutation", arguments: [1, 7])
    func tinyRoutedExperts(tokens: Int) throws {
        let model = try TinyModel.make(.qwen4Moe)
        model.train(false)
        let block = try #require(model.namedModules().compactMap { $0.1 as? Qwen4ExpSparseMoeBlock }.first)
        let weights = Dictionary(block.switchMLP.parameters().flattened(), uniquingKeysWith: { a, _ in a })
        let gate = try #require(weights["gate_proj.weight"]).asType(.float32)
        let up = try #require(weights["up_proj.weight"]).asType(.float32)
        let down = try #require(weights["down_proj.weight"]).asType(.float32)
        let router = block.gate.weight.asType(.float32)
        let x = MLXRandom.normal([tokens, gate.dim(2)], key: MLXRandom.key(1816)) * 0.25
        let logits = matmul(x, router.T)
        let sorted = argSort(-logits, axis: -1)[0..., ..<2]
        let head = MLXRandom.normal([32, gate.dim(2)], key: MLXRandom.key(228))
        let chosen = sorted.asArray(Int32.self)
        let kept = (0 ..< 8).reversed().filter { $0 != Int(chosen[0]) }
        let permuted = MLXArray(kept.map(Int32.init))
        let remap = MLXArray((0 ..< 8).map { Int32(kept.firstIndex(of: $0) ?? -1) })
        let selection = CaleRawWeights.route(x, router: router, remap: remap, topK: 2)
        #expect(MLX.sorted(selection.original, axis: -1).asArray(Int32.self) == MLX.sorted(sorted, axis: -1).asArray(Int32.self))
        let gu = concatenated([gate[permuted], up[permuted]], axis: 1)
        let actual = CaleRawWeights.routed(x, local: selection.local, scores: selection.scores, gateUp: gu, down: down[permuted])
        let probabilities = softmax(takeAlong(logits, sorted, axis: -1), axis: -1)
        var expected = MLXArray.zeros(x.shape)
        for id in kept {
            let mass = MLX.where(sorted .== id, probabilities, 0).sum(axis: 1, keepDims: true)
            let intermediate = silu(matmul(x, gate[id].T)) * matmul(x, up[id].T)
            expected = expected + mass * matmul(intermediate, down[id].T)
        }
        let result = matmul(actual, head.T), reference = matmul(expected, head.T)
        #expect(abs(result - reference).max().item(Float.self) <= 1e-3)
        #expect(result.argMax(axis: -1).asArray(Int32.self) == reference.argMax(axis: -1).asArray(Int32.self))
        let missing = CaleRawWeights.routed(x, local: -MLXArray.ones([tokens, 2], dtype: .int32), scores: probabilities,
                                           gateUp: gu * Float.nan, down: down[permuted])
        #expect(abs(missing).max().item(Float.self) == 0)
    }

    @Test(.enabled(if: path != nil && golden != nil, "Requires the pinned BF16 core and independent reference logits"))
    func fullLogits() async throws {
        let path = try #require(Self.path)
        let reference = URL(fileURLWithPath: try #require(Self.golden))
        let steps = try JSONDecoder().decode([Step].self, from: Data(contentsOf: reference))
        try #require(steps.map(\.ids) == [[32736, 872, 198, 1280, 2460, 32737, 198], [17], [21]])
        var batches = [steps]
        if let longer = Self.longer {
            let data = try Data(contentsOf: URL(fileURLWithPath: longer))
            let additional = try JSONDecoder().decode([Step].self, from: data)
            let prompt = [32736, 846, 198, 3710, 369, 220, 17, 478, 220, 17, 30, 21134, 440, 799, 15262, 13, 32737, 198, 32736, 32734, 198, 32759, 271, 32760, 271]
            try #require(additional.map(\.ids) == [prompt, [19], [32737]])
            batches.append(additional)
        }
        let log = try await ModelRunLog("cale-raw", modelPath: path, caleRaw3B: true)
        defer { log.releaseGPU() }
        for batch in batches {
            try await log.step("prefill \(batch[0].ids.count) and forced decode") {
                try withError { try Self.compare(batch, directory: URL(fileURLWithPath: path), log: log) }
            }
        }
    }

    private static func compare(_ steps: [Step], directory: URL, log: ModelRunLog) throws {
        var model = try CaleRawCoreModel(at: directory)
        #expect(throws: BasaltError.self) { try model.forward([]) }
        #expect(throws: BasaltError.self) { try model.forward([32_768]) }
        #expect(throws: BasaltError.self) { try model.forward(Array(repeating: 0, count: 2049)) }
        try #require(model.offset == 0)
        var generation = model
        for (index, step) in steps.enumerated() {
            var routes: [MLXArray] = []
            let scores = try model.forward(step.ids) { routes.append($0) }
            try #require(scores.shape == [step.ids.count, 32_768] && step.logits.count == step.ids.count)
            try #require(step.routes.count == 36 && routes.count == 36)
            let actual = scores.asArray(Float.self)
            var different: [Int] = []
            for layer in routes.indices {
                try #require(step.routes[layer].count == step.ids.count && step.routes[layer].allSatisfy { $0.count == 8 })
                let ids = routes[layer].asArray(UInt32.self).map(Int.init)
                if ids != step.routes[layer].flatMap({ $0 }) { different.append(layer) }
            }
            log.record("routes \(index)", "different layers \(different)")
            #expect(different.isEmpty)
            let last = try generation.forward(step.ids, lastOnly: true)
            try #require(last.shape == [1, 32_768])
            let tail = try #require(step.logits.last)
            try compareRow(last.asArray(Float.self), reference: tail, label: "step \(index) lastOnly", log: log)
            for (row, reference) in step.logits.enumerated() {
                let candidate = Array(actual[(row * 32_768) ..< ((row + 1) * 32_768)])
                try compareRow(candidate, reference: reference, label: "step \(index) row \(row)", log: log)
            }
        }
        #expect(model.offset == steps.reduce(0) { $0 + $1.ids.count })
        #expect(generation.offset == model.offset)
    }

    private static func compareRow(_ candidate: [Float], reference: [Float], label: String, log: ModelRunLog) throws {
        try #require(reference.count == 32_768 && reference.allSatisfy(\.isFinite))
        try #require(candidate.count == 32_768 && candidate.allSatisfy(\.isFinite))
        let gap = zip(candidate, reference).reduce(Float.zero) { max($0, abs($1.0 - $1.1)) }
        let scale = reference.reduce(Float(1)) { max($0, abs($1)) }
        let id = candidate.firstIndex(of: candidate.max() ?? 0)
        let expected = reference.firstIndex(of: reference.max() ?? 0)
        log.record(label, "maxAbs \(gap) normalized \(gap / scale) greedy \(id ?? -1) vs \(expected ?? -1)")
        #expect(gap / scale <= 1e-3)
        #expect(id == expected)
    }

    @Test(.enabled(if: path != nil && donor != nil, "Requires the pinned 3B and Qwen4 donor snapshots"))
    func vocabulary() throws {
        let layout = try CaleNativeLoader.inspectRaw3B(at: URL(fileURLWithPath: try #require(Self.path)))
        let vocab = try CaleRawVocabulary(donor: URL(fileURLWithPath: try #require(Self.donor)), layout: layout)
        #expect(try vocab.compact([32734, 74455, 248044, 248046], limit: 5) == [1280, 2460, 32734, 32735, 32737])
        #expect(throws: BasaltError.self) { try vocab.compact([32734], limit: 1) }
        #expect(throws: BasaltError.self) { try vocab.compact([248319], limit: 1) }
        for text in ["Hello .reply", "Tiranë 🇦🇱", "東京\n👩🏾‍💻", "<|im_start|>assistant\n"] {
            let ids = vocab.tokenizer.encode(text: text, addSpecialTokens: false)
            let expanded = try vocab.compact(ids, limit: 2048)
            let restored = expanded.map { layout.compactToOriginal[$0] }
            #expect(vocab.tokenizer.decode(tokenIds: restored, skipSpecialTokens: false) == text)
        }
    }
}

extension CaleRawRuntimeTests {
    @Test("CPU selection bypasses both Metal kernels")
    func cpuProjectionAndAttention() {
        Device.withDefaultDevice(.cpu) {
            #expect(!CaleRawRouter.supportsMetal)
            let x = MLXArray.ones([2, 2048]), router = MLXArray.ones([256, 2048])
            #expect(CaleRawRouter.logits(x, router).min().item(Float.self) == 2048)
            let q = MLXArray.ones([1, 16, 1, 256], dtype: .bfloat16)
            let kv = MLXArray.ones([1, 2, 9, 256], dtype: .bfloat16)
            let result = CaleRawWeights.attend(q, kv, kv)
            #expect(abs(result - 1).max().item(Float.self) < 0.01)
        }
    }

    @Test("Single-tile GQA matches the stock graph through the 32-key boundary")
    func singleTileDecode() throws {
        let model = try TinyModel.make(.qwen4Moe)
        let block = try #require(model.namedModules().compactMap { $0.1 as? Qwen4ExpSparseMoeBlock }.first)
        let head = tiled(block.gate.weight.asType(.float32), repetitions: [1, 4])
        let q = (MLXRandom.normal([1, 16, 1, 256], key: MLXRandom.key(7)) * 0.5).asType(.bfloat16)
        let k = MLXRandom.normal([1, 33, 2, 256], key: MLXRandom.key(19)).asType(.bfloat16)
        let v = (MLXRandom.normal([1, 33, 2, 256], key: MLXRandom.key(21)) * 0.25).asType(.bfloat16)
        for n in [1, 2, 8, 9, 27, 31, 32, 33] {
            let keys = k[0..., ..<n, 0..., 0...].swappedAxes(1, 2)
            let values = v[0..., ..<n, 0..., 0...].swappedAxes(1, 2)
            let stock = MLXFast.scaledDotProductAttention(queries: q, keys: keys, values: values, scale: 0.0625,
                                                          mask: MLXFast.ScaledDotProductAttentionMaskMode.none)
            let actual = CaleRawWeights.attend(q, keys, values)
            let logits = matmul(actual.asType(.float32), head.T)
            let reference = matmul(stock.asType(.float32), head.T)
            #expect(abs(actual - stock).max().item(Float.self) <= 0.002)
            #expect(abs(logits - reference).max().item(Float.self) <= 1e-3)
            #expect(logits.argMax(axis: -1).asArray(Int32.self) == reference.argMax(axis: -1).asArray(Int32.self))
        }
    }
}

extension CaleRawRuntimeTests {
    @Test
    func nextTokenPropagatesScopedErrorsAndValidatesScores() throws {
        try Device.withDefaultDevice(.cpu) {
            try withError { outer in
                #expect(throws: MLXError.self) {
                    try CaleRawGeneration.next(vocabularySize: 2) {
                        _ = matmul(MLXArray.ones([1, 2]), MLXArray.ones([3, 1]))
                        return MLXArray.ones([1, 2])
                    }
                }
                #expect(outer.firstError == nil)
            }
            #expect(throws: CancellationError.self) {
                try CaleRawGeneration.next(vocabularySize: 2) { throw CancellationError() }
            }
            for scores in [MLXArray.ones([1, 3]), MLXArray.ones([2, 1]),
                           MLXArray([Float.nan, 0]).reshaped([1, 2]),
                           MLXArray([Float.infinity, 1]).reshaped([1, 2])] {
                #expect(throws: BasaltError.self) {
                    try CaleRawGeneration.next(vocabularySize: 2) { scores }
                }
            }
            let valid = try CaleRawGeneration.next(vocabularySize: 2) {
                MLXArray([Float(-1), 2]).reshaped([1, 2])
            }
            #expect(valid == 1)
        }
    }
}
