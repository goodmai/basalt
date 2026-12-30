import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private enum RawCoreFixture {
    static func make(in directory: URL) throws -> [String: MLXArray] {
        let donor = try #require(try TinyModel.make(.qwen4Exp) as? Qwen4ExpModel)
        W49CaleFixture.seedCompactModel(donor, dtype: .bfloat16, scale: 0.1, seed: 551)
        var weights = backbone(donor)
        var router = [Float](repeating: 0, count: 8 * 64)
        for (index, winners) in [(0, 1), (3, 5), (2, 4), (6, 0)].enumerated() {
            router[winners.0 * 64 + index] = 3
            router[winners.1 * 64 + index] = 2
        }
        weights["model.language_model.layers.2.mlp.gate.weight"] = MLXArray(router, [8, 64]).asType(.bfloat16)
        var counts: [String: Int] = [:]
        for i in 0 ..< 4 {
            let layer = W49CaleFixture.layerKey(i)
            let tensors = expertBank(i)
            counts[layer] = countFloats(tensors)
            for (name, tensor) in tensors {
                weights["core_ops.\(layer).\(name)"] = tensor
            }
        }
        let ids = MLXArray((0 ..< 64).map { Int64(3 * $0 + 1) })
        for (index, key) in ["embed_corebpe_raw", "lm_head_corebpe_raw"].enumerated() {
            weights[key + ".weight"] = matrix([64, 64], index)
            weights[key + ".sub_to_orig"] = ids
        }
        try writeManifest(in: directory, counts: counts, total: countFloats(weights))
        try MLX.save(arrays: weights, url: directory.appending(component: "tiny.safetensors"))
        return weights
    }

    private static func matrix(_ shape: [Int], _ seed: Int) -> MLXArray {
        W49CaleFixture.deterministicMatrix(
            rows: shape[0], cols: shape.dropFirst().reduce(1, *), scale: 0.11, seed: seed, dtype: .bfloat16
        ).reshaped(shape)
    }

    private static func countFloats(_ weights: [String: MLXArray]) -> Int {
        weights.values.filter { $0.dtype == .float32 || $0.dtype == .bfloat16 }.reduce(0) { $0 + $1.size }
    }

    private static func expertBank(_ index: Int) -> [String: MLXArray] {
        [
            "orig_to_local": MLXArray([Int32(2), -1, 0, -1, 3, -1, 1, -1]),
            "gate_up": matrix([4, 64, 64], 101 + index),
            "down": matrix([4, 64, 32], 103 + index),
            "sh_gate": matrix([8, 64], 105 + index),
            "sh_up": matrix([8, 64], 107 + index),
            "sh_down": matrix([64, 8], 109 + index),
            "w0_A": matrix([7, 64], 111 + index),
            "w0_B": matrix([64, 7], 113 + index),
        ]
    }

    private static func backbone(_ donor: Qwen4ExpModel) -> [String: MLXArray] {
        var result: [String: MLXArray] = [:]
        for (key, tensor) in W49CaleFixture.backboneDictionary(from: donor) {
            guard key.hasPrefix("model."), !key.hasPrefix("model.embed_tokens."),
                  !key.contains(".indexer."), !key.contains(".ple."),
                  !key.contains(".layers.2.mlp.shared_expert") else { continue }
            let name = "model.language_model." + key.dropFirst(6)
            if name.hasSuffix(".input_mix_weight_down.weight") || name.hasSuffix(".input_mix_weight_up.weight")
                || name.hasSuffix(".linear_attn.in_proj_z.weight") {
                let base = String(name.dropLast(7))
                result[base + ".A"] = matrix([5, tensor.dim(1)], 47)
                result[base + ".B"] = matrix([tensor.dim(0), 5], 53)
            } else if name.hasSuffix(".conv1d.weight") {
                result[name] = contiguous(tensor.swappedAxes(1, 2))
            } else {
                result[name] = tensor
            }
        }
        return result
    }

    private static func writeManifest(in directory: URL, counts: [String: Int], total: Int) throws {
        let data = Data(TinyModel.Family.qwen4Exp.config.utf8)
        var config = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        config["kept_orig_layers"] = [0, 1, 2, 3]
        config["eos_token_id"] = 190
        let payload: [String: Any] = [
            "format": "cale_cold_standalone_rcm_bf16_v2", "file": "tiny.safetensors", "ple_enabled": false,
            "vocab_mode": "core_bpe_raw", "v_sub": 64, "router_mode": "full256_a2", "top_k": 2,
            "quantization": "none_pure_bf16", "text_config": config, "core_layer_params": counts,
            "core_kinds": counts.mapValues { _ in "hybrid_dense_routed_moe" },
            "total_real_bf16_params": total, "sh_scales": ["2": 0.0],
        ]
        let manifest = directory.appending(component: "tiny.manifest.json")
        try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys]).write(to: manifest)
    }
}

@Suite("Cale raw core, compact BPE and full-router parity (#1816)", .serialized)
struct W50CaleRawCoreTests {
    @Test(arguments: ["duplicate", "mismatch", "out-of-range", "expert", "factor", "extra"])
    func rejectsCorruptLayout(_ fault: String) throws {
        let directory = try W49CaleFixture.makeTempDir(tag: "raw-malformed")
        defer { try? FileManager.default.removeItem(at: directory) }
        var weights = try RawCoreFixture.make(in: directory)
        let input = "embed_corebpe_raw.sub_to_orig"
        let output = "lm_head_corebpe_raw.sub_to_orig"
        switch fault {
        case "duplicate":
            weights[input] = MLXArray.zeros([64], type: Int64.self)
            weights[output] = weights[input]
        case "mismatch":
            weights[output] = MLXArray((0 ..< 64).map(Int64.init))
        case "out-of-range":
            weights[input] = MLXArray((193 ..< 257).map(Int64.init))
            weights[output] = weights[input]
        case "expert":
            weights["core_ops.L01.orig_to_local"] = MLXArray([Int32(2), -1, 0, -1, 3, -1, 0, -1])
        case "factor":
            let key = try #require(weights.keys.first { $0.hasSuffix(".in_proj_z.A") })
            weights[key] = try #require(weights[key]).T
        default:
            weights["unused"] = MLXArray([Int32(1)])
        }
        try MLX.save(arrays: weights, url: directory.appending(component: "tiny.safetensors"))
        #expect(throws: BasaltError.self) {
            _ = try Qwen4ExpModel.loadCale(from: directory)
        }
    }

    @Test
    func standaloneDispatchRequiresDonor() throws {
        let directory = try W49CaleFixture.makeTempDir(tag: "raw-donor")
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(try CaleNativeLoader.rawCoreType(at: directory) == nil)
        _ = try RawCoreFixture.make(in: directory)
        let layout = MLXInferenceEngine.resolveCheckpointLayout(at: directory)
        #expect(layout.hasConfig)
        #expect(layout.modelType == Qwen4ExpModel.modelType)
        #expect(throws: BasaltError.self) { try CaleNativeLoader.checkDonorFiles(in: directory) }
        let target = directory.appending(component: "config.json")
        try Data("{}".utf8).write(to: target)
        #expect(try CaleNativeLoader.rawCoreType(at: directory) == nil)
    }

    @Test
    func staleExpertMapRejectedOnReopen() throws {
        let directory = try W49CaleFixture.makeTempDir(tag: "raw-map-reopen")
        defer { try? FileManager.default.removeItem(at: directory) }
        var weights = try RawCoreFixture.make(in: directory)
        let layout = try CaleNativeLoader.inspectLayout(at: directory)
        try #require(layout.rawCore?.topK == 2)
        weights["core_ops.L01.orig_to_local"] = MLXArray([Int32(1), -1, 0, -1, 3, -1, 2, -1])
        try MLX.save(arrays: weights, url: directory.appending(component: "tiny.safetensors"))
        let updated = try CaleNativeLoader.inspectLayout(at: directory)
        try #require(updated.rawCore != layout.rawCore)
        #expect(throws: BasaltError.self) {
            _ = try CaleNativeLoader.loadBucketedLayers(from: directory, layout: layout, scope: .checkpoint)
        }
        let payload = try CaleNativeLoader.loadBucketedLayers(from: directory, layout: updated, scope: .checkpoint)
        defer { payload.close() }
        #expect(!payload.backboneWeights.isEmpty)
    }

    @Test
    func fullAndCachedLogitsAgree() throws {
        let directory = try W49CaleFixture.makeTempDir(tag: "raw-forward")
        defer { try? FileManager.default.removeItem(at: directory) }
        _ = try RawCoreFixture.make(in: directory)
        let model = try Qwen4ExpModel.loadCale(from: directory).model
        model.train(false)
        let cache = try model.newCache(parameters: nil)
        try #require(cache.count == 4)
        #expect(cache.prefix(3).allSatisfy { $0 is Qwen4GDNCache })
        #expect(cache[3] is KVCacheSimple)
        let tokens = MLXArray([Int32(1), 7, 10, 25, 16, 43, 82, 133, 34, 28, 37, 61]).reshaped(1, 12)
        let reference = model(tokens, cache: nil).asType(.float32)
        let first = model(tokens[0..., ..<8], cache: cache)
        let next = model(tokens[0..., 8 ..< 11], cache: cache)
        let last = model(tokens[0..., 11...], cache: cache)
        let output = concatenated([first, next, last], axis: 1).asType(.float32)
        try #require(output.shape == [1, 12, 256])
        try #require(reference.shape == output.shape)
        let referenceIDs = argMax(reference, axis: -1).asArray(Int32.self)
        #expect(referenceIDs.allSatisfy { $0 >= 1 && $0 <= 190 && $0 % 3 == 1 })
        #expect(argMax(output, axis: -1).asArray(Int32.self) == referenceIDs)
        #expect(abs(output - reference).max().item(Float.self) < 0.02)
        #expect(cache.allSatisfy { $0.offset == 12 })
    }

    @Test
    func standaloneCoreLoadsEveryBranch() throws {
        let directory = try W49CaleFixture.makeTempDir(tag: "raw")
        defer { try? FileManager.default.removeItem(at: directory) }
        let weights = try RawCoreFixture.make(in: directory)
        let loaded = try Qwen4ExpModel.loadCale(from: directory)
        let model = loaded.model
        #expect(loaded.summary.attachedLayerIndices == [0, 1, 2, 3])
        #expect(loaded.payload.bucketedLayers.isEmpty)
        let modules = model.namedModules()
        #expect(modules.filter { $0.1 is CaleHybridMoE }.count == 4)
        #expect(modules.filter { $0.1 is Qwen4MLP }.count == 3)
        #expect(!modules.contains { $0.1 is Qwen4QSAIndexer })
        let embedding = try #require(model.model.embedTokens as? CaleCompactEmbedding)
        let head = try #require(model.lmHead as? CaleCompactHead)
        let source = try #require(weights["embed_corebpe_raw.weight"])
        let tokens = MLXArray([Int32(1), 0, 7, 190])
        let ids = MLXArray([Int32(0), 0, 2, 63])
        let hidden = embedding(tokens)
        #expect(hidden.asArray(Float.self) == source[ids].asArray(Float.self))
        let logits = head(hidden)
        #expect(logits.shape == [4, 256])
        let reference = matmul(hidden, try #require(weights["lm_head_corebpe_raw.weight"]).T)
        #expect(logits[0..., head.originalIDs].asArray(Float.self) == reference.asArray(Float.self))
        #expect(logits[0..., 0].max().item(Float.self) == -1e9)
    }

    @Test
    func prunedRoutesRetainOriginalMass() throws {
        try verifyPrunedRoutes()
    }

    @Test
    func prunedRoutesRetainOriginalMassOnCPU() throws {
        try Device.withDefaultDevice(.cpu) {
            try verifyPrunedRoutes()
        }
    }

    private func verifyPrunedRoutes() throws {
        let directory = try W49CaleFixture.makeTempDir(tag: "raw-route")
        defer { try? FileManager.default.removeItem(at: directory) }
        _ = try RawCoreFixture.make(in: directory)
        let model = try Qwen4ExpModel.loadCale(from: directory).model
        let branch = try #require(model.model.layers[2].mlp as? CaleHybridMoE)
        #expect(branch.external == nil)
        try #require(branch.gateUp.dtype == .bfloat16 && branch.down.dtype == .bfloat16)
        let x = MLXArray((0 ..< 256).map { $0 / 64 == $0 % 64 ? Float(1) : 0 }, [4, 64]).asType(branch.router.dtype)
        let routed = branch.route(x)
        let a = sigmoid(MLXArray(Float(1))).item(Float.self)
        let b = 1 - a
        let selections: [[(Int32, Float)]] = [
            [(2, a), (0, 0)], [(0, 0), (0, 0)], [(0, a), (3, b)], [(1, a), (2, b)],
        ]
        for (r, expected) in selections.enumerated() {
            let ids = routed.indices[r].asArray(Int32.self)
            let weights = routed.weights[r].asArray(Float.self)
            try #require(ids.sorted() == expected.map(\.0).sorted())
            for (id, mass) in expected {
                let j = try #require(ids.firstIndex(of: id))
                #expect(Swift.abs(weights[j] - mass) < 1e-6)
            }
        }
        let reference = referenceOutputs(x, branch: branch, selections: selections)
        let local = MLX.where(routed.weights .> 0, routed.indices.asType(.int32), -1)
        let actual = branch(x).asType(.float32)
        let raw = CaleRawWeights.routed(
            x, local: local, scores: routed.weights, gateUp: branch.gateUp, down: branch.down
        )
        try withError { eval(actual, raw) }
        #expect(abs(actual - reference.full).max().item(Float.self) < 2e-4)
        #expect(abs(raw - reference.routed).max().item(Float.self) < 2e-4)
    }

    private func referenceOutputs(
        _ x: MLXArray, branch: CaleHybridMoE, selections: [[(Int32, Float)]]
    ) -> (routed: MLXArray, full: MLXArray) {
        var routed: [MLXArray] = []
        for (r, experts) in selections.enumerated() {
            var sum = MLXArray.zeros([1, 64], dtype: .float32)
            let row = x[r ..< r + 1]
            for (index, mass) in experts where mass > 0 {
                let pair = branch.gateUp[Int(index)]
                let gate = matmul(row, pair[..<32].T).asType(.float32)
                let up = matmul(row, pair[32...].T).asType(.float32)
                let hidden = (gate * sigmoid(gate) * up).asType(row.dtype)
                sum = sum + matmul(hidden, branch.down[Int(index)].T).asType(.float32) * mass
            }
            routed.append(sum)
        }
        let gate = matmul(x, branch.shared.gate.T).asType(.float32)
        let up = matmul(x, branch.shared.up.T).asType(.float32)
        let shared = matmul((gate * sigmoid(gate) * up).asType(x.dtype), branch.shared.down.T)
        let residual = matmul(matmul(x, branch.residual.factor.T), branch.residual.weight.T)
        let experts = concatenated(routed)
        let sum = experts + shared.asType(.float32) + residual.asType(.float32)
        return (experts, sum.asType(x.dtype).asType(.float32))
    }
}

extension W50CaleRawCoreTests {
    @Test(arguments: [1, 7])
    func rawAttentionRoundingOnCPU(steps: Int) throws {
        try Device.withDefaultDevice(.cpu) {
            let directory = try W49CaleFixture.makeTempDir(tag: "raw-rounding")
            defer { try? FileManager.default.removeItem(at: directory) }
            _ = try RawCoreFixture.make(in: directory)
            let model = try Qwen4ExpModel.loadCale(from: directory).model
            model.train(false)
            let linear = try #require(model.model.layers.first?.linearAttn)
            let full = try #require(model.model.layers.last?.selfAttn)
            try verifyRawConvolution(linear, steps: steps)
            try verifyRawFullAttention(full, rotary: model.model.rotaryEmb, steps: steps)
        }
    }

    private func verifyRawConvolution(_ linear: Qwen4GatedDeltaNet, steps: Int) throws {
        let prior = linear.convKernelSize - 1
        let input = W49CaleFixture.deterministicMatrix(
            rows: steps + prior, cols: linear.convDim, scale: 1.7, seed: 201, dtype: .bfloat16
        ).expandedDimensions(axis: 0)
        let actual = linear.computeConvAndQKV(
            qkv: input[0..., prior..., 0...], convState: input[0..., ..<prior, 0...],
            batch: 1, seqLen: steps, dtype: .bfloat16
        )
        let kernel = linear.conv1d.weight.squeezed(axis: 2).T.asType(.float32)
        let raw = steps == 1
            ? (input.asType(.float32) * kernel).sum(axis: 1, keepDims: true)
            : linear.conv1d(input).asType(.float32)
        let parts = MLX.split(silu(raw).asType(.bfloat16), indices: [linear.keyDim, 2 * linear.keyDim], axis: -1)
        func unit(_ part: MLXArray) -> MLXArray {
            let f = part.reshaped(1, steps, linear.numKHeads, linear.headKDim).asType(.float32)
            return (f * rsqrt((f * f).sum(axis: -1, keepDims: true) + 1e-6)).asType(.bfloat16)
        }
        let query = unit(parts[0]) * (1 / Float(linear.headKDim).squareRoot())
        try withError { eval(actual.q, actual.k, actual.v, actual.nextState) }
        #expect(actual.q.dtype == .bfloat16)
        #expect(actual.q.asArray(Float.self) == query.asArray(Float.self))
        #expect(actual.k.asArray(Float.self) == unit(parts[1]).asArray(Float.self))
        #expect(actual.v.asArray(Float.self) == parts[2].asArray(Float.self))
        #expect(actual.nextState.asArray(Float.self) == input[0..., steps..., 0...].asArray(Float.self))
    }

    private func verifyRawFullAttention(_ full: Qwen4Attention, rotary: Qwen4RotaryEmbedding, steps: Int) throws {
        let x = W49CaleFixture.deterministicMatrix(
            rows: steps, cols: 64, scale: 2.3, seed: 313, dtype: .bfloat16
        ).expandedDimensions(axis: 0)
        let positions = MLXArray(23 ..< 23 + steps).asType(.int32).reshaped(1, steps)
        let phase = rotary.cosSin(positions: positions, dtype: .float32)
        let width = full.headDim
        let (q, gate) = full.qProj(x).reshaped(1, steps, full.numHeads, 2 * width).split(axis: -1)
        let k = full.kProj(x).reshaped(1, steps, full.numKVHeads, width)
        let v = full.vProj(x).reshaped(1, steps, full.numKVHeads, width).swappedAxes(1, 2)
        func rotate(_ input: MLXArray) -> MLXArray {
            let heads = input.swappedAxes(1, 2)
            let prefix = heads[.ellipsis, ..<rotary.rotaryDim].asType(.float32)
            let rotated = prefix * phase.cos + Qwen4RotaryEmbedding.rotateHalf(prefix) * phase.sin
            return concatenated([rotated.asType(.bfloat16), heads[.ellipsis, rotary.rotaryDim...]], axis: -1)
        }
        let attended = MLXFast.scaledDotProductAttention(
            queries: rotate(full.qNorm(q)), keys: rotate(full.kNorm(k)), values: v,
            scale: full.scale, mask: steps == 1 ? .none : .causal
        )
        let gated = attended.swappedAxes(1, 2).asType(.float32) * sigmoid(gate.asType(.float32))
        let expected = full.oProj(gated.asType(.bfloat16).reshaped(1, steps, full.numHeads * width))
        let actual = try withError {
            let result = full(x, cos: phase.cos, sin: phase.sin, cache: nil)
            eval(result, expected)
            return result
        }
        try #require(actual.shape == expected.shape && actual.dtype == expected.dtype)
        #expect(actual.asArray(Float.self) == expected.asArray(Float.self))
    }
}
