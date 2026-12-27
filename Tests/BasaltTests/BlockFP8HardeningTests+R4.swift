import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

extension BlockFP8HardeningTests {
    @Test("R3 H1: Mixed fp32 bias rounds to activation dtype in BF16/FP16 GEMV matching M9 and stock, and init rejects integer bias")
    func mixedFp32BiasMatchesStockAndInitRejectsIntegerBias() throws {
        let badW = MLXArray([UInt8](repeating: 0x38, count: 2 * 16), [2, 16])
        let badS = MLXArray([Float(1.0)], [1])
        #expect(throws: BasaltError.self) {
            _ = try BlockFP8Linear(
                weight: badW, weightScaleInv: badS, bias: MLXArray([Int32(1), 2]), blockM: 0, blockN: 0
            )
        }

        let dtypes: [DType] = [.bfloat16, .float16]
        let widths = [16, 17]
        let bias = MLXArray([Float(0.0), Float(-0.9998)])
        for dtype in dtypes {
            for k in widths {
                var wBytes = [UInt8](repeating: 0x00, count: 2 * k)
                wBytes[k] = 0x38
                let w = MLXArray(wBytes, [2, k])
                let s = MLXArray([Float(1.0)], [1])
                let layer = try BlockFP8Linear(weight: w, weightScaleInv: s, bias: bias, blockM: 0, blockN: 0)
                var xRow = [Float](repeating: 0.0, count: k)
                xRow[0] = 1.0
                for m in [1, 8, 9] {
                    let x = MLXArray(Array(repeating: xRow, count: m).flatMap { $0 }, [m, k]).asType(dtype)
                    let actual = layer(x)
                    let wRef = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
                        w, scaleInv: s, blockSize: nil, dtype: dtype
                    )
                    let expected = MLX.matmul(x, wRef.T) + bias.asType(dtype)
                    eval(actual, expected)
                    let actArr = actual.asType(.float32).flattened().asArray(Float.self)
                    let expArr = expected.asType(.float32).flattened().asArray(Float.self)
                    try #require(actArr.count == m * 2 && expArr.count == m * 2)
                    for idx in 0 ..< actArr.count {
                        #expect(actArr[idx] == 0.0, "\(dtype) K=\(k) M=\(m) idx=\(idx)")
                        #expect(actArr[idx] == expArr[idx], "\(dtype) K=\(k) M=\(m) idx=\(idx)")
                    }
                    let actArg = argMax(actual, axis: -1).asType(.int32).flattened().asArray(Int32.self)
                    let expArg = argMax(expected, axis: -1).asType(.int32).flattened().asArray(Int32.self)
                    #expect(actArg == expArg)
                }
            }
        }
    }

    private static func saveTinyQwen35FP8(to dir: URL) throws -> (Qwen35TextConfiguration, [String: MLXArray]) {
        let cfgJSON = """
            {"model_type":"qwen3_5_text","torch_dtype":"float32","hidden_size":64,"num_hidden_layers":1,
             "intermediate_size":128,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,
             "linear_num_value_heads":2,"linear_num_key_heads":2,"linear_key_head_dim":16,"linear_value_head_dim":16,
             "linear_conv_kernel_dim":4,"rms_norm_eps":1e-6,"vocab_size":64,"max_position_embeddings":64,
             "full_attention_interval":1,"tie_word_embeddings":false,"partial_rotary_factor":0.25,
             "quantization_config":{"activation_scheme":"dynamic","fmt":"e4m3","quant_method":"fp8",
              "weight_block_size":[32,32]}}
            """
        let cfgData = Data(cfgJSON.utf8)
        try cfgData.write(to: dir.appending(component: "config.json"))
        let textCfg = try JSONDecoder.json5().decode(Qwen35TextConfiguration.self, from: cfgData)
        var checkpoint: [String: MLXArray] = [:]
        var refWeights: [String: MLXArray] = [:]
        for (key, tensor) in Qwen35TextModel(textCfg).parameters().flattened() {
            if key.hasSuffix(".weight"), tensor.ndim == 2, !key.contains("embed_tokens") {
                let (rows, cols) = (tensor.dim(0), tensor.dim(1))
                let stem = String(key.dropLast(".weight".count))
                let (sr, sc) = ((rows + 31) / 32, (cols + 31) / 32)
                checkpoint[key] = MLXArray([UInt8](repeating: 0x38, count: rows * cols), [rows, cols])
                checkpoint[stem + ".weight_scale_inv"] = MLXArray([Float](repeating: 0.25, count: sr * sc), [sr, sc])
                refWeights[key] = MLXArray([Float](repeating: 0.25, count: rows * cols), [rows, cols])
            } else {
                let cast = tensor.asType(.float32)
                checkpoint[key] = cast
                refWeights[key] = cast
            }
        }
        try save(arrays: checkpoint, metadata: ["format": "pt"], url: dir.appending(component: "model.safetensors"))
        return (textCfg, refWeights)
    }

    @Test("R3 H2: Qwen35TextModel untied FP8 lm_head stays dense so Qwen35MTPDraftModel.useDraftHead preserves scale parity")
    func qwen35UntiedLMHeadStaysDenseAndSupportsUseDraftHead() async throws {
        let dir = try BlockFP8HardeningFixtures.makeTempDir("r3-h2-qwen35")
        defer { try? FileManager.default.removeItem(at: dir) }
        let (textCfg, refWeights) = try Self.saveTinyQwen35FP8(to: dir)

        let container = try #require(
            try await HFBlockFP8NativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader())
        )
        let refModel = Qwen35TextModel(textCfg)
        try refModel.update(parameters: ModuleParameters.unflattened(refWeights), verify: [.all])
        try refModel.prepare()
        eval(refModel)
        let prompt: [Int32] = [1, 2, 3]
        let refLogits = refModel(MLXArray(prompt).reshaped(1, -1), cache: try refModel.newCache(parameters: nil)).asType(.float32)
        eval(refLogits)
        let refFlat = refLogits.flattened().asArray(Float.self)

        let result = try await container.perform { ctx -> (Bool, Int, Bool, Float, Float) in
            let leaves = ctx.model.leafModules().flattened()
            let lmHead = leaves.first { $0.0 == "lm_head" }?.1
            let lmHeadPlain = (lmHead as? Linear).map { type(of: $0) == Linear.self } ?? false
            let fp8Count = leaves.compactMap { $0.1 as? BlockFP8Linear }.count
            let drafter = Qwen35MTPDraftModel(textCfg)
            let draftedOK = drafter.useDraftHead(of: ctx.model, bits: 4, groupSize: 64)
            let qHead = try #require(drafter.draftHead)
            let qOut = qHead(MLXArray.ones([1, 64], dtype: .float32)).asType(.float32)
            let expectedHead = MLXArray([Float](repeating: 16.0, count: 64), [1, 64])
            let logits = ctx.model(MLXArray(prompt).reshaped(1, -1), cache: try ctx.model.newCache(parameters: nil)).asType(.float32)
            eval(qOut, expectedHead, logits)
            let headDiff = try BlockFP8TestFixtures.maxAbsDiff(qOut.flattened().asArray(Float.self), expectedHead.flattened().asArray(Float.self))
            let logitDiff = try BlockFP8TestFixtures.maxAbsDiff(logits.flattened().asArray(Float.self), refFlat)
            return (lmHeadPlain, fp8Count, draftedOK, headDiff, logitDiff)
        }
        #expect(result.0 && result.1 > 0 && result.2)
        #expect(result.3 < 1e-3 && result.4 < 1e-4)
    }
}

extension BlockFP8HardeningTests {
    @Test("R3 M1: Competing .weight_scale and .weight_scale_inv aliases are rejected across shards and within one shard")
    func competingScaleAliasesRejectedAcrossAllShardArrangements() async throws {
        let stem = "model.layers.0.self_attn.q_proj"
        let invKey = stem + ".weight_scale_inv"
        let plainKey = stem + ".weight_scale"
        let arrangements = ["local-plain-remote-inv", "same-shard", "local-inv-remote-plain"]
        for mode in arrangements {
            let dir = try BlockFP8HardeningFixtures.makeTempDir("r3-m1-\(mode)")
            defer { try? FileManager.default.removeItem(at: dir) }
            let built = try BlockFP8HardeningFixtures.saveTinyQwen3(to: dir, blockSize: [16, 16])
            var s0 = built.allCheckpoint
            let rawInv = s0.removeValue(forKey: invKey)
            let invScale = try #require(rawInv)
            let plainScale = MLXArray.ones(invScale.shape, dtype: .float32) * Float(99.0)
            var s1: [String: MLXArray] = [:]
            if mode == "local-plain-remote-inv" {
                s0[plainKey] = plainScale
                s1[invKey] = invScale
            } else if mode == "same-shard" {
                s0[plainKey] = plainScale
                s0[invKey] = invScale
            } else {
                s0[invKey] = invScale
                s1[plainKey] = plainScale
            }
            var weightMap: [String: String] = [:]
            for key in s0.keys { weightMap[key] = "model-00001-of-00002.safetensors" }
            for key in s1.keys { weightMap[key] = "model-00002-of-00002.safetensors" }
            try save(arrays: s0, metadata: ["format": "pt"], url: dir.appending(component: "model-00001-of-00002.safetensors"))
            if !s1.isEmpty {
                try save(arrays: s1, metadata: ["format": "pt"], url: dir.appending(component: "model-00002-of-00002.safetensors"))
                try BlockFP8HardeningFixtures.writeIndex(weightMap: weightMap, to: dir)
            }
            await #expect(throws: BasaltError.self) {
                _ = try await HFBlockFP8NativeLoader.load(from: dir, tokenizerLoader: ByteTokenizerLoader())
            }
        }
    }

    @Test("R3 M2: Rejected BlockFP8Linear.update leaves buffers, layout, and outputs unchanged under all verify modes")
    func rejectedUpdateLeavesBuffersLayoutAndOutputsUnchanged() throws {
        let origW = MLXArray([UInt8](repeating: 0x38, count: 16 * 16), [16, 16])
        let origS = MLXArray([Float(0.5)], [1, 1])
        let layer = try BlockFP8Linear(weight: origW, weightScaleInv: origS, bias: nil, blockM: 16, blockN: 16)
        let x = MLXArray.ones([1, 16], dtype: .float32)
        let beforeOut = layer(x)
        eval(beforeOut)
        let expectedOut = beforeOut.flattened().asArray(Float.self)
        let origLayout = layer.layout

        let changedW = MLXArray([UInt8](repeating: 0x40, count: 16 * 16), [16, 16])
        let changedS = MLXArray([Float(2.0)], [1, 1])
        let extra = MLXArray([Float(1.0)], [1])
        #expect(throws: UpdateError.self) {
            try layer.update(
                parameters: ModuleParameters.unflattened(["weight": changedW, "weight_scale_inv": changedS, "extra": extra]),
                verify: [.all]
            )
        }

        let grownW = MLXArray([UInt8](repeating: 0x40, count: 32 * 16), [32, 16])
        let grownS = MLXArray([Float(2.0), Float(2.0)], [2, 1])
        #expect(throws: UpdateError.self) {
            try layer.update(
                parameters: ModuleParameters.unflattened(["weight": grownW, "weight_scale_inv": grownS, "extra": extra]),
                verify: [.noUnusedKeys]
            )
        }

        #expect(throws: UpdateError.self) {
            try layer.update(
                parameters: ModuleParameters.unflattened(["weight": changedW, "bias": MLXArray.ones([16], dtype: .float32)]),
                verify: .none
            )
        }

        eval(layer.weight, layer.weightScaleInv)
        let afterOut = layer(x)
        eval(afterOut)
        #expect(layer.layout == origLayout)
        #expect(layer.weight.shape == [16, 16] && layer.weightScaleInv.shape == [1, 1])
        #expect(layer.weight.flattened().asArray(UInt8.self).allSatisfy { $0 == 0x38 })
        #expect(layer.weightScaleInv.flattened().asArray(Float.self) == [0.5])
        #expect(afterOut.flattened().asArray(Float.self) == expectedOut)
    }
}
