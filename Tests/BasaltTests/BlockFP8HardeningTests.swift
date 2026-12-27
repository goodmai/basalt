import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

enum BlockFP8HardeningFixtures {
    static func makeTempDir(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appending(component: "basalt-bfp8-h-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func saveTinyQwen3(
        to dir: URL,
        blockSize: [Int]
    ) throws -> (configData: Data, refWeights: [String: MLXArray], allCheckpoint: [String: MLXArray]) {
        let baseData = Data(TinyModel.Family.qwen3Small.config.utf8)
        var json = try #require(try JSONSerialization.jsonObject(with: baseData) as? [String: Any])
        json["model_type"] = "qwen3"
        json["torch_dtype"] = "float32"
        json["quantization_config"] = [
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "weight_block_size": blockSize,
            "modules_to_not_convert": ["lm_head"],
        ] as [String: Any]
        let configData = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
        try configData.write(to: dir.appending(component: "config.json"))

        let baseModel = try TinyModel.make(.qwen3Small)
        let params = Dictionary(uniqueKeysWithValues: baseModel.parameters().flattened())
        var checkpoint: [String: MLXArray] = [:]
        var refWeights: [String: MLXArray] = [:]
        for key in params.keys.sorted() {
            guard let tensor = params[key] else { continue }
            let isLinear = key.hasSuffix(".weight") && tensor.ndim == 2 && !key.contains("embed_tokens") && !key.hasPrefix("lm_head")
            if isLinear {
                let rows = tensor.dim(0)
                let cols = tensor.dim(1)
                let bm = min(blockSize[0], rows)
                let bn = min(blockSize[1], cols)
                let sr = (rows + bm - 1) / bm
                let sc = (cols + bn - 1) / bn
                let codes = MLXArray([UInt8](repeating: 0x38, count: rows * cols), [rows, cols])
                let scale = MLXArray([Float](repeating: 0.25, count: sr * sc), [sr, sc])
                let stem = String(key.dropLast(".weight".count))
                checkpoint[key] = codes
                checkpoint[stem + ".weight_scale_inv"] = scale
                refWeights[key] = MLXArray([Float](repeating: 0.25, count: rows * cols), [rows, cols])
            } else {
                let cast = tensor.asType(.float32)
                checkpoint[key] = cast
                refWeights[key] = cast
            }
        }
        return (configData, refWeights, checkpoint)
    }

    static func writeIndex(weightMap: [String: String], to dir: URL) throws {
        let payload: [String: Any] = ["metadata": [:], "weight_map": weightMap]
        let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
        try data.write(to: dir.appending(component: "model.safetensors.index.json"))
    }

    static func saveTinyGemma3nFP8(to dir: URL) throws -> (configData: Data, refWeights: [String: MLXArray]) {
        let cfgJSON = """
            {"model_type":"gemma3n","torch_dtype":"float32","hidden_size":16,"num_hidden_layers":2,
             "intermediate_size":32,"num_attention_heads":2,"head_dim":8,"rms_norm_eps":1e-6,
             "vocab_size":32,"num_key_value_heads":1,"num_kv_shared_layers":0,"vocab_size_per_layer_input":32,
             "sliding_window":8,"max_position_embeddings":32,"rope_local_base_freq":10000,"rope_theta":10000,
             "final_logit_softcapping":30.0,"hidden_size_per_layer_input":8,"altup_num_inputs":2,
             "altup_correct_scale":true,"altup_active_idx":0,"laurel_rank":4,
             "layer_types":["sliding_attention","full_attention"],
             "quantization_config":{"activation_scheme":"dynamic","fmt":"e4m3","quant_method":"fp8",
              "modules_to_not_convert":["lm_head"]}}
            """
        let configData = Data(cfgJSON.utf8)
        try configData.write(to: dir.appending(component: "config.json"))
        let baseModel = Gemma3nTextModel(config: try JSONDecoder.json5().decode(Gemma3nTextConfiguration.self, from: configData))
        let params = Dictionary(uniqueKeysWithValues: baseModel.parameters().flattened())
        var checkpoint: [String: MLXArray] = [:]
        var refWeights: [String: MLXArray] = [:]
        for key in params.keys.sorted() {
            guard let tensor = params[key] else { continue }
            let isAltupCoef = key.hasSuffix(".altup.prediction_coefs.weight") || key.hasSuffix(".altup.correction_coefs.weight")
            let isLinear2D = key.hasSuffix(".weight") && tensor.ndim == 2 && !key.contains("embed_tokens") && !key.hasPrefix("lm_head")
            if isAltupCoef || isLinear2D {
                let stem = String(key.dropLast(".weight".count))
                let count = tensor.dim(0) * tensor.dim(1)
                checkpoint[key] = MLXArray([UInt8](repeating: 0x38, count: count), tensor.shape)
                checkpoint[stem + ".weight_scale_inv"] = MLXArray([Float(0.5)], [1])
                refWeights[key] = MLXArray([Float](repeating: 0.5, count: count), tensor.shape)
            } else {
                let cast = tensor.asType(.float32)
                checkpoint[key] = cast
                refWeights[key] = cast
            }
        }
        try save(arrays: checkpoint, metadata: ["format": "pt"], url: dir.appending(component: "model.safetensors"))
        return (configData, refWeights)
    }
}

@Suite("BlockFP8Linear & Loader Adversarial Hardening (#1214)", .serialized)
struct BlockFP8HardeningTests {
    @Test("H1: Oversized weight_block_size including 2^32 and Int.max on both axes bounds to tensor dims without UInt32 trap")
    func oversizedBlockSizeBoundsSafelyThroughLayerAndLoader() async throws {
        let oversizedAxes: [[Int]] = [
            [4_294_967_296, 16],
            [16, 4_294_967_296],
            [Int.max, 16],
            [16, Int.max],
            [Int.max, Int.max],
        ]
        for pair in oversizedAxes {
            let w = MLXArray([UInt8](repeating: 0x38, count: 2 * 16), [2, 16])
            let s = MLXArray([Float(0.5)], [1, 1])
            let layer = try BlockFP8Linear(weight: w, weightScaleInv: s, bias: nil, blockM: pair[0], blockN: pair[1])
            #expect(layer.blockM == 2)
            #expect(layer.blockN == 16)
            let x = MLXArray.ones([1, 16], dtype: .float32)
            let out = layer(x)
            eval(out)
            let vals = out.flattened().asArray(Float.self)
            try #require(vals.count == 2)
            #expect(abs(vals[0] - 8.0) < 1e-4 && abs(vals[1] - 8.0) < 1e-4)
        }

        let dir = try BlockFP8HardeningFixtures.makeTempDir("h1-intmax")
        defer { try? FileManager.default.removeItem(at: dir) }
        let built = try BlockFP8HardeningFixtures.saveTinyQwen3(to: dir, blockSize: [Int.max, Int.max])
        try save(arrays: built.allCheckpoint, metadata: ["format": "pt"], url: dir.appending(component: "model.safetensors"))
        let container = try #require(
            try await HFBlockFP8NativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader())
        )
        let ok = try await container.perform { ctx -> Bool in
            let logits = ctx.model(MLXArray([Int32(1), 2, 3]).reshaped(1, -1), cache: try ctx.model.newCache(parameters: nil))
            eval(logits)
            return !(isNaN(logits) .|| isInf(logits)).any().item(Bool.self)
        }
        #expect(ok)
    }

    @Test("H2: Low-precision BF16/FP16 GEMV rounds scaled weights to T before MAC matching stock/prefill on cancellation counterexample")
    func lowPrecisionGemvMatchesStockRoundingAcrossModesAndShapes() throws {
        let dtypes: [DType] = [.bfloat16, .float16]
        let widths = [16, 17]
        let modes: [(String, Int, Int, [Int], HFWeightBlockSize?)] = [
            ("block2D", 16, 16, [1, 2], HFWeightBlockSize(rows: 16, cols: 16)),
            ("perChannel", 0, 0, [2], nil),
            ("perTensor", 0, 0, [1], nil),
        ]
        for dtype in dtypes {
            let expectedRow1: Float = dtype == .bfloat16 ? 0.25 : 0.0625
            for k in widths {
                var wBytes = [UInt8](repeating: 0x00, count: 2 * k)
                wBytes[k] = 0x38
                wBytes[k + 1] = 0x3C
                let w = MLXArray(wBytes, [2, k])

                var xRow = [Float](repeating: 0, count: k)
                xRow[0] = -1536
                xRow[1] = 1024

                for (label, bm, bn, baseScaleShape, refBlock) in modes {
                    let scaleShape = label == "block2D" ? [1, (k + bn - 1) / bn] : baseScaleShape
                    let sCount = scaleShape.reduce(1, *)
                    let s = MLXArray([Float](repeating: 0.1, count: sCount), scaleShape)
                    let layer = try BlockFP8Linear(weight: w, weightScaleInv: s, bias: nil, blockM: bm, blockN: bn)
                    for m in [1, 2, 8, 9] {
                        let xHost = Array(repeating: xRow, count: m).flatMap { $0 }
                        let x = MLXArray(xHost, [m, k]).asType(dtype)
                        let actual = layer(x)
                        let ref = try HFExternalQuantImporter.dequantizeStandaloneFP8E4M3(
                            w, scaleInv: s, blockSize: refBlock, dtype: dtype
                        )
                        let expected = MLX.matmul(x, ref.T)
                        eval(actual, expected)
                        let actArr = actual.asType(.float32).flattened().asArray(Float.self)
                        let expArr = expected.asType(.float32).flattened().asArray(Float.self)
                        try #require(actArr.count == m * 2 && expArr.count == m * 2)
                        for row in 0 ..< m {
                            #expect(actArr[row * 2] == 0.0, "\(dtype) K=\(k) \(label) M=\(m)")
                            #expect(abs(actArr[row * 2 + 1] - expectedRow1) < 1e-4, "\(dtype) K=\(k) \(label) M=\(m)")
                            #expect(abs(actArr[row * 2 + 1] - expArr[row * 2 + 1]) < 1e-4, "\(dtype) K=\(k) \(label) M=\(m)")
                        }
                        let actArg = argMax(actual, axis: -1).asType(.int32).flattened().asArray(Int32.self)
                        let expArg = argMax(expected, axis: -1).asType(.int32).flattened().asArray(Int32.self)
                        #expect(actArg == expArg && actArg.allSatisfy { $0 == 1 })
                    }
                }
            }
        }
    }

    @Test("H3: Split-shard FP8 vs dense duplicates and alias collisions are rejected in both orders")
    func splitShardCollisionsRejectedInBothOrdersAndAlias() async throws {
        let targetKey = "model.layers.0.self_attn.q_proj.weight"
        let scaleKey = "model.layers.0.self_attn.q_proj.weight_scale_inv"
        for fp8First in [true, false] {
            let dir = try BlockFP8HardeningFixtures.makeTempDir("h3-dup-\(fp8First)")
            defer { try? FileManager.default.removeItem(at: dir) }
            let built = try BlockFP8HardeningFixtures.saveTinyQwen3(to: dir, blockSize: [16, 16])
            var s0 = built.allCheckpoint
            let (rawW, rawS) = (s0.removeValue(forKey: targetKey), s0.removeValue(forKey: scaleKey))
            let (fp8W, fp8S, denseW) = (try #require(rawW), try #require(rawS), try #require(built.refWeights[targetKey]))
            var s1: [String: MLXArray] = [:]
            if fp8First {
                (s0[targetKey], s0[scaleKey], s1[targetKey]) = (fp8W, fp8S, denseW)
            } else {
                (s0[targetKey], s1[targetKey], s1[scaleKey]) = (denseW, fp8W, fp8S)
            }
            try save(arrays: s0, metadata: ["format": "pt"], url: dir.appending(component: "model-00001-of-00002.safetensors"))
            try save(arrays: s1, metadata: ["format": "pt"], url: dir.appending(component: "model-00002-of-00002.safetensors"))
            await #expect(throws: BasaltError.self) {
                _ = try await HFBlockFP8NativeLoader.load(from: dir, tokenizerLoader: ByteTokenizerLoader())
            }
        }
        let aliasDir = try BlockFP8HardeningFixtures.makeTempDir("h3-alias")
        defer { try? FileManager.default.removeItem(at: aliasDir) }
        let aliasBuilt = try BlockFP8HardeningFixtures.saveTinyQwen3(to: aliasDir, blockSize: [16, 16])
        var a0 = aliasBuilt.allCheckpoint
        let (rawAW, rawAS) = (a0.removeValue(forKey: targetKey), a0.removeValue(forKey: scaleKey))
        let (aFp8W, aFp8S, aDenseW) = (try #require(rawAW), try #require(rawAS), try #require(aliasBuilt.refWeights[targetKey]))
        a0[targetKey] = aDenseW
        let a1: [String: MLXArray] = ["layers.0.self_attn.q_proj.weight": aFp8W, "layers.0.self_attn.q_proj.weight_scale_inv": aFp8S]
        try save(arrays: a0, metadata: ["format": "pt"], url: aliasDir.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: a1, metadata: ["format": "pt"], url: aliasDir.appending(component: "model-00002-of-00002.safetensors"))
        await #expect(throws: BasaltError.self) {
            _ = try await HFBlockFP8NativeLoader.load(from: aliasDir, tokenizerLoader: ByteTokenizerLoader())
        }
    }
}

extension BlockFP8HardeningTests {
    @Test("H3: Stale unindexed local scale in shard 0 does not override indexed scale in shard 1")
    func staleUnindexedLocalScaleDoesNotOverrideIndexedScale() async throws {
        let scaleKey = "model.layers.0.self_attn.q_proj.weight_scale_inv"
        let staleDir = try BlockFP8HardeningFixtures.makeTempDir("h3-stale-scale")
        defer { try? FileManager.default.removeItem(at: staleDir) }
        let staleBuilt = try BlockFP8HardeningFixtures.saveTinyQwen3(to: staleDir, blockSize: [16, 16])
        var st0 = staleBuilt.allCheckpoint
        let rawRealScale = st0.removeValue(forKey: scaleKey)
        let realScale = try #require(rawRealScale)
        let bogusScale = MLXArray.ones(realScale.shape, dtype: .float32) * Float(99.0)
        var weightMap: [String: String] = [:]
        for key in st0.keys { weightMap[key] = "model-00001-of-00002.safetensors" }
        weightMap[scaleKey] = "model-00002-of-00002.safetensors"
        st0[scaleKey] = bogusScale
        try save(arrays: st0, metadata: ["format": "pt"], url: staleDir.appending(component: "model-00001-of-00002.safetensors"))
        try save(arrays: [scaleKey: realScale], metadata: ["format": "pt"], url: staleDir.appending(component: "model-00002-of-00002.safetensors"))
        try BlockFP8HardeningFixtures.writeIndex(weightMap: weightMap, to: staleDir)

        let staleContainer = try await HFBlockFP8NativeLoader.load(from: staleDir, tokenizerLoader: ByteTokenizerLoader())
        let loadedScaleVal = await staleContainer.perform { ctx -> Float? in
            let leaves = Dictionary(ctx.model.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
            guard let fp8 = leaves["model.layers.0.self_attn.q_proj"] as? BlockFP8Linear else { return nil }
            eval(fp8.weightScaleInv)
            return fp8.weightScaleInv.flattened().asArray(Float.self).first
        }
        #expect(loadedScaleVal == 0.25)
    }
    @Test("H4, M3, L1: SpectralLoRAMath dequantizes BlockFP8Linear, bad update leaves layer unchanged, and diff fails closed on NaN/mismatch")
    func spectralBaseDenseWeightAtomicUpdateAndFailClosedChecks() throws {
        let w = MLXArray([UInt8](repeating: 0x38, count: 16 * 16), [16, 16])
        let s = MLXArray([Float(0.5)], [1, 1])
        let layer = try BlockFP8Linear(weight: w, weightScaleInv: s, bias: nil, blockM: 16, blockN: 16)
        let dense = SpectralLoRAMath.baseDenseWeight(of: layer)
        eval(dense)
        let denseVals = dense.flattened().asArray(Float.self)
        try #require(denseVals.count == 256)
        #expect(denseVals.allSatisfy { abs($0 - 0.5) < 1e-5 })

        let x = MLXArray.ones([1, 16], dtype: .float32)
        let before = layer(x)
        eval(before)
        let beforeArr = before.flattened().asArray(Float.self)

        #expect(throws: BasaltError.self) {
            try layer.update(
                parameters: ModuleParameters.unflattened([
                    "weight": MLXArray.ones([16, 16], dtype: .float32),
                    "weight_scale_inv": MLXArray([Float(2.0)], [1, 1]),
                ]),
                verify: [.all]
            )
        }
        #expect(throws: BasaltError.self) {
            try layer.update(
                parameters: ModuleParameters.unflattened([
                    "weight": MLXArray([UInt8](repeating: 0x40, count: 16 * 16), [16, 16]),
                    "weight_scale_inv": MLXArray([UInt8(1)], [1, 1]),
                ]),
                verify: [.all]
            )
        }
        #expect(throws: BasaltError.self) {
            try layer.update(
                parameters: ModuleParameters.unflattened(["weight_scale_inv": MLXArray.ones([3, 3], dtype: .float32)]),
                verify: .none
            )
        }
        let after = layer(x)
        eval(after)
        let afterArr = after.flattened().asArray(Float.self)
        #expect(afterArr == beforeArr)

        #expect(throws: BasaltError.self) {
            _ = try BlockFP8TestFixtures.maxAbsDiff([Float(1.0), 2.0], [Float(1.0)])
        }
        #expect(throws: BasaltError.self) {
            _ = try BlockFP8TestFixtures.maxAbsDiff([Float.nan], [Float(0.0)])
        }
        #expect(throws: BasaltError.self) {
            _ = try BlockFP8TestFixtures.maxDecodeDiff([[Float(1.0)]], [[Float(1.0)], [Float(2.0)]])
        }
        #expect(throws: BasaltError.self) {
            _ = try BlockFP8TestFixtures.maxAbsDiff(MLXArray([Float.nan]), MLXArray([Float(0.0)]))
        }
        #expect(throws: BasaltError.self) {
            _ = try BlockFP8TestFixtures.maxAbsDiff(MLXArray([Float(1.0), 2.0]), MLXArray([Float(1.0)]))
        }
    }

    @Test("H4: Gemma3n altup prediction_coefs and correction_coefs stay dense Linear with exact stock parity under non-unit FP8 scale")
    func gemma3nAltupRawWeightConsumersStayDenseWithStockParity() async throws {
        let dir = try BlockFP8HardeningFixtures.makeTempDir("h4-gemma3n-altup")
        defer { try? FileManager.default.removeItem(at: dir) }
        let built = try BlockFP8HardeningFixtures.saveTinyGemma3nFP8(to: dir)

        let container = try #require(
            try await HFBlockFP8NativeLoader.loadContainer(from: dir, tokenizerLoader: ByteTokenizerLoader())
        )
        let refModel = Gemma3nTextModel(config: try JSONDecoder.json5().decode(Gemma3nTextConfiguration.self, from: built.configData))
        try refModel.update(parameters: ModuleParameters.unflattened(built.refWeights), verify: [.all])
        try refModel.prepare()
        eval(refModel)

        let prompt: [Int32] = [1, 2, 3, 4]
        let refLogits = refModel(MLXArray(prompt).reshaped(1, -1), cache: try refModel.newCache(parameters: nil)).asType(.float32)
        eval(refLogits)
        let refFlat = refLogits.flattened().asArray(Float.self)

        let check = try await container.perform { ctx -> (Bool, Bool, Int, Float) in
            let leaves = ctx.model.leafModules().flattened()
            let predLeaves = leaves.filter { $0.0.hasSuffix(".altup.prediction_coefs") }
            let corrLeaves = leaves.filter { $0.0.hasSuffix(".altup.correction_coefs") }
            let predPlain = !predLeaves.isEmpty && predLeaves.allSatisfy { ($0.1 as? Linear).map { type(of: $0) == Linear.self } ?? false }
            let corrPlain = !corrLeaves.isEmpty && corrLeaves.allSatisfy { ($0.1 as? Linear).map { type(of: $0) == Linear.self } ?? false }
            let fp8Count = leaves.compactMap { $0.1 as? BlockFP8Linear }.count
            let logits = ctx.model(MLXArray(prompt).reshaped(1, -1), cache: try ctx.model.newCache(parameters: nil)).asType(.float32)
            eval(logits)
            let diff = try BlockFP8TestFixtures.maxAbsDiff(logits.flattened().asArray(Float.self), refFlat)
            return (predPlain, corrPlain, fp8Count, diff)
        }
        #expect(check.0 && check.1)
        #expect(check.2 > 0)
        #expect(check.3 < 1e-4)
    }
}

extension BlockFP8TestFixtures {
    static func maxAbsDiff(_ lhs: [Float], _ rhs: [Float]) throws -> Float {
        guard lhs.count == rhs.count else {
            throw BasaltError.inferenceError("length mismatch: \(lhs.count) != \(rhs.count)")
        }
        var best: Float = 0
        for idx in 0 ..< lhs.count {
            let a = lhs[idx]
            let b = rhs[idx]
            guard a.isFinite && b.isFinite else {
                throw BasaltError.inferenceError("non-finite value at index \(idx)")
            }
            best = max(best, abs(a - b))
        }
        return best
    }

    static func maxDecodeDiff(_ lhs: [[Float]], _ rhs: [[Float]]) throws -> Float {
        guard lhs.count == rhs.count else {
            throw BasaltError.inferenceError("decode step count mismatch: \(lhs.count) != \(rhs.count)")
        }
        var best: Float = 0
        for idx in 0 ..< lhs.count {
            best = max(best, try maxAbsDiff(lhs[idx], rhs[idx]))
        }
        return best
    }

    static func runPrefillAndDecode(
        model: any LanguageModel,
        prompt: [Int32],
        decodeSteps: Int
    ) throws -> (prefillFlat: [Float], decodeFlats: [[Float]], greedyTokens: [Int]) {
        model.train(false)
        let cache = try model.newCache(parameters: nil)
        let prefill = model(MLXArray(prompt).reshaped(1, -1), cache: cache).asType(.float32)
        eval(prefill)
        let prefillFlat = prefill.flattened().asArray(Float.self)
        var nextToken = argMax(prefill[0, -1], axis: -1).item(Int.self)
        var greedy = [nextToken]
        var decodeFlats: [[Float]] = []
        for _ in 0 ..< decodeSteps {
            let step = model(MLXArray([Int32(nextToken)]).reshaped(1, 1), cache: cache).asType(.float32)
            eval(step)
            decodeFlats.append(step.flattened().asArray(Float.self))
            nextToken = argMax(step[0, -1], axis: -1).item(Int.self)
            greedy.append(nextToken)
        }
        return (prefillFlat, decodeFlats, greedy)
    }
}
