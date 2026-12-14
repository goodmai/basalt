import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum GigaChat4DFlashFixtures {
    static let tokens: [Int32] = [5, 19, 42, 7, 88, 13, 64, 21, 9, 31, 200, 3, 150, 77, 12, 44]

    static func dflashConfigJSON(
        targetLayerIds: [Int] = [],
        blockSize: Int = 4,
        numLayers: Int = 2,
        tied: Bool = false
    ) -> String {
        let layersLiteral = targetLayerIds.map(String.init).joined(separator: ", ")
        let dflashBlock = """
            "tie_word_embeddings": \(tied ? "true" : "false"),
             "dflash_config": {"num_draft_layers": \(numLayers), "block_size": \(blockSize),
              "num_attention_heads": 4, "intermediate_size": 128, "mask_token_id": 0,
              "target_layer_ids": [\(layersLiteral)]}
            """
        return GigaChat4Model.tinyFixtureConfig.replacingOccurrences(
            of: "\"tie_word_embeddings\": false",
            with: dflashBlock
        )
    }

    static func fp8ConfigJSON(blockSize: [Int]? = [32, 32]) -> String {
        let blockField = blockSize.map { ", \"weight_block_size\": [\($0[0]), \($0[1])]" } ?? ""
        return GigaChat4Model.tinyFixtureConfig.replacingOccurrences(
            of: "\"tie_word_embeddings\": false",
            with: "\"tie_word_embeddings\": false, \"quantization_config\": {\"quant_method\": \"fp8\", \"fmt\": \"e4m3\"\(blockField)}"
        )
    }

    static func makeModel(_ json: String = GigaChat4Model.tinyFixtureConfig, seed: UInt64 = 8941) throws -> GigaChat4Model {
        try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = try GigaChat4Model(configurationData: Data(json.utf8))
            var updates: [(String, MLXArray)] = []
            for (name, arr) in model.parameters().flattened() where name.hasSuffix(".mlp.gate.weight") {
                updates.append((name, MLXRandom.normal(arr.shape, dtype: .float32) * Float(0.25)))
            }
            if !updates.isEmpty {
                try model.update(parameters: ModuleParameters.unflattened(updates), verify: [.noUnusedKeys])
            }
            try model.prepare()
            eval(model)
            return model
        }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func quantizeBlockFP8(
        _ array: MLXArray,
        blockSize: (Int, Int)
    ) -> (weight8: MLXArray, scaleInv: MLXArray, reference: MLXArray) {
        let f = array.asType(.float32)
        if f.ndim == 2 {
            return quantizeBlockFP8Matrix(f, blockSize: blockSize)
        }
        var wList: [MLXArray] = []
        var sList: [MLXArray] = []
        var rList: [MLXArray] = []
        for e in 0 ..< f.dim(0) {
            let (w, s, r) = quantizeBlockFP8Matrix(f[e], blockSize: blockSize)
            wList.append(w)
            sList.append(s)
            rList.append(r)
        }
        return (stacked(wList, axis: 0), stacked(sList, axis: 0), stacked(rList, axis: 0))
    }

    private static func quantizeBlockFP8Matrix(
        _ f: MLXArray,
        blockSize: (Int, Int)
    ) -> (weight8: MLXArray, scaleInv: MLXArray, reference: MLXArray) {
        let (rows, cols) = (f.dim(0), f.dim(1))
        let (bm, bn) = blockSize
        let rb = (rows + bm - 1) / bm
        let cb = (cols + bn - 1) / bn
        let padR = rb * bm - rows
        let padC = cb * bn - cols
        let padded = (padR > 0 || padC > 0) ? MLX.padded(f, widths: [.init((0, padR)), .init((0, padC))]) : f
        let tiled = padded.reshaped([rb, bm, cb, bn])
        let scale = MLX.maximum(abs(tiled).max(axes: [1, 3]) / Float(448.0), MLXArray(Float(1e-6)))
        let qTiles = MLX.toFP8(tiled / scale.reshaped([rb, 1, cb, 1]))
        let w8 = qTiles.reshaped([rb * bm, cb * bn])[0 ..< rows, 0 ..< cols]
        let dqTiles = MLX.fromFP8(qTiles, dtype: .float32) * scale.reshaped([rb, 1, cb, 1])
        let ref = dqTiles.reshaped([rb * bm, cb * bn])[0 ..< rows, 0 ..< cols].asType(.bfloat16)
        return (w8, scale, ref)
    }

    static func soloGreedy(_ model: GigaChat4Model, prompt: [Int], maxNewTokens: Int) throws -> [Int] {
        let cache = try model.newCache(parameters: nil)
        var logits = model(MLXArray(prompt.map(Int32.init))[.newAxis], cache: cache)[0, -1].asType(.float32)
        eval(logits)
        var generated: [Int] = []
        generated.reserveCapacity(maxNewTokens)
        for step in 0 ..< maxNewTokens {
            let next = Int(argMax(logits, axis: -1).item(Int32.self))
            generated.append(next)
            if step == maxNewTokens - 1 { break }
            logits = model(MLXArray([Int32(next)])[.newAxis], cache: cache)[0, -1].asType(.float32)
            eval(logits)
        }
        return prompt + generated
    }

    static func saveFixtureDirectory(config: String, model: GigaChat4Model) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("gigachat4-894-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(config.utf8).write(to: dir.appendingPathComponent("config.json"))
        try save(arrays: Dictionary(uniqueKeysWithValues: model.parameters().flattened()), url: dir.appendingPathComponent("model.safetensors"))
        return dir
    }

    static func containerGreedy(_ container: ModelContainer, prompt: [Int], steps: Int) async throws -> (tokens: [Int], logits: [Float]) {
        try await container.perform { (context: ModelContext) throws -> ([Int], [Float]) in
            let cache = try context.model.newCache(parameters: nil)
            let prefill = context.model(MLXArray(prompt.map(Int32.init))[.newAxis], cache: cache).asType(.float32)
            eval(prefill)
            var current = prefill[0, -1]
            var tokens: [Int] = []
            for step in 0 ..< steps {
                let next = Int(argMax(current, axis: -1).item(Int32.self))
                tokens.append(next)
                if step == steps - 1 { break }
                current = context.model(MLXArray([Int32(next)])[.newAxis], cache: cache)[0, -1].asType(.float32)
                eval(current)
            }
            return (tokens, prefill.flattened().asArray(Float.self))
        }
    }
}

private enum GigaChat4FP8CheckpointBuilder {
    static let denseFP8Keys: Set<String> = [
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.1.mlp.shared_experts.gate_proj.weight",
        "model.layers.3.self_attn.q_a_proj.weight",
    ]

    static func build(
        from base: GigaChat4Model,
        blockSize: (Int, Int)
    ) throws -> (rawFP8: [String: MLXArray], refBF16: [String: MLXArray]) {
        let params = Dictionary(uniqueKeysWithValues: base.parameters().flattened())
        var rawFP8: [String: MLXArray] = [:]
        var refBF16: [String: MLXArray] = [:]
        for (key, value) in params where !key.contains(".switch_mlp.") {
            if denseFP8Keys.contains(key) {
                let (w8, scale, ref) = GigaChat4DFlashFixtures.quantizeBlockFP8(value, blockSize: blockSize)
                rawFP8[key] = w8
                rawFP8[String(key.dropLast(".weight".count)) + ".weight_scale_inv"] = scale
                refBF16[key] = ref
            } else {
                let kept = shouldKeepFP32(key) ? value.asType(.float32) : value.asType(.bfloat16)
                rawFP8[key] = kept
                refBF16[key] = kept
            }
        }
        try encodeUnfusedLayer1(params: params, blockSize: blockSize, rawFP8: &rawFP8, refBF16: &refBF16)
        try encodeFusedLayer2(params: params, blockSize: blockSize, rawFP8: &rawFP8, refBF16: &refBF16)
        try encodeStackedLayer3(params: params, blockSize: blockSize, rawFP8: &rawFP8, refBF16: &refBF16)
        return (rawFP8, refBF16)
    }

    private static func shouldKeepFP32(_ key: String) -> Bool {
        key.hasSuffix(".A_log") || key.hasSuffix(".dt_bias") || key.hasSuffix(".mlp.gate.weight")
    }

    private static func encodeUnfusedLayer1(
        params: [String: MLXArray],
        blockSize: (Int, Int),
        rawFP8: inout [String: MLXArray],
        refBF16: inout [String: MLXArray]
    ) throws {
        let prefix = "model.layers.1.mlp"
        for (hfName, mlxName) in [("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")] {
            let tensor = try #require(params["\(prefix).switch_mlp.\(mlxName).weight"])
            var refs: [MLXArray] = []
            for e in 0 ..< tensor.dim(0) {
                let (w8, scale, ref) = GigaChat4DFlashFixtures.quantizeBlockFP8(tensor[e], blockSize: blockSize)
                rawFP8["language_model.\(prefix).experts.\(e).\(hfName).weight"] = w8
                rawFP8["language_model.\(prefix).experts.\(e).\(hfName).weight_scale_inv"] = scale
                refs.append(ref)
            }
            refBF16["\(prefix).switch_mlp.\(mlxName).weight"] = stacked(refs, axis: 0)
        }
    }

    private static func encodeFusedLayer2(
        params: [String: MLXArray],
        blockSize: (Int, Int),
        rawFP8: inout [String: MLXArray],
        refBF16: inout [String: MLXArray]
    ) throws {
        let prefix = "model.layers.2.mlp"
        let gate = try #require(params["\(prefix).switch_mlp.gate_proj.weight"])
        let up = try #require(params["\(prefix).switch_mlp.up_proj.weight"])
        let down = try #require(params["\(prefix).switch_mlp.down_proj.weight"])
        let fused = concatenated([gate, up], axis: 1)
        let (gu8, guScale, guRef) = GigaChat4DFlashFixtures.quantizeBlockFP8(fused, blockSize: blockSize)
        rawFP8["\(prefix).experts.gate_up_proj.weight"] = gu8
        rawFP8["\(prefix).experts.gate_up_proj.weight_scale_inv"] = guScale
        let mid = gate.dim(1)
        refBF16["\(prefix).switch_mlp.gate_proj.weight"] = guRef[0..., ..<mid, 0...]
        refBF16["\(prefix).switch_mlp.up_proj.weight"] = guRef[0..., mid..., 0...]

        let (d8, dScale, dRef) = GigaChat4DFlashFixtures.quantizeBlockFP8(down, blockSize: blockSize)
        rawFP8["\(prefix).experts.down_proj.weight"] = d8
        rawFP8["\(prefix).experts.down_proj.weight_scale_inv"] = dScale
        refBF16["\(prefix).switch_mlp.down_proj.weight"] = dRef
    }

    private static func encodeStackedLayer3(
        params: [String: MLXArray],
        blockSize: (Int, Int),
        rawFP8: inout [String: MLXArray],
        refBF16: inout [String: MLXArray]
    ) throws {
        let prefix = "model.layers.3.mlp"
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let tensor = try #require(params["\(prefix).switch_mlp.\(proj).weight"])
            let (w8, scale, ref) = GigaChat4DFlashFixtures.quantizeBlockFP8(tensor, blockSize: blockSize)
            rawFP8["\(prefix).switch_mlp.\(proj).weight"] = w8
            rawFP8["\(prefix).switch_mlp.\(proj).weight_scale_inv"] = scale
            refBF16["\(prefix).switch_mlp.\(proj).weight"] = ref
        }
    }
}

@Suite("GigaChat4 native DFlash draft head, block-FP8 e4m3 loader, hybrid parity, and ExpertStreaming (#894)", .serialized)
struct GigaChat4DFlashAndFP8Tests {
    @Test("Block-FP8 e4m3 with weight_scale_inv sanitizes dense linears, unfused experts, fused gate_up, and stacked switch_mlp to exact BF16 reference parity")
    func blockFP8SanitizationMatchesBF16Reference() throws {
        let fp8JSON = GigaChat4DFlashFixtures.fp8ConfigJSON(blockSize: [32, 32])
        let fp8Config = try JSONDecoder.json5().decode(GigaChat4Configuration.self, from: Data(fp8JSON.utf8)).validated()
        #expect(fp8Config.quantization?.mode == "fp8" && fp8Config.quantization?.bits == 8)
        let resolvedBlock = try #require(fp8Config.quantization?.resolvedBlockSize)
        #expect(resolvedBlock == (32, 32))
        let defaultJSON = GigaChat4DFlashFixtures.fp8ConfigJSON(blockSize: nil)
        let defaultCfg = try JSONDecoder.json5().decode(GigaChat4Configuration.self, from: Data(defaultJSON.utf8)).validated()
        let defaultBlock = try #require(defaultCfg.quantization?.resolvedBlockSize)
        #expect(defaultBlock == (128, 128))

        let base = try GigaChat4DFlashFixtures.makeModel(fp8JSON, seed: 8941)
        let (rawFP8, refBF16) = try GigaChat4FP8CheckpointBuilder.build(from: base, blockSize: (32, 32))

        let fp8Model = try GigaChat4Model(configurationData: Data(fp8JSON.utf8))
        let sanitized = fp8Model.sanitize(weights: rawFP8)
        #expect(sanitized.keys.allSatisfy { !$0.hasSuffix(".weight_scale_inv") })
        try fp8Model.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        try fp8Model.prepare()
        eval(fp8Model)

        let refModel = try GigaChat4Model(configurationData: Data(fp8JSON.utf8))
        try refModel.update(parameters: ModuleParameters.unflattened(refBF16), verify: [.all])
        try refModel.prepare()
        eval(refModel)

        for key in GigaChat4FP8CheckpointBuilder.denseFP8Keys.union([
            "model.layers.1.mlp.switch_mlp.gate_proj.weight",
            "model.layers.2.mlp.switch_mlp.up_proj.weight",
            "model.layers.3.mlp.switch_mlp.down_proj.weight",
        ]) {
            let actual = try #require(sanitized[key])
            let expected = try #require(refBF16[key])
            #expect(actual.dtype == .bfloat16)
            #expect(GigaChat4DFlashFixtures.maxAbsDiff(actual, expected) <= 1e-4)
        }

        let probe = MLXArray(Array(GigaChat4DFlashFixtures.tokens.prefix(8)))[.newAxis]
        let fp8Logits = fp8Model(probe, cache: nil).asType(.float32)
        let refLogits = refModel(probe, cache: nil).asType(.float32)
        eval(fp8Logits, refLogits)
        #expect(GigaChat4DFlashFixtures.maxAbsDiff(fp8Logits, refLogits) <= 1e-4)
        #expect(argMax(fp8Logits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))
    }

    @Test("Default 128x128 block-FP8 and UE8M0 uint8 scales decode identically to UniversalSourceReader.dequantizeHFMXFP8")
    func blockFP8Default128AndUE8M0Parity() throws {
        let cfg = try JSONDecoder.json5().decode(GigaChat4Configuration.self, from: Data(GigaChat4Model.tinyFixtureConfig.utf8)).validated()
        let fp8Bytes = MLXArray((0 ..< 64 * 64).map { UInt8(($0 % 63) + 1) }, [64, 64])
        let scale128 = MLXArray([Float(0.25)], [1, 1])
        let ue8m0 = MLXArray([UInt8](repeating: 125, count: 4), [2, 2])
        let expected128 = try UniversalSourceReader.dequantizeHFMXFP8(fp8Bytes, scaleInv: scale128, blockSize: (128, 128), dtype: .bfloat16)
        let expectedUE8M0 = try UniversalSourceReader.dequantizeHFMXFP8(fp8Bytes, scaleInv: ue8m0, blockSize: (32, 32), dtype: .bfloat16)

        let sanitized = GigaChat4Checkpoint.sanitize([
            "model.embed_tokens.weight": MLXArray.zeros([256, 64], dtype: .bfloat16),
            "model.layers.0.mlp.gate_proj.weight": fp8Bytes,
            "model.layers.0.mlp.gate_proj.weight_scale_inv": scale128,
            "model.layers.0.mlp.up_proj.weight": fp8Bytes,
            "model.layers.0.mlp.up_proj.weight_scale_inv": ue8m0,
        ], config: cfg)
        #expect(sanitized["model.layers.0.mlp.gate_proj.weight_scale_inv"] == nil)
        #expect(sanitized["model.layers.0.mlp.up_proj.weight_scale_inv"] == nil)
        let got128 = try #require(sanitized["model.layers.0.mlp.gate_proj.weight"])
        let gotUE8M0 = try #require(sanitized["model.layers.0.mlp.up_proj.weight"])
        #expect(got128.dtype == .bfloat16 && gotUE8M0.dtype == .bfloat16)
        #expect(GigaChat4DFlashFixtures.maxAbsDiff(got128, expected128) <= 1e-4)
        #expect(GigaChat4DFlashFixtures.maxAbsDiff(gotUE8M0, expectedUE8M0) <= 1e-4)
    }
}

extension GigaChat4DFlashAndFP8Tests {
    @Test("GigaChat4DFlashDraftHead drafts parallel masked blocks deterministically and supports tied embeddings")
    func dflashParallelDraftForwardAndTiedEmbeddings() throws {
        let json = GigaChat4DFlashFixtures.dflashConfigJSON(targetLayerIds: [1, 3], blockSize: 4, numLayers: 2)
        let model = try GigaChat4DFlashFixtures.makeModel(json, seed: 8942)
        let dflash = try #require(model.dflash)
        #expect(dflash.spec.blockSize == 4 && dflash.spec.numLayers == 2 && dflash.spec.contextInputDim == 128)

        let prompt = MLXArray(Array(GigaChat4DFlashFixtures.tokens.prefix(6)))[.newAxis]
        let (hidden, logits) = model.forwardHiddenAndLogits(prompt, cache: nil)
        let directLogits = model(prompt, cache: nil)
        eval(hidden, logits, directLogits)
        #expect(hidden.shape == [1, 6, 64])
        #expect(GigaChat4DFlashFixtures.maxAbsDiff(logits, directLogits) == 0)

        let seed = Int(argMax(logits[0, -1], axis: -1).item(Int32.self))
        let draftA = try #require(model.draftBlock(targetHidden: hidden, seedToken: seed, queryOffset: 6))
        let draftB = try #require(model.draftBlock(targetHidden: hidden, seedToken: seed, queryOffset: 6))
        #expect(draftA.draftTokenIds.count == 4 && draftA.logits.shape == [1, 4, 256])
        #expect(isFinite(draftA.logits).all().item(Bool.self))
        #expect(draftA.draftTokenIds == draftB.draftTokenIds)
        #expect(GigaChat4DFlashFixtures.maxAbsDiff(draftA.logits, draftB.logits) == 0)

        let noEmbedDraft = dflash.draftBlock(targetHidden: hidden, seedToken: seed, lmHead: { model.projectLogits($0) })
        #expect(noEmbedDraft.draftTokenIds.count == 4 && noEmbedDraft.logits.shape == [1, 4, 256])
        #expect(isFinite(noEmbedDraft.logits).all().item(Bool.self))

        let tiedModel = try GigaChat4DFlashFixtures.makeModel(
            GigaChat4DFlashFixtures.dflashConfigJSON(targetLayerIds: [], blockSize: 3, numLayers: 1, tied: true),
            seed: 8943
        )
        let (tiedHidden, _) = tiedModel.forwardHiddenAndLogits(prompt, cache: nil)
        let tiedDraft = try #require(tiedModel.draftBlock(targetHidden: tiedHidden, seedToken: 5))
        #expect(tiedDraft.draftTokenIds.count == 3 && tiedDraft.logits.shape == [1, 3, 256])
    }

    @Test("GigaChat4Checkpoint.sanitize preserves and canonicalizes dflash weights when configured and drops them when absent")
    func dflashSanitizePreservationAndDropping() throws {
        let json = GigaChat4DFlashFixtures.dflashConfigJSON(targetLayerIds: [1, 3], blockSize: 4, numLayers: 2)
        let model = try GigaChat4DFlashFixtures.makeModel(json, seed: 8942)
        let prompt = MLXArray(Array(GigaChat4DFlashFixtures.tokens.prefix(6)))[.newAxis]
        let (hidden, logits) = model.forwardHiddenAndLogits(prompt, cache: nil)
        let seed = Int(argMax(logits[0, -1], axis: -1).item(Int32.self))
        let expectedDraft = try #require(model.draftBlock(targetHidden: hidden, seedToken: seed, queryOffset: 6))

        var remapped: [String: MLXArray] = [:]
        for (key, value) in model.parameters().flattened() {
            if key == "dflash.fc.weight" {
                remapped["language_model.\(key)"] = value
            } else if key == "dflash.norm.weight" {
                remapped["draft_model.norm.weight"] = value
            } else {
                remapped[key] = value
            }
        }
        remapped["dflash.layers.9.input_layernorm.weight"] = MLXArray.ones([64])
        let reloaded = try GigaChat4Model(configurationData: Data(json.utf8))
        let sanitized = reloaded.sanitize(weights: remapped)
        #expect(sanitized["dflash.fc.weight"] != nil && sanitized["dflash.norm.weight"] != nil)
        #expect(sanitized["dflash.layers.9.input_layernorm.weight"] == nil)
        try reloaded.update(parameters: ModuleParameters.unflattened(sanitized), verify: [.all])
        try reloaded.prepare()
        eval(reloaded)
        let reloadedDraft = try #require(reloaded.draftBlock(targetHidden: hidden, seedToken: seed, queryOffset: 6))
        #expect(reloadedDraft.draftTokenIds == expectedDraft.draftTokenIds)
        #expect(GigaChat4DFlashFixtures.maxAbsDiff(reloadedDraft.logits, expectedDraft.logits) <= 1e-5)

        let plain = try GigaChat4Model(configurationData: Data(GigaChat4Model.tinyFixtureConfig.utf8))
        #expect(plain.dflash == nil)
        #expect(plain.sanitize(weights: remapped).keys.allSatisfy { !$0.hasPrefix("dflash.") })
    }

    @Test("GigaChat4DFlashDraftHead greedy verification and hybrid GDN+MLA speculative rollout match solo greedy tokens bit-for-bit",
          arguments: [[Int](), [1, 3]])
    func dflashGreedyVerificationAndHybridRolloutParity(targetLayers: [Int]) throws {
        let partialTarget = MLXArray([
            Float(0), 9, 0, 0,
            0, 0, -5, 11,
            7, 0, 0, 0,
        ]).reshaped(3, 4)
        let partial = GigaChat4DFlashDraftHead.verifyGreedy(draftTokenIds: [1, 2], targetLogits: partialTarget)
        #expect(partial.acceptedDraftCount == 1 && partial.emittedTokens == [1, 3] && partial.cacheTrimCount == 1)

        let fullTarget = MLXArray([
            Float(0), 9, 0, 0,
            0, 0, 11, 0,
            0, 0, 0, 12,
        ]).reshaped(3, 4)
        let full = GigaChat4DFlashDraftHead.verifyGreedy(draftTokenIds: [1, 2], targetLogits: fullTarget)
        #expect(full.acceptedDraftCount == 2 && full.emittedTokens == [1, 2, 3] && full.cacheTrimCount == 0)

        let json = GigaChat4DFlashFixtures.dflashConfigJSON(targetLayerIds: targetLayers, blockSize: 4, numLayers: 2)
        let model = try GigaChat4DFlashFixtures.makeModel(json, seed: 8944)
        let prompt = [5, 19, 42, 7, 88]
        let solo = try GigaChat4DFlashFixtures.soloGreedy(model, prompt: prompt, maxNewTokens: 10)
        let spec = try GigaChat4DFlashDraftHead.generateGreedy(model: model, promptTokens: prompt, maxNewTokens: 10)
        #expect(spec.tokens == solo)
        #expect(spec.generatedTokens.count == 10)
        #expect(spec.telemetry.roundCount > 0 && spec.telemetry.draftTokenCount > 0)
    }
}

extension GigaChat4DFlashAndFP8Tests {
    @Test("Hybrid GDN (ArraysCache) + MLA (KVCacheSimple) cached hidden and logits match single-shot forward across split points and snapshot rollback",
          arguments: [1, 3, 7])
    func hybridGDNAndMLACachedParityAndRollback(tailSteps: Int) throws {
        let model = try #require(try TinyModel.make(.gigachat4) as? GigaChat4Model)
        let seq = GigaChat4DFlashFixtures.tokens
        let (fullHidden, fullLogits) = model.forwardHiddenAndLogits(MLXArray(seq)[.newAxis], cache: nil)
        eval(fullHidden, fullLogits)

        let cache = try model.newCache(parameters: nil)
        #expect(cache[0] is ArraysCache && cache[3] is KVCacheSimple)
        let split = seq.count - tailSteps
        let (preHidden, preLogits) = model.forwardHiddenAndLogits(MLXArray(Array(seq[0 ..< split]))[.newAxis], cache: cache)
        var hiddenParts = [preHidden]
        var logitParts = [preLogits]
        for idx in split ..< seq.count {
            let (stepH, stepL) = model.forwardHiddenAndLogits(MLXArray([seq[idx]])[.newAxis], cache: cache)
            hiddenParts.append(stepH)
            logitParts.append(stepL)
        }
        let cachedHidden = concatenated(hiddenParts, axis: 1)
        let cachedLogits = concatenated(logitParts, axis: 1)
        eval(cachedHidden, cachedLogits)
        #expect(GigaChat4DFlashFixtures.maxAbsDiff(cachedHidden, fullHidden) < 1e-4)
        #expect(GigaChat4DFlashFixtures.maxAbsDiff(cachedLogits, fullLogits) < 1e-4)
        #expect(argMax(cachedLogits, axis: -1).asArray(Int32.self) == argMax(fullLogits, axis: -1).asArray(Int32.self))

        let rollbackCache = try model.newCache(parameters: nil)
        _ = model.forwardHiddenAndLogits(MLXArray(Array(seq.prefix(4)))[.newAxis], cache: rollbackCache)
        eval(rollbackCache.flatMap { $0.innerState() })
        let snapshot = rollbackCache.map { $0.copy() }
        _ = model.forwardHiddenAndLogits(MLXArray([Int32(99), 100, 101])[.newAxis], cache: rollbackCache)
        let (_, restoredLogits) = model.forwardHiddenAndLogits(MLXArray([seq[4]])[.newAxis], cache: snapshot)
        eval(restoredLogits)
        #expect(GigaChat4DFlashFixtures.maxAbsDiff(restoredLogits[0, 0], fullLogits[0, 4]) < 1e-4)
    }

    @Test("Resident vs ExpertStreamingLoader streamed MoE on a temporary safetensors directory match greedy tokens and logits across cache budgets")
    func residentVsExpertStreamingMoEParity() async throws {
        await GigaChat4Model.registerAliases()
        let baseModel = try GigaChat4DFlashFixtures.makeModel(GigaChat4Model.tinyFixtureConfig, seed: 8945)
        let dir = try GigaChat4DFlashFixtures.saveFixtureDirectory(config: GigaChat4Model.tinyFixtureConfig, model: baseModel)
        defer { try? FileManager.default.removeItem(at: dir) }

        let prompt = GigaChat4DFlashFixtures.tokens.map(Int.init)
        let residentContainer = try await loadModelContainer(from: dir, using: ByteTokenizerLoader())
        let resident = try await GigaChat4DFlashFixtures.containerGreedy(residentContainer, prompt: prompt, steps: 10)

        let fullStream = try #require(try await ExpertStreamingLoader.loadContainer(
            from: dir,
            streaming: ExpertStreaming(cacheBytes: ByteCount(1 << 30)),
            tokenizerLoader: ByteTokenizerLoader()
        ))
        let totalExpertBytes = try #require(await fullStream.perform { ExpertStreamingLoader.store(in: $0.model)?.expertBytes })
        #expect(totalExpertBytes > .zero)

        for budget in [ByteCount(1 << 30), totalExpertBytes / 2, ByteCount(1)] {
            let container = budget == ByteCount(1 << 30)
                ? fullStream
                : try #require(try await ExpertStreamingLoader.loadContainer(
                    from: dir,
                    streaming: ExpertStreaming(cacheBytes: budget),
                    tokenizerLoader: ByteTokenizerLoader()
                ))
            let streamed = try await GigaChat4DFlashFixtures.containerGreedy(container, prompt: prompt, steps: 10)
            #expect(streamed.tokens == resident.tokens)
            let gap = zip(streamed.logits, resident.logits).map { abs($0 - $1) }.max() ?? 1
            #expect(gap < 1e-5)
            let stats = try #require(await container.perform { ExpertStreamingLoader.store(in: $0.model)?.stats })
            #expect(stats.misses > 0)
            #expect(budget != ByteCount(1) || stats.hits == 0)
        }
    }
}
