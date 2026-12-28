import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum W42QuantFixture {
    static let biasKey = "model.layers.0.self_attn.q_proj.bias"
    static var samplePrompt: MLXArray {
        MLXArray([Int32(1), Int32(2), Int32(3), Int32(4)])[.newAxis]
    }
    static let calibrationText = String(repeating: "a b ab ", count: 64)

    static func tempRoot(_ tag: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(component: "basalt-w42-6-\(tag)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    static func writeTokenizer(to dir: URL) throws {
        try Data(#"{"tokenizer_class": "LlamaTokenizerFast", "legacy": false}"#.utf8)
            .write(to: dir.appending(component: "tokenizer_config.json"))
        try Data(#"{"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1, "b": 2, "ab": 3, " ": 4}, "merges": ["a b"], "unk_token": "<unk>"}, "added_tokens": []}"#.utf8)
            .write(to: dir.appending(component: "tokenizer.json"))
    }

    static func writeJSON(_ object: [String: Any], to url: URL) throws {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]).write(to: url)
    }

    static func writeBiasedQwen3Small(to dir: URL, biasValue: Float = 0.25) throws -> [Float] {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let model = try TinyModel.make(.qwen3Small)
        var arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let bias = MLXArray.full([64], values: MLXArray(biasValue)).asType(.bfloat16)
        arrays[biasKey] = bias
        eval(Array(arrays.values))
        try save(arrays: arrays, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        var cfg = (try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as? [String: Any]) ?? [:]
        cfg["model_type"] = "qwen3"
        cfg[InjectedBiasLoader.configKey] = true
        try writeJSON(cfg, to: dir.appending(component: "config.json"))
        try writeTokenizer(to: dir)
        return [Float](repeating: biasValue, count: 64)
    }

    static func writeTinyFamily(_ family: TinyModel.Family, to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let model = try TinyModel.make(family)
        let arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        eval(Array(arrays.values))
        try save(arrays: arrays, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        let cfg = (try JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any]) ?? [:]
        try writeJSON(cfg, to: dir.appending(component: "config.json"))
        try writeTokenizer(to: dir)
    }

    static func writeNVFP4RaonSource(to dir: URL) throws -> String {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let model = try TinyModel.make(.raon1Mini)
        let candidate = (model as Module).leafModules().flattened().compactMap { path, mod -> (String, Linear)? in
            guard !(mod is Quantized), let lin = mod as? Linear,
                  PEFTLoRAReader.layerProjection(path) != nil,
                  WeightConverter.isLinearPath("\(path).weight"), lin.shape.1.isMultiple(of: 32) else { return nil }
            return (path, lin)
        }.first
        let target = try #require(candidate)
        var arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        let dense = target.1.weight.asType(.float32)
        eval(dense)
        let pack = try QuantAlignedQuantizer.quantize(dense, format: .nvfp4, dtype: .bfloat16, directGlobalScale: true)
        arrays["\(target.0).weight"] = pack.wq
        arrays["\(target.0).scales"] = pack.scales
        arrays["\(target.0).global_scale"] = pack.globalScale
        try save(arrays: arrays, metadata: ["format": "mlx"], url: dir.appending(component: "model.safetensors"))
        var cfg = (try JSONSerialization.jsonObject(with: Data(TinyModel.Family.raon1Mini.config.utf8)) as? [String: Any]) ?? [:]
        cfg["quantization"] = ["bits": 4, "group_size": 16, "mode": "nvfp4", target.0: ["bits": 4, "group_size": 16, "mode": "nvfp4"]]
        cfg["raon_global_scaled_linears"] = [target.0]
        try writeJSON(cfg, to: dir.appending(component: "config.json"))
        try writeTokenizer(to: dir)
        return target.0
    }

    static func inspectAndVerifyForward(
        at dir: URL,
        adapterDir: URL? = nil,
        expectedBias: [Float]? = nil
    ) async throws -> [Float] {
        let report = await ModelInspector().inspect(modelIdOrPath: dir.path)
        #expect(report.intact && report.errors.isEmpty)
        if let expectedBias {
            #expect(InjectedBiasLoader.hasInjectedBiases(in: dir))
            let shardName = try #require(UniversalSourceReader.shardNames(in: dir).first)
            let disk = try loadArrays(url: dir.appending(component: shardName))
            let biasArr = try #require(disk[biasKey])
            assertClose(biasArr.asType(.float32).asArray(Float.self), expectedBias, tol: 1e-2)
        }
        let engine = MLXInferenceEngine(.conversion)
        try await engine.load(modelPath: dir.path)
        defer { await withTaskCancellationShield { await engine.unload() } }
        let container = try #require(await engine.container)
        let verifyBiasLoaded = expectedBias != nil
        let logits = try await container.performEvaluating(nonSendable: ()) { ctx, _ -> [Float] in
            if let adapterDir {
                let baseCtx = PEFTBaseContext.detect(fromModelDirectory: dir)
                let served = try MLXInferenceEngine.loadServedAdapter(
                    at: adapterDir, into: ctx.model, baseContext: baseCtx
                ) { BasaltError.invalidRequestStructure(details: $0) }
                try ctx.model.load(adapter: served)
            }
            if verifyBiasLoaded {
                let hasBias = ctx.model.parameters().flattened().contains { $0.0 == W42QuantFixture.biasKey }
                #expect(hasBias)
            }
            let out = ctx.model(LMInput.Text(tokens: W42QuantFixture.samplePrompt), cache: nil, state: nil).logits[0].asType(.float32)
            eval(out)
            return out.asArray(Float.self)
        }
        #expect(!logits.isEmpty && logits.filter { !$0.isFinite }.isEmpty)
        return logits
    }
}

extension W42QuantFixture {
    static func assertClose(_ actual: [Float], _ expected: [Float], tol: Float) {
        #expect(actual.count == expected.count)
        for (a, b) in zip(actual, expected) {
            #expect(a.isFinite && abs(a - b) <= tol)
        }
    }

    static func packMarlinWeights(logicalQ: [UInt8], geometry: MarlinGeometry) -> [UInt32] {
        let perm = MarlinUnshuffleCore.weightPermutation(bits: geometry.bits)
        let packFactor = geometry.bits.packFactor
        let bitWidth = UInt32(geometry.bits.rawValue)
        let mask = geometry.bits.mask
        let wordsPerTile = MarlinUnshuffleCore.tileElements / packFactor
        var packed = [UInt32](repeating: 0, count: geometry.kTiles * geometry.nTiles * wordsPerTile)
        for kt in 0 ..< geometry.kTiles {
            for nt in 0 ..< geometry.nTiles {
                let sub = marlinTile(logicalQ: logicalQ, kt: kt, nt: nt, outFeatures: geometry.outFeatures)
                let baseWord = (kt * geometry.nTiles + nt) * wordsPerTile
                for w in 0 ..< wordsPerTile {
                    var word: UInt32 = 0
                    for b in 0 ..< packFactor {
                        word |= (UInt32(sub[perm[w * packFactor + b]]) & mask) << (UInt32(b) * bitWidth)
                    }
                    packed[baseWord + w] = word
                }
            }
        }
        return packed
    }

    private static func marlinTile(logicalQ: [UInt8], kt: Int, nt: Int, outFeatures: Int) -> [UInt8] {
        var sub = [UInt8](repeating: 0, count: MarlinUnshuffleCore.tileElements)
        for subtile in 0 ..< 4 {
            for row in 0 ..< MarlinUnshuffleCore.tileK {
                let srcRow = kt * MarlinUnshuffleCore.tileK + row
                for colInSub in 0 ..< 16 {
                    let srcCol = nt * MarlinUnshuffleCore.tileN + subtile * 16 + colInSub
                    sub[subtile * MarlinUnshuffleCore.subtileSize + row * 16 + colInSub] = logicalQ[srcRow * outFeatures + srcCol]
                }
            }
        }
        return sub
    }

    static func packMarlinScales(logicalS: [Float], geometry: MarlinGeometry) -> [Float] {
        let table = geometry.isChannelWise ? MarlinUnshuffleCore.scalePermSingle : MarlinUnshuffleCore.scalePerm
        let width = table.count
        var packed = [Float](repeating: 0, count: logicalS.count)
        for chunk in stride(from: 0, to: logicalS.count, by: width) {
            for offset in 0 ..< width {
                packed[chunk + offset] = logicalS[chunk + table[offset]]
            }
        }
        return packed
    }
}

@Suite("Wave 42 PTQ Recipes, Quant-Aligned Init & External HF Quant Importers Parity (#1779)", .serialized)
struct W42QuantRecipesAndImportersTests {
    @Test("SINQ, A-SINQ, AutoRound, OmniQuant, SpinQuant, LoftQ, QPiSSA, and IR-QLoRA convert, inspect, reload, and run finite forward passes while preserving bias")
    func ptqAndQuantAlignedRecipesEndToEndParity() async throws {
        let root = try W42QuantFixture.tempRoot("recipes-e2e")
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "src")
        let expectedBias = try W42QuantFixture.writeBiasedQwen3Small(to: src)

        let recipes: [QuantizationRecipe] = [.sinq, .asinq, .autoRound, .omniQuant, .spinQuant, .loftq, .qpissa, .irQLoRA]
        for recipe in recipes {
            let out = root.appending(component: "out-\(recipe.rawValue)")
            var req = ModelConversionRequest(
                source: src.path,
                outputId: "local/w42-\(recipe.rawValue)",
                target: .affine(bits: 4, groupSize: 32),
                recipe: recipe.rawValue,
                pvTune: false,
                stream: false
            )
            if recipe == .asinq { req.calibrationText = W42QuantFixture.calibrationText }
            if recipe.isQuantAligned {
                req.loftqIterations = 1
                req.loftqRank = 4
            }
            let result = try await UniversalModelConverter.convertToDirectory(
                request: req, sourceURL: src, outputURL: out
            ) { _ in }

            let cfg = try #require(ModelCache.config(at: out))
            #expect(cfg["quantization"] != nil)
            if recipe.isPTQRecipe {
                #expect(cfg["basalt_ptq_recipe"] as? String == recipe.rawValue)
            }
            let adapterURL: URL?
            if recipe.emitsInitialAdapter {
                let path = try #require(result.adapterInitPath)
                adapterURL = URL(fileURLWithPath: path)
                #expect(PEFTBaseContext.detect(fromModelDirectory: out).quantAlignedInit?.method == recipe.rawValue)
            } else {
                adapterURL = nil
            }
            _ = try await W42QuantFixture.inspectAndVerifyForward(at: out, adapterDir: adapterURL, expectedBias: expectedBias)
        }
    }

    @Test("PTQ recipes execute on quantized affine sources, preserve NF4 passthroughs, and strip stale recipe metadata on dense export")
    func quantizedSourcePTQPassthroughAndMetadataStrip() async throws {
        let root = try W42QuantFixture.tempRoot("quant-src-ptq")
        defer { try? FileManager.default.removeItem(at: root) }
        let denseSrc = root.appending(component: "dense")
        let expectedBias = try W42QuantFixture.writeBiasedQwen3Small(to: denseSrc)

        let q4Src = root.appending(component: "q4-src")
        _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32)).run(source: denseSrc, output: q4Src)

        let q4EmbedSrc = root.appending(component: "q4-embed-src")
        try FileManager.default.createDirectory(at: q4EmbedSrc, withIntermediateDirectories: true)
        var q4Arrays = try loadArrays(url: q4Src.appending(component: "model.safetensors"))
        let embedDense = try #require(q4Arrays["model.embed_tokens.weight"]).asType(.float32)
        let (eqW, eqS, eqB) = MLX.quantized(embedDense, groupSize: 32, bits: 4, mode: .affine)
        q4Arrays["model.embed_tokens.weight"] = eqW
        q4Arrays["model.embed_tokens.scales"] = eqS
        q4Arrays["model.embed_tokens.biases"] = eqB
        try save(arrays: q4Arrays, metadata: ["format": "mlx"], url: q4EmbedSrc.appending(component: "model.safetensors"))
        try Data(contentsOf: q4Src.appending(component: "config.json")).write(to: q4EmbedSrc.appending(component: "config.json"))
        try W42QuantFixture.writeTokenizer(to: q4EmbedSrc)

        let arFromQ4 = root.appending(component: "ar-from-q4")
        let arReq = ModelConversionRequest(
            source: q4Src.path, outputId: "local/ar-q4", target: .affine(bits: 4, groupSize: 32),
            recipe: QuantizationRecipe.autoRound.rawValue, pvTune: false, stream: false
        )
        _ = try await UniversalModelConverter.convertToDirectory(request: arReq, sourceURL: q4Src, outputURL: arFromQ4) { _ in }
        #expect(ModelCache.config(at: arFromQ4)?["basalt_ptq_recipe"] as? String == "autoround")
        _ = try await W42QuantFixture.inspectAndVerifyForward(at: arFromQ4, expectedBias: expectedBias)

        let arToNF4 = root.appending(component: "ar-to-nf4")
        let nf4Req = ModelConversionRequest(
            source: q4EmbedSrc.path, outputId: "local/ar-nf4", target: .nf4(groupSize: 32),
            recipe: QuantizationRecipe.autoRound.rawValue, pvTune: false, stream: false
        )
        _ = try await UniversalModelConverter.convertToDirectory(request: nf4Req, sourceURL: q4EmbedSrc, outputURL: arToNF4) { _ in }
        let nf4Cfg = try #require(ModelCache.config(at: arToNF4))
        let nf4Quant = try #require(nf4Cfg["quantization"] as? [String: Any])
        #expect((nf4Quant["model.embed_tokens"] as? [String: Any])?["mode"] as? String == "affine")
        let nf4Arrays = try loadArrays(url: arToNF4.appending(component: "model.safetensors"))
        #expect(nf4Arrays["model.embed_tokens.biases"] != nil && nf4Arrays["model.layers.0.self_attn.q_proj.biases"] == nil)
        _ = try await W42QuantFixture.inspectAndVerifyForward(at: arToNF4, expectedBias: expectedBias)

        let denseFromAR = root.appending(component: "dense-from-ar")
        _ = try await UniversalSourceReader.exportCanonicalDense(from: arFromQ4, to: denseFromAR, dtype: .bfloat16)
        #expect(ModelCache.config(at: denseFromAR)?["basalt_ptq_recipe"] == nil)
    }
}

extension W42QuantRecipesAndImportersTests {
    @Test("QuantAlignedConverter records MoE group_size fallbacks and clears Raon directGlobalScale across re-quantization")
    func quantAlignedMoEGroupFallbackAndRaonDirectGlobalScale() async throws {
        let root = try W42QuantFixture.tempRoot("quant-aligned-fixes")
        defer { try? FileManager.default.removeItem(at: root) }

        let moeSrc = root.appending(component: "moe-src")
        try W42QuantFixture.writeTinyFamily(.qwen3Moe, to: moeSrc)
        let moeOut = root.appending(component: "moe-loftq")
        var moeConv = WeightConverter(precision: .affine(bits: 4, groupSize: 64), recipe: .loftq)
        moeConv.loftqConfig = LoftQConfig(iterations: 1, rank: 4)
        _ = try moeConv.run(source: moeSrc, output: moeOut)
        let moeQuant = try #require(ModelCache.config(at: moeOut)?["quantization"] as? [String: Any])
        let downFallback = moeQuant["model.layers.0.mlp.switch_mlp.down_proj"] as? [String: Any]
        #expect(downFallback?["group_size"] as? Int == 32)
        _ = try await W42QuantFixture.inspectAndVerifyForward(at: moeOut)

        let raonSrc = root.appending(component: "raon-src")
        _ = try W42QuantFixture.writeNVFP4RaonSource(to: raonSrc)
        let raonOut = root.appending(component: "raon-loftq")
        var raonConv = WeightConverter(precision: .affine(bits: 4, groupSize: 32), recipe: .loftq)
        raonConv.loftqConfig = LoftQConfig(iterations: 1, rank: 4)
        _ = try raonConv.run(source: raonSrc, output: raonOut)
        let raonCfg = try #require(ModelCache.config(at: raonOut))
        #expect(raonCfg["raon_global_scaled_linears"] == nil)
        #expect(PEFTBaseContext.detect(fromModelDirectory: raonOut).quantAlignedInit?.method == "loftq")
        let raonReport = await ModelInspector().inspect(modelIdOrPath: raonOut.path)
        #expect(raonReport.intact && raonReport.errors.isEmpty)

        let denseFromLoftQ = root.appending(component: "dense-from-loftq")
        _ = try await UniversalSourceReader.exportCanonicalDense(from: raonOut, to: denseFromLoftQ, dtype: .bfloat16)
        #expect(ModelCache.config(at: denseFromLoftQ)?[QuantAlignedInitManifest.configKey] == nil)
    }

    @Test("Synchronous recipe guards, SINQ NVFP4 gating, Marlin method resolution, preflight streaming, and QuantMatrixLedger catalog")
    func recipeGuardsMarlinPreflightAndLedgerCatalog() throws {
        #expect(!QuantizationRecipe.sinq.supports(target: .nvfp4))
        #expect(!QuantizationRecipe.asinq.supports(target: .nvfp4))
        #expect(!QuantizationRecipe.moeRW.supports(target: .nvfp4))
        #expect(QuantizationRecipe.autoRound.supports(target: .nvfp4))
        #expect(QuantizationRecipe.loftq.supports(target: .nvfp4))

        let root = try W42QuantFixture.tempRoot("guards")
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "src")
        _ = try W42QuantFixture.writeBiasedQwen3Small(to: src)
        #expect(throws: WeightConverter.Failure.self) {
            _ = try WeightConverter(precision: .nvfp4, recipe: .sinq).run(source: src, output: root.appending(component: "bad-sinq-nv"))
        }
        #expect(throws: WeightConverter.Failure.self) {
            _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32), recipe: .autoRound).run(source: src, output: root.appending(component: "bad-ar-sync"))
        }
        #expect(throws: WeightConverter.Failure.self) {
            _ = try WeightConverter(precision: .affine(bits: 4, groupSize: 32), recipe: .asinq).run(source: src, output: root.appending(component: "bad-asinq-sync"))
        }

        let gptqMarlin = try #require(try MarlinConfig.parse(configData: Data(#"{"quantization_config":{"quant_method":"gptq_marlin","bits":4,"group_size":128}}"#.utf8)))
        #expect(gptqMarlin.method == .gptq && gptqMarlin.detectedFormatLabel == "hf:gptq-marlin:4:128")
        let awqMarlin = try #require(try MarlinConfig.parse(configData: Data(#"{"quantization_config":{"quant_method":"awq-marlin","bits":4,"group_size":64}}"#.utf8)))
        #expect(awqMarlin.method == .awq)
        #expect(try MarlinConfig.parse(configData: Data(#"{"quantization_config":{"quant_method":"gptq","bits":4,"group_size":128}}"#.utf8)) == nil)

        for label in [
            "hf:quark:fp8_e4m3", "hf:quanto:int4", "hf:aqlm:2x16", "hf:vptq:4",
            "hf:bnb:nf4", "hf:hqq:4:64", "hf:bitnet", "hf:gptq-marlin:4:128",
            "exl2:4.0bpw", "torchao:int4", "hf:fp6_llm:e3m2", "hf:eetq:int8",
        ] {
            #expect(UniversalModelConverter.streamsCanonicalOnDisk(label), "expected streaming canonical decode for \(label)")
        }

        let rows = QuantMatrixLedger.pendingRecipeAndImporterRows()
        let ledger = QuantMatrixLedger(title: "Wave 42 Open Matrix", updatedAtISO8601: "2026-12-29T00:00:00Z", hardware: "Apple Silicon", rows: rows)
        #expect(ledger.duplicateKeys().isEmpty)
        #expect(rows.allSatisfy { $0.status == .pending && $0.measurements.probeStatus == .notMeasured && $0.gateCViolations().isEmpty })
        let stats = ledger.summary()
        #expect(stats.total == QuantMatrixLedger.canonicalRecipeAndImporterEntries.count && stats.pending == stats.total && stats.verified == 0 && stats.failed == 0)
        let markdown = ledger.renderMarkdown()
        for expectedID in ["sinq", "autoround", "omniquant", "spinquant", "loftq", "qpissa", "hf:bnb:nf4", "hf:hqq", "hf:bitnet", "hf:quark", "hf:quanto", "hf:gptq-marlin"] {
            #expect(markdown.contains("`\(expectedID)`"))
        }
    }
}

extension W42QuantRecipesAndImportersTests {
    @Test("External HF quant importers decode BitsAndBytes, HQQ, AMDQuark, BitNet, Quanto, and Marlin with exact shapes, finite values, bias retention, and fail-closed guards")
    func externalHFImportersEndToEndParityAndGuards() async throws {
        let root = try W42QuantFixture.tempRoot("importers-e2e")
        defer { try? FileManager.default.removeItem(at: root) }
        try await verifyBitsAndBytesImport(in: root)
        try await verifyHQQImport(in: root)
        try await verifyAMDQuarkImport(in: root)
        try await verifyBitNetImport(in: root)
        try await verifyQuantoImport(in: root)
        try await verifyMarlinImport(in: root)
    }

    private func verifyBitsAndBytesImport(in root: URL) async throws {
        let src = root.appending(component: "bnb-src")
        let dst = root.appending(component: "bnb-dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try W42QuantFixture.writeJSON([
            "model_type": "qwen3_vl",
            "text_config": [
                "model_type": "qwen3",
                "quantization_config": ["quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_type": "nf4"],
            ],
        ], to: src.appending(component: "config.json"))
        let packed: [UInt8] = (0 ..< 32).map { UInt8(($0 * 7) & 0xFF) }
        let absmax: [Float] = [0.5]
        let bias: [Float] = [0.25, -0.5, 0.75, -0.125]
        let stem = "model.layers.0.self_attn.q_proj"
        try save(arrays: [
            "\(stem).weight": MLXArray(packed, [4, 8]),
            "\(stem).weight.absmax": MLXArray(absmax, [1]),
            "\(stem).bias": MLXArray(bias, [4]),
        ], url: src.appending(component: "model.safetensors"))

        #expect(try UniversalSourceReader.detect(at: src).format == "hf:bnb:nf4")
        _ = try await UniversalSourceReader.exportCanonicalDense(from: src, to: dst, dtype: .float32)
        let out = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let w = try #require(out["\(stem).weight"])
        #expect(w.shape == [4, 16] && out["\(stem).weight.absmax"] == nil)
        let ref = try BitsAndBytesDecoder.dequantize4Bit(packed: packed, absmax: absmax, shape: [4, 16], blockSize: 64, quantType: .nf4)
        W42QuantFixture.assertClose(w.asArray(Float.self), ref, tol: 1e-5)
        W42QuantFixture.assertClose(try #require(out["\(stem).bias"]).asArray(Float.self), bias, tol: 1e-5)
        let outTextCfg = try #require(ModelCache.config(at: dst)?["text_config"] as? [String: Any])
        #expect(outTextCfg["quantization_config"] == nil)

        let badSrc = root.appending(component: "bnb-missing-absmax")
        try FileManager.default.createDirectory(at: badSrc, withIntermediateDirectories: true)
        try W42QuantFixture.writeJSON([
            "model_type": "qwen3",
            "quantization_config": ["quant_method": "bitsandbytes", "load_in_4bit": true, "bnb_4bit_quant_type": "fp4"],
        ], to: badSrc.appending(component: "config.json"))
        try save(arrays: ["\(stem).weight": MLXArray(packed, [4, 8])], url: badSrc.appending(component: "model.safetensors"))
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalSourceReader.exportCanonicalDense(from: badSrc, to: root.appending(component: "bnb-bad-out"), dtype: .float32)
        }
    }

    private func verifyHQQImport(in root: URL) async throws {
        let src = root.appending(component: "hqq-src")
        let dst = root.appending(component: "hqq-dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try W42QuantFixture.writeJSON([
            "model_type": "qwen3",
            "quantization_config": ["quant_method": "hqq", "nbits": 4, "group_size": 4, "axis": 1, "inverse_scale": true],
        ], to: src.appending(component: "config.json"))
        let codes: [UInt8] = (0 ..< 16).map { UInt8($0 & 0x0F) }
        let packed = try HQQBitPackCore.packUInt8(codes: codes, bits: 4)
        let scale: [Float] = [2.0, 4.0, 1.0, 0.5]
        let zero: [Float] = [7.0, 8.0, 7.5, 6.0]
        let bias: [Float] = [0.1, -0.2]
        let stem = "model.layers.0.self_attn.k_proj"
        try save(arrays: [
            "\(stem).W_q": MLXArray(packed, [2, 4]),
            "\(stem).scale": MLXArray(scale, [4, 1]),
            "\(stem).zero": MLXArray(zero, [4, 1]),
            "\(stem).shape": MLXArray([Int32(2), Int32(8)], [2]),
            "\(stem).bias": MLXArray(bias, [2]),
        ], url: src.appending(component: "model.safetensors"))

        #expect(try UniversalSourceReader.detect(at: src).format == "hf:hqq:4:4")
        _ = try await UniversalSourceReader.exportCanonicalDense(from: src, to: dst, dtype: .float32)
        let out = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let w = try #require(out["\(stem).weight"])
        #expect(w.shape == [2, 8] && out["\(stem).W_q"] == nil && out["\(stem).scale"] == nil)
        let ref = try HQQBitPackCore.dequantize(
            codes: codes, scale: scale, zero: zero,
            config: HFHQQConfig(bits: 4, groupSize: 4, axis: 1, inverseScale: true), rows: 2, cols: 8
        )
        W42QuantFixture.assertClose(w.asArray(Float.self), ref, tol: 1e-5)
        W42QuantFixture.assertClose(try #require(out["\(stem).bias"]).asArray(Float.self), bias, tol: 1e-5)
    }

    private func verifyAMDQuarkImport(in root: URL) async throws {
        let src = root.appending(component: "quark-src")
        let dst = root.appending(component: "quark-dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try W42QuantFixture.writeJSON([
            "model_type": "qwen3",
            "quantization_config": [
                "quant_method": "quark",
                "global_quant_config": ["weight": ["dtype": "fp8_e4m3", "qscheme": "per_tensor"]],
            ],
        ], to: src.appending(component: "config.json"))
        let rawBytes: [UInt8] = [0x38, 0x40, 0x44, 0x48]
        let bias: [Float] = [0.5, -0.25]
        let stem = "model.layers.0.self_attn.q_proj"
        try save(arrays: [
            "\(stem).weight": MLXArray(rawBytes, [2, 2]),
            "\(stem).weight_scale": MLXArray(Float(2.0)),
            "\(stem).bias": MLXArray(bias, [2]),
        ], url: src.appending(component: "model.safetensors"))

        #expect(try UniversalSourceReader.detect(at: src).format == "hf:quark:fp8_e4m3")
        _ = try await UniversalSourceReader.exportCanonicalDense(from: src, to: dst, dtype: .float32)
        let out = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let w = try #require(out["\(stem).weight"])
        #expect(w.shape == [2, 2] && out["\(stem).weight_scale"] == nil)
        let ref = rawBytes.map { AMDQuarkMicro.e4m3Value(forByte: $0) * 2.0 }
        W42QuantFixture.assertClose(w.asArray(Float.self), ref, tol: 1e-5)
        W42QuantFixture.assertClose(try #require(out["\(stem).bias"]).asArray(Float.self), bias, tol: 1e-5)
    }
}

extension W42QuantRecipesAndImportersTests {
    private func verifyBitNetImport(in root: URL) async throws {
        let src = root.appending(component: "bitnet-src")
        let dst = root.appending(component: "bitnet-dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try W42QuantFixture.writeJSON([
            "model_type": "qwen3",
            "quantization_config": ["quant_method": "bitnet"],
        ], to: src.appending(component: "config.json"))
        let trits: [Int8] = [-1, 0, 1, -1, 1, 1, 0, -1, 0, -1, 1, 0, 1, 0, -1, 1]
        let packed = try BitNetPackingCore.pack(ternary: trits, rows: 4, cols: 4)
        let scale: [Float] = [0.75]
        let bias: [Float] = [0.125, -0.25, 0.375, -0.5]
        let stem = "model.layers.0.mlp.up_proj"
        try save(arrays: [
            "\(stem).weight": MLXArray(packed, [1, 4]),
            "\(stem).weight_scale": MLXArray(scale, [1]),
            "\(stem).bias": MLXArray(bias, [4]),
        ], url: src.appending(component: "model.safetensors"))

        #expect(try UniversalSourceReader.detect(at: src).format == "hf:bitnet")
        _ = try await UniversalSourceReader.exportCanonicalDense(from: src, to: dst, dtype: .float32)
        let out = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let w = try #require(out["\(stem).weight"])
        #expect(w.shape == [4, 4] && out["\(stem).weight_scale"] == nil)
        let ref = try BitNetPackingCore.dequantize(packed: packed, packedRows: 1, cols: 4, weightScale: scale)
        W42QuantFixture.assertClose(w.asArray(Float.self), ref, tol: 1e-5)
        W42QuantFixture.assertClose(try #require(out["\(stem).bias"]).asArray(Float.self), bias, tol: 1e-5)

        let badSrc = root.appending(component: "bitnet-missing-scale")
        try FileManager.default.createDirectory(at: badSrc, withIntermediateDirectories: true)
        try W42QuantFixture.writeJSON(["model_type": "qwen3", "quantization_config": ["quant_method": "bitnet"]], to: badSrc.appending(component: "config.json"))
        try save(arrays: ["\(stem).weight": MLXArray(packed, [1, 4])], url: badSrc.appending(component: "model.safetensors"))
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalSourceReader.exportCanonicalDense(from: badSrc, to: root.appending(component: "bitnet-bad-out"), dtype: .float32)
        }
    }

    private func verifyQuantoImport(in root: URL) async throws {
        let src = root.appending(component: "quanto-src")
        let dst = root.appending(component: "quanto-dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try W42QuantFixture.writeJSON([
            "model_type": "qwen3",
            "quantization_config": ["quant_method": "quanto", "weights": "int4", "axis": 0, "group_size": 4],
        ], to: src.appending(component: "config.json"))
        let packed: [UInt8] = [0xA2, 0x8F, 0x10, 0x97, 0x34, 0x56, 0x78, 0x9A]
        let scales: [Float] = [0.5, 1.0, 0.25, 0.75]
        let shifts: [Float] = [1.0, 2.0, 0.5, 1.5]
        let bias: [Float] = [0.25, -0.75]
        let stem = "model.layers.0.self_attn.v_proj"
        try save(arrays: [
            "\(stem).weight._data._data": MLXArray(packed, [2, 4]),
            "\(stem).weight._scale": MLXArray(scales, [2, 2]),
            "\(stem).weight._shift": MLXArray(shifts, [2, 2]),
            "\(stem).bias": MLXArray(bias, [2]),
        ], url: src.appending(component: "model.safetensors"))

        #expect(try UniversalSourceReader.detect(at: src).format == "hf:quanto:int4:g4")
        _ = try await UniversalSourceReader.exportCanonicalDense(from: src, to: dst, dtype: .float32)
        let out = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let w = try #require(out["\(stem).weight"])
        #expect(w.shape == [2, 8] && out["\(stem).weight._scale"] == nil)
        let ref = try OptimumQuantoFormatCore.dequantizeQInt4(
            packed: packed, shape: [2, 8],
            scale: OptimumQuantoFloatParam(values: scales, shape: [2, 2]),
            shift: OptimumQuantoFloatParam(values: shifts, shape: [2, 2]),
            config: OptimumQuantoConfig(weights: .qint4, axis: 0, groupSize: 4)
        )
        W42QuantFixture.assertClose(w.asArray(Float.self), ref, tol: 1e-5)
        W42QuantFixture.assertClose(try #require(out["\(stem).bias"]).asArray(Float.self), bias, tol: 1e-5)
    }

    private func verifyMarlinImport(in root: URL) async throws {
        let src = root.appending(component: "marlin-src")
        let dst = root.appending(component: "marlin-dst")
        try FileManager.default.createDirectory(at: src, withIntermediateDirectories: true)
        try W42QuantFixture.writeJSON([
            "model_type": "qwen3",
            "quantization_config": ["quant_method": "gptq_marlin", "bits": 4, "group_size": 16, "sym": true],
        ], to: src.appending(component: "config.json"))
        let geom = try MarlinGeometry.resolve(inFeatures: 16, outFeatures: 64, bits: .int4, groupSize: 16)
        let logicalQ: [UInt8] = (0 ..< (16 * 64)).map { UInt8(($0 * 5 + 3) & 0x0F) }
        let logicalS: [Float] = (0 ..< 64).map { Float(($0 % 8) + 1) * 0.125 }
        let packedQ = W42QuantFixture.packMarlinWeights(logicalQ: logicalQ, geometry: geom)
        let packedS = W42QuantFixture.packMarlinScales(logicalS: logicalS, geometry: geom)
        let bias: [Float] = (0 ..< 64).map { Float($0 - 32) * 0.01 }
        let stem = "model.layers.0.self_attn.o_proj"
        try save(arrays: [
            "\(stem).qweight": MLXArray(packedQ, geom.qweightShape),
            "\(stem).scales": MLXArray(packedS, geom.scalesShape),
            "\(stem).bias": MLXArray(bias, [64]),
        ], url: src.appending(component: "model.safetensors"))

        #expect(try UniversalSourceReader.detect(at: src).format == "hf:gptq-marlin:4:16")
        _ = try await UniversalSourceReader.exportCanonicalDense(from: src, to: dst, dtype: .float32)
        let out = try loadArrays(url: dst.appending(component: "model.safetensors"))
        let w = try #require(out["\(stem).weight"])
        #expect(w.shape == [64, 16] && out["\(stem).qweight"] == nil && out["\(stem).scales"] == nil)
        let ref = try MarlinUnshuffleCore.dequantizeToOutputMajor(
            qweight: packedQ, scales: packedS, qzeros: nil, indices: .none, geometry: geom
        )
        W42QuantFixture.assertClose(w.asArray(Float.self), ref, tol: 1e-5)
        W42QuantFixture.assertClose(try #require(out["\(stem).bias"]).asArray(Float.self), bias, tol: 1e-5)
    }
}
