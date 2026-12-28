import ArgumentParser
import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltInference

@Suite("Matryoshka slice CLI option parsing and conflict validation (#1594)")
struct MatryoshkaSliceCLIOptionsTests {
    @Test("ConvertSubcommand parses valid Matryoshka slice flags and exposes CLI help")
    func parsesValidMatryoshkaFlagsAndHelp() throws {
        let help = ConvertSubcommand.helpMessage()
        for flag in [
            "--matryoshka-layers",
            "--matryoshka-kept-layers",
            "--matryoshka-ffn-ratio",
            "--matryoshka-hidden-ratio",
            "--matryoshka-kv-head-ratio",
            "--matryoshka-attention-head-ratio",
        ] {
            #expect(help.contains(flag), "Missing \(flag) in ConvertSubcommand help")
        }

        let prefixCmd = try ConvertSubcommand.parse([
            "/tmp/src",
            "--matryoshka-layers", "2",
            "--matryoshka-ffn-ratio", "0.5",
            "--matryoshka-hidden-ratio", "0.5",
            "--out", "/tmp/child",
        ])
        #expect(prefixCmd.matryoshka.hasMatryoshkaSliceFlag)
        let prefixOpts = try prefixCmd.matryoshka.buildExportOptions()
        #expect(prefixOpts == MatryoshkaSliceExportOptions(
            layerCount: 2,
            keptLayers: nil,
            mlpWidthRatio: 0.5,
            hiddenRatio: 0.5,
            kvHeadRatio: 1.0,
            attentionHeadRatio: nil
        ))

        let subsetCmd = try ConvertSubcommand.parse([
            "/tmp/src",
            "--matryoshka-kept-layers", "0,2",
            "--matryoshka-kv-head-ratio", "0.5",
            "--matryoshka-attention-head-ratio", "0.5",
            "--out", "/tmp/child_subset",
        ])
        let subsetOpts = try subsetCmd.matryoshka.buildExportOptions()
        #expect(subsetOpts == MatryoshkaSliceExportOptions(
            layerCount: nil,
            keptLayers: [0, 2],
            mlpWidthRatio: 1.0,
            hiddenRatio: nil,
            kvHeadRatio: 0.5,
            attentionHeadRatio: 0.5
        ))
    }

    @Test("ConvertSubcommand rejects invalid Matryoshka ratios, layer counts, and kept-layer lists fail-closed")
    func rejectsInvalidMatryoshkaValues() {
        let badArgSets: [[String]] = [
            ["/tmp/src", "--matryoshka-layers", "0", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers=-1", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "70000", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "2", "--matryoshka-kept-layers", "0,1", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-kept-layers", "", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-kept-layers", "0,,2", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-kept-layers", "2,1", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-kept-layers", "0,0", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-kept-layers=-1,0", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-kept-layers", "abc", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-ffn-ratio", "0", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-ffn-ratio=-0.5", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-ffn-ratio", "1.5", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-ffn-ratio", "nan", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-ffn-ratio", "inf", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-hidden-ratio", "0", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-hidden-ratio", "1.25", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-kv-head-ratio", "0", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-attention-head-ratio", "2.0", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1"],
            ["/tmp/src", "--matryoshka-layers", "1", "--register-cache", "local/sliced"],
        ]
        for args in badArgSets {
            #expect(throws: (any Error).self, "Expected rejection for \(args)") {
                _ = try ConvertSubcommand.parse(args)
            }
        }
    }

    @Test("ConvertSubcommand rejects Matryoshka flags combined with conflicting unified, surgery, or legacy flags")
    func rejectsConflictingConversionFlags() {
        let conflicts: [[String]] = [
            ["/tmp/src", "--matryoshka-layers", "1", "--to", "affine:4:64", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--surgery", "tucker3d-gaugerope", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--quantize", "affine:4:64", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--dequantize", "bf16", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--adapter", "/tmp/adp", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--format", "hf", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--container", "bslt", "--out", "/tmp/o"],
            ["/tmp/model.gguf", "--matryoshka-layers", "1", "--template", "/tmp/tpl", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--pv-tune", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--experimental-pv-tune", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--experimental-macaq", "affine:4:64", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--experimental-macaq-refine", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--experimental-flatquant", "4:64", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--experimental-qtip", "2.0", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--sinq", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--qat-refine", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--quant-plan", "knapsack", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--text-only", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--expert-pack", "--out", "/tmp/o"],
            ["/tmp/src", "--matryoshka-layers", "1", "--cluster-peers", "127.0.0.1:8080", "--out", "/tmp/o"],
        ]
        for args in conflicts {
            #expect(throws: (any Error).self, "Expected conflict rejection for \(args)") {
                _ = try ConvertSubcommand.parse(args)
            }
        }
    }
}

@Suite("Matryoshka slice CLI live export and UniversalModelConverter parity (#1594)", .serialized)
struct MatryoshkaSliceCLILiveTests {
    @Test("CLI models convert runs end-to-end Matryoshka export from tiny MatFormer checkpoint with exact shapes and reload parity")
    func cliEndToEndDenseExportAndReload() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "matryoshka-cli-dense-\(UUID().uuidString)")
        let srcDir = tmp.appending(component: "parent")
        let childDir = tmp.appending(component: "child")
        try fm.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let parent = try Self.writeTinyMatFormerFixture(to: srcDir)
        var cmd = try ConvertSubcommand.parse([
            srcDir.path,
            "--matryoshka-layers", "1",
            "--matryoshka-ffn-ratio", "0.5",
            "--matryoshka-hidden-ratio", "0.5",
            "--matryoshka-kv-head-ratio", "0.5",
            "--matryoshka-attention-head-ratio", "0.5",
            "--out", childDir.path,
        ])
        try await cmd.run()

        let childConfigData = try Data(contentsOf: childDir.appending(component: "config.json"))
        let childConfig = try JSONDecoder().decode(MatFormerConfiguration.self, from: childConfigData)
        #expect(childConfig.numHiddenLayers == 1)
        #expect(childConfig.hiddenSize == 32)
        #expect(childConfig.intermediateSize == 64)
        #expect(childConfig.numAttentionHeads == 2)
        #expect(childConfig.numKeyValueHeads == 1)
        #expect(childConfig.resolvedHeadDim == 16)
        #expect(childConfig.vocabSize == 256)

        let manifest = try JSONDecoder().decode(
            MatryoshkaSliceManifest.self,
            from: try Data(contentsOf: childDir.appending(component: MatryoshkaSliceManifest.fileName))
        )
        #expect(manifest.schemaVersion == MatryoshkaSliceManifest.currentSchemaVersion)
        #expect(manifest.keptLayers == [0] && manifest.layerIndexMap == ["0": 0])
        #expect(manifest.shardFiles == ["model.safetensors"])
        #expect(manifest.plan.parameterReductionPercent > 0.0 && manifest.plan.memorySavingsBytes > 0)
        #expect(manifest.plan.projectedDecodeSpeedup > 1.0)
        #expect(fm.fileExists(atPath: childDir.appending(component: "tokenizer.json").path))

        let indexManifest = try SafetensorsIndexResolver.resolve(in: childDir)
        #expect(indexManifest.isIndexDriven)
        let loaded = try MLX.loadArrays(url: childDir.appending(component: "model.safetensors"))
        #expect(Set(try #require(indexManifest.weightMap).keys) == Set(loaded.keys))
        #expect(manifest.tensorCount == loaded.count)
        try Self.verifyExpectedDenseSliceShapes(loaded)

        let child = try MatFormerModel(configurationData: childConfigData)
        try child.update(parameters: ModuleParameters.unflattened(loaded), verify: [.all])
        let prompt = MLXArray([Int32(2), 9, 17, 42]).reshaped(1, 4)
        let parentLogits = try parent.forward(prompt, slice: manifest.plan.sliceSpec, cache: nil).asType(.float32)
        let childLogits = try child.forward(prompt, granularity: .extraLarge, cache: nil).asType(.float32)
        eval(parentLogits, childLogits)
        #expect(MLX.abs(parentLogits - childLogits).max().item(Float.self) < 1e-5)
        #expect(MLX.argMax(parentLogits, axis: -1).asArray(Int32.self) == MLX.argMax(childLogits, axis: -1).asArray(Int32.self))
    }

    @Test("UniversalModelConverter.exportMatryoshkaSlice preserves mixed Q4+Q8 group width and uppercase AFFINE metadata")
    func mixedQ4Q8AndUppercaseAffineExportAndReload() throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "matryoshka-cli-mixed-\(UUID().uuidString)")
        let mixedDir = tmp.appending(component: "parent_mixed")
        let upperDir = tmp.appending(component: "parent_upper_affine")
        try fm.createDirectory(at: mixedDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: upperDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }

        let parent = try Self.writeMixedQ4Q8MatFormerFixture(to: mixedDir, modeLabel: "affine")
        _ = try Self.writeMixedQ4Q8MatFormerFixture(to: upperDir, modeLabel: "AFFINE")

        let alignedDst = tmp.appending(component: "child_aligned")
        let alignedOpts = MatryoshkaSliceExportOptions(layerCount: 1, mlpWidthRatio: 0.5)
        let alignedRes = try UniversalModelConverter.exportMatryoshkaSlice(from: mixedDir, to: alignedDst, options: alignedOpts)
        #expect(alignedRes.childConfiguration.numHiddenLayers == 1 && alignedRes.childConfiguration.intermediateSize == 64)
        #expect(alignedRes.manifest.plan.geometry.quantization.groupSize == 64)

        let cfgData = try Data(contentsOf: alignedDst.appending(component: "config.json"))
        let baseCfg = try JSONDecoder().decode(BaseConfiguration.self, from: cfgData)
        let child = try MatFormerModel(configurationData: cfgData)
        try loadWeights(modelDirectory: alignedDst, model: child, perLayerQuantization: baseCfg.perLayerQuantization)
        let prompt = MLXArray([Int32(1), 5, 13, 29]).reshaped(1, 4)
        let parentLogits = try parent.forward(prompt, slice: alignedRes.manifest.plan.sliceSpec, cache: nil).asType(.float32)
        let childLogits = try child.forward(prompt, granularity: .extraLarge, cache: nil).asType(.float32)
        eval(parentLogits, childLogits)
        #expect(MLX.abs(parentLogits - childLogits).max().item(Float.self) < 1e-4)

        let upperDst = tmp.appending(component: "child_upper_affine")
        let upperRes = try UniversalModelConverter.exportMatryoshkaSlice(from: upperDir, to: upperDst, options: alignedOpts)
        #expect(upperRes.manifest.plan.geometry.quantization.mode == "affine")
        #expect(upperRes.manifest.plan.geometry.quantization.groupSize == 64)
    }

    @Test("Matryoshka slice export rejects unaligned mixed-group hidden width, out-of-range layer counts, and non-integer ratios fail-closed")
    func guardsRejectUnalignedHiddenAndOutOfRangeLayers() async throws {
        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appending(component: "matryoshka-cli-guards-\(UUID().uuidString)")
        let mixedDir = tmp.appending(component: "parent_mixed")
        try fm.createDirectory(at: mixedDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmp) }
        _ = try Self.writeMixedQ4Q8MatFormerFixture(to: mixedDir, modeLabel: "affine")

        let rejectedCases: [(String, MatryoshkaSliceExportOptions)] = [
            ("child_unaligned", MatryoshkaSliceExportOptions(layerCount: 1, hiddenRatio: 0.5)),
            ("child_too_many_layers", MatryoshkaSliceExportOptions(layerCount: 3)),
            ("child_non_integer_hidden", MatryoshkaSliceExportOptions(hiddenRatio: 0.3)),
        ]
        for (name, options) in rejectedCases {
            let dst = tmp.appending(component: name)
            #expect(throws: BasaltError.self) {
                _ = try UniversalModelConverter.exportMatryoshkaSlice(from: mixedDir, to: dst, options: options)
            }
            #expect(!fm.fileExists(atPath: dst.path))
        }

        let cliBadLayersDst = tmp.appending(component: "cli_bad_layers")
        await #expect(throws: ExitCode.self) {
            var cliBadCmd = try ConvertSubcommand.parse([mixedDir.path, "--matryoshka-layers", "3", "--out", cliBadLayersDst.path])
            try await cliBadCmd.run()
        }
        #expect(!fm.fileExists(atPath: cliBadLayersDst.path))
        #expect(try fm.contentsOfDirectory(atPath: tmp.path).filter { $0.contains(".staging-") }.isEmpty)
    }
}

private extension MatryoshkaSliceCLILiveTests {
    static func writeTinyMatFormerFixture(to dir: URL) throws -> MatFormerModel {
        let model = try #require(try TinyModel.make(.matformer) as? MatFormerModel)
        try Data(TinyModel.Family.matformer.config.utf8).write(to: dir.appending(component: "config.json"))
        try Data(#"{"version":"1.0"}"#.utf8).write(to: dir.appending(component: "tokenizer.json"))
        let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try MLX.save(arrays: weights, url: dir.appending(component: "model.safetensors"))
        return model
    }

    static func writeMixedQ4Q8MatFormerFixture(to dir: URL, modeLabel: String) throws -> MatFormerModel {
        let model = try #require(try TinyModel.make(.matformer) as? MatFormerModel)
        MLXNN.quantize(model: model) { path, module in
            guard module is Linear else { return nil }
            if path == "model.layers.0.mlp.gate_proj" {
                return (groupSize: 64, bits: 8, mode: .affine)
            }
            return (groupSize: 32, bits: 4, mode: .affine)
        }
        eval(model)
        let baseData = Data(TinyModel.Family.matformer.config.utf8)
        var raw = try #require(JSONSerialization.jsonObject(with: baseData) as? [String: Any])
        raw["quantization"] = [
            "bits": 4,
            "group_size": 32,
            "mode": modeLabel,
            "model.layers.0.mlp.gate_proj": ["bits": 8, "group_size": 64, "mode": modeLabel],
        ] as [String: Any]
        let cfgData = try JSONSerialization.data(withJSONObject: raw, options: [.prettyPrinted, .sortedKeys])
        try cfgData.write(to: dir.appending(component: "config.json"))
        let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try MLX.save(arrays: weights, url: dir.appending(component: "model.safetensors"))
        return model
    }

    static func verifyExpectedDenseSliceShapes(_ loaded: [String: MLXArray]) throws {
        let expected: [String: [Int]] = [
            "model.embed_tokens.weight": [256, 32],
            "lm_head.weight": [256, 32],
            "model.norm.weight": [32],
            "model.layers.0.input_layernorm.weight": [32],
            "model.layers.0.post_attention_layernorm.weight": [32],
            "model.layers.0.self_attn.q_proj.weight": [32, 32],
            "model.layers.0.self_attn.k_proj.weight": [16, 32],
            "model.layers.0.self_attn.v_proj.weight": [16, 32],
            "model.layers.0.self_attn.o_proj.weight": [32, 32],
            "model.layers.0.mlp.gate_proj.weight": [64, 32],
            "model.layers.0.mlp.up_proj.weight": [64, 32],
            "model.layers.0.mlp.down_proj.weight": [32, 64],
        ]
        for (key, shape) in expected {
            let tensor = try #require(loaded[key], "Missing expected tensor \(key)")
            #expect(tensor.shape == shape, "Shape mismatch for \(key): got \(tensor.shape), expected \(shape)")
        }
        #expect(loaded.keys.filter { $0.contains("layers.1.") }.isEmpty)
    }
}
