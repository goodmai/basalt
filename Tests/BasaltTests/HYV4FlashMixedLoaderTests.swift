import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite(.serialized)
struct HYV4FlashMixedLoaderTests {
    private func fixture(in directory: URL, queryRank: Int = 64) throws -> HYV4FlashModel {
        let data = Data(TinyModel.Family.hyV4FlashConfig.utf8)
        var fields = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        var text = try #require(fields["text_config"] as? [String: Any])
        text["routed_expert_hidden_size"] = 128
        text["moe_intermediate_size"] = 128
        text["engram_lookup_table_size"] = 256
        text["q_lora_rank"] = queryRank
        fields["text_config"] = text
        fields["dfly_has_own_lm_head"] = true
        fields["dfly_logit_correction_rank"] = 128
        fields["dfly_logit_correction_intermediate_size"] = 128
        fields["quantization_config"] = HYV4FlashMixedConfigurationTests.fields()["quantization_config"]
        let config = try JSONSerialization.data(withJSONObject: fields)
        try config.write(to: directory.appending(component: "config.json"))
        return try HYV4FlashModel(configurationData: config)
    }

    private func checkpoint(_ source: HYV4FlashModel) throws -> [String: MLXArray] {
        let spec = HYV4FlashINT4PackingSpec()
        var raw = try W55HYV4FlashINT4TestSupport.buildMoERawWeights(config: source.config, spec: spec)
        raw["model.layers.1.engram_layer.lookup_table"] = MLXArray((0..<256).map(Int32.init))
        let correction = try W55HYV4FlashINT4TestSupport.buildDFlyRawWeights(
            config: source.config, spec: spec, useZeroPoints: false, scaleDType: .bfloat16, verifyCPU: false
        )
        raw.merge(correction) { _, new in new }
        for (key, value) in source.parameters().flattened() {
            if key.contains(".mlp.experts_") || key.hasPrefix("dfly.logit_correction.") && key.hasSuffix("_proj.weight") { continue }
            let name = key.replacingOccurrences(of: "dfly.dfly_layers.", with: "model.dfly_layers.")
                .replacingOccurrences(of: "dfly.lm_head.", with: "model.dfly_layers.lm_head.")
                .replacingOccurrences(of: ".mlp.router.gate.", with: ".mlp.gate.")
                .replacingOccurrences(of: ".mlp.router.e_score_", with: ".mlp.gate.e_score_")
            let group = HYV4FlashConverterPolicyCore.classifyCompressedTensorsGroup(for: name)
            if name.hasSuffix(".engram_layer.unified_per_hc_scales") {
                for head in 0..<source.config.hcMult { raw["\(name).\(head)"] = value[head] }
            } else if group == .linearFP8Block128 || group == .draftFP8BlockDFly {
                raw[name] = MLXArray.full(value.shape, values: MLXArray(0x38), dtype: .uint8)
                raw[name + "_scale"] = MLXArray.full(value.shape.map { ($0 + 127) / 128 }, values: MLXArray(0.00390625), dtype: .bfloat16)
            } else {
                raw[name] = value
            }
        }
        return raw
    }

    private func write(_ raw: [String: MLXArray], in directory: URL, omitFP8Tag: Bool = false) throws {
        let file = directory.appending(component: "model.safetensors")
        let scales = directory.appending(component: "scales.safetensors")
        let index = Dictionary(uniqueKeysWithValues: raw.keys.map { ($0, ($0.hasSuffix("_scale") ? scales : file).lastPathComponent) })
        try JSONSerialization.data(withJSONObject: ["weight_map": index]).write(to: directory.appending(component: "model.safetensors.index.json"))
        try MLX.save(arrays: raw.filter { $0.key.hasSuffix("_scale") }, url: scales)
        try MLX.save(arrays: raw.filter { !$0.key.hasSuffix("_scale") }, url: file)
        if omitFP8Tag { return }
        let saved = try Data(contentsOf: file)
        let n = Int(saved.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }.littleEndian)
        var header = try #require(try JSONSerialization.jsonObject(with: saved[8..<(8 + n)]) as? [String: Any])
        for (name, value) in raw where value.dtype == .uint8 {
            var entry = try #require(header[name] as? [String: Any])
            entry["dtype"] = "F8_E4M3"
            header[name] = entry
        }
        var json = try JSONSerialization.data(withJSONObject: header)
        while !json.count.isMultiple(of: 8) { json.append(32) }
        var bytes = withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) }
        bytes.append(json)
        bytes.append(saved.dropFirst(8 + n))
        try bytes.write(to: file)
    }

    @Test
    func diskPLELoadsMixedCheckpoint() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = try fixture(in: directory)
        try write(checkpoint(source), in: directory)
        let budget = ByteCount(1 << 30)
        await #expect(throws: BasaltError.self) {
            try await HYV4FlashMixedLoader.loadIfPresent(from: directory, budget: budget, kvBytes: budget, tokenizerLoader: ByteTokenizerLoader())
        }
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: directory)
        let template = "{% if reasoning_effort is defined and reasoning_effort == 'no_think' %}a{% else %}{{ messages[0]['content'] }}{% endif %}"
        try Data(template.utf8).write(to: directory.appending(component: "chat_template.jinja"))
        var config = EngineConfiguration(wiresWorkingSet: false)
        config.pleOnDisk = true
        let engine = MLXInferenceEngine(config)
        let container = try await engine.loadContainer(from: directory)
        let prompt = try await container.prepare(input: UserInput(chat: [.user("ab")]))
        #expect(prompt.text.tokens.reshaped(-1).asArray(Int32.self) == [3])
        let disabled = try await container.prepare(input: UserInput(chat: [.user("ab")], additionalContext: ["enable_thinking": false]))
        let direct = try await container.prepare(input: UserInput(chat: [.user("ab")], additionalContext: ["reasoning_effort": "no_think"]))
        #expect(disabled.text.tokens.reshaped(-1).asArray(Int32.self) == direct.text.tokens.reshaped(-1).asArray(Int32.self))
        #expect(disabled.text.tokens.reshaped(-1).asArray(Int32.self) != [3])
        try await container.perform { (context: ModelContext) throws -> Void in
            let model = try #require(context.model as? HYV4FlashModel)
            #expect(NGramRowStore.attachedTable(model) == "engram_layer.multi_head_embedding")
            let modules = model.leafModules().flattened()
            #expect(modules.count(where: { $0.1 is QuantizedSwitchLinear }) == 9)
            #expect(modules.count(where: { $0.1 is QuantizedLinear }) == 4)
            let weights = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
            for key in ["model.layers.1.self_attn.q_b_proj.weight", "dfly.dfly_layers.0.mlp.down_proj.weight", "dfly.lm_head.weight"] {
                let value = try #require(weights[key])
                #expect(value.dtype == .bfloat16)
                #expect(MLX.all(value .== Float(0.00390625)).item(Bool.self))
            }
            let cache = model.newCache(parameters: nil)
            for ids: [Int32] in [[1, 13, 61], [5]] {
                let logits = model(MLXArray(ids)[.newAxis], cache: cache)
                #expect(MLX.all(MLX.isFinite(logits)).item(Bool.self))
            }
        }
    }

}

extension HYV4FlashMixedLoaderTests {
    @Test func streamedMixedCheckpointMatchesResident() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = try fixture(in: directory)
        var raw = try checkpoint(source)
        for (key, value) in raw where key.hasSuffix("_proj_packed") {
            let words = (0..<value.size).map { UInt32($0 / 2048 + 1) * 0x1111_1111 }
            raw[key] = MLXArray(words, value.shape).view(dtype: .int32)
        }
        try write(raw, in: directory)
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: directory)
        var config = EngineConfiguration(wiresWorkingSet: false)
        config.pleOnDisk = true
        let resident = try await MLXInferenceEngine(config).loadContainer(from: directory)
        let expected = try await resident.perform { context in
            let model = try #require(context.model as? HYV4FlashModel)
            return Self.logits(model)
        }
        for slots in [0, 2, 4] {
            let bytes = ByteCount(Int64(slots * 9 * (128 * 64 + 128 * 2)))
            config.expertStreaming = ExpertStreaming(cacheBytes: bytes, wireArena: false)
            let fit = try #require(ModelFitAnalyzer.hyV4FlashStreamingFootprint(
                in: directory, streaming: config.expertStreaming, kv: .zero, host: .current()
            ))
            #expect(fit.expertCache == bytes)
            let streamed = try await MLXInferenceEngine(config).loadContainer(from: directory)
            try await streamed.perform { (context: ModelContext) throws -> Void in
                let model = try #require(context.model as? HYV4FlashModel)
                let store = try #require(ExpertStreamingLoader.store(in: model))
                #expect(store.layouts.count == 9)
                #expect(store.groups.map(\.layer) == [1, 2, 3])
                #expect(store.capacity == bytes)
                #expect(store.stats.bytesRead == .zero)
                #expect(store.expertBytes == ByteCount(4 * 9 * 8448))
                #expect(NGramRowStore.attachedTable(model) == "engram_layer.multi_head_embedding")
                let actual = Self.logits(model)
                #expect(actual.elementsEqual(expected))
                #expect(store.stats.bytesRead > .zero)
                if slots == 4 { #expect(store.stats.hits > 0) }
            }
        }
    }

    @Test(arguments: ["invalidScale", "truncated", "denseConflict", "budget", "negativeCache", "ramTier"])
    func refusesInvalidStream(_ fault: String) async throws {
        let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = try fixture(in: directory)
        var raw = try checkpoint(model)
        let key = "model.layers.1.mlp.experts.gate_up_proj_scale"
        let scale = try #require(raw[key])
        if fault == "invalidScale" { raw[key] = (scale * Float.nan).asType(.bfloat16) }
        if fault == "denseConflict" { raw["model.layers.1.mlp.experts_gate_proj.weight"] = MLXArray(Float(1)) }
        try write(raw, in: directory)
        if fault == "truncated" {
            let url = directory.appending(component: "scales.safetensors")
            let data = try Data(contentsOf: url)
            try data.dropLast().write(to: url)
        }
        var cache = ExpertStreaming(cacheBytes: ByteCount(fault == "negativeCache" ? -1 : 1 << 20), wireArena: false)
        if fault == "ramTier" { cache.ramTierBytes = ByteCount(1 << 30) }
        let budget = fault == "budget" ? ModelFitAnalyzer.defaultNGramRowCacheBytes + ByteCount(12 << 20) : ByteCount(1 << 30)
        await #expect(throws: BasaltError.self) {
            try await HYV4FlashMixedLoader.loadIfPresent(
                from: directory, budget: budget, kvBytes: .zero, tokenizerLoader: ByteTokenizerLoader(), streaming: cache
            )
        }
    }

    private static func logits(_ model: HYV4FlashModel) -> [Float] {
        let cache = model.newCache(parameters: nil)
        let inputs: [[Int32]] = [Array(1...35), [5], [7]]
        return inputs.flatMap { ids in
            model(MLXArray(ids)[.newAxis], cache: cache).asType(.float32).asArray(Float.self)
        }
    }

}

extension HYV4FlashMixedLoaderTests {
    @Test func accountsForDecodedWeights() throws {
        let weights = [
            "projection.weight": MLXArray.zeros([16], dtype: .uint8),
            "projection.weight_scale": MLXArray.ones([1], dtype: .bfloat16),
            "gate_up_proj_scale": MLXArray.ones([4], dtype: .bfloat16),
            "dfly.logit_correction.out_proj.weight_scale": MLXArray.ones([1], dtype: .bfloat16),
            "lm_head.weight": MLXArray.ones([8], dtype: .float32),
        ]
        let required = ModelFitAnalyzer.defaultNGramRowCacheBytes + ByteCount(32 + 2 + 16 + 4 + 32)
        try HYV4FlashMixedLoader.checkBudget(weights, budget: required)
        #expect(throws: BasaltError.self) { try HYV4FlashMixedLoader.checkBudget(weights, budget: required - ByteCount(1)) }
    }

    @Test(arguments: [
        "missing", "wrongShape", "nonfinite", "orphan", "denseConflict", "missingShape", "missingWeight", "map", "dtype",
        "budget", "extraLayer", "u8", "duplicate", "channel", "truncatedMap", "unequalChannels", "stackedConflict",
    ])
    func invalidMixedWeightsFailClosed(_ fault: String) throws {
        let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let model = try fixture(in: directory)
        var raw = try checkpoint(model)
        let scale = "model.layers.1.self_attn.q_b_proj.weight_scale"
        switch fault {
        case "missing": raw[scale] = nil
        case "wrongShape": raw[scale] = MLXArray.ones([3, 3], dtype: .bfloat16)
        case "nonfinite": raw[scale] = raw[scale].map { $0 * Float.nan }.map { $0.asType(.bfloat16) }
        case "orphan": raw["model.layers.0.mlp.gate_proj.weight_scale"] = MLXArray.ones([1], dtype: .bfloat16)
        case "denseConflict": raw["model.layers.1.mlp.experts_gate_proj.weight"] = MLXArray(Float(1))
        case "missingShape": raw["model.dfly_layers.logit_correction.gate_proj.weight_shape"] = nil
        case "missingWeight": raw["model.norm.weight"] = nil
        case "map": raw["model.layers.1.engram_layer.lookup_table"] = nil
        case "dtype": raw["model.norm.weight"] = MLXArray.ones([128], dtype: .int32)
        case "extraLayer": raw["model.layers.10.mlp.gate_proj.weight"] = MLXArray(Float(1))
        case "duplicate": raw["language_model.model.norm.weight"] = raw["model.norm.weight"]
        case "channel": raw["model.layers.1.engram_layer.unified_per_hc_scales.2"] = nil
        case "truncatedMap": raw["model.layers.1.engram_layer.lookup_table"] = MLXArray((0..<255).map(Int32.init))
        case "unequalChannels": raw["model.layers.1.engram_layer.unified_per_hc_scales.1"] = MLXArray.ones([127])
        case "stackedConflict": raw["model.layers.1.engram_layer.unified_per_hc_scales"] = MLXArray.ones([4, 128])
        default: break
        }
        try write(raw, in: directory, omitFP8Tag: fault == "u8")
        let budget = fault == "budget" ? ByteCount.zero : ByteCount(1 << 30)
        #expect(throws: BasaltError.self) { try HYV4FlashMixedLoader.loadWeights(from: directory, into: model, budget: budget) }
        #expect(NGramRowStore.attachedTable(model) == nil)
    }
}

extension HYV4FlashMixedLoaderTests {
    @Test func signedBlocksMatchDensePrefillAndDecode() throws {
        let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }
        let dense = try withRandomState(MLXRandom.RandomState(seed: 1878)) {
            try fixture(in: directory, queryRank: 160)
        }
        let mixed = try fixture(in: directory, queryRank: 160)
        var raw = try checkpoint(dense)
        let key = "model.layers.1.self_attn.q_b_proj.weight"
        let shape = try #require(raw[key]?.shape)
        try #require(shape == [256, 160])
        let codes: [UInt8] = [0x38, 0xB0, 0x3C, 0xC0, 0x00, 0x28]
        let values: [Float] = [1, -0.5, 1.5, -2, 0, 0.25]
        let scales: [Float] = [1, 3, 5, 7].map { Float($0) / 512 }
        let indices = (0..<(shape[0] * shape[1])).map { ($0 / 160 + $0 % 160) % codes.count }
        raw[key] = MLXArray(indices.map { codes[$0] }, shape)
        raw[key + "_scale"] = MLXArray(scales, [2, 2]).asType(.bfloat16)
        let expected = indices.enumerated().map { i, index in
            values[index] * scales[(i / 160 / 128) * 2 + (i % 160) / 128]
        }
        try write(raw, in: directory)
        try HYV4FlashMixedLoader.loadWeights(from: directory, into: mixed, budget: ByteCount(1 << 30))
        let actual = try #require(mixed.parameters().flattened().first { $0.0 == key }?.1)
        #expect(actual.dtype == .bfloat16)
        #expect(actual.asType(.float32).asArray(Float.self).elementsEqual(expected))
        try prepareDense(dense, raw: raw, key: key, reference: MLXArray(expected, shape).asType(.bfloat16))
        dense.train(false)
        mixed.train(false)
        let caches = (dense.newCache(parameters: nil), mixed.newCache(parameters: nil))
        for ids: [Int32] in [[1, 13, 61, 7], [5], [9]] {
            let input = MLXArray(ids)[.newAxis]
            let lhs = dense(input, cache: caches.0)
            let rhs = mixed(input, cache: caches.1)
            #expect(MLX.all(MLX.isFinite(lhs)).item(Bool.self) && MLX.all(MLX.isFinite(rhs)).item(Bool.self))
            #expect(W55HYV4FlashINT4TestSupport.maxAbsDiff(lhs, rhs) <= 0.05)
            #expect(W55HYV4FlashINT4TestSupport.relativeL2(lhs, rhs) <= 0.02)
            #expect(W55HYV4FlashINT4TestSupport.greedyTokens(lhs) == W55HYV4FlashINT4TestSupport.greedyTokens(rhs))
        }
    }

    private func prepareDense(_ model: HYV4FlashModel, raw: [String: MLXArray], key: String, reference: MLXArray) throws {
        let packed = raw.filter { $0.key.contains(".mlp.experts.") || $0.key.contains(".logit_correction.") }
        let report = try HYV4FlashINT4Loader.applyINT4Weights(packed, to: model, mode: .denseDecompressed, denseDType: .float32)
        try #require(report.denseSwitchModulesBound == 9 && report.denseDFlyModulesBound == 4)
        var projections = raw.filter { $0.key.hasSuffix(".engram_layer.lookup_table") }
        for (name, tensor) in raw where tensor.dtype == .uint8 {
            let path = HYV4FlashCheckpoint.canonicalizeKey(name)
            projections[path] = name == key ? reference : MLXArray.full(tensor.shape, values: MLXArray(0.00390625), dtype: .bfloat16)
        }
        try model.update(parameters: ModuleParameters.unflattened(projections), verify: [.shapeMismatch, .noUnusedKeys])
        try model.prepare()
    }
}
