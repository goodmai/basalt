import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W48LAMQAll11LoaderTests", .serialized)
struct W48LAMQAll11LoaderTests {
    private static let allElevenSpecs: [String] = [
        "lamq:nested4",
        "lamq:rtr4",
        "lamq:rtr3",
        "lamq:rtr2",
        "lamq:ht3",
        "lamq:ht2",
        "lamq:rtr0p5",
        "lamq:lm4",
        "lamq:lm5",
        "lamq:lm6",
        "lamq:lm8",
    ]
    private static let biasPaths = [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.mlp.down_proj",
    ]
    private static let prompt: [Int32] = [3, 7, 11, 15, 19, 23, 27, 31]

    @Test("Catalog lamq:* target list matches all 11 tested converter targets")
    func catalogMatchesAllElevenSpecs() {
        let catalog = QuantizationTarget.standardCatalogSpecs.filter { $0.hasPrefix("lamq:") }
        #expect(Self.allElevenSpecs.count == 11)
        #expect(Set(catalog) == Set(Self.allElevenSpecs))
    }

    @Test("All 11 lamq:* targets convert, pass metadata and deep-check, load via engine, and match #228 reference", arguments: allElevenSpecs)
    func allElevenTargetsRoundTripUnbiased(_ spec: String) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("w48-lamq-\(spec.replacingOccurrences(of: ":", with: "-"))")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = try PackedCheckpointFixtures.source(.qwen3Small, under: root)
        let packed = try await convertDirectory(from: source, spec: spec, under: root)
        let loaded = try loadManifestAndRaw(in: packed, expectedSpec: spec)
        let problems = await ModelDeepCheck.loadProblems(
            configuration: loaded.configData, tensors: loaded.header.tensors,
            metadata: loaded.metadata, lamqManifest: loaded.manifestData)
        #expect(problems.isEmpty)
        let baseline = try BlockFP8TestFixtures.runPrefillAndDecode(
            model: buildReference(raw: loaded.raw, manifest: loaded.manifest, includeBiases: false),
            prompt: Self.prompt, decodeSteps: 2)
        let isPackedKernel = spec == "lamq:nested4" || spec == "lamq:rtr4"
        let tol: Float = isPackedKernel ? 0.05 : 1e-4
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
        let container = try await engine.loadContainer(from: packed)
        try await container.perform { context in
            let leaves = Dictionary(context.model.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
            let down = try #require(leaves["model.layers.0.mlp.down_proj"] as? Linear)
            #expect((down is LAMQPackedLinear) == isPackedKernel)
            let run = try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: Self.prompt, decodeSteps: 2)
            #expect(!run.prefillFlat.isEmpty && run.prefillFlat.allSatisfy { $0.isFinite })
            #expect(run.decodeFlats.allSatisfy { !$0.isEmpty && $0.allSatisfy { $0.isFinite } })
            #expect(run.greedyTokens == baseline.greedyTokens)
            #expect(try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, baseline.prefillFlat) < tol)
            #expect(try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, baseline.decodeFlats) < tol)
        }
    }

    @Test("All 11 lamq:* targets preserve Linear biases and match biased #228 reference", arguments: allElevenSpecs)
    func allElevenTargetsPreserveBias(_ spec: String) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("w48-lamq-bias-\(spec.replacingOccurrences(of: ":", with: "-"))")
        defer { try? FileManager.default.removeItem(at: root) }
        let (source, expectedBiases) = try writeBiasedSource(under: root)
        let packed = try await convertDirectory(from: source, spec: spec, under: root)
        let loaded = try loadManifestAndRaw(in: packed, expectedSpec: spec)
        for path in Self.biasPaths {
            #expect(loaded.manifest.layers[path]?.hasBias == true)
        }
        #expect(loaded.manifest.layers["model.layers.0.mlp.up_proj"]?.hasBias == false)
        let biasedBaseline = try BlockFP8TestFixtures.runPrefillAndDecode(
            model: buildReference(raw: loaded.raw, manifest: loaded.manifest, includeBiases: true),
            prompt: Self.prompt, decodeSteps: 2)
        let unbiasedBaseline = try BlockFP8TestFixtures.runPrefillAndDecode(
            model: buildReference(raw: loaded.raw, manifest: loaded.manifest, includeBiases: false),
            prompt: Self.prompt, decodeSteps: 2)
        let isPackedKernel = spec == "lamq:nested4" || spec == "lamq:rtr4"
        let tol: Float = isPackedKernel ? 0.05 : 1e-4
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
        let container = try await engine.loadContainer(from: packed)
        try await container.perform { context in
            let params = Dictionary(context.model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
            for (biasKey, expected) in expectedBiases {
                let actual = try #require(params[biasKey]).asType(.float32)
                eval(actual)
                #expect(try BlockFP8TestFixtures.maxAbsDiff(actual.asArray(Float.self), expected) < 1e-3)
            }
            let run = try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: Self.prompt, decodeSteps: 2)
            #expect(!run.prefillFlat.isEmpty && run.prefillFlat.allSatisfy { $0.isFinite })
            #expect(run.greedyTokens == biasedBaseline.greedyTokens)
            #expect(try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, biasedBaseline.prefillFlat) < tol)
            #expect(try BlockFP8TestFixtures.maxDecodeDiff(run.decodeFlats, biasedBaseline.decodeFlats) < tol)
            #expect(try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, unbiasedBaseline.prefillFlat) > 1e-3)
        }
    }

    @Test("Mixed-bit quantPlan, embedBuckets, and flashSplit load cleanly on lamq:rtr3 and lamq:lm4", arguments: ["lamq:rtr3", "lamq:lm4"])
    func mixedPlanAndEmbedBucketsLoad(_ spec: String) async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("w48-lamq-mixed-\(spec.replacingOccurrences(of: ":", with: "-"))")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = try PackedCheckpointFixtures.source(.qwen3Small, under: root)
        let packed = try await convertDirectory(
            from: source, spec: spec, under: root, quantPlan: .accuracyFirst, embedBuckets: true, flashSplit: 0.25)
        let loaded = try loadManifestAndRaw(in: packed, expectedSpec: spec)
        #expect(loaded.manifest.embedBuckets && !(loaded.manifest.embeddingBuckets ?? [:]).isEmpty)
        let problems = await ModelDeepCheck.loadProblems(
            configuration: loaded.configData, tensors: loaded.header.tensors,
            metadata: loaded.metadata, lamqManifest: loaded.manifestData)
        #expect(problems.isEmpty)
        let baseline = try BlockFP8TestFixtures.runPrefillAndDecode(
            model: buildReference(raw: loaded.raw, manifest: loaded.manifest, includeBiases: false),
            prompt: Self.prompt, decodeSteps: 2)
        let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
        let container = try await engine.loadContainer(from: packed)
        try await container.perform { context in
            let run = try BlockFP8TestFixtures.runPrefillAndDecode(model: context.model, prompt: Self.prompt, decodeSteps: 2)
            #expect(!run.prefillFlat.isEmpty && run.prefillFlat.allSatisfy { $0.isFinite })
            #expect(run.greedyTokens == baseline.greedyTokens)
            #expect(try BlockFP8TestFixtures.maxAbsDiff(run.prefillFlat, baseline.prefillFlat) < 0.05)
        }
    }

    @Test("Unknown, corrupt, or non-LAMQ metadata fails closed while absent metadata returns nil")
    func unknownAndCorruptSpecsFailClosed() async throws {
        let root = try BlockFP8TestFixtures.makeTempDirectory("w48-lamq-reject")
        defer { try? FileManager.default.removeItem(at: root) }
        let source = try PackedCheckpointFixtures.source(.qwen3Small, under: root)
        let validDir = try await convertDirectory(from: source, spec: "lamq:lm6", under: root)
        let loaded = try loadManifestAndRaw(in: validDir, expectedSpec: "lamq:lm6")
        let emptyFields: [String: Any] = ["model_type": "qwen3"]
        #expect(LAMQPackedLoader.metadata(emptyFields) == nil)
        #expect(try LAMQPackedLoader(emptyFields, data: nil) == nil)
        let nullFields: [String: Any] = ["model_type": "qwen3", LAMQUniversalConverter.configKey: NSNull()]
        #expect(LAMQPackedLoader.metadata(nullFields) == nil)
        #expect(try LAMQPackedLoader(nullFields, data: nil) == nil)
        for badTarget in ["lamq:lm7", "lamq:unknown", "lamq:rtr5", "lamq:ht4", "affine:4:64", ""] {
            var badFields = loaded.fields
            var meta = try #require(badFields[LAMQUniversalConverter.configKey] as? [String: Any])
            meta["target"] = badTarget
            badFields[LAMQUniversalConverter.configKey] = meta
            #expect(LAMQPackedLoader.metadata(badFields) == nil)
            #expect(LAMQPackedLoader.manifestURL(in: validDir, fields: badFields) == nil)
            #expect(throws: BasaltError.self) { _ = try LAMQPackedLoader(badFields, data: loaded.manifestData) }
            #expect(throws: BasaltError.self) { _ = try NativePackedLoader(badFields, lamqManifest: loaded.manifestData) }
        }
        try await assertCorruptMetadataAndDirectory(validDir: validDir, loaded: loaded, under: root)
        try await assertCorruptBiasRejections(under: root)
    }
}

extension W48LAMQAll11LoaderTests {
    private struct LoadedCheckpoint {
        let fields: [String: Any]
        let configData: Data
        let manifestData: Data
        let manifest: LAMQPackedManifest
        let raw: [String: MLXArray]
        let metadata: [String: String]
        let header: ModelInspector.SafetensorsHeader
    }

    private func convertDirectory(
        from source: URL,
        spec: String,
        under root: URL,
        quantPlan: LAMQQuantPlan? = nil,
        embedBuckets: Bool = false,
        flashSplit: Double? = nil
    ) async throws -> URL {
        let target = try QuantizationTarget.parse(spec)
        let packed = root.appending(component: "packed-\(UUID().uuidString)")
        var request = ModelConversionRequest(source: source.path, outputId: "packed", target: target, stream: false)
        request.quantPlan = quantPlan
        request.embedBuckets = embedBuckets
        request.flashSplitHotFraction = flashSplit
        _ = try await LAMQUniversalConverter.convertDirectory(
            request: request, sourceURL: source, outputURL: packed, onProgress: { _ in })
        try Qwen4MoeWave12Fixtures.writeMinimalTokenizer(to: packed)
        return packed
    }

    private func writeBiasedSource(under root: URL) throws -> (URL, [String: [Float]]) {
        let source = root.appending(component: "biased-source")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        var config = try #require(try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as? [String: Any])
        config["model_type"] = "qwen3"
        config[InjectedBiasLoader.configKey] = true
        try JSONSerialization.data(withJSONObject: config).write(to: source.appending(component: "config.json"))
        let model = try TinyModel.make(.qwen3Small)
        var arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        var expected: [String: [Float]] = [:]
        for (offset, path) in Self.biasPaths.enumerated() {
            let values = (0 ..< 64).map { idx in Float(((idx + offset * 3) % 7) - 3) * 0.125 + 0.25 }
            let key = path + ".bias"
            arrays[key] = MLXArray(values, [64]).asType(.bfloat16)
            expected[key] = values
        }
        eval(Array(arrays.values))
        try save(arrays: arrays, metadata: ["format": "mlx"], url: source.appending(component: "model.safetensors"))
        return (source, expected)
    }

    private func loadManifestAndRaw(in directory: URL, expectedSpec: String) throws -> LoadedCheckpoint {
        let configData = try Data(contentsOf: directory.appending(component: "config.json"))
        let fields = try #require(try JSONSerialization.jsonObject(with: configData) as? [String: Any])
        let meta = try #require(LAMQPackedLoader.metadata(fields))
        #expect(meta["format"] as? String == LAMQUniversalConverter.formatIdentifier)
        #expect(meta["target"] as? String == expectedSpec)
        #expect(LAMQPackedLoader.manifestURL(in: directory, fields: fields) != nil)
        let manifestData = try Data(contentsOf: directory.appending(component: LAMQUniversalConverter.manifestFileName))
        let manifest = try LAMQUniversalConverter.packedManifest(manifestData, path: LAMQUniversalConverter.manifestFileName)
        let shards = try SafetensorsIndexResolver.resolve(in: directory).shardURLs
        try #require(shards.count == 1)
        let (raw, metadata) = try loadArraysAndMetadata(url: shards[0])
        let byteCount = try #require(try shards[0].resourceValues(forKeys: [.fileSizeKey]).fileSize)
        guard case .success(let header) = ModelInspector.readSafetensors(at: shards[0], fileSize: Int64(byteCount)) else {
            throw BasaltError.weightsCorrupted(path: shards[0].path, reason: "unable to read safetensors header")
        }
        return LoadedCheckpoint(
            fields: fields, configData: configData, manifestData: manifestData,
            manifest: manifest, raw: raw, metadata: metadata, header: header)
    }
}

extension W48LAMQAll11LoaderTests {
    private func takeWeight(_ key: String, from weights: inout [String: MLXArray]) throws -> MLXArray {
        let value = weights.removeValue(forKey: key)
        return try #require(value, "Missing weight \(key)")
    }

    private func buildReference(
        raw: [String: MLXArray], manifest: LAMQPackedManifest, includeBiases: Bool
    ) throws -> any LanguageModel {
        var dense = raw
        var packedKeys: Set<String> = []
        for (prefix, entry) in manifest.layers {
            let codes = try takeWeight(prefix + ".lamq_codes", from: &dense)
            let scales = try takeWeight(prefix + ".lamq_scales", from: &dense)
            let isPacked = (entry.method == "nested4" || entry.method == "rtr") && entry.bits == 4
            let targetDType: DType = isPacked ? .float32 : .bfloat16
            dense[prefix + ".weight"] = try LAMQCodebooks.decodeLinear(
                codes: codes, scales: scales, entry: entry, dtype: targetDType)
            if isPacked { packedKeys.insert(prefix + ".weight") }
            if !includeBiases { dense.removeValue(forKey: prefix + ".bias") }
        }
        for (prefix, entry) in manifest.embeddingBuckets ?? [:] {
            var slices: [MLXArray] = []
            for (idx, bits) in entry.bucketBits.enumerated() {
                let base = prefix + ".lamq_bucket_\(idx)"
                let codes = try takeWeight(base + "_codes", from: &dense)
                let scales = try takeWeight(base + "_scales", from: &dense)
                slices.append(LAMQCodebooks.decodeLloydMax(
                    codes: codes, scales: scales, shape: [codes.dim(0), entry.shape[1]],
                    bits: bits, groupSize: entry.groupSize, dtype: .bfloat16))
            }
            dense[prefix + ".weight"] = concatenated(slices, axis: 0)
        }
        let model = try TinyModel.make(.qwen3Small)
        if includeBiases {
            try InjectedBiasLoader.installInjectedBiases(biasKeys: Set(Self.biasPaths.map { $0 + ".bias" }), in: model)
        }
        try model.update(parameters: ModuleParameters.unflattened(dense), verify: [.all])
        if !packedKeys.isEmpty {
            try W39DenseAccumulation.install(dense.filter { packedKeys.contains($0.key) }, in: model)
        }
        try model.prepare()
        return model
    }

    private func assertCorruptMetadataAndDirectory(
        validDir: URL, loaded: LoadedCheckpoint, under root: URL
    ) async throws {
        var wrongFormat = loaded.fields
        var formatMeta = try #require(wrongFormat[LAMQUniversalConverter.configKey] as? [String: Any])
        formatMeta["format"] = "lamq-packed-99"
        wrongFormat[LAMQUniversalConverter.configKey] = formatMeta
        #expect(LAMQPackedLoader.metadata(wrongFormat) == nil)
        #expect(throws: BasaltError.self) { _ = try LAMQPackedLoader(wrongFormat, data: loaded.manifestData) }
        var nonDict = loaded.fields
        nonDict[LAMQUniversalConverter.configKey] = "corrupt"
        #expect(LAMQPackedLoader.metadata(nonDict) == nil)
        #expect(throws: BasaltError.self) { _ = try LAMQPackedLoader(nonDict, data: loaded.manifestData) }

        let badDir = root.appending(component: "bad-target-dir")
        try FileManager.default.copyItem(at: validDir, to: badDir)
        var badFields = loaded.fields
        var badMeta = try #require(badFields[LAMQUniversalConverter.configKey] as? [String: Any])
        badMeta["target"] = "lamq:lm7"
        badFields[LAMQUniversalConverter.configKey] = badMeta
        let badConfigData = try JSONSerialization.data(withJSONObject: badFields)
        try badConfigData.write(to: badDir.appending(component: "config.json"))
        await #expect(throws: BasaltError.self) {
            _ = try await NativePackedLoader.loadContainer(from: badDir, tokenizerLoader: ByteTokenizerLoader())
        }
        do {
            let engine = MLXInferenceEngine(EngineConfiguration(wiresWorkingSet: false))
            _ = try await engine.loadContainer(from: badDir)
            Issue.record("Accepted unknown lamq target")
        } catch BasaltError.modelConfigurationInvalid(_, let reason) {
            #expect(!reason.contains("invalid lamq.json"))
        }
        let problems = await ModelDeepCheck.loadProblems(
            configuration: badConfigData, tensors: loaded.header.tensors,
            metadata: loaded.metadata, lamqManifest: loaded.manifestData)
        #expect(!problems.isEmpty)

        var mismatchedManifest = loaded.manifest
        mismatchedManifest.target = "lamq:lm4"
        mismatchedManifest.bits = 4
        let mismatchedData = try JSONEncoder().encode(mismatchedManifest)
        #expect(throws: BasaltError.self) { _ = try LAMQPackedLoader(loaded.fields, data: mismatchedData) }
    }

    private func assertCorruptBiasRejections(under root: URL) async throws {
        let (biasedSource, _) = try writeBiasedSource(under: root.appending(component: "bias-reject"))
        let biasedDir = try await convertDirectory(from: biasedSource, spec: "lamq:lm5", under: root)
        let biasedLoaded = try loadManifestAndRaw(in: biasedDir, expectedSpec: "lamq:lm5")
        let loader = try #require(try LAMQPackedLoader(biasedLoaded.fields, data: biasedLoaded.manifestData))
        let model = try TinyModel.make(.qwen3Small)
        var wrongBiasShape = biasedLoaded.raw
        wrongBiasShape["model.layers.0.self_attn.q_proj.bias"] = MLXArray.zeros([17], dtype: .bfloat16)
        #expect(throws: BasaltError.self) {
            _ = try loader.prepare(wrongBiasShape, metadata: biasedLoaded.metadata, model: model, headersOnly: false)
        }
        var missingBias = biasedLoaded.raw
        missingBias.removeValue(forKey: "model.layers.0.self_attn.q_proj.bias")
        #expect(throws: BasaltError.self) {
            _ = try loader.prepare(missingBias, metadata: biasedLoaded.metadata, model: model, headersOnly: false)
        }
    }
}
