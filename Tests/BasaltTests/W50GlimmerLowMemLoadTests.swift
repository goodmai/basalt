import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private struct LongTemplateProbeTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.utf8.map { Int($0) & 0x7F }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(decoding: tokenIds.map { UInt8(clamping: $0) }, as: UTF8.self)
    }

    func convertTokenToId(_ token: String) -> Int? {
        token.utf8.count == 1 ? token.utf8.first.map(Int.init) : nil
    }

    func convertIdToToken(_ id: Int) -> String? {
        (0 ..< 128).contains(id) ? String(UnicodeScalar(UInt8(id))) : nil
    }

    var bosToken: String? { nil }
    var eosToken: String? { "\u{4}" }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        let preamble = "system: muse glimmer cold probe framing header for chunked prefill.\n"
        let body = messages.map { "\($0["role"] as? String ?? ""): \($0["content"] as? String ?? "")\n" }.joined()
        return encode(text: preamble + body, addSpecialTokens: false)
    }
}

private enum W50GlimmerLowMemFixture {
    static func assertClose(_ actual: MLXArray, _ reference: MLXArray, tolerance: Float, label: String) {
        let a = actual.asType(.float32)
        let r = reference.asType(.float32)
        eval(a, r)
        #expect(actual.shape == reference.shape, "\(label) shape mismatch")
        #expect(actual.dtype == reference.dtype, "\(label) dtype mismatch")
        #expect(isFinite(a).all().item(Bool.self), "\(label) non-finite actual")
        #expect(isFinite(r).all().item(Bool.self), "\(label) non-finite reference")
        let maxAbs = abs(a - r).max().item(Float.self)
        #expect(maxAbs <= tolerance, "\(label) maxAbs=\(maxAbs) > \(tolerance)")
    }

    @discardableResult
    static func installGGUFWeights(
        on model: Module,
        type: GGMLType,
        includeEmbedding: Bool,
        pathPrefix: String = ""
    ) throws -> [String: GGUFNativeLoader.Entry] {
        var entries: [String: GGUFNativeLoader.Entry] = [:]
        var packed: [(String, MLXArray)] = []
        let blockElems = type.block.elements
        for (path, module) in model.leafModules().flattened().sorted(by: { $0.0 < $1.0 }) {
            guard pathPrefix.isEmpty || path.hasPrefix(pathPrefix) else { continue }
            let weight: MLXArray
            if let linear = module as? Linear {
                guard linear.bias == nil else { continue }
                weight = linear.weight
            } else if includeEmbedding, let embedding = module as? Embedding {
                weight = embedding.weight
            } else {
                continue
            }
            let (rows, cols) = (weight.dim(0), weight.dim(1))
            guard cols.isMultiple(of: blockElems) else { continue }
            let host = contiguous(weight.asType(.float32)).asArray(Float.self)
            let encoded = [UInt8](try GGUFKQuantEncoderCore.encode(host, as: type))
            entries[path] = GGUFNativeLoader.Entry(type: type.name, dtype: "\(weight.dtype)")
            packed.append((path + ".weight", GGUFKernelTests.packed(encoded, rows: rows)))
        }
        try GGUFNativeLoader.install(entries, in: model)
        try model.update(parameters: ModuleParameters.unflattened(packed), verify: [.noUnusedKeys, .shapeMismatch])
        model.train(false)
        eval(model)
        return entries
    }

    static func disableFusion(_ model: MuseGlimmerTextModel) {
        model.invalidateCompiledTraces()
        for layer in model.model.layers {
            let attn = layer.selfAttention
            _ = attn.fusedQKVGate.prepare([attn.queryProj, attn.keyProj, attn.valueProj, attn.gateProj], maxStackedBytes: 0)
            let mlp = layer.mlp
            _ = mlp.fusedGateUp.prepare([mlp.gateProj, mlp.upProj], maxStackedBytes: 0)
        }
    }

    static func writeTextGGUFCheckpoint(
        to directory: URL,
        type: GGMLType,
        includeEmbedding: Bool
    ) throws -> MuseGlimmerTextModel {
        let family = TinyModel.Family.museGlimmer30BScale
        let direct = try #require(try TinyModel.make(family) as? MuseGlimmerTextModel)
        let entries = try installGGUFWeights(on: direct, type: type, includeEmbedding: includeEmbedding)
        let mapping = String(decoding: try JSONEncoder().encode(entries), as: UTF8.self)
        let config = "{\"gguf_quantization\":\(mapping)," + family.config.dropFirst()
        try Data(config.utf8).write(to: directory.appending(component: "config.json"))
        try Data("{}".utf8).write(to: directory.appending(component: "tokenizer_config.json"))
        try save(
            arrays: Dictionary(uniqueKeysWithValues: direct.parameters().flattened()),
            url: directory.appending(component: "model.safetensors")
        )
        try direct.prepare()
        return direct
    }
}

@Suite("Wave 50 Muse Glimmer low-memory GGUF cold load, deferred prepare, and ModelProbe parity (#1780, #1784, #1790)", .serialized)
struct W50GlimmerLowMemLoadTests {
    @Test("Path-resolved GGUFNativeLoader.install and MuseGlimmerVLM.prepare on TinyModel.make(.museGlimmer) preserve weights and exact forward parity (#1780, #1790, #228)")
    func vlmPathResolvedInstallAndDeferredPrepareParity() throws {
        let fused = try #require(try TinyModel.make(.museGlimmer) as? MuseGlimmerVLM)
        let unfused = try #require(try TinyModel.make(.museGlimmer) as? MuseGlimmerVLM)
        let entries = try W50GlimmerLowMemFixture.installGGUFWeights(
            on: fused,
            type: .q8_0,
            includeEmbedding: true,
            pathPrefix: "language_model."
        )
        try W50GlimmerLowMemFixture.installGGUFWeights(
            on: unfused,
            type: .q8_0,
            includeEmbedding: true,
            pathPrefix: "language_model."
        )
        #expect(!entries.isEmpty)
        #expect(fused.languageModel.model.embedTokens is GGUFEmbedding)
        #expect(fused.languageModel.lmHead is GGUFLinear)

        fused.languageModel.defersNativeGGUFPreparation = true
        try fused.prepare()
        for layer in fused.languageModel.model.layers {
            #expect(layer.selfAttention.fusedTraceState.isEmpty)
            #expect(layer.mlp.fusedTraceState.isEmpty)
        }

        fused.languageModel.defersNativeGGUFPreparation = false
        try fused.prepare()
        W50GlimmerLowMemFixture.disableFusion(unfused.languageModel)
        eval(fused, unfused)
        try Self.assertVLMFusedParity(fused: fused, unfused: unfused)
    }

    private static func assertVLMFusedParity(fused: MuseGlimmerVLM, unfused: MuseGlimmerVLM) throws {
        for (fusedLayer, refLayer) in zip(fused.languageModel.model.layers, unfused.languageModel.model.layers) {
            let qkvPack = try #require(fusedLayer.selfAttention.fusedTraceState.first as? GGUFLinear)
            let mlpPack = try #require(fusedLayer.mlp.fusedTraceState.first as? GGUFLinear)
            #expect(!fusedLayer.prepareFusedPacks(installViews: true))
            #expect(fusedLayer.selfAttention.fusedTraceState.first === qkvPack)
            #expect(fusedLayer.mlp.fusedTraceState.first === mlpPack)
            #expect(fusedLayer.selfAttention.queryProj.weight.asArray(UInt8.self) == refLayer.selfAttention.queryProj.weight.asArray(UInt8.self))
            #expect(fusedLayer.mlp.gateProj.weight.asArray(UInt8.self) == refLayer.mlp.gateProj.weight.asArray(UInt8.self))
            #expect(fusedLayer.mlp.upProj.weight.asArray(UInt8.self) == refLayer.mlp.upProj.weight.asArray(UInt8.self))
        }
        let prompt: [Int32] = (0 ..< 17).map { Int32(($0 * 11 + 5) % 240) + 1 }
        let fusedCache = try fused.newCache(parameters: nil)
        let unfusedCache = try unfused.newCache(parameters: nil)
        W50GlimmerLowMemFixture.assertClose(
            fused(MLXArray(prompt).reshaped(1, prompt.count), cache: fusedCache),
            unfused(MLXArray(prompt).reshaped(1, prompt.count), cache: unfusedCache),
            tolerance: 2e-3,
            label: "VLM Q8_0 prefill"
        )
        for length in [4, 1] {
            let step = MLXArray((0 ..< length).map { Int32(($0 * 19 + length * 7) % 240) + 1 }).reshaped(1, length)
            W50GlimmerLowMemFixture.assertClose(
                fused(step, cache: fusedCache),
                unfused(step, cache: unfusedCache),
                tolerance: 2e-3,
                label: "VLM Q8_0 step M=\(length)"
            )
        }
        let params = GenerateParameters(maxTokens: 8, temperature: 0)
        let fusedTokens = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: fused, parameters: params))
        let unfusedTokens = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: unfused, parameters: params))
        #expect(fusedTokens == unfusedTokens)
    }

    @Test("GGUFNativeLoader.loadContainer settles checkpoint buffers before deferred Q4_K prepare and matches direct forward parity (#1780, #1784, #1790)")
    func loadContainerQ4KDeferredPrepareAndWeightParity() async throws {
        let directory = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: directory) }

        let direct = try W50GlimmerLowMemFixture.writeTextGGUFCheckpoint(to: directory, type: .q4K, includeEmbedding: true)
        let prompt: [Int32] = [7, 19, 43, 89, 131, 173, 211]
        let expectedLogits = direct(MLXArray(prompt)[.newAxis], cache: nil).asType(.float32)
        eval(expectedLogits)
        let expectedValues = expectedLogits.asArray(Float.self)
        let expectedShape = expectedLogits.shape
        let expectedTokens = Array(
            try TokenIterator(
                input: LMInput(tokens: MLXArray(prompt)),
                model: direct,
                parameters: GenerateParameters(maxTokens: 8, temperature: 0)
            )
        )

        let container = try #require(
            try await GGUFNativeLoader.loadContainer(from: directory, tokenizerLoader: ByteTokenizerLoader())
        )
        try await container.perform { context in
            let loaded = try #require(context.model as? MuseGlimmerTextModel)
            #expect(!loaded.defersNativeGGUFPreparation)
            #expect(loaded.model.embedTokens is GGUFEmbedding)
            #expect(loaded.lmHead is GGUFLinear)
            for layer in loaded.model.layers {
                #expect(layer.selfAttention.fusedTraceState.first is GGUFLinear)
                #expect(layer.mlp.fusedTraceState.first is GGUFLinear)
            }
            let gotLogits = loaded(MLXArray(prompt)[.newAxis], cache: nil).asType(.float32)
            let refLogits = MLXArray(expectedValues, expectedShape)
            W50GlimmerLowMemFixture.assertClose(gotLogits, refLogits, tolerance: 2e-3, label: "loadContainer Q4_K logits")
            let gotTokens = Array(
                try TokenIterator(
                    input: LMInput(tokens: MLXArray(prompt)),
                    model: loaded,
                    parameters: GenerateParameters(maxTokens: 8, temperature: 0)
                )
            )
            #expect(gotTokens == expectedTokens)
        }
    }

    @Test("GGUFNativeLoader.install validates atomically before mutating any module and GGUFLinear direct weight init matches update parity (#1780, #1784)")
    func installAtomicValidationAndDirectWeightInit() throws {
        let model = try #require(try TinyModel.make(.museGlimmer) as? MuseGlimmerVLM)
        let originalQ = model.languageModel.model.layers[0].selfAttention.queryProj
        let originalEmbed = model.languageModel.model.embedTokens

        try GGUFNativeLoader.install([:], in: model)
        #expect(model.languageModel.model.layers[0].selfAttention.queryProj === originalQ)

        let brokenEntries: [String: GGUFNativeLoader.Entry] = [
            "language_model.model.layers.0.self_attn.q_proj": .init(type: GGMLType.q8_0.name),
            "language_model.model.embed_tokens": .init(type: GGMLType.q8_0.name),
            "language_model.model.nonexistent_proj": .init(type: GGMLType.q8_0.name),
        ]
        #expect(throws: BasaltError.self) {
            try GGUFNativeLoader.install(brokenEntries, in: model)
        }
        #expect(model.languageModel.model.layers[0].selfAttention.queryProj === originalQ)
        #expect(model.languageModel.model.embedTokens === originalEmbed)

        let bytes = GGUFKernelTests.blocks(.q4K, count: 16, seed: 5091, scale: 0.008)
        let packed = GGUFKernelTests.packed(bytes, rows: 16)
        let bias = MLXRandom.normal([16], key: MLXRandom.key(5092)) * Float(0.25)
        eval(packed, bias)
        let direct = GGUFLinear(type: .q4K, inputs: 256, weight: packed, bias: bias)
        let viaUpdate = GGUFLinear(type: .q4K, outputs: 16, inputs: 256, bias: bias)
        try viaUpdate.update(parameters: ModuleParameters.unflattened(["weight": packed]), verify: [.noUnusedKeys, .shapeMismatch])
        let x = MLXRandom.normal([1, 4, 256], key: MLXRandom.key(5093))
        W50GlimmerLowMemFixture.assertClose(direct(x), viaUpdate(x), tolerance: 0, label: "direct weight init parity")
    }
}

extension W50GlimmerLowMemLoadTests {
    @Test("ModelProbe low-memory policy scales step size and matches stock probe facts on TinyModel.make(.museGlimmer) and Q4_K .museGlimmer30BScale (#1780, #1790)")
    func modelProbeLowMemoryPolicyAndParity() throws {
        #expect(ModelProbe.effectiveProbeStepSize(requested: 4, activeMemoryBytes: 0) == 4)
        #expect(ModelProbe.effectiveProbeStepSize(requested: 0, activeMemoryBytes: 0) == 1)
        #expect(ModelProbe.effectiveProbeStepSize(requested: 4, activeMemoryBytes: ModelProbe.lowMemoryThresholdBytes - 1) == 4)
        #expect(ModelProbe.effectiveProbeStepSize(requested: 4, activeMemoryBytes: ModelProbe.lowMemoryThresholdBytes) == 1)
        #expect(ModelProbe.effectiveProbeStepSize(requested: 16, activeMemoryBytes: 16 << 30) == 1)

        let normalParams = ModelProbe.greedyGenerateParameters(tokens: 4, activeMemoryBytes: 8 << 30)
        #expect(normalParams.prefill.lastRowLogitsOnly)
        #expect(normalParams.prefill.stepSize == nil)
        #expect(normalParams.temperature == 0 && normalParams.maxTokens == 4)

        let lowMemParams = ModelProbe.greedyGenerateParameters(tokens: 4, activeMemoryBytes: ModelProbe.lowMemoryThresholdBytes)
        #expect(lowMemParams.prefill.lastRowLogitsOnly)
        #expect(lowMemParams.prefill.stepSize == ModelProbe.lowMemoryGreedyPrefillStepSize)

        let tokenizer = LongTemplateProbeTokenizer()
        let vlm = try #require(try TinyModel.make(.museGlimmer) as? MuseGlimmerVLM)
        try vlm.prepare()
        try Self.assertProbeLowMemoryParity(model: vlm, tokenizer: tokenizer, label: "museGlimmer VLM")

        let q4kText = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        try W50GlimmerLowMemFixture.installGGUFWeights(on: q4kText, type: .q4K, includeEmbedding: true)
        try q4kText.prepare()
        try Self.assertProbeLowMemoryParity(model: q4kText, tokenizer: tokenizer, label: "museGlimmer30BScale Q4_K")
    }

    @Test("MuseGlimmer dense and quantized per-layer fused view-sharing matches unfused forward and greedy decode (#1790, #228)")
    func denseAndQuantizedPerLayerPrepareParity() throws {
        let denseFused = try #require(try TinyModel.make(.museGlimmer) as? MuseGlimmerVLM)
        let denseRef = try #require(try TinyModel.make(.museGlimmer) as? MuseGlimmerVLM)
        try denseFused.prepare()
        W50GlimmerLowMemFixture.disableFusion(denseRef.languageModel)
        eval(denseFused, denseRef)

        let prompt = MLXArray([Int32(3), 17, 41, 83, 127, 191]).reshaped(1, 6)
        W50GlimmerLowMemFixture.assertClose(
            denseFused(prompt, cache: nil),
            denseRef(prompt, cache: nil),
            tolerance: 1e-4,
            label: "dense VLM fused prepare"
        )

        let qFused = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        let qRef = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        MLXNN.quantize(model: qFused, groupSize: 64, bits: 4, mode: .affine)
        MLXNN.quantize(model: qRef, groupSize: 64, bits: 4, mode: .affine)
        try qFused.prepare()
        W50GlimmerLowMemFixture.disableFusion(qRef)
        eval(qFused, qRef)

        for layer in qFused.model.layers {
            #expect(layer.selfAttention.fusedTraceState.first is QuantizedLinear)
            #expect(layer.mlp.fusedTraceState.first is QuantizedLinear)
        }
        W50GlimmerLowMemFixture.assertClose(
            qFused(prompt, cache: nil),
            qRef(prompt, cache: nil),
            tolerance: 2e-3,
            label: "affine4 fused prepare"
        )
        let params = GenerateParameters(maxTokens: 6, temperature: 0)
        let fusedTokens = Array(try TokenIterator(input: LMInput(tokens: prompt[0]), model: qFused, parameters: params))
        let refTokens = Array(try TokenIterator(input: LMInput(tokens: prompt[0]), model: qRef, parameters: params))
        #expect(fusedTokens == refTokens)
    }

    private static func assertProbeLowMemoryParity(
        model: any LanguageModel,
        tokenizer: any MLXLMCommon.Tokenizer,
        label: String
    ) throws {
        let stock = try ModelProbe.facts(model: model, tokenizer: tokenizer, stopTokenIds: [4], chunkSize: 4, activeMemoryBytes: 0)
        let lowMem = try ModelProbe.facts(
            model: model,
            tokenizer: tokenizer,
            stopTokenIds: [4],
            chunkSize: 4,
            activeMemoryBytes: ModelProbe.lowMemoryThresholdBytes
        )
        #expect(stock.vocabularySize > 0, "\(label) empty vocab")
        #expect(lowMem.vocabularySize == stock.vocabularySize, "\(label) vocab mismatch")
        #expect(lowMem.nonFiniteLogits == 0 && stock.nonFiniteLogits == 0, "\(label) non-finite logits")
        #expect(abs(lowMem.meanEntropy - stock.meanEntropy) < 1e-4, "\(label) entropy drift")
        let relPPL = abs(lowMem.perplexity - stock.perplexity) / max(1, stock.perplexity)
        #expect(relPPL < 1e-4, "\(label) perplexity drift \(relPPL)")
        #expect(lowMem.answers == stock.answers, "\(label) greedy answer mismatch")
    }
}

extension W50GlimmerLowMemLoadTests {
    @Test("GGUF pack admission budgets all layers before replacing any weight (#1780, #228)")
    func projectionBudget() throws {
        let packed = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        let direct = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        for model in [packed, direct] {
            _ = try W50GlimmerLowMemFixture.installGGUFWeights(on: model, type: .q4K, includeEmbedding: true)
        }
        let base = MuseGlimmerCPUEmbedOffload.liveMemorySnapshot(for: direct).residentModelBytes
        try packed.prepare()
        let packs = packed.model.layers.flatMap(\.postAttnFusedTraceState).compactMap { $0 as? GGUFLinear }
        try #require(packs.count == packed.model.layers.count * 2)
        let bytes = packs.reduce(Int64(0)) { $0 + Int64($1.weight.nbytes) }
        let memory = CPUEmbeddingMemorySnapshot(recommendedWorkingSetBytes: base + bytes, residentModelBytes: base, kvAndScratchBytes: 1)
        let before = direct.parameters().flattened().map { ObjectIdentifier($0.1) }
        direct.applyGGUFProjectionBudget(memory)
        try direct.prepare()
        #expect(direct.model.layers.allSatisfy { $0.postAttnFusedTraceState.isEmpty })
        #expect(before == direct.parameters().flattened().map { ObjectIdentifier($0.1) })
        let prompt: [Int32] = [3, 5, 11, 23, 47, 89, 131]
        let tokens = MLXArray(prompt)
        W50GlimmerLowMemFixture.assertClose(
            direct(tokens[.newAxis], cache: nil), packed(tokens[.newAxis], cache: nil),
            tolerance: 2e-3, label: "budgeted GGUF Q4_K"
        )
        let params = GenerateParameters(maxTokens: 6, temperature: 0)
        let reference = Array(try TokenIterator(input: LMInput(tokens: tokens), model: packed, parameters: params))
        let actual = Array(try TokenIterator(input: LMInput(tokens: tokens), model: direct, parameters: params))
        try #require(reference.count == 6)
        #expect(actual == reference)
        #expect(direct.model.layers.allSatisfy { $0.postAttnFusedTraceState.isEmpty })
        direct.invalidateFusedCache()
        direct.applyGGUFProjectionBudget(CPUEmbeddingMemorySnapshot(recommendedWorkingSetBytes: base + bytes, residentModelBytes: base))
        try direct.prepare()
        #expect(direct.model.layers.allSatisfy { $0.postAttnFusedTraceState.count == 2 })
    }
}
