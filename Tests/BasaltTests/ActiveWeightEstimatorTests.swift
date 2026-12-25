import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("ActiveWeightEstimator reads an input-only embedding table one row per token and a tied one in full (#936)")
struct ActiveWeightEstimatorEmbeddingTests {
    static func parameters(_ model: any LanguageModel) -> [String: MLXArray] {
        Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
    }

    static func totalBytes(_ params: [String: MLXArray]) -> Int {
        params.values.reduce(0) { $0 + $1.nbytes }
    }

    static func expectedActiveBytes(_ params: [String: MLXArray], inputOnly modules: [String]) throws -> UInt64 {
        var active = Double(totalBytes(params))
        for module in modules {
            let rows = try #require(params[module + ".weight"]).dim(0)
            let tableBytes = Double(params.filter { $0.key.hasPrefix(module + ".") }.values.reduce(0) { $0 + $1.nbytes })
            active += tableBytes / Double(rows) - tableBytes
        }
        return UInt64(active.rounded())
    }

    @Test("An untied embedding beside lm_head counts one row per token and lm_head counts in full")
    func untiedEmbedding() throws {
        let model = try TinyModel.make(.qwen3Small)
        let params = Self.parameters(model)
        #expect(params["lm_head.weight"] != nil)
        let expected = try Self.expectedActiveBytes(params, inputOnly: ["model.embed_tokens"])
        let active = ActiveWeightEstimator.activeBytes(model: model, expertsPerToken: nil)
        #expect(active == expected)
        #expect(active < UInt64(Self.totalBytes(params)))
    }

    @Test("A quantized untied embedding counts its weight, scales and biases one row per token")
    func quantizedUntiedEmbedding() throws {
        let model = try TinyModel.make(.qwen3Small)
        MLXNN.quantize(model: model, groupSize: 32, bits: 4, mode: .affine)
        eval(model)
        let params = Self.parameters(model)
        #expect(params["model.embed_tokens.scales"] != nil)
        #expect(params["model.embed_tokens.biases"] != nil)
        let expected = try Self.expectedActiveBytes(params, inputOnly: ["model.embed_tokens"])
        #expect(ActiveWeightEstimator.activeBytes(model: model, expertsPerToken: nil) == expected)
    }

    @Test("A tied Gemma 4 embedding stays whole as the output projection while its per-layer table, one row covering every layer, counts one row per token")
    func tiedEmbeddingWithPerLayerTable() throws {
        let model = try TinyModel.make(.gemma4)
        let params = Self.parameters(model)
        #expect(params["lm_head.weight"] == nil)
        let config = try #require(
            try JSONSerialization.jsonObject(with: Data(TinyModel.Family.gemma4.config.utf8)) as? [String: Any])
        let layers = try #require(config["num_hidden_layers"] as? Int)
        let widthPerLayer = try #require(config["hidden_size_per_layer_input"] as? Int)
        let vocabulary = try #require(config["vocab_size_per_layer_input"] as? Int)
        let perLayerTable = try #require(params["model.embed_tokens_per_layer.weight"])
        #expect(perLayerTable.shape == [vocabulary, layers * widthPerLayer])
        let expected = try Self.expectedActiveBytes(params, inputOnly: ["model.embed_tokens_per_layer"])
        #expect(ActiveWeightEstimator.activeBytes(model: model, expertsPerToken: nil) == expected)
    }

    @Test("An untied Gemma 4 counts both its token embedding and its per-layer table one row per token")
    func untiedEmbeddingWithPerLayerTable() throws {
        let model = try TinyModel.make(.gemma4, adding: "\"tie_word_embeddings\": false, ")
        let params = Self.parameters(model)
        #expect(params["lm_head.weight"] != nil)
        let expected = try Self.expectedActiveBytes(
            params, inputOnly: ["model.embed_tokens", "model.embed_tokens_per_layer"])
        #expect(ActiveWeightEstimator.activeBytes(model: model, expertsPerToken: nil) == expected)
    }

    final class TiedWithSecondTable: Module {
        @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
        @ModuleInfo(key: "position_table") var positionTable: Embedding
        @ModuleInfo(key: "projector") var projector: Linear

        override init() {
            _embedTokens.wrappedValue = Embedding(embeddingCount: 96, dimensions: 32)
            _positionTable.wrappedValue = Embedding(embeddingCount: 24, dimensions: 32)
            _projector.wrappedValue = Linear(32, 24, bias: false)
            super.init()
        }
    }

    @Test("A second table whose shape matches some Linear does not turn a tied token embedding into an input-only one: each table is decided on its own")
    func secondTableDoesNotUntieTheTokenEmbedding() throws {
        let model = TiedWithSecondTable()
        let params = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let total = Double(params.values.reduce(0) { $0 + $1.nbytes })
        let position = Double(try #require(params["position_table.weight"]).nbytes)
        let expected = UInt64((total - position + position / 24).rounded())
        #expect(ActiveWeightEstimator.activeBytes(model: model, expertsPerToken: nil) == expected)
    }

    @Test("A disk-backed per-layer token table (DiskEmbedding) and its placeholder are excluded from active resident bytes (#940)", arguments: [false, true])
    func diskBackedPerLayerTableExcluded(quantized: Bool) async throws {
        let directory = try DiskEmbeddingTests.checkpoint(quantized: quantized)
        defer { try? FileManager.default.removeItem(at: directory) }
        let resident = try await loadModelContainer(from: directory, using: ByteTokenizerLoader())
        let disk = try await DiskEmbeddingTests.onDisk(directory)
        let (residentActive, pleRowBytes) = try await resident.perform { (context: ModelContext) throws -> (UInt64, Double) in
            let params = Self.parameters(context.model)
            let rows = try #require(params["model.\(DiskEmbeddingLoader.tableName).weight"]).dim(0)
            let tableBytes = Double(params.filter { $0.key.hasPrefix("model.\(DiskEmbeddingLoader.tableName).") }.values.reduce(0) { $0 + $1.nbytes })
            return (ActiveWeightEstimator.activeBytes(model: context.model, expertsPerToken: nil), tableBytes / Double(rows))
        }
        let diskActive = await disk.perform { ActiveWeightEstimator.activeBytes(model: $0.model, expertsPerToken: nil) }
        #expect(diskActive == UInt64((Double(residentActive) - pleRowBytes).rounded()))
        #expect(diskActive < residentActive)
    }

    private static func makeTinyPHOTON(
        levels: Int,
        chunkFactors: [Int],
        tieWordEmbeddings: Bool = true,
        decodingMode: PHOTONDecodingMode = .hierGen,
        moeSpecs: [PHOTONSparseMoELevelSpec?]? = nil
    ) -> PHOTONModel {
        var cfg = PHOTONConfiguration(
            vocabSize: 64,
            levels: levels,
            chunkFactors: chunkFactors,
            conditioningLengths: Array(repeating: 2, count: levels),
            decodingMode: decodingMode
        )
        cfg.hiddenDim = 32
        cfg.intermediateDim = 64
        cfg.numLayers = 1
        cfg.numHeads = 4
        cfg.numKVHeads = 2
        cfg.headDim = 8
        cfg.tieWordEmbeddings = tieWordEmbeddings
        cfg.chunkerType = .linear
        cfg.converterType = .conv1d
        cfg.moeSpecs = moeSpecs
        return PHOTONModel(cfg)
    }

    @Test("PHOTON active weight bytes amortize coarse encoder and converter by chunk rate for C=2 and C=4")
    func photonAmortizedChunkRates() {
        let modelC2 = Self.makeTinyPHOTON(levels: 1, chunkFactors: [2], tieWordEmbeddings: true)
        let modelC4 = Self.makeTinyPHOTON(levels: 1, chunkFactors: [4], tieWordEmbeddings: true)
        let totalC2 = UInt64(Self.totalBytes(Self.parameters(modelC2)))
        let activeC2 = ActiveWeightEstimator.activeBytes(model: modelC2, expertsPerToken: nil)
        let activeC4 = ActiveWeightEstimator.activeBytes(model: modelC4, expertsPerToken: nil)

        #expect(activeC2 > 0 && activeC2 < totalC2)
        #expect(activeC4 > 0 && activeC4 < activeC2)

        let params2 = Self.parameters(modelC2)
        let decEmbed = Double(params2["decoder_embed_tokens.weight"]!.nbytes)
        let encEmbedRow = Double(params2["encoder_embed_tokens.weight"]!.nbytes) / 64.0
        let dec0 = Double(params2.filter { $0.key.hasPrefix("levels.0.decoder.") }.values.reduce(0) { $0 + $1.nbytes })
        let coarse0 = Double(params2.filter {
            $0.key.hasPrefix("levels.0.encoder.") || $0.key.hasPrefix("levels.0.chunker.") || $0.key.hasPrefix("levels.0.converter.")
        }.values.reduce(0) { $0 + $1.nbytes })
        let expectedC2 = UInt64((decEmbed + encEmbedRow + dec0 + coarse0 / 2.0).rounded())
        #expect(activeC2 == expectedC2)
    }

    @Test("Multi-level PHOTON amortizes level 1 by C0 and C0*C1, skips lower encoders in recGen, and composes MoE")
    func photonMultiLevelRecGenAndMoE() {
        let hier = Self.makeTinyPHOTON(levels: 2, chunkFactors: [4, 4], tieWordEmbeddings: true, decodingMode: .hierGen)
        let rec = Self.makeTinyPHOTON(levels: 2, chunkFactors: [4, 4], tieWordEmbeddings: true, decodingMode: .recGen)
        let params = Self.parameters(hier)
        let total = UInt64(Self.totalBytes(params))
        let activeHier = ActiveWeightEstimator.activeBytes(model: hier, expertsPerToken: nil)
        let activeRec = ActiveWeightEstimator.activeBytes(model: rec, expertsPerToken: nil)

        let decEmbed = Double(params["decoder_embed_tokens.weight"]!.nbytes)
        let encEmbedRow = Double(params["encoder_embed_tokens.weight"]!.nbytes) / 64.0
        let sumPrefix: (String) -> Double = { prefix in
            Double(params.filter { $0.key.hasPrefix(prefix) }.values.reduce(0) { $0 + $1.nbytes })
        }
        let expectedHier = UInt64((
            decEmbed
                + encEmbedRow
                + sumPrefix("levels.0.decoder.")
                + (sumPrefix("levels.0.encoder.") + sumPrefix("levels.0.chunker.") + sumPrefix("levels.0.converter.")) / 4.0
                + sumPrefix("levels.1.decoder.") / 4.0
                + (sumPrefix("levels.1.encoder.") + sumPrefix("levels.1.chunker.") + sumPrefix("levels.1.converter.")) / 16.0
        ).rounded())
        #expect(activeHier == expectedHier)
        #expect(activeHier < total / 2)
        #expect(activeRec < activeHier)

        let moeSpec = PHOTONSparseMoELevelSpec(numExperts: 4, numExpertsPerToken: 1, moeIntermediateDim: 32)
        let moeModel = Self.makeTinyPHOTON(levels: 1, chunkFactors: [4], tieWordEmbeddings: false, moeSpecs: [moeSpec])
        let moeTotal = UInt64(Self.totalBytes(Self.parameters(moeModel)))
        let moeActive = ActiveWeightEstimator.activeBytes(model: moeModel, expertsPerToken: nil)
        #expect(moeActive > 0 && moeActive < moeTotal / 2)
    }
}

extension ActiveWeightEstimatorEmbeddingTests {
    @Test("VLM active bytes exclude vision tower, connector, fusion, and density router during text decode")
    func vlmExcludesVisionModules() throws {
        let model = try GraniteDoclingModel(configurationData: Data(GraniteDoclingModel.tinyFixtureConfig.utf8))
        eval(model)
        let params = Self.parameters(model)
        let textParams = params.filter { $0.key.hasPrefix("language_model.") }
        let visionBytes = params.filter {
            $0.key.hasPrefix("vision_model.")
                || $0.key.hasPrefix("vision_connector.")
                || $0.key.hasPrefix("vision_fusion.")
                || $0.key.hasPrefix("density_router.")
        }.values.reduce(0) { $0 + $1.nbytes }
        #expect(visionBytes > 0)
        let expectedTextActive = try Self.expectedActiveBytes(textParams, inputOnly: ["language_model.model.embed_tokens"])
        let active = ActiveWeightEstimator.activeBytes(model: model, expertsPerToken: nil)
        #expect(active == expectedTextActive)
        #expect(active < UInt64(Self.totalBytes(params) - visionBytes))
    }

    @Test("Mirage active bytes exclude vision_encoder, dense, and pe_gate while retaining decoder and embedding")
    func mirageExcludesVisionDenseAndPeGate() throws {
        let model = try #require(try TinyModel.make(.mirage) as? MirageModel)
        eval(model)
        let params = Self.parameters(model)
        let excludedBytes = params.filter {
            $0.key.hasPrefix("vision_encoder.") || $0.key.hasPrefix("dense.") || $0.key == "pe_gate"
        }.values.reduce(0) { $0 + $1.nbytes }
        let keptBytes = params.filter {
            $0.key.hasPrefix("decoder.") || $0.key == "embedding.weight"
        }.values.reduce(0) { $0 + $1.nbytes }
        #expect(excludedBytes > 0)
        #expect(keptBytes > 0)
        let active = ActiveWeightEstimator.activeBytes(model: model, expertsPerToken: nil)
        #expect(active == UInt64(Self.totalBytes(params) - excludedBytes))
        #expect(active >= UInt64(keptBytes))
    }

    @Test("NemotronTranscribe resolves experts per token from llm_config and excludes perception weights from active bytes")
    func nemotronTranscribeExcludesPerceptionAndReadsLLMConfig() throws {
        let json: [String: Any] = ["llm_config": ["model_type": "nemotron_h", "num_experts_per_tok": 6, "n_routed_experts": 128]]
        #expect(ActiveWeightEstimator.resolveExpertsPerToken(from: json) == 6)
        let zeroNested: [String: Any] = ["llm_config": ["num_experts_per_tok": 0], "num_experts_per_tok": 6]
        #expect(ActiveWeightEstimator.resolveExpertsPerToken(from: zeroNested) == 6)
        let boolFallback = try #require(JSONSerialization.jsonObject(with: Data(#"{"llm_config":{"num_experts_per_tok":true},"num_experts_per_tok":4}"#.utf8)) as? [String: Any])
        #expect(ActiveWeightEstimator.resolveExpertsPerToken(from: boolFallback) == 4)
        let boolOnly = try #require(JSONSerialization.jsonObject(with: Data(#"{"llm_config":{"num_experts_per_tok":true}}"#.utf8)) as? [String: Any])
        #expect(ActiveWeightEstimator.resolveExpertsPerToken(from: boolOnly) == nil)

        let model = NemotronTranscribeModel(try NemotronTranscribeUnitTests.tinyTranscribeConfig())
        eval(model)
        let params = Self.parameters(model)
        let perceptionBytes = params.filter { $0.key.hasPrefix("perception.") }.values.reduce(0) { $0 + $1.nbytes }
        let llmBytes = params.filter { $0.key.hasPrefix("llm.") }.values.reduce(0) { $0 + $1.nbytes }
        #expect(perceptionBytes > 0)
        #expect(llmBytes > 0)
        let active = ActiveWeightEstimator.activeBytes(model: model, expertsPerToken: nil)
        #expect(active > 0)
        #expect(active <= UInt64(llmBytes))
        #expect(active < UInt64(Self.totalBytes(params) - perceptionBytes))
    }
}

