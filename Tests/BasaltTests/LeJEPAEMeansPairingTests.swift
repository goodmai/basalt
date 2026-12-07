import Foundation
import MLX
import MLXEmbedders
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("LeJEPA BERT training, telemetry, rank-collapse guard, e-means A/B pairing, and SemanticCache coarse index (#930 #836)", .serialized)
struct LeJEPAEMeansPairingTests {
    static let tinyBertConfig = """
    {"model_type": "bert", "architectures": ["BertModel"], "vocab_size": 256,
     "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
     "intermediate_size": 64, "max_position_embeddings": 64, "type_vocab_size": 2,
     "layer_norm_eps": 1e-12, "pad_token_id": 0}
    """

    static func tinyBert(seed: UInt64 = 17) throws -> MLXEmbedders::BertModel {
        try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let model = try LeJEPABackbone.makeBertEncoder(configData: Data(tinyBertConfig.utf8))
            eval(model)
            return model
        }
    }

    static func scratchDirectory(_ prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appending(path: "\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    @Test("BERT/BGE encoder trains through trainJEPAModel, emits full isotropy telemetry, leaves base weights untouched, and reloads LoRA with zero unused keys (#930)")
    func bertEncoderJEPATrainingAndReload() throws {
        let model = try Self.tinyBert(seed: 21)
        let beforeWeights = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map {
            ($0.0, $0.1.asType(.float32).asArray(Float.self))
        })
        let scratch = try Self.scratchDirectory("bert-jepa")
        defer { try? FileManager.default.removeItem(at: scratch) }
        let adapterDir = scratch.appending(path: "adapter")
        let dataset = try GoodViewDataset.parse(jsonl: LeJEPATrainTests.scenes)

        var request = LeJEPATrainRequest(datasetPath: "-", iterations: 4)
        request.rank = 4
        request.loraTopLayers = 1
        request.batchSize = 2
        request.maxSeqLen = 16
        request.learningRate = 5e-4
        request.servedSigReg = 0.05

        let report = try withRandomState(MLXRandom.RandomState(seed: 9)) {
            try MLXInferenceEngine.trainJEPAModel(
                request, dataset: dataset, directory: adapterDir,
                model: model, tokenizer: ByteTokenizer())
        }

        #expect(report.losses.count == 4 && report.losses.allSatisfy(\.isFinite))
        let served = try #require(report.servedSigRegLosses)
        #expect(served.count == 4 && served.allSatisfy { $0.isFinite && $0 > 0 })
        #expect(try #require(report.servedEffectiveRankBefore) > 1.0)
        #expect(try #require(report.servedEffectiveRankAfter) > 1.0)
        #expect(try #require(report.servedEppsPulleyBefore).isFinite)
        #expect(try #require(report.servedEppsPulleyAfter).isFinite)
        #expect(report.rankCollapseGuardTriggered == false)

        let afterWeights = Dictionary(uniqueKeysWithValues: model.parameters().flattened().map {
            ($0.0, $0.1.asType(.float32).asArray(Float.self))
        })
        #expect(afterWeights == beforeWeights)

        let container = try LoRAContainer.from(directory: adapterDir)
        let keys = container.parameters.flattened().map(\.0)
        #expect(!keys.isEmpty && keys.allSatisfy { $0.hasPrefix("encoder.layers.1.") }, "\(keys)")
        #expect(try LeJEPAAdapterMode.load(adapter: adapterDir) == LeJEPAAdapterMode(isCausal: false))

        let fresh = try Self.tinyBert(seed: 21)
        let ids = MLXArray((0 ..< 24).map { Int32(5 + ($0 * 11) % 200) }).reshaped(2, 12)
        let mask = MLXArray.ones([2, 12], type: Int32.self)
        let baseVec = LeJEPABackbone.pool(LeJEPABackbone.encode(model: fresh, inputIds: ids, attentionMask: mask), mask: mask, strategy: .mean).asArray(Float.self)
        try LeJEPABackbone.applyLoRA(container, to: fresh)
        let tunedVec = LeJEPABackbone.pool(LeJEPABackbone.encode(model: fresh, inputIds: ids, attentionMask: mask), mask: mask, strategy: .mean).asArray(Float.self)
        #expect(tunedVec.count == baseVec.count && tunedVec.allSatisfy(\.isFinite))
        #expect(tunedVec != baseVec)
    }

    @Test("Rank-collapse guard, deterministic eval corpus, recall@10, nDCG@10, effective rank, and Epps-Pulley metrics behave deterministically (#930)")
    func evalCorpusMetricsAndRankCollapseGuard() throws {
        #expect(!LeJEPAEvalCore.evaluateRankCollapseGuard(projectedBefore: 24, projectedAfter: 20, effectiveBefore: 16.0, effectiveAfter: 14.5))
        #expect(LeJEPAEvalCore.evaluateRankCollapseGuard(projectedBefore: 24, projectedAfter: 1, effectiveBefore: 16.0, effectiveAfter: 14.5))
        #expect(LeJEPAEvalCore.evaluateRankCollapseGuard(projectedBefore: 24, projectedAfter: 10, effectiveBefore: 16.0, effectiveAfter: 14.5))
        #expect(LeJEPAEvalCore.evaluateRankCollapseGuard(projectedBefore: 24, projectedAfter: 22, effectiveBefore: 16.0, effectiveAfter: 7.0))

        let corpus = LeJEPAEvalCorpus.defaultCorpus()
        #expect(corpus.passages.count == 128)
        #expect(corpus.queries.count == 32)
        #expect(corpus.trainingScenes.count == 64)
        let qrels = corpus.qrels()
        #expect(qrels.count == 32 && qrels.values.allSatisfy { $0.count == 8 })

        let ranked = ["a", "x", "b", "y", "c"]
        let rel = ["a": 1, "b": 1, "c": 1, "d": 1]
        #expect(abs(RetrievalMetrics.recall(ranked: ranked, relevance: rel, k: 10) - 0.75) < 1e-12)
        let ideal = 1.0 / log2(2.0) + 1.0 / log2(3.0) + 1.0 / log2(4.0) + 1.0 / log2(5.0)
        let actual = 1.0 / log2(2.0) + 1.0 / log2(4.0) + 1.0 / log2(6.0)
        #expect(abs(RetrievalMetrics.ndcg(ranked: ranked, relevance: rel, k: 10) - actual / ideal) < 1e-12)

        let iso = MLXRandom.normal([256, 16], dtype: .float32, key: MLXRandom.key(31))
        let low = MLX.matmul(
            MLXRandom.normal([256, 2], dtype: .float32, key: MLXRandom.key(32)),
            MLXRandom.normal([2, 16], dtype: .float32, key: MLXRandom.key(33)))
        let isoStats = try EmbeddingIsotropy.measure(iso, sliceCount: 128, seed: 7)
        let lowStats = try EmbeddingIsotropy.measure(low, sliceCount: 128, seed: 7)
        #expect(isoStats.effectiveRank > lowStats.effectiveRank * 4)
        #expect(isoStats.eppsPulley < lowStats.eppsPulley)
    }

    @Test("CentroidRQKVRows wires e-means natively and CentroidCodebook.compareTrainers plus EMeans.compareWithLloyd run deterministic A/B comparisons (#836)")
    func rqkvEMeansWiringAndLloydComparison() throws {
        let (keys, _) = CentroidRQKVTests.anisotropicKeys(clusters: 8, tokens: 512, heads: 2, dim: 64, seed: 47)
        var rqEM = CentroidRQKVRows(
            clusters: 8, bits: 2, groupSize: 32,
            trainer: .eMeans(epochs: 2.5, finalizer: .lastEpochMean), seed: 5)
        rqEM.append(keys)
        let decodedEM = try #require(rqEM.dequantizedRows(dtype: .float32))

        var direct = ZonedKVCache.QuantizedRows(bits: 2, groupSize: 32)
        direct.append(keys)
        let decodedDirect = try #require(direct.dequantizedRows())
        #expect(CentroidRQKVTests.mse(decodedEM, keys) < CentroidRQKVTests.mse(decodedDirect, keys))

        let grouped = MLXRandom.normal([1, 2, 2, 1, 64], key: MLXRandom.key(41))
        let expected = matmul(grouped, expandedDimensions(decodedEM, axis: 2).swappedAxes(-1, -2))
        #expect(abs(try #require(rqEM.scores(grouped)) - expected).max().item(Float.self) < 1e-4)

        let ab4D = CentroidCodebook.compareTrainers(keys: keys, clusters: 8, lloydIterations: 4, eMeansEpochs: 2.5, seed: 5)
        #expect(ab4D.clusters == 8)
        #expect(ab4D.lloyd.mse.isFinite && ab4D.eMeans.mse.isFinite)
        #expect(ab4D.lloyd.elapsedMS >= 0 && ab4D.eMeans.elapsedMS >= 0)
        #expect(ab4D.eMeans.deadClusters == 0)

        let points = MLXRandom.normal([512, 32], dtype: .float32, key: MLXRandom.key(55))
        let ab2D = try EMeans.compareWithLloyd(points, clusters: 16, eMeansEpochs: 2.5, lloydEpochs: 10, seed: 3)
        #expect(ab2D.clusters == 16)
        #expect(ab2D.eMeans.mse.isFinite && ab2D.lloyd.mse.isFinite)
        #expect(ab2D.eMeans.deadClusters == 0)
    }
}

extension LeJEPAEMeansPairingTests {
    @Test("SemanticCacheStore with e-means InvertedFileIndex coarse routing matches brute-force hits and invalidates stale index on mutation (#930)")
    func semanticCacheCoarseIndexPairing() throws {
        var badConfig = SemanticCacheConfig()
        badConfig.coarseIndexNprobe = 0
        #expect(throws: BasaltError.self) { try badConfig.validate() }

        let matrix = MLXRandom.normal([64, 16], dtype: .float32, key: MLXRandom.key(71))
        let norms = MLX.maximum(MLX.sqrt(MLX.sum(matrix * matrix, axis: -1, keepDims: true)), MLXArray(Float(1e-9)))
        let unit = matrix / norms
        eval(unit)
        let flat = unit.asArray(Float.self)
        let rows: [[Float]] = (0 ..< 64).map { Array(flat[$0 * 16 ..< ($0 + 1) * 16]) }

        var brute = SemanticCacheStore(config: SemanticCacheConfig(minSimilarity: 0.9, maxEntriesPerTenant: 128))
        var coarse = SemanticCacheStore(config: SemanticCacheConfig(minSimilarity: 0.9, maxEntriesPerTenant: 128, coarseIndexNprobe: 4))
        for (idx, vec) in rows.enumerated() {
            brute.store(key: "k\(idx)", tenantId: "t", embedding: vec, response: "r\(idx)", now: 0)
            coarse.store(key: "k\(idx)", tenantId: "t", embedding: vec, response: "r\(idx)", now: 0)
        }
        let index = try EMeans.invertedFile(unit, config: EMeansConfig(clusters: 8, epochs: 2.5, seed: 1))
        coarse.setCoarseIndex(index, forTenant: "t")

        var agreed = 0
        for vec in rows.prefix(16) {
            let bHit = brute.lookup(tenantId: "t", embedding: vec, now: 1)
            let cHit = coarse.lookup(tenantId: "t", embedding: vec, now: 1)
            if bHit?.key == cHit?.key { agreed += 1 }
        }
        #expect(agreed == 16)

        let extra = [Float](repeating: 0.25, count: 16)
        coarse.store(key: "k_extra", tenantId: "t", embedding: extra, response: "r_extra", now: 2)
        let extraHit = coarse.lookup(tenantId: "t", embedding: extra, now: 3)
        #expect(extraHit?.key == "k_extra")
    }

    @Test("MCP train_jepa parses loraTopLayers/servedSigReg, CLI eval-jepa validates options, and BERT model types route to embedder training (#930)")
    func mcpAndCLISurfaceWiring() throws {
        let mcpReq = try LeJEPATrainRequest(mcp: [
            "datasetPath": "scenes.jsonl",
            "iterations": 12,
            "loraTopLayers": 4,
            "servedSigReg": 0.05,
        ])
        #expect(mcpReq.loraTopLayers == 4)
        #expect(mcpReq.servedSigReg == 0.05)

        let evalCmd = try EvalJepaSubcommand.parse([
            "goodmai/bge-small-en-v1.5-bf16", "--iterations", "16", "--rank", "8",
            "--lora-top-layers", "4", "--served-sigreg", "0.05", "--lists", "8,16", "--json",
        ])
        let evalReq = evalCmd.makeEvalRequest()
        #expect(evalReq.iterations == 16 && evalReq.rank == 8 && evalReq.loraTopLayers == 4 && evalReq.listCounts == [8, 16])
        #expect(throws: (any Error).self) { _ = try EvalJepaSubcommand.parse(["m", "--iterations", "0"]) }
        #expect(throws: (any Error).self) { _ = try EvalJepaSubcommand.parse(["m", "--lists", "bad"]) }

        #expect(LeJEPABackbone.isEmbedderOnlyModelType("bert"))
        #expect(LeJEPABackbone.isEmbedderOnlyModelType("roberta"))
        #expect(LeJEPABackbone.isEmbedderOnlyModelType("nomic_bert"))
        #expect(!LeJEPABackbone.isEmbedderOnlyModelType("qwen3"))
        #expect(!LeJEPABackbone.isEmbedderOnlyModelType("gemma4"))
    }
}
