import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Contrastive InfoNCE embeddings and end-to-end RAG retrieval pipeline parity (#816)", .serialized)
struct ContrastiveRAGPipelineTests {
    private static func makeDeterministicEmbedder(vocabulary: [String]) -> RAGTextEmbedder {
        { texts throws(BasaltError) in
            let dim = vocabulary.count + 2
            var flat: [Float] = []
            flat.reserveCapacity(texts.count * dim)
            for text in texts {
                let lower = text.lowercased()
                for keyword in vocabulary {
                    flat.append(lower.contains(keyword) ? 1.0 : 0.0)
                }
                flat.append(0.05)
                flat.append(Float(min(text.count, 100)) * 0.001)
            }
            return MLXArray(flat).reshaped(texts.count, dim)
        }
    }

    private static func makeTestPipeline() throws -> (ContrastiveRAGPipeline, RAGTextEmbedder) {
        let vocab = ["metal", "kernel", "quantization", "rooflines", "recipe", "garden"]
        let embedder = makeDeterministicEmbedder(vocabulary: vocab)
        let config = try RAGChunkConfiguration(
            maxChunkChars: 120,
            overlapChars: 16,
            topK: 4,
            rerankTopK: 2,
            minCosineScore: -1.0,
            rrfK: 60.0
        ).validated()

        var pipeline = try ContrastiveRAGPipeline(config: config)
        try pipeline.ingest(
            documentID: "cooking",
            text: "A sourdough bread recipe with garden herbs and olive oil baked at high temperature.",
            embedder: embedder
        )
        try pipeline.ingest(
            documentID: "gpu-notes",
            text: "Apple Silicon Metal kernel optimization balances quantization precision against memory rooflines.",
            embedder: embedder
        )
        try pipeline.ingest(
            documentID: "quant-brief",
            text: "Four-bit quantization reduces bandwidth pressure during decode while keeping quality stable.",
            embedder: embedder
        )
        return (pipeline, embedder)
    }

    @Test("RAGChunkConfiguration rejects invalid chunking, topK, cosine, RRF, and temperature bounds and round-trips Codable")
    func configurationValidationAndCodable() throws {
        let valid = try RAGChunkConfiguration(
            maxChunkChars: 256,
            overlapChars: 32,
            topK: 6,
            rerankTopK: 3,
            minCosineScore: 0.1,
            rrfK: 60.0
        ).withTemperature(0.07).validated()

        let encoded = try JSONEncoder().encode(valid)
        let decoded = try JSONDecoder().decode(RAGChunkConfiguration.self, from: encoded)
        #expect(decoded == valid)

        #expect(throws: BasaltError.self) {
            try RAGChunkConfiguration(maxChunkChars: 0, overlapChars: 0).validated()
        }
        #expect(throws: BasaltError.self) {
            try RAGChunkConfiguration(maxChunkChars: 64, overlapChars: -1).validated()
        }
        #expect(throws: BasaltError.self) {
            try RAGChunkConfiguration(maxChunkChars: 64, overlapChars: 64).validated()
        }
        #expect(throws: BasaltError.self) {
            try RAGChunkConfiguration(topK: 0, rerankTopK: 0).validated()
        }
        #expect(throws: BasaltError.self) {
            try RAGChunkConfiguration(topK: 4, rerankTopK: 5).validated()
        }
        #expect(throws: BasaltError.self) {
            try RAGChunkConfiguration(minCosineScore: 1.5).validated()
        }
        #expect(throws: BasaltError.self) {
            try RAGChunkConfiguration(rrfK: 0).validated()
        }
        #expect(throws: BasaltError.self) {
            try RAGChunkConfiguration().withTemperature(0).validated()
        }
        #expect(throws: BasaltError.self) {
            try RAGChunkConfiguration().withTemperature(.nan).validated()
        }
    }

    @Test("Unicode-safe overlapping chunking preserves exact grapheme offsets and always terminates")
    func unicodeOverlappingChunking() throws {
        let config = try RAGChunkConfiguration(maxChunkChars: 14, overlapChars: 4, topK: 4, rerankTopK: 2).validated()
        let text = "Привет мир 🚀👨‍👩‍👧‍👦 café 東京 retrieval chunking test"
        let chars = Array(text)
        let chunks = try ContrastiveRAGCore.chunkDocument(documentID: "doc-uni", text: text, config: config)

        #expect(chunks.count >= 3)
        for (idx, chunk) in chunks.enumerated() {
            #expect(chunk.id == "doc-uni#\(idx)")
            #expect(chunk.documentID == "doc-uni")
            #expect(chunk.offsetStart >= 0)
            #expect(chunk.offsetEnd > chunk.offsetStart)
            #expect(chunk.offsetEnd <= chars.count)
            #expect(chunk.text == String(chars[chunk.offsetStart ..< chunk.offsetEnd]))
            #expect(chunk.text.count <= config.maxChunkChars)
            if idx > 0 {
                #expect(chunk.offsetStart > chunks[idx - 1].offsetStart)
                #expect(chunk.offsetStart < chunks[idx - 1].offsetEnd)
            }
        }
        let lastChunk = try #require(chunks.last)
        #expect(lastChunk.offsetEnd == chars.count)

        let tightConfig = try RAGChunkConfiguration(maxChunkChars: 5, overlapChars: 4).validated()
        let tightChunks = try ContrastiveRAGCore.chunkDocument(documentID: "tight", text: "abcdefghij", config: tightConfig)
        #expect(tightChunks.count == 6)
        #expect(tightChunks.first?.text == "abcde")
        #expect(tightChunks.last?.text == "fghij")

        let emptyChunks = try ContrastiveRAGCore.chunkDocument(documentID: "empty", text: "", config: config)
        #expect(emptyChunks.isEmpty)

        #expect(throws: BasaltError.self) {
            try ContrastiveRAGCore.chunkDocument(documentID: "", text: "hello", config: config)
        }
    }

    @Test("Reciprocal Rank Fusion matches exact 1 / (k + rank) formula with deterministic ordering")
    func reciprocalRankFusionExactScores() {
        let dense = ["chunk-a", "chunk-b", "chunk-c", "chunk-b"]
        let lexical = ["chunk-c", "chunk-b", "chunk-d"]
        let k = 60.0

        let fused = ContrastiveRAGCore.reciprocalRankFusion(
            denseRanking: dense,
            lexicalRanking: lexical,
            k: k
        )
        #expect(fused.count == 4)

        let expectedB = (1.0 / (k + 2.0)) + (1.0 / (k + 2.0))
        let expectedC = (1.0 / (k + 3.0)) + (1.0 / (k + 1.0))
        let expectedA = 1.0 / (k + 1.0)
        let expectedD = 1.0 / (k + 3.0)

        #expect(fused[0].id == "chunk-c")
        #expect(fused[1].id == "chunk-b")
        #expect(fused[2].id == "chunk-a")
        #expect(fused[3].id == "chunk-d")
        #expect(abs(fused[0].score - expectedC) < 1e-12)
        #expect(abs(fused[1].score - expectedB) < 1e-12)
        #expect(abs(fused[2].score - expectedA) < 1e-12)
        #expect(abs(fused[3].score - expectedD) < 1e-12)

        let tied = ContrastiveRAGCore.reciprocalRankFusion(
            denseRanking: ["doc-z"],
            lexicalRanking: ["doc-a"],
            k: 60.0
        )
        #expect(tied.map(\.id) == ["doc-a", "doc-z"])
    }
}

extension ContrastiveRAGPipelineTests {
    @Test("InfoNCE loss matches CPU Double reference within 1e-5 for symmetric and asymmetric modes")
    func infoNCELossMatchesCPUReference() throws {
        let queriesDouble: [[Double]] = [
            [1.2, -0.5, 0.8, 0.3, -1.1],
            [-0.7, 1.5, 0.2, -0.9, 0.4],
            [0.3, 0.4, -1.4, 0.6, 0.9],
            [-0.9, -0.2, 0.5, 1.7, -0.3],
        ]
        let positivesDouble: [[Double]] = [
            [0.9, 0.8, 0.2, -0.4, -0.5],
            [-0.4, 1.1, 0.5, -0.2, 0.7],
            [0.6, 0.1, -0.9, 0.7, 0.3],
            [-0.3, -0.8, 0.6, 1.0, 0.4],
        ]
        let qMLX = MLXArray(queriesDouble.flatMap { $0.map(Float.init) }).reshaped(4, 5)
        let pMLX = MLXArray(positivesDouble.flatMap { $0.map(Float.init) }).reshaped(4, 5)

        for temperature in [Float(0.15), Float(0.5)] {
            let refSym = ContrastiveRAGCore.infoNCELossReference(
                queries: queriesDouble,
                positives: positivesDouble,
                temperature: Double(temperature),
                symmetric: true
            )
            let mlxSym = try ContrastiveEmbeddingLoss.infoNCELoss(
                queries: qMLX,
                positives: pMLX,
                temperature: temperature,
                symmetric: true
            )
            eval(mlxSym)
            let symValue = Double(mlxSym.item(Float.self))
            #expect(symValue.isFinite)
            #expect(abs(symValue - refSym) < 1e-5)

            let refAsym = ContrastiveRAGCore.infoNCELossReference(
                queries: queriesDouble,
                positives: positivesDouble,
                temperature: Double(temperature),
                symmetric: false
            )
            let mlxAsym = try ContrastiveEmbeddingLoss.infoNCELoss(
                queries: qMLX,
                positives: pMLX,
                temperature: temperature,
                symmetric: false
            )
            eval(mlxAsym)
            let asymValue = Double(mlxAsym.item(Float.self))
            #expect(asymValue.isFinite)
            #expect(abs(asymValue - refAsym) < 1e-5)
            #expect(abs(symValue - asymValue) > 1e-4)
        }
    }

    @Test("InfoNCE hits zero-loss limit with orthogonal positives as temperature shrinks and equals log(B) on collapsed embeddings")
    func infoNCELossAnalyticalLimitsAndValidation() throws {
        let orthogonal: [[Double]] = [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 3.5, 0.0, 0.0],
            [0.0, 0.0, 0.5, 0.0],
            [0.0, 0.0, 0.0, 4.0],
        ]
        let orthMLX = MLXArray(orthogonal.flatMap { $0.map(Float.init) }).reshaped(4, 4)
        let refZero = ContrastiveRAGCore.infoNCELossReference(
            queries: orthogonal,
            positives: orthogonal,
            temperature: 0.02,
            symmetric: true
        )
        let mlxZero = try ContrastiveEmbeddingLoss.infoNCELoss(
            queries: orthMLX,
            positives: orthMLX,
            temperature: 0.02,
            symmetric: true
        )
        eval(mlxZero)
        #expect(refZero < 1e-12)
        #expect(Double(mlxZero.item(Float.self)) < 1e-6)

        let uniform = MLXArray(Array(repeating: Float(1.0), count: 16)).reshaped(4, 4)
        let uniformLoss = try ContrastiveEmbeddingLoss.infoNCELoss(
            queries: uniform,
            positives: uniform,
            temperature: 0.1,
            symmetric: true
        )
        eval(uniformLoss)
        #expect(abs(Double(uniformLoss.item(Float.self)) - Foundation.log(4.0)) < 1e-5)

        let mismatched = MLXArray(Array(repeating: Float(1.0), count: 12)).reshaped(4, 3)
        #expect(throws: BasaltError.self) {
            try ContrastiveEmbeddingLoss.infoNCELoss(queries: orthMLX, positives: mismatched, temperature: 0.05)
        }
        #expect(throws: BasaltError.self) {
            try ContrastiveEmbeddingLoss.infoNCELoss(queries: orthMLX, positives: orthMLX, temperature: 0)
        }
    }
}

extension ContrastiveRAGPipelineTests {
    @Test("DenseVectorIndex batched cosine search filters minScore, validates dimensions, and matches exact rankings")
    func denseVectorIndexSearchAndValidation() throws {
        var index = DenseVectorIndex()
        let emptyHits = try index.search(queryEmbedding: MLXArray([Float(1), 0, 0]), topK: 3)
        #expect(emptyHits.isEmpty)

        let chunkA = RAGDocumentChunk(id: "d#0", documentID: "d", text: "alpha", offsetStart: 0, offsetEnd: 5)
        let chunkB = RAGDocumentChunk(id: "d#1", documentID: "d", text: "beta", offsetStart: 5, offsetEnd: 9)
        let chunkC = RAGDocumentChunk(id: "d#2", documentID: "d", text: "gamma", offsetStart: 9, offsetEnd: 14)

        try index.add(
            chunks: [chunkA, chunkB],
            embeddings: MLXArray([Float(3), 0, 0, 0, 4, 0]).reshaped(2, 3)
        )
        try index.add(
            chunks: [chunkC],
            embeddings: MLXArray([Float(1), 1, 0]).reshaped(1, 3)
        )
        #expect(index.count == 3)
        #expect(index.embeddingDimension == 3)

        let hits = try index.search(queryEmbedding: MLXArray([Float(1), 0, 0]), topK: 3, minScore: 0.5)
        #expect(hits.map(\.chunk.id) == ["d#0", "d#2"])
        #expect(abs(hits[0].denseScore - 1.0) < 1e-5)
        #expect(abs(hits[1].denseScore - Float(1.0 / 2.0.squareRoot())) < 1e-5)

        let hits2D = try index.search(queryEmbedding: MLXArray([Float(0), 2, 0]).reshaped(1, 3), topK: 1)
        #expect(hits2D.map(\.chunk.id) == ["d#1"])

        #expect(throws: BasaltError.self) {
            try index.add(chunks: [chunkA], embeddings: MLXArray([Float(1), 2]).reshaped(1, 2))
        }
        #expect(throws: BasaltError.self) {
            try index.search(queryEmbedding: MLXArray([Float(1), 0]), topK: 2)
        }
    }

    @Test("ContrastiveRAGPipeline retrieves target chunk via hybrid RRF and promotes reranker top choice")
    func hybridRetrievalAndRerankerPromotion() throws {
        let (pipeline, embedder) = try Self.makeTestPipeline()
        let query = "How does Metal kernel quantization balances rooflines?"

        let hybridHits = try pipeline.retrieve(query: query, embedder: embedder)
        let topHybrid = try #require(hybridHits.first)
        #expect(topHybrid.chunk.documentID == "gpu-notes")
        #expect(topHybrid.denseScore > 0.7)
        #expect(topHybrid.lexicalScore > 0.5)
        #expect(topHybrid.fusedScore > 0)

        let rerankedHits = try pipeline.retrieve(
            query: query,
            embedder: embedder,
            reranker: { _, chunks in
                chunks.map { $0.documentID == "quant-brief" ? 9.5 : 1.0 }
            }
        )
        #expect(rerankedHits.count == pipeline.config.rerankTopK)
        #expect(rerankedHits[0].chunk.documentID == "quant-brief")
        #expect(abs(rerankedHits[0].fusedScore - 9.5) < 1e-6)

        #expect(throws: BasaltError.self) {
            try pipeline.retrieve(query: query, embedder: embedder, reranker: { _, _ in [1.0] })
        }
        #expect(throws: BasaltError.self) {
            try pipeline.retrieve(query: "   ", embedder: embedder)
        }
    }

    @Test("Grounded RAG prompt assembly formats numbered citations and enforces maxContextChars budget")
    func groundedPromptBudgetEnforcement() throws {
        let (pipeline, embedder) = try Self.makeTestPipeline()
        let query = "How does Metal kernel quantization balances rooflines?"
        let maxContext = 110

        let prompt = try pipeline.buildGroundedPrompt(
            query: query,
            embedder: embedder,
            maxContextChars: maxContext
        )
        #expect(prompt.contains("[1] "))
        #expect(prompt.contains("Question: \(query)"))

        let contextPrefix = "Context:\n"
        let questionMarker = "\n\nQuestion: "
        let startRange = try #require(prompt.range(of: contextPrefix))
        let endRange = try #require(prompt.range(of: questionMarker))
        let renderedContext = String(prompt[startRange.upperBound ..< endRange.lowerBound])
        #expect(renderedContext.count <= maxContext)
        #expect(!renderedContext.contains("[2] "))

        let hits = try pipeline.retrieve(query: query, embedder: embedder)
        let tightPrompt = ContrastiveRAGCore.assembleRAGPrompt(
            query: "short",
            hits: hits,
            maxContextChars: 24
        )
        let tightStart = try #require(tightPrompt.range(of: contextPrefix))
        let tightEnd = try #require(tightPrompt.range(of: questionMarker))
        let tightContext = String(tightPrompt[tightStart.upperBound ..< tightEnd.lowerBound])
        #expect(tightContext.hasPrefix("[1] "))
        #expect(tightContext.count == 24)

        let zeroBudgetPrompt = ContrastiveRAGCore.assembleRAGPrompt(
            query: "short",
            hits: hits,
            maxContextChars: 0
        )
        #expect(zeroBudgetPrompt == "Question: short\nAnswer:")
    }
}

extension ContrastiveRAGPipelineTests {
    @Test("InfoNCE gradient stays finite on zero embedding rows, duplicate IDs fail, and minCosineScore gates hybrid retrieval")
    func zeroRowGradDuplicateIdAndCosineThreshold() throws {
        let queries = MLXArray([Float(0), 0, 0, 1, 0, 0]).reshaped(2, 3)
        let positives = MLXArray([Float(1), 0, 0, 1, 0, 0]).reshaped(2, 3)
        let gradFn = MLX.grad({ (arrays: [MLXArray]) -> [MLXArray] in
            do {
                let loss = try ContrastiveEmbeddingLoss.infoNCELoss(
                    queries: arrays[0],
                    positives: arrays[1],
                    temperature: 0.2,
                    symmetric: true
                )
                return [loss]
            } catch {
                preconditionFailure("infoNCELoss failed unexpectedly")
            }
        }, argumentNumbers: [0, 1])
        let grads = gradFn([queries, positives])
        eval(grads[0], grads[1])
        let qGradFinite = grads[0].asArray(Float.self).allSatisfy { $0.isFinite }
        let pGradFinite = grads[1].asArray(Float.self).allSatisfy { $0.isFinite }
        #expect(qGradFinite)
        #expect(pGradFinite)

        let strictConfig = RAGChunkConfiguration(maxChunkChars: 120, overlapChars: 0, topK: 3, rerankTopK: 2, minCosineScore: 0.8)
        var pipeline = try ContrastiveRAGPipeline(config: strictConfig)
        let embedder: RAGTextEmbedder = { texts in
            let rows = texts.flatMap { text -> [Float] in
                text.contains("metal") ? [1, 0] : [0, 1]
            }
            return MLXArray(rows).reshaped(texts.count, 2)
        }
        try pipeline.ingest(documentID: "doc-1", text: "metal kernel optimization", embedder: embedder)
        try pipeline.ingest(documentID: "doc-2", text: "metal lexical only match", embedder: { _ in MLXArray([Float(0), 1]).reshaped(1, 2) })
        #expect(throws: BasaltError.self) {
            try pipeline.ingest(documentID: "doc-1", text: "duplicate id text", embedder: embedder)
        }
        let hits = try pipeline.retrieve(query: "metal kernel", embedder: embedder)
        #expect(hits.count == 1)
        #expect(hits[0].chunk.documentID == "doc-1")
        #expect(hits[0].denseScore >= 0.8)
    }
}
