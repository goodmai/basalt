import BasaltCore
import Foundation
import MLX
import MLXNN

public typealias RAGTextEmbedder = ([String]) throws(BasaltError) -> MLXArray
public typealias RAGChunkReranker = (String, [RAGDocumentChunk]) throws(BasaltError) -> [Float]

public enum ContrastiveEmbeddingLoss: Sendable {
    public static func l2Normalize(
        _ embeddings: MLXArray,
        eps: Float = 1e-12
    ) throws(BasaltError) -> MLXArray {
        guard embeddings.ndim == 2, embeddings.dim(0) > 0, embeddings.dim(1) > 0 else {
            throw .invalidRequestStructure(
                details: "ContrastiveEmbeddingLoss expected [N, D] matrix with N > 0 and D > 0, got shape \(embeddings.shape)"
            )
        }
        guard eps.isFinite, eps > 0 else {
            throw .invalidRequestStructure(details: "ContrastiveEmbeddingLoss eps must be finite and > 0")
        }
        let values = embeddings.asType(.float32)
        let normSq = MLX.sum(values * values, axis: -1, keepDims: true)
        let minNormSq = max(eps * eps, Float.leastNormalMagnitude)
        let norm = MLX.sqrt(MLX.maximum(normSq, MLXArray(minNormSq, dtype: .float32)))
        return values / norm
    }

    public static func infoNCELoss(
        queries: MLXArray,
        positives: MLXArray,
        temperature: Float = 0.05,
        symmetric: Bool = true
    ) throws(BasaltError) -> MLXArray {
        guard queries.ndim == 2, positives.ndim == 2 else {
            throw .invalidRequestStructure(
                details: "infoNCELoss expects 2D [B, D] tensors, got \(queries.shape) and \(positives.shape)"
            )
        }
        guard queries.dim(0) > 0, queries.dim(1) > 0 else {
            throw .invalidRequestStructure(
                details: "infoNCELoss batch and embedding dimension must be > 0, got \(queries.shape)"
            )
        }
        guard queries.dim(0) == positives.dim(0), queries.dim(1) == positives.dim(1) else {
            throw .invalidRequestStructure(
                details: "infoNCELoss shape mismatch: queries \(queries.shape) vs positives \(positives.shape)"
            )
        }
        guard temperature.isFinite, temperature > 0 else {
            throw .invalidRequestStructure(
                details: "infoNCELoss temperature must be finite and > 0, got \(temperature)"
            )
        }

        let normQ = try l2Normalize(queries)
        let normP = try l2Normalize(positives)
        let logits = MLX.matmul(normQ, normP.transposed()) / MLXArray(temperature, dtype: .float32)
        let targets = MLXArray(Int32(0) ..< Int32(queries.dim(0)))
        let forward = MLXNN.crossEntropy(logits: logits, targets: targets, reduction: .mean)
        guard symmetric else {
            return forward
        }
        let backward = MLXNN.crossEntropy(logits: logits.transposed(), targets: targets, reduction: .mean)
        return MLXArray(Float(0.5), dtype: .float32) * (forward + backward)
    }
}

public struct DenseVectorIndex {
    public private(set) var chunks: [RAGDocumentChunk]
    private var embeddingBatches: [MLXArray]
    private var chunkIDs: Set<String>
    private var cachedDimension: Int?

    public init() {
        self.chunks = []
        self.embeddingBatches = []
        self.chunkIDs = []
        self.cachedDimension = nil
    }

    public var count: Int { chunks.count }

    public var embeddingDimension: Int? { cachedDimension }

    public var normalizedEmbeddings: MLXArray? {
        guard !embeddingBatches.isEmpty else { return nil }
        if embeddingBatches.count == 1 {
            return embeddingBatches[0]
        }
        return MLX.concatenated(embeddingBatches, axis: 0)
    }

    public mutating func add(
        chunks newChunks: [RAGDocumentChunk],
        embeddings: MLXArray
    ) throws(BasaltError) {
        if newChunks.isEmpty {
            guard embeddings.size == 0 else {
                throw .invalidRequestStructure(
                    details: "DenseVectorIndex.add received 0 chunks with non-empty embeddings \(embeddings.shape)"
                )
            }
            return
        }
        guard embeddings.ndim == 2, embeddings.dim(0) == newChunks.count, embeddings.dim(1) > 0 else {
            throw .invalidRequestStructure(
                details: "DenseVectorIndex.add expected embeddings shape [\(newChunks.count), D], got \(embeddings.shape)"
            )
        }
        if let existingDim = cachedDimension, existingDim != embeddings.dim(1) {
            throw .invalidRequestStructure(
                details: "DenseVectorIndex dimension mismatch: existing \(existingDim) vs new \(embeddings.dim(1))"
            )
        }
        var batchIDs: Set<String> = []
        batchIDs.reserveCapacity(newChunks.count)
        for chunk in newChunks {
            if chunkIDs.contains(chunk.id) || !batchIDs.insert(chunk.id).inserted {
                throw .invalidRequestStructure(
                    details: "DenseVectorIndex.add duplicate chunk id '\(chunk.id)'"
                )
            }
        }

        let normalized = try ContrastiveEmbeddingLoss.l2Normalize(embeddings)
        eval(normalized)
        embeddingBatches.append(normalized)
        cachedDimension = embeddings.dim(1)
        chunkIDs.formUnion(batchIDs)
        chunks.append(contentsOf: newChunks)
    }

    public func search(
        queryEmbedding: MLXArray,
        topK: Int,
        minScore: Float = -1.0
    ) throws(BasaltError) -> [RAGRetrievalHit] {
        guard topK > 0 else {
            throw .invalidRequestStructure(details: "DenseVectorIndex.search topK must be > 0, got \(topK)")
        }
        guard minScore.isFinite else {
            throw .invalidRequestStructure(details: "DenseVectorIndex.search minScore must be finite")
        }
        let scores = try allCosineScores(queryEmbedding: queryEmbedding)
        guard !scores.isEmpty else { return [] }

        var hits: [RAGRetrievalHit] = []
        hits.reserveCapacity(min(topK, chunks.count))
        for idx in 0 ..< chunks.count {
            let score = scores[idx]
            guard score.isFinite, score >= minScore else { continue }
            hits.append(
                RAGRetrievalHit(
                    chunk: chunks[idx],
                    denseScore: score,
                    lexicalScore: 0,
                    fusedScore: score
                )
            )
        }
        hits.sort { lhs, rhs in
            if lhs.denseScore != rhs.denseScore {
                return lhs.denseScore > rhs.denseScore
            }
            return lhs.chunk.id < rhs.chunk.id
        }
        return Array(hits.prefix(topK))
    }

    func allCosineScores(queryEmbedding: MLXArray) throws(BasaltError) -> [Float] {
        let queryRow = try normalizedQueryRow(queryEmbedding)
        guard let matrix = normalizedEmbeddings, !chunks.isEmpty else {
            return []
        }
        guard queryRow.dim(1) == matrix.dim(1) else {
            throw .invalidRequestStructure(
                details: "DenseVectorIndex.search dimension mismatch: query \(queryRow.dim(1)) vs index \(matrix.dim(1))"
            )
        }
        let scoreTensor = MLX.matmul(matrix, queryRow.transposed()).reshaped(chunks.count)
        eval(scoreTensor)
        return scoreTensor.asArray(Float.self)
    }

    private func normalizedQueryRow(_ queryEmbedding: MLXArray) throws(BasaltError) -> MLXArray {
        let row2D: MLXArray
        if queryEmbedding.ndim == 1, queryEmbedding.dim(0) > 0 {
            row2D = queryEmbedding.reshaped(1, queryEmbedding.dim(0))
        } else if queryEmbedding.ndim == 2, queryEmbedding.dim(0) == 1, queryEmbedding.dim(1) > 0 {
            row2D = queryEmbedding
        } else {
            throw .invalidRequestStructure(
                details: "DenseVectorIndex.search expected query shape [D] or [1, D], got \(queryEmbedding.shape)"
            )
        }
        return try ContrastiveEmbeddingLoss.l2Normalize(row2D)
    }
}

public struct ContrastiveRAGPipeline {
    public let config: RAGChunkConfiguration
    public private(set) var index: DenseVectorIndex

    public init(config: RAGChunkConfiguration = RAGChunkConfiguration()) throws(BasaltError) {
        self.config = try config.validated()
        self.index = DenseVectorIndex()
    }

    @discardableResult
    public mutating func ingest(
        documentID: String,
        text: String,
        embedder: RAGTextEmbedder
    ) throws(BasaltError) -> [RAGDocumentChunk] {
        let chunks = try ContrastiveRAGCore.chunkDocument(
            documentID: documentID,
            text: text,
            config: config
        )
        guard !chunks.isEmpty else { return [] }
        let embeddings = try embedder(chunks.map(\.text))
        try index.add(chunks: chunks, embeddings: embeddings)
        return chunks
    }

    public func retrieve(
        query: String,
        embedder: RAGTextEmbedder,
        reranker: RAGChunkReranker? = nil
    ) throws(BasaltError) -> [RAGRetrievalHit] {
        guard !query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw .invalidRequestStructure(details: "ContrastiveRAGPipeline query must be non-empty")
        }
        guard index.count > 0 else { return [] }

        let queryEmbedding = try embedder([query])
        let allDenseScores = try index.allCosineScores(queryEmbedding: queryEmbedding)
        let fused = fuseDenseAndLexical(query: query, allDenseScores: allDenseScores)
        guard let reranker else {
            return Array(fused.prefix(config.topK))
        }
        return try applyReranker(query: query, candidates: fused, reranker: reranker)
    }

    public func buildGroundedPrompt(
        query: String,
        embedder: RAGTextEmbedder,
        reranker: RAGChunkReranker? = nil,
        maxContextChars: Int
    ) throws(BasaltError) -> String {
        let hits = try retrieve(query: query, embedder: embedder, reranker: reranker)
        return ContrastiveRAGCore.assembleRAGPrompt(
            query: query,
            hits: hits,
            maxContextChars: maxContextChars
        )
    }

    private func fuseDenseAndLexical(
        query: String,
        allDenseScores: [Float]
    ) -> [RAGRetrievalHit] {
        let queryTerms = ContrastiveRAGCore.normalizedTerms(in: query)
        var chunkByID: [String: RAGDocumentChunk] = [:]
        var denseScores: [String: Float] = [:]
        var denseCandidates: [(id: String, score: Float)] = []
        var lexicalScores: [String: Float] = [:]
        var lexicalCandidates: [(id: String, score: Float)] = []

        for idx in 0 ..< index.chunks.count {
            let chunk = index.chunks[idx]
            let dense = allDenseScores[idx]
            guard dense.isFinite, dense >= config.minCosineScore else { continue }
            chunkByID[chunk.id] = chunk
            denseScores[chunk.id] = dense
            denseCandidates.append((id: chunk.id, score: dense))
            let lex = ContrastiveRAGCore.lexicalOverlapScore(queryTerms: queryTerms, text: chunk.text)
            if lex > 0 {
                lexicalScores[chunk.id] = lex
                lexicalCandidates.append((id: chunk.id, score: lex))
            }
        }
        denseCandidates.sort { lhs, rhs in
            lhs.score != rhs.score ? lhs.score > rhs.score : lhs.id < rhs.id
        }
        lexicalCandidates.sort { lhs, rhs in
            lhs.score != rhs.score ? lhs.score > rhs.score : lhs.id < rhs.id
        }

        let denseRanking = denseCandidates.prefix(config.topK).map(\.id)
        let lexicalRanking = lexicalCandidates.prefix(config.topK).map(\.id)
        let rrf = ContrastiveRAGCore.reciprocalRankFusion(
            denseRanking: denseRanking,
            lexicalRanking: lexicalRanking,
            k: config.rrfK
        )

        var results: [RAGRetrievalHit] = []
        results.reserveCapacity(min(config.topK, rrf.count))
        for item in rrf.prefix(config.topK) {
            guard let chunk = chunkByID[item.id] else { continue }
            results.append(
                RAGRetrievalHit(
                    chunk: chunk,
                    denseScore: denseScores[item.id] ?? 0,
                    lexicalScore: lexicalScores[item.id] ?? 0,
                    fusedScore: Float(item.score)
                )
            )
        }
        return results
    }

    private func applyReranker(
        query: String,
        candidates: [RAGRetrievalHit],
        reranker: RAGChunkReranker
    ) throws(BasaltError) -> [RAGRetrievalHit] {
        guard !candidates.isEmpty else { return [] }
        let rerankScores = try reranker(query, candidates.map(\.chunk))
        guard rerankScores.count == candidates.count else {
            throw .invalidRequestStructure(
                details: "ContrastiveRAGPipeline reranker returned \(rerankScores.count) scores for \(candidates.count) candidates"
            )
        }
        var reranked: [RAGRetrievalHit] = []
        reranked.reserveCapacity(candidates.count)
        for idx in 0 ..< candidates.count {
            let score = rerankScores[idx]
            guard score.isFinite else {
                throw .invalidRequestStructure(details: "ContrastiveRAGPipeline reranker returned non-finite score")
            }
            let base = candidates[idx]
            reranked.append(
                RAGRetrievalHit(
                    chunk: base.chunk,
                    denseScore: base.denseScore,
                    lexicalScore: base.lexicalScore,
                    fusedScore: score
                )
            )
        }
        reranked.sort { lhs, rhs in
            if lhs.fusedScore != rhs.fusedScore {
                return lhs.fusedScore > rhs.fusedScore
            }
            return lhs.chunk.id < rhs.chunk.id
        }
        return Array(reranked.prefix(config.rerankTopK))
    }
}
