import BasaltCore
import Foundation
import MLX

private enum MLXEmbeddingError: Error {
    case invalidShape(expected: String, actual: String)
    case dimensionMismatch(expected: Int, actual: Int)
    case nonFinite(String)
    case normalizationFailed(String)
}

private enum FrontierRAGMLXMath {
    static func assertFiniteFloat32(_ array: MLXArray, label: String) throws(MLXEmbeddingError) -> MLXArray {
        guard array.dtype == .float16 || array.dtype == .bfloat16 || array.dtype == .float32 else {
            throw .nonFinite("\(label) dtype must be float16/bfloat16/float32")
        }
        let f32 = array.asType(.float32)
        guard array.size > 0 else { return f32 }
        let allFinite = MLX.all(MLX.isFinite(f32))
        eval(allFinite)
        guard allFinite.item(Bool.self) else {
            throw .nonFinite(label)
        }
        return f32
    }

    static func safeNormalize2D(_ matrix: MLXArray, label: String) throws(MLXEmbeddingError) -> MLXArray {
        guard matrix.ndim == 2, matrix.dim(0) > 0, matrix.dim(1) > 0 else {
            throw .invalidShape(expected: "[N, D] with N > 0, D > 0", actual: "\(matrix.shape)")
        }
        let f32 = try assertFiniteFloat32(matrix, label: label)
        let rowMax = MLX.max(MLX.abs(f32), axis: -1, keepDims: true)
        let safeScale = MLX.where(
            rowMax .> MLXArray(Float(0), dtype: .float32),
            rowMax,
            MLXArray(Float(1), dtype: .float32)
        )
        let scaled = f32 / safeScale
        do {
            return try ContrastiveEmbeddingLoss.l2Normalize(scaled)
        } catch {
            throw .normalizationFailed(error.localizedDescription)
        }
    }

    static func normalizedQueryRow(_ query: MLXArray) throws(MLXEmbeddingError) -> MLXArray {
        let row2D: MLXArray
        if query.ndim == 1, query.dim(0) > 0 {
            row2D = query.reshaped(1, query.dim(0))
        } else if query.ndim == 2, query.dim(0) == 1, query.dim(1) > 0 {
            row2D = query
        } else {
            throw .invalidShape(expected: "[D] or [1, D]", actual: "\(query.shape)")
        }
        return try safeNormalize2D(row2D, label: "queryEmbedding")
    }

    static func cosineSimilarities(query: MLXArray, matrix: MLXArray) throws(MLXEmbeddingError) -> [Float] {
        let normQuery = try normalizedQueryRow(query)
        guard matrix.ndim == 2, matrix.dim(1) == normQuery.dim(1) else {
            if matrix.ndim == 2 {
                throw .dimensionMismatch(expected: normQuery.dim(1), actual: matrix.dim(1))
            }
            throw .invalidShape(expected: "[N, \(normQuery.dim(1))]", actual: "\(matrix.shape)")
        }
        guard matrix.dim(0) > 0 else { return [] }
        let normMatrix = try safeNormalize2D(matrix, label: "embeddings")
        let scores = MLX.clip(
            MLX.matmul(normMatrix, normQuery.transposed()).reshaped(matrix.dim(0)),
            min: Float(-1.0),
            max: Float(1.0)
        )
        eval(scores)
        let values = scores.asArray(Float.self)
        for value in values where !value.isFinite {
            throw .nonFinite("cosineSimilarity")
        }
        return values
    }

    static func mapToKnowledgeError(_ error: MLXEmbeddingError) -> KnowledgeMemoryError {
        switch error {
        case .invalidShape(let expected, let actual): .invalidInput("expected shape \(expected), got \(actual)")
        case .dimensionMismatch(let expected, let actual): .dimensionMismatch(expected: expected, actual: actual)
        case .nonFinite(let label): .nonFiniteValue(label)
        case .normalizationFailed(let detail): .invalidInput(detail)
        }
    }

    static func mapToRoutingError(_ error: MLXEmbeddingError) -> MultiAgentRoutingError {
        switch error {
        case .invalidShape(let expected, let actual): .dimensionMismatch(expected: expected, actual: actual)
        case .dimensionMismatch(let expected, let actual): .dimensionMismatch(expected: "\(expected)", actual: "\(actual)")
        case .nonFinite(let label): .nonFiniteValue(label)
        case .normalizationFailed(let detail): .invalidInput(detail)
        }
    }
}

public enum ThreadAtlasRAGMLX: Sendable {
    public static func cosineSimilarities(
        query: MLXArray,
        nodeEmbeddings: MLXArray
    ) throws(KnowledgeMemoryError) -> [Float] {
        do {
            return try FrontierRAGMLXMath.cosineSimilarities(query: query, matrix: nodeEmbeddings)
        } catch {
            throw FrontierRAGMLXMath.mapToKnowledgeError(error)
        }
    }

    public static func retrieveAudited(
        query: MLXArray,
        nodeEmbeddings: MLXArray,
        nodes: [ThreadAtlasNode],
        config: ThreadAtlasConfig = .init()
    ) throws(KnowledgeMemoryError) -> [ThreadAtlasHit] {
        guard nodeEmbeddings.ndim == 2, nodeEmbeddings.dim(0) == nodes.count else {
            throw .invalidInput("nodeEmbeddings row count must match nodes count (\(nodes.count))")
        }
        let scores = try cosineSimilarities(query: query, nodeEmbeddings: nodeEmbeddings)
        var scoredNodes: [ThreadAtlasNode] = []
        scoredNodes.reserveCapacity(nodes.count)
        for idx in nodes.indices {
            let sim = scores[idx]
            scoredNodes.append(nodes[idx].withDirectQuerySim(sim.isFinite ? Double(sim) : nil))
        }
        return try ThreadAtlasGraphCore.retrieveAudited(nodes: scoredNodes, config: config)
    }
}

public enum RouteTeamsOTMLX: Sendable {
    public enum CostMetric: Sendable, Equatable {
        case cosineDistance
        case l2Distance
    }

    public static func computeCostMatrix(
        agentEmbeddings: MLXArray,
        taskEmbeddings: MLXArray,
        metric: CostMetric = .cosineDistance
    ) throws(MultiAgentRoutingError) -> [[Double]] {
        guard agentEmbeddings.ndim == 2, taskEmbeddings.ndim == 2,
              agentEmbeddings.dim(0) > 0, taskEmbeddings.dim(0) > 0
        else {
            throw .dimensionMismatch(expected: "non-empty [M, D] and [N, D]", actual: "\(agentEmbeddings.shape), \(taskEmbeddings.shape)")
        }
        guard agentEmbeddings.dim(1) == taskEmbeddings.dim(1), agentEmbeddings.dim(1) > 0 else {
            throw .dimensionMismatch(expected: "\(agentEmbeddings.dim(1))", actual: "\(taskEmbeddings.dim(1))")
        }
        switch metric {
        case .cosineDistance:
            return try cosineDistanceMatrix(agentEmbeddings: agentEmbeddings, taskEmbeddings: taskEmbeddings)
        case .l2Distance:
            return try l2DistanceMatrix(agentEmbeddings: agentEmbeddings, taskEmbeddings: taskEmbeddings)
        }
    }

    public static func computeDiversityGram(agentEmbeddings: MLXArray) throws(MultiAgentRoutingError) -> [[Double]] {
        do {
            let normA = try FrontierRAGMLXMath.safeNormalize2D(agentEmbeddings, label: "agentEmbeddings")
            let gram = MLX.clip(MLX.matmul(normA, normA.transposed()), min: Float(-1.0), max: Float(1.0))
            eval(gram)
            return try toMatrix(gram, rows: agentEmbeddings.dim(0), cols: agentEmbeddings.dim(0), scale: 1.0)
        } catch let error as MLXEmbeddingError {
            throw FrontierRAGMLXMath.mapToRoutingError(error)
        } catch {
            throw .invalidInput(error.localizedDescription)
        }
    }

    public static func route(
        agentEmbeddings: MLXArray,
        taskEmbeddings: MLXArray,
        rowMarginals: [Double],
        colMarginals: [Double],
        metric: CostMetric = .cosineDistance,
        config: RouteTeamsSinkhornConfig = .init()
    ) throws(MultiAgentRoutingError) -> RouteTeamsTransportPlan {
        let costs = try computeCostMatrix(agentEmbeddings: agentEmbeddings, taskEmbeddings: taskEmbeddings, metric: metric)
        return try RouteTeamsOTCore.solveRectangularSinkhorn(
            costMatrix: costs,
            rowMarginals: rowMarginals,
            colMarginals: colMarginals,
            config: config
        )
    }

    private static func cosineDistanceMatrix(
        agentEmbeddings: MLXArray,
        taskEmbeddings: MLXArray
    ) throws(MultiAgentRoutingError) -> [[Double]] {
        do {
            let normA = try FrontierRAGMLXMath.safeNormalize2D(agentEmbeddings, label: "agentEmbeddings")
            let normT = try FrontierRAGMLXMath.safeNormalize2D(taskEmbeddings, label: "taskEmbeddings")
            let cos = MLX.clip(MLX.matmul(normA, normT.transposed()), min: Float(-1.0), max: Float(1.0))
            let dist = MLXArray(Float(1.0), dtype: .float32) - cos
            eval(dist)
            return try toMatrix(dist, rows: agentEmbeddings.dim(0), cols: taskEmbeddings.dim(0), scale: 1.0)
        } catch let error as MLXEmbeddingError {
            throw FrontierRAGMLXMath.mapToRoutingError(error)
        } catch {
            throw .invalidInput(error.localizedDescription)
        }
    }

    private static func l2DistanceMatrix(
        agentEmbeddings: MLXArray,
        taskEmbeddings: MLXArray
    ) throws(MultiAgentRoutingError) -> [[Double]] {
        do {
            let a = try FrontierRAGMLXMath.assertFiniteFloat32(agentEmbeddings, label: "agentEmbeddings")
            let t = try FrontierRAGMLXMath.assertFiniteFloat32(taskEmbeddings, label: "taskEmbeddings")
            let maxA = MLX.max(MLX.abs(a))
            let maxT = MLX.max(MLX.abs(t))
            let globalMax = MLX.maximum(maxA, maxT)
            eval(globalMax)
            let rawScale = globalMax.item(Float.self)
            let safeScale = rawScale > 0.0 ? rawScale : Float(1.0)
            let scaleArr = MLXArray(safeScale, dtype: .float32)
            let diff = (a / scaleArr).expandedDimensions(axis: 1) - (t / scaleArr).expandedDimensions(axis: 0)
            let dist = MLX.sqrt(MLX.maximum(MLX.sum(diff * diff, axis: -1), MLXArray(Float(0.0), dtype: .float32)))
            eval(dist)
            return try toMatrix(dist, rows: a.dim(0), cols: t.dim(0), scale: Double(safeScale))
        } catch let error as MLXEmbeddingError {
            throw FrontierRAGMLXMath.mapToRoutingError(error)
        } catch {
            throw .invalidInput(error.localizedDescription)
        }
    }

    private static func toMatrix(
        _ array: MLXArray,
        rows: Int,
        cols: Int,
        scale: Double
    ) throws(MultiAgentRoutingError) -> [[Double]] {
        let flat = array.asArray(Float.self)
        guard flat.count == rows * cols else {
            throw .dimensionMismatch(expected: "\(rows * cols)", actual: "\(flat.count)")
        }
        var result: [[Double]] = []
        result.reserveCapacity(rows)
        for r in 0 ..< rows {
            var row: [Double] = []
            row.reserveCapacity(cols)
            for c in 0 ..< cols {
                let value = Double(flat[r * cols + c]) * scale
                guard value.isFinite else {
                    throw .nonFiniteValue("mlxMatrixEntry")
                }
                row.append(value)
            }
            result.append(row)
        }
        return result
    }
}

public enum IMPRINTMemoryMLX: Sendable {
    public static func cosineSimilarities(
        query: MLXArray,
        sessionEmbeddings: MLXArray
    ) throws(KnowledgeMemoryError) -> [Float] {
        do {
            return try FrontierRAGMLXMath.cosineSimilarities(query: query, matrix: sessionEmbeddings)
        } catch {
            throw FrontierRAGMLXMath.mapToKnowledgeError(error)
        }
    }

    public static func retrieve(
        query: String,
        queryEmbedding: MLXArray,
        sessionEmbeddings: MLXArray,
        records: [IMPRINTSessionRecord],
        config: IMPRINTConfig = .init()
    ) throws(KnowledgeMemoryError) -> [IMPRINTHit] {
        guard sessionEmbeddings.ndim == 2, sessionEmbeddings.dim(0) == records.count else {
            throw .invalidInput("sessionEmbeddings row count must match records count (\(records.count))")
        }
        let scores = try cosineSimilarities(query: queryEmbedding, sessionEmbeddings: sessionEmbeddings)
        var scoredRecords: [IMPRINTSessionRecord] = []
        scoredRecords.reserveCapacity(records.count)
        for idx in records.indices {
            scoredRecords.append(records[idx].withCosineSimilarity(Double(scores[idx])))
        }
        return try IMPRINTMemoryCore.retrieve(query: query, records: scoredRecords, config: config)
    }
}
