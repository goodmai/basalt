import BasaltCore
import Foundation
import MLX
import MLXNN

public enum Mistral5ParityPrecision: String, Sendable, Codable, Equatable, CaseIterable {
    case float32
    case bfloat16

    public var dtype: DType {
        switch self {
        case .float32: .float32
        case .bfloat16: .bfloat16
        }
    }

    public var defaultTolerance: Mistral5ParityTolerance {
        switch self {
        case .float32: Mistral5ParityTolerance(maxAbsDiff: 1e-4, maxRelativeError: 1e-4)
        case .bfloat16: Mistral5ParityTolerance(maxAbsDiff: 1e-2, maxRelativeError: 1e-2)
        }
    }
}

public struct Mistral5ParityTolerance: Sendable, Codable, Equatable {
    public let maxAbsDiff: Double
    public let maxRelativeError: Double

    public init(maxAbsDiff: Double, maxRelativeError: Double) {
        self.maxAbsDiff = maxAbsDiff
        self.maxRelativeError = maxRelativeError
    }
}

public struct Mistral5ExpertParityReport: Sendable, Codable, Equatable {
    public let precision: Mistral5ParityPrecision
    public let tokenCount: Int
    public let topK: Int
    public let maxAbsDiff: Double
    public let relativeError: Double
    public let tolerance: Mistral5ParityTolerance
    public let allFinite: Bool
    public let passed: Bool

    public init(
        precision: Mistral5ParityPrecision,
        tokenCount: Int,
        topK: Int,
        maxAbsDiff: Double,
        relativeError: Double,
        tolerance: Mistral5ParityTolerance
    ) {
        self.precision = precision
        self.tokenCount = tokenCount
        self.topK = topK
        self.maxAbsDiff = maxAbsDiff
        self.relativeError = relativeError
        self.tolerance = tolerance
        let finite = maxAbsDiff.isFinite && relativeError.isFinite
        self.allFinite = finite
        self.passed = finite
            && maxAbsDiff <= tolerance.maxAbsDiff
            && relativeError <= tolerance.maxRelativeError
    }
}

public struct Mistral5StreamedExpert {
    public let expertId: Int
    public let gateProj: MLXArray
    public let upProj: MLXArray
    public let downProj: MLXArray

    public init(
        expertId: Int,
        gateProj: MLXArray,
        upProj: MLXArray,
        downProj: MLXArray
    ) {
        self.expertId = expertId
        self.gateProj = gateProj
        self.upProj = upProj
        self.downProj = downProj
    }
}

public struct Mistral5ExpertWeights {
    public let gateProj: MLXArray
    public let upProj: MLXArray
    public let downProj: MLXArray

    public init(gateProj: MLXArray, upProj: MLXArray, downProj: MLXArray) {
        self.gateProj = gateProj
        self.upProj = upProj
        self.downProj = downProj
    }

    public func streamedExperts(
        for expertIds: some Sequence<Int>
    ) throws(BasaltError) -> [Int: Mistral5StreamedExpert] {
        guard gateProj.ndim == 3, upProj.ndim == 3, downProj.ndim == 3 else {
            throw .invalidRequestStructure(details: "Mistral5ExpertWeights expects 3D [E, out, in] tensors")
        }
        let numExperts = gateProj.dim(0)
        var result: [Int: Mistral5StreamedExpert] = [:]
        for id in expertIds {
            guard id >= 0, id < numExperts else {
                throw .invalidRequestStructure(details: "Expert id \(id) out of range 0..<\(numExperts)")
            }
            if result[id] == nil {
                result[id] = Mistral5StreamedExpert(
                    expertId: id,
                    gateProj: gateProj[id],
                    upProj: upProj[id],
                    downProj: downProj[id]
                )
            }
        }
        return result
    }
}

public struct Mistral5MoERoutingInput {
    public let hiddenStates: MLXArray
    public let expertIndices: MLXArray
    public let routerProbs: MLXArray

    public init(
        hiddenStates: MLXArray,
        expertIndices: MLXArray,
        routerProbs: MLXArray
    ) {
        self.hiddenStates = hiddenStates
        self.expertIndices = expertIndices
        self.routerProbs = routerProbs
    }
}

public enum Mistral5ExpertParityVerifier: Sendable {
    public static func denseReferenceProjection(
        input: Mistral5MoERoutingInput,
        weights: Mistral5ExpertWeights,
        precision: Mistral5ParityPrecision = .float32
    ) throws(BasaltError) -> MLXArray {
        let weightShape = try validateWeights(weights)
        let routing = try validateRouting(input, numExperts: weightShape.numExperts)
        return try computeDenseReference(
            routing: routing,
            weights: weights,
            weightShape: weightShape,
            precision: precision
        )
    }

    public static func streamedProjection(
        input: Mistral5MoERoutingInput,
        experts: [Int: Mistral5StreamedExpert],
        precision: Mistral5ParityPrecision = .float32
    ) throws(BasaltError) -> MLXArray {
        let routing = try validateRouting(input, numExperts: nil)
        for id in Set(routing.expertIds) {
            guard let expert = experts[id] else {
                throw .weightsCorrupted(path: "experts.\(id)", reason: "Missing streamed expert \(id)")
            }
            try validateStreamedExpert(expert, expectedId: id, hiddenDim: routing.hiddenDim)
        }
        let computeDType = precision.dtype
        let xCast = routing.hiddenFlat.asType(computeDType)
        var tokenOutputs: [MLXArray] = []
        tokenOutputs.reserveCapacity(routing.tokenCount)
        for token in 0 ..< routing.tokenCount {
            let row = try projectSingleToken(
                token: token,
                xRow: xCast[token ..< (token + 1), 0...],
                routing: routing,
                experts: experts,
                computeDType: computeDType
            )
            tokenOutputs.append(row)
        }
        let stacked = tokenOutputs.count == 1 ? tokenOutputs[0] : MLX.concatenated(tokenOutputs, axis: 0)
        return stacked.reshaped(routing.originalShape)
    }

    public static func verify(
        candidateOutput: MLXArray,
        input: Mistral5MoERoutingInput,
        weights: Mistral5ExpertWeights,
        precision: Mistral5ParityPrecision = .float32,
        tolerance: Mistral5ParityTolerance? = nil
    ) throws(BasaltError) -> Mistral5ExpertParityReport {
        let activeTolerance = tolerance ?? precision.defaultTolerance
        try validateTolerance(activeTolerance)
        guard isSupportedRealFloat(candidateOutput.dtype) else {
            throw .invalidRequestStructure(details: "Candidate output dtype \(candidateOutput.dtype) must be float16, bfloat16, or float32")
        }
        guard candidateOutput.shape == input.hiddenStates.shape else {
            throw .invalidRequestStructure(
                details: "Candidate output shape \(candidateOutput.shape) does not match input shape \(input.hiddenStates.shape)"
            )
        }
        let weightShape = try validateWeights(weights)
        let routing = try validateRouting(input, numExperts: weightShape.numExperts)
        let reference = try computeDenseReference(
            routing: routing,
            weights: weights,
            weightShape: weightShape,
            precision: .float32
        )
        return compare(
            candidate: candidateOutput,
            reference: reference,
            routing: routing,
            precision: precision,
            tolerance: activeTolerance
        )
    }

    public static func verifyStreamed(
        input: Mistral5MoERoutingInput,
        weights: Mistral5ExpertWeights,
        streamedExperts: [Int: Mistral5StreamedExpert],
        precision: Mistral5ParityPrecision = .float32,
        tolerance: Mistral5ParityTolerance? = nil
    ) throws(BasaltError) -> Mistral5ExpertParityReport {
        let candidate = try streamedProjection(input: input, experts: streamedExperts, precision: precision)
        return try verify(
            candidateOutput: candidate,
            input: input,
            weights: weights,
            precision: precision,
            tolerance: tolerance
        )
    }
}

private extension Mistral5ExpertParityVerifier {
    struct ValidatedRouting {
        let hiddenFlat: MLXArray
        let originalShape: [Int]
        let tokenCount: Int
        let hiddenDim: Int
        let topK: Int
        let expertIds: [Int]
        let routerProbs: [Float]
    }

    struct ValidatedWeights {
        let numExperts: Int
        let intermediateDim: Int
        let hiddenDim: Int
    }

    static func isSupportedRealFloat(_ dtype: DType) -> Bool {
        dtype == .float32 || dtype == .bfloat16 || dtype == .float16
    }

    static func isSupportedIndexDType(_ dtype: DType) -> Bool {
        dtype.isInteger && dtype != .bool && dtype != .uint64
    }

    static func isAllFinite(_ array: MLXArray) -> Bool {
        guard isSupportedRealFloat(array.dtype) else { return false }
        let hasNaN = MLX.isNaN(array).any()
        let hasInf = MLX.isInf(array).any()
        MLX.eval(hasNaN, hasInf)
        return !hasNaN.item(Bool.self) && !hasInf.item(Bool.self)
    }

    static func validateTolerance(_ tolerance: Mistral5ParityTolerance) throws(BasaltError) {
        guard tolerance.maxAbsDiff.isFinite, tolerance.maxAbsDiff >= 0 else {
            throw .invalidRequestStructure(details: "maxAbsDiff tolerance must be finite and >= 0")
        }
        guard tolerance.maxRelativeError.isFinite, tolerance.maxRelativeError >= 0 else {
            throw .invalidRequestStructure(details: "maxRelativeError tolerance must be finite and >= 0")
        }
    }

    static func validateWeights(_ weights: Mistral5ExpertWeights) throws(BasaltError) -> ValidatedWeights {
        guard weights.gateProj.ndim == 3, weights.upProj.ndim == 3, weights.downProj.ndim == 3 else {
            throw .invalidRequestStructure(details: "Expert weights must be 3D tensors [numExperts, outDim, inDim]")
        }
        guard isSupportedRealFloat(weights.gateProj.dtype),
              isSupportedRealFloat(weights.upProj.dtype),
              isSupportedRealFloat(weights.downProj.dtype) else {
            throw .invalidRequestStructure(details: "Expert weights must use float16, bfloat16, or float32")
        }
        let numExperts = weights.gateProj.dim(0)
        let intermediateDim = weights.gateProj.dim(1)
        let hiddenDim = weights.gateProj.dim(2)
        guard numExperts > 0, intermediateDim > 0, hiddenDim > 0 else {
            throw .invalidRequestStructure(details: "Expert weight dimensions must be positive")
        }
        guard weights.upProj.shape == [numExperts, intermediateDim, hiddenDim],
              weights.downProj.shape == [numExperts, hiddenDim, intermediateDim] else {
            throw .invalidRequestStructure(details: "Mismatched gate_proj, up_proj, and down_proj shapes")
        }
        guard isAllFinite(weights.gateProj), isAllFinite(weights.upProj), isAllFinite(weights.downProj) else {
            throw .weightsCorrupted(path: "experts", reason: "Non-finite value in reference expert weights")
        }
        return ValidatedWeights(numExperts: numExperts, intermediateDim: intermediateDim, hiddenDim: hiddenDim)
    }
}

private extension Mistral5ExpertParityVerifier {
    static func validateStreamedExpert(
        _ expert: Mistral5StreamedExpert,
        expectedId: Int,
        hiddenDim: Int
    ) throws(BasaltError) {
        guard expert.expertId == expectedId else {
            throw .weightsCorrupted(
                path: "experts.\(expectedId)",
                reason: "Streamed expert id \(expert.expertId) does not match key \(expectedId)"
            )
        }
        guard expert.gateProj.ndim == 2, expert.upProj.ndim == 2, expert.downProj.ndim == 2 else {
            throw .weightsCorrupted(path: "experts.\(expectedId)", reason: "Streamed expert projections must be 2D")
        }
        guard isSupportedRealFloat(expert.gateProj.dtype),
              isSupportedRealFloat(expert.upProj.dtype),
              isSupportedRealFloat(expert.downProj.dtype) else {
            throw .weightsCorrupted(path: "experts.\(expectedId)", reason: "Unsupported streamed expert dtype")
        }
        let intermediateDim = expert.gateProj.dim(0)
        guard intermediateDim > 0,
              expert.gateProj.shape == [intermediateDim, hiddenDim],
              expert.upProj.shape == [intermediateDim, hiddenDim],
              expert.downProj.shape == [hiddenDim, intermediateDim] else {
            throw .weightsCorrupted(path: "experts.\(expectedId)", reason: "Streamed expert projection shape mismatch")
        }
    }

    static func validateRouting(
        _ input: Mistral5MoERoutingInput,
        numExperts: Int?
    ) throws(BasaltError) -> ValidatedRouting {
        let (tokenCount, hiddenDim, topK) = try resolveRoutingGeometry(input)
        guard isSupportedRealFloat(input.hiddenStates.dtype),
              isSupportedRealFloat(input.routerProbs.dtype),
              isSupportedIndexDType(input.expertIndices.dtype) else {
            throw .invalidRequestStructure(details: "Invalid dtypes for hiddenStates, routerProbs, or expertIndices")
        }
        guard isAllFinite(input.hiddenStates), isAllFinite(input.routerProbs) else {
            throw .invalidRequestStructure(details: "hiddenStates and routerProbs must contain only finite values")
        }
        let idsArray = input.expertIndices.reshaped(-1).asType(.int64)
        let probsArray = input.routerProbs.reshaped(-1).asType(.float32)
        MLX.eval(idsArray, probsArray)
        let expertIds = try decodeExpertIds(idsArray.asArray(Int64.self), numExperts: numExperts)
        return ValidatedRouting(
            hiddenFlat: input.hiddenStates.reshaped(tokenCount, hiddenDim),
            originalShape: input.hiddenStates.shape,
            tokenCount: tokenCount,
            hiddenDim: hiddenDim,
            topK: topK,
            expertIds: expertIds,
            routerProbs: probsArray.asArray(Float.self)
        )
    }

    static func resolveRoutingGeometry(
        _ input: Mistral5MoERoutingInput
    ) throws(BasaltError) -> (tokenCount: Int, hiddenDim: Int, topK: Int) {
        let rank = input.hiddenStates.ndim
        guard rank == 2 || rank == 3 else {
            throw .invalidRequestStructure(details: "hiddenStates must be 2D [N, D] or 3D [B, T, D]")
        }
        guard input.expertIndices.ndim == rank, input.routerProbs.shape == input.expertIndices.shape else {
            throw .invalidRequestStructure(details: "expertIndices and routerProbs must match hiddenStates batch rank")
        }
        let hiddenDim = input.hiddenStates.dim(-1)
        let topK = input.expertIndices.dim(-1)
        let tokenCount: Int
        if rank == 2 {
            guard input.expertIndices.dim(0) == input.hiddenStates.dim(0) else {
                throw .invalidRequestStructure(details: "expertIndices token count does not match hiddenStates")
            }
            tokenCount = input.hiddenStates.dim(0)
        } else {
            let batch = input.hiddenStates.dim(0)
            let steps = input.hiddenStates.dim(1)
            guard input.expertIndices.dim(0) == batch, input.expertIndices.dim(1) == steps else {
                throw .invalidRequestStructure(details: "expertIndices [B, T] does not match hiddenStates")
            }
            let (product, overflow) = batch.multipliedReportingOverflow(by: steps)
            guard !overflow else {
                throw .invalidRequestStructure(details: "Routing token count overflow")
            }
            tokenCount = product
        }
        guard tokenCount > 0, hiddenDim > 0, topK > 0 else {
            throw .invalidRequestStructure(details: "Routing dimensions must be positive")
        }
        return (tokenCount, hiddenDim, topK)
    }

    static func decodeExpertIds(
        _ rawIds: [Int64],
        numExperts: Int?
    ) throws(BasaltError) -> [Int] {
        var decoded: [Int] = []
        decoded.reserveCapacity(rawIds.count)
        for raw in rawIds {
            guard raw >= 0, let id = Int(exactly: raw) else {
                throw .invalidRequestStructure(details: "Negative or overflowing expert index \(raw)")
            }
            if let numExperts, id >= numExperts {
                throw .invalidRequestStructure(details: "Expert index \(id) out of bounds 0..<\(numExperts)")
            }
            decoded.append(id)
        }
        return decoded
    }
}

private extension Mistral5ExpertParityVerifier {
    static func computeDenseReference(
        routing: ValidatedRouting,
        weights: Mistral5ExpertWeights,
        weightShape: ValidatedWeights,
        precision: Mistral5ParityPrecision
    ) throws(BasaltError) -> MLXArray {
        guard weightShape.hiddenDim == routing.hiddenDim else {
            throw .invalidRequestStructure(
                details: "Weight hidden dim \(weightShape.hiddenDim) does not match input hidden dim \(routing.hiddenDim)"
            )
        }
        let computeDType = precision.dtype
        let xBroadcast = routing.hiddenFlat.asType(computeDType).reshaped(1, routing.tokenCount, routing.hiddenDim)
        let gate = MLX.matmul(xBroadcast, weights.gateProj.asType(computeDType).swappedAxes(-1, -2))
        let up = MLX.matmul(xBroadcast, weights.upProj.asType(computeDType).swappedAxes(-1, -2))
        let activated = MLXNN.silu(gate) * up
        let allExpertOutputs = MLX.matmul(activated, weights.downProj.asType(computeDType).swappedAxes(-1, -2))
        let denseRouter = try buildDenseRouterMatrix(routing: routing, numExperts: weightShape.numExperts)
        let weighted = allExpertOutputs.swappedAxes(0, 1).asType(.float32) * denseRouter.expandedDimensions(axis: -1)
        return weighted.sum(axis: 1).asType(computeDType).reshaped(routing.originalShape)
    }

    static func buildDenseRouterMatrix(
        routing: ValidatedRouting,
        numExperts: Int
    ) throws(BasaltError) -> MLXArray {
        let (totalElements, overflow) = routing.tokenCount.multipliedReportingOverflow(by: numExperts)
        guard !overflow, totalElements > 0 else {
            throw .invalidRequestStructure(details: "Dense router matrix size overflow")
        }
        var matrix = [Float](repeating: 0, count: totalElements)
        for token in 0 ..< routing.tokenCount {
            let routeBase = token * routing.topK
            let denseBase = token * numExperts
            for slot in 0 ..< routing.topK {
                let expertId = routing.expertIds[routeBase + slot]
                matrix[denseBase + expertId] += routing.routerProbs[routeBase + slot]
            }
        }
        return MLXArray(matrix, [routing.tokenCount, numExperts]).asType(.float32)
    }

    static func projectSingleToken(
        token: Int,
        xRow: MLXArray,
        routing: ValidatedRouting,
        experts: [Int: Mistral5StreamedExpert],
        computeDType: DType
    ) throws(BasaltError) -> MLXArray {
        var accumulator = MLXArray.zeros([1, routing.hiddenDim], dtype: .float32)
        let routeBase = token * routing.topK
        for slot in 0 ..< routing.topK {
            let expertId = routing.expertIds[routeBase + slot]
            guard let expert = experts[expertId] else {
                throw .weightsCorrupted(path: "experts.\(expertId)", reason: "Missing streamed expert \(expertId)")
            }
            let gate = MLX.matmul(xRow, expert.gateProj.asType(computeDType).swappedAxes(-1, -2))
            let up = MLX.matmul(xRow, expert.upProj.asType(computeDType).swappedAxes(-1, -2))
            let activated = MLXNN.silu(gate) * up
            let down = MLX.matmul(activated, expert.downProj.asType(computeDType).swappedAxes(-1, -2))
            let weight = MLXArray(routing.routerProbs[routeBase + slot], dtype: .float32)
            accumulator = accumulator + down.asType(.float32) * weight
        }
        return accumulator.asType(computeDType)
    }

    static func compare(
        candidate: MLXArray,
        reference: MLXArray,
        routing: ValidatedRouting,
        precision: Mistral5ParityPrecision,
        tolerance: Mistral5ParityTolerance
    ) -> Mistral5ExpertParityReport {
        guard isAllFinite(candidate) && isAllFinite(reference) else {
            return Mistral5ExpertParityReport(
                precision: precision,
                tokenCount: routing.tokenCount,
                topK: routing.topK,
                maxAbsDiff: .infinity,
                relativeError: .infinity,
                tolerance: tolerance
            )
        }
        let candF32 = candidate.asType(.float32)
        let refF32 = reference.asType(.float32)
        let diff = candF32 - refF32
        let maxAbsArr = MLX.abs(diff).max()
        let diffNormSqArr = (diff * diff).sum()
        let refNormSqArr = (refF32 * refF32).sum()
        MLX.eval(maxAbsArr, diffNormSqArr, refNormSqArr)
        let maxAbsDiff = Double(maxAbsArr.item(Float.self))
        let diffNorm = Double(diffNormSqArr.item(Float.self)).squareRoot()
        let refNorm = Double(refNormSqArr.item(Float.self)).squareRoot()
        let relativeError: Double = if refNorm > 0 {
            diffNorm / refNorm
        } else if diffNorm == 0 {
            0.0
        } else {
            .infinity
        }
        return Mistral5ExpertParityReport(
            precision: precision,
            tokenCount: routing.tokenCount,
            topK: routing.topK,
            maxAbsDiff: maxAbsDiff,
            relativeError: relativeError,
            tolerance: tolerance
        )
    }
}
