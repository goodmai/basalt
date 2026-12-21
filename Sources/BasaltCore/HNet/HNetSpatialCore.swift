import Foundation

public enum HNetSpatialAxisOrder: String, Sendable, Equatable, Hashable, Codable, CaseIterable {
    case separable
    case raster
}

public enum HNetSpatialTopology: Sendable, Equatable, Hashable, Codable {
    case grid2D(height: Int, width: Int)
    case grid3D(frames: Int, height: Int, width: Int)

    public static let maxGridElements = 16_777_216

    public var frames: Int {
        switch self {
        case .grid2D:
            return 1
        case .grid3D(let frames, _, _):
            return frames
        }
    }

    public var height: Int {
        switch self {
        case .grid2D(let height, _), .grid3D(_, let height, _):
            return height
        }
    }

    public var width: Int {
        switch self {
        case .grid2D(_, let width), .grid3D(_, _, let width):
            return width
        }
    }

    public var is3D: Bool {
        if case .grid3D = self {
            return true
        }
        return false
    }

    public var spatialShape: [Int] {
        switch self {
        case .grid2D(let height, let width):
            return [height, width]
        case .grid3D(let frames, let height, let width):
            return [frames, height, width]
        }
    }

    public func validatedElementCount() throws(BasaltError) -> Int {
        guard frames > 0, height > 0, width > 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: topology dimensions must be positive, got (\(frames), \(height), \(width))"
            )
        }
        let (hw, hwOverflow) = height.multipliedReportingOverflow(by: width)
        guard !hwOverflow else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: height * width overflow for (\(height), \(width))"
            )
        }
        let (total, totalOverflow) = frames.multipliedReportingOverflow(by: hw)
        guard !totalOverflow, total <= Self.maxGridElements else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: grid element count exceeds maximum \(Self.maxGridElements)"
            )
        }
        return total
    }

    public func validated() throws(BasaltError) -> HNetSpatialTopology {
        _ = try validatedElementCount()
        return self
    }

    public func flatIndex(t: Int = 0, y: Int, x: Int) -> Int {
        (t * height + y) * width + x
    }
}

public struct HNetSpatialConfig: Sendable, Equatable, Hashable, Codable {
    public static let maxDModel = 65_536
    public static let maxInnerHiddenMultiplier = 64

    public var dModel: Int
    public var targetSpatialRatio: Double
    public var targetTemporalRatio: Double
    public var boundaryThreshold: Float
    public var axisOrder: HNetSpatialAxisOrder
    public var ratioLossWeight: Double

    public init(
        dModel: Int,
        targetSpatialRatio: Double = 4.0,
        targetTemporalRatio: Double = 2.0,
        boundaryThreshold: Float = 0.5,
        axisOrder: HNetSpatialAxisOrder = .separable,
        ratioLossWeight: Double = 0.03
    ) {
        self.dModel = dModel
        self.targetSpatialRatio = targetSpatialRatio
        self.targetTemporalRatio = targetTemporalRatio
        self.boundaryThreshold = boundaryThreshold
        self.axisOrder = axisOrder
        self.ratioLossWeight = ratioLossWeight
    }

    public func validated() throws(BasaltError) -> HNetSpatialConfig {
        guard dModel > 0, dModel <= Self.maxDModel else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: dModel must be in 1...\(Self.maxDModel), got \(dModel)"
            )
        }
        guard HNetRoutingCore.isSupportedRatio(targetSpatialRatio) else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: targetSpatialRatio must exceed 1 and fit in Float, got \(targetSpatialRatio)"
            )
        }
        guard HNetRoutingCore.isSupportedRatio(targetTemporalRatio) else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: targetTemporalRatio must exceed 1 and fit in Float, got \(targetTemporalRatio)"
            )
        }
        guard boundaryThreshold.isFinite, boundaryThreshold > 0.0, boundaryThreshold < 1.0 else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: boundaryThreshold must be in (0, 1), got \(boundaryThreshold)"
            )
        }
        if axisOrder == .raster, !HNetRoutingCore.isSupportedRatio(targetSpatialRatio * targetTemporalRatio) {
            throw .invalidRequestStructure(details: "hnet_spatial: combined raster ratio exceeds Float range")
        }
        guard ratioLossWeight >= 0.0, ratioLossWeight <= Double(Float.greatestFiniteMagnitude) else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: ratioLossWeight must be nonnegative and fit in Float, got \(ratioLossWeight)"
            )
        }
        return self
    }
}

public struct HNetSpatialRoutingReference: Sendable, Equatable {
    public let probabilities: [Float]
    public let hardMask: [Bool]
    public let spatialRatioLoss: Double
    public let temporalRatioLoss: Double
    public let ratioLoss: Double
    public let boundaryFraction: Double

    public init(
        probabilities: [Float],
        hardMask: [Bool],
        spatialRatioLoss: Double,
        temporalRatioLoss: Double,
        ratioLoss: Double,
        boundaryFraction: Double
    ) {
        self.probabilities = probabilities
        self.hardMask = hardMask
        self.spatialRatioLoss = spatialRatioLoss
        self.temporalRatioLoss = temporalRatioLoss
        self.ratioLoss = ratioLoss
        self.boundaryFraction = boundaryFraction
    }
}

public struct HNetSpatialSelectionPlan: Sendable, Equatable {
    public let topology: HNetSpatialTopology
    public let batchSize: Int
    public let maxSelected: Int
    public let perBatchCounts: [Int]
    public let paddedSelectedIndices: [Int32]
    public let tokenToChunkIndex: [Int32]

    public init(
        topology: HNetSpatialTopology,
        batchSize: Int,
        maxSelected: Int,
        perBatchCounts: [Int],
        paddedSelectedIndices: [Int32],
        tokenToChunkIndex: [Int32]
    ) {
        self.topology = topology
        self.batchSize = batchSize
        self.maxSelected = maxSelected
        self.perBatchCounts = perBatchCounts
        self.paddedSelectedIndices = paddedSelectedIndices
        self.tokenToChunkIndex = tokenToChunkIndex
    }
}

extension HNetSpatialSelectionPlan {
    package func validate(for expected: HNetSpatialTopology, batch: Int) throws(BasaltError) {
        guard topology == expected, batchSize == batch else {
            throw .invalidRequestStructure(details: "hnet_spatial: selection plan topology or batch mismatch")
        }
        try Self.validateMap(
            tokenToChunkIndex, counts: perBatchCounts, maximum: maxSelected, batch: batch,
            elements: expected.validatedElementCount(), selected: paddedSelectedIndices)
    }

    package static func validateMap(
        _ map: [Int32], counts: [Int], maximum: Int, batch: Int, elements: Int, selected: [Int32]? = nil
    ) throws(BasaltError) {
        guard elements > 0, batch > 0, batch <= HNetSpatialTopology.maxGridElements / elements,
              counts.count == batch, (0...elements).contains(maximum), counts.max() == maximum,
              map.count == batch * elements else {
            throw .invalidRequestStructure(details: "hnet_spatial: invalid selection dimensions")
        }
        if let selected, selected.count != batch * maximum {
            throw .invalidRequestStructure(details: "hnet_spatial: invalid selected index count")
        }
        for (row, count) in counts.enumerated() {
            let tokens = map[(row * elements)..<((row + 1) * elements)]
            let positions = selected?[(row * maximum)..<((row + 1) * maximum)]
            guard validRow(tokens, count: count, positions: positions) else {
                throw .invalidRequestStructure(details: "hnet_spatial: inconsistent selection indices in row \(row)")
            }
        }
    }

    private static func validRow(_ tokens: ArraySlice<Int32>, count: Int, positions: ArraySlice<Int32>?) -> Bool {
        var next = 0
        var last: Int32 = 0
        for (token, index) in tokens.enumerated() {
            if Int(index) == next {
                guard next < count else { return false }
                last = Int32(token)
                if let positions, positions[positions.startIndex + next] != last { return false }
                next += 1
            } else if Int(index) != next - 1 {
                return false
            }
        }
        guard next == count else { return false }
        return positions?.dropFirst(count).allSatisfy { $0 == last } ?? true
    }
}

public enum HNetSpatialCore: Sendable {
    public static func ratioLoss(
        boundaryFraction: Double,
        meanProbability: Double,
        targetRatio: Double
    ) -> Double {
        guard boundaryFraction.isFinite,
              meanProbability.isFinite,
              targetRatio.isFinite,
              targetRatio > 1.0
        else {
            return 0.0
        }
        let n = targetRatio
        let scale = n / (n - 1.0)
        return scale * ((n - 1.0) * boundaryFraction * meanProbability + (1.0 - boundaryFraction) * (1.0 - meanProbability))
    }

    public static func l2Normalized(
        _ vectors: [Float],
        count: Int,
        dim: Int
    ) throws(BasaltError) -> [Float] {
        guard count > 0, dim > 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: count (\(count)) and dim (\(dim)) must be positive"
            )
        }
        let (expected, overflow) = count.multipliedReportingOverflow(by: dim)
        guard !overflow, vectors.count == expected else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: expected \(expected) floats, got \(vectors.count)"
            )
        }
        var out = Array(repeating: Float(0.0), count: expected)
        for idx in 0 ..< count {
            let base = idx * dim
            var normSq: Float = 0.0
            for d in 0 ..< dim {
                let v = vectors[base + d]
                normSq += v * v
            }
            let denom = sqrt(Swift.max(normSq, Float(1e-12)))
            for d in 0 ..< dim {
                out[base + d] = vectors[base + d] / denom
            }
        }
        return out
    }

    public static func computeSpatialRouting(
        queries: [Float],
        keys: [Float],
        topology: HNetSpatialTopology,
        config: HNetSpatialConfig,
        forceOriginBoundary: Bool = true
    ) throws(BasaltError) -> HNetSpatialRoutingReference {
        let validConfig = try config.validated()
        let elementCount = try topology.validatedElementCount()
        let normQ = try l2Normalized(queries, count: elementCount, dim: validConfig.dModel)
        let normK = try l2Normalized(keys, count: elementCount, dim: validConfig.dModel)
        let probs: [Float]
        switch validConfig.axisOrder {
        case .separable:
            probs = separableProbabilities(
                q: normQ,
                k: normK,
                topology: topology,
                dim: validConfig.dModel,
                includeTemporal: topology.is3D,
                forceOriginBoundary: forceOriginBoundary
            )
        case .raster:
            probs = rasterProbabilities(
                q: normQ,
                k: normK,
                elementCount: elementCount,
                dim: validConfig.dModel,
                forceOriginBoundary: forceOriginBoundary
            )
        }
        let hardMask = probs.map { $0 >= validConfig.boundaryThreshold }
        let boundaryFrac = meanBoundaryFraction(hardMask)
        let losses = computeAxisLosses(
            q: normQ,
            k: normK,
            combinedProbs: probs,
            topology: topology,
            config: validConfig,
            forceOriginBoundary: forceOriginBoundary
        )
        return HNetSpatialRoutingReference(
            probabilities: probs,
            hardMask: hardMask,
            spatialRatioLoss: losses.spatial,
            temporalRatioLoss: losses.temporal,
            ratioLoss: losses.total,
            boundaryFraction: boundaryFrac
        )
    }

    public static func buildSelectionPlan(
        hardMask: [Bool],
        batchSize: Int,
        topology: HNetSpatialTopology
    ) throws(BasaltError) -> HNetSpatialSelectionPlan {
        guard batchSize > 0 else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: batchSize must be positive, got \(batchSize)"
            )
        }
        let elementCount = try topology.validatedElementCount()
        let (totalElements, overflow) = batchSize.multipliedReportingOverflow(by: elementCount)
        guard !overflow, totalElements <= HNetSpatialTopology.maxGridElements else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: batched element count exceeds maximum \(HNetSpatialTopology.maxGridElements)"
            )
        }
        guard hardMask.count == totalElements else {
            throw BasaltError.invalidRequestStructure(
                details: "hnet_spatial: hardMask count \(hardMask.count) does not match \(totalElements)"
            )
        }
        return packSelectionPlan(
            hardMask: hardMask,
            batchSize: batchSize,
            elementCount: elementCount,
            topology: topology
        )
    }

    private static func packSelectionPlan(
        hardMask: [Bool],
        batchSize: Int,
        elementCount: Int,
        topology: HNetSpatialTopology
    ) -> HNetSpatialSelectionPlan {
        var perBatchSelected: [[Int32]] = []
        var tokenToChunk: [Int32] = []
        perBatchSelected.reserveCapacity(batchSize)
        tokenToChunk.reserveCapacity(batchSize * elementCount)
        var maxSelected = 0
        for bi in 0 ..< batchSize {
            let base = bi * elementCount
            var indices: [Int32] = []
            var cursor: Int32 = -1
            for ti in 0 ..< elementCount {
                if hardMask[base + ti] {
                    cursor += 1
                    indices.append(Int32(ti))
                }
                tokenToChunk.append(cursor)
            }
            maxSelected = Swift.max(maxSelected, indices.count)
            perBatchSelected.append(indices)
        }
        var padded: [Int32] = []
        padded.reserveCapacity(batchSize * maxSelected)
        for indices in perBatchSelected {
            let fallback: Int32 = indices.last ?? 0
            for slot in 0 ..< maxSelected {
                padded.append(slot < indices.count ? indices[slot] : fallback)
            }
        }
        return HNetSpatialSelectionPlan(
            topology: topology,
            batchSize: batchSize,
            maxSelected: maxSelected,
            perBatchCounts: perBatchSelected.map(\.count),
            paddedSelectedIndices: padded,
            tokenToChunkIndex: tokenToChunk
        )
    }
}

extension HNetSpatialCore {
    private static func separableProbabilities(
        q: [Float],
        k: [Float],
        topology: HNetSpatialTopology,
        dim: Int,
        includeTemporal: Bool,
        forceOriginBoundary: Bool
    ) -> [Float] {
        let frames = topology.frames
        let height = topology.height
        let width = topology.width
        let frameStride = height * width
        let originProb: Float = forceOriginBoundary ? 1.0 : 0.5
        var probs = Array(repeating: originProb, count: frames * frameStride)
        for t in 0 ..< frames {
            for y in 0 ..< height {
                for x in 0 ..< width {
                    let idx = (t * height + y) * width + x
                    var sumCos: Float = 0.0
                    var count = 0
                    if x > 0 {
                        sumCos += dotProduct(q, k, qIdx: idx, kIdx: idx - 1, dim: dim)
                        count += 1
                    }
                    if y > 0 {
                        sumCos += dotProduct(q, k, qIdx: idx, kIdx: idx - width, dim: dim)
                        count += 1
                    }
                    if includeTemporal && t > 0 {
                        sumCos += dotProduct(q, k, qIdx: idx, kIdx: idx - frameStride, dim: dim)
                        count += 1
                    }
                    if count > 0 {
                        let meanCos = sumCos / Float(count)
                        probs[idx] = clampProbability(0.5 * (1.0 - meanCos))
                    }
                }
            }
        }
        return probs
    }

    private static func temporalProbabilities(
        q: [Float],
        k: [Float],
        topology: HNetSpatialTopology,
        dim: Int,
        forceOriginBoundary: Bool
    ) -> [Float] {
        let frames = topology.frames
        let frameStride = topology.height * topology.width
        let originProb: Float = forceOriginBoundary ? 1.0 : 0.5
        var probs = Array(repeating: originProb, count: frames * frameStride)
        guard frames > 1 else { return probs }
        for t in 1 ..< frames {
            let base = t * frameStride
            for pos in 0 ..< frameStride {
                let idx = base + pos
                let cosT = dotProduct(q, k, qIdx: idx, kIdx: idx - frameStride, dim: dim)
                probs[idx] = clampProbability(0.5 * (1.0 - cosT))
            }
        }
        return probs
    }

    private static func rasterProbabilities(
        q: [Float],
        k: [Float],
        elementCount: Int,
        dim: Int,
        forceOriginBoundary: Bool
    ) -> [Float] {
        let originProb: Float = forceOriginBoundary ? 1.0 : 0.5
        var probs = Array(repeating: originProb, count: elementCount)
        guard elementCount > 1 else { return probs }
        for idx in 1 ..< elementCount {
            let cosVal = dotProduct(q, k, qIdx: idx, kIdx: idx - 1, dim: dim)
            probs[idx] = clampProbability(0.5 * (1.0 - cosVal))
        }
        return probs
    }

    private static func computeAxisLosses(
        q: [Float],
        k: [Float],
        combinedProbs: [Float],
        topology: HNetSpatialTopology,
        config: HNetSpatialConfig,
        forceOriginBoundary: Bool
    ) -> (spatial: Double, temporal: Double, total: Double) {
        let threshold = config.boundaryThreshold
        if topology.is3D && topology.frames > 1 {
            if config.axisOrder == .separable {
                let spatialProbs = separableProbabilities(
                    q: q, k: k, topology: topology, dim: config.dModel, includeTemporal: false, forceOriginBoundary: forceOriginBoundary
                )
                let temporalProbs = temporalProbabilities(
                    q: q, k: k, topology: topology, dim: config.dModel, forceOriginBoundary: forceOriginBoundary
                )
                let sLoss = ratioLossForProbs(spatialProbs, threshold: threshold, targetRatio: config.targetSpatialRatio)
                let tLoss = ratioLossForProbs(temporalProbs, threshold: threshold, targetRatio: config.targetTemporalRatio)
                return (sLoss, tLoss, 0.5 * (sLoss + tLoss))
            }
            let rLoss = ratioLossForProbs(combinedProbs, threshold: threshold, targetRatio: config.targetSpatialRatio * config.targetTemporalRatio)
            return (rLoss, 0.0, rLoss)
        }
        let sLoss = ratioLossForProbs(combinedProbs, threshold: threshold, targetRatio: config.targetSpatialRatio)
        return (sLoss, 0.0, sLoss)
    }

    private static func ratioLossForProbs(_ probs: [Float], threshold: Float, targetRatio: Double) -> Double {
        guard !probs.isEmpty else { return 0.0 }
        let f = meanBoundaryFraction(probs.map { $0 >= threshold })
        let g = probs.reduce(0.0) { $0 + Double($1) } / Double(probs.count)
        return ratioLoss(boundaryFraction: f, meanProbability: g, targetRatio: targetRatio)
    }

    private static func meanBoundaryFraction(_ mask: [Bool]) -> Double {
        guard !mask.isEmpty else { return 0.0 }
        var hits = 0
        for item in mask where item { hits += 1 }
        return Double(hits) / Double(mask.count)
    }

    private static func dotProduct(_ q: [Float], _ k: [Float], qIdx: Int, kIdx: Int, dim: Int) -> Float {
        let qBase = qIdx * dim
        let kBase = kIdx * dim
        var acc: Float = 0.0
        for d in 0 ..< dim { acc += q[qBase + d] * k[kBase + d] }
        return acc
    }

    private static func clampProbability(_ value: Float) -> Float {
        value.isFinite ? Swift.max(0.0, Swift.min(1.0, value)) : 1.0
    }
}
