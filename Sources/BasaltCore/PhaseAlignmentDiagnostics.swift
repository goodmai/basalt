import Foundation

public struct PhaseBandDiagnostic: Sendable, Codable, Equatable {
    public var bandIndex: Int
    public var frequency: Double
    public var periodTokens: Double
    public var coherence: Double
    public var boundaryPhaseRad: Double
    public var isWeakSpot: Bool

    public init(
        bandIndex: Int,
        frequency: Double,
        periodTokens: Double,
        coherence: Double,
        boundaryPhaseRad: Double,
        isWeakSpot: Bool
    ) {
        self.bandIndex = bandIndex
        self.frequency = frequency
        self.periodTokens = periodTokens
        self.coherence = coherence
        self.boundaryPhaseRad = boundaryPhaseRad
        self.isWeakSpot = isWeakSpot
    }
}

public struct PhaseAlignmentSummary: Sendable, Codable, Equatable {
    public var meanCoherence: Double
    public var minCoherence: Double
    public var alignedMeanCoherence: Double
    public var weakSpotBandCount: Int

    public init(
        meanCoherence: Double,
        minCoherence: Double,
        alignedMeanCoherence: Double,
        weakSpotBandCount: Int
    ) {
        self.meanCoherence = meanCoherence
        self.minCoherence = minCoherence
        self.alignedMeanCoherence = alignedMeanCoherence
        self.weakSpotBandCount = weakSpotBandCount
    }
}

public struct PhaseAlignmentConfig: Sendable, Codable, Equatable {
    public var ropeHeadDim: Int
    public var ropeTheta: Double
    public var chunkSize: Int
    public var boundaryOffset: Int
    public var weakSpotThreshold: Double
    public var searchRadius: Int

    public init(
        ropeHeadDim: Int,
        ropeTheta: Double = 10_000.0,
        chunkSize: Int,
        boundaryOffset: Int = 0,
        weakSpotThreshold: Double = 0.5,
        searchRadius: Int = 8
    ) {
        self.ropeHeadDim = max(2, ropeHeadDim - (ropeHeadDim % 2))
        self.ropeTheta = max(1.0001, ropeTheta)
        self.chunkSize = max(1, chunkSize)
        self.boundaryOffset = max(0, boundaryOffset)
        self.weakSpotThreshold = min(max(weakSpotThreshold, 0.0), 1.0)
        self.searchRadius = max(0, searchRadius)
    }
}

public struct PhaseAlignmentDiagnostics: Sendable, Codable, Equatable {
    public var config: PhaseAlignmentConfig
    public var recommendedChunkSize: Int
    public var summary: PhaseAlignmentSummary
    public var bands: [PhaseBandDiagnostic]
    public var source: String

    public var ropeHeadDim: Int { config.ropeHeadDim }
    public var ropeTheta: Double { config.ropeTheta }
    public var chunkSize: Int { config.chunkSize }
    public var boundaryOffset: Int { config.boundaryOffset }
    public var meanCoherence: Double { summary.meanCoherence }
    public var minCoherence: Double { summary.minCoherence }
    public var alignedMeanCoherence: Double { summary.alignedMeanCoherence }
    public var weakSpotBandCount: Int { summary.weakSpotBandCount }

    public init(
        config: PhaseAlignmentConfig,
        recommendedChunkSize: Int,
        summary: PhaseAlignmentSummary,
        bands: [PhaseBandDiagnostic],
        source: String
    ) {
        self.config = config
        self.recommendedChunkSize = recommendedChunkSize
        self.summary = summary
        self.bands = bands
        self.source = source
    }
}

public struct PhaseAlignmentState: Sendable, Codable, Equatable {
    public var totalTokens: Int
    public var chunkSize: Int
    public var compressedChunks: Int
    public var boundaryOffsets: [Int]
    public var worstCoherenceSeen: Double

    public init(
        totalTokens: Int = 0,
        chunkSize: Int = 16,
        compressedChunks: Int = 0,
        boundaryOffsets: [Int] = [],
        worstCoherenceSeen: Double = 1.0
    ) {
        self.totalTokens = max(0, totalTokens)
        self.chunkSize = max(1, chunkSize)
        self.compressedChunks = max(0, compressedChunks)
        self.boundaryOffsets = boundaryOffsets
        self.worstCoherenceSeen = min(max(worstCoherenceSeen, 0.0), 1.0)
    }
}

public enum PhaseAlignmentEvent: Sendable, Equatable {
    case appendTokens(count: Int, coherence: Double)
    case trimTokens(count: Int)
    case realignChunkSize(Int)
}

public enum PhaseAwareKVAnalyzer: Sendable {
    public static func frequencies(ropeHeadDim: Int, ropeTheta: Double = 10_000.0) -> [Double] {
        let evenDim = max(0, ropeHeadDim - (ropeHeadDim % 2))
        let pairCount = evenDim / 2
        guard pairCount > 0 else { return [] }
        let safeBase = max(1.0001, ropeTheta)
        return (0 ..< pairCount).map { band in
            pow(safeBase, -2.0 * Double(band) / Double(evenDim))
        }
    }

    public static func dirichletCoherence(frequency: Double, chunkSize: Int) -> Double {
        let c = max(1, chunkSize)
        if c == 1 { return 1.0 }
        let halfTheta = frequency * 0.5
        let denom = Double(c) * sin(halfTheta)
        if abs(denom) < 1e-12 { return 1.0 }
        return min(max(abs(sin(Double(c) * halfTheta) / denom), 0.0), 1.0)
    }

    public static func analyze(
        _ config: PhaseAlignmentConfig,
        bandWeights: [Double]? = nil,
        source: String = "chunked_kv"
    ) -> PhaseAlignmentDiagnostics {
        let freqs = frequencies(ropeHeadDim: config.ropeHeadDim, ropeTheta: config.ropeTheta)
        let weights = normalizedWeights(count: freqs.count, weights: bandWeights)
        let (bands, weightedSum, minCoh, weakCount) = evaluateBands(
            freqs: freqs, weights: weights, config: config)
        let recommended = selectAlignedChunkSize(
            nominal: config.chunkSize,
            ropeHeadDim: config.ropeHeadDim,
            ropeTheta: config.ropeTheta,
            searchRadius: config.searchRadius,
            bandWeights: bandWeights)
        let alignedMean = weightedCoherence(freqs: freqs, weights: weights, chunkSize: recommended)
        let summary = PhaseAlignmentSummary(
            meanCoherence: weightedSum,
            minCoherence: freqs.isEmpty ? 1.0 : minCoh,
            alignedMeanCoherence: alignedMean,
            weakSpotBandCount: weakCount)
        return PhaseAlignmentDiagnostics(
            config: config,
            recommendedChunkSize: recommended,
            summary: summary,
            bands: bands,
            source: source)
    }

    public static func selectAlignedChunkSize(
        nominal: Int,
        ropeHeadDim: Int,
        ropeTheta: Double = 10_000.0,
        searchRadius: Int = 8,
        bandWeights: [Double]? = nil
    ) -> Int {
        let safeNominal = max(1, nominal)
        let freqs = frequencies(ropeHeadDim: ropeHeadDim, ropeTheta: ropeTheta)
        guard !freqs.isEmpty, searchRadius > 0 else { return safeNominal }
        let weights = normalizedWeights(count: freqs.count, weights: bandWeights)
        let low = max(2, safeNominal - searchRadius)
        let high = safeNominal + searchRadius
        var bestChunk = safeNominal
        var bestScore = candidateObjective(
            freqs: freqs, weights: weights, chunkSize: safeNominal, nominal: safeNominal)
        guard low <= high else { return bestChunk }
        for candidate in low ... high {
            let score = candidateObjective(
                freqs: freqs, weights: weights, chunkSize: candidate, nominal: safeNominal)
            let isBetter = score > bestScore + 1e-9
            let isCloserTie = abs(score - bestScore) <= 1e-9 && abs(candidate - safeNominal) < abs(bestChunk - safeNominal)
            if isBetter || isCloserTie {
                bestScore = score
                bestChunk = candidate
            }
        }
        return bestChunk
    }

    public static func alignedMigrationStep(
        for zones: KVZones,
        ropeHeadDim: Int,
        ropeTheta: Double = 10_000.0,
        searchRadius: Int = 8
    ) -> KVZones {
        let aligned = selectAlignedChunkSize(
            nominal: zones.migrationStep,
            ropeHeadDim: ropeHeadDim,
            ropeTheta: ropeTheta,
            searchRadius: searchRadius)
        var updated = KVZones(
            sinkTokens: zones.sinkTokens,
            windowTokens: zones.windowTokens,
            migrationStep: aligned,
            evictedMiddleFraction: zones.evictedMiddleFraction)
        if zones.middleStaysFullPrecision {
            updated = updated.keepingMiddleFullPrecision()
        }
        return updated
    }

    public static func reduce(
        _ state: PhaseAlignmentState,
        event: PhaseAlignmentEvent
    ) -> PhaseAlignmentState {
        var next = state
        switch event {
        case .appendTokens(let count, let coherence):
            next.totalTokens += max(0, count)
            next.worstCoherenceSeen = min(next.worstCoherenceSeen, min(max(coherence, 0.0), 1.0))
            let expectedChunks = next.totalTokens / next.chunkSize
            while next.compressedChunks < expectedChunks {
                next.boundaryOffsets.append(next.compressedChunks * next.chunkSize)
                next.compressedChunks += 1
            }
        case .trimTokens(let count):
            next.totalTokens -= min(max(0, count), next.totalTokens)
            let keptChunks = next.totalTokens / next.chunkSize
            if keptChunks < next.compressedChunks {
                next.compressedChunks = keptChunks
                if next.boundaryOffsets.count > keptChunks {
                    next.boundaryOffsets.removeLast(next.boundaryOffsets.count - keptChunks)
                }
            }
        case .realignChunkSize(let newChunkSize):
            next.chunkSize = max(1, newChunkSize)
            next.compressedChunks = next.totalTokens / next.chunkSize
            next.boundaryOffsets = (0 ..< next.compressedChunks).map { $0 * next.chunkSize }
        }
        return next
    }
}

extension PhaseAwareKVAnalyzer {
    private static func evaluateBands(
        freqs: [Double],
        weights: [Double],
        config: PhaseAlignmentConfig
    ) -> ([PhaseBandDiagnostic], Double, Double, Int) {
        let twoPi = 2.0 * Double.pi
        var bands: [PhaseBandDiagnostic] = []
        bands.reserveCapacity(freqs.count)
        var weightedSum = 0.0
        var minCoherence = 1.0
        var weakCount = 0
        for (idx, freq) in freqs.enumerated() {
            let coh = dirichletCoherence(frequency: freq, chunkSize: config.chunkSize)
            let period = freq > 1e-15 ? (twoPi / freq) : Double.greatestFiniteMagnitude
            let phase = (Double(config.boundaryOffset) * freq).truncatingRemainder(dividingBy: twoPi)
            let isWeak = coh < config.weakSpotThreshold
            if isWeak { weakCount += 1 }
            weightedSum += coh * weights[idx]
            minCoherence = min(minCoherence, coh)
            bands.append(PhaseBandDiagnostic(
                bandIndex: idx,
                frequency: freq,
                periodTokens: period,
                coherence: coh,
                boundaryPhaseRad: phase,
                isWeakSpot: isWeak))
        }
        return (bands, weightedSum, minCoherence, weakCount)
    }

    private static func normalizedWeights(count: Int, weights: [Double]?) -> [Double] {
        guard count > 0 else { return [] }
        guard let weights, weights.count == count else {
            return Array(repeating: 1.0 / Double(count), count: count)
        }
        let clipped = weights.map { max(0.0, $0.isFinite ? $0 : 0.0) }
        let total = clipped.reduce(0.0, +)
        guard total > 1e-12 else {
            return Array(repeating: 1.0 / Double(count), count: count)
        }
        return clipped.map { $0 / total }
    }

    private static func weightedCoherence(freqs: [Double], weights: [Double], chunkSize: Int) -> Double {
        guard !freqs.isEmpty else { return 1.0 }
        var total = 0.0
        for idx in freqs.indices {
            total += dirichletCoherence(frequency: freqs[idx], chunkSize: chunkSize) * weights[idx]
        }
        return total
    }

    private static func candidateObjective(
        freqs: [Double],
        weights: [Double],
        chunkSize: Int,
        nominal: Int
    ) -> Double {
        var meanCoh = 0.0
        var minCoh = 1.0
        for idx in freqs.indices {
            let coh = dirichletCoherence(frequency: freqs[idx], chunkSize: chunkSize)
            meanCoh += coh * weights[idx]
            if weights[idx] > 1e-9 {
                minCoh = min(minCoh, coh)
            }
        }
        let driftPenalty = 0.002 * abs(Double(chunkSize - nominal)) / Double(max(1, nominal))
        return 0.65 * meanCoh + 0.35 * minCoh - driftPenalty
    }
}
