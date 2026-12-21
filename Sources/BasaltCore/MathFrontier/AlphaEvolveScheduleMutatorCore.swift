import Foundation

public struct PHOTONMultiMetricObservation: Sendable, Codable, Equatable {
    public let phase: Int
    public let valKL: Double
    public let valPPL: Double
    public let ceBoundary: Double
    public let passkey: Double
    public let distinct4: Double
    public let repeat3GramRate: Double

    public func validate() throws(MathFrontierCoreError) {
        guard phase >= 0 else { throw .invalidParameter("phase must be >= 0") }
        let values = [valKL, valPPL, ceBoundary, passkey, distinct4, repeat3GramRate]
        if values.contains(where: { !$0.isFinite }) { throw .nonFiniteValue("PHOTONMultiMetricObservation") }
        guard valKL >= 0, valPPL > 0, ceBoundary >= 0 else {
            throw .invalidParameter("valKL/ceBoundary must be >= 0 and valPPL > 0")
        }
        guard (0.0 ... 1.0).contains(passkey), (0.0 ... 1.0).contains(distinct4), (0.0 ... 1.0).contains(repeat3GramRate) else {
            throw .invalidParameter("passkey, distinct4, and repeat3GramRate must lie in 0...1")
        }
    }
}

public struct PHOTONLossScheduleCandidate: Sendable, Codable, Equatable {
    public static let simplexTolerance: Double = 1e-3
    public static let maxUnlikelihoodWeight: Double = 0.5
    public static let maxBoundaryWeight: Double = 2.0
    public static let learningRateRange: ClosedRange<Double> = 1e-6 ... 1e-2
    public static let defaultBaseline = PHOTONLossScheduleCandidate(
        srklWeight: 0.50, ceWeight: 0.30, jsdWeight: 0.20,
        unlikelihoodWeight: 0.05, boundary4Weight: 0.40, boundary16Weight: 0.35, learningRate: 2e-4
    )

    public let srklWeight: Double
    public let ceWeight: Double
    public let jsdWeight: Double
    public let unlikelihoodWeight: Double
    public let boundary4Weight: Double
    public let boundary16Weight: Double
    public let learningRate: Double

    public var simplexSum: Double { srklWeight + ceWeight + jsdWeight }

    public var isValid: Bool {
        do { try validate(); return true } catch { return false }
    }

    public func validate() throws(MathFrontierCoreError) {
        let values = [srklWeight, ceWeight, jsdWeight, unlikelihoodWeight, boundary4Weight, boundary16Weight, learningRate]
        if values.contains(where: { !$0.isFinite }) { throw .nonFiniteValue("PHOTONLossScheduleCandidate") }
        guard (0.0 ... 1.0).contains(srklWeight), (0.0 ... 1.0).contains(ceWeight), (0.0 ... 1.0).contains(jsdWeight) else {
            throw .invalidParameter("simplex weights must lie in 0...1")
        }
        guard abs(simplexSum - 1.0) <= Self.simplexTolerance else {
            throw .invalidParameter("srklWeight + ceWeight + jsdWeight must equal 1.0 within \(Self.simplexTolerance)")
        }
        guard (0.0 ... Self.maxUnlikelihoodWeight).contains(unlikelihoodWeight) else {
            throw .invalidParameter("unlikelihoodWeight must lie in 0...\(Self.maxUnlikelihoodWeight)")
        }
        guard (0.0 ... Self.maxBoundaryWeight).contains(boundary4Weight), (0.0 ... Self.maxBoundaryWeight).contains(boundary16Weight) else {
            throw .invalidParameter("boundary weights must lie in 0...\(Self.maxBoundaryWeight)")
        }
        guard Self.learningRateRange.contains(learningRate) else {
            throw .invalidParameter("learningRate must lie in \(Self.learningRateRange)")
        }
    }
}

public struct PHOTONParetoFitness: Sendable, Codable, Equatable {
    public let qualityObjective, recallObjective, diversityObjective, scalarScore: Double

    public init(qualityObjective: Double, recallObjective: Double, diversityObjective: Double, scalarScore: Double) {
        self.qualityObjective = qualityObjective; self.recallObjective = recallObjective
        self.diversityObjective = diversityObjective; self.scalarScore = scalarScore
    }

    public func dominates(_ other: PHOTONParetoFitness) -> Bool {
        let allAtLeast = qualityObjective >= other.qualityObjective
            && recallObjective >= other.recallObjective
            && diversityObjective >= other.diversityObjective
        let anyGreater = qualityObjective > other.qualityObjective
            || recallObjective > other.recallObjective
            || diversityObjective > other.diversityObjective
        return allAtLeast && anyGreater
    }
}

public struct PHOTONScoredSchedule: Sendable, Codable, Equatable {
    public let candidate: PHOTONLossScheduleCandidate
    public let fitness: PHOTONParetoFitness

    public init(candidate: PHOTONLossScheduleCandidate, fitness: PHOTONParetoFitness) {
        self.candidate = candidate; self.fitness = fitness
    }
}

public struct PHOTONScheduleEvolutionConfig: Sendable, Codable, Equatable {
    public let generations, populationSize, eliteCount: Int
    public let mutationScale: Double
    public let seed: UInt64

    public init(generations: Int = 6, populationSize: Int = 12, eliteCount: Int = 4, mutationScale: Double = 0.08, seed: UInt64 = 42) {
        self.generations = generations; self.populationSize = populationSize; self.eliteCount = eliteCount
        self.mutationScale = mutationScale; self.seed = seed
    }

    public func validate() throws(MathFrontierCoreError) {
        guard generations >= 1, populationSize >= 1, eliteCount >= 1 else {
            throw .invalidParameter("generations, populationSize, and eliteCount must be >= 1")
        }
        guard mutationScale.isFinite, mutationScale > 0, mutationScale <= 1.0 else {
            throw .invalidParameter("mutationScale must lie in (0, 1]")
        }
    }
}

public struct PHOTONScheduleEvolutionResult: Sendable, Codable, Equatable {
    public let best: PHOTONScoredSchedule
    public let elites: [PHOTONScoredSchedule]
    public let antiRepetitionTriggered: Bool
    public let generationBestScores: [Double]

    public init(best: PHOTONScoredSchedule, elites: [PHOTONScoredSchedule], antiRepetitionTriggered: Bool, generationBestScores: [Double]) {
        self.best = best; self.elites = elites
        self.antiRepetitionTriggered = antiRepetitionTriggered; self.generationBestScores = generationBestScores
    }
}

public enum PHOTONScheduleMutator {
    public static let antiRepetitionThreshold: Double = 0.55

    public static func evaluateObservation(_ observation: PHOTONMultiMetricObservation) throws(MathFrontierCoreError) -> PHOTONParetoFitness {
        try observation.validate()
        let quality = 1.0 / (1.0 + observation.valKL) + 0.5 / (1.0 + log(max(1.0, observation.valPPL)))
        let recall = observation.passkey - 0.30 * observation.ceBoundary
        let excessRepeat = max(0.0, observation.repeat3GramRate - antiRepetitionThreshold)
        let diversity = observation.distinct4 - 1.25 * observation.repeat3GramRate - 2.0 * excessRepeat
        let scalar = 0.35 * quality + 0.35 * recall + 0.30 * diversity
        return PHOTONParetoFitness(qualityObjective: quality, recallObjective: recall, diversityObjective: diversity, scalarScore: scalar)
    }

    public static func evaluate(
        candidate: PHOTONLossScheduleCandidate,
        observation: PHOTONMultiMetricObservation
    ) throws(MathFrontierCoreError) -> PHOTONParetoFitness {
        try candidate.validate()
        let base = try evaluateObservation(observation)
        let highRepeat = max(0.0, observation.repeat3GramRate - antiRepetitionThreshold) / (1.0 - antiRepetitionThreshold)
        let lrDelta = abs(log10(candidate.learningRate) - (-3.7))
        let quality = base.qualityObjective + 0.12 * candidate.ceWeight + 0.10 * candidate.jsdWeight
            - 0.08 * lrDelta - 0.25 * highRepeat * candidate.srklWeight
        let boundaryMean = min(1.0, 0.5 * (candidate.boundary4Weight + candidate.boundary16Weight))
        let recall = base.recallObjective + 0.18 * min(1.0, observation.ceBoundary) * boundaryMean
            - 0.04 * abs(candidate.boundary4Weight - candidate.boundary16Weight)
        let diversity = base.diversityObjective
            + highRepeat * (0.55 * (candidate.ceWeight + candidate.jsdWeight) + 0.40 * candidate.unlikelihoodWeight - 0.80 * candidate.srklWeight)
            + 0.08 * candidate.jsdWeight + 0.06 * candidate.unlikelihoodWeight
        let scalar = 0.35 * quality + 0.35 * recall + 0.30 * diversity
        return PHOTONParetoFitness(qualityObjective: quality, recallObjective: recall, diversityObjective: diversity, scalarScore: scalar)
    }

    public static func applyAntiRepetitionDamping(
        to candidate: PHOTONLossScheduleCandidate,
        observation: PHOTONMultiMetricObservation
    ) throws(MathFrontierCoreError) -> PHOTONLossScheduleCandidate {
        try candidate.validate()
        try observation.validate()
        guard observation.repeat3GramRate > antiRepetitionThreshold else { return candidate }
        let excess = min(1.0, (observation.repeat3GramRate - antiRepetitionThreshold) / (1.0 - antiRepetitionThreshold))
        let dampedSRKL = candidate.srklWeight * (1.0 - 0.55 * excess)
        let released = candidate.srklWeight - dampedSRKL
        let (srkl, ce, jsd) = normalizeSimplex(
            srkl: dampedSRKL, ce: candidate.ceWeight + 0.60 * released, jsd: candidate.jsdWeight + 0.40 * released
        )
        let ul = clamp(candidate.unlikelihoodWeight + 0.15 * excess, in: 0.0 ... PHOTONLossScheduleCandidate.maxUnlikelihoodWeight)
        let lr = clamp(candidate.learningRate * (1.0 - 0.20 * excess), in: PHOTONLossScheduleCandidate.learningRateRange)
        return PHOTONLossScheduleCandidate(
            srklWeight: srkl, ceWeight: ce, jsdWeight: jsd, unlikelihoodWeight: ul,
            boundary4Weight: candidate.boundary4Weight, boundary16Weight: candidate.boundary16Weight, learningRate: lr
        )
    }

    public static func paretoFrontier(_ entries: [PHOTONScoredSchedule]) -> [PHOTONScoredSchedule] {
        var frontier: [PHOTONScoredSchedule] = []
        for idx in entries.indices {
            let item = entries[idx]
            var dominated = false
            for other in entries.indices where other != idx {
                if entries[other].fitness.dominates(item.fitness) { dominated = true; break }
            }
            if !dominated { frontier.append(item) }
        }
        return frontier.sorted(by: compareScoredSchedules)
    }

    public static func selectElites(_ entries: [PHOTONScoredSchedule], topK: Int) -> [PHOTONScoredSchedule] {
        guard topK > 0, !entries.isEmpty else { return [] }
        var remaining = entries
        var selected: [PHOTONScoredSchedule] = []
        selected.reserveCapacity(min(topK, entries.count))
        while selected.count < topK, !remaining.isEmpty {
            let front = paretoFrontier(remaining)
            for item in front {
                selected.append(item)
                if selected.count == topK { return selected }
            }
            remaining = remaining.filter { !front.contains($0) }
        }
        return selected
    }

    public static func evolve(
        initial: [PHOTONLossScheduleCandidate],
        observation: PHOTONMultiMetricObservation,
        config: PHOTONScheduleEvolutionConfig = .init()
    ) throws(MathFrontierCoreError) -> PHOTONScheduleEvolutionResult {
        guard !initial.isEmpty else { throw .emptyInput("initial schedules") }
        try observation.validate()
        try config.validate()
        let highRepeat = observation.repeat3GramRate > antiRepetitionThreshold
        var rng = SplitMix64(seed: config.seed)
        var elites: [PHOTONScoredSchedule] = []
        var maxDampedSRKL = 0.0
        for seedCandidate in initial {
            let prepared = highRepeat ? try applyAntiRepetitionDamping(to: seedCandidate, observation: observation) : seedCandidate
            maxDampedSRKL = max(maxDampedSRKL, prepared.srklWeight)
            elites.append(PHOTONScoredSchedule(candidate: prepared, fitness: try evaluate(candidate: prepared, observation: observation)))
        }
        let srklCap: Double? = highRepeat ? maxDampedSRKL : nil
        elites = selectElites(elites, topK: config.eliteCount)
        var scores: [Double] = []
        scores.reserveCapacity(config.generations)
        for _ in 0 ..< config.generations {
            var pool = elites
            for _ in 0 ..< config.populationSize {
                let parent = elites[Int(rng.next() % UInt64(elites.count))].candidate
                let child = mutateCandidate(parent, scale: config.mutationScale, srklCeiling: srklCap, rng: &rng)
                pool.append(PHOTONScoredSchedule(candidate: child, fitness: try evaluate(candidate: child, observation: observation)))
            }
            elites = selectElites(pool, topK: config.eliteCount)
            scores.append(elites[0].fitness.scalarScore)
        }
        return PHOTONScheduleEvolutionResult(best: elites[0], elites: elites, antiRepetitionTriggered: highRepeat, generationBestScores: scores)
    }
}

extension PHOTONScheduleMutator {
    private static func mutateCandidate(
        _ parent: PHOTONLossScheduleCandidate,
        scale: Double,
        srklCeiling: Double?,
        rng: inout SplitMix64
    ) -> PHOTONLossScheduleCandidate {
        let rawSRKL = max(0.0, parent.srklWeight + uniformSigned(&rng) * scale)
        let rawCE = max(0.0, parent.ceWeight + uniformSigned(&rng) * scale)
        let rawJSD = max(0.0, parent.jsdWeight + uniformSigned(&rng) * scale)
        let (srkl, ce, jsd) = normalizeSimplexCapped(srkl: rawSRKL, ce: rawCE, jsd: rawJSD, srklCeiling: srklCeiling)
        let ul = clamp(parent.unlikelihoodWeight + uniformSigned(&rng) * scale * 0.5, in: 0.0 ... PHOTONLossScheduleCandidate.maxUnlikelihoodWeight)
        let b4 = clamp(parent.boundary4Weight + uniformSigned(&rng) * scale * 2.0, in: 0.0 ... PHOTONLossScheduleCandidate.maxBoundaryWeight)
        let b16 = clamp(parent.boundary16Weight + uniformSigned(&rng) * scale * 2.0, in: 0.0 ... PHOTONLossScheduleCandidate.maxBoundaryWeight)
        let lr = clamp(parent.learningRate * exp(uniformSigned(&rng) * scale * 2.0), in: PHOTONLossScheduleCandidate.learningRateRange)
        return PHOTONLossScheduleCandidate(
            srklWeight: srkl, ceWeight: ce, jsdWeight: jsd, unlikelihoodWeight: ul,
            boundary4Weight: b4, boundary16Weight: b16, learningRate: lr
        )
    }

    private static func normalizeSimplex(srkl: Double, ce: Double, jsd: Double) -> (Double, Double, Double) {
        let s = max(0.0, srkl), c = max(0.0, ce), j = max(0.0, jsd)
        let total = s + c + j
        guard total > 1e-12 else { return (0.0, 0.6, 0.4) }
        return (s / total, c / total, j / total)
    }

    private static func normalizeSimplexCapped(srkl: Double, ce: Double, jsd: Double, srklCeiling: Double?) -> (Double, Double, Double) {
        guard let ceiling = srklCeiling else { return normalizeSimplex(srkl: srkl, ce: ce, jsd: jsd) }
        let s = clamp(srkl, in: 0.0 ... clamp(ceiling, in: 0.0 ... 1.0))
        let rem = max(0.0, 1.0 - s)
        let c = max(0.0, ce), j = max(0.0, jsd)
        let cj = c + j
        guard cj > 1e-12 else { return (s, 0.6 * rem, 0.4 * rem) }
        return (s, (c / cj) * rem, (j / cj) * rem)
    }

    private static func compareScoredSchedules(_ lhs: PHOTONScoredSchedule, _ rhs: PHOTONScoredSchedule) -> Bool {
        if lhs.fitness.scalarScore != rhs.fitness.scalarScore { return lhs.fitness.scalarScore > rhs.fitness.scalarScore }
        if lhs.candidate.srklWeight != rhs.candidate.srklWeight { return lhs.candidate.srklWeight < rhs.candidate.srklWeight }
        if lhs.candidate.ceWeight != rhs.candidate.ceWeight { return lhs.candidate.ceWeight > rhs.candidate.ceWeight }
        return lhs.candidate.learningRate < rhs.candidate.learningRate
    }
}

public struct MetalTileScheduleCandidate: Sendable, Codable, Equatable {
    public static let maxThreadgroupBytes: Int = 32_768
    public static let simdWidth: Int = 32

    public let blockM: Int
    public let blockN: Int
    public let blockK: Int
    public let padBytes: Int
    public let vectorWidth: Int
    public let simdGroups: Int
    public let bytesPerElement: Int

    public var rowStrideABytes: Int { safeRowStride(cols: blockK, bytesPerElement: bytesPerElement, padBytes: padBytes) }
    public var rowStrideBBytes: Int { safeRowStride(cols: blockN, bytesPerElement: bytesPerElement, padBytes: padBytes) }

    public var threadgroupBytes: Int {
        guard blockM > 0, blockN > 0, blockK > 0, padBytes >= 0, bytesPerElement > 0 else { return 0 }
        let strideA = rowStrideABytes, strideB = rowStrideBBytes
        guard strideA < Int.max, strideB < Int.max else { return Int.max }
        let (bytesA, aOv) = blockM.multipliedReportingOverflow(by: strideA)
        let (bytesB, bOv) = blockK.multipliedReportingOverflow(by: strideB)
        let (total, tOv) = bytesA.addingReportingOverflow(bytesB)
        return (aOv || bOv || tOv) ? Int.max : total
    }

    public var isLegal: Bool {
        do { try validateLegality(); return true } catch { return false }
    }

    public func validateLegality() throws(MathFrontierCoreError) {
        guard isPowerOfTwoInRange(blockM, 8 ... 256), isPowerOfTwoInRange(blockN, 8 ... 256), isPowerOfTwoInRange(blockK, 8 ... 128) else {
            throw .invalidParameter("blockM/blockN must be powers of two in 8...256 and blockK in 8...128")
        }
        guard (0 ... 64).contains(padBytes), padBytes % 4 == 0 else {
            throw .invalidParameter("padBytes must be a 4-byte aligned multiple in 0...64")
        }
        guard isPowerOfTwoInRange(vectorWidth, 1 ... 8), isPowerOfTwoInRange(simdGroups, 1 ... 32) else {
            throw .invalidParameter("vectorWidth must be a power of two in 1...8 and simdGroups in 1...32")
        }
        guard bytesPerElement == 1 || bytesPerElement == 2 || bytesPerElement == 4 else {
            throw .invalidParameter("bytesPerElement must be 1, 2, or 4")
        }
        guard blockK % vectorWidth == 0, blockN % vectorWidth == 0 else {
            throw .invalidParameter("blockK and blockN must be divisible by vectorWidth")
        }
        guard blockM * blockN >= simdGroups * Self.simdWidth else {
            throw .invalidParameter("tile elements must cover active simdgroup lanes")
        }
        let tgBytes = threadgroupBytes
        guard tgBytes > 0, tgBytes <= Self.maxThreadgroupBytes else {
            throw .invalidParameter("threadgroupBytes \(tgBytes) exceeds Apple Silicon \(Self.maxThreadgroupBytes)-byte cap")
        }
    }
}

public struct MetalRooflineSpec: Sendable, Codable, Equatable {
    public static let appleSiliconDefault = MetalRooflineSpec(
        problemM: 2048, problemN: 2048, problemK: 2048, peakTFlops: 27.0, bandwidthGBps: 273.0
    )

    public let problemM, problemN, problemK: Int
    public let peakTFlops, bandwidthGBps: Double

    public init(problemM: Int, problemN: Int, problemK: Int, peakTFlops: Double, bandwidthGBps: Double) {
        self.problemM = problemM; self.problemN = problemN; self.problemK = problemK
        self.peakTFlops = peakTFlops; self.bandwidthGBps = bandwidthGBps
    }

    public func validate() throws(MathFrontierCoreError) {
        guard problemM > 0, problemN > 0, problemK > 0 else { throw .invalidParameter("problem dimensions must be > 0") }
        guard peakTFlops.isFinite, peakTFlops > 0, bandwidthGBps.isFinite, bandwidthGBps > 0 else {
            throw .invalidParameter("peakTFlops and bandwidthGBps must be finite and > 0")
        }
    }

    public func rooflineSeconds(bytesPerElement: Int) throws(MathFrontierCoreError) -> Double {
        try validate()
        guard bytesPerElement > 0 else { throw .invalidParameter("bytesPerElement must be > 0") }
        let m = Double(problemM), n = Double(problemN), k = Double(problemK)
        let tCompute = (2.0 * m * n * k) / (peakTFlops * 1e12)
        let tMemory = (Double(bytesPerElement) * (m * k + k * n + m * n)) / (bandwidthGBps * 1e9)
        return max(tCompute, tMemory)
    }
}

public struct MetalRooflineScore: Sendable, Codable, Equatable {
    public let threadgroupBytes: Int
    public let etaRoofline, bankConflictPenalty, compositeScore: Double
    public let isLegal: Bool

    public init(threadgroupBytes: Int, etaRoofline: Double, bankConflictPenalty: Double, compositeScore: Double, isLegal: Bool) {
        self.threadgroupBytes = threadgroupBytes; self.etaRoofline = etaRoofline
        self.bankConflictPenalty = bankConflictPenalty; self.compositeScore = compositeScore; self.isLegal = isLegal
    }
}

public struct MetalTileSearchConfig: Sendable, Codable, Equatable {
    public let generations, populationSize, eliteCount: Int
    public let seed: UInt64
    public let spec: MetalRooflineSpec

    public init(
        generations: Int = 10, populationSize: Int = 16, eliteCount: Int = 4,
        seed: UInt64 = 1337, spec: MetalRooflineSpec = .appleSiliconDefault
    ) {
        self.generations = generations; self.populationSize = populationSize; self.eliteCount = eliteCount
        self.seed = seed; self.spec = spec
    }

    public func validate() throws(MathFrontierCoreError) {
        guard generations >= 1, populationSize >= 1, eliteCount >= 1 else {
            throw .invalidParameter("generations, populationSize, and eliteCount must be >= 1")
        }
        try spec.validate()
    }
}

public struct MetalTileEvaluatedCandidate: Sendable, Codable, Equatable {
    public let candidate: MetalTileScheduleCandidate
    public let score: MetalRooflineScore

    public init(candidate: MetalTileScheduleCandidate, score: MetalRooflineScore) {
        self.candidate = candidate; self.score = score
    }
}

public struct MetalTileSearchResult: Sendable, Codable, Equatable {
    public let best: MetalTileEvaluatedCandidate
    public let elites: [MetalTileEvaluatedCandidate]
    public let generationBestScores: [Double]
    public let rejectedIllegalCount: Int

    public init(best: MetalTileEvaluatedCandidate, elites: [MetalTileEvaluatedCandidate], generationBestScores: [Double], rejectedIllegalCount: Int) {
        self.best = best; self.elites = elites
        self.generationBestScores = generationBestScores; self.rejectedIllegalCount = rejectedIllegalCount
    }
}

public enum AlphaEvolveMetalTileSearch {
    public static func bankConflictPenalty(for candidate: MetalTileScheduleCandidate) -> Double {
        let strideA = candidate.rowStrideABytes, strideB = candidate.rowStrideBBytes
        guard strideA > 0, strideA < Int.max, strideB > 0, strideB < Int.max else { return 1.0 }
        let waysA = Double(greatestCommonDivisor((strideA / 4) % 32, 32))
        let waysB = Double(greatestCommonDivisor((strideB / 4) % 32, 32))
        return 0.5 * ((waysA - 1.0) / 31.0 + (waysB - 1.0) / 31.0)
    }

    public static func evaluate(
        _ candidate: MetalTileScheduleCandidate,
        spec: MetalRooflineSpec = .appleSiliconDefault,
        measuredSeconds: Double? = nil
    ) throws(MathFrontierCoreError) -> MetalRooflineScore {
        try spec.validate()
        let tgBytes = candidate.threadgroupBytes
        guard candidate.isLegal else {
            return MetalRooflineScore(threadgroupBytes: tgBytes, etaRoofline: 0.0, bankConflictPenalty: 1.0, compositeScore: 0.0, isLegal: false)
        }
        let tRoofline = try spec.rooflineSeconds(bytesPerElement: candidate.bytesPerElement)
        let bankPenalty = bankConflictPenalty(for: candidate)
        let tMeasured: Double
        if let explicitSeconds = measuredSeconds {
            guard explicitSeconds.isFinite, explicitSeconds > 0 else {
                throw .invalidParameter("measuredSeconds must be finite and > 0")
            }
            tMeasured = explicitSeconds
        } else {
            tMeasured = modeledMeasuredSeconds(candidate: candidate, tRoofline: tRoofline, bankPenalty: bankPenalty, spec: spec)
        }
        let eta = clamp(tRoofline / tMeasured, in: 0.0 ... 1.0)
        return MetalRooflineScore(
            threadgroupBytes: tgBytes, etaRoofline: eta, bankConflictPenalty: bankPenalty,
            compositeScore: max(0.0, eta - 0.30 * bankPenalty), isLegal: true
        )
    }

    public static func search(
        initial: [MetalTileScheduleCandidate],
        config: MetalTileSearchConfig = .init()
    ) throws(MathFrontierCoreError) -> MetalTileSearchResult {
        guard !initial.isEmpty else { throw .emptyInput("initial tile candidates") }
        try config.validate()
        var rng = SplitMix64(seed: config.seed)
        var rejected = 0
        var legalPool: [MetalTileEvaluatedCandidate] = []
        for candidate in initial {
            let score = try evaluate(candidate, spec: config.spec)
            if score.isLegal { legalPool.append(MetalTileEvaluatedCandidate(candidate: candidate, score: score)) }
            else { rejected += 1 }
        }
        guard !legalPool.isEmpty else { throw .invalidParameter("no legal initial Metal tile candidates under 32768-byte cap") }
        var elites = Array(legalPool.sorted(by: compareEvaluatedTiles).prefix(config.eliteCount))
        var generationBestScores: [Double] = []
        generationBestScores.reserveCapacity(config.generations)
        for _ in 0 ..< config.generations {
            var pool = elites
            for _ in 0 ..< config.populationSize {
                let parent = elites[Int(rng.next() % UInt64(elites.count))].candidate
                let child = mutateTile(parent, rng: &rng)
                let score = try evaluate(child, spec: config.spec)
                if score.isLegal { pool.append(MetalTileEvaluatedCandidate(candidate: child, score: score)) }
                else { rejected += 1 }
            }
            elites = Array(deduplicated(pool).sorted(by: compareEvaluatedTiles).prefix(config.eliteCount))
            generationBestScores.append(elites[0].score.compositeScore)
        }
        return MetalTileSearchResult(best: elites[0], elites: elites, generationBestScores: generationBestScores, rejectedIllegalCount: rejected)
    }
}

extension AlphaEvolveMetalTileSearch {
    private static func modeledMeasuredSeconds(
        candidate: MetalTileScheduleCandidate,
        tRoofline: Double,
        bankPenalty: Double,
        spec: MetalRooflineSpec
    ) -> Double {
        let reuseOverhead = 1.0 + 18.0 / Double(candidate.blockM) + 18.0 / Double(candidate.blockN) + 8.0 / Double(candidate.blockK)
        let vectorEfficiency = 0.65 + 0.35 * (log2(Double(candidate.vectorWidth)) / 3.0)
        let residency = max(1, MetalTileScheduleCandidate.maxThreadgroupBytes / max(1, candidate.threadgroupBytes))
        let simdPenalty = 1.0 + 0.12 * abs(log2(Double(candidate.simdGroups)) - 2.5)
        let occupancyFactor = (residency >= 2 ? 1.0 : 1.18) * simdPenalty
        let bankFactor = 1.0 + 0.65 * bankPenalty
        let mPad = Double(((spec.problemM + candidate.blockM - 1) / candidate.blockM) * candidate.blockM) / Double(spec.problemM)
        let nPad = Double(((spec.problemN + candidate.blockN - 1) / candidate.blockN) * candidate.blockN) / Double(spec.problemN)
        let slowdown = max(1.0, (reuseOverhead / vectorEfficiency) * occupancyFactor * bankFactor * mPad * nPad)
        return tRoofline * slowdown
    }

    private static func mutateTile(_ parent: MetalTileScheduleCandidate, rng: inout SplitMix64) -> MetalTileScheduleCandidate {
        var blockM = parent.blockM, blockN = parent.blockN, blockK = parent.blockK
        var padBytes = parent.padBytes, vectorWidth = parent.vectorWidth, simdGroups = parent.simdGroups
        for _ in 0 ..< (1 + Int(rng.next() % 2)) {
            switch Int(rng.next() % 6) {
            case 0: blockM = stepPowerOfTwo(blockM, minVal: 8, maxVal: 256, rng: &rng)
            case 1: blockN = stepPowerOfTwo(blockN, minVal: 8, maxVal: 256, rng: &rng)
            case 2: blockK = stepPowerOfTwo(blockK, minVal: 8, maxVal: 128, rng: &rng)
            case 3: padBytes = [0, 4, 8, 12, 16, 20, 24, 32][Int(rng.next() % 8)]
            case 4: vectorWidth = stepPowerOfTwo(vectorWidth, minVal: 1, maxVal: 8, rng: &rng)
            default: simdGroups = stepPowerOfTwo(simdGroups, minVal: 1, maxVal: 32, rng: &rng)
            }
        }
        return MetalTileScheduleCandidate(
            blockM: blockM, blockN: blockN, blockK: blockK, padBytes: padBytes,
            vectorWidth: vectorWidth, simdGroups: simdGroups, bytesPerElement: parent.bytesPerElement
        )
    }

    private static func stepPowerOfTwo(_ value: Int, minVal: Int, maxVal: Int, rng: inout SplitMix64) -> Int {
        (rng.next() & 1) == 0 ? min(maxVal, value * 2) : max(minVal, value / 2)
    }

    private static func deduplicated(_ entries: [MetalTileEvaluatedCandidate]) -> [MetalTileEvaluatedCandidate] {
        var unique: [MetalTileEvaluatedCandidate] = []
        unique.reserveCapacity(entries.count)
        for item in entries where !unique.contains(where: { $0.candidate == item.candidate }) { unique.append(item) }
        return unique
    }

    private static func compareEvaluatedTiles(_ lhs: MetalTileEvaluatedCandidate, _ rhs: MetalTileEvaluatedCandidate) -> Bool {
        if lhs.score.compositeScore != rhs.score.compositeScore { return lhs.score.compositeScore > rhs.score.compositeScore }
        if lhs.score.etaRoofline != rhs.score.etaRoofline { return lhs.score.etaRoofline > rhs.score.etaRoofline }
        if lhs.score.threadgroupBytes != rhs.score.threadgroupBytes { return lhs.score.threadgroupBytes < rhs.score.threadgroupBytes }
        if lhs.candidate.blockM != rhs.candidate.blockM { return lhs.candidate.blockM < rhs.candidate.blockM }
        return lhs.candidate.padBytes < rhs.candidate.padBytes
    }
}

private func safeRowStride(cols: Int, bytesPerElement: Int, padBytes: Int) -> Int {
    guard cols > 0, bytesPerElement > 0, padBytes >= 0 else { return 0 }
    let (elemBytes, mulOv) = cols.multipliedReportingOverflow(by: bytesPerElement)
    let (stride, addOv) = elemBytes.addingReportingOverflow(padBytes)
    return (mulOv || addOv) ? Int.max : stride
}

private func isPowerOfTwoInRange(_ value: Int, _ range: ClosedRange<Int>) -> Bool {
    range.contains(value) && (value & (value - 1)) == 0
}

private func greatestCommonDivisor(_ a: Int, _ b: Int) -> Int {
    var x = abs(a), y = abs(b)
    while y != 0 {
        let r = x % y
        x = y
        y = r
    }
    return x
}

private func clamp(_ value: Double, in range: ClosedRange<Double>) -> Double {
    min(max(value, range.lowerBound), range.upperBound)
}

private func uniformSigned(_ rng: inout SplitMix64) -> Double {
    (Double(rng.next() >> 11) / Double(1 << 53)) * 2.0 - 1.0
}
