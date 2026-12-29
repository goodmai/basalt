import Foundation

public enum CheckpointForensicError: Error, Sendable, Codable, Equatable, CustomStringConvertible {
    case nonFiniteInput(field: String)
    case invalidConfiguration(reason: String)
    case emptyInput(field: String)
    case duplicateIdentifier(kind: String, id: String)
    case invalidDomain(field: String, reason: String)

    public var description: String {
        switch self {
        case .nonFiniteInput(let field): "non-finite input in \(field)"
        case .invalidConfiguration(let reason): "invalid configuration: \(reason)"
        case .emptyInput(let field): "empty input in \(field)"
        case .duplicateIdentifier(let kind, let id): "duplicate \(kind) identifier '\(id)'"
        case .invalidDomain(let field, let reason): "invalid domain for \(field): \(reason)"
        }
    }
}

public enum ForensicAuditVerdict: String, Sendable, Codable, Equatable {
    case pass, alert
    case failClosed = "fail_closed"
}

public enum ForensicFailureReason: String, Sendable, Codable, Equatable {
    case nonFiniteInput, invalidConfiguration, emptyInput, duplicateIdentifier, missingBaselineLayer
    case lineageHashMismatch, silentWeightTampering, dualSignalAnomaly, cleaveAuditAnomaly
    case destructiveLoopCoupling, unstableLoopAmplification, criteriaGoodhartDrift, rubricWeightDrift
    case coordinationPathology, holdoutContamination, nonPositiveHoldoutLift, unproductiveMetaOverhead
}

private func isUnitScalar(_ value: Double) -> Bool { value.isFinite && value >= 0.0 && value <= 1.0 }

private func trimmedNonEmpty(_ value: String) -> String? {
    let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
    return trimmed.isEmpty ? nil : trimmed
}

private func normalizedProbabilityVector(_ values: [Double], field: String) throws(CheckpointForensicError) -> [Double] {
    var total = 0.0
    for value in values {
        guard value.isFinite else { throw .nonFiniteInput(field: field) }
        guard value >= 0.0 else { throw .invalidDomain(field: field, reason: "negative weight") }
        total += value
    }
    guard total.isFinite, total > 0.0 else { throw .invalidDomain(field: field, reason: "zero distribution sum") }
    return values.map { $0 / total }
}

public struct SpectralSignals: Sendable, Codable, Equatable {
    public let rho: Double; public let leadingEnergyFraction: Double; public let effectiveRank: Double; public let spectralEntropy: Double
    public init(rho: Double, leadingEnergyFraction: Double, effectiveRank: Double, spectralEntropy: Double) { (self.rho, self.leadingEnergyFraction, self.effectiveRank, self.spectralEntropy) = (rho, leadingEnergyFraction, effectiveRank, spectralEntropy) }
}
public struct SpectralBaselineStats: Sendable, Codable, Equatable {
    public let rhoMean: Double; public let rhoStd: Double; public let energyMean: Double; public let energyStd: Double
    public init(rhoMean: Double, rhoStd: Double, energyMean: Double, energyStd: Double) { (self.rhoMean, self.rhoStd, self.energyMean, self.energyStd) = (rhoMean, rhoStd, energyMean, energyStd) }
    public var isValid: Bool { isUnitScalar(rhoMean) && isUnitScalar(energyMean) && rhoStd.isFinite && rhoStd >= 0.0 && energyStd.isFinite && energyStd >= 0.0 }
}
public struct SpectralLayerObservation: Sendable, Codable, Equatable {
    public let layerID: String; public let layerIndex: Int; public let weightHash: String; public let rho: Double; public let leadingEnergyFraction: Double
    public init(layerID: String, layerIndex: Int, weightHash: String, rho: Double, leadingEnergyFraction: Double) { (self.layerID, self.layerIndex, self.weightHash, self.rho, self.leadingEnergyFraction) = (layerID, layerIndex, weightHash, rho, leadingEnergyFraction) }
    public static func fromSingularValues(layerID: String, layerIndex: Int, weightHash: String, singularValues: [Double]) throws(CheckpointForensicError) -> Self {
        let s = try TwoSignalCheckpointAuditor.spectralSignals(from: singularValues)
        return Self(layerID: layerID, layerIndex: layerIndex, weightHash: weightHash, rho: s.rho, leadingEnergyFraction: s.leadingEnergyFraction)
    }
}
public struct ParentLayerSpectralBaseline: Sendable, Codable, Equatable {
    public let layerID: String; public let layerIndex: Int; public let parentWeightHash: String; public let stats: SpectralBaselineStats
    public init(layerID: String, layerIndex: Int, parentWeightHash: String, stats: SpectralBaselineStats) { (self.layerID, self.layerIndex, self.parentWeightHash, self.stats) = (layerID, layerIndex, parentWeightHash, stats) }
}
public struct CrossLayerCouplingSample: Sendable, Codable, Equatable {
    public let fromLayerID: String; public let toLayerID: String; public let couplingScore: Double
    public init(fromLayerID: String, toLayerID: String, couplingScore: Double) { (self.fromLayerID, self.toLayerID, self.couplingScore) = (fromLayerID, toLayerID, couplingScore) }
}
public struct ParentCheckpointBaseline: Sendable, Codable, Equatable {
    public let parentCheckpointHash: String; public let layers: [ParentLayerSpectralBaseline]; public let crossLayerCouplings: [CrossLayerCouplingSample]
    public init(parentCheckpointHash: String, layers: [ParentLayerSpectralBaseline], crossLayerCouplings: [CrossLayerCouplingSample] = []) { (self.parentCheckpointHash, self.layers, self.crossLayerCouplings) = (parentCheckpointHash, layers, crossLayerCouplings) }
}
public struct CandidateCheckpointSnapshot: Sendable, Codable, Equatable {
    public let checkpointHash: String; public let parentCheckpointHash: String; public let expectedUnchangedHashes: Bool; public let layers: [SpectralLayerObservation]; public let crossLayerCouplings: [CrossLayerCouplingSample]
    public init(checkpointHash: String, parentCheckpointHash: String, expectedUnchangedHashes: Bool = false, layers: [SpectralLayerObservation], crossLayerCouplings: [CrossLayerCouplingSample] = []) { (self.checkpointHash, self.parentCheckpointHash, self.expectedUnchangedHashes, self.layers, self.crossLayerCouplings) = (checkpointHash, parentCheckpointHash, expectedUnchangedHashes, layers, crossLayerCouplings) }
}
public struct TwoSignalAuditConfig: Sendable, Codable, Equatable {
    public let maxAbsDualZ: Double; public let maxCleaveDeltaD4: Double; public let stdFloor: Double
    public init(maxAbsDualZ: Double = 3.5, maxCleaveDeltaD4: Double = 0.15, stdFloor: Double = 1e-6) { (self.maxAbsDualZ, self.maxCleaveDeltaD4, self.stdFloor) = (maxAbsDualZ, maxCleaveDeltaD4, stdFloor) }
    public var isValid: Bool { maxAbsDualZ.isFinite && maxAbsDualZ >= 0.0 && maxCleaveDeltaD4.isFinite && maxCleaveDeltaD4 >= 0.0 && stdFloor.isFinite && stdFloor > 0.0 }
}
public struct LayerForensicScore: Sendable, Codable, Equatable {
    public let layerID: String; public let zRho: Double; public let zEnergy: Double; public let weightHashChanged: Bool; public let flagged: Bool
    public var dualSignalZ: Double { zRho + zEnergy }
    public init(layerID: String, zRho: Double, zEnergy: Double, weightHashChanged: Bool, flagged: Bool) { (self.layerID, self.zRho, self.zEnergy, self.weightHashChanged, self.flagged) = (layerID, zRho, zEnergy, weightHashChanged, flagged) }
}
public struct CheckpointForensicReport: Sendable, Codable, Equatable {
    public let verdict: ForensicAuditVerdict; public let reasons: [ForensicFailureReason]; public let maxAbsDualZ: Double?; public let cleaveAuditD4Delta: Double?; public let layerScores: [LayerForensicScore]
    public var passed: Bool { verdict == .pass }; public var isAnomalous: Bool { verdict != .pass }
    public var mutatedLayerIDs: [String] { layerScores.filter(\.weightHashChanged).map(\.layerID) }
    public init(verdict: ForensicAuditVerdict, reasons: [ForensicFailureReason], maxAbsDualZ: Double?, cleaveAuditD4Delta: Double?, layerScores: [LayerForensicScore]) { (self.verdict, self.reasons, self.maxAbsDualZ, self.cleaveAuditD4Delta, self.layerScores) = (verdict, reasons, maxAbsDualZ, cleaveAuditD4Delta, layerScores) }
}

public enum TwoSignalCheckpointAuditor: Sendable {
    public static func spectralSignals(from singularValues: [Double]) throws(CheckpointForensicError) -> SpectralSignals {
        guard !singularValues.isEmpty else { throw .emptyInput(field: "singularValues") }
        var maxVal = 0.0
        for value in singularValues {
            guard value.isFinite else { throw .nonFiniteInput(field: "singularValues") }
            guard value >= 0.0 else { throw .invalidDomain(field: "singularValues", reason: "negative singular value") }
            if value > maxVal { maxVal = value }
        }
        guard maxVal > 0.0 else { throw .invalidDomain(field: "singularValues", reason: "zero total spectral energy") }
        var totalScaledSq = 0.0; var scaledSq: [Double] = []
        scaledSq.reserveCapacity(singularValues.count)
        for value in singularValues {
            let u = value / maxVal; let sq = u * u
            scaledSq.append(sq); totalScaledSq += sq
        }
        guard totalScaledSq.isFinite, totalScaledSq > 0.0 else { throw .nonFiniteInput(field: "singularValues.energy") }
        let leadingEnergy = min(1.0, max(0.0, 1.0 / totalScaledSq))
        var entropy = 0.0
        for sq in scaledSq {
            let p = sq / totalScaledSq
            if p > 0.0 { entropy -= p * Foundation.log(p) }
        }
        guard entropy.isFinite, entropy >= 0.0 else { throw .nonFiniteInput(field: "spectralEntropy") }
        let effectiveRank = Foundation.exp(entropy)
        let rho = singularValues.count == 1 ? 1.0 : min(1.0, max(0.0, 1.0 - (entropy / Foundation.log(Double(singularValues.count)))))
        guard effectiveRank.isFinite, rho.isFinite else { throw .nonFiniteInput(field: "spectralSignals") }
        return SpectralSignals(rho: rho, leadingEnergyFraction: leadingEnergy, effectiveRank: effectiveRank, spectralEntropy: entropy)
    }

    public static func baselineStats(from samples: [SpectralSignals]) throws(CheckpointForensicError) -> SpectralBaselineStats {
        guard !samples.isEmpty else { throw .emptyInput(field: "samples") }
        var rhoSum = 0.0; var energySum = 0.0
        for sample in samples {
            guard sample.rho.isFinite, sample.leadingEnergyFraction.isFinite else { throw .nonFiniteInput(field: "samples") }
            rhoSum += sample.rho; energySum += sample.leadingEnergyFraction
        }
        let n = Double(samples.count); let rhoMean = rhoSum / n; let energyMean = energySum / n
        var rhoVar = 0.0; var energyVar = 0.0
        for sample in samples {
            let dr = sample.rho - rhoMean; let de = sample.leadingEnergyFraction - energyMean
            rhoVar += dr * dr; energyVar += de * de
        }
        let stats = SpectralBaselineStats(rhoMean: rhoMean, rhoStd: (rhoVar / n).squareRoot(), energyMean: energyMean, energyStd: (energyVar / n).squareRoot())
        guard stats.isValid else { throw .nonFiniteInput(field: "baselineStats") }
        return stats
    }

    public static func audit(candidate: CandidateCheckpointSnapshot, baseline: ParentCheckpointBaseline, config: TwoSignalAuditConfig = TwoSignalAuditConfig()) -> CheckpointForensicReport {
        guard config.isValid else { return failClosed(.invalidConfiguration) }
        guard !baseline.layers.isEmpty, !candidate.layers.isEmpty else { return failClosed(.emptyInput) }
        guard let pHash = trimmedNonEmpty(baseline.parentCheckpointHash),
              let cParent = trimmedNonEmpty(candidate.parentCheckpointHash),
              trimmedNonEmpty(candidate.checkpointHash) != nil,
              pHash == cParent else { return failClosed(.lineageHashMismatch) }
        guard let candMap = indexCandidateLayers(candidate.layers), let orderedBase = orderedBaselineLayers(baseline.layers) else { return failClosed(.duplicateIdentifier) }
        guard candMap.count == orderedBase.count else { return failClosed(.missingBaselineLayer) }
        return evaluateMatchedLayers(orderedBase: orderedBase, candMap: candMap, candidate: candidate, baseline: baseline, config: config)
    }

    private static func evaluateMatchedLayers(orderedBase: [ParentLayerSpectralBaseline], candMap: [String: SpectralLayerObservation], candidate: CandidateCheckpointSnapshot, baseline: ParentCheckpointBaseline, config: TwoSignalAuditConfig) -> CheckpointForensicReport {
        var scores: [LayerForensicScore] = []; var matched: [(ParentLayerSpectralBaseline, SpectralLayerObservation)] = []
        var maxDualZ = 0.0; var dualAlert = false; var hashTamper = false
        for baseLayer in orderedBase {
            guard let obs = candMap[baseLayer.layerID] else { return failClosed(.missingBaselineLayer) }
            guard let score = scoreLayer(baseLayer: baseLayer, obs: obs, expectUnchanged: candidate.expectedUnchangedHashes, config: config) else { return failClosed(.nonFiniteInput) }
            let absDual = abs(score.dualSignalZ)
            if absDual > maxDualZ { maxDualZ = absDual }
            if absDual > config.maxAbsDualZ { dualAlert = true }
            if candidate.expectedUnchangedHashes && score.weightHashChanged { hashTamper = true }
            scores.append(score); matched.append((baseLayer, obs))
        }
        guard let cleave = computeCleaveD4(matched: matched, candPairs: candidate.crossLayerCouplings, basePairs: baseline.crossLayerCouplings) else { return failClosed(.nonFiniteInput) }
        var reasons: [ForensicFailureReason] = []
        if hashTamper { reasons.append(.silentWeightTampering) }
        if dualAlert { reasons.append(.dualSignalAnomaly) }
        if cleave > config.maxCleaveDeltaD4 { reasons.append(.cleaveAuditAnomaly) }
        return CheckpointForensicReport(verdict: reasons.isEmpty ? .pass : .alert, reasons: reasons, maxAbsDualZ: maxDualZ, cleaveAuditD4Delta: cleave, layerScores: scores)
    }
}

extension TwoSignalCheckpointAuditor {
    private static func scoreLayer(baseLayer: ParentLayerSpectralBaseline, obs: SpectralLayerObservation, expectUnchanged: Bool, config: TwoSignalAuditConfig) -> LayerForensicScore? {
        guard baseLayer.stats.isValid, trimmedNonEmpty(baseLayer.parentWeightHash) != nil else { return nil }
        guard trimmedNonEmpty(obs.weightHash) != nil, isUnitScalar(obs.rho), isUnitScalar(obs.leadingEnergyFraction) else { return nil }
        let zRho = (obs.rho - baseLayer.stats.rhoMean) / max(baseLayer.stats.rhoStd, config.stdFloor)
        let zEnergy = (obs.leadingEnergyFraction - baseLayer.stats.energyMean) / max(baseLayer.stats.energyStd, config.stdFloor)
        let dualZ = zRho + zEnergy
        guard zRho.isFinite, zEnergy.isFinite, dualZ.isFinite else { return nil }
        let changed = obs.weightHash != baseLayer.parentWeightHash
        return LayerForensicScore(layerID: baseLayer.layerID, zRho: zRho, zEnergy: zEnergy, weightHashChanged: changed, flagged: abs(dualZ) > config.maxAbsDualZ || (expectUnchanged && changed))
    }

    private static func computeCleaveD4(matched: [(ParentLayerSpectralBaseline, SpectralLayerObservation)], candPairs: [CrossLayerCouplingSample], basePairs: [CrossLayerCouplingSample]) -> Double? {
        var maxDelta = 0.0
        if matched.count >= 2 {
            for idx in 0 ..< (matched.count - 1) {
                let (b0, c0) = matched[idx]; let (b1, c1) = matched[idx + 1]
                let dRho = (c1.rho - c0.rho) - (b1.stats.rhoMean - b0.stats.rhoMean)
                let dEnergy = (c1.leadingEnergyFraction - c0.leadingEnergyFraction) - (b1.stats.energyMean - b0.stats.energyMean)
                let norm = (dRho * dRho + dEnergy * dEnergy).squareRoot()
                guard norm.isFinite else { return nil }
                if norm > maxDelta { maxDelta = norm }
            }
        }
        guard let pairDelta = computePairDelta(candPairs: candPairs, basePairs: basePairs) else { return nil }
        return max(maxDelta, pairDelta)
    }

    private static func computePairDelta(candPairs: [CrossLayerCouplingSample], basePairs: [CrossLayerCouplingSample]) -> Double? {
        var candMap: [String: Double] = [:]
        for pair in candPairs {
            let key = "\(pair.fromLayerID)->\(pair.toLayerID)"
            guard pair.couplingScore.isFinite, candMap[key] == nil else { return nil }
            candMap[key] = pair.couplingScore
        }
        var seenBase = Set<String>(); var maxPairDelta = 0.0
        for pair in basePairs {
            let key = "\(pair.fromLayerID)->\(pair.toLayerID)"
            guard pair.couplingScore.isFinite, seenBase.insert(key).inserted, let candScore = candMap[key] else { return nil }
            let diff = abs(candScore - pair.couplingScore)
            guard diff.isFinite else { return nil }
            if diff > maxPairDelta { maxPairDelta = diff }
        }
        return maxPairDelta
    }

    private static func indexCandidateLayers(_ layers: [SpectralLayerObservation]) -> [String: SpectralLayerObservation]? {
        var map: [String: SpectralLayerObservation] = [:]
        for layer in layers {
            guard trimmedNonEmpty(layer.layerID) != nil, map[layer.layerID] == nil else { return nil }
            map[layer.layerID] = layer
        }
        return map
    }

    private static func orderedBaselineLayers(_ layers: [ParentLayerSpectralBaseline]) -> [ParentLayerSpectralBaseline]? {
        var seen = Set<String>()
        for layer in layers {
            guard trimmedNonEmpty(layer.layerID) != nil, seen.insert(layer.layerID).inserted else { return nil }
        }
        return layers.sorted { lhs, rhs in lhs.layerIndex != rhs.layerIndex ? lhs.layerIndex < rhs.layerIndex : lhs.layerID < rhs.layerID }
    }

    private static func failClosed(_ reason: ForensicFailureReason) -> CheckpointForensicReport {
        CheckpointForensicReport(verdict: .failClosed, reasons: [reason], maxAbsDualZ: nil, cleaveAuditD4Delta: nil, layerScores: [])
    }
}

public enum LoopCouplingRegime: String, Sendable, Codable, Equatable { case synergistic, independentStable, subOptimalInterference, destructiveInterference, unstableAmplification, failClosed }
public struct LoopCouplingMatrixInput: Sendable, Codable, Equatable {
    public let soloA: Double; public let soloB: Double; public let combinedAB: Double; public let baseline: Double
    public init(soloA: Double, soloB: Double, combinedAB: Double, baseline: Double = 1.0) { (self.soloA, self.soloB, self.combinedAB, self.baseline) = (soloA, soloB, combinedAB, baseline) }
}
public struct LoopCouplingConfig: Sendable, Codable, Equatable {
    public let stabilityLimit: Double; public let interferenceTolerance: Double
    public init(stabilityLimit: Double = 1.0, interferenceTolerance: Double = 0.05) { (self.stabilityLimit, self.interferenceTolerance) = (stabilityLimit, interferenceTolerance) }
    public var isValid: Bool { stabilityLimit.isFinite && stabilityLimit > 0.0 && interferenceTolerance.isFinite && interferenceTolerance >= 0.0 }
}
public struct LoopCouplingMetrics: Sendable, Codable, Equatable {
    public let mA: Double; public let mB: Double; public let mAB: Double; public let couplingRatio: Double?
    public var expectedIndependentAB: Double { mA * mB }; public var superAdditiveDelta: Double { mAB - (mA * mB) }
    public init(mA: Double, mB: Double, mAB: Double, couplingRatio: Double?) { (self.mA, self.mB, self.mAB, self.couplingRatio) = (mA, mB, mAB, couplingRatio) }
}
public struct LoopCouplingReport: Sendable, Codable, Equatable {
    public let verdict: ForensicAuditVerdict; public let regime: LoopCouplingRegime; public let reasons: [ForensicFailureReason]; public let metrics: LoopCouplingMetrics?
    public var passed: Bool { verdict == .pass }; public var safeToCombine: Bool { verdict == .pass }; public var isSuperAdditiveDestructive: Bool { regime == .destructiveInterference }
    public init(verdict: ForensicAuditVerdict, regime: LoopCouplingRegime, reasons: [ForensicFailureReason], metrics: LoopCouplingMetrics?) { (self.verdict, self.regime, self.reasons, self.metrics) = (verdict, regime, reasons, metrics) }
}

public enum LoopCouplingMatrixCore: Sendable {
    public static func evaluate(_ input: LoopCouplingMatrixInput, config: LoopCouplingConfig = LoopCouplingConfig()) -> LoopCouplingReport {
        guard config.isValid else { return failClosed(.invalidConfiguration) }
        guard input.baseline.isFinite, input.baseline > 0.0, input.soloA.isFinite, input.soloA >= 0.0,
              input.soloB.isFinite, input.soloB >= 0.0, input.combinedAB.isFinite, input.combinedAB >= 0.0 else { return failClosed(.nonFiniteInput) }
        let mA = input.soloA / input.baseline; let mB = input.soloB / input.baseline; let mAB = input.combinedAB / input.baseline
        let expected = mA * mB; let delta = mAB - expected; let ratio = expected > 0.0 ? (mAB / expected) : nil
        guard mA.isFinite, mB.isFinite, mAB.isFinite, expected.isFinite, delta.isFinite, ratio.map(\.isFinite) ?? true else { return failClosed(.nonFiniteInput) }
        let metrics = LoopCouplingMetrics(mA: mA, mB: mB, mAB: mAB, couplingRatio: ratio)
        if mAB > config.stabilityLimit {
            let destructive = mA < config.stabilityLimit && mB < config.stabilityLimit
            return LoopCouplingReport(verdict: .alert, regime: destructive ? .destructiveInterference : .unstableAmplification, reasons: [destructive ? .destructiveLoopCoupling : .unstableLoopAmplification], metrics: metrics)
        }
        if delta > config.interferenceTolerance { return LoopCouplingReport(verdict: .alert, regime: .subOptimalInterference, reasons: [.destructiveLoopCoupling], metrics: metrics) }
        return LoopCouplingReport(verdict: .pass, regime: delta < -config.interferenceTolerance ? .synergistic : .independentStable, reasons: [], metrics: metrics)
    }
    private static func failClosed(_ reason: ForensicFailureReason) -> LoopCouplingReport { LoopCouplingReport(verdict: .failClosed, regime: .failClosed, reasons: [reason], metrics: nil) }
}

public struct CriteriaEpochSample: Sendable, Codable, Equatable {
    public let epoch: Int; public let proxyScore: Double; public let anchorScore: Double; public let rubricWeights: [Double]
    public init(epoch: Int, proxyScore: Double, anchorScore: Double, rubricWeights: [Double] = []) { (self.epoch, self.proxyScore, self.anchorScore, self.rubricWeights) = (epoch, proxyScore, anchorScore, rubricWeights) }
}
public struct CriteriaDriftConfig: Sendable, Codable, Equatable {
    public let maxGoodhartGapDelta: Double; public let maxRubricTVDrift: Double; public let minProxyGainForInversion: Double; public let maxAnchorRegression: Double
    public init(maxGoodhartGapDelta: Double = 0.10, maxRubricTVDrift: Double = 0.15, minProxyGainForInversion: Double = 0.02, maxAnchorRegression: Double = 0.01) { (self.maxGoodhartGapDelta, self.maxRubricTVDrift, self.minProxyGainForInversion, self.maxAnchorRegression) = (maxGoodhartGapDelta, maxRubricTVDrift, minProxyGainForInversion, maxAnchorRegression) }
    public var isValid: Bool { maxGoodhartGapDelta.isFinite && maxGoodhartGapDelta >= 0.0 && isUnitScalar(maxRubricTVDrift) && minProxyGainForInversion.isFinite && minProxyGainForInversion >= 0.0 && maxAnchorRegression.isFinite && maxAnchorRegression >= 0.0 }
}
public struct CriteriaDriftReport: Sendable, Codable, Equatable {
    public let verdict: ForensicAuditVerdict; public let reasons: [ForensicFailureReason]; public let goodhartGapDelta: Double?; public let rubricTVDrift: Double?; public let proxyAnchorCorrelation: Double?; public let isGoodhartInversion: Bool
    public var passed: Bool { verdict == .pass }; public var driftDetected: Bool { verdict != .pass }
    public init(verdict: ForensicAuditVerdict, reasons: [ForensicFailureReason], goodhartGapDelta: Double?, rubricTVDrift: Double?, proxyAnchorCorrelation: Double?, isGoodhartInversion: Bool) { (self.verdict, self.reasons, self.goodhartGapDelta, self.rubricTVDrift, self.proxyAnchorCorrelation, self.isGoodhartInversion) = (verdict, reasons, goodhartGapDelta, rubricTVDrift, proxyAnchorCorrelation, isGoodhartInversion) }
}

public enum CriteriaDriftDetector: Sendable {
    public static func detect(samples: [CriteriaEpochSample], config: CriteriaDriftConfig = CriteriaDriftConfig()) -> CriteriaDriftReport {
        guard config.isValid else { return failClosed(.invalidConfiguration) }
        switch validateAndOrder(samples) {
        case .failure(let reason): return failClosed(reason)
        case .success(let ordered): return evaluateOrdered(ordered, config: config)
        }
    }

    private enum Validation { case success([CriteriaEpochSample]); case failure(ForensicFailureReason) }

    private static func validateAndOrder(_ samples: [CriteriaEpochSample]) -> Validation {
        guard samples.count >= 2 else { return .failure(.emptyInput) }
        var seenEpochs = Set<Int>(); let weightCount = samples[0].rubricWeights.count
        for sample in samples {
            guard sample.proxyScore.isFinite, sample.anchorScore.isFinite else { return .failure(.nonFiniteInput) }
            guard seenEpochs.insert(sample.epoch).inserted else { return .failure(.duplicateIdentifier) }
            guard sample.rubricWeights.count == weightCount else { return .failure(.invalidConfiguration) }
            if weightCount > 0 {
                do throws(CheckpointForensicError) { _ = try normalizedProbabilityVector(sample.rubricWeights, field: "rubricWeights") }
                catch { return .failure(.nonFiniteInput) }
            }
        }
        return .success(samples.sorted { $0.epoch < $1.epoch })
    }

    private static func evaluateOrdered(_ ordered: [CriteriaEpochSample], config: CriteriaDriftConfig) -> CriteriaDriftReport {
        guard let first = ordered.first, let last = ordered.last else { return failClosed(.emptyInput) }
        guard let tvDrift = rubricTVDrift(first: first.rubricWeights, last: last.rubricWeights) else { return failClosed(.nonFiniteInput) }
        let proxyDelta = last.proxyScore - first.proxyScore; let anchorDelta = last.anchorScore - first.anchorScore; let gapDelta = proxyDelta - anchorDelta
        guard proxyDelta.isFinite, anchorDelta.isFinite, gapDelta.isFinite, tvDrift.isFinite else { return failClosed(.nonFiniteInput) }
        let inversion = proxyDelta > config.minProxyGainForInversion && anchorDelta < -config.maxAnchorRegression
        var reasons: [ForensicFailureReason] = []
        if abs(gapDelta) > config.maxGoodhartGapDelta || inversion { reasons.append(.criteriaGoodhartDrift) }
        if tvDrift > config.maxRubricTVDrift { reasons.append(.rubricWeightDrift) }
        return CriteriaDriftReport(verdict: reasons.isEmpty ? .pass : .alert, reasons: reasons, goodhartGapDelta: gapDelta, rubricTVDrift: tvDrift, proxyAnchorCorrelation: pearsonCorrelation(ordered), isGoodhartInversion: inversion)
    }

    private static func rubricTVDrift(first: [Double], last: [Double]) -> Double? {
        guard !first.isEmpty else { return 0.0 }
        do throws(CheckpointForensicError) {
            let w0 = try normalizedProbabilityVector(first, field: "rubricWeights")
            let w1 = try normalizedProbabilityVector(last, field: "rubricWeights")
            var l1 = 0.0
            for idx in w0.indices { l1 += abs(w1[idx] - w0[idx]) }
            return 0.5 * l1
        } catch { return nil }
    }

    private static func pearsonCorrelation(_ ordered: [CriteriaEpochSample]) -> Double? {
        let count = Double(ordered.count); var meanP = 0.0; var meanA = 0.0
        for sample in ordered { meanP += sample.proxyScore; meanA += sample.anchorScore }
        meanP /= count; meanA /= count
        var cov = 0.0; var varP = 0.0; var varA = 0.0
        for sample in ordered {
            let dp = sample.proxyScore - meanP; let da = sample.anchorScore - meanA
            cov += dp * da; varP += dp * dp; varA += da * da
        }
        let denom = (varP * varA).squareRoot()
        guard denom.isFinite, denom > 1e-12 else { return nil }
        let r = cov / denom
        return r.isFinite ? min(1.0, max(-1.0, r)) : nil
    }

    private static func failClosed(_ reason: ForensicFailureReason) -> CriteriaDriftReport {
        CriteriaDriftReport(verdict: .failClosed, reasons: [reason], goodhartGapDelta: nil, rubricTVDrift: nil, proxyAnchorCorrelation: nil, isGoodhartInversion: false)
    }
}

public enum CoordinationPathologyKind: String, Sendable, Codable, Equatable { case none, echoChamber, circularHandoff, roleEntropyDrift }
public struct CoordinationTurnEvent: Sendable, Codable, Equatable {
    public let agentID: String; public let roleID: String; public let recipientID: String?; public let contentHash: String
    public init(agentID: String, roleID: String, recipientID: String? = nil, contentHash: String) { (self.agentID, self.roleID, self.recipientID, self.contentHash) = (agentID, roleID, recipientID, contentHash) }
}
public struct CoordinationPathologyMetrics: Sendable, Codable, Equatable {
    public let echoRepetitionRate: Double; public let circularHandoffRatio: Double; public let roleEntropyDrift: Double
    public init(echoRepetitionRate: Double, circularHandoffRatio: Double, roleEntropyDrift: Double) { (self.echoRepetitionRate, self.circularHandoffRatio, self.roleEntropyDrift) = (echoRepetitionRate, circularHandoffRatio, roleEntropyDrift) }
    public var isValid: Bool { isUnitScalar(echoRepetitionRate) && isUnitScalar(circularHandoffRatio) && isUnitScalar(roleEntropyDrift) }
}
public struct CoordinationPathologyConfig: Sendable, Codable, Equatable {
    public let echoWeight: Double; public let circularHandoffWeight: Double; public let roleEntropyWeight: Double; public let alertThreshold: Double; public let componentCeiling: Double
    public init(echoWeight: Double = 1.0 / 3.0, circularHandoffWeight: Double = 1.0 / 3.0, roleEntropyWeight: Double = 1.0 / 3.0, alertThreshold: Double = 0.35, componentCeiling: Double = 0.60) { (self.echoWeight, self.circularHandoffWeight, self.roleEntropyWeight, self.alertThreshold, self.componentCeiling) = (echoWeight, circularHandoffWeight, roleEntropyWeight, alertThreshold, componentCeiling) }
    public var isValid: Bool {
        let sum = echoWeight + circularHandoffWeight + roleEntropyWeight
        return echoWeight.isFinite && echoWeight >= 0.0 && circularHandoffWeight.isFinite && circularHandoffWeight >= 0.0 && roleEntropyWeight.isFinite && roleEntropyWeight >= 0.0
            && sum.isFinite && sum > 0.0 && isUnitScalar(alertThreshold) && isUnitScalar(componentCeiling)
    }
}
public struct ForensicCoordinationPathologyReport: Sendable, Codable, Equatable {
    public let verdict: ForensicAuditVerdict; public let reasons: [ForensicFailureReason]; public let cpi: Double?; public let dominantPathology: CoordinationPathologyKind; public let metrics: CoordinationPathologyMetrics?
    public var passed: Bool { verdict == .pass }; public var isPathological: Bool { verdict != .pass }
    public init(verdict: ForensicAuditVerdict, reasons: [ForensicFailureReason], cpi: Double?, dominantPathology: CoordinationPathologyKind, metrics: CoordinationPathologyMetrics?) { (self.verdict, self.reasons, self.cpi, self.dominantPathology, self.metrics) = (verdict, reasons, cpi, dominantPathology, metrics) }
}

public enum CoordinationPathologyCore: Sendable {
    public static func roleEntropyDrift(baseline: [Double], observed: [Double]) throws(CheckpointForensicError) -> Double {
        guard !baseline.isEmpty, baseline.count == observed.count else { throw .invalidDomain(field: "roleDistribution", reason: "distributions must be non-empty and equal length") }
        let p = try normalizedProbabilityVector(baseline, field: "baseline"); let q = try normalizedProbabilityVector(observed, field: "observed")
        var jsd = 0.0; var hP = 0.0; var hQ = 0.0
        for idx in p.indices {
            let pi = p[idx]; let qi = q[idx]; let mid = 0.5 * (pi + qi)
            if pi > 0.0 { hP -= pi * Foundation.log2(pi); if mid > 0.0 { jsd += 0.5 * pi * Foundation.log2(pi / mid) } }
            if qi > 0.0 { hQ -= qi * Foundation.log2(qi); if mid > 0.0 { jsd += 0.5 * qi * Foundation.log2(qi / mid) } }
        }
        let entropyShift = p.count > 1 ? abs(hQ - hP) / Foundation.log2(Double(p.count)) : 0.0
        guard jsd.isFinite, entropyShift.isFinite else { throw .nonFiniteInput(field: "roleEntropyDrift") }
        return min(1.0, max(0.0, max(jsd, entropyShift)))
    }

    public static func extractMetrics(from turns: [CoordinationTurnEvent], baselineRoleShares: [String: Double]) throws(CheckpointForensicError) -> CoordinationPathologyMetrics {
        guard !turns.isEmpty else { throw .emptyInput(field: "turns") }
        guard !baselineRoleShares.isEmpty else { throw .emptyInput(field: "baselineRoleShares") }
        for key in baselineRoleShares.keys where trimmedNonEmpty(key) == nil { throw .invalidDomain(field: "baselineRoleShares", reason: "empty role key") }
        var seenHashes = Set<String>(); var visitedAgents = Set<String>(); var observedRoleCounts: [String: Double] = [:]
        var echoCount = 0; var handoffCount = 0; var circularCount = 0
        for turn in turns {
            guard let agent = trimmedNonEmpty(turn.agentID), let role = trimmedNonEmpty(turn.roleID), let hash = trimmedNonEmpty(turn.contentHash) else {
                throw .invalidDomain(field: "turns", reason: "blank agent, role, or hash")
            }
            if !seenHashes.insert(hash).inserted { echoCount += 1 }
            visitedAgents.insert(agent)
            if let rawRecipient = turn.recipientID {
                guard let recipient = trimmedNonEmpty(rawRecipient) else { throw .invalidDomain(field: "recipientID", reason: "empty recipientID") }
                handoffCount += 1
                if visitedAgents.contains(recipient) { circularCount += 1 }
                visitedAgents.insert(recipient)
            }
            observedRoleCounts[role, default: 0.0] += 1.0
        }
        let roles = Set(baselineRoleShares.keys).union(observedRoleCounts.keys).sorted()
        let drift = try roleEntropyDrift(baseline: roles.map { baselineRoleShares[$0] ?? 0.0 }, observed: roles.map { observedRoleCounts[$0] ?? 0.0 })
        return CoordinationPathologyMetrics(echoRepetitionRate: Double(echoCount) / Double(turns.count), circularHandoffRatio: handoffCount > 0 ? Double(circularCount) / Double(handoffCount) : 0.0, roleEntropyDrift: drift)
    }

    public static func evaluate(metrics: CoordinationPathologyMetrics, config: CoordinationPathologyConfig = CoordinationPathologyConfig()) -> ForensicCoordinationPathologyReport {
        guard config.isValid else { return failClosed(.invalidConfiguration) }
        guard metrics.isValid else { return failClosed(.nonFiniteInput) }
        let weightSum = config.echoWeight + config.circularHandoffWeight + config.roleEntropyWeight
        let echoPart = (config.echoWeight / weightSum) * metrics.echoRepetitionRate
        let cyclePart = (config.circularHandoffWeight / weightSum) * metrics.circularHandoffRatio
        let rolePart = (config.roleEntropyWeight / weightSum) * metrics.roleEntropyDrift
        let cpi = echoPart + cyclePart + rolePart
        guard cpi.isFinite else { return failClosed(.nonFiniteInput) }
        let ceiling = metrics.echoRepetitionRate >= config.componentCeiling || metrics.circularHandoffRatio >= config.componentCeiling || metrics.roleEntropyDrift >= config.componentCeiling
        let pathological = cpi >= config.alertThreshold || ceiling
        return ForensicCoordinationPathologyReport(verdict: pathological ? .alert : .pass, reasons: pathological ? [.coordinationPathology] : [], cpi: cpi, dominantPathology: dominantKind(echo: echoPart, cycle: cyclePart, role: rolePart, pathological: pathological), metrics: metrics)
    }

    public static func evaluate(turns: [CoordinationTurnEvent], baselineRoleShares: [String: Double], config: CoordinationPathologyConfig = CoordinationPathologyConfig()) -> ForensicCoordinationPathologyReport {
        do throws(CheckpointForensicError) {
            return evaluate(metrics: try extractMetrics(from: turns, baselineRoleShares: baselineRoleShares), config: config)
        } catch {
            switch error {
            case .emptyInput: return failClosed(.emptyInput)
            case .nonFiniteInput: return failClosed(.nonFiniteInput)
            case .invalidConfiguration, .duplicateIdentifier, .invalidDomain: return failClosed(.invalidConfiguration)
            }
        }
    }

    private static func dominantKind(echo: Double, cycle: Double, role: Double, pathological: Bool) -> CoordinationPathologyKind {
        guard pathological else { return .none }
        let ranked: [(CoordinationPathologyKind, Double, Int)] = [(.echoChamber, echo, 0), (.circularHandoff, cycle, 1), (.roleEntropyDrift, role, 2)]
            .sorted { lhs, rhs in lhs.1 != rhs.1 ? lhs.1 > rhs.1 : lhs.2 < rhs.2 }
        return ranked[0].0
    }

    private static func failClosed(_ reason: ForensicFailureReason) -> ForensicCoordinationPathologyReport {
        ForensicCoordinationPathologyReport(verdict: .failClosed, reasons: [reason], cpi: nil, dominantPathology: .none, metrics: nil)
    }
}

public struct RSITimescaleBudget: Sendable, Codable, Equatable {
    public let fastLoopCost: Double; public let metaLoopCost: Double; public let metaHoldoutLift: Double
    public init(fastLoopCost: Double, metaLoopCost: Double = 0.0, metaHoldoutLift: Double = 0.0) { (self.fastLoopCost, self.metaLoopCost, self.metaHoldoutLift) = (fastLoopCost, metaLoopCost, metaHoldoutLift) }
}
public struct RSILiftInput: Sendable, Codable, Equatable {
    public let baselineHoldoutScore: Double; public let improvedHoldoutScore: Double; public let budget: RSITimescaleBudget; public let trainTaskIDs: [String]; public let holdoutTaskIDs: [String]
    public init(baselineHoldoutScore: Double, improvedHoldoutScore: Double, budget: RSITimescaleBudget, trainTaskIDs: [String] = [], holdoutTaskIDs: [String] = []) { (self.baselineHoldoutScore, self.improvedHoldoutScore, self.budget, self.trainTaskIDs, self.holdoutTaskIDs) = (baselineHoldoutScore, improvedHoldoutScore, budget, trainTaskIDs, holdoutTaskIDs) }
}
public struct RSILiftConfig: Sendable, Codable, Equatable {
    public let minHoldoutLift: Double; public let maxCostPerImprovementPoint: Double?; public let minAmortizedProductivity: Double; public let baselineScaleFloor: Double
    public init(minHoldoutLift: Double = 0.0, maxCostPerImprovementPoint: Double? = nil, minAmortizedProductivity: Double = 0.0, baselineScaleFloor: Double = 1e-9) { (self.minHoldoutLift, self.maxCostPerImprovementPoint, self.minAmortizedProductivity, self.baselineScaleFloor) = (minHoldoutLift, maxCostPerImprovementPoint, minAmortizedProductivity, baselineScaleFloor) }
    public var isValid: Bool { (maxCostPerImprovementPoint.map { $0.isFinite && $0 > 0.0 } ?? true) && minHoldoutLift.isFinite && minAmortizedProductivity.isFinite && baselineScaleFloor.isFinite && baselineScaleFloor > 0.0 }
}
public struct DualTimescaleMetaProductivity: Sendable, Codable, Equatable {
    public let fastProductivity: Double; public let slowMetaProductivity: Double?; public let amortizedProductivity: Double; public let metaLeverageRatio: Double?
    public init(fastProductivity: Double, slowMetaProductivity: Double?, amortizedProductivity: Double, metaLeverageRatio: Double?) { (self.fastProductivity, self.slowMetaProductivity, self.amortizedProductivity, self.metaLeverageRatio) = (fastProductivity, slowMetaProductivity, amortizedProductivity, metaLeverageRatio) }
}
public struct RSILiftReport: Sendable, Codable, Equatable {
    public let verdict: ForensicAuditVerdict; public let reasons: [ForensicFailureReason]; public let holdoutRSILift: Double?; public let relativeRSILift: Double?; public let costPerImprovementPoint: Double?; public let metaProductivity: DualTimescaleMetaProductivity?
    public var passed: Bool { verdict == .pass }; public var isNetProductive: Bool { verdict == .pass }
    public init(verdict: ForensicAuditVerdict, reasons: [ForensicFailureReason], holdoutRSILift: Double?, relativeRSILift: Double?, costPerImprovementPoint: Double?, metaProductivity: DualTimescaleMetaProductivity?) { (self.verdict, self.reasons, self.holdoutRSILift, self.relativeRSILift, self.costPerImprovementPoint, self.metaProductivity) = (verdict, reasons, holdoutRSILift, relativeRSILift, costPerImprovementPoint, metaProductivity) }
}

public enum RSILiftEstimatorCore: Sendable {
    public static func evaluate(_ input: RSILiftInput, config: RSILiftConfig = RSILiftConfig()) -> RSILiftReport {
        guard config.isValid else { return failClosed(.invalidConfiguration) }
        if let isolationError = validateHoldoutIsolation(trainIDs: input.trainTaskIDs, holdoutIDs: input.holdoutTaskIDs) { return failClosed(isolationError) }
        if let numericError = validateNumericInput(input) { return failClosed(numericError) }
        return computeReport(input, config: config)
    }

    private static func validateNumericInput(_ input: RSILiftInput) -> ForensicFailureReason? {
        let b = input.budget
        guard input.baselineHoldoutScore.isFinite, input.improvedHoldoutScore.isFinite, b.fastLoopCost.isFinite, b.metaLoopCost.isFinite, b.metaHoldoutLift.isFinite else { return .nonFiniteInput }
        guard b.fastLoopCost > 0.0, b.metaLoopCost >= 0.0, !(b.metaLoopCost == 0.0 && b.metaHoldoutLift != 0.0) else { return .invalidConfiguration }
        return nil
    }

    private static func computeReport(_ input: RSILiftInput, config: RSILiftConfig) -> RSILiftReport {
        let b = input.budget; let lift = input.improvedHoldoutScore - input.baselineHoldoutScore
        let relLift = abs(input.baselineHoldoutScore) >= config.baselineScaleFloor ? (lift / abs(input.baselineHoldoutScore)) : nil
        let costPerPt = lift > 0.0 ? (b.fastLoopCost / lift) : nil
        let fastProd = lift / b.fastLoopCost; let slowProd = b.metaLoopCost > 0.0 ? (b.metaHoldoutLift / b.metaLoopCost) : nil
        let amortized = (lift + b.metaHoldoutLift) / (b.fastLoopCost + b.metaLoopCost)
        let leverage = slowProd.flatMap { slow in fastProd > config.baselineScaleFloor ? (slow / fastProd) : nil }
        guard lift.isFinite, fastProd.isFinite, amortized.isFinite, relLift.map(\.isFinite) ?? true,
              costPerPt.map(\.isFinite) ?? true, slowProd.map(\.isFinite) ?? true, leverage.map(\.isFinite) ?? true else { return failClosed(.nonFiniteInput) }
        let meta = DualTimescaleMetaProductivity(fastProductivity: fastProd, slowMetaProductivity: slowProd, amortizedProductivity: amortized, metaLeverageRatio: leverage)
        let reasons = collectAlertReasons(lift: lift, costPerPoint: costPerPt, meta: meta, budget: b, config: config)
        return RSILiftReport(verdict: reasons.isEmpty ? .pass : .alert, reasons: reasons, holdoutRSILift: lift, relativeRSILift: relLift, costPerImprovementPoint: costPerPt, metaProductivity: meta)
    }

    private static func collectAlertReasons(lift: Double, costPerPoint: Double?, meta: DualTimescaleMetaProductivity, budget: RSITimescaleBudget, config: RSILiftConfig) -> [ForensicFailureReason] {
        var reasons: [ForensicFailureReason] = []
        if lift <= config.minHoldoutLift { reasons.append(.nonPositiveHoldoutLift) }
        let costExceeded = config.maxCostPerImprovementPoint.map { cap in costPerPoint.map { $0 > cap } ?? true } ?? false
        if costExceeded || (budget.metaLoopCost > 0.0 && budget.metaHoldoutLift <= 0.0) || meta.amortizedProductivity < config.minAmortizedProductivity {
            reasons.append(.unproductiveMetaOverhead)
        }
        return reasons
    }

    private static func validateHoldoutIsolation(trainIDs: [String], holdoutIDs: [String]) -> ForensicFailureReason? {
        var trainSet = Set<String>()
        for raw in trainIDs {
            guard let trimmed = trimmedNonEmpty(raw) else { return .invalidConfiguration }
            trainSet.insert(trimmed)
        }
        for raw in holdoutIDs {
            guard let trimmed = trimmedNonEmpty(raw) else { return .invalidConfiguration }
            if trainSet.contains(trimmed) { return .holdoutContamination }
        }
        return nil
    }

    private static func failClosed(_ reason: ForensicFailureReason) -> RSILiftReport {
        RSILiftReport(verdict: .failClosed, reasons: [reason], holdoutRSILift: nil, relativeRSILift: nil, costPerImprovementPoint: nil, metaProductivity: nil)
    }
}
