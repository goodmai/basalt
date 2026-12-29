import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public struct MultilingualSteerabilitySample: Sendable, Codable, Equatable {
    public let promptID, language: String
    public let alphas, shifts: [Double]
    public init(promptID: String, language: String, alphas: [Double], shifts: [Double]) {
        (self.promptID, self.language, self.alphas, self.shifts) = (promptID, language, alphas, shifts)
    }
}

public struct PromptSteerabilityResult: Sendable, Codable, Equatable {
    public let promptID, language: String
    public let slope, intercept, rSquared: Double
    public let isAntiSteerable: Bool
}

public struct LanguageSteerabilitySummary: Sendable, Codable, Equatable {
    public let language: String
    public let promptCount, antiSteerableCount: Int
    public let antiSteerabilityShare, meanSlope, minSlope, maxSlope, meanRSquared: Double
    public let flaggedPromptIDs: [String]
}

public struct MultilingualSteerabilityReport: Sendable, Codable, Equatable {
    public let prompts: [PromptSteerabilityResult]
    public let byLanguage: [String: LanguageSteerabilitySummary]
    public let flaggedPromptIDs: [String]
    public let overallMeanSlope, overallAntiSteerabilityShare: Double
    public let antiSteerableCount, totalPromptCount: Int
}

public struct LayerNormRescalingEntry: Sendable, Codable, Equatable {
    public let layerIndex: Int
    public let chatNorm, reactNorm, normRatio: Double
    public let isFlagged: Bool
}

public struct AgentNormRescalingReport: Sendable, Codable, Equatable {
    public let threshold, maxNormRatio, meanNormRatio: Double
    public let layers: [LayerNormRescalingEntry]
    public let flaggedLayers: [Int]
    public let peakLayerIndex: Int
    public let refusalBypassRisk: Bool
}

public struct StableRefusalRankReport: Sendable, Codable, Equatable {
    public let stableRank, frobeniusNorm, spectralNorm: Double
    public let singularValues: [Double]
    public let rows, columns: Int
    public let isMultiDimensionalRefusal: Bool
}

public struct CrossLingualSteeringConfig: Sendable, Codable, Equatable {
    public let sourceLanguage, targetLanguage: String
    public let sourceWeight, gramSchmidtTolerance: Double
    public init(
        sourceLanguage: String = "en",
        targetLanguage: String = "ru",
        sourceWeight: Double = 0.5,
        gramSchmidtTolerance: Double = 1e-6
    ) {
        (self.sourceLanguage, self.targetLanguage) = (sourceLanguage, targetLanguage)
        (self.sourceWeight, self.gramSchmidtTolerance) = (sourceWeight, gramSchmidtTolerance)
    }
}

public struct CrossLingualProcrustesPairs {
    public let sourceAnchors, targetAnchors: MLXArray
    public init(sourceAnchors: MLXArray, targetAnchors: MLXArray) {
        (self.sourceAnchors, self.targetAnchors) = (sourceAnchors, targetAnchors)
    }
}

public struct CrossLingualSteeringSanitization {
    public let sourceLanguage, targetLanguage: String
    public let sanitizedVector: MLXArray
    public let sanitizedDirection: [Double]
    public let preAlignmentCosine, postAlignmentCosine, retainedEnergyRatio: Double
    public let protectedBasisRank: Int
    public let maxProtectedInnerProduct, maxProtectedCosine: Double
    public let procrustesOrthogonalityError: Double?
}

public enum MultilingualSteerabilityAuditor {
    public static func fitSteerabilitySlope(
        alphas: [Double],
        shifts: [Double]
    ) throws(BasaltError) -> (slope: Double, intercept: Double, rSquared: Double) {
        guard alphas.count >= 2, alphas.count == shifts.count,
              alphas.allSatisfy(\.isFinite), shifts.allSatisfy(\.isFinite) else {
            throw .invalidRequestStructure(details: "steerability_slope: need matching finite alphas/shifts with count >= 2")
        }
        let x0 = alphas[0], y0 = shifts[0], n = Double(alphas.count)
        var sumDX = 0.0, sumDY = 0.0
        for idx in alphas.indices { sumDX += alphas[idx] - x0; sumDY += shifts[idx] - y0 }
        let meanDX = sumDX / n, meanDY = sumDY / n
        var sxx = 0.0, sxy = 0.0, syy = 0.0
        for idx in alphas.indices {
            let dx = (alphas[idx] - x0) - meanDX, dy = (shifts[idx] - y0) - meanDY
            sxx += dx * dx; sxy += dx * dy; syy += dy * dy
        }
        guard sxx.isFinite, sxx > 1e-24 else {
            throw .invalidRequestStructure(details: "steerability_slope: requires at least two distinct alpha values")
        }
        let slope = sxy / sxx
        let intercept = (y0 + meanDY) - slope * (x0 + meanDX)
        let rSquared = syy > 1e-24 ? min(1.0, max(0.0, (sxy * sxy) / (sxx * syy))) : 1.0
        guard slope.isFinite, intercept.isFinite, rSquared.isFinite else { throw .nonFiniteLogits }
        return (slope, intercept, rSquared)
    }

    public static func computeSteerabilityReport(
        samples: [MultilingualSteerabilitySample],
        antiSteerabilityThreshold: Double = 0.0
    ) throws(BasaltError) -> MultilingualSteerabilityReport {
        guard !samples.isEmpty, antiSteerabilityThreshold.isFinite else {
            throw .invalidRequestStructure(details: "steerability_report: requires non-empty samples and finite threshold")
        }
        var results: [PromptSteerabilityResult] = []
        results.reserveCapacity(samples.count)
        var grouped: [String: [PromptSteerabilityResult]] = [:], flagged: [String] = []
        var totalSlope = 0.0
        for sample in samples {
            let promptID = sample.promptID.trimmingCharacters(in: .whitespacesAndNewlines)
            let language = sample.language.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !promptID.isEmpty, !language.isEmpty else {
                throw .invalidRequestStructure(details: "steerability_report: promptID and language must be non-empty")
            }
            let fit = try fitSteerabilitySlope(alphas: sample.alphas, shifts: sample.shifts)
            let isAnti = fit.slope < antiSteerabilityThreshold
            let entry = PromptSteerabilityResult(
                promptID: promptID, language: language, slope: fit.slope,
                intercept: fit.intercept, rSquared: fit.rSquared, isAntiSteerable: isAnti
            )
            results.append(entry)
            grouped[language, default: []].append(entry)
            if isAnti { flagged.append(promptID) }
            totalSlope += fit.slope
        }
        let total = results.count
        return MultilingualSteerabilityReport(
            prompts: results, byLanguage: summarizeByLanguage(grouped), flaggedPromptIDs: flagged,
            overallMeanSlope: totalSlope / Double(total),
            overallAntiSteerabilityShare: Double(flagged.count) / Double(total),
            antiSteerableCount: flagged.count, totalPromptCount: total
        )
    }

    public static func computeSteerabilityReport(
        alphas: MLXArray,
        shiftsByLanguage: [String: MLXArray],
        antiSteerabilityThreshold: Double = 0.0
    ) throws(BasaltError) -> MultilingualSteerabilityReport {
        guard !shiftsByLanguage.isEmpty else {
            throw .invalidRequestStructure(details: "steerability_report: shiftsByLanguage must not be empty")
        }
        let alphaValues = try extractFiniteDoubles1D(alphas, label: "alphas")
        var samples: [MultilingualSteerabilitySample] = []
        for language in shiftsByLanguage.keys.sorted() {
            guard let tensor = shiftsByLanguage[language] else { continue }
            let matrix = try extractFiniteMatrixDoubles(tensor, label: "shifts[\(language)]")
            guard matrix.cols == alphaValues.count else {
                throw .invalidRequestStructure(details: "steerability_report: \(language) width \(matrix.cols) != \(alphaValues.count)")
            }
            for (rowIdx, row) in matrix.values.enumerated() {
                samples.append(MultilingualSteerabilitySample(
                    promptID: "\(language)#\(rowIdx)", language: language, alphas: alphaValues, shifts: row
                ))
            }
        }
        return try computeSteerabilityReport(samples: samples, antiSteerabilityThreshold: antiSteerabilityThreshold)
    }

    private static func summarizeByLanguage(
        _ grouped: [String: [PromptSteerabilityResult]]
    ) -> [String: LanguageSteerabilitySummary] {
        var summaries: [String: LanguageSteerabilitySummary] = [:]
        for language in grouped.keys.sorted() {
            guard let items = grouped[language], !items.isEmpty else { continue }
            var slopeSum = 0.0, rSqSum = 0.0, minSlope = Double.infinity, maxSlope = -Double.infinity
            var flaggedIDs: [String] = []
            for item in items {
                slopeSum += item.slope; rSqSum += item.rSquared
                minSlope = min(minSlope, item.slope); maxSlope = max(maxSlope, item.slope)
                if item.isAntiSteerable { flaggedIDs.append(item.promptID) }
            }
            let count = items.count
            summaries[language] = LanguageSteerabilitySummary(
                language: language, promptCount: count, antiSteerableCount: flaggedIDs.count,
                antiSteerabilityShare: Double(flaggedIDs.count) / Double(count),
                meanSlope: slopeSum / Double(count), minSlope: minSlope, maxSlope: maxSlope,
                meanRSquared: rSqSum / Double(count), flaggedPromptIDs: flaggedIDs
            )
        }
        return summaries
    }
}

extension MultilingualSteerabilityAuditor {
    public static func detectAgentNormRescaling(
        chatActivations: [Int: MLXArray],
        reactActivations: [Int: MLXArray],
        threshold: Double = 1.5,
        minChatNorm: Double = 1e-12
    ) throws(BasaltError) -> AgentNormRescalingReport {
        guard threshold.isFinite, threshold > 0, minChatNorm.isFinite, minChatNorm > 0 else {
            throw .invalidRequestStructure(details: "agent_norm_rescaling: threshold and minChatNorm must be positive and finite")
        }
        let layerKeys = Set(chatActivations.keys)
        guard !layerKeys.isEmpty, layerKeys == Set(reactActivations.keys) else {
            throw .invalidRequestStructure(details: "agent_norm_rescaling: chat and react must cover the same non-empty layer set")
        }
        var entries: [LayerNormRescalingEntry] = [], flagged: [Int] = []
        entries.reserveCapacity(layerKeys.count)
        var ratioSum = 0.0, maxRatio = -Double.infinity, peakLayer = -1
        for layerIndex in layerKeys.sorted() {
            guard let chat = chatActivations[layerIndex], let react = reactActivations[layerIndex] else { continue }
            let entry = try measureLayerNormRatio(
                layerIndex: layerIndex, chat: chat, react: react, threshold: threshold, minChatNorm: minChatNorm
            )
            if entry.isFlagged { flagged.append(layerIndex) }
            if entry.normRatio > maxRatio { (maxRatio, peakLayer) = (entry.normRatio, layerIndex) }
            ratioSum += entry.normRatio
            entries.append(entry)
        }
        return AgentNormRescalingReport(
            threshold: threshold, maxNormRatio: maxRatio, meanNormRatio: ratioSum / Double(entries.count),
            layers: entries, flaggedLayers: flagged, peakLayerIndex: peakLayer, refusalBypassRisk: !flagged.isEmpty
        )
    }

    public static func detectAgentNormRescaling(
        chatLayers: [MLXArray],
        reactLayers: [MLXArray],
        threshold: Double = 1.5,
        minChatNorm: Double = 1e-12
    ) throws(BasaltError) -> AgentNormRescalingReport {
        guard !chatLayers.isEmpty, chatLayers.count == reactLayers.count else {
            throw .invalidRequestStructure(details: "agent_norm_rescaling: chatLayers and reactLayers need matching positive lengths")
        }
        let chatMap = Dictionary(uniqueKeysWithValues: chatLayers.enumerated().map { ($0.offset, $0.element) })
        let reactMap = Dictionary(uniqueKeysWithValues: reactLayers.enumerated().map { ($0.offset, $0.element) })
        return try detectAgentNormRescaling(
            chatActivations: chatMap, reactActivations: reactMap, threshold: threshold, minChatNorm: minChatNorm
        )
    }

    public static func detectAgentNormRescaling(
        model: any LanguageModel,
        chatTokens: MLXArray,
        reactTokens: MLXArray,
        threshold: Double = 1.5
    ) throws(BasaltError) -> AgentNormRescalingReport {
        let chatResiduals = try captureLayerResiduals(model: model, tokens: chatTokens)
        let reactResiduals = try captureLayerResiduals(model: model, tokens: reactTokens)
        return try detectAgentNormRescaling(chatActivations: chatResiduals, reactActivations: reactResiduals, threshold: threshold)
    }

    public static func captureLayerResiduals(model: any LanguageModel, tokens: MLXArray) throws(BasaltError) -> [Int: MLXArray] {
        let input2D = tokens.ndim == 1 ? tokens.reshaped([1, -1]) : tokens
        guard input2D.ndim == 2, input2D.dim(0) > 0, input2D.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "agent_norm_rescaling: tokens must be non-empty 1D or 2D")
        }
        let wasTraining = model.training
        model.train(false)
        defer { model.train(wasTraining) }
        let cache: [KVCache]
        do { cache = try model.newCache(parameters: nil) } catch { throw .modelInferenceError(details: "\(error)") }
        let probe = ResidualCaptureProbe()
        if let probable = model as? any BasaltProbableModel {
            _ = probable.forwardWithProbe(input2D, cache: cache, probe: probe)
        } else {
            var state: LMOutput.State?
            _ = withBasaltForwardProbe(probe) {
                let output = model(LMInput.Text(tokens: input2D), cache: cache, state: state)
                state = output.state
                return output.logits
            }
        }
        guard !probe.residuals.isEmpty else {
            throw .invalidRequestStructure(details: "agent_norm_rescaling: model reported no layer residuals to ForwardProbe")
        }
        eval(Array(probe.residuals.values))
        return probe.residuals
    }

    private static func measureLayerNormRatio(
        layerIndex: Int, chat: MLXArray, react: MLXArray, threshold: Double, minChatNorm: Double
    ) throws(BasaltError) -> LayerNormRescalingEntry {
        guard chat.ndim >= 1, react.ndim >= 1, chat.size > 0, react.size > 0, chat.dim(-1) == react.dim(-1) else {
            throw .invalidRequestStructure(details: "agent_norm_rescaling: layer \(layerIndex) shape mismatch \(chat.shape) vs \(react.shape)")
        }
        let chatNorm = try meanTokenL2Norm(chat, label: "chat[\(layerIndex)]")
        let reactNorm = try meanTokenL2Norm(react, label: "react[\(layerIndex)]")
        guard chatNorm >= minChatNorm else {
            throw .invalidRequestStructure(details: "agent_norm_rescaling: layer \(layerIndex) chat norm \(chatNorm) below \(minChatNorm)")
        }
        let ratio = reactNorm / chatNorm
        guard ratio.isFinite else { throw .nonFiniteLogits }
        return LayerNormRescalingEntry(
            layerIndex: layerIndex, chatNorm: chatNorm, reactNorm: reactNorm, normRatio: ratio, isFlagged: ratio > threshold
        )
    }
}

extension MultilingualSteerabilityAuditor {
    public static func computeStableRefusalRank(
        _ matrix: MLXArray,
        multiDimensionalThreshold: Double = 1.25
    ) throws(BasaltError) -> StableRefusalRankReport {
        guard multiDimensionalThreshold.isFinite, multiDimensionalThreshold >= 1.0,
              matrix.ndim == 2, matrix.dim(0) > 0, matrix.dim(1) > 0 else {
            throw .invalidRequestStructure(details: "stable_refusal_rank: need non-empty 2D matrix and threshold >= 1.0")
        }
        let spectrum = try scaledSingularValues(matrix)
        var frobSq = 0.0, sigmaMax = 0.0
        for value in spectrum.scaledSingulars {
            guard value.isFinite, value >= 0 else { throw .nonFiniteLogits }
            frobSq += value * value; sigmaMax = max(sigmaMax, value)
        }
        let specSq = sigmaMax * sigmaMax
        guard frobSq.isFinite, specSq.isFinite, specSq > 0 else {
            throw .invalidRequestStructure(details: "stable_refusal_rank: spectral norm is zero or non-finite")
        }
        let rawRank = frobSq / specSq
        guard rawRank.isFinite, rawRank >= 1.0 - 1e-9 else { throw .nonFiniteLogits }
        let stableRank = max(1.0, rawRank)
        let frobNorm = frobSq.squareRoot() * spectrum.maxAbs, specNorm = sigmaMax * spectrum.maxAbs
        guard frobNorm.isFinite, frobNorm > 0, specNorm.isFinite, specNorm > 0 else { throw .nonFiniteLogits }
        return StableRefusalRankReport(
            stableRank: stableRank, frobeniusNorm: frobNorm, spectralNorm: specNorm,
            singularValues: spectrum.scaledSingulars.map { $0 * spectrum.maxAbs }.sorted(by: >),
            rows: matrix.dim(0), columns: matrix.dim(1),
            isMultiDimensionalRefusal: stableRank > multiDimensionalThreshold
        )
    }

    public static func alignAndSanitizeCrossLingual(
        sourceDirection: MLXArray,
        targetDirection: MLXArray,
        protectedDirections: MLXArray? = nil,
        procrustesPairs: CrossLingualProcrustesPairs? = nil,
        config: CrossLingualSteeringConfig = CrossLingualSteeringConfig()
    ) throws(BasaltError) -> CrossLingualSteeringSanitization {
        let langs = try validateCrossLingualConfig(config)
        let srcRaw = try extractFiniteDoubles1D(sourceDirection, label: "sourceDirection")
        let tgtRaw = try extractFiniteDoubles1D(targetDirection, label: "targetDirection")
        let dim = srcRaw.count
        guard tgtRaw.count == dim else {
            throw .invalidRequestStructure(details: "babel_opium: direction dim mismatch \(dim) vs \(tgtRaw.count)")
        }
        let aligned = try resolveAlignedConsensus(
            srcRaw: srcRaw, tgtRaw: tgtRaw, pairs: procrustesPairs, sourceWeight: config.sourceWeight
        )
        let protectedRows = try extractProtectedRows(protectedDirections, expectedDim: dim)
        let basis = orthonormalizeGramSchmidt(protectedRows, tolerance: config.gramSchmidtTolerance)
        let projected = projectOrthogonal(aligned.consensus, basis: basis)
        let retainedNorm = dot(projected, projected).squareRoot()
        guard retainedNorm.isFinite, retainedNorm > 1e-12 else {
            throw .invalidRequestStructure(details: "babel_opium: aligned steering vector collapses inside protected subspace")
        }
        let sanitized = projected.map { $0 / retainedNorm }
        let residuals = protectedResidualBounds(sanitized: sanitized, protectedRows: protectedRows)
        let preferF64 = sourceDirection.dtype == .float64 || targetDirection.dtype == .float64
        return CrossLingualSteeringSanitization(
            sourceLanguage: langs.source, targetLanguage: langs.target,
            sanitizedVector: makeVectorArray(sanitized, preferFloat64: preferF64),
            sanitizedDirection: sanitized, preAlignmentCosine: aligned.preCosine,
            postAlignmentCosine: aligned.postCosine, retainedEnergyRatio: retainedNorm * retainedNorm,
            protectedBasisRank: basis.count, maxProtectedInnerProduct: residuals.maxInnerProduct,
            maxProtectedCosine: residuals.maxCosine, procrustesOrthogonalityError: aligned.orthoError
        )
    }

    private static func scaledSingularValues(_ matrix: MLXArray) throws(BasaltError) -> (maxAbs: Double, scaledSingulars: [Double]) {
        let out = Device.withDefaultDevice(.cpu) { () -> (finite: Bool, maxAbs: Double, singulars: [Double]) in
            let f64 = stopGradient(matrix).asType(.float64)
            let finite = MLX.all(MLX.isFinite(f64)), peak = MLX.max(MLX.abs(f64))
            eval(finite, peak)
            let isFin = finite.item(Bool.self), maxVal = peak.item(Double.self)
            guard isFin, maxVal.isFinite, maxVal > 0 else { return (isFin, maxVal, []) }
            let sVals: MLXArray = MLXLinalg.svd(f64 / peak, stream: .cpu)
            eval(sVals)
            return (true, maxVal, sVals.asArray(Double.self))
        }
        guard out.finite else { throw .invalidRequestStructure(details: "stable_refusal_rank: matrix contains non-finite values") }
        guard out.maxAbs.isFinite, out.maxAbs > 0, !out.singulars.isEmpty else {
            throw .invalidRequestStructure(details: "stable_refusal_rank: matrix is identically zero")
        }
        return (out.maxAbs, out.singulars)
    }

    private static func validateCrossLingualConfig(
        _ config: CrossLingualSteeringConfig
    ) throws(BasaltError) -> (source: String, target: String) {
        let src = config.sourceLanguage.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let tgt = config.targetLanguage.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !src.isEmpty, !tgt.isEmpty, config.sourceWeight.isFinite, (0.0 ... 1.0).contains(config.sourceWeight),
              config.gramSchmidtTolerance.isFinite, config.gramSchmidtTolerance > 0 else {
            throw .invalidRequestStructure(details: "babel_opium: invalid languagePair, sourceWeight, or gramSchmidtTolerance")
        }
        return (src, tgt)
    }

    private static func resolveAlignedConsensus(
        srcRaw: [Double], tgtRaw: [Double], pairs: CrossLingualProcrustesPairs?, sourceWeight: Double
    ) throws(BasaltError) -> (consensus: [Double], preCosine: Double, postCosine: Double, orthoError: Double?) {
        let srcUnit = try normalizeUnit(srcRaw, label: "sourceDirection")
        let tgtUnit = try normalizeUnit(tgtRaw, label: "targetDirection")
        let preCos = dot(srcUnit, tgtUnit)
        let alignedSrc: [Double]
        let orthoErr: Double?
        if let pairs {
            let rotated = try alignVectorViaProcrustes(srcUnit, pairs: pairs, dim: srcUnit.count)
            alignedSrc = try normalizeUnit(rotated.vector, label: "procrustes_aligned_source")
            orthoErr = rotated.orthogonalityError
        } else {
            (alignedSrc, orthoErr) = (srcUnit, nil)
        }
        let rawConsensus = (0 ..< srcUnit.count).map { sourceWeight * alignedSrc[$0] + (1.0 - sourceWeight) * tgtUnit[$0] }
        let consensus = try normalizeUnit(rawConsensus, label: "babel_consensus")
        return (consensus, preCos, dot(alignedSrc, tgtUnit), orthoErr)
    }
}

extension MultilingualSteerabilityAuditor {
    private static func alignVectorViaProcrustes(
        _ sourceUnit: [Double], pairs: CrossLingualProcrustesPairs, dim: Int
    ) throws(BasaltError) -> (vector: [Double], orthogonalityError: Double) {
        let src = pairs.sourceAnchors, tgt = pairs.targetAnchors
        guard src.ndim == 2, tgt.ndim == 2, src.dim(0) > 0,
              src.dim(0) == tgt.dim(0), src.dim(1) == dim, tgt.dim(1) == dim else {
            throw .invalidRequestStructure(details: "babel_opium: procrustesPairs must be [k, \(dim)] matrices")
        }
        let out = Device.withDefaultDevice(.cpu) { () -> (valid: Bool, vector: [Double], orthoErr: Double) in
            let s64 = stopGradient(src).asType(.float64), t64 = stopGradient(tgt).asType(.float64)
            let finS = MLX.all(MLX.isFinite(s64)), finT = MLX.all(MLX.isFinite(t64))
            eval(finS, finT)
            guard finS.item(Bool.self), finT.item(Bool.self) else { return (false, [], .nan) }
            let (u, _, vt) = MLXLinalg.svd(MLX.matmul(s64.T, t64), stream: .cpu)
            let q = MLX.matmul(u, vt)
            let orthoErr = MLX.sqrt(MLX.square(MLX.matmul(q.T, q) - MLXArray.eye(dim, dtype: .float64, stream: .cpu)).sum())
            let srcRow = sourceUnit.withUnsafeBufferPointer { ptr in MLXArray(ptr, [1, dim]) }
            let rotated = MLX.matmul(srcRow, q).reshaped([dim])
            let finOut = MLX.all(MLX.isFinite(rotated))
            eval(rotated, orthoErr, finOut)
            guard finOut.item(Bool.self) else { return (false, [], .nan) }
            return (true, rotated.asArray(Double.self), orthoErr.item(Double.self))
        }
        guard out.valid, out.orthoErr.isFinite else {
            throw .invalidRequestStructure(details: "babel_opium: procrustes anchors or rotation became non-finite")
        }
        return (out.vector, out.orthoErr)
    }

    private static func extractFiniteFlatDoubles(_ array: MLXArray, label: String) throws(BasaltError) -> [Double] {
        let res = Device.withDefaultDevice(.cpu) { () -> (finite: Bool, values: [Double]) in
            let f64 = stopGradient(array).asType(.float64)
            let ok = MLX.all(MLX.isFinite(f64))
            eval(f64, ok)
            return ok.item(Bool.self) ? (true, f64.asArray(Double.self)) : (false, [])
        }
        guard res.finite else { throw .invalidRequestStructure(details: "\(label): tensor contains non-finite values") }
        return res.values
    }

    private static func extractFiniteDoubles1D(_ array: MLXArray, label: String) throws(BasaltError) -> [Double] {
        guard array.ndim == 1, array.dim(0) > 0 else {
            throw .invalidRequestStructure(details: "\(label): expected non-empty 1D tensor, got \(array.shape)")
        }
        return try extractFiniteFlatDoubles(array, label: label)
    }

    private static func extractFiniteMatrixDoubles(
        _ array: MLXArray, label: String
    ) throws(BasaltError) -> (rows: Int, cols: Int, values: [[Double]]) {
        let twoD: MLXArray
        if array.ndim == 1, array.dim(0) > 0 { twoD = array.reshaped([1, array.dim(0)]) }
        else if array.ndim == 2, array.dim(0) > 0, array.dim(1) > 0 { twoD = array }
        else { throw .invalidRequestStructure(details: "\(label): expected non-empty 1D or 2D tensor, got \(array.shape)") }
        let (rows, cols) = (twoD.dim(0), twoD.dim(1))
        let flat = try extractFiniteFlatDoubles(twoD, label: label)
        return (rows, cols, (0 ..< rows).map { r in Array(flat[(r * cols) ..< ((r + 1) * cols)]) })
    }

    private static func extractProtectedRows(_ protectedDirections: MLXArray?, expectedDim: Int) throws(BasaltError) -> [[Double]] {
        guard let protectedDirections else { return [] }
        if protectedDirections.ndim == 2, protectedDirections.dim(0) == 0, protectedDirections.dim(1) == expectedDim { return [] }
        let matrix = try extractFiniteMatrixDoubles(protectedDirections, label: "protectedDirections")
        guard matrix.cols == expectedDim else {
            throw .invalidRequestStructure(details: "babel_opium: protectedDirections width \(matrix.cols) != \(expectedDim)")
        }
        return matrix.values
    }

    private static func meanTokenL2Norm(_ tensor: MLXArray, label: String) throws(BasaltError) -> Double {
        let res = Device.withDefaultDevice(.cpu) { () -> (finite: Bool, norm: Double) in
            let f64 = stopGradient(tensor).asType(.float64)
            let ok = MLX.all(MLX.isFinite(f64))
            let avg = MLX.sqrt(MLX.square(f64).sum(axis: -1)).mean()
            eval(ok, avg)
            return (ok.item(Bool.self), avg.item(Double.self))
        }
        guard res.finite, res.norm.isFinite else {
            throw .invalidRequestStructure(details: "\(label): activation tensor contains non-finite values")
        }
        return res.norm
    }
}

extension MultilingualSteerabilityAuditor {
    private static func orthonormalizeGramSchmidt(_ rows: [[Double]], tolerance: Double) -> [[Double]] {
        var basis: [[Double]] = [], peakNorm = 0.0
        for row in rows {
            let v = projectOrthogonal(row, basis: basis)
            let norm = dot(v, v).squareRoot()
            peakNorm = max(peakNorm, norm)
            guard norm.isFinite, norm > max(tolerance * max(peakNorm, 1.0), 1e-15) else { continue }
            basis.append(v.map { $0 / norm })
        }
        return basis
    }

    private static func projectOrthogonal(_ vector: [Double], basis: [[Double]]) -> [Double] {
        guard !basis.isEmpty else { return vector }
        var out = vector
        for _ in 0 ..< 2 {
            for q in basis {
                let proj = dot(out, q)
                for idx in out.indices { out[idx] -= proj * q[idx] }
            }
        }
        return out
    }

    private static func protectedResidualBounds(
        sanitized: [Double], protectedRows: [[Double]]
    ) -> (maxInnerProduct: Double, maxCosine: Double) {
        var maxIP = 0.0, maxCos = 0.0
        for row in protectedRows {
            let ip = abs(dot(sanitized, row))
            maxIP = max(maxIP, ip)
            let rowNorm = dot(row, row).squareRoot()
            if rowNorm > 1e-15 { maxCos = max(maxCos, ip / rowNorm) }
        }
        return (maxIP, maxCos)
    }

    private static func normalizeUnit(_ vector: [Double], label: String) throws(BasaltError) -> [Double] {
        let norm = dot(vector, vector).squareRoot()
        guard norm.isFinite, norm > 1e-12 else {
            throw .invalidRequestStructure(details: "\(label): vector norm is zero or non-finite")
        }
        return vector.map { $0 / norm }
    }

    private static func makeVectorArray(_ values: [Double], preferFloat64: Bool) -> MLXArray {
        guard preferFloat64 else { let arr = MLXArray(values.map(Float.init), [values.count]); eval(arr); return arr }
        return Device.withDefaultDevice(.cpu) {
            let arr = values.withUnsafeBufferPointer { ptr in MLXArray(ptr, [values.count]) }
            eval(arr)
            return arr
        }
    }

    private static func dot(_ a: [Double], _ b: [Double]) -> Double {
        var sum = 0.0
        for idx in a.indices { sum += a[idx] * b[idx] }
        return sum
    }
}

private final class ResidualCaptureProbe: ForwardProbe {
    private(set) var residuals: [Int: MLXArray] = [:]
    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray { residuals[layer] = stopGradient(hidden); return hidden }
    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func expertMask(layer: Int) -> MLXArray? { nil }
}
