import Foundation

public struct SoftDisableRouterGeometry: Sendable, Codable, Equatable {
    public var layerIndex: Int
    public var routerPath: String
    public var numExperts: Int
    public var topK: Int

    public init(layerIndex: Int, routerPath: String, numExperts: Int, topK: Int) {
        self.layerIndex = layerIndex
        self.routerPath = routerPath
        self.numExperts = numExperts
        self.topK = topK
    }
}

public struct SoftDisableLayerMaskState: Sendable, Codable, Equatable {
    public var geometry: SoftDisableRouterGeometry
    public var disabledExperts: [Int]
    public var activeMode: String
    public var trainedScalePolicy: TrainedScalePolicy
    public var perExpertBiasSummary: [Float]

    public var layerIndex: Int { geometry.layerIndex }
    public var routerPath: String { geometry.routerPath }
    public var numExperts: Int { geometry.numExperts }
    public var topK: Int { geometry.topK }

    public init(
        geometry: SoftDisableRouterGeometry,
        disabledExperts: [Int],
        activeMode: String,
        trainedScalePolicy: TrainedScalePolicy,
        perExpertBiasSummary: [Float]
    ) {
        self.geometry = geometry
        self.disabledExperts = disabledExperts
        self.activeMode = activeMode
        self.trainedScalePolicy = trainedScalePolicy
        self.perExpertBiasSummary = perExpertBiasSummary
    }
}

public struct SoftDisableActiveOverlaySnapshot: Sendable, Codable, Equatable {
    public var overlayID: String
    public var installedAtEpochSeconds: Double
    public var weightFingerprintHash: String
    public var zeroWeightMutationVerified: Bool
    public var layers: [SoftDisableLayerMaskState]

    public init(
        overlayID: String,
        installedAtEpochSeconds: Double,
        weightFingerprintHash: String,
        zeroWeightMutationVerified: Bool,
        layers: [SoftDisableLayerMaskState]
    ) {
        self.overlayID = overlayID
        self.installedAtEpochSeconds = installedAtEpochSeconds
        self.weightFingerprintHash = weightFingerprintHash
        self.zeroWeightMutationVerified = zeroWeightMutationVerified
        self.layers = layers
    }
}

public struct ExpertUtilizationHistogram: Sendable, Codable, Equatable {
    public var layerIndex: Int
    public var numExperts: Int
    public var tokenCount: Int
    public var selectionCounts: [Int]
    public var selectionFrequencies: [Double]
    public var meanGateWeights: [Double]

    public init(
        layerIndex: Int,
        numExperts: Int,
        tokenCount: Int,
        selectionCounts: [Int],
        selectionFrequencies: [Double],
        meanGateWeights: [Double]
    ) {
        self.layerIndex = layerIndex
        self.numExperts = numExperts
        self.tokenCount = tokenCount
        self.selectionCounts = selectionCounts
        self.selectionFrequencies = selectionFrequencies
        self.meanGateWeights = meanGateWeights
    }

    public func validatedSelectionTotal(context: String = "expert utilization histogram") throws(SoftDisableError) -> Int {
        guard numExperts > 0 else {
            throw .dimensionMismatch(expected: 1, actual: numExperts, context: "\(context) numExperts")
        }
        guard selectionCounts.count == numExperts else {
            throw .dimensionMismatch(expected: numExperts, actual: selectionCounts.count, context: "\(context) selectionCounts")
        }
        var total = 0
        for count in selectionCounts {
            guard count >= 0 else {
                throw .nonFiniteParameter("\(context) negative selection count \(count)")
            }
            let (next, overflow) = total.addingReportingOverflow(count)
            guard !overflow else {
                throw .nonFiniteParameter("\(context) selection count total overflow")
            }
            total = next
        }
        return total
    }

    public var normalizedEntropy: Double {
        let totalInt: Int
        do {
            totalInt = try validatedSelectionTotal(context: "normalizedEntropy")
        } catch {
            return Double.nan
        }
        guard numExperts > 1, totalInt > 0 else { return 0 }
        let total = Double(totalInt)
        let logExperts = log(Double(numExperts))
        guard total.isFinite, logExperts.isFinite, logExperts > 0 else { return Double.nan }
        var entropy = 0.0
        for count in selectionCounts where count > 0 {
            let p = Double(count) / total
            entropy -= p * log(p)
        }
        let normalized = entropy / logExperts
        return normalized.isFinite ? normalized : Double.nan
    }
}

public struct CollapseGuardOutcome: Sendable, Codable, Equatable {
    public var passed: Bool
    public var reason: String?
    public var minObservedEntropyRatio: Double
    public var observedKL: Double
    public var observedPerplexityRatio: Double

    public init(
        passed: Bool,
        reason: String?,
        minObservedEntropyRatio: Double,
        observedKL: Double,
        observedPerplexityRatio: Double
    ) {
        self.passed = passed
        self.reason = reason
        self.minObservedEntropyRatio = minObservedEntropyRatio
        self.observedKL = observedKL
        self.observedPerplexityRatio = observedPerplexityRatio
    }
}

public struct RetainedDomainShiftMetrics: Sendable, Codable, Equatable {
    public var retainedDomainKL: Double
    public var retainedBaselinePerplexity: Double
    public var retainedOverlayPerplexity: Double
    public var perplexityRatio: Double
    public var maxDisabledExpertWeight: Double

    public init(
        retainedDomainKL: Double,
        retainedBaselinePerplexity: Double,
        retainedOverlayPerplexity: Double,
        perplexityRatio: Double,
        maxDisabledExpertWeight: Double
    ) {
        self.retainedDomainKL = retainedDomainKL
        self.retainedBaselinePerplexity = retainedBaselinePerplexity
        self.retainedOverlayPerplexity = retainedOverlayPerplexity
        self.perplexityRatio = perplexityRatio
        self.maxDisabledExpertWeight = maxDisabledExpertWeight
    }
}

public struct RoutingShiftReport: Sendable, Codable, Equatable {
    public var overlayID: String
    public var beforeHistograms: [Int: ExpertUtilizationHistogram]
    public var afterHistograms: [Int: ExpertUtilizationHistogram]
    public var perLayerHistogramKL: [Int: Double]
    public var retainedMetrics: RetainedDomainShiftMetrics
    public var collapseGuard: CollapseGuardOutcome

    public var retainedDomainKL: Double { retainedMetrics.retainedDomainKL }
    public var retainedBaselinePerplexity: Double { retainedMetrics.retainedBaselinePerplexity }
    public var retainedOverlayPerplexity: Double { retainedMetrics.retainedOverlayPerplexity }
    public var perplexityRatio: Double { retainedMetrics.perplexityRatio }
    public var maxDisabledExpertWeight: Double { retainedMetrics.maxDisabledExpertWeight }

    public init(
        overlayID: String,
        beforeHistograms: [Int: ExpertUtilizationHistogram],
        afterHistograms: [Int: ExpertUtilizationHistogram],
        perLayerHistogramKL: [Int: Double],
        retainedMetrics: RetainedDomainShiftMetrics,
        collapseGuard: CollapseGuardOutcome
    ) {
        self.overlayID = overlayID
        self.beforeHistograms = beforeHistograms
        self.afterHistograms = afterHistograms
        self.perLayerHistogramKL = perLayerHistogramKL
        self.retainedMetrics = retainedMetrics
        self.collapseGuard = collapseGuard
    }
}

public struct SoftDisableXRayStateSnapshot: Sendable, Codable, Equatable {
    public var activeOverlays: [SoftDisableActiveOverlaySnapshot]
    public var recentShiftReports: [String: RoutingShiftReport]

    public init(
        activeOverlays: [SoftDisableActiveOverlaySnapshot],
        recentShiftReports: [String: RoutingShiftReport]
    ) {
        self.activeOverlays = activeOverlays
        self.recentShiftReports = recentShiftReports
    }
}
