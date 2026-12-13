import Foundation

public enum WeightSurgeryQuantScheme: String, Sendable, Codable, CaseIterable, Equatable {
    case affine4 = "affine4"
    case mxfp4 = "mxfp4"
    case nvfp4 = "nvfp4"
    case pvMacaq4 = "pv_macaq4"
}

public enum WeightSurgeryVerdict: String, Sendable, Codable, Equatable {
    case go = "GO"
    case noGo = "NO-GO"
}

public struct WeightSurgeryGateThresholds: Sendable, Codable, Equatable {
    public var maxSpectralNormDrift: Double
    public var maxRetainedTaskKL: Double
    public var maxPostQuantResurrectionDelta: Double
    public var maxPostQuantRetainedDrift: Double
    public var maxPostQuantSnapRatio: Double

    public init(
        maxSpectralNormDrift: Double = 0.25,
        maxRetainedTaskKL: Double = 0.05,
        maxPostQuantResurrectionDelta: Double = 0.05,
        maxPostQuantRetainedDrift: Double = 0.05,
        maxPostQuantSnapRatio: Double = 0.35
    ) {
        self.maxSpectralNormDrift = maxSpectralNormDrift
        self.maxRetainedTaskKL = maxRetainedTaskKL
        self.maxPostQuantResurrectionDelta = maxPostQuantResurrectionDelta
        self.maxPostQuantRetainedDrift = maxPostQuantRetainedDrift
        self.maxPostQuantSnapRatio = maxPostQuantSnapRatio
    }

    public func validate() throws(WeightSurgeryError) {
        let checks: [(String, Double)] = [
            ("maxSpectralNormDrift", maxSpectralNormDrift),
            ("maxRetainedTaskKL", maxRetainedTaskKL),
            ("maxPostQuantResurrectionDelta", maxPostQuantResurrectionDelta),
            ("maxPostQuantRetainedDrift", maxPostQuantRetainedDrift),
            ("maxPostQuantSnapRatio", maxPostQuantSnapRatio),
        ]
        for (name, value) in checks {
            guard value.isFinite, value >= 0 else {
                throw .nonFiniteMetric(name: name)
            }
        }
        guard maxPostQuantSnapRatio <= 1.0 else {
            throw .nonFiniteMetric(name: "maxPostQuantSnapRatio")
        }
    }
}

public struct FourBitStabilityMetrics: Sendable, Codable, Equatable {
    public var resurrectionDelta: Double
    public var retainedDrift: Double
    public var snapRatio: Double
    public var quantScheme: WeightSurgeryQuantScheme
    public var quantizationBits: Int

    public init(
        resurrectionDelta: Double,
        retainedDrift: Double,
        snapRatio: Double,
        quantScheme: WeightSurgeryQuantScheme = .affine4,
        quantizationBits: Int = 4
    ) {
        self.resurrectionDelta = resurrectionDelta
        self.retainedDrift = retainedDrift
        self.snapRatio = snapRatio
        self.quantScheme = quantScheme
        self.quantizationBits = quantizationBits
    }
}

public struct WeightSurgeryGateMeasurements: Sendable, Codable, Equatable {
    public var spectralNormDrift: Double
    public var retainedTaskKL: Double
    public var fourBit: FourBitStabilityMetrics

    public init(
        spectralNormDrift: Double,
        retainedTaskKL: Double,
        fourBit: FourBitStabilityMetrics
    ) {
        self.spectralNormDrift = spectralNormDrift
        self.retainedTaskKL = retainedTaskKL
        self.fourBit = fourBit
    }
}

public enum WeightSurgeryGateViolation: Sendable, Codable, Equatable {
    case nonFiniteMeasurement(metric: String)
    case invalidQuantizationBits(actual: Int)
    case spectralDriftExceeded(actual: Double, limit: Double)
    case retainedKLExceeded(actual: Double, limit: Double)
    case postQuantResurrectionExceeded(actual: Double, limit: Double)
    case postQuantRetainedDriftExceeded(actual: Double, limit: Double)
    case postQuantSnapRatioExceeded(actual: Double, limit: Double)

    public var summary: String {
        switch self {
        case .nonFiniteMeasurement(let metric):
            return "non-finite or negative metric: \(metric)"
        case .invalidQuantizationBits(let actual):
            return "expected 4-bit post-surgery stability check, got \(actual)-bit"
        case .spectralDriftExceeded(let actual, let limit):
            return String(format: "spectral norm drift %.4f > %.4f", actual, limit)
        case .retainedKLExceeded(let actual, let limit):
            return String(format: "retained-task KL %.5f > %.5f", actual, limit)
        case .postQuantResurrectionExceeded(let actual, let limit):
            return String(format: "post-4bit resurrection delta %.4f > %.4f", actual, limit)
        case .postQuantRetainedDriftExceeded(let actual, let limit):
            return String(format: "post-4bit retained drift %.4f > %.4f", actual, limit)
        case .postQuantSnapRatioExceeded(let actual, let limit):
            return String(format: "post-4bit weight snap ratio %.4f > %.4f", actual, limit)
        }
    }
}

public struct WeightSurgeryGateReport: Sendable, Codable, Equatable {
    public var verdict: WeightSurgeryVerdict
    public var violations: [WeightSurgeryGateViolation]
    public var measurements: WeightSurgeryGateMeasurements
    public var thresholds: WeightSurgeryGateThresholds

    public var passed: Bool { verdict == .go }

    public init(
        verdict: WeightSurgeryVerdict,
        violations: [WeightSurgeryGateViolation],
        measurements: WeightSurgeryGateMeasurements,
        thresholds: WeightSurgeryGateThresholds
    ) {
        self.verdict = verdict
        self.violations = violations
        self.measurements = measurements
        self.thresholds = thresholds
    }

    public func renderMarkdown() -> String {
        let fb = measurements.fourBit
        var lines: [String] = [
            "## Monograph 5 Unified Weight-Surgery Gate (`\(verdict.rawValue)`)",
            "",
            "| Check | Measured | Limit | Status |",
            "|---|---|---|---|",
            formatRow("Spectral-norm drift", measurements.spectralNormDrift, thresholds.maxSpectralNormDrift),
            formatRow("Retained-task KL", measurements.retainedTaskKL, thresholds.maxRetainedTaskKL),
            formatRow("Post-\(fb.quantizationBits)bit resurrection (\(fb.quantScheme.rawValue))", fb.resurrectionDelta, thresholds.maxPostQuantResurrectionDelta),
            formatRow("Post-\(fb.quantizationBits)bit retained drift", fb.retainedDrift, thresholds.maxPostQuantRetainedDrift),
            formatRow("Post-\(fb.quantizationBits)bit snap ratio", fb.snapRatio, thresholds.maxPostQuantSnapRatio),
        ]
        if !violations.isEmpty {
            lines.append("")
            lines.append("### Violations")
            for violation in violations {
                lines.append("- \(violation.summary)")
            }
        }
        return lines.joined(separator: "\n")
    }

    private func formatRow(_ label: String, _ value: Double, _ limit: Double) -> String {
        let ok = value.isFinite && value >= 0 && value <= limit
        return String(format: "| %@ | %.5f | <= %.5f | %@ |", label, value, limit, ok ? "PASS" : "FAIL")
    }
}

public enum WeightSurgeryGateEvaluator {
    public static func evaluate(
        measurements: WeightSurgeryGateMeasurements,
        thresholds: WeightSurgeryGateThresholds = WeightSurgeryGateThresholds()
    ) -> WeightSurgeryGateReport {
        var violations: [WeightSurgeryGateViolation] = []
        do {
            try thresholds.validate()
        } catch {
            violations.append(.nonFiniteMeasurement(metric: "thresholds"))
        }
        let fb = measurements.fourBit
        if fb.quantizationBits != 4 {
            violations.append(.invalidQuantizationBits(actual: fb.quantizationBits))
        }
        checkBound(
            name: "spectralNormDrift",
            value: measurements.spectralNormDrift,
            limit: thresholds.maxSpectralNormDrift,
            exceeded: { .spectralDriftExceeded(actual: $0, limit: $1) },
            into: &violations
        )
        checkBound(
            name: "retainedTaskKL",
            value: measurements.retainedTaskKL,
            limit: thresholds.maxRetainedTaskKL,
            exceeded: { .retainedKLExceeded(actual: $0, limit: $1) },
            into: &violations
        )
        checkBound(
            name: "postQuantResurrectionDelta",
            value: fb.resurrectionDelta,
            limit: thresholds.maxPostQuantResurrectionDelta,
            exceeded: { .postQuantResurrectionExceeded(actual: $0, limit: $1) },
            into: &violations
        )
        checkBound(
            name: "postQuantRetainedDrift",
            value: fb.retainedDrift,
            limit: thresholds.maxPostQuantRetainedDrift,
            exceeded: { .postQuantRetainedDriftExceeded(actual: $0, limit: $1) },
            into: &violations
        )
        checkBound(
            name: "postQuantSnapRatio",
            value: fb.snapRatio,
            limit: thresholds.maxPostQuantSnapRatio,
            exceeded: { .postQuantSnapRatioExceeded(actual: $0, limit: $1) },
            into: &violations
        )
        let verdict: WeightSurgeryVerdict = violations.isEmpty ? .go : .noGo
        return WeightSurgeryGateReport(
            verdict: verdict,
            violations: violations,
            measurements: measurements,
            thresholds: thresholds
        )
    }

    public static func retainedTaskKL(
        referenceLogits: [[Double]],
        candidateLogits: [[Double]]
    ) throws(WeightSurgeryError) -> Double {
        guard !referenceLogits.isEmpty, referenceLogits.count == candidateLogits.count else {
            throw .activationDimensionMismatch(expected: referenceLogits.count, actual: candidateLogits.count)
        }
        var totalKL = 0.0
        for idx in 0 ..< referenceLogits.count {
            let pRow = referenceLogits[idx]
            let qRow = candidateLogits[idx]
            guard !pRow.isEmpty, pRow.count == qRow.count else {
                throw .activationDimensionMismatch(expected: pRow.count, actual: qRow.count)
            }
            totalKL += try rowKLDivergence(reference: pRow, candidate: qRow)
        }
        let meanKL = totalKL / Double(referenceLogits.count)
        return max(0.0, meanKL)
    }

    private static func rowKLDivergence(
        reference: [Double],
        candidate: [Double]
    ) throws(WeightSurgeryError) -> Double {
        let logP = try logSoftmax(reference)
        let logQ = try logSoftmax(candidate)
        var kl = 0.0
        for idx in 0 ..< logP.count {
            let p = exp(logP[idx])
            if p > 0 {
                kl += p * (logP[idx] - logQ[idx])
            }
        }
        guard kl.isFinite else {
            throw .nonFiniteMetric(name: "retainedTaskKL")
        }
        return max(0.0, kl)
    }

    private static func logSoftmax(_ logits: [Double]) throws(WeightSurgeryError) -> [Double] {
        var maxVal = -Double.infinity
        for value in logits {
            guard value.isFinite else {
                throw .nonFiniteMetric(name: "logits")
            }
            if value > maxVal { maxVal = value }
        }
        var sumExp = 0.0
        for value in logits {
            sumExp += exp(value - maxVal)
        }
        let lse = maxVal + log(sumExp)
        return logits.map { $0 - lse }
    }

    private static func checkBound(
        name: String,
        value: Double,
        limit: Double,
        exceeded: (Double, Double) -> WeightSurgeryGateViolation,
        into violations: inout [WeightSurgeryGateViolation]
    ) {
        guard value.isFinite, value >= 0 else {
            violations.append(.nonFiniteMeasurement(metric: name))
            return
        }
        if value > limit {
            violations.append(exceeded(value, limit))
        }
    }
}
