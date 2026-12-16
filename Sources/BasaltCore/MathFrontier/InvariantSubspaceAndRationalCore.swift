import Foundation

public struct SubspaceBasisSpec: Sendable, Codable, Equatable {
    public let basis: [[Double]]
    public let epsilon: Double
    public let inputDim: Int
    public let outputDim: Int
    public let orthogonalityTolerance: Double

    public init(
        basis: [[Double]],
        epsilon: Double,
        inputDim: Int,
        outputDim: Int? = nil,
        orthogonalityTolerance: Double = 1e-6
    ) throws(MathFrontierCoreError) {
        guard !basis.isEmpty else { throw .emptyInput("basis") }
        guard let rank = basis.first?.count, rank > 0 else { throw .emptyInput("basis columns") }
        guard inputDim > 0 else { throw .invalidParameter("inputDim must be > 0") }
        let resolvedOutputDim = outputDim ?? basis.count
        guard resolvedOutputDim == basis.count else {
            throw .invalidDimension(expected: "\(basis.count)", actual: resolvedOutputDim)
        }
        guard rank <= resolvedOutputDim else {
            throw .invalidParameter("basis column count \(rank) exceeds outputDim \(resolvedOutputDim)")
        }
        guard epsilon.isFinite, epsilon >= 0 else {
            throw .invalidParameter("epsilon must be finite and >= 0")
        }
        guard orthogonalityTolerance.isFinite, orthogonalityTolerance > 0 else {
            throw .invalidParameter("orthogonalityTolerance must be finite and > 0")
        }
        for row in basis {
            guard row.count == rank else { throw .invalidDimension(expected: "\(rank)", actual: row.count) }
            if row.contains(where: { !$0.isFinite }) { throw .nonFiniteValue("basis") }
        }
        let residual = InvariantSubspaceCertificateCore.computeOrthogonalityResidual(basis: basis, rank: rank)
        guard residual <= orthogonalityTolerance else {
            throw .invalidParameter("basis columns not orthonormal: ||B^T B - I||_F = \(residual) > \(orthogonalityTolerance)")
        }
        self.basis = basis
        self.epsilon = epsilon
        self.inputDim = inputDim
        self.outputDim = resolvedOutputDim
        self.orthogonalityTolerance = orthogonalityTolerance
    }
}

public struct InvariantSubspaceCertificate: Sendable, Codable, Equatable {
    public let certified: Bool
    public let inputDim: Int
    public let outputDim: Int
    public let basisRank: Int
    public let epsilon: Double
    public let orthogonalityResidual: Double
    public let deltaWFrobeniusNorm: Double
    public let inSubspaceNorm: Double
    public let offSubspaceNorm: Double
    public let inequalityStatement: String
}

public enum InvariantSubspaceCertificateCore {
    public static func orthogonalityResidual(of basis: [[Double]]) throws(MathFrontierCoreError) -> Double {
        guard !basis.isEmpty else { throw .emptyInput("basis") }
        guard let rank = basis.first?.count, rank > 0 else { throw .emptyInput("basis columns") }
        for row in basis {
            guard row.count == rank else { throw .invalidDimension(expected: "\(rank)", actual: row.count) }
            if row.contains(where: { !$0.isFinite }) { throw .nonFiniteValue("basis") }
        }
        return computeOrthogonalityResidual(basis: basis, rank: rank)
    }

    public static func certify(
        spec: SubspaceBasisSpec,
        deltaW: [[Double]]
    ) throws(MathFrontierCoreError) -> InvariantSubspaceCertificate {
        try validateDeltaW(deltaW, expectedRows: spec.outputDim, expectedCols: spec.inputDim)
        let rows = spec.outputDim
        let cols = spec.inputDim
        let rank = spec.basis[0].count
        let orthoResidual = computeOrthogonalityResidual(basis: spec.basis, rank: rank)
        let projected = multiplyTransposeBasisDeltaW(basis: spec.basis, deltaW: deltaW, rank: rank, cols: cols)
        let norms = computeNorms(basis: spec.basis, deltaW: deltaW, projected: projected, rows: rows, cols: cols)
        let certified = norms.offSubspace <= spec.epsilon
        return InvariantSubspaceCertificate(
            certified: certified,
            inputDim: cols,
            outputDim: rows,
            basisRank: rank,
            epsilon: spec.epsilon,
            orthogonalityResidual: orthoResidual,
            deltaWFrobeniusNorm: norms.total,
            inSubspaceNorm: norms.inSubspace,
            offSubspaceNorm: norms.offSubspace,
            inequalityStatement: "||Delta y_off||_2 <= \(norms.offSubspace) * ||x_off||_2"
        )
    }

    public static func certify(
        basis: [[Double]],
        deltaW: [[Double]],
        epsilon: Double,
        orthogonalityTolerance: Double = 1e-6
    ) throws(MathFrontierCoreError) -> InvariantSubspaceCertificate {
        guard let inputDim = deltaW.first?.count, inputDim > 0 else {
            throw .emptyInput("deltaW")
        }
        let spec = try SubspaceBasisSpec(
            basis: basis,
            epsilon: epsilon,
            inputDim: inputDim,
            outputDim: basis.count,
            orthogonalityTolerance: orthogonalityTolerance
        )
        return try certify(spec: spec, deltaW: deltaW)
    }

    fileprivate static func computeOrthogonalityResidual(basis: [[Double]], rank: Int) -> Double {
        var sumSq = 0.0
        for colA in 0 ..< rank {
            for colB in colA ..< rank {
                var dot = 0.0
                for row in basis { dot += row[colA] * row[colB] }
                let diff = dot - (colA == colB ? 1.0 : 0.0)
                sumSq += colA == colB ? diff * diff : 2.0 * diff * diff
            }
        }
        return sumSq.squareRoot()
    }

    private static func validateDeltaW(
        _ deltaW: [[Double]],
        expectedRows: Int,
        expectedCols: Int
    ) throws(MathFrontierCoreError) {
        guard deltaW.count == expectedRows else {
            throw .invalidDimension(expected: "\(expectedRows)", actual: deltaW.count)
        }
        for row in deltaW {
            guard row.count == expectedCols else {
                throw .invalidDimension(expected: "\(expectedCols)", actual: row.count)
            }
            if row.contains(where: { !$0.isFinite }) { throw .nonFiniteValue("deltaW") }
        }
    }

    private static func multiplyTransposeBasisDeltaW(
        basis: [[Double]],
        deltaW: [[Double]],
        rank: Int,
        cols: Int
    ) -> [[Double]] {
        var projected = Array(repeating: Array(repeating: 0.0, count: cols), count: rank)
        for rowIndex in deltaW.indices {
            let bRow = basis[rowIndex]
            let wRow = deltaW[rowIndex]
            for a in 0 ..< rank {
                let scale = bRow[a]
                if scale == 0 { continue }
                for j in 0 ..< cols {
                    projected[a][j] += scale * wRow[j]
                }
            }
        }
        return projected
    }

    private static func computeNorms(
        basis: [[Double]],
        deltaW: [[Double]],
        projected: [[Double]],
        rows: Int,
        cols: Int
    ) -> (total: Double, inSubspace: Double, offSubspace: Double) {
        var maxAbs = 0.0
        for row in deltaW {
            for w in row { maxAbs = max(maxAbs, abs(w)) }
        }
        for row in projected {
            for v in row { maxAbs = max(maxAbs, abs(v)) }
        }
        guard maxAbs > 0.0 else { return (0.0, 0.0, 0.0) }
        let invScale = 1.0 / maxAbs
        var totalSq = 0.0
        var offSq = 0.0
        var inSq = 0.0
        for row in projected {
            for v in row {
                let s = v * invScale
                inSq += s * s
            }
        }
        for r in 0 ..< rows {
            let bRow = basis[r]
            let wRow = deltaW[r]
            for j in 0 ..< cols {
                let w = wRow[j]
                let ws = w * invScale
                totalSq += ws * ws
                var recon = 0.0
                for a in bRow.indices { recon += bRow[a] * projected[a][j] }
                let diff = (w - recon) * invScale
                offSq += diff * diff
            }
        }
        return (totalSq.squareRoot() * maxAbs, inSq.squareRoot() * maxAbs, offSq.squareRoot() * maxAbs)
    }
}

public struct LayerQuantScaleProposal: Sendable, Codable, Equatable {
    public let layerName: String
    public let elementCount: Int64
    public let bitsPerWeight: Int
    public let groupSize: Int
    public let proposedAbsMaxValues: [Double]

    public init(
        layerName: String,
        elementCount: Int64,
        bitsPerWeight: Int,
        groupSize: Int,
        proposedAbsMaxValues: [Double]
    ) {
        self.layerName = layerName
        self.elementCount = elementCount
        self.bitsPerWeight = bitsPerWeight
        self.groupSize = groupSize
        self.proposedAbsMaxValues = proposedAbsMaxValues
    }
}

public struct RationalE8M0CertificationReport: Sendable, Codable, Equatable {
    public let layerName: String
    public let certified: Bool
    public let stage1E8M0Valid: Bool
    public let stage2BudgetValid: Bool
    public let unbiasedExponents: [Int]
    public let biasedExponents: [UInt8]
    public let quantizedScales: [Double]
    public let underflowIndices: [Int]
    public let overflowIndices: [Int]
    public let payloadBytes: Int64
    public let groupScaleBytes: Int64
    public let totalPackedBytes: Int64
    public let umaBudgetBytes: Int64
    public let byteCountOverflow: Bool
    public let failures: [String]
}

public enum RationalE8M0ScaleCertifier {
    public static let defaultUMABudgetBytes: Int64 = 24 * 1024 * 1024 * 1024
    private static let e8m0Bias = 127

    public static func certify(
        _ proposal: LayerQuantScaleProposal,
        umaBudgetBytes: Int64 = defaultUMABudgetBytes
    ) throws(MathFrontierCoreError) -> RationalE8M0CertificationReport {
        try validateProposal(proposal, umaBudgetBytes: umaBudgetBytes)
        let stage1 = convertStage1E8M0(proposal.proposedAbsMaxValues)
        let stage2 = computeStage2PackedBytes(
            elementCount: proposal.elementCount,
            bitsPerWeight: proposal.bitsPerWeight,
            groupSize: proposal.groupSize,
            umaBudgetBytes: umaBudgetBytes
        )
        var failures = stage1.failures
        failures.append(contentsOf: stage2.failures)
        let stage1Valid = stage1.underflowIndices.isEmpty && stage1.overflowIndices.isEmpty
        let stage2Valid = !stage2.overflow && stage2.totalBytes <= umaBudgetBytes
        return RationalE8M0CertificationReport(
            layerName: proposal.layerName,
            certified: stage1Valid && stage2Valid,
            stage1E8M0Valid: stage1Valid,
            stage2BudgetValid: stage2Valid,
            unbiasedExponents: stage1.unbiased,
            biasedExponents: stage1.biased,
            quantizedScales: stage1.scales,
            underflowIndices: stage1.underflowIndices,
            overflowIndices: stage1.overflowIndices,
            payloadBytes: stage2.payloadBytes,
            groupScaleBytes: stage2.groupScaleBytes,
            totalPackedBytes: stage2.totalBytes,
            umaBudgetBytes: umaBudgetBytes,
            byteCountOverflow: stage2.overflow,
            failures: failures
        )
    }

    private static func validateProposal(
        _ proposal: LayerQuantScaleProposal,
        umaBudgetBytes: Int64
    ) throws(MathFrontierCoreError) {
        if proposal.layerName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw .emptyInput("layerName")
        }
        guard proposal.elementCount > 0 else {
            throw .invalidParameter("elementCount must be > 0")
        }
        guard (1 ... 16).contains(proposal.bitsPerWeight) else {
            throw .invalidParameter("bitsPerWeight must be in 1...16")
        }
        guard proposal.groupSize > 0 else {
            throw .invalidParameter("groupSize must be > 0")
        }
        guard !proposal.proposedAbsMaxValues.isEmpty else {
            throw .emptyInput("proposedAbsMaxValues")
        }
        guard umaBudgetBytes > 0 else {
            throw .invalidParameter("umaBudgetBytes must be > 0")
        }
        for value in proposal.proposedAbsMaxValues {
            guard value.isFinite else { throw .nonFiniteValue("proposedAbsMaxValues") }
            guard value >= 0 else { throw .invalidParameter("proposedAbsMaxValues must be >= 0") }
        }
    }

    private static func convertStage1E8M0(_ values: [Double]) -> (
        unbiased: [Int],
        biased: [UInt8],
        scales: [Double],
        underflowIndices: [Int],
        overflowIndices: [Int],
        failures: [String]
    ) {
        var unbiased: [Int] = []
        var biased: [UInt8] = []
        var scales: [Double] = []
        var underflows: [Int] = []
        var overflows: [Int] = []
        var failures: [String] = []
        unbiased.reserveCapacity(values.count)
        biased.reserveCapacity(values.count)
        scales.reserveCapacity(values.count)
        for (idx, absMax) in values.enumerated() {
            if absMax == 0.0 {
                unbiased.append(-e8m0Bias)
                biased.append(0)
                scales.append(0.0)
                continue
            }
            let exp = exactCeilingPowerOfTwoExponent(absMax)
            let biasedExp = exp + e8m0Bias
            if biasedExp <= 0 {
                unbiased.append(exp)
                biased.append(0)
                scales.append(0.0)
                underflows.append(idx)
                failures.append("dj18_e8m0_underflow_at_index_\(idx)")
            } else if biasedExp >= 255 {
                unbiased.append(exp)
                biased.append(255)
                scales.append(Double.greatestFiniteMagnitude)
                overflows.append(idx)
                failures.append("dj18_e8m0_overflow_at_index_\(idx)")
            } else {
                unbiased.append(exp)
                biased.append(UInt8(biasedExp))
                scales.append(scalbn(1.0, exp))
            }
        }
        return (unbiased, biased, scales, underflows, overflows, failures)
    }

    private static func exactCeilingPowerOfTwoExponent(_ positiveValue: Double) -> Int {
        let exp = positiveValue.exponent
        return positiveValue.significand > 1.0 ? exp + 1 : exp
    }

    private static func computeStage2PackedBytes(
        elementCount: Int64,
        bitsPerWeight: Int,
        groupSize: Int,
        umaBudgetBytes: Int64
    ) -> (
        payloadBytes: Int64,
        groupScaleBytes: Int64,
        totalBytes: Int64,
        overflow: Bool,
        failures: [String]
    ) {
        let q = elementCount / 8
        let r = elementCount % 8
        let bits = Int64(bitsPerWeight)
        let (qb, ov1) = q.multipliedReportingOverflow(by: bits)
        let rb = r * bits
        let remBytes = (rb / 8) + (rb % 8 == 0 ? 0 : 1)
        let (payloadBytes, ov2) = qb.addingReportingOverflow(remBytes)
        let gs = Int64(groupSize)
        let groupScaleBytes = (elementCount / gs) + (elementCount % gs == 0 ? 0 : 1)
        let (totalBytes, ov3) = payloadBytes.addingReportingOverflow(groupScaleBytes)
        let overflow = ov1 || ov2 || ov3
        if overflow {
            return (0, groupScaleBytes, Int64.max, true, ["packed_byte_count_int64_overflow"])
        }
        if totalBytes > umaBudgetBytes {
            return (payloadBytes, groupScaleBytes, totalBytes, false, ["uma_budget_exceeded"])
        }
        return (payloadBytes, groupScaleBytes, totalBytes, false, [])
    }
}
