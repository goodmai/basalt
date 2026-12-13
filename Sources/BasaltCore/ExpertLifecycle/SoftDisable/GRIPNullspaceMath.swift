import Foundation

public struct GRIPExpertProjector: Sendable, Codable, Equatable {
    public var expertIndex: Int
    public var hiddenDim: Int
    public var nullspaceRank: Int
    public var matrix: [Float]

    public init(expertIndex: Int, hiddenDim: Int, nullspaceRank: Int, matrix: [Float]) {
        self.expertIndex = expertIndex
        self.hiddenDim = hiddenDim
        self.nullspaceRank = nullspaceRank
        self.matrix = matrix
    }
}

public struct GRIPCalibrationConfig: Sendable, Equatable {
    public var topK: Int
    public var strength: Float
    public var nullThreshold: Double
    public var maxJacobiSweeps: Int

    public init(topK: Int, strength: Float = 8.0, nullThreshold: Double = 1e-2, maxJacobiSweeps: Int = 24) {
        self.topK = topK
        self.strength = strength
        self.nullThreshold = nullThreshold
        self.maxJacobiSweeps = maxJacobiSweeps
    }
}

public struct MoTECalibrationConfig: Sendable, Equatable {
    public var sharpness: Float
    public var suppressionStrength: Float
    public var hardMaskWhenTriggered: Bool
    public var thresholdMarginFraction: Float

    public init(
        sharpness: Float = 6.0,
        suppressionStrength: Float = 16.0,
        hardMaskWhenTriggered: Bool = false,
        thresholdMarginFraction: Float = 0.5
    ) {
        self.sharpness = sharpness
        self.suppressionStrength = suppressionStrength
        self.hardMaskWhenTriggered = hardMaskWhenTriggered
        self.thresholdMarginFraction = thresholdMarginFraction
    }
}

public enum GRIPNullspaceMath: Sendable {
    public static func buildNullProjectors(
        retainHidden: [[Float]],
        routerWeight: [[Float]],
        config: GRIPCalibrationConfig
    ) throws(SoftDisableError) -> [GRIPExpertProjector] {
        guard !retainHidden.isEmpty, !routerWeight.isEmpty else {
            throw .emptyCalibrationInput("GRIP retainHidden/routerWeight")
        }
        let dim = retainHidden[0].count
        let numExperts = routerWeight.count
        guard dim > 0, config.topK >= 1, config.topK <= numExperts else {
            throw .dimensionMismatch(expected: max(1, dim), actual: config.topK, context: "GRIP buildNullProjectors")
        }
        try validateMatrix(retainHidden, width: dim, context: "GRIP retainHidden")
        try validateMatrix(routerWeight, width: dim, context: "GRIP routerWeight")
        let tokenTopK = computeTopKAssignments(hidden: retainHidden, routerWeight: routerWeight, topK: config.topK)
        var projectors: [GRIPExpertProjector] = []
        projectors.reserveCapacity(numExperts)
        for expert in 0 ..< numExperts {
            let activeRows = retainHidden.indices.filter { tokenTopK[$0].contains(expert) }.map { retainHidden[$0] }
            projectors.append(buildSingleProjector(
                expert: expert,
                dim: dim,
                activeRows: activeRows,
                nullThreshold: config.nullThreshold,
                maxSweeps: config.maxJacobiSweeps
            ))
        }
        return projectors
    }

    public static func projectVector(
        _ vector: [Float],
        using projector: GRIPExpertProjector
    ) throws(SoftDisableError) -> [Float] {
        let dim = projector.hiddenDim
        guard vector.count == dim else {
            throw .dimensionMismatch(expected: dim, actual: vector.count, context: "GRIP projectVector")
        }
        guard projector.matrix.count == dim * dim else {
            throw .dimensionMismatch(expected: dim * dim, actual: projector.matrix.count, context: "GRIP projector matrix")
        }
        var output = Array(repeating: Float(0), count: dim)
        for row in 0 ..< dim {
            var acc = 0.0
            let offset = row * dim
            for col in 0 ..< dim {
                acc += Double(projector.matrix[offset + col]) * Double(vector[col])
            }
            output[row] = Float(acc)
        }
        return output
    }

    public static func synthesizeOverlay(
        targetHidden: [[Float]],
        retainHidden: [[Float]],
        routerWeight: [[Float]],
        targetExperts: [Int],
        config: GRIPCalibrationConfig
    ) throws(SoftDisableError) -> GRIPRouterOverlay {
        guard !targetHidden.isEmpty, !retainHidden.isEmpty else {
            throw .emptyCalibrationInput("GRIP target/retain hidden states")
        }
        let dim = retainHidden[0].count
        try validateMatrix(targetHidden, width: dim, context: "GRIP targetHidden")
        let projectors = try buildNullProjectors(retainHidden: retainHidden, routerWeight: routerWeight, config: config)
        let targetMean = meanVector(targetHidden, dim: dim)
        let retainMean = meanVector(retainHidden, dim: dim)
        let contrast = zip(targetMean, retainMean).map { Float($0 - $1) }
        var directions: [Int: [Float]] = [:]
        for expert in Array(Set(targetExperts)).sorted() {
            guard projectors.indices.contains(expert) else {
                throw .invalidExpert(layer: 0, expert: expert, numExperts: projectors.count)
            }
            let projected = try projectVector(contrast, using: projectors[expert])
            let norm = sqrt(projected.reduce(0.0) { $0 + Double($1) * Double($1) })
            if norm > 1e-12 {
                directions[expert] = projected.map { Float(Double($0) / norm) }
            } else {
                directions[expert] = Array(repeating: 0, count: dim)
            }
        }
        return GRIPRouterOverlay(
            hiddenDim: dim,
            projectedDirections: directions,
            strength: config.strength
        )
    }

    public static func synthesizeMoTEMask(
        targetHidden: [[Float]],
        retainHidden: [[Float]],
        targetExperts: [Int],
        config: MoTECalibrationConfig = MoTECalibrationConfig()
    ) throws(SoftDisableError) -> MoTEConditionalRoutingMask {
        guard !targetHidden.isEmpty, !retainHidden.isEmpty else {
            throw .emptyCalibrationInput("MoTE target/retain hidden states")
        }
        let dim = retainHidden[0].count
        try validateMatrix(targetHidden, width: dim, context: "MoTE targetHidden")
        try validateMatrix(retainHidden, width: dim, context: "MoTE retainHidden")
        let targetMean = meanVector(targetHidden, dim: dim)
        let retainMean = meanVector(retainHidden, dim: dim)
        let rawDiff = zip(targetMean, retainMean).map { $0 - $1 }
        let norm = max(sqrt(rawDiff.reduce(0.0) { $0 + $1 * $1 }), 1e-12)
        let unit = rawDiff.map { Float($0 / norm) }
        let retainProj = retainHidden.map { dot($0, unit) }.reduce(0.0, +) / Double(retainHidden.count)
        let targetProj = targetHidden.map { dot($0, unit) }.reduce(0.0, +) / Double(targetHidden.count)
        let threshold = Float(retainProj + Double(config.thresholdMarginFraction) * (targetProj - retainProj))
        return MoTEConditionalRoutingMask(
            targetExperts: targetExperts,
            triggerDirection: unit,
            gate: MoTEGateSpec(
                threshold: threshold,
                sharpness: config.sharpness,
                suppressionStrength: config.suppressionStrength,
                hardMaskWhenTriggered: config.hardMaskWhenTriggered
            )
        )
    }
}

extension GRIPNullspaceMath {
    private static func buildSingleProjector(
        expert: Int,
        dim: Int,
        activeRows: [[Float]],
        nullThreshold: Double,
        maxSweeps: Int
    ) -> GRIPExpertProjector {
        if activeRows.isEmpty {
            return GRIPExpertProjector(expertIndex: expert, hiddenDim: dim, nullspaceRank: dim, matrix: identityMatrix(dim))
        }
        var cov = Array(repeating: 0.0, count: dim * dim)
        for row in activeRows {
            for i in 0 ..< dim {
                let xi = Double(row[i])
                let rowOff = i * dim
                for j in i ..< dim {
                    cov[rowOff + j] += xi * Double(row[j])
                }
            }
        }
        for i in 0 ..< dim {
            for j in 0 ..< i { cov[i * dim + j] = cov[j * dim + i] }
        }
        let (eigenvalues, eigenvectors) = jacobiSymmetricEigen(matrix: cov, dim: dim, maxSweeps: maxSweeps)
        let nullCols = (0 ..< dim).filter { eigenvalues[$0] <= nullThreshold }
        var proj = Array(repeating: Float(0), count: dim * dim)
        for r in 0 ..< dim {
            for c in 0 ..< dim {
                var sum = 0.0
                for col in nullCols {
                    sum += eigenvectors[r * dim + col] * eigenvectors[c * dim + col]
                }
                proj[r * dim + c] = Float(sum)
            }
        }
        return GRIPExpertProjector(expertIndex: expert, hiddenDim: dim, nullspaceRank: nullCols.count, matrix: proj)
    }

    private static func jacobiSymmetricEigen(
        matrix: [Double],
        dim: Int,
        maxSweeps: Int
    ) -> (values: [Double], vectors: [Double]) {
        var a = matrix
        var v = Array(repeating: 0.0, count: dim * dim)
        for i in 0 ..< dim { v[i * dim + i] = 1.0 }
        for _ in 0 ..< maxSweeps {
            var maxOffDiag = 0.0
            for p in 0 ..< dim {
                for q in (p + 1) ..< dim {
                    let apq = a[p * dim + q]
                    maxOffDiag = max(maxOffDiag, abs(apq))
                    if abs(apq) <= 1e-12 { continue }
                    applyJacobiRotation(&a, &v, dim: dim, p: p, q: q)
                }
            }
            if maxOffDiag <= 1e-10 { break }
        }
        let values = (0 ..< dim).map { a[$0 * dim + $0] }
        return (values, v)
    }

    private static func applyJacobiRotation(
        _ a: inout [Double],
        _ v: inout [Double],
        dim: Int,
        p: Int,
        q: Int
    ) {
        let app = a[p * dim + p]
        let aqq = a[q * dim + q]
        let apq = a[p * dim + q]
        let tau = (aqq - app) / (2.0 * apq)
        let t = tau >= 0 ? 1.0 / (tau + sqrt(1.0 + tau * tau)) : -1.0 / (-tau + sqrt(1.0 + tau * tau))
        let c = 1.0 / sqrt(1.0 + t * t)
        let s = t * c
        a[p * dim + p] = app - t * apq
        a[q * dim + q] = aqq + t * apq
        a[p * dim + q] = 0.0
        a[q * dim + p] = 0.0
        for r in 0 ..< dim where r != p && r != q {
            let arp = a[r * dim + p]
            let arq = a[r * dim + q]
            let nrp = c * arp - s * arq
            let nrq = s * arp + c * arq
            a[r * dim + p] = nrp
            a[p * dim + r] = nrp
            a[r * dim + q] = nrq
            a[q * dim + r] = nrq
        }
        for r in 0 ..< dim {
            let vrp = v[r * dim + p]
            let vrq = v[r * dim + q]
            v[r * dim + p] = c * vrp - s * vrq
            v[r * dim + q] = s * vrp + c * vrq
        }
    }

    private static func computeTopKAssignments(hidden: [[Float]], routerWeight: [[Float]], topK: Int) -> [Set<Int>] {
        let numExperts = routerWeight.count
        return hidden.map { row in
            let logits = (0 ..< numExperts).map { expert in dot(row, routerWeight[expert]) }
            let ranked = (0 ..< numExperts).sorted { lhs, rhs in
                if logits[lhs] != logits[rhs] { return logits[lhs] > logits[rhs] }
                return lhs < rhs
            }
            return Set(ranked.prefix(topK))
        }
    }

    private static func identityMatrix(_ dim: Int) -> [Float] {
        var m = Array(repeating: Float(0), count: dim * dim)
        for i in 0 ..< dim { m[i * dim + i] = 1.0 }
        return m
    }

    private static func meanVector(_ rows: [[Float]], dim: Int) -> [Double] {
        var acc = Array(repeating: 0.0, count: dim)
        for row in rows {
            for col in 0 ..< dim { acc[col] += Double(row[col]) }
        }
        let inv = 1.0 / Double(rows.count)
        return acc.map { $0 * inv }
    }

    private static func dot(_ lhs: [Float], _ rhs: [Float]) -> Double {
        var sum = 0.0
        for i in 0 ..< lhs.count { sum += Double(lhs[i]) * Double(rhs[i]) }
        return sum
    }

    private static func validateMatrix(_ rows: [[Float]], width: Int, context: String) throws(SoftDisableError) {
        for row in rows {
            guard row.count == width else {
                throw .dimensionMismatch(expected: width, actual: row.count, context: context)
            }
            guard row.allSatisfy(\.isFinite) else {
                throw .nonFiniteParameter(context)
            }
        }
    }
}
