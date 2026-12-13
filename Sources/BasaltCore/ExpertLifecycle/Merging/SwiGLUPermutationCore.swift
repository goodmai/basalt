import Foundation

public struct SwiGLUBiasBundle: Sendable, Equatable {
    public let gate: [Double]?
    public let up: [Double]?
    public let down: [Double]?

    public init(gate: [Double]? = nil, up: [Double]? = nil, down: [Double]? = nil) {
        self.gate = gate
        self.up = up
        self.down = down
    }
}

public struct SwiGLUDenseWeights: Sendable, Equatable {
    public let intermediateSize: Int
    public let hiddenSize: Int
    public let gate: [Double]
    public let up: [Double]
    public let down: [Double]
    public let biases: SwiGLUBiasBundle?

    public var gateBias: [Double]? { biases?.gate }
    public var upBias: [Double]? { biases?.up }
    public var downBias: [Double]? { biases?.down }

    public init(
        intermediateSize: Int,
        hiddenSize: Int,
        gate: [Double],
        up: [Double],
        down: [Double],
        biases: SwiGLUBiasBundle? = nil
    ) throws(ExpertMergingError) {
        guard intermediateSize > 0, hiddenSize > 0 else {
            throw .invalidDimension("SwiGLU dimensions must be positive")
        }
        let expected = intermediateSize * hiddenSize
        guard gate.count == expected, up.count == expected, down.count == expected else {
            throw .invalidDimension("SwiGLU weights must each have \(expected) elements")
        }
        guard gate.allSatisfy(\.isFinite), up.allSatisfy(\.isFinite), down.allSatisfy(\.isFinite) else {
            throw .nonFiniteValue("SwiGLU weights contain non-finite values")
        }
        if let gb = biases?.gate, gb.count != intermediateSize || !gb.allSatisfy(\.isFinite) {
            throw .invalidDimension("gateBias length must equal intermediateSize and be finite")
        }
        if let ub = biases?.up, ub.count != intermediateSize || !ub.allSatisfy(\.isFinite) {
            throw .invalidDimension("upBias length must equal intermediateSize and be finite")
        }
        if let db = biases?.down, db.count != hiddenSize || !db.allSatisfy(\.isFinite) {
            throw .invalidDimension("downBias length must equal hiddenSize and be finite")
        }
        self.intermediateSize = intermediateSize
        self.hiddenSize = hiddenSize
        self.gate = gate
        self.up = up
        self.down = down
        self.biases = biases
    }

    public func forward(input: [Double]) throws(ExpertMergingError) -> [Double] {
        guard input.count == hiddenSize else {
            throw .invalidDimension("input length \(input.count) != hiddenSize \(hiddenSize)")
        }
        var hidden = [Double](repeating: 0.0, count: intermediateSize)
        for i in 0 ..< intermediateSize {
            var gSum = gateBias?[i] ?? 0.0
            var uSum = upBias?[i] ?? 0.0
            let rowOff = i * hiddenSize
            for d in 0 ..< hiddenSize {
                gSum += gate[rowOff + d] * input[d]
                uSum += up[rowOff + d] * input[d]
            }
            let sig = gSum >= 0 ? 1.0 / (1.0 + Foundation.exp(-gSum)) : Foundation.exp(gSum) / (1.0 + Foundation.exp(gSum))
            hidden[i] = (gSum * sig) * uSum
        }
        var output = [Double](repeating: 0.0, count: hiddenSize)
        for d in 0 ..< hiddenSize {
            var sum = downBias?[d] ?? 0.0
            let rowOff = d * intermediateSize
            for i in 0 ..< intermediateSize {
                sum += down[rowOff + i] * hidden[i]
            }
            output[d] = sum
        }
        return output
    }
}

public struct SwiGLUAlignmentResult: Sendable, Equatable {
    public let aligned: SwiGLUDenseWeights
    public let permutation: [Int]?
    public let transportPlan: [Double]?
    public let traceBefore: Double
    public let traceAfter: Double
}

public enum SwiGLUPermutationCore {
    public static let analyticGELUToSiLUKappa: Double = 1.7123

    public static func linearSumAssignment(
        costMatrix: [Double],
        size n: Int
    ) throws(ExpertMergingError) -> [Int] {
        guard n > 0, costMatrix.count == n * n else {
            throw .invalidDimension("costMatrix must be square \(n)x\(n)")
        }
        guard costMatrix.allSatisfy(\.isFinite) else {
            throw .nonFiniteValue("costMatrix contains non-finite values")
        }
        var u = [Double](repeating: 0.0, count: n + 1)
        var v = [Double](repeating: 0.0, count: n + 1)
        var p = [Int](repeating: 0, count: n + 1)
        var way = [Int](repeating: 0, count: n + 1)
        for i in 1 ... n {
            p[0] = i
            var j0 = 0
            var minv = [Double](repeating: Double.greatestFiniteMagnitude, count: n + 1)
            var used = [Bool](repeating: false, count: n + 1)
            repeat {
                used[j0] = true
                let i0 = p[j0]
                var delta = Double.greatestFiniteMagnitude
                var j1 = 0
                let rowOffset = (i0 - 1) * n
                for j in 1 ... n where !used[j] {
                    let cur = costMatrix[rowOffset + (j - 1)] - u[i0] - v[j]
                    if cur < minv[j] {
                        minv[j] = cur
                        way[j] = j0
                    }
                    if minv[j] < delta {
                        delta = minv[j]
                        j1 = j
                    }
                }
                for j in 0 ... n {
                    if used[j] {
                        u[p[j]] += delta
                        v[j] -= delta
                    } else {
                        minv[j] -= delta
                    }
                }
                j0 = j1
            } while p[j0] != 0
            repeat {
                let j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
            } while j0 != 0
        }
        var assignment = [Int](repeating: 0, count: n)
        for j in 1 ... n where p[j] > 0 {
            assignment[p[j] - 1] = j - 1
        }
        return assignment
    }

    public static func sinkhornTransport(
        costMatrix: [Double],
        size n: Int,
        regLambda: Double = 0.05,
        iterations: Int = 100
    ) throws(ExpertMergingError) -> [Double] {
        guard n > 0, costMatrix.count == n * n else {
            throw .invalidDimension("costMatrix must be square \(n)x\(n)")
        }
        guard costMatrix.allSatisfy(\.isFinite) else {
            throw .nonFiniteValue("costMatrix contains non-finite values")
        }
        guard regLambda.isFinite, regLambda > 0, iterations > 0 else {
            throw .invalidParameter("regLambda and iterations must be positive")
        }
        let denom = max(costMatrix.max() ?? 0.0, 0.0) + 1e-12
        let logK = costMatrix.map { -($0 / denom) / regLambda }
        var logU = [Double](repeating: 0.0, count: n)
        var logV = [Double](repeating: 0.0, count: n)
        for _ in 0 ..< iterations {
            updateSinkhornRows(logK: logK, logV: logV, size: n, logU: &logU)
            updateSinkhornCols(logK: logK, logU: logU, size: n, logV: &logV)
        }
        var plan = [Double](repeating: 0.0, count: n * n)
        for i in 0 ..< n {
            for j in 0 ..< n {
                plan[i * n + j] = Foundation.exp(logU[i] + logK[i * n + j] + logV[j])
            }
        }
        return plan
    }

    private static func updateSinkhornRows(logK: [Double], logV: [Double], size n: Int, logU: inout [Double]) {
        for i in 0 ..< n {
            let rowOff = i * n
            var maxVal = -Double.greatestFiniteMagnitude
            for j in 0 ..< n { maxVal = max(maxVal, logK[rowOff + j] + logV[j]) }
            var sumExp = 0.0
            for j in 0 ..< n { sumExp += Foundation.exp(logK[rowOff + j] + logV[j] - maxVal) }
            logU[i] = -(maxVal + Foundation.log(max(sumExp, 1e-300)))
        }
    }

    private static func updateSinkhornCols(logK: [Double], logU: [Double], size n: Int, logV: inout [Double]) {
        for j in 0 ..< n {
            var maxVal = -Double.greatestFiniteMagnitude
            for i in 0 ..< n { maxVal = max(maxVal, logK[i * n + j] + logU[i]) }
            var sumExp = 0.0
            for i in 0 ..< n { sumExp += Foundation.exp(logK[i * n + j] + logU[i] - maxVal) }
            logV[j] = -(maxVal + Foundation.log(max(sumExp, 1e-300)))
        }
    }

    public static func applyPermutation(
        _ weights: SwiGLUDenseWeights,
        permutation: [Int]
    ) throws(ExpertMergingError) -> SwiGLUDenseWeights {
        let dff = weights.intermediateSize
        let h = weights.hiddenSize
        guard permutation.count == dff else {
            throw .invalidDimension("permutation length \(permutation.count) != intermediateSize \(dff)")
        }
        var seen = [Bool](repeating: false, count: dff)
        for idx in permutation {
            guard idx >= 0, idx < dff, !seen[idx] else {
                throw .invalidParameter("permutation must be a bijection of 0..<\(dff)")
            }
            seen[idx] = true
        }
        var newGate = [Double](repeating: 0.0, count: dff * h)
        var newUp = [Double](repeating: 0.0, count: dff * h)
        var newDown = [Double](repeating: 0.0, count: h * dff)
        for i in 0 ..< dff {
            let src = permutation[i]
            let dstOff = i * h
            let srcOff = src * h
            for d in 0 ..< h {
                newGate[dstOff + d] = weights.gate[srcOff + d]
                newUp[dstOff + d] = weights.up[srcOff + d]
                newDown[d * dff + i] = weights.down[d * dff + src]
            }
        }
        let newGB = weights.gateBias.map { gb in permutation.map { gb[$0] } }
        let newUB = weights.upBias.map { ub in permutation.map { ub[$0] } }
        let newBiases = weights.biases == nil ? nil : SwiGLUBiasBundle(gate: newGB, up: newUB, down: weights.downBias)
        return try SwiGLUDenseWeights(
            intermediateSize: dff,
            hiddenSize: h,
            gate: newGate,
            up: newUp,
            down: newDown,
            biases: newBiases
        )
    }

    public static func convertGELUToSiLU(
        w1: [Double],
        w2: [Double],
        kappa: Double = analyticGELUToSiLUKappa
    ) throws(ExpertMergingError) -> (w1SiLU: [Double], w2SiLU: [Double]) {
        guard kappa.isFinite, kappa > 0 else {
            throw .invalidParameter("kappa must be finite and positive")
        }
        let invKappa = 1.0 / kappa
        return (w1.map { $0 * kappa }, w2.map { $0 * invKappa })
    }
}

extension SwiGLUPermutationCore {
    public static func alignHungarian(
        reference: SwiGLUDenseWeights,
        candidate: SwiGLUDenseWeights,
        refActivations: [Double]? = nil,
        candActivations: [Double]? = nil,
        activationSamples: Int = 0,
        lambdaAct: Double = 1.0
    ) throws(ExpertMergingError) -> SwiGLUAlignmentResult {
        guard reference.intermediateSize == candidate.intermediateSize,
              reference.hiddenSize == candidate.hiddenSize else {
            throw .invalidDimension("reference and candidate SwiGLU shapes must match")
        }
        let dff = reference.intermediateSize
        var sim = jointSimilarityMatrix(reference: reference, candidate: candidate)
        if let actA = refActivations, let actB = candActivations, activationSamples > 0 {
            try addActivationSimilarity(
                into: &sim, actA: actA, actB: actB,
                samples: activationSamples, width: dff, lambdaAct: lambdaAct)
        }
        let traceBefore = diagonalSum(sim, size: dff)
        let cost = sim.map { -$0 }
        let perm = try linearSumAssignment(costMatrix: cost, size: dff)
        var traceAfter = 0.0
        for i in 0 ..< dff { traceAfter += sim[i * dff + perm[i]] }
        let aligned = try applyPermutation(candidate, permutation: perm)
        return SwiGLUAlignmentResult(
            aligned: aligned,
            permutation: perm,
            transportPlan: nil,
            traceBefore: traceBefore,
            traceAfter: traceAfter
        )
    }

    public static func alignSinkhorn(
        reference: SwiGLUDenseWeights,
        candidate: SwiGLUDenseWeights,
        regLambda: Double = 0.03,
        iterations: Int = 100
    ) throws(ExpertMergingError) -> SwiGLUAlignmentResult {
        guard reference.intermediateSize == candidate.intermediateSize,
              reference.hiddenSize == candidate.hiddenSize else {
            throw .invalidDimension("reference and candidate SwiGLU shapes must match")
        }
        let dff = reference.intermediateSize
        let h = reference.hiddenSize
        let sim = jointSimilarityMatrix(reference: reference, candidate: candidate)
        let traceBefore = diagonalSum(sim, size: dff)
        let cost = jointSquaredDistanceMatrix(reference: reference, candidate: candidate)
        let plan = try sinkhornTransport(costMatrix: cost, size: dff, regLambda: regLambda, iterations: iterations)
        let aligned = try applyTransportPlan(candidate, plan: plan)
        var traceAfter = 0.0
        for i in 0 ..< dff {
            for j in 0 ..< dff {
                traceAfter += plan[i * dff + j] * sim[i * dff + j]
            }
        }
        _ = h
        return SwiGLUAlignmentResult(
            aligned: aligned,
            permutation: nil,
            transportPlan: plan,
            traceBefore: traceBefore,
            traceAfter: traceAfter
        )
    }
}

extension SwiGLUPermutationCore {
    private static func jointSimilarityMatrix(
        reference: SwiGLUDenseWeights,
        candidate: SwiGLUDenseWeights
    ) -> [Double] {
        let dff = reference.intermediateSize
        let h = reference.hiddenSize
        var sim = [Double](repeating: 0.0, count: dff * dff)
        for i in 0 ..< dff {
            let rowA = i * h
            for j in 0 ..< dff {
                let rowB = j * h
                var dot = 0.0
                for d in 0 ..< h {
                    dot += reference.gate[rowA + d] * candidate.gate[rowB + d]
                    dot += reference.up[rowA + d] * candidate.up[rowB + d]
                    dot += reference.down[d * dff + i] * candidate.down[d * dff + j]
                }
                sim[i * dff + j] = dot
            }
        }
        return sim
    }

    private static func jointSquaredDistanceMatrix(
        reference: SwiGLUDenseWeights,
        candidate: SwiGLUDenseWeights
    ) -> [Double] {
        let dff = reference.intermediateSize
        let h = reference.hiddenSize
        var cost = [Double](repeating: 0.0, count: dff * dff)
        for i in 0 ..< dff {
            let rowA = i * h
            for j in 0 ..< dff {
                let rowB = j * h
                var dist = 0.0
                for d in 0 ..< h {
                    let dg = reference.gate[rowA + d] - candidate.gate[rowB + d]
                    let du = reference.up[rowA + d] - candidate.up[rowB + d]
                    let dd = reference.down[d * dff + i] - candidate.down[d * dff + j]
                    dist += dg * dg + du * du + dd * dd
                }
                cost[i * dff + j] = max(dist, 0.0)
            }
        }
        return cost
    }

    private static func addActivationSimilarity(
        into sim: inout [Double],
        actA: [Double],
        actB: [Double],
        samples: Int,
        width: Int,
        lambdaAct: Double
    ) throws(ExpertMergingError) {
        guard actA.count == samples * width, actB.count == samples * width else {
            throw .invalidDimension("activation buffers must have samples * intermediateSize elements")
        }
        let scale = lambdaAct / Double(max(samples, 1))
        for i in 0 ..< width {
            for j in 0 ..< width {
                var sum = 0.0
                for m in 0 ..< samples {
                    sum += actA[m * width + i] * actB[m * width + j]
                }
                sim[i * width + j] += scale * sum
            }
        }
    }

    private static func applyTransportPlan(
        _ candidate: SwiGLUDenseWeights,
        plan: [Double]
    ) throws(ExpertMergingError) -> SwiGLUDenseWeights {
        let dff = candidate.intermediateSize
        let h = candidate.hiddenSize
        var newGate = [Double](repeating: 0.0, count: dff * h)
        var newUp = [Double](repeating: 0.0, count: dff * h)
        var newDown = [Double](repeating: 0.0, count: h * dff)
        for i in 0 ..< dff {
            let dstRow = i * h
            for j in 0 ..< dff {
                let t = plan[i * dff + j]
                let srcRow = j * h
                for d in 0 ..< h {
                    newGate[dstRow + d] += t * candidate.gate[srcRow + d]
                    newUp[dstRow + d] += t * candidate.up[srcRow + d]
                    newDown[d * dff + i] += t * candidate.down[d * dff + j]
                }
            }
        }
        let newGB = candidate.gateBias.map { gb -> [Double] in
            (0 ..< dff).map { i in (0 ..< dff).reduce(0.0) { $0 + plan[i * dff + $1] * gb[$1] } }
        }
        let newUB = candidate.upBias.map { ub -> [Double] in
            (0 ..< dff).map { i in (0 ..< dff).reduce(0.0) { $0 + plan[i * dff + $1] * ub[$1] } }
        }
        let newBiases = candidate.biases == nil ? nil : SwiGLUBiasBundle(gate: newGB, up: newUB, down: candidate.downBias)
        return try SwiGLUDenseWeights(
            intermediateSize: dff,
            hiddenSize: h,
            gate: newGate,
            up: newUp,
            down: newDown,
            biases: newBiases
        )
    }

    private static func diagonalSum(_ matrix: [Double], size n: Int) -> Double {
        var total = 0.0
        for i in 0 ..< n { total += matrix[i * n + i] }
        return total
    }
}
