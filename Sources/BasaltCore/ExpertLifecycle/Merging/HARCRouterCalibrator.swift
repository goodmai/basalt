import Foundation

public struct HARCRouterCalibrationConfig: Sendable, Codable, Equatable {
    public let dampingAlpha: Double
    public let maxIterations: Int
    public let tolerance: Double

    public init(
        dampingAlpha: Double = 0.90,
        maxIterations: Int = 40,
        tolerance: Double = 1e-7
    ) throws(ExpertMergingError) {
        guard dampingAlpha.isFinite, dampingAlpha >= 0, dampingAlpha <= 1 else {
            throw .invalidParameter("dampingAlpha must be in [0, 1]")
        }
        guard maxIterations > 0, tolerance.isFinite, tolerance > 0 else {
            throw .invalidParameter("maxIterations and tolerance must be positive")
        }
        self.dampingAlpha = dampingAlpha
        self.maxIterations = maxIterations
        self.tolerance = tolerance
    }
}

public struct HARCRouterCalibrationResult: Sendable, Equatable {
    public let weights: [Double]
    public let iterations: Int
    public let residualNorm: Double
    public let converged: Bool
}

public struct PRIMERouterDimensions: Sendable, Equatable {
    public let numTokens: Int
    public let hiddenSize: Int
    public let origExpertCount: Int

    public init(numTokens: Int, hiddenSize: Int, origExpertCount: Int) {
        self.numTokens = numTokens
        self.hiddenSize = hiddenSize
        self.origExpertCount = origExpertCount
    }
}

public struct PRIMERouterReconstructionRequest: Sendable, Equatable {
    public let calibHidden: [Double]
    public let numTokens: Int
    public let hiddenSize: Int
    public let origRouterWeights: [Double]
    public let origExpertCount: Int
    public let clusters: [[Int]]
    public let lambdaRidge: Double
    public let fitBias: Bool

    public init(
        calibHidden: [Double],
        dims: PRIMERouterDimensions,
        origRouterWeights: [Double],
        clusters: [[Int]],
        lambdaRidge: Double = 1e-3,
        fitBias: Bool = true
    ) {
        self.calibHidden = calibHidden
        self.numTokens = dims.numTokens
        self.hiddenSize = dims.hiddenSize
        self.origRouterWeights = origRouterWeights
        self.origExpertCount = dims.origExpertCount
        self.clusters = clusters
        self.lambdaRidge = lambdaRidge
        self.fitBias = fitBias
    }
}

public struct PRIMERouterReconstructionResult: Sendable, Equatable {
    public let weights: [Double]
    public let bias: [Double]
}

struct HARCOperatorContext: Sendable {
    let sourceRouters: [[Double]]
    let calibInputs: [[Double]]
    let sampleCounts: [Int]
    let numExperts: Int
    let hiddenSize: Int
    let dampingAlpha: Double
}

public enum HARCRouterCalibrator {
    public static func calibrate(
        sourceRouters: [[Double]],
        calibInputs: [[Double]],
        sampleCounts: [Int],
        numExperts k: Int,
        hiddenSize d: Int,
        config: HARCRouterCalibrationConfig
    ) throws(ExpertMergingError) -> HARCRouterCalibrationResult {
        try validateInputs(
            sourceRouters: sourceRouters, calibInputs: calibInputs,
            sampleCounts: sampleCounts, numExperts: k, hiddenSize: d)
        let ctx = HARCOperatorContext(
            sourceRouters: sourceRouters, calibInputs: calibInputs, sampleCounts: sampleCounts,
            numExperts: k, hiddenSize: d, dampingAlpha: config.dampingAlpha)
        let size = k * d
        var rhs = [Double](repeating: 0.0, count: size)
        for i in 0 ..< sourceRouters.count {
            let term = applyRegularizedPrecision(vMat: sourceRouters[i], domainIndex: i, ctx: ctx)
            for idx in 0 ..< size { rhs[idx] += term[idx] }
        }
        var wCurr = averageRouters(sourceRouters, size: size)
        let initialAw = applySumOperator(vMat: wCurr, ctx: ctx)
        var rVec = (0 ..< size).map { rhs[$0] - initialAw[$0] }
        var pVec = rVec
        var rsOld = dotProduct(rVec, rVec)
        var completed = 0
        for iter in 0 ..< config.maxIterations {
            if Foundation.sqrt(rsOld) < config.tolerance {
                return HARCRouterCalibrationResult(
                    weights: wCurr, iterations: iter, residualNorm: Foundation.sqrt(rsOld), converged: true)
            }
            let ap = applySumOperator(vMat: pVec, ctx: ctx)
            let stepAlpha = rsOld / (dotProduct(pVec, ap) + 1e-15)
            for idx in 0 ..< size {
                wCurr[idx] += stepAlpha * pVec[idx]
                rVec[idx] -= stepAlpha * ap[idx]
            }
            let rsNew = dotProduct(rVec, rVec)
            let beta = rsNew / max(rsOld, 1e-30)
            for idx in 0 ..< size { pVec[idx] = rVec[idx] + beta * pVec[idx] }
            rsOld = rsNew
            completed = iter + 1
        }
        let finalRes = Foundation.sqrt(rsOld)
        return HARCRouterCalibrationResult(
            weights: wCurr, iterations: completed, residualNorm: finalRes, converged: finalRes < config.tolerance)
    }

    public static func meanRowL2Norm(rows: [Double], rowCount: Int, hiddenSize d: Int) -> Double {
        guard rowCount > 0, d > 0, rows.count == rowCount * d else { return 0.0 }
        var sumNorm = 0.0
        for r in 0 ..< rowCount {
            var sq = 0.0
            let off = r * d
            for c in 0 ..< d {
                let v = rows[off + c]
                sq += v * v
            }
            sumNorm += Foundation.sqrt(sq)
        }
        return sumNorm / Double(rowCount)
    }

    public static func scaleMatchRouterRows(
        baseRows: [Double],
        baseCount: Int,
        donorRows: [Double],
        donorCount: Int,
        hiddenSize d: Int
    ) throws(ExpertMergingError) -> [Double] {
        guard baseCount > 0, donorCount > 0, d > 0 else {
            throw .invalidDimension("router counts and hiddenSize must be positive")
        }
        guard baseRows.count == baseCount * d, donorRows.count == donorCount * d else {
            throw .invalidDimension("router row buffer shape mismatch")
        }
        let targetNorm = meanRowL2Norm(rows: baseRows, rowCount: baseCount, hiddenSize: d)
        var scaled = [Double](repeating: 0.0, count: donorRows.count)
        for r in 0 ..< donorCount {
            let off = r * d
            var sq = 0.0
            for c in 0 ..< d { sq += donorRows[off + c] * donorRows[off + c] }
            let norm = Foundation.sqrt(sq)
            let factor = norm > 1e-12 ? (targetNorm / norm) : 0.0
            for c in 0 ..< d { scaled[off + c] = donorRows[off + c] * factor }
        }
        return scaled
    }

    public static func reconstructPRIMERidge(
        _ request: PRIMERouterReconstructionRequest
    ) throws(ExpertMergingError) -> PRIMERouterReconstructionResult {
        try validatePRIMERequest(request)
        let d = request.hiddenSize
        let k = request.clusters.count
        let zTilde = try computeClusterLogSumExpTargets(request)
        let augD = request.fitBias ? d + 1 : d
        let (gram, rhs) = assembleNormalEquations(request: request, targets: zTilde, augD: augD)
        let solved = try solveSymmetricSystem(matrix: gram, rhs: rhs, dim: augD, rhsCols: k)
        var weights = [Double](repeating: 0.0, count: k * d)
        var bias = [Double](repeating: 0.0, count: k)
        for c in 0 ..< k {
            for col in 0 ..< d { weights[c * d + col] = solved[col * k + c] }
            if request.fitBias { bias[c] = solved[d * k + c] }
        }
        return PRIMERouterReconstructionResult(weights: weights, bias: bias)
    }

    private static func validatePRIMERequest(_ request: PRIMERouterReconstructionRequest) throws(ExpertMergingError) {
        guard request.numTokens > 0, request.hiddenSize > 0, request.origExpertCount > 0, !request.clusters.isEmpty else {
            throw .invalidDimension("PRIME inputs must be non-empty")
        }
        guard request.calibHidden.count == request.numTokens * request.hiddenSize,
              request.origRouterWeights.count == request.origExpertCount * request.hiddenSize else {
            throw .invalidDimension("PRIME calibration or router weight shape mismatch")
        }
        guard request.lambdaRidge.isFinite, request.lambdaRidge > 0 else {
            throw .invalidParameter("lambdaRidge must be positive")
        }
    }

    private static func assembleNormalEquations(
        request: PRIMERouterReconstructionRequest,
        targets zTilde: [Double],
        augD: Int
    ) -> (gram: [Double], rhs: [Double]) {
        let t = request.numTokens
        let d = request.hiddenSize
        let k = request.clusters.count
        var gram = [Double](repeating: 0.0, count: augD * augD)
        var rhs = [Double](repeating: 0.0, count: augD * k)
        for tok in 0 ..< t {
            let hOff = tok * d
            let zOff = tok * k
            for i in 0 ..< augD {
                let hi = i < d ? request.calibHidden[hOff + i] : 1.0
                for j in 0 ..< augD {
                    gram[i * augD + j] += hi * (j < d ? request.calibHidden[hOff + j] : 1.0)
                }
                for c in 0 ..< k { rhs[i * k + c] += hi * zTilde[zOff + c] }
            }
        }
        for i in 0 ..< d { gram[i * augD + i] += request.lambdaRidge }
        if request.fitBias { gram[d * augD + d] += 1e-9 }
        return (gram, rhs)
    }

    private static func averageRouters(_ routers: [[Double]], size: Int) -> [Double] {
        var mean = [Double](repeating: 0.0, count: size)
        let inv = 1.0 / Double(routers.count)
        for router in routers {
            for idx in 0 ..< size { mean[idx] += router[idx] * inv }
        }
        return mean
    }

    private static func validateInputs(
        sourceRouters: [[Double]],
        calibInputs: [[Double]],
        sampleCounts: [Int],
        numExperts k: Int,
        hiddenSize d: Int
    ) throws(ExpertMergingError) {
        guard !sourceRouters.isEmpty,
              sourceRouters.count == calibInputs.count,
              sourceRouters.count == sampleCounts.count else {
            throw .emptyInput("HARC sourceRouters, calibInputs, and sampleCounts must match and be non-empty")
        }
        guard k > 0, d > 0 else { throw .invalidDimension("numExperts and hiddenSize must be positive") }
        for i in 0 ..< sourceRouters.count {
            guard sourceRouters[i].count == k * d else {
                throw .invalidDimension("router \(i) must have \(k * d) elements")
            }
            guard sampleCounts[i] > 0, calibInputs[i].count == sampleCounts[i] * d else {
                throw .invalidDimension("calibInputs[\(i)] must have \(sampleCounts[i] * d) elements")
            }
            guard sourceRouters[i].allSatisfy(\.isFinite), calibInputs[i].allSatisfy(\.isFinite) else {
                throw .nonFiniteValue("HARC inputs contain non-finite values")
            }
        }
    }
}

extension HARCRouterCalibrator {
    private static func applySumOperator(vMat: [Double], ctx: HARCOperatorContext) -> [Double] {
        var acc = [Double](repeating: 0.0, count: ctx.numExperts * ctx.hiddenSize)
        for i in 0 ..< ctx.sourceRouters.count {
            let term = applyRegularizedPrecision(vMat: vMat, domainIndex: i, ctx: ctx)
            for idx in 0 ..< acc.count { acc[idx] += term[idx] }
        }
        return acc
    }

    private static func applyRegularizedPrecision(
        vMat: [Double],
        domainIndex: Int,
        ctx: HARCOperatorContext
    ) -> [Double] {
        let k = ctx.numExperts
        let d = ctx.hiddenSize
        let nSamples = ctx.sampleCounts[domainIndex]
        let xData = ctx.calibInputs[domainIndex]
        let wSrc = ctx.sourceRouters[domainIndex]
        var fullCov = [Double](repeating: 0.0, count: k * d)
        var diagPrec = [Double](repeating: 0.0, count: k * d)
        for s in 0 ..< nSamples {
            let xOff = s * d
            let (probs, vx) = sampleSoftmaxAndVX(
                xData: xData, xOff: xOff, wSrc: wSrc, vMat: vMat, dims: (k, d))
            var dotRV = 0.0
            for e in 0 ..< k { dotRV += probs[e] * vx[e] }
            for e in 0 ..< k {
                let p = probs[e]
                let hVx = p * (vx[e] - dotRV)
                let dH = p * (1.0 - p)
                let outOff = e * d
                for c in 0 ..< d {
                    let xv = xData[xOff + c]
                    fullCov[outOff + c] += hVx * xv
                    diagPrec[outOff + c] += dH * xv * xv
                }
            }
        }
        let invN = 1.0 / Double(nSamples)
        let alpha = ctx.dampingAlpha
        let oneMinus = 1.0 - alpha
        return (0 ..< (k * d)).map { idx in
            alpha * (fullCov[idx] * invN) + oneMinus * ((diagPrec[idx] * invN) * vMat[idx])
        }
    }

    private static func sampleSoftmaxAndVX(
        xData: [Double],
        xOff: Int,
        wSrc: [Double],
        vMat: [Double],
        dims: (k: Int, d: Int)
    ) -> (probs: [Double], vx: [Double]) {
        var logits = [Double](repeating: 0.0, count: dims.k)
        var vx = [Double](repeating: 0.0, count: dims.k)
        var maxLogit = -Double.greatestFiniteMagnitude
        for e in 0 ..< dims.k {
            let wOff = e * dims.d
            var z = 0.0
            var vDot = 0.0
            for c in 0 ..< dims.d {
                let xv = xData[xOff + c]
                z += wSrc[wOff + c] * xv
                vDot += vMat[wOff + c] * xv
            }
            logits[e] = z
            vx[e] = vDot
            if z > maxLogit { maxLogit = z }
        }
        var expSum = 0.0
        var probs = [Double](repeating: 0.0, count: dims.k)
        for e in 0 ..< dims.k {
            let ex = Foundation.exp(logits[e] - maxLogit)
            probs[e] = ex
            expSum += ex
        }
        let denom = max(expSum, 1e-20)
        for e in 0 ..< dims.k { probs[e] /= denom }
        return (probs, vx)
    }
}

extension HARCRouterCalibrator {
    private static func computeClusterLogSumExpTargets(
        _ request: PRIMERouterReconstructionRequest
    ) throws(ExpertMergingError) -> [Double] {
        for group in request.clusters {
            guard !group.isEmpty else { throw .emptyInput("PRIME cluster must not be empty") }
            for idx in group {
                guard idx >= 0, idx < request.origExpertCount else {
                    throw .invalidParameter("PRIME cluster expert index \(idx) out of bounds")
                }
            }
        }
        let t = request.numTokens
        let d = request.hiddenSize
        let k = request.clusters.count
        var zTilde = [Double](repeating: 0.0, count: t * k)
        for tok in 0 ..< t {
            let hOff = tok * d
            var rowMean = 0.0
            for (cIdx, group) in request.clusters.enumerated() {
                var groupLogits: [Double] = []
                groupLogits.reserveCapacity(group.count)
                var maxVal = -Double.greatestFiniteMagnitude
                for expIdx in group {
                    let wOff = expIdx * d
                    var z = 0.0
                    for col in 0 ..< d { z += request.calibHidden[hOff + col] * request.origRouterWeights[wOff + col] }
                    groupLogits.append(z)
                    if z > maxVal { maxVal = z }
                }
                var sumExp = 0.0
                for z in groupLogits { sumExp += Foundation.exp(z - maxVal) }
                let lse = maxVal + Foundation.log(max(sumExp, 1e-300))
                zTilde[tok * k + cIdx] = lse
                rowMean += lse
            }
            rowMean /= Double(k)
            for cIdx in 0 ..< k { zTilde[tok * k + cIdx] -= rowMean }
        }
        return zTilde
    }

    public static func solveSymmetricSystem(
        matrix: [Double],
        rhs: [Double],
        dim n: Int,
        rhsCols m: Int
    ) throws(ExpertMergingError) -> [Double] {
        var a = matrix
        var b = rhs
        for col in 0 ..< n {
            var pivotRow = col
            var maxAbs = abs(a[col * n + col])
            for r in (col + 1) ..< n {
                let v = abs(a[r * n + col])
                if v > maxAbs { maxAbs = v; pivotRow = r }
            }
            guard maxAbs > 1e-15 else {
                throw .convergenceFailure("singular normal equations matrix at column \(col)")
            }
            if pivotRow != col {
                for j in col ..< n { a.swapAt(col * n + j, pivotRow * n + j) }
                for j in 0 ..< m { b.swapAt(col * m + j, pivotRow * m + j) }
            }
            let pivot = a[col * n + col]
            for r in (col + 1) ..< n {
                let factor = a[r * n + col] / pivot
                for j in col ..< n { a[r * n + j] -= factor * a[col * n + j] }
                for j in 0 ..< m { b[r * m + j] -= factor * b[col * m + j] }
            }
        }
        var x = [Double](repeating: 0.0, count: n * m)
        for col in stride(from: n - 1, through: 0, by: -1) {
            let pivot = a[col * n + col]
            for j in 0 ..< m {
                var sum = b[col * m + j]
                for c in (col + 1) ..< n { sum -= a[col * n + c] * x[c * m + j] }
                x[col * m + j] = sum / pivot
            }
        }
        return x
    }

    private static func dotProduct(_ a: [Double], _ b: [Double]) -> Double {
        var sum = 0.0
        for i in 0 ..< a.count { sum += a[i] * b[i] }
        return sum
    }
}
