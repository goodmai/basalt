import BasaltCore
import Foundation
import MLX

public struct DropKSExecutionResult {
    public let output: MLXArray
    public let plan: DropKSPlan
    public let peeledRowCount: Int

    public init(output: MLXArray, plan: DropKSPlan, peeledRowCount: Int) {
        self.output = output
        self.plan = plan
        self.peeledRowCount = peeledRowCount
    }
}

public enum DropKSMatmul {
    public static func matmul(
        _ lhs: MLXArray,
        _ rhs: MLXArray,
        config: DropKSConfig = DropKSConfig()
    ) -> MLXArray {
        matmulWithPlan(lhs, rhs, config: config).output
    }

    public static func matmulWithPlan(
        _ lhs: MLXArray,
        _ rhs: MLXArray,
        config: DropKSConfig = DropKSConfig()
    ) -> DropKSExecutionResult {
        guard lhs.ndim == 2, rhs.ndim == 2, lhs.dim(1) == rhs.dim(0) else {
            return DropKSExecutionResult(
                output: MLX.matmul(lhs, rhs),
                plan: .fallback(reason: .invalidDimensions),
                peeledRowCount: 0
            )
        }
        let rows = lhs.dim(0)
        let inner = lhs.dim(1)
        let cols = rhs.dim(1)
        let plan = DropKSTilePlanner.plan(rows: rows, inner: inner, cols: cols, config: config)
        guard case let .strassenWinograd(depth, _, _) = plan else {
            return DropKSExecutionResult(output: MLX.matmul(lhs, rhs), plan: plan, peeledRowCount: 0)
        }
        return executeWithPeeling(lhs: lhs, rhs: rhs, depth: depth, plan: plan, config: config)
    }

    public static func applyLinear(
        input: MLXArray,
        weight: MLXArray,
        bias: MLXArray? = nil,
        scale: Float = 1.0,
        config: DropKSConfig = DropKSConfig()
    ) -> MLXArray {
        let weightT = weight.transposed()
        let projected: MLXArray
        if input.ndim == 2 {
            projected = matmul(input, weightT, config: config)
        } else if input.ndim > 2 {
            let leading = Array(input.shape.dropLast())
            let flatRows = leading.reduce(1, *)
            let flat = input.reshaped([flatRows, input.dim(-1)])
            let outFlat = matmul(flat, weightT, config: config)
            projected = outFlat.reshaped(leading + [weight.dim(0)])
        } else {
            projected = MLX.matmul(input, weightT)
        }
        let scaled = scale == 1.0 ? projected : projected * MLXArray(scale, dtype: projected.dtype)
        if let bias {
            return scaled + bias
        }
        return scaled
    }

    private static func executeWithPeeling(
        lhs: MLXArray,
        rhs: MLXArray,
        depth: Int,
        plan: DropKSPlan,
        config: DropKSConfig
    ) -> DropKSExecutionResult {
        let origDType = lhs.dtype
        let a32 = lhs.asType(.float32)
        let b32 = rhs.asType(.float32)

        if config.peelOutlierRatio > 0 {
            let rowMax = abs(a32).max(axis: 1)
            eval(rowMax)
            let rowMaxValues = rowMax.asArray(Float.self)
            let peel = DropKSTilePlanner.selectOutlierRows(rowMaxAbs: rowMaxValues, config: config)
            if peel.shouldFallbackToDense {
                return DropKSExecutionResult(
                    output: MLX.matmul(lhs, rhs),
                    plan: .fallback(reason: .excessiveOutlierPeeling),
                    peeledRowCount: peel.peeledRowIndices.count
                )
            }
            if !peel.peeledRowIndices.isEmpty {
                let combined = runPeeledStrassen(
                    lhs: a32,
                    rhs: b32,
                    peeledRows: peel.peeledRowIndices,
                    depth: depth
                )
                return DropKSExecutionResult(
                    output: combined.asType(origDType),
                    plan: plan,
                    peeledRowCount: peel.peeledRowIndices.count
                )
            }
        }

        let result = strassenWinograd(a32, b32, depth: depth)
        return DropKSExecutionResult(
            output: result.asType(origDType),
            plan: plan,
            peeledRowCount: 0
        )
    }

    private static func runPeeledStrassen(
        lhs: MLXArray,
        rhs: MLXArray,
        peeledRows: [Int],
        depth: Int
    ) -> MLXArray {
        let rows = lhs.dim(0)
        var maskFlags = Array(repeating: false, count: rows)
        for row in peeledRows where row >= 0 && row < rows {
            maskFlags[row] = true
        }
        let mask1D = MLXArray(maskFlags)
        let rowMask = mask1D.expandedDimensions(axis: 1)
        let zero = MLXArray(Float(0))
        let lhsClean = MLX.where(rowMask, zero, lhs)
        let lhsPeeledOnly = MLX.where(rowMask, lhs, zero)
        let baseOut = strassenWinograd(lhsClean, rhs, depth: depth)
        let directOut = MLX.matmul(lhsPeeledOnly, rhs)
        return MLX.where(rowMask, directOut, baseOut)
    }

    private static func strassenWinograd(_ a: MLXArray, _ b: MLXArray, depth: Int) -> MLXArray {
        let m = a.dim(0)
        let k = a.dim(1)
        let n = b.dim(1)
        guard depth > 0, m.isMultiple(of: 2), k.isMultiple(of: 2), n.isMultiple(of: 2) else {
            return MLX.matmul(a, b)
        }
        let hm = m / 2
        let hk = k / 2
        let hn = n / 2

        let a11 = a[0 ..< hm, 0 ..< hk]
        let a12 = a[0 ..< hm, hk ..< k]
        let a21 = a[hm ..< m, 0 ..< hk]
        let a22 = a[hm ..< m, hk ..< k]

        let b11 = b[0 ..< hk, 0 ..< hn]
        let b12 = b[0 ..< hk, hn ..< n]
        let b21 = b[hk ..< k, 0 ..< hn]
        let b22 = b[hk ..< k, hn ..< n]

        let s1 = a21 + a22
        let s2 = s1 - a11
        let s3 = a11 - a21
        let s4 = a12 - s2

        let t1 = b12 - b11
        let t2 = b22 - t1
        let t3 = b22 - b12
        let t4 = t2 - b21

        let nextDepth = depth - 1
        let m1 = strassenWinograd(a11, b11, depth: nextDepth)
        let m2 = strassenWinograd(a12, b21, depth: nextDepth)
        let m3 = strassenWinograd(s4, b22, depth: nextDepth)
        let m4 = strassenWinograd(a22, t4, depth: nextDepth)
        let m5 = strassenWinograd(s1, t1, depth: nextDepth)
        let m6 = strassenWinograd(s2, t2, depth: nextDepth)
        let m7 = strassenWinograd(s3, t3, depth: nextDepth)

        let u1 = m1 + m2
        let u2 = m1 + m6
        let u3 = u2 + m7
        let u4 = u2 + m5
        let u5 = u4 + m3
        let u6 = u3 - m4
        let u7 = u3 + m5

        let top = concatenated([u1, u5], axis: 1)
        let bottom = concatenated([u6, u7], axis: 1)
        return concatenated([top, bottom], axis: 0)
    }
}
