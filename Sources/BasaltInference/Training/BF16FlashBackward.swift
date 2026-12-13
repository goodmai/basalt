import Foundation
import MLX

public struct BF16FlashBackwardConfig: Sendable, Equatable {
    public var tileSizeQ: Int
    public var tileSizeKV: Int
    public var causal: Bool
    public var scale: Float?
    public var enforceConservation: Bool

    public init(
        tileSizeQ: Int = 32,
        tileSizeKV: Int = 32,
        causal: Bool = false,
        scale: Float? = nil,
        enforceConservation: Bool = true
    ) {
        self.tileSizeQ = max(1, tileSizeQ)
        self.tileSizeKV = max(1, tileSizeKV)
        self.causal = causal
        self.scale = scale
        self.enforceConservation = enforceConservation
    }

    public func resolvedScale(headDim: Int) -> Float {
        scale ?? (Float(1.0) / Float(max(1, headDim)).squareRoot())
    }
}

public struct BF16AttentionQKV {
    public let q: MLXArray
    public let k: MLXArray
    public let v: MLXArray

    public init(q: MLXArray, k: MLXArray, v: MLXArray) {
        self.q = q
        self.k = k
        self.v = v
    }
}

public struct BF16FlashForwardOutput {
    public let output: MLXArray
    public let logSumExp: MLXArray

    public init(output: MLXArray, logSumExp: MLXArray) {
        self.output = output
        self.logSumExp = logSumExp
    }
}

public struct BF16FlashGradients {
    public let dQ: MLXArray
    public let dK: MLXArray
    public let dV: MLXArray
    public let maxConservationResidual: Float

    public init(dQ: MLXArray, dK: MLXArray, dV: MLXArray, maxConservationResidual: Float) {
        self.dQ = dQ
        self.dK = dK
        self.dV = dV
        self.maxConservationResidual = maxConservationResidual
    }
}

public struct BF16FlashErrorReport: Sendable, Equatable {
    public let dQRelativeError: Float
    public let dKRelativeError: Float
    public let dVRelativeError: Float
    public let maxConservationResidual: Float

    public init(
        dQRelativeError: Float,
        dKRelativeError: Float,
        dVRelativeError: Float,
        maxConservationResidual: Float
    ) {
        self.dQRelativeError = dQRelativeError
        self.dKRelativeError = dKRelativeError
        self.dVRelativeError = dVRelativeError
        self.maxConservationResidual = maxConservationResidual
    }
}

private struct TileBounds: Sendable {
    let qStart: Int
    let qEnd: Int
    let kStart: Int
    let kEnd: Int
}

private struct AttentionTilePlan: Sendable {
    let batch: Int
    let heads: Int
    let seqQ: Int
    let seqK: Int
    let headDim: Int
    let valueDim: Int
    let scale: Float
    let config: BF16FlashBackwardConfig

    init(q: MLXArray, k: MLXArray, v: MLXArray, config: BF16FlashBackwardConfig) {
        self.batch = q.dim(0)
        self.heads = q.dim(1)
        self.seqQ = q.dim(2)
        self.seqK = k.dim(2)
        self.headDim = q.dim(3)
        self.valueDim = v.dim(3)
        self.scale = config.resolvedScale(headDim: q.dim(3))
        self.config = config
    }
}

public enum BF16FlashBackward {
    public static func forward(
        _ qkv: BF16AttentionQKV,
        config: BF16FlashBackwardConfig = BF16FlashBackwardConfig()
    ) -> BF16FlashForwardOutput {
        let qkvF = BF16AttentionQKV(q: qkv.q.asType(.float32), k: qkv.k.asType(.float32), v: qkv.v.asType(.float32))
        let plan = AttentionTilePlan(q: qkvF.q, k: qkvF.k, v: qkvF.v, config: config)
        var outBlocks: [MLXArray] = []
        var lseBlocks: [MLXArray] = []
        var qStart = 0
        while qStart < plan.seqQ {
            let qEnd = min(qStart + config.tileSizeQ, plan.seqQ)
            let (outTile, lseTile) = forwardQTile(qkvF: qkvF, qRange: qStart ..< qEnd, plan: plan)
            outBlocks.append(outTile)
            lseBlocks.append(lseTile)
            qStart = qEnd
        }
        return BF16FlashForwardOutput(
            output: concatenated(outBlocks, axis: 2).asType(.bfloat16),
            logSumExp: concatenated(lseBlocks, axis: 2).asType(.float32)
        )
    }

    public static func backwardCorrected(
        _ qkv: BF16AttentionQKV,
        forward: BF16FlashForwardOutput,
        dOutput: MLXArray,
        config: BF16FlashBackwardConfig = BF16FlashBackwardConfig()
    ) -> BF16FlashGradients {
        let qkvF = BF16AttentionQKV(q: qkv.q.asType(.float32), k: qkv.k.asType(.float32), v: qkv.v.asType(.float32))
        let dOF = dOutput.asType(.float32)
        let lseF = forward.logSumExp.asType(.float32)
        let plan = AttentionTilePlan(q: qkvF.q, k: qkvF.k, v: qkvF.v, config: config)
        let rowD = config.enforceConservation
            ? computeConservationRowD(qkvF: qkvF, dOF: dOF, lseF: lseF, plan: plan)
            : sum(dOF * forward.output.asType(.float32), axis: -1, keepDims: true)
        return accumulateBackwardFP32(qkvF: qkvF, dOF: dOF, lseF: lseF, rowD: rowD, plan: plan)
    }

    public static func backwardNaiveBF16(
        _ qkv: BF16AttentionQKV,
        forward: BF16FlashForwardOutput,
        dOutput: MLXArray,
        config: BF16FlashBackwardConfig = BF16FlashBackwardConfig()
    ) -> BF16FlashGradients {
        let qkvB = BF16AttentionQKV(q: qkv.q.asType(.bfloat16), k: qkv.k.asType(.bfloat16), v: qkv.v.asType(.bfloat16))
        let oB = forward.output.asType(.bfloat16)
        let dOB = dOutput.asType(.bfloat16)
        let lseB = forward.logSumExp.asType(.bfloat16)
        let rowDB = sum((dOB * oB).asType(.bfloat16), axis: -1, keepDims: true).asType(.bfloat16)
        let plan = AttentionTilePlan(q: qkvB.q, k: qkvB.k, v: qkvB.v, config: config)
        return accumulateBackwardNaiveBF16(qkvB: qkvB, dOB: dOB, lseB: lseB, rowDB: rowDB, plan: plan)
    }

    public static func backwardFP32Reference(
        _ qkv: BF16AttentionQKV,
        dOutput: MLXArray,
        config: BF16FlashBackwardConfig = BF16FlashBackwardConfig()
    ) -> BF16FlashGradients {
        let qF = qkv.q.asType(.float32)
        let kF = qkv.k.asType(.float32)
        let vF = qkv.v.asType(.float32)
        let dOF = dOutput.asType(.float32)
        let scale = config.resolvedScale(headDim: qF.dim(3))
        let (_, grads) = valueAndGrad({ (inputs: [MLXArray]) -> [MLXArray] in
            var scores = matmul(inputs[0], inputs[1].transposed(0, 1, 3, 2)) * scale
            if config.causal {
                let bounds = TileBounds(qStart: 0, qEnd: scores.dim(2), kStart: 0, kEnd: scores.dim(3))
                scores = MLX.where(causalAllowedMask(bounds), scores, MLXArray(-Float.infinity))
            }
            let out = matmul(softmax(scores, axis: -1), inputs[2])
            return [(out * dOF).sum()]
        }, argumentNumbers: [0, 1, 2])([qF, kF, vF])
        eval(grads[0], grads[1], grads[2])
        return BF16FlashGradients(dQ: grads[0], dK: grads[1], dV: grads[2], maxConservationResidual: 0)
    }

    public static func relativeErrorReport(
        candidate: BF16FlashGradients,
        reference: BF16FlashGradients
    ) -> BF16FlashErrorReport {
        BF16FlashErrorReport(
            dQRelativeError: relativeL2Error(candidate.dQ, reference.dQ),
            dKRelativeError: relativeL2Error(candidate.dK, reference.dK),
            dVRelativeError: relativeL2Error(candidate.dV, reference.dV),
            maxConservationResidual: candidate.maxConservationResidual
        )
    }

    private static func relativeL2Error(_ approx: MLXArray, _ exact: MLXArray) -> Float {
        let a = approx.asType(.float32)
        let e = exact.asType(.float32)
        let ratio = sqrt(sum(square(a - e))) / maximum(sqrt(sum(square(e))), MLXArray(Float(1e-12)))
        eval(ratio)
        return ratio.item(Float.self)
    }
}

extension BF16FlashBackward {
    fileprivate static func causalAllowedMask(_ bounds: TileBounds) -> MLXArray {
        let qIdx = MLXArray(Int32(bounds.qStart) ..< Int32(bounds.qEnd)).reshaped([1, 1, bounds.qEnd - bounds.qStart, 1])
        let kIdx = MLXArray(Int32(bounds.kStart) ..< Int32(bounds.kEnd)).reshaped([1, 1, 1, bounds.kEnd - bounds.kStart])
        return kIdx .<= qIdx
    }

    fileprivate static func maskedTileScores(
        qTile: MLXArray,
        kTile: MLXArray,
        plan: AttentionTilePlan,
        bounds: TileBounds
    ) -> (scores: MLXArray, mask: MLXArray?) {
        var scores = matmul(qTile, kTile.transposed(0, 1, 3, 2)) * plan.scale
        guard plan.config.causal else { return (scores, nil) }
        let mask = causalAllowedMask(bounds)
        scores = MLX.where(mask, scores, MLXArray(-Float.infinity))
        return (scores, mask)
    }

    fileprivate static func forwardQTile(
        qkvF: BF16AttentionQKV,
        qRange: Range<Int>,
        plan: AttentionTilePlan
    ) -> (outTile: MLXArray, lseTile: MLXArray) {
        let qTile = qkvF.q[0..., 0..., qRange, 0...]
        let qLen = qRange.count
        var m = MLXArray.full([plan.batch, plan.heads, qLen, 1], values: MLXArray(-Float.infinity))
        var l = MLXArray.zeros([plan.batch, plan.heads, qLen, 1], dtype: .float32)
        var acc = MLXArray.zeros([plan.batch, plan.heads, qLen, plan.valueDim], dtype: .float32)
        var kStart = 0
        while kStart < plan.seqK {
            let kEnd = min(kStart + plan.config.tileSizeKV, plan.seqK)
            if plan.config.causal && kStart > qRange.upperBound - 1 { break }
            let kTile = qkvF.k[0..., 0..., kStart ..< kEnd, 0...]
            let vTile = qkvF.v[0..., 0..., kStart ..< kEnd, 0...]
            let bounds = TileBounds(qStart: qRange.lowerBound, qEnd: qRange.upperBound, kStart: kStart, kEnd: kEnd)
            let (scores, _) = maskedTileScores(qTile: qTile, kTile: kTile, plan: plan, bounds: bounds)
            let newM = maximum(m, MLX.max(scores, axis: -1, keepDims: true))
            let alpha = MLX.where(isFinite(m), exp(m - newM), MLXArray(Float(0)))
            let pTile = MLX.where(isFinite(scores), exp(scores - newM), MLXArray(Float(0)))
            l = l * alpha + sum(pTile, axis: -1, keepDims: true)
            acc = acc * alpha + matmul(pTile, vTile)
            m = newM
            kStart = kEnd
        }
        let safeL = maximum(l, MLXArray(Float(1e-12)))
        return (acc / safeL, m + log(safeL))
    }

    fileprivate static func computeConservationRowD(
        qkvF: BF16AttentionQKV,
        dOF: MLXArray,
        lseF: MLXArray,
        plan: AttentionTilePlan
    ) -> MLXArray {
        var dBlocks: [MLXArray] = []
        var qStart = 0
        while qStart < plan.seqQ {
            let qEnd = min(qStart + plan.config.tileSizeQ, plan.seqQ)
            let qTile = qkvF.q[0..., 0..., qStart ..< qEnd, 0...]
            let dOTile = dOF[0..., 0..., qStart ..< qEnd, 0...]
            let lseTile = lseF[0..., 0..., qStart ..< qEnd, 0...]
            var num = MLXArray.zeros([plan.batch, plan.heads, qEnd - qStart, 1], dtype: .float32)
            var den = MLXArray.zeros([plan.batch, plan.heads, qEnd - qStart, 1], dtype: .float32)
            var kStart = 0
            while kStart < plan.seqK {
                let kEnd = min(kStart + plan.config.tileSizeKV, plan.seqK)
                if plan.config.causal && kStart > qEnd - 1 { break }
                let kTile = qkvF.k[0..., 0..., kStart ..< kEnd, 0...]
                let vTile = qkvF.v[0..., 0..., kStart ..< kEnd, 0...]
                let bounds = TileBounds(qStart: qStart, qEnd: qEnd, kStart: kStart, kEnd: kEnd)
                let (scores, mask) = maskedTileScores(qTile: qTile, kTile: kTile, plan: plan, bounds: bounds)
                var pTile = exp(scores - lseTile)
                if let mask { pTile = MLX.where(mask, pTile, MLXArray(Float(0))) }
                num = num + sum(pTile * matmul(dOTile, vTile.transposed(0, 1, 3, 2)), axis: -1, keepDims: true)
                den = den + sum(pTile, axis: -1, keepDims: true)
                kStart = kEnd
            }
            dBlocks.append(num / maximum(den, MLXArray(Float(1e-12))))
            qStart = qEnd
        }
        return concatenated(dBlocks, axis: 2)
    }
}

extension BF16FlashBackward {
    fileprivate static func accumulateBackwardFP32(
        qkvF: BF16AttentionQKV,
        dOF: MLXArray,
        lseF: MLXArray,
        rowD: MLXArray,
        plan: AttentionTilePlan
    ) -> BF16FlashGradients {
        var dQBlocks: [MLXArray] = []
        var dKBlocks = makeZeroKVBlocks(plan: plan, dim: plan.headDim, dtype: .float32)
        var dVBlocks = makeZeroKVBlocks(plan: plan, dim: plan.valueDim, dtype: .float32)
        var residualBlocks: [MLXArray] = []
        var qStart = 0
        while qStart < plan.seqQ {
            let qEnd = min(qStart + plan.config.tileSizeQ, plan.seqQ)
            let qTile = qkvF.q[0..., 0..., qStart ..< qEnd, 0...]
            let dOTile = dOF[0..., 0..., qStart ..< qEnd, 0...]
            let lseTile = lseF[0..., 0..., qStart ..< qEnd, 0...]
            let dTile = rowD[0..., 0..., qStart ..< qEnd, 0...]
            var dQTile = MLXArray.zeros([plan.batch, plan.heads, qEnd - qStart, plan.headDim], dtype: .float32)
            var dSRowSum = MLXArray.zeros([plan.batch, plan.heads, qEnd - qStart, 1], dtype: .float32)
            var kvIdx = 0
            var kStart = 0
            while kStart < plan.seqK {
                let kEnd = min(kStart + plan.config.tileSizeKV, plan.seqK)
                if !(plan.config.causal && kStart > qEnd - 1) {
                    let kTile = qkvF.k[0..., 0..., kStart ..< kEnd, 0...]
                    let vTile = qkvF.v[0..., 0..., kStart ..< kEnd, 0...]
                    let bounds = TileBounds(qStart: qStart, qEnd: qEnd, kStart: kStart, kEnd: kEnd)
                    let (scores, mask) = maskedTileScores(qTile: qTile, kTile: kTile, plan: plan, bounds: bounds)
                    var pTile = exp(scores - lseTile)
                    if let mask { pTile = MLX.where(mask, pTile, MLXArray(Float(0))) }
                    let dSTile = pTile * (matmul(dOTile, vTile.transposed(0, 1, 3, 2)) - dTile)
                    dSRowSum = dSRowSum + sum(dSTile, axis: -1, keepDims: true)
                    dQTile = dQTile + matmul(dSTile, kTile) * plan.scale
                    dKBlocks[kvIdx] = dKBlocks[kvIdx] + matmul(dSTile.transposed(0, 1, 3, 2), qTile) * plan.scale
                    dVBlocks[kvIdx] = dVBlocks[kvIdx] + matmul(pTile.transposed(0, 1, 3, 2), dOTile)
                }
                kStart = kEnd
                kvIdx += 1
            }
            dQBlocks.append(dQTile)
            residualBlocks.append(abs(dSRowSum))
            qStart = qEnd
        }
        return finalizeGradients(dQBlocks: dQBlocks, dKBlocks: dKBlocks, dVBlocks: dVBlocks, residuals: residualBlocks)
    }

    fileprivate static func accumulateBackwardNaiveBF16(
        qkvB: BF16AttentionQKV,
        dOB: MLXArray,
        lseB: MLXArray,
        rowDB: MLXArray,
        plan: AttentionTilePlan
    ) -> BF16FlashGradients {
        let scaleB = MLXArray(plan.scale).asType(.bfloat16)
        var dQBlocks: [MLXArray] = []
        var dKBlocks = makeZeroKVBlocks(plan: plan, dim: plan.headDim, dtype: .bfloat16)
        var dVBlocks = makeZeroKVBlocks(plan: plan, dim: plan.valueDim, dtype: .bfloat16)
        var residualBlocks: [MLXArray] = []
        var qStart = 0
        while qStart < plan.seqQ {
            let qEnd = min(qStart + plan.config.tileSizeQ, plan.seqQ)
            let qTile = qkvB.q[0..., 0..., qStart ..< qEnd, 0...]
            let dOTile = dOB[0..., 0..., qStart ..< qEnd, 0...]
            let lseTile = lseB[0..., 0..., qStart ..< qEnd, 0...]
            let dTile = rowDB[0..., 0..., qStart ..< qEnd, 0...]
            var dQTile = MLXArray.zeros([plan.batch, plan.heads, qEnd - qStart, plan.headDim], dtype: .bfloat16)
            var dSRowSum = MLXArray.zeros([plan.batch, plan.heads, qEnd - qStart, 1], dtype: .float32)
            var kvIdx = 0
            var kStart = 0
            while kStart < plan.seqK {
                let kEnd = min(kStart + plan.config.tileSizeKV, plan.seqK)
                if !(plan.config.causal && kStart > qEnd - 1) {
                    let kTile = qkvB.k[0..., 0..., kStart ..< kEnd, 0...]
                    let vTile = qkvB.v[0..., 0..., kStart ..< kEnd, 0...]
                    var scores = (matmul(qTile, kTile.transposed(0, 1, 3, 2)) * scaleB).asType(.bfloat16)
                    let mask: MLXArray? = plan.config.causal
                        ? causalAllowedMask(TileBounds(qStart: qStart, qEnd: qEnd, kStart: kStart, kEnd: kEnd))
                        : nil
                    if let mask { scores = MLX.where(mask, scores, MLXArray(-Float.infinity).asType(.bfloat16)) }
                    var pTile = exp(scores - lseTile).asType(.bfloat16)
                    if let mask { pTile = MLX.where(mask, pTile, MLXArray(Float(0)).asType(.bfloat16)) }
                    let dSTile = (pTile * (matmul(dOTile, vTile.transposed(0, 1, 3, 2)).asType(.bfloat16) - dTile)).asType(.bfloat16)
                    dSRowSum = dSRowSum + sum(dSTile.asType(.float32), axis: -1, keepDims: true)
                    dQTile = (dQTile + (matmul(dSTile, kTile) * scaleB).asType(.bfloat16)).asType(.bfloat16)
                    dKBlocks[kvIdx] = (dKBlocks[kvIdx] + (matmul(dSTile.transposed(0, 1, 3, 2), qTile) * scaleB).asType(.bfloat16)).asType(.bfloat16)
                    dVBlocks[kvIdx] = (dVBlocks[kvIdx] + matmul(pTile.transposed(0, 1, 3, 2), dOTile).asType(.bfloat16)).asType(.bfloat16)
                }
                kStart = kEnd
                kvIdx += 1
            }
            dQBlocks.append(dQTile)
            residualBlocks.append(abs(dSRowSum))
            qStart = qEnd
        }
        return finalizeGradients(dQBlocks: dQBlocks, dKBlocks: dKBlocks, dVBlocks: dVBlocks, residuals: residualBlocks)
    }

    private static func makeZeroKVBlocks(plan: AttentionTilePlan, dim: Int, dtype: DType) -> [MLXArray] {
        var blocks: [MLXArray] = []
        var kStart = 0
        while kStart < plan.seqK {
            let kEnd = min(kStart + plan.config.tileSizeKV, plan.seqK)
            blocks.append(MLXArray.zeros([plan.batch, plan.heads, kEnd - kStart, dim], dtype: dtype))
            kStart = kEnd
        }
        return blocks
    }

    private static func finalizeGradients(
        dQBlocks: [MLXArray],
        dKBlocks: [MLXArray],
        dVBlocks: [MLXArray],
        residuals: [MLXArray]
    ) -> BF16FlashGradients {
        let dQ = concatenated(dQBlocks, axis: 2).asType(.float32)
        let dK = concatenated(dKBlocks, axis: 2).asType(.float32)
        let dV = concatenated(dVBlocks, axis: 2).asType(.float32)
        let maxRes = concatenated(residuals, axis: 2).max()
        eval(dQ, dK, dV, maxRes)
        return BF16FlashGradients(dQ: dQ, dK: dK, dV: dV, maxConservationResidual: maxRes.item(Float.self))
    }
}
