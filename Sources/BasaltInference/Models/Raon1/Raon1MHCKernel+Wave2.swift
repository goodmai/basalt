import Foundation
import MLX

public struct Raon1HCProjectionWeights {
    public let wDown: MLXArray
    public let wInject: MLXArray
    public let normW: MLXArray

    public init(wDown: MLXArray, wInject: MLXArray, normW: MLXArray) {
        self.wDown = wDown; self.wInject = wInject; self.normW = normW
    }
}

public struct Raon1HCMoECombineInputs {
    public let expertOutputs: MLXArray
    public let expertPlan: MLXArray
    public let sharedOutput: MLXArray
    public let sharedGate: MLXArray
    public let topK: Int

    public init(
        expertOutputs: MLXArray, expertPlan: MLXArray,
        sharedOutput: MLXArray, sharedGate: MLXArray, topK: Int
    ) {
        self.expertOutputs = expertOutputs; self.expertPlan = expertPlan
        self.sharedOutput = sharedOutput; self.sharedGate = sharedGate; self.topK = topK
    }
}

public struct Raon1HCFusedDownOptions: Sendable, Equatable {
    public let applyUpdate: Bool
    public let eps: Float

    public init(applyUpdate: Bool = true, eps: Float = 1e-6) {
        self.applyUpdate = applyUpdate; self.eps = eps
    }
}

public struct Raon1HCFusedDownRequest {
    public let weights: Raon1HCProjectionWeights
    public let rIn: MLXArray
    public let bo: MLXArray
    public let dPrev: MLXArray
    public let moeCombine: Raon1HCMoECombineInputs?
    public let options: Raon1HCFusedDownOptions

    public var wDown: MLXArray { weights.wDown }
    public var wInject: MLXArray { weights.wInject }
    public var normW: MLXArray { weights.normW }
    public var applyUpdate: Bool { options.applyUpdate }
    public var combineMoE: Bool { moeCombine != nil }
    public var expertOutputs: MLXArray? { moeCombine?.expertOutputs }
    public var expertPlan: MLXArray? { moeCombine?.expertPlan }
    public var sharedOutput: MLXArray? { moeCombine?.sharedOutput }
    public var sharedGate: MLXArray? { moeCombine?.sharedGate }
    public var topK: Int { moeCombine?.topK ?? 0 }
    public var eps: Float { options.eps }

    public init(
        weights: Raon1HCProjectionWeights, rIn: MLXArray, bo: MLXArray, dPrev: MLXArray,
        moeCombine: Raon1HCMoECombineInputs? = nil, options: Raon1HCFusedDownOptions = Raon1HCFusedDownOptions()
    ) {
        self.weights = weights; self.rIn = rIn; self.bo = bo; self.dPrev = dPrev
        self.moeCombine = moeCombine; self.options = options
    }
}

public struct Raon1HCFusedDownResult {
    public let d: MLXArray
    public let rOut: MLXArray
    public let rsOut: MLXArray
}

public struct Raon1Hy4FlashMixConfig: Sendable, Equatable {
    public let hcEps: Float
    public let hcMag: Float
    public let normEps: Float
    public let postGate: Bool

    public init(hcEps: Float = 0.0, hcMag: Float = 2.0, normEps: Float = 1e-6, postGate: Bool = true) {
        self.hcEps = hcEps; self.hcMag = hcMag; self.normEps = normEps; self.postGate = postGate
    }
}

public struct Raon1Hy4FlashMixNormRequest {
    public let x: MLXArray
    public let mixes: MLXArray
    public let scale: MLXArray
    public let base: MLXArray
    public let normW: MLXArray
    public let config: Raon1Hy4FlashMixConfig

    public var hcEps: Float { config.hcEps }
    public var hcMag: Float { config.hcMag }
    public var normEps: Float { config.normEps }
    public var postGate: Bool { config.postGate }

    public init(
        x: MLXArray, mixes: MLXArray, scale: MLXArray, base: MLXArray,
        normW: MLXArray, config: Raon1Hy4FlashMixConfig = Raon1Hy4FlashMixConfig()
    ) {
        self.x = x; self.mixes = mixes; self.scale = scale; self.base = base
        self.normW = normW; self.config = config
    }
}

public struct Raon1Hy4FlashMixNormResult {
    public let preGates: MLXArray
    public let postGates: MLXArray
    public let cur: MLXArray
    public let normed: MLXArray
}

extension Raon1MHCKernel {
    private static let fusedDownNormCombineKernel = MLXFast.metalKernel(
        name: "raon1_fused_down_norm_combine",
        inputNames: ["w_down", "w_inject", "r_in", "bo", "d_prev", "wn", "ye", "plan", "ysh", "sgv", "dims"],
        outputNames: ["d_out", "r_out", "rs_out"],
        source: Raon1MHCWave2MSL.fusedDownNormCombineSource,
        header: Raon1MHCWave2MSL.commonHeader,
        ensureRowContiguous: true
    )

    private static let hy4FlashHCMixNormKernel = MLXFast.metalKernel(
        name: "raon1_hy4_flash_hc_mix_norm",
        inputNames: ["x", "mixes", "scale", "base", "norm_w", "dims"],
        outputNames: ["pre_out", "post_out", "cur_out", "norm_out"],
        source: Raon1MHCWave2MSL.hy4FlashHCMixNormSource,
        header: Raon1MHCWave2MSL.commonHeader,
        ensureRowContiguous: true
    )

    private static func padMin8F32(_ array: MLXArray) -> MLXArray {
        let flat = contiguous(array.dtype == .float32 ? array : array.asType(.float32)).reshaped(-1)
        guard flat.size < 8 else { return flat }
        let pad = MLXArray.zeros([8 - flat.size], dtype: .float32)
        return flat.size == 0 ? pad : concatenated([flat, pad], axis: 0)
    }

    private static func padMin8I32(_ array: MLXArray) -> MLXArray {
        let flat = contiguous(array.dtype == .int32 ? array : array.asType(.int32)).reshaped(-1)
        guard flat.size < 8 else { return flat }
        let pad = MLXArray.zeros([8 - flat.size], dtype: .int32)
        return flat.size == 0 ? pad : concatenated([flat, pad], axis: 0)
    }

    public static func fusedDownNormCombine(
        _ req: Raon1HCFusedDownRequest,
        useMetal: Bool = true
    ) -> Raon1HCFusedDownResult {
        let (tCount, hc, n) = (req.rIn.dim(0), req.rIn.dim(1), req.rIn.dim(2))
        let hcLr = req.wDown.dim(0)
        let nrows = hcLr + hc
        guard useMetal, Device.defaultDevice() == .gpu, tCount > 0, n > 0, n <= 2560 else {
            return referenceFusedDownNormCombine(req)
        }
        let wDType = req.wDown.dtype == req.wInject.dtype ? req.wDown.dtype : .float32
        let wDownC = contiguous(req.wDown.asType(wDType))
        let wInjC = contiguous(req.wInject.asType(wDType))
        let dummyF = MLXArray.zeros([8], dtype: .float32)
        let dummyI = MLXArray.zeros([8], dtype: .int32)
        let dims = MLXArray([
            UInt32(n), UInt32(hc), UInt32(hcLr), UInt32(tCount),
            req.applyUpdate ? 1 : 0, req.combineMoE ? 1 : 0,
            UInt32(max(0, req.topK)), req.eps.bitPattern,
        ])
        let rowBlocks = max(1, (nrows + 7) / 8)
        let out = fusedDownNormCombineKernel(
            [
                wDownC, wInjC, contiguous(req.rIn.asType(.float32)), contiguous(req.bo.asType(.float32)),
                padMin8F32(req.dPrev), contiguous(req.normW.asType(.float32)),
                req.expertOutputs.map(padMin8F32) ?? dummyF,
                req.expertPlan.map(padMin8I32) ?? dummyI,
                req.sharedOutput.map(padMin8F32) ?? dummyF,
                req.sharedGate.map(padMin8F32) ?? dummyF,
                dims,
            ],
            template: [("WT", wDType), ("IS_BF16", wDType == .bfloat16)],
            grid: (256 * rowBlocks, hc, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[tCount, nrows, hc], [tCount, hc, n], [tCount, hc]],
            outputDTypes: [.float32, .float32, .float32]
        )
        return Raon1HCFusedDownResult(d: out[0], rOut: out[1], rsOut: out[2])
    }

    public static func referenceFusedDownNormCombine(_ req: Raon1HCFusedDownRequest) -> Raon1HCFusedDownResult {
        let (tCount, hc, n) = (req.rIn.dim(0), req.rIn.dim(1), req.rIn.dim(2))
        let boEffective: MLXArray
        if req.combineMoE, let ye = req.expertOutputs, let plan = req.expertPlan,
           let ysh = req.sharedOutput, let sgv = req.sharedGate {
            let gathered = ye.take(plan.reshaped(tCount, req.topK), axis: 0)
            let finite = MLX.where(isFinite(gathered), gathered.asType(.float32), MLXArray(Float(0)))
            let moeSum = sum(finite, axis: 1)
            let gSh = sigmoid(sgv.asType(.float32)).reshaped(tCount, 1)
            boEffective = moeSum + gSh * ysh.asType(.float32)
        } else {
            boEffective = req.bo.asType(.float32)
        }
        var rOut = req.rIn.asType(.float32)
        if req.applyUpdate {
            let hcLr = req.wDown.dim(0)
            let dSlice = req.dPrev.asType(.float32)[0..., hcLr ..< (hcLr + hc), 0...]
            let gates = (2.0 * sigmoid(sum(dSlice, axis: -1) / Float(hc))).reshaped(tCount, hc, 1)
            rOut = rOut + gates * boEffective.reshaped(tCount, 1, n)
        }
        let rsOut = rsqrt(mean(rOut * rOut, axis: -1) + req.eps)
        let xn = rOut * req.normW.asType(.float32).reshaped(1, hc, n) * rsOut.reshaped(tCount, hc, 1)
        let wAll = concatenated([req.wDown.asType(.float32), req.wInject.asType(.float32)], axis: 0)
            .reshaped(req.wDown.dim(0) + hc, hc, n)
        let d = einsum("thn,rhn->trh", xn, wAll)
        return Raon1HCFusedDownResult(d: d, rOut: rOut, rsOut: rsOut)
    }

    public static func hy4FlashHCMixNorm(
        _ req: Raon1Hy4FlashMixNormRequest,
        useMetal: Bool = true
    ) -> Raon1Hy4FlashMixNormResult {
        let (tCount, hc, n) = (req.x.dim(0), req.x.dim(1), req.x.dim(2))
        guard useMetal, Device.defaultDevice() == .gpu, tCount > 0, n > 0, hc <= 8 else {
            return referenceHy4FlashHCMixNorm(req)
        }
        let dims = MLXArray([
            UInt32(n), UInt32(hc), UInt32(req.mixes.dim(-1)),
            req.hcEps.bitPattern, req.hcMag.bitPattern, req.normEps.bitPattern, req.postGate ? 1 : 0, 0,
        ])
        let out = hy4FlashHCMixNormKernel(
            [
                contiguous(req.x.asType(.float32)), padMin8F32(req.mixes),
                padMin8F32(req.scale), padMin8F32(req.base),
                contiguous(req.normW.asType(.float32)), dims,
            ],
            grid: (256 * tCount, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[tCount, hc], [tCount, hc], [tCount, n], [tCount, n]],
            outputDTypes: [.float32, .float32, .float32, .float32]
        )
        return Raon1Hy4FlashMixNormResult(preGates: out[0], postGates: out[1], cur: out[2], normed: out[3])
    }

    public static func referenceHy4FlashHCMixNorm(_ req: Raon1Hy4FlashMixNormRequest) -> Raon1Hy4FlashMixNormResult {
        let (tCount, hc, n) = (req.x.dim(0), req.x.dim(1), req.x.dim(2))
        let m = req.mixes.asType(.float32), sc = req.scale.asType(.float32), bs = req.base.asType(.float32)
        let pre = sigmoid(m[0..., ..<hc] * sc[0] + bs[..<hc].reshaped(1, hc)) + req.hcEps
        let post = req.postGate
            ? (sigmoid(m[0..., hc ..< (2 * hc)] * sc[1] + bs[hc ..< (2 * hc)].reshaped(1, hc)) * req.hcMag + req.hcEps)
            : MLXArray.zeros([tCount, hc], dtype: .float32)
        let cur = sum(req.x.asType(.float32) * pre.reshaped(tCount, hc, 1), axis: 1)
        let invRms = rsqrt(mean(cur * cur, axis: -1, keepDims: true) + req.normEps)
        let normed = cur * invRms * req.normW.asType(.float32).reshaped(1, n)
        return Raon1Hy4FlashMixNormResult(preGates: pre, postGates: post, cur: cur, normed: normed)
    }
}
