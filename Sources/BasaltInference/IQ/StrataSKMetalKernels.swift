import Foundation
import MLX

public enum StrataSKMetalKernels {
    private static let unrotKernel = MLXFast.metalKernel(
        name: "strata_unrot_f16",
        inputNames: ["w"],
        outputNames: ["out"],
        source: StrataSKMetalShaders.unrotateDenseSource,
        header: StrataSKMetalShaders.fwhtHeader,
        ensureRowContiguous: true
    )

    private static let actSxdFWHTKernel = MLXFast.metalKernel(
        name: "strata_sk_moe_act_sxd_fwht",
        inputNames: ["gate", "up", "sxd", "expert_ids", "dims"],
        outputNames: ["out"],
        source: StrataSKMetalShaders.moeActSxdFWHTSource,
        header: StrataSKMetalShaders.fwhtHeader,
        ensureRowContiguous: true
    )

    private static let denseMatvecKernel = MLXFast.metalKernel(
        name: "strata_sk_dense_rot_matvec",
        inputNames: ["weights", "x", "dims"],
        outputNames: ["out"],
        source: StrataSKMetalShaders.rotatedDenseMatvecSource,
        header: BasaltSKSuperblockMoEMSL.header,
        ensureRowContiguous: true
    )

    public static func fwht128(_ x: MLXArray, useMetal: Bool = true) -> MLXArray {
        BasaltMetalSubstrate.fwht128(x, useMetal: useMetal)
    }

    public static func unrotateDense(_ weights: MLXArray, useMetal: Bool = true) -> MLXArray {
        let count = weights.size
        guard count > 0, count.isMultiple(of: 128) else { return weights }
        let f32 = weights.asType(.float32)
        guard useMetal, Device.defaultDevice() == .gpu else {
            return fwht128(f32, useMetal: false)
        }
        let threads = count / 4
        let out = unrotKernel(
            [f32.reshaped([-1])],
            template: [("N", count)],
            grid: (threads, 1, 1),
            threadGroup: (min(threads, 128), 1, 1),
            outputShapes: [[count]],
            outputDTypes: [.float32]
        )[0]
        return out.reshaped(weights.shape)
    }

    public static func applySwiGLUSxdFWHT(
        gate: MLXArray,
        up: MLXArray,
        sxd: MLXArray?,
        expertIDs: MLXArray,
        applyFWHT: Bool = true,
        useMetal: Bool = true
    ) -> MLXArray {
        let rows = gate.dim(0)
        let hiddenDim = gate.dim(1)
        guard rows > 0, hiddenDim > 0 else {
            return MLXArray.zeros([rows, hiddenDim], dtype: .float32)
        }
        guard useMetal, Device.defaultDevice() == .gpu, hiddenDim.isMultiple(of: 128) else {
            return cpuApplySwiGLUSxdFWHT(gate: gate, up: up, sxd: sxd, expertIDs: expertIDs, applyFWHT: applyFWHT)
        }
        let sxdTensor = (sxd ?? MLXArray.ones([max(1, expertIDs.size), hiddenDim], dtype: .float32)).asType(.float32)
        let dims = MLXArray([UInt32(rows), UInt32(hiddenDim), sxd != nil ? 1 : 0, applyFWHT ? 1 : 0])
        let gx = max(1, ((hiddenDim / 128) + 3) / 4)
        return actSxdFWHTKernel(
            [gate.asType(.float32), up.asType(.float32), sxdTensor, expertIDs.asType(.int32), dims],
            template: [("N", rows * hiddenDim)],
            grid: (gx * 128, rows, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[rows, hiddenDim]],
            outputDTypes: [.float32]
        )[0]
    }

    public struct MatvecOptions: Sendable {
        public var applyInputFWHT128: Bool
        public var useMetal: Bool

        public init(applyInputFWHT128: Bool = true, useMetal: Bool = true) {
            self.applyInputFWHT128 = applyInputFWHT128
            self.useMetal = useMetal
        }
    }

    public static func rotatedDenseMatvec(
        weightsBytes: MLXArray,
        code: SKCode,
        rows: Int,
        cols: Int,
        x: MLXArray,
        options: MatvecOptions = .init()
    ) -> MLXArray {
        let tokens = x.dim(0)
        guard tokens > 0, rows > 0, cols > 0, cols.isMultiple(of: 256) else {
            return MLXArray.zeros([max(0, tokens), max(0, rows)], dtype: x.dtype)
        }
        let xPrepared = options.applyInputFWHT128 ? fwht128(x.asType(.float32), useMetal: options.useMetal) : x.asType(.float32)
        guard options.useMetal, Device.defaultDevice() == .gpu else {
            return cpuDenseMatvec(weightsBytes: weightsBytes, code: code, rows: rows, cols: cols, xRot: xPrepared, dtype: x.dtype)
        }
        let dims = MLXArray([UInt32(rows), UInt32(cols), UInt32(code.rawValue), 0])
        let gx = (rows + 3) / 4
        return denseMatvecKernel(
            [weightsBytes.asType(.uint8), xPrepared, dims],
            template: [("OutT", x.dtype), ("N", tokens * rows)],
            grid: (gx * 128, tokens, 1),
            threadGroup: (128, 1, 1),
            outputShapes: [[tokens, rows]],
            outputDTypes: [x.dtype]
        )[0]
    }

    public static func moeForward(_ req: SKMoERequest, useMetal: Bool = true) -> MLXArray {
        BasaltSKSuperblockMoEKernel.forward(req, useMetal: useMetal)
    }

    private static func cpuApplySwiGLUSxdFWHT(
        gate: MLXArray,
        up: MLXArray,
        sxd: MLXArray?,
        expertIDs: MLXArray,
        applyFWHT: Bool
    ) -> MLXArray {
        let rows = gate.dim(0)
        let hiddenDim = gate.dim(1)
        let g = gate.asType(.float32)
        let u = up.asType(.float32)
        eval(g, u)
        let gArr = g.asArray(Float.self)
        let uArr = u.asArray(Float.self)
        let eidArr: [Int32]
        let sxdArr: [Float]
        if let sxd {
            let ids = expertIDs.asType(.int32)
            let s = sxd.asType(.float32)
            eval(ids, s)
            eidArr = ids.asArray(Int32.self)
            sxdArr = s.asArray(Float.self)
        } else {
            eidArr = []
            sxdArr = []
        }
        var act = [Float](repeating: 0, count: rows * hiddenDim)
        for r in 0 ..< rows {
            let eid = r < eidArr.count ? Int(eidArr[r]) : -1
            for h in 0 ..< hiddenDim {
                let gv = gArr[r * hiddenDim + h]
                let sig = 1.0 / (1.0 + exp(-gv))
                var v = (gv * sig) * uArr[r * hiddenDim + h]
                if !sxdArr.isEmpty, eid >= 0, (eid + 1) * hiddenDim <= sxdArr.count {
                    let sd = sxdArr[eid * hiddenDim + h]
                    v = sd != 0 ? (v / sd) : 0
                }
                act[r * hiddenDim + h] = v
            }
        }
        let actMat = MLXArray(act, [rows, hiddenDim])
        return applyFWHT && hiddenDim.isMultiple(of: 128) ? fwht128(actMat, useMetal: false) : actMat
    }

    private static func cpuDenseMatvec(
        weightsBytes: MLXArray,
        code: SKCode,
        rows: Int,
        cols: Int,
        xRot: MLXArray,
        dtype: DType
    ) -> MLXArray {
        let tokens = xRot.dim(0)
        eval(weightsBytes, xRot)
        let raw = weightsBytes.asArray(UInt8.self)
        let w = SKSuperblockCodec.dequantizeMatrix(raw, rows: rows, cols: cols, code: code)
        let xArr = xRot.asArray(Float.self)
        var out = [Float](repeating: 0, count: tokens * rows)
        for t in 0 ..< tokens {
            for r in 0 ..< rows {
                var acc: Float = 0
                for c in 0 ..< cols {
                    acc += w[r * cols + c] * xArr[t * cols + c]
                }
                out[t * rows + r] = acc
            }
        }
        return MLXArray(out, [tokens, rows]).asType(dtype)
    }
}
