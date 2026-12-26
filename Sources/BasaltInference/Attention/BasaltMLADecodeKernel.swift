import BasaltCore
import Foundation
import MLX

package enum BasaltMLADecodeKernel {
    package static let disableEnvKey = "BASALT_DISABLE_MLA_DECODE_KERNEL"
    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    package static let maxLatentDim = 512
    package static let maxRopeDim = 128
    package static let singlePassLimit = 512
    package static let maxSplits = 16

    package static var isDisabled: Bool {
        BasaltEnvironment.processValues[disableEnvKey] == "1"
    }

    package static func canUse(
        qAbs: MLXArray,
        qPe: MLXArray,
        latent: MLXArray,
        pe: MLXArray,
        scale: Float
    ) -> Bool {
        guard !isDisabled,
              Device.defaultDevice() == .gpu,
              scale.isFinite,
              supportedDTypes.contains(qAbs.dtype),
              qAbs.dtype == qPe.dtype,
              qAbs.dtype == latent.dtype,
              qAbs.dtype == pe.dtype,
              qAbs.ndim == 4, qPe.ndim == 4, latent.ndim == 4, pe.ndim == 4,
              qAbs.dim(2) == 1, qPe.dim(2) == 1,
              latent.dim(1) == 1, pe.dim(1) == 1
        else { return false }
        let (batch, heads, dk) = (qAbs.dim(0), qAbs.dim(1), qAbs.dim(3))
        let (dr, kvLen) = (qPe.dim(3), latent.dim(2))
        let limit = Int(Int32.max)
        let bh = batch.multipliedReportingOverflow(by: heads)
        guard batch > 0, heads > 0, kvLen > 0,
              dk > 0, dk <= maxLatentDim,
              dr > 0, dr <= maxRopeDim,
              batch <= limit, heads <= limit, kvLen <= limit,
              !bh.overflow, bh.partialValue <= limit
        else { return false }
        return qPe.shape == [batch, heads, 1, dr]
            && latent.shape == [batch, 1, kvLen, dk]
            && pe.shape == [batch, 1, kvLen, dr]
    }

    package static func run(
        qAbs: MLXArray,
        qPe: MLXArray,
        latent: MLXArray,
        pe: MLXArray,
        scale: Float
    ) -> MLXArray {
        let params = MLXArray([scale, 0, 0, 0, 0, 0, 0, 0])
        if latent.dim(2) <= singlePassLimit {
            return runSinglePass(qAbs: qAbs, qPe: qPe, latent: latent, pe: pe, params: params)
        }
        return runSplitKV(qAbs: qAbs, qPe: qPe, latent: latent, pe: pe, params: params)
    }

    private static func runSinglePass(
        qAbs: MLXArray,
        qPe: MLXArray,
        latent: MLXArray,
        pe: MLXArray,
        params: MLXArray
    ) -> MLXArray {
        let (batch, heads, dk) = (qAbs.dim(0), qAbs.dim(1), qAbs.dim(3))
        let (dr, kvLen) = (qPe.dim(3), latent.dim(2))
        let dtype = qAbs.dtype
        let headsPerTG = min(2, heads)
        let groups = (heads + headsPerTG - 1) / headsPerTG
        let useVec4 = dk >= 128 && dk.isMultiple(of: 128) && dr >= 64 && dr.isMultiple(of: 64)
        let chunksL = useVec4 ? (dk / 128) : max(1, (dk + 31) / 32)
        let chunksR = useVec4 ? ((dr + 127) / 128) : max(1, (dr + 31) / 32)
        let nsg = kvLen >= 32 ? 4 : 1
        let meta = MLXArray([Int32(batch), Int32(heads), Int32(kvLen), Int32(dk), Int32(dr), Int32(1), 0, 0])
        let kernel = useVec4 ? mlaSingleVec4Kernel : mlaSingleScalarKernel
        return kernel(
            [qAbs, qPe, latent, pe, meta, params],
            template: [
                ("InT", dtype), ("CHUNKS_L", chunksL), ("CHUNKS_R", chunksR),
                ("NSG", nsg), ("G_TG", headsPerTG),
            ],
            grid: (nsg * 32, groups, batch),
            threadGroup: (nsg * 32, 1, 1),
            outputShapes: [[batch, heads, 1, dk]],
            outputDTypes: [dtype]
        )[0]
    }

    private static func runSplitKV(
        qAbs: MLXArray,
        qPe: MLXArray,
        latent: MLXArray,
        pe: MLXArray,
        params: MLXArray
    ) -> MLXArray {
        let (batch, heads, dk) = (qAbs.dim(0), qAbs.dim(1), qAbs.dim(3))
        let (dr, kvLen) = (qPe.dim(3), latent.dim(2))
        let dtype = qAbs.dtype
        let headsPerTG = min(2, heads)
        let groups = (heads + headsPerTG - 1) / headsPerTG
        let useVec4 = dk >= 128 && dk.isMultiple(of: 128) && dr >= 64 && dr.isMultiple(of: 64)
        let chunksL = useVec4 ? (dk / 128) : max(1, (dk + 31) / 32)
        let chunksR = useVec4 ? ((dr + 127) / 128) : max(1, (dr + 31) / 32)
        let splits = min(maxSplits, max(2, (kvLen + 255) / 256))
        let nsg = 4
        let meta = MLXArray([Int32(batch), Int32(heads), Int32(kvLen), Int32(dk), Int32(dr), Int32(splits), 0, 0])
        let p1Kernel = useVec4 ? mlaSplitP1Vec4Kernel : mlaSplitP1ScalarKernel
        let parts = p1Kernel(
            [qAbs, qPe, latent, pe, meta, params],
            template: [
                ("InT", dtype), ("CHUNKS_L", chunksL), ("CHUNKS_R", chunksR),
                ("NSG", nsg), ("G_TG", headsPerTG),
            ],
            grid: (nsg * 32, groups, batch * splits),
            threadGroup: (nsg * 32, 1, 1),
            outputShapes: [[batch, heads, splits], [batch, heads, splits], [batch, heads, splits, dk]],
            outputDTypes: [.float32, .float32, .float32]
        )
        return mlaSplitP2Kernel(
            [parts[0], parts[1], parts[2], meta],
            template: [("InT", dtype), ("CHUNKS_L", max(1, (dk + 31) / 32))],
            grid: (32, heads, batch),
            threadGroup: (32, 1, 1),
            outputShapes: [[batch, heads, 1, dk]],
            outputDTypes: [dtype]
        )[0]
    }
}

private let mlaSingleVec4Kernel = MLXFast.metalKernel(
    name: "basalt_mla_decode_single_vec4",
    inputNames: ["q_abs", "q_pe", "latent", "pe", "meta", "params"],
    outputNames: ["out"],
    source: BasaltMLADecodeMSL.singleVec4Source,
    header: BasaltMLADecodeMSL.header,
    ensureRowContiguous: false
)

private let mlaSingleScalarKernel = MLXFast.metalKernel(
    name: "basalt_mla_decode_single_scalar",
    inputNames: ["q_abs", "q_pe", "latent", "pe", "meta", "params"],
    outputNames: ["out"],
    source: BasaltMLADecodeMSL.singleScalarSource,
    header: BasaltMLADecodeMSL.header,
    ensureRowContiguous: false
)

private let mlaSplitP1Vec4Kernel = MLXFast.metalKernel(
    name: "basalt_mla_decode_split_p1_vec4",
    inputNames: ["q_abs", "q_pe", "latent", "pe", "meta", "params"],
    outputNames: ["part_m", "part_l", "part_o"],
    source: BasaltMLADecodeMSL.splitP1Vec4Source,
    header: BasaltMLADecodeMSL.header,
    ensureRowContiguous: false
)

private let mlaSplitP1ScalarKernel = MLXFast.metalKernel(
    name: "basalt_mla_decode_split_p1_scalar",
    inputNames: ["q_abs", "q_pe", "latent", "pe", "meta", "params"],
    outputNames: ["part_m", "part_l", "part_o"],
    source: BasaltMLADecodeMSL.splitP1ScalarSource,
    header: BasaltMLADecodeMSL.header,
    ensureRowContiguous: false
)

private let mlaSplitP2Kernel = MLXFast.metalKernel(
    name: "basalt_mla_decode_split_p2",
    inputNames: ["part_m", "part_l", "part_o", "meta"],
    outputNames: ["out"],
    source: BasaltMLADecodeMSL.splitP2Source,
    header: BasaltMLADecodeMSL.header,
    ensureRowContiguous: true
)
