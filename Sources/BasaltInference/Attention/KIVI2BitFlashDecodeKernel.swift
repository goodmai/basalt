import Foundation
import MLX

package struct KIVI2BitFlashDecodeView {
    package let kPacked: MLXArray
    package let kMins: MLXArray
    package let kScales: MLXArray
    package let vPacked: MLXArray
    package let vMins: MLXArray
    package let vScales: MLXArray
    package let tokenChunkIds: MLXArray
    package let tailK: MLXArray
    package let tailV: MLXArray
    package let headDim: Int
    package let quantizedTokens: Int
    package let tailTokens: Int
    package var activeChunks: Int? = nil

    package var numChunks: Int {
        activeChunks ?? (kMins.ndim >= 3 ? kMins.dim(2) : 0)
    }
}

package enum KIVI2BitFlashDecodeKernel {
    package static let simdGroups = 8
    package static let maxHeadDim = 512
    package static let singlePassTokenLimit = 512
    package static let maxSplits = 16
    private static let supportedQDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    private static let supportedScaleDTypes: Set<DType> = [.float16, .float32]

    package static func hasValidInputs(q: MLXArray, view: KIVI2BitFlashDecodeView) -> Bool {
        hasValidRanksAndDTypes(q: q, view: view) && hasValidShapes(q: q, view: view)
    }

    package static func decodeSDPA(
        q: MLXArray,
        view: KIVI2BitFlashDecodeView,
        scale: Float
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              scale.isFinite,
              hasValidInputs(q: q, view: view) else { return nil }
        let params = MLXArray([scale, 0, 0, 0, 0, 0, 0, 0])
        if view.quantizedTokens <= singlePassTokenLimit {
            return runSinglePass(q: q, view: view, params: params)
        }
        return runSplitKV(q: q, view: view, params: params)
    }

    private struct DispatchPlan {
        let batch, numHeads, numKVHeads, headDim, packedCols: Int
        let qBufLen, cBufLen, tailBufLen, headsPerTG, totalGroups, chunks: Int
        let useVec4: Bool
    }

    private static func makePlan(q: MLXArray, view: KIVI2BitFlashDecodeView) -> DispatchPlan {
        let (batch, numHeads, headDim) = (q.dim(0), q.dim(1), q.dim(2))
        let numKVHeads = view.kPacked.dim(1)
        let gqaRatio = numHeads / numKVHeads
        let maxG = headDim <= 128 ? 4 : (headDim <= 256 ? 2 : 1)
        var headsPerTG = 1
        for candidate in stride(from: min(maxG, gqaRatio), through: 1, by: -1) where gqaRatio.isMultiple(of: candidate) {
            headsPerTG = candidate
            break
        }
        let subGroups = gqaRatio / headsPerTG
        let useVec4 = headDim >= 128 && headDim.isMultiple(of: 128)
        let chunks = useVec4 ? (headDim / 128) : max(1, (headDim + 31) / 32)
        return DispatchPlan(
            batch: batch, numHeads: numHeads, numKVHeads: numKVHeads,
            headDim: headDim, packedCols: view.kPacked.dim(3),
            qBufLen: view.kPacked.dim(2), cBufLen: view.kMins.dim(2), tailBufLen: view.tailK.dim(2),
            headsPerTG: headsPerTG, totalGroups: numKVHeads * subGroups, chunks: chunks, useVec4: useVec4
        )
    }

    private static func runSinglePass(
        q: MLXArray,
        view: KIVI2BitFlashDecodeView,
        params: MLXArray
    ) -> MLXArray {
        let p = makePlan(q: q, view: view)
        let nsg = view.quantizedTokens >= 64 ? 4 : (view.quantizedTokens >= 8 ? 2 : 1)
        let shapes = MLXArray([
            Int32(p.batch), Int32(p.numHeads), Int32(p.numKVHeads), Int32(p.headDim),
            Int32(p.packedCols), Int32(view.numChunks), Int32(view.quantizedTokens),
            Int32(view.tailTokens), Int32(p.tailBufLen), Int32(p.qBufLen), Int32(p.cBufLen), Int32(1),
        ])
        let kernel = p.useVec4 ? kivi2SingleVec4Kernel : kivi2SingleScalarKernel
        return kernel(
            [
                q, view.kPacked, view.kMins, view.kScales,
                view.vPacked, view.vMins, view.vScales,
                view.tokenChunkIds, view.tailK, view.tailV,
                shapes, params,
            ],
            template: [
                ("T", q.dtype), ("S", view.kMins.dtype),
                ("CHUNKS", p.chunks), ("NSG", nsg), ("G_TG", p.headsPerTG),
            ],
            grid: (nsg * 32, p.totalGroups, p.batch),
            threadGroup: (nsg * 32, 1, 1),
            outputShapes: [[p.batch, p.numHeads, p.headDim]],
            outputDTypes: [q.dtype]
        )[0]
    }

    private static func runSplitKV(
        q: MLXArray,
        view: KIVI2BitFlashDecodeView,
        params: MLXArray
    ) -> MLXArray {
        let p = makePlan(q: q, view: view)
        let safeMax = min(maxSplits, max(1, Int(Int32.max) / max(1, p.batch)))
        let ideal = max(1, (128 + p.totalGroups - 1) / p.totalGroups)
        let byTokens = max(2, (view.quantizedTokens + 255) / 256)
        let splits = min(safeMax, min(ideal, byTokens))
        let nsg = 4
        let shapes = MLXArray([
            Int32(p.batch), Int32(p.numHeads), Int32(p.numKVHeads), Int32(p.headDim),
            Int32(p.packedCols), Int32(view.numChunks), Int32(view.quantizedTokens),
            Int32(view.tailTokens), Int32(p.tailBufLen), Int32(p.qBufLen), Int32(p.cBufLen), Int32(splits),
        ])
        let p1Kernel = p.useVec4 ? kivi2SplitP1Vec4Kernel : kivi2SplitP1ScalarKernel
        let parts = p1Kernel(
            [
                q, view.kPacked, view.kMins, view.kScales,
                view.vPacked, view.vMins, view.vScales,
                view.tokenChunkIds, shapes, params,
            ],
            template: [
                ("T", q.dtype), ("S", view.kMins.dtype),
                ("CHUNKS", p.chunks), ("NSG", nsg), ("G_TG", p.headsPerTG),
            ],
            grid: (nsg * 32, p.totalGroups, p.batch * splits),
            threadGroup: (nsg * 32, 1, 1),
            outputShapes: [
                [p.batch, p.numHeads, splits],
                [p.batch, p.numHeads, splits],
                [p.batch, p.numHeads, splits, p.headDim],
            ],
            outputDTypes: [.float32, .float32, .float32]
        )
        return kivi2SplitP2Kernel(
            [q, parts[0], parts[1], parts[2], view.tailK, view.tailV, shapes, params],
            template: [
                ("T", q.dtype), ("CHUNKS", max(1, (p.headDim + 31) / 32)),
                ("HAS_TAIL", view.tailTokens > 0),
            ],
            grid: (32, p.numHeads, p.batch),
            threadGroup: (32, 1, 1),
            outputShapes: [[p.batch, p.numHeads, p.headDim]],
            outputDTypes: [q.dtype]
        )[0]
    }
}

extension KIVI2BitFlashDecodeKernel {
    private static func hasValidRanksAndDTypes(q: MLXArray, view: KIVI2BitFlashDecodeView) -> Bool {
        hasValidRanks(q: q, view: view) && hasValidDTypes(q: q, view: view)
    }

    private static func hasValidRanks(q: MLXArray, view: KIVI2BitFlashDecodeView) -> Bool {
        q.ndim == 3
            && view.kPacked.ndim == 4 && view.vPacked.ndim == 4
            && view.kMins.ndim == 4 && view.kScales.ndim == 4
            && view.vMins.ndim == 3 && view.vScales.ndim == 3
            && view.tokenChunkIds.ndim == 1
            && view.tailK.ndim == 4 && view.tailV.ndim == 4
    }

    private static func hasValidDTypes(q: MLXArray, view: KIVI2BitFlashDecodeView) -> Bool {
        let sDType = view.kMins.dtype
        return supportedQDTypes.contains(q.dtype)
            && view.tailK.dtype == q.dtype && view.tailV.dtype == q.dtype
            && view.kPacked.dtype == .uint8 && view.vPacked.dtype == .uint8
            && view.tokenChunkIds.dtype == .int32
            && supportedScaleDTypes.contains(sDType)
            && view.kScales.dtype == sDType && view.vMins.dtype == sDType && view.vScales.dtype == sDType
    }

    private static func hasValidShapes(q: MLXArray, view: KIVI2BitFlashDecodeView) -> Bool {
        let (batch, numHeads, headDim) = (q.dim(0), q.dim(1), q.dim(2))
        let numKVHeads = view.kPacked.dim(1)
        let qTokens = view.quantizedTokens
        let numChunks = view.numChunks
        let qBufLen = view.kPacked.dim(2)
        let cBufLen = view.kMins.dim(2)
        let packedCols = (headDim + 3) / 4
        let tailBufLen = view.tailK.dim(2)
        let limit = Int(Int32.max)
        guard batch > 0, numHeads > 0, numKVHeads > 0, headDim > 0, headDim <= maxHeadDim,
              qTokens > 0, numChunks > 0, packedCols > 0,
              qBufLen >= qTokens, cBufLen >= numChunks,
              view.tailTokens >= 0, tailBufLen >= max(1, view.tailTokens),
              numHeads % numKVHeads == 0, view.headDim == headDim,
              batch <= limit, numHeads <= limit, numKVHeads <= limit,
              qBufLen <= limit, cBufLen <= limit, view.tailTokens <= limit, tailBufLen <= limit
        else { return false }
        return view.kPacked.shape == [batch, numKVHeads, qBufLen, packedCols]
            && view.vPacked.shape == [batch, numKVHeads, qBufLen, packedCols]
            && view.kMins.shape == [batch, numKVHeads, cBufLen, headDim]
            && view.kScales.shape == [batch, numKVHeads, cBufLen, headDim]
            && view.vMins.shape == [batch, numKVHeads, qBufLen]
            && view.vScales.shape == [batch, numKVHeads, qBufLen]
            && view.tokenChunkIds.dim(0) >= qTokens
            && view.tailK.shape == [batch, numKVHeads, tailBufLen, headDim]
            && view.tailV.shape == [batch, numKVHeads, tailBufLen, headDim]
    }
}

private let kivi2SingleVec4Kernel = MLXFast.metalKernel(
    name: "basalt_kivi2_gqa_vec4_single",
    inputNames: [
        "q_in", "k_packed", "k_mins", "k_scales",
        "v_packed", "v_mins", "v_scales",
        "token_chunk_ids", "tail_k", "tail_v", "shapes", "params",
    ],
    outputNames: ["out"],
    source: KIVI2BitFlashDecodeMSL.singleVec4Source,
    header: KIVI2BitFlashDecodeMSL.header,
    ensureRowContiguous: true
)

private let kivi2SingleScalarKernel = MLXFast.metalKernel(
    name: "basalt_kivi2_gqa_scalar_single",
    inputNames: [
        "q_in", "k_packed", "k_mins", "k_scales",
        "v_packed", "v_mins", "v_scales",
        "token_chunk_ids", "tail_k", "tail_v", "shapes", "params",
    ],
    outputNames: ["out"],
    source: KIVI2BitFlashDecodeMSL.singleScalarSource,
    header: KIVI2BitFlashDecodeMSL.header,
    ensureRowContiguous: true
)

private let kivi2SplitP1Vec4Kernel = MLXFast.metalKernel(
    name: "basalt_kivi2_gqa_vec4_split_p1",
    inputNames: [
        "q_in", "k_packed", "k_mins", "k_scales",
        "v_packed", "v_mins", "v_scales",
        "token_chunk_ids", "shapes", "params",
    ],
    outputNames: ["part_m", "part_l", "part_o"],
    source: KIVI2BitFlashDecodeMSL.splitP1Vec4Source,
    header: KIVI2BitFlashDecodeMSL.header,
    ensureRowContiguous: true
)

private let kivi2SplitP1ScalarKernel = MLXFast.metalKernel(
    name: "basalt_kivi2_gqa_scalar_split_p1",
    inputNames: [
        "q_in", "k_packed", "k_mins", "k_scales",
        "v_packed", "v_mins", "v_scales",
        "token_chunk_ids", "shapes", "params",
    ],
    outputNames: ["part_m", "part_l", "part_o"],
    source: KIVI2BitFlashDecodeMSL.splitP1ScalarSource,
    header: KIVI2BitFlashDecodeMSL.header,
    ensureRowContiguous: true
)

private let kivi2SplitP2Kernel = MLXFast.metalKernel(
    name: "basalt_kivi2_split_p2",
    inputNames: ["q_in", "part_m", "part_l", "part_o", "tail_k", "tail_v", "shapes", "params"],
    outputNames: ["out"],
    source: KIVI2BitFlashDecodeMSL.splitP2Source,
    header: KIVI2BitFlashDecodeMSL.header,
    ensureRowContiguous: true
)
