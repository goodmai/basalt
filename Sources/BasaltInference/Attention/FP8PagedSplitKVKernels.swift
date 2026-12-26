import BasaltCore
import Foundation
import MLX

package enum FP8PagedSplitKVKernels {
    private static let numSimdgroups = 4
    private static let maxSplits = 32
    private static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]

    package static func headsPerGroup(gqaRatio: Int, headDim: Int) -> Int {
        let cap = headDim <= 256 ? 4 : 2
        let upper = min(cap, max(1, gqaRatio))
        for candidate in stride(from: upper, through: 1, by: -1) where gqaRatio.isMultiple(of: candidate) {
            return candidate
        }
        return 1
    }

    package static func splitCount(forMaxBlocks maxBlocks: Int, numKVHeads: Int) -> Int {
        let targetTGs = 128
        let ideal = max(1, (targetTGs + max(1, numKVHeads) - 1) / max(1, numKVHeads))
        let byBlocks = max(1, (maxBlocks + 3) / 4)
        return min(maxSplits, min(ideal, byBlocks))
    }

    package static func hasValidTail(
        q: MLXArray,
        cache: FP8PagedKVCacheView,
        tailK: MLXArray?,
        tailV: MLXArray?
    ) -> Bool {
        guard let tailK, let tailV else { return tailK == nil && tailV == nil }
        return tailK.ndim == 4 && tailV.ndim == 4
            && tailK.shape == tailV.shape
            && tailK.dim(0) == q.dim(0)
            && tailK.dim(1) == cache.kPool.dim(2)
            && tailK.dim(3) == q.dim(2)
            && tailK.dim(2) > 0
            && tailK.dim(2) <= Int(Int32.max)
            && tailK.dtype == tailV.dtype
            && supportedDTypes.contains(tailK.dtype)
    }

    package static func pagedDecodeSDPA(
        q: MLXArray,
        cache: FP8PagedKVCacheView,
        scale: Float,
        tailK: MLXArray? = nil,
        tailV: MLXArray? = nil
    ) -> MLXArray? {
        guard FP8PagedKVMetaKernels.hasValidInputs(q: q, cache: cache),
              scale.isFinite,
              hasValidTail(q: q, cache: cache, tailK: tailK, tailV: tailV)
        else { return nil }
        let batch = q.dim(0)
        let numHeads = q.dim(1)
        let headDim = q.dim(2)
        let blockSize = cache.kPool.dim(1)
        let numKVHeads = cache.kPool.dim(2)
        let maxBlocks = cache.blockTables.dim(1)
        let gqaRatio = numHeads / numKVHeads
        let headsPerTG = headsPerGroup(gqaRatio: gqaRatio, headDim: headDim)
        let totalGroups = numKVHeads * (gqaRatio / headsPerTG)
        let splits = splitCount(forMaxBlocks: maxBlocks, numKVHeads: totalGroups)
        guard batch <= Int(Int32.max) / max(1, splits) else { return nil }
        let useVec4 = headDim >= 128 && headDim.isMultiple(of: 128)
        let chunks = useVec4 ? (headDim / 128) : max(1, (headDim + 31) / 32)
        let shapes = MLXArray([
            Int32(batch), Int32(numHeads), Int32(numKVHeads),
            Int32(headDim), Int32(blockSize), Int32(maxBlocks),
            Int32(splits), Int32(tailK?.dim(2) ?? 0),
        ])
        let params = MLXArray([scale])
        let cfg = Pass1Config(
            shapes: shapes, params: params, splits: splits,
            totalGroups: totalGroups, headsPerTG: headsPerTG,
            chunks: chunks, useVec4: useVec4
        )
        let parts = runPass1(q: q, cache: cache, config: cfg)
        let hasTail = tailK != nil
        let tkArr = tailK ?? q
        let tvArr = tailV ?? q
        let p2Chunks = max(1, (headDim + 31) / 32)
        return fp8SplitKVPass2Kernel(
            [q, parts[0], parts[1], parts[2], tkArr, tvArr, shapes, params],
            template: [
                ("T", q.dtype), ("TK", tkArr.dtype),
                ("CHUNKS", p2Chunks), ("HAS_TAIL", hasTail),
            ],
            grid: (32, numHeads, batch),
            threadGroup: (32, 1, 1),
            outputShapes: [[batch, numHeads, headDim]],
            outputDTypes: [q.dtype]
        )[0]
    }

    private struct Pass1Config {
        let shapes: MLXArray
        let params: MLXArray
        let splits: Int
        let totalGroups: Int
        let headsPerTG: Int
        let chunks: Int
        let useVec4: Bool
    }

    private static func runPass1(
        q: MLXArray,
        cache: FP8PagedKVCacheView,
        config: Pass1Config
    ) -> [MLXArray] {
        let batch = q.dim(0)
        let numHeads = q.dim(1)
        let headDim = q.dim(2)
        let inputs = [
            q, cache.kPool, cache.vPool,
            cache.kScales, cache.vScales,
            cache.blockTables, cache.seqLens,
            config.shapes, config.params,
        ]
        let outShapes = [
            [batch, numHeads, config.splits],
            [batch, numHeads, config.splits],
            [batch, numHeads, config.splits, headDim],
        ]
        let outDTypes: [DType] = [.float32, .float32, .float32]
        let kernel = config.useVec4 ? fp8SplitKVPass1Vec4Kernel : fp8SplitKVPass1ScalarKernel
        return kernel(
            inputs,
            template: [
                ("T", q.dtype), ("CHUNKS", config.chunks),
                ("IS_E5M2", cache.format == .e5m2),
                ("NSG", numSimdgroups), ("G_TG", config.headsPerTG),
            ],
            grid: (numSimdgroups * 32, config.totalGroups, batch * config.splits),
            threadGroup: (numSimdgroups * 32, 1, 1),
            outputShapes: outShapes,
            outputDTypes: outDTypes
        )
    }
}

private let fp8SplitKVPass1Vec4Kernel = MLXFast.metalKernel(
    name: "basalt_fp8_paged_kv_gqa_vec4_p1",
    inputNames: ["q_in", "k_pool", "v_pool", "k_scales", "v_scales", "block_tables", "seq_lens", "shapes", "params"],
    outputNames: ["part_m", "part_l", "part_o"],
    source: FP8PagedSplitKVMSL.pass1Vec4Source,
    header: FP8PagedSplitKVMSL.header
)

private let fp8SplitKVPass1ScalarKernel = MLXFast.metalKernel(
    name: "basalt_fp8_paged_kv_gqa_scalar_p1",
    inputNames: ["q_in", "k_pool", "v_pool", "k_scales", "v_scales", "block_tables", "seq_lens", "shapes", "params"],
    outputNames: ["part_m", "part_l", "part_o"],
    source: FP8PagedSplitKVMSL.pass1ScalarSource,
    header: FP8PagedSplitKVMSL.header
)

private let fp8SplitKVPass2Kernel = MLXFast.metalKernel(
    name: "basalt_fp8_paged_kv_split_p2",
    inputNames: ["q_in", "part_m", "part_l", "part_o", "tail_k", "tail_v", "shapes", "params"],
    outputNames: ["out"],
    source: FP8PagedSplitKVMSL.pass2Source,
    header: FP8PagedSplitKVMSL.header
)
