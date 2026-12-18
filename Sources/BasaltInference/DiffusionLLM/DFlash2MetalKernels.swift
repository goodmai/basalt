import BasaltCore
import Foundation
import MLX

package enum DFlash2MetalKernels {
    private static let convSingleKernel = MLXFast.metalKernel(
        name: "df2_conv_single",
        inputNames: ["x", "dyn", "base", "resid", "meta"],
        outputNames: ["out"],
        source: """
        const uint i = thread_position_in_grid.x;
        const uint rows = basalt_load_u32(meta, 0ul);
        const uint H = basalt_load_u32(meta, 1ul);
        const uint group = basalt_load_u32(meta, 2ul);
        const uint dyn_stride = basalt_load_u32(meta, 3ul);
        const uint has_resid = basalt_load_u32(meta, 4ul);
        const uint branch_off = basalt_load_u32(meta, 5ul);
        if (i >= rows * H) { return; }
        const uint b = i / H;
        const uint c = i % H;
        const uint groups = H / group;
        float acc = 0.0f;
        for (uint o = 0u; o < 2u; ++o) {
            if (b < o) { continue; }
            const float bv = float(base[o * H + c]);
            const float dv = float(dyn[b * dyn_stride + branch_off + o * groups + c / group]);
            const float k = bv + dv;
            acc = fma(k, float(x[(b - o) * H + c]), acc);
        }
        const float v = has_resid != 0u ? (float(resid[i]) + acc) : acc;
        out[i] = static_cast<T>(v);
        """,
        header: DFlash2MetalMSL.header
    )

    private static let convDualKernel = MLXFast.metalKernel(
        name: "df2_conv_h",
        inputNames: ["x", "dyn", "base", "resid", "meta"],
        outputNames: ["out", "outh"],
        source: DFlash2MetalMSL.convSource,
        header: DFlash2MetalMSL.header
    )

    private static let rmsDualKernel = MLXFast.metalKernel(
        name: "df2_rms_h",
        inputNames: ["x", "w", "meta"],
        outputNames: ["y", "yh"],
        source: DFlash2MetalMSL.rmsDualSource,
        header: DFlash2MetalMSL.header
    )

    private static let swigluDualKernel = MLXFast.metalKernel(
        name: "df2_swiglu_h",
        inputNames: ["g", "u", "meta"],
        outputNames: ["y", "yh"],
        source: DFlash2MetalMSL.swigluDualSource,
        header: DFlash2MetalMSL.header
    )

    private static let normRopeKernel = MLXFast.metalKernel(
        name: "df2_norm_rope",
        inputNames: ["in_buf", "gamma", "table", "meta"],
        outputNames: ["out"],
        source: DFlash2MetalMSL.normRopeSource,
        header: DFlash2MetalMSL.header
    )

    private static let ringScatterKernel = MLXFast.metalKernel(
        name: "df2_ring_scatter",
        inputNames: ["existing", "updates", "pos", "meta"],
        outputNames: ["out"],
        source: DFlash2MetalMSL.ringScatterSource,
        header: DFlash2MetalMSL.header
    )

    private static let rowGatherKernel = MLXFast.metalKernel(
        name: "df2_gather_rows",
        inputNames: ["log_buf", "pos", "meta"],
        outputNames: ["out"],
        source: DFlash2MetalMSL.rowGatherSource,
        header: DFlash2MetalMSL.header
    )

    private static let attnPartKernel = MLXFast.metalKernel(
        name: "df2_attn_part",
        inputNames: ["q", "kctx", "vctx", "kblk", "vblk", "anchor_pos", "meta"],
        outputNames: ["part"],
        source: DFlash2MetalMSL.attnPartSource,
        header: DFlash2MetalMSL.header
    )

    private static let attnMergeDualKernel = MLXFast.metalKernel(
        name: "df2_attn_merge_h",
        inputNames: ["part", "anchor_pos", "meta"],
        outputNames: ["out", "outh"],
        source: DFlash2MetalMSL.attnMergeSource,
        header: DFlash2MetalMSL.header
    )

    private static let topkPartKernel = MLXFast.metalKernel(
        name: "df2_topk_part",
        inputNames: ["logits", "meta"],
        outputNames: ["cval", "cidx"],
        source: DFlash2MetalMSL.topkPartSource,
        header: DFlash2MetalMSL.header
    )

    private static let topkMergeKernel = MLXFast.metalKernel(
        name: "df2_topk_merge",
        inputNames: ["cval", "cidx", "idx_map", "meta"],
        outputNames: ["val", "tok"],
        source: DFlash2MetalMSL.topkMergeSource,
        header: DFlash2MetalMSL.header
    )

    private static let selectKernel = MLXFast.metalKernel(
        name: "df2_select",
        inputNames: ["hp", "unary", "tok", "pred_cb", "succ_cb", "anchor_tok", "meta"],
        outputNames: ["out_tok", "out_prob"],
        source: DFlash2MetalMSL.selectSource,
        header: DFlash2MetalMSL.header
    )

    private static let tapWeightedKernel = MLXFast.metalKernel(
        name: "df2_tap",
        inputNames: ["r_buf", "bo", "inj", "meta"],
        outputNames: ["out"],
        source: DFlash2MetalMSL.tapWeightedSource,
        header: DFlash2MetalMSL.header
    )

    private static let tapCopyKernel = MLXFast.metalKernel(
        name: "df2_tap_copy",
        inputNames: ["src", "meta"],
        outputNames: ["out"],
        source: DFlash2MetalMSL.tapCopySource,
        header: DFlash2MetalMSL.header
    )
}

extension DFlash2MetalKernels {
    package struct ConvInputs {
        package let x: MLXArray
        package let dyn: MLXArray
        package let base: MLXArray
        package let residual: MLXArray?
        package let groupSize: Int
        package let branch: Int
    }

    package static func conv(_ inputs: ConvInputs) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, inputs.x.ndim == 3, inputs.x.dim(0) == 1 else { return nil }
        let rows = inputs.x.dim(1)
        let hidden = inputs.x.dim(2)
        guard rows > 0, hidden > 0, inputs.groupSize > 0, hidden.isMultiple(of: inputs.groupSize) else { return nil }
        let groups = hidden / inputs.groupSize
        let dynStride = 4 * groups
        let branchOffset = inputs.branch == 0 ? 0 : 2 * groups
        let total = rows * hidden
        let hasResid: UInt32 = inputs.residual != nil ? 1 : 0
        let outDType = inputs.x.dtype
        let resid = contiguous((inputs.residual ?? MLXArray.zeros([8], dtype: outDType)).reshaped(-1))
        let meta = MLXArray([
            UInt32(rows), UInt32(hidden), UInt32(inputs.groupSize),
            UInt32(dynStride), hasResid, UInt32(branchOffset), 0, 0,
        ])
        let grid = (((total + 255) / 256) * 256, 1, 1)
        return convSingleKernel(
            [contiguous(inputs.x.reshaped(-1)), contiguous(inputs.dyn.reshaped(-1)), contiguous(inputs.base.reshaped(-1)), resid, meta],
            template: [("T", outDType)],
            grid: grid,
            threadGroup: (256, 1, 1),
            outputShapes: [[1, rows, hidden]],
            outputDTypes: [outDType]
        )[0]
    }

    package static func convDual(_ inputs: ConvInputs) -> (f32: MLXArray, f16: MLXArray)? {
        guard Device.defaultDevice() == .gpu, inputs.x.ndim == 3, inputs.x.dim(0) == 1 else { return nil }
        let rows = inputs.x.dim(1)
        let hidden = inputs.x.dim(2)
        guard rows > 0, hidden > 0, inputs.groupSize > 0, hidden.isMultiple(of: inputs.groupSize) else { return nil }
        let groups = hidden / inputs.groupSize
        let dynStride = 4 * groups
        let branchOffset = inputs.branch == 0 ? 0 : 2 * groups
        let total = rows * hidden
        let hasResid: UInt32 = inputs.residual != nil ? 1 : 0
        let resid = contiguous((inputs.residual ?? MLXArray.zeros([8], dtype: .float32)).reshaped(-1))
        let meta = MLXArray([
            UInt32(rows), UInt32(hidden), UInt32(inputs.groupSize),
            UInt32(dynStride), hasResid, UInt32(branchOffset), 0, 0,
        ])
        let grid = (((total + 255) / 256) * 256, 1, 1)
        let outs = convDualKernel(
            [contiguous(inputs.x.reshaped(-1)), contiguous(inputs.dyn.reshaped(-1)), contiguous(inputs.base.reshaped(-1)), resid, meta],
            template: [("T", DType.float32), ("DUAL_H", 1)],
            grid: grid,
            threadGroup: (256, 1, 1),
            outputShapes: [[1, rows, hidden], [1, rows, hidden]],
            outputDTypes: [.float32, .float16]
        )
        return (outs[0], outs[1])
    }

    package static func rmsDual(x: MLXArray, weight: MLXArray, eps: Float) -> (f32: MLXArray, f16: MLXArray)? {
        guard Device.defaultDevice() == .gpu, x.size > 0, x.ndim >= 2 else { return nil }
        let width = x.dim(-1)
        let rows = x.size / max(1, width)
        guard rows > 0, width > 0 else { return nil }
        let meta = MLXArray([UInt32(rows), UInt32(width), eps.bitPattern, 0, 0, 0, 0, 0])
        let outs = rmsDualKernel(
            [contiguous(x.reshaped(rows, width)), contiguous(weight.reshaped(width)), meta],
            grid: (rows * 256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [x.shape, x.shape],
            outputDTypes: [.float32, .float16]
        )
        return (outs[0], outs[1])
    }

    package static func swigluDual(gate: MLXArray, up: MLXArray) -> (f32: MLXArray, f16: MLXArray)? {
        guard Device.defaultDevice() == .gpu, gate.shape == up.shape, gate.size > 0 else { return nil }
        let total = gate.size
        let meta = MLXArray([UInt32(total), 0, 0, 0, 0, 0, 0, 0])
        let grid = (((total + 255) / 256) * 256, 1, 1)
        let outs = swigluDualKernel(
            [contiguous(gate.reshaped(-1)), contiguous(up.reshaped(-1)), meta],
            grid: grid,
            threadGroup: (256, 1, 1),
            outputShapes: [gate.shape, gate.shape],
            outputDTypes: [.float32, .float16]
        )
        return (outs[0], outs[1])
    }
}

extension DFlash2MetalKernels {
    package struct NormRopeRequest {
        package let input: MLXArray
        package let gamma: MLXArray
        package let cosSinTable: MLXArray
        package let heads: Int
        package let headDim: Int
        package let eps: Float
        package var hasRope: Bool = true
    }

    package static func normRope(_ req: NormRopeRequest) -> MLXArray? {
        let headDim = req.headDim
        let heads = req.heads
        guard Device.defaultDevice() == .gpu, headDim > 0, headDim <= 128, headDim.isMultiple(of: 2) else { return nil }
        let rows = req.input.dim(0)
        guard rows > 0, heads > 0 else { return nil }
        let inStride = req.input.size / rows
        let meta = MLXArray([
            UInt32(rows), UInt32(heads), req.eps.bitPattern,
            UInt32(req.hasRope ? 1 : 0), UInt32(inStride), 0, 0, 0,
        ])
        let tgThreads = min(128, max(32, ((headDim + 31) / 32) * 32))
        let out = normRopeKernel(
            [contiguous(req.input.reshaped(-1)), contiguous(req.gamma.reshaped(headDim)), contiguous(req.cosSinTable.reshaped(-1)), meta],
            template: [("HD", headDim)],
            grid: (rows * tgThreads, heads, 1),
            threadGroup: (tgThreads, 1, 1),
            outputShapes: [[rows, heads, headDim]],
            outputDTypes: [.float32]
        )[0]
        return out
    }

    package static func scatterRingRows(
        existing: MLXArray,
        updates: MLXArray,
        positions: MLXArray,
        ringSize: Int
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, ringSize > 0, existing.dim(0) == ringSize else { return nil }
        let rows = updates.dim(0)
        let cols = existing.size / ringSize
        guard rows > 0, cols > 0, updates.size == rows * cols else { return nil }
        let meta = MLXArray([UInt32(ringSize), UInt32(rows), UInt32(cols), 0, 0, 0, 0, 0])
        let total = ringSize * cols
        let grid = (((total + 255) / 256) * 256, 1, 1)
        return ringScatterKernel(
            [contiguous(existing.reshaped(-1)), contiguous(updates.reshaped(-1)), contiguous(positions.asType(.int32).reshaped(-1)), meta],
            template: [("T", existing.dtype)],
            grid: grid,
            threadGroup: (256, 1, 1),
            outputShapes: [existing.shape],
            outputDTypes: [existing.dtype]
        )[0]
    }

    package static func gatherRingRows(
        log: MLXArray,
        positions: MLXArray,
        ringSize: Int
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, ringSize > 0, log.dim(0) == ringSize else { return nil }
        let rows = positions.size
        let cols = log.size / ringSize
        guard rows > 0, cols > 0 else { return nil }
        let meta = MLXArray([UInt32(ringSize), UInt32(rows), UInt32(cols), 0, 0, 0, 0, 0])
        let total = rows * cols
        let grid = (((total + 255) / 256) * 256, 1, 1)
        return rowGatherKernel(
            [contiguous(log.reshaped(-1)), contiguous(positions.asType(.int32).reshaped(-1)), meta],
            template: [("T", log.dtype)],
            grid: grid,
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, cols]],
            outputDTypes: [log.dtype]
        )[0]
    }
}

extension DFlash2MetalKernels {
    package struct WindowedAttentionRequest {
        package let q: MLXArray
        package let kCtx: MLXArray
        package let vCtx: MLXArray
        package let kBlk: MLXArray
        package let vBlk: MLXArray
        package let anchorPos: Int
        package let floorPos: Int
        package let window: Int
        package let causalWithinBlock: Bool
    }

    package static func windowedAttentionDual(_ req: WindowedAttentionRequest) -> (f32: MLXArray, f16: MLXArray)? {
        guard Device.defaultDevice() == .gpu else { return nil }
        let rows = req.q.dim(0)
        let qHeads = req.q.dim(1)
        let headDim = req.q.dim(2)
        let kvHeads = req.kBlk.dim(1)
        guard rows > 0, rows <= 8, qHeads > 0, kvHeads > 0, qHeads.isMultiple(of: kvHeads), headDim > 0, headDim <= 128 else {
            return nil
        }
        let qhPerTG = (qHeads >= 4 * kvHeads && qHeads.isMultiple(of: 4)) ? 4 : 1
        let groups = qHeads / qhPerTG
        let lo = max(max(0, req.anchorPos - (req.window - 1)), req.floorPos)
        let nctx = max(0, req.anchorPos - lo)
        let nkeys = nctx + rows
        let nchunks = max(1, (nkeys + 63) / 64)
        let anchorArr = MLXArray([Int32(req.anchorPos), Int32(req.floorPos), 0, 0, 0, 0, 0, 0])
        let meta = MLXArray([
            UInt32(qHeads), UInt32(kvHeads), UInt32(req.window),
            UInt32(req.causalWithinBlock ? 1 : 0), UInt32(rows), 0, 0, 0,
        ])
        let kCtxFlat = req.kCtx.size > 0 ? contiguous(req.kCtx.reshaped(-1)) : MLXArray.zeros([8], dtype: .float32)
        let vCtxFlat = req.vCtx.size > 0 ? contiguous(req.vCtx.reshaped(-1)) : MLXArray.zeros([8], dtype: .float32)
        let part = attnPartKernel(
            [contiguous(req.q.reshaped(-1)), kCtxFlat, vCtxFlat, contiguous(req.kBlk.reshaped(-1)), contiguous(req.vBlk.reshaped(-1)), anchorArr, meta],
            template: [("HD", headDim), ("QH_PER_TG", qhPerTG)],
            grid: (groups * 64, nchunks, 1),
            threadGroup: (64, 1, 1),
            outputShapes: [[nchunks, groups, 32, headDim + 2]],
            outputDTypes: [.float32],
            initValue: 0
        )[0]
        let mergeTG = min(128, max(32, ((headDim + 31) / 32) * 32))
        let outs = attnMergeDualKernel(
            [part, anchorArr, meta],
            template: [("HD", headDim), ("QH_PER_TG", qhPerTG), ("DUAL_H", 1)],
            grid: (groups * rows * qhPerTG * mergeTG, 1, 1),
            threadGroup: (mergeTG, 1, 1),
            outputShapes: [[rows, qHeads, headDim], [rows, qHeads, headDim]],
            outputDTypes: [.float32, .float16]
        )
        return (outs[0], outs[1])
    }

    package static func topK16(
        logits: MLXArray,
        vocabMap: MLXArray? = nil,
        k: Int = 16
    ) -> (values: MLXArray, tokens: MLXArray)? {
        guard Device.defaultDevice() == .gpu, logits.ndim == 2 else { return nil }
        let rows = logits.dim(0)
        let vocab = logits.dim(1)
        let topb = 64
        guard rows > 0, vocab >= k, k >= 1, k <= 16, (vocab + topb - 1) / topb <= 4096 else { return nil }
        let partMeta = MLXArray([UInt32(vocab), UInt32(topb), UInt32(k), 0, 0, 0, 0, 0])
        let partOut = topkPartKernel(
            [contiguous(logits.reshaped(-1)), partMeta],
            grid: (rows * 256, topb, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, topb, k], [rows, topb, k]],
            outputDTypes: [.float32, .int32]
        )
        let useMap: UInt32 = vocabMap != nil ? 1 : 0
        let mapArr = contiguous((vocabMap ?? MLXArray.zeros([8], dtype: .int32)).asType(.int32).reshaped(-1))
        let mergeMeta = MLXArray([UInt32(topb), UInt32(k), useMap, 0, 0, 0, 0, 0])
        let mergeOut = topkMergeKernel(
            [partOut[0], partOut[1], mapArr, mergeMeta],
            grid: (rows * 256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, k], [rows, k]],
            outputDTypes: [.float32, .int32]
        )
        return (mergeOut[0], mergeOut[1])
    }

    package struct SelectCoupledRequest {
        package let hiddenProj: MLXArray
        package let unaryValues: MLXArray
        package let candidateTokens: MLXArray
        package let predecessorCodebook: MLXArray
        package let successorCodebook: MLXArray
        package let anchorToken: MLXArray
        package let rank: Int
        package let isQ4: Bool
    }

    package static func selectCoupled(_ req: SelectCoupledRequest) -> (tokens: MLXArray, probs: MLXArray)? {
        guard Device.defaultDevice() == .gpu, req.rank >= 32, req.rank <= 256, req.rank.isMultiple(of: 32) else { return nil }
        let rows = req.unaryValues.dim(0)
        let topk = req.unaryValues.dim(1)
        guard rows > 0, topk > 0, topk <= 16 else { return nil }
        let meta = MLXArray([UInt32(req.rank), UInt32(rows), UInt32(topk), 0, 0, 0, 0, 0])
        let anchorPadded = concatenated([req.anchorToken.asType(.int32).reshaped(1), MLXArray.zeros([7], dtype: .int32)], axis: 0)
        let outs = selectKernel(
            [
                contiguous(req.hiddenProj.asType(.float32).reshaped(-1)),
                contiguous(req.unaryValues.asType(.float32).reshaped(-1)),
                contiguous(req.candidateTokens.asType(.int32).reshaped(-1)),
                contiguous(req.predecessorCodebook.reshaped(-1)),
                contiguous(req.successorCodebook.reshaped(-1)),
                anchorPadded,
                meta,
            ],
            template: [("IS_Q4", req.isQ4 ? 1 : 0)],
            grid: (256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows], [rows]],
            outputDTypes: [.int32, .float32]
        )
        return (outs[0], outs[1])
    }

    package static func tapWeighted(hyper: MLXArray, blockOut: MLXArray, rawInjection: MLXArray, hcCount: Int) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, hyper.ndim == 3 || hyper.ndim == 4, hcCount > 0 else { return nil }
        let hidden = blockOut.dim(-1)
        guard hidden > 0 else { return nil }
        let rows = blockOut.size / hidden
        guard rows > 0, hyper.size == rows * hcCount * hidden, rawInjection.size == rows * hcCount else { return nil }
        let total = rows * hidden
        let meta = MLXArray([UInt32(rows), UInt32(hcCount), UInt32(hidden), 0, 0, 0, 0, 0])
        let grid = (((total + 255) / 256) * 256, 1, 1)
        return tapWeightedKernel(
            [contiguous(hyper.reshaped(-1)), contiguous(blockOut.reshaped(-1)), contiguous(rawInjection.reshaped(-1)), meta],
            template: [("T", hyper.dtype)],
            grid: grid,
            threadGroup: (256, 1, 1),
            outputShapes: [blockOut.shape],
            outputDTypes: [hyper.dtype]
        )[0]
    }

    package static func tapCopy(src: MLXArray) -> MLXArray? {
        guard Device.defaultDevice() == .gpu, src.size > 0 else { return nil }
        let total = src.size
        let meta = MLXArray([UInt32(total), 0, 0, 0, 0, 0, 0, 0])
        let grid = (((total + 255) / 256) * 256, 1, 1)
        return tapCopyKernel(
            [contiguous(src.reshaped(-1)), meta],
            template: [("T", src.dtype)],
            grid: grid,
            threadGroup: (256, 1, 1),
            outputShapes: [src.shape],
            outputDTypes: [src.dtype]
        )[0]
    }
}
