import Foundation
import Metal
import MLX

package struct Qwen4QSASparseGeometry: Sendable, Equatable {
    package let numHeads: Int
    package let numKVHeads: Int
    package let headDim: Int
    package let indexerHeads: Int
    package let indexerHeadDim: Int
    package let tokenBudget: Int
    package let compressRatio: Int

    package var groupBudget: Int { max(1, tokenBudget / max(1, compressRatio)) }
    package var checkedMaxSelectedCells: Int? {
        let cap = Int(Int32.max) - 64
        guard compressRatio > 0, tokenBudget > 0, compressRatio <= cap, tokenBudget <= cap else { return nil }
        let gb = max(1, tokenBudget / compressRatio)
        let (prod, pOv) = gb.multipliedReportingOverflow(by: compressRatio)
        guard !pOv else { return nil }
        let (sum, sOv) = prod.addingReportingOverflow(compressRatio - 1)
        return (!sOv && sum <= cap) ? sum : nil
    }
    package var maxSelectedCells: Int { checkedMaxSelectedCells ?? (Int(Int32.max) - 64) }
    package var headsPerKVGroup: Int { numHeads / max(1, numKVHeads) }
}

package struct Qwen4QSATopKSelection {
    package let ids: MLXArray
    package let counts: MLXArray
    package let maxBudget: Int
}

package struct Qwen4QSASparseAttendRequest {
    package let queries: MLXArray
    package let keys: MLXArray
    package let values: MLXArray
    package var quantizedKV: Qwen4QuantizedKVSlice? = nil
    package var quantMode: Qwen4QSAKVQuantMode = .fp16
    package let selection: Qwen4QSATopKSelection
    package var gate: MLXArray? = nil
    package let geometry: Qwen4QSASparseGeometry
    package let scale: Float
    package var preferFlashMPP: Bool = true
}

package enum Qwen4QSAMetalKernel {
    private static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    private static let supportsMetal4 = LAMQMetal4DenseAndMoEKernels.isMetal4Supported(
        device: MTLCreateSystemDefaultDevice()
    )

    private static let kvQuantKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_kv_quant",
        inputNames: ["k_in", "v_in"],
        outputNames: ["k_u4", "v_u4", "k_i8", "v_i8", "k_sc", "v_sc"],
        source: Qwen4QSAPrepScoreMSL.kvQuantSource,
        header: Qwen4QSAPrepScoreMSL.header
    )

    private static let qFwhtKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_fwht_q",
        inputNames: ["q_in"],
        outputNames: ["q_out"],
        source: Qwen4QSAPrepScoreMSL.qFwhtSource,
        header: Qwen4QSAPrepScoreMSL.header
    )

    private static let kvDequantKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_kv_dequant",
        inputNames: ["k_u4", "v_u4", "k_i8", "v_i8", "k_sc", "v_sc"],
        outputNames: ["k_out", "v_out"],
        source: Qwen4QSAPrepScoreMSL.kvDequantSource,
        header: Qwen4QSAPrepScoreMSL.header
    )

    private static let scoreRowsKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_score_rows",
        inputNames: ["q_idx", "pooled", "complete_groups"],
        outputNames: ["scores"],
        source: Qwen4QSAPrepScoreMSL.scoreRowsSource,
        header: Qwen4QSAPrepScoreMSL.header
    )

    private static let scoreMMSIMDKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_score_mm_simd",
        inputNames: ["q_idx", "pooled", "complete_groups"],
        outputNames: ["scores"],
        source: Qwen4QSAPrepScoreMSL.scoreMMSIMDSource,
        header: Qwen4QSAPrepScoreMSL.header
    )

    private static let scoreMMMPPKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_score_mm_mpp",
        inputNames: ["q_idx", "pooled", "complete_groups"],
        outputNames: ["scores"],
        source: Qwen4QSAPrepScoreMSL.scoreMMMPPSource,
        header: Qwen4QSAAttnMSL.mppHeader
    )

    private static let topk2Kernel = MLXFast.metalKernel(
        name: "qwen4_qsa_topk2",
        inputNames: ["scores", "query_counts", "dims"],
        outputNames: ["ids", "counts_out"],
        source: Qwen4QSAPrepScoreMSL.topk2Source,
        header: Qwen4QSAPrepScoreMSL.header
    )

    private static let attn2Kernel = MLXFast.metalKernel(
        name: "qwen4_qsa_attn2",
        inputNames: ["q_in", "k_buf", "v_buf", "k_sc", "v_sc", "ids", "counts_in"],
        outputNames: ["part"],
        source: Qwen4QSAAttnMSL.attn2Source,
        header: Qwen4QSAPrepScoreMSL.header,
        ensureRowContiguous: false
    )

    private static let merge2Kernel = MLXFast.metalKernel(
        name: "qwen4_qsa_merge2",
        inputNames: ["part", "counts_in", "gate_in"],
        outputNames: ["out_buf"],
        source: Qwen4QSAAttnMSL.merge2Source,
        header: Qwen4QSAPrepScoreMSL.header
    )

    private static let flashMPPKernel = MLXFast.metalKernel(
        name: "qwen4_qsa_flash_mpp",
        inputNames: ["qh_in", "k_buf", "v_buf", "k_sc", "v_sc", "ids", "counts_in", "gate_in"],
        outputNames: ["out_buf"],
        source: Qwen4QSAAttnMSL.flashMPPSource,
        header: Qwen4QSAAttnMSL.mppHeader,
        ensureRowContiguous: false
    )

    package static func padMin8(_ arr: MLXArray) -> MLXArray {
        let flat = contiguous(arr).reshaped(-1)
        guard flat.size < 8 else { return flat }
        return concatenated([flat, MLXArray.zeros([8 - flat.size], dtype: flat.dtype)], axis: 0)
    }

    package static func fwhtTransformQ(_ q: MLXArray) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              q.ndim == 4, supportedDTypes.contains(q.dtype),
              [32, 64, 128, 256].contains(q.dim(3))
        else { return nil }
        let (b, qh, s, qd) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
        guard b > 0, qh > 0, s > 0 else { return nil }
        return qFwhtKernel(
            [contiguous(q)],
            template: qFwhtTemplate(dtype: q.dtype, numHeads: qh, headDim: qd),
            grid: (qh * qd, b * s, 1),
            threadGroup: (qd, 1, 1),
            outputShapes: [[b, qh, s, qd]],
            outputDTypes: [q.dtype]
        )[0]
    }
}

extension Qwen4QSAMetalKernel {
    package static func quantizeKV(
        keys: MLXArray,
        values: MLXArray,
        mode: Qwen4QSAKVQuantMode
    ) -> Qwen4QuantizedKVSlice? {
        guard mode != .fp16,
              Device.defaultDevice() == .gpu,
              keys.ndim == 4, values.shape == keys.shape,
              keys.dtype == values.dtype,
              supportedDTypes.contains(keys.dtype),
              [32, 64, 128, 256].contains(keys.dim(3))
        else { return nil }
        let (b, qkv, s, qd) = (keys.dim(0), keys.dim(1), keys.dim(2), keys.dim(3))
        guard b > 0, qkv > 0, s > 0 else { return nil }
        let grp = mode == .fwhtK4V4 ? 32 : min(64, qd)
        let scN = qd / grp
        let u4Shape = mode.isV4Bit ? [b, qkv, s, qd / 2] : [8]
        let kU4Shape = mode.isK4Bit ? [b, qkv, s, qd / 2] : [8]
        let i8Shape = mode.isK4Bit ? [8] : [b, qkv, s, qd]
        let vI8Shape = mode.isV4Bit ? [8] : [b, qkv, s, qd]
        let scShape = [b, qkv, s, scN]
        let out = kvQuantKernel(
            [contiguous(keys), contiguous(values)],
            template: kvQuantTemplate(dtype: keys.dtype, numKVHeads: qkv, headDim: qd, mode: mode, scaleCount: scN),
            grid: (2 * qkv * qd, b * s, 1),
            threadGroup: (qd, 1, 1),
            outputShapes: [kU4Shape, u4Shape, i8Shape, vI8Shape, scShape, scShape],
            outputDTypes: [.uint8, .uint8, .int8, .int8, .float16, .float16]
        )
        return Qwen4QuantizedKVSlice(
            kCodes: mode.isK4Bit ? out[0] : out[2],
            kScales: out[4],
            vCodes: mode.isV4Bit ? out[1] : out[3],
            vScales: out[5]
        )
    }

    package static func dequantizeKV(
        _ slice: Qwen4QuantizedKVSlice,
        mode: Qwen4QSAKVQuantMode,
        outDType: DType = .float32
    ) -> (keys: MLXArray, values: MLXArray)? {
        guard mode != .fp16, Device.defaultDevice() == .gpu, supportedDTypes.contains(outDType) else { return nil }
        let (b, qkv, s) = (slice.kScales.dim(0), slice.kScales.dim(1), slice.kScales.dim(2))
        let qd = mode.isK4Bit ? slice.kCodes.dim(3) * 2 : slice.kCodes.dim(3)
        let scN = slice.kScales.dim(3)
        let dummyU8 = MLXArray.zeros([8], dtype: .uint8)
        let dummyI8 = MLXArray.zeros([8], dtype: .int8)
        let kU4 = mode.isK4Bit ? contiguous(slice.kCodes) : dummyU8
        let vU4 = mode.isV4Bit ? contiguous(slice.vCodes) : dummyU8
        let kI8 = mode.isK4Bit ? dummyI8 : contiguous(slice.kCodes)
        let vI8 = mode.isV4Bit ? dummyI8 : contiguous(slice.vCodes)
        let out = kvDequantKernel(
            [kU4, vU4, kI8, vI8, contiguous(slice.kScales), contiguous(slice.vScales)],
            template: kvDequantTemplate(outDType: outDType, numKVHeads: qkv, headDim: qd, mode: mode, scaleCount: scN),
            grid: (2 * qkv * qd, b * s, 1),
            threadGroup: (qd, 1, 1),
            outputShapes: [[b, qkv, s, qd], [b, qkv, s, qd]],
            outputDTypes: [outDType, outDType]
        )
        return (out[0], out[1])
    }
}

extension Qwen4QSAMetalKernel {
    package static func score(
        queries: MLXArray,
        compressedKeys: MLXArray,
        pastOffset: Int,
        geometry: Qwen4QSASparseGeometry
    ) -> MLXArray? {
        guard Device.defaultDevice() == .gpu,
              queries.ndim == 4, compressedKeys.ndim == 3,
              supportedDTypes.contains(queries.dtype),
              supportedDTypes.contains(compressedKeys.dtype)
        else { return nil }
        let (b, s, ih, id) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
        let gTotal = compressedKeys.dim(1)
        guard b > 0, s > 0, gTotal > 0, gTotal <= Int(Int32.max), ih > 0,
              ih == geometry.indexerHeads, id == geometry.indexerHeadDim,
              geometry.compressRatio > 0, geometry.compressRatio <= Int(Int32.max),
              pastOffset >= 0, s <= Int(Int32.max), pastOffset <= Int(Int32.max) - s,
              let rows = checkedProduct(b, s), rows <= Int(Int32.max),
              compressedKeys.dim(0) == b, compressedKeys.dim(2) == id,
              id >= 32, id <= 128, id.isMultiple(of: 32)
        else { return nil }
        let invSqrt = 1.0 / Float(id).squareRoot()
        var cgArr: [Int32] = []
        cgArr.reserveCapacity(rows)
        for _ in 0 ..< b {
            for t in 0 ..< s {
                cgArr.append(Int32((pastOffset + t + 1) / geometry.compressRatio))
            }
        }
        let cgBuf = padMin8(MLXArray(cgArr))
        if s <= 4 {
            let blkGroups = (gTotal + 7) / 8
            return scoreRowsKernel(
                [contiguous(queries), contiguous(compressedKeys), cgBuf],
                template: scoreRowsTemplate(
                    qDType: queries.dtype, kDType: compressedKeys.dtype, geometry: geometry, invSqrt: invSqrt
                ),
                grid: (blkGroups * 32, 8, b),
                threadGroup: (32, 8, 1),
                outputShapes: [[b, s, gTotal]],
                outputDTypes: [.float32]
            )[0]
        }
        return scoreMM(
            queries: queries, compressedKeys: compressedKeys, cgBuf: cgBuf,
            geometry: geometry, invSqrt: invSqrt
        )
    }

    private static func scoreMM(
        queries: MLXArray,
        compressedKeys: MLXArray,
        cgBuf: MLXArray,
        geometry: Qwen4QSASparseGeometry,
        invSqrt: Float
    ) -> MLXArray {
        let (b, s, ih) = (queries.dim(0), queries.dim(1), queries.dim(2))
        let gTotal = compressedKeys.dim(1)
        if supportsMetal4 && ih == 4 && s >= 16 && s % 16 == 0 && gTotal % 64 == 0 {
            let qH = contiguous(queries.asType(.float16))
            let kH = contiguous(compressedKeys.asType(.float16))
            return scoreMMMPPKernel(
                [qH, kH, cgBuf],
                template: scoreMMMPPTemplate(geometry: geometry, invSqrt: invSqrt),
                grid: (((gTotal + 63) / 64) * 32, ((s + 15) / 16) * 4, b),
                threadGroup: (32, 4, 1),
                outputShapes: [[b, s, gTotal]],
                outputDTypes: [.float32]
            )[0]
        }
        return scoreMMSIMDKernel(
            [contiguous(queries), contiguous(compressedKeys), cgBuf],
            template: scoreMMSIMDTemplate(
                qDType: queries.dtype, kDType: compressedKeys.dtype, geometry: geometry, invSqrt: invSqrt
            ),
            grid: (((gTotal + 31) / 32) * 32, ((s + 15) / 16) * 4, b),
            threadGroup: (32, 4, 1),
            outputShapes: [[b, s, gTotal]],
            outputDTypes: [.float32]
        )[0]
    }

    package static func topK(
        scores: MLXArray,
        pastOffset: Int,
        geometry: Qwen4QSASparseGeometry
    ) -> Qwen4QSATopKSelection? {
        guard Device.defaultDevice() == .gpu, scores.ndim == 3, scores.dtype == .float32 else { return nil }
        let (b, s, gTotal) = (scores.dim(0), scores.dim(1), scores.dim(2))
        guard b > 0, s > 0, gTotal > 0, s <= Int(Int32.max), gTotal <= Int(Int32.max),
              pastOffset >= 0, pastOffset <= Int(Int32.max) - s,
              let maxCells = geometry.checkedMaxSelectedCells,
              let rows = checkedProduct(b, s), rows <= Int(Int32.max) / 256
        else { return nil }
        let totalKV = pastOffset + s
        let requiredGroups = totalKV / geometry.compressRatio
        let maxBudget = min(totalKV, maxCells)
        guard gTotal >= requiredGroups, maxBudget > 0, checkedProduct(rows, maxBudget) != nil else { return nil }
        var qCounts: [UInt32] = []
        qCounts.reserveCapacity(rows)
        for _ in 0 ..< b {
            for t in 0 ..< s {
                qCounts.append(UInt32(pastOffset + t + 1))
            }
        }
        let dims = MLXArray([Int32(maxBudget), 0, 0, 0, 0, 0, 0, 0])
        let out = topk2Kernel(
            [contiguous(scores.reshaped(rows, gTotal)), padMin8(MLXArray(qCounts)), dims],
            template: topKTemplate(geometry: geometry),
            grid: (rows * 256, 1, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows, maxBudget], [rows]],
            outputDTypes: [.int32, .int32]
        )
        return Qwen4QSATopKSelection(ids: out[0].reshaped(b, s, maxBudget), counts: out[1].reshaped(b, s), maxBudget: maxBudget)
    }
}

extension Qwen4QSAMetalKernel {
    package static func sparseAttend(_ req: Qwen4QSASparseAttendRequest) -> MLXArray? {
        guard Device.defaultDevice() == .gpu else { return nil }
        let qRaw = req.queries
        let g = req.geometry
        guard qRaw.ndim == 4, supportedDTypes.contains(qRaw.dtype),
              req.selection.maxBudget > 0, req.selection.maxBudget <= Int(Int32.max) - 64 else { return nil }
        let (b, qh, s, qd) = (qRaw.dim(0), qRaw.dim(1), qRaw.dim(2), qRaw.dim(3))
        guard b > 0, s > 0, g.numHeads > 0, g.numKVHeads > 0, g.numHeads.isMultiple(of: g.numKVHeads),
              qh == g.numHeads, qd == g.headDim, [32, 64, 128, 256].contains(qd),
              let rows = checkedProduct(b, s), rows <= Int(Int32.max),
              let idsSize = checkedProduct(rows, req.selection.maxBudget),
              let gateRow = checkedProduct(qh, qd), let gateSize = checkedProduct(rows, gateRow),
              req.selection.ids.dtype == .int32, req.selection.counts.dtype == .int32,
              req.selection.ids.size == idsSize, req.selection.counts.size == rows,
              req.gate.map({ $0.size == gateSize && supportedDTypes.contains($0.dtype) }) ?? true,
              let kv = resolveKVBuffers(req, batch: b, numKVHeads: g.numKVHeads, headDim: qd),
              let q = req.quantMode == .fwhtK4V4 ? fwhtTransformQ(qRaw) : qRaw
        else { return nil }
        let buffers = SparseDispatchBuffers(
            ids: contiguous(req.selection.ids.reshaped(rows, req.selection.maxBudget)),
            counts: padMin8(req.selection.counts),
            gate: req.gate.map { contiguous($0.reshaped(rows, qh * qd)) } ?? MLXArray.zeros([8], dtype: q.dtype),
            kv: kv
        )
        if shouldUseFlashMPP(
            rows: rows, headDim: qd, headsPerKVGroup: g.headsPerKVGroup, preferFlashMPP: req.preferFlashMPP
        ) {
            return dispatchFlashMPP(req, q: q, buffers: buffers)
        }
        return dispatchAttnMerge2(req, q: q, buffers: buffers)
    }

    private struct SparseDispatchBuffers {
        let ids: MLXArray
        let counts: MLXArray
        let gate: MLXArray
        let kv: ResolvedKVBuffers
    }

    private struct ResolvedKVBuffers {
        let kBuf: MLXArray
        let vBuf: MLXArray
        let kSc: MLXArray
        let vSc: MLXArray
        let kDType: DType
        let vDType: DType
    }

    private static func dispatchFlashMPP(
        _ req: Qwen4QSASparseAttendRequest,
        q: MLXArray,
        buffers: SparseDispatchBuffers
    ) -> MLXArray {
        let (b, qh, s, qd) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
        let rows = b * s
        let outShape = req.gate != nil ? [b, s, qh * qd] : [b, qh, s, qd]
        let qH = contiguous(q.transposed(0, 2, 1, 3).asType(.float16))
        return flashMPPKernel(
            [qH, buffers.kv.kBuf, buffers.kv.vBuf, buffers.kv.kSc, buffers.kv.vSc, buffers.ids, buffers.counts, buffers.gate],
            template: flashMPPTemplate(
                kDType: buffers.kv.kDType, vDType: buffers.kv.vDType,
                outDType: q.dtype, gateDType: buffers.gate.dtype, req: req
            ),
            grid: (req.geometry.numKVHeads * 32, rows * 4, 1),
            threadGroup: (32, 4, 1),
            outputShapes: [outShape],
            outputDTypes: [q.dtype]
        )[0]
    }

    private static func dispatchAttnMerge2(
        _ req: Qwen4QSASparseAttendRequest,
        q: MLXArray,
        buffers: SparseDispatchBuffers
    ) -> MLXArray {
        let (b, qh, s, qd) = (q.dim(0), q.dim(1), q.dim(2), q.dim(3))
        let g = req.geometry
        let rows = b * s
        let outShape = req.gate != nil ? [b, s, qh * qd] : [b, qh, s, qd]
        let nchunks = (req.selection.maxBudget + 31) / 32
        let hpg = g.headsPerKVGroup
        let qhg = (hpg > 6 && hpg % 2 == 0) ? 2 : 1
        let part = attn2Kernel(
            [contiguous(q), buffers.kv.kBuf, buffers.kv.vBuf, buffers.kv.kSc, buffers.kv.vSc, buffers.ids, buffers.counts],
            template: attn2Template(qDType: q.dtype, kDType: buffers.kv.kDType, vDType: buffers.kv.vDType, req: req),
            grid: (nchunks * 256, g.numKVHeads * qhg, rows),
            threadGroup: (256, 1, 1),
            outputShapes: [[b, s, nchunks, qh, qd + 2]],
            outputDTypes: [.float32]
        )[0]
        return merge2Kernel(
            [part, buffers.counts, buffers.gate],
            template: merge2Template(outDType: q.dtype, gateDType: buffers.gate.dtype, req: req),
            grid: (qh * qd, rows, 1),
            threadGroup: (qd, 1, 1),
            outputShapes: [outShape],
            outputDTypes: [q.dtype]
        )[0]
    }

    private static func isKVTensor4D(_ arr: MLXArray, batch: Int, numKVHeads: Int, dim3: Int) -> Bool {
        arr.ndim == 4 && arr.dim(0) == batch && arr.dim(1) == numKVHeads && arr.dim(2) > 0 && arr.dim(3) == dim3
    }

    private static func resolveKVBuffers(
        _ req: Qwen4QSASparseAttendRequest,
        batch: Int,
        numKVHeads: Int,
        headDim: Int
    ) -> ResolvedKVBuffers? {
        if req.quantMode != .fp16 {
            let kDim = req.quantMode.isK4Bit ? headDim / 2 : headDim
            let vDim = req.quantMode.isV4Bit ? headDim / 2 : headDim
            let scDim = headDim / min(headDim, req.quantMode.kGroupSize)
            let kType: DType = req.quantMode.isK4Bit ? .uint8 : .int8
            let vType: DType = req.quantMode.isV4Bit ? .uint8 : .int8
            guard let qkv = req.quantizedKV,
                  isKVTensor4D(qkv.kCodes, batch: batch, numKVHeads: numKVHeads, dim3: kDim),
                  isKVTensor4D(qkv.vCodes, batch: batch, numKVHeads: numKVHeads, dim3: vDim),
                  isKVTensor4D(qkv.kScales, batch: batch, numKVHeads: numKVHeads, dim3: scDim),
                  isKVTensor4D(qkv.vScales, batch: batch, numKVHeads: numKVHeads, dim3: scDim),
                  qkv.kCodes.dim(2) == qkv.vCodes.dim(2),
                  qkv.kScales.dim(2) == qkv.kCodes.dim(2),
                  qkv.vScales.dim(2) == qkv.vCodes.dim(2),
                  qkv.kCodes.dtype == kType, qkv.vCodes.dtype == vType,
                  supportedDTypes.contains(qkv.kScales.dtype), supportedDTypes.contains(qkv.vScales.dtype)
            else { return nil }
            return ResolvedKVBuffers(
                kBuf: qkv.kCodes, vBuf: qkv.vCodes,
                kSc: qkv.kScales, vSc: qkv.vScales,
                kDType: qkv.kCodes.dtype, vDType: qkv.vCodes.dtype
            )
        }
        guard isKVTensor4D(req.keys, batch: batch, numKVHeads: numKVHeads, dim3: headDim),
              isKVTensor4D(req.values, batch: batch, numKVHeads: numKVHeads, dim3: headDim),
              req.keys.dim(2) == req.values.dim(2),
              supportedDTypes.contains(req.keys.dtype),
              supportedDTypes.contains(req.values.dtype)
        else { return nil }
        let dummySc = MLXArray.zeros([1, 1, 1, 8], dtype: .float16)
        return ResolvedKVBuffers(
            kBuf: req.keys, vBuf: req.values, kSc: dummySc, vSc: dummySc,
            kDType: req.keys.dtype, vDType: req.values.dtype
        )
    }
}

extension Qwen4QSAMetalKernel {
    package static let flashMPPMinRows = 4

    private static func checkedProduct(_ a: Int, _ b: Int) -> Int? {
        guard a >= 0, b >= 0 else { return nil }
        let (prod, ov) = a.multipliedReportingOverflow(by: b)
        return ov ? nil : prod
    }

    package static func shouldUseFlashMPP(
        rows: Int, headDim: Int, headsPerKVGroup: Int, preferFlashMPP: Bool
    ) -> Bool {
        preferFlashMPP && rows >= flashMPPMinRows && supportsMetal4 && headDim == 256 && headsPerKVGroup <= 16
    }

    package static func qFwhtTemplate(dtype: DType, numHeads: Int, headDim: Int) -> [(String, any KernelTemplateArg)] {
        [("T", dtype), ("QH", numHeads), ("QD", headDim)]
    }

    package static func kvQuantTemplate(
        dtype: DType, numKVHeads: Int, headDim: Int, mode: Qwen4QSAKVQuantMode, scaleCount: Int
    ) -> [(String, any KernelTemplateArg)] {
        [("T", dtype), ("QKV", numKVHeads), ("QD", headDim), ("KV_MODE", mode.rawModeID), ("SC_N", scaleCount)]
    }

    package static func kvDequantTemplate(
        outDType: DType, numKVHeads: Int, headDim: Int, mode: Qwen4QSAKVQuantMode, scaleCount: Int
    ) -> [(String, any KernelTemplateArg)] {
        [("TOUT", outDType), ("QKV", numKVHeads), ("QD", headDim), ("KV_MODE", mode.rawModeID), ("SC_N", scaleCount)]
    }

    package static func scoreRowsTemplate(
        qDType: DType, kDType: DType, geometry: Qwen4QSASparseGeometry, invSqrt: Float
    ) -> [(String, any KernelTemplateArg)] {
        [
            ("TQ", qDType), ("TK", kDType), ("IH", geometry.indexerHeads), ("ID", geometry.indexerHeadDim),
            ("SCALE_BITS", Int(invSqrt.bitPattern)),
            ("FAST_4_128", geometry.indexerHeads == 4 && geometry.indexerHeadDim == 128),
        ]
    }

    package static func scoreMMSIMDTemplate(
        qDType: DType, kDType: DType, geometry: Qwen4QSASparseGeometry, invSqrt: Float
    ) -> [(String, any KernelTemplateArg)] {
        [
            ("TQ", qDType), ("TK", kDType), ("IH", geometry.indexerHeads), ("ID", geometry.indexerHeadDim),
            ("SCALE_BITS", Int(invSqrt.bitPattern)),
        ]
    }

    package static func scoreMMMPPTemplate(geometry: Qwen4QSASparseGeometry, invSqrt: Float) -> [(String, any KernelTemplateArg)] {
        [("IH", geometry.indexerHeads), ("ID", geometry.indexerHeadDim), ("SCALE_BITS", Int(invSqrt.bitPattern))]
    }

    package static func topKTemplate(geometry: Qwen4QSASparseGeometry) -> [(String, any KernelTemplateArg)] {
        [("COMPRESS_RATIO", geometry.compressRatio), ("GROUP_BUDGET", geometry.groupBudget)]
    }

    package static func attn2Template(
        qDType: DType, kDType: DType, vDType: DType, req: Qwen4QSASparseAttendRequest
    ) -> [(String, any KernelTemplateArg)] {
        [
            ("TQ", qDType), ("TK", kDType), ("TV", vDType),
            ("QH", req.geometry.numHeads), ("QKV", req.geometry.numKVHeads), ("QD", req.geometry.headDim),
            ("KV_MODE", req.quantMode.rawModeID), ("SCALE_BITS", Int(req.scale.bitPattern)),
        ]
    }

    package static func merge2Template(
        outDType: DType, gateDType: DType, req: Qwen4QSASparseAttendRequest
    ) -> [(String, any KernelTemplateArg)] {
        [
            ("TOUT", outDType), ("TGATE", gateDType),
            ("QH", req.geometry.numHeads), ("QD", req.geometry.headDim),
            ("KV_MODE", req.quantMode.rawModeID), ("FUSE_GATE", req.gate != nil),
        ]
    }

    package static func flashMPPTemplate(
        kDType: DType, vDType: DType, outDType: DType, gateDType: DType, req: Qwen4QSASparseAttendRequest
    ) -> [(String, any KernelTemplateArg)] {
        [
            ("TK", kDType), ("TV", vDType), ("TOUT", outDType), ("TGATE", gateDType),
            ("QH", req.geometry.numHeads), ("QKV", req.geometry.numKVHeads), ("QD", req.geometry.headDim),
            ("KV_MODE", req.quantMode.rawModeID), ("SCALE_BITS", Int(req.scale.bitPattern)),
            ("FUSE_GATE", req.gate != nil),
        ]
    }
}
