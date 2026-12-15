import BasaltCore
import Foundation
import MLX

package enum LAMQPagedKVMode: Int, Sendable, CaseIterable {
    case fp16 = 0
    case q8 = 1
    case q4 = 2
}

package struct LAMQPagedKVPool {
    package let data: MLXArray
    package let scales: MLXArray?
    package let mode: LAMQPagedKVMode
    package let numBlocks: Int
    package let blockSize: Int
    package let nKVHeads: Int
    package let headDim: Int
    package let groupSize: Int

    package init(
        data: MLXArray,
        scales: MLXArray? = nil,
        mode: LAMQPagedKVMode,
        blockSize: Int,
        nKVHeads: Int,
        headDim: Int
    ) {
        self.data = data
        self.scales = scales
        self.mode = mode
        self.numBlocks = data.ndim > 0 ? data.dim(0) : 0
        self.blockSize = blockSize
        self.nKVHeads = nKVHeads
        self.headDim = headDim
        self.groupSize = Self.quantGroupSize(headDim: headDim)
    }

    package static func quantGroupSize(headDim: Int) -> Int {
        if headDim >= 32 && headDim.isMultiple(of: 32) { return 32 }
        if headDim >= 16 && headDim.isMultiple(of: 16) { return 16 }
        if headDim >= 8 && headDim.isMultiple(of: 8) { return 8 }
        return max(1, headDim)
    }

    package static func fromBlockBuffers(
        keys: MLXArray,
        values: MLXArray,
        mode: LAMQPagedKVMode,
        headsBeforeTokens: Bool = false
    ) -> LAMQPagedKVPool {
        let kNorm = headsBeforeTokens ? keys.transposed(0, 2, 1, 3) : keys
        let vNorm = headsBeforeTokens ? values.transposed(0, 2, 1, 3) : values
        let (numBlocks, blockSize, nKVHeads, headDim) = (kNorm.dim(0), kNorm.dim(1), kNorm.dim(2), kNorm.dim(3))
        let stackedKV = stacked([kNorm.asType(.float16), vNorm.asType(.float16)], axis: 2)
        switch mode {
        case .fp16:
            return LAMQPagedKVPool(
                data: contiguous(stackedKV), scales: nil, mode: .fp16,
                blockSize: blockSize, nKVHeads: nKVHeads, headDim: headDim)
        case .q8:
            let gSize = quantGroupSize(headDim: headDim)
            let nGroups = headDim / gSize
            let x = stackedKV.asType(.float32).reshaped(numBlocks, blockSize, 2, nKVHeads, nGroups, gSize)
            let scales = maximum(abs(x).max(axis: -1, keepDims: true) / Float(127.0), Float(1e-5)).asType(.float16)
            let codes = clip(round(x / scales.asType(.float32)), min: Float(-127), max: Float(127))
                .asType(.int8).reshaped(numBlocks, blockSize, 2, nKVHeads, headDim)
            return LAMQPagedKVPool(
                data: contiguous(codes), scales: contiguous(scales.squeezed(axis: -1)), mode: .q8,
                blockSize: blockSize, nKVHeads: nKVHeads, headDim: headDim)
        case .q4:
            return packQ4Pool(
                stackedKV: stackedKV, numBlocks: numBlocks, blockSize: blockSize,
                nKVHeads: nKVHeads, headDim: headDim)
        }
    }

    private static func packQ4Pool(
        stackedKV: MLXArray, numBlocks: Int, blockSize: Int, nKVHeads: Int, headDim: Int
    ) -> LAMQPagedKVPool {
        let gSize = quantGroupSize(headDim: headDim)
        let nGroups = headDim / gSize
        let x = stackedKV.asType(.float32).reshaped(numBlocks, blockSize, 2, nKVHeads, nGroups, gSize)
        let scales = maximum(abs(x).max(axis: -1, keepDims: true) / Float(7.0), Float(1e-5)).asType(.float16)
        let q = (clip(round(x / scales.asType(.float32)), min: Float(-7), max: Float(7)).asType(.int32) + 8)
            .reshaped(numBlocks, blockSize, 2, nKVHeads, headDim)
        let padded = headDim.isMultiple(of: 2)
            ? q
            : concatenated([q, MLXArray.full([numBlocks, blockSize, 2, nKVHeads, 1], values: MLXArray(Int32(8)))], axis: -1)
        let pairs = padded.reshaped(numBlocks, blockSize, 2, nKVHeads, (headDim + 1) / 2, 2)
        let packed = ((pairs[.ellipsis, 0] & 0xF) | ((pairs[.ellipsis, 1] & 0xF) << 4)).asType(.uint8)
        return LAMQPagedKVPool(
            data: contiguous(packed), scales: contiguous(scales.squeezed(axis: -1)), mode: .q4,
            blockSize: blockSize, nKVHeads: nKVHeads, headDim: headDim)
    }

    package func dequantizedBlockBuffers() -> (keys: MLXArray, values: MLXArray) {
        let raw: MLXArray
        switch mode {
        case .fp16:
            raw = data
        case .q8:
            let nGroups = headDim / groupSize
            let sc = (scales ?? MLXArray.ones([numBlocks, blockSize, 2, nKVHeads, nGroups], dtype: .float16))
                .expandedDimensions(axis: -1).asType(.float32)
            raw = (data.reshaped(numBlocks, blockSize, 2, nKVHeads, nGroups, groupSize).asType(.float32) * sc)
                .reshaped(numBlocks, blockSize, 2, nKVHeads, headDim).asType(.float16)
        case .q4:
            let nGroups = headDim / groupSize
            let bytes = data.asType(.int32)
            let low = (bytes & 0xF) - 8
            let high = (bytes >> 4) - 8
            let unpacked = stacked([low, high], axis: -1)
                .reshaped(numBlocks, blockSize, 2, nKVHeads, ((headDim + 1) / 2) * 2)[.ellipsis, 0 ..< headDim]
            let sc = (scales ?? MLXArray.ones([numBlocks, blockSize, 2, nKVHeads, nGroups], dtype: .float16))
                .expandedDimensions(axis: -1).asType(.float32)
            raw = (unpacked.reshaped(numBlocks, blockSize, 2, nKVHeads, nGroups, groupSize).asType(.float32) * sc)
                .reshaped(numBlocks, blockSize, 2, nKVHeads, headDim).asType(.float16)
        }
        return (raw[0..., 0..., 0, 0..., 0...], raw[0..., 0..., 1, 0..., 0...])
    }
}

package struct LAMQPagedBlockLayout {
    package let blockTable: MLXArray
    package let seqLens: MLXArray
    package let qPos0: MLXArray?
    package let maxSeqLen: Int

    package init(blockTable: MLXArray, seqLens: MLXArray, qPos0: MLXArray? = nil, maxSeqLen: Int) {
        self.blockTable = blockTable
        self.seqLens = seqLens
        self.qPos0 = qPos0
        self.maxSeqLen = maxSeqLen
    }
}

package struct LAMQPagedAttentionOptions: Sendable {
    package let scale: Float
    package let causal: Bool
    package let slidingWindow: Int?
    package let softcap: Float?
    package let forcedSplits: Int?

    package init(
        scale: Float,
        causal: Bool = true,
        slidingWindow: Int? = nil,
        softcap: Float? = nil,
        forcedSplits: Int? = nil
    ) {
        self.scale = scale
        self.causal = causal
        self.slidingWindow = slidingWindow
        self.softcap = softcap
        self.forcedSplits = forcedSplits
    }
}

package enum LAMQPagedFlashSDPAKernels {
    package static let supportedDTypes: Set<DType> = [.float16, .bfloat16, .float32]
    package static let maxHeadDim = 512
    package static let maxFlashHeadDim = 256

    package static func choosePagedSplits(
        batch: Int,
        seqQ: Int = 1,
        nKVHeads: Int,
        maxSpan: Int
    ) -> Int {
        guard maxSpan >= 256, batch > 0, seqQ > 0, nKVHeads > 0 else { return 1 }
        let baseTGs = max(1, batch * seqQ * nKVHeads)
        let want = max(1, (128 + baseTGs - 1) / baseTGs)
        let maxBySpan = max(1, maxSpan / 128)
        var splits = 1
        while splits < want && splits * 2 <= maxBySpan && splits < 32 {
            splits *= 2
        }
        if maxSpan >= 4096 && splits < 4 && batch <= 8 { splits = min(4, maxBySpan) }
        if maxSpan >= 12288 && splits < 8 && batch <= 4 { splits = min(8, maxBySpan) }
        return max(1, splits)
    }

    package static func supports(
        queries: MLXArray,
        pool: LAMQPagedKVPool,
        layout: LAMQPagedBlockLayout,
        options: LAMQPagedAttentionOptions
    ) -> Bool {
        guard Device.defaultDevice() == .gpu, queries.ndim == 4, supportedDTypes.contains(queries.dtype) else {
            return false
        }
        return validDimensions(queries: queries, pool: pool, layout: layout)
            && validPoolBuffers(pool)
            && validOptions(options)
    }

    package static func pagedSplitKDecode(
        queries: MLXArray,
        pool: LAMQPagedKVPool,
        layout: LAMQPagedBlockLayout,
        options: LAMQPagedAttentionOptions
    ) -> MLXArray {
        if queries.ndim == 4 && (queries.dim(0) == 0 || queries.dim(2) == 0 || layout.maxSeqLen <= 0) {
            return MLXArray.zeros(queries.shape, dtype: queries.dtype)
        }
        guard supports(queries: queries, pool: pool, layout: layout, options: options) else {
            return referencePagedAttention(queries: queries, pool: pool, layout: layout, options: options)
        }
        return dispatchSplitK(queries: queries, pool: pool, layout: layout, options: options)
    }

    package static func pagedFlashPrefill(
        queries: MLXArray,
        pool: LAMQPagedKVPool,
        layout: LAMQPagedBlockLayout,
        options: LAMQPagedAttentionOptions
    ) -> MLXArray {
        if queries.ndim == 4 && (queries.dim(0) == 0 || queries.dim(2) == 0 || layout.maxSeqLen <= 0) {
            return MLXArray.zeros(queries.shape, dtype: queries.dtype)
        }
        guard supports(queries: queries, pool: pool, layout: layout, options: options) else {
            return referencePagedAttention(queries: queries, pool: pool, layout: layout, options: options)
        }
        guard pool.headDim <= maxFlashHeadDim else {
            return dispatchSplitK(queries: queries, pool: pool, layout: layout, options: options)
        }
        return dispatchFlashPrefill(queries: queries, pool: pool, layout: layout, options: options)
    }

    package static func pagedAttention(
        queries: MLXArray,
        pool: LAMQPagedKVPool,
        layout: LAMQPagedBlockLayout,
        options: LAMQPagedAttentionOptions
    ) -> MLXArray {
        if queries.ndim == 4 && queries.dim(2) >= 16 && pool.headDim <= maxFlashHeadDim {
            return pagedFlashPrefill(queries: queries, pool: pool, layout: layout, options: options)
        }
        return pagedSplitKDecode(queries: queries, pool: pool, layout: layout, options: options)
    }
}

extension LAMQPagedFlashSDPAKernels {
    private static func validDimensions(
        queries: MLXArray,
        pool: LAMQPagedKVPool,
        layout: LAMQPagedBlockLayout
    ) -> Bool {
        let (b, nHeads, seqQ, d) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
        guard b > 0, nHeads > 0, pool.nKVHeads > 0, nHeads.isMultiple(of: pool.nKVHeads),
              seqQ > 0, d > 0, d <= maxHeadDim, d == pool.headDim,
              pool.numBlocks > 0, pool.blockSize > 0
        else { return false }
        let btValid = layout.blockTable.ndim == 2 && layout.blockTable.dim(0) == b && layout.blockTable.dim(1) > 0
        let lensValid = layout.seqLens.ndim == 1 && layout.seqLens.dim(0) == b
        let qPosValid = layout.qPos0.map { $0.ndim == 1 && $0.dim(0) == b } ?? true
        return btValid && lensValid && qPosValid
    }

    private static func validPoolBuffers(_ pool: LAMQPagedKVPool) -> Bool {
        let nGroups = pool.headDim / pool.groupSize
        let scShape = [pool.numBlocks, pool.blockSize, 2, pool.nKVHeads, nGroups]
        switch pool.mode {
        case .fp16:
            return pool.data.dtype == .float16
                && pool.data.shape == [pool.numBlocks, pool.blockSize, 2, pool.nKVHeads, pool.headDim]
        case .q8:
            return pool.data.dtype == .int8
                && pool.data.shape == [pool.numBlocks, pool.blockSize, 2, pool.nKVHeads, pool.headDim]
                && pool.scales?.dtype == .float16 && pool.scales?.shape == scShape
        case .q4:
            return pool.data.dtype == .uint8
                && pool.data.shape == [pool.numBlocks, pool.blockSize, 2, pool.nKVHeads, (pool.headDim + 1) / 2]
                && pool.scales?.dtype == .float16 && pool.scales?.shape == scShape
        }
    }

    private static func validOptions(_ options: LAMQPagedAttentionOptions) -> Bool {
        if let cap = options.softcap, !(cap > 0) { return false }
        if let win = options.slidingWindow, win <= 0 { return false }
        return true
    }

    private static func resolvedQPos0(layout: LAMQPagedBlockLayout, seqQ: Int) -> MLXArray {
        if let qPos0 = layout.qPos0 { return contiguous(qPos0.asType(.uint32)) }
        let shifted = maximum(layout.seqLens.asType(.int32) - Int32(seqQ), MLXArray(Int32(0)))
        return contiguous(shifted.asType(.uint32))
    }

    private static func resolvedScales(_ pool: LAMQPagedKVPool) -> MLXArray {
        if let scales = pool.scales, scales.size >= 8 { return contiguous(scales.asType(.float16)) }
        if let scales = pool.scales {
            let pad = MLXArray.zeros([8 - scales.size], dtype: .float16)
            return contiguous(concatenated([scales.asType(.float16).reshaped([-1]), pad], axis: 0))
        }
        return MLXArray.zeros([8], dtype: .float16)
    }

    private static func buildMeta(
        queries: MLXArray,
        pool: LAMQPagedKVPool,
        layout: LAMQPagedBlockLayout,
        options: LAMQPagedAttentionOptions,
        splitsOrQBlocks: Int,
        gqaTilesOrBatch: Int
    ) -> MLXArray {
        let (seqT, seqQ) = (queries.dim(0) * queries.dim(2), queries.dim(2))
        let nGroups = pool.headDim / pool.groupSize
        return MLXArray([
            UInt32(seqT), UInt32(seqQ), UInt32(queries.dim(1)), UInt32(pool.nKVHeads),
            UInt32(pool.blockSize), UInt32(layout.blockTable.dim(1)),
            UInt32(splitsOrQBlocks), UInt32(gqaTilesOrBatch),
            UInt32(pool.groupSize), UInt32(nGroups), UInt32(options.slidingWindow ?? 0),
            UInt32(0),
        ])
    }

    private static func buildParams(_ options: LAMQPagedAttentionOptions) -> MLXArray {
        MLXArray([options.scale, options.softcap ?? 0, 0, 0, 0, 0, 0, 0])
    }

    private static func buildKernelInputs(
        queries: MLXArray,
        pool: LAMQPagedKVPool,
        layout: LAMQPagedBlockLayout,
        meta: MLXArray,
        options: LAMQPagedAttentionOptions
    ) -> [MLXArray] {
        [
            contiguous(queries), contiguous(pool.data), resolvedScales(pool),
            contiguous(layout.blockTable.asType(.int32)), contiguous(layout.seqLens.asType(.uint32)),
            resolvedQPos0(layout: layout, seqQ: queries.dim(2)), meta, buildParams(options),
        ]
    }
}

extension LAMQPagedFlashSDPAKernels {
    private static func dispatchSplitK(
        queries: MLXArray,
        pool: LAMQPagedKVPool,
        layout: LAMQPagedBlockLayout,
        options: LAMQPagedAttentionOptions
    ) -> MLXArray {
        let (b, nHeads, seqQ, headDim) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
        let gqaGroup = nHeads / pool.nKVHeads
        let dChunks = (headDim + 31) / 32
        let tileK = headDim <= 128 ? 16 : (headDim <= 256 ? 8 : 4)
        let gqaTile = max(1, min(gqaGroup, 32 / max(1, dChunks)))
        let nGQATiles = (gqaGroup + gqaTile - 1) / gqaTile
        let effSpan = options.slidingWindow.map { min(layout.maxSeqLen, $0 + seqQ) } ?? layout.maxSeqLen
        let nSplits = max(1, min(32, options.forcedSplits ?? choosePagedSplits(
            batch: b, seqQ: seqQ, nKVHeads: pool.nKVHeads, maxSpan: effSpan)))
        let meta = buildMeta(
            queries: queries, pool: pool, layout: layout, options: options,
            splitsOrQBlocks: nSplits, gqaTilesOrBatch: nGQATiles)
        let inputs = buildKernelInputs(queries: queries, pool: pool, layout: layout, meta: meta, options: options)
        let template: [(String, KernelTemplateArg)] = [
            ("T", queries.dtype), ("HEAD_DIM", headDim), ("D_CHUNKS", dChunks),
            ("TILE_K", tileK), ("GQA_GROUP", gqaGroup), ("GQA_TILE", gqaTile),
            ("KV_MODE", pool.mode.rawValue), ("IS_CAUSAL", options.causal ? 1 : 0),
            ("HAS_WINDOW", options.slidingWindow != nil ? 1 : 0),
            ("HAS_SOFTCAP", (options.softcap ?? 0) > 0 ? 1 : 0),
            ("SPLIT_OUT", nSplits > 1 ? 1 : 0),
        ]
        let seqT = b * seqQ
        let gridZ = pool.nKVHeads * nGQATiles * nSplits
        if nSplits == 1 {
            return LAMQPagedFlashSDPAMSL.splitKDirectKernel(
                inputs, template: template, grid: (128, seqT, gridZ), threadGroup: (128, 1, 1),
                outputShapes: [queries.shape], outputDTypes: [queries.dtype])[0]
        }
        let parts = LAMQPagedFlashSDPAMSL.splitKKernel(
            inputs, template: template, grid: (128, seqT, gridZ), threadGroup: (128, 1, 1),
            outputShapes: [[nSplits, seqT, nHeads], [nSplits, seqT, nHeads], [nSplits, seqT, nHeads, headDim]],
            outputDTypes: [.float32, .float32, .float32])
        return LAMQPagedFlashSDPAMSL.splitKReduceKernel(
            [parts[0], parts[1], parts[2], meta],
            template: [("T", queries.dtype), ("HEAD_DIM", headDim), ("D_CHUNKS", dChunks)],
            grid: (128, seqT, nHeads), threadGroup: (128, 1, 1),
            outputShapes: [queries.shape], outputDTypes: [queries.dtype])[0]
    }

    private static func dispatchFlashPrefill(
        queries: MLXArray,
        pool: LAMQPagedKVPool,
        layout: LAMQPagedBlockLayout,
        options: LAMQPagedAttentionOptions
    ) -> MLXArray {
        let (b, nHeads, seqQ, headDim) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
        let gqaGroup = nHeads / pool.nKVHeads
        let td = (headDim + 7) / 8
        let bk = headDim <= 128 ? 64 : 32
        let nQBlocks = (seqQ + 31) / 32
        let meta = buildMeta(
            queries: queries, pool: pool, layout: layout, options: options,
            splitsOrQBlocks: nQBlocks, gqaTilesOrBatch: b)
        let inputs = buildKernelInputs(queries: queries, pool: pool, layout: layout, meta: meta, options: options)
        let template: [(String, KernelTemplateArg)] = [
            ("T", queries.dtype), ("HEAD_DIM", headDim), ("TD", td), ("BK", bk),
            ("GQA_GROUP", gqaGroup), ("KV_MODE", pool.mode.rawValue),
            ("IS_CAUSAL", options.causal ? 1 : 0),
            ("HAS_WINDOW", options.slidingWindow != nil ? 1 : 0),
            ("HAS_SOFTCAP", (options.softcap ?? 0) > 0 ? 1 : 0),
        ]
        return LAMQPagedFlashSDPAMSL.flashPrefillKernel(
            inputs, template: template,
            grid: (128, b * gqaGroup, pool.nKVHeads * nQBlocks),
            threadGroup: (128, 1, 1),
            outputShapes: [queries.shape], outputDTypes: [queries.dtype])[0]
    }
}

extension LAMQPagedFlashSDPAKernels {
    private struct CPUContext {
        let q: [Float]
        let fp16Data: [Float]
        let i8Data: [Int8]
        let u8Data: [UInt8]
        let scales: [Float]
        let bt: [Int32]
        let lens: [Int32]
        let qPos0: [Int32]
        let pool: LAMQPagedKVPool
        let nHeads: Int
        let seqQ: Int
        let maxBlocks: Int
        let options: LAMQPagedAttentionOptions
    }

    package static func referencePagedAttention(
        queries: MLXArray,
        pool: LAMQPagedKVPool,
        layout: LAMQPagedBlockLayout,
        options: LAMQPagedAttentionOptions
    ) -> MLXArray {
        let (b, nHeads, seqQ, d) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
        guard b > 0, nHeads > 0, seqQ > 0, d > 0, layout.maxSeqLen > 0 else {
            return MLXArray.zeros(queries.shape, dtype: queries.dtype)
        }
        let ctx = makeCPUContext(queries: queries, pool: pool, layout: layout, options: options)
        var out = [Float](repeating: 0, count: b * nHeads * seqQ * d)
        for bi in 0 ..< b {
            let kvLen = Int(ctx.lens[bi])
            guard kvLen > 0 else { continue }
            for h in 0 ..< nHeads {
                for lt in 0 ..< seqQ {
                    let row = cpuAttendQuery(ctx, batch: bi, head: h, queryIdx: lt, kvLen: kvLen)
                    let dst = ((bi * nHeads + h) * seqQ + lt) * d
                    for c in 0 ..< d { out[dst + c] = row[c] }
                }
            }
        }
        return MLXArray(out, queries.shape).asType(queries.dtype)
    }

    private static func makeCPUContext(
        queries: MLXArray, pool: LAMQPagedKVPool, layout: LAMQPagedBlockLayout, options: LAMQPagedAttentionOptions
    ) -> CPUContext {
        let seqQ = queries.dim(2)
        let lens = layout.seqLens.asType(.int32).asArray(Int32.self)
        let qPos0 = layout.qPos0?.asType(.int32).asArray(Int32.self)
            ?? lens.map { Int32(Swift.max(0, Int($0) - seqQ)) }
        let fp16Data = pool.mode == .fp16 ? pool.data.asType(.float32).asArray(Float.self) : []
        let i8Data = pool.mode == .q8 ? pool.data.asType(.int8).asArray(Int8.self) : []
        let u8Data = pool.mode == .q4 ? pool.data.asType(.uint8).asArray(UInt8.self) : []
        let scales = pool.scales?.asType(.float32).asArray(Float.self) ?? []
        return CPUContext(
            q: queries.asType(.float32).asArray(Float.self),
            fp16Data: fp16Data, i8Data: i8Data, u8Data: u8Data, scales: scales,
            bt: layout.blockTable.asType(.int32).asArray(Int32.self),
            lens: lens, qPos0: qPos0, pool: pool,
            nHeads: queries.dim(1), seqQ: seqQ,
            maxBlocks: layout.blockTable.dim(1), options: options)
    }

    private static func cpuAttendQuery(
        _ ctx: CPUContext, batch bi: Int, head h: Int, queryIdx lt: Int, kvLen: Int
    ) -> [Float] {
        let d = ctx.pool.headDim
        let kvh = h / Swift.max(1, ctx.nHeads / ctx.pool.nKVHeads)
        let qPos = Int(ctx.qPos0[bi]) + lt
        let jLo = ctx.options.slidingWindow.map { Swift.max(0, qPos + 1 - $0) } ?? 0
        let jHi = ctx.options.causal ? Swift.min(kvLen, qPos + 1) : kvLen
        var acc = [Float](repeating: 0, count: d)
        guard jLo < jHi else { return acc }
        let qOff = ((bi * ctx.nHeads + h) * ctx.seqQ + lt) * d
        var (mRun, lRun): (Float, Float) = (-.infinity, 0)
        for j in jLo ..< jHi {
            let phys = Int(ctx.bt[bi * ctx.maxBlocks + j / ctx.pool.blockSize])
            guard phys >= 0 else { continue }
            let pt = phys * ctx.pool.blockSize + (j % ctx.pool.blockSize)
            let kHead = (pt * 2) * ctx.pool.nKVHeads + kvh
            let vHead = (pt * 2 + 1) * ctx.pool.nKVHeads + kvh
            var dot: Float = 0
            for c in 0 ..< d { dot += ctx.q[qOff + c] * cpuDequant(ctx, tokHead: kHead, col: c) }
            var score = dot * ctx.options.scale
            if let cap = ctx.options.softcap, cap > 0 { score = cap * Foundation.tanh(score / cap) }
            let (alpha, beta) = cpuSoftmaxStep(score: score, m: &mRun, l: &lRun)
            for c in 0 ..< d { acc[c] = acc[c] * alpha + beta * cpuDequant(ctx, tokHead: vHead, col: c) }
        }
        let invL: Float = (lRun.isNaN || mRun.isNaN) ? .nan : (lRun > 0 ? 1.0 / lRun : 0)
        return acc.map { $0 * invL }
    }

    private static func cpuDequant(_ ctx: CPUContext, tokHead: Int, col: Int) -> Float {
        let d = ctx.pool.headDim
        switch ctx.pool.mode {
        case .fp16:
            return ctx.fp16Data[tokHead * d + col]
        case .q8:
            let nGroups = d / ctx.pool.groupSize
            let sc = ctx.scales[tokHead * nGroups + col / ctx.pool.groupSize]
            return Float(ctx.i8Data[tokHead * d + col]) * sc
        case .q4:
            let nGroups = d / ctx.pool.groupSize
            let packedCols = (d + 1) / 2
            let byteVal = Int(ctx.u8Data[tokHead * packedCols + (col >> 1)])
            let nibble = (col & 1) != 0 ? (byteVal >> 4) : (byteVal & 0xF)
            let sc = ctx.scales[tokHead * nGroups + col / ctx.pool.groupSize]
            return Float(nibble - 8) * sc
        }
    }

    private static func cpuSoftmaxStep(score: Float, m: inout Float, l: inout Float) -> (Float, Float) {
        if score.isNaN || m.isNaN {
            (m, l) = (.nan, .nan)
            return (.nan, .nan)
        }
        let mNew = Swift.max(m, score)
        let alpha: Float = mNew == -.infinity ? 0 : (m == mNew ? 1 : (m > -.infinity ? Foundation.expf(m - mNew) : 0))
        let beta: Float = mNew == -.infinity ? 0 : (score == mNew ? 1 : (score > -.infinity ? Foundation.expf(score - mNew) : 0))
        l = l * alpha + beta
        m = mNew
        return (alpha, beta)
    }
}
