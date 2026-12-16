import BasaltCore
import Foundation
import MLX

private struct PrepareCPUContext {
    let suffixLen: Int
    let stride: Int
    let queryRows: Int
    let gqa: Int
    let layoutShape: UzuKVLayoutShape
    let qkvFlat: [Float]
    let invFreqs: [Float]
    let qScalesIn: [Float]?
    let kScalesIn: [Float]?
    let vScalesIn: [Float]?
    let trieVals: [UInt32]?
}

extension UzuAttentionPrepareKernel {
    static func prepareFallback(
        inputs: UzuAttentionPrepareInputs,
        config: UzuAttentionPrepareConfig
    ) -> UzuAttentionPreparedOutputs {
        let suffixLen = inputs.qkv.dim(0)
        let gqa = config.numQHeads / config.numKVHeads
        let queryRows = config.queryRows ?? (gqa * suffixLen)
        let layoutShape = UzuKVLayoutShape(
            headDim: config.headDim, numKVHeads: config.numKVHeads, layout: config.layout
        )
        let ctx = PrepareCPUContext(
            suffixLen: suffixLen, stride: inputs.qkv.dim(1), queryRows: queryRows, gqa: gqa,
            layoutShape: layoutShape, qkvFlat: inputs.qkv.asType(.float32).asArray(Float.self),
            invFreqs: inputs.ropeInverseFrequencies?.asType(.float32).asArray(Float.self) ?? [],
            qScalesIn: inputs.queryNormScales?.asType(.float32).asArray(Float.self),
            kScalesIn: inputs.keyNormScales?.asType(.float32).asArray(Float.self),
            vScalesIn: inputs.valueNormScales?.asType(.float32).asArray(Float.self),
            trieVals: inputs.trie?.asType(.uint32).asArray(UInt32.self)
        )
        return runPrepareCPU(ctx: ctx, config: config)
    }

    private static func runPrepareCPU(
        ctx: PrepareCPUContext,
        config: UzuAttentionPrepareConfig
    ) -> UzuAttentionPreparedOutputs {
        let kvSlots = UzuKVLayoutShape.blockCount(forTokens: ctx.suffixLen) * UzuKVLayoutShape.tileKeys
        var state = PrepareCPUBuffers(
            qCodes: [Int8](repeating: 0, count: config.numKVHeads * ctx.queryRows * config.headDim),
            qScales: [Float](repeating: 1, count: config.numKVHeads * ctx.queryRows),
            kCodes: [Int8](repeating: 0, count: kvSlots * config.numKVHeads * config.headDim),
            kScales: [Float](repeating: 1, count: kvSlots * config.numKVHeads),
            vCodes: [UInt8](repeating: 128, count: kvSlots * config.numKVHeads * config.headDim),
            vScales: [Float](repeating: 1, count: kvSlots * config.numKVHeads)
        )
        let headSlots = config.numQHeads + (config.poolKeys ? 1 : 2) * config.numKVHeads
        for tokenIdx in 0 ..< ctx.suffixLen {
            let height = ctx.trieVals.map { Int($0[tokenIdx * 4 + 2]) } ?? tokenIdx
            for headIdx in 0 ..< headSlots {
                processHeadCPU(ctx: ctx, config: config, tokenIdx: tokenIdx, headIdx: headIdx, height: height, state: &state)
            }
        }
        return UzuAttentionPreparedOutputs(
            qCodes: MLXArray(state.qCodes, [config.numKVHeads, ctx.queryRows, config.headDim]),
            qScales: MLXArray(state.qScales, [config.numKVHeads, ctx.queryRows]).asType(.bfloat16),
            kCodes: MLXArray(state.kCodes, ctx.layoutShape.codesShape(tokenCapacity: ctx.suffixLen)),
            kScales: MLXArray(state.kScales, ctx.layoutShape.scalesShape(tokenCapacity: ctx.suffixLen)).asType(.bfloat16),
            vCodes: MLXArray(state.vCodes, ctx.layoutShape.codesShape(tokenCapacity: ctx.suffixLen)),
            vScales: MLXArray(state.vScales, ctx.layoutShape.scalesShape(tokenCapacity: ctx.suffixLen)).asType(.bfloat16)
        )
    }

    private static func processHeadCPU(
        ctx: PrepareCPUContext,
        config: UzuAttentionPrepareConfig,
        tokenIdx: Int,
        headIdx: Int,
        height: Int,
        state: inout PrepareCPUBuffers
    ) {
        let isQ = config.hasQueries && headIdx < config.numQHeads
        if !config.appendKV && !isQ { return }
        let isK = !isQ && headIdx < (config.numQHeads + config.numKVHeads)
        if !isQ && !isK && config.poolKeys { return }
        let base = tokenIdx * ctx.stride + headIdx * config.headDim
        let rawRow = Array(ctx.qkvFlat[base ..< (base + config.headDim)])
        let norm = normalizeRowCPU(
            row: rawRow,
            spec: isQ ? config.qNorm : (isK ? config.kNorm : config.vNorm),
            normWeights: isQ ? ctx.qScalesIn : (isK ? ctx.kScalesIn : ctx.vScalesIn)
        )
        let rotated = rotateAndTransformCPU(
            normed: norm, rope: config.rope, invFreqs: ctx.invFreqs,
            applyRoPE: (isQ || isK), tokenHeight: height
        )
        let prepared = quantizeRowCPU(rotated)
        storePreparedRowCPU(
            ctx: ctx, config: config, slot: PrepareCPUSlot(tokenIdx: tokenIdx, headIdx: headIdx),
            prepared: prepared, state: &state
        )
    }
}

private struct PrepareCPUSlot {
    let tokenIdx: Int
    let headIdx: Int
}

private struct PrepareCPUBuffers {
    var qCodes: [Int8]
    var qScales: [Float]
    var kCodes: [Int8]
    var kScales: [Float]
    var vCodes: [UInt8]
    var vScales: [Float]
}

extension UzuAttentionPrepareKernel {
    private static func storePreparedRowCPU(
        ctx: PrepareCPUContext,
        config: UzuAttentionPrepareConfig,
        slot: PrepareCPUSlot,
        prepared: (codes: [Int8], scale: Float),
        state: inout PrepareCPUBuffers
    ) {
        let (tokenIdx, headIdx) = (slot.tokenIdx, slot.headIdx)
        if config.hasQueries && headIdx < config.numQHeads {
            let qRow = (headIdx / ctx.gqa) * ctx.queryRows + (headIdx % ctx.gqa) * ctx.suffixLen + tokenIdx
            state.qScales[qRow] = prepared.scale
            for c in 0 ..< config.headDim { state.qCodes[qRow * config.headDim + c] = prepared.codes[c] }
        } else if headIdx < config.numQHeads + config.numKVHeads {
            let kvHead = headIdx - config.numQHeads
            state.kScales[ctx.layoutShape.scaleIndex(key: tokenIdx, kvHead: kvHead)] = prepared.scale
            for c in 0 ..< config.headDim {
                state.kCodes[ctx.layoutShape.kCodeIndex(key: tokenIdx, kvHead: kvHead, channel: c)] = prepared.codes[c]
            }
        } else {
            let kvHead = headIdx - config.numQHeads - config.numKVHeads
            state.vScales[ctx.layoutShape.scaleIndex(key: tokenIdx, kvHead: kvHead)] = prepared.scale
            for c in 0 ..< config.headDim {
                state.vCodes[ctx.layoutShape.vCodeIndex(key: tokenIdx, kvHead: kvHead, channel: c)] = UInt8(
                    Int(prepared.codes[c]) + UzuKVLayoutShape.vCodeBias
                )
            }
        }
    }

    private static func normalizeRowCPU(
        row: [Float],
        spec: UzuQKVNormSpec,
        normWeights: [Float]?
    ) -> [Float] {
        guard spec.op != .none else { return row }
        let dim = row.count
        let sumSq = row.reduce(Float(0)) { $0 + $1 * $1 }
        let rowScale = spec.op == .clip
            ? min(1.0, spec.clipThreshold / (sqrt(sumSq) + spec.epsilon))
            : 1.0 / sqrt(sumSq / Float(dim) + spec.epsilon)
        return row.enumerated().map { c, val in
            let scaled = val * rowScale
            guard let nw = normWeights else { return scaled }
            return scaled * (nw[c] + spec.scaleOffset)
        }
    }

    private static func rotateAndTransformCPU(
        normed: [Float],
        rope: UzuRoPEConfig,
        invFreqs: [Float],
        applyRoPE: Bool,
        tokenHeight: Int
    ) -> [Float] {
        let dim = normed.count
        var rotated = normed
        if applyRoPE, rope.kind != .none, rope.ropeDim > 0 {
            let halfDim = rope.ropeDim / 2
            let pos = Float(rope.positionOffset + tokenHeight)
            for c in 0 ..< min(dim, rope.ropeDim) {
                let paired = c < halfDim ? normed[c + halfDim] : normed[c - halfDim]
                let angle = pos * invFreqs[c % halfDim]
                let sp = c < halfDim ? -paired : paired
                rotated[c] = normed[c] * (cos(angle) * rope.scale) + sp * (sin(angle) * rope.scale)
            }
        }
        for c in 0 ..< dim { rotated[c] *= UzuKVLayoutShape.rotationSign(channel: c) }
        return (dim > 0 && (dim & (dim - 1)) == 0) ? walshHadamardCPU(rotated) : rotated
    }

    private static func quantizeRowCPU(_ values: [Float]) -> (codes: [Int8], scale: Float) {
        let absMax = values.map { abs($0) }.max() ?? 0
        let rawScale = absMax > 0 ? absMax / 127.0 : 1.0
        let qScale = MLXArray([rawScale]).asType(.bfloat16).asType(.float32).item(Float.self)
        let denom = qScale != 0 ? qScale : 1.0
        let codes = values.map { Int8(max(-127.0, min(127.0, ($0 / denom).rounded(.toNearestOrEven)))) }
        return (codes, qScale)
    }

    static func walshHadamardCPU(_ input: [Float]) -> [Float] {
        var vals = input
        let n = vals.count
        var stride = 1
        while stride < n {
            for i in 0 ..< n where (i & stride) == 0 {
                let (a, b) = (vals[i], vals[i + stride])
                vals[i] = a + b
                vals[i + stride] = a - b
            }
            stride <<= 1
        }
        let invSqrt = 1.0 / sqrt(Float(n))
        return vals.map { $0 * invSqrt }
    }
}

extension UzuAttentionPrepareKernel {
    static func scatterCopyFallback(
        cache: UzuKVCacheBuffers,
        copies: [UzuKVCacheCopy],
        layout: UzuKVLayoutShape,
        tokenCapacity: Int
    ) -> UzuKVCacheBuffers {
        let slots = UzuKVLayoutShape.blockCount(forTokens: tokenCapacity) * UzuKVLayoutShape.tileKeys
        var kCodes = cache.kCodes.asArray(Int8.self)
        var kScales = cache.kScales.asType(.float32).asArray(Float.self)
        var vCodes = cache.vCodes?.asArray(UInt8.self)
        var vScales = cache.vScales?.asType(.float32).asArray(Float.self)
        let (origK, origKS, origV, origVS) = (kCodes, kScales, vCodes, vScales)
        for copy in copies where Int(copy.destination) < slots && Int(copy.source) < slots {
            let (src, dst) = (Int(copy.source), Int(copy.destination))
            for h in 0 ..< layout.numKVHeads {
                let (sSc, dSc) = (layout.scaleIndex(key: src, kvHead: h), layout.scaleIndex(key: dst, kvHead: h))
                kScales[dSc] = origKS[sSc]
                if vScales != nil, let oVS = origVS { vScales?[dSc] = oVS[sSc] }
                for c in 0 ..< layout.headDim {
                    kCodes[layout.kCodeIndex(key: dst, kvHead: h, channel: c)] = origK[layout.kCodeIndex(key: src, kvHead: h, channel: c)]
                    if vCodes != nil, let oV = origV {
                        vCodes?[layout.vCodeIndex(key: dst, kvHead: h, channel: c)] = oV[layout.vCodeIndex(key: src, kvHead: h, channel: c)]
                    }
                }
            }
        }
        return UzuKVCacheBuffers(
            kCodes: MLXArray(kCodes, cache.kCodes.shape),
            vCodes: vCodes.map { MLXArray($0, cache.vCodes!.shape) },
            kScales: MLXArray(kScales, cache.kScales.shape).asType(.bfloat16),
            vScales: vScales.map { MLXArray($0, cache.vScales!.shape).asType(.bfloat16) }
        )
    }

    static func appendPreparedFallback(
        cache: UzuKVCacheBuffers,
        prepared: UzuAttentionPreparedOutputs,
        tokenOffset: Int,
        suffixLength: Int,
        layout: UzuKVLayoutShape
    ) -> UzuKVCacheBuffers {
        let inSlots = cache.kCodes.dim(0) * UzuKVLayoutShape.tileKeys
        let cap = max(inSlots, tokenOffset + suffixLength)
        let codeShape = layout.codesShape(tokenCapacity: cap)
        let scaleShape = layout.scalesShape(tokenCapacity: cap)
        let outSlots = codeShape[0] * UzuKVLayoutShape.tileKeys
        var kCodes = [Int8](repeating: 0, count: outSlots * layout.numKVHeads * layout.headDim)
        var kScales = [Float](repeating: 1, count: outSlots * layout.numKVHeads)
        let (oldK, oldKS) = (cache.kCodes.asArray(Int8.self), cache.kScales.asType(.float32).asArray(Float.self))
        for i in 0 ..< min(oldK.count, kCodes.count) { kCodes[i] = oldK[i] }
        for i in 0 ..< min(oldKS.count, kScales.count) { kScales[i] = oldKS[i] }
        let (sufK, sufKS) = (prepared.kCodes.asArray(Int8.self), prepared.kScales.asType(.float32).asArray(Float.self))
        var vCodes = cache.vCodes.map { _ in [UInt8](repeating: 128, count: outSlots * layout.numKVHeads * layout.headDim) }
        var vScales = cache.vScales.map { _ in [Float](repeating: 1, count: outSlots * layout.numKVHeads) }
        if let oldVC = cache.vCodes?.asArray(UInt8.self), let oldVS = cache.vScales?.asType(.float32).asArray(Float.self) {
            for i in 0 ..< oldVC.count { vCodes?[i] = oldVC[i] }
            for i in 0 ..< oldVS.count { vScales?[i] = oldVS[i] }
        }
        let (sufV, sufVS) = (prepared.vCodes.asArray(UInt8.self), prepared.vScales.asType(.float32).asArray(Float.self))
        for t in 0 ..< suffixLength {
            for h in 0 ..< layout.numKVHeads {
                let (sSc, dSc) = (layout.scaleIndex(key: t, kvHead: h), layout.scaleIndex(key: tokenOffset + t, kvHead: h))
                kScales[dSc] = sufKS[sSc]
                vScales?[dSc] = sufVS[sSc]
                for c in 0 ..< layout.headDim {
                    kCodes[layout.kCodeIndex(key: tokenOffset + t, kvHead: h, channel: c)] = sufK[layout.kCodeIndex(key: t, kvHead: h, channel: c)]
                    vCodes?[layout.vCodeIndex(key: tokenOffset + t, kvHead: h, channel: c)] = sufV[layout.vCodeIndex(key: t, kvHead: h, channel: c)]
                }
            }
        }
        return UzuKVCacheBuffers(
            kCodes: MLXArray(kCodes, codeShape),
            vCodes: vCodes.map { MLXArray($0, codeShape) },
            kScales: MLXArray(kScales, scaleShape).asType(.bfloat16),
            vScales: vScales.map { MLXArray($0, scaleShape).asType(.bfloat16) }
        )
    }

    static func updateIndexerCacheFallback(
        state: UzuIndexerCacheState,
        acceptedIndices: MLXArray,
        config: UzuIndexerCacheUpdateConfig
    ) -> UzuIndexerCacheState {
        let accepted = acceptedIndices.asType(.uint32).asArray(UInt32.self).map(Int.init)
        var bCodes = state.blockCodes.asArray(Int8.self)
        var bScales = state.blockScales.asType(.float32).asArray(Float.self)
        let (origBC, origBS) = (bCodes, bScales)
        var unpooled = state.unpooledKeys.asType(.float32).asArray(Float.self)
        let origU = unpooled
        var rope = state.unpooledRoPECoordinates?.asType(.uint32).asArray(UInt32.self)
        let origR = rope
        let partialStart = ((config.prefixTokens + accepted.count) / config.compressionRatio) * config.compressionRatio
        for (i, draftNode) in accepted.enumerated() {
            let pos = config.prefixTokens + i
            if (pos + 1) % config.compressionRatio == 0 {
                let dst = config.cachedBlockRow + pos / config.compressionRatio
                bScales[dst] = origBS[draftNode]
                for c in 0 ..< config.headDim { bCodes[dst * config.headDim + c] = origBC[draftNode * config.headDim + c] }
            }
            if pos >= partialStart {
                let (tailRow, draftRow) = (pos % config.compressionRatio, config.compressionRatio - 1 + draftNode)
                for c in 0 ..< config.headDim { unpooled[tailRow * config.headDim + c] = origU[draftRow * config.headDim + c] }
                if rope != nil, let oR = origR {
                    for c in 0 ..< 3 { rope?[tailRow * 3 + c] = oR[draftRow * 3 + c] }
                }
            }
        }
        return UzuIndexerCacheState(
            blockCodes: MLXArray(bCodes, state.blockCodes.shape),
            blockScales: MLXArray(bScales, state.blockScales.shape).asType(.bfloat16),
            unpooledKeys: MLXArray(unpooled, state.unpooledKeys.shape).asType(state.unpooledKeys.dtype),
            unpooledRoPECoordinates: rope.map { MLXArray($0, state.unpooledRoPECoordinates!.shape) }
        )
    }
}
