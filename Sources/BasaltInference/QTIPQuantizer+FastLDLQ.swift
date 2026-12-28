import MLX

extension QTIPQuantizer {
    package static let exactCholeskyThreshold = 512
    package static let defaultBlockColumns = 256
    private static let maxBatchRemFloats = 32_000_000

    package static func blockDiagonalColumns(
        for dimension: Int, maxBlockCols: Int = defaultBlockColumns
    ) -> Int? {
        guard dimension > exactCholeskyThreshold, dimension.isMultiple(of: 16) else { return nil }
        let totalStrips = dimension / 16
        let maxStrips = max(1, min(maxBlockCols, dimension / 2) / 16)
        for strips in stride(from: maxStrips, through: 1, by: -1) {
            if totalStrips.isMultiple(of: strips) {
                let cols = strips * 16
                return cols >= 64 ? cols : nil
            }
        }
        return nil
    }

    package static func extractDiagonalBlocks(_ hessianRot: MLXArray, blockCols: Int) -> MLXArray {
        let n = hessianRot.dim(0)
        precondition(
            hessianRot.ndim == 2 && hessianRot.dim(1) == n
                && blockCols > 0 && blockCols.isMultiple(of: 16) && n.isMultiple(of: blockCols)
        )
        let numBlocks = n / blockCols
        return diagonal(
            hessianRot.reshaped(numBlocks, blockCols, numBlocks, blockCols),
            axis1: 0, axis2: 2
        ).transposed(2, 0, 1)
    }

    package static func rotatedBlockHessian(
        samples: [MLXArray],
        rhtIn: KroneckerRHT,
        blockCols: Int,
        inBuffers: FusedKroneckerRHT.Buffers? = nil
    ) -> MLXArray? {
        guard !samples.isEmpty else { return nil }
        let d = rhtIn.dimension
        precondition(blockCols > 0 && blockCols.isMultiple(of: 16) && d.isMultiple(of: blockCols))
        let numBlocks = d / blockCols
        let buffers = inBuffers ?? FusedKroneckerRHT.Buffers(rhtIn)
        var hBlocks = MLXArray.zeros([numBlocks, blockCols, blockCols], dtype: .float32)
        var count = 0
        for sample in samples {
            let rows = sample.dim(0)
            guard rows > 0 else { continue }
            let xRot = FusedKroneckerRHT.forward(sample, buffers: buffers, outputDType: .float32)
            let xBlocks = xRot.reshaped(rows, numBlocks, blockCols).transposed(1, 0, 2)
            hBlocks = hBlocks + matmul(xBlocks.swappedAxes(1, 2), xBlocks)
            count += rows
            eval(hBlocks)
        }
        guard count > 0 else { return nil }
        let scaled = hBlocks * (Float(1.0) / Float(count))
        eval(scaled)
        return scaled
    }

    package static func upperCholeskyExact(
        _ hessianRot: MLXArray, damping: Float
    ) -> (u: MLXArray, diagInv: MLXArray) {
        let n = hessianRot.dim(0)
        let meanDiag = diagonal(hessianRot).mean()
        let damp = maximum(Float(1e-6), damping * meanDiag)
        let damped = hessianRot + eye(n, dtype: .float32) * damp
        let rev = MLXArray((0 ..< n).reversed().map(Int32.init))
        let hRev = damped.take(rev, axis: 0).take(rev, axis: 1)
        eval(hRev)
        let lRev = MLXLinalg.cholesky(hRev, upper: false, stream: .cpu)
        eval(lRev)
        let u = lRev.take(rev, axis: 0).take(rev, axis: 1)
        let strips = n / 16
        let diagBlocks = diagonal(
            u.reshaped(strips, 16, strips, 16), axis1: 0, axis2: 2
        ).transposed(2, 0, 1)
        eval(diagBlocks)
        let diagInv = MLXLinalg.triInv(diagBlocks, upper: true, stream: .cpu)
        eval(u, diagInv)
        return (u, diagInv)
    }

    package static func upperCholeskyBlocks(
        _ hBlocks: MLXArray, damping: Float
    ) -> (u: MLXArray, diagInv: MLXArray) {
        precondition(
            hBlocks.ndim == 3 && hBlocks.dim(1) == hBlocks.dim(2) && hBlocks.dim(1).isMultiple(of: 16)
        )
        let numBlocks = hBlocks.dim(0)
        let b = hBlocks.dim(1)
        let stripsPerBlock = b / 16
        let meanDiag = diagonal(hBlocks, axis1: 1, axis2: 2).mean()
        let damp = maximum(Float(1e-6), damping * meanDiag)
        let damped = hBlocks + eye(b, dtype: .float32).reshaped(1, b, b) * damp
        let rev = MLXArray((0 ..< b).reversed().map(Int32.init))
        let hRev = damped.take(rev, axis: 1).take(rev, axis: 2)
        eval(hRev)
        let lRev = MLXLinalg.cholesky(hRev, upper: false, stream: .cpu)
        eval(lRev)
        let uBlocks = lRev.take(rev, axis: 1).take(rev, axis: 2)
        let diagBlocks = diagonal(
            uBlocks.reshaped(numBlocks, stripsPerBlock, 16, stripsPerBlock, 16),
            axis1: 1, axis2: 3
        ).transposed(0, 3, 1, 2).reshaped(numBlocks * stripsPerBlock, 16, 16)
        eval(diagBlocks)
        let diagInv = MLXLinalg.triInv(diagBlocks, upper: true, stream: .cpu)
        eval(uBlocks, diagInv)
        return (uBlocks, diagInv)
    }
}

extension QTIPQuantizer {
    static func encodeBlockLDLQBatched(
        wNorm: MLXArray,
        factors: (u: MLXArray, diagInv: MLXArray),
        tlut: MLXArray,
        rate: QTIPRate,
        maxBatchFloats: Int = maxBatchRemFloats
    ) -> MLXArray {
        let (m, n) = (wNorm.dim(0), wNorm.dim(1))
        let numBlocks = factors.u.dim(0)
        let blockCols = factors.u.dim(1)
        let tileCols = n / 16
        let blockStrips = blockCols / 16
        precondition(numBlocks * blockCols == n && factors.u.dim(2) == blockCols)
        precondition(factors.diagInv.dim(0) == tileCols)

        let floatsPerBlock = max(1, m * blockCols)
        let blocksPerBatch = max(1, min(numBlocks, max(1, maxBatchFloats) / floatsPerBlock))
        let diagInvAll = factors.diagInv.reshaped(numBlocks, blockStrips, 16, 16)
        var packedBatches: [MLXArray] = []
        packedBatches.reserveCapacity((numBlocks + blocksPerBatch - 1) / blocksPerBatch)

        for bStart in stride(from: 0, to: numBlocks, by: blocksPerBatch) {
            let bEnd = min(numBlocks, bStart + blocksPerBatch)
            let batchBlocks = bEnd - bStart
            let (colStart, colEnd) = (bStart * blockCols, bEnd * blockCols)
            let wBatch = wNorm[0..., colStart ..< colEnd]
                .reshaped(m, batchBlocks, blockCols)
                .transposed(1, 0, 2)
            let uBatch = contiguous(factors.u[bStart ..< bEnd])
            let dInvBatch = contiguous(diagInvAll[bStart ..< bEnd])
            eval(wBatch, uBatch, dInvBatch)
            let batchPacked = encodeBlockBatch(
                wBatch: wBatch, uBatch: uBatch, diagInvBatch: dInvBatch,
                tlut: tlut, rate: rate)
            packedBatches.append(batchPacked)
        }
        let packed = packedBatches.count == 1
            ? packedBatches[0]
            : concatenated(packedBatches, axis: 1)
        eval(packed)
        return packed
    }

    private static func encodeBlockBatch(
        wBatch: MLXArray,
        uBatch: MLXArray,
        diagInvBatch: MLXArray,
        tlut: MLXArray,
        rate: QTIPRate
    ) -> MLXArray {
        let (batchBlocks, m, blockCols) = (wBatch.dim(0), wBatch.dim(1), wBatch.dim(2))
        let (tileRows, blockStrips) = (m / 16, blockCols / 16)
        var rem: MLXArray?
        var packedStrips: [MLXArray] = []
        packedStrips.reserveCapacity(blockStrips)

        for k in 0 ..< blockStrips {
            let (lc0, lc1) = (k * 16, (k + 1) * 16)
            let wOrigStrip = wBatch[0..., 0..., lc0 ..< lc1]
            let wEffStrip: MLXArray
            if let currentRem = rem {
                let dInvK = diagInvBatch[0..., k, 0..., 0...]
                wEffStrip = wOrigStrip + matmul(currentRem[0..., 0..., 0 ..< 16], dInvK)
            } else {
                wEffStrip = contiguous(wOrigStrip)
            }
            let (pFlat, hFlat) = QTIPMetal.encodeTiles(
                wEffStrip.reshaped(batchBlocks * tileRows, 256), tlut: tlut, rate: rate)
            let pStrip = pFlat.reshaped(batchBlocks, tileRows, rate.wordsPerTile)
            packedStrips.append(pStrip)
            if lc1 < blockCols {
                let errStrip = wOrigStrip - hFlat.reshaped(batchBlocks, m, 16)
                let uSlice = uBatch[0..., lc0 ..< lc1, lc1 ..< blockCols]
                let delta = matmul(errStrip, uSlice)
                let nextRem = rem.map { $0[0..., 0..., 16...] + delta } ?? delta
                rem = nextRem
                eval(nextRem, pStrip)
            } else {
                rem = nil
                eval(pStrip)
            }
        }
        let batchTileCols = batchBlocks * blockStrips
        return stacked(packedStrips, axis: 1)
            .transposed(2, 0, 1, 3)
            .reshaped(tileRows, batchTileCols * rate.wordsPerTile)
    }
}

let qtipFastEncodeSource = """
    const uint Q = uint(S) / 256u;
    const uint Q4 = Q >> 2u;
    const uint Q_SHIFT = 8u - uint(K);
    const uint S4 = uint(S) >> 2u;
    const uint FANOUT = 1u << uint(K);
    const uint M = 16u - 2u * uint(K);
    const uint MID_MASK = (1u << M) - 1u;
    const uint HI_SHIFT = 16u - uint(K);
    const uint SMASK = uint(S) - 1u;
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const size_t tileIdx = size_t(threadgroup_position_in_grid.y);
    const size_t tileBase = tileIdx * size_t(256);
    const uint mid = tid & MID_MASK;
    const uint uBase = (tid >> M) * Q;
    const uint srcBase = mid << uint(K);
    const uint swzSrc = ((srcBase >> 5u) ^ (srcBase >> 7u)) & 31u;

    const float2 u0 = float2(half2(half(float(tlut[2u * tid])), half(float(tlut[2u * tid + 1u]))));
    const float2 u1 = float2(half2(half(float(tlut[2u * (tid + 256u)])), half(float(tlut[2u * (tid + 256u) + 1u]))));
    const float norm0 = 0.5f * (u0.x * u0.x + u0.y * u0.y);
    const float norm1 = 0.5f * (u1.x * u1.x + u1.y * u1.y);

    ushort uPart[Q];
    #pragma clang loop unroll(full)
    for (uint ui = 0u; ui < Q; ++ui) {
        uint u = uBase + ui;
        uPart[ui] = ushort((u << HI_SHIFT) ^ (u << (HI_SHIFT - 8u)));
    }

    threadgroup float s_cost[S];
    threadgroup float s_dist[2048];
    threadgroup float s_redV[8];
    threadgroup uint s_redS[8];
    threadgroup uint s_words[WORDS];

    #pragma clang loop unroll(full)
    for (uint q = 0u; q < Q; ++q) {
        s_cost[q * 256u + tid] = 0.0f;
    }
    const uint burnStart = 128u - uint(BURNIN);
    qtip_fill_dist(
        s_dist, tid,
        float(tiles[tileBase + size_t(2u * burnStart)]),
        float(tiles[tileBase + size_t(2u * burnStart + 1u)]),
        u0, norm0, u1, norm1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = burnStart; step < 128u; ++step) {
        float best[Q];
        #pragma clang loop unroll(full)
        for (uint ui = 0u; ui < Q; ++ui) { best[ui] = 1e20f; }
        for (uint b = 0u; b < FANOUT; ++b) {
            uint lowEdge = srcBase | b;
            float sPrevVal = s_cost[lowEdge ^ swzSrc ^ (b >> 5u)];
            ushort lowPart = ushort(lowEdge ^ (lowEdge >> 8u));
            #pragma clang loop unroll(full)
            for (uint ui = 0u; ui < Q; ++ui) {
                ushort h = ushort(uint(uPart[ui] ^ lowPart) * 0x9E37u);
                h = ushort(uint(h ^ (h >> 7u)) * 0xC2B5u);
                ushort code = (h ^ (h >> 9u)) & 2047u;
                best[ui] = min(best[ui], sPrevVal + s_dist[code]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint ui = 0u; ui < Q; ++ui) {
            uint sNext = ((uBase + ui) << M) | mid;
            s_cost[qtip_swz(sNext)] = best[ui];
        }
        if (step + 1u < 128u) {
            qtip_fill_dist(
                s_dist, tid,
                float(tiles[tileBase + size_t(2u * (step + 1u))]),
                float(tiles[tileBase + size_t(2u * (step + 1u) + 1u)]),
                u0, norm0, u1, norm1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float localBest = 1e20f;
    uint localState = 0u;
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < Q; ++q) {
        uint s = q * 256u + tid;
        float v = s_cost[qtip_swz(s)];
        if (v < localBest || (v == localBest && s < localState)) {
            localBest = v;
            localState = s;
        }
    }
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_down(localBest, off);
        uint os = simd_shuffle_down(localState, off);
        if (ov < localBest || (ov == localBest && os < localState)) {
            localBest = ov;
            localState = os;
        }
    }
    if (lane == 0u) {
        s_redV[sg] = localBest;
        s_redS[sg] = localState;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gv = (lane < 8u) ? s_redV[lane] : 1e20f;
        uint gs = (lane < 8u) ? s_redS[lane] : 65535u;
        for (ushort off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(gv, off);
            uint os = simd_shuffle_down(gs, off);
            if (ov < gv || (ov == gv && os < gs)) {
                gv = ov;
                gs = os;
            }
        }
        if (lane == 0u) { s_redS[0] = gs; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint s0 = s_redS[0];

    #pragma clang loop unroll(full)
    for (uint q = 0u; q < Q; ++q) {
        uint s = q * 256u + tid;
        s_cost[qtip_swz(s)] = (s == s0) ? 0.0f : 1e20f;
    }
    if (tid < uint(WORDS)) { s_words[tid] = 0u; }
    qtip_fill_dist(
        s_dist, tid, float(tiles[tileBase]), float(tiles[tileBase + size_t(1)]),
        u0, norm0, u1, norm1);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t bpBase = tileIdx * size_t(128) * size_t(S4);
    for (uint step = 0u; step < 128u; ++step) {
        float best[Q];
        uchar bestB[Q];
        #pragma clang loop unroll(full)
        for (uint ui = 0u; ui < Q; ++ui) {
            best[ui] = 1e20f;
            bestB[ui] = 0u;
        }
        for (uint b = 0u; b < FANOUT; ++b) {
            uint lowEdge = srcBase | b;
            float sPrevVal = s_cost[lowEdge ^ swzSrc ^ (b >> 5u)];
            ushort lowPart = ushort(lowEdge ^ (lowEdge >> 8u));
            #pragma clang loop unroll(full)
            for (uint ui = 0u; ui < Q; ++ui) {
                ushort h = ushort(uint(uPart[ui] ^ lowPart) * 0x9E37u);
                h = ushort(uint(h ^ (h >> 7u)) * 0xC2B5u);
                ushort code = (h ^ (h >> 9u)) & 2047u;
                float cand = sPrevVal + s_dist[code];
                bool better = cand < best[ui];
                best[ui] = better ? cand : best[ui];
                bestB[ui] = better ? uchar(b) : bestB[ui];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint ui = 0u; ui < Q; ++ui) {
            uint sNext = ((uBase + ui) << M) | mid;
            s_cost[qtip_swz(sNext)] = best[ui];
        }
        const size_t bpStepBase = bpBase + size_t(step) * size_t(S4) + size_t(tid);
        #pragma clang loop unroll(full)
        for (uint q4 = 0u; q4 < Q4; ++q4) {
            uint packed4 = uint(bestB[4u * q4])
                | (uint(bestB[4u * q4 + 1u]) << 8u)
                | (uint(bestB[4u * q4 + 2u]) << 16u)
                | (uint(bestB[4u * q4 + 3u]) << 24u);
            bp_out[bpStepBase + size_t(q4) * size_t(256)] = packed4;
        }
        if (step + 1u < 128u) {
            qtip_fill_dist(
                s_dist, tid,
                float(tiles[tileBase + size_t(2u * (step + 1u))]),
                float(tiles[tileBase + size_t(2u * (step + 1u) + 1u)]),
                u0, norm0, u1, norm1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (tid == 0u) {
        uint cur = s0;
        for (int step = 127; step >= 0; --step) {
            uint midCur = cur & MID_MASK;
            uint uCur = cur >> M;
            uint tidCur = ((uCur >> Q_SHIFT) << M) | midCur;
            uint uiCur = uCur & (Q - 1u);
            uint word = bp_out[bpBase + size_t(step) * size_t(S4) + size_t(uiCur >> 2u) * size_t(256) + size_t(tidCur)];
            uint b = (word >> ((uiCur & 3u) * 8u)) & 0xFFu;
            uint bitPos = uint(step) * uint(K);
            uint wIdx = bitPos >> 5u;
            uint shift = bitPos & 31u;
            s_words[wIdx] |= (b << shift);
            if (shift + uint(K) > 32u) {
                s_words[wIdx + 1u] |= (b >> (32u - shift));
            }
            cur = ((cur << uint(K)) | b) & SMASK;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(WORDS)) {
        packed_out[tileIdx * size_t(WORDS) + size_t(tid)] = s_words[tid];
    }
    if (tid < 128u) {
        ushort edge = qtip_read_edge_tg(s_words, tid, uint(K), uint(WORDS));
        float2 dec = qtip_hyb_lookup_ptr(edge, tlut);
        hat_out[tileBase + size_t(2u * tid)] = dec.x;
        hat_out[tileBase + size_t(2u * tid + 1u)] = dec.y;
    }
    """
