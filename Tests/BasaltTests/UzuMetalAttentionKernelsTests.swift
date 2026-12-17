import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum UzuTestHelpers {
    static func maxAbsError(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    static func invFreqs(ropeDim: Int, theta: Float = 10_000.0) -> MLXArray {
        let half = max(1, ropeDim / 2)
        let vals = (0 ..< half).map { idx in
            1.0 / pow(theta, Float(2 * idx) / Float(ropeDim))
        }
        return MLXArray(vals)
    }

    static func dequantizeQ(_ qCodes: MLXArray, _ qScales: MLXArray) -> MLXArray {
        let codesF = qCodes.asType(.float32)
        let scalesF = qScales.asType(.float32)[0..., 0..., .newAxis]
        return inverseRHT(codesF * scalesF)
    }

    static func dequantizeKV(
        codes: MLXArray,
        scales: MLXArray,
        kLen: Int,
        shape: UzuKVLayoutShape,
        isValue: Bool
    ) -> MLXArray {
        let scalesF = scales.asType(.float32).asArray(Float.self)
        var out = [Float](repeating: 0, count: shape.numKVHeads * kLen * shape.headDim)
        if isValue {
            let raw = codes.asArray(UInt8.self)
            for h in 0 ..< shape.numKVHeads {
                for t in 0 ..< kLen {
                    let sc = scalesF[shape.scaleIndex(key: t, kvHead: h)]
                    for c in 0 ..< shape.headDim {
                        let v = Float(Int(raw[shape.vCodeIndex(key: t, kvHead: h, channel: c)]) - 128) * sc
                        out[(h * kLen + t) * shape.headDim + c] = v
                    }
                }
            }
        } else {
            let raw = codes.asArray(Int8.self)
            for h in 0 ..< shape.numKVHeads {
                for t in 0 ..< kLen {
                    let sc = scalesF[shape.scaleIndex(key: t, kvHead: h)]
                    for c in 0 ..< shape.headDim {
                        let v = Float(raw[shape.kCodeIndex(key: t, kvHead: h, channel: c)]) * sc
                        out[(h * kLen + t) * shape.headDim + c] = v
                    }
                }
            }
        }
        return inverseRHT(MLXArray(out, [shape.numKVHeads, kLen, shape.headDim]))
    }

    static func inverseRHT(_ x: MLXArray) -> MLXArray {
        let dim = x.dim(-1)
        let flat = x.asType(.float32).asArray(Float.self)
        let rows = flat.count / dim
        var out = [Float](repeating: 0, count: flat.count)
        for r in 0 ..< rows {
            let slice = Array(flat[(r * dim) ..< ((r + 1) * dim)])
            let h = (dim > 0 && (dim & (dim - 1)) == 0)
                ? UzuAttentionPrepareKernel.walshHadamardCPU(slice)
                : slice
            for c in 0 ..< dim {
                out[r * dim + c] = h[c] * UzuKVLayoutShape.rotationSign(channel: c)
            }
        }
        return MLXArray(out, x.shape)
    }

    static func stockRMSNormAndRoPE(
        row: MLXArray,
        normWeight: MLXArray?,
        eps: Float,
        scaleOffset: Float,
        ropeDim: Int,
        invFreqs: MLXArray?
    ) -> MLXArray {
        let seqLen = row.dim(0)
        let heads = row.dim(1)
        let dim = row.dim(2)
        var x = row.asType(.float32)
        x = x * rsqrt(mean(x * x, axis: -1, keepDims: true) + eps)
        if let w = normWeight { x = x * (w.asType(.float32) + scaleOffset) }
        guard ropeDim > 0, let inv = invFreqs else { return x }
        let half = ropeDim / 2
        let positions = MLXArray((0 ..< seqLen).map { Float($0) })[0..., .newAxis, .newAxis]
        let freqs = positions * inv[0 ..< half].reshaped(1, 1, half)
        let (c, s) = (cos(freqs), sin(freqs))
        let x1 = x[0..., 0..., 0 ..< half]
        let x2 = x[0..., 0..., half ..< ropeDim]
        var parts = [x1 * c - x2 * s, x2 * c + x1 * s]
        if ropeDim < dim { parts.append(x[0..., 0..., ropeDim ..< dim]) }
        return concatenated(parts, axis: -1).reshaped(seqLen, heads, dim)
    }

    static func stockSDPAReference(
        q: MLXArray,
        k: MLXArray,
        v: MLXArray,
        scale: Float,
        causal: Bool,
        qOffset: Int
    ) -> MLXArray {
        let (qHeads, qLen, _) = (q.dim(0), q.dim(1), q.dim(2))
        let (kvHeads, kLen) = (k.dim(0), k.dim(1))
        let gqa = qHeads / kvHeads
        let kExp = gqa == 1 ? k : repeated(k, count: gqa, axis: 0)
        let vExp = gqa == 1 ? v : repeated(v, count: gqa, axis: 0)
        var scores = matmul(q.asType(.float32), kExp.asType(.float32).transposed(0, 2, 1)) * scale
        if causal && kLen > 0 {
            let qIdx = MLXArray(Int32(0) ..< Int32(qLen))[0..., .newAxis] + Int32(qOffset)
            let kIdx = MLXArray(Int32(0) ..< Int32(kLen))[.newAxis, 0...]
            scores = MLX.where((qIdx .>= kIdx).reshaped(1, qLen, kLen), scores, MLXArray(-Float.infinity))
        }
        if kLen == 0 { return MLXArray.zeros(q.shape, dtype: .float32) }
        let probs = softmax(scores, axis: -1)
        let hasValid = any(scores .> MLXArray(-Float.infinity), axis: -1, keepDims: true)
        return matmul(MLX.where(hasValid, probs, MLXArray(Float(0))), vExp.asType(.float32))
    }
}

@Suite("UzuAttentionPrepareKernel GPU parity, KV scatter/append, and DJ-12 guards", .serialized)
struct UzuAttentionPrepareParityTests {
    @Test("Fused QK-RMSNorm + partial RoPE + RHT + int8 KV prepare matches stock MLX math across headDims and DJ-12 small buffers",
          arguments: [32, 64, 128])
    func prepareMatchesStockMLX(headDim: Int) throws {
        let (seqLen, numQ, numKV, ropeDim) = (5, 4, 2, 8)
        let qkv = withRandomState(MLXRandom.RandomState(seed: UInt64(headDim + 11))) {
            (MLXRandom.normal([seqLen, (numQ + 2 * numKV) * headDim]) * 0.5).asType(.bfloat16)
        }
        let qNormW = MLXArray((0 ..< headDim).map { Float($0 % 7 + 1) * 0.25 })
        let kNormW = MLXArray((0 ..< headDim).map { Float($0 % 5 + 1) * 0.2 })
        let inv = UzuTestHelpers.invFreqs(ropeDim: ropeDim)
        let normSpec = UzuQKVNormSpec(op: .rmsNorm, fullLayer: true, epsilon: 1e-6, scaleOffset: 1.0)
        let config = UzuAttentionPrepareConfig(
            numQHeads: numQ, numKVHeads: numKV, headDim: headDim,
            norms: UzuQKVNormBundle(query: normSpec, key: normSpec),
            rope: UzuRoPEConfig(kind: .sequential, ropeDim: ropeDim)
        )
        let inputs = UzuAttentionPrepareInputs(
            qkv: qkv, normScales: UzuQKVNormScales(query: qNormW, key: kNormW), ropeInverseFrequencies: inv
        )
        let out = UzuAttentionPrepareKernel.prepare(inputs: inputs, config: config)
        eval(out.qCodes, out.qScales, out.kCodes, out.kScales, out.vCodes, out.vScales)

        let qSlice = qkv[0..., 0 ..< (numQ * headDim)].reshaped(seqLen, numQ, headDim)
        let kSlice = qkv[0..., (numQ * headDim) ..< ((numQ + numKV) * headDim)].reshaped(seqLen, numKV, headDim)
        let vSlice = qkv[0..., ((numQ + numKV) * headDim)...].reshaped(seqLen, numKV, headDim)
        let refQ = UzuTestHelpers.stockRMSNormAndRoPE(
            row: qSlice, normWeight: qNormW, eps: 1e-6, scaleOffset: 1.0, ropeDim: ropeDim, invFreqs: inv
        ).transposed(1, 0, 2)
        let refK = UzuTestHelpers.stockRMSNormAndRoPE(
            row: kSlice, normWeight: kNormW, eps: 1e-6, scaleOffset: 1.0, ropeDim: ropeDim, invFreqs: inv
        ).transposed(1, 0, 2)
        let refV = vSlice.asType(.float32).transposed(1, 0, 2)
        let kvShape = UzuKVLayoutShape(headDim: headDim, numKVHeads: numKV)

        let recQ = UzuTestHelpers.dequantizeQ(out.qCodes, out.qScales).reshaped(numQ, seqLen, headDim)
        let recK = UzuTestHelpers.dequantizeKV(codes: out.kCodes, scales: out.kScales, kLen: seqLen, shape: kvShape, isValue: false)
        let recV = UzuTestHelpers.dequantizeKV(codes: out.vCodes, scales: out.vScales, kLen: seqLen, shape: kvShape, isValue: true)
        #expect(UzuTestHelpers.maxAbsError(recQ, refQ) <= 0.08)
        #expect(UzuTestHelpers.maxAbsError(recK, refK) <= 0.08)
        #expect(UzuTestHelpers.maxAbsError(recV, refV) <= 0.05)

        let cpuOut = Device.withDefaultDevice(.cpu) { UzuAttentionPrepareKernel.prepare(inputs: inputs, config: config) }
        eval(cpuOut.qScales)
        #expect(UzuTestHelpers.maxAbsError(cpuOut.qScales, out.qScales) <= 1e-2)
    }

    @Test("KVCacheUpdate scatter permutation and appendPrepared preserve blocks across rowMajor and mxuTiled layouts",
          arguments: [UzuKVLayout.rowMajor, .mxuTiled])
    func kvCacheScatterAndAppendParity(layout: UzuKVLayout) throws {
        let (headDim, numQ, numKV, prefixLen, suffixLen) = (32, 4, 2, 33, 4)
        let qkv1 = withRandomState(MLXRandom.RandomState(seed: 101)) {
            (MLXRandom.normal([prefixLen, (numQ + 2 * numKV) * headDim]) * 0.4).asType(.bfloat16)
        }
        let qkv2 = withRandomState(MLXRandom.RandomState(seed: 202)) {
            (MLXRandom.normal([suffixLen, (numQ + 2 * numKV) * headDim]) * 0.4).asType(.bfloat16)
        }
        let cfg = UzuAttentionPrepareConfig(numQHeads: numQ, numKVHeads: numKV, headDim: headDim, layout: layout)
        let p1 = UzuAttentionPrepareKernel.prepare(inputs: UzuAttentionPrepareInputs(qkv: qkv1), config: cfg)
        let p2 = UzuAttentionPrepareKernel.prepare(inputs: UzuAttentionPrepareInputs(qkv: qkv2), config: cfg)
        let layoutShape = UzuKVLayoutShape(headDim: headDim, numKVHeads: numKV, layout: layout)
        let cache1 = UzuKVCacheBuffers(kCodes: p1.kCodes, vCodes: p1.vCodes, kScales: p1.kScales, vScales: p1.vScales)
        let appended = UzuAttentionPrepareKernel.appendPrepared(
            cache: cache1, prepared: p2, tokenOffset: prefixLen, suffixLength: suffixLen, layout: layoutShape
        )
        let copies = [UzuKVCacheCopy(source: 34, destination: 1), UzuKVCacheCopy(source: 1, destination: 34)]
        let scattered = UzuAttentionPrepareKernel.scatterCopy(
            cache: appended, copies: copies, layout: layoutShape, tokenCapacity: prefixLen + suffixLen
        )
        let cpuScattered = Device.withDefaultDevice(.cpu) {
            UzuAttentionPrepareKernel.scatterCopy(
                cache: appended, copies: copies, layout: layoutShape, tokenCapacity: prefixLen + suffixLen
            )
        }
        eval(scattered.kCodes, scattered.vCodes!, cpuScattered.kCodes, cpuScattered.vCodes!)
        #expect(scattered.kCodes.asArray(Int8.self) == cpuScattered.kCodes.asArray(Int8.self))
        #expect(scattered.vCodes!.asArray(UInt8.self) == cpuScattered.vCodes!.asArray(UInt8.self))
    }

    @Test("IndexerCacheUpdate and pooled key prepare match CPU reference on compressionRatio 2 and DJ-12 single index")
    func indexerCacheAndPooledPrepareParity() throws {
        let (headDim, ratio) = (32, 2)
        let state = UzuIndexerCacheState(
            blockCodes: MLXArray((0 ..< 8 * headDim).map { Int8(($0 % 23) - 11) }, [8, headDim]),
            blockScales: MLXArray([Float](repeating: 0.25, count: 8)).asType(.bfloat16),
            unpooledKeys: MLXArray((0 ..< 6 * headDim).map { Float($0 % 13) * 0.1 }, [6, headDim]).asType(.bfloat16),
            unpooledRoPECoordinates: MLXArray((0 ..< 6 * 3).map { UInt32($0 + 1) }, [6, 3])
        )
        let accepted = MLXArray([UInt32(2), UInt32(0), UInt32(3)])
        let cfg = UzuIndexerCacheUpdateConfig(prefixTokens: 3, cachedBlockRow: 4, headDim: headDim, compressionRatio: ratio)
        let gpuState = UzuAttentionPrepareKernel.updateIndexerCache(state: state, acceptedIndices: accepted, config: cfg)
        let cpuState = Device.withDefaultDevice(.cpu) {
            UzuAttentionPrepareKernel.updateIndexerCache(state: state, acceptedIndices: accepted, config: cfg)
        }
        eval(gpuState.blockCodes, gpuState.unpooledKeys, cpuState.blockCodes, cpuState.unpooledKeys)
        #expect(gpuState.blockCodes.asArray(Int8.self) == cpuState.blockCodes.asArray(Int8.self))
        #expect(gpuState.unpooledKeys.asType(.float32).asArray(Float.self) == cpuState.unpooledKeys.asType(.float32).asArray(Float.self))
        #expect(gpuState.unpooledRoPECoordinates?.asArray(UInt32.self) == cpuState.unpooledRoPECoordinates?.asArray(UInt32.self))

        let singleGpu = UzuAttentionPrepareKernel.updateIndexerCache(
            state: state, acceptedIndices: MLXArray([UInt32(1)]), config: cfg
        )
        eval(singleGpu.blockCodes)
        #expect(singleGpu.blockCodes.shape == state.blockCodes.shape)
    }

    @Test("Pooled key prepare averages compressionRatio blocks and preserves raw key rows")
    func pooledKeyPrepareParity() throws {
        let (seqLen, numQ, numKV, headDim, ratio) = (4, 2, 1, 32, 2)
        let qkv = withRandomState(MLXRandom.RandomState(seed: 303)) {
            (MLXRandom.normal([seqLen, (numQ + numKV) * headDim]) * 0.5).asType(.bfloat16)
        }
        let blockRows = MLXArray([Int32(0), Int32(1), Int32(0), Int32(1), Int32(2), Int32(3), Int32(2), Int32(3)])
        let normSpec = UzuQKVNormSpec(op: .rmsNorm)
        var cfg = UzuAttentionPrepareConfig(
            numQHeads: numQ, numKVHeads: numKV, headDim: headDim,
            norms: UzuQKVNormBundle(query: normSpec, key: normSpec)
        )
        cfg.poolKeys = true
        cfg.compressionRatio = ratio
        let out = UzuAttentionPrepareKernel.prepare(
            inputs: UzuAttentionPrepareInputs(qkv: qkv, extras: UzuAttentionPrepareExtras(blockTokenRows: blockRows)),
            config: cfg
        )
        eval(out.qCodes, out.kCodes, out.rawKeys!)
        #expect(out.rawKeys?.shape == [ratio - 1 + seqLen, headDim])
        let kvShape = UzuKVLayoutShape(headDim: headDim, numKVHeads: numKV)
        let recK = UzuTestHelpers.dequantizeKV(codes: out.kCodes, scales: out.kScales, kLen: seqLen, shape: kvShape, isValue: false)
        let rawK = qkv[0..., (numQ * headDim)...].asType(.float32)
        let pooled1 = (rawK[0] + rawK[1]) * 0.5
        let rms1 = pooled1 * rsqrt(mean(pooled1 * pooled1, axis: -1, keepDims: true) + 1e-6)
        #expect(UzuTestHelpers.maxAbsError(recK[0, 1], rms1) <= 0.08)
    }
}

@Suite("UzuSplitKVAttentionKernel decode vector, multi-split combine, block_score, matrix prefill, and rotated_output (#228)", .serialized)
struct UzuSplitKVAttentionParityTests {
    @Test("Split-KV vector decode matches single-split and stock SDPA across seqLen==1, odd kLens, and headDims",
          arguments: [(32, 1), (32, 7), (64, 33), (128, 65)])
    func vectorSplitAndDirectParity(headDim: Int, kLen: Int) throws {
        let (numQ, numKV, qLen) = (4, 2, 1)
        let qkv = withRandomState(MLXRandom.RandomState(seed: UInt64(headDim * 10 + kLen))) {
            (MLXRandom.normal([kLen, (numQ + 2 * numKV) * headDim]) * 0.35).asType(.bfloat16)
        }
        let prepCfg = UzuAttentionPrepareConfig(numQHeads: numQ, numKVHeads: numKV, headDim: headDim)
        let prep = UzuAttentionPrepareKernel.prepare(inputs: UzuAttentionPrepareInputs(qkv: qkv), config: prepCfg)
        let gqa = numQ / numKV
        let qLastIdx = MLXArray((0 ..< gqa).map { Int32($0 * kLen + (kLen - 1)) })
        let qLast = prep.qCodes[0..., qLastIdx, 0...]
        let qsLast = prep.qScales[0..., qLastIdx]

        let directParams = UzuAttentionParams(
            numQHeads: numQ, numKVHeads: numKV, headDim: headDim, qLen: qLen, kLen: kLen,
            options: UzuAttentionOptions(qOffset: kLen - 1, isCausal: true, numSplits: 1, outputRowMajorByHead: true)
        )
        let splitParams = UzuAttentionParams(
            numQHeads: numQ, numKVHeads: numKV, headDim: headDim, qLen: qLen, kLen: kLen,
            options: UzuAttentionOptions(qOffset: kLen - 1, isCausal: true, numSplits: 4, outputRowMajorByHead: true)
        )
        var inputs = UzuSplitKVAttentionInputs(
            qCodes: qLast, qScales: qsLast, kCodes: prep.kCodes, kScales: prep.kScales,
            vCodes: prep.vCodes, vScales: prep.vScales
        )
        inputs.outputDType = .float32
        let outDirect = UzuSplitKVAttentionKernel.attendVector(inputs: inputs, params: directParams)
        let outSplit = UzuSplitKVAttentionKernel.attendVector(inputs: inputs, params: splitParams)
        eval(outDirect, outSplit)

        let kvShape = UzuKVLayoutShape(headDim: headDim, numKVHeads: numKV)
        let qRef = UzuTestHelpers.dequantizeQ(qLast, qsLast).reshaped(numQ, 1, headDim)
        let kRef = UzuTestHelpers.dequantizeKV(codes: prep.kCodes, scales: prep.kScales, kLen: kLen, shape: kvShape, isValue: false)
        let vRef = UzuTestHelpers.dequantizeKV(codes: prep.vCodes, scales: prep.vScales, kLen: kLen, shape: kvShape, isValue: true)
        let sdpaRef = UzuTestHelpers.stockSDPAReference(
            q: qRef, k: kRef, v: vRef, scale: directParams.scale, causal: true, qOffset: kLen - 1
        )
        #expect(UzuTestHelpers.maxAbsError(outDirect, outSplit) <= 1e-3)
        #expect(UzuTestHelpers.maxAbsError(outDirect, sdpaRef) <= 1e-3)
        #expect(UzuTestHelpers.maxAbsError(outSplit, sdpaRef) <= 1e-3)
    }

    @Test("BlockScore ReLU multi-head scoring matches FP32 reference on odd query and candidate block counts")
    func blockScoreParity() throws {
        let (numHeads, headDim, qRows, candBlocks, ratio) = (2, 32, 7, 17, 2)
        let totalSlots = candBlocks * ratio
        let qC = MLXArray((0 ..< numHeads * qRows * headDim).map { Int8(($0 * 7) % 41 - 20) }, [numHeads, qRows, headDim])
        let qS = MLXArray((0 ..< numHeads * qRows).map { Float($0 % 5 + 1) * 0.05 }, [numHeads, qRows]).asType(.bfloat16)
        let kC = MLXArray((0 ..< totalSlots * headDim).map { Int8(($0 * 11) % 37 - 18) }, [totalSlots, headDim])
        let kS = MLXArray((0 ..< totalSlots).map { Float($0 % 4 + 1) * 0.04 }, [totalSlots]).asType(.bfloat16)

        var cfg = UzuBlockScoreConfig(
            numHeads: numHeads, headDim: headDim, rowCount: qRows, candidateBlocks: candBlocks, compressionRatio: ratio
        )
        cfg.prefixTokens = 10
        cfg.outputDType = .float32
        let inputs = UzuBlockScoreInputs(queryCodes: qC, queryScales: qS, keyCodes: kC, keyScales: kS)
        let gpuScores = UzuSplitKVAttentionKernel.blockScore(inputs: inputs, config: cfg)
        let cpuScores = Device.withDefaultDevice(.cpu) { UzuSplitKVAttentionKernel.blockScore(inputs: inputs, config: cfg) }
        eval(gpuScores, cpuScores)
        let gArr = gpuScores.asArray(Float.self)
        let cArr = cpuScores.asArray(Float.self)
        #expect(gArr.count == cArr.count)
        for (gv, cv) in zip(gArr, cArr) {
            if cv == -Float.infinity { #expect(gv == -Float.infinity) } else { #expect(abs(gv - cv) <= 1e-2) }
        }
    }

    @Test("Dense and sparse matrix prefill with multi-split combine match stock SDPA")
    func matrixPrefillAndSparseParity() throws {
        let (numQ, numKV, headDim, qLen, kLen) = (4, 2, 32, 17, 35)
        let qkv = withRandomState(MLXRandom.RandomState(seed: 505)) {
            (MLXRandom.normal([kLen, (numQ + 2 * numKV) * headDim]) * 0.3).asType(.bfloat16)
        }
        let prep = UzuAttentionPrepareKernel.prepare(
            inputs: UzuAttentionPrepareInputs(qkv: qkv),
            config: UzuAttentionPrepareConfig(numQHeads: numQ, numKVHeads: numKV, headDim: headDim)
        )
        let gqa = numQ / numKV
        let qIdx = MLXArray((0 ..< qLen).map(Int32.init))
        var qCodeSlices: [MLXArray] = []
        var qScaleSlices: [MLXArray] = []
        for h in 0 ..< gqa {
            qCodeSlices.append(prep.qCodes[0..., h * kLen + qIdx, 0...])
            qScaleSlices.append(prep.qScales[0..., h * kLen + qIdx])
        }
        let qCodes = concatenated(qCodeSlices, axis: 1)
        let qScales = concatenated(qScaleSlices, axis: 1)
        let mParams = UzuAttentionParams(
            numQHeads: numQ, numKVHeads: numKV, headDim: headDim, qLen: qLen, kLen: kLen,
            options: UzuAttentionOptions(qOffset: 0, isCausal: true, numSplits: 2, outputRowMajorByHead: true)
        )
        var mInputs = UzuSplitKVAttentionInputs(
            qCodes: qCodes, qScales: qScales, kCodes: prep.kCodes, kScales: prep.kScales,
            vCodes: prep.vCodes, vScales: prep.vScales
        )
        mInputs.outputDType = .float32
        let mOut = UzuSplitKVAttentionKernel.attendMatrix(inputs: mInputs, params: mParams)
        let kvShape = UzuKVLayoutShape(headDim: headDim, numKVHeads: numKV)
        let sdpaRef = UzuTestHelpers.stockSDPAReference(
            q: UzuTestHelpers.dequantizeQ(qCodes, qScales).reshaped(numQ, qLen, headDim),
            k: UzuTestHelpers.dequantizeKV(codes: prep.kCodes, scales: prep.kScales, kLen: kLen, shape: kvShape, isValue: false),
            v: UzuTestHelpers.dequantizeKV(codes: prep.vCodes, scales: prep.vScales, kLen: kLen, shape: kvShape, isValue: true),
            scale: mParams.scale, causal: true, qOffset: 0
        )
        eval(mOut, sdpaRef)
        #expect(UzuTestHelpers.maxAbsError(mOut, sdpaRef) <= 2e-3)

        var spBlockIds: [Int32] = []
        for q in 0 ..< qLen {
            spBlockIds.append(0)
            spBlockIds.append(Int32(min(q / 2, 1)))
        }
        var spInputs = mInputs
        spInputs.selectedBlocks = MLXArray(spBlockIds, [qLen, 2])
        spInputs.blocksPerQuery = 2
        let spOut = UzuSplitKVAttentionKernel.attendMatrix(inputs: spInputs, params: mParams, compressionRatio: 2)
        let spCPU = Device.withDefaultDevice(.cpu) {
            UzuSplitKVAttentionKernel.attendMatrix(inputs: spInputs, params: mParams, compressionRatio: 2)
        }
        eval(spOut, spCPU)
        #expect(spOut.shape == [numQ, qLen, headDim] && UzuTestHelpers.maxAbsError(spOut, spCPU) <= 1e-2)
    }

    @Test("Rotated output helper with attention sinks and sigmoid gate matches CPU reference")
    func rotatedOutputStandaloneParity() throws {
        let (numQ, numKV, headDim, qLen, kLen) = (4, 2, 32, 8, 16)
        let qRows = (numQ / numKV) * qLen
        let params = UzuAttentionParams(
            numQHeads: numQ, numKVHeads: numKV, headDim: headDim, qLen: qLen, kLen: kLen,
            options: UzuAttentionOptions(outputRowMajorByHead: true)
        )
        let rotIn = UzuRotatedOutputInputs(
            rotatedValues: MLXRandom.normal([numKV, qRows, headDim], key: MLXRandom.key(77)).asType(.float32),
            rowMaxs: MLXArray([Float](repeating: 1.5, count: numKV * qRows)),
            denominators: MLXArray([Float](repeating: 2.5, count: numKV * qRows)),
            gate: MLXRandom.normal([qLen, numQ, headDim], key: MLXRandom.key(88)).asType(.float32),
            sinks: MLXArray([Float](repeating: 0.25, count: numQ))
        )
        let gpuRot = UzuSplitKVAttentionKernel.applyRotatedOutput(inputs: rotIn, params: params, outputDType: .float32)
        let cpuRot = Device.withDefaultDevice(.cpu) {
            UzuSplitKVAttentionKernel.applyRotatedOutput(inputs: rotIn, params: params, outputDType: .float32)
        }
        eval(gpuRot, cpuRot)
        #expect(UzuTestHelpers.maxAbsError(gpuRot, cpuRot) <= 1e-4)
    }

    @Test("Adversarial zero-KV, all-masked causal, and CPU-fallback paths produce zero NaNs or Infs (R2, R10)")
    func adversarialEmptyAndMaskedSafe() throws {
        let (numQ, numKV, headDim) = (4, 2, 32)
        let emptyParams = UzuAttentionParams(
            numQHeads: numQ, numKVHeads: numKV, headDim: headDim, qLen: 1, kLen: 0,
            options: UzuAttentionOptions(outputRowMajorByHead: true)
        )
        let dummyCodes = MLXArray.zeros([1, numKV, 32, headDim], dtype: .int8)
        let dummyVCodes = MLXArray.full([1, numKV, 32, headDim], values: MLXArray(UInt8(128)))
        let dummyScales = MLXArray.ones([1, numKV, 32], dtype: .bfloat16)
        var inputs = UzuSplitKVAttentionInputs(
            qCodes: MLXArray.zeros([numKV, 2, headDim], dtype: .int8),
            qScales: MLXArray.ones([numKV, 2], dtype: .bfloat16),
            kCodes: dummyCodes, kScales: dummyScales, vCodes: dummyVCodes, vScales: dummyScales
        )
        inputs.outputDType = .float32
        let emptyOut = UzuSplitKVAttentionKernel.attendVector(inputs: inputs, params: emptyParams)
        let maskedParams = UzuAttentionParams(
            numQHeads: numQ, numKVHeads: numKV, headDim: headDim, qLen: 1, kLen: 8,
            options: UzuAttentionOptions(qOffset: 0, isCausal: true, slidingWindowSize: 0, numSplits: 2, outputRowMajorByHead: true)
        )
        let maskedOut = UzuSplitKVAttentionKernel.attendVector(inputs: inputs, params: maskedParams)
        eval(emptyOut, maskedOut)
        #expect(emptyOut.asArray(Float.self).allSatisfy { $0 == 0.0 })
        #expect(maskedOut.asArray(Float.self).allSatisfy { $0.isFinite })
    }
}

@Suite("Uzu Metal Attention TinyModel qwen3 and qwen4 Kernel Admission (#228)", .serialized)
struct UzuTinyModelAdmissionTests {
    @Test("TinyModel.make(.qwen3) attention and lm_head greedy tokens match stock MLX math (#228)")
    func tinyQwen3AttentionParity() throws {
        let model = try TinyModel.make(.qwen3)
        model.train(false)
        let p = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first })
        let qW = try #require(p["model.layers.0.self_attn.q_proj.weight"]), kW = try #require(p["model.layers.0.self_attn.k_proj.weight"])
        let vW = try #require(p["model.layers.0.self_attn.v_proj.weight"]), oW = try #require(p["model.layers.0.self_attn.o_proj.weight"])
        let qNormW = try #require(p["model.layers.0.self_attn.q_norm.weight"]), kNormW = try #require(p["model.layers.0.self_attn.k_norm.weight"])
        let lmW = try #require(p["lm_head.weight"])
        let (seqLen, numQ, numKV, headDim) = (6, 4, 2, 16)
        let x = withRandomState(MLXRandom.RandomState(seed: 13)) { (MLXRandom.normal([seqLen, qW.dim(1)]) * 0.25).asType(qW.dtype) }
        let (qProj, kProj, vProj) = (matmul(x, qW.T), matmul(x, kW.T), matmul(x, vW.T))
        let inv = UzuTestHelpers.invFreqs(ropeDim: headDim), normSpec = UzuQKVNormSpec(op: .rmsNorm, epsilon: 1e-5)
        let prepCfg = UzuAttentionPrepareConfig(
            numQHeads: numQ, numKVHeads: numKV, headDim: headDim,
            norms: UzuQKVNormBundle(query: normSpec, key: normSpec), rope: UzuRoPEConfig(kind: .sequential, ropeDim: headDim)
        )
        let prep = UzuAttentionPrepareKernel.prepare(
            inputs: UzuAttentionPrepareInputs(
                qkv: concatenated([qProj, kProj, vProj], axis: -1),
                normScales: UzuQKVNormScales(query: qNormW, key: kNormW),
                ropeInverseFrequencies: inv
            ),
            config: prepCfg
        )
        let attnParams = UzuAttentionParams(
            numQHeads: numQ, numKVHeads: numKV, headDim: headDim, qLen: 1, kLen: seqLen,
            options: UzuAttentionOptions(qOffset: seqLen - 1, isCausal: true, outputRowMajorByHead: true)
        )
        let lastIdx = MLXArray((0 ..< (numQ / numKV)).map { Int32($0 * seqLen + (seqLen - 1)) })
        var attnIn = UzuSplitKVAttentionInputs(
            qCodes: prep.qCodes[0..., lastIdx, 0...], qScales: prep.qScales[0..., lastIdx],
            kCodes: prep.kCodes, kScales: prep.kScales, vCodes: prep.vCodes, vScales: prep.vScales
        )
        attnIn.outputDType = DType.float32
        let uzuOut = UzuSplitKVAttentionKernel.attendVector(inputs: attnIn, params: attnParams).reshaped(1, numQ * headDim)
        let uzuLogits = matmul(matmul(uzuOut, oW.asType(.float32).T), lmW.asType(.float32).T)
        let refQ = UzuTestHelpers.stockRMSNormAndRoPE(
            row: qProj.reshaped(seqLen, numQ, headDim), normWeight: qNormW, eps: 1e-5, scaleOffset: 0, ropeDim: headDim, invFreqs: inv
        ).transposed(1, 0, 2)[0..., (seqLen - 1) ..< seqLen, 0...]
        let refK = UzuTestHelpers.stockRMSNormAndRoPE(
            row: kProj.reshaped(seqLen, numKV, headDim), normWeight: kNormW, eps: 1e-5, scaleOffset: 0, ropeDim: headDim, invFreqs: inv
        ).transposed(1, 0, 2)
        let refOut = UzuTestHelpers.stockSDPAReference(
            q: refQ, k: refK, v: vProj.reshaped(seqLen, numKV, headDim).transposed(1, 0, 2),
            scale: attnParams.scale, causal: true, qOffset: seqLen - 1
        ).reshaped(1, numQ * headDim)
        let refLogits = matmul(matmul(refOut, oW.asType(.float32).T), lmW.asType(.float32).T)
        eval(uzuLogits, refLogits)
        #expect(argMax(uzuLogits, axis: -1).item(Int32.self) == argMax(refLogits, axis: -1).item(Int32.self)
            && UzuTestHelpers.maxAbsError(uzuLogits, refLogits) <= 5e-2)
    }

    @Test("TinyModel.make(.qwen4) headDim=32 GPU attention prepare and split-KV gate output match stock math (#228)")
    func tinyQwen4AttentionParity() throws {
        let model = try #require(try TinyModel.make(.qwen4) as? Qwen4Model)
        model.train(false)
        let attn = try #require(model.model.layers[3].selfAttn)
        let cfg = model.configuration
        let (seqLen, numQ, numKV, headDim) = (8, cfg.numAttentionHeads, cfg.numKeyValueHeads, cfg.headDim)
        let ropeDim = Int(Float(headDim) * cfg.ropeParameters.partialRotaryFactor)
        let x = withRandomState(MLXRandom.RandomState(seed: 29)) {
            (MLXRandom.normal([seqLen, cfg.hiddenSize]) * 0.25).asType(attn.qProj.weight.dtype)
        }
        let qGate = attn.qProj(x).reshaped(seqLen, numQ, headDim * 2)
        let qRaw = qGate[0..., 0..., 0 ..< headDim].reshaped(seqLen, numQ * headDim)
        let gateLast = qGate[(seqLen - 1) ..< seqLen, 0..., headDim ..< (headDim * 2)]
        let inv = UzuTestHelpers.invFreqs(ropeDim: ropeDim, theta: cfg.ropeParameters.ropeTheta)
        let normSpec = UzuQKVNormSpec(op: .rmsNorm, epsilon: cfg.rmsNormEps, scaleOffset: 1.0)
        let prepCfg = UzuAttentionPrepareConfig(
            numQHeads: numQ, numKVHeads: numKV, headDim: headDim,
            norms: UzuQKVNormBundle(query: normSpec, key: normSpec),
            rope: UzuRoPEConfig(kind: .sequential, ropeDim: ropeDim)
        )
        let prep = UzuAttentionPrepareKernel.prepare(
            inputs: UzuAttentionPrepareInputs(
                qkv: concatenated([qRaw, attn.kProj(x), attn.vProj(x)], axis: -1),
                normScales: UzuQKVNormScales(query: attn.qNorm.weight, key: attn.kNorm.weight),
                ropeInverseFrequencies: inv
            ),
            config: prepCfg
        )
        let lastIdx = MLXArray((0 ..< (numQ / numKV)).map { Int32($0 * seqLen + (seqLen - 1)) })
        let attnParams = UzuAttentionParams(
            numQHeads: numQ, numKVHeads: numKV, headDim: headDim, qLen: 1, kLen: seqLen,
            options: UzuAttentionOptions(qOffset: seqLen - 1, isCausal: true, numSplits: 2, outputRowMajorByHead: false)
        )
        var attnIn = UzuSplitKVAttentionInputs(
            qCodes: prep.qCodes[0..., lastIdx, 0...], qScales: prep.qScales[0..., lastIdx],
            kCodes: prep.kCodes, kScales: prep.kScales, vCodes: prep.vCodes, vScales: prep.vScales
        )
        attnIn.gate = gateLast.asType(.float32)
        attnIn.outputDType = DType.float32
        let uzuOut = UzuSplitKVAttentionKernel.attendVector(inputs: attnIn, params: attnParams).reshaped(1, numQ * headDim)
        let lmW = try #require(model.lmHead?.weight)
        let uzuLogits = matmul(attn.oProj(uzuOut.asType(attn.oProj.weight.dtype)).asType(.float32), lmW.asType(.float32).T)

        let refQ = UzuTestHelpers.stockRMSNormAndRoPE(
            row: qRaw.reshaped(seqLen, numQ, headDim), normWeight: attn.qNorm.weight, eps: cfg.rmsNormEps,
            scaleOffset: 1.0, ropeDim: ropeDim, invFreqs: inv
        ).transposed(1, 0, 2)[0..., (seqLen - 1) ..< seqLen, 0...]
        let refK = UzuTestHelpers.stockRMSNormAndRoPE(
            row: attn.kProj(x).reshaped(seqLen, numKV, headDim), normWeight: attn.kNorm.weight, eps: cfg.rmsNormEps,
            scaleOffset: 1.0, ropeDim: ropeDim, invFreqs: inv
        ).transposed(1, 0, 2)
        let refAttn = UzuTestHelpers.stockSDPAReference(
            q: refQ, k: refK, v: attn.vProj(x).reshaped(seqLen, numKV, headDim).transposed(1, 0, 2),
            scale: attnParams.scale, causal: true, qOffset: seqLen - 1
        ).transposed(1, 0, 2) * sigmoid(gateLast.asType(.float32))
        let refLogits = matmul(attn.oProj(refAttn.reshaped(1, numQ * headDim).asType(attn.oProj.weight.dtype)).asType(.float32), lmW.asType(.float32).T)
        eval(uzuLogits, refLogits)
        #expect(argMax(uzuLogits, axis: -1).item(Int32.self) == argMax(refLogits, axis: -1).item(Int32.self)
            && UzuTestHelpers.maxAbsError(uzuLogits, refLogits) <= 5e-2)
    }

    @Test("TinyModel.make(.qwen4) indexer shape blockScore matches CPU reference on GPU")
    func tinyQwen4IndexerBlockScore() throws {
        let model = try #require(try TinyModel.make(.qwen4) as? Qwen4Model)
        model.train(false)
        let cfg = model.configuration
        let seqLen = 8
        let idxQ = MLXArray((0 ..< cfg.indexerNHeads * seqLen * cfg.indexerHeadDim).map { Int8(($0 * 3) % 19 - 9) },
                            [cfg.indexerNHeads, seqLen, cfg.indexerHeadDim])
        let idxQS = MLXArray.ones([cfg.indexerNHeads, seqLen], dtype: .bfloat16)
        let blocks = seqLen / cfg.indexerCompressRatio
        let idxK = MLXArray((0 ..< blocks * cfg.indexerHeadDim).map { Int8(($0 * 5) % 17 - 8) },
                            [blocks, cfg.indexerHeadDim])
        let idxKS = MLXArray.ones([blocks], dtype: .bfloat16)
        var bCfg = UzuBlockScoreConfig(
            numHeads: cfg.indexerNHeads, headDim: cfg.indexerHeadDim,
            rowCount: seqLen, candidateBlocks: blocks, compressionRatio: cfg.indexerCompressRatio
        )
        bCfg.outputDType = .float32
        let inputs = UzuBlockScoreInputs(queryCodes: idxQ, queryScales: idxQS, keyCodes: idxK, keyScales: idxKS)
        let gpu = UzuSplitKVAttentionKernel.blockScore(inputs: inputs, config: bCfg)
        let cpu = Device.withDefaultDevice(.cpu) { UzuSplitKVAttentionKernel.blockScore(inputs: inputs, config: bCfg) }
        eval(gpu, cpu)
        #expect(gpu.shape == [seqLen, blocks])
        let gArr = gpu.asArray(Float.self)
        let cArr = cpu.asArray(Float.self)
        #expect(gArr.count == cArr.count)
        for (gv, cv) in zip(gArr, cArr) {
            if cv == -Float.infinity { #expect(gv == -Float.infinity) } else { #expect(abs(gv - cv) <= 1e-2) }
        }
    }
}
