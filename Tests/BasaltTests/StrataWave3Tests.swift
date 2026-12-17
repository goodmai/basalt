import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

private enum Wave3GDNFixture {
    static func makeConfig(geometry g: Qwen4GDNGeometry, useSigmoid: Bool = true) throws -> Qwen4Configuration {
        let gate = useSigmoid ? "sigmoid" : "silu"
        let json = """
            {"model_type": "qwen4_text", "vocab_size": 64, "hidden_size": 64, "num_hidden_layers": 1,
             "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
             "rms_norm_eps": 1e-6, "output_gate_type": "\(gate)", "layer_types": ["linear_attention"],
             "linear_num_key_heads": \(g.numKHeads), "linear_num_value_heads": \(g.numVHeads),
             "linear_key_head_dim": \(g.headKDim), "linear_value_head_dim": \(g.headVDim),
             "linear_conv_kernel_dim": \(g.convKernelSize), "hc_count": 2, "hc_lowrank": 32}
            """
        return try JSONDecoder.json5().decode(Qwen4Configuration.self, from: Data(json.utf8)).validated()
    }

    static func makeInputs(
        geometry g: Qwen4GDNGeometry,
        batch: Int,
        steps: Int,
        dtype: DType,
        seed: UInt64
    ) -> Qwen4GDNDecodeInputs {
        let qkv = MLXRandom.normal([batch, steps, g.convDim], scale: 0.3, key: MLXRandom.key(seed)).asType(dtype)
        let z = MLXRandom.normal([batch, steps, g.numVHeads, g.headVDim], scale: 0.3, key: MLXRandom.key(seed + 1)).asType(dtype)
        let a = MLXRandom.normal([batch, steps, g.numVHeads], scale: 0.3, key: MLXRandom.key(seed + 2)).asType(dtype)
        let b = MLXRandom.normal([batch, steps, g.numVHeads], scale: 0.3, key: MLXRandom.key(seed + 3)).asType(dtype)
        let cw = MLXRandom.normal([g.convDim, g.convKernelSize, 1], scale: 0.25, key: MLXRandom.key(seed + 4)).asType(dtype)
        let aLog = MLXRandom.uniform(low: -1.5, high: 0.5, [g.numVHeads], key: MLXRandom.key(seed + 5)).asType(dtype)
        let dtBias = MLXRandom.uniform(low: -0.5, high: 0.5, [g.numVHeads], key: MLXRandom.key(seed + 6)).asType(dtype)
        let normW = MLXRandom.uniform(low: 0.5, high: 1.5, [g.headVDim], key: MLXRandom.key(seed + 7)).asType(dtype)
        let prior = MLXRandom.normal([batch, g.stateLen, g.convDim], scale: 0.2, key: MLXRandom.key(seed + 8)).asType(dtype)
        let state = MLXRandom.normal([batch, g.numVHeads, g.headVDim, g.headKDim], scale: 0.1, key: MLXRandom.key(seed + 9))
        return Qwen4GDNDecodeInputs(
            qkv: qkv, z: z, a: a, b: b, convWeight: cw, aLog: aLog, dtBias: dtBias, normWeight: normW,
            priorConv: prior, recState: state, eps: 1e-6, useSigmoid: true
        )
    }

    static func stepReference(
        _ inputs: Qwen4GDNDecodeInputs,
        geometry g: Qwen4GDNGeometry,
        steps: Int
    ) -> (gated: MLXArray, convAt: [MLXArray], recAt: [MLXArray]) {
        var curConv = inputs.priorConv
        var curRec = inputs.recState
        var outs: [MLXArray] = []
        var convHistory: [MLXArray] = []
        var recHistory: [MLXArray] = []
        for t in 0 ..< steps {
            let stepIn = Qwen4GDNDecodeInputs(
                qkv: inputs.qkv[0..., t ..< (t + 1), 0...],
                z: inputs.z[0..., t ..< (t + 1), 0..., 0...],
                a: inputs.a[0..., t ..< (t + 1), 0...],
                b: inputs.b[0..., t ..< (t + 1), 0...],
                convWeight: inputs.convWeight, aLog: inputs.aLog, dtBias: inputs.dtBias,
                normWeight: inputs.normWeight, priorConv: curConv, recState: curRec,
                eps: inputs.eps, useSigmoid: inputs.useSigmoid
            )
            let res = Qwen4GDNMetalKernel.step(stepIn, geometry: g)!
            outs.append(res.gated)
            curConv = res.nextConvState
            curRec = res.nextRecState
            convHistory.append(res.nextConvState)
            recHistory.append(res.nextRecState)
        }
        return (concatenated(outs, axis: 1), convHistory, recHistory)
    }
}

private enum Wave3QSAFixture {
    static func referenceSparseScores(
        queries: MLXArray,
        compressedKeys: MLXArray,
        pastOffset: Int,
        compressRatio: Int
    ) -> MLXArray {
        let (b, s, _, id) = (queries.dim(0), queries.dim(1), queries.dim(2), queries.dim(3))
        let gTotal = compressedKeys.dim(1)
        let scale = 1.0 / Float(id).squareRoot()
        let raw = matmul(
            queries.asType(.float32),
            compressedKeys.asType(.float32).swappedAxes(-1, -2).expandedDimensions(axis: 1)
        )
        let sumRelu = maximum(raw, 0).sum(axis: -2) * scale
        let linds = MLXArray(Int32(pastOffset) ..< Int32(pastOffset + s)).reshaped(1, s, 1)
        let completeGroups = MLX.floorDivide(linds + 1, Int32(compressRatio))
        let groupIds = MLXArray(Int32(0) ..< Int32(gTotal)).reshaped(1, 1, gTotal)
        let valid = broadcast(groupIds .< completeGroups, to: [b, s, gTotal])
        return MLX.where(valid, sumRelu, MLXArray(-Float.infinity))
    }

    static func referenceTopKCellIds(
        scores: MLXArray,
        pastOffset: Int,
        geometry g: Qwen4QSASparseGeometry
    ) -> [[Int32]] {
        let s = scores.dim(1)
        let gTotal = scores.dim(2)
        eval(scores)
        let flat = scores.asArray(Float.self)
        var out: [[Int32]] = []
        for t in 0 ..< s {
            let nkv = pastOffset + t + 1
            let cg = nkv / g.compressRatio
            let tailStart = cg * g.compressRatio
            if cg <= g.groupBudget {
                out.append((0 ..< nkv).map(Int32.init))
                continue
            }
            let rowStart = t * gTotal
            let pairs = (0 ..< cg).map { blk in (blk, flat[rowStart + blk]) }
            let top = pairs.sorted { a, b in
                a.1 == b.1 ? (a.0 < b.0) : (a.1 > b.1)
            }.prefix(g.groupBudget).map(\.0).sorted()
            var cells: [Int32] = []
            for blk in top {
                for c in 0 ..< g.compressRatio {
                    cells.append(Int32(blk * g.compressRatio + c))
                }
            }
            for cell in tailStart ..< nkv {
                cells.append(Int32(cell))
            }
            out.append(cells)
        }
        return out
    }
}

@Suite("Strata-Metal Wave 3 GDN F21-F24 Parity (#1471, #228)", .serialized)
struct StrataWave3GDNTests {
    @Test("F21: Multi-token GDN verify window supports commit=0, commit=1, and commit=0x100|k")
    func multiTokenVerifyAndPrefixCommitParity() throws {
        let tiny = Qwen4GDNGeometry(numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 16, convKernelSize: 4)
        let real = Qwen4GDNGeometry(numKHeads: 16, numVHeads: 32, headKDim: 128, headVDim: 128, convKernelSize: 4)
        for (geom, steps, dtype) in [(tiny, 5, DType.float32), (real, 4, DType.bfloat16)] {
            let inputs = Wave3GDNFixture.makeInputs(geometry: geom, batch: 1, steps: steps, dtype: dtype, seed: 21001)
            let ref = Wave3GDNFixture.stepReference(inputs, geometry: geom, steps: steps)
            let tol: Float = dtype == .float32 ? 1e-4 : 3e-2

            let verifyOnly = try #require(Qwen4GDNMetalKernel.multiStep(inputs, geometry: geom, commitMode: .verifyOnly))
            let commitAll = try #require(Qwen4GDNMetalKernel.multiStep(inputs, geometry: geom, commitMode: .commitAll))
            let prefixK = 2
            let commitPrefix = try #require(
                Qwen4GDNMetalKernel.multiStep(inputs, geometry: geom, commitMode: .commitPrefix(prefixK))
            )
            eval(
                verifyOnly.gated, verifyOnly.nextConvState, verifyOnly.nextRecState,
                commitAll.gated, commitAll.nextConvState, commitAll.nextRecState,
                commitPrefix.gated, commitPrefix.nextConvState, commitPrefix.nextRecState,
                ref.gated, ref.convAt[prefixK - 1], ref.recAt[prefixK - 1],
                ref.convAt[steps - 1], ref.recAt[steps - 1]
            )
            #expect(Qwen4GDNCommitMode.commitPrefix(prefixK).rawCommitCode == UInt32(0x100 | prefixK))
            #expect(abs(verifyOnly.gated.asType(.float32) - ref.gated.asType(.float32)).max().item(Float.self) <= tol)
            #expect(abs(verifyOnly.nextConvState.asType(.float32) - inputs.priorConv!.asType(.float32)).max().item(Float.self) == 0)
            #expect(abs(verifyOnly.nextRecState - inputs.recState!).max().item(Float.self) == 0)
            #expect(abs(commitAll.gated.asType(.float32) - ref.gated.asType(.float32)).max().item(Float.self) <= tol)
            #expect(abs(commitAll.nextConvState.asType(.float32) - ref.convAt[steps - 1].asType(.float32)).max().item(Float.self) == 0)
            #expect(abs(commitAll.nextRecState - ref.recAt[steps - 1]).max().item(Float.self) <= tol)
            #expect(abs(commitPrefix.gated.asType(.float32) - ref.gated.asType(.float32)).max().item(Float.self) <= tol)
            #expect(abs(commitPrefix.nextConvState.asType(.float32) - ref.convAt[prefixK - 1].asType(.float32)).max().item(Float.self) == 0)
            #expect(abs(commitPrefix.nextRecState - ref.recAt[prefixK - 1]).max().item(Float.self) <= tol)
        }
    }

    @Test("F21: Qwen4GatedDeltaNet verify window and trim rewind match step-by-step reference")
    func gatedDeltaNetVerifyWindowAndTrimParity() throws {
        let g = Qwen4GDNGeometry(numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 16, convKernelSize: 4)
        let cfg = try Wave3GDNFixture.makeConfig(geometry: g)
        let layer = Qwen4GatedDeltaNet(cfg)
        layer.train(false)
        eval(layer)

        let prompt = MLXRandom.normal([1, 4, cfg.hiddenSize], scale: 0.3, key: MLXRandom.key(21100))
        let verify = MLXRandom.normal([1, 4, cfg.hiddenSize], scale: 0.3, key: MLXRandom.key(21101))
        let probe = MLXRandom.normal([1, 1, cfg.hiddenSize], scale: 0.3, key: MLXRandom.key(21102))

        let fastCache = Qwen4GDNCache()
        _ = layer(prompt, cache: fastCache, useKernel: true)
        let vOut = layer(verify, cache: fastCache, useKernel: true)
        #expect(fastCache.trim(2) == 2)
        let fastNext = layer(probe, cache: fastCache, useKernel: true)

        let refCache = Qwen4GDNCache()
        _ = layer(prompt, cache: refCache, useKernel: false)
        let refAccepted = layer(verify[0..., ..<2, 0...], cache: refCache, useKernel: false)
        let refNext = layer(probe, cache: refCache, useKernel: false)
        eval(vOut, fastNext, refAccepted, refNext)

        #expect(fastCache.offset == refCache.offset)
        #expect(abs(vOut[0..., ..<2, 0...] - refAccepted).max().item(Float.self) <= 1e-4)
        #expect(abs(fastNext - refNext).max().item(Float.self) <= 1e-4)
    }

    @Test("F22: GDN_LD packed prefill + kq precompute + fused scan_f match reference without DRAM y")
    func fusedScanAndPackedStrideParity() throws {
        let g = Qwen4GDNGeometry(numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 16, convKernelSize: 4)
        let cfg = try Wave3GDNFixture.makeConfig(geometry: g, useSigmoid: true)
        let layer = Qwen4GatedDeltaNet(cfg)
        layer.train(false)
        eval(layer)

        let x = MLXRandom.normal([1, 20, cfg.hiddenSize], scale: 0.25, key: MLXRandom.key(22001))
        let cFast = Qwen4GDNCache()
        let cRef = Qwen4GDNCache()
        let outFast = layer(x, cache: cFast, useKernel: true)
        let outRef = layer(x, cache: cRef, useKernel: false)
        eval(outFast, outRef, cFast[0]!, cFast[1]!, cRef[0]!, cRef[1]!)

        #expect(abs(outFast - outRef).max().item(Float.self) <= 1e-4)
        #expect(abs(cFast[0]! - cRef[0]!).max().item(Float.self) <= 1e-5)
        #expect(abs(cFast[1]! - cRef[1]!).max().item(Float.self) <= 1e-4)

        let realG = Qwen4GDNGeometry(numKHeads: 4, numVHeads: 8, headKDim: 128, headVDim: 128, convKernelSize: 4)
        let inp = Wave3GDNFixture.makeInputs(geometry: realG, batch: 1, steps: 18, dtype: .bfloat16, seed: 22020)
        let packed = concatenated([inp.qkv, inp.z.reshaped(1, 18, realG.valueDim), inp.a, inp.b], axis: -1)
        let fusedIn = Qwen4GDNFusedPrefillInputs(
            qkv: packed, z: packed, a: packed, b: packed, packedStride: packed.dim(2),
            convWeight: inp.convWeight, aLog: inp.aLog, dtBias: inp.dtBias, normWeight: inp.normWeight,
            priorConv: inp.priorConv, recState: inp.recState, eps: 1e-6, useSigmoid: true
        )
        let fused = try #require(Qwen4GDNUzuKernels.scanFusedNorm(fusedIn, geometry: realG))
        let ref = Wave3GDNFixture.stepReference(inp, geometry: realG, steps: 18)
        eval(fused.gated, fused.nextRecState, ref.gated, ref.recAt[17])
        #expect(abs(fused.gated.asType(.float32) - ref.gated.asType(.float32)).max().item(Float.self) <= 4e-2)
        #expect(abs(fused.nextRecState - ref.recAt[17]).max().item(Float.self) <= 4e-2)
    }

    @Test("F23: GC=32 register-resident simdgroup_float8x8 WY/UT chunked GDN matches reference")
    func gc32ChunkedWYParity() throws {
        let cases: [(b: Int, t: Int, hk: Int, hv: Int, dk: Int, dv: Int)] = [
            (1, 19, 2, 4, 32, 16),
            (1, 70, 2, 4, 32, 16),
            (2, 65, 4, 8, 128, 128),
        ]
        for (idx, c) in cases.enumerated() {
            let g = Qwen4GDNGeometry(numKHeads: c.hk, numVHeads: c.hv, headKDim: c.dk, headVDim: c.dv, convKernelSize: 4)
            let inp = Wave3GDNFixture.makeInputs(
                geometry: g, batch: c.b, steps: c.t, dtype: .bfloat16, seed: UInt64(23000 + idx * 50)
            )
            let fusedIn = Qwen4GDNFusedPrefillInputs(
                qkv: inp.qkv, z: inp.z, a: inp.a, b: inp.b, packedStride: 0,
                convWeight: inp.convWeight, aLog: inp.aLog, dtBias: inp.dtBias, normWeight: inp.normWeight,
                priorConv: inp.priorConv, recState: inp.recState, eps: 1e-6, useSigmoid: true
            )
            let got = try #require(Qwen4GDNUzuKernels.chunkedPrefillGC32(fusedIn, geometry: g))
            let ref = Wave3GDNFixture.stepReference(inp, geometry: g, steps: c.t)
            eval(got.gated, got.nextConvState, got.nextRecState, ref.gated, ref.convAt[c.t - 1], ref.recAt[c.t - 1])
            #expect(abs(got.gated.asType(.float32) - ref.gated.asType(.float32)).max().item(Float.self) <= 6e-2)
            #expect(abs(got.nextRecState - ref.recAt[c.t - 1]).max().item(Float.self) <= 6e-2)
            #expect(abs(got.nextConvState.asType(.float32) - ref.convAt[c.t - 1].asType(.float32)).max().item(Float.self) == 0)
        }
    }

    @Test("F24: Batched GDN_ROWS strided slot pool with ping-pong history matches single-sequence caches")
    func batchedSlotTableGDNParity() throws {
        let g = Qwen4GDNGeometry(numKHeads: 2, numVHeads: 4, headKDim: 32, headVDim: 16, convKernelSize: 4)
        let cfg = try Wave3GDNFixture.makeConfig(geometry: g)
        let layer = Qwen4GatedDeltaNet(cfg)
        layer.train(false)
        eval(layer)

        let pool = BatchQwen4GDNCache(maxSlots: 4, geometry: g, dtype: .float32)
        let slotA = try #require(pool.allocateSlot())
        let slotB = try #require(pool.allocateSlot())
        pool.freeSlot(slotA)
        let slotC = try #require(pool.allocateSlot())
        let activeSlots = [slotB, slotC]
        #expect(slotB != slotC)

        let singleB = Qwen4GDNCache()
        let singleC = Qwen4GDNCache()
        let prefB = MLXRandom.normal([1, 3, cfg.hiddenSize], scale: 0.3, key: MLXRandom.key(24001))
        let prefC = MLXRandom.normal([1, 5, cfg.hiddenSize], scale: 0.3, key: MLXRandom.key(24002))
        _ = layer(prefB, cache: singleB, useKernel: true)
        _ = layer(prefC, cache: singleC, useKernel: true)
        pool.insertSequence(slot: slotB, from: singleB)
        pool.insertSequence(slot: slotC, from: singleC)
        pool.setActiveSlots(activeSlots)

        for step in 0 ..< 3 {
            let xB = MLXRandom.normal([1, 1, cfg.hiddenSize], scale: 0.3, key: MLXRandom.key(UInt64(24100 + step)))
            let xC = MLXRandom.normal([1, 1, cfg.hiddenSize], scale: 0.3, key: MLXRandom.key(UInt64(24200 + step)))
            let xBatch = concatenated([xB, xC], axis: 0)
            let outBatch = layer(xBatch, cache: pool, useKernel: true)
            let outB = layer(xB, cache: singleB, useKernel: true)
            let outC = layer(xC, cache: singleC, useKernel: true)
            eval(outBatch, outB, outC)
            #expect(abs(outBatch[0 ..< 1] - outB).max().item(Float.self) <= 1e-4)
            #expect(abs(outBatch[1 ..< 2] - outC).max().item(Float.self) <= 1e-4)
        }
        let exB = pool.extractSequence(slot: slotB)
        let exC = pool.extractSequence(slot: slotC)
        eval(exB[0]!, exB[1]!, singleB[0]!, singleB[1]!, exC[0]!, exC[1]!, singleC[0]!, singleC[1]!)
        #expect(exB.offset == singleB.offset && exC.offset == singleC.offset)
        #expect(abs(exB[1]! - singleB[1]!).max().item(Float.self) <= 1e-4)
        #expect(abs(exC[1]! - singleC[1]!).max().item(Float.self) <= 1e-4)
    }
}

@Suite("Strata-Metal Wave 3 QSA F25-F28 Parity (#1471, #228)", .serialized)
struct StrataWave3QSATests {
    @Test("F26 & F27: FP16 QSA score_rows, score_mm, and topk2 radix select match dense reference")
    func qsaScoreAndTopKParity() throws {
        let geom = Qwen4QSASparseGeometry(
            numHeads: 24, numKVHeads: 2, headDim: 256,
            indexerHeads: 4, indexerHeadDim: 128, tokenBudget: 256, compressRatio: 4
        )
        let gTotal = 128
        let pastOffset = 400
        let pooledFP16 = MLXRandom.normal([1, gTotal, geom.indexerHeadDim], scale: 0.4, key: MLXRandom.key(25001)).asType(.float16)

        for nq in [1, 2, 4, 16] {
            let qIdx = MLXRandom.normal([1, nq, geom.indexerHeads, geom.indexerHeadDim], scale: 0.4, key: MLXRandom.key(UInt64(25010 + nq))).asType(.bfloat16)
            let gotScores = try #require(Qwen4QSAMetalKernel.score(
                queries: qIdx, compressedKeys: pooledFP16, pastOffset: pastOffset, geometry: geom
            ))
            let refScores = Wave3QSAFixture.referenceSparseScores(
                queries: qIdx, compressedKeys: pooledFP16, pastOffset: pastOffset, compressRatio: geom.compressRatio
            )
            eval(gotScores, refScores)
            let finiteGot = MLX.where(isFinite(gotScores), gotScores, MLXArray.zeros(gotScores.shape))
            let finiteRef = MLX.where(isFinite(refScores), refScores, MLXArray.zeros(refScores.shape))
            #expect(abs(finiteGot - finiteRef).max().item(Float.self) <= 3e-2)

            let sel = try #require(Qwen4QSAMetalKernel.topK(scores: gotScores, pastOffset: pastOffset, geometry: geom))
            eval(sel.ids, sel.counts)
            let expectedIds = Wave3QSAFixture.referenceTopKCellIds(scores: gotScores, pastOffset: pastOffset, geometry: geom)
            let rawIDs = sel.ids.asArray(Int32.self)
            let rawCounts = sel.counts.asArray(Int32.self)
            for row in 0 ..< nq {
                let cnt = Int(rawCounts[row])
                #expect(cnt == expectedIds[row].count)
                let rowSlice = Array(rawIDs[(row * sel.maxBudget) ..< (row * sel.maxBudget + cnt)])
                #expect(rowSlice == expectedIds[row])
            }
        }
    }

    @Test("F25: QSA sparse attend (qsa_attn2 and qsa_flash MPP) matches dense bool-mask SDPA")
    func qsaSparseAttendParity() throws {
        let geom = Qwen4QSASparseGeometry(
            numHeads: 24, numKVHeads: 2, headDim: 256,
            indexerHeads: 4, indexerHeadDim: 128, tokenBudget: 256, compressRatio: 4
        )
        let pastOffset = 400
        let kvLen = pastOffset + 2
        let pooledFP16 = MLXRandom.normal([1, 128, geom.indexerHeadDim], scale: 0.4, key: MLXRandom.key(25001)).asType(.float16)
        let q = MLXRandom.normal([1, geom.numHeads, 2, geom.headDim], scale: 0.25, key: MLXRandom.key(25100)).asType(.float16)
        let k = MLXRandom.normal([1, geom.numKVHeads, kvLen, geom.headDim], scale: 0.25, key: MLXRandom.key(25101)).asType(.float16)
        let v = MLXRandom.normal([1, geom.numKVHeads, kvLen, geom.headDim], scale: 0.25, key: MLXRandom.key(25102)).asType(.float16)
        let qIdx2 = MLXRandom.normal([1, 2, geom.indexerHeads, geom.indexerHeadDim], scale: 0.3, key: MLXRandom.key(25103)).asType(.float16)
        let scores2 = try #require(Qwen4QSAMetalKernel.score(queries: qIdx2, compressedKeys: pooledFP16, pastOffset: pastOffset, geometry: geom))
        let sel2 = try #require(Qwen4QSAMetalKernel.topK(scores: scores2, pastOffset: pastOffset, geometry: geom))
        let attnScale = 1.0 / Float(geom.headDim).squareRoot()

        let outAttn2 = try #require(Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
            queries: q, keys: k, values: v, selection: sel2, geometry: geom, scale: attnScale, preferFlashMPP: false
        )))
        let outFlash = try #require(Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
            queries: q, keys: k, values: v, selection: sel2, geometry: geom, scale: attnScale, preferFlashMPP: true
        )))
        eval(outAttn2, outFlash, sel2.ids, sel2.counts)
        let idsArr = sel2.ids.asArray(Int32.self)
        let cntArr = sel2.counts.asArray(Int32.self)
        var maskArr = [Bool](repeating: false, count: 2 * kvLen)
        for t in 0 ..< 2 {
            for idx in 0 ..< Int(cntArr[t]) {
                maskArr[t * kvLen + Int(idsArr[t * sel2.maxBudget + idx])] = true
            }
        }
        let boolMask = MLXArray(maskArr).reshaped(1, 1, 2, kvLen)
        let refSDPA = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: attnScale, mask: .array(boolMask))
        eval(refSDPA)
        #expect(abs(outAttn2.asType(.float32) - refSDPA.asType(.float32)).max().item(Float.self) <= 5e-3)
        #expect(abs(outFlash.asType(.float32) - refSDPA.asType(.float32)).max().item(Float.self) <= 1e-2)
    }

    @Test("F28: FWHT-256 + K4V4, K8V4 (>=200K recommendation), and K8V8 quantize/attend parity")
    func fwht256AndQuantizedKVParity() throws {
        #expect(Qwen4QSAKVQuantMode.recommended(maxCells: 199_999) == .fp16)
        #expect(Qwen4QSAKVQuantMode.recommended(maxCells: 200_000) == .k8v4)
        #expect(Qwen4QSAKVQuantMode.recommended(maxCells: 50_000, preferK4: true) == .fwhtK4V4)

        let q256 = MLXRandom.normal([1, 4, 2, 256], scale: 0.4, key: MLXRandom.key(28001)).asType(.float32)
        let rot1 = try #require(Qwen4QSAMetalKernel.fwhtTransformQ(q256))
        let rot2 = try #require(Qwen4QSAMetalKernel.fwhtTransformQ(rot1))
        eval(q256, rot2)
        #expect(abs(rot2 - q256).max().item(Float.self) <= 1e-4)

        let k256 = MLXRandom.normal([1, 2, 16, 256], scale: 0.3, key: MLXRandom.key(28010)).asType(.float16)
        let v256 = MLXRandom.normal([1, 2, 16, 256], scale: 0.3, key: MLXRandom.key(28011)).asType(.float16)
        for (mode, tol) in [(Qwen4QSAKVQuantMode.k8v8, Float(0.03)), (.k8v4, 0.16), (.fwhtK4V4, 0.18)] {
            let slice = try #require(Qwen4QSAMetalKernel.quantizeKV(keys: k256, values: v256, mode: mode))
            let deq = try #require(Qwen4QSAMetalKernel.dequantizeKV(slice, mode: mode, outDType: .float32))
            eval(deq.keys, deq.values)
            let kErr = abs(deq.keys - k256.asType(.float32)).max().item(Float.self)
            let vErr = abs(deq.values - v256.asType(.float32)).max().item(Float.self)
            #expect(kErr <= tol, "mode=\(mode) kErr=\(kErr)")
            #expect(vErr <= tol, "mode=\(mode) vErr=\(vErr)")
        }

        let geom = Qwen4QSASparseGeometry(
            numHeads: 24, numKVHeads: 2, headDim: 256,
            indexerHeads: 4, indexerHeadDim: 128, tokenBudget: 64, compressRatio: 4
        )
        let kvLen = 80
        let kLong = MLXRandom.normal([1, 2, kvLen, 256], scale: 0.25, key: MLXRandom.key(28020)).asType(.float16)
        let vLong = MLXRandom.normal([1, 2, kvLen, 256], scale: 0.25, key: MLXRandom.key(28021)).asType(.float16)
        let qLong = MLXRandom.normal([1, 24, 1, 256], scale: 0.25, key: MLXRandom.key(28022)).asType(.float16)
        let sel = Qwen4QSATopKSelection(
            ids: MLXArray((0 ..< 64).map(Int32.init)).reshaped(1, 1, 64),
            counts: MLXArray([Int32(64)]).reshaped(1, 1),
            maxBudget: 64
        )
        let ref = try #require(Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
            queries: qLong, keys: kLong, values: vLong, selection: sel, geometry: geom, scale: 1.0 / 16.0, preferFlashMPP: false
        )))
        let qk4 = try #require(Qwen4QSAMetalKernel.quantizeKV(keys: kLong, values: vLong, mode: .fwhtK4V4))
        let outK4Attn2 = try #require(Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
            queries: qLong, keys: kLong, values: vLong, quantizedKV: qk4, quantMode: .fwhtK4V4,
            selection: sel, geometry: geom, scale: 1.0 / 16.0, preferFlashMPP: false
        )))
        let outK4Flash = try #require(Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
            queries: qLong, keys: kLong, values: vLong, quantizedKV: qk4, quantMode: .fwhtK4V4,
            selection: sel, geometry: geom, scale: 1.0 / 16.0, preferFlashMPP: true
        )))
        eval(ref, outK4Attn2, outK4Flash)
        #expect(abs(outK4Attn2.asType(.float32) - ref.asType(.float32)).max().item(Float.self) <= 0.12)
        #expect(abs(outK4Flash.asType(.float32) - ref.asType(.float32)).max().item(Float.self) <= 0.12)
    }

    @Test("F25 & F27 & F28: TinyModel Qwen4 sparse attention and quantized KV caches match FP16 decode")
    func tinyModelQwen4SparseAndQuantizedParity() throws {
        let model = try #require(try TinyModel.make(.qwen4) as? Qwen4Model)
        model.train(false)
        let tokens = MLXArray((0 ..< 18).map { Int32(($0 * 5 + 3) % 200) }).reshaped(1, 18)
        let fp16Cache = try model.newCache(parameters: nil)
        let fp16Logits = model(tokens[0..., ..<16], cache: fp16Cache)
        let fp16Step = model(tokens[0..., 16 ..< 17], cache: fp16Cache)

        model.train(true)
        let denseRefLogits = model(tokens, cache: nil)
        model.train(false)
        eval(fp16Logits, fp16Step, denseRefLogits)

        let qsaFP16 = try #require(fp16Cache.last as? Qwen4QSACache)
        #expect(qsaFP16.compressedKeys?.dtype == .float16)
        #expect(abs(fp16Step - denseRefLogits[0..., 16 ..< 17, 0...]).max().item(Float.self) <= 2e-3)

        for quantMode in [Qwen4QSAKVQuantMode.k8v4, .k8v8, .fwhtK4V4] {
            let qCache: [KVCache] = model.model.layers.map { layer in
                layer.isLinear
                    ? (Qwen4GDNCache() as KVCache)
                    : Qwen4QSACache(compressRatio: model.configuration.indexerCompressRatio, kvQuantMode: quantMode)
            }
            _ = model(tokens[0..., ..<16], cache: qCache)
            let qStep = model(tokens[0..., 16 ..< 17], cache: qCache)
            eval(qStep)
            #expect(abs(qStep - fp16Step).max().item(Float.self) <= 0.15)
        }
    }
}
