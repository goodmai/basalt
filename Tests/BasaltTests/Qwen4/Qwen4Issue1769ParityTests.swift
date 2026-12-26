@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 #1769 MoE MegaMoE bypass and QSA zero-recompile strided-KV parity (#1769, #228)", .serialized)
struct Qwen4Issue1769ParityTests {
    @Test("Qwen4ExpSparseMoeBlock matches stock SwitchGLU logits, expert IDs, gates, and greedy tokens on TinyModel.qwen4Exp dense and Q4 (#1769, #228)")
    func qwen4ExpSparseMoeMatchesStockSwitchGLU() throws {
        let denseModel = try #require(try TinyModel.make(.qwen4Exp) as? Qwen4ExpModel)
        try assertMoEBlockAndGreedyParity(model: denseModel, seed: 176901, tol: 2e-2, expectQuantized: false)

        let q4Model = try #require(try TinyModel.make(.qwen4Exp) as? Qwen4ExpModel)
        quantize(model: q4Model, groupSize: 32, bits: 4, mode: .affine) { path, _ in
            path.contains("switch_mlp")
        }
        try assertMoEBlockAndGreedyParity(model: q4Model, seed: 176902, tol: 3e-2, expectQuantized: true)
    }

    @Test("Qwen4QSAMetalKernel templates contain zero length-dependent keys and gate FlashMPP to rows >= 4 (#1769)")
    func qsaTemplateInvarianceAndFlashMPPGating() throws {
        let geom = Qwen4QSASparseGeometry(
            numHeads: 24, numKVHeads: 2, headDim: 256,
            indexerHeads: 4, indexerHeadDim: 128, tokenBudget: 2048, compressRatio: 16
        )
        let forbidden: Set<String> = ["GTOT", "KV_STRIDE", "MAX_BUDGET", "NTOK", "NQ"]
        let reqShort = makeDummyAttendRequest(geometry: geom, steps: 1, kvLen: 2052, maxBudget: 2063, withGate: true)
        let reqLong = makeDummyAttendRequest(geometry: geom, steps: 3, kvLen: 8199, maxBudget: 512, withGate: true)
        let templatesA = collectAllTemplates(geometry: geom, req: reqShort)
        let templatesB = collectAllTemplates(geometry: geom, req: reqLong)
        #expect(templatesA.count == templatesB.count)
        for idx in templatesA.indices {
            let keysA = templatesA[idx].map(\.0)
            #expect(Set(keysA).isDisjoint(with: forbidden), "Found length-dependent template key in \(keysA)")
            #expect(describeTemplate(templatesA[idx]) == describeTemplate(templatesB[idx]))
        }

        for rows in [1, 2, 3] {
            #expect(!Qwen4QSAMetalKernel.shouldUseFlashMPP(rows: rows, headDim: 256, headsPerKVGroup: 12, preferFlashMPP: true))
        }
        #expect(!Qwen4QSAMetalKernel.shouldUseFlashMPP(rows: 4, headDim: 256, headsPerKVGroup: 12, preferFlashMPP: false))
        #expect(!Qwen4QSAMetalKernel.shouldUseFlashMPP(rows: 4, headDim: 128, headsPerKVGroup: 12, preferFlashMPP: true))
        #expect(!Qwen4QSAMetalKernel.shouldUseFlashMPP(rows: 4, headDim: 256, headsPerKVGroup: 24, preferFlashMPP: true))
    }

    @Test("Multi-step decode advances strided capacity-padded Qwen4QSACache across tokenBudget+compressRatio matching dense SDPA (#1769, #228)")
    func multiStepStridedKVCacheParityAcrossSparseBoundary() throws {
        let model = try #require(try TinyModel.make(.qwen4) as? Qwen4Model)
        let allTokens = (0 ..< 20).map { Int32(($0 * 7 + 5) % 200) }
        let fastCache = try model.newCache(parameters: nil)
        let refCache = try model.newCache(parameters: nil)
        let prefill = MLXArray(Array(allTokens.prefix(6))).reshaped(1, 6)

        model.train(false)
        _ = model(prefill, cache: fastCache)
        model.train(true)
        _ = model(prefill, cache: refCache)

        for step in 6 ..< 18 {
            let tok = MLXArray([allTokens[step]]).reshaped(1, 1)
            model.train(false)
            let fastLogits = model(tok, cache: fastCache)
            model.train(true)
            let refLogits = model(tok, cache: refCache)
            eval(fastLogits, refLogits)
            let maxDiff = abs(fastLogits.asType(.float32) - refLogits.asType(.float32)).max().item(Float.self)
            #expect(maxDiff <= 3e-3, "step=\(step) maxDiff=\(maxDiff)")
            let fastTok = argMax(fastLogits[0, -1], axis: -1).asType(.int32).item(Int32.self)
            let refTok = argMax(refLogits[0, -1], axis: -1).asType(.int32).item(Int32.self)
            #expect(fastTok == refTok, "step=\(step) argmax mismatch")
        }
        model.train(false)
        let qsa = try #require(fastCache.last as? Qwen4QSACache)
        #expect(qsa.offset == 18)
    }

    @Test("HeadDim-256 QSA sparseAttend matches dense bool-mask SDPA across 10 strided KVCacheSimple steps and rows=4 FlashMPP (#1769, #228)")
    func headDim256StridedKVCacheMultiStepAndFlashMPPParity() throws {
        let geom = Qwen4QSASparseGeometry(
            numHeads: 24, numKVHeads: 2, headDim: 256,
            indexerHeads: 4, indexerHeadDim: 128, tokenBudget: 16, compressRatio: 4
        )
        let attnScale = 1.0 / Float(geom.headDim).squareRoot()
        let cache = Qwen4QSACache(compressRatio: geom.compressRatio)
        let kInit = MLXRandom.normal([1, geom.numKVHeads, 18, geom.headDim], scale: 0.25, key: MLXRandom.key(176910)).asType(.float16)
        let vInit = MLXRandom.normal([1, geom.numKVHeads, 18, geom.headDim], scale: 0.25, key: MLXRandom.key(176911)).asType(.float16)
        _ = cache.update(keys: kInit, values: vInit)

        for step in 0 ..< 10 {
            let pastOffset = cache.offset
            let seed = UInt64(176920 + step * 8)
            let kStep = MLXRandom.normal([1, geom.numKVHeads, 1, geom.headDim], scale: 0.25, key: MLXRandom.key(seed)).asType(.float16)
            let vStep = MLXRandom.normal([1, geom.numKVHeads, 1, geom.headDim], scale: 0.25, key: MLXRandom.key(seed + 1)).asType(.float16)
            let (keys, values) = cache.update(keys: kStep, values: vStep)
            let gTotal = cache.offset / geom.compressRatio
            let pooled = MLXRandom.normal([1, gTotal, geom.indexerHeadDim], scale: 0.4, key: MLXRandom.key(seed + 2)).asType(.float16)
            let qIdx = MLXRandom.normal([1, 1, geom.indexerHeads, geom.indexerHeadDim], scale: 0.3, key: MLXRandom.key(seed + 3)).asType(.bfloat16)
            let q = MLXRandom.normal([1, geom.numHeads, 1, geom.headDim], scale: 0.25, key: MLXRandom.key(seed + 4)).asType(.float16)
            let gate = MLXRandom.normal([1, 1, geom.numHeads * geom.headDim], scale: 0.3, key: MLXRandom.key(seed + 5)).asType(.float16)
            let scores = try #require(Qwen4QSAMetalKernel.score(queries: qIdx, compressedKeys: pooled, pastOffset: pastOffset, geometry: geom))
            let sel = try #require(Qwen4QSAMetalKernel.topK(scores: scores, pastOffset: pastOffset, geometry: geom))
            let got = try #require(Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
                queries: q, keys: keys, values: values, selection: sel, gate: gate, geometry: geom, scale: attnScale, preferFlashMPP: true
            )))
            let refAtt = referenceBoolMaskSDPA(queries: q, keys: keys, values: values, selection: sel, scale: attnScale)
            let ref = refAtt.transposed(0, 2, 1, 3).reshaped(1, 1, geom.numHeads * geom.headDim) * sigmoid(gate.asType(.float32)).asType(.float16)
            eval(got, ref)
            let maxDiff = abs(got.asType(.float32) - ref.asType(.float32)).max().item(Float.self)
            #expect(maxDiff <= 5e-3, "step=\(step) offset=\(cache.offset) maxDiff=\(maxDiff)")
        }
    }

    @Test("FlashMPP rows=4 and Attn2 rows=1 handle strided capacity-padded FP16, transposed FP16, and quantized KV caches (#1769, #228)")
    func stridedFP16TransposedAndQuantizedKVParity() throws {
        let geom = Qwen4QSASparseGeometry(
            numHeads: 24, numKVHeads: 2, headDim: 256,
            indexerHeads: 4, indexerHeadDim: 128, tokenBudget: 64, compressRatio: 4
        )
        let attnScale = 1.0 / Float(geom.headDim).squareRoot()
        let kvLen = 90
        let kCap = MLXRandom.normal([1, geom.numKVHeads, 256, geom.headDim], scale: 0.25, key: MLXRandom.key(176960)).asType(.float16)
        let vCap = MLXRandom.normal([1, geom.numKVHeads, 256, geom.headDim], scale: 0.25, key: MLXRandom.key(176961)).asType(.float16)
        let kStrided = kCap[0..., 0..., ..<kvLen, 0...]
        let vStrided = vCap[0..., 0..., ..<kvLen, 0...]
        let kTransposed = contiguous(kStrided.transposed(0, 2, 1, 3)).transposed(0, 2, 1, 3)
        let vTransposed = contiguous(vStrided.transposed(0, 2, 1, 3)).transposed(0, 2, 1, 3)
        let q4 = MLXRandom.normal([1, geom.numHeads, 4, geom.headDim], scale: 0.25, key: MLXRandom.key(176962)).asType(.float16)
        let gate4 = MLXRandom.normal([1, 4, geom.numHeads * geom.headDim], scale: 0.3, key: MLXRandom.key(176963)).asType(.float16)
        let pooled = MLXRandom.normal([1, 24, geom.indexerHeadDim], scale: 0.4, key: MLXRandom.key(176964)).asType(.float16)
        let qIdx4 = MLXRandom.normal([1, 4, geom.indexerHeads, geom.indexerHeadDim], scale: 0.3, key: MLXRandom.key(176965)).asType(.float16)
        let scores4 = try #require(Qwen4QSAMetalKernel.score(queries: qIdx4, compressedKeys: pooled, pastOffset: kvLen - 4, geometry: geom))
        let sel4 = try #require(Qwen4QSAMetalKernel.topK(scores: scores4, pastOffset: kvLen - 4, geometry: geom))
        let refSDPA = referenceBoolMaskSDPA(queries: q4, keys: kStrided, values: vStrided, selection: sel4, scale: attnScale)
        let refGated = refSDPA.transposed(0, 2, 1, 3).reshaped(1, 4, geom.numHeads * geom.headDim) * sigmoid(gate4.asType(.float32)).asType(.float16)

        for (kBuf, vBuf) in [(kStrided, vStrided), (kTransposed, vTransposed)] {
            for preferMPP in [false, true] {
                let got = try #require(Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
                    queries: q4, keys: kBuf, values: vBuf, selection: sel4, gate: gate4, geometry: geom, scale: attnScale, preferFlashMPP: preferMPP
                )))
                eval(got, refGated)
                #expect(abs(got.asType(.float32) - refGated.asType(.float32)).max().item(Float.self) <= 1e-2)
            }
        }

        for (mode, tol) in [(Qwen4QSAKVQuantMode.k8v8, Float(0.04)), (.k8v4, 0.15), (.fwhtK4V4, 0.16)] {
            var storage = Qwen4QuantizedKVStorage(mode: mode)
            let appended = storage.append(keys: kStrided, values: vStrided)
            #expect(appended)
            #expect(storage.capacity > storage.length)
            let qSlice = try #require(storage.activeArrays())
            let transposedSlice = Qwen4QuantizedKVSlice(
                kCodes: contiguous(qSlice.kCodes.transposed(0, 1, 3, 2)).transposed(0, 1, 3, 2),
                kScales: contiguous(qSlice.kScales.transposed(0, 1, 3, 2)).transposed(0, 1, 3, 2),
                vCodes: contiguous(qSlice.vCodes.transposed(0, 1, 3, 2)).transposed(0, 1, 3, 2),
                vScales: contiguous(qSlice.vScales.transposed(0, 1, 3, 2)).transposed(0, 1, 3, 2)
            )
            for slice in [qSlice, transposedSlice] {
                for preferMPP in [false, true] {
                    let gotQ = try #require(Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
                        queries: q4, keys: kStrided, values: vStrided, quantizedKV: slice, quantMode: mode,
                        selection: sel4, geometry: geom, scale: attnScale, preferFlashMPP: preferMPP
                    )))
                    eval(gotQ, refSDPA)
                    let diff = abs(gotQ.asType(.float32) - refSDPA.asType(.float32)).max().item(Float.self)
                    #expect(diff <= tol, "mode=\(mode) preferMPP=\(preferMPP) diff=\(diff)")
                }
            }
            let missingQuant = Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
                queries: q4, keys: kStrided, values: vStrided, quantizedKV: nil, quantMode: mode,
                selection: sel4, geometry: geom, scale: attnScale, preferFlashMPP: true
            ))
            #expect(missingQuant == nil)
        }
    }
}

extension Qwen4Issue1769ParityTests {
    @Test("QSA rejects mismatched headDim, non-divisible GQA, non-int32 selection, and undersized topK GTOT (#1769)")
    func qsaMalformedGeometryAndTopKBounds() {
        let geom256 = Qwen4QSASparseGeometry(
            numHeads: 2, numKVHeads: 1, headDim: 256,
            indexerHeads: 4, indexerHeadDim: 128, tokenBudget: 4, compressRatio: 2
        )
        let q32 = MLXArray.zeros([1, 2, 1, 32], dtype: .float16)
        let k32 = MLXArray.zeros([1, 1, 4, 32], dtype: .float16)
        let sel1 = Qwen4QSATopKSelection(
            ids: MLXArray([Int32(0)], [1, 1, 1]), counts: MLXArray([Int32(1)], [1, 1]), maxBudget: 1
        )
        #expect(Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
            queries: q32, keys: k32, values: k32, selection: sel1, geometry: geom256, scale: 0.125
        )) == nil)

        let badGQA = Qwen4QSASparseGeometry(
            numHeads: 5, numKVHeads: 2, headDim: 32,
            indexerHeads: 4, indexerHeadDim: 128, tokenBudget: 4, compressRatio: 2
        )
        #expect(Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
            queries: MLXArray.zeros([1, 5, 1, 32], dtype: .float16),
            keys: MLXArray.zeros([1, 2, 4, 32], dtype: .float16),
            values: MLXArray.zeros([1, 2, 4, 32], dtype: .float16),
            selection: sel1, geometry: badGQA, scale: 0.125
        )) == nil)

        let geom32 = Qwen4QSASparseGeometry(
            numHeads: 2, numKVHeads: 1, headDim: 32,
            indexerHeads: 4, indexerHeadDim: 128, tokenBudget: 4, compressRatio: 2
        )
        let badDTypeSel = Qwen4QSATopKSelection(
            ids: MLXArray([Float(0)], [1, 1, 1]), counts: MLXArray([Int32(1)], [1, 1]), maxBudget: 1
        )
        #expect(Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
            queries: q32, keys: k32, values: k32, selection: badDTypeSel, geometry: geom32, scale: 0.125
        )) == nil)

        let shortScores = MLXArray.zeros([1, 1, 1], dtype: .float32)
        #expect(Qwen4QSAMetalKernel.topK(scores: shortScores, pastOffset: 5, geometry: geom32) == nil)
        #expect(Qwen4QSAMetalKernel.topK(scores: shortScores, pastOffset: Int.max, geometry: geom32) == nil)
    }

    @Test("QSA returns nil without trapping on Int.max budgets, zero ratio, and shape-product overflow (#1769)")
    func qsaOverflowAndZeroRatioMalformedInputs() {
        let shortScores = MLXArray.zeros([1, 1, 1], dtype: .float32)
        let overflowBudget = Qwen4QSASparseGeometry(
            numHeads: 2, numKVHeads: 1, headDim: 32,
            indexerHeads: 4, indexerHeadDim: 32, tokenBudget: Int.max, compressRatio: Int.max
        )
        #expect(overflowBudget.checkedMaxSelectedCells == nil && overflowBudget.maxSelectedCells > 0)
        #expect(Qwen4QSAMetalKernel.topK(scores: shortScores, pastOffset: 0, geometry: overflowBudget) == nil)

        let zeroRatio = Qwen4QSASparseGeometry(
            numHeads: 2, numKVHeads: 1, headDim: 32,
            indexerHeads: 4, indexerHeadDim: 32, tokenBudget: 4, compressRatio: 0
        )
        let qScore = MLXArray.zeros([1, 1, 4, 32], dtype: .float16)
        let kScore = MLXArray.zeros([1, 1, 32], dtype: .float16)
        #expect(Qwen4QSAMetalKernel.score(queries: qScore, compressedKeys: kScore, pastOffset: 0, geometry: zeroRatio) == nil)
        #expect(Qwen4QSAMetalKernel.score(queries: qScore, compressedKeys: kScore, pastOffset: Int.max, geometry: overflowBudget) == nil)

        let geom32 = Qwen4QSASparseGeometry(
            numHeads: 2, numKVHeads: 1, headDim: 32,
            indexerHeads: 4, indexerHeadDim: 32, tokenBudget: 4, compressRatio: 2
        )
        let overflowSel = Qwen4QSATopKSelection(
            ids: MLXArray([Int32(0), Int32(0)], [1, 2, 1]),
            counts: MLXArray([Int32(1), Int32(1)], [1, 2]),
            maxBudget: Int.max
        )
        #expect(Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
            queries: MLXArray.zeros([1, 2, 2, 32], dtype: .float16),
            keys: MLXArray.zeros([1, 1, 4, 32], dtype: .float16),
            values: MLXArray.zeros([1, 1, 4, 32], dtype: .float16),
            selection: overflowSel, geometry: geom32, scale: 0.125
        )) == nil)
    }

    @Test("QSA clamps signed counts, masks invalid cid identically in Attn2 and FlashMPP, and writes >256 tail cells (#1769)")
    func qsaInvalidCidMaskingAndLargeTailWrite() throws {
        let geom256 = Qwen4QSASparseGeometry(
            numHeads: 2, numKVHeads: 1, headDim: 256,
            indexerHeads: 4, indexerHeadDim: 128, tokenBudget: 4, compressRatio: 2
        )
        let q4Zero = MLXArray.zeros([1, 2, 4, 256], dtype: .float16)
        let k4Zero = MLXArray.zeros([1, 1, 4, 256], dtype: .float16)
        let v4One = MLXArray.ones([1, 1, 4, 256], dtype: .float16)
        let mixedIds = MLXArray((0 ..< 8).map { $0 % 2 == 0 ? Int32(0) : Int32(-1) }, [1, 4, 2])
        let counts2 = MLXArray([Int32](repeating: 2, count: 4), [1, 4])
        let selections: [(Qwen4QSATopKSelection, Float)] = [
            (Qwen4QSATopKSelection(ids: mixedIds, counts: counts2, maxBudget: 2), 1.0),
            (Qwen4QSATopKSelection(ids: mixedIds, counts: MLXArray([Int32](repeating: Int32.max, count: 4), [1, 4]), maxBudget: 2), 1.0),
            (Qwen4QSATopKSelection(ids: mixedIds, counts: MLXArray([Int32](repeating: -3, count: 4), [1, 4]), maxBudget: 2), 0.0),
            (Qwen4QSATopKSelection(ids: MLXArray([Int32](repeating: -1, count: 8), [1, 4, 2]), counts: counts2, maxBudget: 2), 0.0),
        ]
        for (sel, expected) in selections {
            for preferMPP in [false, true] {
                let out = try #require(Qwen4QSAMetalKernel.sparseAttend(Qwen4QSASparseAttendRequest(
                    queries: q4Zero, keys: k4Zero, values: v4One, selection: sel,
                    geometry: geom256, scale: 0.0625, preferFlashMPP: preferMPP
                )))
                eval(out)
                #expect(abs(out.asType(.float32) - expected).max().item(Float.self) <= 1e-3, "preferMPP=\(preferMPP)")
            }
        }

        let bigTailGeom = Qwen4QSASparseGeometry(
            numHeads: 2, numKVHeads: 1, headDim: 32,
            indexerHeads: 4, indexerHeadDim: 128, tokenBudget: 512, compressRatio: 512
        )
        let tailScores = MLXArray([Float(1.0), Float(2.0)], [1, 1, 2])
        let tailSel = try #require(Qwen4QSAMetalKernel.topK(scores: tailScores, pastOffset: 1323, geometry: bigTailGeom))
        eval(tailSel.ids, tailSel.counts)
        #expect(tailSel.counts.item(Int32.self) == 812)
        #expect(Array(tailSel.ids.asArray(Int32.self)[512 ..< 812]) == (1024 ..< 1324).map(Int32.init))
    }
}

private extension Qwen4Issue1769ParityTests {
    func assertMoEBlockAndGreedyParity(model: Qwen4ExpModel, seed: UInt64, tol: Float, expectQuantized: Bool) throws {
        let moe = try #require(model.model.layers.first?.mlp as? Qwen4ExpSparseMoeBlock)
        let kids = moe.switchMLP.children()
        let hasQuantized = ["up_proj", "gate_proj", "down_proj"].allSatisfy { key in
            if case .value(let mod)? = kids[key] { return mod is QuantizedSwitchLinear }
            return false
        }
        #expect(hasQuantized == expectQuantized)

        let x = MLXRandom.normal([1, 1, model.configuration.base.hiddenSize], key: MLXRandom.key(seed)).asType(.bfloat16)
        let rawLogits = moe.gate(x)
        let fusedRoute = FusedMoERouterKernel.route(
            rawLogits, k: moe.topK, normTopkProb: moe.normTopkProb, softmaxBeforeTopK: true, weightDType: .float32
        )
        let stockRoute = LatentMoEReduction.routeSoftmax(
            logits: rawLogits, topK: moe.topK, normTopkProb: moe.normTopkProb
        )
        eval(fusedRoute.indices, fusedRoute.weights, stockRoute.indices, stockRoute.weights)
        #expect(fusedRoute.indices.asType(.int32).asArray(Int32.self) == stockRoute.indices.asType(.int32).asArray(Int32.self))
        #expect(abs(fusedRoute.weights.asType(.float32) - stockRoute.weights.asType(.float32)).max().item(Float.self) <= 1e-3)

        moe.train(false)
        let evalOut = moe(x)
        moe.train(true)
        let stockOut = moe(x)
        eval(evalOut, stockOut)
        #expect(abs(evalOut.asType(.float32) - stockOut.asType(.float32)).max().item(Float.self) <= tol)

        model.train(false)
        let evalTokens = try LookupFixture.baseline(model, prompt: [3, 19, 41, 7], maxTokens: 8)
        model.train(true)
        let stockTokens = try LookupFixture.baseline(model, prompt: [3, 19, 41, 7], maxTokens: 8)
        model.train(false)
        expectTokenSequence(evalTokens, stockTokens)
    }

    func makeDummyAttendRequest(
        geometry: Qwen4QSASparseGeometry,
        steps: Int,
        kvLen: Int,
        maxBudget: Int,
        withGate: Bool
    ) -> Qwen4QSASparseAttendRequest {
        let q = MLXArray.zeros([1, geometry.numHeads, steps, geometry.headDim], dtype: .bfloat16)
        let k = MLXArray.zeros([1, geometry.numKVHeads, kvLen, geometry.headDim], dtype: .bfloat16)
        let sel = Qwen4QSATopKSelection(
            ids: MLXArray.zeros([1, steps, maxBudget], dtype: .int32),
            counts: MLXArray.zeros([1, steps], dtype: .int32),
            maxBudget: maxBudget
        )
        let gate = withGate ? MLXArray.zeros([1, steps, geometry.numHeads * geometry.headDim], dtype: .bfloat16) : nil
        return Qwen4QSASparseAttendRequest(
            queries: q, keys: k, values: k, selection: sel, gate: gate,
            geometry: geometry, scale: 1.0 / Float(geometry.headDim).squareRoot()
        )
    }

    func collectAllTemplates(
        geometry: Qwen4QSASparseGeometry,
        req: Qwen4QSASparseAttendRequest
    ) -> [[(String, any KernelTemplateArg)]] {
        let invSqrt = 1.0 / Float(geometry.indexerHeadDim).squareRoot()
        return [
            Qwen4QSAMetalKernel.qFwhtTemplate(dtype: .bfloat16, numHeads: geometry.numHeads, headDim: geometry.headDim),
            Qwen4QSAMetalKernel.kvQuantTemplate(dtype: .bfloat16, numKVHeads: geometry.numKVHeads, headDim: geometry.headDim, mode: .k8v4, scaleCount: 4),
            Qwen4QSAMetalKernel.kvDequantTemplate(outDType: .float32, numKVHeads: geometry.numKVHeads, headDim: geometry.headDim, mode: .k8v4, scaleCount: 4),
            Qwen4QSAMetalKernel.scoreRowsTemplate(qDType: .bfloat16, kDType: .float16, geometry: geometry, invSqrt: invSqrt),
            Qwen4QSAMetalKernel.scoreMMSIMDTemplate(qDType: .bfloat16, kDType: .float16, geometry: geometry, invSqrt: invSqrt),
            Qwen4QSAMetalKernel.scoreMMMPPTemplate(geometry: geometry, invSqrt: invSqrt),
            Qwen4QSAMetalKernel.topKTemplate(geometry: geometry),
            Qwen4QSAMetalKernel.attn2Template(qDType: .bfloat16, kDType: .bfloat16, vDType: .bfloat16, req: req),
            Qwen4QSAMetalKernel.merge2Template(outDType: .bfloat16, gateDType: .bfloat16, req: req),
            Qwen4QSAMetalKernel.flashMPPTemplate(kDType: .bfloat16, vDType: .bfloat16, outDType: .bfloat16, gateDType: .bfloat16, req: req),
        ]
    }

    func describeTemplate(_ args: [(String, any KernelTemplateArg)]) -> [String] {
        args.map { name, value in "\(name)=\(String(describing: value as Any))" }
    }

    func referenceBoolMaskSDPA(
        queries: MLXArray,
        keys: MLXArray,
        values: MLXArray,
        selection: Qwen4QSATopKSelection,
        scale: Float
    ) -> MLXArray {
        let s = queries.dim(2)
        let kvLen = keys.dim(2)
        eval(selection.ids, selection.counts)
        let idsArr = selection.ids.asArray(Int32.self)
        let cntArr = selection.counts.asArray(Int32.self)
        var maskArr = [Bool](repeating: false, count: s * kvLen)
        for t in 0 ..< s {
            for idx in 0 ..< Int(cntArr[t]) {
                maskArr[t * kvLen + Int(idsArr[t * selection.maxBudget + idx])] = true
            }
        }
        let boolMask = MLXArray(maskArr).reshaped(1, 1, s, kvLen)
        return MLXFast.scaledDotProductAttention(
            queries: queries, keys: contiguous(keys), values: contiguous(values), scale: scale, mask: .array(boolMask)
        )
    }
}
