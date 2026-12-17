import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Strata-Metal Wave 7 (F61-F63): DFlash2 Ring KV Cache, Dynamic Conv, Bigram Selector & Block-Input Tap", .serialized)
struct StrataWave7DFlashCoreTests {
    @Test("F61: DFlashRingKVCache handles ring wraparound and incremental context projection matches full-context draft hidden")
    func dflashRingCacheAndIncrementalParity() {
        var cfg = DFlash2Config(
            hiddenSize: 64,
            numHiddenLayers: 2,
            numAttentionHeads: 4,
            blockSize: 3,
            maskTokenId: 0,
            targetLayerIds: [0, 1]
        )
        cfg.attentionWindow = 8
        cfg.ringSize = 12
        let drafter = DFlash2DraftModel(cfg)
        let targetIO = Qwen4SharedTargetIO(
            embed: { tokens in MLXRandom.normal(tokens.shape + [64], key: MLXRandom.key(6101)).asType(.float32) * 0.1 },
            project: { hidden in MLX.zeros([hidden.dim(0), hidden.dim(1), 32]) }
        )
        let ring = drafter.makeRingCache()
        #expect(ring.ringSize == 12)
        #expect(ring.window == 8)

        let ctxCount = 10
        let aux = MLXRandom.normal([1, ctxCount, 64 * 2], key: MLXRandom.key(6102)).asType(.float32)
        eval(aux)
        drafter.ingestContext(auxHidden: aux[0..., 0 ..< 6, 0...], startPos: 0, ringCache: ring)
        drafter.ingestContext(auxHidden: aux[0..., 6 ..< 10, 0...], startPos: 6, ringCache: ring)
        #expect(ring.offset == ctxCount)

        let anchor = MLXArray([Int32(5)]).reshaped(1, 1)
        let fullWindowAux = aux[0..., 3 ..< 10, 0...]
        let refHidden = drafter.encodeDraftHidden(
            anchorTokens: anchor,
            auxHidden: fullWindowAux,
            targetIO: targetIO,
            queryOffset: ctxCount,
            draftCount: 3
        )
        let incHidden = drafter.encodeDraftHiddenIncremental(
            anchorTokens: anchor,
            ringCache: ring,
            targetIO: targetIO,
            queryOffset: ctxCount,
            draftCount: 3,
            useMetalAttention: false
        )
        eval(refHidden, incHidden)
        let diff = abs(refHidden.asType(.float32) - incHidden.asType(.float32)).max().item(Float.self)
        #expect(diff < 1e-4)

        let gpuIncHidden = drafter.encodeDraftHiddenIncremental(
            anchorTokens: anchor,
            ringCache: ring,
            targetIO: targetIO,
            queryOffset: ctxCount,
            draftCount: 3,
            useMetalAttention: true
        )
        eval(gpuIncHidden)
        let gpuDiff = abs(refHidden.asType(.float32) - gpuIncHidden.asType(.float32)).max().item(Float.self)
        #expect(gpuDiff < 1e-4)
    }

    @Test("F62: df2_conv Metal kernel matches reference grouped dynamic 2-tap conv and df2_select / df2_select_q4 match CPU walk")
    func dynamicConvAndBigramSelectorParity() throws {
        let conv = DFlash2DynamicConv2Tap(hiddenSize: 64, groupSize: 16)
        let x = MLXRandom.normal([1, 5, 64], key: MLXRandom.key(6201)).asType(.float32)
        let resid = MLXRandom.normal([1, 5, 64], key: MLXRandom.key(6202)).asType(.float32)
        let dyn = conv.projectDynamicKernels(x)
        let gpuPre = conv.applyBranch(x, branch: 0, dyn: dyn, useMetalKernel: true)
        let refPre = conv.applyBranchReference(x, branch: 0, dyn: dyn)
        let gpuPost = conv.applyBranch(x, branch: 1, dyn: dyn, residual: resid, useMetalKernel: true)
        let refPost = conv.applyBranchReference(x, branch: 1, dyn: dyn, residual: resid)
        eval(gpuPre, refPre, gpuPost, refPost)
        #expect(abs(gpuPre - refPre).max().item(Float.self) < 1e-5)
        #expect(abs(gpuPost - refPost).max().item(Float.self) < 1e-5)

        let selector = DFlash2CandidateSelector(vocabSize: 64, hiddenSize: 64, rank: 64, topK: 16)
        selector.update(parameters: ModuleParameters.unflattened([
            "predecessor_codebook": MLXRandom.normal([64, 64], key: MLXRandom.key(6203)).asType(.bfloat16) * 0.25,
            "successor_codebook": MLXRandom.normal([64, 64], key: MLXRandom.key(6204)).asType(.bfloat16) * 0.25
        ]))
        let hidden = MLXRandom.normal([1, 4, 64], key: MLXRandom.key(6205)).asType(.float32)
        let logits = MLXRandom.normal([1, 4, 64], key: MLXRandom.key(6206)).asType(.float32)
        let seed = MLXArray([Int32(3)])
        let gpuSel = selector.select(seedToken: seed, hidden: hidden, unaryLogits: logits, useMetalKernel: true)
        let refSel = selector.select(seedToken: seed, hidden: hidden, unaryLogits: logits, useMetalKernel: false)
        eval(gpuSel.tokens, gpuSel.probs, refSel.tokens, refSel.probs)
        #expect(gpuSel.tokens.asArray(Int32.self) == refSel.tokens.asArray(Int32.self))
        #expect(abs(gpuSel.probs - refSel.probs).max().item(Float.self) < 1e-4)

        let predQ4 = MLXArray(GGUFKernelTests.blocks(.q4_0, count: (64 * 64) / 32, seed: 6201, scale: 0.05), [64, 36])
        let succQ4 = MLXArray(GGUFKernelTests.blocks(.q4_0, count: (64 * 64) / 32, seed: 6202, scale: 0.05), [64, 36])
        selector.setQ4Codebooks(predecessorQ4: predQ4, successorQ4: succQ4)
        let gpuQ4 = selector.select(seedToken: seed, hidden: hidden, unaryLogits: logits, useMetalKernel: true)
        let refQ4 = selector.select(seedToken: seed, hidden: hidden, unaryLogits: logits, useMetalKernel: false)
        eval(gpuQ4.tokens, gpuQ4.probs, refQ4.tokens, refQ4.probs)
        #expect(gpuQ4.tokens.asArray(Int32.self) == refQ4.tokens.asArray(Int32.self))
        #expect(abs(gpuQ4.probs - refQ4.probs).max().item(Float.self) < 1e-4)
    }

    @Test("F63: DFlash2 block-input tap copies layer req+1 mixed input via df2_tap_copy and gates looped passes to final pass")
    func blockInputTapAndFinalPassLoopGating() throws {
        #expect(DFlash2Config.qwen4_35B_A3B.tapStyle == .blockInput)
        #expect(DFlash2Config.qwen4_35B_A3B.targetLayerIds == [19, 23, 27, 31, 35])

        let model = try TinyModel.make(.qwen4Exp) as! Qwen4ExpModel
        let hiddenSize = model.configuration.base.hiddenSize
        let tokens = MLXArray([Int32(2), Int32(7), Int32(13)]).reshaped(1, 3)

        let adapter = DFlash2TargetAdapter(model, hiddenSize: hiddenSize, targetLayerIds: [0], tapStyle: .blockInput)
        let tapped = adapter.forwardWithHidden(tokens: tokens, cache: nil)

        let outputProbe = DFlash2AuxHiddenProbe(targetLayerIds: [0], targetHiddenSize: 0, tapStyle: .output)
        let full0 = withForwardProbe(outputProbe) {
            withBasaltForwardProbe(outputProbe) {
                model(LMInput.Text(tokens: tokens), cache: nil, state: nil)
            }
        }
        _ = full0
        let layer0Out = try #require(outputProbe.capturedByLayer[0])
        let expectedMixed = model.model.layers[1].attnHyperConnection.mixRawInjection(layer0Out).mixed
        eval(tapped.hiddenStates, expectedMixed)
        #expect(abs(tapped.hiddenStates.asType(.float32) - expectedMixed.asType(.float32)).max().item(Float.self) < 1e-5)

        let loopProbe = DFlash2AuxHiddenProbe(
            targetLayerIds: [2],
            targetHiddenSize: 16,
            tapStyle: .output,
            expectedLoopPasses: 3,
            loopCoreRange: 1 ..< 4
        )
        let pass1 = MLXArray.full([1, 2, 16], values: MLXArray(Float(1.0)))
        let pass2 = MLXArray.full([1, 2, 16], values: MLXArray(Float(2.0)))
        let pass3 = MLXArray.full([1, 2, 16], values: MLXArray(Float(3.0)))
        _ = loopProbe.residual(layer: 2, pass1)
        #expect(loopProbe.capturedByLayer[2] == nil)
        _ = loopProbe.residual(layer: 2, pass2)
        #expect(loopProbe.capturedByLayer[2] == nil)
        _ = loopProbe.residual(layer: 2, pass3)
        let captured = try #require(loopProbe.capturedByLayer[2])
        eval(captured)
        #expect(abs(captured.asType(.float32) - pass3).max().item(Float.self) < 1e-5)

        let hyper = MLXRandom.normal([1, 2, 4, 16], key: MLXRandom.key(6301)).asType(.float32)
        let bo = MLXRandom.normal([1, 2, 16], key: MLXRandom.key(6302)).asType(.float32)
        let inj = MLXRandom.normal([1, 2, 4], key: MLXRandom.key(6303)).asType(.float32)
        let gpuTap = try #require(DFlash2MetalKernels.tapWeighted(hyper: hyper, blockOut: bo, rawInjection: inj, hcCount: 4))
        let w = (2.0 * sigmoid(inj / 4.0)).sum(axis: -1, keepDims: true)
        let refTap = (hyper.sum(axis: -2) + bo * w) / 4.0
        eval(gpuTap, refTap)
        #expect(abs(gpuTap - refTap).max().item(Float.self) < 1e-5)
    }
}

@Suite("Strata-Metal Wave 7 (F64-F66): MMA Split-K, Lineage Row Log/Stash & Causal Attention Plans", .serialized)
struct StrataWave7MMALineageCausalTests {
    @Test("F64: df2_mma4s / df2_mma8 fragment-order simdgroup kernels and fused _h producers match CPU/MLX references")
    func mmaFragmentAndFusedHalfProducersParity() throws {
        let rows = 16
        let k = 64
        let m = 5
        let q4Bytes = Data(GGUFKernelTests.blocks(.q4_0, count: (rows * k) / 32, seed: 6400, scale: 0.04))
        let q4Frag = try DFlash2FragmentRepacker.repackQ4_0(q4Bytes, rows: rows, k: k)
        let q4Dequant = MLXArray(GGUFDequant.q4_0Floats(q4Bytes.bytes, count: rows * k), [rows, k])

        let x = MLXRandom.normal([m, k], key: MLXRandom.key(6401)).asType(.float16)
        let gpu4 = try #require(DFlash2MMAKernels.matmul(matrix: q4Frag, xHalf: x))
        let ref4 = matmul(x.asType(.float32), q4Dequant.T)
        eval(gpu4, ref4)
        #expect(abs(gpu4 - ref4).max().item(Float.self) < 5e-3)

        let q8Src = (0 ..< (rows * k)).map { Float(($0 % 29) - 14) * 0.04 }
        let q8Bytes = Data(GSQRCOBlockEncoder.encodeMatrix(q8Src, rows: rows, columns: k, type: .q8_0))
        let q8Frag = try DFlash2FragmentRepacker.repackQ8_0(q8Bytes, rows: rows, k: k)
        let q8Dequant = MLXArray(GGUFDequant.floats(q8Bytes, type: .q8_0, count: rows * k), [rows, k])
        let gpu8 = try #require(DFlash2MMAKernels.matmul(matrix: q8Frag, xHalf: x))
        let ref8 = matmul(x.asType(.float32), q8Dequant.T)
        eval(gpu8, ref8)
        #expect(abs(gpu8 - ref8).max().item(Float.self) < 5e-3)

        let rmsIn = MLXRandom.normal([4, 64], key: MLXRandom.key(6402)).asType(.float32)
        let rmsW = MLXRandom.normal([64], key: MLXRandom.key(6403)).asType(.float32)
        let rmsOut = try #require(DFlash2MetalKernels.rmsDual(x: rmsIn, weight: rmsW, eps: 1e-6))
        let gate = MLXRandom.normal([4, 64], key: MLXRandom.key(6404)).asType(.float32)
        let up = MLXRandom.normal([4, 64], key: MLXRandom.key(6405)).asType(.float32)
        let swOut = try #require(DFlash2MetalKernels.swigluDual(gate: gate, up: up))
        eval(rmsOut.f32, rmsOut.f16, swOut.f32, swOut.f16)
        #expect(abs(rmsOut.f16 - rmsOut.f32.asType(.float16)).max().item(Float.self) == 0)
        #expect(abs(swOut.f16 - swOut.f32.asType(.float16)).max().item(Float.self) == 0)
    }

    @Test("F65: DFlash2LineageStash LRU-evicts at capacity 4, rebuilds KV ring from compact FP16 rowlog, and enforces floor")
    func lineageStashAndRowLogRebuild() throws {
        var cfg = DFlash2Config(hiddenSize: 64, numHiddenLayers: 1, numAttentionHeads: 4, blockSize: 3, maskTokenId: 0, targetLayerIds: [0])
        cfg.attentionWindow = 16
        cfg.ringSize = 32
        let drafter = DFlash2DraftModel(cfg)
        let adapter = DFlashSidecarAdapter(draftModel: drafter, targetHiddenSize: 64)
        let stash = DFlash2LineageStash(stashMax: 4)
        var state = adapter.makeState(parameters: nil)
        let ring = try #require(state.cache.first as? DFlashRingKVCache)

        let convA = [1, 2, 3, 4, 5, 6]
        let auxA = MLXRandom.normal([1, convA.count, 64], key: MLXRandom.key(6501)).asType(.float32)
        eval(auxA)
        drafter.ingestContext(auxHidden: auxA, startPos: 0, ringCache: ring)
        stash.noteTokens(convA, startPos: 0)
        stash.noteContextUpdated(throughPos: convA.count)
        let origKV = ring.readWindowedKV(layer: 0, anchorPos: convA.count)
        eval(origKV.keys, origKV.values)

        let convB = [1, 2, 99, 100, 101, 102]
        let coldOutcome = adapter.beginRequest(tokenIDs: convB, resume: 4, state: &state, stash: stash)
        try #require(coldOutcome != nil)
        #expect(coldOutcome?.restoredFromStash == false)
        #expect(coldOutcome?.activeFloor == 4)
        #expect(stash.entries.count == 1)

        let restoreOutcome = adapter.beginRequest(tokenIDs: convA, resume: 6, state: &state, stash: stash)
        #expect(restoreOutcome?.restoredFromStash == true)
        #expect(restoreOutcome?.rebuiltRows == 6)
        let rebuiltKV = ring.readWindowedKV(layer: 0, anchorPos: 6)
        eval(rebuiltKV.keys, rebuiltKV.values)
        #expect(abs(origKV.keys - rebuiltKV.keys).max().item(Float.self) < 1e-2)
        #expect(abs(origKV.values - rebuiltKV.values).max().item(Float.self) < 1e-2)

        for idx in 0 ..< 6 {
            let tokens = [idx + 10, idx + 20, idx + 30, idx + 40]
            let aux = MLXRandom.normal([1, 4, 64], key: MLXRandom.key(UInt64(6510 + idx))).asType(.float32)
            drafter.ingestContext(auxHidden: aux, startPos: 0, ringCache: ring)
            stash.noteTokens(tokens, startPos: 0)
            stash.noteContextUpdated(throughPos: 4)
            _ = adapter.beginRequest(tokenIDs: [idx + 50, idx + 60, idx + 70, idx + 80], resume: 3, state: &state, stash: stash)
        }
        #expect(stash.entries.count <= 4)
    }

    @Test("F66: DFlashAttention causalWithinBlock toggles block mask, df2_attn_part matches reference, and per-width plans cache and invalidate")
    func causalWithinBlockAndPerWidthPlans() throws {
        let q = MLXRandom.normal([4, 4, 16], key: MLXRandom.key(6601)).asType(.float32)
        let kCtx = MLXRandom.normal([5, 2, 16], key: MLXRandom.key(6602)).asType(.float32)
        let vCtx = MLXRandom.normal([5, 2, 16], key: MLXRandom.key(6603)).asType(.float32)
        let kBlk = MLXRandom.normal([4, 2, 16], key: MLXRandom.key(6604)).asType(.float32)
        let vBlk = MLXRandom.normal([4, 2, 16], key: MLXRandom.key(6605)).asType(.float32)

        for causal in [false, true] {
            let gpuOut = try #require(DFlash2MetalKernels.windowedAttentionDual(
                DFlash2MetalKernels.WindowedAttentionRequest(
                    q: q, kCtx: kCtx, vCtx: vCtx, kBlk: kBlk, vBlk: vBlk,
                    anchorPos: 6, floorPos: 1, window: 8, causalWithinBlock: causal
                )
            ))
            let qBatch = q.transposed(1, 0, 2).expandedDimensions(axis: 0)
            let kAll = concatenated([kCtx, kBlk], axis: 0).transposed(1, 0, 2).expandedDimensions(axis: 0)
            let vAll = concatenated([vCtx, vBlk], axis: 0).transposed(1, 0, 2).expandedDimensions(axis: 0)
            let mask = DFlashAttention.blockAttentionMask(
                DFlashAttention.BlockMaskSpec(
                    blockLen: 4, ctxLen: 5, queryOffset: 6, floorPos: 1, window: 8, causalWithinBlock: causal, dtype: .float32
                )
            )
            let ref = MLXFast.scaledDotProductAttention(
                queries: qBatch, keys: kAll, values: vAll, scale: 1.0 / 4.0, mask: mask
            )[0].transposed(1, 0, 2)
            eval(gpuOut.f32, gpuOut.f16, ref)
            #expect(abs(gpuOut.f32 - ref).max().item(Float.self) < 1e-4)
            #expect(abs(gpuOut.f16 - gpuOut.f32.asType(.float16)).max().item(Float.self) == 0)
        }

        var cfg = DFlash2Config(hiddenSize: 64, numHiddenLayers: 1, numAttentionHeads: 4, blockSize: 4, maskTokenId: 0, targetLayerIds: [0])
        cfg.causalWithinBlock = true
        let drafter = DFlash2DraftModel(cfg)
        let io = Qwen4SharedTargetIO(
            embed: { tokens in MLX.zeros(tokens.shape + [64]) },
            project: { hidden in MLX.zeros([hidden.dim(0), hidden.dim(1), 32]) }
        )
        drafter.preparePerWidthPlans(widths: 1 ... 4, targetIO: io)
        #expect(drafter.planCache.cachedPlanCount == 4)
        #expect(drafter.planCache.hasPlan(for: DFlash2PlanKey(nNew: 2, ndraft: 4, causalWithinBlock: true)))
        drafter.setDraftCap(3)
        #expect(drafter.planCache.ndraftCap == 3)
        #expect(drafter.planCache.cachedPlanCount == 0)
    }
}
