import Foundation
import Testing
import MLX
import MLXNN
import MLXLMCommon
@testable import BasaltCore
@testable import BasaltInference

private enum GlimmerSuperiorityFixture {
    static let prefillPrompt: [Int32] = (0 ..< 64).map { Int32(($0 * 17 + 5) % 240) + 1 }
    static let rollbackPrompt: [Int32] = (0 ..< 20).map { Int32(($0 * 13 + 7) % 240) + 1 }
    static let verifyChunkSizes = [1, 2, 8, 9, 16]

    static func makeSyncedPair(dtype: DType) throws -> (fast: MuseGlimmerTextModel, ref: MuseGlimmerTextModel) {
        let fast = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        let ref = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        try fast.update(parameters: fast.parameters().mapValues { $0.asType(dtype) }, verify: [.all])
        try ref.update(parameters: ref.parameters().mapValues { $0.asType(dtype) }, verify: [.all])
        try fast.prepare()
        try ref.prepare()
        fast.train(false)
        ref.train(false)
        eval(fast, ref)
        return (fast, ref)
    }

    static func makeSyncedAffine4Pair() throws -> (fast: MuseGlimmerTextModel, ref: MuseGlimmerTextModel) {
        let (fast, ref) = try makeSyncedPair(dtype: .bfloat16)
        quantize(model: fast, groupSize: 64, bits: 4, mode: .affine)
        quantize(model: ref, groupSize: 64, bits: 4, mode: .affine)
        try ref.update(parameters: fast.parameters(), verify: [.all])
        fast.invalidateCompiledTraces()
        ref.invalidateCompiledTraces()
        fast.train(false)
        ref.train(false)
        eval(fast, ref)
        return (fast, ref)
    }

    static func cpuForward(
        _ model: MuseGlimmerTextModel,
        tokens: [Int32],
        cache: [any KVCache]?
    ) -> MLXArray {
        Device.withDefaultDevice(.cpu) {
            let input = MLXArray(tokens).reshaped(1, tokens.count)
            let out = model(input, cache: cache).asType(.float32)
            eval(out)
            return out
        }
    }

    static func gpuForward(
        _ model: MuseGlimmerTextModel,
        tokens: [Int32],
        cache: [any KVCache]?
    ) -> MLXArray {
        let input = MLXArray(tokens).reshaped(1, tokens.count)
        let out = model(input, cache: cache).asType(.float32)
        eval(out)
        return out
    }

    static func assertLogitParity(
        fast: MLXArray,
        ref: MLXArray,
        tolerance: Float,
        checkArgMaxMargin: Float? = nil
    ) {
        let fastVals = fast.reshaped(-1).asArray(Float.self)
        let refVals = ref.reshaped(-1).asArray(Float.self)
        #expect(fastVals.count == refVals.count)
        let fastFinite = fastVals.allSatisfy(\.isFinite)
        let refFinite = refVals.allSatisfy(\.isFinite)
        #expect(fastFinite)
        #expect(refFinite)
        let maxDiff = abs(fast - ref).max().item(Float.self)
        #expect(maxDiff.isFinite)
        #expect(maxDiff <= tolerance)
        guard let margin = checkArgMaxMargin else { return }
        let fastIds = argMax(fast, axis: -1).reshaped(-1).asArray(Int32.self)
        let refIds = argMax(ref, axis: -1).reshaped(-1).asArray(Int32.self)
        let sortedRef = sorted(ref, axis: -1)
        let top1 = sortedRef[0..., 0..., -1].reshaped(-1).asArray(Float.self)
        let top2 = sortedRef[0..., 0..., -2].reshaped(-1).asArray(Float.self)
        for idx in 0 ..< refIds.count where (top1[idx] - top2[idx]) > margin {
            #expect(fastIds[idx] == refIds[idx])
        }
    }

    static func installMACaQ(
        on model: MuseGlimmerTextModel,
        bits: Int,
        groupSize: Int = 64,
        hadamardBlock: Int = 64
    ) {
        let spec = MACaQLayerSpec(bits: bits, groupSize: groupSize, mode: .affine, hadamardBlock: hadamardBlock)
        for (layerIdx, layer) in model.model.layers.enumerated() {
            var swaps: [(String, Module)] = []
            for (subIdx, pair) in layer.namedModules().sorted(by: { $0.0 < $1.0 }).enumerated() {
                let (subPath, mod) = pair
                guard !subPath.isEmpty,
                      let lin = mod as? Linear,
                      type(of: lin) == Linear.self,
                      lin.weight.dim(-1).isMultiple(of: groupSize) else { continue }
                let inDim = lin.weight.dim(-1)
                let preKey = MLXRandom.key(UInt64(178100 + layerIdx * 32 + subIdx))
                let pre = MLXRandom.uniform(low: 0.75, high: 1.35, [inDim], key: preKey).asType(.bfloat16)
                let scaledW = lin.weight.asType(.float32) / pre.asType(.float32).expandedDimensions(axis: 0)
                let wRot = MACaQMath.rotateBlocks(scaledW, blockSize: hadamardBlock).asType(.bfloat16)
                let (wq, sc, bi) = MLX.quantized(wRot, groupSize: groupSize, bits: bits, mode: .affine)
                let packed = MACaQPackedWeights(weight: wq, scales: sc, biases: bi)
                let qLayer = MACaQQuantizedLinear(packed: packed, bias: lin.bias, preScale: pre, spec: spec)
                swaps.append((subPath, qLayer))
            }
            if !swaps.isEmpty {
                layer.update(modules: ModuleChildren.unflattened(swaps))
            }
        }
        model.invalidateCompiledTraces()
        model.train(false)
        eval(model)
    }

    static func cosineAndKL(candidate: MLXArray, reference: MLXArray) -> (cosine: Double, kl: Double) {
        let candF = candidate.asType(.float32)
        let refF = reference.asType(.float32)
        let dotVal = (candF * refF).sum().item(Float.self)
        let candNorm = sqrt((candF * candF).sum().item(Float.self))
        let refNorm = sqrt((refF * refF).sum().item(Float.self))
        let cosine = Double(dotVal) / max(Double(candNorm) * Double(refNorm), 1e-12)
        let refProbs = softmax(refF, axis: -1)
        let refLogProbs = logSoftmax(refF, axis: -1)
        let candLogProbs = logSoftmax(candF, axis: -1)
        let klArr = (refProbs * (refLogProbs - candLogProbs)).sum(axis: -1).mean()
        eval(klArr)
        return (cosine, Double(klArr.item(Float.self)))
    }
}

@Suite("Muse Glimmer 1.5 30B-scale #228 parity, compiled telemetry, invalidation and MACaQ sanity (#1780)", .serialized)
struct MuseGlimmerSuperiorityTests {
    @Test("TinyModel.Family.museGlimmer30BScale matches 16:1 GQA, K=256 alignment and mixed SWA/NoPE while preserving legacy fixtures")
    func fixtureGeometryAndLegacyPreservation() throws {
        let scaled = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        let cfg = scaled.configuration
        #expect(cfg.hiddenSize == 256)
        #expect(cfg.intermediateSize == 512)
        #expect(cfg.hiddenLayers == 4)
        #expect(cfg.attentionHeads == 32)
        #expect(cfg.kvHeads == 2)
        #expect(cfg.attentionHeads / cfg.kvHeads == 16)
        #expect(cfg.headDimensions == 64)
        #expect(cfg.slidingWindow == 16)
        #expect(cfg.vocabularySize == 256)
        #expect(cfg.layerTypes == ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"])
        #expect(cfg.layerRopeTheta == [500000.0, 500000.0, 500000.0, 0.0])
        #expect(abs(cfg.qkScaleFactor - 3.87) < 1e-5)
        #expect(abs(cfg.finalLogitSoftcapping - 20.0) < 1e-5)
        #expect(abs(cfg.rmsNormEps - 1e-5) < 1e-9)
        #expect(abs(cfg.postNormEps - 1e-8) < 1e-12)
        #expect(!cfg.tieWordEmbeddings)
        for (_, mod) in scaled.namedModules() {
            if let lin = mod as? Linear, type(of: lin) == Linear.self {
                #expect(lin.weight.dim(-1).isMultiple(of: 256))
            }
        }
        let legacyText = try #require(try TinyModel.make(.museGlimmerText) as? MuseGlimmerTextModel)
        #expect(legacyText.configuration.attentionHeads == 4)
        #expect(legacyText.configuration.kvHeads == 2)
        #expect(legacyText.configuration.hiddenSize == 64)
    }

    @Test("Full-model GPU fast path matches CPU eager reference across T=64 prefill and T=1,2,8,9,16 decode in FP32, BF16 and FP16 (#228)",
          arguments: [(DType.float32, Float(2e-3)), (DType.bfloat16, Float(2e-2)), (DType.float16, Float(2e-2))])
    func fullModelParityAcrossChunkSizesAndDTypes(dtype: DType, tolerance: Float) throws {
        let (fast, ref) = try GlimmerSuperiorityFixture.makeSyncedPair(dtype: dtype)
        let fastCache = try fast.newCache(parameters: nil)
        let refCache = try ref.newCache(parameters: nil)

        let fastPrefill = GlimmerSuperiorityFixture.gpuForward(fast, tokens: GlimmerSuperiorityFixture.prefillPrompt, cache: fastCache)
        let refPrefill = GlimmerSuperiorityFixture.cpuForward(ref, tokens: GlimmerSuperiorityFixture.prefillPrompt, cache: refCache)
        GlimmerSuperiorityFixture.assertLogitParity(fast: fastPrefill, ref: refPrefill, tolerance: tolerance, checkArgMaxMargin: tolerance * 2)

        for (stepIdx, length) in GlimmerSuperiorityFixture.verifyChunkSizes.enumerated() {
            let chunk: [Int32] = (0 ..< length).map { Int32((stepIdx * 37 + $0 * 19 + 11) % 240) + 1 }
            let fastOut = GlimmerSuperiorityFixture.gpuForward(fast, tokens: chunk, cache: fastCache)
            let refOut = GlimmerSuperiorityFixture.cpuForward(ref, tokens: chunk, cache: refCache)
            GlimmerSuperiorityFixture.assertLogitParity(fast: fastOut, ref: refOut, tolerance: tolerance, checkArgMaxMargin: tolerance * 2)
        }
    }

    @Test("Same-quant affine 4-bit GPU fast path matches CPU eager reference across prefill, T=1,2,8,9,16 and greedy decode (#228)")
    func sameQuantAffine4Parity() throws {
        let (fast, ref) = try GlimmerSuperiorityFixture.makeSyncedAffine4Pair()
        let fastCache = try fast.newCache(parameters: nil)
        let refCache = try ref.newCache(parameters: nil)

        let fastPre = GlimmerSuperiorityFixture.gpuForward(fast, tokens: GlimmerSuperiorityFixture.prefillPrompt, cache: fastCache)
        let refPre = GlimmerSuperiorityFixture.cpuForward(ref, tokens: GlimmerSuperiorityFixture.prefillPrompt, cache: refCache)
        GlimmerSuperiorityFixture.assertLogitParity(fast: fastPre, ref: refPre, tolerance: 4e-2, checkArgMaxMargin: 8e-2)

        for (idx, length) in GlimmerSuperiorityFixture.verifyChunkSizes.enumerated() {
            let chunk: [Int32] = (0 ..< length).map { Int32((idx * 29 + $0 * 11 + 3) % 240) + 1 }
            let fastOut = GlimmerSuperiorityFixture.gpuForward(fast, tokens: chunk, cache: fastCache)
            let refOut = GlimmerSuperiorityFixture.cpuForward(ref, tokens: chunk, cache: refCache)
            GlimmerSuperiorityFixture.assertLogitParity(fast: fastOut, ref: refOut, tolerance: 4e-2, checkArgMaxMargin: 8e-2)
        }
    }

    @Test("Greedy token sequence, lowest-index tie-breaking and multi-step tails match independent CPU reference")
    func greedySequenceAndTieBreakingParity() throws {
        let (fast, ref) = try GlimmerSuperiorityFixture.makeSyncedPair(dtype: .float32)
        let prompt = Array(GlimmerSuperiorityFixture.rollbackPrompt)
        let params = GenerateParameters(maxTokens: 16, temperature: 0)
        let fastTokens = Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: fast, parameters: params))
        let refTokens = try Device.withDefaultDevice(.cpu) {
            Array(try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: ref, parameters: params))
        }
        #expect(fastTokens == refTokens)

        let probe = GlimmerSuperiorityFixture.cpuForward(ref, tokens: [3, 9, 15, 21], cache: nil)
        let winner = Int(argMax(probe[0, -1], axis: -1).item(Int32.self))
        let headKey = "lm_head.weight"
        let baseParams = Dictionary(uniqueKeysWithValues: ref.parameters().flattened())
        let headW = try #require(baseParams[headKey]).asType(.float32)
        var rows = headW.asArray(Float.self)
        let dim = headW.dim(1)
        let winSlice = Array(rows[(winner * dim) ..< ((winner + 1) * dim)])
        let (lowID, highID) = (11, 197)
        for col in 0 ..< dim {
            let amplified = winSlice[col] * 2.5
            rows[lowID * dim + col] = amplified
            rows[highID * dim + col] = amplified
        }
        let tiedFast = MLXArray(rows, headW.shape)
        let tiedRef = MLXArray(rows, headW.shape)
        fast.update(parameters: ModuleParameters.unflattened([(headKey, tiedFast)]))
        ref.update(parameters: ModuleParameters.unflattened([(headKey, tiedRef)]))
        fast.invalidateCompiledTraces()
        ref.invalidateCompiledTraces()
        eval(fast, ref)

        let fastTied = GlimmerSuperiorityFixture.gpuForward(fast, tokens: [3, 9, 15, 21], cache: nil)
        let refTied = GlimmerSuperiorityFixture.cpuForward(ref, tokens: [3, 9, 15, 21], cache: nil)
        GlimmerSuperiorityFixture.assertLogitParity(fast: fastTied, ref: refTied, tolerance: 2e-3)
        #expect(Int(argMax(refTied[0, -1], axis: -1).item(Int32.self)) == lowID)
        #expect(Int(argMax(fastTied[0, -1], axis: -1).item(Int32.self)) == lowID)
    }
}

extension MuseGlimmerSuperiorityTests {
    @Test("Speculative T=16 verify followed by partial and full rollback matches untouched CPU reference across wrapped SWA and full NoPE")
    func speculativePartialAndFullCacheRollbackParity() throws {
        let (fast, ref) = try GlimmerSuperiorityFixture.makeSyncedPair(dtype: .float32)
        let prompt = GlimmerSuperiorityFixture.rollbackPrompt
        let draft16: [Int32] = (0 ..< 16).map { Int32(($0 * 11 + 29) % 240) + 1 }
        let follow1: [Int32] = [73]
        let follow4: [Int32] = [81, 92, 103, 114]

        for accepted in [5, 0] {
            let rejected = draft16.count - accepted
            let fastCache = try fast.newCache(parameters: nil)
            let refCache = try ref.newCache(parameters: nil)

            _ = GlimmerSuperiorityFixture.gpuForward(fast, tokens: prompt, cache: fastCache)
            _ = GlimmerSuperiorityFixture.gpuForward(fast, tokens: draft16, cache: fastCache)
            for layerCache in fastCache {
                #expect(layerCache.trim(rejected) == rejected)
                #expect(layerCache.offset == prompt.count + accepted)
            }

            let cleanPrefix = prompt + Array(draft16.prefix(accepted))
            _ = GlimmerSuperiorityFixture.cpuForward(ref, tokens: cleanPrefix, cache: refCache)

            let fastNext1 = GlimmerSuperiorityFixture.gpuForward(fast, tokens: follow1, cache: fastCache)
            let refNext1 = GlimmerSuperiorityFixture.cpuForward(ref, tokens: follow1, cache: refCache)
            GlimmerSuperiorityFixture.assertLogitParity(fast: fastNext1, ref: refNext1, tolerance: 2e-3, checkArgMaxMargin: 4e-3)

            let fastNext4 = GlimmerSuperiorityFixture.gpuForward(fast, tokens: follow4, cache: fastCache)
            let refNext4 = GlimmerSuperiorityFixture.cpuForward(ref, tokens: follow4, cache: refCache)
            GlimmerSuperiorityFixture.assertLogitParity(fast: fastNext4, ref: refNext4, tolerance: 2e-3, checkArgMaxMargin: 4e-3)
        }
    }

    @Test("Warm compiled GPU replay with changing inputs records non-zero TaskLocal G1 and G5 fast-path hits with zero silent fallback")
    func warmCompiledReplayChangingInputsAndTelemetryHits() throws {
        let (fast, ref) = try GlimmerSuperiorityFixture.makeSyncedPair(dtype: .bfloat16)
        let fastCache = try fast.newCache(parameters: nil)
        let refCache = try ref.newCache(parameters: nil)
        let prompt = GlimmerSuperiorityFixture.rollbackPrompt

        _ = GlimmerSuperiorityFixture.gpuForward(fast, tokens: prompt, cache: fastCache)
        _ = GlimmerSuperiorityFixture.cpuForward(ref, tokens: prompt, cache: refCache)

        let decodeSteps: [[Int32]] = [[11], [47], [93], [151]]
        let (attnOutputs, kernelStatus) = MuseGlimmerKernelTelemetry.withScope {
            MuseGlimmerGQAAttentionKernel.withTelemetryScope {
                decodeSteps.map { step in
                    GlimmerSuperiorityFixture.gpuForward(fast, tokens: step, cache: fastCache)
                }
            }
        }
        let fastOutputs = attnOutputs.result
        let attnStatus = attnOutputs.status

        let (cpuScoped, cpuKernelStatus) = MuseGlimmerKernelTelemetry.withScope {
            MuseGlimmerGQAAttentionKernel.withTelemetryScope {
                decodeSteps.map { step in
                    GlimmerSuperiorityFixture.cpuForward(ref, tokens: step, cache: refCache)
                }
            }
        }
        let refOutputs = cpuScoped.result

        for (got, expected) in zip(fastOutputs, refOutputs) {
            GlimmerSuperiorityFixture.assertLogitParity(fast: got, ref: expected, tolerance: 2e-2, checkArgMaxMargin: 4e-2)
        }
        let stepDelta01 = abs(fastOutputs[0] - fastOutputs[1]).max().item(Float.self)
        let stepDelta12 = abs(fastOutputs[1] - fastOutputs[2]).max().item(Float.self)
        #expect(stepDelta01 > 1e-3)
        #expect(stepDelta12 > 1e-3)
        #expect(cpuKernelStatus.totalMetalHits == 0)
        #expect(cpuScoped.status.splitKVHits == 0)

        if Device.defaultDevice() == .gpu {
            let normHits = kernelStatus.centeredNormHits
                + kernelStatus.residualPostNormHits
                + kernelStatus.residualPostPreNormHits
            #expect(kernelStatus.totalMetalHits > 0)
            #expect(normHits > 0)
            #expect(kernelStatus.qkNormRoPEHits > 0)
            #expect(kernelStatus.gatedOutputHits > 0)
            #expect(kernelStatus.softcapHits > 0)
            #expect(kernelStatus.fallbackHits == 0)
            #expect(attnStatus.splitKVHits > 0)
            #expect(attnStatus.fallbackHits == 0)
        }
    }

    @Test("Warm compiled replay updates logits immediately after parameter and module swaps via invalidateCompiledTraces (DJ-13)")
    func warmCompiledReplayUpdatesAfterWeightAndModuleSwap() throws {
        let (fast, ref) = try GlimmerSuperiorityFixture.makeSyncedPair(dtype: .float32)
        let prompt = Array(GlimmerSuperiorityFixture.rollbackPrompt.prefix(8))
        let probeToken: [Int32] = [37]

        let warmCache = try fast.newCache(parameters: nil)
        _ = GlimmerSuperiorityFixture.gpuForward(fast, tokens: prompt, cache: warmCache)
        let preSwap1 = GlimmerSuperiorityFixture.gpuForward(fast, tokens: probeToken, cache: warmCache)
        _ = GlimmerSuperiorityFixture.gpuForward(fast, tokens: [53], cache: warmCache)

        let scaledFast = fast.parameters().mapValues { $0 * Float(-1.25) }
        let scaledRef = ref.parameters().mapValues { $0 * Float(-1.25) }
        try fast.update(parameters: scaledFast, verify: [.all])
        try ref.update(parameters: scaledRef, verify: [.all])
        fast.invalidateCompiledTraces()
        ref.invalidateCompiledTraces()
        eval(fast, ref)

        let cFast1 = try fast.newCache(parameters: nil)
        let cRef1 = try ref.newCache(parameters: nil)
        _ = GlimmerSuperiorityFixture.gpuForward(fast, tokens: prompt, cache: cFast1)
        _ = GlimmerSuperiorityFixture.cpuForward(ref, tokens: prompt, cache: cRef1)
        let (afterParam, paramKernelStatus) = MuseGlimmerKernelTelemetry.withScope {
            GlimmerSuperiorityFixture.gpuForward(fast, tokens: probeToken, cache: cFast1)
        }
        let refParam = GlimmerSuperiorityFixture.cpuForward(ref, tokens: probeToken, cache: cRef1)
        #expect(abs(afterParam - preSwap1).max().item(Float.self) > 1e-2)
        GlimmerSuperiorityFixture.assertLogitParity(fast: afterParam, ref: refParam, tolerance: 2e-3)
        if Device.defaultDevice() == .gpu {
            #expect(paramKernelStatus.totalMetalHits > 0)
        }
        _ = GlimmerSuperiorityFixture.gpuForward(fast, tokens: [53], cache: cFast1)

        let newFastDown = Linear(512, 256, bias: false)
        let newRefDown = Linear(512, 256, bias: false)
        let wFast = MLXRandom.normal([256, 512], scale: 0.15, key: MLXRandom.key(178099))
        let wRef = MLXRandom.normal([256, 512], scale: 0.15, key: MLXRandom.key(178099))
        newFastDown.update(parameters: ModuleParameters.unflattened([("weight", wFast)]))
        newRefDown.update(parameters: ModuleParameters.unflattened([("weight", wRef)]))
        fast.model.layers[0].update(modules: ModuleChildren.unflattened([("mlp.down_proj", newFastDown as Module)]))
        ref.model.layers[0].update(modules: ModuleChildren.unflattened([("mlp.down_proj", newRefDown as Module)]))
        fast.invalidateCompiledTraces()
        ref.invalidateCompiledTraces()
        eval(fast, ref)

        let cFast2 = try fast.newCache(parameters: nil)
        let cRef2 = try ref.newCache(parameters: nil)
        _ = GlimmerSuperiorityFixture.gpuForward(fast, tokens: prompt, cache: cFast2)
        _ = GlimmerSuperiorityFixture.cpuForward(ref, tokens: prompt, cache: cRef2)
        let afterMod = GlimmerSuperiorityFixture.gpuForward(fast, tokens: probeToken, cache: cFast2)
        let refMod = GlimmerSuperiorityFixture.cpuForward(ref, tokens: probeToken, cache: cRef2)
        #expect(abs(afterMod - afterParam).max().item(Float.self) > 1e-2)
        GlimmerSuperiorityFixture.assertLogitParity(fast: afterMod, ref: refMod, tolerance: 2e-3)
    }
}

extension MuseGlimmerSuperiorityTests {
    @Test("GGUFGlimmerRowPermutation inverse-permutes 32Q and 2KV interleaved rows byte-for-byte on 30B-scale head geometry")
    func ggufInterleavedRowPermutationRoundTrip() {
        for heads in [32, 2] {
            let headDim = 64
            let rowBytes = 16
            let totalRows = heads * headDim
            var raw = [UInt8](repeating: 0, count: totalRows * rowBytes)
            for row in 0 ..< totalRows {
                for col in 0 ..< rowBytes {
                    raw[row * rowBytes + col] = UInt8((row * 7 + col * 13) & 0xFF)
                }
            }
            let packed = MLXArray(raw, [totalRows, rowBytes])
            let unpermuted = GGUFGlimmerRowPermutation.inverseInterleavedQKRows(packed, heads: heads, headDim: headDim)
            eval(unpermuted)
            #expect(unpermuted.shape == [totalRows, rowBytes])
            let got = unpermuted.asArray(UInt8.self)
            for h in 0 ..< heads {
                for p in 0 ..< (headDim / 2) {
                    let srcEven = h * headDim + 2 * p
                    let srcOdd = srcEven + 1
                    let dstFirst = h * headDim + p
                    let dstSecond = h * headDim + (headDim / 2) + p
                    for col in 0 ..< rowBytes {
                        #expect(got[dstFirst * rowBytes + col] == raw[srcEven * rowBytes + col])
                        #expect(got[dstSecond * rowBytes + col] == raw[srcOdd * rowBytes + col])
                    }
                }
            }
        }
    }

    @Test("MACaQ 4-bit and 3-bit models preserve same-quant GPU/CPU kernel parity and separate bounded quality vs BF16 source",
          arguments: [(4, 0.80, 0.50), (3, 0.55, 2.00)])
    func macaqKernelParityAndSeparateSourceQualityCheck(bits: Int, minCosine: Double, maxKL: Double) throws {
        let (source, macaqFast) = try GlimmerSuperiorityFixture.makeSyncedPair(dtype: .bfloat16)
        let (_, macaqRef) = try GlimmerSuperiorityFixture.makeSyncedPair(dtype: .bfloat16)
        GlimmerSuperiorityFixture.installMACaQ(on: macaqFast, bits: bits)
        GlimmerSuperiorityFixture.installMACaQ(on: macaqRef, bits: bits)

        let prompt = GlimmerSuperiorityFixture.rollbackPrompt
        let stepToken: [Int32] = [42]

        let fastCache = try macaqFast.newCache(parameters: nil)
        let refCache = try macaqRef.newCache(parameters: nil)
        let srcCache = try source.newCache(parameters: nil)

        let fastPre = GlimmerSuperiorityFixture.gpuForward(macaqFast, tokens: prompt, cache: fastCache)
        let refPre = GlimmerSuperiorityFixture.cpuForward(macaqRef, tokens: prompt, cache: refCache)
        GlimmerSuperiorityFixture.assertLogitParity(fast: fastPre, ref: refPre, tolerance: 5e-2)

        let fastStep = GlimmerSuperiorityFixture.gpuForward(macaqFast, tokens: stepToken, cache: fastCache)
        let refStep = GlimmerSuperiorityFixture.cpuForward(macaqRef, tokens: stepToken, cache: refCache)
        GlimmerSuperiorityFixture.assertLogitParity(fast: fastStep, ref: refStep, tolerance: 5e-2)

        let srcPre = GlimmerSuperiorityFixture.cpuForward(source, tokens: prompt, cache: srcCache)
        let srcStep = GlimmerSuperiorityFixture.cpuForward(source, tokens: stepToken, cache: srcCache)
        let allFinite = fastStep.reshaped(-1).asArray(Float.self).allSatisfy(\.isFinite)
        #expect(allFinite)

        let preMetrics = GlimmerSuperiorityFixture.cosineAndKL(candidate: fastPre, reference: srcPre)
        let stepMetrics = GlimmerSuperiorityFixture.cosineAndKL(candidate: fastStep, reference: srcStep)
        #expect(preMetrics.cosine.isFinite && preMetrics.kl.isFinite)
        #expect(stepMetrics.cosine.isFinite && stepMetrics.kl.isFinite)
        #expect(preMetrics.cosine >= minCosine)
        #expect(stepMetrics.cosine >= minCosine)
        #expect(preMetrics.kl <= maxKL)
        #expect(stepMetrics.kl <= maxKL)
    }
}
