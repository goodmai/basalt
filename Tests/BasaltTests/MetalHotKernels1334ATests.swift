import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("MetalHotKernels1334A", .serialized)
struct MetalHotKernels1334ATests {
    @Test func fusedGPUSamplerGreedyAndPenaltyParityOnTinyModel() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let cache = try model.newCache(parameters: nil)
        let prompt = MLXArray([Int32(1), Int32(5), Int32(12), Int32(7), Int32(5)]).reshaped(1, 5)
        let logits = model(prompt, cache: cache)[0..., -1, 0...]
        eval(logits)

        let greedyConfig = FusedGPUSamplerConfig(temperature: 0.0)
        let greedyOut = FusedGPUSamplerKernel.sample(logits: logits, config: greedyConfig)
        let stockGreedy = ArgMaxSampler().sample(logits: logits)
        eval(greedyOut.tokenIDs, stockGreedy)
        #expect(greedyOut.tokenIDs.item(Int.self) == stockGreedy.item(Int.self))

        let penalties = FusedGPUSamplerPenalties(repetition: 1.35, presence: 0.4, frequency: 0.2)
        let penConfig = FusedGPUSamplerConfig(temperature: 0.0, penalties: penalties)
        let penTokens = MLXArray([Int32(5), Int32(12), Int32(5), Int32(greedyOut.tokenIDs.item(Int32.self))])
        let gpuPen = FusedGPUSamplerKernel.sample(logits: logits, config: penConfig, penaltyTokens: penTokens)
        let refPen = FusedGPUSamplerKernel.referenceSample(logits: logits, config: penConfig, penaltyTokens: penTokens)
        eval(gpuPen.tokenIDs, gpuPen.logprobs, refPen.tokenIDs, refPen.logprobs)
        #expect(gpuPen.tokenIDs.item(Int.self) == refPen.tokenIDs.item(Int.self))
        #expect(abs(gpuPen.logprobs.item(Float.self) - refPen.logprobs.item(Float.self)) < 1e-3)

        var repProc = RepetitionContext(repetitionPenalty: 1.35, repetitionContextSize: 32)
        var presProc = PresencePenaltyContext(presencePenalty: 0.4, presenceContextSize: 32)
        var freqProc = FrequencyPenaltyContext(frequencyPenalty: 0.2, frequencyContextSize: 32)
        repProc.prompt(penTokens)
        presProc.prompt(penTokens)
        freqProc.prompt(penTokens)
        let stockPenLogits = freqProc.process(logits: presProc.process(logits: repProc.process(logits: logits)))
        let stockPenID = argMax(stockPenLogits, axis: -1)
        eval(stockPenID)
        #expect(gpuPen.tokenIDs.item(Int.self) == stockPenID.item(Int.self))
    }

    @Test func fusedGPUSamplerStochasticTopKTopPMinPAndFlatDistributionParity() {
        let logits = MLXRandom.normal([4, 256], key: MLXRandom.key(133401)).asType(.bfloat16)
        let uniforms = MLXArray([Float(0.05), Float(0.31), Float(0.67), Float(0.93)])
        let penalties = MLXArray([Int32(3), Int32(17), Int32(3)])
        let config = FusedGPUSamplerConfig(
            temperature: 0.8,
            topP: 0.9,
            topK: 16,
            minP: 0.02,
            penalties: FusedGPUSamplerPenalties(repetition: 1.15, presence: 0.25, frequency: 0.1)
        )
        let gpu = FusedGPUSamplerKernel.sample(
            logits: logits, config: config, penaltyTokens: penalties, uniforms: uniforms
        )
        let ref = FusedGPUSamplerKernel.referenceSample(
            logits: logits, config: config, penaltyTokens: penalties, uniforms: uniforms
        )
        eval(gpu.tokenIDs, gpu.logprobs, ref.tokenIDs, ref.logprobs)
        #expect(gpu.tokenIDs.asArray(Int32.self) == ref.tokenIDs.asArray(Int32.self))
        let lpDiff = abs(gpu.logprobs - ref.logprobs).max().item(Float.self)
        #expect(lpDiff < 5e-3)

        let flatLogits = MLXArray.zeros([2, 192], dtype: .float32)
        let flatUniforms = MLXArray([Float(0.25), Float(0.75)])
        let flatConfig = FusedGPUSamplerConfig(temperature: 1.0, topP: 1.0, topK: 0, minP: 0.0)
        let flatGPU = FusedGPUSamplerKernel.sample(logits: flatLogits, config: flatConfig, uniforms: flatUniforms)
        eval(flatGPU.tokenIDs, flatGPU.logprobs)
        let ids = flatGPU.tokenIDs.asArray(Int32.self)
        #expect(ids[0] >= 0 && ids[0] < 192)
        #expect(ids[1] >= 0 && ids[1] < 192)
        #expect(ids[0] < ids[1])

        let params = GenerateParameters(temperature: 0.7, topP: 0.9, topK: 20, seed: 42)
        let wired = params.fusedGPUSampler(presencePenalty: 0.1, frequencyPenalty: 0.05, penaltyTokens: penalties)
        let sampled = wired.sample(logits: logits)
        eval(sampled)
        #expect(sampled.shape == [4])
    }

    @Test func verifyGemmQuantizedAndDenseParityOnTinyModel() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let rawWeight = MLXRandom.normal([128, 64], key: MLXRandom.key(133402)).asType(.bfloat16) * Float(0.1)
        let (wq4, sc4, bi4) = quantized(rawWeight, groupSize: 64, bits: 4)
        let (wq8, sc8, bi8) = quantized(rawWeight, groupSize: 32, bits: 8)
        let q4Weights = AffineQuantizedWeights(weight: wq4, scales: sc4, biases: bi4, groupSize: 64, bits: 4)
        let q8Weights = AffineQuantizedWeights(weight: wq8, scales: sc8, biases: bi8, groupSize: 32, bits: 8)

        for m in [2, 4, 8, 13, 16] {
            let x = MLXRandom.normal([m, 64], key: MLXRandom.key(UInt64(133410 + m))).asType(.bfloat16)
            let got4 = VerifyGemmKernel.matmulQuantized(x, weights: q4Weights).asType(.float32)
            let ref4 = FusedTransformerKernels.stockMatmul(x, weights: q4Weights).asType(.float32)
            let got8 = VerifyGemmKernel.matmulQuantized(x, weights: q8Weights).asType(.float32)
            let ref8 = FusedTransformerKernels.stockMatmul(x, weights: q8Weights).asType(.float32)
            let gotD = VerifyGemmKernel.matmulDense(x, weight: rawWeight).asType(.float32)
            let refD = matmul(x.asType(.float32), rawWeight.asType(.float32).T)
            eval(got4, ref4, got8, ref8, gotD, refD)
            #expect(abs(got4 - ref4).max().item(Float.self) < 2e-2)
            #expect(abs(got8 - ref8).max().item(Float.self) < 2e-2)
            #expect(abs(gotD - refD).max().item(Float.self) < 2e-2)
        }
        let xF32 = MLXRandom.normal([4, 64], key: MLXRandom.key(133419)).asType(.float32)
        let wF32 = MLXRandom.normal([64, 64], key: MLXRandom.key(133418)).asType(.float32) * Float(0.1)
        let (wqF32, scF32, biF32) = quantized(wF32, groupSize: 64, bits: 4)
        let qF32 = AffineQuantizedWeights(weight: wqF32, scales: scF32, biases: biF32, groupSize: 64, bits: 4)
        let gotF32 = VerifyGemmKernel.matmulQuantized(xF32, weights: qF32)
        let refF32 = FusedTransformerKernels.stockMatmul(xF32, weights: qF32)
        eval(gotF32, refF32)
        #expect(abs(gotF32 - refF32).max().item(Float.self) < 1e-4)
    }

    @Test func int8ActivationPrefillParityDenseAndQuantized() {
        let x = MLXRandom.normal([9, 128], key: MLXRandom.key(133420)).asType(.bfloat16)
        let w = (MLXRandom.normal([96, 128], key: MLXRandom.key(133421)) * Float(0.08)).asType(.bfloat16)
        let bias = MLXRandom.normal([96], key: MLXRandom.key(133422)).asType(.bfloat16) * Float(0.05)

        let gotDense = Int8ActivationPrefillKernel.matmulDense(x, weight: w, bias: bias).asType(.float32)
        let refDense = Int8ActivationPrefillKernel.referenceMatmulDense(x, weight: w, bias: bias).asType(.float32)
        eval(gotDense, refDense)
        #expect(abs(gotDense - refDense).max().item(Float.self) < 2e-2)

        let (wq, sc, bi) = quantized(w, groupSize: 64, bits: 4)
        let qWeights = AffineQuantizedWeights(weight: wq, scales: sc, biases: bi, bias: bias, groupSize: 64, bits: 4)
        let gotQ = Int8ActivationPrefillKernel.matmulQuantized(x, weights: qWeights).asType(.float32)
        let refQ = Int8ActivationPrefillKernel.referenceMatmulQuantized(x, weights: qWeights).asType(.float32)
        eval(gotQ, refQ)
        #expect(abs(gotQ - refQ).max().item(Float.self) < 2.5e-2)
    }

    @Test func moeWeightedSumAndFusedRMSNormAuxParityOnTinyModels() throws {
        let moe = try TinyModel.make(.qwen3Moe)
        moe.train(false)
        let moePrompt = MLXArray([Int32(2), Int32(9), Int32(15)]).reshaped(1, 3)
        let moeLogits = moe(moePrompt, cache: try moe.newCache(parameters: nil))
        eval(moeLogits)
        #expect(moeLogits.dim(-1) == 256)

        let experts = MLXRandom.normal([3, 4, 64], key: MLXRandom.key(133430)).asType(.bfloat16)
        let weights = softmax(MLXRandom.normal([3, 4], key: MLXRandom.key(133431)), axis: -1).asType(.bfloat16)
        let gotSum = MoEWeightedSumKernel.combine(expertOutputs: experts, weights: weights).asType(.float32)
        let refSum = MoEWeightedSumKernel.referenceCombine(expertOutputs: experts, weights: weights).asType(.float32)
        eval(gotSum, refSum)
        #expect(abs(gotSum - refSum).max().item(Float.self) < 1e-2)

        let table = MLXRandom.normal([16, 65], key: MLXRandom.key(133432)).asType(.float32)
        let indices = MLXArray([Int32(0), Int32(5), Int32(15), Int32(2)]).reshaped(2, 2)
        let idxW = MLXArray([Float(0.6), Float(0.4), Float(0.25), Float(0.75)]).reshaped(2, 2)
        let gotIdx = MoEWeightedSumKernel.combineIndexed(expertTable: table, indices: indices, weights: idxW)
        let refIdx = MoEWeightedSumKernel.referenceCombineIndexed(expertTable: table, indices: indices, weights: idxW)
        eval(gotIdx, refIdx)
        #expect(abs(gotIdx - refIdx).max().item(Float.self) < 1e-4)

        let h = MLXRandom.normal([2, 5, 64], key: MLXRandom.key(133433)).asType(.bfloat16)
        let res = MLXRandom.normal([2, 5, 64], key: MLXRandom.key(133434)).asType(.bfloat16)
        let normW = MLXRandom.uniform(0.5 ..< 1.5, [64], key: MLXRandom.key(133435)).asType(.bfloat16)
        let gotNorm = FusedRMSNormAuxKernel.forward(h, residual: res, weight: normW, eps: 1e-5)
        let refNorm = FusedRMSNormAuxKernel.reference(h, residual: res, weight: normW, eps: 1e-5)
        eval(gotNorm.normalized, gotNorm.preNormHidden, refNorm.normalized, refNorm.preNormHidden)
        #expect(abs(gotNorm.normalized.asType(.float32) - refNorm.normalized.asType(.float32)).max().item(Float.self) < 1.5e-2)
        #expect(abs(gotNorm.preNormHidden.asType(.float32) - refNorm.preNormHidden.asType(.float32)).max().item(Float.self) < 1e-2)
    }
}

extension MetalHotKernels1334ATests {
    @Test func metalFENAXCanaryAndToolchainTelemetryStamp() {
        let canary = MetalFENAXCanary.run(seed: 1334, tolerance: 2e-2)
        #expect(canary.passed)
        #expect(canary.greedyTokenMatch)
        #expect(canary.maxAbsDiff <= canary.tolerance)
        #expect(canary.e8m0MaxAbsDiff <= 1e-5)
        #expect(!canary.stamp.macOSVersion.isEmpty)
        #expect(!canary.stamp.chipModel.isEmpty)
        #expect(!canary.stamp.gpuName.isEmpty)
        #expect(!canary.stamp.capturedAtISO8601.isEmpty)

        let parsedXcode = MetalToolchainStamp.parseXcodeVersion(from: "Xcode 27.0\nBuild version 27A123\n")
        #expect(parsedXcode == "Xcode 27.0 (27A123)")
        let parsedMetal = MetalToolchainStamp.parseMetalFEVersion(from: "Apple metal version 32023.850 (metalfe-32023.850.1)\nTarget: air64-apple-darwin25.0.0\n")
        #expect(parsedMetal.contains("metalfe-32023.850.1"))
    }

    @Test func coldL2RotatingBufferMicrobenchAndSixFieldExperimentRecord() {
        let prodPlan = ColdL2BufferPlan.plan(
            workingSetBytes: 8 * 1024 * 1024,
            minimumFlushBytes: ColdL2BufferPlan.defaultMinimumFlushBytes
        )
        #expect(prodPlan.slotCount == 8)
        #expect(prodPlan.totalAllocatedBytes >= ColdL2BufferPlan.minimumProductionFlushBytes)
        #expect(prodPlan.defeatsL2Cache)

        let x = MLXRandom.normal([4, 256], key: MLXRandom.key(133450)).asType(.bfloat16)
        let w = (MLXRandom.normal([4096, 256], key: MLXRandom.key(133451)) * Float(0.05)).asType(.bfloat16)
        let (wq, sc, bi) = quantized(w, groupSize: 64, bits: 4)
        eval(x, wq, sc)
        if let bi { eval(bi) }
        let singleBytes = wq.nbytes + sc.nbytes + (bi?.nbytes ?? 0) + x.nbytes
        let testFlushBytes = 50 * 1024 * 1024
        let plan = ColdL2BufferPlan.plan(workingSetBytes: singleBytes, minimumFlushBytes: testFlushBytes, maxSlots: 96)
        let wCopies = ColdL2Microbench.materializeRotatingCopies(wq, count: plan.slotCount)
        let scCopies = ColdL2Microbench.materializeRotatingCopies(sc, count: plan.slotCount)
        let biCopies = bi.map { ColdL2Microbench.materializeRotatingCopies($0, count: plan.slotCount) }
        let slots: [AffineQuantizedWeights] = (0 ..< plan.slotCount).map { idx in
            AffineQuantizedWeights(weight: wCopies[idx], scales: scCopies[idx], biases: biCopies?[idx], groupSize: 64, bits: 4)
        }
        let cfg = ColdL2MicrobenchConfig(minimumFlushBytes: testFlushBytes, iterations: 5, warmup: 2, maxSlots: 96)
        let res = ColdL2Microbench.measure(name: "verify_gemm_m4_cold_l2", slots: slots, bytesPerCall: singleBytes, config: cfg) { slot in
            VerifyGemmKernel.matmulQuantized(x, weights: slot)
        }
        #expect(res.defeatedL2)
        #expect(res.totalBufferBytes >= ColdL2BufferPlan.minimumProductionFlushBytes)
        #expect(res.medianMs.isFinite && res.medianMs > 0)
        #expect(res.effectiveGBps.isFinite && res.effectiveGBps > 0)

        let record = KernelExperimentRecord(
            notes: KernelExperimentNotes(
                question: "Does verify_gemm M=4 maintain DRAM roofline under >48MB Cold-L2 rotation?",
                change: "Added 64-bit ulong verify_gemm kernel with padded threadgroup x_tile",
                correctness: "maxAbsDiff < 1.5e-2 on TinyModel Qwen3Small and odd shapes",
                result: String(format: "%.4f ms median, %.1f GB/s", res.medianMs, res.effectiveGBps),
                observation: "Buffer rotation exceeds 50 MB defeating Apple Silicon SLC/L2 caching",
                next: "Measure Release end-to-end speculative decode during consolidation Gate C"
            ),
            stamp: MetalToolchainStamp.current(),
            microbench: res
        )
        let md = record.markdownSummary()
        #expect(md.contains("**Question:**"))
        #expect(md.contains("**Next:**"))
        #expect(md.contains("defeatedL2=yes"))
    }

    @Test func nativeKernelStatusTracksMetalHitsAndCPUFallback() {
        NativeKernelStatus.reset()
        let logits = MLXRandom.normal([1, 64], key: MLXRandom.key(133460)).asType(.float32)
        let x = MLXRandom.normal([4, 64], key: MLXRandom.key(133461)).asType(.float32)
        let w = MLXRandom.normal([32, 64], key: MLXRandom.key(133462)).asType(.float32)
        let exp = MLXRandom.normal([2, 2, 32], key: MLXRandom.key(133463)).asType(.float32)
        let rw = MLXArray([Float(0.5), Float(0.5), Float(0.3), Float(0.7)]).reshaped(2, 2)
        let nw = MLXArray.ones([64], dtype: .float32)

        let s = FusedGPUSamplerKernel.sample(logits: logits, config: FusedGPUSamplerConfig(temperature: 0))
        let v = VerifyGemmKernel.matmulDense(x, weight: w)
        let a = Int8ActivationPrefillKernel.matmulDense(x, weight: w)
        let m = MoEWeightedSumKernel.combine(expertOutputs: exp, weights: rw)
        let r = FusedRMSNormAuxKernel.forward(x, residual: nil, weight: nw)
        let c = MetalFENAXCanary.run()
        eval(s.tokenIDs, v, a, m, r.normalized)
        #expect(c.passed)

        let gpuSnap = nativeKernelStatus()
        if gpuSnap.gpuActive {
            #expect(gpuSnap.allExpectedActive(NativeKernelFamily.allCases))
        }

        let cpuOut = Device.withDefaultDevice(.cpu) {
            MoEWeightedSumKernel.combine(expertOutputs: exp, weights: rw)
        }
        eval(cpuOut)
        let afterCPU = nativeKernelStatus()
        #expect((afterCPU.entry(for: .moeWeightedSum)?.fallbackHits ?? 0) >= 1)
    }
}

extension MetalHotKernels1334ATests {
    @Test func adversarialAuditOddShapesAndSmallBuffersDJ12() {
        for dim in [1, 3, 7, 17, 33, 65, 129] {
            let logits = MLXRandom.normal([1, dim], key: MLXRandom.key(UInt64(133500 + dim))).asType(.float32)
            let pen1 = MLXArray([Int32(0)])
            let cfg = FusedGPUSamplerConfig(
                temperature: 0.9, topP: 0.85, topK: min(dim, 4),
                penalties: FusedGPUSamplerPenalties(repetition: 1.2, presence: 0.1, frequency: 0.05)
            )
            let u = MLXArray([Float(0.42)])
            let gotS = FusedGPUSamplerKernel.sample(logits: logits, config: cfg, penaltyTokens: pen1, uniforms: u)
            let refS = FusedGPUSamplerKernel.referenceSample(logits: logits, config: cfg, penaltyTokens: pen1, uniforms: u)
            eval(gotS.tokenIDs, refS.tokenIDs)
            #expect(gotS.tokenIDs.item(Int.self) == refS.tokenIDs.item(Int.self))

            let x = MLXRandom.normal([3, dim], key: MLXRandom.key(UInt64(133600 + dim))).asType(.float32)
            let w = MLXRandom.normal([dim, dim], key: MLXRandom.key(UInt64(133700 + dim))).asType(.float32)
            let gotVG = VerifyGemmKernel.matmulDense(x, weight: w)
            let refVG = matmul(x, w.T)
            let gotA8 = Int8ActivationPrefillKernel.matmulDense(x, weight: w)
            let refA8 = Int8ActivationPrefillKernel.referenceMatmulDense(x, weight: w)
            let nw = MLXArray.ones([dim], dtype: .float32)
            let gotRN = FusedRMSNormAuxKernel.forward(x, residual: x, weight: nw)
            let refRN = FusedRMSNormAuxKernel.reference(x, residual: x, weight: nw)
            eval(gotVG, refVG, gotA8, refA8, gotRN.normalized, refRN.normalized)
            #expect(abs(gotVG - refVG).max().item(Float.self) < 1e-3)
            #expect(abs(gotA8 - refA8).max().item(Float.self) < 1e-2)
            #expect(abs(gotRN.normalized - refRN.normalized).max().item(Float.self) < 1e-3)

            let exp = MLXRandom.normal([1, 2, dim], key: MLXRandom.key(UInt64(133800 + dim))).asType(.float32)
            let rw = MLXArray([Float(0.6), Float(0.4)]).reshaped(1, 2)
            let gotM = MoEWeightedSumKernel.combine(expertOutputs: exp, weights: rw)
            let refM = MoEWeightedSumKernel.referenceCombine(expertOutputs: exp, weights: rw)
            eval(gotM, refM)
            #expect(abs(gotM - refM).max().item(Float.self) < 1e-4)
        }
    }

    @Test func adversarialAuditNegInfZeroRowsFP16ExtremeAnd64BitOffsets() {
        let negInfLogits = MLXArray.full([2, 33], values: MLXArray(-Float.infinity))
        let sNeg = FusedGPUSamplerKernel.sample(
            logits: negInfLogits, config: FusedGPUSamplerConfig(temperature: 0.7, topP: 0.9, topK: 8)
        )
        eval(sNeg.tokenIDs, sNeg.logprobs)
        #expect(!isNaN(sNeg.logprobs).any().item(Bool.self))
        #expect(!isInf(sNeg.logprobs).any().item(Bool.self))

        let zeros = MLXArray.zeros([2, 33], dtype: .float16)
        let nw = MLXArray.ones([33], dtype: .float16)
        let rnZero = FusedRMSNormAuxKernel.forward(zeros, residual: nil, weight: nw, eps: 1e-5)
        let a8Zero = Int8ActivationPrefillKernel.matmulDense(zeros, weight: MLXArray.ones([17, 33], dtype: .float16))
        eval(rnZero.normalized, rnZero.preNormHidden, a8Zero)
        #expect(!isNaN(rnZero.normalized).any().item(Bool.self))
        #expect(!isNaN(a8Zero).any().item(Bool.self))

        let extremeFP16 = MLXArray([Float16(65504), Float16(-65504), Float16(30000), Float16(-30000)]).reshaped(1, 4)
        let extS = FusedGPUSamplerKernel.sample(logits: extremeFP16, config: FusedGPUSamplerConfig(temperature: 0.5, topP: 0.9))
        let extA8 = Int8ActivationPrefillKernel.quantizeActivations(extremeFP16)
        eval(extS.tokenIDs, extS.logprobs, extA8.quantized, extA8.scales)
        #expect(!isNaN(extS.logprobs).any().item(Bool.self))
        #expect(extA8.scales.item(Float.self).isFinite)

        #expect(VerifyGemmMSL.quantizedSource.contains("ulong"))
        #expect(MoEWeightedSumMSL.denseSource.contains("ulong"))
        #expect(MoEWeightedSumMSL.indexedSource.contains("ulong"))
        #expect(FusedGPUSamplerMSL.source.contains("ulong"))
        #expect(Int8ActivationPrefillMSL.quantizedMatmulSource.contains("ulong"))
    }

    @Test func eightWayConcurrentMetalStressAndLongStepQuantizedDecode() async throws {
        let results = try await withThrowingTaskGroup(of: (Int, Float, Int).self) { group in
            for worker in 0 ..< 8 {
                group.addTask {
                    let seed = UInt64(134000 + worker * 17)
                    let w = (MLXRandom.normal([64, 64], key: MLXRandom.key(seed)) * Float(0.05)).asType(.bfloat16)
                    let (wq, sc, bi) = quantized(w, groupSize: 64, bits: 4)
                    let x = MLXRandom.normal([4, 64], key: MLXRandom.key(seed &+ 1)).asType(.bfloat16)
                    let qW = AffineQuantizedWeights(weight: wq, scales: sc, biases: bi, groupSize: 64, bits: 4)
                    let vg = VerifyGemmKernel.matmulQuantized(x, weights: qW).asType(.float32)
                    let vgRef = FusedTransformerKernels.stockMatmul(x, weights: qW).asType(.float32)
                    let a8 = Int8ActivationPrefillKernel.matmulQuantized(x, weights: qW).asType(.float32)
                    let s = FusedGPUSamplerKernel.sample(
                        logits: vg, config: FusedGPUSamplerConfig(temperature: 0.0)
                    )
                    let refID = argMax(vgRef, axis: -1).asType(.int32)
                    eval(vg, vgRef, a8, s.tokenIDs, refID)
                    let diff = abs(vg - vgRef).max().item(Float.self)
                    let match = arrayEqual(s.tokenIDs, refID).item(Bool.self) ? 1 : 0
                    return (worker, diff, match)
                }
            }
            var collected: [(Int, Float, Int)] = []
            for try await item in group { collected.append(item) }
            return collected
        }
        #expect(results.count == 8)
        for (_, diff, match) in results {
            #expect(diff.isFinite && diff < 1.5e-2)
            #expect(match == 1)
        }

        let baseW = (MLXRandom.normal([64, 64], key: MLXRandom.key(133900)) * Float(0.05)).asType(.bfloat16)
        let (wq, sc, bi) = quantized(baseW, groupSize: 64, bits: 4)
        let qW = AffineQuantizedWeights(weight: wq, scales: sc, biases: bi, groupSize: 64, bits: 4)
        var state = MLXRandom.normal([2, 64], key: MLXRandom.key(134100)).asType(.bfloat16)
        let normW = MLXArray.ones([64], dtype: .bfloat16)
        for _ in 0 ..< 2048 {
            let normed = FusedRMSNormAuxKernel.forward(state, residual: nil, weight: normW, eps: 1e-5)
            state = VerifyGemmKernel.matmulQuantized(normed.normalized, weights: qW)
            eval(state)
        }
        #expect(!isNaN(state).any().item(Bool.self))
        #expect(!isInf(state).any().item(Bool.self))
    }
}
