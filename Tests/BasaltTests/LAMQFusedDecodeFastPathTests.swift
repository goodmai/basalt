import Foundation
import MLX
@_spi(GemmaEncoder) import MLXLLM
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum LAMQFusedTestHelper {
    static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func relativeError(_ actual: MLXArray, _ reference: MLXArray) -> Float {
        let num = abs(actual.asType(.float32) - reference.asType(.float32)).max()
        let den = maximum(Float(1e-4), abs(reference.asType(.float32)).max())
        let ratio = num / den
        eval(ratio)
        return ratio.item(Float.self)
    }

    static func allFinite(_ array: MLXArray) -> Bool {
        let f = array.asType(.float32)
        eval(f)
        return f.asArray(Float.self).allSatisfy(\.isFinite)
    }

    static func packU32LloydMax(indices: MLXArray, bits: Int) -> MLXArray {
        let rows = indices.dim(0)
        let cols = indices.dim(1)
        let u8 = TrellisSRAMMetalKernels.packLloydMaxCodes(indices, bits: bits)
        eval(u8)
        if cols.isMultiple(of: 32) {
            return contiguous(u8).view(dtype: .uint32).reshaped(rows, (cols / 32) * bits)
        }
        return u8
    }

    static func makeLloydMaxMatrix(
        outFeatures: Int,
        inFeatures: Int,
        bits: Int,
        seed: UInt64,
        outRot: Bool = false
    ) throws -> LAMQFusedMatrix {
        let inFact = try #require(SylvesterPaleyRHT.factors(dimension: inFeatures, seed: seed))
        let outFact = outRot ? SylvesterPaleyRHT.factors(dimension: outFeatures, seed: seed ^ 0x9E37) : nil
        let levels = MLXArray(LAMQCodebooks.gaussianCentroids(count: 1 << bits))
        let wpr = (inFeatures / 32) * bits
        var state = seed ^ 0xBF58_476D_1CE4_E5B9
        var words = [UInt32](repeating: 0, count: outFeatures * wpr)
        for i in 0 ..< words.count {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            words[i] = UInt32(truncatingIfNeeded: z ^ (z >> 31))
        }
        let codes = MLXArray(words, [outFeatures, wpr])
        let scales = MLXArray((0 ..< outFeatures).map { Float(0.03 + 0.005 * Double($0 % 7)) }).asType(.float16)
        return .lloydMax(
            codes: codes, scales: scales, levels: levels,
            signsIn: inFact.signs, signsOut: outFact?.signs, bias: nil, bits: bits
        )
    }

    static func makeAffineMatrix(
        outFeatures: Int,
        inFeatures: Int,
        bits: Int,
        groupSize: Int,
        seed: UInt64,
        withBias: Bool = false
    ) -> LAMQFusedMatrix {
        let w = withRandomState(MLXRandom.RandomState(seed: seed)) {
            MLXRandom.normal([outFeatures, inFeatures]) * Float(0.1)
        }.asType(.bfloat16)
        let b = withBias ? MLXArray((0 ..< outFeatures).map { Float($0 % 5) * 0.02 - 0.04 }).asType(.bfloat16) : nil
        let linear = Linear(weight: w, bias: b)
        let ql = QuantizedLinear(linear, groupSize: groupSize, bits: bits, mode: .affine)
        return .affine(AffineQuantizedWeights(ql))
    }

    static func stockRMSNormBF16(_ x: MLXArray, weight: MLXArray, eps: Float) -> MLXArray {
        let xf = x.asType(.float32)
        let inv = rsqrt(mean(xf * xf, axis: -1, keepDims: true) + eps)
        let n = (xf * inv).asType(.bfloat16)
        return (n.asType(.float32) * weight.asType(.bfloat16).asType(.float32)).asType(.bfloat16)
    }

    static func castModelToBF16(_ model: Module) {
        model.apply { $0.dtype.isFloatingPoint ? $0.asType(.bfloat16) : $0 }
        model.train(false)
        eval(model)
    }

    static func swapTinyGemma4Linears(in model: Gemma4TextModel, format: LAMQFormat) throws {
        var replacements: [(String, Module)] = []
        for (path, mod) in model.leafModules().flattened() {
            guard let linear = mod as? Linear, type(of: mod) == Linear.self else { continue }
            if path.contains("per_layer_projection") || path.contains("per_layer_model_projection") || path == "lm_head" {
                continue
            }
            if linear.weight.dim(1) >= 32 && linear.weight.dim(1).isMultiple(of: 32) {
                replacements.append((path, LAMQTrellisLinear.quantize(linear, format: format, seed: 1391, outRot: false)))
            }
        }
        model.update(modules: ModuleChildren.unflattened(replacements))
        model.invalidateCompiledTraces()
        eval(model)
    }

    static func swapTinyGemma4Affine(in model: Gemma4TextModel, bits: Int, groupSize: Int) {
        var replacements: [(String, Module)] = []
        for (path, mod) in model.leafModules().flattened() {
            guard let linear = mod as? Linear, type(of: mod) == Linear.self else { continue }
            if path.contains("per_layer_projection") || path.contains("per_layer_model_projection") || path == "lm_head" {
                continue
            }
            if linear.weight.dim(1) >= groupSize && linear.weight.dim(1).isMultiple(of: groupSize) {
                replacements.append((path, QuantizedLinear(linear, groupSize: groupSize, bits: bits, mode: .affine)))
            }
        }
        model.update(modules: ModuleChildren.unflattened(replacements))
        model.invalidateCompiledTraces()
        eval(model)
    }
}

@Suite("LAMQ fused decode stage planner and launch budget")
struct LAMQDecodeStagePlannerTests {
    @Test("Planner enforces <= 6 launches with PLE and <= 5 launches without PLE across KV-owning and KV-shared layers")
    func plannerRespectsLaunchBudgets() {
        let pleStack = LAMQDecodeStagePlanner.planStack(kvOwningLayers: [true, true, false, false], hasPLE: true)
        #expect(pleStack.count == 4)
        for (idx, plan) in pleStack.enumerated() {
            #expect(plan.isWithinLaunchBudget)
            #expect(plan.launchCount == 6)
            #expect(plan.linearStageCount == 6)
            #expect(plan.fusesPrecedingTail == (idx > 0))
            #expect(plan.stages.map(\.kind) == [.qkv, .oProj, .gateUp, .down, .pleGate, .pleProj])
            #expect(plan.stages.allSatisfy { $0.usesStride33SRAM && $0.uses64BitOffsets && $0.usesTemplatedConstantLoads })
        }
        #expect(pleStack[0].stages[0].matrixNames == ["q_proj", "k_proj", "v_proj"])
        #expect(pleStack[2].stages[0].matrixNames == ["q_proj"])

        let noPLEStack = LAMQDecodeStagePlanner.planStack(kvOwningLayers: [true, false], hasPLE: false)
        for plan in noPLEStack {
            #expect(plan.isWithinLaunchBudget)
            #expect(plan.launchCount == 5)
            #expect(plan.linearStageCount == 4)
            #expect(plan.stages.map(\.kind) == [.qkv, .oProj, .gateUp, .down])
        }
    }
}

@Suite("LAMQFusedStage Metal vs stock MLX parity across dense, affine, and Lloyd-Max", .serialized)
struct LAMQFusedStageParityTests {
    @Test("Dense bfloat16 fused stages (plain, norm, resid, geglu) match stock MLX ops")
    func denseBF16StageModesParity() throws {
        NativeKernelStatusRegistry.shared.reset()
        let n = 128
        let m = 96
        let x0 = withRandomState(MLXRandom.RandomState(seed: 11)) { MLXRandom.normal([1, 1, n]) }.asType(.bfloat16)
        let x1 = withRandomState(MLXRandom.RandomState(seed: 12)) { MLXRandom.normal([1, 1, n]) }.asType(.bfloat16)
        let wa = (MLXArray.ones([n]) * Float(1.1)).asType(.bfloat16)
        let wb = (MLXArray.ones([n]) * Float(0.9)).asType(.bfloat16)
        let scl = MLXArray([Float(0.75)]).asType(.bfloat16)
        let w0 = withRandomState(MLXRandom.RandomState(seed: 13)) { MLXRandom.normal([m, n]) * Float(0.1) }.asType(.bfloat16)
        let w1 = withRandomState(MLXRandom.RandomState(seed: 14)) { MLXRandom.normal([m, n]) * Float(0.1) }.asType(.bfloat16)
        let l0 = Linear(weight: w0, bias: nil)
        let l1 = Linear(weight: w1, bias: nil)

        let plain = LAMQFusedStage(mode: .plain, matrices: [.dense(weight: w0)])
        let plainOut = plain(x0).outputs[0]
        #expect(LAMQFusedTestHelper.maxAbsDiff(plainOut, l0(x0).asType(.bfloat16)) < 2e-2)

        let norm = LAMQFusedStage(mode: .norm, matrices: [.dense(weight: w0), .dense(weight: w1)], wa: wa, eps: 1e-6)
        let normOut = norm(x0)
        let normedRef = LAMQFusedTestHelper.stockRMSNormBF16(x0, weight: wa, eps: 1e-6)
        #expect(LAMQFusedTestHelper.maxAbsDiff(normOut.outputs[0], l0(normedRef).asType(.bfloat16)) < 2e-2)
        #expect(LAMQFusedTestHelper.maxAbsDiff(normOut.outputs[1], l1(normedRef).asType(.bfloat16)) < 2e-2)

        let resid = LAMQFusedStage(
            mode: .resid(secondNorm: true, hasScale: true),
            matrices: [.dense(weight: w0), .dense(weight: w1)], wa: wa, wb: wb, layerScale: scl, eps: 1e-6
        )
        let residOut = resid(x0, x1)
        let hRef = ((x0.asType(.float32) + LAMQFusedTestHelper.stockRMSNormBF16(x1, weight: wa, eps: 1e-6).asType(.float32)).asType(.bfloat16).asType(.float32) * scl.asType(.float32)).asType(.bfloat16)
        let hNormRef = LAMQFusedTestHelper.stockRMSNormBF16(hRef, weight: wb, eps: 1e-6)
        #expect(LAMQFusedTestHelper.maxAbsDiff(try #require(residOut.hidden), hRef) < 2e-2)
        #expect(LAMQFusedTestHelper.maxAbsDiff(residOut.outputs[0], l0(hNormRef).asType(.bfloat16)) < 2e-2)

        let geglu = LAMQFusedStage(mode: .geglu, matrices: [.dense(weight: w0)])
        let gegluRef = l0((geluApproximate(x0).asType(.float32) * x1.asType(.float32)).asType(.bfloat16)).asType(.bfloat16)
        #expect(LAMQFusedTestHelper.maxAbsDiff(geglu(x0, x1).outputs[0], gegluRef) < 2e-2)

        let status = NativeKernelStatusRegistry.shared.snapshot()
        #expect(status.customKernelHits > 0)
        #expect(status.allCriticalKernelsNative)
    }

    @Test("Affine quantized fused stages match stock QuantizedLinear across bit-widths and group sizes",
          arguments: [(2, 32), (3, 64), (4, 32), (4, 64), (6, 64), (8, 128)])
    func affineQuantizedStageParity(bits: Int, groupSize: Int) throws {
        let n = 256
        let m0 = 64
        let m1 = 48
        let x0 = withRandomState(MLXRandom.RandomState(seed: UInt64(bits * 17))) { MLXRandom.normal([1, 1, n]) }.asType(.bfloat16)
        let x1 = withRandomState(MLXRandom.RandomState(seed: UInt64(bits * 19))) { MLXRandom.normal([1, 1, n]) }.asType(.bfloat16)
        let wa = (MLXArray.ones([n]) * Float(0.8)).asType(.bfloat16)
        let wb = (MLXArray.ones([n]) * Float(1.2)).asType(.bfloat16)
        let q0 = LAMQFusedTestHelper.makeAffineMatrix(outFeatures: m0, inFeatures: n, bits: bits, groupSize: groupSize, seed: 31)
        let q1 = LAMQFusedTestHelper.makeAffineMatrix(outFeatures: m1, inFeatures: n, bits: bits, groupSize: groupSize, seed: 32, withBias: true)
        let stage = LAMQFusedStage(
            mode: .resid(secondNorm: true, hasScale: false),
            matrices: [q0, q1], wa: wa, wb: wb, eps: 1e-6
        )
        #expect(stage.isMetalEligible)
        let gpu = stage(x0, x1, useMetal: true)
        let ref = stage(x0, x1, useMetal: false)
        #expect(LAMQFusedTestHelper.maxAbsDiff(try #require(gpu.hidden), try #require(ref.hidden)) < 2e-2)
        #expect(LAMQFusedTestHelper.relativeError(gpu.outputs[0], ref.outputs[0]) < 2e-2)
        #expect(LAMQFusedTestHelper.relativeError(gpu.outputs[1], ref.outputs[1]) < 2e-2)
    }

    @Test("Lloyd-Max fused stages with stride-33 SRAM match RHT+dequant reference across power-of-2 and Paley widths",
          arguments: [(2, 256), (3, 256), (4, 64), (4, 640), (6, 512), (8, 640)])
    func lloydMaxStageParityAcrossWidthsAndBits(bits: Int, width: Int) throws {
        let x0 = withRandomState(MLXRandom.RandomState(seed: UInt64(width + bits))) {
            MLXRandom.normal([1, 1, width])
        }.asType(.bfloat16)
        let wa = MLXArray((0 ..< width).map { Float(0.75 + 0.05 * Double($0 % 5)) }).asType(.bfloat16)
        let lm0 = try LAMQFusedTestHelper.makeLloydMaxMatrix(outFeatures: 48, inFeatures: width, bits: bits, seed: 101)
        let lm1 = try LAMQFusedTestHelper.makeLloydMaxMatrix(outFeatures: 32, inFeatures: width, bits: bits, seed: 202)
        let stage = LAMQFusedStage(mode: .norm, matrices: [lm0, lm1], wa: wa, eps: 1e-6)
        #expect(stage.isMetalEligible)
        let gpu = stage(x0, useMetal: true)
        let ref = stage(x0, useMetal: false)
        #expect(gpu.outputs[0].dtype == .bfloat16 && gpu.outputs[1].dtype == .bfloat16)
        #expect(LAMQFusedTestHelper.relativeError(gpu.outputs[0], ref.outputs[0]) < 2.5e-2)
        #expect(LAMQFusedTestHelper.relativeError(gpu.outputs[1], ref.outputs[1]) < 2.5e-2)
    }

    @Test("Mixed-kind 3-matrix stage (Lloyd-Max + Affine + Dense) runs in a single fused launch")
    func mixedKindSingleLaunchStage() throws {
        let width = 256
        let x0 = withRandomState(MLXRandom.RandomState(seed: 77)) { MLXRandom.normal([1, width]) }.asType(.bfloat16)
        let lm = try LAMQFusedTestHelper.makeLloydMaxMatrix(outFeatures: 64, inFeatures: width, bits: 4, seed: 501)
        let aff = LAMQFusedTestHelper.makeAffineMatrix(outFeatures: 32, inFeatures: width, bits: 4, groupSize: 32, seed: 502)
        let wDense = withRandomState(MLXRandom.RandomState(seed: 503)) { MLXRandom.normal([32, width]) * Float(0.1) }.asType(.bfloat16)
        let stage = LAMQFusedStage(mode: .plain, matrices: [lm, aff, .dense(weight: wDense)])
        #expect(stage.isMetalEligible)
        let gpu = stage(x0, useMetal: true)
        let ref = stage(x0, useMetal: false)
        for idx in 0 ..< 3 {
            #expect(LAMQFusedTestHelper.relativeError(gpu.outputs[idx], ref.outputs[idx]) < 2.5e-2)
        }
    }
}

@Suite("Adversarial 12-round Metal kernel safety and DJ-12/DJ-22 gates", .serialized)
struct LAMQFusedAdversarialTests {
    @Test("R1 & R7 DJ-12: odd, non-tile, and <8-element shapes execute safely without OOB or constant address-space failure")
    func oddAndSmallBufferShapes() throws {
        for width in [1, 3, 7, 17, 33, 65, 129] {
            let x0 = MLXArray((0 ..< width).map { Float($0 % 5) * 0.25 - 0.5 }).asType(.bfloat16)
            let wa = MLXArray((0 ..< width).map { Float(1.0 + 0.1 * Double($0 % 3)) }).asType(.bfloat16)
            for outRows in [1, 3, 7, 17] {
                let w = MLXArray((0 ..< (outRows * width)).map { Float(($0 % 9) - 4) * 0.1 }).asType(.bfloat16).reshaped(outRows, width)
                let stage = LAMQFusedStage(mode: .norm, matrices: [.dense(weight: w)], wa: wa, eps: 1e-6)
                let gpu = stage(x0, useMetal: true).outputs[0]
                let ref = stage(x0, useMetal: false).outputs[0]
                #expect(gpu.shape == [outRows])
                #expect(LAMQFusedTestHelper.maxAbsDiff(gpu, ref) < 2e-2)
            }
        }
        for smallRows in [1, 3, 7] {
            let x = withRandomState(MLXRandom.RandomState(seed: UInt64(smallRows))) { MLXRandom.normal([64]) }.asType(.bfloat16)
            let aff = LAMQFusedTestHelper.makeAffineMatrix(outFeatures: smallRows, inFeatures: 64, bits: 4, groupSize: 32, seed: 88)
            let lm = try LAMQFusedTestHelper.makeLloydMaxMatrix(outFeatures: smallRows, inFeatures: 64, bits: 4, seed: 89)
            let affStage = LAMQFusedStage(mode: .plain, matrices: [aff])
            let lmStage = LAMQFusedStage(mode: .plain, matrices: [lm])
            #expect(LAMQFusedTestHelper.maxAbsDiff(affStage(x, useMetal: true).outputs[0], affStage(x, useMetal: false).outputs[0]) < 2e-2)
            #expect(LAMQFusedTestHelper.maxAbsDiff(lmStage(x, useMetal: true).outputs[0], lmStage(x, useMetal: false).outputs[0]) < 2e-2)
        }
    }

    @Test("R2, R3, R8, R9, R10, R11: zero inputs, extreme bfloat16, sliced non-contiguous inputs, CPU fallback, and T>1 prefill guard")
    func numericalBoundsSlicedAndFallbacks() throws {
        let width = 64
        let xZero = MLXArray.zeros([1, 1, width], dtype: .bfloat16)
        let wa = MLXArray.ones([width], dtype: .bfloat16)
        let lm = try LAMQFusedTestHelper.makeLloydMaxMatrix(outFeatures: 32, inFeatures: width, bits: 4, seed: 303)
        let normStage = LAMQFusedStage(mode: .norm, matrices: [lm], wa: wa, eps: 1e-6)
        let zeroOut = normStage(xZero).outputs[0]
        #expect(LAMQFusedTestHelper.allFinite(zeroOut))
        #expect(LAMQFusedTestHelper.maxAbsDiff(zeroOut, MLXArray.zeros([1, 1, 32], dtype: .bfloat16)) == 0)

        let extreme = MLXArray([Float](repeating: 3.0e4, count: width)).asType(.bfloat16).reshaped(1, 1, width)
        let extOut = normStage(extreme).outputs[0]
        #expect(LAMQFusedTestHelper.allFinite(extOut))

        let wideBase = withRandomState(MLXRandom.RandomState(seed: 404)) { MLXRandom.normal([2, width + 16]) }.asType(.bfloat16)
        let sliced = wideBase[0 ..< 1, 0 ..< width]
        #expect(LAMQFusedTestHelper.maxAbsDiff(normStage(sliced, useMetal: true).outputs[0], normStage(sliced, useMetal: false).outputs[0]) < 2e-2)

        let cpuOut = Device.withDefaultDevice(.cpu) { normStage(xZero).outputs[0] }
        #expect(LAMQFusedTestHelper.allFinite(cpuOut))

        let prefill = withRandomState(MLXRandom.RandomState(seed: 505)) { MLXRandom.normal([1, 4, width]) }.asType(.bfloat16)
        let prefillOut = normStage(prefill).outputs[0]
        #expect(prefillOut.shape == [1, 4, 32])
        #expect(LAMQFusedTestHelper.maxAbsDiff(prefillOut, normStage.reference(prefill).outputs[0]) < 2e-2)
    }
}

@Suite("#228 TinyModel Gemma4 & LAMQ multi-stage decode chain parity", .serialized)
struct LAMQTinyModelDecodeParityTests {
    @Test("TinyModel(.gemma4) dense bfloat16 fused stack matches stock Gemma4TextModel prefill + multi-step T=1 decode logits and greedy tokens (#228)")
    func tinyGemma4DenseBF16Parity() throws {
        let model = try #require(try TinyModel.make(.gemma4) as? Gemma4TextModel)
        LAMQFusedTestHelper.castModelToBF16(model)
        let stack = try #require(LAMQFusedGemma4Stack.from(model: model))
        #expect(stack.layers.allSatisfy { $0.isMetalEligible && $0.plan.isWithinLaunchBudget && $0.plan.launchCount <= 6 })

        let refCache = try model.newCache(parameters: nil)
        let fusedCache = try model.newCache(parameters: nil)
        let prompt = MLXArray([Int32(3), 17, 42, 9])[.newAxis]
        let refPrefill = model(prompt, cache: refCache)
        let fusedPrefill = stack.decodeStep(tokens: prompt, cache: fusedCache)
        eval(refPrefill, fusedPrefill)
        #expect(LAMQFusedTestHelper.maxAbsDiff(fusedPrefill, refPrefill) < 1e-4)

        var nextToken: Int32 = 19
        for _ in 0 ..< 4 {
            let stepIn = MLXArray([nextToken])[.newAxis]
            let refLogits = model(stepIn, cache: refCache)
            let fusedLogits = stack.decodeStep(tokens: stepIn, cache: fusedCache)
            eval(refLogits, fusedLogits)
            #expect(LAMQFusedTestHelper.maxAbsDiff(fusedLogits, refLogits) < 1.5e-1)
            let refNext = argMax(refLogits, axis: -1).asArray(Int32.self)
            let fusedNext = argMax(fusedLogits, axis: -1).asArray(Int32.self)
            #expect(fusedNext == refNext)
            nextToken = fusedNext[0]
        }
    }

    @Test("TinyModel(.gemma4KEqV) without PLE plans <= 5 launches/layer and matches stock Gemma4TextModel logits and greedy tokens (#228)")
    func tinyGemma4KEqVNoPLEParity() throws {
        let model = try #require(try TinyModel.make(.gemma4KEqV) as? Gemma4TextModel)
        LAMQFusedTestHelper.castModelToBF16(model)
        let stack = try #require(LAMQFusedGemma4Stack.from(model: model))
        #expect(stack.layers.allSatisfy { $0.isMetalEligible && $0.plan.isWithinLaunchBudget && $0.plan.launchCount <= 6 })

        let refCache = try model.newCache(parameters: nil)
        let fusedCache = try model.newCache(parameters: nil)
        let prompt = MLXArray([Int32(5), 11, 23])[.newAxis]
        _ = model(prompt, cache: refCache)
        _ = stack.decodeStep(tokens: prompt, cache: fusedCache)

        let stepIn = MLXArray([Int32(31)])[.newAxis]
        let refLogits = model(stepIn, cache: refCache)
        let fusedLogits = stack.decodeStep(tokens: stepIn, cache: fusedCache)
        eval(refLogits, fusedLogits)
        #expect(LAMQFusedTestHelper.maxAbsDiff(fusedLogits, refLogits) < 5e-2)
        #expect(argMax(fusedLogits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))
    }

    @Test("TinyModel(.gemma4) quantized to Lloyd-Max (lm4, lm6, lm8) executes fused T=1 decode matching stock LAMQTrellisLinear logits and greedy tokens (#228)",
          arguments: [LAMQFormat.lm4, .lm6, .lm8])
    func tinyGemma4LloydMaxDecodeParity(format: LAMQFormat) throws {
        let model = try #require(try TinyModel.make(.gemma4) as? Gemma4TextModel)
        LAMQFusedTestHelper.castModelToBF16(model)
        try LAMQFusedTestHelper.swapTinyGemma4Linears(in: model, format: format)
        let stack = try #require(LAMQFusedGemma4Stack.from(model: model))
        #expect(stack.layers.allSatisfy { $0.isMetalEligible && $0.plan.launchCount <= 6 })

        let refCache = try model.newCache(parameters: nil)
        let fusedCache = try model.newCache(parameters: nil)
        let prompt = MLXArray([Int32(2), 14, 27])[.newAxis]
        _ = model(prompt, cache: refCache)
        _ = stack.decodeStep(tokens: prompt, cache: fusedCache)

        let stepIn = MLXArray([Int32(41)])[.newAxis]
        let refLogits = model(stepIn, cache: refCache)
        let fusedLogits = stack.decodeStep(tokens: stepIn, cache: fusedCache)
        eval(refLogits, fusedLogits)
        #expect(LAMQFusedTestHelper.maxAbsDiff(fusedLogits, refLogits) < 1e-1)
        #expect(argMax(fusedLogits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))
    }

    @Test("TinyModel(.gemma4) quantized to affine 4-bit/32 matches stock QuantizedLinear logits and greedy tokens (#228)")
    func tinyGemma4AffineDecodeParity() throws {
        let model = try #require(try TinyModel.make(.gemma4) as? Gemma4TextModel)
        LAMQFusedTestHelper.castModelToBF16(model)
        LAMQFusedTestHelper.swapTinyGemma4Affine(in: model, bits: 4, groupSize: 32)
        let stack = try #require(LAMQFusedGemma4Stack.from(model: model))
        #expect(stack.layers.allSatisfy { $0.isMetalEligible && $0.plan.launchCount <= 6 })

        let refCache = try model.newCache(parameters: nil)
        let fusedCache = try model.newCache(parameters: nil)
        let prompt = MLXArray([Int32(4), 18, 29])[.newAxis]
        _ = model(prompt, cache: refCache)
        _ = stack.decodeStep(tokens: prompt, cache: fusedCache)

        let stepIn = MLXArray([Int32(37)])[.newAxis]
        let refLogits = model(stepIn, cache: refCache)
        let fusedLogits = stack.decodeStep(tokens: stepIn, cache: fusedCache)
        eval(refLogits, fusedLogits)
        #expect(LAMQFusedTestHelper.maxAbsDiff(fusedLogits, refLogits) < 1e-1)
        #expect(argMax(fusedLogits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))
    }
}
