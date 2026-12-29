import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

private enum W45HYV4FlashMoETestHelpers {
    static func makeTinyConfig(
        nSharedExperts: Int = 1,
        sandwichNorm: Bool = true,
        normTopkProb: Bool = true,
        routedScalingFactor: Float = 3.998
    ) -> HYV4FlashConfiguration {
        HYV4FlashConfiguration { cfg in
            cfg.hiddenSize = 16
            cfg.intermediateSize = 24
            cfg.moeLatentSize = 8
            cfg.moeIntermediateSize = 12
            cfg.nRoutedExperts = 6
            cfg.nSharedExperts = nSharedExperts
            cfg.numExpertsPerTok = 2
            cfg.normTopkProb = normTopkProb
            cfg.routedScalingFactor = routedScalingFactor
            cfg.swigluLimit = 10.0
            cfg.sandwichNorm = sandwichNorm
            cfg.rmsNormEps = 1e-5
        }
    }

    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func switchWeight(_ layer: SwitchLinear) throws -> MLXArray {
        let params = Dictionary(uniqueKeysWithValues: layer.parameters().flattened())
        return try #require(params["weight"])
    }

    static func loopOverExpertReference(
        moe: HYV4FlashLatentMoE,
        x: MLXArray
    ) throws -> MLXArray {
        let routed = moe.router(x)
        let latent = matmul(x, moe.routedExpertDownProj.weight.T)
        let gateW = try switchWeight(moe.expertsGateProj)
        let upW = try switchWeight(moe.expertsUpProj)
        let downW = try switchWeight(moe.expertsDownProj)
        let numExperts = gateW.dim(0)
        var acc = MLXArray.zeros(latent.shape, dtype: .float32)
        for expert in 0 ..< numExperts {
            let g = matmul(latent, gateW[expert].T)
            let u = matmul(latent, upW[expert].T)
            let activated = HYV4FlashActivation.clampedSwiGLU(gate: g, up: u, limit: moe.swigluLimit)
            let expertLatent = matmul(activated, downW[expert].T).asType(.float32)
            let mask = (routed.indices .== Int32(expert)).asType(.float32)
            let expertWeight = (mask * routed.weights).sum(axis: -1, keepDims: true)
            acc = acc + expertLatent * expertWeight
        }
        var out = matmul(acc.asType(x.dtype), moe.routedExpertUpProj.weight.T)
        if let shared = moe.sharedExperts {
            out = out + shared(x)
        }
        if let norm = moe.combineOutputNorm {
            out = norm(out)
        }
        return out
    }

    static func scalarSigmoid(_ value: Float) -> Float {
        1.0 / (1.0 + exp(-value))
    }

    static func scalarSiLU(_ value: Float) -> Float {
        value * scalarSigmoid(value)
    }
}

@Suite("W45HYV4FlashLatentMoETests", .serialized)
struct W45HYV4FlashLatentMoETests {
    @Test("Clamped SwiGLU with limit 10.0 prevents float16 and bfloat16 overflow on 1e3 activations while preserving in-range math")
    func clampedSwiGLUPreventsOverflowAndPreservesDType() {
        let gateValues: [Float] = [1000.0, -1000.0, 5.0, 2.0]
        let upValues: [Float] = [1000.0, 1000.0, -1000.0, 3.0]
        let expected: [Float] = [
            W45HYV4FlashMoETestHelpers.scalarSiLU(10.0) * 10.0,
            0.0,
            W45HYV4FlashMoETestHelpers.scalarSiLU(5.0) * -10.0,
            W45HYV4FlashMoETestHelpers.scalarSiLU(2.0) * 3.0,
        ]
        for dtype in [DType.float32, DType.float16, DType.bfloat16] {
            let gate = MLXArray(gateValues).asType(dtype)
            let up = MLXArray(upValues).asType(dtype)
            let out = HYV4FlashActivation.clampedSwiGLU(gate: gate, up: up, limit: 10.0)
            let finite = isFinite(out).all()
            eval(out, finite)
            #expect(out.dtype == dtype)
            #expect(finite.item(Bool.self))
            let actual = out.asType(.float32).asArray(Float.self)
            let tol: Float = dtype == .float32 ? 1e-4 : 1.0
            for (lhs, rhs) in zip(actual, expected) {
                #expect(abs(lhs - rhs) <= tol)
            }
        }
        let unclamped = HYV4FlashActivation.clampedSwiGLU(
            gate: MLXArray([Float(12.0)]),
            up: MLXArray([Float(15.0)]),
            limit: 0.0
        )
        eval(unclamped)
        let unclampedExpected = W45HYV4FlashMoETestHelpers.scalarSiLU(12.0) * 15.0
        #expect(abs(unclamped[0].item(Float.self) - unclampedExpected) < 1e-4)
    }

    @Test("Dense MLP applies clamped SwiGLU and optional post_fc2_norm when sandwichNorm is enabled")
    func denseMLPAppliesOptionalPostFC2Norm() throws {
        try withRandomState(MLXRandom.RandomState(seed: 4501)) {
            let normConfig = W45HYV4FlashMoETestHelpers.makeTinyConfig(sandwichNorm: true)
            let denseWithNorm = HYV4FlashDenseMLP(config: normConfig)
            let normParam = try #require(denseWithNorm.postFC2Norm)
            try denseWithNorm.update(
                parameters: ModuleParameters.unflattened([
                    ("post_fc2_norm.weight", MLXRandom.uniform(low: 0.5, high: 1.5, [normConfig.hiddenSize], dtype: .float32)),
                ]),
                verify: [.noUnusedKeys]
            )
            let x = MLXRandom.normal([2, 3, normConfig.hiddenSize], dtype: .float32)
            let out = denseWithNorm(x)
            let rawDown = denseWithNorm.downProj(
                HYV4FlashActivation.clampedSwiGLU(
                    gate: denseWithNorm.gateProj(x),
                    up: denseWithNorm.upProj(x),
                    limit: normConfig.swigluLimit
                )
            )
            let expected = normParam(rawDown)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(out, expected) < 1e-5)

            let plainConfig = W45HYV4FlashMoETestHelpers.makeTinyConfig(sandwichNorm: false)
            let densePlain = HYV4FlashDenseMLP(config: plainConfig)
            #expect(densePlain.postFC2Norm == nil)
            let plainKeys = Set(densePlain.parameters().flattened().map(\.0))
            #expect(!plainKeys.contains("post_fc2_norm.weight"))
            let plainOut = densePlain(x)
            let plainRef = densePlain.downProj(
                HYV4FlashActivation.clampedSwiGLU(
                    gate: densePlain.gateProj(x),
                    up: densePlain.upProj(x),
                    limit: plainConfig.swigluLimit
                )
            )
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(plainOut, plainRef) < 1e-5)
        }
    }

    @Test("Sigmoid router uses e_score_correction_bias for top-k selection while weighting with unbiased sigmoid scores")
    func sigmoidRouterBiasSelectionAndUnbiasedWeights() throws {
        let scaling: Float = 3.998
        let router = HYV4FlashRouter(
            hiddenSize: 4,
            nRoutedExperts: 4,
            numExpertsPerTok: 2,
            normTopkProb: true,
            routedScalingFactor: scaling
        )
        let eye = MLXArray.eye(4, dtype: .float32)
        let bias = MLXArray([Float(0.0), Float(0.0), Float(2.0), Float(3.0)])
        try router.update(
            parameters: ModuleParameters.unflattened([
                ("gate.weight", eye),
                ("e_score_correction_bias", bias),
            ]),
            verify: [.noUnusedKeys]
        )
        let logits: [Float] = [2.0, 1.5, -1.0, -2.0]
        let x = MLXArray(logits).reshaped(1, 1, 4)
        let routed = router(x)
        eval(routed.indices, routed.weights)
        let indices = routed.indices.reshaped(-1).asArray(Int32.self)
        let weights = routed.weights.reshaped(-1).asArray(Float.self)
        #expect(indices == [3, 2])
        let s3 = W45HYV4FlashMoETestHelpers.scalarSigmoid(-2.0)
        let s2 = W45HYV4FlashMoETestHelpers.scalarSigmoid(-1.0)
        let denom = max(s3 + s2, Float(1e-12))
        #expect(abs(weights[0] - (s3 / denom) * scaling) < 1e-5)
        #expect(abs(weights[1] - (s2 / denom) * scaling) < 1e-5)
        #expect(abs((weights[0] + weights[1]) - scaling) < 1e-5)

        let unnormalized = HYV4FlashRouter(
            hiddenSize: 4,
            nRoutedExperts: 4,
            numExpertsPerTok: 2,
            normTopkProb: false,
            routedScalingFactor: 2.5
        )
        try unnormalized.update(
            parameters: ModuleParameters.unflattened([
                ("gate.weight", eye),
                ("e_score_correction_bias", MLXArray([Float.nan, Float.infinity, Float(2.0), Float(3.0)])),
            ]),
            verify: [.noUnusedKeys]
        )
        let rawRouted = unnormalized(x)
        eval(rawRouted.indices, rawRouted.weights)
        #expect(rawRouted.indices.reshaped(-1).asArray(Int32.self) == [3, 2])
        let rawWeights = rawRouted.weights.reshaped(-1).asArray(Float.self)
        #expect(abs(rawWeights[0] - s3 * 2.5) < 1e-5)
        #expect(abs(rawWeights[1] - s2 * 2.5) < 1e-5)

        let empty = router(MLXArray.zeros([1, 0, 4], dtype: .float32))
        #expect(empty.indices.shape == [1, 0, 2])
        #expect(empty.weights.shape == [1, 0, 2])
    }

    @Test("Batched SwitchLinear LatentMoE matches loop-over-expert reference within 1e-4 for unsorted and sorted batches (#228)")
    func batchedLatentMoEMatchesLoopReferenceUnsortedAndSorted() throws {
        try withRandomState(MLXRandom.RandomState(seed: 4505)) {
            let cfg = W45HYV4FlashMoETestHelpers.makeTinyConfig(
                nSharedExperts: 1,
                sandwichNorm: true,
                normTopkProb: true,
                routedScalingFactor: 3.998
            )
            let moe = HYV4FlashLatentMoE(config: cfg)
            try moe.update(
                parameters: ModuleParameters.unflattened([
                    ("router.e_score_correction_bias", MLXRandom.uniform(low: -0.5, high: 0.5, [cfg.nRoutedExperts], dtype: .float32)),
                    ("combine_output_norm.weight", MLXRandom.uniform(low: 0.7, high: 1.3, [cfg.hiddenSize], dtype: .float32)),
                ]),
                verify: [.noUnusedKeys]
            )
            eval(moe)

            let smallX = MLXRandom.normal([2, 4, cfg.hiddenSize], dtype: .float32)
            let smallOut = moe(smallX)
            let smallRef = try W45HYV4FlashMoETestHelpers.loopOverExpertReference(moe: moe, x: smallX)
            #expect(smallOut.shape == smallX.shape)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(smallOut, smallRef) < 1e-4)

            let largeX = MLXRandom.normal([4, 20, cfg.hiddenSize], dtype: .float32)
            let largeOut = moe(largeX)
            let largeRef = try W45HYV4FlashMoETestHelpers.loopOverExpertReference(moe: moe, x: largeX)
            #expect(largeOut.shape == largeX.shape)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(largeOut, largeRef) < 1e-4)

            let noSharedCfg = W45HYV4FlashMoETestHelpers.makeTinyConfig(
                nSharedExperts: 0,
                sandwichNorm: false,
                normTopkProb: true,
                routedScalingFactor: 1.0
            )
            let bareMoE = HYV4FlashLatentMoE(config: noSharedCfg)
            #expect(bareMoE.sharedExperts == nil)
            #expect(bareMoE.combineOutputNorm == nil)
            let bareOut = bareMoE(smallX)
            let bareRef = try W45HYV4FlashMoETestHelpers.loopOverExpertReference(moe: bareMoE, x: smallX)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(bareOut, bareRef) < 1e-4)

            let emptyX = MLXArray.zeros([1, 0, cfg.hiddenSize], dtype: .float32)
            #expect(moe(emptyX).shape == [1, 0, cfg.hiddenSize])
        }
    }
}

extension W45HYV4FlashLatentMoETests {
    @Test("splitStackedExpertWeights splits dense bare gate_up_proj and maps down_proj cleanly into HYV4FlashLatentMoE")
    func splitStackedExpertWeightsDenseAndLoadsIntoMoE() throws {
        try withRandomState(MLXRandom.RandomState(seed: 4509)) {
            let cfg = W45HYV4FlashMoETestHelpers.makeTinyConfig()
            let experts = cfg.nRoutedExperts
            let inter = cfg.moeIntermediateSize
            let latent = cfg.moeLatentSize
            let stackedGateUp = MLXRandom.normal([experts, 2 * inter, latent], dtype: .float32)
            let stackedDown = MLXRandom.normal([experts, latent, inter], dtype: .float32)
            let unrelated = MLXRandom.normal([latent, cfg.hiddenSize], dtype: .float32)
            let prefix = "model.layers.1.mlp"
            let split = HYV4FlashLatentMoE.splitStackedExpertWeights(
                [
                    "\(prefix).experts.gate_up_proj": stackedGateUp,
                    "\(prefix).experts.down_proj": stackedDown,
                    "\(prefix).routed_expert_down_proj.weight": unrelated,
                ],
                prefix: "\(prefix)."
            )
            #expect(split["\(prefix).experts.gate_up_proj"] == nil)
            #expect(split["\(prefix).experts.down_proj"] == nil)
            let gateW = try #require(split["\(prefix).experts_gate_proj.weight"])
            let upW = try #require(split["\(prefix).experts_up_proj.weight"])
            let downW = try #require(split["\(prefix).experts_down_proj.weight"])
            let keptDownProj = try #require(split["\(prefix).routed_expert_down_proj.weight"])
            #expect(gateW.shape == [experts, inter, latent])
            #expect(upW.shape == [experts, inter, latent])
            #expect(downW.shape == [experts, latent, inter])
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(gateW, stackedGateUp[0..., ..<inter, 0...]) == 0)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(upW, stackedGateUp[0..., inter..., 0...]) == 0)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(downW, stackedDown) == 0)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(keptDownProj, unrelated) == 0)

            let localSplit = HYV4FlashLatentMoE.splitStackedExpertWeights(
                [
                    "experts.gate_up_proj": stackedGateUp,
                    "experts.down_proj": stackedDown,
                ],
                prefix: ""
            )
            let moe = HYV4FlashLatentMoE(config: cfg)
            try moe.update(parameters: ModuleParameters.unflattened(localSplit), verify: [.noUnusedKeys])
            let loadedGate = try W45HYV4FlashMoETestHelpers.switchWeight(moe.expertsGateProj)
            let loadedUp = try W45HYV4FlashMoETestHelpers.switchWeight(moe.expertsUpProj)
            let loadedDown = try W45HYV4FlashMoETestHelpers.switchWeight(moe.expertsDownProj)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(loadedGate, stackedGateUp[0..., ..<inter, 0...]) == 0)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(loadedUp, stackedGateUp[0..., inter..., 0...]) == 0)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(loadedDown, stackedDown) == 0)
        }
    }

    @Test("splitStackedExpertWeights preserves quantized weight, scales, biases, bias, and global_scale tensors (DJ-1)")
    func splitStackedExpertWeightsQuantizedTensors() throws {
        try withRandomState(MLXRandom.RandomState(seed: 4511)) {
            let (experts, inter, latent) = (4, 8, 64)
            let (guW, guS, guB) = MLX.quantized(MLXRandom.normal([experts, 2 * inter, latent], dtype: .float32), groupSize: 32, bits: 4)
            let (dnW, dnS, dnB) = MLX.quantized(MLXRandom.normal([experts, latent, 32], dtype: .float32), groupSize: 32, bits: 4)
            let guBias = MLXRandom.normal([experts, 2 * inter], dtype: .float32)
            let guGS = MLXRandom.uniform(low: 0.5, high: 2.0, [experts], dtype: .float32)
            let dnGS = MLXRandom.uniform(low: 0.5, high: 2.0, [experts], dtype: .float32)
            let prefix = "model.layers.3.mlp"
            var raw: [String: MLXArray] = [
                "\(prefix).experts.gate_up_proj.weight": guW,
                "\(prefix).experts.gate_up_proj.scales": guS,
                "\(prefix).experts.gate_up_proj.bias": guBias,
                "\(prefix).experts.gate_up_proj.global_scale": guGS,
                "\(prefix).experts.down_proj.weight": dnW,
                "\(prefix).experts.down_proj.scales": dnS,
                "\(prefix).experts.down_proj.global_scale": dnGS,
            ]
            if let guB { raw["\(prefix).experts.gate_up_proj.biases"] = guB }
            if let dnB { raw["\(prefix).experts.down_proj.biases"] = dnB }

            let split = HYV4FlashLatentMoE.splitStackedExpertWeights(raw, prefix: prefix)
            for part in ["weight", "scales", "biases", "bias", "global_scale"] {
                #expect(split["\(prefix).experts.gate_up_proj.\(part)"] == nil)
                #expect(split["\(prefix).experts.down_proj.\(part)"] == nil)
            }

            let (gateW, upW) = (try #require(split["\(prefix).experts_gate_proj.weight"]), try #require(split["\(prefix).experts_up_proj.weight"]))
            let (gateS, upS) = (try #require(split["\(prefix).experts_gate_proj.scales"]), try #require(split["\(prefix).experts_up_proj.scales"]))
            let (gateB, upB) = (try #require(split["\(prefix).experts_gate_proj.biases"]), try #require(split["\(prefix).experts_up_proj.biases"]))
            let (gateBias, upBias) = (try #require(split["\(prefix).experts_gate_proj.bias"]), try #require(split["\(prefix).experts_up_proj.bias"]))
            let (gateGS, upGS) = (try #require(split["\(prefix).experts_gate_proj.global_scale"]), try #require(split["\(prefix).experts_up_proj.global_scale"]))
            let (downW, downS) = (try #require(split["\(prefix).experts_down_proj.weight"]), try #require(split["\(prefix).experts_down_proj.scales"]))
            let (downB, downGS) = (try #require(split["\(prefix).experts_down_proj.biases"]), try #require(split["\(prefix).experts_down_proj.global_scale"]))

            #expect(gateW.dtype == .uint32 && upW.dtype == .uint32 && downW.dtype == .uint32)
            #expect(gateW.shape == [experts, inter, guW.dim(-1)] && upW.shape == [experts, inter, guW.dim(-1)])
            #expect(gateS.shape == [experts, inter, guS.dim(-1)] && upS.shape == [experts, inter, guS.dim(-1)])
            #expect(gateB.shape == [experts, inter, guS.dim(-1)] && upB.shape == [experts, inter, guS.dim(-1)])
            #expect(gateBias.shape == [experts, inter] && upBias.shape == [experts, inter])
            #expect(gateGS.shape == [experts] && upGS.shape == [experts] && downGS.shape == [experts])
            #expect(downW.shape == dnW.shape && downS.shape == dnS.shape && downB.shape == dnS.shape)
            let packedMatch = (gateW .== guW[0..., ..<inter, 0...]).all()
            let upPackedMatch = (upW .== guW[0..., inter..., 0...]).all()
            let downPackedMatch = (downW .== dnW).all()
            eval(packedMatch, upPackedMatch, downPackedMatch)
            #expect(packedMatch.item(Bool.self) && upPackedMatch.item(Bool.self) && downPackedMatch.item(Bool.self))
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(gateS, guS[0..., ..<inter, 0...]) == 0)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(upS, guS[0..., inter..., 0...]) == 0)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(gateBias, guBias[0..., ..<inter]) == 0)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(upBias, guBias[0..., inter...]) == 0)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(gateGS, guGS) == 0 && W45HYV4FlashMoETestHelpers.maxAbsDiff(upGS, guGS) == 0)
            #expect(W45HYV4FlashMoETestHelpers.maxAbsDiff(downGS, dnGS) == 0)
        }
    }
}
