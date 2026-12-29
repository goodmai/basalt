import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W47SAECognitiveSteeringTests", .serialized)
struct W47SAECognitiveSteeringTests {
    @Test("Exact bit-identity parity when alpha is zero or deltaZ is zero across ReLU, TopK, SSAE, and dtypes")
    func exactBitIdentityParityOnZeroIntervention() throws {
        let baseH = MLXRandom.normal([2, 4, 16], dtype: .float32, key: MLXRandom.key(11))
        let baseC = MLXRandom.normal([2, 4, 8], dtype: .float32, key: MLXRandom.key(12))
        let profile = SAEStrategyProfile(
            strategyID: "verify",
            interventions: [
                SAEFeatureIntervention(featureIndex: 1, weight: 1.5),
                SAEFeatureIntervention(featureIndex: 6, weight: -0.75),
            ]
        )
        let zeroDelta = MLXArray.zeros([2, 4, 24], dtype: .float32)
        for dtype in [DType.float32, .bfloat16, .float16] {
            let h = baseH.asType(dtype)
            let c = baseC.asType(dtype)
            for sparsity in [SAECognitiveSparsity.relu, .topK(4)] {
                let cfg = try SAECognitiveConfig(hiddenDim: 16, latentDim: 24, sparsity: sparsity, maxDeltaNorm: 2.0)
                let sae = try CognitiveStrategySAE(config: cfg, seed: 101, strategies: [profile])
                let outZeroAlpha = try sae.steer(hidden: h, strategyID: "verify", alpha: 0.0)
                let outZeroDelta = try sae.steer(hidden: h, deltaZ: zeroDelta, alpha: 3.0)
                let outEmpty = try sae.steer(hidden: h, interventions: [], alpha: 3.0)
                eval(outZeroAlpha, outZeroDelta, outEmpty)
                #expect(outZeroAlpha.dtype == dtype && outZeroDelta.dtype == dtype && outEmpty.dtype == dtype)
                #expect(abs(outZeroAlpha.asType(.float32) - h.asType(.float32)).max().item(Float.self) == 0.0)
                #expect(abs(outZeroDelta.asType(.float32) - h.asType(.float32)).max().item(Float.self) == 0.0)
                #expect(abs(outEmpty.asType(.float32) - h.asType(.float32)).max().item(Float.self) == 0.0)
            }
            let ssaeCfg = try StepwiseContextSSAEConfig(hiddenDim: 16, latentDim: 24, contextDim: 8, kMin: 2, kMax: 8, maxDeltaNorm: 2.0)
            let ssae = try StepwiseContextSSAE(config: ssaeCfg, seed: 102, strategies: [profile])
            let zeroAlphaOut = try ssae.steer(hidden: h, context: c, strategyID: "verify", alpha: 0.0)
            let zeroDeltaOut = try ssae.steer(hidden: h, context: c, deltaZ: zeroDelta, alpha: 2.0)
            eval(zeroAlphaOut.steered, zeroDeltaOut.steered, zeroAlphaOut.appliedMask, zeroDeltaOut.appliedMask)
            #expect(zeroAlphaOut.steered.dtype == dtype && zeroDeltaOut.steered.dtype == dtype)
            #expect(abs(zeroAlphaOut.steered.asType(.float32) - h.asType(.float32)).max().item(Float.self) == 0.0)
            #expect(abs(zeroDeltaOut.steered.asType(.float32) - h.asType(.float32)).max().item(Float.self) == 0.0)
            #expect(!MLX.any(zeroAlphaOut.appliedMask).item(Bool.self))
            #expect(!MLX.any(zeroDeltaOut.appliedMask).item(Bool.self))
        }
    }

    @Test("Residual-preserving SAE steering matches decode(z + deltaZ) - decode(z) and stock MLX graph")
    func residualPreservingExactDeltaParity() throws {
        let cfg = try SAECognitiveConfig(hiddenDim: 12, latentDim: 20, sparsity: .relu, maxDeltaNorm: 50.0)
        let wEnc = MLXRandom.normal([20, 12], dtype: .float32, key: MLXRandom.key(21)) * 0.3
        let bEnc = MLXRandom.normal([20], dtype: .float32, key: MLXRandom.key(22)) * 0.1
        let wDec = MLXRandom.normal([12, 20], dtype: .float32, key: MLXRandom.key(23)) * 0.25
        let bDec = MLXRandom.normal([12], dtype: .float32, key: MLXRandom.key(24)) * 0.4
        let profile = SAEStrategyProfile(
            strategyID: "decompose",
            interventions: [
                SAEFeatureIntervention(featureIndex: 3, weight: 0.9),
                SAEFeatureIntervention(featureIndex: 11, weight: -0.6),
            ]
        )
        let sae = try CognitiveStrategySAE(config: cfg, wEnc: wEnc, bEnc: bEnc, wDec: wDec, bDec: bDec, strategies: [profile])
        let h = MLXRandom.normal([2, 3, 12], dtype: .float32, key: MLXRandom.key(25))
        let alpha: Float = 1.5
        let (z, recon) = try sae(h)
        let refZ = relu(matmul(h - bDec, wEnc.T) + bEnc)
        let refRecon = matmul(refZ, wDec.T) + bDec
        var deltaVec = [Float](repeating: 0, count: 20)
        deltaVec[3] = 0.9 * alpha
        deltaVec[11] = -0.6 * alpha
        let expectedSteered = h + (try sae.decode(z + MLXArray(deltaVec, [20])) - recon)
        let actualSteered = try sae.steer(hidden: h, strategyID: "decompose", alpha: alpha)
        eval(z, refZ, recon, refRecon, expectedSteered, actualSteered)
        #expect(abs(z - refZ).max().item(Float.self) < 1e-5)
        #expect(abs(recon - refRecon).max().item(Float.self) < 1e-5)
        #expect(abs(recon - h).max().item(Float.self) > 1e-2)
        #expect(abs(actualSteered - expectedSteered).max().item(Float.self) < 1e-5)
    }

    @Test("TopK sparsity guarantees activeFeatures <= k on every token including equal ties and all-negative inputs")
    func topKSparsityExactCountPerToken() throws {
        let h = MLXRandom.normal([3, 6, 12], dtype: .float32, key: MLXRandom.key(31))
        for k in [1, 3, 5] {
            let cfg = try SAECognitiveConfig(hiddenDim: 12, latentDim: 16, sparsity: .topK(k), maxDeltaNorm: 1.0)
            let sae = try CognitiveStrategySAE(config: cfg, seed: UInt64(300 + k))
            let z = try sae.encode(h)
            let counts = sum((z .> Float(0)).asType(.int32), axis: -1)
            eval(z, counts)
            #expect(MLX.all(z .>= Float(0)).item(Bool.self))
            for active in counts.asArray(Int32.self) {
                #expect(active <= Int32(k))
            }
            let tiedSae = try CognitiveStrategySAE(
                config: cfg,
                wEnc: MLXArray.zeros([16, 12], dtype: .float32),
                bEnc: MLXArray.ones([16], dtype: .float32),
                wDec: MLXArray.ones([12, 16], dtype: .float32) * 0.1,
                bDec: MLXArray.zeros([12], dtype: .float32)
            )
            let tiedCounts = sum((try tiedSae.encode(h) .> Float(0)).asType(.int32), axis: -1)
            eval(tiedCounts)
            for active in tiedCounts.asArray(Int32.self) {
                #expect(active == Int32(k))
            }
            let negSae = try CognitiveStrategySAE(
                config: cfg,
                wEnc: MLXArray.zeros([16, 12], dtype: .float32),
                bEnc: MLXArray.ones([16], dtype: .float32) * (-2.0),
                wDec: MLXArray.ones([12, 16], dtype: .float32) * 0.1,
                bDec: MLXArray.zeros([12], dtype: .float32)
            )
            let negCounts = sum((try negSae.encode(h) .> Float(0)).asType(.int32), axis: -1)
            eval(negCounts)
            for active in negCounts.asArray(Int32.self) {
                #expect(active == 0)
            }
        }
    }

    @Test("Norm-clamped intervention preserves L2 delta norm <= maxDeltaNorm across FP32, BF16, and FP16")
    func normClampedSteeringAcrossDTypes() throws {
        let profile = SAEStrategyProfile(
            strategyID: "chain_of_thought",
            interventions: [
                SAEFeatureIntervention(featureIndex: 0, weight: 5.0),
                SAEFeatureIntervention(featureIndex: 4, weight: -4.0),
                SAEFeatureIntervention(featureIndex: 9, weight: 6.0),
            ]
        )
        let sae = try CognitiveStrategySAE(
            config: try SAECognitiveConfig(hiddenDim: 32, latentDim: 48, sparsity: .topK(8), maxDeltaNorm: 0.5),
            seed: 41, strategies: [profile]
        )
        let ssae = try StepwiseContextSSAE(
            config: try StepwiseContextSSAEConfig(hiddenDim: 32, latentDim: 48, contextDim: 16, kMin: 2, kMax: 12, maxDeltaNorm: 0.5),
            seed: 42, strategies: [profile]
        )
        let baseH = MLXRandom.normal([2, 4, 32], dtype: .float32, key: MLXRandom.key(43))
        let largeH = baseH * 10.0
        let baseC = MLXRandom.normal([2, 4, 16], dtype: .float32, key: MLXRandom.key(44))
        for dtype in [DType.float32, .bfloat16, .float16] {
            for limit in [Float(0.5), Float(0.15)] {
                let h = baseH.asType(dtype)
                let hBig = largeH.asType(dtype)
                let c = baseC.asType(dtype)
                let steeredSAE = try sae.steer(hidden: h, strategyID: "chain_of_thought", alpha: 40.0, maxDeltaNorm: limit)
                let steeredBig = try sae.steer(hidden: hBig, strategyID: "chain_of_thought", alpha: 40.0, maxDeltaNorm: limit)
                let steeredSSAE = try ssae.steer(hidden: h, context: c, strategyID: "chain_of_thought", alpha: 40.0, maxDeltaNorm: limit).steered
                eval(steeredSAE, steeredBig, steeredSSAE)
                #expect(steeredSAE.dtype == dtype && steeredBig.dtype == dtype && steeredSSAE.dtype == dtype)
                assertNormBounded(steered: steeredSAE, baseline: h, maxDeltaNorm: limit, requireNonZero: limit >= 0.5)
                assertNormBounded(steered: steeredBig, baseline: hBig, maxDeltaNorm: limit, requireNonZero: false)
                assertNormBounded(steered: steeredSSAE, baseline: h, maxDeltaNorm: limit, requireNonZero: limit >= 0.5)
            }
        }
    }
}

extension W47SAECognitiveSteeringTests {
    @Test("StepwiseContextSSAE adapts dynamic k(t) cleanly across low- vs high-entropy contexts and stays finite")
    func stepwiseContextSSAEEntropyAdaptationAndBounds() throws {
        let cfg = try StepwiseContextSSAEConfig(hiddenDim: 12, latentDim: 24, contextDim: 16, kMin: 2, kMax: 10, maxDeltaNorm: 1.0)
        let ssae = try StepwiseContextSSAE(
            config: cfg,
            seed: 51,
            strategies: [
                SAEStrategyProfile(
                    strategyID: "explore",
                    interventions: [
                        SAEFeatureIntervention(featureIndex: 2, weight: 1.2),
                        SAEFeatureIntervention(featureIndex: 7, weight: 0.8),
                    ]
                )
            ]
        )
        let lowOneHot: [Float] = [10.0] + Array(repeating: 0.0, count: 15)
        let lowPeaked: [Float] = [0.97] + Array(repeating: 0.002, count: 15)
        let highUniform: [Float] = Array(repeating: 1.0, count: 16)
        let highAlternating: [Float] = (0 ..< 16).map { $0 % 2 == 0 ? Float(1.0) : Float(-1.0) }
        let context = MLXArray(lowOneHot + lowPeaked + highUniform + highAlternating, [2, 2, 16])
        let h = MLXRandom.normal([2, 2, 12], dtype: .float32, key: MLXRandom.key(52)) + 2.0
        let output = try ssae.steer(hidden: h, context: context, strategyID: "explore", alpha: 1.0)
        let activeCounts = sum((output.latents .> Float(0)).asType(.int32), axis: -1, keepDims: true)
        eval(output.steered, output.latents, output.gates, output.activeK, activeCounts)
        #expect(MLX.all(MLX.isFinite(output.steered)).item(Bool.self))
        #expect(MLX.all(MLX.isFinite(output.latents)).item(Bool.self))
        #expect(MLX.all(output.gates .> Float(0)).item(Bool.self))
        #expect(MLX.all(output.gates .< Float(1)).item(Bool.self))
        let ks = output.activeK.reshaped([4]).asArray(Int32.self)
        let counts = activeCounts.reshaped([4]).asArray(Int32.self)
        for index in 0 ..< 4 {
            #expect(ks[index] >= Int32(cfg.kMin) && ks[index] <= Int32(cfg.kMax))
            #expect(counts[index] <= ks[index])
        }
        #expect(ks[0] == Int32(cfg.kMin) && ks[1] <= 4 && ks[2] == Int32(cfg.kMax) && ks[3] == Int32(cfg.kMax))
        #expect(ks[0] < ks[2] && ks[1] < ks[3])
        #expect(abs(output.gates[0, 0, 0...] - output.gates[1, 0, 0...]).max().item(Float.self) > 1e-3)
    }

    @Test("StepwiseContextSSAE handles zero, extreme-magnitude, scalar, and learned-controller contexts")
    func stepwiseContextSSAEEdgeContextsAndLearnedShift() throws {
        let cfg = try StepwiseContextSSAEConfig(hiddenDim: 8, latentDim: 16, contextDim: 8, kMin: 2, kMax: 10, maxDeltaNorm: 1.0)
        let ssae = try StepwiseContextSSAE(config: cfg, seed: 55)
        let kZero = try ssae.dynamicSparsityK(for: MLXArray.zeros([1, 2, 8], dtype: .float32))
        let kExtreme = try ssae.dynamicSparsityK(for: MLXArray.ones([1, 2, 8], dtype: .float32) * Float(1e30))
        eval(kZero, kExtreme)
        #expect(kZero.asArray(Int32.self) == [2, 2])
        #expect(kExtreme.asArray(Int32.self) == [10, 10])
        ssae.update(parameters: ModuleParameters.unflattened(["b_k": MLXArray([Float(4.0)])]))
        let kShifted = try ssae.dynamicSparsityK(for: MLXArray([Float(10), 0, 0, 0, 0, 0, 0, 0], [1, 8]))
        eval(kShifted)
        #expect(kShifted.asArray(Int32.self) == [10])
        let scalarSSAE = try StepwiseContextSSAE(
            config: try StepwiseContextSSAEConfig(hiddenDim: 8, latentDim: 12, contextDim: 1, kMin: 1, kMax: 6, maxDeltaNorm: 1.0),
            seed: 53
        )
        let scalarK = try scalarSSAE.dynamicSparsityK(for: MLXArray([Float(-5.0), 5.0], [2, 1]))
        eval(scalarK)
        for kVal in scalarK.asArray(Int32.self) {
            #expect(kVal >= 1 && kVal <= 6)
        }
    }

    @Test("Non-finite inputs, contexts, deltas, and corrupted weights fail closed to exact passthrough")
    func nonFiniteFailClosedPassthrough() throws {
        let profile = SAEStrategyProfile(strategyID: "verify", interventions: [SAEFeatureIntervention(featureIndex: 2, weight: 1.0)])
        let saeCfg = try SAECognitiveConfig(hiddenDim: 8, latentDim: 12, sparsity: .topK(4), maxDeltaNorm: 1.0)
        let sae = try CognitiveStrategySAE(config: saeCfg, seed: 61, strategies: [profile])
        let h = MLXRandom.normal([1, 2, 8], dtype: .float32, key: MLXRandom.key(62))
        for badAlpha in [Float.nan, Float.infinity, -Float.infinity] {
            let out = try sae.steer(hidden: h, strategyID: "verify", alpha: badAlpha)
            eval(out)
            #expect(abs(out - h).max().item(Float.self) == 0.0)
        }
        var mixedDelta = [Float](repeating: 0, count: 24)
        mixedDelta[2] = 1.0
        mixedDelta[12 + 2] = .nan
        let mixedOut = try sae.steer(hidden: h, deltaZ: MLXArray(mixedDelta, [1, 2, 12]), alpha: 1.0)
        eval(mixedOut)
        #expect(MLX.all(MLX.isFinite(mixedOut)).item(Bool.self))
        #expect(abs(mixedOut[0, 1, 0...] - h[0, 1, 0...]).max().item(Float.self) == 0.0)
        #expect(abs(mixedOut[0, 0, 0...] - h[0, 0, 0...]).max().item(Float.self) > 1e-4)
        let ssaeCfg = try StepwiseContextSSAEConfig(hiddenDim: 8, latentDim: 12, contextDim: 4, kMin: 2, kMax: 6, maxDeltaNorm: 1.0)
        let ssae = try StepwiseContextSSAE(config: ssaeCfg, seed: 63, strategies: [profile])
        let badCtx = MLXArray([Float(1), 1, 1, 1, .nan, 0, .infinity, 1], [1, 2, 4])
        let ssaeOut = try ssae.steer(hidden: h, context: badCtx, strategyID: "verify", alpha: 1.0)
        eval(ssaeOut.steered, ssaeOut.latents, ssaeOut.gates, ssaeOut.activeK, ssaeOut.appliedMask)
        #expect(MLX.all(MLX.isFinite(ssaeOut.steered)).item(Bool.self))
        #expect(MLX.all(MLX.isFinite(ssaeOut.latents)).item(Bool.self))
        #expect(MLX.all(MLX.isFinite(ssaeOut.gates)).item(Bool.self))
        #expect(abs(ssaeOut.steered[0, 1, 0...] - h[0, 1, 0...]).max().item(Float.self) == 0.0)
        #expect(ssaeOut.activeK[0, 1, 0].item(Int32.self) == Int32(ssaeCfg.kMin))
        #expect(!ssaeOut.appliedMask[0, 1, 0].item(Bool.self) && ssaeOut.appliedMask[0, 0, 0].item(Bool.self))
        let corrupted = try CognitiveStrategySAE(config: saeCfg, seed: 64, strategies: [profile])
        corrupted.update(parameters: ModuleParameters.unflattened([
            "W_dec": MLXArray(Array(repeating: Float.nan, count: 8 * 12), [8, 12])
        ]))
        let passthrough = try corrupted.steer(hidden: h, strategyID: "verify", alpha: 1.0)
        eval(passthrough)
        #expect(MLX.all(MLX.isFinite(passthrough)).item(Bool.self))
        #expect(abs(passthrough - h).max().item(Float.self) == 0.0)
    }
}

extension W47SAECognitiveSteeringTests {
    @Test("Parameter isolation prevents DJ-17 aliasing and boundary validation rejects invalid configs and shapes")
    func parameterIsolationAndBoundaryValidation() throws {
        let cfg = try SAECognitiveConfig(hiddenDim: 6, latentDim: 6, sparsity: .topK(2), maxDeltaNorm: 1.0)
        let sharedMat = MLXRandom.normal([6, 6], dtype: .float32, key: MLXRandom.key(71))
        let sharedVec = MLXRandom.normal([6], dtype: .float32, key: MLXRandom.key(72))
        let sae = try CognitiveStrategySAE(config: cfg, wEnc: sharedMat, bEnc: sharedVec, wDec: sharedMat, bDec: sharedVec)
        let beforeDec = sae.wDec.asArray(Float.self)
        sae.update(parameters: ModuleParameters.unflattened([
            "W_enc": MLXArray.zeros([6, 6], dtype: .float32),
            "b_enc": MLXArray.zeros([6], dtype: .float32),
        ]))
        eval(sae)
        #expect(sae.wDec.asArray(Float.self) == beforeDec)
        let encodedCfg = try JSONEncoder().encode(cfg)
        #expect(try JSONDecoder().decode(SAECognitiveConfig.self, from: encodedCfg) == cfg)
        #expect(throws: BasaltError.self) { _ = try SAECognitiveConfig(hiddenDim: 0, latentDim: 4) }
        #expect(throws: BasaltError.self) { _ = try SAECognitiveConfig(hiddenDim: 4, latentDim: 4, sparsity: .topK(0)) }
        #expect(throws: BasaltError.self) { _ = try SAECognitiveConfig(hiddenDim: 4, latentDim: 4, sparsity: .topK(5)) }
        #expect(throws: BasaltError.self) { _ = try SAECognitiveConfig(hiddenDim: 4, latentDim: 4, maxDeltaNorm: -0.1) }
        #expect(throws: BasaltError.self) {
            _ = try StepwiseContextSSAEConfig(hiddenDim: 4, latentDim: 8, contextDim: 4, kMin: 5, kMax: 3)
        }
        #expect(throws: BasaltError.self) {
            _ = try StepwiseContextSSAEConfig(hiddenDim: 4, latentDim: 8, contextDim: 4, kMin: 1, kMax: 9)
        }
        #expect(throws: (any Error).self) {
            let bad = Data(#"{"hiddenDim":4,"latentDim":8,"contextDim":4,"kMin":6,"kMax":2,"maxDeltaNorm":1.0}"#.utf8)
            _ = try JSONDecoder().decode(StepwiseContextSSAEConfig.self, from: bad)
        }
        #expect(throws: BasaltError.self) {
            try sae.registerStrategy(SAEStrategyProfile(strategyID: " ", interventions: []))
        }
        #expect(throws: BasaltError.self) {
            try sae.registerStrategy(SAEStrategyProfile(
                strategyID: "dup",
                interventions: [SAEFeatureIntervention(featureIndex: 1, weight: 1.0), SAEFeatureIntervention(featureIndex: 1, weight: 2.0)]
            ))
        }
        #expect(throws: BasaltError.self) {
            _ = try sae.steer(hidden: MLXArray.zeros([1, 2, 5], dtype: .float32), interventions: [], alpha: 0.0)
        }
        #expect(throws: BasaltError.self) {
            _ = try sae.steer(hidden: MLXArray.zeros([1, 2, 6], dtype: .float32), strategyID: "missing", alpha: 0.0)
        }
    }

    private func assertNormBounded(
        steered: MLXArray,
        baseline: MLXArray,
        maxDeltaNorm: Float,
        requireNonZero: Bool
    ) {
        let diff = steered.asType(.float32) - baseline.asType(.float32)
        let norms = sqrt(sum(square(diff), axis: -1))
        eval(norms)
        #expect(MLX.all(MLX.isFinite(steered)).item(Bool.self))
        var maxObserved: Float = 0
        for norm in norms.asArray(Float.self) {
            #expect(norm.isFinite && norm <= maxDeltaNorm)
            if norm > maxObserved {
                maxObserved = norm
            }
        }
        if requireNonZero {
            #expect(maxObserved > 0.05)
        }
    }
}

extension W47SAECognitiveSteeringTests {
    @Test("SAE validates projection shapes and byte counts on construction, mutation and decode")
    func validatesProjectionStorage() throws {
        let dimension = Int(Int32.max)
        #expect(throws: BasaltError.self) { _ = try SAECognitiveConfig(hiddenDim: dimension + 1, latentDim: 1) }
        #expect(throws: BasaltError.self) { _ = try SAECognitiveConfig(hiddenDim: dimension, latentDim: dimension) }
        #expect(throws: BasaltError.self) {
            _ = try StepwiseContextSSAEConfig(hiddenDim: 1, latentDim: dimension, contextDim: dimension, kMin: 1, kMax: 1)
        }
        var config = try StepwiseContextSSAEConfig(hiddenDim: 8, latentDim: 16, contextDim: 2, kMin: 1, kMax: 4)
        config.contextDim = .max
        #expect(throws: BasaltError.self) { try config.validate() }
        config.contextDim = 2
        config.latentDim = dimension + 1
        config.kMax = config.latentDim
        let payload = try JSONEncoder().encode(config)
        #expect(throws: BasaltError.self) { _ = try JSONDecoder().decode(StepwiseContextSSAEConfig.self, from: payload) }
    }
}

extension W47SAECognitiveSteeringTests {
    @Test("Float64 steering keeps the original residual when a Float32 latent changes")
    func float64ResidualAcrossStreams() throws {
        let hidden = MLXArray(float64: 33_554_433).reshaped([1, 1], stream: .cpu)
        let delta = MLXArray(float64: 0.5).reshaped([1, 1], stream: .cpu)
        let bias = MLXArray(float64: 0).reshaped([1], stream: .cpu)
        let zero = bias.reshaped([1, 1], stream: .cpu)
        let decoder = MLXArray(float64: 1).reshaped([1, 1], stream: .cpu)
        let sae = try CognitiveStrategySAE(
            config: SAECognitiveConfig(hiddenDim: 1, latentDim: 1),
            wEnc: zero, bEnc: bias, wDec: decoder, bDec: bias
        )
        let stepwise = try StepwiseContextSSAE(
            config: StepwiseContextSSAEConfig(hiddenDim: 1, latentDim: 1, contextDim: 1, kMin: 1, kMax: 1),
            sae: sae, wGate: zero, bGate: bias, wK: zero, bK: bias
        )
        let direct = try sae.steer(hidden: hidden, deltaZ: delta)
        let gated = try stepwise.steer(hidden: hidden, context: zero, deltaZ: delta)
        try #require(direct.dtype == .float64 && gated.steered.dtype == .float64)
        #expect(direct.asArray(Double.self) == [33_554_433.5])
        #expect(gated.steered.asArray(Double.self) == [33_554_433.25])
        #expect(gated.appliedMask.item(Bool.self))
    }
}
