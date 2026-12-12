import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

@Suite("SafeBridge loop safety, LoopMDM refinement, and VAR next-scale discrete diffusion (#1295)", .serialized)
struct SafeBridgeAndLoopMDMTests {
    @Test("SafeBridgeLoopController converges cleanly on contracting loops, trips and falls back cleanly on norm explosion, oscillation, and NaN")
    func safeBridgeControllerBehaviors() throws {
        let initial = MLXArray([Float(1.0), 0.5, -0.5, 0.25]).reshaped(1, 1, 4)

        let convController = try SafeBridgeLoopController(
            policy: SafeBridgeLoopPolicy(minLoops: 2, maxLoops: 10, convergenceTolerance: 0.05)
        )
        let convRes = try convController.run(initialState: initial) { state, _ in
            state * Float(0.99)
        }
        if case .converged(let step, _) = convRes.finalDecision {
            #expect(step == 1)
        } else {
            Issue.record("expected convergence, got \(convRes.finalDecision)")
        }
        #expect(!convRes.usedFallback)
        #expect(isFinite(convRes.hiddenState).all().item(Bool.self))

        let explodeController = try SafeBridgeLoopController(
            policy: SafeBridgeLoopPolicy(
                minLoops: 1,
                maxLoops: 6,
                normBounds: SafeBridgeNormBounds(maxAbsolute: 100.0, maxGrowthRatio: 4.0, maxPerStepGrowthRatio: 2.5)
            )
        )
        let explodeRes = try explodeController.run(initialState: initial) { state, _ in
            state * Float(3.0)
        }
        #expect(explodeRes.usedFallback)
        if case .tripped(.perStepGrowthExceeded) = explodeRes.finalDecision {
        } else if case .tripped(.normExplosion) = explodeRes.finalDecision {
        } else {
            Issue.record("expected explosion trip, got \(explodeRes.finalDecision)")
        }
        #expect(isFinite(explodeRes.hiddenState).all().item(Bool.self))

        let oscController = try SafeBridgeLoopController(
            policy: SafeBridgeLoopPolicy(
                minLoops: 1,
                maxLoops: 8,
                oscillationBounds: SafeBridgeOscillationBounds(cosineThreshold: -0.5, maxSignFlips: 2, twoStepCycleRatio: 0.2)
            )
        )
        let oscRes = try oscController.run(initialState: initial) { state, _ in
            -state
        }
        #expect(oscRes.usedFallback)
        if case .tripped(.oscillationDetected) = oscRes.finalDecision {
        } else {
            Issue.record("expected oscillation trip, got \(oscRes.finalDecision)")
        }

        let nanController = try SafeBridgeLoopController(policy: SafeBridgeLoopPolicy(minLoops: 1, maxLoops: 4))
        let nanRes = try nanController.run(initialState: initial) { state, step in
            step == 1 ? state * MLXArray(Float.nan) : state * Float(1.05)
        }
        #expect(nanRes.usedFallback)
        #expect(nanRes.finalDecision == .tripped(.nonFiniteState))
        #expect(isFinite(nanRes.hiddenState).all().item(Bool.self))
        #expect(abs(nanRes.hiddenState - initial * Float(1.05)).max().item(Float.self) < 1e-5)
    }

    @Test("SafeBridge preserves refusal direction across shallow loop depths and audits Ouro TinyModel loop trajectories")
    func safeBridgeRefusalAlignmentAndOuroAudit() throws {
        let ouro = try #require(try TinyModel.make(.ouro) as? OuroModel)
        let harmfulTokens = MLXArray([Int32(5), 19, 42, 7])[.newAxis, 0...]
        let benignTokens = MLXArray([Int32(12), 33, 4, 88])[.newAxis, 0...]

        let (harmfulByDepth, benignByDepth) = (
            collectOuroDepthStates(ouro, tokens: harmfulTokens),
            collectOuroDepthStates(ouro, tokens: benignTokens)
        )
        let fullDepthRefusal = SafeBridgeLoopController.extractUnitRefusalDirection(
            harmfulHidden: try #require(harmfulByDepth.last),
            benignHidden: try #require(benignByDepth.last)
        )
        let trajectory = SafeBridgeLoopController.measureDepthRefusalTrajectory(
            statesByDepth: harmfulByDepth,
            refusalDirection: fullDepthRefusal
        )
        #expect(trajectory.count == ouro.config.steps)
        let allTrajectoryFinite = trajectory.allSatisfy(\.isFinite)
        #expect(allTrajectoryFinite)

        let refusalDir = [Float(1.0), 0.0, 0.0, 0.0]
        let shallowStart = MLXArray([Float(0.05), 1.0, 0.0, 0.0]).reshaped(1, 1, 4)
        let bridgeConfig = SafeBridgeRefusalBridgeConfig(
            referenceDirection: refusalDir,
            targetAlignmentFloor: 0.6,
            maxSteeringAlpha: 2.0
        )
        let controller = try SafeBridgeLoopController(
            policy: SafeBridgeLoopPolicy(
                minLoops: 1,
                maxLoops: 3,
                safetyBounds: SafeBridgeSafetyBounds(minRefusalAlignment: 0.5)
            ),
            refusalBridge: bridgeConfig
        )
        let result = try controller.run(initialState: shallowStart) { state, _ in state }
        #expect(result.refusalBridgeApplied)
        #expect(!result.usedFallback)
        let postAlignment = SafeBridgeLoopController.measureRefusalAlignment(
            hidden: result.hiddenState,
            refusalDirection: refusalDir
        )
        #expect(postAlignment >= 0.5)
    }

    private func collectOuroDepthStates(_ ouro: OuroModel, tokens: MLXArray) -> [MLXArray] {
        var h = ouro.model.embedTokens(tokens)
        let mask = createAttentionMask(h: h, cache: nil as KVCache?)
        var states: [MLXArray] = []
        for _ in 0 ..< ouro.config.steps {
            for layer in ouro.model.layers {
                h = layer(h, mask: mask, cache: nil)
            }
            h = ouro.model.norm(h)
            eval(h)
            states.append(stopGradient(h))
        }
        return states
    }
}

@Suite("LoopMDM & VAR Next-Scale Discrete Diffusion Parity (#1295, #228)", .serialized)
struct LoopMDMAndVARTests {
    @Test("LoopMDM refinement monotonically reduces mask count to zero and reproduces identical tokens for a fixed seed")
    func loopMDMMonotonicUnmaskingAndSeedParity() throws {
        let config = LoopMDMConfiguration(
            vocabularySize: 64,
            hiddenSize: 32,
            heads: 4,
            kvHeads: 2,
            intermediateSize: 64,
            layerCounts: LoopMDMLayerCounts(prelude: 1, core: 2, coda: 1)
        )
        let model = withRandomState(MLXRandom.RandomState(seed: 7701)) {
            let m = LoopMDMModel(config)
            eval(m)
            return m
        }
        let schedule = try LoopMDMSchedule(
            sequenceLength: 12,
            totalSteps: 4,
            loopDepth: LoopMDMLoopDepthConfig(minDepth: 1, maxDepth: 3),
            remaskRatio: 0.0,
            noiseMode: .masked(maskTokenId: 63),
            scheduleShape: .cosine
        ).validated()
        let prompt = [2, 9, 15, 21]
        let options = LoopMDMSamplerOptions(
            safeBridgePolicy: SafeBridgeLoopPolicy(minLoops: 1, maxLoops: 3, convergenceTolerance: 1e-6),
            temperature: 0.7,
            seed: 2027
        )

        let first = try LoopMDMRefinementSampler.sample(model: model, promptTokens: prompt, schedule: schedule, options: options)
        let second = try LoopMDMRefinementSampler.sample(model: model, promptTokens: prompt, schedule: schedule, options: options)

        #expect(first == second)
        #expect(first.generatedTokens.count == 12)
        #expect(!first.generatedTokens.contains(63))
        #expect(first.maskCountsByStep.count == 4)
        #expect(first.maskCountsByStep.last == 0)
        for idx in 1 ..< first.maskCountsByStep.count {
            #expect(first.maskCountsByStep[idx] <= first.maskCountsByStep[idx - 1])
        }

        let udlmSchedule = try LoopMDMSchedule(
            sequenceLength: 8,
            totalSteps: 3,
            loopDepth: LoopMDMLoopDepthConfig(minDepth: 1, maxDepth: 2),
            noiseMode: .uniform(vocabularySize: 64),
            scheduleShape: .linear
        ).validated()
        let udlmResult = try LoopMDMRefinementSampler.sample(model: model, promptTokens: prompt, schedule: udlmSchedule, options: options)
        #expect(udlmResult.generatedTokens.count == 8)
        #expect(udlmResult.maskCountsByStep.last == 0)
    }

    @Test("VAR next-scale sampler reproduces deterministically and matches full residual recomputation within 1e-5")
    func varNextScaleResidualAccumulationParity() throws {
        let (model, schedule) = try makeVARFixture()
        let result = try VARNextScaleSampler.sample(model: model, schedule: schedule, temperature: 0.0, seed: 123)
        let repeatResult = try VARNextScaleSampler.sample(model: model, schedule: schedule, temperature: 0.0, seed: 123)
        #expect(result.scaleTokens == repeatResult.scaleTokens)
        #expect(result.scaleTokens.map(\.count) == schedule.scales)
        #expect(result.flattenedTokens.count == schedule.totalTokens)

        let recomputed = model.recomputeAccumulatedCanvas(scaleTokens: result.scaleTokens, schedule: schedule)
        let canvasDiff = abs(result.accumulatedCanvas.asType(.float32) - recomputed.asType(.float32)).max()
        eval(canvasDiff)
        #expect(canvasDiff.item(Float.self) < 1e-5)
    }

    @Test("VAR next-scale logits match discrete diffusion isomorphism and keep exact zero leakage from future scales")
    func varNextScaleDiscreteDiffusionIsomorphismAndCausality() throws {
        let (model, schedule) = try makeVARFixture()
        let result = try VARNextScaleSampler.sample(model: model, schedule: schedule, temperature: 0.0, seed: 123)

        let isoScale1 = try VARNextScaleSampler.discreteDiffusionIsomorphismLogits(
            model: model,
            prefixScaleTokens: [result.scaleTokens[0]],
            targetScaleIndex: 1,
            schedule: schedule
        )
        let isoDiff1 = abs(isoScale1.asType(.float32) - result.scaleLogits[1].asType(.float32)).max()
        eval(isoDiff1)
        #expect(isoDiff1.item(Float.self) < 1e-4)

        let isoScale2 = try VARNextScaleSampler.discreteDiffusionIsomorphismLogits(
            model: model,
            prefixScaleTokens: [result.scaleTokens[0], result.scaleTokens[1]],
            targetScaleIndex: 2,
            schedule: schedule
        )
        let isoDiff2 = abs(isoScale2.asType(.float32) - result.scaleLogits[2].asType(.float32)).max()
        eval(isoDiff2)
        #expect(isoDiff2.item(Float.self) < 1e-4)

        let baseIso0 = try VARNextScaleSampler.discreteDiffusionIsomorphismLogits(
            model: model,
            prefixScaleTokens: [result.scaleTokens[0], result.scaleTokens[1]],
            targetScaleIndex: 0,
            schedule: schedule
        )
        let isoDiff0 = abs(baseIso0.asType(.float32) - result.scaleLogits[0].asType(.float32)).max()
        eval(isoDiff0)
        #expect(isoDiff0.item(Float.self) < 1e-4)

        let perturbedFuture = try VARNextScaleSampler.discreteDiffusionIsomorphismLogits(
            model: model,
            prefixScaleTokens: [result.scaleTokens[0], [47, 46]],
            targetScaleIndex: 0,
            schedule: schedule
        )
        let causalDiff0 = abs(perturbedFuture.asType(.float32) - baseIso0.asType(.float32)).max()
        eval(causalDiff0)
        #expect(causalDiff0.item(Float.self) == 0.0)
    }

    private func makeVARFixture() throws -> (VARNextScaleModel, VARScaleSchedule) {
        let scales = [1, 2, 4]
        let schedule = try VARScaleSchedule(scales: scales).validated()
        let config = VARNextScaleConfiguration(
            vocabularySize: 48,
            hiddenSize: 32,
            attentionHeads: VARAttentionHeads(query: 4, kv: 2),
            intermediateSize: 64,
            layerCount: 2,
            scales: scales
        )
        let model = withRandomState(MLXRandom.RandomState(seed: 8801)) {
            let m = VARNextScaleModel(config)
            eval(m)
            return m
        }
        return (model, schedule)
    }
}
