import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W48VisualLAJEPAAgentTests", .serialized)
struct W48VisualLAJEPAAgentTests {
    @Test("VisualLAJEPAConfig, LAJEPAObjective, and LAJEPAMPCPlanner validate bounds and round-trip Codable")
    func configObjectiveAndPlannerValidation() throws {
        #expect(LAJEPAActionMode.allCases == [.continuous, .discrete])
        let config = try Self.makeTinyConfig(actionMode: .continuous).validated()
        let decodedConfig = try JSONDecoder().decode(VisualLAJEPAConfig.self, from: JSONEncoder().encode(config))
        #expect(decodedConfig == config)

        let objective = try LAJEPAObjective().validated()
        let decodedObj = try JSONDecoder().decode(LAJEPAObjective.self, from: JSONEncoder().encode(objective))
        #expect(decodedObj == objective)

        let planner = try LAJEPAMPCPlanner().validated()
        let decodedPlanner = try JSONDecoder().decode(LAJEPAMPCPlanner.self, from: JSONEncoder().encode(planner))
        #expect(decodedPlanner == planner)

        let badConfigs: [VisualLAJEPAConfig] = [
            VisualLAJEPAConfig { $0.latentDim = 0 },
            VisualLAJEPAConfig { $0.actionDim = -1 },
            VisualLAJEPAConfig { $0.textDim = 0 },
            VisualLAJEPAConfig { $0.hiddenDim = 0 },
            VisualLAJEPAConfig { $0.discreteTemperature = 0.0 },
            VisualLAJEPAConfig { $0.discreteTemperature = .nan },
            VisualLAJEPAConfig { $0.latentDim = Int(Int32.max) },
            VisualLAJEPAConfig { $0.visionConfig.patchSize = 0 },
        ]
        for bad in badConfigs {
            #expect(throws: BasaltError.self) { _ = try bad.validated() }
        }

        let badObjectives: [LAJEPAObjective] = [
            LAJEPAObjective { $0.l2Weight = -0.1 },
            LAJEPAObjective { $0.cosineWeight = .nan },
            LAJEPAObjective { $0.varianceWeight = .infinity },
            LAJEPAObjective { $0.varianceFloorGamma = 0.0 },
            LAJEPAObjective { $0.varianceEps = 0.0 },
            LAJEPAObjective { $0.normEps = -1e-6 },
        ]
        for bad in badObjectives {
            #expect(throws: BasaltError.self) { _ = try bad.validated() }
        }

        let badPlanners: [LAJEPAMPCPlanner] = [
            LAJEPAMPCPlanner { $0.horizon = 0 },
            LAJEPAMPCPlanner { $0.populationSize = 1 },
            LAJEPAMPCPlanner { $0.populationSize = 8; $0.eliteCount = 9 },
            LAJEPAMPCPlanner { $0.iterations = 0 },
            LAJEPAMPCPlanner { $0.initialStd = 0.1; $0.minStd = 0.2 },
            LAJEPAMPCPlanner { $0.actionBound = 0.0 },
            LAJEPAMPCPlanner { $0.cosineEnergyWeight = -0.5 },
        ]
        for bad in badPlanners {
            #expect(throws: BasaltError.self) { _ = try bad.validated() }
        }
    }

    @Test("LAJEPAInverseDynamics extracts bounded continuous and straight-through discrete latent actions from visual transitions")
    func inverseDynamicsContinuousAndDiscreteModes() throws {
        let contModel = try withRandomState(MLXRandom.RandomState(seed: 4801)) {
            try LAJEPAInverseDynamics(latentDim: 8, actionDim: 4, hiddenDim: 16, actionMode: .continuous)
        }
        let discModel = try withRandomState(MLXRandom.RandomState(seed: 4802)) {
            try LAJEPAInverseDynamics(latentDim: 8, actionDim: 4, hiddenDim: 16, actionMode: .discrete, temperature: 0.7)
        }
        let zCurr = MLXRandom.normal([3, 8], dtype: .float32, key: MLXRandom.key(11))
        let zNextA = MLXRandom.normal([3, 8], dtype: .float32, key: MLXRandom.key(12))
        let zNextB = zNextA + MLXArray(Float(2.0))
        let actA = try contModel(currentLatent: zCurr, nextLatent: zNextA)
        let actB = try contModel(currentLatent: zCurr, nextLatent: zNextB)
        let discAct = try discModel(currentLatent: zCurr, nextLatent: zNextA)
        MLX.eval(actA, actB, discAct)

        #expect(actA.shape == [3, 4])
        #expect(discAct.shape == [3, 4])
        #expect(actA.asArray(Float.self).allSatisfy { $0.isFinite && $0 >= -1.0 && $0 <= 1.0 })
        #expect(MLX.abs(actA - actB).max().item(Float.self) > 1e-4)

        let rowSums = MLX.sum(discAct, axis: -1).asArray(Float.self)
        let rowMaxes = discAct.max(axis: -1).asArray(Float.self)
        let rowMins = discAct.min(axis: -1).asArray(Float.self)
        for row in 0 ..< 3 {
            #expect(Swift.abs(rowSums[row] - 1.0) < 1e-5)
            #expect(Swift.abs(rowMaxes[row] - 1.0) < 1e-5)
            #expect(Swift.abs(rowMins[row]) < 1e-5)
        }

        let wrongBatch = MLXArray.zeros([2, 8], dtype: .float32)
        let intLatent = MLXArray.zeros([3, 8], dtype: .int32)
        #expect(throws: BasaltError.self) { _ = try contModel(currentLatent: zCurr, nextLatent: wrongBatch) }
        #expect(throws: BasaltError.self) { _ = try contModel(currentLatent: intLatent, nextLatent: zNextA) }
    }

    @Test("LAJEPAWorldPredictor conditions next-latent predictions on both latent action and optional multimodal text goal")
    func worldPredictorActionTextGoalAndRolloutParity() throws {
        let predictor = try withRandomState(MLXRandom.RandomState(seed: 4803)) {
            try LAJEPAWorldPredictor(latentDim: 8, actionDim: 4, textDim: 6, hiddenDim: 16)
        }
        let z0 = MLXRandom.normal([2, 8], dtype: .float32, key: MLXRandom.key(21))
        let actionA = MLXRandom.normal([2, 4], dtype: .float32, key: MLXRandom.key(22))
        let actionB = actionA + MLXArray(Float(1.5))
        let goalA = MLXRandom.normal([1, 6], dtype: .float32, key: MLXRandom.key(23))
        let goalB = goalA + MLXArray(Float(2.0))

        let predNoText = try predictor(stateLatent: z0, action: actionA, textGoal: nil)
        let predActionB = try predictor(stateLatent: z0, action: actionB, textGoal: nil)
        let predTextA = try predictor(stateLatent: z0, action: actionA, textGoal: goalA)
        let predTextB = try predictor(stateLatent: z0, action: actionA, textGoal: goalB)
        MLX.eval(predNoText, predActionB, predTextA, predTextB)

        #expect(predNoText.shape == [2, 8])
        #expect(predTextA.shape == [2, 8])
        #expect(MLX.abs(predNoText - predActionB).max().item(Float.self) > 1e-4)
        #expect(MLX.abs(predTextA - predTextB).max().item(Float.self) > 1e-4)
        #expect(MLX.abs(predNoText - predTextA).max().item(Float.self) > 1e-4)

        let actionSeq = MLXRandom.normal([2, 3, 4], dtype: .float32, key: MLXRandom.key(24))
        let rolled = try predictor.rollout(initialLatent: z0, actionSequence: actionSeq, textGoal: goalA)
        let step1 = try predictor(stateLatent: z0, action: actionSeq[0..., 0, 0...], textGoal: goalA)
        let step2 = try predictor(stateLatent: step1, action: actionSeq[0..., 1, 0...], textGoal: goalA)
        let step3 = try predictor(stateLatent: step2, action: actionSeq[0..., 2, 0...], textGoal: goalA)
        MLX.eval(rolled, step3)
        #expect(MLX.abs(rolled - step3).max().item(Float.self) < 1e-5)

        let badText = MLXArray.zeros([3, 6], dtype: .float32)
        #expect(throws: BasaltError.self) { _ = try predictor(stateLatent: z0, action: actionA, textGoal: badText) }
    }

    @Test("LAJEPAObjective fires VICReg collapse penalty on constant representations and stays near zero on isotropic targets")
    func vicregCollapsePenaltyAndIsotropicParity() throws {
        let dim = 8
        let objective = LAJEPAObjective {
            $0.l2Weight = 1.0
            $0.cosineWeight = 1.0
            $0.varianceWeight = 25.0
            $0.covarianceWeight = 1.0
            $0.varianceFloorGamma = 1.0
            $0.varianceEps = 1e-4
        }
        let isotropic = Self.makeIsotropicMLX(dim: dim)
        let constant = MLXArray(Array(repeating: Float(2.5), count: 16 * dim)).reshaped(16, dim)
        let rankOne = Self.makeRankOneMLX(sampleCount: 16, dim: dim)

        let isoOut = try objective.compute(predicted: isotropic, target: isotropic)
        let constVar = try objective.variancePenalty(constant)
        let constOut = try objective.compute(predicted: constant, target: isotropic)
        let rankOneCov = try objective.covariancePenalty(rankOne)
        MLX.eval(isoOut.total, isoOut.predictionL2, isoOut.predictionCosine, isoOut.variance, isoOut.covariance, constVar, constOut.total, constOut.variance, rankOneCov)

        #expect(isoOut.predictionL2.item(Float.self) < 1e-6)
        #expect(isoOut.predictionCosine.item(Float.self) < 1e-5)
        #expect(isoOut.variance.item(Float.self) < 1e-4)
        #expect(isoOut.covariance.item(Float.self) < 1e-4)
        #expect(isoOut.total.item(Float.self) < 1e-3)

        let constantVarianceValue = constVar.item(Float.self)
        #expect(constantVarianceValue > 0.95 && constantVarianceValue < 1.0)
        #expect(constOut.variance.item(Float.self) > 0.95)
        #expect(constOut.total.item(Float.self) > 20.0)
        #expect(rankOneCov.item(Float.self) > 0.1)

        let singleRow = MLXArray.zeros([1, dim], dtype: .float32)
        #expect(throws: BasaltError.self) { _ = try objective.compute(predicted: singleRow, target: singleRow) }
    }
}

extension W48VisualLAJEPAAgentTests {
    @Test("LAJEPAMPCPlanner picks the exact optimal candidate sequence and enforces deterministic strict weak ordering on ties")
    func mpcPlannerExactCandidatesAndStrictWeakOrder() throws {
        let (predictor, z0, textGoal, candidates, zGoal) = try Self.makePlanningFixture(seed: 4805)
        let planner = Self.makeDefaultPlanner()
        let exactPick = try planner.planFromCandidates(
            predictor: predictor,
            initialLatent: z0,
            goalLatent: zGoal,
            candidateSequences: candidates,
            textGoal: textGoal
        )
        #expect(exactPick.bestCandidateIndex == 2)
        #expect(exactPick.energy.isFinite && exactPick.energy < 1e-5)
        let firstActionDiff = MLX.abs(exactPick.firstAction - candidates[2 ..< 3, 0, 0...]).max().item(Float.self)
        #expect(firstActionDiff < 1e-6)

        let tiedCandidates = MLX.broadcast(candidates[0 ..< 1, 0..., 0...], to: [4, 3, 4])
        let tiedPick = try planner.planFromCandidates(
            predictor: predictor,
            initialLatent: z0,
            goalLatent: zGoal,
            candidateSequences: tiedCandidates,
            textGoal: textGoal
        )
        #expect(tiedPick.bestCandidateIndex == 0)

        let ranked = try LAJEPAMPCPlanner.rankEnergies([0.5, 0.1, 0.1, 0.3])
        #expect(ranked == [1, 2, 3, 0])
    }

    @Test("LAJEPAMPCPlanner CEM lowers goal energy deterministically, supports discrete simplex actions, and fails closed on NaN")
    func mpcPlannerCEMConvergenceDiscreteAndNaNGuards() throws {
        let (predictor, z0, textGoal, candidates, zGoal) = try Self.makePlanningFixture(seed: 4806)
        let planner = Self.makeDefaultPlanner()
        let cemA = try planner.plan(predictor: predictor, initialLatent: z0, goalLatent: zGoal, textGoal: textGoal, seed: 77)
        let cemB = try planner.plan(predictor: predictor, initialLatent: z0, goalLatent: zGoal, textGoal: textGoal, seed: 77)
        let zeroEnd = try predictor.rollout(initialLatent: z0, actionSequence: MLXArray.zeros([1, 3, 4], dtype: .float32), textGoal: textGoal)
        let zeroEnergy = try planner.energy(predicted: zeroEnd, goal: zGoal)
        MLX.eval(cemA.firstAction, cemB.firstAction, zeroEnergy)
        #expect(MLX.abs(cemA.firstAction - cemB.firstAction).max().item(Float.self) == 0.0)
        #expect(cemA.energy == cemB.energy)
        #expect(cemA.iterationsExecuted == 5)
        #expect(cemA.energy < zeroEnergy.item(Float.self))

        let discretePlanner = LAJEPAMPCPlanner {
            $0.horizon = 2
            $0.populationSize = 16
            $0.eliteCount = 4
            $0.iterations = 3
            $0.actionMode = .discrete
        }
        let discPlan = try discretePlanner.plan(predictor: predictor, initialLatent: z0, goalLatent: zGoal, textGoal: textGoal, seed: 88)
        MLX.eval(discPlan.firstAction)
        #expect(Swift.abs(MLX.sum(discPlan.firstAction).item(Float.self) - 1.0) < 1e-5)

        let nanGoal = MLXArray([Float.nan, 0, 0, 0, 0, 0, 0, 0]).reshaped(1, 8)
        var nanCandValues = candidates.asArray(Float.self)
        nanCandValues[0] = .nan
        let nanCandidates = MLXArray(nanCandValues).reshaped(candidates.shape)
        let planNanErr = #expect(throws: BasaltError.self) {
            _ = try planner.plan(predictor: predictor, initialLatent: z0, goalLatent: nanGoal, seed: 77)
        }
        let candNanErr = #expect(throws: BasaltError.self) {
            _ = try planner.planFromCandidates(predictor: predictor, initialLatent: z0, goalLatent: zGoal, candidateSequences: nanCandidates)
        }
        let rankNanErr = #expect(throws: BasaltError.self) {
            _ = try LAJEPAMPCPlanner.rankEnergies([0.2, .nan, 0.1])
        }
        for err in [planNanErr, candNanErr, rankNanErr] {
            if case .nonFiniteLogits = err { continue }
            Issue.record("Expected BasaltError.nonFiniteLogits on NaN input, got \(String(describing: err))")
        }
    }

    @Test("VisualLAJEPAGameAgent proves #228 visual frame sensitivity across encoded latents, predicted futures, and MPC planned actions")
    func visualFrameSensitivityAcrossEncodingPredictionAndMPC() throws {
        let config = Self.makeTinyConfig(actionMode: .continuous)
        let agent = try withRandomState(MLXRandom.RandomState(seed: 4807)) {
            try VisualLAJEPAGameAgent(config: config)
        }
        MLX.eval(agent)

        let frameA = Self.makePatternFrame(polarity: 1.0, seed: 101)
        let frameB = Self.makePatternFrame(polarity: -1.0, seed: 202)
        let goalFrame = Self.makePatternFrame(polarity: 0.5, seed: 303)
        let textGoal = MLXRandom.normal([1, config.textDim], dtype: .float32, key: MLXRandom.key(304))
        let zeroAction = MLXArray.zeros([1, config.actionDim], dtype: .float32)

        let zA = try agent.encodeFrame(frameA)
        let zB = try agent.encodeFrame(frameB)
        let inferredA = try agent.inferLatentAction(currentFrames: frameA, nextFrames: goalFrame)
        let inferredB = try agent.inferLatentAction(currentFrames: frameB, nextFrames: goalFrame)
        let predA = try agent.predictNextFrameLatent(currentFrames: frameA, action: zeroAction, textGoal: textGoal)
        let predB = try agent.predictNextFrameLatent(currentFrames: frameB, action: zeroAction, textGoal: textGoal)
        MLX.eval(zA, zB, inferredA, inferredB, predA, predB)

        #expect(MLX.abs(zA - zB).max().item(Float.self) > 1e-4)
        #expect(MLX.abs(inferredA - inferredB).max().item(Float.self) > 1e-4)
        #expect(MLX.abs(predA - predB).max().item(Float.self) > 1e-4)

        let planner = LAJEPAMPCPlanner {
            $0.horizon = 3
            $0.populationSize = 24
            $0.eliteCount = 4
            $0.iterations = 3
            $0.initialStd = 0.6
        }
        let planA = try agent.planAction(currentFrame: frameA, goalFrame: goalFrame, textGoal: textGoal, planner: planner, seed: 99)
        let planB = try agent.planAction(currentFrame: frameB, goalFrame: goalFrame, textGoal: textGoal, planner: planner, seed: 99)
        MLX.eval(planA.firstAction, planB.firstAction)
        #expect(planA.energy.isFinite && planB.energy.isFinite)
        #expect(MLX.abs(planA.firstAction - planB.firstAction).max().item(Float.self) > 1e-4)

        var badPixels = frameA.asArray(Float.self)
        badPixels[0] = .nan
        let nanFrame = MLXArray(badPixels).reshaped(frameA.shape)
        #expect(throws: BasaltError.self) {
            _ = try agent.planAction(currentFrame: nanFrame, goalFrame: goalFrame, planner: planner, seed: 99)
        }
    }

    @Test("VisualLAJEPAGameAgent valueAndGrad yields finite non-zero gradients in train(true) mode for continuous and discrete actions and reduces loss")
    func valueAndGradFiniteGradientsAndOptimizationStep() throws {
        try Self.verifyFiniteGradients(actionMode: .continuous, seed: 4810)
        try Self.verifyFiniteGradients(actionMode: .discrete, seed: 4811)
        try Self.verifyOptimizationReducesLoss(seed: 4812)
    }
}

extension W48VisualLAJEPAAgentTests {
    private static func makeTinyConfig(actionMode: LAJEPAActionMode) -> VisualLAJEPAConfig {
        VisualLAJEPAConfig {
            $0.visionConfig = VisionJEPAConfiguration {
                $0.inChannels = 3
                $0.frameCount = 1
                $0.imageHeight = 16
                $0.imageWidth = 16
                $0.patchSize = 4
                $0.tubeletSize = 1
                $0.embedDim = 16
                $0.predictorDim = 8
                $0.numHeads = 2
                $0.encoderLayers = 1
                $0.predictorLayers = 1
            }
            $0.latentDim = 8
            $0.actionDim = 4
            $0.textDim = 6
            $0.hiddenDim = 16
            $0.actionMode = actionMode
            $0.discreteTemperature = 0.8
        }
    }

    private static func makeDefaultPlanner() -> LAJEPAMPCPlanner {
        LAJEPAMPCPlanner {
            $0.horizon = 3
            $0.populationSize = 32
            $0.eliteCount = 6
            $0.iterations = 5
            $0.initialStd = 0.6
            $0.minStd = 0.05
            $0.actionBound = 1.0
            $0.cosineEnergyWeight = 0.25
        }
    }

    private static func makePlanningFixture(seed: UInt64) throws -> (LAJEPAWorldPredictor, MLXArray, MLXArray, MLXArray, MLXArray) {
        let predictor = try withRandomState(MLXRandom.RandomState(seed: seed)) {
            try LAJEPAWorldPredictor(latentDim: 8, actionDim: 4, textDim: 6, hiddenDim: 16)
        }
        let z0 = MLXRandom.normal([1, 8], dtype: .float32, key: MLXRandom.key(seed + 1))
        let textGoal = MLXRandom.normal([1, 6], dtype: .float32, key: MLXRandom.key(seed + 2))
        let candidates = MLX.clip(MLXRandom.normal([5, 3, 4], dtype: .float32, key: MLXRandom.key(seed + 3)), min: Float(-1), max: Float(1))
        let zGoal = try predictor.rollout(initialLatent: z0, actionSequence: candidates[2 ..< 3, 0..., 0...], textGoal: textGoal)
        MLX.eval(z0, textGoal, candidates, zGoal)
        return (predictor, z0, textGoal, candidates, zGoal)
    }

    private static func makeIsotropicMLX(dim: Int) -> MLXArray {
        let scale = Float(Foundation.sqrt(Double(2 * dim - 1) / 2.0))
        var values = Array(repeating: Float(0), count: 2 * dim * dim)
        for index in 0 ..< dim {
            values[(2 * index) * dim + index] = scale
            values[(2 * index + 1) * dim + index] = -scale
        }
        return MLXArray(values).reshaped(2 * dim, dim)
    }

    private static func makeRankOneMLX(sampleCount: Int, dim: Int) -> MLXArray {
        var values: [Float] = []
        values.reserveCapacity(sampleCount * dim)
        for sample in 0 ..< sampleCount {
            let factor = Float(sample + 1)
            for col in 0 ..< dim { values.append(factor * Float(col + 1)) }
        }
        return MLXArray(values).reshaped(sampleCount, dim)
    }

    private static func makePatternFrame(polarity: Float, seed: UInt64) -> MLXArray {
        let noise = MLXRandom.normal([1, 16, 16, 3], dtype: .float32, key: MLXRandom.key(seed)) * Float(0.5)
        let ramp = MLXArray((0 ..< 16).map { Float($0) / 15.0 * polarity }).reshaped(1, 16, 1, 1)
        let frame = noise + ramp
        MLX.eval(frame)
        return frame
    }
}

extension W48VisualLAJEPAAgentTests {
    private static func makeLossGradStep(
        agent: VisualLAJEPAGameAgent,
        objective: LAJEPAObjective
    ) -> (VisualLAJEPAGameAgent, [MLXArray]) -> ([MLXArray], ModuleParameters) {
        valueAndGrad(model: agent) { mod, arrays -> [MLXArray] in
            do {
                let out = try mod.computeStepLoss(
                    currentFrames: arrays[0],
                    nextFrames: arrays[1],
                    textGoal: arrays[2],
                    objective: objective
                )
                return [out.total]
            } catch {
                preconditionFailure("lajepa test computeStepLoss failed unexpectedly")
            }
        }
    }

    private static func verifyFiniteGradients(actionMode: LAJEPAActionMode, seed: UInt64) throws {
        let config = makeTinyConfig(actionMode: actionMode)
        let agent = try withRandomState(MLXRandom.RandomState(seed: seed)) { try VisualLAJEPAGameAgent(config: config) }
        MLX.eval(agent)
        let wasTraining = agent.training
        agent.train(true)
        defer { agent.train(wasTraining) }

        let currFrames = MLXRandom.normal([4, 16, 16, 3], dtype: .float32, key: MLXRandom.key(seed + 100))
        let nextFrames = MLXRandom.normal([4, 16, 16, 3], dtype: .float32, key: MLXRandom.key(seed + 200))
        let textGoal = MLXRandom.normal([4, config.textDim], dtype: .float32, key: MLXRandom.key(seed + 300))
        let objective = LAJEPAObjective { $0.l2Weight = 1.0; $0.cosineWeight = 0.5; $0.varianceWeight = 5.0; $0.covarianceWeight = 0.5 }
        MLX.eval(currFrames, nextFrames, textGoal)

        let vg = makeLossGradStep(agent: agent, objective: objective)
        let (values, grads) = vg(agent, [currFrames, nextFrames, textGoal])
        MLX.eval(values, grads)
        #expect(values[0].item(Float.self).isFinite)

        let flatGrads = grads.flattened()
        #expect(!flatGrads.isEmpty)
        for (_, grad) in flatGrads {
            #expect(MLX.all(MLX.isFinite(grad.asType(.float32))).item(Bool.self))
        }
        for prefix in ["vision_encoder.", "visual_proj.", "inverse_dynamics.", "world_predictor.text_proj."] {
            let hasSignal = flatGrads.contains { key, grad in
                key.hasPrefix(prefix) && MLX.abs(grad).max().item(Float.self) > 0.0
            }
            #expect(hasSignal)
        }
    }

    private static func verifyOptimizationReducesLoss(seed: UInt64) throws {
        let config = makeTinyConfig(actionMode: .continuous)
        let agent = try withRandomState(MLXRandom.RandomState(seed: seed)) { try VisualLAJEPAGameAgent(config: config) }
        MLX.eval(agent)
        let wasTraining = agent.training
        agent.train(true)
        defer { agent.train(wasTraining) }

        let currFrames = MLXRandom.normal([4, 16, 16, 3], dtype: .float32, key: MLXRandom.key(seed + 100))
        let nextFrames = MLXRandom.normal([4, 16, 16, 3], dtype: .float32, key: MLXRandom.key(seed + 200))
        let textGoal = MLXRandom.normal([4, config.textDim], dtype: .float32, key: MLXRandom.key(seed + 300))
        let objective = LAJEPAObjective { $0.l2Weight = 1.0; $0.cosineWeight = 0.5; $0.varianceWeight = 5.0; $0.covarianceWeight = 0.5 }
        MLX.eval(currFrames, nextFrames, textGoal)

        let vg = makeLossGradStep(agent: agent, objective: objective)
        let optimizer = Adam(learningRate: 1e-2)
        var firstLoss: Float = .nan
        var lastLoss: Float = .nan
        for step in 0 ..< 8 {
            let (vals, grads) = vg(agent, [currFrames, nextFrames, textGoal])
            optimizer.update(model: agent, gradients: grads)
            MLX.eval(vals, agent, optimizer)
            let loss = vals[0].item(Float.self)
            #expect(loss.isFinite)
            if step == 0 { firstLoss = loss }
            lastLoss = loss
        }
        #expect(firstLoss.isFinite)
        #expect(lastLoss < firstLoss)
    }
}
