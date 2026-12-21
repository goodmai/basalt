import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("MoE load balancing auxiliary loss and DeepSeek-V3 loss-free router training (#816)", .serialized)
struct TrainableMoERouterTests {
    @Test("Valid MoERouterTrainingConfiguration values validate and round-trip Codable")
    func validConfigurationsRoundTripCodable() throws {
        let validConfigs = [
            MoERouterTrainingConfiguration(
                hiddenSize: 16,
                numExperts: 8,
                topK: 2,
                scoring: .softmax,
                balancing: .switchAuxiliaryLoss(alpha: 0.01)
            ),
            MoERouterTrainingConfiguration(
                hiddenSize: 32,
                numExperts: 16,
                topK: 4,
                scoring: .sigmoidNormalized,
                balancing: .lossFreeBias(updateRate: 0.001),
                latentDim: 12
            ).withRouteScale(2.5),
            MoERouterTrainingConfiguration { config in
                config.hiddenSize = 24
                config.numExperts = 6
                config.topK = 2
                config.scoring = .sigmoidNormalized
                config.balancing = .hybrid(alpha: 0.02, updateRate: 0.005)
                config.routeScale = 1.5
                config.latentDim = 8
            },
        ]
        for valid in validConfigs {
            _ = try valid.validated()
            let data = try JSONEncoder().encode(valid)
            let decoded = try JSONDecoder().decode(MoERouterTrainingConfiguration.self, from: data)
            #expect(decoded == valid)
        }
    }

    @Test("Invalid MoERouterTrainingConfiguration values are rejected by validated() and TrainableMoERouter")
    func invalidConfigurationsRejected() {
        let invalidConfigs = [
            MoERouterTrainingConfiguration(hiddenSize: 0, numExperts: 4, topK: 1),
            MoERouterTrainingConfiguration(hiddenSize: 8, numExperts: 0, topK: 1),
            MoERouterTrainingConfiguration(hiddenSize: 8, numExperts: 4, topK: 0),
            MoERouterTrainingConfiguration(hiddenSize: 8, numExperts: 4, topK: 5),
            MoERouterTrainingConfiguration(hiddenSize: 8, numExperts: 4, topK: 2, latentDim: 0),
            MoERouterTrainingConfiguration(hiddenSize: 8, numExperts: 4, topK: 2).withRouteScale(0),
            MoERouterTrainingConfiguration(hiddenSize: 8, numExperts: 4, topK: 2).withRouteScale(.nan),
            MoERouterTrainingConfiguration(
                hiddenSize: 8,
                numExperts: 4,
                topK: 2,
                balancing: .switchAuxiliaryLoss(alpha: -0.05)
            ),
            MoERouterTrainingConfiguration(
                hiddenSize: 8,
                numExperts: 4,
                topK: 2,
                balancing: .lossFreeBias(updateRate: -0.01)
            ),
            MoERouterTrainingConfiguration(
                hiddenSize: 8,
                numExperts: 4,
                topK: 2,
                balancing: .hybrid(alpha: 0.01, updateRate: .infinity)
            ),
        ]
        for bad in invalidConfigs {
            #expect(throws: BasaltError.self) { _ = try bad.validated() }
            #expect(throws: BasaltError.self) { _ = try TrainableMoERouter(configuration: bad) }
        }
    }

    @Test("Switch auxiliary loss equals 1.0 at uniform routing and N at collapsed single-expert routing")
    func switchAuxiliaryLossExactExtremesAndErrors() throws {
        for numExperts in [4, 8, 16] {
            let uniform = [Double](repeating: 1.0 / Double(numExperts), count: numExperts)
            let uniformLoss = try MoERouterTrainingCore.switchAuxiliaryLoss(
                expertTokenFractions: uniform,
                expertMeanProbabilities: uniform,
                numExperts: numExperts
            )
            #expect(abs(uniformLoss - 1.0) < 1e-12)

            var collapsed = [Double](repeating: 0.0, count: numExperts)
            collapsed[0] = 1.0
            let collapsedLoss = try MoERouterTrainingCore.switchAuxiliaryLoss(
                expertTokenFractions: collapsed,
                expertMeanProbabilities: collapsed,
                numExperts: numExperts
            )
            #expect(abs(collapsedLoss - Double(numExperts)) < 1e-12)
        }

        #expect(throws: BasaltError.self) {
            _ = try MoERouterTrainingCore.switchAuxiliaryLoss(
                expertTokenFractions: [0.5, 0.5],
                expertMeanProbabilities: [0.5],
                numExperts: 2
            )
        }
        #expect(throws: BasaltError.self) {
            _ = try MoERouterTrainingCore.switchAuxiliaryLoss(
                expertTokenFractions: [-0.5, 1.5],
                expertMeanProbabilities: [0.5, 0.5],
                numExperts: 2
            )
        }
    }

    @Test("Loss-free bias sign rule and load imbalance ratio match DeepSeek-V3 specification")
    func lossFreeBiasRuleAndImbalanceRatio() throws {
        let updated = try MoERouterTrainingCore.lossFreeBiasUpdate(
            currentBias: [0.0, 0.0, 0.0, 0.0],
            expertLoads: [10, 4, 2, 0],
            updateRate: 0.01
        )
        #expect(abs(updated[0] - (-0.01)) < 1e-6)
        #expect(abs(updated[1] - 0.0) < 1e-6)
        #expect(abs(updated[2] - 0.01) < 1e-6)
        #expect(abs(updated[3] - 0.01) < 1e-6)

        let centered = try MoERouterTrainingCore.lossFreeBiasUpdate(
            currentBias: [0.2, 0.2, 0.2, 0.2],
            expertLoads: [10, 4, 2, 0],
            updateRate: 0.01,
            zeroCenter: true
        )
        let meanBias = centered.reduce(Float(0), +) / Float(centered.count)
        #expect(abs(meanBias) < 1e-6)

        #expect(abs(MoERouterTrainingCore.loadImbalanceRatio(expertLoads: [4, 4, 4, 4]) - 1.0) < 1e-12)
        #expect(abs(MoERouterTrainingCore.loadImbalanceRatio(expertLoads: [16, 0, 0, 0]) - 4.0) < 1e-12)
        #expect(abs(MoERouterTrainingCore.loadImbalanceRatio(expertLoads: [10, 4, 2, 0]) - 2.5) < 1e-12)
        #expect(abs(MoERouterTrainingCore.loadImbalanceRatio(expertLoads: [0, 0, 0, 0]) - 1.0) < 1e-12)

        #expect(throws: BasaltError.self) {
            _ = try MoERouterTrainingCore.lossFreeBiasUpdate(
                currentBias: [0.0, 0.0],
                expertLoads: [4, -1],
                updateRate: 0.01
            )
        }
    }
}

extension TrainableMoERouterTests {
    @Test("MLX Switch auxiliary loss matches CPU Double reference within 1e-5 for softmax and sigmoid scoring", arguments: [MoERouterScoringKind.softmax, .sigmoidNormalized])
    func mlxAuxLossMatchesCPUDoubleReference(scoring: MoERouterScoringKind) throws {
        let numExperts = 6
        let topK = 2
        let tokenCount = 24
        let config = MoERouterTrainingConfiguration(
            hiddenSize: 12,
            numExperts: numExperts,
            topK: topK,
            scoring: scoring,
            balancing: .hybrid(alpha: 0.05, updateRate: 0.02),
            latentDim: 8
        )
        let (router, hidden) = try withRandomState(MLXRandom.RandomState(seed: scoring == .softmax ? 81601 : 81602)) {
            let mod = try TrainableMoERouter(configuration: config)
            let bias = MLXArray([Float(0.15), -0.1, 0.05, -0.2, 0.1, 0.0], [numExperts])
            mod.update(parameters: ModuleParameters.unflattened(["e_score_correction_bias": bias]))
            mod.freeze(recursive: false, keys: ["e_score_correction_bias"])
            let x = MLXRandom.normal([tokenCount, 12])
            eval(mod, x)
            return (mod, x)
        }
        let result = try router.route(hidden)
        #expect(result.expertIndices.shape == [tokenCount, topK])
        #expect(result.expertWeights.shape == [tokenCount, topK])
        #expect(result.routerProbs.shape == [tokenCount, numExperts])
        #expect(result.expertLoads.reduce(0, +) == tokenCount * topK)

        let probsFlat = result.routerProbs.asType(.float32).asArray(Float.self)
        var meanProbs = [Double](repeating: 0.0, count: numExperts)
        for token in 0 ..< tokenCount {
            let rowStart = token * numExperts
            for expert in 0 ..< numExperts {
                meanProbs[expert] += Double(probsFlat[rowStart + expert])
            }
        }
        for expert in 0 ..< numExperts {
            meanProbs[expert] /= Double(tokenCount)
        }
        let fractions = MoERouterTrainingCore.expertTokenFractions(expertLoads: result.expertLoads)
        let cpuAux = try MoERouterTrainingCore.switchAuxiliaryLoss(
            expertTokenFractions: fractions,
            expertMeanProbabilities: meanProbs,
            numExperts: numExperts
        )
        let mlxAux = Double(result.auxLoss.item(Float.self))
        #expect(abs(mlxAux - cpuAux) < 1e-5)
    }

    private static func makeSkewedHidden(tokenCount: Int, hiddenSize: Int, numExperts: Int) -> MLXArray {
        var host = [Float](repeating: 0.0, count: tokenCount * hiddenSize)
        for token in 0 ..< tokenCount {
            host[token * hiddenSize + (token % numExperts)] = 1.0
            host[token * hiddenSize + 4] = 1.0
        }
        return MLXArray(host, [tokenCount, hiddenSize]).asType(.float32)
    }

    private static func makeCollapsedGateWeight(
        numExperts: Int,
        hiddenSize: Int,
        diagonal: Float,
        skewWeight: Float
    ) -> MLXArray {
        var weight = [Float](repeating: 0.0, count: numExperts * hiddenSize)
        for expert in 0 ..< numExperts {
            weight[expert * hiddenSize + expert] = diagonal
        }
        weight[0 * hiddenSize + 4] = skewWeight
        return MLXArray(weight, [numExperts, hiddenSize]).asType(.float32)
    }

    @Test("DeepSeek-V3 loss-free bias updates strictly reduce load imbalance without mutating router weights")
    func lossFreeBiasReducesLoadImbalanceWithoutTouchingWeights() throws {
        let (numExperts, hiddenSize, tokenCount) = (4, 8, 64)
        let config = MoERouterTrainingConfiguration(
            hiddenSize: hiddenSize,
            numExperts: numExperts,
            topK: 1,
            scoring: .sigmoidNormalized,
            balancing: .lossFreeBias(updateRate: 0.05)
        )
        let router = try TrainableMoERouter(configuration: config)
        let gateWeight = Self.makeCollapsedGateWeight(numExperts: numExperts, hiddenSize: hiddenSize, diagonal: 0.6, skewWeight: 2.0)
        router.update(parameters: ModuleParameters.unflattened(["gate.weight": gateWeight]))
        eval(router)
        let initialGateWeight = router.gate.weight.asType(.float32).asArray(Float.self)
        let trainableKeys = Set(router.trainableParameters().flattened().map(\.0))
        #expect(!trainableKeys.contains("e_score_correction_bias"))

        let hidden = Self.makeSkewedHidden(tokenCount: tokenCount, hiddenSize: hiddenSize, numExperts: numExperts)
        let optimizer = SGD(learningRate: 0.05)
        let firstStep = try routerTrainingStep(router: router, hiddenStates: hidden, targetWeights: nil, optimizer: optimizer)
        #expect(abs(firstStep.loadImbalanceRatio - 4.0) < 1e-6)
        #expect(firstStep.expertLoads == [tokenCount, 0, 0, 0])

        var lastReport = firstStep
        for _ in 0 ..< 8 {
            lastReport = try routerTrainingStep(router: router, hiddenStates: hidden, targetWeights: nil, optimizer: optimizer)
        }
        #expect(lastReport.loadImbalanceRatio < firstStep.loadImbalanceRatio)
        #expect(abs(lastReport.loadImbalanceRatio - 1.0) < 1e-6)
        #expect(lastReport.expertLoads == [16, 16, 16, 16])

        eval(router.gate.weight)
        let finalGateWeight = router.gate.weight.asType(.float32).asArray(Float.self)
        #expect(finalGateWeight == initialGateWeight)
    }
}

extension TrainableMoERouterTests {
    @Test("Normalized LatentMoE routing weights sum to routeScale and train with targetWeights and hybrid balancing")
    func normalizedLatentMoEWeightsAndHybridTraining() throws {
        let routeScale: Float = 2.5
        let config = MoERouterTrainingConfiguration(
            hiddenSize: 16,
            numExperts: 8,
            topK: 3,
            scoring: .sigmoidNormalized,
            balancing: .hybrid(alpha: 0.02, updateRate: 0.01),
            latentDim: 6
        ).withRouteScale(routeScale)

        let (router, hidden3D) = try withRandomState(MLXRandom.RandomState(seed: 81603)) {
            let mod = try TrainableMoERouter(configuration: config)
            let x = MLXRandom.normal([2, 5, 16])
            eval(mod, x)
            return (mod, x)
        }
        let latentProj = try #require(router.latentProj)
        #expect(latentProj.weight.shape == [6, 16])
        #expect(router.gate.weight.shape == [8, 6])

        let routed = try router.route(hidden3D)
        #expect(routed.expertIndices.shape == [10, 3])
        #expect(routed.expertWeights.shape == [10, 3])
        let rowSums = routed.expertWeights.sum(axis: -1)
        eval(rowSums)
        let hostSums = rowSums.asType(.float32).asArray(Float.self)
        let allFinite = hostSums.allSatisfy(\.isFinite)
        #expect(allFinite)
        for sum in hostSums {
            #expect(abs(sum - routeScale) < 1e-4)
        }

        let initialLatent = latentProj.weight.asType(.float32).asArray(Float.self)
        let targets = MLXArray.full([2, 5, 8], values: MLXArray(Float(1.0 / 8.0), dtype: .float32), dtype: .float32)
        let optimizer = Adam(learningRate: 0.05)
        let first = try routerTrainingStep(router: router, hiddenStates: hidden3D, targetWeights: targets, optimizer: optimizer)
        var latest = first
        for _ in 0 ..< 10 {
            latest = try routerTrainingStep(router: router, hiddenStates: hidden3D, targetWeights: targets, optimizer: optimizer)
        }
        eval(latentProj.weight)
        let updatedLatent = latentProj.weight.asType(.float32).asArray(Float.self)
        #expect(updatedLatent != initialLatent)
        #expect(latest.taskLoss < first.taskLoss)
        #expect(throws: BasaltError.self) { _ = try router.route(MLXArray.zeros([16], dtype: .float32)) }
        #expect(throws: BasaltError.self) {
            _ = try routerTrainingStep(
                router: router,
                hiddenStates: hidden3D,
                targetWeights: MLXArray.zeros([2, 4, 8], dtype: .float32),
                optimizer: optimizer
            )
        }
    }
}

extension TrainableMoERouterTests {
    @Test("Differentiable valueAndGrad router training step reduces Switch aux loss from collapsed weights")
    func valueAndGradReducesAuxLossOnCollapsedWeights() throws {
        let (numExperts, hiddenSize, tokenCount) = (4, 5, 32)
        let config = MoERouterTrainingConfiguration(
            hiddenSize: hiddenSize,
            numExperts: numExperts,
            topK: 1,
            scoring: .softmax,
            balancing: .switchAuxiliaryLoss(alpha: 1.0)
        )
        let router = try TrainableMoERouter(configuration: config)
        let gateWeight = Self.makeCollapsedGateWeight(numExperts: numExperts, hiddenSize: hiddenSize, diagonal: 0.2, skewWeight: 3.0)
        router.update(parameters: ModuleParameters.unflattened(["gate.weight": gateWeight]))
        eval(router)

        let hidden = Self.makeSkewedHidden(tokenCount: tokenCount, hiddenSize: hiddenSize, numExperts: numExperts)
        let optimizer = Adam(learningRate: 0.15)
        let first = try TrainableMoERouter.routerTrainingStep(router: router, hiddenStates: hidden, targetWeights: nil, optimizer: optimizer)
        var latest = first
        for _ in 0 ..< 30 {
            latest = try TrainableMoERouter.routerTrainingStep(router: router, hiddenStates: hidden, targetWeights: nil, optimizer: optimizer)
        }
        #expect(first.auxLoss > 3.0)
        #expect(latest.auxLoss < first.auxLoss)
        #expect(latest.auxLoss < 1.5)
        #expect(latest.scoreCorrectionBias == [0.0, 0.0, 0.0, 0.0])
    }

    @Test("sigmoidNormalized with topK == 1 preserves distinct sigmoid magnitudes instead of collapsing to 1")
    func sigmoidTopOnePreservesDistinctMagnitudes() throws {
        let config = MoERouterTrainingConfiguration(
            hiddenSize: 2,
            numExperts: 2,
            topK: 1,
            scoring: .sigmoidNormalized,
            balancing: .switchAuxiliaryLoss(alpha: 0.01)
        )
        let router = try TrainableMoERouter(configuration: config)
        let identity = MLXArray([Float(1), 0, 0, 1], [2, 2])
        router.update(parameters: ModuleParameters.unflattened(["gate.weight": identity]))
        let hidden = MLXArray([Float(-2.0), -4.0, 2.0, -4.0], [2, 2])
        let routed = try router.route(hidden)
        eval(routed.expertWeights)
        let weights = routed.expertWeights.reshaped(-1).asType(.float32).asArray(Float.self)
        #expect(weights[0] < 0.25)
        #expect(weights[1] > 0.75)
        #expect(abs(weights[1] - weights[0]) > 0.5)
    }
}
