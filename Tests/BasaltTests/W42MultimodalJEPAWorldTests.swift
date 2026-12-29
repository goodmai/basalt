import Foundation
import MLX
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Multimodal visual/latent-action JEPA world model core, MLX bridge, zero-leak splitter, and 80% effective-rank gate (#1811)", .serialized)
struct W42MultimodalJEPAWorldTests {
    @Test("MultimodalJEPAWorldConfig validates dimensions, thresholds, modality enum, and Codable round-trip")
    func configValidationAndCodable() throws {
        #expect(MultimodalWorldModality.allCases == [.vision, .language, .action, .state3D])
        let config = try Self.makeTinyWorldConfig().validated()
        let encoded = try JSONEncoder().encode(config)
        let decoded = try JSONDecoder().decode(MultimodalJEPAWorldConfig.self, from: encoded)
        #expect(decoded == config)

        let minimalJSON = Data(
            """
            {
              "latentDim": 16,
              "actionDim": 4,
              "predictorHiddenDim": 24,
              "selectiveDecodeThreshold": 0.2,
              "sigRegWeight": 0.1
            }
            """.utf8
        )
        let minimalDecoded = try JSONDecoder().decode(MultimodalJEPAWorldConfig.self, from: minimalJSON)
        #expect(minimalDecoded.latentDim == 16)
        #expect(minimalDecoded.state3DDim == 6)
        #expect(minimalDecoded.minEffectiveRankRatio == 0.80)

        let invalidConfigs: [MultimodalJEPAWorldConfig] = [
            MultimodalJEPAWorldConfig { $0.latentDim = 0 },
            MultimodalJEPAWorldConfig { $0.actionDim = -1 },
            MultimodalJEPAWorldConfig { $0.state3DDim = 0 },
            MultimodalJEPAWorldConfig { $0.predictorHiddenDim = 0 },
            MultimodalJEPAWorldConfig { $0.selectiveDecodeThreshold = -0.01 },
            MultimodalJEPAWorldConfig { $0.selectiveDecodeThreshold = 2.01 },
            MultimodalJEPAWorldConfig { $0.selectiveDecodeThreshold = .nan },
            MultimodalJEPAWorldConfig { $0.sigRegWeight = -0.1 },
            MultimodalJEPAWorldConfig { $0.sigRegWeight = .infinity },
            MultimodalJEPAWorldConfig { $0.minEffectiveRankRatio = 0.0 },
            MultimodalJEPAWorldConfig { $0.minEffectiveRankRatio = 1.01 },
            MultimodalJEPAWorldConfig { $0.minEffectiveRankRatio = .nan },
            MultimodalJEPAWorldConfig { $0.visionConfig.patchSize = 0 },
        ]
        for bad in invalidConfigs {
            #expect(throws: BasaltError.self) {
                _ = try bad.validated()
            }
        }
    }

    @Test("MultimodalEffectiveRankGate rejects under-sampled matrices and passes full-rank isotropic embeddings across scales")
    func effectiveRankGateSampleBoundAndIsotropicPass() throws {
        let dim = 8
        let minCentered = try MultimodalEffectiveRankGate.minimumRequiredSamples(
            embeddingDim: dim,
            minRatio: 0.80,
            centered: true
        )
        #expect(minCentered == 8)
        let minUncentered = try MultimodalEffectiveRankGate.minimumRequiredSamples(
            embeddingDim: 10,
            minRatio: 0.80,
            centered: false
        )
        #expect(minUncentered == 8)

        let underSampled = Self.makeIsotropicEmbeddings(dim: dim).prefix(minCentered - 1).map { $0 }
        #expect(throws: BasaltError.self) {
            _ = try MultimodalEffectiveRankGate.evaluate(
                embeddings: underSampled,
                modality: .vision,
                poolingRule: "mean_patch",
                centered: true,
                minEffectiveRankRatio: 0.80
            )
        }

        let isotropic = Self.makeIsotropicEmbeddings(dim: dim)
        let passReport = try MultimodalEffectiveRankGate.evaluate(
            embeddings: isotropic,
            modality: .vision,
            poolingRule: "mean_patch",
            centered: true,
            minEffectiveRankRatio: 0.80
        )
        #expect(passReport.passed)
        #expect(passReport.modality == .vision)
        #expect(passReport.embeddingDim == dim)
        #expect(passReport.sampleCount == isotropic.count)
        #expect(passReport.poolingRule == "mean_patch")
        #expect(passReport.centered)
        #expect(Swift.abs(passReport.effectiveRank - Double(dim)) < 1e-6)
        #expect(passReport.rankRatio >= 0.80)

        let scaledHuge = isotropic.map { row in row.map { $0 * 1e150 } }
        let hugeReport = try MultimodalEffectiveRankGate.evaluate(
            embeddings: scaledHuge,
            modality: .action,
            centered: true,
            minEffectiveRankRatio: 0.80
        )
        #expect(hugeReport.passed)
        #expect(Swift.abs(hugeReport.rankRatio - 1.0) < 1e-6)
    }

    @Test("MultimodalEffectiveRankGate fails closed on rank-1 collapsed, constant, non-finite, and malformed inputs")
    func effectiveRankGateCollapseAndFailClosed() throws {
        let dim = 8
        let isotropic = Self.makeIsotropicEmbeddings(dim: dim)
        let collapsedRank1 = Self.makeRankOneEmbeddings(sampleCount: 16, dim: dim)
        let rank1Report = try MultimodalEffectiveRankGate.evaluate(
            embeddings: collapsedRank1,
            modality: .language,
            poolingRule: "cls",
            centered: true,
            minEffectiveRankRatio: 0.80
        )
        #expect(!rank1Report.passed)
        #expect(Swift.abs(rank1Report.effectiveRank - 1.0) < 1e-6)
        #expect(Swift.abs(rank1Report.rankRatio - (1.0 / Double(dim))) < 1e-6)

        let constant = Array(repeating: Array(repeating: 3.5, count: dim), count: 16)
        let constantReport = try MultimodalEffectiveRankGate.evaluate(
            embeddings: constant,
            modality: .state3D,
            centered: true,
            minEffectiveRankRatio: 0.80
        )
        #expect(!constantReport.passed)
        #expect(constantReport.effectiveRank == 0.0)
        #expect(constantReport.rankRatio == 0.0)

        var withNaN = isotropic
        withNaN[0][0] = .nan
        let nanReport = try MultimodalEffectiveRankGate.evaluate(
            embeddings: withNaN,
            modality: .vision,
            centered: true,
            minEffectiveRankRatio: 0.80
        )
        #expect(!nanReport.passed)
        #expect(nanReport.effectiveRank == 0.0)
        #expect(nanReport.rankRatio == 0.0)

        #expect(throws: BasaltError.self) {
            _ = try MultimodalEffectiveRankGate.evaluate(embeddings: [], modality: .vision)
        }
        #expect(throws: BasaltError.self) {
            _ = try MultimodalEffectiveRankGate.evaluate(embeddings: isotropic, modality: .vision, poolingRule: "   ")
        }
    }
}

extension W42MultimodalJEPAWorldTests {
    @Test("MultimodalDatasetSplitter splits episode and sourceAsset connected components before generating adjacent windows with zero leakage")
    func zeroLeakageEpisodeAndAssetSplitter() throws {
        let episodes = Self.makeConnectedEpisodes()
        let splitA = try MultimodalDatasetSplitter.split(
            episodes: episodes,
            windowLength: 4,
            stride: 2,
            evalFraction: 0.35,
            seed: 42
        )
        let splitB = try MultimodalDatasetSplitter.split(
            episodes: episodes,
            windowLength: 4,
            stride: 2,
            evalFraction: 0.35,
            seed: 42
        )
        #expect(splitA == splitB)
        #expect(!splitA.train.isEmpty)
        #expect(!splitA.eval.isEmpty)
        #expect(MultimodalDatasetSplitter.hasZeroLeakage(splitA))

        let trainEpisodes = Set(splitA.train.map(\.episodeID))
        let evalEpisodes = Set(splitA.eval.map(\.episodeID))
        let trainAssets = Set(splitA.train.map(\.sourceAssetID))
        let evalAssets = Set(splitA.eval.map(\.sourceAssetID))
        #expect(trainEpisodes.isDisjoint(with: evalEpisodes))
        #expect(trainAssets.isDisjoint(with: evalAssets))

        let labGroupInTrain = trainEpisodes.contains("ep3") && trainEpisodes.contains("ep4")
            && trainAssets.contains("asset_labA") && trainAssets.contains("asset_labB")
        let labGroupInEval = evalEpisodes.contains("ep3") && evalEpisodes.contains("ep4")
            && evalAssets.contains("asset_labA") && evalAssets.contains("asset_labB")
        #expect(labGroupInTrain != labGroupInEval)
    }

    @Test("MultimodalDatasetSplitter preserves zero leakage on single component and rejects invalid split arguments")
    func splitterEdgeCasesAndValidation() throws {
        let singleAsset = [
            MultimodalEpisodeSample(episodeID: "only_a", sourceAssetID: "shared_scene", frameCount: 8),
            MultimodalEpisodeSample(episodeID: "only_b", sourceAssetID: "shared_scene", frameCount: 8),
        ]
        let singleSplit = try MultimodalDatasetSplitter.split(episodes: singleAsset, windowLength: 4, stride: 2)
        #expect(!singleSplit.train.isEmpty)
        #expect(singleSplit.eval.isEmpty)
        #expect(MultimodalDatasetSplitter.hasZeroLeakage(singleSplit))

        #expect(throws: BasaltError.self) {
            _ = try MultimodalDatasetSplitter.split(episodes: singleAsset, windowLength: 0)
        }
        #expect(throws: BasaltError.self) {
            _ = try MultimodalDatasetSplitter.split(episodes: singleAsset, windowLength: 4, evalFraction: 1.0)
        }
        #expect(throws: BasaltError.self) {
            let bad = [MultimodalEpisodeSample(episodeID: "", sourceAssetID: "a", frameCount: 5)]
            _ = try MultimodalDatasetSplitter.split(episodes: bad, windowLength: 4)
        }
        #expect(throws: BasaltError.self) {
            let bad = [MultimodalEpisodeSample(episodeID: "e", sourceAssetID: "a", frameCount: 5, jointActionLabels: ["x": .nan])]
            _ = try MultimodalDatasetSplitter.split(episodes: bad, windowLength: 4)
        }
    }

    @Test("SelectiveDecodingGate triggers deterministically on initial frame, cosine change, or action surprise and rejects invalid inputs")
    func selectiveDecodingGateTransitions() throws {
        let config = Self.makeTinyWorldConfig()
        let gate = SelectiveDecodingGate(config: config, actionSurpriseThreshold: 0.50)

        let initial = try gate.evaluate(previousLatent: nil, currentLatent: [1.0, 0.0, 0.0, 0.0])
        #expect(initial.shouldDecode)
        #expect(initial.triggerReason == "initial_frame")

        let quiet = try gate.evaluate(
            previousLatent: [1.0, 0.0, 0.0, 0.0],
            currentLatent: [0.99, 0.05, 0.0, 0.0],
            actionSurprise: 0.1
        )
        #expect(!quiet.shouldDecode)
        #expect(quiet.cosineChange < Double(config.selectiveDecodeThreshold))
        #expect(quiet.triggerReason == "below_threshold")

        let shifted = try gate.evaluate(
            previousLatent: [1.0, 0.0, 0.0, 0.0],
            currentLatent: [0.0, 1.0, 0.0, 0.0],
            actionSurprise: 0.1
        )
        #expect(shifted.shouldDecode)
        #expect(Swift.abs(shifted.cosineChange - 1.0) < 1e-9)
        #expect(shifted.triggerReason == "cosine_change")

        let surprised = try gate.evaluate(
            previousLatent: [1.0, 0.0, 0.0, 0.0],
            currentLatent: [1.0, 0.0, 0.0, 0.0],
            actionSurprise: 0.75
        )
        #expect(surprised.shouldDecode)
        #expect(surprised.triggerReason == "action_surprise")

        let both = try gate.evaluate(
            previousLatent: [1.0, 0.0, 0.0, 0.0],
            currentLatent: [-1.0, 0.0, 0.0, 0.0],
            actionSurprise: 0.90
        )
        #expect(both.shouldDecode)
        #expect(Swift.abs(both.cosineChange - 2.0) < 1e-9)
        #expect(both.triggerReason == "cosine_and_action_surprise")

        #expect(throws: BasaltError.self) {
            _ = try gate.evaluate(previousLatent: [1.0, 0.0], currentLatent: [1.0, 0.0, 0.0])
        }
        #expect(throws: BasaltError.self) {
            _ = try gate.evaluate(previousLatent: [1.0, .nan], currentLatent: [1.0, 0.0])
        }
    }
}

extension W42MultimodalJEPAWorldTests {
    @Test("MultimodalJEPAWorldModel runs tiny MLX forward pass, action-conditioned latent prediction, FP32 SIGReg isotropic loss, and action-sequence planning")
    func mlxForwardPassSigRegAndPlanning() throws {
        let config = Self.makeTinyWorldConfig()
        let model = try withRandomState(MLXRandom.RandomState(seed: 1811)) {
            try MultimodalJEPAWorldModel(config: config)
        }
        let frames = MLXRandom.normal([2, 16, 16, 3], dtype: .float32, key: MLXRandom.key(101))
        let actionA = MLXRandom.normal([2, config.actionDim], dtype: .float32, key: MLXRandom.key(102))
        let actionB = actionA + MLXArray(Float(2.5))
        let state3D = MLXRandom.normal([2, config.state3DDim], dtype: .float32, key: MLXRandom.key(103))
        MLX.eval(frames, actionA, actionB, state3D)

        let visualLatents = try model.encodeVisual(frames)
        let nextA = try model.predictNextLatent(stateLatent: visualLatents, actionVector: actionA, state3DVector: nil)
        let nextB = try model.predictNextLatent(stateLatent: visualLatents, actionVector: actionB, state3DVector: nil)
        let nextWith3D = try model.predictNextLatent(stateLatent: visualLatents, actionVector: actionA, state3DVector: state3D)
        let textAligned = try model.projectToTextSpace(nextA)
        let lossPred = try model.sigRegIsotropicLoss(nextA)
        MLX.eval(visualLatents, nextA, nextB, nextWith3D, textAligned, lossPred)

        #expect(visualLatents.shape == [2, config.latentDim])
        #expect(nextA.shape == [2, config.latentDim])
        #expect(nextWith3D.shape == [2, config.latentDim])
        #expect(textAligned.shape == [2, config.latentDim])
        #expect(visualLatents.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(nextA.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(nextWith3D.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(textAligned.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(lossPred.item(Float.self).isFinite && lossPred.item(Float.self) >= 0.0)

        let actionDiff = MLX.abs(nextA - nextB).max().item(Float.self)
        let state3DDiff = MLX.abs(nextA - nextWith3D).max().item(Float.self)
        #expect(actionDiff > 1e-4)
        #expect(state3DDiff > 1e-4)

        try Self.verifyPlanningAndIsotropyBridge(model: model, initialLatent: visualLatents[0 ..< 1, 0...])
    }

    @Test("MultimodalJEPAWorldModel validates tensor shapes and dtypes before MLX dispatch")
    func mlxBridgeValidationGuards() throws {
        let config = Self.makeTinyWorldConfig()
        let model = try MultimodalJEPAWorldModel(config: config)
        let goodState = MLXArray.zeros([2, config.latentDim], dtype: .float32)
        let badAction = MLXArray.zeros([2, config.actionDim + 1], dtype: .float32)
        let wrongBatchAction = MLXArray.zeros([3, config.actionDim], dtype: .float32)
        let intState = MLXArray.zeros([2, config.latentDim], dtype: .int32)
        let singleRow = MLXArray.zeros([1, config.latentDim], dtype: .float32)

        #expect(throws: BasaltError.self) {
            _ = try model.predictNextLatent(stateLatent: goodState, actionVector: badAction)
        }
        #expect(throws: BasaltError.self) {
            _ = try model.predictNextLatent(stateLatent: goodState, actionVector: wrongBatchAction)
        }
        #expect(throws: BasaltError.self) {
            _ = try model.predictNextLatent(stateLatent: intState, actionVector: MLXArray.zeros([2, config.actionDim], dtype: .float32))
        }
        #expect(throws: BasaltError.self) {
            _ = try model.sigRegIsotropicLoss(singleRow)
        }
        #expect(throws: BasaltError.self) {
            let underSampled = MLXArray.zeros([5, config.latentDim], dtype: .float32)
            _ = try model.auditEffectiveRank(latents: underSampled, modality: .vision)
        }
    }
}

extension W42MultimodalJEPAWorldTests {
    private static func makeTinyWorldConfig() -> MultimodalJEPAWorldConfig {
        MultimodalJEPAWorldConfig {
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
            $0.state3DDim = 6
            $0.predictorHiddenDim = 12
            $0.selectiveDecodeThreshold = 0.15
            $0.sigRegWeight = 0.05
            $0.minEffectiveRankRatio = 0.80
        }
    }

    private static func makeConnectedEpisodes() -> [MultimodalEpisodeSample] {
        [
            MultimodalEpisodeSample(episodeID: "ep1", sourceAssetID: "asset_kitchen", frameCount: 10, jointActionLabels: ["arm": 0.2]),
            MultimodalEpisodeSample(episodeID: "ep2", sourceAssetID: "asset_kitchen", frameCount: 8, jointActionLabels: ["arm": 0.4]),
            MultimodalEpisodeSample(episodeID: "ep3", sourceAssetID: "asset_labA", frameCount: 9),
            MultimodalEpisodeSample(episodeID: "ep3", sourceAssetID: "asset_labB", frameCount: 7),
            MultimodalEpisodeSample(episodeID: "ep4", sourceAssetID: "asset_labB", frameCount: 8),
            MultimodalEpisodeSample(episodeID: "ep5", sourceAssetID: "asset_office", frameCount: 10),
            MultimodalEpisodeSample(episodeID: "ep6", sourceAssetID: "asset_hall", frameCount: 8),
            MultimodalEpisodeSample(episodeID: "ep7", sourceAssetID: "asset_yard", frameCount: 6),
        ]
    }

    private static func makeIsotropicEmbeddings(dim: Int) -> [[Double]] {
        let scale = Foundation.sqrt(Double(2 * dim - 1) / 2.0)
        var rows: [[Double]] = []
        rows.reserveCapacity(2 * dim)
        for index in 0 ..< dim {
            var pos = Array(repeating: 0.0, count: dim)
            var neg = Array(repeating: 0.0, count: dim)
            pos[index] = scale
            neg[index] = -scale
            rows.append(pos)
            rows.append(neg)
        }
        return rows
    }

    private static func makeRankOneEmbeddings(sampleCount: Int, dim: Int) -> [[Double]] {
        var rows: [[Double]] = []
        rows.reserveCapacity(sampleCount)
        for sample in 0 ..< sampleCount {
            let factor = Double(sample + 1)
            rows.append((0 ..< dim).map { col in factor * Double(col + 1) })
        }
        return rows
    }

    private static func verifyPlanningAndIsotropyBridge(
        model: MultimodalJEPAWorldModel,
        initialLatent: MLXArray
    ) throws {
        let dim = model.config.latentDim
        let isoRows = makeIsotropicEmbeddings(dim: dim)
        let isoFlat = isoRows.flatMap { $0.map(Float.init) }
        let isoMLX = MLXArray(isoFlat).reshaped(isoRows.count, dim)
        let collapsedMLX = MLXArray(makeRankOneEmbeddings(sampleCount: 16, dim: dim).flatMap { $0.map(Float.init) })
            .reshaped(16, dim)
        let isoLoss = try model.sigRegIsotropicLoss(isoMLX)
        let collapsedLoss = try model.sigRegIsotropicLoss(collapsedMLX)
        MLX.eval(isoLoss, collapsedLoss)
        #expect(isoLoss.item(Float.self) < 1e-4)
        #expect(collapsedLoss.item(Float.self) > 0.1)

        let isoAudit = try model.auditEffectiveRank(latents: isoMLX, modality: .vision)
        let collapsedAudit = try model.auditEffectiveRank(latents: collapsedMLX, modality: .vision)
        #expect(isoAudit.passed)
        #expect(isoAudit.rankRatio >= 0.80)
        #expect(!collapsedAudit.passed)

        let candidates = MLXRandom.normal([3, 2, model.config.actionDim], dtype: .float32, key: MLXRandom.key(205))
        MLX.eval(candidates)
        let step0 = try model.predictNextLatent(stateLatent: initialLatent, actionVector: candidates[1 ..< 2, 0, 0...])
        let goalLatent = try model.predictNextLatent(stateLatent: step0, actionVector: candidates[1 ..< 2, 1, 0...])
        MLX.eval(goalLatent)

        let planned = try model.planActionSequence(
            initialLatent: initialLatent,
            candidateActions: candidates,
            goalLatent: goalLatent
        )
        #expect(planned.bestIndex == 1)
        #expect(planned.energy.isFinite && planned.energy < 1e-5)

        let tied = MLX.broadcast(candidates[0 ..< 1, 0, 0...], to: [3, model.config.actionDim])
        let tiedPlan = try model.planActionSequence(
            initialLatent: initialLatent,
            candidateActions: tied,
            goalLatent: goalLatent
        )
        #expect(tiedPlan.bestIndex == 0)
        #expect(tiedPlan.energy.isFinite)
    }
}

extension W42MultimodalJEPAWorldTests {
    @Test("Window positions are bounded by the episode even at the last representable stride")
    func extremeWindowArithmetic() throws {
        func starts(_ frames: Int, _ length: Int, _ stride: Int) throws -> [Int] {
            let sample = MultimodalEpisodeSample(episodeID: "clip", sourceAssetID: "asset", frameCount: frames)
            let split = try MultimodalDatasetSplitter.split(episodes: [sample], windowLength: length, stride: stride)
            return split.train.map(\.startIndex)
        }
        #expect(try starts(8, 2, Int.max) == [0])
        #expect(try starts(Int.max, Int.max, Int.max) == [0])
        #expect(try starts(Int.max, 2, Int.max - 2) == [0, Int.max - 2])
        #expect(try starts(8, 3, 2) == [0, 2, 4])
        #expect(throws: BasaltError.self) { _ = try starts(Int.max, 1, 1) }
    }

    @Test("Full rank keeps the exact dimension and rejects an unrepresentable centered sample count")
    func sampleCountRepresentability() throws {
        let uncentered = try MultimodalEffectiveRankGate.minimumRequiredSamples(embeddingDim: .max, minRatio: 1, centered: false)
        let centered = try MultimodalEffectiveRankGate.minimumRequiredSamples(embeddingDim: Int.max - 1, minRatio: 1)
        #expect(uncentered == Int.max)
        #expect(centered == Int.max)
        #expect(throws: BasaltError.self) {
            _ = try MultimodalEffectiveRankGate.minimumRequiredSamples(embeddingDim: .max, minRatio: 1)
        }
    }

    @Test("Reject invalid tensor geometry before allocating visual and multimodal projections")
    func oversizedWorldGeometry() throws {
        let worlds = [
            MultimodalJEPAWorldConfig { $0.visionConfig.frameCount = .max },
            MultimodalJEPAWorldConfig { $0.visionConfig.inChannels = .max },
            MultimodalJEPAWorldConfig { $0.visionConfig.encoderLayers = .max },
            MultimodalJEPAWorldConfig { $0.visionConfig.embedDim = Int(Int32.max) - 1 },
            MultimodalJEPAWorldConfig { $0.actionDim = Int(Int32.max) + 1 },
            MultimodalJEPAWorldConfig { $0.latentDim = Int(Int32.max) },
        ]
        for world in worlds {
            let roundTrip = try JSONDecoder().decode(MultimodalJEPAWorldConfig.self, from: JSONEncoder().encode(world))
            #expect(throws: BasaltError.self) { _ = try roundTrip.validated() }
        }
        #expect(worlds[0].visionConfig.totalPatches == 0)
        #expect(worlds[1].visionConfig.patchInputDim == 0)
    }
}
