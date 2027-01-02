import BasaltEnvs
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltSolver
@testable import BasaltSolverMLX

private final class W58D9QuantizedProbeModule: Module {
    @ModuleInfo(key: "nf4") var nf4: Linear
    @ModuleInfo(key: "dense") var dense: Linear

    override init() {
        let w = MLXRandom.normal([32, 64], dtype: .float32, key: MLXRandom.key(5801)) * 0.2
        self._nf4.wrappedValue = NF4Linear(dense: w, bias: nil, groupSize: 32)
        self._dense.wrappedValue = Linear(weight: w, bias: nil)
        super.init()
        eval(self)
    }
}

private final class W58D9GemmaQuantEmbedModule: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo(key: "pre_feedforward_layernorm") var preFFNorm: RMSNorm

    init(vocabSize: Int = 64, hiddenDim: Int = 128) {
        let dense = Embedding(embeddingCount: vocabSize, dimensions: hiddenDim)
        self._embedTokens.wrappedValue = QuantizedEmbedding(dense, groupSize: 32, bits: 4, mode: .affine)
        self._preFFNorm.wrappedValue = RMSNorm(dimensions: hiddenDim)
        super.init()
        eval(self)
    }
}

@Suite("W58 D9 JEPA, Training, Adapters & Solver Defect Regressions", .serialized)
struct W58D9JEPATrainingDefectTests {
    @Test("QuantizedREDLinear preserves NVFP4 globalScale in materializeDeltaWeight and fused")
    func quantizedREDLinearPreservesNVFP4GlobalScale() throws {
        let denseW = MLXRandom.normal([32, 64], dtype: .float32, key: MLXRandom.key(5802)) * 0.25
        let bias = MLXRandom.normal([32], dtype: .float32, key: MLXRandom.key(5803)) * 0.05
        let (wq, sc, gs) = WeightConverter.quantizedNVFP4(denseW.asType(.bfloat16))
        let qMod = QuantizedLinear(
            weight: wq, bias: bias.asType(.bfloat16), scales: sc, biases: nil,
            groupSize: 16, bits: 4, mode: .nvfp4, globalScale: gs
        )
        let red = try QuantizedREDLinear(linear: qMod, config: REDConfig())
        red.update(parameters: .unflattened([
            "l_scale": MLXArray.full([32], values: MLXArray(Float(1.5)), dtype: .float32),
            "l_bias": MLXArray.full([32], values: MLXArray(Float(0.05)), dtype: .float32),
        ]))
        eval(red)
        let expectedDelta = Float(0.5) * SpectralLoRAMath.baseDenseWeight(of: qMod)
        let actualDelta = red.materializeDeltaWeight()
        let deltaErr = abs(actualDelta - expectedDelta).max()
        eval(deltaErr)
        #expect(deltaErr.item(Float.self) < 1e-4)

        let probe = MLXRandom.normal([2, 64], dtype: .bfloat16, key: MLXRandom.key(5804)) * 0.3
        let fused = try #require(red.fused() as? QuantizedLinear)
        let liveOut = red(probe).asType(.float32)
        let fusedOut = fused(probe).asType(.float32)
        let outErr = abs(fusedOut - liveOut).max()
        eval(outErr)
        #expect(outErr.item(Float.self) < 0.25)
    }

    @Test("QuantizedSwitchSpectralLoRALinear QDoRA and QuantizedQALoRASwitchLinear handle NVFP4 per-expert globalScale")
    func switchAdaptersHandleNVFP4PerExpertGlobalScale() throws {
        let denseW = MLXRandom.normal([3, 32, 64], dtype: .float32, key: MLXRandom.key(5805)) * 0.25
        let (wq, sc, gs) = WeightConverter.quantizedNVFP4(denseW.asType(.bfloat16))
        let qsw = QuantizedSwitchLinear(
            weight: wq, scales: sc, biases: nil, bias: nil,
            inputDims: 64, outputDims: 32, numExperts: 3,
            groupSize: 16, bits: 4, mode: .nvfp4, globalScale: gs
        )
        let x = MLXRandom.normal([2, 1, 1, 64], dtype: .bfloat16, key: MLXRandom.key(5806)) * 0.2
        let indices = MLXArray([UInt32(0), 2], [2, 1])

        let qdora = try QuantizedSwitchSpectralLoRALinear(
            switchLinear: qsw,
            config: MoEHybridPEFTConfig(kind: .qdora, rank: 4, scale: 4.0)
        )
        let liveDoRA = qdora(x, indices).asType(.float32)
        let fusedDoRA = try #require(qdora.fused() as? QuantizedSwitchLinear)
        let fusedDoRAOut = fusedDoRA(x, indices).asType(.float32)
        eval(liveDoRA, fusedDoRAOut)
        #expect(liveDoRA.shape == [2, 1, 1, 32])
        #expect(liveDoRA.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(fusedDoRA.globalScale?.shape == [3])
        #expect(fusedDoRAOut.asArray(Float.self).allSatisfy { $0.isFinite })

        let qa = try QuantizedQALoRASwitchLinear(
            switchLinear: qsw,
            config: QALoRASwitchConfig(rank: 4, groupSize: 32, scale: 4.0)
        )
        qa.update(parameters: .unflattened([
            "lora_b": MLXArray.full([3, 4, 32], values: MLXArray(Float(0.05)), dtype: .bfloat16),
        ]))
        let liveQA = qa(x, indices).asType(.float32)
        let fusedQA = try #require(qa.fused() as? QuantizedSwitchLinear)
        let fusedQAOut = fusedQA(x, indices).asType(.float32)
        let qaErr = abs(fusedQAOut - liveQA).max()
        eval(qaErr)
        #expect(fusedQA.globalScale?.shape == [3])
        #expect(qaErr.item(Float.self) < 0.35)
    }

    @Test("QuantizedEmbedding logical width and NF4 quantized exclusions hold across readout, ULMFiT, QKClip, and InjectedBiasLoader")
    func quantizedEmbeddingWidthAndNF4Exclusions() throws {
        let gemma = W58D9GemmaQuantEmbedModule(vocabSize: 64, hiddenDim: 128)
        let readout = try ChunkedVarlenTrainingSupport.extractReadout(of: gemma)
        let expectedScale = Float(128).squareRoot()
        let actualScale = try #require(readout.embedScale)
        #expect(Swift.abs(actualScale - expectedScale) < 1e-4)

        let probe = W58D9QuantizedProbeModule()
        #expect(FullRankTrainer.isQuantizedModule(probe.nf4))
        #expect(!QKClipController.isPlainDenseProjection(probe.nf4))
        #expect(QKClipController.isPlainDenseProjection(probe.dense))

        probe.unfreeze()
        PHMAdapterApplicator.reFreezeQuantizedModules(in: probe)
        let afterRefreezeKeys = Set(probe.trainableParameters().flattened().map(\.0))
        #expect(!afterRefreezeKeys.contains("nf4.weight"))
        #expect(afterRefreezeKeys.contains("dense.weight"))

        let ulmfit = ULMFiTController(config: ULMFiTConfig(), layerCount: 2, totalSteps: 4, baseLearningRate: 1e-3)
        ulmfit.applyDepthMask(to: probe, minDepth: 0, peftKeys: nil)
        let afterULMFiTKeys = Set(probe.trainableParameters().flattened().map(\.0))
        #expect(!afterULMFiTKeys.contains("nf4.weight"))
        #expect(afterULMFiTKeys.contains("dense.weight"))

        try InjectedBiasLoader.installInjectedBiases(biasKeys: ["nf4.bias", "dense.bias"], in: probe)
        #expect(probe.nf4 is NF4Linear)
        #expect(probe.dense.bias != nil)
    }

    @Test("REPA l2Normalize, PHOTONStepJEPA cosineSimilarity, and SolverMath l2Normalize yield finite zero-row VJP gradients")
    func zeroRowL2AndCosineVJPGradientsAreFinite() {
        let x = MLXArray([Float(0), 0, 0, 0, 1, 2, 3, 4], [2, 4])
        let target = MLXArray([Float(1), 0, 0, 0, 0, 1, 0, 0], [2, 4])

        let repaGrad = valueAndGrad { (inputs: [MLXArray]) -> [MLXArray] in
            [REPAAlignmentLoss.l2Normalize(inputs[0]).sum()]
        }([x]).1[0]
        let photonGrad = valueAndGrad { (inputs: [MLXArray]) -> [MLXArray] in
            [PHOTONStepJEPA.cosineSimilarity(inputs[0], target).sum()]
        }([x]).1[0]
        let solverGrad = valueAndGrad { (inputs: [MLXArray]) -> [MLXArray] in
            [SolverMath.l2Normalize(inputs[0]).sum()]
        }([x]).1[0]

        eval(repaGrad, photonGrad, solverGrad)
        #expect(repaGrad.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(photonGrad.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(solverGrad.asArray(Float.self).allSatisfy { $0.isFinite })
    }
}

extension W58D9JEPATrainingDefectTests {
    @Test("StepJEPA rank collapse guard fails closed on nil, non-positive, or non-finite beforeRank or afterRank")
    func stepJEPACollapseGuardFailsClosed() {
        #expect(StepJEPATrainSupport.evaluateRankCollapseGuard(beforeRank: 4.0, afterRank: nil))
        #expect(StepJEPATrainSupport.evaluateRankCollapseGuard(beforeRank: 4.0, afterRank: .nan))
        #expect(StepJEPATrainSupport.evaluateRankCollapseGuard(beforeRank: 4.0, afterRank: 1.5))
        #expect(!StepJEPATrainSupport.evaluateRankCollapseGuard(beforeRank: 4.0, afterRank: 3.0))
        #expect(StepJEPATrainSupport.evaluateRankCollapseGuard(beforeRank: nil, afterRank: nil))
        #expect(StepJEPATrainSupport.evaluateRankCollapseGuard(beforeRank: nil, afterRank: 4.0))
        #expect(StepJEPATrainSupport.evaluateRankCollapseGuard(beforeRank: .nan, afterRank: 4.0))
        #expect(StepJEPATrainSupport.evaluateRankCollapseGuard(beforeRank: 0.0, afterRank: 4.0))
    }

    @Test("VisionJEPAModel trainingStep materializes lazy predictor params and restores training mode")
    func visionJEPATrainingStepMaterializesAndRestoresTraining() throws {
        let cfg = VisionJEPAConfiguration {
            $0.inChannels = 3
            $0.frameCount = 1
            $0.imageHeight = 16
            $0.imageWidth = 16
            $0.patchSize = 8
            $0.tubeletSize = 1
            $0.embedDim = 16
            $0.predictorDim = 8
            $0.numHeads = 2
            $0.encoderLayers = 1
            $0.predictorLayers = 1
        }
        let model = try withRandomState(MLXRandom.RandomState(seed: 5810)) {
            try VisionJEPAModel(config: cfg)
        }
        model.train(false)
        let input = MLXRandom.normal([2, 16, 16, 3], dtype: .float32, key: MLXRandom.key(5811))
        let plan = VisionJEPAMaskPlan(contextIndices: [0, 1], targetIndices: [2, 3])
        let optimizer = AdamW(learningRate: 1e-3)
        let step = try model.trainingStep(input: input, maskPlan: plan, optimizer: optimizer)
        #expect(step.totalLoss.isFinite)
        #expect(step.predictionLoss.isFinite)
        #expect(!model.training)
    }

    @Test("SparseTokenRowTrainer pads short resident sequences to width >= 8 and preserves training flag")
    func sparseTokenRowShortSequencePadding() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let config = SparseTokenRowTrainConfig(learningRate: 1e-2, iterations: 3, maxRowGradNorm: 1.0)
        let result = try SparseTokenRowTrainer.trainResident(
            model: model,
            sequences: [[10, 20, 21]],
            activeTokenIds: [20, 21],
            config: config,
            scope: .both,
            revertAfter: true
        )
        #expect(result.losses.count == 3)
        #expect(result.losses.allSatisfy { $0.isFinite })
        #expect(!model.training)
    }

    @Test("Solver Phase 2 and Phase 3 KL losses guard zero-mass slots, preserve NaN, and handle extreme negative logits")
    func solverKLDGuardsZeroMassAndPreservesNaN() {
        let mask = MLXArray([true, true, false]).reshaped(1, 3)
        let teacherZeroMass = MLXArray([Float(0.0), -Float.infinity, 0.0]).reshaped(1, 3)
        let studentExtreme = MLXArray([Float(0.0), -Float.infinity, 0.0]).reshaped(1, 3)
        let klZeroMass = SolverPhaseTwoTrainer.maskedPolicyKL(
            studentLogits: studentExtreme, teacherLogits: teacherZeroMass, legalBoolMask: mask
        )
        let klGrad = valueAndGrad { (inputs: [MLXArray]) -> [MLXArray] in
            [SolverPhaseTwoTrainer.maskedPolicyKL(studentLogits: inputs[0], teacherLogits: teacherZeroMass, legalBoolMask: mask)]
        }([MLXArray([Float(0.5), -200.0, 0.0]).reshaped(1, 3)]).1[0]
        eval(klZeroMass, klGrad)
        #expect(klZeroMass.item(Float.self).isFinite)
        #expect(klGrad.asArray(Float.self).allSatisfy { $0.isFinite })

        let studentNaN = MLXArray([Float(0.0), Float.nan, 0.0]).reshaped(1, 3)
        let klNaN = SolverPhaseTwoTrainer.maskedPolicyKL(
            studentLogits: studentNaN, teacherLogits: teacherZeroMass, legalBoolMask: mask
        )
        eval(klNaN)
        #expect(klNaN.item(Float.self).isNaN)

        let extremeLogits = MLXArray([Float(-2e9), Float(-2e9 - 1.0), Float(0.0)]).reshaped(1, 3)
        let extremeLogProbs = SolverPhaseTwoTrainer.maskedLogProbs(logits: extremeLogits, legalBoolMask: mask)
        let probSum = MLX.sum(MLX.where(mask, MLX.exp(extremeLogProbs), MLXArray(Float(0))), axis: -1)
        eval(extremeLogProbs, probSum)
        #expect(Swift.abs(probSum.item(Float.self) - 1.0) < 1e-4)

        let regulator = DepthRegulatorModule(config: DepthRegulatorConfig(bias: -0.5, sigmaD: 0.6))
        let feats = MLXArray([Float(1), 0, 0, 0, 0, 1, 0, 0], [2, 4])
        let allowed = MLXArray([true, true, true, false, false, false, true, true, true, false, false, false], [2, 6])
        let teacherP = MLXArray([Float(1.0), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], [2, 6])
        let loss3 = SolverPhaseThreeTrainer.trainDepthStep(
            regulator: regulator,
            optimizer: AdamW(learningRate: 1e-3),
            batch: SolverPhaseThreeTrainer.StepBatch(
                features: feats, allowedMask: allowed, chosenBins: MLXArray([Int32(0), 1]),
                advantages: MLXArray([Float(1.0), -0.5]), teacherProbs: teacherP
            )
        )
        #expect(loss3.isFinite)
        #expect(regulator.weights.asArray(Float.self).allSatisfy { $0.isFinite })
    }

    @Test("LAJEPAMPCPlanner and UCI Chess score/timeout guard integer overflow")
    func plannerAndUCIOverflowGuards() async throws {
        let overflowingPlanner = LAJEPAMPCPlanner {
            $0.populationSize = Int.max
            $0.horizon = 4
        }
        #expect(throws: BasaltError.self) {
            _ = try overflowingPlanner.validated()
        }

        let predictor = try LAJEPAWorldPredictor(latentDim: 4, actionDim: 8, textDim: 4, hiddenDim: 8)
        let hugeRollout = LAJEPAMPCPlanner {
            $0.populationSize = 1 << 20
            $0.horizon = 1 << 12
            $0.eliteCount = 1
        }
        let z0 = MLXArray.zeros([1, 4], dtype: .float32)
        #expect(throws: BasaltError.self) {
            _ = try hugeRollout.plan(predictor: predictor, initialLatent: z0, goalLatent: z0, seed: 7)
        }

        #expect(UCIChessScore.mate(Int.min).centipawnEquivalent() == -1)
        #expect(UCIChessScore.mate(Int.max).centipawnEquivalent() == 1)
        #expect(UCIChessScore.mate(-3).centipawnEquivalent() == -29_700)

        let transport = UCIChessScriptedTransport { cmd in
            if cmd == "uci" { return ["id name stub", "uciok"] }
            if cmd == "isready" { return ["readyok"] }
            if cmd.hasPrefix("go ") { return ["bestmove e2e4"] }
            return []
        }
        let engine = ExternalUCIChessEngine(transport: transport)
        defer { await engine.close() }
        let reply = try await engine.analyze(position: Chess(), limits: UCIChessSearchLimits(moveTimeMs: Int.max))
        #expect(reply.bestMove == "e2e4")
    }
}

extension W58D9JEPATrainingDefectTests {
    @Test("ChessSPRTArena passes coherent milliseconds into LichessGameClock, rejects overflowing TC, and RapidChessPolicy guards Int.max arithmetic")
    func sprtArenaClockUnitsOverflowRejectionAndRapidPolicyBounds() async throws {
        var cfg180 = ChessArenaMatchConfig(maxBoards: 1)
        cfg180.timeControl = LichessTimeControlSpec(initialSeconds: 180, incrementSeconds: 2)
        let req = try ChessSPRTArena.makeRequest(
            gameId: "g1", position: Chess(), movesUCI: [], aIsWhite: true, config: cfg180, ply: 0
        )
        #expect(req.clockConfig == LichessGameClock(initial: 180_000, increment: 2_000))
        #expect(req.state.wtime == 180_000 && req.state.winc == 2_000)

        let budget = SolverResourceBudget(totalFlops: 1_000_000, flopsBase: 1_000, flopsPerSim: 500)
        let withClock = LichessClockBridge.allocateMove(for: req, budget: budget)
        let stateOnly = LichessClockBridge.allocateMove(
            state: req.state, clockConfig: nil, botIsWhite: true, ply: 0, budget: budget
        )
        #expect(withClock == stateOnly)
        #expect(withClock.softMilliseconds > 2_500)

        let stub = ExternalUCIChessEngine(transport: UCIChessScriptedTransport { _ in [] })
        defer { await stub.close() }
        for overflowTC in [
            LichessTimeControlSpec(initialSeconds: Int.max, incrementSeconds: 0),
            LichessTimeControlSpec(initialSeconds: 60, incrementSeconds: Int.max),
        ] {
            #expect(throws: UCIChessError.self) {
                _ = try ChessSPRTArena.validatedTimeControlMilliseconds(overflowTC)
            }
            var badCfg = ChessArenaMatchConfig(maxBoards: 1)
            badCfg.timeControl = overflowTC
            await #expect(throws: UCIChessError.self) {
                _ = try await ChessSPRTArena.runMatch(
                    engineA: stub, engineB: stub, openings: [], config: badCfg
                )
            }
        }

        let hugeControl = RapidTimeControl(initialMilliseconds: Int.max, incrementMilliseconds: Int.max, hardFractionCap: 1.0)
        var hugeClock = RapidClockState(control: hugeControl)
        let hugeRecorded = hugeClock.recordMove(whiteToMove: true, elapsedMilliseconds: 10); #expect(hugeRecorded)
        #expect(hugeClock.whiteRemainingMilliseconds == Int.max)
        let hugeAlloc = RapidTimeControlPolicy.allocateMove(
            clock: hugeClock, whiteToMove: true, ply: 0, control: hugeControl, budget: budget
        )
        #expect(hugeAlloc.softMilliseconds > 0 && hugeAlloc.hardMilliseconds >= hugeAlloc.softMilliseconds)

        let stdControl = RapidTimeControl.preset(.rapid3p2)
        for whiteToMove in [true, false] {
            var extremeClock = RapidClockState(control: stdControl)
            extremeClock.whiteRemainingMilliseconds = Int.min
            extremeClock.blackRemainingMilliseconds = Int.min
            extremeClock.incrementMilliseconds = Int.min
            extremeClock.moveCountWhite = Int.min
            extremeClock.moveCountBlack = Int.min
            let extremeRecorded = extremeClock.recordMove(whiteToMove: whiteToMove, elapsedMilliseconds: 1); #expect(!extremeRecorded)
            #expect(extremeClock.remainingMilliseconds(whiteToMove: whiteToMove) == 0)

            let negCountAlloc = RapidTimeControlPolicy.allocateMove(
                clock: extremeClock, whiteToMove: whiteToMove, ply: 0, control: stdControl, budget: budget
            )
            #expect(negCountAlloc.softMilliseconds == 0 && negCountAlloc.hardMilliseconds == 0)

            var maxCountClock = RapidClockState(control: stdControl)
            maxCountClock.incrementMilliseconds = Int.min
            maxCountClock.moveCountWhite = Int.max
            maxCountClock.moveCountBlack = Int.max
            let maxRecorded = maxCountClock.recordMove(whiteToMove: whiteToMove, elapsedMilliseconds: 10); #expect(maxRecorded)
            #expect((whiteToMove ? maxCountClock.moveCountWhite : maxCountClock.moveCountBlack) == Int.max)
            #expect(maxCountClock.remainingMilliseconds(whiteToMove: whiteToMove) == stdControl.initialMilliseconds - 10)
        }
    }
}
