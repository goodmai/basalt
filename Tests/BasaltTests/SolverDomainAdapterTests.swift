import BasaltEnvs
import BasaltSolver
import BasaltSolverMLX
import Foundation
import MLX
import MLXNN
import Testing

@Suite("TS-20 Domain Adapter Value Core (Config & Key Mapping)")
struct SolverDomainAdapterValueCoreTests {
    @Test("SolverDomainAdaptersConfig decodes TS-20 fine schema, computes rsLoRA scale, and validates bounds")
    func configDecodingAndValidation() throws {
        let json = """
        {
          "schema_version": 1,
          "adapter_layout": "fine",
          "adapter_names": ["rubik_2x2", "rubik_3x3", "rubik_6x6", "draughts100", "chess", "chess960"],
          "embedding_adapters": ["rubik_6x6"],
          "identity_bypass_adapters": ["rubik_2x2"],
          "rank": 64,
          "alpha": 64.0,
          "use_dora": true,
          "bucket_to_adapter": {
            "chess": "chess",
            "chess960": "chess960",
            "draughts100": "draughts100"
          },
          "tensor_count": 3991
        }
        """
        let cfg = try JSONDecoder().decode(SolverDomainAdaptersConfig.self, from: Data(json.utf8))
        #expect(cfg.schemaVersion == 1)
        #expect(cfg.adapterLayout == "fine")
        #expect(cfg.rank == 64)
        #expect(cfg.alpha == 64.0)
        #expect(cfg.useDoRA)
        #expect(abs(cfg.rsLoRAScale - 8.0) < 1e-6)
        #expect(cfg.resolvedAdapterName(for: "chess") == "chess")
        #expect(cfg.supportsAdapter("chess960"))
        #expect(!cfg.supportsAdapter("unknown_game"))
        #expect(cfg.isIdentityBypassed("rubik_2x2"))
        #expect(!cfg.isIdentityBypassed("chess"))

        let coarse = SolverDomainAdaptersConfig(
            adapterNames: ["chess_and_960", "draughts100"],
            rank: 16,
            alpha: 32.0,
            useDoRA: true,
            adapterLayout: "coarse"
        ).withOverrides(bucketToAdapter: ["chess": "chess_and_960", "chess960": "chess_and_960"])
        #expect(coarse.resolvedAdapterName(for: "chess960") == "chess_and_960")
        #expect(coarse.supportsAdapter("chess"))
        #expect(abs(coarse.rsLoRAScale - 8.0) < 1e-6)

        let badRank = #"{"adapter_names":["chess"],"rank":0,"alpha":64.0}"#
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(SolverDomainAdaptersConfig.self, from: Data(badRank.utf8))
        }
        let badAlpha = #"{"adapter_names":["chess"],"rank":16,"alpha":-1.0}"#
        #expect(throws: DecodingError.self) {
            _ = try JSONDecoder().decode(SolverDomainAdaptersConfig.self, from: Data(badAlpha.utf8))
        }
    }

    @Test("SolverDomainAdapterMerger.planKeys classifies linear, action, embedding, pos, other-domain, and unmatched keys")
    func keyPlanClassification() {
        let cfg = SolverDomainAdaptersConfig(
            adapterNames: ["chess", "chess960", "rubik_6x6"],
            rank: 64,
            alpha: 64.0
        )
        let baseKeys: Set<String> = [
            "goal_projector.weight",
            "phase1.action_classifier.weights",
            "phase1.action_classifier.log_scale",
            "phase1.cond_encoder.token_embed.weight",
            "phase1.cond_encoder.pos_embed",
            "phase1.goal_encoder.goal_pos",
        ]
        let adapterKeys = [
            "base_model.goal_projector.adapters.chess.lora_a",
            "base_model.goal_projector.adapters.chess.lora_b",
            "base_model.goal_projector.adapters.chess.dora_m",
            "base_model.phase1.action_classifier.adapters.chess.lora_a",
            "base_model.phase1.action_classifier.adapters.chess.lora_b",
            "base_model.phase1.action_classifier.adapters.chess.scale_delta",
            "phase_value_heads.chess.res_gate",
            "base_model.goal_projector.adapters.chess960.lora_a",
            "base_model.goal_projector.adapters.chess960.lora_b",
            "phase_value_heads.chess960.res_gate",
            "base_model.phase1.cond_encoder.token_embed.deltas.rubik_6x6",
            "base_model.phase1.cond_encoder.pos_deltas.rubik_6x6",
            "base_model.phase1.goal_encoder.pos_deltas.rubik_6x6",
            "base_model.orphan.adapters.chess.lora_a",
        ]

        let chessPlan = SolverDomainAdapterMerger.planKeys(
            baseKeys: baseKeys, adapterKeys: adapterKeys, adapterName: "chess", config: cfg)
        #expect(chessPlan.resolvedAdapterName == "chess")
        #expect(chessPlan.linearEntries.count == 2)
        #expect(chessPlan.additiveEntries.isEmpty)
        #expect(chessPlan.unmatchedKeys == [
            "base_model.orphan.adapters.chess.lora_a",
            "phase_value_heads.chess.res_gate",
        ])

        let rubikPlan = SolverDomainAdapterMerger.planKeys(
            baseKeys: baseKeys, adapterKeys: adapterKeys, adapterName: "rubik_6x6", config: cfg)
        #expect(rubikPlan.linearEntries.isEmpty)
        #expect(rubikPlan.additiveEntries.count == 3)
        #expect(rubikPlan.unmatchedKeys.isEmpty)
    }

    @Test("Safe adapter names, optional remote paths, and missing config backwards compatibility")
    func safeNamesAndMissingConfig() throws {
        #expect(SolverDomainAdapterMerger.isSafeAdapterName("chess960"))
        #expect(SolverDomainAdapterMerger.isSafeAdapterName("rubik_6x6"))
        #expect(!SolverDomainAdapterMerger.isSafeAdapterName("../escape"))
        #expect(!SolverDomainAdapterMerger.isSafeAdapterName("chess/960"))
        #expect(!SolverDomainAdapterMerger.isSafeAdapterName(""))

        let cfg = SolverDomainAdaptersConfig(adapterNames: ["chess_and_960"], rank: 32, alpha: 32.0)
            .withOverrides(bucketToAdapter: ["chess": "chess_and_960"])
        #expect(SolverCheckpointLoader.optionalDomainAdapterPaths(domainAdapter: "chess", config: cfg) == [
            "domain_adapters_config.json",
            "adapter_chess_and_960.safetensors",
        ])
        #expect(SolverCheckpointLoader.optionalDomainAdapterPaths(
            domainAdapter: "chess", config: cfg, subfolder: "ckpt-99"
        ) == [
            "ckpt-99/domain_adapters_config.json",
            "ckpt-99/adapter_chess_and_960.safetensors",
        ])

        let tmpDir = FileManager.default.temporaryDirectory.appending(path: "solver-dora-empty-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        #expect(try SolverDomainAdapterMerger.loadConfig(from: tmpDir) == nil)
        #expect(SolverDomainAdapterMerger.resolveAdapterFile(in: tmpDir, adapterName: "chess") == nil)
    }
}

@Suite("TS-20 DoRA Domain Adapter Merge & Real Snapshot Verification", .serialized)
struct SolverDomainAdapterTests {
    @Test("Synthetic DoRA and rsLoRA linear merge matches explicit unmerged forward pass within 1e-5")
    func syntheticDoRALinearNumericalParity() throws {
        let rank = 4
        let alpha: Float = 8.0
        let scale = MLXArray(alpha / Foundation.sqrt(Float(rank)))
        let w0 = MLXRandom.normal([8, 6], dtype: .float32, key: MLXRandom.key(101))
        let bias = MLXRandom.normal([8], dtype: .float32, key: MLXRandom.key(102))
        let loraA = MLXRandom.normal([rank, 6], dtype: .float32, key: MLXRandom.key(103)) * MLXArray(Float(0.2))
        let loraB = MLXRandom.normal([8, rank], dtype: .float32, key: MLXRandom.key(104)) * MLXArray(Float(0.2))
        let doraM = MLX.abs(MLXRandom.normal([8], dtype: .float32, key: MLXRandom.key(105))) + MLXArray(Float(0.5))
        let x = MLXRandom.normal([3, 6], dtype: .float32, key: MLXRandom.key(113))

        let baseWeights: [String: MLXArray] = ["goal_projector.weight": w0, "goal_projector.bias": bias]
        let adapterWeights: [String: MLXArray] = [
            "base_model.goal_projector.adapters.chess.lora_a": loraA,
            "base_model.goal_projector.adapters.chess.lora_b": loraB,
            "base_model.goal_projector.adapters.chess.dora_m": doraM,
        ]

        let doraCfg = SolverDomainAdaptersConfig(adapterNames: ["chess"], rank: rank, alpha: alpha, useDoRA: true)
        let doraResult = try SolverDomainAdapterMerger.merge(
            baseWeights: baseWeights, adapterWeights: adapterWeights, adapterName: "chess", config: doraCfg)
        #expect(doraResult.diagnostics.mergedLayers == 1)
        #expect(doraResult.diagnostics.usedDoRA)
        #expect(doraResult.diagnostics.unmatchedKeys.isEmpty)

        let unmergedDir = w0 + scale * matmul(loraB, loraA)
        let rowNorm = MLX.maximum(MLX.sqrt(MLX.sum(unmergedDir * unmergedDir, axis: 1, keepDims: true)), MLXArray(Float(1e-8)))
        let unmergedW = (doraM.expandedDimensions(axis: 1) / rowNorm) * unmergedDir
        let unmergedOut = matmul(x, unmergedW.swappedAxes(-1, -2)) + bias
        let mergedOut = matmul(x, try #require(doraResult.weights["goal_projector.weight"]).swappedAxes(-1, -2)) + bias

        let loraCfg = SolverDomainAdaptersConfig(adapterNames: ["chess"], rank: rank, alpha: alpha, useDoRA: false)
        let loraResult = try SolverDomainAdapterMerger.merge(
            baseWeights: baseWeights, adapterWeights: adapterWeights, adapterName: "chess", config: loraCfg)
        #expect(!loraResult.diagnostics.usedDoRA)
        let mergedLoRAOut = matmul(x, try #require(loraResult.weights["goal_projector.weight"]).swappedAxes(-1, -2)) + bias
        let unmergedLoRAOut = matmul(x, unmergedDir.swappedAxes(-1, -2)) + bias

        let diffDoRA = MLX.max(MLX.abs(mergedOut - unmergedOut))
        let diffLoRA = MLX.max(MLX.abs(mergedLoRAOut - unmergedLoRAOut))
        eval(diffDoRA, diffLoRA)
        #expect(diffDoRA.item(Float.self) < 1e-5)
        #expect(diffLoRA.item(Float.self) < 1e-5)
    }

    @Test("Synthetic action classifier scale_delta, embedding delta, and pos delta merge match unmerged forward within 1e-5")
    func syntheticActionClassifierAndAdditiveParity() throws {
        let rank = 4
        let alpha: Float = 8.0
        let scale = MLXArray(alpha / Foundation.sqrt(Float(rank)))
        let cfg = SolverDomainAdaptersConfig(adapterNames: ["rubik_6x6"], rank: rank, alpha: alpha, useDoRA: true)

        let acW0 = MLXRandom.normal([10, 6], dtype: .float32, key: MLXRandom.key(106)) * MLXArray(Float(0.1))
        let acLogScale0 = MLXArray([Float(Foundation.log(16.0))])
        let acA = MLXRandom.normal([rank, 6], dtype: .float32, key: MLXRandom.key(107)) * MLXArray(Float(0.15))
        let acB = MLXRandom.normal([10, rank], dtype: .float32, key: MLXRandom.key(108)) * MLXArray(Float(0.15))
        let scaleDelta = MLXArray([Float(0.25)])
        let emb0 = MLXRandom.normal([12, 6], dtype: .float32, key: MLXRandom.key(109))
        let embDelta = MLXRandom.normal([12, 6], dtype: .float32, key: MLXRandom.key(110)) * MLXArray(Float(0.1))
        let pos0 = MLXRandom.normal([1, 4, 6], dtype: .float32, key: MLXRandom.key(111))
        let posDelta = MLXRandom.normal([1, 4, 6], dtype: .float32, key: MLXRandom.key(112)) * MLXArray(Float(0.1))

        let result = try SolverDomainAdapterMerger.merge(
            baseWeights: [
                "phase1.action_classifier.weights": acW0,
                "phase1.action_classifier.log_scale": acLogScale0,
                "phase1.cond_encoder.token_embed.weight": emb0,
                "phase1.cond_encoder.pos_embed": pos0,
            ],
            adapterWeights: [
                "base_model.phase1.action_classifier.adapters.rubik_6x6.lora_a": acA,
                "base_model.phase1.action_classifier.adapters.rubik_6x6.lora_b": acB,
                "base_model.phase1.action_classifier.adapters.rubik_6x6.scale_delta": scaleDelta,
                "base_model.phase1.cond_encoder.token_embed.deltas.rubik_6x6": embDelta,
                "base_model.phase1.cond_encoder.pos_deltas.rubik_6x6": posDelta,
            ],
            adapterName: "rubik_6x6",
            config: cfg
        )
        #expect(result.diagnostics.mergedLayers == 3)
        #expect(result.diagnostics.unmatchedKeys.isEmpty)

        let u = MLXRandom.normal([3, 6], dtype: .float32, key: MLXRandom.key(114))
        let unmergedACW = SolverMath.l2Normalize(acW0 + scale * matmul(acB, acA))
        let unmergedScale = MLX.minimum(MLXArray(Float(64.0)), MLX.exp(acLogScale0 + scaleDelta))
        let unmergedLogits = unmergedScale * matmul(SolverMath.l2Normalize(u), unmergedACW.swappedAxes(-1, -2))
        let mergedACW = SolverMath.l2Normalize(try #require(result.weights["phase1.action_classifier.weights"]))
        let mergedLS = try #require(result.weights["phase1.action_classifier.log_scale"])
        let mergedLogits = MLX.minimum(MLXArray(Float(64.0)), MLX.exp(mergedLS))
            * matmul(SolverMath.l2Normalize(u), mergedACW.swappedAxes(-1, -2))

        let diffAC = MLX.max(MLX.abs(mergedLogits - unmergedLogits))
        let diffEmb = MLX.max(MLX.abs(try #require(result.weights["phase1.cond_encoder.token_embed.weight"]) - (emb0 + embDelta)))
        let diffPos = MLX.max(MLX.abs(try #require(result.weights["phase1.cond_encoder.pos_embed"]) - (pos0 + posDelta)))
        eval(diffAC, diffEmb, diffPos)
        #expect(diffAC.item(Float.self) < 1e-5)
        #expect(diffEmb.item(Float.self) < 1e-6)
        #expect(diffPos.item(Float.self) < 1e-6)
    }

    @Test("Identity bypass returns base weights untouched and shape mismatch throws invalidConfig")
    func identityBypassAndShapeGuard() throws {
        let w0 = MLXRandom.normal([4, 4], dtype: .float32, key: MLXRandom.key(201))
        let loraA = MLXRandom.normal([2, 4], dtype: .float32, key: MLXRandom.key(202))
        let loraB = MLXRandom.normal([4, 2], dtype: .float32, key: MLXRandom.key(203))
        let bypassCfg = SolverDomainAdaptersConfig(adapterNames: ["chess"], rank: 2, alpha: 2.0)
            .withOverrides(identityBypassAdapters: ["chess"])
        let bypassed = try SolverDomainAdapterMerger.merge(
            baseWeights: ["goal_projector.weight": w0],
            adapterWeights: [
                "base_model.goal_projector.adapters.chess.lora_a": loraA,
                "base_model.goal_projector.adapters.chess.lora_b": loraB,
            ],
            adapterName: "chess",
            config: bypassCfg
        )
        #expect(bypassed.diagnostics.bypassed)
        #expect(bypassed.diagnostics.mergedLayers == 0)
        let bypassedDiff = MLX.max(MLX.abs(try #require(bypassed.weights["goal_projector.weight"]) - w0))
        eval(bypassedDiff)
        #expect(bypassedDiff.item(Float.self) == 0)

        let activeCfg = SolverDomainAdaptersConfig(adapterNames: ["chess"], rank: 2, alpha: 2.0)
        let badA = MLXRandom.normal([2, 3], dtype: .float32, key: MLXRandom.key(204))
        #expect(throws: SolverCheckpointError.self) {
            _ = try SolverDomainAdapterMerger.merge(
                baseWeights: ["goal_projector.weight": w0],
                adapterWeights: [
                    "base_model.goal_projector.adapters.chess.lora_a": badA,
                    "base_model.goal_projector.adapters.chess.lora_b": loraB,
                ],
                adapterName: "chess",
                config: activeCfg
            )
        }
    }

    @Test("Checkpoint loader stays backwards-compatible without adapters and LichessSolverMoveSelector lazily loads chess960")
    func loaderBackwardsCompatibilityAndLichessSwitching() async throws {
        let tmpDir = FileManager.default.temporaryDirectory.appending(path: "ts20-synth-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        try writeTinySolverCheckpoint(to: tmpDir)

        let legacyLoaded = try SolverCheckpointLoader.load(from: tmpDir, domainAdapter: "chess")
        #expect(legacyLoaded.domainAdapterDiagnostics == nil)
        let (legacyActor, _, _) = try SolverCheckpointLoader.loadActor(from: tmpDir, domainAdapter: "chess")
        await legacyActor.releaseResources()

        try writeSyntheticChessAdapters(to: tmpDir)
        let adapted = try SolverCheckpointLoader.load(from: tmpDir, domainAdapter: "chess")
        let diag = try #require(adapted.domainAdapterDiagnostics)
        #expect(diag.adapterName == "chess")
        #expect(diag.mergedLayers == 2)
        #expect(diag.usedDoRA)

        let selector = try await LichessSolverMoveSelector.load(modelSpec: tmpDir.path, maxDepthBinCap: 1)
        let initial = await selector.loadedDomainAdapters()
        #expect(initial.standard == "chess")
        #expect(initial.chess960 == nil)

        let pos960 = try Chess(fischerRandomIndex: 284)
        let state = LichessGameStatePayload(
            moves: "", wtime: 60_000, btime: 60_000, winc: 0, binc: 0, status: "started")
        let choice = try await selector.selectMove(for: LichessMoveRequest(
            gameId: "fischer-switch-1", position: pos960, state: state,
            clockConfig: LichessGameClock(initial: 60_000, increment: 0), botIsWhite: true, ply: 6))
        #expect(pos960.legalMovesUCI.map(\.uci).contains(choice.uci))
        let after960 = await selector.loadedDomainAdapters()
        #expect(after960.standard == "chess")
        #expect(after960.chess960 == "chess960")
        await selector.releaseResources()
    }

    @Test("Real TS-20 HF snapshot merges chess, draughts100, and rubik_6x6 DoRA adapters with 0 NaN/Inf and shifts chess logits")
    func realTS20SnapshotVerification() throws {
        let snapPath = NSString(
            string: "~/.cache/huggingface/hub/models--goodmai--basalt-ts-v3-solver/snapshots/95f552bfdb49f1a2b1d85c0cfe41cd1250ba5840"
        ).expandingTildeInPath
        let snapURL = URL(fileURLWithPath: snapPath)
        guard FileManager.default.fileExists(atPath: snapURL.appending(path: "domain_adapters_config.json").path) else {
            return
        }

        let baseCkpt = try SolverCheckpointLoader.load(from: snapURL, domainAdapter: nil)
        let chessCkpt = try SolverCheckpointLoader.load(from: snapURL, domainAdapter: "chess")
        let draughtsCkpt = try SolverCheckpointLoader.load(from: snapURL, domainAdapter: "draughts100")
        let rubik6Ckpt = try SolverCheckpointLoader.load(from: snapURL, domainAdapter: "rubik_6x6")

        let chessDiag = try #require(chessCkpt.domainAdapterDiagnostics)
        let draughtsDiag = try #require(draughtsCkpt.domainAdapterDiagnostics)
        let rubik6Diag = try #require(rubik6Ckpt.domainAdapterDiagnostics)

        #expect(chessDiag.mergedLayers == 147)
        #expect(chessDiag.usedDoRA)
        let onlyPhaseHeadUnmatched = chessDiag.unmatchedKeys.allSatisfy { $0.hasPrefix("phase_value_heads.chess.") }
        #expect(onlyPhaseHeadUnmatched)
        #expect(draughtsDiag.mergedLayers == 147)
        #expect(draughtsDiag.usedDoRA)
        #expect(draughtsDiag.unmatchedKeys.isEmpty)
        #expect(rubik6Diag.mergedLayers == 153)
        #expect(rubik6Diag.usedDoRA)
        #expect(rubik6Diag.unmatchedKeys.isEmpty)

        let env = UnifiedBoardEnv(chess: Chess())
        let baseLogits = try evaluateChessRootLogits(checkpoint: baseCkpt, env: env)
        let chessLogits = try evaluateChessRootLogits(checkpoint: chessCkpt, env: env)
        #expect(baseLogits.count == chessLogits.count)
        let allFinite = chessLogits.allSatisfy(\.isFinite)
        #expect(allFinite)
        let maxShift = zip(baseLogits, chessLogits).map { abs($0 - $1) }.max() ?? 0
        #expect(maxShift > 0.05)
    }
}

extension SolverDomainAdapterTests {
    private func evaluateChessRootLogits(
        checkpoint: LoadedSolverCheckpoint,
        env: UnifiedBoardEnv
    ) throws -> [Float] {
        let obs = MLXArray(env.observation.map(Int32.init)).reshaped(1, env.observation.count)
        let goalTokens = env.goalTokens(solverToMove: true)
        let goal = MLXArray(goalTokens.map(Int32.init)).reshaped(1, goalTokens.count)
        let mot = MLXArray([Float(0.7), 0.3, 0.0]).reshaped(1, 3)
        let model = checkpoint.model
        let zCond = model.phase1.emaCondEncoder(obs)
        let z0Goal = SolverMath.rmsNorm0(MLX.mean(model.phase1.goalEncoder.encodeGoalTokens(goal), axis: 1))
        let zSub = model.projectGoalToConditionSpace(z0Goal)
        let out = model.forwardStep(
            input: SystemTwoInput(zCond: zCond, zSub: zSub, z0Goal: z0Goal, motivation: mot),
            bankS: checkpoint.bankS,
            bankO: checkpoint.bankO,
            subgoalActive: false
        )
        let rawLogits = model.phase1.actionClassifier(out.operatorVector).asType(.float32)
        eval(rawLogits)
        return rawLogits.asArray(Float.self)
    }

    private func writeTinySolverCheckpoint(to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var mCfg = SolverModelConfig(spec: UnifiedSolverToken.baseSpec)
        mCfg.latentDimensions = 32
        mCfg.operatorDimensions = 16
        mCfg.attentionHeads = 2
        let phase1 = SolverDualLatentModel(config: mCfg, condLayers: 1, goalLayers: 1, seed: 31)
        let routerCfg = SystemTwoRouterConfig(ksClusters: 8, tacticalCount: 2, structuralCount: 2, topK: 2)
        let model = SolverSystemTwoModel(phase1: phase1, routerConfig: routerCfg, freezeActionHead: false)
        let bankS = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 32, totalSteps: 100))
        let bankO = OnlineSphericalEMeansBank(config: SphericalEMeansConfig(clusters: 8, dimensions: 16, totalSteps: 100))
        bankS.update(MLXRandom.normal([16, 32], dtype: .float32, key: MLXRandom.key(32)))
        bankO.update(MLXRandom.normal([16, 16], dtype: .float32, key: MLXRandom.key(33)))
        let depthReg = DepthRegulatorModule(config: DepthRegulatorConfig(sigmaD: 0.68, dCap: 32.0))
        eval(model, bankS.sums, bankS.weights, bankO.sums, bankO.weights, depthReg)

        var tensors: [String: MLXArray] = [:]
        for (k, v) in model.parameters().flattened() { tensors[k] = v }
        tensors.merge(bankS.exportArrays(prefix: "ema_s")) { a, _ in a }
        tensors.merge(bankO.exportArrays(prefix: "ema_o")) { a, _ in a }
        tensors["depth_regulator.weights"] = depthReg.weights
        tensors["depth_regulator.bias"] = depthReg.bias
        tensors["stats.mu_e"] = MLXArray([Float(0.0)])
        tensors["stats.sigma_e2"] = MLXArray([Float(1.0)])
        try MLX.save(arrays: tensors, url: dir.appending(path: "model.safetensors"))

        let cfgDict: [String: Any] = [
            "vocab_size": 128, "goal_vocab_size": 128, "observation_length": 160, "goal_length": 154,
            "action_count": 4672, "latent_dimensions": 32, "operator_dimensions": 16, "attention_heads": 2,
            "cond_layers": 1, "goal_layers": 1, "rollout_horizon": 8, "ks_clusters": 8, "ko_clusters": 8,
            "tactical_count": 2, "structural_count": 2, "top_k": 2, "bias_inside_softmax": false,
            "depth_regulator_sigma_d": 0.68, "depth_regulator_d_cap": 32.0,
        ]
        let cfgData = try JSONSerialization.data(withJSONObject: cfgDict, options: [.sortedKeys])
        try cfgData.write(to: dir.appending(path: "config.json"))
    }

    private func writeSyntheticChessAdapters(to dir: URL) throws {
        let cfg = SolverDomainAdaptersConfig(
            adapterNames: ["chess", "chess960"], rank: 4, alpha: 4.0, useDoRA: true, adapterLayout: "fine"
        ).withOverrides(bucketToAdapter: ["chess": "chess", "chess960": "chess960"])
        let cfgData = try JSONEncoder().encode(cfg)
        try cfgData.write(to: dir.appending(path: SolverDomainAdapterMerger.configFilename))

        for (offset, dom) in ["chess", "chess960"].enumerated() {
            let kBase = UInt64(400 + offset * 10)
            let adapters: [String: MLXArray] = [
                "base_model.goal_projector.adapters.\(dom).lora_a":
                    MLXRandom.normal([4, 32], dtype: .float32, key: MLXRandom.key(kBase)) * MLXArray(Float(0.1)),
                "base_model.goal_projector.adapters.\(dom).lora_b":
                    MLXRandom.normal([32, 4], dtype: .float32, key: MLXRandom.key(kBase + 1)) * MLXArray(Float(0.1)),
                "base_model.goal_projector.adapters.\(dom).dora_m":
                    MLXArray.ones([32], dtype: .float32) * MLXArray(Float(1.2)),
                "base_model.phase1.action_classifier.adapters.\(dom).lora_a":
                    MLXRandom.normal([4, 16], dtype: .float32, key: MLXRandom.key(kBase + 2)) * MLXArray(Float(0.1)),
                "base_model.phase1.action_classifier.adapters.\(dom).lora_b":
                    MLXRandom.normal([4672, 4], dtype: .float32, key: MLXRandom.key(kBase + 3)) * MLXArray(Float(0.1)),
                "base_model.phase1.action_classifier.adapters.\(dom).scale_delta":
                    MLXArray([Float(0.15)]),
            ]
            try MLX.save(arrays: adapters, url: dir.appending(path: SolverDomainAdapterMerger.adapterFilename(for: dom)))
        }
    }
}
