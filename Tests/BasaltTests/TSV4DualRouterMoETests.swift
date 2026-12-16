import BasaltEnvs
import BasaltSolver
@testable import BasaltSolverMLX
import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing

@Suite("TS-LAJEPA-MoE-v4 Dual Hierarchical Routers & BTX Monolithic Loader (#1367)")
struct TSV4DualRouterMoETests {
    static func tinyConfig(condLayers: Int = 2, moeIntermediateSize: Int = 48) -> TSV4DualRouterConfig {
        TSV4DualRouterConfig(
            latentDimensions: 32,
            operatorDimensions: 16,
            attentionHeads: 4,
            condLayers: condLayers,
            goalLayers: 1,
            moeIntermediateSize: moeIntermediateSize
        )
    }

    static func domainBatch() throws -> (
        tokens: MLXArray,
        goals: MLXArray,
        families: [MacroCognitiveFamily],
        heads: [TSV4OutputHeadFamily],
        masks: [ActionMask]
    ) {
        var rubik = try UnifiedRubikEnv(size: 3)
        _ = rubik.scramble(depth: 4, seed: 42)
        let chess = UnifiedBoardEnv(chess: Chess())
        let bg = BackgammonNardeEnv(variant: .shortBackgammon)

        let obsRows = [rubik.observation, chess.observation, bg.observationTokens()]
        let goalRows = [
            rubik.goalTokens(solverToMove: true),
            chess.goalTokens(solverToMove: true),
            bg.goalTokens(solverToMove: true),
        ]
        let flatObs = obsRows.flatMap { $0.map(Int32.init) }
        let flatGoal = goalRows.flatMap { $0.map(Int32.init) }
        let tokens = MLXArray(flatObs).reshaped(3, UnifiedSolverToken.observationLength)
        let goals = MLXArray(flatGoal).reshaped(3, UnifiedSolverToken.goalLength)
        let families = obsRows.map { MacroCognitiveFamily.infer(fromObservation: $0) }
        let heads = families.map(\.defaultHeadFamily)
        let bgMask = ActionMask(first: 16)
        return (tokens, goals, families, heads, [rubik.legalMask, chess.legalMask, bgMask])
    }

    static func assertAllFinite(_ array: MLXArray) {
        let host = array.asType(.float32).asArray(Float.self)
        let allFinite = host.allSatisfy { $0.isFinite }
        #expect(!host.isEmpty)
        #expect(allFinite)
    }

    @Test("Zero-adapter v4 config, BTX expert packing, and safetensors round-trip preserve weights and forward outputs")
    func zeroAdapterConfigBTXAndSafetensorsRoundTrip() throws {
        let cfg = Self.tinyConfig()
        #expect(cfg.schemaVersion == 4)
        #expect(cfg.numSharedExperts == 2)
        #expect(cfg.numRoutedExperts == 14)
        #expect(cfg.tokenTopK == 2)
        #expect(!cfg.requiresExternalAdapters)
        try cfg.validate()

        let assignments = cfg.defaultBTXFamilyAssignments()
        #expect(assignments.count == 14)
        let donorExperts = (0 ..< 14).map { _ in
            SolverSwiGLUExpert(dimensions: cfg.latentDimensions, intermediateDimensions: cfg.moeIntermediateSize)
        }
        let packed = try TSV4BTXExpertPackingSpec.packRoutedModules(
            donorExperts, layerPrefix: "blocks.0.moe", assignments: assignments)
        #expect(packed["blocks.0.moe.switch_mlp.gate_proj.weight"]?.shape == [14, cfg.moeIntermediateSize, cfg.latentDimensions])
        #expect(packed["blocks.0.moe.switch_mlp.up_proj.weight"]?.shape == [14, cfg.moeIntermediateSize, cfg.latentDimensions])
        #expect(packed["blocks.0.moe.switch_mlp.down_proj.weight"]?.shape == [14, cfg.latentDimensions, cfg.moeIntermediateSize])

        let decodedCfg = try TSV4DualRouterConfig.decodeConfigJSON(try cfg.encodeConfigJSON(prettyPrinted: true))
        #expect(decodedCfg == cfg && !decodedCfg.requiresExternalAdapters)

        let model = SolverDualRouterV4Model(config: cfg, seed: 11)
        let skewedBias: [Float] = [0.2, -0.2, 0.1, -0.1, 0.05, -0.05, 0, 0, 0, 0, 0.15, -0.15, 0, 0]
        model.blocks[0].moe.setLoadBias(skewedBias)
        eval(model)

        let tmpDir = FileManager.default.temporaryDirectory.appending(path: "tsv4-ckpt-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let manifest = try SolverDualRouterV4Loader.save(model: model, to: tmpDir, familyAssignments: assignments)
        #expect(manifest.schemaVersion == 4)
        #expect(!manifest.requiresExternalAdapters)
        #expect(manifest.btxPacking.count == cfg.condLayers)
        #expect(!FileManager.default.fileExists(atPath: tmpDir.appending(path: SolverDomainAdapterMerger.configFilename).path))

        let shapes = try SolverDualRouterV4Loader.validateSafetensors(
            at: tmpDir.appending(path: manifest.weightsFilename), manifest: manifest)
        #expect(shapes["blocks.0.moe.switch_mlp.gate_proj.weight"] == [14, cfg.moeIntermediateSize, cfg.latentDimensions])

        let loaded = try SolverDualRouterV4Loader.load(from: tmpDir)
        #expect(!loaded.requiresExternalAdapters && loaded.config == cfg)
        #expect(loaded.model.blocks[0].moe.routerLoadBias == model.blocks[0].moe.routerLoadBias)

        let batch = try Self.domainBatch()
        let outA = try model.forward(tokens: batch.tokens, goalTokens: batch.goals, legalMasks: batch.masks)
        let outB = try loaded.model.forward(tokens: batch.tokens, goalTokens: batch.goals, legalMasks: batch.masks)
        eval(outA.policyProbs, outB.policyProbs, outA.cubelessEquity5, outB.cubelessEquity5)
        let policyDiff = MLX.max(MLX.abs(outA.policyProbs - outB.policyProbs)).item(Float.self)
        let eqDiff = MLX.max(MLX.abs(outA.cubelessEquity5 - outB.cubelessEquity5)).item(Float.self)
        #expect(policyDiff < 1e-6 && eqDiff < 1e-6)
    }

    @Test("Schema v3 config and contradictory requires_external_adapters manifest are rejected")
    func rejectLegacySchemaOrExternalAdapters() throws {
        var cfg = Self.tinyConfig()
        cfg.schemaVersion = 3
        #expect(cfg.requiresExternalAdapters)
        #expect(throws: SolverConfigError.self) { try cfg.validate() }

        let baseCfg = Self.tinyConfig()
        let btxJSON = String(decoding: try JSONEncoder().encode(TSV4BTXExpertPackingSpec.defaultLayerSpecs(config: baseCfg)), as: UTF8.self)
        let cfgJSON = String(decoding: try baseCfg.encodeConfigJSON(), as: UTF8.self)
        let zeros = "[0,0,0,0,0,0,0,0,0,0,0,0,0,0]"
        let badJSON = """
        {"schema_version":4,"model_type":"basalt-ts-v4-dualrouter","architecture":"TS-LAJEPA-MoE-v4","requires_external_adapters":true,"weights_filename":"model.safetensors","tensor_count":1,"config":\(cfgJSON),"btx_packing":\(btxJSON),"per_layer_router_load_bias":[\(zeros),\(zeros)]}
        """
        let decodedBad = try JSONDecoder().decode(TSV4CheckpointManifest.self, from: Data(badJSON.utf8))
        #expect(throws: TSV4CheckpointError.unexpectedExternalAdapters(schemaVersion: 4)) { try decodedBad.validate() }
    }

    @Test("Router 1 specializes across Rubik, Chess, and Backgammon head families and produces valid cubeless equity")
    func routerOneMacroSpecializationAcrossDomains() throws {
        let batch = try Self.domainBatch()
        #expect(batch.families == [.combinatorialPermutation, .deterministicTactical, .stochasticEquity])
        #expect(batch.heads == [.policyValue, .policyValue, .cubelessEquity5])

        let cfg = Self.tinyConfig(condLayers: 1, moeIntermediateSize: 32)
        let model = SolverDualRouterV4Model(config: cfg, seed: 23)
        let famTargets = MLXArray(batch.families.map { Int32($0.index) })
        let headTargets = MLXArray(batch.heads.map { Int32($0.index) })
        let opt = AdamW(learningRate: 2e-2)
        var firstLoss: Float = 0
        var lastLoss: Float = 0

        for step in 0 ..< 16 {
            let vg = valueAndGrad(model: model) { m, arrays -> [MLXArray] in
                let (_, latent) = m.encodeInitialLatent(tokens: arrays[0], goalTokens: arrays[1])
                let r1 = m.macroRouter(latent)
                let famCE = MLX.mean(crossEntropy(logits: r1.familyLogits, targets: famTargets, reduction: .none))
                let headCE = MLX.mean(crossEntropy(logits: r1.headLogits, targets: headTargets, reduction: .none))
                let slotDivergence = -MLX.mean(MLX.abs(r1.macroSlotBias[0] - r1.macroSlotBias[2]))
                return [famCE + headCE + MLXArray(Float(0.1)) * slotDivergence]
            }
            let (vals, grads) = vg(model, [batch.tokens, batch.goals])
            opt.update(model: model, gradients: grads)
            eval(vals, model.parameters())
            let lossVal = vals[0].item(Float.self)
            if step == 0 { firstLoss = lossVal }
            lastLoss = lossVal
        }

        #expect(firstLoss.isFinite && lastLoss.isFinite && lastLoss < firstLoss)
        let out = try model.forward(tokens: batch.tokens, goalTokens: batch.goals, legalMasks: batch.masks)
        eval(out.macroOutput.predictedFamilies, out.macroOutput.predictedHeadFamilies, out.macroOutput.macroSlotBias, out.cubelessEquity5, out.cubelessEquityScalar)

        let predFam = out.macroOutput.predictedFamilies.asArray(Int32.self).map(Int.init)
        let predHead = out.macroOutput.predictedHeadFamilies.asArray(Int32.self).map(Int.init)
        #expect(predFam == [0, 1, 2])
        #expect(predHead == [0, 0, 1])

        let slot0 = out.macroOutput.macroSlotBias[0].asArray(Float.self)
        let slot1 = out.macroOutput.macroSlotBias[1].asArray(Float.self)
        let slot2 = out.macroOutput.macroSlotBias[2].asArray(Float.self)
        let diff01 = zip(slot0, slot1).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        let diff02 = zip(slot0, slot2).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        #expect(diff01 > 1e-3 && diff02 > 1e-3)

        let eqRows = out.cubelessEquity5.asType(.float32).asArray(Float.self)
        let scalars = out.cubelessEquityScalar.asType(.float32).asArray(Float.self)
        for row in 0 ..< 3 {
            let base = row * 5
            let pW = Double(eqRows[base]), pG = Double(eqRows[base + 1]), pBG = Double(eqRows[base + 2])
            let pLG = Double(eqRows[base + 3]), pLBG = Double(eqRows[base + 4])
            #expect(pW >= 0 && pW <= 1 && pG >= 0 && pG <= pW + 1e-6 && pBG >= 0 && pBG <= pG + 1e-6)
            #expect(pLG >= 0 && pLG <= (1.0 - pW) + 1e-6 && pLBG >= 0 && pLBG <= pLG + 1e-6)
            let expectedScalar = TSV4CubelessEquity(pWin: pW, pGammon: pG, pBackgammon: pBG, pLoseGammon: pLG, pLoseBackgammon: pLBG).cubelessEquity
            #expect(abs(Double(scalars[row]) - expectedScalar) < 1e-4)
        }
    }
}

extension TSV4DualRouterMoETests {
    @Test("Router 2 auxiliary-loss-free routerLoadBias converges without polluting cleanScores and resolves dead experts")
    func routerTwoAuxLossFreeConvergenceAndTelemetry() {
        var cfg = Self.tinyConfig(condLayers: 1, moeIntermediateSize: 32)
        cfg.biasUpdateRate = 0.008
        cfg.maxRouterLoadBias = 0.5
        let moe = SolverTokenMoEBlockV4(config: cfg, seed: 31)

        let d = cfg.latentDimensions
        var skewedGate = [Float](repeating: 0, count: 14 * d)
        for expert in 0 ..< 14 {
            for col in 0 ..< d {
                if col == 0 {
                    skewedGate[expert * d + col] = expert < 2 ? (expert == 0 ? 1.2 : 1.15) : -0.1
                } else {
                    let phase = Float(expert * 7 + col * 3)
                    let scale: Float = expert < 2 ? 0.05 : 0.28
                    skewedGate[expert * d + col] = scale * sin(phase)
                }
            }
        }
        moe.update(parameters: ModuleParameters.unflattened(["gate.weight": MLXArray(skewedGate).reshaped(14, d)]))

        var featureBias = [Float](repeating: 0, count: d)
        featureBias[0] = 4.0
        let tokens = MLXRandom.normal([64, 4, d], dtype: .float32, key: MLXRandom.key(99)) + MLXArray(featureBias)
        let baselineOut = moe(tokens)
        eval(baselineOut.cleanScores, baselineOut.entropy, baselineOut.selectedIndices)
        let initialTelemetry = moe.telemetry(selectedIndices: baselineOut.selectedIndices)
        #expect(initialTelemetry.deadExpertCount > 0)
        #expect(initialTelemetry.collapseAlert)

        var lastTelemetry = initialTelemetry
        for _ in 0 ..< 100 {
            let out = moe(tokens)
            eval(out.selectedIndices)
            lastTelemetry = moe.updateLoadBias(selectedIndices: out.selectedIndices)
        }

        let afterBiasOut = moe(tokens)
        eval(afterBiasOut.cleanScores, afterBiasOut.entropy, afterBiasOut.selectedIndices)
        let cleanDiff = MLX.max(MLX.abs(baselineOut.cleanScores - afterBiasOut.cleanScores)).item(Float.self)
        let entropyDiff = MLX.max(MLX.abs(baselineOut.entropy - afterBiasOut.entropy)).item(Float.self)
        #expect(cleanDiff < 1e-6 && entropyDiff < 1e-6)

        let biasMean = moe.routerLoadBias.reduce(0, +) / Float(moe.routerLoadBias.count)
        #expect(abs(biasMean) < 1e-5)
        #expect(moe.routerLoadBias.allSatisfy { abs($0) <= cfg.maxRouterLoadBias + 1e-6 })

        #expect(lastTelemetry.deadExpertCount == 0)
        #expect(lastTelemetry.activeExpertCount == 14)
        #expect(lastTelemetry.normalizedEntropy > initialTelemetry.normalizedEntropy + 0.3)
        #expect(lastTelemetry.maxToMeanRatio < initialTelemetry.maxToMeanRatio)
        #expect(lastTelemetry.loadBalanceViolation < initialTelemetry.loadBalanceViolation)

        let uniform = TSV4LoadBiasMath.evaluateTelemetry(counts: [Int](repeating: 20, count: 14), totalTokens: 140)
        #expect(abs(uniform.normalizedEntropy - 1.0) < 1e-6)
        #expect(!uniform.collapseAlert && uniform.deadExpertCount == 0)
        let utilSum = uniform.utilization.reduce(0, +)
        #expect(abs(utilSum - 1.0) < 1e-6)
    }

    @Test("SolverDualRouterV4Model forward is finite, deterministic, respects legal masks, and propagates gradients")
    func forwardFinitenessDeterminismAndGradients() throws {
        let cfg = Self.tinyConfig(condLayers: 2, moeIntermediateSize: 48)
        let model = SolverDualRouterV4Model(config: cfg, seed: 7)
        let batch = try Self.domainBatch()

        let out1 = try model.forward(tokens: batch.tokens, goalTokens: batch.goals, legalMasks: batch.masks)
        let out2 = try model.forward(tokens: batch.tokens, goalTokens: batch.goals, legalMasks: batch.masks)
        eval(
            out1.pooledLatent, out1.operatorVector, out1.policyProbs, out1.value,
            out1.cubelessEquity5, out1.effectiveValue,
            out2.pooledLatent, out2.operatorVector, out2.policyProbs, out2.value,
            out2.cubelessEquity5, out2.effectiveValue
        )

        Self.assertAllFinite(out1.pooledLatent)
        Self.assertAllFinite(out1.operatorVector)
        Self.assertAllFinite(out1.policyProbs)
        Self.assertAllFinite(out1.value)
        Self.assertAllFinite(out1.cubelessEquity5)
        Self.assertAllFinite(out1.cubelessEquityScalar)
        Self.assertAllFinite(out1.effectiveValue)
        for layer in out1.layerMoEOutputs {
            Self.assertAllFinite(layer.output)
            Self.assertAllFinite(layer.mixtureWeights)
            Self.assertAllFinite(layer.entropy)
        }

        #expect(out1.policyProbs.asArray(Float.self) == out2.policyProbs.asArray(Float.self))
        #expect(out1.cubelessEquity5.asArray(Float.self) == out2.cubelessEquity5.asArray(Float.self))
        #expect(out1.value.asArray(Float.self) == out2.value.asArray(Float.self))

        let probSums = MLX.sum(out1.policyProbs, axis: -1).asArray(Float.self)
        #expect(probSums.allSatisfy { abs($0 - 1.0) < 1e-5 })
        let row0Probs = out1.policyProbs[0].asArray(Float.self)
        for a in 0 ..< cfg.actionCount where !batch.masks[0].contains(a) {
            #expect(row0Probs[a] == 0)
        }
        let valHost = out1.value.asArray(Float.self)
        #expect(valHost.allSatisfy { $0 >= -1.0 - 1e-6 && $0 <= 1.0 + 1e-6 })
    }

    @Test("SolverDualRouterV4Model propagates finite gradients across both routers and all experts")
    func endToEndFiniteGradients() throws {
        let cfg = Self.tinyConfig(condLayers: 2, moeIntermediateSize: 48)
        let model = SolverDualRouterV4Model(config: cfg, seed: 7)
        let batch = try Self.domainBatch()

        let vg = valueAndGrad(model: model) { m, arrays -> [MLXArray] in
            let out = m.forwardUnmasked(tokens: arrays[0], goalTokens: arrays[1])
            let loss = MLX.mean(out.value.square())
                + MLX.mean(out.effectiveValue.square())
                + MLX.mean(out.cubelessEquity5.square())
                + MLX.mean(out.operatorVector.square())
            return [loss]
        }
        let (vals, grads) = vg(model, [batch.tokens, batch.goals])
        eval(vals)
        #expect(vals[0].item(Float.self).isFinite)
        let gradMap = Dictionary(uniqueKeysWithValues: grads.flattened())
        for prefix in [
            "macro_router.family_gate.",
            "macro_router.head_gate.",
            "blocks.0.moe.gate.",
            "blocks.0.moe.switch_mlp.",
            "blocks.0.moe.shared_experts.0.",
            "value_head.",
            "cubeless_equity_head.",
        ] {
            let mag = gradMap.filter { $0.key.hasPrefix(prefix) }.values.reduce(Float(0)) {
                $0 + MLX.max(MLX.abs($1)).item(Float.self)
            }
            #expect(mag > 0 && mag.isFinite)
        }
    }
}
