import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W47SelfEvolutionRuntimeTests", .serialized)
struct W47SelfEvolutionRuntimeTests {
    private static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = MLX.abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    private static func makeDeterministicLinear(
        rows: Int,
        cols: Int,
        dtype: DType,
        withBias: Bool
    ) -> Linear {
        let weightValues: [Float] = (0 ..< (rows * cols)).map { idx in
            Float(((idx * 31 + 7) % 19) - 9) * 0.05
        }
        let weight = MLXArray(weightValues, [rows, cols]).asType(dtype)
        let bias: MLXArray? = withBias
            ? MLXArray((0 ..< rows).map { Float($0 + 1) * 0.125 }, [rows]).asType(dtype)
            : nil
        let layer = Linear(weight: weight, bias: bias)
        eval(layer)
        return layer
    }

    @Test("Bounded SELFWRITE applies W' = W + scale * delta and rolls back bit-identically across float dtypes preserving bias")
    func selfWriteApplyAndBitExactRollbackAcrossDTypes() throws {
        let dtypes: [DType] = [.float32, .bfloat16, .float16]
        let config = SelfWriteConfig(
            maxFrobeniusNorm: 1.0,
            maxSpectralNorm: 0.5,
            powerIterations: 24,
            signingKey: "w47.test.signing.key"
        )
        for dtype in dtypes {
            let linear = Self.makeDeterministicLinear(rows: 4, cols: 6, dtype: dtype, withBias: true)
            let preWeight = materialize(MLX.stopGradient(linear.weight))
            let preBias = materialize(MLX.stopGradient(try #require(linear.bias)))
            let delta = MLXArray((0 ..< 24).map { Float(($0 % 5) - 2) * 0.08 }, [4, 6])

            let receipt = try SelfWriteOperator.apply(
                delta: delta,
                scale: 0.5,
                to: linear,
                layerPath: "block.proj",
                config: config
            )
            #expect(receipt.verifySignature(signingKey: config.signingKey))
            #expect(!receipt.verifySignature(signingKey: "wrong.signing.key"))
            #expect(linear.weight.dtype == dtype)
            #expect(receipt.metrics.frobeniusNorm > 0 && receipt.metrics.frobeniusNorm <= config.maxFrobeniusNorm)
            #expect(receipt.metrics.spectralNorm > 0 && receipt.metrics.spectralNorm <= config.maxSpectralNorm)
            #expect(receipt.metrics.spectralNorm <= receipt.metrics.frobeniusNorm + 1e-4)
            #expect(Self.maxAbsDiff(linear.weight, preWeight) > 0)
            #expect(Self.maxAbsDiff(try #require(linear.bias), preBias) == 0)

            #expect(throws: SelfWriteError.self) {
                try SelfWriteOperator.rollback(receipt: receipt, into: linear, signingKey: "wrong.signing.key")
            }
            try SelfWriteOperator.rollback(receipt: receipt, into: linear, signingKey: config.signingKey)
            #expect(linear.weight.dtype == dtype)
            #expect(Self.maxAbsDiff(linear.weight, preWeight) == 0)
            #expect(Self.maxAbsDiff(try #require(linear.bias), preBias) == 0)
        }
    }

    @Test("SELFWRITE on TinyModel.make(.qwen3Small) edits down_proj logits and restores bit-identical weights and logits on rollback")
    func selfWriteTinyModelApplyAndBitIdenticalRollback() throws {
        let model = try TinyModel.make(.qwen3Small)
        let layerPath = "model.layers.0.mlp.down_proj"
        let tokens = MLXArray([1, 4, 9, 15], [1, 4])
        let baseLogits = model(tokens, cache: try model.newCache(parameters: nil))
        eval(baseLogits)
        let targetLinear = try #require(MLXInferenceEngine.resolveModule(at: layerPath, in: model) as? Linear)
        let preWeight = materialize(MLX.stopGradient(targetLinear.weight))

        let shape = targetLinear.weight.shape
        let deltaVals = (0 ..< (shape[0] * shape[1])).map { idx in
            Float(((idx * 17 + 3) % 11) - 5) * 0.002
        }
        let delta = MLXArray(deltaVals, shape)
        let config = SelfWriteConfig(maxFrobeniusNorm: 2.0, maxSpectralNorm: 1.0, powerIterations: 20)
        let receipt = try SelfWriteOperator.apply(delta: delta, scale: 0.75, at: layerPath, in: model, config: config)

        let editedLogits = model(tokens, cache: try model.newCache(parameters: nil))
        eval(editedLogits)
        #expect(Self.maxAbsDiff(editedLogits, baseLogits) > 0)
        let sandbox = receipt.toSandboxReceipt(passed: true, holdoutScore: 0.92, timestampEpochSeconds: 1_760_000_000)
        try sandbox.validate()
        #expect(sandbox.artifactSHA256 == receipt.digests.postWeightSHA256)

        try SelfWriteOperator.rollback(receipt: receipt, into: model, signingKey: config.signingKey)
        let restoredLogits = model(tokens, cache: try model.newCache(parameters: nil))
        eval(restoredLogits)
        #expect(Self.maxAbsDiff(targetLinear.weight, preWeight) == 0)
        #expect(Self.maxAbsDiff(restoredLogits, baseLogits) == 0)
    }

    @Test("SELFWRITE rejects independent Frobenius and spectral norm breaches fail-closed without mutating weights")
    func selfWriteRejectsFrobeniusAndSpectralBreaches() throws {
        let linear = Self.makeDeterministicLinear(rows: 4, cols: 4, dtype: .float32, withBias: true)
        let preWeight = materialize(MLX.stopGradient(linear.weight))
        let preBias = materialize(MLX.stopGradient(try #require(linear.bias)))

        let diagDelta = MLXArray([
            Float(0.4), 0, 0, 0,
            0, 0.4, 0, 0,
            0, 0, 0.4, 0,
            0, 0, 0, 0.4
        ], [4, 4])
        let measuredDiag = try SelfWriteOperator.measureDeltaNorms(delta: diagDelta, scale: 1.0, powerIterations: 24)
        #expect(abs(measuredDiag.frobeniusNorm - 0.8) < 1e-4)
        #expect(abs(measuredDiag.spectralNorm - 0.4) < 1e-3)

        let frobStrict = SelfWriteConfig(maxFrobeniusNorm: 0.6, maxSpectralNorm: 0.5)
        #expect(throws: SelfWriteError.frobeniusNormExceeded(actual: measuredDiag.frobeniusNorm, limit: 0.6)) {
            _ = try SelfWriteOperator.apply(delta: diagDelta, scale: 1.0, to: linear, config: frobStrict)
        }

        var rankOneValues = Array(repeating: Float(0), count: 16)
        rankOneValues[0] = 0.45
        let rankOneDelta = MLXArray(rankOneValues, [4, 4])
        let specStrict = SelfWriteConfig(maxFrobeniusNorm: 1.0, maxSpectralNorm: 0.3)
        do throws(SelfWriteError) {
            _ = try SelfWriteOperator.apply(delta: rankOneDelta, scale: 1.0, to: linear, config: specStrict)
            Issue.record("expected spectralNormExceeded")
        } catch .spectralNormExceeded(let actual, let limit) {
            #expect(abs(actual - 0.45) < 1e-3 && limit == 0.3)
        } catch {
            Issue.record("unexpected error \(error)")
        }
        #expect(Self.maxAbsDiff(linear.weight, preWeight) == 0)
        #expect(Self.maxAbsDiff(try #require(linear.bias), preBias) == 0)
    }

    @Test("SELFWRITE rejects NaN/Inf deltas, shape mismatch, FP16 overflow, and quantized layers fail-closed")
    func selfWriteRejectsNonFiniteOverflowAndQuantizedLayers() throws {
        let linear = Self.makeDeterministicLinear(rows: 4, cols: 4, dtype: .float32, withBias: true)
        let preWeight = materialize(MLX.stopGradient(linear.weight))
        let preBias = materialize(MLX.stopGradient(try #require(linear.bias)))

        for badScalar in [Float.nan, Float.infinity, -Float.infinity] {
            var badValues = Array(repeating: Float(0), count: 16)
            badValues[5] = badScalar
            #expect(throws: SelfWriteError.self) {
                _ = try SelfWriteOperator.apply(delta: MLXArray(badValues, [4, 4]), scale: 0.1, to: linear)
            }
        }
        #expect(throws: SelfWriteError.self) {
            _ = try SelfWriteOperator.apply(delta: MLXArray.zeros([4, 4]), scale: .nan, to: linear)
        }
        #expect(throws: SelfWriteError.self) {
            _ = try SelfWriteOperator.apply(delta: MLXArray.zeros([2, 4]), scale: 0.1, to: linear)
        }
        #expect(Self.maxAbsDiff(linear.weight, preWeight) == 0)
        #expect(Self.maxAbsDiff(try #require(linear.bias), preBias) == 0)

        let fp16Linear = Linear(weight: MLXArray.full([2, 2], values: MLXArray(Float(65_000.0)), dtype: .float16), bias: nil)
        eval(fp16Linear)
        let fp16Pre = materialize(MLX.stopGradient(fp16Linear.weight))
        let overflowConfig = SelfWriteConfig(maxFrobeniusNorm: 2_000.0, maxSpectralNorm: 2_000.0)
        #expect(throws: SelfWriteError.self) {
            _ = try SelfWriteOperator.apply(
                delta: MLXArray.full([2, 2], values: MLXArray(Float(600.0))),
                scale: 1.0,
                to: fp16Linear,
                config: overflowConfig
            )
        }
        #expect(Self.maxAbsDiff(fp16Linear.weight, fp16Pre) == 0)

        let dense32 = Linear(weight: MLXArray.zeros([32, 32], dtype: .float32), bias: nil)
        let quantized = QuantizedLinear(dense32, groupSize: 32, bits: 4, mode: .affine)
        eval(quantized)
        #expect(throws: SelfWriteError.self) {
            _ = try SelfWriteOperator.apply(delta: MLXArray.zeros([32, 32]), scale: 0.1, to: quantized)
        }
    }
}

extension W47SelfEvolutionRuntimeTests {
    @Test("SIACoEvolutionScheduler alternates SIA-H and SIA-W+H with holdout gating and fail-closed rollback on stagnation")
    func siaCoEvolutionAlternationAndStagnationRollback() throws {
        let config = SIACoEvolutionConfig(minHoldoutGain: 0.01, maxConsecutiveStagnation: 2, initialPhase: .harness)
        var scheduler = try SIACoEvolutionScheduler(baselineID: "v0", baselineHoldoutScore: 0.70, config: config)
        #expect(scheduler.currentPhase == .harness)

        let step0 = try scheduler.evaluate(SIACycleProposal(candidateID: "v1", holdoutScore: 0.75, receiptDigest: "sha-v1", sandboxVerified: true))
        #expect(step0.phase == .harness && step0.nextPhase == .weightAndHarness && step0.action == .commit)
        #expect(scheduler.bestCandidateID == "v1" && scheduler.rollbackTargetID == "v1")

        let step1 = try scheduler.evaluate(SIACycleProposal(candidateID: "v2", holdoutScore: 0.79, receiptDigest: "sha-v2", sandboxVerified: true))
        #expect(step1.phase == .weightAndHarness && step1.nextPhase == .harness && step1.action == .commit)
        #expect(scheduler.bestCandidateID == "v2" && scheduler.stagnationCount == 0)

        let step2 = try scheduler.evaluate(SIACycleProposal(candidateID: "v3", holdoutScore: 0.795, receiptDigest: "sha-v3", sandboxVerified: true))
        #expect(step2.phase == .harness && step2.nextPhase == .weightAndHarness && step2.action == .rejectAndStay)
        #expect(scheduler.bestCandidateID == "v2" && scheduler.stagnationCount == 1)

        let step3 = try scheduler.evaluate(SIACycleProposal(candidateID: "v4-unverified", holdoutScore: 0.99, receiptDigest: "sha-v4", sandboxVerified: false))
        #expect(step3.phase == .weightAndHarness && step3.nextPhase == .harness && step3.action == .failClosedRollback)
        #expect(scheduler.isRolledBack && scheduler.bestCandidateID == "v2" && scheduler.bestHoldoutScore == 0.79)

        let countBeforeBad = scheduler.stepCount
        #expect(throws: RSIEvolutionError.nonFiniteMetric("proposal.holdoutScore")) {
            _ = try scheduler.evaluate(SIACycleProposal(candidateID: "nan", holdoutScore: .nan, receiptDigest: "sha-nan", sandboxVerified: true))
        }
        #expect(scheduler.stepCount == countBeforeBad)

        let encoded = try JSONEncoder().encode(scheduler)
        let decoded = try JSONDecoder().decode(SIACoEvolutionScheduler.self, from: encoded)
        #expect(decoded == scheduler)
    }

    @Test("DGMArchiveCore tracks empirical lineage, quarantines unverified nodes, cools UCB visits, and runs dual-timescale MetaSkill-Evolve")
    func dgmVisitCooledUCBAndDualTimescaleMetaSkill() throws {
        let cfg = DGMSelectionConfig(
            explorationWeight: 0.75,
            visitCoolingRate: 0.6,
            fastSkillAlpha: 0.5,
            slowMetaAlpha: 0.2,
            metaUpdateInterval: 3
        )
        var archive = try DGMArchiveCore(config: cfg)
        let root = DGMLineageNode(
            id: "root", parentID: nil, phase: .harness, skillID: "s_base", metaRuleID: "m_base",
            receipt: SandboxVerificationReceipt(receiptID: "r0", passed: true, holdoutScore: 0.50, artifactSHA256: "h0", timestampEpochSeconds: 100)
        )
        let branchA = DGMLineageNode(
            id: "branchA", parentID: "root", phase: .weightAndHarness, skillID: "s_fast", metaRuleID: "m_alpha",
            receipt: SandboxVerificationReceipt(receiptID: "r1", passed: true, holdoutScore: 0.80, artifactSHA256: "h1", timestampEpochSeconds: 101)
        )
        let branchB = DGMLineageNode(
            id: "branchB", parentID: "root", phase: .harness, skillID: "s_safe", metaRuleID: "m_beta",
            receipt: SandboxVerificationReceipt(receiptID: "r2", passed: true, holdoutScore: 0.78, artifactSHA256: "h2", timestampEpochSeconds: 102)
        )
        let badChild = DGMLineageNode(
            id: "badChild", parentID: "branchA", phase: .weightAndHarness, skillID: "s_bad", metaRuleID: "m_bad",
            receipt: SandboxVerificationReceipt(receiptID: "r3", passed: false, holdoutScore: 0.99, artifactSHA256: "h3", timestampEpochSeconds: 103)
        )

        #expect(try archive.append(root) == 0.0)
        let gainA = try archive.append(branchA)
        #expect(abs(gainA - 0.30) < 1e-12)
        #expect(archive.skillStats["s_fast"]?.pulls == 1)
        #expect(archive.metaTimescaleEpoch == 0)
        #expect(archive.metaRuleStats["m_alpha"]?.pulls == 0)

        let gainB = try archive.append(branchB)
        #expect(abs(gainB - 0.28) < 1e-12)
        #expect(archive.metaTimescaleEpoch == 1)
        #expect(archive.metaRuleStats["m_alpha"]?.pulls == 1)
        #expect(archive.metaRuleStats["m_beta"]?.pulls == 1)

        _ = try archive.append(badChild)
        #expect(archive.bestVerifiedNode?.id == "branchA")
        #expect(try archive.lineagePath(to: "branchA").map(\.id) == ["root", "branchA"])
        #expect(throws: RSIEvolutionError.self) {
            _ = try archive.append(DGMLineageNode(
                id: "childOfBad", parentID: "badChild", phase: .harness, skillID: "s_x", metaRuleID: "m_x",
                receipt: SandboxVerificationReceipt(receiptID: "r4", passed: true, holdoutScore: 0.95, artifactSHA256: "h4", timestampEpochSeconds: 104)
            ))
        }

        let pick1 = try archive.selectNextBranch()
        let pick2 = try archive.selectNextBranch()
        #expect(pick1.nodeID == "branchA" && pick1.coolingFactor == 1.0)
        #expect(pick2.nodeID == "branchB")
        #expect(pick1.timescaleEpoch == 1)
        let cooledA = try archive.selectNextBranch()
        #expect(cooledA.nodeID != "badChild")
        if cooledA.nodeID == "branchA" {
            #expect(cooledA.coolingFactor < pick1.coolingFactor)
        }

        let roundTrip = try JSONDecoder().decode(DGMArchiveCore.self, from: try JSONEncoder().encode(archive))
        #expect(roundTrip == archive)
    }
}

extension W47SelfEvolutionRuntimeTests {
    @Test("R2FlowSkillDAGCore deduplicates order-invariant commutative tool chains and distinguishes non-commutative barriers")
    func r2FlowOrderInvariantDeduplicationAndCycleGuard() throws {
        var core = try R2FlowSkillDAGCore()
        let chain1 = [
            R2FlowToolNode(id: "s1", toolName: "read_file", argumentHash: "a1", isCommutative: true, agentRole: "coder"),
            R2FlowToolNode(id: "s2", toolName: "grep_symbols", argumentHash: "a2", isCommutative: true, agentRole: "coder"),
            R2FlowToolNode(id: "s3", toolName: "apply_patch", argumentHash: "p1", isCommutative: false, agentRole: "coder"),
            R2FlowToolNode(id: "s4", toolName: "run_lint", argumentHash: "l1", isCommutative: true, agentRole: "verifier"),
            R2FlowToolNode(id: "s5", toolName: "run_unit", argumentHash: "u1", isCommutative: true, agentRole: "verifier")
        ]
        let chain2Reordered = [
            R2FlowToolNode(id: "x2", toolName: "grep_symbols", argumentHash: "a2", isCommutative: true, agentRole: "coder"),
            R2FlowToolNode(id: "x1", toolName: "read_file", argumentHash: "a1", isCommutative: true, agentRole: "coder"),
            R2FlowToolNode(id: "x3", toolName: "apply_patch", argumentHash: "p1", isCommutative: false, agentRole: "coder"),
            R2FlowToolNode(id: "x5", toolName: "run_unit", argumentHash: "u1", isCommutative: true, agentRole: "verifier"),
            R2FlowToolNode(id: "x4", toolName: "run_lint", argumentHash: "l1", isCommutative: true, agentRole: "verifier")
        ]
        let chain3BarrierCrossed = [
            R2FlowToolNode(id: "y1", toolName: "read_file", argumentHash: "a1", isCommutative: true, agentRole: "coder"),
            R2FlowToolNode(id: "y3", toolName: "apply_patch", argumentHash: "p1", isCommutative: false, agentRole: "coder"),
            R2FlowToolNode(id: "y2", toolName: "grep_symbols", argumentHash: "a2", isCommutative: true, agentRole: "coder"),
            R2FlowToolNode(id: "y4", toolName: "run_lint", argumentHash: "l1", isCommutative: true, agentRole: "verifier"),
            R2FlowToolNode(id: "y5", toolName: "run_unit", argumentHash: "u1", isCommutative: true, agentRole: "verifier")
        ]

        let reg1 = try core.registerChain(steps: chain1)
        let reg2 = try core.registerChain(steps: chain2Reordered)
        let reg3 = try core.registerChain(steps: chain3BarrierCrossed)
        #expect(!reg1.isDuplicate && reg2.isDuplicate && !reg3.isDuplicate)
        #expect(reg1.dag.canonicalHash == reg2.dag.canonicalHash)
        #expect(reg1.dag.canonicalHash != reg3.dag.canonicalHash)
        #expect(core.archivedSkills[reg1.dag.canonicalHash]?.occurrenceCount == 2)
        #expect(core.archivedSkills.count == 2)

        let cyclic = [
            R2FlowToolNode(id: "c1", toolName: "t1", argumentHash: "h1", dependsOn: ["c2"]),
            R2FlowToolNode(id: "c2", toolName: "t2", argumentHash: "h2", dependsOn: ["c1"])
        ]
        #expect(throws: RSIEvolutionError.self) {
            _ = try R2FlowSkillDAGCore.canonicalize(nodes: cyclic)
        }
    }

    @Test("R2FlowSkillDAGCore detects stochastic endogenous MAS role drift and inter-role homogenization collapse")
    func r2FlowEndogenousMASRoleDriftDetection() throws {
        var core = try R2FlowSkillDAGCore(driftThreshold: 0.25, minInterRoleSeparation: 0.20)
        let baseline = [
            R2FlowToolNode(id: "b1", toolName: "plan", argumentHash: "1", agentRole: "planner"),
            R2FlowToolNode(id: "b2", toolName: "search", argumentHash: "2", agentRole: "planner"),
            R2FlowToolNode(id: "b3", toolName: "edit", argumentHash: "3", agentRole: "coder"),
            R2FlowToolNode(id: "b4", toolName: "build", argumentHash: "4", agentRole: "coder"),
            R2FlowToolNode(id: "b5", toolName: "test", argumentHash: "5", agentRole: "verifier"),
            R2FlowToolNode(id: "b6", toolName: "lint", argumentHash: "6", agentRole: "verifier")
        ]
        try core.setRoleBaseline(from: baseline)

        let steady = try core.detectRoleDrift(observed: baseline)
        #expect(!steady.isDriftDetected && !steady.roleCollapseDetected)
        #expect(steady.maxRoleDrift < 1e-12 && steady.meanInterRoleSeparation > 0.99)

        let plannerDrifted = [
            R2FlowToolNode(id: "d1", toolName: "edit", argumentHash: "1", agentRole: "planner"),
            R2FlowToolNode(id: "d2", toolName: "build", argumentHash: "2", agentRole: "planner"),
            R2FlowToolNode(id: "d3", toolName: "edit", argumentHash: "3", agentRole: "coder"),
            R2FlowToolNode(id: "d4", toolName: "build", argumentHash: "4", agentRole: "coder"),
            R2FlowToolNode(id: "d5", toolName: "test", argumentHash: "5", agentRole: "verifier"),
            R2FlowToolNode(id: "d6", toolName: "lint", argumentHash: "6", agentRole: "verifier")
        ]
        let singleDrift = try core.detectRoleDrift(observed: plannerDrifted)
        #expect(singleDrift.isDriftDetected && singleDrift.driftedRoles == ["planner"])
        #expect((singleDrift.perRoleDriftJSD["planner"] ?? 0) > 0.99)

        let homogenized = [
            R2FlowToolNode(id: "m1", toolName: "search", argumentHash: "1", agentRole: "planner"),
            R2FlowToolNode(id: "m2", toolName: "edit", argumentHash: "2", agentRole: "planner"),
            R2FlowToolNode(id: "m3", toolName: "search", argumentHash: "3", agentRole: "coder"),
            R2FlowToolNode(id: "m4", toolName: "edit", argumentHash: "4", agentRole: "coder"),
            R2FlowToolNode(id: "m5", toolName: "search", argumentHash: "5", agentRole: "verifier"),
            R2FlowToolNode(id: "m6", toolName: "edit", argumentHash: "6", agentRole: "verifier")
        ]
        let collapseReport = try core.detectRoleDrift(observed: homogenized)
        #expect(collapseReport.roleCollapseDetected && collapseReport.isDriftDetected)
        #expect(collapseReport.meanInterRoleSeparation < 1e-12)
    }
}

extension W47SelfEvolutionRuntimeTests {
    private static func root(_ id: String, score: Double) -> DGMLineageNode {
        DGMLineageNode(
            id: id, parentID: nil, phase: .harness, skillID: "parser", metaRuleID: "syntax",
            receipt: SandboxVerificationReceipt(
                receiptID: id, passed: true, holdoutScore: score, artifactSHA256: "trace", timestampEpochSeconds: 1
            )
        )
    }

    @Test("DGM revalidates the restored interval and counter bounds before changing the archive")
    func restoredArchiveBounds() throws {
        var state = try DGMArchiveCore()
        try state.append(Self.root("one", score: 0.8))
        let data = try JSONEncoder().encode(state)
        let record = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        var badInterval = record, exhausted = record, fullSelection = record
        var config = try #require(record["config"] as? [String: Any])
        config["metaUpdateInterval"] = 0
        badInterval["config"] = config
        exhausted["verifiedUpdates"] = Int.max
        fullSelection["totalSelections"] = Int.max
        for bad in [badInterval, exhausted] {
            let bytes = try JSONSerialization.data(withJSONObject: bad)
            var decoded = try JSONDecoder().decode(DGMArchiveCore.self, from: bytes)
            let before = decoded
            #expect(throws: RSIEvolutionError.self) { try decoded.append(Self.root("two", score: 0.9)) }
            #expect(decoded == before)
        }
        let bytes = try JSONSerialization.data(withJSONObject: fullSelection)
        var full = try JSONDecoder().decode(DGMArchiveCore.self, from: bytes)
        let before = full
        #expect(throws: RSIEvolutionError.self) { try full.selectNextBranch() }
        #expect(full == before)
    }

    @Test("DGM compares the full finite score range and never overflows a restored skill pull count")
    func extremeFiniteScoresAndCounts() throws {
        let bound = Double.greatestFiniteMagnitude
        var state = try DGMArchiveCore()
        try state.append(Self.root("lower", score: -bound))
        try state.append(Self.root("higher", score: bound))
        let branch = try state.selectNextBranch()
        #expect(branch.nodeID == "higher" && branch.ucbScore.isFinite)
        var arm = MetaSkillArmStats(id: "extremes")
        arm.record(gain: bound, alpha: 0.5)
        arm.record(gain: -bound, alpha: 0.5)
        #expect(arm.pulls == 2 && arm.meanGain == 0.0 && arm.emaGain == 0.0)
        var full = MetaSkillArmStats(id: "full", pulls: .max)
        let original = full
        full.record(gain: 0.5, alpha: 0.5)
        #expect(full == original)
    }
}

extension W47SelfEvolutionRuntimeTests {
    @Test("SELFWRITE rejects an out-of-order rollback before changing weights and accepts LIFO rollback")
    func selfWriteRequiresCurrentPostWeight() throws {
        let linear = Self.makeDeterministicLinear(rows: 2, cols: 2, dtype: .float32, withBias: false)
        let delta = MLXArray([Float(0.125), 0, 0, 0], [2, 2])
        let start = linear.weight.asArray(Float.self)
        let first = try SelfWriteOperator.apply(delta: delta, to: linear)
        let middle = linear.weight.asArray(Float.self)
        let second = try SelfWriteOperator.apply(delta: delta, to: linear)
        let end = linear.weight.asArray(Float.self)
        try #require(start != middle && middle != end)
        #expect(throws: SelfWriteError.rollbackMismatch("weight changed after edit")) {
            try SelfWriteOperator.rollback(receipt: first, into: linear)
        }
        #expect(linear.weight.asArray(Float.self) == end)
        try SelfWriteOperator.rollback(receipt: second, into: linear)
        #expect(linear.weight.asArray(Float.self) == middle)
        try SelfWriteOperator.rollback(receipt: first, into: linear)
        #expect(linear.weight.asArray(Float.self) == start)
    }

    @Test("SELFWRITE preserves both live tensors on bias drift and rejects an invalid saved weight")
    func selfWriteRejectsDriftBeforeMutation() throws {
        let linear = Self.makeDeterministicLinear(rows: 2, cols: 2, dtype: .float32, withBias: true)
        let delta = MLXArray([Float(0.125), 0, 0, 0], [2, 2])
        let edit = try SelfWriteOperator.apply(delta: delta, to: linear)
        let post = linear.weight.asArray(Float.self)
        let invalid = SelfWriteReceipt(
            receiptID: edit.receiptID, layerPath: edit.layerPath, metrics: edit.metrics, digests: edit.digests,
            signatureHMACSHA256: edit.signatureHMACSHA256, preEditWeight: materialize(delta), preEditBias: edit.preEditBias
        )
        #expect(throws: SelfWriteError.rollbackMismatch("invalid saved weight")) {
            try SelfWriteOperator.rollback(receipt: invalid, into: linear)
        }
        #expect(linear.weight.asArray(Float.self) == post)
        let bias = MLXArray([Float(-1), 2])
        try linear.update(parameters: ModuleParameters.unflattened([("bias", bias)]), verify: [.noUnusedKeys, .shapeMismatch])
        #expect(throws: SelfWriteError.rollbackMismatch("bias changed after edit or invalid saved bias")) {
            try SelfWriteOperator.rollback(receipt: edit, into: linear)
        }
        #expect(linear.weight.asArray(Float.self) == post)
        let liveBias = try #require(linear.bias)
        #expect(liveBias.asArray(Float.self) == [-1, 2])
    }
}

extension W47SelfEvolutionRuntimeTests {
    @Test("SELFWRITE rejects an underestimated dominant singular value before mutating the layer")
    func selfWriteChecksSpectralLimitBeyondPowerIteration() throws {
        let linear = Self.makeDeterministicLinear(rows: 3, cols: 2, dtype: .float32, withBias: false)
        let before = linear.weight.asArray(Float.self)
        let delta = MLXArray([Float(0.49), 0, 0, 0.36, 0, 0.36], [3, 2])
        let expected = Float(0.36) * Float(2).squareRoot()
        do throws(SelfWriteError) {
            _ = try SelfWriteOperator.apply(delta: delta, to: linear)
            Issue.record("accepted a delta whose dominant singular value exceeds 0.5")
        } catch .spectralNormExceeded(let actual, let limit) {
            #expect(abs(actual - expected) < 1e-6)
            #expect(actual > limit && limit == 0.5)
        }
        #expect(linear.weight.asArray(Float.self) == before)
    }

    @Test("SELFWRITE admits a scaled double delta below the spectral limit even when its Frobenius norm is higher")
    func selfWriteCertifiesScaledSpectralNorm() throws {
        let linear = Self.makeDeterministicLinear(rows: 3, cols: 2, dtype: .float32, withBias: false)
        let delta = MLXArray([Float(0.98), 0, 0, 0.72, 0, 0.72], [3, 2]).asType(.float64, stream: .cpu)
        let config = SelfWriteConfig(maxSpectralNorm: 0.51)
        let receipt = try SelfWriteOperator.apply(delta: delta, scale: -0.5, to: linear, config: config)
        #expect(receipt.metrics.frobeniusNorm > config.maxSpectralNorm)
        #expect(abs(receipt.metrics.spectralNorm - Float(0.36) * Float(2).squareRoot()) < 1e-6)
        try SelfWriteOperator.rollback(receipt: receipt, into: linear)
    }

    @Test("SELFWRITE rejects double base tensors before dispatch even with optional dtype checks disabled")
    func selfWriteRejectsDoubleBase() throws {
        let config = SelfWriteConfig(requireFloatDType: false)
        let weight = MLXArray.zeros([2, 2])
        let delta = MLXArray.zeros([2, 2])
        let doubleLayer = Linear(weight: weight.asType(.float64, stream: .cpu), bias: nil)
        let doubleBias = Linear(weight: weight, bias: MLXArray.zeros([2], dtype: .float64, stream: .cpu))
        for layer in [doubleLayer, doubleBias] {
            #expect(throws: SelfWriteError.self) {
                _ = try SelfWriteOperator.apply(delta: delta, to: layer, config: config)
            }
        }
    }
}
