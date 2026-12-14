import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("PHOTON looped trunk, Block AttnRes, stable_stop, and PV-MACaQ bridge (#1354)", .serialized)
struct PHOTONLoopedTrunkTests {
    private func makeTinyBaseConfig() -> PHOTONConfiguration {
        var cfg = PHOTONConfiguration(
            vocabSize: 32,
            levels: 2,
            chunkFactors: [4, 4],
            conditioningLengths: [2, 2],
            decodingMode: .hierGen,
            recursiveLossAlpha: 0.3
        )
        cfg.hiddenDim = 32
        cfg.intermediateDim = 64
        cfg.numLayers = 1
        cfg.numHeads = 4
        cfg.numKVHeads = 2
        cfg.headDim = 8
        return cfg
    }

    private func makeExecutor(
        maxLoops: Int = 4,
        earlyExitThreshold: Float = 0.0,
        useBlockAttnRes: Bool = true,
        adalnRank: Int = 8,
        seed: UInt64 = 1354
    ) throws -> LoopedPHOTONExecutor {
        let cfg = PHOTONLoopedConfiguration(
            base: makeTinyBaseConfig(),
            loopSpec: PHOTONLoopedSpec(
                maxLoops: maxLoops,
                earlyExitThreshold: earlyExitThreshold,
                useBlockAttnRes: useBlockAttnRes,
                adalnRank: adalnRank
            ),
            protectionSpec: PVMACaQProtectedBridgeSpec()
        )
        return try withRandomState(MLXRandom.RandomState(seed: seed)) {
            let executor = try LoopedPHOTONExecutor(configuration: cfg)
            eval(executor)
            return executor
        }
    }

    private func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        eval(a, b)
        return abs(a - b).max().item(Float.self)
    }

    @Test("Validates PHOTONLoopedSpec, PHOTONLoopedConfiguration, and Codable round-trip")
    func loopedSpecValidationAndCodable() throws {
        let valid = try PHOTONLoopedSpec(
            maxLoops: 4,
            earlyExitThreshold: 0.02,
            useBlockAttnRes: true,
            adalnRank: 16
        ).validated()
        #expect(valid.maxLoops == 4)

        let fullConfig = try PHOTONLoopedConfiguration(
            base: makeTinyBaseConfig(),
            loopSpec: valid,
            protectionSpec: PVMACaQProtectedBridgeSpec()
        ).validated()
        let encoded = try JSONEncoder().encode(fullConfig)
        let decoded = try JSONDecoder().decode(PHOTONLoopedConfiguration.self, from: encoded).validated()
        #expect(decoded == fullConfig)

        let flatJSON = """
        {
            "model_type": "photon",
            "vocab_size": 32,
            "levels": 2,
            "chunk_factors": [4, 4],
            "conditioning_lengths": [2, 2],
            "hidden_dim": 32,
            "intermediate_dim": 64,
            "num_layers": 1,
            "num_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "loop_spec": {
                "max_loops": 3,
                "early_exit_threshold": 0.01,
                "use_block_attn_res": false,
                "adaln_rank": 12
            }
        }
        """
        let flatDecoded = try JSONDecoder().decode(PHOTONLoopedConfiguration.self, from: Data(flatJSON.utf8)).validated()
        #expect(flatDecoded.loopSpec.maxLoops == 3)
        #expect(flatDecoded.loopSpec.useBlockAttnRes == false)

        #expect(throws: BasaltError.self) {
            _ = try PHOTONLoopedSpec(maxLoops: 0).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONLoopedSpec(maxLoops: 5).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONLoopedSpec(earlyExitThreshold: -0.01).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONLoopedSpec(earlyExitThreshold: .nan).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try PHOTONLoopedSpec(adalnRank: 0).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try LoopedPHOTONExecutor(configuration: fullConfig, eps: 0)
        }
    }

    @Test("Validates PVMACaQProtectedBridgeSpec bit-width policy, key matching, and byte savings")
    func protectedBridgeValidationPatternMatchingAndSavings() throws {
        let spec = try PVMACaQProtectedBridgeSpec(
            routedExpertBits: 3,
            trunkBits: 4,
            protectedBridgeBits: 16,
            customProtectedPatterns: ["factual_ple"]
        ).validated()

        let encoded = try JSONEncoder().encode(spec)
        let decoded = try JSONDecoder().decode(PVMACaQProtectedBridgeSpec.self, from: encoded).validated()
        #expect(decoded == spec)

        #expect(spec.isProtectedTensorKey("levels.0.encoder.layers.0.mlp.router.weight"))
        #expect(spec.isProtectedTensorKey("levels.1.encoder.layers.0.mlp.gate.weight"))
        #expect(spec.isProtectedTensorKey("levels.0.chunker.proj.weight"))
        #expect(spec.isProtectedTensorKey("levels.1.converter.conv.weight"))
        #expect(spec.isProtectedTensorKey("loop_adaln.e_loop.weight"))
        #expect(spec.isProtectedTensorKey("block_attn_res.query"))
        #expect(spec.isProtectedTensorKey("encoder_embed_tokens.weight"))
        #expect(spec.isProtectedTensorKey("levels.0.factual_ple.table"))

        #expect(spec.isProtectedTensorKey("levels.1.encoder.layers.0.mlp.experts.0.gate_proj.weight") == false)
        #expect(spec.isProtectedTensorKey("trunk.layers.0.mlp.switch_mlp.up_proj.weight") == false)
        #expect(spec.isProtectedTensorKey("trunk.layers.0.self_attn.q_proj.weight") == false)

        #expect(spec.bitWidth(forTensorKey: "loop_adaln.e_loop.weight") == 16)
        #expect(spec.bitWidth(forTensorKey: "levels.1.encoder.layers.0.mlp.experts.0.gate_proj.weight") == 3)
        #expect(spec.bitWidth(forTensorKey: "trunk.layers.0.self_attn.q_proj.weight") == 4)

        let budget = spec.estimateByteBudget(namedParameterCounts: [
            ("encoder_embed_tokens.weight", 1_000_000),
            ("levels.0.chunker.proj.weight", 250_000),
            ("loop_adaln.e_loop.weight", 10_000),
            ("trunk.layers.0.self_attn.q_proj.weight", 2_000_000),
            ("levels.1.encoder.layers.0.mlp.experts.0.gate_proj.weight", 20_000_000),
        ])
        #expect(budget.bf16TotalBytes == 46_520_000)
        #expect(budget.protectedBridgeBytes == 2_520_000)
        #expect(budget.quantizedTotalBytes < budget.bf16TotalBytes)
        #expect(budget.savedBytes == budget.bf16TotalBytes - budget.quantizedTotalBytes)
        #expect(budget.compressionRatio > 3.0)
        #expect(budget.savingsPercent > 65.0)

        #expect(throws: BasaltError.self) {
            _ = try PVMACaQProtectedBridgeSpec(routedExpertBits: 2).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try PVMACaQProtectedBridgeSpec(trunkBits: 8).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try PVMACaQProtectedBridgeSpec(protectedBridgeBits: 4).validated()
        }
    }

    @Test("Executes fixed K=4 looped latent trunk pass with finite [B, T/16, D] shapes")
    func fixedFourLoopForwardPass() throws {
        let executor = try makeExecutor(maxLoops: 4, earlyExitThreshold: 0.0, useBlockAttnRes: true)
        let latents = withRandomState(MLXRandom.RandomState(seed: 19)) {
            MLXRandom.normal([2, 3, 32]) * 0.25
        }
        let result = executor.execute(latents)
        eval(result.hiddenStates)

        #expect(result.executedLoops == 4)
        #expect(result.stoppedEarly == false)
        #expect(result.stoppingResiduals.count == 4)
        #expect(result.stoppingResiduals.allSatisfy { $0.isFinite && $0 >= 0 })
        #expect(result.hiddenStates.shape == [2, 3, 32])
        #expect(isFinite(result.hiddenStates).all().item(Bool.self))

        let callableOut = executor(latents)
        #expect(maxAbsDiff(callableOut, result.hiddenStates) < 1e-6)

        let emptyResult = executor.execute(MLXArray.zeros([1, 0, 32], dtype: .float32))
        #expect(emptyResult.executedLoops == 0)
        #expect(emptyResult.stoppingResiduals.isEmpty)
        #expect(emptyResult.hiddenStates.shape == [1, 0, 32])
    }

    @Test("Halts early via stable_stop when relative residual norm drops below threshold")
    func stableStopEarlyHalting() throws {
        let executor = try makeExecutor(maxLoops: 4, earlyExitThreshold: 0.05, useBlockAttnRes: true)
        let latents = MLXArray.ones([1, 2, 32], dtype: .float32)

        let result = executor.execute(latents) { _, loopIndex in
            if loopIndex == 0 {
                return MLXArray.ones([1, 2, 32], dtype: .float32) * 2.0
            }
            return MLXArray.zeros([1, 2, 32], dtype: .float32)
        }
        eval(result.hiddenStates)

        #expect(result.stoppedEarly == true)
        #expect(result.executedLoops == 2)
        #expect(result.executedLoops < executor.configuration.loopSpec.maxLoops)
        #expect(result.stoppingResiduals.count == 2)
        #expect(result.stoppingResiduals[0] > 0.05)
        #expect(result.stoppingResiduals[1] < 0.05)
        #expect(isFinite(result.hiddenStates).all().item(Bool.self))
    }

    @Test("BlockAttnRes produces finite depth-wise attention output distinct from unlooped identity and non-AttnRes loops")
    func blockAttnResDiffersFromIdentityAndPlainResidual() throws {
        let latents = withRandomState(MLXRandom.RandomState(seed: 71)) {
            MLXRandom.normal([1, 4, 32]) * 0.3
        }
        let attnResModule = withRandomState(MLXRandom.RandomState(seed: 72)) {
            let module = PHOTONBlockAttnRes(hiddenDim: 32, rmsNormEps: 1e-5)
            eval(module)
            return module
        }
        let state1 = latents * 1.4 + 0.1
        let state2 = latents * 0.6 - 0.2
        let attended = attnResModule([latents, state1, state2])
        eval(attended)
        #expect(attended.shape == latents.shape)
        #expect(isFinite(attended).all().item(Bool.self))
        #expect(maxAbsDiff(attended, latents) > 1e-3)

        let withAttnRes = try makeExecutor(maxLoops: 4, earlyExitThreshold: 0.0, useBlockAttnRes: true, seed: 88)
        let withoutAttnRes = try makeExecutor(maxLoops: 4, earlyExitThreshold: 0.0, useBlockAttnRes: false, seed: 88)
        let sharedParams = withAttnRes.parameters().flattened().filter { !$0.0.hasPrefix("block_attn_res.") }
        withoutAttnRes.update(parameters: ModuleParameters.unflattened(sharedParams))
        eval(withoutAttnRes)

        let resWith = withAttnRes.execute(latents)
        let resWithout = withoutAttnRes.execute(latents)

        #expect(isFinite(resWith.hiddenStates).all().item(Bool.self))
        #expect(maxAbsDiff(resWith.hiddenStates, latents) > 1e-3)
        #expect(maxAbsDiff(resWith.hiddenStates, resWithout.hiddenStates) > 1e-5)
    }
}
