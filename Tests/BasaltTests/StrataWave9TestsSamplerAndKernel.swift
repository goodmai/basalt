import Foundation
import MLX
import MLXLMCommon
import Testing
@testable import BasaltCore
@testable import BasaltInference
@testable import BasaltServer

@Suite("Wave 9 F84 Two-Stage Partitioned Top-K Sampler Parity", .serialized)
struct StrataWave9F84Tests {
    @Test("PartitionedTopKSamplerKernel matches CPU reference for greedy, bias, and penalties across multi-part vocab")
    func partitionedGreedyBiasAndPenaltyParity() {
        let vocab = 5000
        let rows = 2
        var raw = [Float](repeating: -2.0, count: rows * vocab)
        raw[10] = 5.0
        raw[4500] = 4.9
        raw[vocab + 100] = 3.0
        raw[vocab + 4900] = 4.5
        let logits = MLXArray(raw, [rows, vocab])
        var bias = [Float](repeating: 0, count: vocab)
        bias[4500] = 2.0
        bias[10] = -10.0
        let biasArr = MLXArray(bias, [vocab])
        let hist = MLXArray([Int32(4900), Int32(4900), Int32(100), Int32(0)], [rows, 2])
        let config = PartitionedTopKSamplerConfig(
            topK: 16,
            temperature: 0.0,
            penalties: FusedGPUSamplerPenalties(repetition: 1.5, presence: 1.0, frequency: 0.5),
            seed: 42
        ).withPosition(7)
        let gpu = PartitionedTopKSamplerKernel.sample(logits: logits, config: config, bias: biasArr, penaltyHistory: hist, useMetal: true)
        let cpu = PartitionedTopKSamplerKernel.referenceSample(logits: logits, config: config, bias: biasArr, penaltyHistory: hist)
        eval(gpu, cpu)
        #expect(gpu.asArray(Int32.self) == cpu.asArray(Int32.self))
        #expect(gpu.asArray(Int32.self)[0] == 4500)
    }

    @Test("Position-keyed Philox 4x32-10 stochastic sampling matches CPU reference and stays batch-invariant")
    func partitionedStochasticPhiloxBatchInvariance() {
        let vocab = 4200
        var row0 = [Float](repeating: -5.0, count: vocab)
        row0[12] = 2.5
        row0[4100] = 2.4
        row0[4101] = 2.3
        var row1 = [Float](repeating: -5.0, count: vocab)
        row1[99] = 3.0
        let config = PartitionedTopKSamplerConfig(topK: 8, topP: 0.95, minP: 0.05, temperature: 0.8, seed: 12345).withPosition(19)
        let soloGPU = PartitionedTopKSamplerKernel.sample(logits: MLXArray(row0, [1, vocab]), config: config, useMetal: true)
        let batchGPU = PartitionedTopKSamplerKernel.sample(logits: MLXArray(row0 + row1, [2, vocab]), config: config, useMetal: true)
        let soloCPU = PartitionedTopKSamplerKernel.referenceSample(logits: MLXArray(row0, [1, vocab]), config: config)
        eval(soloGPU, batchGPU, soloCPU)
        #expect(soloGPU.asArray(Int32.self)[0] == soloCPU.asArray(Int32.self)[0])
        #expect(soloGPU.asArray(Int32.self)[0] == batchGPU.asArray(Int32.self)[0])
    }
}

@Suite("Wave 9 F86 Logit Bias Validation and Processor")
struct StrataWave9F86Tests {
    @Test("ValidatedLogitBias parses OpenAI dictionary and llama.cpp pair list and rejects malformed inputs")
    func logitBiasParsingAndValidation() throws {
        let dictBias = try #require(try ValidatedLogitBias.parse(["9419": -100.0, "42": 2.5], vocabSize: 10_000))
        #expect(dictBias.entries.first(where: { $0.tokenId == 9419 })?.bias == -.infinity)
        let pairBias = try #require(try ValidatedLogitBias.parse([[9419, false], [42, 2.5]], vocabSize: 10_000))
        #expect(pairBias.cacheKey == dictBias.cacheKey)
        #expect(throws: BasaltError.self) { _ = try ValidatedLogitBias.parse([[42, 1.0], [42, 2.0]], vocabSize: 10_000) }
        #expect(throws: BasaltError.self) { _ = try ValidatedLogitBias.parse(["50": 101.0], vocabSize: 100) }
        #expect(throws: BasaltError.self) { _ = try ValidatedLogitBias.parse(["100": 1.0], vocabSize: 100) }
        #expect(throws: BasaltError.self) { _ = try ValidatedLogitBias.parse(["0": -100.0, "1": -100.0], vocabSize: 2) }
    }

    @Test("LogitBiasProcessor applies bias without mutating raw logits and FusedGPUSamplerKernel.samplePartitioned supports bias")
    func logitBiasProcessorNonMutating() {
        let bias = ValidatedLogitBias(entries: [LogitBiasEntry(tokenId: 1, bias: 10.0), LogitBiasEntry(tokenId: 0, bias: -.infinity)])
        let proc = LogitBiasProcessor(bias: bias)
        let raw = MLXArray([Float](arrayLiteral: 5.0, 1.0, 0.0, -1.0), [1, 4])
        let adjusted = proc.process(logits: raw)
        eval(raw, adjusted)
        #expect(raw.asArray(Float.self)[0] == 5.0)
        #expect(adjusted.asArray(Float.self)[0] == -.infinity)
        #expect(adjusted.asArray(Float.self)[1] == 11.0)
        let sampled = FusedGPUSamplerKernel.samplePartitioned(logits: raw, config: FusedGPUSamplerConfig(temperature: 0.0, topK: 4), bias: bias, useMetal: false)
        eval(sampled)
        #expect(sampled.asArray(Int32.self)[0] == 1)
    }
}

@Suite("Wave 9 F88 Split Engine, F93 MSL Dumper, and F94 Forward NaN Bisector", .serialized)
struct StrataWave9F88F93F94Tests {
    @Test("SplitEngineAutoSelectPolicy selects tensor-parallel only when qualified and falls back with single log line")
    func splitEngineSelectorAndSelfTest() {
        let nodes = [
            SplitEngineHardwareNode(peerId: "n0", chipFamily: "M4Max", freeMemoryBytes: 32_000_000_000, naxSupported: true),
            SplitEngineHardwareNode(peerId: "n1", chipFamily: "M4Max", freeMemoryBytes: 32_000_000_000, naxSupported: true),
        ]
        let pass = MetalFENAXCanary.runSplitSelfTest(
            nodes: nodes,
            actualTensorDTypes: ["BF16", "Q4_K"],
            requiredShardMemoryBytes: 8_000_000_000,
            peerRoundTripProbe: { ["n0->n1": 80.0] }
        )
        #expect(pass.mode == .tensorParallel)
        #expect(pass.kernelSelfTestPassed)
        let badDType = SplitEngineAutoSelectPolicy.evaluate(
            nodes: nodes,
            actualTensorDTypes: ["IQ1_BAD"],
            requiredShardMemoryBytes: 8_000_000_000,
            kernelSelfTestPassed: true,
            peerRoundTripGbps: ["n0->n1": 80.0]
        )
        #expect(!badDType.mode.isTensorParallel)
        #expect(badDType.summaryLogLine.contains("fallback to pipeline split"))
    }

    @Test("BasaltMetalMSLDumper writes numbered msl and index.txt when BASALT_MSL_DUMP_DIR is set")
    func mslDumperWritesFiles() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("basalt_msl_dump_\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        BasaltMetalMSLDumper.dumpIfConfigured(
            kernelName: "test_kernel",
            header: "#include <metal_stdlib>",
            source: "return;",
            templateDefines: ["N": "64"],
            environment: ["BASALT_MSL_DUMP_DIR": dir.path]
        )
        let indexText = try String(contentsOf: dir.appendingPathComponent("index.txt"), encoding: .utf8)
        let mslText = try String(contentsOf: dir.appendingPathComponent("000.msl"), encoding: .utf8)
        #expect(indexText.contains("000.msl: test_kernel"))
        #expect(mslText.contains("#define N 64"))
        #expect(mslText.contains("kernel void test_kernel_body()"))
    }

    #if DEBUG
    @Test("ForwardNaNBisector replays barrier groups and identifies offending kernel and bound weight tensor")
    func forwardNaNBisectorPinpointsStage() throws {
        let stages = [
            ForwardNaNBisectorStage(stageIndex: 0, barrierGroup: 0, modulePath: "blk.0.attn", kernelName: "qkv_proj", boundWeightTensorNames: ["blk.0.attn_qkv.weight"]) { x in
                x + 1.0
            },
            ForwardNaNBisectorStage(stageIndex: 1, barrierGroup: 1, modulePath: "blk.0.hc", kernelName: "gr_up", boundWeightTensorNames: ["blk.0.hc_attn_up.weight"]) { x in
                x * MLXArray(Float.nan)
            },
        ]
        let report = try #require(try ForwardNaNBisector.bisect(freshInputEmbedding: { MLXArray([Float](arrayLiteral: 1, 2, 3, 4), [2, 2]) }, stages: stages))
        #expect(report.barrierGroup == 1)
        #expect(report.kernelName == "gr_up")
        #expect(report.boundWeightTensorNames == ["blk.0.hc_attn_up.weight"])
        #expect(report.nonFiniteCount == 4)
    }
    #endif
}
