@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 MACaQ fused decode linear, gather, overlapSiblings, prefetch gating, and TinyModel #228 parity (#1286)", .serialized)
struct Qwen4DecodeBoostParityTests {
    @Test("MACaQQuantizedLinear fused small-M FP16/BF16 matches unfused and CPU reference across narrow and wide N")
    func denseFusedLinearSmallMAndPrefillFallbackParity() throws {
        let cases: [(bits: Int, group: Int, block: Int, nOut: Int, k: Int, rows: Int, hasBias: Bool)] = [
            (4, 64, 64, 256, 256, 1, false),
            (4, 64, 64, 640, 256, 1, true),
            (4, 64, 64, 256, 256, 4, false),
            (4, 64, 64, 640, 256, 8, false),
            (3, 64, 64, 256, 256, 1, false),
            (4, 32, 32, 128, 128, 1, true),
            (4, 128, 64, 256, 256, 1, false),
            (4, 64, 64, 256, 256, 16, false),
        ]
        for (idx, cfg) in cases.enumerated() {
            let wDense = MLXRandom.normal([cfg.nOut, cfg.k], key: MLXRandom.key(UInt64(12860 + idx * 10))).asType(.bfloat16)
            let q = MLX.quantized(wDense, groupSize: cfg.group, bits: cfg.bits, mode: .affine)
            let preScale = MLXRandom.uniform(low: 0.5, high: 1.5, [cfg.k], key: MLXRandom.key(UInt64(12861 + idx * 10))).asType(.bfloat16)
            let bias: MLXArray? = cfg.hasBias
                ? MLXRandom.normal([cfg.nOut], key: MLXRandom.key(UInt64(12862 + idx * 10))).asType(.bfloat16)
                : nil
            var spec = MACaQLayerSpec(bits: cfg.bits, groupSize: cfg.group, mode: .affine, hadamardBlock: cfg.block)
            spec.hasBias = cfg.hasBias
            let packed = MACaQPackedWeights(weight: q.wq, scales: q.scales, biases: q.biases)
            let layer = MACaQQuantizedLinear(packed: packed, bias: bias, preScale: preScale, spec: spec, activationMode: .fp16)
            layer.train(false)

            let x = MLXRandom.normal([1, cfg.rows, cfg.k], key: MLXRandom.key(UInt64(12863 + idx * 10))).asType(.bfloat16)
            let got = layer(x).asType(.float32)

            let rotated = MACaQFusedKernels.blockHadamard(x, scaleVector: preScale, blockSize: cfg.block, isInverse: false)
            var ref = MLX.quantizedMM(
                rotated, q.wq, scales: q.scales, biases: q.biases,
                transpose: true, groupSize: cfg.group, bits: cfg.bits, mode: .affine
            ).asType(.float32)
            if let bias { ref = ref + bias.asType(.float32) }

            let inputs = MACaQFusedLinearInputs(packed: packed, preScale: preScale, spec: spec, bias: bias, activationMode: .fp16)
            let cpuRef = Device.withDefaultDevice(.cpu) { MACaQFusedMatmul.linear(x, inputs: inputs).asType(.float32) }
            eval(got, ref, cpuRef)

            #expect(abs(got - ref).max().item(Float.self) <= 0.25)
            #expect(abs(got - cpuRef).max().item(Float.self) <= 0.25)
            let x32 = x.asType(.float32)
            let got32 = layer(x32)
            let cpu32 = Device.withDefaultDevice(.cpu) { MACaQFusedMatmul.linear(x32, inputs: inputs) }
            eval(got32, cpu32)
            #expect(abs(got32 - cpu32).max().item(Float.self) < 1e-3)
            if cfg.rows > MACaQFusedMatmul.maxFP16LinearRows {
                #expect(!MACaQFusedMatmul.supportsLinear(x, inputs: inputs))
            }
        }
    }

    @Test("MACaQFusedMatmul.gather handles separate slot and resident preScale indices with zero-copy X broadcast")
    func gatherSeparatePreIndicesAndZeroCopyBroadcast() {
        let bank = Self.makeExpertBank()
        let slotIndices = MLXArray([Int32(0), 2, 5, 1, 4, 3, 2, 0]).reshaped(1, 1, 8)
        let expertIndices = MLXArray([Int32(9), 7, 3, 8, 2, 6, 4, 1]).reshaped(1, 1, 8)
        let xBroadcast = MLXRandom.normal([1, 1, 1, 1, bank.k], key: MLXRandom.key(12904)).asType(.bfloat16)

        let inputs = MACaQFusedGatherInputs(
            packed: bank.packed, preScale: bank.preScale, spec: bank.spec, bias: bank.bias, preScaleIndices: expertIndices)
        #expect(MACaQFusedMatmul.supportsGather(xBroadcast, indices: slotIndices, inputs: inputs))

        let got = MACaQFusedMatmul.gather(xBroadcast, indices: slotIndices, inputs: inputs).asType(.float32)
        let rotatedRef = MACaQFusedKernels.switchBlockHadamard(
            xBroadcast, indices: expertIndices, preScale: bank.preScale, blockSize: bank.spec.hadamardBlock, numExperts: bank.totalExperts)
        let qmmRef = MLX.gatherQuantizedMM(
            rotatedRef, bank.packed.weight, scales: bank.packed.scales, biases: bank.packed.biases, rhsIndices: slotIndices,
            transpose: true, groupSize: bank.spec.groupSize, bits: bank.spec.bits, mode: .affine)
            + expandedDimensions(bank.bias.take(slotIndices, axis: 0), axis: -2)
        let cpuRef = Device.withDefaultDevice(.cpu) {
            MACaQFusedMatmul.gather(xBroadcast, indices: slotIndices, inputs: inputs).asType(.float32)
        }
        eval(got, qmmRef, cpuRef)
        #expect(abs(got - qmmRef.asType(.float32)).max().item(Float.self) <= 0.25)
        #expect(abs(got - cpuRef).max().item(Float.self) <= 0.25)
        let x32 = xBroadcast.asType(.float32)
        let got32 = MACaQFusedMatmul.gather(x32, indices: slotIndices, inputs: inputs)
        let cpu32 = Device.withDefaultDevice(.cpu) { MACaQFusedMatmul.gather(x32, indices: slotIndices, inputs: inputs) }
        eval(got32, cpu32)
        #expect(abs(got32 - cpu32).max().item(Float.self) < 1e-3)
    }

    @Test("MACaQFusedMatmul.gather supports multi-token zero-copy broadcast and zeroes OOB slot or preScale indices")
    func gatherMultiTokenAndOOBMasking() {
        let bank = Self.makeExpertBank()
        let xMulti = MLXRandom.normal([1, 4, 1, 1, bank.k], key: MLXRandom.key(12905)).asType(.bfloat16)
        let slotMulti = MLXArray((0 ..< 32).map { Int32($0 % bank.residentSlots) }).reshaped(1, 4, 8)
        let expMulti = MLXArray((0 ..< 32).map { Int32(($0 * 3) % bank.totalExperts) }).reshaped(1, 4, 8)
        let multiInputs = MACaQFusedGatherInputs(
            packed: bank.packed, preScale: bank.preScale, spec: bank.spec, bias: nil, preScaleIndices: expMulti)
        let gotMulti = MACaQFusedMatmul.gather(xMulti, indices: slotMulti, inputs: multiInputs).asType(.float32)
        let cpuMulti = Device.withDefaultDevice(.cpu) {
            MACaQFusedMatmul.gather(xMulti, indices: slotMulti, inputs: multiInputs).asType(.float32)
        }
        eval(gotMulti, cpuMulti)
        #expect(abs(gotMulti - cpuMulti).max().item(Float.self) <= 0.25)

        let xSingle = MLXRandom.normal([1, 1, 1, 1, bank.k], key: MLXRandom.key(12906)).asType(.bfloat16)
        let oobSlots = MLXArray([Int32(-1), 0, Int32(bank.residentSlots), 1]).reshaped(1, 1, 4)
        let oobExperts = MLXArray([Int32(0), -1, 1, Int32(bank.totalExperts)]).reshaped(1, 1, 4)
        let oobInputs = MACaQFusedGatherInputs(
            packed: bank.packed, preScale: bank.preScale, spec: bank.spec, bias: bank.bias, preScaleIndices: oobExperts)
        let gotOOB = MACaQFusedMatmul.gather(xSingle, indices: oobSlots, inputs: oobInputs).asType(.float32)
        let cpuOOB = Device.withDefaultDevice(.cpu) {
            MACaQFusedMatmul.gather(xSingle, indices: oobSlots, inputs: oobInputs).asType(.float32)
        }
        eval(gotOOB, cpuOOB)
        #expect(abs(gotOOB).max().item(Float.self) == 0)
        #expect(abs(cpuOOB).max().item(Float.self) == 0)
    }

    @Test("Qwen4GatedResidual mixOnly, Qwen4MLP, and Qwen4Attention compiled fusions match unfused references")
    func qwen4ShapelessFusionParity() throws {
        let cfg = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(TinyModel.Family.qwen4MoeConfig.utf8))
        let res = Qwen4GatedResidual(cfg.base)
        let hyper = MLXRandom.normal([1, 4, cfg.base.hcCount * cfg.base.hiddenSize], key: MLXRandom.key(12910)).asType(.bfloat16)
        let fullMix = res.mix(hyper).mixed
        let fastMix = res.mixOnly(hyper)
        eval(fullMix, fastMix)
        #expect(abs(fullMix.asType(.float32) - fastMix.asType(.float32)).max().item(Float.self) == 0)

        let mlp = Qwen4MLP(hiddenSize: cfg.base.hiddenSize, intermediateSize: cfg.base.intermediateSize)
        let x = MLXRandom.normal([1, 5, cfg.base.hiddenSize], key: MLXRandom.key(12911)).asType(.bfloat16)
        mlp.train(false)
        let mlpEval = mlp(x).asType(.float32)
        mlp.train(true)
        let mlpTrain = mlp(x).asType(.float32)
        eval(mlpEval, mlpTrain)
        #expect(abs(mlpEval - mlpTrain).max().item(Float.self) < 1e-3)

        let attn = Qwen4Attention(cfg.base)
        let rope = Qwen4RotaryEmbedding(cfg.base)
        let pos = MLXArray(Int32(0) ..< Int32(5)).reshaped(1, 5)
        let (cos, sin) = rope.cosSin(positions: pos, dtype: .bfloat16)
        attn.train(false)
        let attnEval = attn(x, cos: cos, sin: sin, cache: nil).asType(.float32)
        attn.train(true)
        let attnTrain = attn(x, cos: cos, sin: sin, cache: nil).asType(.float32)
        eval(attnEval, attnTrain)
        #expect(abs(attnEval - attnTrain).max().item(Float.self) < 1e-3)
    }

    @Test("TinyModel.make(.qwen4Moe) MACaQ streamed decode with overlapSiblings matches resident greedy tokens and ForwardProbe (#228)")
    func tinyQwen4MoeMACaQStreamedDecodeAndPrefillParity() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qwen4moe-decode-boost-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let base = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        try Qwen4MoeWave12Fixtures.writeMACaQQwen4MoeFixture(from: base, to: root)

        let resident = try #require(await MACaQNativeLoader.loadContainer(
            from: root, tokenizerLoader: DefaultTokenizerLoader(), pleOnDisk: true))
        let streamed = try #require(await ExpertStreamingLoader.loadContainer(
            from: root, streaming: ExpertStreaming(cacheBytes: ByteCount(1)), kvBytes: .zero, tokenizerLoader: DefaultTokenizerLoader()))

        await streamed.perform { context in
            guard let store = ExpertStreamingLoader.store(in: context.model) else { return }
            let capForFourExperts = store.layouts.reduce(ByteCount.zero) { $0 + $1.expertBytes } * 4
            try? store.configureSlots(capacity: capForFourExperts)
            store.resetStats()
        }

        let prompt: [Int32] = (0 ..< 20).map { Int32(($0 * 11 + 7) % 256) }
        let refRun = try await Self.runGreedy(container: resident, prompt: prompt, steps: 8, recordProbe: false)
        let streamRun = try await Self.runGreedy(container: streamed, prompt: prompt, steps: 8, recordProbe: true)

        let maxPrefillDiff = zip(refRun.prefill, streamRun.prefill).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        #expect(maxPrefillDiff < 0.05)
        #expect(streamRun.tokens == refRun.tokens)
        #expect(streamRun.hits > 0 && streamRun.misses > 0)
        #expect(streamRun.probedLayers == 4)
    }

    @Test("ExpertStore shouldRunNextLayerPrediction skips fully resident tables and zero-budget gates with periodic re-probe")
    func nextLayerPredictionSkipPolicy() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "expert-pred-policy-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let shardURL = dir.appending(path: "weights.bin")
        try Data(repeating: 0, count: 65_536).write(to: shardURL)

        let tensor = ExpertTensor(file: 0, offset: 0, expertBytes: 64, shape: [4, 4], dtype: .float32)
        let layouts = [
            ExpertLayout(path: "model.layers.0.mlp.switch_mlp.up_proj", numExperts: 4, weight: tensor),
            ExpertLayout(path: "model.layers.1.mlp.switch_mlp.up_proj", numExperts: 4, weight: tensor),
        ]
        let store = try ExpertStore(files: [shardURL], layouts: layouts, capacity: ByteCount(64 * 8))
        let next = store.groups[1]

        #expect(store.shouldRunNextLayerPrediction(next: next))
        _ = store.modules[next.entry].table.place([0, 1, 2, 3])
        #expect(store.modules[next.entry].table.residentCount == 4)
        #expect(!store.shouldRunNextLayerPrediction(next: next))

        try store.configureSlots(capacity: ByteCount(64 * 4))
        let nextTight = store.groups[1]
        nextTight.gate = ExpertPrefetchGate(topK: 4)
        for _ in 0 ..< 5 { nextTight.gate.observe(predicted: [0, 1, 2, 3], actual: Set([99])) }
        #expect(nextTight.gate.budget == 0)
        #expect(store.shouldRunNextLayerPrediction(next: nextTight))
        for _ in 0 ..< 63 { #expect(!store.shouldRunNextLayerPrediction(next: nextTight)) }
        #expect(store.shouldRunNextLayerPrediction(next: nextTight))
    }
}

private extension Qwen4DecodeBoostParityTests {
    struct ExpertBankFixture {
        let totalExperts = 10
        let residentSlots = 6
        let k = 256
        let packed: MACaQPackedWeights
        let preScale: MLXArray
        let bias: MLXArray
        let spec: MACaQLayerSpec
    }

    static func makeExpertBank() -> ExpertBankFixture {
        let (totalExperts, residentSlots, nOut, k) = (10, 6, 128, 256)
        let wFull = MLXRandom.normal([totalExperts, nOut, k], key: MLXRandom.key(12901)).asType(.bfloat16)
        var (wqList, scList, biList) = ([MLXArray](), [MLXArray](), [MLXArray]())
        for e in 0 ..< residentSlots {
            let q = MLX.quantized(wFull[e], groupSize: 64, bits: 3, mode: .affine)
            wqList.append(q.wq)
            scList.append(q.scales.asType(.bfloat16))
            biList.append(q.biases!.asType(.bfloat16))
        }
        return ExpertBankFixture(
            packed: MACaQPackedWeights(weight: stacked(wqList), scales: stacked(scList), biases: stacked(biList)),
            preScale: MLXRandom.uniform(low: 0.6, high: 1.4, [totalExperts, k], key: MLXRandom.key(12902)).asType(.bfloat16),
            bias: MLXRandom.normal([residentSlots, nOut], key: MLXRandom.key(12903)).asType(.bfloat16),
            spec: MACaQLayerSpec(bits: 3, groupSize: 64, mode: .affine, hadamardBlock: 64))
    }

    static func runGreedy(
        container: ModelContainer, prompt: [Int32], steps: Int, recordProbe: Bool
    ) async throws -> (prefill: [Float], tokens: [Int32], hits: Int, misses: Int, probedLayers: Int) {
        try await container.perform { context in
            let qwen = context.model as! Qwen4ExpModel
            let cache = try qwen.newCache(parameters: nil)
            let prefillLogits = qwen(MLXArray(prompt).reshaped(1, prompt.count), cache: cache).asType(.float32)
            eval(prefillLogits)
            var nextToken = argMax(prefillLogits[0, -1, 0...]).item(Int32.self)
            var tokens: [Int32] = [nextToken]
            var lastProbed = 0
            for _ in 0 ..< steps {
                let probe = recordProbe ? RecordingQwen4Probe() : nil
                let step = probe.map { p in
                    withBasaltForwardProbe(p) { qwen(MLXArray([nextToken]).reshaped(1, 1), cache: cache).asType(.float32) }
                } ?? qwen(MLXArray([nextToken]).reshaped(1, 1), cache: cache).asType(.float32)
                eval(step)
                if let probe { lastProbed = probe.layerCount }
                nextToken = argMax(step[0, -1, 0...]).item(Int32.self)
                tokens.append(nextToken)
            }
            let stats = ExpertStreamingLoader.store(in: qwen)?.stats
            return (prefillLogits.asArray(Float.self), tokens, stats?.hits ?? 0, stats?.misses ?? 0, lastProbed)
        }
    }
}

private final class RecordingQwen4Probe: ForwardProbe {
    var layerCount = 0

    func residual(layer _: Int, _ hidden: MLXArray) -> MLXArray {
        layerCount += 1
        return hidden
    }

    func wantsAttention(layer _: Int) -> Bool { false }
    func attentionWeights(layer _: Int, _ weights: MLXArray) {}
    func headMask(layer _: Int) -> MLXArray? { nil }
    func headOutputs(layer _: Int, _ perHead: MLXArray) {}
    func routerLogits(layer _: Int, _ logits: MLXArray) {}
    func routerTopK(layer _: Int, indices _: MLXArray, gates _: MLXArray) {}
    func expertMask(layer _: Int) -> MLXArray? { nil }
}
