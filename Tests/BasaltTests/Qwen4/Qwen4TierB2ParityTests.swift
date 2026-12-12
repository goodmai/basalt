@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4 Tier B2 GPU slot maps, fused Q3/Q4 kernels, cache rollback, and TinyModel #228 parity (#1307)", .serialized)
struct Qwen4TierB2ParityTests {
    @Test("Qwen4TierB2Kernels moeUpGateQ3Silu and moeDownQ3ReduceAct match unfused MLX reference and flag missing slots")
    func moeUpGateAndDownActParity() {
        let (slots, totalE, kIn, inter, nOut) = (6, 10, 256, 512, 256)
        let up = Self.makeQ3Bank(slots: slots, nOut: inter, k: kIn, seed: 130701)
        let gate = Self.makeQ3Bank(slots: slots, nOut: inter, k: kIn, seed: 130702)
        let down = Self.makeQ3Bank(slots: slots, nOut: nOut, k: inter, seed: 130703)
        let upPre = MLXRandom.uniform(low: 0.7, high: 1.3, [totalE, kIn], key: MLXRandom.key(130704)).asType(.bfloat16)
        let gatePre = MLXRandom.uniform(low: 0.7, high: 1.3, [totalE, kIn], key: MLXRandom.key(130705)).asType(.bfloat16)
        let downPre = MLXRandom.uniform(low: 0.7, high: 1.3, [totalE, inter], key: MLXRandom.key(130706)).asType(.bfloat16)

        let slotMapHost: [Int32] = [2, -1, 0, 4, -1, 1, 5, -1, 3, -1]
        let slotMap = MLXArray(slotMapHost)
        let hitExperts = MLXArray([Int32(0), 2, 3, 8]).reshaped(1, 1, 4)
        let hitSlots = MLXArray([Int32(2), 0, 4, 3]).reshaped(1, 1, 4)
        let routerW = MLXArray([Float(0.4), 0.3, 0.2, 0.1]).reshaped(1, 1, 4)
        let x = MLXRandom.normal([1, 1, kIn], key: MLXRandom.key(130707)).asType(.bfloat16)
        let sharedOut = MLXRandom.normal([1, 1, nOut], key: MLXRandom.key(130708)).asType(.bfloat16)
        let sharedGate = MLXRandom.normal([1, 1, 1], key: MLXRandom.key(130709)).asType(.bfloat16)

        let upGate = Qwen4TierB2Kernels.moeUpGateQ3Silu(Qwen4MoEUpGateInputs(
            x: x, expertIndices: hitExperts,
            up: Qwen4ExpertProjView(slotMap: slotMap, preScale: upPre, packed: up),
            gate: Qwen4ExpertProjView(slotMap: slotMap, preScale: gatePre, packed: gate)
        ))!
        let downOut = Qwen4TierB2Kernels.moeDownQ3ReduceAct(Qwen4MoEDownActInputs(
            act: upGate.act, expertIndices: hitExperts, routerWeights: routerW,
            down: Qwen4ExpertProjView(slotMap: slotMap, preScale: downPre, packed: down),
            shared: Qwen4DecodeKernels.MoESharedInputs(output: sharedOut, gate: sharedGate)
        ))!
        let (refAct, refOut) = Self.referenceMoE(MoERefCase(
            x: x, experts: hitExperts, slots: hitSlots, routerW: routerW, totalE: totalE,
            up: up, gate: gate, down: down, upPre: upPre, gatePre: gatePre, downPre: downPre,
            sharedOut: sharedOut, sharedGate: sharedGate
        ))
        eval(upGate.act, upGate.missed, downOut.out, downOut.missed, refAct, refOut)
        #expect(upGate.missed.asArray(Int32.self) == [0, 0, 0, 0])
        #expect(downOut.missed.asArray(Int32.self) == [0, 0, 0, 0])
        #expect(abs(upGate.act.asType(.float32) - refAct.reshaped(4, inter).asType(.float32)).max().item(Float.self) <= 0.1)
        #expect(abs(downOut.out.asType(.float32) - refOut.asType(.float32)).max().item(Float.self) <= 0.1)

        let missExperts = MLXArray([Int32(0), 1, 3, 9]).reshaped(1, 1, 4)
        let missUpGate = Qwen4TierB2Kernels.moeUpGateQ3Silu(Qwen4MoEUpGateInputs(
            x: x, expertIndices: missExperts,
            up: Qwen4ExpertProjView(slotMap: slotMap, preScale: upPre, packed: up),
            gate: Qwen4ExpertProjView(slotMap: slotMap, preScale: gatePre, packed: gate)
        ))!
        let missDown = Qwen4TierB2Kernels.moeDownQ3ReduceAct(Qwen4MoEDownActInputs(
            act: missUpGate.act, expertIndices: missExperts, routerWeights: routerW,
            down: Qwen4ExpertProjView(slotMap: slotMap, preScale: downPre, packed: down)
        ))!
        eval(missUpGate.missed, missDown.missed)
        #expect(missUpGate.missed.asArray(Int32.self) == [0, 1, 0, 1])
        #expect(missDown.missed.asArray(Int32.self) == [0, 1, 0, 1])
    }

    @Test("Qwen4TierB2Kernels hcUpMixQ4, gdnPreWHTAB, dualWHT64Gate, quadWHT64, and dualDenseMatvec match FP32 references")
    func denseFusedTierB2KernelsParity() throws {
        let (hc, h, lr) = (4, 128, 128)
        let total = hc * h
        let hyper = MLXRandom.normal([1, 1, total], key: MLXRandom.key(130720)).asType(.float32)
        let normW = MLXRandom.normal([total], key: MLXRandom.key(130721)).asType(.float32) * 0.1
        let pre = MLXRandom.uniform(low: 0.7, high: 1.3, [total], key: MLXRandom.key(130722)).asType(.float32)
        let refNorm = Qwen4DecodeKernels.hcNormAndWHT(hyper, normWeight: normW, preScale: pre, hcCount: hc, hiddenSize: h, eps: 1e-6)!
        let upQ = MLX.quantized(MLXRandom.normal([total, lr], key: MLXRandom.key(130724)).asType(.float32) * 0.05, groupSize: 64, bits: 4, mode: .affine)
        let upPre = MLXRandom.uniform(low: 0.7, high: 1.3, [lr], key: MLXRandom.key(130725)).asType(.float32)
        let downIn = MLXRandom.normal([1, 1, lr], key: MLXRandom.key(130726)).asType(.float32)
        let fusedMix = Qwen4TierB2Kernels.hcUpMixQ4(Qwen4HCUpMixInputs(
            downIn: downIn,
            up: Qwen4DenseProjView(preScale: upPre, packed: MACaQPackedWeights(weight: upQ.wq, scales: upQ.scales, biases: upQ.biases)),
            normed: refNorm.normed, hcCount: hc, hiddenSize: h
        ))!
        let upRot = Qwen4DecodeKernels.siluScaleAndWHT(downIn, preScale: upPre, scale: 1.0 / Float(hc))!
        let upRaw = MLX.quantizedMM(upRot, upQ.wq, scales: upQ.scales, biases: upQ.biases, transpose: true, groupSize: 64, bits: 4, mode: .affine)
        let refMix = Qwen4FusedOps.hcMixReduceGPU(upRaw: upRaw, normed: refNorm.normed, hcCount: hc, hiddenSize: h)!
        eval(fusedMix, refMix)
        #expect(abs(fusedMix - refMix).max().item(Float.self) <= 1e-4)

        let xVec = MLXRandom.normal([1, 1, 256], key: MLXRandom.key(130727)).asType(.float32)
        let pA = MLXRandom.uniform(low: 0.7, high: 1.3, [256], key: MLXRandom.key(130730)).asType(.float32)
        let pB = MLXRandom.uniform(low: 0.7, high: 1.3, [256], key: MLXRandom.key(130731)).asType(.float32)
        let pC = MLXRandom.uniform(low: 0.7, high: 1.3, [256], key: MLXRandom.key(130735)).asType(.float32)
        let pD = MLXRandom.uniform(low: 0.7, high: 1.3, [256], key: MLXRandom.key(130736)).asType(.float32)
        let shGateW = MLXRandom.normal([1, 256], key: MLXRandom.key(130732)).asType(.float32) * 0.1
        let wA = MLXRandom.normal([16, 256], key: MLXRandom.key(130733)).asType(.float32) * 0.1
        let wB = MLXRandom.normal([16, 256], key: MLXRandom.key(130734)).asType(.float32) * 0.1
        let gdnPre = Qwen4TierB2Kernels.gdnPreWHTAB(Qwen4GDNPreInputs(x: xVec, preQKV: pA, preZ: pB, weightA: wA, weightB: wB))!
        let dualWHT = Qwen4TierB2Kernels.dualWHT64Gate(xVec, preA: pA, preB: pB, gateWeight: shGateW)!
        let quadWHT = Qwen4TierB2Kernels.quadWHT64(xVec, preQ: pA, preK: pB, preV: pC, preI: pD)!
        let dual = Qwen4TierB2Kernels.dualDenseMatvec(xVec, weightA: wA, weightB: wB)!
        let refs = [
            MACaQFusedKernels.blockHadamard(xVec, scaleVector: pA, blockSize: 64),
            MACaQFusedKernels.blockHadamard(xVec, scaleVector: pB, blockSize: 64),
            MACaQFusedKernels.blockHadamard(xVec, scaleVector: pC, blockSize: 64),
            MACaQFusedKernels.blockHadamard(xVec, scaleVector: pD, blockSize: 64),
            matmul(xVec, shGateW.transposed()), matmul(xVec, wA.transposed()), matmul(xVec, wB.transposed()),
        ]
        let got = [gdnPre.rotQKV, gdnPre.rotZ, gdnPre.a, gdnPre.b, dualWHT.rotA, dualWHT.rotB, dualWHT.gate!, quadWHT.q, quadWHT.k, quadWHT.v, quadWHT.i, dual.a, dual.b]
        let expected = [refs[0], refs[1], refs[5], refs[6], refs[0], refs[1], refs[4], refs[0], refs[1], refs[2], refs[3], refs[5], refs[6]]
        eval(got + refs)
        for (a, b) in zip(got, expected) {
            #expect(abs(a - b).max().item(Float.self) <= 1e-4)
        }
    }

    @Test("Qwen4MoePLEEmbedding hostGlobalRowIDs matches GPU localHeadIndices + headOffsets bit-for-bit including EOS")
    func pleHostHashMatchesGPU() throws {
        let cfg = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(TinyModel.Family.qwen4MoeConfig.utf8))
        let emb = Qwen4MoePLEEmbedding(cfg, pleLayerIndex: 0)
        let cache = Qwen4GDNCache()
        let eos = Int32(cfg.base.eosTokenId ?? 0)
        let seq: [Int32] = [17, 42, eos, 9, 123, 0, eos, 77]
        var prevHost = [Int64](repeating: Int64(eos), count: emb.contextLen)
        for tok in seq {
            let gpuLocal = emb.localHeadIndices(tokenIds: MLXArray([tok]).reshaped(1, 1), cache: cache)
            eval(gpuLocal)
            let offsets = emb.headOffsets
            let gpuGlobal = zip(gpuLocal.reshaped(emb.totalHeads).asArray(Int64.self), offsets).map { Int($0) + $1 }
            var hist = prevHost
            hist.append(Int64(tok))
            let cpuGlobal = emb.hostGlobalRowIDs(history: hist, current: Int64(tok))
            #expect(cpuGlobal == gpuGlobal)
            prevHost = Array(hist.suffix(emb.contextLen))
        }
    }

    @Test("ExpertSlotTable mutationVersion and OptimisticWindowTracker pure reducer invariants")
    func slotTableVersionAndWindowTracker() {
        var table = ExpertSlotTable(slots: 3)
        let v0 = table.mutationVersion
        _ = table.place([0, 1])
        let v1 = table.mutationVersion
        #expect(v1 > v0)
        _ = table.place([0, 1])
        #expect(table.mutationVersion == v1)
        table.touchResidents([0, 1])
        #expect(table.mutationVersion == v1)
        _ = table.place([2, 3])
        #expect(table.mutationVersion > v1)

        var tracker = OptimisticWindowTracker()
        #expect(tracker.recommendedWindow(remainingLayers: 40, allFullyResident: true) == 40)
        #expect(tracker.recommendedWindow(remainingLayers: 40, allFullyResident: false) == OptimisticWindowTracker.defaultWindow)
        for _ in 0 ..< 6 {
            tracker.observe(hadMiss: false, cleanLayers: 8)
        }
        #expect(tracker.windowSize > OptimisticWindowTracker.defaultWindow)
        for _ in 0 ..< 12 {
            tracker.observe(hadMiss: true, cleanLayers: 0)
        }
        #expect(tracker.windowSize == OptimisticWindowTracker.minWindow)
    }

    @Test("TinyModel.make(.qwen4Moe) Tier B2 optimistic decode matches resident tokens on both partial-cache misses and full-resident zero-sync (#228)")
    func tinyQwen4MoeOptimisticAndFullResidentParity() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "qwen4moe-tierb2-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let base = try #require(try TinyModel.make(.qwen4Moe) as? Qwen4ExpModel)
        try Qwen4MoeWave12Fixtures.writeMACaQQwen4MoeFixture(from: base, to: root)

        let resident = try #require(await MACaQNativeLoader.loadContainer(
            from: root, tokenizerLoader: DefaultTokenizerLoader(), pleOnDisk: true))
        let streamedPartial = try #require(await ExpertStreamingLoader.loadContainer(
            from: root, streaming: ExpertStreaming(cacheBytes: ByteCount(1)), kvBytes: .zero, tokenizerLoader: DefaultTokenizerLoader()))
        let streamedFull = try #require(await ExpertStreamingLoader.loadContainer(
            from: root, streaming: ExpertStreaming(cacheBytes: ByteCount(1 << 28)), kvBytes: .zero, tokenizerLoader: DefaultTokenizerLoader()))

        await streamedPartial.perform { context in
            guard let store = ExpertStreamingLoader.store(in: context.model) else { return }
            let capForFourExperts = store.layouts.reduce(ByteCount.zero) { $0 + $1.expertBytes } * 4
            try? store.configureSlots(capacity: capForFourExperts)
            store.resetStats()
        }
        await streamedFull.perform { context in
            guard let store = ExpertStreamingLoader.store(in: context.model) else { return }
            _ = store.prewarmSequential()
            store.resetStats()
        }

        let prompt: [Int32] = (0 ..< 20).map { Int32(($0 * 11 + 7) % 256) }
        let ref = try await Self.runGreedy(container: resident, prompt: prompt, steps: 10)
        let partial = try await Self.runGreedy(container: streamedPartial, prompt: prompt, steps: 10)
        let full = try await Self.runGreedy(container: streamedFull, prompt: prompt, steps: 10)
        await streamedFull.perform { context in context.model.invalidateCompiledTraces() }
        let fullAfterInvalidate = try await Self.runGreedy(container: streamedFull, prompt: prompt, steps: 10)

        let partialDiff = Self.maxLogitDiff(ref.stepLogits, partial.stepLogits)
        let fullDiff = Self.maxLogitDiff(ref.stepLogits, full.stepLogits)
        #expect(partial.tokens == ref.tokens)
        #expect(full.tokens == ref.tokens)
        #expect(fullAfterInvalidate.tokens == ref.tokens)
        #expect(partialDiff < 0.05)
        #expect(fullDiff < 0.05)
        #expect(partial.hits > 0 && partial.misses > 0)
        #expect(full.hits > 0 && full.misses == 0)
    }
}

private struct MoERefCase {
    let x: MLXArray
    let experts: MLXArray
    let slots: MLXArray
    let routerW: MLXArray
    let totalE: Int
    let up: MACaQPackedWeights
    let gate: MACaQPackedWeights
    let down: MACaQPackedWeights
    let upPre: MLXArray
    let gatePre: MLXArray
    let downPre: MLXArray
    let sharedOut: MLXArray
    let sharedGate: MLXArray
}

private extension Qwen4TierB2ParityTests {
    static func referenceMoE(_ c: MoERefCase) -> (act: MLXArray, out: MLXArray) {
        let xExp = MLX.expandedDimensions(c.x, axes: [-2, -3])
        let rotU = MACaQFusedKernels.switchBlockHadamard(xExp, indices: c.experts, preScale: c.upPre, blockSize: 64, numExperts: c.totalE)
        let refU = MLX.gatherQuantizedMM(rotU, c.up.weight, scales: c.up.scales, biases: c.up.biases, rhsIndices: c.slots, transpose: true, groupSize: 64, bits: 3, mode: .affine)
        let rotG = MACaQFusedKernels.switchBlockHadamard(xExp, indices: c.experts, preScale: c.gatePre, blockSize: 64, numExperts: c.totalE)
        let refG = MLX.gatherQuantizedMM(rotG, c.gate.weight, scales: c.gate.scales, biases: c.gate.biases, rhsIndices: c.slots, transpose: true, groupSize: 64, bits: 3, mode: .affine)
        let refAct = silu(refG) * refU
        let rotD = MACaQFusedKernels.switchBlockHadamard(refAct, indices: c.experts, preScale: c.downPre, blockSize: 64, numExperts: c.totalE)
        let eOut = MLX.gatherQuantizedMM(rotD, c.down.weight, scales: c.down.scales, biases: c.down.biases, rhsIndices: c.slots, transpose: true, groupSize: 64, bits: 3, mode: .affine).squeezed(axis: -2)
        let red = (eOut.asType(.float32) * c.routerW.expandedDimensions(axis: -1)).sum(axis: -2).asType(.bfloat16)
        let refOut = red + sigmoid(c.sharedGate.asType(.float32)).asType(.bfloat16) * c.sharedOut
        return (refAct, refOut)
    }

    static func makeQ3Bank(slots: Int, nOut: Int, k: Int, seed: UInt64) -> MACaQPackedWeights {
        let raw = MLXRandom.normal([slots, nOut, k], key: MLXRandom.key(seed)).asType(.bfloat16) * 0.05
        var wq: [MLXArray] = [], sc: [MLXArray] = [], bi: [MLXArray] = []
        for e in 0 ..< slots {
            let q = MLX.quantized(raw[e], groupSize: 64, bits: 3, mode: .affine)
            wq.append(q.wq)
            sc.append(q.scales)
            bi.append(q.biases!)
        }
        return MACaQPackedWeights(weight: stacked(wq), scales: stacked(sc), biases: stacked(bi))
    }

    static func maxLogitDiff(_ lhs: [[Float]], _ rhs: [[Float]]) -> Float {
        var best: Float = 0
        for (a, b) in zip(lhs, rhs) {
            for (x, y) in zip(a, b) {
                best = max(best, abs(x - y))
            }
        }
        return best
    }

    static func runGreedy(
        container: ModelContainer,
        prompt: [Int32],
        steps: Int
    ) async throws -> (tokens: [Int32], stepLogits: [[Float]], hits: Int, misses: Int) {
        try await container.perform { context in
            let qwen = context.model as! Qwen4ExpModel
            let cache = try qwen.newCache(parameters: nil)
            let prefill = qwen(MLXArray(prompt).reshaped(1, prompt.count), cache: cache).asType(.float32)
            eval(prefill)
            var nextTok = argMax(prefill[0, -1, 0...]).item(Int32.self)
            var tokens: [Int32] = [nextTok]
            var stepLogits: [[Float]] = []
            for _ in 0 ..< steps {
                let logits = qwen(MLXArray([nextTok]).reshaped(1, 1), cache: cache).asType(.float32)
                eval(logits)
                stepLogits.append(logits[0, -1, 0...].asArray(Float.self))
                nextTok = argMax(logits[0, -1, 0...]).item(Int32.self)
                tokens.append(nextTok)
            }
            let stats = ExpertStreamingLoader.store(in: qwen)?.stats
            return (tokens, stepLogits, stats?.hits ?? 0, stats?.misses ?? 0)
        }
    }
}
