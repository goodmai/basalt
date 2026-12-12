@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Qwen4DecodeKernels fused HC, SharedMLP, MoE down-reduce, GDN conv+L2Norm, and zero-copy WHT parity (#1286)", .serialized)
struct Qwen4DecodeKernelsParityTests {
    @Test("Qwen4GatedResidual fused 3-kernel decode matches unfused reference with and without injection")
    func fusedHyperConnectionMixParity() throws {
        let cfg = try Self.makeTinyQwen4Config(hiddenSize: 256, hcCount: 4, hcLowrank: 128)
        let hc = Qwen4GatedResidual(cfg.base, useCombine: true)
        Self.quantizeHC(hc, seedBase: 14100)
        let hyper = MLXRandom.normal([1, 1, 1024], key: MLXRandom.key(14199)).asType(.bfloat16)

        hc.train(false)
        let fused = hc.mix(hyper)
        let fusedOnly = hc.mixOnly(hyper)
        let fusedRaw = hc.mixRawInjection(hyper)
        let sub = MLXRandom.normal([1, 1, 256], key: MLXRandom.key(14197)).asType(.bfloat16)
        let combRef = Qwen4GatedResidual.combine(hyperInput: hyper, sublayerOutput: sub, injectionWeights: fused.injectionWeights!)
        let combRaw = Qwen4GatedResidual.combineRaw(hyperInput: hyper, sublayerOutput: sub, rawInjection: fusedRaw.rawInjection!, hcCount: 4)
        hc.train(true)
        let ref = hc.mix(hyper)
        eval(fused.mixed, fused.injectionWeights!, fusedOnly, combRef, combRaw, ref.mixed, ref.injectionWeights!)

        #expect(abs(fused.mixed.asType(.float32) - ref.mixed.asType(.float32)).max().item(Float.self) <= 0.1)
        #expect(abs(fusedOnly.asType(.float32) - ref.mixed.asType(.float32)).max().item(Float.self) <= 0.1)
        #expect(abs(fused.injectionWeights!.asType(.float32) - ref.injectionWeights!.asType(.float32)).max().item(Float.self) <= 0.05)
        #expect(abs(combRef.asType(.float32) - combRaw.asType(.float32)).max().item(Float.self) <= 0.02)

        let multi = MLXRandom.normal([1, 3, 1024], key: MLXRandom.key(14198)).asType(.bfloat16)
        hc.train(false)
        let prefillOut = hc.mix(multi)
        hc.train(true)
        let prefillRef = hc.mix(multi)
        eval(prefillOut.mixed, prefillRef.mixed)
        #expect(abs(prefillOut.mixed.asType(.float32) - prefillRef.mixed.asType(.float32)).max().item(Float.self) <= 0.05)
    }

    @Test("Qwen4MLP fused 4-bit decode matches unfused reference at intermediateSize 512")
    func fusedSharedMLPDecodeParity() {
        let mlp = Qwen4MLP(hiddenSize: 256, intermediateSize: 512)
        Self.quantizeMLP(mlp, seedBase: 14200)
        let x = MLXRandom.normal([1, 1, 256], key: MLXRandom.key(14299)).asType(.bfloat16)

        mlp.train(false)
        let fused = mlp(x).asType(.float32)
        mlp.train(true)
        let ref = mlp(x).asType(.float32)
        eval(fused, ref)
        #expect(abs(fused - ref).max().item(Float.self) <= 0.1)
    }

    @Test("Qwen4DecodeKernels.moeDownQ3Reduce matches unfused silu + switchWHT + gatherQMM + reduce + shared")
    func fusedMoEDownReduceParity() {
        let (slots, totalE, nOut, k) = (12, 24, 128, 512)
        let (w, sc, bi) = Self.makeQ3Experts(slots: slots, nOut: nOut, k: k, seed: 14300)
        let preScale = MLXRandom.uniform(low: 0.7, high: 1.3, [totalE, k], key: MLXRandom.key(14301)).asType(.bfloat16)
        let xGate = MLXRandom.normal([1, 1, 4, 1, k], key: MLXRandom.key(14302)).asType(.bfloat16)
        let xUp = MLXRandom.normal([1, 1, 4, 1, k], key: MLXRandom.key(14303)).asType(.bfloat16)
        let slotIdx = MLXArray([UInt32(1), 5, 9, 2]).reshaped(1, 1, 4)
        let expIdx = MLXArray([Int32(20), 3, 17, 11]).reshaped(1, 1, 4)
        let weights = MLXRandom.uniform(low: 0.1, high: 0.4, [1, 1, 4], key: MLXRandom.key(14304)).asType(.float32)
        let sharedOut = MLXRandom.normal([1, 1, nOut], key: MLXRandom.key(14305)).asType(.bfloat16)
        let sharedGate = MLXRandom.normal([1, 1, 1], key: MLXRandom.key(14306)).asType(.bfloat16)

        let packed = MACaQPackedWeights(weight: w, scales: sc, biases: bi)
        let routing = Qwen4DecodeKernels.MoERoutingInputs(slotIndices: slotIdx, preScaleIndices: expIdx, routerWeights: weights)
        let shared = Qwen4DecodeKernels.MoESharedInputs(output: sharedOut, gate: sharedGate)
        let inp = Qwen4DecodeKernels.MoEDownReduceInputs(
            xGate: xGate, xUp: xUp, routing: routing, preScale: preScale, packed: packed, shared: shared
        )
        let got = Qwen4DecodeKernels.moeDownQ3Reduce(inp)!.asType(.float32)

        let act = silu(xGate) * xUp
        let rot = MACaQFusedKernels.switchBlockHadamard(act, indices: expIdx, preScale: preScale, blockSize: 64, numExperts: totalE)
        let eOut = MLX.gatherQuantizedMM(
            rot, w, scales: sc, biases: bi, rhsIndices: slotIdx,
            transpose: true, groupSize: 64, bits: 3, mode: .affine
        ).squeezed(axis: -2)
        let red = (eOut.asType(.float32) * weights.expandedDimensions(axis: -1)).sum(axis: -2).asType(.bfloat16)
        let ref = (red + sigmoid(sharedGate.asType(.float32)).asType(.bfloat16) * sharedOut).asType(.float32)
        eval(got, ref)
        #expect(abs(got - ref).max().item(Float.self) <= 0.1)

        let oobSlots = MLXArray([Int32(-1), Int32(slots), 0, 1]).reshaped(1, 1, 4)
        let oobExps = MLXArray([Int32(0), 1, -1, Int32(totalE)]).reshaped(1, 1, 4)
        let oobRouting = Qwen4DecodeKernels.MoERoutingInputs(slotIndices: oobSlots, preScaleIndices: oobExps, routerWeights: weights)
        let oobInp = Qwen4DecodeKernels.MoEDownReduceInputs(
            xGate: xGate, xUp: xUp, routing: oobRouting, preScale: preScale, packed: packed
        )
        let oobOut = Qwen4DecodeKernels.moeDownQ3Reduce(oobInp)!.asType(.float32)
        eval(oobOut)
        #expect(abs(oobOut).max().item(Float.self) == 0)
    }

    @Test("Qwen4FusedOps.gdnConvL2NormStepGPU matches unfused conv1d + split + L2 norm with and without prior state")
    func gdnFusedConvL2NormParity() {
        let (nk, nv, hd, ks) = (4, 8, 64, 4)
        let convDim = (nk * 2 + nv) * hd
        let qkv = MLXRandom.normal([1, 1, convDim], key: MLXRandom.key(14400)).asType(.bfloat16)
        let weight = MLXRandom.normal([convDim, ks, 1], key: MLXRandom.key(14401)).asType(.bfloat16) * 0.2
        let prior = MLXRandom.normal([1, ks - 1, convDim], key: MLXRandom.key(14402)).asType(.bfloat16)
        let spec = Qwen4FusedOps.GDNConvNormSpec(numKHeads: nk, headKDim: hd, numVHeads: nv, headVDim: hd, kernelSize: ks)

        for curPrior in [nil as MLXArray?, prior] {
            let fused = Qwen4FusedOps.gdnConvL2NormStepGPU(prior: curPrior, qkv: qkv, weight: weight, spec: spec)!
            let step = Qwen4FusedOps.depthwiseConv1dStepGPU(
                prior: curPrior, stepInput: qkv, weight: weight, kernelSize: ks, dilation: 1, applySilu: true)!
            let parts = MLX.split(step.out, indices: [nk * hd, 2 * nk * hd], axis: -1)
            let qScale = pow(Float(hd), -0.5)
            let qRef = Qwen4FusedOps.l2NormScaledGPU(parts[0].reshaped(1, 1, nk, hd), scale: qScale, outDType: .bfloat16)!
            let kRef = Qwen4FusedOps.l2NormScaledGPU(parts[1].reshaped(1, 1, nk, hd), scale: 1.0, outDType: .bfloat16)!
            let vRef = parts[2].reshaped(1, 1, nv, hd)
            eval(fused.q, fused.k, fused.v, fused.nextState, qRef, kRef, vRef, step.nextState)

            #expect(abs(fused.q.asType(.float32) - qRef.asType(.float32)).max().item(Float.self) <= 1e-2)
            #expect(abs(fused.k.asType(.float32) - kRef.asType(.float32)).max().item(Float.self) <= 1e-2)
            #expect(abs(fused.v.asType(.float32) - vRef.asType(.float32)).max().item(Float.self) == 0)
            #expect(abs(fused.nextState.asType(.float32) - step.nextState.asType(.float32)).max().item(Float.self) == 0)
        }
    }

    @Test("MACaQFusedKernels.switchBlockHadamard zero-copy broadcast matches CPU reference and handles OOB indices")
    func switchBlockHadamardZeroCopyParity() {
        let (totalE, k) = (16, 256)
        let pre = MLXRandom.uniform(low: 0.6, high: 1.4, [totalE, k], key: MLXRandom.key(14500)).asType(.bfloat16)
        let x = MLXRandom.normal([1, 2, 1, 1, k], key: MLXRandom.key(14501)).asType(.bfloat16)
        let idx = MLXArray([UInt32(0), 5, 11, 15, 2, 7, 13, 4]).reshaped(1, 2, 4)

        let gpuOut = MACaQFusedKernels.switchBlockHadamard(x, indices: idx, preScale: pre, blockSize: 64, numExperts: totalE)
        let cpuOut = Device.withDefaultDevice(.cpu) {
            MACaQFusedKernels.switchBlockHadamard(x, indices: idx, preScale: pre, blockSize: 64, numExperts: totalE)
        }
        eval(gpuOut, cpuOut)
        #expect(abs(gpuOut.asType(.float32) - cpuOut.asType(.float32)).max().item(Float.self) <= 0.05)

        let oob = MLXArray([Int32(-1), Int32(totalE), 3, 2]).reshaped(1, 1, 4)
        let x1 = MLXRandom.normal([1, 1, 1, 1, k], key: MLXRandom.key(14502)).asType(.bfloat16)
        let oobOut = MACaQFusedKernels.switchBlockHadamard(x1, indices: oob, preScale: pre, blockSize: 64, numExperts: totalE)
        eval(oobOut)
        #expect(abs(oobOut[0, 0, 0].asType(.float32)).max().item(Float.self) == 0)
        #expect(abs(oobOut[0, 0, 1].asType(.float32)).max().item(Float.self) == 0)
    }

    @Test("ExpertStore shouldRunNextLayerPrediction skips hyper-connection routers when capacity covers at least half of experts")
    func hyperConnectionPrefetchCapacityPolicy() throws {
        let dir = FileManager.default.temporaryDirectory.appending(path: "hc-prefetch-policy-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let shardURL = dir.appending(path: "weights.bin")
        try Data(repeating: 0, count: 65_536).write(to: shardURL)

        let tensor = ExpertTensor(file: 0, offset: 0, expertBytes: 64, shape: [4, 4], dtype: .float32)
        let layouts = [
            ExpertLayout(path: "model.layers.0.mlp.switch_mlp.up_proj", numExperts: 8, weight: tensor),
            ExpertLayout(path: "model.layers.1.mlp.switch_mlp.up_proj", numExperts: 8, weight: tensor),
        ]
        let store = try ExpertStore(files: [shardURL], layouts: layouts, capacity: ByteCount(64 * 12))
        let next = store.groups[1]
        next.router = LayerRouter(expectsHyperInput: true) { _ in nil }
        #expect(!store.shouldRunNextLayerPrediction(next: next))

        try store.configureSlots(capacity: ByteCount(64 * 6))
        let nextTight = store.groups[1]
        nextTight.router = LayerRouter(expectsHyperInput: true) { _ in nil }
        #expect(store.shouldRunNextLayerPrediction(next: nextTight))
    }
}

private extension Qwen4DecodeKernelsParityTests {
    static func makeTinyQwen4Config(hiddenSize: Int, hcCount: Int, hcLowrank: Int) throws -> Qwen4ExpConfiguration {
        let json = """
        {
          "model_type": "qwen4_moe",
          "vocab_size": 256,
          "hidden_size": \(hiddenSize),
          "intermediate_size": 512,
          "num_hidden_layers": 2,
          "num_attention_heads": 4,
          "num_key_value_heads": 2,
          "head_dim": 64,
          "hc_count": \(hcCount),
          "hc_lowrank": \(hcLowrank),
          "num_experts": 8,
          "num_experts_per_tok": 2,
          "moe_intermediate_size": 512,
          "shared_expert_intermediate_size": 512
        }
        """
        return try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: Data(json.utf8))
    }

    static func makeQ4MACaQ(nOut: Int, k: Int, seed: UInt64) -> MACaQQuantizedLinear {
        let w = MLXRandom.normal([nOut, k], key: MLXRandom.key(seed)).asType(.bfloat16) * 0.05
        let q = MLX.quantized(w, groupSize: 64, bits: 4, mode: .affine)
        let pre = MLXRandom.uniform(low: 0.7, high: 1.3, [k], key: MLXRandom.key(seed + 1)).asType(.bfloat16)
        let spec = MACaQLayerSpec(bits: 4, groupSize: 64, mode: .affine, hadamardBlock: 64)
        let packed = MACaQPackedWeights(weight: q.wq, scales: q.scales, biases: q.biases)
        return MACaQQuantizedLinear(packed: packed, bias: nil, preScale: pre, spec: spec, activationMode: .fp16)
    }

    static func quantizeHC(_ hc: Qwen4GatedResidual, seedBase: UInt64) {
        let hcH = hc.hcCount * hc.hiddenSize
        let lr = hc.inputMixWeightDown.shape.0
        let down = makeQ4MACaQ(nOut: lr, k: hcH, seed: seedBase)
        let up = makeQ4MACaQ(nOut: hcH, k: lr, seed: seedBase + 10)
        hc.update(modules: ModuleChildren(values: [
            "input_mix_weight_down": .value(down),
            "input_mix_weight_up": .value(up),
        ]))
    }

    static func quantizeMLP(_ mlp: Qwen4MLP, seedBase: UInt64) {
        let (inter, hidden) = mlp.gateProj.shape
        let g = makeQ4MACaQ(nOut: inter, k: hidden, seed: seedBase)
        let u = makeQ4MACaQ(nOut: inter, k: hidden, seed: seedBase + 10)
        let d = makeQ4MACaQ(nOut: hidden, k: inter, seed: seedBase + 20)
        mlp.update(modules: ModuleChildren(values: [
            "gate_proj": .value(g),
            "up_proj": .value(u),
            "down_proj": .value(d),
        ]))
    }

    static func makeQ3Experts(slots: Int, nOut: Int, k: Int, seed: UInt64) -> (MLXArray, MLXArray, MLXArray) {
        let raw = MLXRandom.normal([slots, nOut, k], key: MLXRandom.key(seed)).asType(.bfloat16) * 0.05
        var wq: [MLXArray] = [], sc: [MLXArray] = [], bi: [MLXArray] = []
        for e in 0 ..< slots {
            let q = MLX.quantized(raw[e], groupSize: 64, bits: 3, mode: .affine)
            wq.append(q.wq); sc.append(q.scales); bi.append(q.biases!)
        }
        return (stacked(wq), stacked(sc), stacked(bi))
    }
}
