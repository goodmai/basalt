import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("TFQ6 fused MoE parity — shared fast path, fallback, and Qwen4 dispatch (#228)")
struct TFQ6FusedMoEParityTests {
    @Test("H4 (#228): fusedMoE matches dequantized SwitchGLU reference with unequal SINQ SU and differing rates")
    func fusedMoESINQUnequalSUParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (experts, dim, topK) = (4, 128, 2)
        let (g, gRef) = try makeSwitch(experts: experts, dim: dim, r2: 4, mode: .sinq, suScale: 0.7, seedBase: 100)
        let (u, uRef) = try makeSwitch(experts: experts, dim: dim, r2: 6, mode: .sinq, suScale: 1.5, seedBase: 200)
        let (d, dRef) = try makeSwitch(experts: experts, dim: dim, r2: 4, mode: .sinq, suScale: 1.0, seedBase: 300)
        #expect(!TFQ6MetalKernels.canUseSharedFusedGateUp(gate: g.switchBuffers, up: u.switchBuffers))
        try verifyMoEParity(set: SwitchSet(g: g, u: u, d: d, gRef: gRef, uRef: uRef, dRef: dRef), topK: topK, seed: 42, tol: 3e-2)
    }

    @Test("M2 (#228): fusedMoE shared no-SU fast path and Qwen4ExpSparseMoeBlock dispatch parity")
    func fusedMoESharedFastPathAndQwen4Dispatch() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (experts, dim, topK) = (4, 128, 2)
        let (g, gRef) = try makeSwitch(experts: experts, dim: dim, r2: 4, mode: .noSU, suScale: 0.0, seedBase: 400)
        let (u, uRef) = try makeSwitch(experts: experts, dim: dim, r2: 4, mode: .noSU, suScale: 0.0, seedBase: 500)
        let (d, dRef) = try makeSwitch(experts: experts, dim: dim, r2: 4, mode: .noSU, suScale: 0.0, seedBase: 600)
        #expect(TFQ6MetalKernels.canUseSharedFusedGateUp(gate: g.switchBuffers, up: u.switchBuffers))
        try verifyMoEParity(set: SwitchSet(g: g, u: u, d: d, gRef: gRef, uRef: uRef, dRef: dRef), topK: topK, seed: 77, tol: 2e-2)

        let cfgJSON = Data(#"""
            {"model_type":"qwen4_exp","vocab_size":256,"hidden_size":128,"num_hidden_layers":1,"intermediate_size":128,
             "num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"rms_norm_eps":1e-6,"tie_word_embeddings":false,
             "layer_types":["indexed_attention"],"hc_count":1,"hc_lowrank":32,
             "num_experts":4,"num_experts_per_token":2,"moe_intermediate_size":128,"shared_expert_intermediate_size":0,
             "norm_topk_prob":true,"decoder_sparse_step":1}
            """#.utf8)
        let cfg = try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: cfgJSON)
        let tfqBlock = Qwen4ExpSparseMoeBlock(cfg)
        let refBlock = Qwen4ExpSparseMoeBlock(cfg)
        let routerW = (MLXRandom.normal([experts, dim], key: MLXRandom.key(909)) * Float(0.1)).asType(.float32)
        try tfqBlock.gate.update(parameters: .unflattened([("weight", routerW)]), verify: [.shapeMismatch])
        try refBlock.gate.update(parameters: .unflattened([("weight", routerW)]), verify: [.shapeMismatch])
        tfqBlock.switchMLP.update(modules: .unflattened([("gate_proj", g), ("up_proj", u), ("down_proj", d)]))
        refBlock.switchMLP.update(modules: .unflattened([
            ("gate_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: gRef)),
            ("up_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: uRef)),
            ("down_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: dRef)),
        ]))
        let x = MLXRandom.normal([1, 3, dim], key: MLXRandom.key(808)).asType(.float32)
        let yTFQ = tfqBlock.forward(x, layerIdx: 0, probe: nil)
        let yRef = refBlock.forward(x, layerIdx: 0, probe: nil)
        eval(yTFQ, yRef)
        #expect(yTFQ.shape == yRef.shape)
        #expect(argMax(yTFQ, axis: -1).asArray(Int32.self) == argMax(yRef, axis: -1).asArray(Int32.self))
        let denom = sqrt(sum(yRef * yRef).item(Float.self)) + 1e-6
        let relErr = sqrt(sum((yTFQ - yRef) * (yTFQ - yRef)).item(Float.self)) / denom
        #expect(relErr < 2e-2, "Qwen4ExpSparseMoeBlock TFQ6 relErr \(relErr)")
    }

    private struct SwitchSet {
        let g: TFQ6SwitchLinear
        let u: TFQ6SwitchLinear
        let d: TFQ6SwitchLinear
        let gRef: MLXArray
        let uRef: MLXArray
        let dRef: MLXArray
    }

    private func verifyMoEParity(set: SwitchSet, topK: Int, seed: UInt64, tol: Float) throws {
        let (experts, dim) = (set.gRef.dim(0), set.gRef.dim(2))
        let x = MLXRandom.normal([1, 3, dim], key: MLXRandom.key(seed)).asType(.float16)
        let inds = MLXArray([0, 2, 1, 3, 2, 0] as [UInt32], [1, 3, topK])
        let rw = MLXArray([0.6, 0.4, 0.3, 0.7, 0.5, 0.5] as [Float], [1, 3, topK])
        let yFused = TFQ6MetalKernels.fusedMoE(x: x, expertInds: inds, routerWeights: rw, gate: set.g.switchBuffers, up: set.u.switchBuffers, down: set.d.switchBuffers)
        let refGLU = SwitchGLU(inputDims: dim, hiddenDims: dim, numExperts: experts)
        refGLU.update(modules: .unflattened([
            ("gate_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: set.gRef)),
            ("up_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: set.uRef)),
            ("down_proj", SwitchLinear(inputDims: dim, outputDims: dim, numExperts: experts, weight: set.dRef)),
        ]))
        let yRef = (refGLU(x.asType(.float32), inds) * rw.expandedDimensions(axis: -1)).sum(axis: -2)
        eval(yFused, yRef)
        let yF = yFused.asType(.float32).reshaped(yRef.shape)
        let denom = sqrt(sum(yRef * yRef).item(Float.self)) + 1e-6
        let relErr = sqrt(sum((yF - yRef) * (yF - yRef)).item(Float.self)) / denom
        #expect(relErr < tol, "fusedMoE relErr \(relErr)")
    }

    private enum SwitchMode { case noSU, sinq }

    private func makeSwitch(
        experts: Int, dim: Int, r2: Int, mode: SwitchMode, suScale: Float, seedBase: UInt64
    ) throws -> (TFQ6SwitchLinear, MLXArray) {
        let equilibrate = mode == .sinq
        var allW = [MLXArray](), allS = [MLXArray](), allSU = [MLXArray](), allSV = [MLXArray](), allRef = [MLXArray]()
        for e in 0 ..< experts {
            let colScale = equilibrate
                ? MLXArray((0 ..< dim).map { Float(0.5 + suScale * (Float($0 + e) / Float(dim))) }).reshaped([1, dim])
                : MLXArray(Float(1.0))
            let w = (MLXRandom.normal([dim, dim], key: MLXRandom.key(seedBase + UInt64(e))) * Float(0.05) * colScale).asType(.float16)
            let enc = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: r2, equilibrate: equilibrate, polishSteps: 1)
            let rawLin = TFQ6Linear.fromEncoded(enc)
            let effSU = mode == .noSU ? nil : enc.su
            let effSV = mode == .noSU ? nil : enc.sv
            let lin = mode == .noSU
                ? TFQ6Linear(buffers: TFQ6DenseBuffers(
                    words: rawLin.words, scales: rawLin.scales, rbRates: rawLin.rbRates, rbWOffs: rawLin.rbWOffs,
                    equilibration: .init(su: nil, sv: nil),
                    params: TFQ6LayerParams(padded: .init(dim, dim), orig: .init(dim, dim), fixedRateX2: r2, flags: .none)
                ))
                : rawLin
            allW.append(enc.words); allS.append(enc.scales)
            if let effSU { allSU.append(effSU) }
            if let effSV { allSV.append(effSV) }
            allRef.append(TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: .float32))
        }
        let hasSU = mode != .noSU && allSU.count == experts
        let hasSV = mode != .noSU && allSV.count == experts
        let p = TFQ6LayerParams(padded: .init(dim, dim), orig: .init(dim, dim), fixedRateX2: r2, flags: .init(hasSU: hasSU, hasSV: hasSV, useA8: false))
        let buf = TFQ6SwitchBuffers(
            words: stacked(allW, axis: 0).reshaped(-1), scales: stacked(allS, axis: 0).reshaped(-1),
            rates: MLXArray([UInt8](repeating: UInt8(r2), count: experts)),
            su: hasSU ? stacked(allSU, axis: 0).reshaped(-1) : nil, sv: hasSV ? stacked(allSV, axis: 0).reshaped(-1) : nil, params: p
        )
        return (TFQ6SwitchLinear(buffers: buf, expertCount: experts), stacked(allRef, axis: 0))
    }
}
