import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("TFQ6 fused MoE parity — shared fast path, fallback, and TinyModel Qwen4 dispatch (#228)")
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

    @Test("M1 (#228): TinyModel Qwen4Exp shared no-SU fast path matches stock routerTopK, token IDs, and logits")
    func fusedMoESharedFastPathAndQwen4Dispatch() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let tfqModel = try #require(TinyModel.make(.qwen4Exp) as? Qwen4ExpModel)
        let refModel = try #require(TinyModel.make(.qwen4Exp) as? Qwen4ExpModel)
        let tfqBlock = try #require(tfqModel.model.layers[0].mlp as? Qwen4ExpSparseMoeBlock)
        let refBlock = try #require(refModel.model.layers[0].mlp as? Qwen4ExpSparseMoeBlock)
        let (g, gRef) = try encodeSwitchLinear(try switchWeight(tfqBlock.switchMLP, key: "gate_proj"), rateX2: 4)
        let (u, uRef) = try encodeSwitchLinear(try switchWeight(tfqBlock.switchMLP, key: "up_proj"), rateX2: 4)
        let (d, dRef) = try encodeSwitchLinear(try switchWeight(tfqBlock.switchMLP, key: "down_proj"), rateX2: 4)
        #expect(TFQ6MetalKernels.canUseSharedFusedGateUp(gate: g.switchBuffers, up: u.switchBuffers))
        tfqBlock.switchMLP.update(modules: .unflattened([("gate_proj", g), ("up_proj", u), ("down_proj", d)]))
        refBlock.switchMLP.update(modules: .unflattened([
            ("gate_proj", SwitchLinear(inputDims: gRef.dim(2), outputDims: gRef.dim(1), numExperts: gRef.dim(0), weight: gRef)),
            ("up_proj", SwitchLinear(inputDims: uRef.dim(2), outputDims: uRef.dim(1), numExperts: uRef.dim(0), weight: uRef)),
            ("down_proj", SwitchLinear(inputDims: dRef.dim(2), outputDims: dRef.dim(1), numExperts: dRef.dim(0), weight: dRef)),
        ]))
        let tokens = MLXArray([1, 5, 13, 27] as [Int32], [1, 4])
        let tfqProbe = RouterCaptureProbe()
        let refProbe = RouterCaptureProbe()
        let tfqLogits = tfqModel.forwardWithProbe(tokens, cache: nil, probe: tfqProbe)
        let refLogits = refModel.forwardWithProbe(tokens, cache: nil, probe: refProbe)
        eval(tfqLogits, refLogits)
        #expect(!tfqProbe.topKByLayer.isEmpty && tfqProbe.topKByLayer == refProbe.topKByLayer)
        #expect(argMax(tfqLogits, axis: -1).asArray(Int32.self) == argMax(refLogits, axis: -1).asArray(Int32.self))
        let diff = tfqLogits.asType(.float32) - refLogits.asType(.float32)
        let denom = sqrt(sum(refLogits.asType(.float32) * refLogits.asType(.float32)).item(Float.self)) + 1e-6
        let relErr = sqrt(sum(diff * diff).item(Float.self)) / denom
        #expect(relErr.isFinite && relErr < 2e-2, "TinyModel qwen4Exp TFQ6 relErr \(relErr)")
    }

    private func switchWeight(_ glu: SwitchGLU, key: String) throws -> MLXArray {
        guard case .value(let linear as SwitchLinear) = glu.children()[key],
              case .value(let weight)? = linear.parameters()["weight"] else {
            throw BasaltError.modelConfigurationInvalid(path: "switch_mlp.\(key)", reason: "missing weight")
        }
        return weight
    }

    private func encodeSwitchLinear(_ weight: MLXArray, rateX2: Int) throws -> (TFQ6SwitchLinear, MLXArray) {
        let (experts, origR, origC) = (weight.dim(0), weight.dim(1), weight.dim(2))
        let (rPad, cPad) = (TFQ6Constants.padTo128(origR), TFQ6Constants.padTo128(origC))
        var allW = [MLXArray](), allS = [MLXArray](), allRef = [MLXArray]()
        for e in 0 ..< experts {
            let enc = try TFQ6EncoderMetal.encodeMatrix(weight[e].asType(.float16), rateX2: rateX2, equilibrate: false, polishSteps: 1, randomizeSigns: false)
            let lin = TFQ6Linear.fromEncoded(enc)
            allW.append(enc.words); allS.append(enc.scales)
            allRef.append(TFQ6MetalKernels.dequantizeMatrix(lin.denseBuffers, outputDType: .float32))
        }
        let params = TFQ6LayerParams(padded: .init(rPad, cPad), orig: .init(origR, origC), fixedRateX2: rateX2, flags: .none)
        let buf = TFQ6SwitchBuffers(
            words: stacked(allW, axis: 0).reshaped(-1), scales: stacked(allS, axis: 0).reshaped(-1),
            rates: MLXArray([UInt8](repeating: UInt8(rateX2), count: experts * (rPad / 128))), su: nil, sv: nil, params: params
        )
        return (TFQ6SwitchLinear(buffers: buf, expertCount: experts), stacked(allRef, axis: 0))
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
            let enc = try TFQ6EncoderMetal.encodeMatrix(w, rateX2: r2, equilibrate: equilibrate, polishSteps: 1, randomizeSigns: mode != .noSU)
            let lin = TFQ6Linear.fromEncoded(enc)
            allW.append(enc.words); allS.append(enc.scales)
            if let su = enc.su { allSU.append(su) }
            if let sv = enc.sv { allSV.append(sv) }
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

private final class RouterCaptureProbe: ForwardProbe {
    var topKByLayer = [Int: [Int32]]()
    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray { hidden }
    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
        eval(indices)
        topKByLayer[layer] = indices.asType(.int32).asArray(Int32.self)
    }
    func expertMask(layer: Int) -> MLXArray? { nil }
}

extension TFQ6FusedMoEParityTests {
    private static func lingModel() throws -> BailingHybridModel {
        let options = #""num_hidden_layers":3,"first_k_dense_replace":2,"hidden_size":384,"moe_intermediate_size":128,"num_experts_per_tok":8,"topk_group":4,"#
        let model = try #require(try TinyModel.make(.bailingHybrid, adding: options) as? BailingHybridModel)
        model.train(false)
        return model
    }

    private static func saveLingExperts(_ source: URL) throws {
        let model = try lingModel()
        let weights = model.parameters().flattened().filter { $0.0.hasPrefix("model.layers.2.mlp.experts.") }
        try #require(weights.count == 3)
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        try Data(#"{"model_type":"bailing_hybrid"}"#.utf8).write(to: source.appending(component: "config.json"))
        try save(arrays: Dictionary(uniqueKeysWithValues: weights), url: source.appending(component: "model.safetensors"))
    }

    @Test("Ling TFQ6 native expert shards match canonical dense reload at probe, sort and cached decode lengths (#1779)", .serialized, arguments: [3, 4, 6])
    func lingNativeExperts(rateX2: Int) async throws {
        guard Device.defaultDevice() == .gpu else { return }
        let root = FileManager.default.temporaryDirectory.appending(component: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let src = root.appending(component: "source")
        let tfq = root.appending(component: "packed")
        let dense = root.appending(component: "dense")
        try Self.saveLingExperts(src)
        let request = ModelConversionRequest(source: src.path, outputId: "local/ling", target: .tfq(rateX2: rateX2), recipe: "rtn")
        _ = try await UniversalModelConverter.convertToDirectory(request: request, sourceURL: src, outputURL: tfq) { _ in }
        let native = try Self.lingModel()
        let paths = try TFQ6NativeLoader.applyShards(TFQ6NativeLoader.shardURLs(in: tfq), to: native, directory: tfq)
        try #require(paths.count == 3)
        let block = try #require(native.model.layers[2].mlp as? BailingHybridSparseMoE)
        try #require(block.experts.downProj is TFQ6SwitchLinear)
        _ = try UniversalSourceReader.exportTFQ6Shards(from: tfq, to: dense, dtype: .float32, onStep: nil)
        let reference = try Self.lingModel()
        let unpacked = try loadArrays(url: dense.appending(component: "model.safetensors"))
        try #require(Set(unpacked.keys) == Set(paths.map { $0 + ".weight" }))
        try reference.update(parameters: ModuleParameters.unflattened(unpacked), verify: [.shapeMismatch])
        native.train(false)
        try native.prepare()
        try reference.prepare()
        try Self.compareLing(native, reference: reference)
    }

    private static func compareLing(_ native: BailingHybridModel, reference: BailingHybridModel) throws {
        let cached = try native.newCache(parameters: nil)
        let oracle = try reference.newCache(parameters: nil)
        for length in [4, 8, 1] {
            let input = MLXArray((1 ... length).map(Int32.init))[.newAxis]
            let a = RouterCaptureProbe()
            let b = RouterCaptureProbe()
            let x = native.forwardWithProbe(input, cache: nil, probe: a)
            let y = reference.forwardWithProbe(input, cache: nil, probe: b)
            try #require(a.topKByLayer[2]?.count == 8 * length)
            #expect(a.topKByLayer == b.topKByLayer)
            try assertLingParity(x, y)
            try assertLingParity(native(input, cache: cached), reference(input, cache: oracle))
        }
    }

    private static func assertLingParity(_ output: MLXArray, _ reference: MLXArray) throws {
        eval(output, reference)
        try #require(output.shape == reference.shape)
        #expect(argMax(output, axis: -1).asArray(Int32.self) == argMax(reference, axis: -1).asArray(Int32.self))
        let ref = reference.asType(.float32)
        let diff = output.asType(.float32) - ref
        let relative = sqrt(sum(diff * diff).item(Float.self)) / max(1e-6, sqrt(sum(ref * ref).item(Float.self)))
        #expect(relative.isFinite && relative < 2e-2)
    }
}
