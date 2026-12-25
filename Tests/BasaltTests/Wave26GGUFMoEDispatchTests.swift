import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Wave 26 live GGUF MoE SwitchLinear and prefill GEMM dispatch (#1759, #228)", .serialized)
struct Wave26GGUFMoEDispatchTests {
    static let targetTypes: [GGMLType] = [.q4K, .q5K, .q6K, .iq4XS]

    static func relError(_ actual: MLXArray, _ reference: MLXArray) -> Float {
        let diff = actual.asType(.float32) - reference.asType(.float32)
        let ref = reference.asType(.float32)
        let denom = sqrt(sum(ref * ref).item(Float.self)) + 1e-6
        return sqrt(sum(diff * diff).item(Float.self)) / denom
    }

    static func checkParity(_ actual: MLXArray, _ reference: MLXArray, label: String, absLimit: Float = 5e-3, relLimit: Float = 1e-4) {
        let act = actual.asType(.float32).asArray(Float.self)
        let ref = reference.asType(.float32).asArray(Float.self)
        let err = GGUFMoEMetalParityTests.maxAbsAndRelError(act, ref)
        #expect(act.allSatisfy { $0.isFinite } && ref.allSatisfy { $0.isFinite }, "\(label) non-finite")
        #expect(err.abs <= absLimit && err.rel <= relLimit, "\(label) abs=\(err.abs) rel=\(err.rel)")
    }

    static func makeSwitchLayer(type: GGMLType, experts: Int, outputs: Int, inputs: Int, withBias: Bool, seed: UInt64) throws -> GSQRCOSwitchLinear {
        let blocksPerRow = inputs / type.block.elements
        let rowBytes = blocksPerRow * type.block.bytes
        let bytes = GGUFMoEMetalParityTests.makeBlocks(type: type, count: experts * outputs * blocksPerRow, seed: seed)
        let spec = try GSQRCOSwitchSpec(numExperts: experts, outputDims: outputs, inputDims: inputs, type: type)
        let packed = MLXArray(bytes, [experts, outputs, rowBytes])
        let bias = withBias ? (MLXRandom.normal([experts, outputs], key: MLXRandom.key(seed &+ 99)) * Float(0.2)) : nil
        return try GSQRCOSwitchLinear(spec: spec, packedWeight: packed, bias: bias)
    }

    static func makeLinear(type: GGMLType, outputs: Int, inputs: Int, seed: UInt64) throws -> GGUFLinear {
        let blocksPerRow = inputs / type.block.elements
        let rowBytes = blocksPerRow * type.block.bytes
        let bytes = GGUFMoEMetalParityTests.makeBlocks(type: type, count: outputs * blocksPerRow, seed: seed)
        let layer = GGUFLinear(type: type, outputs: outputs, inputs: inputs)
        try layer.update(parameters: .unflattened(["weight": MLXArray(bytes, [outputs, rowBytes])]), verify: .noUnusedKeys)
        return layer
    }

    static func makeEmbedding(type: GGMLType, count: Int, dimensions: Int, seed: UInt64) throws -> GGUFEmbedding {
        let blocksPerRow = dimensions / type.block.elements
        let rowBytes = blocksPerRow * type.block.bytes
        let bytes = GGUFMoEMetalParityTests.makeBlocks(type: type, count: count * blocksPerRow, seed: seed)
        let layer = GGUFEmbedding(type: type, count: count, dimensions: dimensions, dtype: .float32)
        try layer.update(parameters: .unflattened(["weight": MLXArray(bytes, [count, rowBytes])]), verify: .noUnusedKeys)
        return layer
    }

    @Test("Dispatch predicates admit only Q4_K, Q5_K, Q6_K, IQ4_XS and rows > 8 for prefill GEMM")
    func dispatchPredicates() {
        for type in Self.targetTypes {
            #expect(GGUFMoEMetalKernels.supportsSwitchLinear(type: type))
            #expect(!GGUFMoEMetalKernels.supportsPrefillGEMM(type: type, rows: 0))
            #expect(!GGUFMoEMetalKernels.supportsPrefillGEMM(type: type, rows: 1))
            #expect(!GGUFMoEMetalKernels.supportsPrefillGEMM(type: type, rows: 8))
            #expect(GGUFMoEMetalKernels.supportsPrefillGEMM(type: type, rows: 9))
            #expect(GGUFMoEMetalKernels.supportsPrefillGEMM(type: type, rows: 16))
        }
        for type in [GGMLType.q4_0, .q8_0, .q2K, .q3K, .iq3S, .f16, .f32] {
            #expect(!GGUFMoEMetalKernels.supportsSwitchLinear(type: type))
            #expect(!GGUFMoEMetalKernels.supportsPrefillGEMM(type: type, rows: 16))
        }
    }

    @Test("Live GSQRCOSwitchLinear GPU forward matches referenceForward across decode, prefill, bias, and singleton shapes", arguments: targetTypes, [1, 12])
    func liveSwitchLinearParity(type: GGMLType, tokens: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        for withBias in [false, true] {
        let (experts, topK, outputs, inputs) = (5, 2, 13, 256)
        let seed = UInt64(type.rawValue) &* 131 &+ UInt64(tokens) &* 7 &+ (withBias ? 1 : 0)
        let layer = try Self.makeSwitchLayer(type: type, experts: experts, outputs: outputs, inputs: inputs, withBias: withBias, seed: seed)
        let inds = MLXArray((0 ..< tokens * topK).map { Int32(($0 * 3 + 1) % experts) }, [1, tokens, topK])
        let xShared = MLXRandom.normal([1, tokens, 1, 1, inputs], key: MLXRandom.key(seed &+ 10))
        let gpuShared = layer(xShared, inds, sortedIndices: false)
        let refShared = layer.referenceForward(xShared, inds)
        eval(gpuShared, refShared)
        #expect(gpuShared.shape == [1, tokens, topK, 1, outputs] && gpuShared.shape == refShared.shape)
        Self.checkParity(gpuShared, refShared, label: "\(type.name) shared T=\(tokens) bias=\(withBias)")

        let xPaired = MLXRandom.normal([1, tokens, topK, 1, inputs], key: MLXRandom.key(seed &+ 20))
        let gpuPaired = layer(xPaired, inds, sortedIndices: false)
        let refPaired = layer.referenceForward(xPaired, inds)
        eval(gpuPaired, refPaired)
        #expect(gpuPaired.shape == [1, tokens, topK, 1, outputs] && gpuPaired.shape == refPaired.shape)
        Self.checkParity(gpuPaired, refPaired, label: "\(type.name) paired T=\(tokens) bias=\(withBias)")

        let xFlat = xShared.reshaped([1, tokens, inputs]).asType(.bfloat16)
        let gpuBF = layer(xFlat, inds, sortedIndices: false)
        let refBF = layer.referenceForward(xFlat, inds)
        eval(gpuBF, refBF)
        #expect(gpuBF.dtype == .bfloat16 && gpuBF.shape == [1, tokens, topK, outputs])
        let bfErr = GGUFMoEMetalParityTests.maxAbsAndRelError(gpuBF.asType(.float32).asArray(Float.self), refBF.asType(.float32).asArray(Float.self))
        #expect(bfErr.rel <= 2e-2, "\(type.name) bf16 T=\(tokens) bias=\(withBias) abs=\(bfErr.abs) rel=\(bfErr.rel)")
        }
    }

    @Test("Live GSQRCOSwitchLinear handles sorted 1D indices and out-of-bounds expert masking with bias")
    func liveSwitchLinearSortedAndOOB() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (experts, outputs, inputs, slots) = (4, 11, 256, 64)
        let layer = try Self.makeSwitchLayer(type: .q4K, experts: experts, outputs: outputs, inputs: inputs, withBias: true, seed: 404)
        let sortedIds = MLXArray((0 ..< slots).map { Int32($0 / 16) }, [slots])
        let xSorted = MLXRandom.normal([slots, 1, inputs], key: MLXRandom.key(405))
        let gpuSorted = layer(xSorted, sortedIds, sortedIndices: true)
        let refSorted = layer.referenceForward(xSorted, sortedIds)
        eval(gpuSorted, refSorted)
        #expect(gpuSorted.shape == [slots, 1, outputs] && gpuSorted.shape == refSorted.shape)
        Self.checkParity(gpuSorted, refSorted, label: "q4K sorted 1D")

        let oobIds = MLXArray([Int32(-1), 0, 3, 9], [1, 4])
        let xOOB = MLXRandom.normal([1, 1, 1, inputs], key: MLXRandom.key(406))
        let gpuOOB = layer(xOOB, oobIds, sortedIndices: false)
        let refOOB = layer.referenceForward(xOOB, oobIds)
        eval(gpuOOB, refOOB)
        #expect(gpuOOB.shape == [1, 4, 1, outputs])
        #expect(abs(gpuOOB[0, 0]).max().item(Float.self) == 0)
        #expect(abs(gpuOOB[0, 3]).max().item(Float.self) == 0)
        Self.checkParity(gpuOOB, refOOB, label: "q4K oob bias")
    }

    @Test("Live GGUFLinear prefill GPU forward matches CPU GGUFKernels.matmul on odd dimensions", arguments: targetTypes)
    func liveLinearPrefillParity(type: GGMLType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (outputs, inputs) = (13, 512)
        let layer = try Self.makeLinear(type: type, outputs: outputs, inputs: inputs, seed: UInt64(type.rawValue) &* 59)
        for shape in [[16, inputs], [13, inputs], [2, 7, inputs]] {
            let x = MLXRandom.normal(shape, key: MLXRandom.key(UInt64(shape[0]) &+ 500))
            let gpu = layer(x)
            let ref = Device.withDefaultDevice(.cpu) {
                GGUFKernels.matmul(x, layer.weight, type: type, columns: inputs)
            }
            eval(gpu, ref)
            #expect(gpu.shape == Array(shape.dropLast()) + [outputs] && gpu.shape == ref.shape)
            Self.checkParity(gpu, ref, label: "\(type.name) linear shape=\(shape)")
        }
    }

    @Test("Live GGUFEmbedding.asLinear prefill GPU forward matches CPU GGUFKernels.matmul", arguments: [GGMLType.q4K, .iq4XS])
    func liveEmbeddingAsLinearPrefillParity(type: GGMLType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let (count, dimensions) = (19, 256)
        let embed = try Self.makeEmbedding(type: type, count: count, dimensions: dimensions, seed: UInt64(type.rawValue) &* 71)
        let x = MLXRandom.normal([1, 12, dimensions], key: MLXRandom.key(UInt64(type.rawValue) &+ 600))
        let gpu = embed.asLinear(x)
        let ref = Device.withDefaultDevice(.cpu) {
            GGUFKernels.matmul(x, embed.weight, type: type, columns: dimensions)
        }
        eval(gpu, ref)
        #expect(gpu.shape == [1, 12, count] && gpu.shape == ref.shape)
        Self.checkParity(gpu, ref, label: "\(type.name) embed.asLinear T=12")
    }
}

extension Wave26GGUFMoEDispatchTests {
    private struct ParityPair {
        let type: GGMLType
        let qModel: Qwen4ExpModel
        let rModel: Qwen4ExpModel
        let qCache: [any KVCache]
        let rCache: [any KVCache]
        let expectedLayers: [Int]
    }

    private static func assertPhaseParity(phase: String, pair: ParityPair, tokens: MLXArray) throws {
        let qProbe = Wave26RouterCaptureProbe()
        let rProbe = Wave26RouterCaptureProbe()
        let qLogits = pair.qModel.forwardWithProbe(tokens, cache: pair.qCache, probe: qProbe)
        let rLogits = pair.rModel.forwardWithProbe(tokens, cache: pair.rCache, probe: rProbe)
        eval(qLogits, rLogits)
        #expect(qLogits.shape == rLogits.shape && qLogits.shape == [1, tokens.dim(1), 256])
        #expect(qLogits.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(argMax(qLogits, axis: -1).asArray(Int32.self) == argMax(rLogits, axis: -1).asArray(Int32.self))
        let err = Self.relError(qLogits, rLogits)
        #expect(err.isFinite && err < 2e-2, "\(pair.type.name) qwen4Exp256 \(phase) relErr=\(err)")
        for layerIdx in pair.expectedLayers {
            #expect(qProbe.topKByLayer[layerIdx] == rProbe.topKByLayer[layerIdx])
            let qG = try #require(qProbe.gatesByLayer[layerIdx])
            let rG = try #require(rProbe.gatesByLayer[layerIdx])
            #expect(qG.count == rG.count && !qG.isEmpty)
            let gErr = GGUFMoEMetalParityTests.maxAbsAndRelError(qG, rG)
            #expect(gErr.rel < 1e-4 && gErr.abs < 1e-4, "\(pair.type.name) \(phase) layer=\(layerIdx) router gate err=\(gErr)")
        }
    }

    @Test("TinyModel qwen4Exp256 with GGUFNativeLoader.install matches dequantized reference logits and top-1 tokens", arguments: [GGMLType.q4K, .iq4XS])
    func tinyModelQwen4Exp256NativeDispatchParity(type: GGMLType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let qModel = try #require(TinyModel.make(.qwen4Exp256) as? Qwen4ExpModel)
        let rModel = try #require(TinyModel.make(.qwen4Exp256) as? Qwen4ExpModel)
        let paths = ["model.layers.0.mlp.switch_mlp.gate_proj", "model.layers.0.mlp.switch_mlp.up_proj", "lm_head"]
        var refModules: [(String, Module)] = []
        var packedParams: [String: MLXArray] = [:]
        var entries: [String: GGUFNativeLoader.Entry] = [:]
        let origModules = Dictionary(qModel.namedModules(), uniquingKeysWith: { first, _ in first })
        for path in paths {
            let mod = try #require(origModules[path])
            let raw = try #require(mod.parameters().flattened().first(where: { $0.0 == "weight" })?.1)
            let host = contiguous(raw.asType(.float32)).asArray(Float.self)
            let bytes = [UInt8](try GGUFKQuantEncoderCore.encode(host, as: type))
            let rowBytes = (raw.dim(-1) / type.block.elements) * type.block.bytes
            let decoded = MLXArray(GGUFDequant.floats(bytes.span.bytes, type: type, count: raw.size), raw.shape).asType(raw.dtype)
            packedParams["\(path).weight"] = MLXArray(bytes, Array(raw.shape.dropLast()) + [rowBytes])
            entries[path] = GGUFNativeLoader.Entry(type: type.name, dtype: "\(raw.dtype)")
            refModules.append((path, mod is SwitchLinear ? SwitchLinear(inputDims: raw.dim(2), outputDims: raw.dim(1), numExperts: raw.dim(0), weight: decoded) : Linear(weight: decoded, bias: nil)))
        }
        try GGUFNativeLoader.install(entries, in: qModel)
        try qModel.update(parameters: .unflattened(packedParams), verify: .noUnusedKeys)
        FlintModel.applyLeafModuleUpdates(refModules, in: rModel)
        let installed = Dictionary(qModel.namedModules(), uniquingKeysWith: { first, _ in first })
        #expect(installed["model.layers.0.mlp.switch_mlp.gate_proj"] is GSQRCOSwitchLinear)
        #expect(installed["model.layers.0.mlp.switch_mlp.up_proj"] is GSQRCOSwitchLinear)
        #expect(installed["lm_head"] is GGUFLinear)
        let expectedLayers = qModel.model.layers.enumerated().compactMap { $0.element.mlp is Qwen4ExpSparseMoeBlock ? $0.offset : nil }
        #expect(!expectedLayers.isEmpty)
        let pair = ParityPair(type: type, qModel: qModel, rModel: rModel, qCache: try qModel.newCache(parameters: nil), rCache: try rModel.newCache(parameters: nil), expectedLayers: expectedLayers)
        let prefillTokens = MLXArray((0 ..< 12).map { Int32(($0 * 17 + 3) % 256) }, [1, 12])
        try Self.assertPhaseParity(phase: "prefill", pair: pair, tokens: prefillTokens)
        try Self.assertPhaseParity(phase: "decode", pair: pair, tokens: MLXArray([Int32(9)], [1, 1]))
    }
}

private final class Wave26RouterCaptureProbe: ForwardProbe {
    var topKByLayer: [Int: [Int32]] = [:]
    var gatesByLayer: [Int: [Float]] = [:]
    func residual(layer: Int, _ hidden: MLXArray) -> MLXArray { hidden }
    func attentionWeights(layer: Int, _ weights: MLXArray) {}
    func wantsAttention(layer: Int) -> Bool { false }
    func headMask(layer: Int) -> MLXArray? { nil }
    func routerLogits(layer: Int, _ logits: MLXArray) {}
    func routerTopK(layer: Int, indices: MLXArray, gates: MLXArray) {
        eval(indices, gates)
        topKByLayer[layer] = indices.asType(.int32).asArray(Int32.self)
        gatesByLayer[layer] = gates.asType(.float32).asArray(Float.self)
    }
    func expertMask(layer: Int) -> MLXArray? { nil }
}
