import BasaltCore
@testable import BasaltInference
import Darwin
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

fileprivate struct FV51BuiltTensors {
    let packed: MLXArray
    let scales: MLXArray
    let codebook: MLXArray
    let spec: NeutrinoFV51LinearSpec
}

fileprivate struct FV51ModelPair {
    let fv51: Inkling2Model
    let ref: Inkling2Model
    let eoraA: MLXArray
    let eoraB: MLXArray
}

@Suite("Neutrino-2 live wiring: preflight detection, FV51 Metal linear dispatch, and Inkling2 runtime bridge (#1783)", .serialized)
struct Inkling2NeutrinoLiveWiringTests {
    static var neutrinoTinyConfigJSON: String {
        TinyModel.Family.inkling2Loop.config.replacingOccurrences(
            of: #""model_type": "inkling2_loop""#,
            with: #""model_type": "neutrino2""#
        )
    }

    static func withTempDirectory(_ body: (URL) throws -> Void) throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("neutrino2-live-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try body(dir)
    }

    static func makeValidFV51Binary() throws -> Data {
        let lut = makeSafeLUT(seed: 11)
        let spec = NeutrinoFV51LinearSpec(outFeatures: 4, inFeatures: 32, scheme: .trellis(stepBits: 6))
        let bpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: 32, stepBits: 6)
        let packed = try NeutrinoFV51Decoder.packTrellisBitstream(
            seeds: [0x1234, 0x2345, 0x3456, 0x4567],
            transitions: (0 ..< (4 * 7)).map { UInt8(($0 * 13 + 5) & 0x3F) },
            spec: spec
        )
        let metadata = NeutrinoFV51Metadata(
            alignment: 64,
            bitRate: NeutrinoFV51BitRateMetadata(
                averageBPW: 1.45, moeTierBPW: [1.25, 1.50], attnBits: [4, 5],
                codebook: NeutrinoFV51CodebookMetadata()
            )
        )
        let tensors: [NeutrinoFV51TensorPayload] = [
            NeutrinoFV51TensorPayload(
                name: "exp_lut_i8", dtype: .i8, shape: [1024, 4],
                payload: Data(lut.map { UInt8(bitPattern: $0) })
            ),
            NeutrinoFV51TensorPayload(name: "L0.moe.gu_pay", dtype: .u8, shape: [4, bpr], payload: Data(packed)),
        ]
        return try NeutrinoFV51Container.encode(metadata: metadata, tensors: tensors)
    }

    static func makeValidDraftBinary(hiddenSize: Int = 64, targetLayerIds: [Int] = [3, 5, 7, 10]) throws -> Data {
        let header = NeutrinoEagle3Header(
            shape: NeutrinoEagle3ModelShape(vocabSize: 256, hiddenSize: hiddenSize, intermediateSize: 128, numLayers: 2),
            attention: NeutrinoEagle3AttentionConfig(
                numAttentionHeads: 4, numKeyValueHeads: 2, headDim: 16,
                layerWindows: [64, 64], targetLayerIds: targetLayerIds
            ),
            limits: NeutrinoEagle3DraftLimits(maxDraftTokens: 4, contextCutoff: 32_768)
        )
        var data = try header.encodeHeader()
        data.append(Data(repeating: 0x3C, count: 64))
        return data
    }

    static func makeSafeLUT(seed: Int) -> [Int8] {
        (0 ..< (NeutrinoFV51Constants.trellisLUTEntries * NeutrinoFV51Constants.trellisVectorDim)).map { idx in
            Int8(((idx * (31 + seed * 2) + 17 + seed) % 255) - 127)
        }
    }

    static func makeOrthogonalBlockMatrix(blocks: Int, angle: Float = 0.51) -> MLXArray {
        var values = [Float](repeating: 0, count: blocks * blocks)
        let (c, s) = (Foundation.cos(angle), Foundation.sin(angle))
        for i in 0 ..< blocks { values[i * blocks + i] = 1.0 }
        var pair = 0
        while pair + 1 < blocks {
            values[pair * blocks + pair] = c
            values[pair * blocks + pair + 1] = -s
            values[(pair + 1) * blocks + pair] = s
            values[(pair + 1) * blocks + pair + 1] = c
            pair += 2
        }
        return MLXArray(values, [blocks, blocks])
    }

    fileprivate static func makeNFTensors(
        outFeatures: Int, inFeatures: Int, bits: Int, groupSize: Int, seed: Int, dtype: DType
    ) throws -> FV51BuiltTensors {
        let spec = NeutrinoFV51LinearSpec(
            outFeatures: outFeatures, inFeatures: inFeatures, scheme: .normalFloat(bits: bits, groupSize: groupSize)
        )
        let bpr = try NeutrinoFV51Decoder.normalFloatBytesPerRow(inFeatures: inFeatures, bits: bits, groupSize: groupSize)
        let centroids = try NeutrinoFV51Decoder.defaultNormalFloatCentroids(bits: bits)
        let modulus = 1 << bits
        let packed = try NeutrinoFV51Decoder.packNormalFloatBitstream(
            indices: (0 ..< (outFeatures * inFeatures)).map { UInt8(($0 * 19 + seed * 7 + bits * 3) % modulus) },
            spec: spec
        )
        let groups = inFeatures / groupSize
        let scales = (0 ..< (outFeatures * groups)).map { Float(0.02 + Float(($0 + seed) % 5) * 0.004) }
        return FV51BuiltTensors(
            packed: MLXArray(packed, [outFeatures, bpr]),
            scales: MLXArray(scales, [outFeatures, groups]).asType(dtype),
            codebook: MLXArray(centroids, [modulus]).asType(dtype),
            spec: spec
        )
    }

    fileprivate static func makeTrellisTensors(
        outFeatures: Int, inFeatures: Int, stepBits: Int, seed: Int, dtype: DType
    ) throws -> FV51BuiltTensors {
        let spec = NeutrinoFV51LinearSpec(outFeatures: outFeatures, inFeatures: inFeatures, scheme: .trellis(stepBits: stepBits))
        let bpr = try NeutrinoFV51Decoder.trellisBytesPerRow(inFeatures: inFeatures, stepBits: stepBits)
        let seeds = (0 ..< outFeatures).map { UInt16((($0 + 1) * 40503 + seed * 97) & 0xFFFF) }
        let mask = UInt8((1 << stepBits) - 1)
        let transitions = (0 ..< (outFeatures * Swift.max(0, inFeatures / 4 - 1))).map {
            UInt8(($0 * 29 + seed * 11 + 7) & Int(mask))
        }
        let packed = try NeutrinoFV51Decoder.packTrellisBitstream(seeds: seeds, transitions: transitions, spec: spec)
        let scales = (0 ..< outFeatures).map { Float(0.0005 + Float(($0 + seed) % 5) * 0.0001) }
        let lut = MLXArray(makeSafeLUT(seed: seed), [NeutrinoFV51Constants.trellisLUTEntries, 4])
        return FV51BuiltTensors(
            packed: MLXArray(packed, [outFeatures, bpr]),
            scales: MLXArray(scales, [outFeatures]).asType(dtype),
            codebook: lut,
            spec: spec
        )
    }

    static func denseReference(x: MLXArray, linear: Inkling2NeutrinoFV51Linear) throws -> MLXArray {
        let xF32 = x.asType(.float32)
        let xRot: MLXArray
        if let sg = linear.sg, let qRot = linear.qRot {
            let lead = Array(x.shape.dropLast())
            let blocks = qRot.dim(0)
            let scaled = xF32 * sg.asType(.float32)
            xRot = matmul(qRot.asType(.float32), scaled.reshaped([-1, blocks, linear.spec.inFeatures / blocks]))
                .reshaped(lead + [linear.spec.inFeatures])
        } else {
            xRot = xF32
        }
        let denseW = try linear.dequantizedWeight(dtype: .float32)
        var y = matmul(xRot, denseW.T)
        if let eoraA = linear.eoraA, let eoraB = linear.eoraB {
            y = y + matmul(matmul(xF32, eoraB.asType(.float32).T), eoraA.asType(.float32).T)
        }
        if let bias = linear.bias { y = y + bias.asType(.float32) }
        return x.dtype == .float32 ? y : y.asType(x.dtype)
    }
}

extension Inkling2NeutrinoLiveWiringTests {
    @Test("Preflight detects valid Neutrino-2 FV51MAC1 + FEAG3M01 directory, validates geometry, and registers neutrino2 capabilities and factory")
    func preflightValidNeutrino2DirectoryAndRegistration() async throws {
        await MLXInferenceEngine.registerAliases()
        #expect(await LLMTypeRegistry.shared.contains(NeutrinoModelDetectionCore.modelType))
        let created = try await LLMTypeRegistry.shared.createModel(
            configuration: Data(Self.neutrinoTinyConfigJSON.utf8), modelType: NeutrinoModelDetectionCore.modelType
        )
        #expect(created is Inkling2Model)
        let caps = try #require(ModelCapabilities.of(modelType: NeutrinoModelDetectionCore.modelType))
        #expect(caps.allows(.mtp) && caps.allows(.promptCacheReuse) && !caps.allows(.kvQuantization))

        try Self.withTempDirectory { dir in
            try Data(Self.neutrinoTinyConfigJSON.utf8).write(to: dir.appendingPathComponent("config.json"))
            try Self.makeValidFV51Binary().write(to: dir.appendingPathComponent(NeutrinoModelDetectionCore.canonicalWeightsFilename))
            try Self.makeValidDraftBinary().write(to: dir.appendingPathComponent(NeutrinoModelDetectionCore.canonicalDraftFilename))
            try Data(#"{"format":"fermion_v51_mac_v1","model_type":"neutrino2","avg_bpw":1.45,"files":["neutrino-2-mac.weights","neutrino-2-draft-mac-v4.weights"]}"#.utf8)
                .write(to: dir.appendingPathComponent(NeutrinoModelDetectionCore.weightsManifestFilename))

            try ModelCapabilities.refuseIncompleteCheckpoint(
                at: dir, modelType: NeutrinoModelDetectionCore.modelType, path: dir.path
            )
            let preflight = try Inkling2NeutrinoRuntime.preflightCheckpoint(in: dir)
            #expect(preflight.detection.isNeutrino2 && preflight.detection.hasDraftHead)
            #expect(preflight.geometry.totalVisits == 10 && preflight.geometry.fourTapVisitIds == [3, 5, 7, 10])
            #expect(preflight.primaryContainer.orderedTensors.count == 2)
            #expect(preflight.draftHeader?.hiddenSize == 64)
        }
    }

    @Test("Preflight fails closed with actionable BasaltError on truncated, empty-table, or missing FV51MAC1 containers")
    func preflightRejectsTruncatedAndMalformedContainers() throws {
        try Self.withTempDirectory { dir in
            try Data(Self.neutrinoTinyConfigJSON.utf8).write(to: dir.appendingPathComponent("config.json"))
            try Data("FV51MAC1".utf8).write(to: dir.appendingPathComponent(NeutrinoModelDetectionCore.canonicalWeightsFilename))
            let err = try #require(throws: BasaltError.self) {
                try ModelCapabilities.refuseIncompleteCheckpoint(at: dir, modelType: NeutrinoModelDetectionCore.modelType, path: dir.path)
            }
            #expect("\(err)".contains("truncated") || "\(err)".contains("malformed"))
        }

        try Self.withTempDirectory { dir in
            try Data(Self.neutrinoTinyConfigJSON.utf8).write(to: dir.appendingPathComponent("config.json"))
            var badHeader = Data(NeutrinoFV51Constants.magicBytes)
            let json = Data(#"{"format":"fermion_v51_mac_v1","tensors":{}}"#.utf8)
            var lenLE = UInt64(json.count).littleEndian
            withUnsafeBytes(of: &lenLE) { badHeader.append(contentsOf: $0) }
            badHeader.append(json)
            try badHeader.write(to: dir.appendingPathComponent(NeutrinoModelDetectionCore.canonicalWeightsFilename))
            let err = try #require(throws: BasaltError.self) {
                try ModelCapabilities.refuseIncompleteCheckpoint(at: dir, modelType: NeutrinoModelDetectionCore.modelType, path: dir.path)
            }
            #expect("\(err)".contains("empty tensor table"))
        }

        try Self.withTempDirectory { dir in
            try Data(Self.neutrinoTinyConfigJSON.utf8).write(to: dir.appendingPathComponent("config.json"))
            let err = try #require(throws: BasaltError.self) {
                try ModelCapabilities.refuseIncompleteCheckpoint(at: dir, modelType: NeutrinoModelDetectionCore.modelType, path: dir.path)
            }
            #expect("\(err)".contains("FV51MAC1"))
        }
    }

    @Test("Preflight fails closed on invalid loop geometry or mismatched FEAG3M01 draft while keeping non-Neutrino checkpoints unaffected")
    func preflightRejectsBadGeometryAndDraftMismatchWithPositiveControl() throws {
        try Self.withTempDirectory { dir in
            let invertedConfig = Self.neutrinoTinyConfigJSON.replacingOccurrences(
                of: #""core_start": 2, "core_end": 4"#,
                with: #""core_start": 4, "core_end": 2"#
            )
            try Data(invertedConfig.utf8).write(to: dir.appendingPathComponent("config.json"))
            try Self.makeValidFV51Binary().write(to: dir.appendingPathComponent(NeutrinoModelDetectionCore.canonicalWeightsFilename))
            let err = try #require(throws: BasaltError.self) {
                try ModelCapabilities.refuseIncompleteCheckpoint(at: dir, modelType: NeutrinoModelDetectionCore.modelType, path: dir.path)
            }
            #expect("\(err)".contains("invalid geometry") || "\(err)".contains("loop core"))
        }

        try Self.withTempDirectory { dir in
            try Data(Self.neutrinoTinyConfigJSON.utf8).write(to: dir.appendingPathComponent("config.json"))
            try Self.makeValidFV51Binary().write(to: dir.appendingPathComponent(NeutrinoModelDetectionCore.canonicalWeightsFilename))
            try Self.makeValidDraftBinary(hiddenSize: 128).write(to: dir.appendingPathComponent(NeutrinoModelDetectionCore.canonicalDraftFilename))
            let err = try #require(throws: BasaltError.self) {
                try ModelCapabilities.refuseIncompleteCheckpoint(at: dir, modelType: NeutrinoModelDetectionCore.modelType, path: dir.path)
            }
            #expect("\(err)".contains("hidden_size"))
        }

        try Self.withTempDirectory { dir in
            try Data(#"{"model_type":"qwen3"}"#.utf8).write(to: dir.appendingPathComponent("config.json"))
            try Data(count: 16).write(to: dir.appendingPathComponent("model.safetensors"))
            try ModelCapabilities.refuseIncompleteCheckpoint(at: dir, modelType: "qwen3", path: dir.path)
        }
    }
}

extension Inkling2NeutrinoLiveWiringTests {
    @Test(
        "#228 parity: Inkling2NeutrinoFV51Linear dispatches NF4/NF5 Metal GEMV on M=1 decode and M=4 prefill matching dense dequantized matmul",
        arguments: [4, 5], [(1, DType.float32), (1, .bfloat16), (4, .float32), (4, .bfloat16)]
    )
    func fv51LinearNormalFloatMetalParity(bits: Int, config: (seqLen: Int, dtype: DType)) throws {
        let (seqLen, dtype) = config
        let (outDim, inDim) = (48, 64)
        let built = try Self.makeNFTensors(outFeatures: outDim, inFeatures: inDim, bits: bits, groupSize: 16, seed: 3, dtype: dtype)
        let rank = 16
        let eoraA = MLXArray((0 ..< (outDim * rank)).map { Float((($0 * 7) % 13) - 6) * 0.004 }, [outDim, rank]).asType(dtype)
        let eoraB = MLXArray((0 ..< (rank * inDim)).map { Float((($0 * 5) % 11) - 5) * 0.004 }, [rank, inDim]).asType(dtype)
        let bias = MLXArray((0 ..< outDim).map { Float(($0 % 9) - 4) * 0.005 }, [outDim]).asType(dtype)
        let sg = MLXArray((0 ..< inDim).map { ($0 % 3 == 0) ? Float(-1.1) : Float(0.85) }, [inDim]).asType(dtype)
        let qRot = Self.makeOrthogonalBlockMatrix(blocks: 4).asType(dtype)

        let baseLinear = try NeutrinoFV51Linear(
            packed: built.packed, scales: built.scales, codebook: built.codebook, spec: built.spec,
            extras: NeutrinoFV51LinearExtras(bias: bias, eora: NeutrinoFV51EoRAAdapter(a: eoraA, b: eoraB))
        )
        let metalNoBasis = try baseLinear.metalAccelerated()
        let metalWithBasis = try Inkling2NeutrinoFV51Linear(
            packed: built.packed, scales: built.scales, codebook: built.codebook, spec: built.spec,
            extras: NeutrinoFV51LinearExtras(
                bias: bias,
                basis: NeutrinoFV51BasisRotation(sg: sg, qMatrix: qRot),
                eora: NeutrinoFV51EoRAAdapter(a: eoraA, b: eoraB)
            )
        )
        let x = MLXArray((0 ..< (seqLen * inDim)).map { Float((($0 * 17) % 23) - 11) * 0.02 }, [1, seqLen, inDim]).asType(dtype)
        let (outputs, tel) = NeutrinoFV51MetalKernels.withTelemetryScope { (metalNoBasis(x), metalWithBasis(x)) }
        let refNoBasis = try Self.denseReference(x: x, linear: metalNoBasis)
        let refWithBasis = try Self.denseReference(x: x, linear: metalWithBasis)
        eval(outputs.0, outputs.1, refNoBasis, refWithBasis)
        let tol: Float = dtype == .float32 ? 1e-4 : 3e-2
        #expect(outputs.0.shape == [1, seqLen, outDim] && outputs.0.dtype == dtype)
        #expect(MLX.max(MLX.abs(outputs.0.asType(.float32) - refNoBasis.asType(.float32))).item(Float.self) <= tol)
        #expect(MLX.max(MLX.abs(outputs.1.asType(.float32) - refWithBasis.asType(.float32))).item(Float.self) <= tol)
        if Device.defaultDevice() == .gpu {
            #expect(tel.attnNFGemv.hits == 2 && tel.attnNFGemv.fallbacks == 0)
        }
    }

    @Test(
        "#228 parity: Inkling2NeutrinoFV51Linear dispatches Trellis Metal VQ GEMV on M=1 decode and M=4 prefill matching dense dequantized matmul",
        arguments: [4, 6], [(1, DType.float32), (1, .bfloat16), (4, .float32), (4, .bfloat16)]
    )
    func fv51LinearTrellisMetalParity(stepBits: Int, config: (seqLen: Int, dtype: DType)) throws {
        let (seqLen, dtype) = config
        let (outDim, inDim) = (32, 64)
        let built = try Self.makeTrellisTensors(outFeatures: outDim, inFeatures: inDim, stepBits: stepBits, seed: 7, dtype: dtype)
        let bias = MLXArray((0 ..< outDim).map { Float(($0 % 7) - 3) * 0.005 }, [outDim]).asType(dtype)
        let linear = try Inkling2NeutrinoFV51Linear(
            packed: built.packed, scales: built.scales, codebook: built.codebook, spec: built.spec,
            extras: NeutrinoFV51LinearExtras(bias: bias)
        )
        let x = MLXArray((0 ..< (seqLen * inDim)).map { Float((($0 * 13) % 19) - 9) * 0.02 }, [1, seqLen, inDim]).asType(dtype)
        let (out, tel) = NeutrinoFV51MetalKernels.withTelemetryScope { linear(x) }
        let ref = try Self.denseReference(x: x, linear: linear)
        eval(out, ref)
        let tol: Float = dtype == .float32 ? 1e-4 : 3e-2
        #expect(out.shape == [1, seqLen, outDim] && out.dtype == dtype)
        #expect(MLX.max(MLX.abs(out.asType(.float32) - ref.asType(.float32))).item(Float.self) <= tol)
        if Device.defaultDevice() == .gpu {
            #expect(tel.vqMoEGemv.hits == 1 && tel.vqMoEGemv.fallbacks == 0)
        }
    }

    @Test("Inkling2NeutrinoFV51Linear rejects float64 parameters, incomplete strict installs, and preserves live weights on rejected updates")
    func fv51LinearAdmissionAndAtomicUpdateGuard() throws {
        let built = try Self.makeNFTensors(outFeatures: 8, inFeatures: 32, bits: 4, groupSize: 16, seed: 2, dtype: .float32)
        let f64Scales = built.scales.asType(.float64, stream: .cpu)
        #expect(throws: NeutrinoFV51Error.self) {
            _ = try Inkling2NeutrinoFV51Linear(
                packed: built.packed, scales: f64Scales, codebook: built.codebook, spec: built.spec
            )
        }
        let layer = try Inkling2NeutrinoFV51Linear(
            packed: built.packed, scales: built.scales, codebook: built.codebook, spec: built.spec
        )
        let before = contiguous(layer.weight).asArray(UInt8.self)
        let badUpdate = ModuleParameters(values: [
            "weight": .value(MLXArray.zeros([8, built.packed.dim(1)], dtype: .uint8)),
            "scales": .value(MLXArray.ones([8, 1], dtype: .float32)),
        ])
        #expect(throws: NeutrinoFV51Error.self) { try layer.update(parameters: badUpdate, verify: []) }
        #expect(contiguous(layer.weight).asArray(UInt8.self) == before)

        let tiny = try #require(try TinyModel.make(.inkling2Loop) as? Inkling2Model)
        let path = "model.language_model.layers.0.self_attn.q_proj"
        let validQ = try Self.makeNFTensors(outFeatures: 64, inFeatures: 64, bits: 4, groupSize: 16, seed: 5, dtype: .float32)
        let incompleteWeights: [String: MLXArray] = [
            "\(path).weight": validQ.packed,
            "\(path).scales": validQ.scales,
            "\(path).codebook": validQ.codebook,
            "\(path).eora_a": MLXArray.zeros([64, 4], dtype: .float32),
        ]
        #expect(throws: NeutrinoFV51Error.self) {
            _ = try Inkling2NeutrinoRuntime.installFV51Linears(in: tiny, weights: incompleteWeights)
        }
        #expect(!(tiny.model.languageModel.layers[0].attention.qProj is Inkling2NeutrinoFV51Linear))
    }
}

extension Inkling2NeutrinoLiveWiringTests {
    fileprivate static func makeSanitizedFV51AndReferenceModels() throws -> FV51ModelPair {
        let fv51Model = try #require(try TinyModel.make(.inkling2Loop) as? Inkling2Model)
        let refModel = try #require(try TinyModel.make(.inkling2Loop) as? Inkling2Model)
        var fv51Weights = Dictionary(uniqueKeysWithValues: fv51Model.parameters().flattened())
        var refWeights = fv51Weights

        let l0QTrellis = try makeTrellisTensors(outFeatures: 64, inFeatures: 64, stepBits: 6, seed: 1, dtype: .float32)
        let l1ONF4 = try makeNFTensors(outFeatures: 64, inFeatures: 64, bits: 4, groupSize: 16, seed: 2, dtype: .float32)
        let l2QNF5 = try makeNFTensors(outFeatures: 64, inFeatures: 64, bits: 5, groupSize: 16, seed: 3, dtype: .float32)
        let l3ONF4 = try makeNFTensors(outFeatures: 64, inFeatures: 64, bits: 4, groupSize: 16, seed: 4, dtype: .float32)
        let eoraAVals: [Float] = (0 ..< (64 * 8)).map { Float((($0 * 7) % 11) - 5) * 0.004 }
        let eoraBVals: [Float] = (0 ..< (8 * 64)).map { Float((($0 * 5) % 9) - 4) * 0.004 }
        let eoraA = MLXArray(eoraAVals, [64, 8])
        let eoraB = MLXArray(eoraBVals, [8, 64])

        let targets: [(String, FV51BuiltTensors, Bool)] = [
            ("model.language_model.layers.0.self_attn.q_proj", l0QTrellis, false),
            ("model.language_model.layers.1.self_attn.o_proj", l1ONF4, false),
            ("model.language_model.layers.2.self_attn.q_proj", l2QNF5, true),
            ("model.language_model.layers.3.self_attn.o_proj", l3ONF4, false),
        ]
        for (path, built, withEoRA) in targets {
            fv51Weights["\(path).weight"] = built.packed
            fv51Weights["\(path).scales"] = built.scales
            fv51Weights["\(path).codebook"] = built.codebook
            let denseW = try Inkling2NeutrinoFV51Linear(
                packed: built.packed, scales: built.scales, codebook: built.codebook, spec: built.spec
            ).dequantizedWeight(dtype: .float32)
            if withEoRA {
                fv51Weights["\(path).eora_a"] = eoraA
                fv51Weights["\(path).eora_b"] = eoraB
                refWeights["\(path).weight"] = denseW + matmul(eoraA, eoraB)
            } else {
                refWeights["\(path).weight"] = denseW
            }
        }

        let sideNormVals: [Float] = (0 ..< 64).map { Float(0.8) + Float($0 % 5) * Float(0.1) }
        let sideBiasVals: [Float] = (0 ..< 8).map { Float($0) * Float(0.05) }
        let sideNorm = MLXArray(sideNormVals, [64])
        let sideBias = MLXArray(sideBiasVals, [8])
        fv51Weights.removeValue(forKey: "model.language_model.embed_norm.weight")
        fv51Weights.removeValue(forKey: "model.language_model.layers.1.mlp.gate.e_score_correction_bias")
        fv51Weights["side.embed_norm.weight"] = sideNorm
        fv51Weights["L1.router_bias"] = sideBias
        refWeights["model.language_model.embed_norm.weight"] = sideNorm
        refWeights["model.language_model.layers.1.mlp.gate.e_score_correction_bias"] = sideBias

        let sanitized = fv51Model.sanitize(weights: fv51Weights)
        try fv51Model.update(parameters: ModuleParameters.unflattened(sanitized), verify: .noUnusedKeys)
        try refModel.update(parameters: ModuleParameters.unflattened(refWeights), verify: .noUnusedKeys)
        return FV51ModelPair(fv51: fv51Model, ref: refModel, eoraA: eoraA, eoraB: eoraB)
    }

    @Test("#228 end-to-end: Inkling2Model.sanitize installs FV51 Metal linears and side tensors with M=1 decode and M=4 prefill parity")
    func inkling2ModelSanitizeLiveFV51DecodeAndPrefillParity() throws {
        let pair = try Self.makeSanitizedFV51AndReferenceModels()
        #expect(pair.fv51.model.languageModel.layers[0].attention.qProj is Inkling2NeutrinoFV51Linear)
        #expect(pair.fv51.model.languageModel.layers[1].attention.oProj is Inkling2NeutrinoFV51Linear)
        #expect(pair.fv51.model.languageModel.layers[2].attention.qProj is Inkling2NeutrinoFV51Linear)
        #expect(pair.fv51.model.languageModel.layers[3].attention.oProj is Inkling2NeutrinoFV51Linear)

        let decodeTokens = MLXArray([Int32(7)]).reshaped(1, 1)
        let prefillTokens = MLXArray([Int32(5), 19, 42, 7]).reshaped(1, 4)

        let (decodeOut, decodeTel) = NeutrinoFV51MetalKernels.withTelemetryScope { pair.fv51(decodeTokens, cache: nil) }
        let decodeRef = pair.ref(decodeTokens, cache: nil)
        eval(decodeOut, decodeRef)
        #expect(decodeOut.shape == [1, 1, 256])
        #expect(MLX.max(MLX.abs(decodeOut.asType(.float32) - decodeRef.asType(.float32))).item(Float.self) <= 2e-3)
        if Device.defaultDevice() == .gpu {
            #expect(decodeTel.attnNFGemv.hits == 7 && decodeTel.vqMoEGemv.hits == 1)
        }

        let (prefillOut, prefillTel) = NeutrinoFV51MetalKernels.withTelemetryScope { pair.fv51(prefillTokens, cache: nil) }
        let prefillRef = pair.ref(prefillTokens, cache: nil)
        eval(prefillOut, prefillRef)
        #expect(prefillOut.shape == [1, 4, 256])
        #expect(MLX.max(MLX.abs(prefillOut.asType(.float32) - prefillRef.asType(.float32))).item(Float.self) <= 2e-3)
        if Device.defaultDevice() == .gpu {
            #expect(prefillTel.attnNFGemv.hits == 7 && prefillTel.vqMoEGemv.hits == 1)
        }

        let fv51Cache = try pair.fv51.newCache(parameters: nil)
        let refCache = try pair.ref.newCache(parameters: nil)
        for token in [Int32(5), 19, 42, 7] {
            let stepInput = MLXArray([token]).reshaped(1, 1)
            let stepFV51 = pair.fv51(stepInput, cache: fv51Cache)
            let stepRef = pair.ref(stepInput, cache: refCache)
            eval(stepFV51, stepRef)
            #expect(MLX.max(MLX.abs(stepFV51.asType(.float32) - stepRef.asType(.float32))).item(Float.self) <= 2e-3)
        }
    }

    @Test("#228 end-to-end: loop-iteration 4-tap forward pass and EoRA bank fusion onto FV51 Inkling2Model match dense reference")
    func inkling2NeutrinoRuntimeLoopTapsAndEoRABankFusionParity() throws {
        let pair = try Self.makeSanitizedFV51AndReferenceModels()
        let tokens = MLXArray([Int32(5), 19, 42, 7]).reshaped(1, 4)

        let (tapsFV51, tapTel) = try NeutrinoFV51MetalKernels.withTelemetryScope {
            try Inkling2NeutrinoRuntime.captureFourTaps(model: pair.fv51, tokens: tokens, cache: nil, includeLogits: true)
        }
        let tapsRef = try Inkling2NeutrinoRuntime.captureFourTaps(model: pair.ref, tokens: tokens, cache: nil, includeLogits: true)
        let logitsFV51 = try #require(tapsFV51.logits)
        let logitsRef = try #require(tapsRef.logits)
        eval(logitsFV51, logitsRef, tapsFV51.finalHidden, tapsRef.finalHidden)
        #expect(tapsFV51.tapVisitIds == [3, 5, 7, 10] && tapsFV51.taps.count == 4)
        #expect(MLX.max(MLX.abs(logitsFV51.asType(.float32) - logitsRef.asType(.float32))).item(Float.self) <= 2e-3)
        for idx in 0 ..< 4 {
            let gap = MLX.max(MLX.abs(tapsFV51.taps[idx].asType(.float32) - tapsRef.taps[idx].asType(.float32)))
            eval(gap)
            #expect(gap.item(Float.self) <= 2e-3, "tap[\(idx)] drift \(gap.item(Float.self))")
        }
        if Device.defaultDevice() == .gpu {
            #expect(tapTel.attnNFGemv.hits == 7 && tapTel.vqMoEGemv.hits == 1)
        }

        let bank = try Inkling2NeutrinoEoRABank.extract(
            from: ["L3.attn.o_proj.eora_A": pair.eoraA, "L3.attn.o_proj.eora_B": pair.eoraB],
            coreRange: 2 ..< 4, expectedRank: 8
        )
        try bank.install(onto: pair.fv51)
        let origRefL3O = pair.ref.model.languageModel.layers[3].attention.oProj.weight
        pair.ref.model.languageModel.layers[3].attention.update(
            modules: ModuleChildren(values: ["o_proj": .value(Linear(weight: origRefL3O + matmul(pair.eoraA, pair.eoraB), bias: nil))])
        )
        pair.ref.invalidateCompiledTraces()

        let (fusedOut, fusedTel) = NeutrinoFV51MetalKernels.withTelemetryScope { pair.fv51(tokens, cache: nil) }
        let fusedRef = pair.ref(tokens, cache: nil)
        eval(fusedOut, fusedRef)
        #expect(MLX.max(MLX.abs(fusedOut.asType(.float32) - fusedRef.asType(.float32))).item(Float.self) <= 2e-3)
        if Device.defaultDevice() == .gpu {
            #expect(fusedTel.attnNFGemv.hits == 7 && fusedTel.attnNFGemv.fallbacks == 0)
        }
    }
}

extension Inkling2NeutrinoLiveWiringTests {
    @Test("FV51 step width rejects fractional and wrapping scalar hints before installation")
    func trellisStepBitsMustBeExact() throws {
        let tiny = try #require(try TinyModel.make(.inkling2Loop) as? Inkling2Model)
        let path = "model.language_model.layers.0.self_attn.q_proj"
        let built = try Self.makeTrellisTensors(outFeatures: 64, inFeatures: 64, stepBits: 6, seed: 1, dtype: .float32)
        var weights = [
            "\(path).weight": built.packed,
            "\(path).scales": built.scales,
            "\(path).codebook": built.codebook,
        ]
        for malformed in [MLXArray(6.5), MLXArray([Int64(4_294_967_302)]), MLXArray(Float.nan)] {
            weights["\(path).fv51_step_bits"] = malformed
            #expect(throws: NeutrinoFV51Error.self) {
                _ = try Inkling2NeutrinoRuntime.installFV51Linears(in: tiny, weights: weights)
            }
            #expect(!(tiny.model.languageModel.layers[0].attention.qProj is Inkling2NeutrinoFV51Linear))
        }
        weights["\(path).fv51_step_bits"] = MLXArray(Int32(6))
        let installed = try Inkling2NeutrinoRuntime.installFV51Linears(in: tiny, weights: weights)
        #expect(installed == [path])
    }
}
