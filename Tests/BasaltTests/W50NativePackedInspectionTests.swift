import Foundation
import Testing
@testable import BasaltCore

@Suite("W50 native packed validators: NF4, QTIP, TFQ6, Strata-SK, Neutrino-2, dual-manifest & fit rates (#1847)")
struct W50NativePackedInspectionTests {
    typealias Tensor = ModelInspector.Tensor

    static func tensor(_ dtype: String, _ shape: [Int], bytes: Int, begin: Int = 0) -> Tensor {
        Tensor(dtype: dtype, shape: shape, begin: begin, end: begin + bytes)
    }

    static func makeNeutrinoContainer(
        kind: Neutrino2ContainerKind,
        version: UInt32,
        tensors: [(name: String, dtype: String, shape: [Int], bytes: Data)]
    ) -> (prefix: [UInt8], headerJSON: Data, fullData: Data) {
        var payloadStart = UInt64(Neutrino2ContainerReader.prefixByteCount) + 512
        var jsonData = Data()
        var offsets: [UInt64] = []
        for _ in 0 ..< 4 {
            var cursor = payloadStart
            offsets = []
            var parts: [String] = []
            for item in tensors {
                let aligned = (cursor + 63) & ~UInt64(63)
                offsets.append(aligned)
                let shapeText = item.shape.map(String.init).joined(separator: ",")
                parts.append(
                    "{\"name\":\"\(item.name)\",\"dtype\":\"\(item.dtype)\",\"shape\":[\(shapeText)],\"offset\":\(aligned),\"nbytes\":\(item.bytes.count)}"
                )
                cursor = aligned + UInt64(item.bytes.count)
            }
            jsonData = Data("{\"tensors\":[\(parts.joined(separator: ","))]}".utf8)
            let needed = (Neutrino2ContainerReader.prefixByteCount + UInt64(jsonData.count) + 63) & ~UInt64(63)
            if needed <= payloadStart { break }
            payloadStart = needed
        }
        var prefix = Array(kind.rawValue.utf8)
        var verLE = version.littleEndian
        var lenLE = UInt64(jsonData.count).littleEndian
        withUnsafeBytes(of: &verLE) { prefix.append(contentsOf: $0) }
        withUnsafeBytes(of: &lenLE) { prefix.append(contentsOf: $0) }
        var full = Data(prefix)
        full.append(jsonData)
        for (offset, item) in zip(offsets, tensors) {
            if UInt64(full.count) < offset { full.append(Data(count: Int(offset - UInt64(full.count)))) }
            full.append(item.bytes)
        }
        return (prefix, jsonData, full)
    }

    @Test("NF4 validates single-quant and double-quant packed U8 row alignment and side tensor spans")
    func nf4ValidSingleAndDoubleQuant() {
        let singleConfig: [String: Any] = [
            "quantization_config": ["quant_method": "nf4", "block_size": 64, "double_quant": false] as [String: Any]
        ]
        let singleTensors: [String: Tensor] = [
            "model.embed_tokens.weight": Self.tensor("BF16", [16, 64], bytes: 16 * 64 * 2),
            "model.layers.0.q_proj.weight": Self.tensor("U8", [4, 64], bytes: 256),
            "model.layers.0.q_proj.weight.absmax": Self.tensor("F32", [8], bytes: 32),
            "model.layers.0.k_proj.weight": Self.tensor("U8", [4, 64], bytes: 256),
            "model.layers.0.k_proj.absmax": Self.tensor("F16", [4, 2], bytes: 16),
            "model.layers.0.k_proj.quant_map": Self.tensor("F32", [16], bytes: 64),
        ]
        let singleVerdict = ModelInspector.measureNativePacked(tensors: singleTensors, config: singleConfig)
        #expect(singleVerdict == ModelInspector.BitWidth(
            bits: 4,
            description: "4-bit nf4 (measured over 2 packed layers)",
            measuredGroups: [64]
        ))

        let dqConfig: [String: Any] = [
            "quantization": [
                "quant_method": "nf4",
                "block_size": 64,
                "double_quant": true,
                "nested_block_size": 4,
            ] as [String: Any]
        ]
        let dqTensors: [String: Tensor] = [
            "layers.0.mlp.weight": Self.tensor("U8", [4, 64], bytes: 256),
            "layers.0.mlp.weight.absmax": Self.tensor("U8", [8], bytes: 8),
            "layers.0.mlp.weight.nested_absmax": Self.tensor("F32", [2], bytes: 8),
            "layers.0.mlp.weight.nested_offset": Self.tensor("F32", [], bytes: 4),
            "layers.0.mlp.weight.nested_quant_map": Self.tensor("F32", [256], bytes: 1024),
        ]
        let dqVerdict = ModelInspector.measureNativePacked(tensors: dqTensors, config: dqConfig)
        #expect(dqVerdict == ModelInspector.BitWidth(
            bits: 4,
            description: "4-bit nf4 double-quant (measured over 1 packed layer)",
            measuredGroups: [64]
        ))
    }

    @Test("NF4 fails closed on misaligned rows, missing or truncated side tensors, and Int.max overflow shapes")
    func nf4NegativeAndOverflowCases() {
        let singleCfg: [String: Any] = ["quantization": ["quant_method": "nf4", "block_size": 64] as [String: Any]]
        let dqCfg: [String: Any] = ["quantization": ["quant_method": "nf4", "block_size": 64, "double_quant": true] as [String: Any]]

        let misaligned: [String: Tensor] = [
            "a.weight": Self.tensor("U8", [4, 16], bytes: 64),
            "a.absmax": Self.tensor("F32", [2], bytes: 8),
        ]
        #expect(ModelInspector.measureNativePacked(tensors: misaligned, config: singleCfg) == .invalid)

        let missingAbsmax: [String: Tensor] = ["a.weight": Self.tensor("U8", [4, 64], bytes: 256)]
        #expect(ModelInspector.measureNativePacked(tensors: missingAbsmax, config: singleCfg) == .invalid)

        let truncatedWeight: [String: Tensor] = [
            "a.weight": Self.tensor("U8", [4, 64], bytes: 255),
            "a.absmax": Self.tensor("F32", [8], bytes: 32),
        ]
        #expect(ModelInspector.measureNativePacked(tensors: truncatedWeight, config: singleCfg) == .invalid)

        let truncatedAbsmax: [String: Tensor] = [
            "a.weight": Self.tensor("U8", [4, 64], bytes: 256),
            "a.absmax": Self.tensor("F32", [8], bytes: 28),
        ]
        #expect(ModelInspector.measureNativePacked(tensors: truncatedAbsmax, config: singleCfg) == .invalid)

        let missingNested: [String: Tensor] = [
            "a.weight": Self.tensor("U8", [4, 64], bytes: 256),
            "a.absmax": Self.tensor("U8", [8], bytes: 8),
        ]
        #expect(ModelInspector.measureNativePacked(tensors: missingNested, config: dqCfg) == .invalid)

        let overflowWeight: [String: Tensor] = [
            "a.weight": Self.tensor("U8", [Int.max, 64], bytes: 256),
            "a.absmax": Self.tensor("F32", [8], bytes: 32),
        ]
        #expect(ModelInspector.measureNativePacked(tensors: overflowWeight, config: singleCfg) == .invalid)

        let orphanAbsmax: [String: Tensor] = [
            "a.weight": Self.tensor("BF16", [4, 64], bytes: 512),
            "a.absmax": Self.tensor("F32", [8], bytes: 32),
        ]
        #expect(ModelInspector.measureNativePacked(tensors: orphanAbsmax, config: singleCfg) == .invalid)

        let ambiguousCompanion: [String: Tensor] = [
            "a.weight": Self.tensor("U8", [4, 64], bytes: 256),
            "a.weight.absmax": Self.tensor("F32", [8], bytes: 32),
            "a.absmax": Self.tensor("F32", [8], bytes: 32),
        ]
        #expect(ModelInspector.measureNativePacked(tensors: ambiguousCompanion, config: singleCfg) == .invalid)
    }

    @Test("QTIP validates trellis/scales/SU/SV and native checkpoints, rejecting missing or malformed tensors")
    func qtipValidAndNegativeCases() {
        let trellisConfig: [String: Any] = [
            "quantization": ["bits": 4, "group_size": 64] as [String: Any],
            "qtip_quantization": [
                "bpw": 2.5,
                "modules": [
                    "layers.0.q_proj": ["out_features": 64, "in_features": 128, "has_bias": true] as [String: Any]
                ],
            ] as [String: Any],
        ]
        let validTrellis: [String: Tensor] = [
            "model.embed_tokens.weight": Self.tensor("U32", [16, 16], bytes: 1024),
            "model.embed_tokens.scales": Self.tensor("BF16", [16, 2], bytes: 64),
            "model.layers.0.q_proj.trellis": Self.tensor("I16", [4, 8, 16], bytes: 1024),
            "model.layers.0.q_proj.scales": Self.tensor("F16", [64], bytes: 128),
            "model.layers.0.q_proj.SU": Self.tensor("F16", [128], bytes: 256),
            "model.layers.0.q_proj.SV": Self.tensor("F16", [64], bytes: 128),
            "model.layers.0.q_proj.bias": Self.tensor("F16", [64], bytes: 128),
        ]
        let verdict = ModelInspector.measureNativePacked(tensors: validTrellis, config: trellisConfig)
        #expect(verdict == ModelInspector.BitWidth(
            bits: 2,
            description: "2.5-bit qtip (measured over 1 packed layer)",
            measuredGroups: [16]
        ))

        for missingKey in [
            "model.layers.0.q_proj.trellis",
            "model.layers.0.q_proj.scales",
            "model.layers.0.q_proj.SU",
            "model.layers.0.q_proj.SV",
            "model.layers.0.q_proj.bias",
        ] {
            var broken = validTrellis
            broken[missingKey] = nil
            #expect(ModelInspector.measureNativePacked(tensors: broken, config: trellisConfig) == .invalid)
        }

        var badRankSU = validTrellis
        badRankSU["model.layers.0.q_proj.SU"] = Self.tensor("F16", [8, 16], bytes: 256)
        #expect(ModelInspector.measureNativePacked(tensors: badRankSU, config: trellisConfig) == .invalid)

        var truncatedTrellis = validTrellis
        truncatedTrellis["model.layers.0.q_proj.trellis"] = Self.tensor("I16", [4, 8, 16], bytes: 1020)
        #expect(ModelInspector.measureNativePacked(tensors: truncatedTrellis, config: trellisConfig) == .invalid)

        var overflowTrellis = validTrellis
        overflowTrellis["model.layers.0.q_proj.trellis"] = Self.tensor("I16", [Int.max, 2], bytes: 1024)
        #expect(ModelInspector.measureNativePacked(tensors: overflowTrellis, config: trellisConfig) == .invalid)
    }
}

extension W50NativePackedInspectionTests {
    @Test("QTIP native layout validates U32 tiles, row_scales, tlut, and rejects non-finite or out-of-range bpw")
    func qtipNativeAndInvalidBPW() {
        let nativeConfig: [String: Any] = [
            "qtip_quantization": [
                "bpw": 2.5,
                "layers": [
                    "model.layers.0.up_proj": ["outFeatures": 64, "inFeatures": 64, "hasBias": false] as [String: Any]
                ],
            ] as [String: Any]
        ]
        let validNative: [String: Tensor] = [
            "model.layers.0.up_proj.weight": Self.tensor("U32", [4, 80], bytes: 4 * 80 * 4),
            "model.layers.0.up_proj.row_scales": Self.tensor("F16", [4], bytes: 8),
            "model.layers.0.up_proj.tlut": Self.tensor("F16", [512, 2], bytes: 2048),
        ]
        let verdict = ModelInspector.measureNativePacked(tensors: validNative, config: nativeConfig)
        #expect(verdict?.bits == 2)
        #expect(verdict?.measuredGroups == [16])

        for badBPW in [Double.nan, Double.infinity, -Double.infinity, 0.0, -2.0, 0.5, 9.0, Double(Int.max)] {
            let badCfg: [String: Any] = ["qtip_quantization": ["bpw": badBPW]]
            #expect(ModelInspector.measureNativePacked(tensors: validNative, config: badCfg) == .invalid)
        }
    }

    @Test("TFQ6 and TFP6 validate packed words, split sign/index byte spans, and equilibration vectors against rate_x2")
    func tfq6AndTfp6Validation() {
        let cfgWords: [String: Any] = ["quantization": ["quant_method": "tfq6", "rate_x2": 6] as [String: Any]]
        let wordsTensors: [String: Tensor] = [
            "model.embed_tokens.weight": Self.tensor("U32", [16, 16], bytes: 1024),
            "model.embed_tokens.scales": Self.tensor("BF16", [16, 2], bytes: 64),
            "model.embed_tokens.biases": Self.tensor("BF16", [16, 2], bytes: 64),
            "layers.0.q_proj.scales": Self.tensor("F16", [2, 2], bytes: 8),
            "layers.0.q_proj.words": Self.tensor("U32", [2, 2, 1536], bytes: 4 * 1536 * 4),
            "layers.0.q_proj.su": Self.tensor("F16", [256], bytes: 512),
            "layers.0.q_proj.sv": Self.tensor("F16", [256], bytes: 512),
        ]
        let wordsVerdict = ModelInspector.measureNativePacked(tensors: wordsTensors, config: cfgWords)
        #expect(wordsVerdict == ModelInspector.BitWidth(
            bits: 3,
            description: "3.0-bit tfq6 (measured over 1 packed layer)",
            measuredGroups: [128]
        ))

        let cfgSplit: [String: Any] = ["quantization_config": ["quant_method": "tfp6", "rate_x2": 6] as [String: Any]]
        let splitTensors: [String: Tensor] = [
            "layers.0.v_proj.scales": Self.tensor("F16", [2, 2], bytes: 8),
            "layers.0.v_proj.signs": Self.tensor("U8", [256, 32], bytes: 8192),
            "layers.0.v_proj.indices": Self.tensor("U8", [256, 64], bytes: 16384),
        ]
        #expect(ModelInspector.measureNativePacked(tensors: splitTensors, config: cfgSplit)?.bits == 3)

        let wrongRateCfg: [String: Any] = ["quantization": ["quant_method": "tfq6", "rate_x2": 4] as [String: Any]]
        #expect(ModelInspector.measureNativePacked(tensors: splitTensors, config: wrongRateCfg) == .invalid)

        var truncatedIndices = splitTensors
        truncatedIndices["layers.0.v_proj.indices"] = Self.tensor("U8", [256, 64], bytes: 16380)
        #expect(ModelInspector.measureNativePacked(tensors: truncatedIndices, config: cfgSplit) == .invalid)

        var overflowScales = splitTensors
        overflowScales["layers.0.v_proj.scales"] = Self.tensor("F16", [Int.max, 2], bytes: 8)
        #expect(ModelInspector.measureNativePacked(tensors: overflowScales, config: cfgSplit) == .invalid)

        var missingScales = splitTensors
        missingScales["layers.0.v_proj.scales"] = nil
        #expect(ModelInspector.measureNativePacked(tensors: missingScales, config: cfgSplit) == .invalid)
    }
}

extension W50NativePackedInspectionTests {
    @Test("Strata-SK validates split code/scale and packed superblock byte spans with finite bpw")
    func strataSKValidation() {
        let splitCfg: [String: Any] = [
            "quantization_config": [
                "quant_method": "strata-sk",
                "mode": "strata-sk",
                "bpw": 3.1875,
                "sk_code": "S3_K",
                "fwht_block": 128,
            ] as [String: Any]
        ]
        let splitTensors: [String: Tensor] = [
            "layers.0.q_proj.codes": Self.tensor("U8", [4, 192], bytes: 768),
            "layers.0.q_proj.scales": Self.tensor("F16", [4, 8], bytes: 64),
        ]
        let splitVerdict = ModelInspector.measureNativePacked(tensors: splitTensors, config: splitCfg)
        #expect(splitVerdict == ModelInspector.BitWidth(
            bits: 3,
            description: "3.19-bit strata-sk (measured over 1 packed layer)",
            measuredGroups: [256]
        ))

        let packedTensors: [String: Tensor] = [
            "layers.0.k_proj.weight": Self.tensor("U8", [4, 204], bytes: 816),
        ]
        #expect(ModelInspector.measureNativePacked(tensors: packedTensors, config: splitCfg)?.bits == 3)

        let misalignedPacked: [String: Tensor] = [
            "layers.0.k_proj.weight": Self.tensor("U8", [4, 200], bytes: 800),
        ]
        #expect(ModelInspector.measureNativePacked(tensors: misalignedPacked, config: splitCfg) == .invalid)

        var missingScales = splitTensors
        missingScales["layers.0.q_proj.scales"] = nil
        #expect(ModelInspector.measureNativePacked(tensors: missingScales, config: splitCfg) == .invalid)

        var overflowCodes = splitTensors
        overflowCodes["layers.0.q_proj.codes"] = Self.tensor("U8", [Int.max, 192], bytes: 768)
        #expect(ModelInspector.measureNativePacked(tensors: overflowCodes, config: splitCfg) == .invalid)

        for badBPW in [Double.nan, Double.infinity, 0.5, 9.5] {
            let badCfg: [String: Any] = ["quantization_config": ["quant_method": "strata-sk", "bpw": badBPW] as [String: Any]]
            #expect(ModelInspector.measureNativePacked(tensors: splitTensors, config: badCfg) == .invalid)
        }
    }

    @Test("Neutrino-2 FV51MAC1 and FEAG3M01 helper validates valid container headers via Neutrino2ContainerReader")
    func neutrino2ValidContainers() throws {
        let fv51 = Self.makeNeutrinoContainer(
            kind: .fv51Mac1,
            version: 1,
            tensors: [
                ("exp_lut_i8", "i8", [16, 4], Data(repeating: 1, count: 64)),
                ("L0.moe.gu_pay", "u8", [4, 32], Data(repeating: 2, count: 128)),
            ]
        )
        let inMemory = ModelInspector.inspectNeutrino2Header(
            prefix: fv51.prefix.span.bytes,
            headerJSON: fv51.headerJSON,
            fileSize: UInt64(fv51.fullData.count)
        )
        #expect(inMemory.bits == 2)
        #expect(inMemory.description.contains("1.45-bit"))
        #expect(inMemory.description.contains("FV51MAC1"))

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("w50-n2-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let fv51URL = dir.appendingPathComponent("neutrino-2-mac.weights")
        try fv51.fullData.write(to: fv51URL)
        let fromDisk = ModelInspector.inspectNeutrino2Weights(at: fv51URL, under: dir)
        #expect(fromDisk == inMemory)

        let draft = Self.makeNeutrinoContainer(
            kind: .feag3M01,
            version: 2,
            tensors: [("eagle3.fc.weight", "nf4", [8, 16], Data(repeating: 3, count: 128))]
        )
        let draftURL = dir.appendingPathComponent("neutrino-2-draft.weights")
        try draft.fullData.write(to: draftURL)
        let draftVerdict = ModelInspector.inspectNeutrino2Weights(at: draftURL, under: dir)
        #expect(draftVerdict.bits == 2)
        #expect(draftVerdict.description.contains("FEAG3M01"))
    }

    @Test("Neutrino-2 validator fails closed on truncated spans, empty tensor tables, and overlapping ranges")
    func neutrino2InvalidContainers() {
        let truncatedSpan = Self.makeNeutrinoContainer(
            kind: .fv51Mac1,
            version: 1,
            tensors: [("L0.scale", "f16", [16], Data(repeating: 0, count: 30))]
        )
        #expect(
            ModelInspector.inspectNeutrino2Header(
                prefix: truncatedSpan.prefix.span.bytes,
                headerJSON: truncatedSpan.headerJSON,
                fileSize: UInt64(truncatedSpan.fullData.count)
            ) == .invalid
        )

        let emptyTable = Self.makeNeutrinoContainer(kind: .fv51Mac1, version: 1, tensors: [])
        #expect(
            ModelInspector.inspectNeutrino2Header(
                prefix: emptyTable.prefix.span.bytes,
                headerJSON: emptyTable.headerJSON,
                fileSize: UInt64(emptyTable.fullData.count)
            ) == .invalid
        )

        let overlapping = Neutrino2ContainerHeader(
            prefix: Neutrino2ContainerPrefix(kind: .fv51Mac1, version: 1, headerLength: 100, headerEndOffset: 120),
            fileSize: 512,
            tensors: [
                Neutrino2TensorDescriptor(name: "a", dtype: "u8", shape: [64], offset: 128, nbytes: 64),
                Neutrino2TensorDescriptor(name: "b", dtype: "u8", shape: [64], offset: 160, nbytes: 64),
            ]
        )
        #expect(ModelInspector.validateNeutrino2Header(overlapping) == .invalid)
        #expect(ModelInspector.validateNeutrino2Header(overlapping, averageBPW: .nan) == .invalid)

        let overflowShape = Neutrino2ContainerHeader(
            prefix: Neutrino2ContainerPrefix(kind: .fv51Mac1, version: 1, headerLength: 100, headerEndOffset: 120),
            fileSize: 512,
            tensors: [
                Neutrino2TensorDescriptor(name: "a", dtype: "u8", shape: [Int.max, 2], offset: 128, nbytes: 64),
            ]
        )
        #expect(ModelInspector.validateNeutrino2Header(overflowShape) == .invalid)

        let duplicateName = Neutrino2ContainerHeader(
            prefix: Neutrino2ContainerPrefix(kind: .fv51Mac1, version: 1, headerLength: 100, headerEndOffset: 120),
            fileSize: 512,
            tensors: [
                Neutrino2TensorDescriptor(name: "a", dtype: "u8", shape: [64], offset: 128, nbytes: 64),
                Neutrino2TensorDescriptor(name: "a", dtype: "u8", shape: [64], offset: 192, nbytes: 64),
            ]
        )
        #expect(ModelInspector.validateNeutrino2Header(duplicateName) == .invalid)
    }
}

extension W50NativePackedInspectionTests {
    @Test("Dual-manifest resolver extracts nested text_config manifests cleanly and fails closed on conflicts")
    func dualManifestAndTextConfigResolution() {
        let nestedNF4: [String: Any] = [
            "model_type": "qwen3_vl",
            "text_config": [
                "quantization": ["quant_method": "nf4", "block_size": 64] as [String: Any]
            ],
        ]
        if case .native(.nf4(let spec)) = ModelInspector.resolvePackedManifest(nestedNF4) {
            #expect(spec.blockSize == 64)
        } else {
            Issue.record("Expected nested text_config NF4 manifest")
        }

        let nestedGGUF: [String: Any] = [
            "model_type": "qwen3_vl",
            "text_config": [
                "gguf_quantization": ["layers.0.q_proj": ["type": "q4K"]]
            ],
        ]
        #expect(ModelInspector.resolvePackedManifest(nestedGGUF) == .gguf(["layers.0.q_proj": .q4K]))

        let conflictPackedVsGGUF: [String: Any] = [
            "quantization": ["quant_method": "d4s4", "bits": 2] as [String: Any],
            "gguf_quantization": ["layers.0.q_proj": ["type": "q4K"]],
        ]
        if case .conflict = ModelInspector.resolvePackedManifest(conflictPackedVsGGUF) {} else {
            Issue.record("Expected conflict when PackedLayout d4s4 and gguf_quantization coexist")
        }
        #expect(ModelInspector.measureNativePacked(tensors: [:], config: conflictPackedVsGGUF) == .invalid)

        let conflictRootVsText: [String: Any] = [
            "quantization": ["quant_method": "d4s4", "bits": 2] as [String: Any],
            "text_config": ["gguf_quantization": ["layers.0.q_proj": ["type": "q4K"]]],
        ]
        if case .conflict = ModelInspector.resolvePackedManifest(conflictRootVsText) {} else {
            Issue.record("Expected conflict between root d4s4 and text_config gguf_quantization")
        }

        let conflictNF4VsTFQ6: [String: Any] = [
            "quantization": ["quant_method": "nf4", "block_size": 64] as [String: Any],
            "quantization_config": ["quant_method": "tfq6", "rate_x2": 6] as [String: Any],
        ]
        if case .conflict = ModelInspector.resolvePackedManifest(conflictNF4VsTFQ6) {} else {
            Issue.record("Expected conflict between quantization nf4 and quantization_config tfq6")
        }

        let affinePlusGGUF: [String: Any] = [
            "quantization": ["bits": 4, "group_size": 64, "mode": "affine"] as [String: Any],
            "gguf_quantization": ["layers.0.q_proj": ["type": "q4K"]],
        ]
        #expect(ModelInspector.resolvePackedManifest(affinePlusGGUF) == .gguf(["layers.0.q_proj": .q4K]))
    }

    @Test("Manifest parser rejects NSNull and bad JSON scalar types across all formats")
    func nsNullAndBadTypesFailClosed() {
        let malformedConfigs: [[String: Any]] = [
            ["text_config": NSNull()],
            ["text_config": 42],
            ["quantization": NSNull()],
            ["quantization_config": "bad"],
            ["qtip_quantization": NSNull()],
            ["gguf_quantization": NSNull()],
            ["gguf_quantization": [String: Any]()],
            ["gguf_quantization": ["a": ["type": NSNull()]]],
            ["gguf_quantization": ["a": ["type": "f16"]]],
            ["gguf_quantization": ["a": ["type": "unknown"]]],
            ["lamq_quantization": NSNull()],
            ["quantization": ["quant_method": NSNull()]],
            ["quantization": ["quant_method": "nf4", "block_size": NSNull()]],
            ["quantization": ["quant_method": "nf4", "block_size": true]],
            ["quantization": ["quant_method": "nf4", "block_size": 63]],
            ["quantization": ["quant_method": "nf4", "double_quant": "yes"]],
            ["qtip_quantization": ["bpw": NSNull()]],
            ["qtip_quantization": ["bpw": true]],
            ["qtip_quantization": ["bpw": 2.5, "modules": NSNull()]],
            ["quantization": ["quant_method": "tfq6", "rate_x2": NSNull()]],
            ["quantization": ["quant_method": "tfq6", "rate_x2": true]],
            ["quantization": ["quant_method": "tfq6", "rate_x2": 2.5]],
            ["quantization": ["quant_method": "tfq6", "rate_x2": 0]],
            ["quantization_config": ["quant_method": "strata-sk", "bpw": NSNull()]],
            ["quantization_config": ["quant_method": "strata-sk", "bpw": 3.0, "sk_code": "INVALID"]],
            ["quantization_config": ["quant_method": "strata-sk", "bpw": 3.0, "fwht_block": 100]],
        ]
        for bad in malformedConfigs {
            if case .invalid = ModelInspector.resolvePackedManifest(bad) {} else {
                Issue.record("Expected .invalid for malformed config \(bad)")
            }
            #expect(ModelFitAnalyzer.packedRateDescriptor(from: bad) == nil)
        }
    }
}

extension W50NativePackedInspectionTests {
    @Test("ModelFitAnalyzer keeps nominal bit labels separate from storage bytes-per-weight and never claims unlisted U8 as GGUF")
    func modelFitAnalyzerByteRatesAndGGUFIsolation() throws {
        let q4k = ModelFitAnalyzer.rateDescriptor(for: .q4K)
        #expect(q4k.nominalBits == 4)
        #expect(abs(q4k.effectiveBitsPerWeight - 4.5) < 1e-9)
        #expect(abs(q4k.bytesPerWeight - (144.0 / 256.0)) < 1e-9)
        #expect(q4k.bytesPerWeight != Double(q4k.nominalBits) / 8.0)

        let q20 = ModelFitAnalyzer.rateDescriptor(for: .q2_0)
        #expect(q20.nominalBits == 2)
        #expect(abs(q20.bytesPerWeight - (18.0 / 64.0)) < 1e-9)

        let iq1s = ModelFitAnalyzer.rateDescriptor(for: .iq1S)
        #expect(iq1s.nominalBits == 1)
        #expect(abs(iq1s.bytesPerWeight - (50.0 / 256.0)) < 1e-9)

        let ggufConfig: [String: Any] = [
            "text_config": [
                "gguf_quantization": [
                    "layers.0.q_proj": ["type": "q4K"],
                    "layers.0.k_proj": ["type": "q6K"],
                ]
            ]
        ]
        #expect(ModelFitAnalyzer.packedRateDescriptor(forTensorKey: "model.layers.0.q_proj.weight", config: ggufConfig)?.bytesPerWeight == 144.0 / 256.0)
        #expect(ModelFitAnalyzer.packedRateDescriptor(forTensorKey: "model.layers.0.k_proj.weight", config: ggufConfig)?.bytesPerWeight == 210.0 / 256.0)
        #expect(ModelFitAnalyzer.packedRateDescriptor(forTensorKey: "model.layers.0.unlisted_u8.weight", config: ggufConfig) == nil)

        let mixedGGUFTensors: [String: Tensor] = [
            "model.layers.0.q_proj.weight": Self.tensor("U8", [4, 144], bytes: 576),
            "model.layers.0.k_proj.weight": Self.tensor("U8", [4, 210], bytes: 840),
            "model.layers.0.unlisted_u8.weight": Self.tensor("U8", [16, 64], bytes: 1024),
        ]
        let weighted = try #require(ModelFitAnalyzer.packedRateDescriptor(from: ggufConfig, tensors: mixedGGUFTensors))
        let expectedMixedBPW = Double(576 + 840) / Double(1024 + 1024)
        #expect(abs(weighted.bytesPerWeight - expectedMixedBPW) < 1e-9)
        #expect(weighted.bytesPerWeight < 1.0)

        let overflowGGUF: [String: Tensor] = [
            "model.layers.0.q_proj.weight": Self.tensor("U8", [Int.max, 144], bytes: 576),
            "model.layers.0.k_proj.weight": Self.tensor("U8", [4, 210], bytes: 840),
        ]
        #expect(ModelFitAnalyzer.packedRateDescriptor(from: ggufConfig, tensors: overflowGGUF) == nil)
    }

    @Test("ModelFitAnalyzer computes accurate sub-byte storage rates across NF4, QTIP, TFQ6, Strata-SK, and FV51MAC1")
    func modelFitAnalyzerNativeFormatRates() throws {
        let nf4Single = try #require(ModelFitAnalyzer.packedRateDescriptor(from: [
            "quantization": ["quant_method": "nf4", "block_size": 64, "double_quant": false] as [String: Any]
        ]))
        #expect(nf4Single.nominalBits == 4)
        #expect(abs(nf4Single.effectiveBitsPerWeight - 4.5) < 1e-9)
        #expect(abs(nf4Single.bytesPerWeight - 0.5625) < 1e-9)

        let nf4DQ = try #require(ModelFitAnalyzer.packedRateDescriptor(from: [
            "text_config": ["quantization_config": ["quant_method": "nf4", "block_size": 64, "double_quant": true, "nested_block_size": 256] as [String: Any]]
        ]))
        #expect(nf4DQ.nominalBits == 4)
        #expect(nf4DQ.bytesPerWeight < nf4Single.bytesPerWeight)

        let qtip = try #require(ModelFitAnalyzer.packedRateDescriptor(from: [
            "qtip_quantization": ["bpw": 2.5] as [String: Any]
        ]))
        #expect(qtip.nominalBits == 2)
        #expect(abs(qtip.bytesPerWeight - (2.5 / 8.0)) < 1e-9)

        let tfq6 = try #require(ModelFitAnalyzer.packedRateDescriptor(from: [
            "quantization": ["quant_method": "tfq6", "rate_x2": 6] as [String: Any]
        ]))
        #expect(tfq6.nominalBits == 3)
        #expect(abs(tfq6.bytesPerWeight - (Double(1024 * 6 + 2) / 16_384.0)) < 1e-9)

        let strata = try #require(ModelFitAnalyzer.packedRateDescriptor(from: [
            "quantization_config": ["quant_method": "strata-sk", "bpw": 3.0, "sk_code": "S3_K"] as [String: Any]
        ]))
        #expect(strata.nominalBits == 3)
        #expect(abs(strata.bytesPerWeight - (102.0 / 256.0)) < 1e-9)

        let fv51Built = Self.makeNeutrinoContainer(
            kind: .fv51Mac1,
            version: 1,
            tensors: [("L0.moe.gu_pay", "u8", [4, 32], Data(repeating: 1, count: 128))]
        )
        let fv51Header = try Neutrino2ContainerReader.parseHeader(
            prefix: fv51Built.prefix.span.bytes,
            headerJSON: fv51Built.headerJSON,
            fileSize: UInt64(fv51Built.fullData.count)
        )
        let fv51 = try #require(ModelFitAnalyzer.neutrino2RateDescriptor(header: fv51Header))
        #expect(fv51.format == "fv51")
        #expect(fv51.nominalBits == 2)
        #expect(abs(fv51.effectiveBitsPerWeight - 1.45) < 1e-9)
        #expect(abs(fv51.bytesPerWeight - (1.45 / 8.0)) < 1e-9)

        let estBytes = try #require(ModelFitAnalyzer.estimatedPackedWeightBytes(parameterBillions: 8.0, rate: fv51, overheadFraction: 0.0))
        #expect(estBytes.rawValue == Int64((8_000_000_000.0 * (1.45 / 8.0)).rounded()))
        let estMB = try #require(ModelFitAnalyzer.estimatedWeightMB(parametersBillions: 8.0, rate: nf4Single, overheadFraction: 0.15))
        #expect(estMB > 4_000.0 && estMB < 6_000.0)
        #expect(ModelFitAnalyzer.estimatedPackedWeightBytes(parameterBillions: .nan, rate: fv51) == nil)
        #expect(ModelFitAnalyzer.estimatedPackedWeightBytes(parameterBillions: -1.0, rate: fv51) == nil)
    }
}
