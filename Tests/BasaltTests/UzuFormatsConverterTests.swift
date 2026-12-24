import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Uzu and Lalamo Formats, D4S4 Lattice, QtipGaussian, Hybrid, InterleavedRows, OutputStack, and UnreadTensors Audit (#1464)", .serialized)
struct UzuFormatsConverterTests {
    @Test("QuantizationTarget parses d4s4 aliases, reports properties, and round-trips through CLI and AppCore")
    func d4s4TargetParsingAndSurfaces() throws {
        for raw in ["d4s4", "D4S4", "lattice:d4", "uzu:d4s4"] {
            let parsed = try QuantizationTarget.parse(raw)
            #expect(parsed == .d4s4)
            #expect(parsed.specString == "d4s4")
            #expect(parsed.suggestedTag == "D4S4")
            #expect(!parsed.supportsPVTune)
            #expect(!parsed.supportsQAT)
            #expect(abs(parsed.effectiveBitsPerWeight - 2.125) < 1e-6)
        }
        #expect(QuantizationTarget.standardCatalogSpecs.contains("d4s4"))
        #expect(!QuantizationRecipe.loftq.supports(target: .d4s4))
        #expect(QuantizationRecipe.rtn.supports(target: .d4s4))
        let draft = ConversionDraft(sourceId: "local/demo", sourceBytes: 1_000_000)
        var updated = draft
        updated.family = .d4s4
        #expect(updated.resolvedTarget == .d4s4)
        #expect(ConversionTargetFamily.d4s4.title == "D4S4 Lattice (2.1 bpw)")
        let cmd = try ConvertSubcommand.parse(["/tmp/src", "--to", "d4s4", "--out", "/tmp/dst"])
        #expect(cmd.to == "d4s4")
    }

    @Test("UzuWeightMatrixSpec round-trips all 11 upstream spec variants through JSON")
    func weightMatrixSpecJSONRoundTrip() throws {
        let cb = try UzuTrellisCodebook(scale: 0.25, offsets: [0.1, -0.2, 0.3, -0.4])
        let specs: [UzuWeightMatrixSpec] = [
            .fullPrecision(layout: .outputInput),
            .d4s4(layout: .inputOutput),
            .lattice(kind: "d4", layout: .inputOutput),
            .int(bits: 4, groupSize: 64, isSymmetric: false, layout: .outputInput),
            .mlx(bits: 4, groupSize: 64, layout: .inputOutput),
            .microfloat(bits: 4, groupSize: 32, scaleMode: .mxfp4, layout: .outputInput),
            .microfloat(bits: 4, groupSize: 16, scaleMode: .nvfp4, layout: .inputOutput),
            .qtipGaussian(vectorWidth: 4, transitionBits: 6, restartColumns: 64, codebook: cb, layout: .outputInput, tape: 2),
            .qtipGaussianExperts(vectorWidth: 2, transitionBits: [3, 4, 6], restartColumns: 0, codebook: cb, layout: .outputInput, tape: 2),
            .hybrid(quantizationSpec: .int(bits: 4, groupSize: 64, isSymmetric: true, layout: .outputInput), adapterSpec: nil, incoherenceSpec: .hadamard(blockSize: 32, processingMode: .inputOutput)),
            .hybrid(quantizationSpec: .qtipGaussian(vectorWidth: 2, transitionBits: 4, restartColumns: 0, codebook: cb, layout: .outputInput, tape: 2), adapterSpec: nil, incoherenceSpec: .kronecker(processingMode: .input)),
            .interleavedRows(quantizationSpec: .mlx(bits: 4, groupSize: 64, layout: .inputOutput), floatDType: .bfloat16),
            .outputStack(parts: [UzuOutputStackPart(rows: 32, spec: .fullPrecision(layout: .outputInput))], hasRowPositions: true),
        ]
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        for spec in specs {
            let encoded = try encoder.encode(spec)
            let decoded = try decoder.decode(UzuWeightMatrixSpec.self, from: encoded)
            #expect(decoded == spec)
        }
    }

    @Test("UzuCheckpointConfigDetector parses model_config.json and synthesizes HF config")
    func uzuLanguageModelConfigParsing() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "uzu-cfg-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let jsonText = """
        {
          "type": "LanguageModelConfig",
          "decoder_config": {
            "vocab_size": 512,
            "embedding_config": {"type": "UntiedEmbeddingConfig", "input_scale": 1.0},
            "transformer_config": {
              "model_dim": 128,
              "hidden_dim": 256,
              "layer_configs": [
                {
                  "prologue_configs": [],
                  "epilogue_configs": [],
                  "mixer": {
                    "pre_norm_config": {"epsilon": 0.00001, "upcast_mode": "only_normalization", "subtract_mean": false, "has_scale": true, "has_biases": false},
                    "body_config": {"type": "AttentionConfig", "num_heads": 4, "num_groups": 2, "head_dim": 32}
                  },
                  "mlp": {}
                }
              ]
            }
          },
          "generation_config": {"stop_token_ids": [2]}
        }
        """
        try Data(jsonText.utf8).write(to: root.appending(component: "model_config.json"))
        let cfg = try UzuCheckpointConfigDetector.parseLanguageModelConfig(at: root)
        #expect(cfg.decoderConfig.vocabSize == 512)
        #expect(cfg.decoderConfig.transformerConfig.modelDim == 128)
        #expect(!cfg.decoderConfig.embeddingConfig.isTied)
        let hf = UzuCheckpointConfigDetector.synthesizeHFConfig(from: cfg, dtypeName: "bfloat16")
        #expect(hf["vocab_size"] as? Int == 512)
        #expect(hf["hidden_size"] as? Int == 128)
        #expect(hf["num_attention_heads"] as? Int == 4)
        #expect(hf["num_key_value_heads"] as? Int == 2)
        #expect(hf["eos_token_id"] as? Int == 2)
    }

    @Test("D4S4MathCore quantizes and dequantizes rows accurately and D4S4Spec applies output Hadamard inverse")
    func d4s4QuantizeDequantizeAndImplicitHadamard() throws {
        let rows = 4
        let cols = 128
        let weights = (0 ..< (rows * cols)).map { Float(($0 % 17) - 8) * 0.125 }
        let q = try D4S4MathCore.quantizeRows(weights, rows: rows, columns: cols)
        #expect(q.codes.count == rows * (cols / 4))
        #expect(q.ladderIndices.count == rows * (cols / 128))
        #expect(q.ladder.count == D4S4Constants.ladderSize)
        #expect(q.table.count == D4S4Constants.codebookSize * D4S4Constants.valuesPerCode)
        let decoded = try D4S4MathCore.dequantizeRows(q)
        #expect(decoded.count == weights.count)
        let sqErr = zip(weights, decoded).map { ($0 - $1) * ($0 - $1) }.reduce(0, +) / Float(weights.count)
        let rmse = sqrt(sqErr)
        let maxErr = zip(weights, decoded).map { abs($0 - $1) }.max() ?? 0
        #expect(rmse < 0.25)
        #expect(maxErr <= 0.55)

        let signs = (0 ..< cols).map { Int32($0.isMultiple(of: 3) ? -1 : 1) }
        let ladderF16 = q.ladder.map(Float16.init)
        let arrays: [String: MLXArray] = [
            "emb.codes": MLXArray(q.codes, [rows, cols / 4]),
            "emb.row_scales": MLXArray(q.rowScales, [rows]),
            "emb.ladder_indices": MLXArray(q.ladderIndices, [rows, cols / 128]),
            "emb.ladder": MLXArray(ladderF16, [16]),
            "emb.table": MLXArray(q.table, [256, 4]),
            "emb.output_hadamard_factors": MLXArray(signs, [cols]),
        ]
        var consumed: Set<String> = []
        let req = UzuMatrixDecodeRequest(
            spec: .d4s4(layout: .inputOutput), prefix: "emb", dtype: .float32,
            preserveInputOutputForEmbedding: true)
        let out = try UzuCheckpointReader.decodeSpecMatrix(req, arrays: arrays, consumed: &consumed)
        eval(out)
        #expect(out.shape == [rows, cols])
        #expect(consumed.count == 6)
        let expected = FusedKroneckerRHT.blockHadamardInverse(MLXArray(decoded, [rows, cols]), signs: MLXArray(signs), blockSize: 32)
        eval(expected)
        let diff = max(abs(out - expected)).item(Float.self)
        #expect(diff < 1e-4)
    }
}

extension UzuFormatsConverterTests {
    @Test("QtipGaussianMathCore matches tape=2 reversed bit layout and QtipGaussianExpertsSpec decodes mixed-bit slab")
    func qtipGaussianTapeAndExperts() throws {
        let cases: [(vw: Int, tb: Int, rc: Int, expectedBytes: Int)] = [
            (2, 4, 0, 34),
            (2, 6, 0, 50),
            (2, 8, 0, 65),
            (4, 8, 0, 33),
            (4, 6, 64, 32),
            (4, 7, 64, 32),
            (4, 8, 128, 80),
        ]
        for item in cases {
            let cols = item.rc == 0 ? 128 : 2 * item.rc
            let layout = QtipTapeLayout(vectorWidth: item.vw, transitionBits: item.tb, restartColumns: item.rc)
            let rb = try QtipGaussianMathCore.codeRowBytes(layout, columns: cols)
            #expect(rb == item.expectedBytes)
            let steps = cols / item.vw
            let blockSteps = (item.rc == 0 ? cols : item.rc) / item.vw
            var states = [UInt16]()
            var state: UInt16 = 0x1234
            for idx in 0 ..< steps {
                if idx % blockSteps == 0 {
                    state = UInt16((0x1000 + idx * 17) & 0xFFFF)
                } else {
                    let sym = UInt16(idx % (1 << item.tb))
                    state = UInt16(((Int(state) << item.tb) | Int(sym)) & 0xFFFF)
                }
                states.append(state)
            }
            let packed = try QtipGaussianMathCore.packTapeRow(states: states, layout: layout, columns: cols)
            let extracted = QtipGaussianMathCore.extractStates(
                codes: packed, rows: 1, rowBytes: rb, columns: cols, layout: layout)
            #expect(extracted == states)
        }
        try verifyQtipExpertsSlabAndLAMQInterop()
    }

    private func verifyQtipExpertsSlabAndLAMQInterop() throws {
        let cols = 64
        let rows = 2
        let tbList = [3, 6]
        let cb = try UzuTrellisCodebook(scale: 0.125, offsets: [0.25, -0.5, 0.75, -1.0])
        var slab: [UInt8] = []
        var expectedExperts: [[Float]] = []
        let scalesHost: [Float] = [0.5, 1.0, 0.75, 1.25]
        for (e, tb) in tbList.enumerated() {
            let steps = cols / 2
            var expertFloats: [Float] = []
            for r in 0 ..< rows {
                let rowStates = (0 ..< steps).map { UInt16((e * 100 + r * 31 + $0 * 7) & 0xFFFF) }
                let layout = QtipTapeLayout(vectorWidth: 2, transitionBits: tb, restartColumns: 0)
                let rowBytes = try QtipGaussianMathCore.packTapeRow(states: rowStates, layout: layout, columns: cols)
                slab.append(contentsOf: rowBytes)
                let decoded = try QtipGaussianMathCore.dequantizeRows(
                    codes: rowBytes, rowScales: [scalesHost[e * rows + r]], rows: 1, columns: cols,
                    layout: layout, codebook: cb)
                expertFloats.append(contentsOf: decoded)
            }
            expectedExperts.append(expertFloats)
        }
        let arrays: [String: MLXArray] = [
            "moe.codes": MLXArray(slab, [slab.count]),
            "moe.scales": MLXArray(scalesHost, [2, rows]),
        ]
        var consumed: Set<String> = []
        let spec = UzuWeightMatrixSpec.qtipGaussianExperts(
            vectorWidth: 2, transitionBits: tbList, restartColumns: 0, codebook: cb, layout: .outputInput, tape: 2)
        let decoded = try UzuCheckpointReader.decodeSpecMatrix(
            UzuMatrixDecodeRequest(spec: spec, prefix: "moe", dtype: .float32), arrays: arrays, consumed: &consumed)
        eval(decoded)
        #expect(decoded.shape == [2, rows, cols])
        #expect(consumed == ["moe.codes", "moe.scales"])
        let flatExpected = MLXArray(expectedExperts.flatMap { $0 }, [2, rows, cols])
        #expect(max(abs(decoded - flatExpected)).item(Float.self) < 1e-5)

        let kLayout = QtipTapeLayout(vectorWidth: 2, transitionBits: 4, restartColumns: 0)
        let rb = try QtipGaussianMathCore.codeRowBytes(kLayout, columns: cols)
        let singleCodes = [UInt8](repeating: 0x5A, count: rows * rb)
        var singleConsumed: Set<String> = []
        let singleArrays: [String: MLXArray] = [
            "lin.codes": MLXArray(singleCodes, [rows, rb]),
            "lin.scales": MLXArray([Float(1.0), Float(0.5)], [rows]),
        ]
        let singleSpec = UzuWeightMatrixSpec.qtipGaussian(
            vectorWidth: 2, transitionBits: 4, restartColumns: 0, codebook: cb, layout: .outputInput, tape: 2)
        let trellis = try UzuCheckpointReader.toLAMQTrellisLinear(
            spec: singleSpec, prefix: "lin", arrays: singleArrays, consumed: &singleConsumed)
        #expect(trellis.shape == (rows, cols))
    }

    @Test("HybridSpec unprocesses Hadamard input/output/input_output and non-power-of-two Kronecker rotations")
    func hybridHadamardAndKroneckerDecode() throws {
        let outDim = 32
        let inDim = 64
        let raw = MLXArray((0 ..< (outDim * inDim)).map { Float($0 % 23) * 0.1 }, [outDim, inDim])
        let inSigns = MLXArray((0 ..< inDim).map { Int32($0.isMultiple(of: 2) ? 1 : -1) }, [inDim])
        let outSigns = MLXArray((0 ..< outDim).map { Int32($0.isMultiple(of: 3) ? -1 : 1) }, [outDim])
        let arrays: [String: MLXArray] = [
            "h.quantized.weights": raw,
            "h.incoherence_signs.input_signs": inSigns,
            "h.incoherence_signs.output_signs": outSigns,
        ]
        var consumed: Set<String> = []
        let hSpec = UzuWeightMatrixSpec.hybrid(
            quantizationSpec: .fullPrecision(layout: .outputInput),
            adapterSpec: nil,
            incoherenceSpec: .hadamard(blockSize: 32, processingMode: .inputOutput))
        let decoded = try UzuCheckpointReader.decodeSpecMatrix(
            UzuMatrixDecodeRequest(spec: hSpec, prefix: "h", dtype: .float32), arrays: arrays, consumed: &consumed)
        eval(decoded)
        let step1 = FusedKroneckerRHT.blockHadamardInverse(raw.swappedAxes(-1, -2), signs: outSigns, blockSize: 32).swappedAxes(-1, -2)
        let step2 = FusedKroneckerRHT.blockHadamardInverse(step1, signs: inSigns, blockSize: 32)
        eval(step2)
        #expect(max(abs(decoded - step2)).item(Float.self) < 1e-4)

        let kWidth = 8
        let kOrder = 3
        let kDim = kWidth * kOrder
        let kRows = 4
        let kRaw = MLXArray((0 ..< (kRows * kDim)).map { Float($0) * 0.05 }, [kRows, kDim])
        let kSigns = MLXArray((0 ..< kDim).map { Int32($0.isMultiple(of: 2) ? 1 : -1) }, [kDim])
        let qMat = MLXArray([Float(1), 0, 0, 0, 0, 1, 0, -1, 0], [kOrder, kOrder])
        let kArrays: [String: MLXArray] = [
            "k.quantized.weights": kRaw,
            "k.incoherence_signs.signs": kSigns,
            "k.incoherence_signs.orthogonal_factor": qMat,
        ]
        var kConsumed: Set<String> = []
        let kSpec = UzuWeightMatrixSpec.hybrid(
            quantizationSpec: .fullPrecision(layout: .outputInput),
            adapterSpec: nil,
            incoherenceSpec: .kronecker(processingMode: .input))
        let kDecoded = try UzuCheckpointReader.decodeSpecMatrix(
            UzuMatrixDecodeRequest(spec: kSpec, prefix: "k", dtype: .float32), arrays: kArrays, consumed: &kConsumed)
        eval(kDecoded)
        let h8 = sylvesterHadamard8() / Float(8.0).squareRoot()
        let kronHQ = kroneckerProduct(h8, qMat)
        let ref = matmul(kRaw, kronHQ) * kSigns.asType(.float32)
        eval(ref)
        #expect(max(abs(kDecoded - ref)).item(Float.self) < 1e-4)
    }
}

extension UzuFormatsConverterTests {
    @Test("InterleavedRowsSpec, OutputStackSpec, IntSpec, MLXSpec, and MicrofloatSpec decode accurately")
    func interleavedOutputStackAndPackedSpecs() throws {
        try verifyIntAndMLXGroupOutputLayouts()
        try verifyMicrofloatDecode()
        try verifyInterleavedRowsDecode()
        try verifyOutputStackAndPermutation()
    }

    private func verifyIntAndMLXGroupOutputLayouts() throws {
        let outDim = 5
        let inDim = 64
        let paddedOut = 8
        let wBytes = (0 ..< (outDim * (inDim / 2))).map { UInt8(($0 * 3 + 1) & 0xFF) }
        let scales = MLXArray((0 ..< paddedOut).map { Float16(0.25 + Float($0) * 0.05) }, [1, paddedOut])
        let zpPacked = [UInt8](repeating: 0x35, count: paddedOut / 2)
        let intArrays: [String: MLXArray] = [
            "w.weights": MLXArray(wBytes, [outDim, inDim / 2]),
            "w.scales": scales,
            "w.zero_points": MLXArray(zpPacked, [1, paddedOut / 2]),
        ]
        var consumed: Set<String> = []
        let intSpec = UzuWeightMatrixSpec.int(bits: 4, groupSize: 64, isSymmetric: false, layout: .outputInput)
        let intOut = try UzuCheckpointReader.decodeSpecMatrix(
            UzuMatrixDecodeRequest(spec: intSpec, prefix: "w", dtype: .float32), arrays: intArrays, consumed: &consumed)
        eval(intOut)
        #expect(intOut.shape == [outDim, inDim])
        let expectedFirst = (Float(wBytes[0] & 0x0F) - Float(0x05)) * 0.25
        #expect(abs(intOut[0, 0].item(Float.self) - expectedFirst) < 1e-3)

        let biases = MLXArray((0 ..< paddedOut).map { Float16(-0.5 + Float($0) * 0.1) }, [1, paddedOut])
        let mlxArrays: [String: MLXArray] = [
            "m.weights": MLXArray(wBytes, [outDim, inDim / 2]),
            "m.scales": scales,
            "m.biases": biases,
        ]
        var mConsumed: Set<String> = []
        let mlxOut = try UzuCheckpointReader.decodeSpecMatrix(
            UzuMatrixDecodeRequest(spec: .mlx(bits: 4, groupSize: 64, layout: .outputInput), prefix: "m", dtype: .float32),
            arrays: mlxArrays, consumed: &mConsumed)
        eval(mlxOut)
        let expectedMLX = Float(wBytes[0] & 0x0F) * 0.25 - 0.5
        #expect(abs(mlxOut[0, 0].item(Float.self) - expectedMLX) < 1e-3)
    }

    private func verifyMicrofloatDecode() throws {
        let rows = 2
        let cols = 32
        let packed = [UInt8](repeating: 0x21, count: rows * (cols / 2))
        let scalesMX = [UInt8](repeating: 127, count: rows)
        let mxArrays: [String: MLXArray] = [
            "mx.weights": MLXArray(packed, [rows, cols / 2]),
            "mx.scales": MLXArray(scalesMX, [rows, 1]),
        ]
        var consumed: Set<String> = []
        let mxOut = try UzuCheckpointReader.decodeSpecMatrix(
            UzuMatrixDecodeRequest(
                spec: .microfloat(bits: 4, groupSize: 32, scaleMode: .mxfp4, layout: .outputInput),
                prefix: "mx", dtype: .float32),
            arrays: mxArrays, consumed: &consumed)
        eval(mxOut)
        #expect(abs(mxOut[0, 0].item(Float.self) - 0.5) < 1e-5)
        #expect(abs(mxOut[0, 1].item(Float.self) - 1.0) < 1e-5)
    }

    private func verifyInterleavedRowsDecode() throws {
        let rows = 3
        let cols = 64
        let weights = MLXArray((0 ..< (rows * (cols / 2))).map { UInt8($0 & 0xFF) }, [rows, cols / 2])
        let scales = MLXArray((0 ..< rows).map { Float16(0.5 + Float($0) * 0.25) }, [rows, 1])
        let biases = MLXArray((0 ..< rows).map { Float16(-0.1 * Float($0)) }, [rows, 1])
        let records = concatenated([
            weights,
            contiguous(scales).view(dtype: .uint8).reshaped([rows, 2]),
            contiguous(biases).view(dtype: .uint8).reshaped([rows, 2]),
        ], axis: -1)
        eval(records)
        var c1: Set<String> = []
        let irReq = UzuMatrixDecodeRequest(
            spec: .interleavedRows(quantizationSpec: .mlx(bits: 4, groupSize: 64, layout: .inputOutput), floatDType: .float16),
            prefix: "ir", expectedCols: cols, dtype: .float32, preserveInputOutputForEmbedding: true)
        let interleaved = try UzuCheckpointReader.decodeSpecMatrix(irReq, arrays: ["ir.records": records], consumed: &c1)
        var c2: Set<String> = []
        let sepReq = UzuMatrixDecodeRequest(
            spec: .mlx(bits: 4, groupSize: 64, layout: .inputOutput),
            prefix: "sep", dtype: .float32, preserveInputOutputForEmbedding: true)
        let separate = try UzuCheckpointReader.decodeSpecMatrix(
            sepReq, arrays: ["sep.weights": weights, "sep.scales": scales, "sep.biases": biases], consumed: &c2)
        eval(interleaved, separate)
        #expect(max(abs(interleaved - separate)).item(Float.self) < 1e-5)
    }

    private func verifyOutputStackAndPermutation() throws {
        let w0 = MLXArray([Float](repeating: 1.0, count: 2 * 4), [2, 4])
        let w1 = MLXArray([Float](repeating: 2.0, count: 2 * 4), [2, 4])
        let perm = MLXArray([UInt32(2), 0, 3, 1], [4])
        let arrays: [String: MLXArray] = [
            "st.parts.0.weights": w0,
            "st.parts.1.weights": w1,
            "st.row_positions": perm,
        ]
        var consumed: Set<String> = []
        let spec = UzuWeightMatrixSpec.outputStack(parts: [
            UzuOutputStackPart(rows: 2, spec: .fullPrecision(layout: .outputInput)),
            UzuOutputStackPart(rows: 2, spec: .fullPrecision(layout: .outputInput)),
        ], hasRowPositions: true)
        let out = try UzuCheckpointReader.decodeSpecMatrix(
            UzuMatrixDecodeRequest(spec: spec, prefix: "st", dtype: .float32), arrays: arrays, consumed: &consumed)
        eval(out)
        #expect(abs(out[0, 0].item(Float.self) - 2.0) < 1e-5)
        #expect(abs(out[1, 0].item(Float.self) - 1.0) < 1e-5)
        #expect(abs(out[2, 0].item(Float.self) - 2.0) < 1e-5)
        #expect(abs(out[3, 0].item(Float.self) - 1.0) < 1e-5)
        var badConsumed: Set<String> = []
        #expect(throws: BasaltError.self) {
            _ = try UzuCheckpointReader.decodeSpecMatrix(
                UzuMatrixDecodeRequest(spec: spec, prefix: "st", dtype: .float32),
                arrays: ["st.parts.0.weights": w0, "st.parts.1.weights": w1, "st.row_positions": MLXArray([UInt32(0), 0, 1, 2], [4])],
                consumed: &badConsumed)
        }
    }
}

extension UzuFormatsConverterTests {
    @Test("UniversalModelConverter supports TinyModel any-to-any conversion through d4s4 and back to dense and affine")
    func anyToAnyD4S4RoundTrip() async throws {
        let rootDir = FileManager.default.temporaryDirectory.appending(path: "uconv-d4s4-\(UUID().uuidString)")
        let denseSrc = rootDir.appending(component: "dense-src")
        let d4Dir = rootDir.appending(component: "d4s4-mid")
        let denseBackDir = rootDir.appending(component: "dense-back")
        let affineDir = rootDir.appending(component: "affine-final")
        try FileManager.default.createDirectory(at: denseSrc, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: rootDir) }

        let model = try TinyModel.make(.qwen3Small)
        let flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: flat, url: denseSrc.appending(component: "model.safetensors"))
        var cfg = try #require(try JSONSerialization.jsonObject(with: Data(TinyModel.Family.qwen3Small.config.utf8)) as? [String: Any])
        cfg["model_type"] = "qwen3"
        try JSONSerialization.data(withJSONObject: cfg).write(to: denseSrc.appending(component: "config.json"))

        let req1 = ModelConversionRequest(source: denseSrc.path, outputId: "local/d4s4", target: .d4s4, stream: false)
        let res1 = try await UniversalModelConverter.convertToDirectory(request: req1, sourceURL: denseSrc, outputURL: d4Dir) { _ in }
        #expect(res1.shards >= 1 && res1.bytesAfter > 0)
        let detD4 = try UniversalSourceReader.detect(at: d4Dir)
        #expect(detD4.format == "d4s4" && detD4.requiresCanonicalDecode)

        let req2 = ModelConversionRequest(source: d4Dir.path, outputId: "local/bf16", target: .denseBF16, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: req2, sourceURL: d4Dir, outputURL: denseBackDir) { _ in }
        let detDense = try UniversalSourceReader.detect(at: denseBackDir)
        #expect(detDense.format == "dense:bf16" && !detDense.requiresCanonicalDecode)

        let req3 = ModelConversionRequest(source: d4Dir.path, outputId: "local/affine", target: .affine(bits: 4, groupSize: 32), stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: req3, sourceURL: d4Dir, outputURL: affineDir) { _ in }
        let detAffine = try UniversalSourceReader.detect(at: affineDir)
        #expect(detAffine.format == "affine:4:32")

        let inspectorReport = await ModelInspector().inspect(modelIdOrPath: d4Dir.path)
        #expect(inspectorReport.detectedBitWidth == 2 && inspectorReport.quantizationMode == "d4s4")
        #expect(!QuantizationRecipe.sinq.supports(target: .d4s4))
        #expect(QuantizationRecipe.rtn.supports(target: .d4s4))
        #expect(throws: BasaltError.self) {
            _ = try D4S4MathCore.quantizeRows([Float](repeating: .nan, count: 16), rows: 1, columns: 16)
        }

        let affineToD4Dir = rootDir.appending(component: "affine-to-d4s4")
        let req4 = ModelConversionRequest(source: affineDir.path, outputId: "local/aff-d4s4", target: .d4s4, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: req4, sourceURL: affineDir, outputURL: affineToD4Dir) { _ in }
        #expect(try UniversalSourceReader.detect(at: affineToD4Dir).format == "d4s4")
    }

    @Test("UzuUnreadTensorsAudit refuses unread and missing tensors via BasaltEnvironment strictUnreadCheck toggle")
    func unreadTensorsAuditAndStrictToggle() async throws {
        let strictEnv = BasaltEnvironment(["BASALT_STRICT_UNREAD_CHECK": "1"])
        let relaxedEnv = BasaltEnvironment(["BASALT_STRICT_UNREAD_CHECK": "0"])
        #expect(strictEnv.strictUnreadCheck)
        #expect(!relaxedEnv.strictUnreadCheck)
        #expect(throws: BasaltError.self) {
            _ = try UzuUnreadTensorsAudit.verify(
                availableKeys: ["a.weight", "stray.unused"],
                consumedKeys: ["a.weight"],
                environment: strictEnv)
        }
        let relaxedReport = try UzuUnreadTensorsAudit.verify(
            availableKeys: ["a.weight", "stray.unused"],
            consumedKeys: ["a.weight"],
            environment: relaxedEnv)
        #expect(relaxedReport.unreadKeys == ["stray.unused"])
        #expect(!relaxedReport.isClean)
        #expect(throws: BasaltError.self) {
            _ = try UzuUnreadTensorsAudit.verify(
                availableKeys: ["a.weight"],
                consumedKeys: ["a.weight"],
                expectedKeys: ["a.weight", "missing.scales"],
                environment: relaxedEnv)
        }

        let root = FileManager.default.temporaryDirectory.appending(path: "uzu-unread-\(UUID().uuidString)")
        let outStrict = root.appending(component: "out-strict")
        let outRelaxed = root.appending(component: "out-relaxed")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let spec = UzuWeightMatrixSpec.fullPrecision(layout: .outputInput)
        let specData = try JSONEncoder().encode(spec)
        let specStr = try #require(String(data: specData, encoding: .utf8))
        try save(
            arrays: [
                "lin.weights": MLXArray([Float](repeating: 1, count: 8), [2, 4]),
                "stray.orphan_blob": MLXArray([Float](repeating: 0, count: 4), [2, 2]),
            ],
            metadata: ["lin.spec": specStr],
            url: root.appending(component: "model.safetensors"))
        try Data(#"{"model_type":"llama","vocab_size":32,"hidden_size":4}"#.utf8)
            .write(to: root.appending(component: "config.json"))

        await #expect(throws: BasaltError.self) {
            _ = try await UzuCheckpointReader.exportCanonicalDense(
                from: root, to: outStrict, dtype: .bfloat16, environment: strictEnv)
        }
        let summary = try await UzuCheckpointReader.exportCanonicalDense(
            from: root, to: outRelaxed, dtype: .bfloat16, environment: relaxedEnv)
        #expect(summary.outputTensors == 1)
    }

    @Test("UzuCheckpointConfigDetector.containedFileURL allows Hub blobs and rejects escaping symlinks")
    func containedFileURLHubBlobsAndEscape() throws {
        let fm = FileManager.default
        let base = fm.temporaryDirectory.appending(component: "uzu-hub-\(UUID().uuidString)")
        let repo = base.appending(component: "models--org--demo")
        let blobs = repo.appending(component: "blobs")
        let snap = repo.appending(component: "snapshots").appending(component: "rev1")
        let outside = base.appending(component: "outside.safetensors")
        defer { try? fm.removeItem(at: base) }
        try fm.createDirectory(at: blobs, withIntermediateDirectories: true)
        try fm.createDirectory(at: snap, withIntermediateDirectories: true)
        let blob = blobs.appending(component: "deadbeef")
        try Data("ok".utf8).write(to: blob)
        try Data("no".utf8).write(to: outside)
        let hubLink = snap.appending(component: "model.safetensors")
        let escLink = snap.appending(component: "escape.safetensors")
        try fm.createSymbolicLink(atPath: hubLink.path, withDestinationPath: "../../blobs/deadbeef")
        try fm.createSymbolicLink(atPath: escLink.path, withDestinationPath: outside.path)
        let resolved = UzuCheckpointConfigDetector.containedFileURL(hubLink, inside: snap)
        #expect(resolved?.path == HubPathContainment.canonicalPath(blob.path))
        #expect(UzuCheckpointConfigDetector.containedFileURL(escLink, inside: snap) == nil)
    }

    private func sylvesterHadamard8() -> MLXArray {
        var h = MLXArray([Float(1)], [1, 1])
        for _ in 0 ..< 3 {
            let top = concatenated([h, h], axis: 1)
            let bot = concatenated([h, -h], axis: 1)
            h = concatenated([top, bot], axis: 0)
        }
        return h
    }

    private func kroneckerProduct(_ a: MLXArray, _ b: MLXArray) -> MLXArray {
        let (ar, ac) = (a.dim(0), a.dim(1))
        let (br, bc) = (b.dim(0), b.dim(1))
        let prod = a.reshaped(ar, 1, ac, 1) * b.reshaped(1, br, 1, bc)
        return prod.reshaped(ar * br, ac * bc)
    }
}
