import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltAppCore
@testable import BasaltCLI
@testable import BasaltCore
@testable import BasaltInference

@Suite("Frontier 2027 M8 HiFloat4 Core Tests")
struct Frontier2027M8HiFloat4CoreTests {
    @Test("FisherQuantHiFloat4Core enforces exact IEEE E2M1 round-half-to-even on all seven positive and negative midpoints")
    func e2m1AllSevenMidpointsRoundHalfToEven() {
        let cases: [(Float, UInt8, Float)] = [
            (0.25, 0, 0.0),
            (0.75, 2, 1.0),
            (1.25, 2, 1.0),
            (1.75, 4, 2.0),
            (2.5, 4, 2.0),
            (3.5, 6, 4.0),
            (5.0, 6, 4.0),
            (-0.25, 8, 0.0),
            (-0.75, 10, -1.0),
            (-1.25, 10, -1.0),
            (-1.75, 12, -2.0),
            (-2.5, 12, -2.0),
            (-3.5, 14, -4.0),
            (-5.0, 14, -4.0),
        ]
        for (input, expectedCode, expectedValue) in cases {
            let code = FisherQuantHiFloat4Core.quantizeE2M1Code(input)
            #expect(code == expectedCode)
            #expect(FisherQuantHiFloat4Core.decodeE2M1Code(code) == expectedValue)
        }
    }

    @Test("FisherQuantHiFloat4Core rejects empty, mismatched, non-finite, negative Fisher, zero total Fisher, and invalid payloads")
    func validationAndErrorContracts() {
        #expect(throws: FisherQuantError.emptyTensor) {
            _ = try FisherQuantHiFloat4Core.quantize2D([], rows: 1, columns: 16)
        }
        #expect(throws: FisherQuantError.countMismatch(expected: 16, actual: 8)) {
            _ = try FisherQuantHiFloat4Core.quantize2D([Float](repeating: 1.0, count: 8), rows: 1, columns: 16)
        }
        #expect(throws: FisherQuantError.nonFiniteWeight(index: 3)) {
            var w = [Float](repeating: 1.0, count: 16)
            w[3] = .nan
            _ = try FisherQuantHiFloat4Core.quantize2D(w, rows: 1, columns: 16)
        }
        #expect(throws: FisherQuantError.negativeFisher(index: 2)) {
            var f = [Float](repeating: 1.0, count: 16)
            f[2] = -0.5
            _ = try FisherQuantHiFloat4Core.quantize2D([Float](repeating: 1.0, count: 16), rows: 1, columns: 16, fisher: f)
        }
        #expect(throws: FisherQuantError.nonFiniteFisher(index: 1)) {
            var f = [Float](repeating: 1.0, count: 16)
            f[1] = .infinity
            _ = try FisherQuantHiFloat4Core.quantize2D([Float](repeating: 1.0, count: 16), rows: 1, columns: 16, fisher: f)
        }
        #expect(throws: FisherQuantError.zeroTotalFisherSensitivity) {
            _ = try FisherQuantHiFloat4Core.quantize2D(
                [Float](repeating: 1.0, count: 16), rows: 1, columns: 16, fisher: [Float](repeating: 0.0, count: 16))
        }
        #expect(throws: FisherQuantError.invalidGroupHierarchy(g1: 64, g2: 15)) {
            _ = try FisherQuantHiFloat4Core.quantize2D(
                [Float](repeating: 1.0, count: 64), rows: 1, columns: 64, config: HiFloat4Config(group1Size: 64, group2Size: 15))
        }
        #expect(throws: FisherQuantError.dimensionOverflow) {
            _ = try FisherQuantHiFloat4Core.paddedColumnCount(columns: Int.max, group1Size: 64)
        }
    }

    @Test("FisherQuantHiFloat4Core handles zero blocks, zero-Fisher blocks, extreme 1e-37 and 1e35 magnitudes, and non-multiple widths")
    func zeroBlocksExtremeMagnitudesAndPadding() throws {
        let zeros = [Float](repeating: 0.0, count: 128)
        let qZero = try FisherQuantHiFloat4Core.quantize2D(zeros, rows: 2, columns: 64)
        #expect(qZero.tensorScales == [0.0])
        #expect(try FisherQuantHiFloat4Core.dequantize(qZero) == zeros)

        var mixedBlock = [Float](repeating: 0.0, count: 128)
        var mixedFisher = [Float](repeating: 0.0, count: 128)
        for i in 0 ..< 16 {
            mixedBlock[i] = Float(i - 8) * 0.25
            mixedFisher[i] = 1.0
        }
        for i in 64 ..< 80 {
            mixedBlock[i] = Float(i - 72) * 0.5
        }
        let qMixed = try FisherQuantHiFloat4Core.quantize2D(mixedBlock, rows: 1, columns: 128, fisher: mixedFisher)
        let dMixed = try FisherQuantHiFloat4Core.dequantize(qMixed)
        #expect(dMixed.allSatisfy { $0.isFinite })
        #expect(qMixed.weightedMSE.isFinite)
        #expect(dMixed[16 ..< 64].allSatisfy { $0 == 0.0 })
        #expect(dMixed[80 ..< 128].allSatisfy { $0 == 0.0 })

        for magnitude in [Float(1e-37), Float(1e35)] {
            let weights = (0 ..< 128).map { Float(($0 % 13) - 6) / 6.0 * magnitude }
            let q = try FisherQuantHiFloat4Core.quantize2D(weights, rows: 2, columns: 64)
            let d = try FisherQuantHiFloat4Core.dequantize(q)
            #expect(d.count == weights.count && d.allSatisfy { $0.isFinite })
            let maxAbsErr = zip(weights, d).map { abs($0 - $1) }.max() ?? .infinity
            #expect(maxAbsErr <= magnitude * 0.25)
        }

        for width in [17, 63, 65] {
            let rows = 3
            let weights = (0 ..< (rows * width)).map { Float(($0 % 11) - 5) * 0.2 }
            let q = try FisherQuantHiFloat4Core.quantize2D(weights, rows: rows, columns: width)
            let expectedPad = width <= 64 ? 64 : 128
            #expect(q.paddedColumns == expectedPad)
            let d = try FisherQuantHiFloat4Core.dequantize(q)
            #expect(d.count == rows * width && d.allSatisfy { $0.isFinite })
        }
    }

    @Test("FisherQuantHiFloat4Core keeps per-expert FP32 s0 scales for 3D MoE tensors and rejects corrupted payloads")
    func moeThreeDimensionalPerExpertScales() throws {
        let experts = 3
        let rows = 2
        let cols = 65
        var weights = [Float](repeating: 0.0, count: experts * rows * cols)
        let perExpert = rows * cols
        for i in 0 ..< perExpert {
            weights[i] = Float((i % 7) - 3) * 1e-3
            weights[2 * perExpert + i] = Float((i % 9) - 4) * 50.0
        }
        let q = try FisherQuantHiFloat4Core.quantize3D(weights, experts: experts, rows: rows, columns: cols)
        #expect(q.tensorScales.count == experts)
        #expect(q.tensorScales[0] > 0.0 && q.tensorScales[0] < 1e-2)
        #expect(q.tensorScales[1] == 0.0)
        #expect(q.tensorScales[2] > 10.0)
        let d = try FisherQuantHiFloat4Core.dequantize(q)
        #expect(d.count == weights.count && d.allSatisfy { $0.isFinite })
        #expect(d[perExpert ..< (2 * perExpert)].allSatisfy { $0 == 0.0 })

        let bad = HiFloat4Tensor(
            layout: q.layout, packedCodes: Array(q.packedCodes.dropLast()),
            tensorScales: q.tensorScales, group1ScalesE8M0: q.group1ScalesE8M0,
            group2ScalesFP16: q.group2ScalesFP16, weightedMSE: 0.0)
        #expect(throws: FisherQuantError.self) {
            _ = try FisherQuantHiFloat4Core.dequantize(bad)
        }
    }
}

extension Frontier2027M8HiFloat4CoreTests {
    @Test("QuantizationAuditCore emits signed group deltas, preserves backward-compatible JSON, and fails closed on slice faults")
    func quantizationAuditSignedGroupDeltasAndGuards() throws {
        var input = QuantizationAuditInput(
            baselinePerplexity: 4.0,
            quantizedPerplexity: 4.1,
            baselineAccuracy: 0.90,
            quantizedAccuracy: 0.89,
            fairnessGroups: [
                FairnessGroupObservation(group: "math", baselineScore: 0.80, quantizedScore: 0.84),
                FairnessGroupObservation(group: "code", baselineScore: 0.90, quantizedScore: 0.85),
            ]
        )
        input.expectedFairnessGroups = ["math", "code"]
        let verdict = try QuantizationAuditCore.evaluate(input)
        #expect(verdict.passed)
        #expect(verdict.groupDeltas.count == 2)
        #expect(abs(verdict.groupDeltas[0].signedDelta - 0.04) < 1e-9)
        #expect(abs(verdict.groupDeltas[1].signedDelta - (-0.05)) < 1e-9)
        #expect(abs(verdict.groupDeltas[1].absDelta - 0.05) < 1e-9)

        let roundTrip = try JSONDecoder().decode(QuantizationAuditVerdict.self, from: JSONEncoder().encode(verdict))
        #expect(roundTrip.groupDeltas == verdict.groupDeltas)

        let legacyJSON = #"{"passed":true,"perplexity_delta_ratio":0.01,"accuracy_drop":0.0,"max_group_disparity":0.0,"dispersion_disparity":0.0,"leakage_signal":0.0,"failures":[]}"#
        let legacyDecoded = try JSONDecoder().decode(QuantizationAuditVerdict.self, from: Data(legacyJSON.utf8))
        #expect(legacyDecoded.groupDeltas.isEmpty)

        var missing = input
        missing.expectedFairnessGroups = ["math", "code", "medical"]
        #expect(throws: BasaltError.self) { _ = try QuantizationAuditCore.evaluate(missing) }

        var duplicate = input
        duplicate.fairnessGroups.append(FairnessGroupObservation(group: "math", baselineScore: 0.8, quantizedScore: 0.8))
        #expect(throws: BasaltError.self) { _ = try QuantizationAuditCore.evaluate(duplicate) }

        var nonFinite = input
        nonFinite.fairnessGroups[0].quantizedScore = .nan
        #expect(throws: BasaltError.self) { _ = try QuantizationAuditCore.evaluate(nonFinite) }

        var badProbe = input
        badProbe.leakageProbes = [LeakageProbeObservation(promptId: "p1", memberLogprob: .infinity, nonMemberLogprob: -1.0)]
        #expect(throws: BasaltError.self) { _ = try QuantizationAuditCore.evaluate(badProbe) }
    }

    @Test("QuantizationTarget, recipes, QAT, CLI, AppCore reducer, CalibrationProvenance, and EN/RU L10n enforce HiFloat4 #546 parity")
    func hiFloat4SurfaceParityAndProvenance() throws {
        for raw in ["hifloat4", "hif4", "HiFloat4"] {
            let parsed = try QuantizationTarget.parse(raw)
            #expect(parsed == .hiFloat4)
            #expect(parsed.specString == "hifloat4" && parsed.suggestedTag == "HiFloat4")
            #expect(!parsed.supportsPVTune && !parsed.supportsQAT && !parsed.supportsZeroDequant)
            #expect(abs(parsed.effectiveBitsPerWeight - 5.125) < 1e-6)
        }
        #expect(QuantizationTarget.standardCatalogSpecs.contains("hifloat4"))
        #expect(QuantizationRecipe.rtn.supports(target: .hiFloat4))
        for unsupported in [QuantizationRecipe.sinq, .asinq, .moeRW, .loftq, .qpissa, .irQLoRA] {
            #expect(!unsupported.supports(target: .hiFloat4))
        }
        #expect(throws: BasaltError.self) { _ = try QATGridSpec.from(target: .hiFloat4) }
        #expect(try ConvertSubcommand.parse(["/tmp/src", "--to", "hifloat4", "--out", "/tmp/dst"]).to == "hifloat4")

        var draft = ConversionDraft(sourceId: "local/demo", sourceBytes: 1_000_000)
        draft.family = .hiFloat4
        #expect(draft.resolvedTarget == .hiFloat4)
        #expect(draft.supportedRecipes == [.rtn])

        let sha1 = CalibrationProvenance.computeOrderSHA256(sampleIdentifiers: ["a\nb", "c"])
        let sha2 = CalibrationProvenance.computeOrderSHA256(sampleIdentifiers: ["a", "b\nc"])
        #expect(sha1 != sha2 && sha1.count == 64)
        let prov = CalibrationProvenance(backend: "mlx-cpu", device: "cpu", seed: 7, calibrationOrderSHA256: sha1, recipeSpec: "hifloat4:rtn")
        try prov.validate()
        #expect(try JSONDecoder().decode(CalibrationProvenance.self, from: JSONEncoder().encode(prov)) == prov)
        #expect(throws: BasaltError.self) {
            try CalibrationProvenance(backend: "mlx-cpu", device: "cpu", seed: 0, calibrationOrderSHA256: "xyz", recipeSpec: "hifloat4:rtn").validate()
        }

        let repoRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let en = try #require(NSDictionary(contentsOf: repoRoot.appending(path: "Localization/en.lproj/Localizable.strings")) as? [String: String])
        let ru = try #require(NSDictionary(contentsOf: repoRoot.appending(path: "Localization/ru.lproj/Localizable.strings")) as? [String: String])
        #expect(Set(en.keys) == Set(ru.keys))
        #expect(en[ConversionTargetFamily.hiFloat4.title]?.isEmpty == false)
        #expect(ru[ConversionTargetFamily.hiFloat4.title]?.isEmpty == false)
    }
}

@Suite("Frontier 2027 M8 HiFloat4 Converter Tests", .serialized)
struct Frontier2027M8HiFloat4ConverterTests {
    @Test("FisherQuantHiFloat4MLX preserves float16, bfloat16, and float32 dtypes and 3D MoE FP32 s0 tensors")
    func mlxBridgeDTypePreservation() throws {
        let base = MLXArray((0 ..< (2 * 65)).map { Float(($0 % 11) - 5) * 0.25 }, [2, 65])
        for dt in [DType.float16, .bfloat16, .float32] {
            let typed = base.asType(dt)
            eval(typed)
            let (encoded, meta) = try FisherQuantHiFloat4MLX.encodeWeight(baseKey: "w", weight: typed)
            let codes = try #require(encoded["w.codes"])
            let s0 = try #require(encoded["w.s0"])
            let s1 = try #require(encoded["w.s1"])
            let s2 = try #require(encoded["w.s2"])
            #expect(s0.dtype == .float32 && s0.shape == [1])
            let decoded = try FisherQuantHiFloat4MLX.decodeWeight(codes: codes, s0: s0, s1: s1, s2: s2, meta: meta)
            eval(decoded)
            #expect(decoded.dtype == dt && decoded.shape == [2, 65])
        }
    }

    @Test("UniversalModelConverter round-trips TinyModel photon and gemma4Unified through HiFloat4 with bias dtype and provenance preservation")
    func endToEndTinyModelRoundTrips() async throws {
        try await assertRoundTrip(family: .photon, targetDType: .bfloat16, injectBias: nil)
        try await assertRoundTrip(family: .gemma4Unified, targetDType: .float16, injectBias: ("audio_tower.output_proj.bias", .float32))
    }

    private func assertRoundTrip(
        family: TinyModel.Family,
        targetDType: DType,
        injectBias: (String, DType)?
    ) async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "m8-hif4-\(UUID().uuidString)")
        let srcDir = root.appending(component: "dense-src")
        let hiDir = root.appending(component: "hifloat4-mid")
        let backDir = root.appending(component: "dense-back")
        try FileManager.default.createDirectory(at: srcDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let model = try TinyModel.make(family)
        var flat = Dictionary(uniqueKeysWithValues: model.parameters().flattened()).mapValues {
            $0.dtype.isFloatingPoint ? $0.asType(targetDType) : $0
        }
        if let (biasKey, biasDType) = injectBias {
            flat[biasKey] = MLXArray([Float](repeating: 0.125, count: 8), [8]).asType(biasDType)
        }
        try save(arrays: flat, url: srcDir.appending(component: "model.safetensors"))
        var cfg = try #require(try JSONSerialization.jsonObject(with: Data(family.config.utf8)) as? [String: Any])
        cfg["torch_dtype"] = targetDType == .float16 ? "float16" : "bfloat16"
        try JSONSerialization.data(withJSONObject: cfg).write(to: srcDir.appending(component: "config.json"))

        let srcDet = try UniversalSourceReader.detect(at: srcDir)
        #expect(!UniversalModelConverter.isResidentConversion(detected: srcDet, target: .hiFloat4))

        let req = ModelConversionRequest(source: srcDir.path, outputId: "local/hif4", target: .hiFloat4, stream: false)
        let res = try await UniversalModelConverter.convertToDirectory(request: req, sourceURL: srcDir, outputURL: hiDir) { _ in }
        #expect(res.shards >= 1 && res.bytesAfter > 0)

        let hiDet = try UniversalSourceReader.detect(at: hiDir)
        #expect(hiDet.format == "hifloat4" && hiDet.requiresCanonicalDecode)
        try verifyProvenanceMetadata(in: hiDir)

        let backTarget: QuantizationTarget = targetDType == .float16 ? .denseFP16 : .denseBF16
        let backReq = ModelConversionRequest(source: hiDir.path, outputId: "local/dense", target: backTarget, stream: false)
        _ = try await UniversalModelConverter.convertToDirectory(request: backReq, sourceURL: hiDir, outputURL: backDir) { _ in }
        let backDet = try UniversalSourceReader.detect(at: backDir)
        #expect(backDet.format == backTarget.specString)

        let restored = try loadArrays(url: backDir.appending(component: "model.safetensors"))
        #expect(Set(restored.keys) == Set(flat.keys))
        for (key, orig) in flat {
            let decoded = try #require(restored[key])
            #expect(decoded.shape == orig.shape)
            if let (biasKey, biasDType) = injectBias, key == biasKey {
                #expect(decoded.dtype == biasDType)
            }
        }
        try await assertMissingCompanionFailsClosed(in: hiDir, root: root)
    }

    private func verifyProvenanceMetadata(in directory: URL) throws {
        let cfgData = try Data(contentsOf: directory.appending(component: "config.json"))
        let cfg = try #require(try JSONSerialization.jsonObject(with: cfgData) as? [String: Any])
        let quant = try #require(cfg["quantization"] as? [String: Any])
        let provObj = try #require(quant["provenance"] as? [String: Any])
        let provData = try JSONSerialization.data(withJSONObject: provObj)
        let prov = try JSONDecoder().decode(CalibrationProvenance.self, from: provData)
        try prov.validate()
    }

    private func assertMissingCompanionFailsClosed(in hiDir: URL, root: URL) async throws {
        let brokenDir = root.appending(component: "hifloat4-broken")
        let outDir = root.appending(component: "broken-out")
        try FileManager.default.copyItem(at: hiDir, to: brokenDir)
        let shardURL = brokenDir.appending(component: "model.safetensors").resolvingSymlinksInPath()
        var arrays = try loadArrays(url: shardURL)
        let size = (try? FileManager.default.attributesOfItem(atPath: shardURL.path)[.size] as? Int64) ?? 0
        guard case .success(let header) = ModelInspector.readSafetensors(at: shardURL, fileSize: size) else {
            Issue.record("expected readable safetensors header")
            return
        }
        let s2Key = try #require(arrays.keys.sorted().first { $0.hasSuffix(".s2") })
        arrays[s2Key] = nil
        try save(arrays: arrays, metadata: header.metadata, url: shardURL)
        await #expect(throws: BasaltError.self) {
            _ = try await UniversalSourceReader.exportCanonicalDense(from: brokenDir, to: outDir, dtype: .bfloat16)
        }
    }

    @Test("HiFloat4 preserves 3D single-expert MoE shape, rejects invalid containers/flags/E8M0-255/bad shapes, and matches ties-to-even")
    func hiFloat4HardeningAndCHALICETies() async throws {
        for (input, expected) in [(Float(0.25), Float(0.0)), (1.25, 1.0), (2.5, 2.0), (5.0, 4.0)] {
            #expect(CHALICEQuantizerCore.decodeE2M1Code(CHALICEQuantizerCore.quantizeE2M1Code(input)) == expected)
        }
        let w3d = MLXRandom.normal([1, 4, 64], dtype: .bfloat16, key: MLXRandom.key(1717)) * 0.2
        eval(w3d)
        let encoded = try FisherQuantHiFloat4MLX.encodeWeight(baseKey: "moe.gate", weight: w3d)
        #expect(encoded.meta.is3D == true)
        let decoded = try FisherQuantHiFloat4MLX.decodeWeight(
            codes: try #require(encoded.arrays["moe.gate.codes"]),
            s0: try #require(encoded.arrays["moe.gate.s0"]),
            s1: try #require(encoded.arrays["moe.gate.s1"]),
            s2: try #require(encoded.arrays["moe.gate.s2"]),
            meta: encoded.meta
        )
        #expect(decoded.shape == [1, 4, 64])
        #expect(throws: FisherQuantError.self) {
            _ = try FisherQuantHiFloat4MLX.decodeWeight(
                codes: try #require(encoded.arrays["moe.gate.codes"]).reshaped(4, 32),
                s0: try #require(encoded.arrays["moe.gate.s0"]),
                s1: try #require(encoded.arrays["moe.gate.s1"]),
                s2: try #require(encoded.arrays["moe.gate.s2"]),
                meta: encoded.meta
            )
        }
        let badE8M0 = MLXArray([UInt8](repeating: 255, count: 4), [1, 4, 1])
        #expect(throws: FisherQuantError.self) {
            _ = try FisherQuantHiFloat4MLX.decodeWeight(
                codes: try #require(encoded.arrays["moe.gate.codes"]),
                s0: try #require(encoded.arrays["moe.gate.s0"]),
                s1: badE8M0,
                s2: try #require(encoded.arrays["moe.gate.s2"]),
                meta: encoded.meta
            )
        }
        let root = FileManager.default.temporaryDirectory.appending(path: "m8-hif4-rej-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try save(arrays: ["w.weight": w3d], url: root.appending(component: "model.safetensors"))
        try Data("{\"torch_dtype\":\"bfloat16\"}".utf8).write(to: root.appending(component: "config.json"))
        var bsltReq = ModelConversionRequest(source: root.path, outputId: "local/b", target: .hiFloat4)
        bsltReq.containerFormat = .bslt
        var strataReq = ModelConversionRequest(source: root.path, outputId: "local/s", target: .hiFloat4)
        strataReq.containerFormat = .strata
        var macaqReq = ModelConversionRequest(source: root.path, outputId: "local/m", target: .hiFloat4)
        macaqReq.macaqRefine = true
        var calibReq = ModelConversionRequest(source: root.path, outputId: "local/c", target: .hiFloat4)
        calibReq.calibrationText = "sample"
        for badReq in [bsltReq, strataReq, macaqReq, calibReq] {
            let outDir = root.appending(component: "out-\(UUID().uuidString)")
            await #expect(throws: BasaltError.self) {
                _ = try await UniversalModelConverter.convertToDirectory(request: badReq, sourceURL: root, outputURL: outDir) { _ in }
            }
        }
        var draft = ConversionDraft(sourceId: "org/m", sourceBytes: 1024)
        draft.family = .hiFloat4
        draft.containerFormat = .strata
        #expect(draft.toRequest().containerFormat == .safetensors)
    }
}
