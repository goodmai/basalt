import BasaltAppCore
import BasaltCore
import BasaltInference
import Foundation
import MLX
import Testing

@Suite("TFQ6 universal converter surface parity and pipeline")
struct TFQ6PipelineTests {
    @Test("QuantizationTarget parses all 12 TFQ rates, aliases, and rejects invalid specs")
    func targetParsingAndParity() throws {
        for rx2 in 1 ... 12 {
            let bpw = Double(rx2) * 0.5
            let spec = String(format: "tfq:%.1f", bpw)
            let parsed = try QuantizationTarget.parse(spec)
            #expect(parsed == .tfq(rateX2: rx2))
            #expect(parsed.specString == spec)
            #expect(QuantizationTarget.standardCatalogSpecs.contains(spec))
            #expect(QuantizationRecipe.rtn.supports(target: parsed))
            #expect(QuantizationRecipe.sinq.supports(target: parsed))
            #expect(!QuantizationRecipe.loftq.supports(target: parsed))
        }
        #expect(try QuantizationTarget.parse("tfq:micro") == .tfq(rateX2: 4))
        #expect(try QuantizationTarget.parse("tfq:compact") == .tfq(rateX2: 5))
        #expect(try QuantizationTarget.parse("tfq:balanced") == .tfq(rateX2: 6))
        #expect(try QuantizationTarget.parse("tfq:pro") == .tfq(rateX2: 8))
        #expect(try QuantizationTarget.parse("tfq:ultra") == .tfq(rateX2: 9))
        #expect(try QuantizationTarget.parse("tfp6:2.0") == .tfq(rateX2: 4))
        #expect(try QuantizationTarget.parse("tfq6:4") == .tfq(rateX2: 8))
        #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse("tfq:0.25") }
        #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse("tfq:6.5") }
        #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse("tfq:2.3") }
        #expect(throws: BasaltError.self) { _ = try QuantizationTarget.parse("tfq:unknown") }

        var draft = ConversionDraft(sourceId: "local/demo", sourceBytes: 1_000_000)
        draft.family = .tfq
        draft.tfqBPW = 2.0
        draft = draft.clampingBits()
        #expect(draft.resolvedTarget == .tfq(rateX2: 4))
        #expect(draft.containerFormat == .safetensors)
        #expect(draft.toRequest().target == .tfq(rateX2: 4))
    }

    @Test("UniversalSourceReader detects TFQ6 checkpoints and preflight marks streaming mode")
    func preflightAndSourceDetection() throws {
        let dir = FileManager.default.temporaryDirectory.appending(component: "tfq6-det-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let cfg: [String: Any] = [
            "model_type": "qwen3",
            "quantization": ["quant_method": "tfq6", "mode": "tfq6", "rate_x2": 4, "bits": 2, "bpw": 2.0],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appending(component: "config.json"))
        let detected = try UniversalSourceReader.detect(at: dir)
        #expect(detected.format == "tfq:2.0")
        #expect(detected.requiresCanonicalDecode)
        #expect(!UniversalModelConverter.isResidentConversion(detected: detected, target: .tfq(rateX2: 4)))
        #expect(!UniversalModelConverter.needsCanonicalStaging(detected: DetectedSourceCheckpoint(format: "affine:3:64", effectiveBPW: 3.5, totalBytes: 1000, requiresCanonicalDecode: false), target: .tfq(rateX2: 4)))
    }

    @Test("TinyModel converts dense -> tfq:2.0 -> inspect -> affine:4:64 cleanly")
    func tinyModelRoundTrip() async throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try TinyModel.make(.qwen3)
        let root = FileManager.default.temporaryDirectory.appending(component: "tfq6-tiny-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let tfqDir = root.appending(component: "tfq2")
        let affineDir = root.appending(component: "affine4")
        let reqTFQ = ModelConversionRequest(source: model.path, outputId: "local/tiny-tfq2", target: .tfq(rateX2: 4), recipe: "rtn")
        _ = try await UniversalModelConverter.convertToDirectory(request: reqTFQ, sourceURL: URL(fileURLWithPath: model.path), outputURL: tfqDir) { _ in }
        let detectedTFQ = try UniversalSourceReader.detect(at: tfqDir)
        #expect(detectedTFQ.format == "tfq:2.0")
        #expect(!TFQ6NativeLoader.shardURLs(in: tfqDir).isEmpty)
        let reqAffine = ModelConversionRequest(source: tfqDir.path, outputId: "local/tiny-aff4", target: .affine(bits: 4, groupSize: 64), recipe: "rtn")
        _ = try await UniversalModelConverter.convertToDirectory(request: reqAffine, sourceURL: tfqDir, outputURL: affineDir) { _ in }
        let detectedAff = try UniversalSourceReader.detect(at: affineDir)
        #expect(detectedAff.format.hasPrefix("affine:4:"))
    }
}
