import BasaltCore
import BasaltInference
import Foundation
import Testing

@Suite("GGUF architecture admission before canonical staging")
struct W42GGUFExportPreflightTests {
    @Test("Reject an unsupported affine checkpoint during planning and before any progress")
    func rejectBeforeDecode() async throws {
        let scratch = try WeightConverterTests.Scratch()
        let input = scratch.url("q4")
        try WeightConverter(precision: .affine(bits: 4, groupSize: 64)).run(source: scratch.source, output: input)
        let configURL = input.appending(component: "config.json")
        var config = try WeightConverterTests.config(input)
        config["model_type"] = "qwen3_5"
        let bytes = try JSONSerialization.data(withJSONObject: config)
        try bytes.write(to: configURL)
        #expect(try UniversalSourceReader.detect(at: input).format == "affine:4:64")
        for preset in GGUFKQuantPreset.allCases {
            let target = QuantizationTarget.ggufKQuant(preset)
            let output = scratch.url(preset.rawValue)
            do {
                _ = try await UniversalModelConverter().plan(source: input.path, target: target, budgetGB: nil, pvTune: false)
                Issue.record("Plan accepted \(preset.specString)")
            } catch BasaltError.modelConfigurationInvalid(let path, let reason) {
                #expect(path == configURL.path)
                #expect(reason.contains("unsupported model_type 'qwen3_5'"))
            }
            do {
                let request = ModelConversionRequest(source: input.path, outputId: "test", target: target)
                _ = try await UniversalModelConverter.convertToDirectory(request: request, sourceURL: input, outputURL: output) {
                    Issue.record("Unexpected \($0.phase) before rejecting \(preset.specString)")
                }
                Issue.record("Conversion accepted \(preset.specString)")
            } catch BasaltError.modelConfigurationInvalid(let path, let reason) {
                #expect(path == configURL.path)
                #expect(reason.contains("unsupported model_type 'qwen3_5'"))
            }
            #expect(!FileManager.default.fileExists(atPath: output.path))
        }
        #expect(try Data(contentsOf: configURL) == bytes)
    }

    @Test("Supported GGUF plans remain available", arguments: ["qwen2", "qwen3"])
    func supportedModel(_ modelType: String) async throws {
        let scratch = try WeightConverterTests.Scratch()
        let input = scratch.url("dense")
        try Wave26GGUFKQuantFixtures.writeTinyDenseCheckpoint(at: input, modelType: modelType)
        let target = QuantizationTarget.ggufKQuant(.q4_k_m)
        _ = try await UniversalModelConverter().plan(source: input.path, target: target, budgetGB: nil, pvTune: false)
    }
}
