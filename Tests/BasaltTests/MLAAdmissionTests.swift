import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("MLA layout checks before model admission (#1640)", .serialized)
struct MLAAdmissionTests {
    private let config = BasaltMLAConfig(
        heads: 2, kvLoraRank: 32, qkNopeHeadDim: 64, qkRopeHeadDim: 8, vHeadDim: 16, ropeScaling: nil)

    @Test func combinedLayoutChecksTheInputAndOutputAxes() throws {
        for weight in [
            MLXArray.zeros([160, 31]), MLXArray.zeros([159, 32]), MLXArray.zeros([160, 32], dtype: .int32),
            MLXArray.zeros([160, 8, 4]), MLXArray.zeros([160, 32], dtype: .complex64),
            Device.withDefaultDevice(.cpu) { MLXArray.zeros([160, 32], dtype: .float64) }
        ] {
            let layer = Linear(weight: weight)
            #expect(throws: ModelFactoryError.self) {
                try BasaltMLAProjections.combined(layer).validate(config, context: "combined")
            }
        }
        try BasaltMLAProjections.combined(Linear(32, 160, bias: false)).validate(config, context: "combined")
    }

    @Test func overflowedAttentionScaleIsRejected() {
        let invalid = BasaltMLAConfig(
            heads: 2, kvLoraRank: 32, qkNopeHeadDim: 64, qkRopeHeadDim: 8, vHeadDim: 16,
            ropeScaling: ["factor": .float(2), "mscale_all_dim": .float(Float.greatestFiniteMagnitude)])
        #expect(!invalid.scale.isFinite)
        #expect(throws: ModelFactoryError.self) { try invalid.validate(context: "scale") }
    }

    @Test func perHeadLayoutChecksBothDirections() throws {
        let q = BasaltMultiLinear(inputDims: 64, outputDims: 32, numHeads: 2)
        let out = BasaltMultiLinear(inputDims: 32, outputDims: 16, numHeads: 2)
        let wrong = BasaltMultiLinear(inputDims: 32, outputDims: 16, numHeads: 1)
        try BasaltMLAProjections.perHead(embedQ: q, unembedOut: out).validate(config, context: "per-head")
        for (lhs, rhs) in [(out, q), (q, wrong)] {
            #expect(throws: ModelFactoryError.self) {
                try BasaltMLAProjections.perHead(embedQ: lhs, unembedOut: rhs).validate(config, context: "per-head")
            }
        }
    }

    @Test func combinedProjectionRefusedAtEngineBoundary() throws {
        let four = try #require(try TinyModel.make(.gigachat4) as? GigaChat4Model)
        let omni = try #require(try TinyModel.make(.gigachat35Omni) as? GigaChat35OmniModel)
        let full = try #require(four.model.layers.compactMap(\.selfAttn).first)
        let audioVisual = try #require(omni.languageModel.model.layers.compactMap(\.selfAttn).first)
        full.useCombinedProjection()
        audioVisual.useCombinedProjection()
        try checkAdmission(four, layer: try #require(full.kvBProj), name: "gigachat4")
        try checkAdmission(omni, layer: try #require(audioVisual.kvBProj), name: "gigachat3_5")
    }

    private func checkAdmission(_ model: any LanguageModel, layer: Linear, name: String) throws {
        let path = "fixture-" + name
        try MLXInferenceEngine.validateLoadedModel(model, modelPath: path)
        let old = layer.weight[.ellipsis]
        let mismatch = MLXArray.zeros([old.dim(0), old.dim(1) + 1])
        layer.update(parameters: ModuleParameters.unflattened([("weight", mismatch)]))
        try #require(layer.weight.shape == mismatch.shape)
        let error = #expect(throws: BasaltError.self) {
            try MLXInferenceEngine.validateLoadedModel(model, modelPath: path)
        }
        if case .modelConfigurationInvalid(let location, let reason) = error {
            #expect(location == path && reason.contains(name))
        } else if error != nil {
            Issue.record("Expected an MLA configuration error")
        }
        layer.update(parameters: ModuleParameters.unflattened([("weight", old)]))
        try MLXInferenceEngine.validateLoadedModel(model, modelPath: path)
    }

    @Test func unrelatedModelsAndValidAudioStayAdmissible() throws {
        for family in [TinyModel.Family.qwen3, .gigachatAudio] {
            let model = try TinyModel.make(family)
            try MLXInferenceEngine.validateLoadedModel(model, modelPath: family.rawValue)
        }
    }
}

extension MLAAdmissionTests {
    @Test func malformedDimensionsAreRejectedBeforeAxisAccess() {
        let scalar = BasaltMLAProjections.combined(Linear(weight: MLXArray(Float(0))))
        #expect(throws: ModelFactoryError.self) { try scalar.validate(config, context: "rank") }
        let huge = [
            BasaltMLAConfig(heads: .max, kvLoraRank: 32, qkNopeHeadDim: 64, qkRopeHeadDim: 8, vHeadDim: 16, ropeScaling: nil),
            BasaltMLAConfig(heads: 2, kvLoraRank: .max, qkNopeHeadDim: .max, qkRopeHeadDim: 8, vHeadDim: 16, ropeScaling: nil),
            BasaltMLAConfig(heads: 2, kvLoraRank: 32, qkNopeHeadDim: 64, qkRopeHeadDim: 8, vHeadDim: .max, ropeScaling: nil),
            BasaltMLAConfig(heads: 1 << 29, kvLoraRank: 32, qkNopeHeadDim: 8, qkRopeHeadDim: 8, vHeadDim: 8, ropeScaling: nil)
        ]
        for invalid in huge {
            #expect(throws: ModelFactoryError.self) { try scalar.validate(invalid, context: "axis") }
        }
        let q = BasaltMultiLinear(inputDims: 64, outputDims: 32, numHeads: 2)
        #expect(q.toQuantized(groupSize: 0, bits: 4, mode: .affine) === q)
    }

    @Test func packedCombinedChecksGroupScaleAndBiasLayout() throws {
        let weight = MLXArray.zeros([160, 4], dtype: .uint32)
        let scales = MLXArray.ones([160, 1])
        let byteScales = scales.asType(.uint8)
        func combined(
            _ scale: MLXArray, _ bias: MLXArray?, group: Int = 32, mode: QuantizationMode = .affine
        ) -> BasaltMLAProjections {
            .combined(QuantizedLinear(
                weight: weight, scales: scale, biases: bias, groupSize: group, bits: 4, mode: mode))
        }
        try combined(scales, scales).validate(config, context: "affine")
        try combined(byteScales, nil, mode: .mxfp4).validate(config, context: "mxfp4")
        try combined(.ones([160, 2], dtype: .uint8), nil, group: 16, mode: .nvfp4).validate(config, context: "nvfp4")
        let invalid = [
            combined(scales, nil), combined(byteScales, byteScales), combined(scales, scales, group: 0),
            combined(scales, .zeros([160, 2])), combined(scales, scales.asType(.float16)),
            combined(scales.asType(.complex64), scales.asType(.complex64)),
            combined(scales, nil, mode: .mxfp4), combined(byteScales, scales, mode: .mxfp4),
            combined(byteScales, nil, mode: .mxfp8), combined(byteScales, nil, mode: .nvfp4),
            combined(.ones([159, 1]), .zeros([159, 1])), combined(scales, scales, group: 64)
        ]
        for projection in invalid {
            #expect(throws: ModelFactoryError.self) { try projection.validate(config, context: "packed") }
        }
    }

    @Test func packedPerHeadChecksActualWeightAndScaleRanks() throws {
        let q = BasaltQuantizedMultiLinear(
            weight: .zeros([2, 32, 8], dtype: .uint32), scales: .ones([2, 32, 2], dtype: .uint8),
            biases: nil, groupSize: 32, bits: 4, mode: .mxfp4)
        let out = BasaltQuantizedMultiLinear(
            weight: .zeros([2, 16, 8], dtype: .uint32), scales: .ones([2, 16, 1], dtype: .uint8),
            biases: nil, groupSize: 32, bits: 8, mode: .mxfp8)
        let pair = BasaltMLAProjections.perHead(embedQ: q, unembedOut: out)
        try pair.validate(config, context: "packed-heads")
        out.update(parameters: ModuleParameters.unflattened([("scales", MLXArray.zeros([32, 1], dtype: .uint8))]))
        #expect(throws: ModelFactoryError.self) { try pair.validate(config, context: "scales") }
    }
}
