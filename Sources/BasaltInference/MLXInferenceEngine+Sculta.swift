import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

extension MLXInferenceEngine {
    package func scultaRelief(tensor: String, row: Int, column: Int, grid: Int) async throws(BasaltError) -> WeightRelief {
        guard let container else { throw .inferenceError("Load a local model before inspecting weights") }
        let epoch = modelEpoch
        let relief = try await Self.labRun(container, "Sculta weight relief") { context in
            guard let view = WeightView.all(in: context.model).first(where: { $0.name == tensor }) else {
                throw BasaltError.invalidRequestStructure(details: "Unknown tensor. Use model_tensors for exact names")
            }
            return try view.relief(in: context.model, row: row, column: column, grid: grid)
        }
        guard epoch == modelEpoch else { throw .inferenceError("Model changed during Sculta export") }
        return relief
    }
}

extension WeightView {
    private static func usesScultaAffineLayout(_ layer: any Quantized) -> Bool {
        if let linear = layer as? QuantizedLinear {
            return type(of: linear) == QuantizedLinear.self || linear is SmallMQuantizedLinear
                || linear is FusedRMSNormQuantizedLinear || linear is StaticW4A8Linear
        }
        guard let embedding = layer as? QuantizedEmbedding else { return false }
        return type(of: embedding) == QuantizedEmbedding.self || embedding is SmallMQuantizedEmbedding
    }

    private func usesScultaDenseLayout(in model: Module) -> Bool {
        guard name.hasSuffix(".weight") else { return name != "weight" }
        let path = String(name.dropLast(".weight".count))
        guard let owner = model.namedModules().first(where: { $0.0 == path })?.1 else { return false }
        if owner is Linear { return type(of: owner) == Linear.self }
        if owner is Embedding { return type(of: owner) == Embedding.self }
        return !(owner is any Quantized)
    }

    func relief(in model: Module, row: Int, column: Int, grid: Int) throws(BasaltError) -> WeightRelief {
        let unsupported = BasaltError.invalidRequestStructure(
            details: "Sculta supports 2D F32, F16, BF16 and affine 4/8-bit model weights")
        guard array.ndim == 2 else { throw unsupported }
        switch quantization {
        case nil:
            guard [.float16, .float32, .bfloat16].contains(array.dtype), usesScultaDenseLayout(in: model) else { throw unsupported }
        case .standard(let layer, let scales, let biases, let globalScale):
            guard Self.usesScultaAffineLayout(layer),
                  layer.mode == .affine, [4, 8].contains(layer.bits), globalScale == nil,
                  array.dtype == .uint32, [32, 64, 128].contains(layer.groupSize),
                  shape[1].isMultiple(of: layer.groupSize),
                  scales.shape == [shape[0], shape[1] / layer.groupSize],
                  let biases, biases.shape == scales.shape, biases.dtype == scales.dtype,
                  [.float16, .bfloat16, .float32].contains(scales.dtype) else { throw unsupported }
        case .nf4:
            throw unsupported
        }
        let window = try WeightWindow(shape: shape, row: row, column: column, grid: grid)
        let slice = rows(window.rows)[0..<window.rows.count, window.columns]
        return try ScultaWeightTiles.reduce(slice, window: window)
    }
}

package enum ScultaGeneration {
    package static func request(prompt: String, images: [ImageInput]) -> GenerationRequest {
        var request = GenerationRequest(
            prompt: prompt, maxTokens: 1024, temperature: 0,
            messages: [
                ChatMessageInput(role: .system, text: ScultaScene.instruction),
                ChatMessageInput(role: .user, text: prompt, images: images)
            ])
        request.responseFormat = .jsonSchema(ScultaScene.schema, strict: true)
        request.enableThinking = false
        request.isServiceRequest = true
        request.seed = 0
        return request
    }
}
