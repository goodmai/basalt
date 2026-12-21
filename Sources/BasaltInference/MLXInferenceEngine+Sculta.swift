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
            return try view.relief(row: row, column: column, grid: grid)
        }
        guard epoch == modelEpoch else { throw .inferenceError("Model changed during Sculta export") }
        return relief
    }
}

extension WeightView {
    func relief(row: Int, column: Int, grid: Int) throws(BasaltError) -> WeightRelief {
        let unsupported = BasaltError.invalidRequestStructure(
            details: "Sculta supports 2D F32, F16, BF16 and affine 4/8-bit model weights")
        guard array.ndim == 2 else { throw unsupported }
        switch quantization {
        case nil:
            guard [.float16, .float32, .bfloat16].contains(array.dtype) else { throw unsupported }
        case .standard(let layer, let scales, let biases, let globalScale):
            guard layer.mode == .affine, [4, 8].contains(layer.bits), globalScale == nil,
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
        let instruction = """
        Respond with just a JSON object containing parts, a list of 1 to 32 solid primitives.
        Each part is exactly seven integers [kind,width,depth,height,x,y,z].
        Kind 0 is a box, 1 is a vertical cylinder, 2 is an ellipsoid.
        Dimensions are full extents in mm (1 to 1000). The last three values are centre coordinates
        in mm (-10000 to 10000). Z is up. Ground is z=0. Use the image as a reference if present.
        Example of a round base: {"parts":[[1,40,40,6,0,0,3]]}
        """
        var request = GenerationRequest(
            prompt: prompt, maxTokens: 1024, temperature: 0,
            messages: [
                ChatMessageInput(role: .system, text: instruction),
                ChatMessageInput(role: .user, text: prompt, images: images)
            ])
        request.responseFormat = .jsonSchema(ScultaScene.schema, strict: true)
        request.enableThinking = false
        request.isServiceRequest = true
        request.seed = 0
        return request
    }
}
