import Foundation
import MLX
import BasaltCore

extension EmbeddingService {
    public func extractVisionFeatures(
        _ images: [ImageInput],
        yieldingTo gate: GenerationGate? = nil
    ) async throws(BasaltError) -> [ExtractedVisionFeatures] {
        guard let backend else {
            throw .invalidRequestStructure(details: "no embedding model is loaded; start serve with --embedding-model")
        }
        guard case .vision(let vision) = backend else {
            throw .invalidRequestStructure(details: "vision token feature extraction requires a DINOv2 or DINOv3 vision model")
        }
        return try await vision.extractVisionFeatures(images, yieldingTo: gate)
    }

    public func predictMasked(
        tokens: [Int],
        maskPosition: Int,
        topK: Int = 5
    ) async throws(BasaltError) -> [MaskedTokenPrediction] {
        guard let backend else {
            throw .invalidRequestStructure(details: "no embedding model is loaded; start serve with --embedding-model")
        }
        guard case .modernBert(let modernBert) = backend else {
            throw .invalidRequestStructure(details: "masked language modeling probe requires a ModernBERT checkpoint")
        }
        return try await modernBert.predictMasked(tokens: tokens, maskPosition: maskPosition, topK: topK)
    }
}
