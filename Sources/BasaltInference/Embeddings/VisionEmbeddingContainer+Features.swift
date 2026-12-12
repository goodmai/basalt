import Foundation
import MLX
import MLXEmbedders
import BasaltCore

extension VisionEmbeddingContainer {
    func extractVisionFeatures(
        _ images: [ImageInput],
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> [ExtractedVisionFeatures] {
        guard !images.isEmpty else {
            throw .invalidRequestStructure(details: "at least one image is required")
        }
        guard case .dinov2 = model else {
            guard case .dinov3 = model else {
                throw .invalidRequestStructure(details: "vision token feature extraction requires a DINOv2 or DINOv3 model; '\(modelId)' does not expose dense register/patch tokens")
            }
            return try await runFeatureExtraction(images, yieldingTo: gate)
        }
        return try await runFeatureExtraction(images, yieldingTo: gate)
    }

    private func runFeatureExtraction(
        _ images: [ImageInput],
        yieldingTo gate: GenerationGate?
    ) async throws(BasaltError) -> [ExtractedVisionFeatures] {
        var prepared: [PreparedVisionImage] = []
        prepared.reserveCapacity(images.count)
        for image in images {
            prepared.append(try VisionImagePreprocessor.preprocess(image, config: preprocessor))
        }
        var results: [ExtractedVisionFeatures] = []
        results.reserveCapacity(prepared.count)
        for item in prepared {
            do { try Task.checkCancellation() } catch { throw BasaltError.cancelled }
            if let gate {
                _ = await gate.idle(within: EmbeddingService.generationWait)
            }
            let batch = VisionImagePreprocessor.pixelValuesNHWC([item])
            let raw: VisionTokenFeatures
            switch model {
            case .dinov2(let net):
                raw = net.forwardFeatures(batch)
            case .dinov3(let net):
                raw = net.forwardFeatures(batch)
            case .siglip2, .siglip2Vision, .siglip2Text:
                throw .invalidRequestStructure(details: "vision token feature extraction requires a DINOv2 or DINOv3 model")
            }
            results.append(try Self.materializeFeatures(raw, gridHeight: item.gridHeight, gridWidth: item.gridWidth))
        }
        return results
    }

    private static func materializeFeatures(
        _ features: VisionTokenFeatures,
        gridHeight: Int,
        gridWidth: Int
    ) throws(BasaltError) -> ExtractedVisionFeatures {
        let clsNorm = features.clsToken.asType(.float32).MLXEmbedders::l2Normalized()
        let patchF32 = features.patchTokens.asType(.float32)
        let regF32 = features.registerTokens?.asType(.float32)
        if let regF32 {
            eval(clsNorm, patchF32, regF32)
        } else {
            eval(clsNorm, patchF32)
        }
        let dim = clsNorm.dim(1)
        let clsFlat = clsNorm.asArray(Float.self)
        let patchFlat = patchF32.asArray(Float.self)
        let regFlat = regF32?.asArray(Float.self) ?? []
        guard clsFlat.allSatisfy(\.isFinite), patchFlat.allSatisfy(\.isFinite), regFlat.allSatisfy(\.isFinite) else {
            throw .nonFiniteLogits
        }
        let regCount = regF32?.dim(1) ?? 0
        let registerVectors = (0 ..< regCount).map { idx in
            Array(regFlat[idx * dim ..< (idx + 1) * dim])
        }
        let patchCount = patchF32.dim(1)
        let patchVectors = (0 ..< patchCount).map { idx in
            Array(patchFlat[idx * dim ..< (idx + 1) * dim])
        }
        return ExtractedVisionFeatures(
            clsVector: clsFlat,
            registerVectors: registerVectors,
            patchVectors: patchVectors,
            gridHeight: gridHeight,
            gridWidth: gridWidth)
    }
}
