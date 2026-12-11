import BasaltCore
import Foundation
import MLX

enum SAM3Checkpoint {
    private static let ignoredSubstrings = [
        ".rotary_emb.inv_freq",
        ".rotary_emb.original_inv_freq",
        ".position_ids",
    ]

    private static let transposedConvMarkers = [
        "upscale_conv1.weight",
        "upscale_conv2.weight",
        "scale_layers.0.weight",
        "scale_layers.2.weight",
    ]

    static func sanitize(
        _ weights: [String: MLXArray],
        config: SAM3Configuration,
        metadata: [String: String] = [:],
        expectedKeys: Set<String>
    ) -> [String: MLXArray] {
        let isMLXFormat = metadata["format"] == "mlx"
        var out: [String: MLXArray] = [:]
        out.reserveCapacity(weights.count)
        for rawKey in weights.keys.sorted() {
            guard let value = weights[rawKey] else { continue }
            if ignoredSubstrings.contains(where: { rawKey.contains($0) }) { continue }
            let mapped = mapKey(rawKey)
            guard expectedKeys.contains(mapped) else { continue }
            out[mapped] = convertTensor(value, key: mapped, config: config, isMLXFormat: isMLXFormat)
        }
        return out
    }

    static func mapKey(_ rawKey: String) -> String {
        var key = rawKey
        if key.hasPrefix("model.") {
            key = String(key.dropFirst("model.".count))
        }
        if key.hasPrefix("detector_model.vision_encoder.") {
            key = "vision_encoder." + key.dropFirst("detector_model.vision_encoder.".count)
        } else if key.hasPrefix("tracker_model.") {
            key = String(key.dropFirst("tracker_model.".count))
        } else if key.hasPrefix("detector_model.mask_decoder.") {
            key = "mask_decoder." + key.dropFirst("detector_model.mask_decoder.".count)
        }
        if key.hasPrefix("mask_decoder.transformer.") {
            var s = key + "."
            s = s.replacingOccurrences(of: ".o_proj.", with: ".out_proj.")
            key = String(s.dropLast())
        }
        return key
    }

    private static func convertTensor(
        _ value: MLXArray,
        key: String,
        config: SAM3Configuration,
        isMLXFormat: Bool
    ) -> MLXArray {
        guard value.ndim == 4, !isMLXFormat, key.hasSuffix(".weight"), value.dtype.isFloatingPoint else { return value }
        if transposedConvMarkers.contains(where: { key.hasSuffix($0) }) {
            let isAlreadyMLX = value.dim(1) == 2 && value.dim(2) == 2 && value.dim(3) != 2
            return isAlreadyMLX ? value : value.transposed(1, 2, 3, 0)
        }
        let patch = config.visionConfig.backboneConfig.patchSize
        if key.hasSuffix("patch_embeddings.projection.weight") {
            let isAlreadyNHWC = value.dim(1) == patch && value.dim(2) == patch && value.dim(3) == 3 && patch != 3
            return isAlreadyNHWC ? value : value.transposed(0, 2, 3, 1)
        }
        let kernelSizes: Set<Int> = [1, 2, 3, config.trackerConfig.memoryFuserKernelSize]
        let isSquarePyTorchKernel = value.dim(2) == value.dim(3) && kernelSizes.contains(value.dim(2))
        return isSquarePyTorchKernel ? value.transposed(0, 2, 3, 1) : value
    }
}
