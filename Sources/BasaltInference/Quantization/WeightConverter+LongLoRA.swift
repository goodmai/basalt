import BasaltCore
import Foundation
import MLX

extension LoRAUpdate {
    static func loadLongLoRAExtras(in directory: URL, modelKeys: [String: URL]) throws -> [String: MLXArray] {
        let extraURL = directory.appending(component: LongLoRAAdapterContainer.extraWeightsFile)
        guard FileManager.default.fileExists(atPath: extraURL.path) else { return [:] }
        let raw = try loadArrays(url: extraURL)
        for name in raw.keys.sorted() {
            guard modelKeys[name] != nil else {
                throw WeightConverter.Failure.malformed("LongLoRA extra weight '\(name)' does not exist in source model")
            }
        }
        return raw
    }
}

extension WeightConverter {
    func convertWithLongLoRAExtra(
        _ key: String,
        _ tensor: MLXArray,
        packed: PackedWeight?,
        lora: LoRAUpdate?,
        sourceQuantized: Bool
    ) throws -> [String: MLXArray]? {
        guard let extra = lora?.extras[key] else { return nil }
        let baseWeight = Self.dense(tensor, packed)
        guard extra.shape == baseWeight.shape else {
            throw Failure.malformed("LongLoRA extra weight '\(key)' shape \(extra.shape) does not match source \(baseWeight.shape)")
        }
        let resolved = extra.asType(baseWeight.dtype)
        eval(resolved)
        if let special = specialFormat(key, tensor, packed: packed, sourceQuantized: sourceQuantized) {
            return encodedSpecial(special, weight: resolved, base: Self.layerBase(key))
        }
        if let target = targetQuantization(key, resolved, packed: nil, sourceQuantized: false) {
            let (wq, scales, biases) = MLX.quantized(resolved, groupSize: target.groupSize, bits: target.bits, mode: target.mode)
            return PackedWeight(scales: scales, biases: biases, quantization: target).arrays(Self.layerBase(key), weight: wq)
        }
        return [key: cast(resolved)]
    }
}
