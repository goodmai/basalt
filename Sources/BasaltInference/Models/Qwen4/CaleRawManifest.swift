import BasaltCore
import Foundation
import MLX
import MLXNN

struct CaleRawTensorStore {
    let path: String
    private(set) var tensors: [String: MLXArray]

    init(path: String, tensors: [String: MLXArray]) {
        self.path = path
        self.tensors = tensors
    }

    func corrupt(_ reason: String) -> BasaltError {
        .weightsCorrupted(path: path, reason: reason)
    }

    func dimension(_ key: String, at axis: Int) throws(BasaltError) -> Int {
        guard let tensor = tensors[key], tensor.shape.indices.contains(axis), tensor.dim(axis) > 0 else {
            throw corrupt("missing or empty Cale axis \(axis) in \(key)")
        }
        return tensor.dim(axis)
    }

    mutating func take(_ key: String, _ shape: [Int], _ dtype: DType = .bfloat16) throws(BasaltError) -> MLXArray {
        guard let tensor = tensors.removeValue(forKey: key), tensor.dtype == dtype, tensor.shape == shape else {
            throw corrupt("expected \(key) with shape \(shape) and dtype \(dtype)")
        }
        return tensor
    }

    mutating func localMap(_ prefix: String, original: Int, stored: Int) throws(BasaltError) -> MLXArray {
        let map = try take(prefix + "orig_to_local", [original], .int32)
        let values = map.asArray(Int32.self)
        let kept = values.filter { $0 >= 0 }
        guard stored <= original, values.allSatisfy({ $0 >= -1 }), kept.count == stored,
              Set(kept).count == stored, kept.allSatisfy({ $0 < stored }) else {
            throw corrupt("invalid \(prefix)orig_to_local expert mapping")
        }
        return map
    }
}

extension CaleRawManifest {
    static func read(_ layout: CaleLoadedLayout, in directory: URL) throws(BasaltError) -> Self {
        let data = try CaleNativeLoader.readManifestData(in: directory, manifestURL: layout.manifestURL)
        return try decode(data, path: layout.manifestURL.path)
    }

    func validate(_ payload: CaleLoadedPayload, config: Qwen4ExpConfiguration) throws(BasaltError) {
        let layout = payload.layout
        let count = config.base.numHiddenLayers
        guard !layout.pleEnabled, !config.base.tieWordEmbeddings, config.normTopkProb,
              count == layout.schedule.survivingLayerCount else {
            throw .modelConfigurationInvalid(path: layout.manifestURL.path, reason: "unsupported Cale raw core topology")
        }
        try validateInventory(
            count: count, surviving: layout.schedule.survivingDonorIndices, path: layout.manifestURL.path
        ) { parameterCount(payload.backboneWeights, prefix: $0) }
    }

    private func parameterCount(_ weights: [String: MLXArray], prefix: String) -> Int? {
        var count = 0
        for (key, tensor) in weights where key.hasPrefix(prefix) && (tensor.dtype == .bfloat16 || tensor.dtype == .float32) {
            let (total, overflow) = count.addingReportingOverflow(tensor.size)
            guard !overflow else { return nil }
            count = total
        }
        return count
    }
}
