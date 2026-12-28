import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum HiFloat4NativeLoader {
    private static let prefix = FisherQuantHiFloat4MLX.metadataPrefix
    private static let suffixes = [".codes", ".s0", ".s1", ".s2"]

    static func prepareWeights(
        _ raw: [String: MLXArray], metadata: [String: String], model: any LanguageModel, dtype: DType, headersOnly: Bool
    ) throws -> [String: MLXArray] {
        let descriptors = try descriptors(metadata)
        var prepared = raw
        var types: [ObjectIdentifier: DType] = [:]
        for (stem, meta) in descriptors {
            let group = try Storage(stem, meta: meta, weights: &prepared)
            let packed = contiguous(group.codes).view(dtype: .uint32)
            let scales = try group.scales(headersOnly: headersOnly)
            let columns = meta.layout.originalColumns
            if packed.ndim == 2, columns == meta.layout.paddedColumns {
                prepared[stem + ".weight"] = packed
                prepared[stem + ".scales"] = scales
                types[ObjectIdentifier(scales)] = meta.resolvedDType
            } else {
                let restored = HiFloat4Projection.values(packed, scales: scales, dtype: meta.resolvedDType)
                prepared[stem + ".weight"] = restored[.ellipsis, ..<columns]
            }
        }
        try checkRemaining(prepared, descriptors: descriptors)
        var weights = Qwen35MoEUnfusedLoader.sanitizeForModel(model, weights: prepared, metadata: metadata)
        try install(in: model, weights: &weights, types: types, defaultDType: dtype)
        return weights
    }

    private static func descriptors(_ metadata: [String: String]) throws -> [String: HiFloat4TensorMeta] {
        var result: [String: HiFloat4TensorMeta] = [:]
        let decoder = JSONDecoder()
        for (key, entry) in metadata where key.hasPrefix(prefix) {
            let stem = String(key.dropFirst(prefix.count))
            guard !stem.isEmpty, let meta = try? decoder.decode(HiFloat4TensorMeta.self, from: Data(entry.utf8)),
                  meta.layout.group1Size == HiFloat4Config.defaultGroup1Size,
                  meta.layout.group2Size == HiFloat4Config.defaultGroup2Size,
                  ["bfloat16", "bf16", "float16", "f16", "float32", "f32"].contains(meta.originalDType.lowercased()) else {
                throw BasaltError.weightsCorrupted(path: key, reason: "invalid HiFloat4 descriptor")
            }
            result[stem] = meta
        }
        guard !result.isEmpty else {
            throw BasaltError.weightsCorrupted(path: "safetensors", reason: "missing HiFloat4 descriptors")
        }
        return result
    }

    private static func checkRemaining(_ weights: [String: MLXArray], descriptors: [String: HiFloat4TensorMeta]) throws {
        for key in weights.keys {
            if suffixes.contains(where: key.hasSuffix) {
                throw BasaltError.weightsCorrupted(path: key, reason: "orphan HiFloat4 component")
            }
            if key.hasSuffix(".scales"), descriptors[String(key.dropLast(".scales".count))] == nil {
                throw BasaltError.weightsCorrupted(path: key, reason: "unexpected scales in HiFloat4 checkpoint")
            }
        }
    }

    private static func install(
        in model: any LanguageModel, weights: inout [String: MLXArray], types: [ObjectIdentifier: DType], defaultDType: DType
    ) throws {
        let leaves = Dictionary(model.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        let shapes = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first }).mapValues(\.shape)
        var updates: [(String, Module)] = []
        for (key, scales) in weights where key.hasSuffix(".scales") {
            let path = String(key.dropLast(".scales".count))
            let name = path + ".weight"
            guard let packed = weights[name], packed.ndim == 2, packed.dtype == .uint32,
                  shapes[name] == [packed.dim(0), packed.dim(1) * 8], scales.shape == [packed.dim(0), packed.dim(1) / 2] else {
                throw BasaltError.weightsCorrupted(path: name, reason: "HiFloat4 projection mismatch")
            }
            let dtype = types[ObjectIdentifier(scales)] ?? defaultDType
            if let linear = leaves[path] as? Linear, !HFBlockFP8NativeLoader.usesRawLinearWeight(path: path, model: model) {
                updates.append((path, HiFloat4Linear(weight: packed, scales: scales, bias: linear.bias)))
            } else if leaves[path] is Embedding {
                updates.append((path, HiFloat4Embedding(weight: packed, scales: scales, dtype: dtype)))
            } else {
                weights[name] = HiFloat4Projection.values(packed, scales: scales, dtype: dtype)
                weights.removeValue(forKey: key)
            }
        }
        try FlintModel.applyLeafModuleUpdatesChecked(updates, in: model)
    }

    private struct Storage {
        let codes: MLXArray
        let s0: MLXArray
        let s1: MLXArray
        let s2: MLXArray
        let stem: String

        init(_ stem: String, meta: HiFloat4TensorMeta, weights: inout [String: MLXArray]) throws {
            guard weights[stem + ".weight"] == nil, weights[stem + ".scales"] == nil,
                  let codes = weights.removeValue(forKey: stem + ".codes"),
                  let s0 = weights.removeValue(forKey: stem + ".s0"),
                  let s1 = weights.removeValue(forKey: stem + ".s1"),
                  let s2 = weights.removeValue(forKey: stem + ".s2") else {
                throw BasaltError.weightsCorrupted(path: stem, reason: "missing or conflicting HiFloat4 components")
            }
            do {
                try FisherQuantHiFloat4MLX.validateStorage(codes: codes, s0: s0, s1: s1, s2: s2, meta: meta)
            } catch {
                throw BasaltError.weightsCorrupted(path: stem, reason: error.localizedDescription)
            }
            self.stem = stem
            self.codes = codes
            self.s0 = s0
            self.s1 = s1
            self.s2 = s2
        }

        func scales(headersOnly: Bool) throws -> MLXArray {
            let coarse = (s1.asType(.uint32) << UInt32(23)).view(dtype: .float32)
            let fine = s2.view(dtype: .float16).asType(.float32)
            let factors = fine.reshaped(-1, 4) * coarse.reshaped(-1, 1)
            let result = (factors.reshaped(s0.size, -1) * s0.reshaped(-1, 1)).reshaped(s2.shape)
            if !headersOnly {
                let valid = (s0 .>= 0).all() .&& (fine .>= 0).all() .&& MLX.isFinite(result).all()
                guard valid.item(Bool.self) else {
                    throw BasaltError.weightsCorrupted(path: stem, reason: "invalid HiFloat4 scale")
                }
            }
            return result
        }
    }
}
