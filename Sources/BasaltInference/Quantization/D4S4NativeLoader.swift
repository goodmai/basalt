import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

enum D4S4NativeLoader {
    private static let suffixes = [
        ".codes", ".row_scales", ".ladder_indices", ".ladder", ".table", ".output_hadamard_factors",
    ]

    static func denseConfiguration(_ fields: [String: Any], quantization: [String: Any]) throws -> Data {
        guard fields["quantization_config"] == nil,
              quantization["mode"] == nil,
              quantization["values_per_code"] as? Int == D4S4Constants.valuesPerCode,
              quantization["codebook_size"] as? Int == D4S4Constants.codebookSize,
              quantization["columns_per_ladder_scale"] as? Int == D4S4Constants.columnsPerLadderScale,
              quantization["ladder_size"] as? Int == D4S4Constants.ladderSize else {
            throw BasaltError.modelConfigurationInvalid(path: "config.json", reason: "inconsistent D4S4 lattice")
        }
        var dense = fields
        dense.removeValue(forKey: "quantization")
        return try JSONSerialization.data(withJSONObject: dense)
    }

    static func prepareWeights(
        _ raw: [String: MLXArray], metadata: [String: String], model: any LanguageModel, dtype: DType,
        headersOnly: Bool = false
    ) throws -> [String: MLXArray] {
        let specs = try UzuCheckpointConfigDetector.parseMetadataSpecs(metadata)
        var prepared = raw
        for (path, spec) in specs {
            let (expectedLayout, expectsHadamard) = try parseDescriptor(spec, path: path)
            guard !path.isEmpty,
                  expectedLayout == UzuD4S4Converter.layout(for: path),
                  prepared[path + ".weight"] == nil,
                  let codes = prepared.removeValue(forKey: path + ".codes") else {
                throw BasaltError.weightsCorrupted(path: path, reason: "missing or conflicting D4S4 codes")
            }
            try prepareHadamardFactors(
                path: path, expectsHadamard: expectsHadamard, dtype: dtype,
                headersOnly: headersOnly, prepared: &prepared)
            prepared[path + ".weight"] = codes
            let group = try storage(at: path, weights: prepared)
            if !headersOnly { try group.validateRange(dtype: dtype, path: path) }
        }
        for key in raw.keys {
            if let suffix = suffixes.first(where: { key.hasSuffix($0) }), specs[String(key.dropLast(suffix.count))] == nil {
                throw BasaltError.weightsCorrupted(path: key, reason: "D4S4 component without a lattice descriptor")
            }
        }
        var weights = Qwen35MoEUnfusedLoader.sanitizeForModel(model, weights: prepared, metadata: metadata)
        try install(in: model, weights: &weights, dtype: dtype)
        return weights
    }

    private static func parseDescriptor(
        _ spec: UzuWeightMatrixSpec, path: String
    ) throws -> (layout: UzuMatrixLayout, hasHadamard: Bool) {
        switch spec {
        case .d4s4(let layout):
            return (layout, true)
        case .lattice("d4", let layout):
            return (layout, false)
        default:
            throw BasaltError.weightsCorrupted(path: path, reason: "unsupported D4S4 lattice descriptor")
        }
    }

    private static func prepareHadamardFactors(
        path: String,
        expectsHadamard: Bool,
        dtype: DType,
        headersOnly: Bool,
        prepared: inout [String: MLXArray]
    ) throws {
        let factorKey = path + ".output_hadamard_factors"
        guard let factors = prepared[factorKey] else {
            if expectsHadamard {
                throw BasaltError.weightsCorrupted(path: factorKey, reason: "missing D4S4 Hadamard factors")
            }
            return
        }
        guard expectsHadamard else {
            throw BasaltError.weightsCorrupted(path: factorKey, reason: "unexpected D4S4 Hadamard factors for unrotated lattice")
        }
        try D4S4Storage.validateFactors(factors, path: factorKey, headersOnly: headersOnly)
        if !NF4Metal.dtypes.contains(factors.dtype) {
            prepared[factorKey] = factors.asType(dtype)
        }
    }

    private static func install(
        in model: any LanguageModel, weights: inout [String: MLXArray], dtype: DType
    ) throws {
        let leaves = Dictionary(model.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        let shapes = Dictionary(model.parameters().flattened(), uniquingKeysWith: { first, _ in first }).mapValues(\.shape)
        var updates: [(String, Module)] = []
        for key in weights.keys.sorted() where key.hasSuffix(".row_scales") {
            let path = String(key.dropLast(".row_scales".count))
            let group = try storage(at: path, weights: weights)
            let target = path + ".weight"
            guard shapes[target] == [group.shape.0, group.shape.1] else {
                throw BasaltError.weightsCorrupted(path: target, reason: "D4S4 projection mismatch")
            }
            if let linear = leaves[path] as? Linear, !HFBlockFP8NativeLoader.usesRawLinearWeight(path: path, model: model) {
                updates.append((path, D4S4Linear(group, bias: linear.bias)))
            } else if leaves[path] is Embedding {
                updates.append((path, D4S4Embedding(group, dtype: dtype)))
            } else {
                weights[target] = group.values(dtype: dtype)
                for suffix in suffixes.dropFirst() { weights.removeValue(forKey: path + suffix) }
            }
        }
        try FlintModel.applyLeafModuleUpdatesChecked(updates, in: model)
    }

    private static func storage(at path: String, weights: [String: MLXArray]) throws -> D4S4Storage {
        guard let codes = weights[path + ".weight"], let scales = weights[path + ".row_scales"],
              let indices = weights[path + ".ladder_indices"], let ladder = weights[path + ".ladder"],
              let table = weights[path + ".table"] else {
            throw BasaltError.weightsCorrupted(path: path, reason: "incomplete D4S4 projection")
        }
        let storage = D4S4Storage(
            codes: codes, rowScales: scales, indices: indices,
            ladder: ladder, table: table, hadamardFactors: weights[path + ".output_hadamard_factors"])
        guard storage.isValid else {
            throw BasaltError.weightsCorrupted(path: path, reason: "invalid D4S4 projection layout")
        }
        return storage
    }
}

extension D4S4Storage {
    static func validateFactors(_ factors: MLXArray, path: String, headersOnly: Bool) throws(BasaltError) {
        let validDType = NF4Metal.dtypes.contains(factors.dtype) || factors.dtype == .int8 || factors.dtype == .int32
        guard factors.ndim == 1, factors.dim(0) > 0, validDType else {
            throw .weightsCorrupted(path: path, reason: "Invalid D4S4 Hadamard factors layout")
        }
        if headersOnly { return }
        let signs = factors.asType(.float32).asArray(Float.self)
        guard signs.allSatisfy({ abs($0.magnitude - 1) < 1e-5 }) else {
            throw .weightsCorrupted(path: path, reason: "D4S4 Hadamard factors must be +-1")
        }
    }

    fileprivate func validateRange(dtype: DType, path: String) throws(BasaltError) {
        let steps = ladder.asType(.float32)
        eval(rowScales, steps)
        let peak = try D4S4MathCore.maximumScale(rows: rowScales.asArray(Float.self), ladder: steps.asArray(Float.self))
        let limit: Float = switch dtype {
        case .float16: Float(Float16.greatestFiniteMagnitude)
        case .bfloat16: Float(bitPattern: 0x7F7F_0000)
        default: Float.greatestFiniteMagnitude
        }
        let width = hadamardFactors == nil ? 1 : D4S4Constants.hadamardBlockSize
        guard peak * 128 * Float(width) >= limit else { return }
        let batch = max(1, 262_144 / shape.1)
        for start in stride(from: 0, to: shape.0, by: batch) {
            let range = start ..< min(shape.0, start + batch)
            let tile = values(rows: MLXArray(range.map(Int32.init)), dtype: dtype)
            guard MLX.all(MLX.isFinite(tile)).item(Bool.self) else {
                throw .weightsCorrupted(path: path, reason: "D4S4 weight overflow")
            }
        }
    }
}
