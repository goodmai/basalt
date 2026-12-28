import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct LAMQNestedLoader {
    let manifest: LAMQPackedManifest
    let dtype: DType

    init?(_ fields: [String: Any], data: Data?) throws {
        guard let meta = fields[LAMQUniversalConverter.configKey] as? [String: Any],
              meta["target"] as? String == QuantizationTarget.lamqNested4.specString else { return nil }
        guard fields["quantization"] == nil, fields["quantization_config"] == nil,
              meta["manifest"] as? String == LAMQUniversalConverter.manifestFileName,
              meta["format"] as? String == LAMQUniversalConverter.formatIdentifier,
              meta["method"] as? String == "nested4", meta["bits"] as? Int == 4,
              let data, let decoded = try? JSONDecoder().decode(LAMQPackedManifest.self, from: data),
              decoded.format == LAMQUniversalConverter.formatIdentifier,
              decoded.target == QuantizationTarget.lamqNested4.specString,
              decoded.method == "nested4", decoded.bits == 4,
              decoded.embedBuckets == meta["embed_buckets"] as? Bool,
              decoded.quantPlan == meta["quant_plan"] as? String, !decoded.layers.isEmpty else {
            throw BasaltError.modelConfigurationInvalid(path: "lamq.json", reason: "inconsistent nested4 manifest")
        }
        manifest = decoded
        dtype = HFBlockFP8NativeLoader.resolveTargetDType(from: fields)
    }

    static func manifestURL(in directory: URL, fields: [String: Any]) -> URL? {
        guard let meta = fields[LAMQUniversalConverter.configKey] as? [String: Any],
              meta["target"] as? String == QuantizationTarget.lamqNested4.specString else { return nil }
        return directory.appending(component: LAMQUniversalConverter.manifestFileName)
    }

    func prepare(
        _ raw: [String: MLXArray], metadata: [String: String], model: any LanguageModel, headersOnly: Bool
    ) throws -> [String: MLXArray] {
        var unpacked = raw
        var components = Set(raw.keys.filter { $0.contains(".lamq_") })
        for (path, entry) in manifest.layers {
            let group = try validate(path, entry: entry, raw: raw)
            components.remove(path + ".lamq_codes")
            components.remove(path + ".lamq_scales")
            unpacked.removeValue(forKey: path + ".lamq_codes")
            unpacked.removeValue(forKey: path + ".lamq_scales")
            let key = path + ".weight"
            if entry.shape.count != 2 || HFBlockFP8NativeLoader.usesRawLinearWeight(path: path, model: model) {
                unpacked[key] = try group.dequantize(dtype: dtype)
                continue
            }
            let codes = LAMQNestedLinear.pack(group.bitPlanes)
            let scales = group.scales.asType(.float32).reshaped([-1, 1])
            let signs = LAMQCodebooks.rhtSigns(length: group.columns, seed: entry.seed)
            if !headersOnly { eval(codes, scales, signs) }
            unpacked[key] = codes
            unpacked[path + ".lamq_scales"] = scales
            unpacked[path + ".lamq_signs"] = signs
        }
        for (path, entry) in manifest.embeddingBuckets ?? [:] {
            let weight = try embedding(path, entry: entry, arrays: &unpacked, components: &components)
            unpacked[path + ".weight"] = weight
        }
        if let key = components.first {
            throw BasaltError.weightsCorrupted(path: key, reason: "unexpected LAMQ component")
        }
        let weights = Qwen35MoEUnfusedLoader.sanitizeForModel(model, weights: unpacked, metadata: metadata)
        try install(weights, in: model)
        return weights
    }

    private func validate(
        _ path: String, entry: LAMQLayerEntry, raw: [String: MLXArray]
    ) throws -> LAMQNestedPackedWeight {
        guard !path.isEmpty, entry.method == "nested4", entry.bits == 4, (2 ... 3).contains(entry.shape.count),
              let columns = entry.shape.last, columns > 0, columns <= Int(Int32.max), columns.isMultiple(of: 8),
              entry.rhtBlock == LAMQNestedMultiRateWeights.bestRHTBlock(for: columns),
              entry.groupSize == entry.rhtBlock, entry.hasBias == (raw[path + ".bias"] != nil),
              raw[path + ".weight"] == nil, raw[path + ".lamq_signs"] == nil,
              let codes = raw[path + ".lamq_codes"], codes.dtype == .uint8,
              let scales = raw[path + ".lamq_scales"], scales.dtype == .float16, scales.size > 0,
              scales.shape == Array(entry.shape.dropLast()), codes.shape == scales.shape + [4, columns / 8] else {
            throw BasaltError.weightsCorrupted(path: path, reason: "invalid nested4 projection or bit planes")
        }
        return LAMQNestedPackedWeight(
            bitPlanes: codes, scales: scales, columns: columns,
            config: LAMQNestedQuantConfig(rhtSeed: entry.seed, rhtBlock: entry.rhtBlock))
    }

    private func install(_ weights: [String: MLXArray], in model: any LanguageModel) throws {
        let leaves = Dictionary(model.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        var updates: [(String, Module)] = []
        for key in weights.keys.sorted() where key.hasSuffix(".lamq_signs") {
            let path = String(key.dropLast(".lamq_signs".count))
            guard let linear = leaves[path] as? Linear,
                  let codes = weights[path + ".weight"], codes.dtype == .uint32,
                  let scales = weights[path + ".lamq_scales"], let signs = weights[key],
                  linear.shape.1.isMultiple(of: 8), codes.shape == [linear.shape.0, linear.shape.1 / 8],
                  scales.shape == [linear.shape.0, 1], signs.shape == [linear.shape.1] else {
                throw BasaltError.weightsCorrupted(path: path, reason: "nested4 layer does not match model")
            }
            let block = LAMQNestedMultiRateWeights.bestRHTBlock(for: linear.shape.1)
            updates.append((path, LAMQNestedLinear(weight: codes, scales: scales, signs: signs, block: block, bias: linear.bias)))
        }
        try FlintModel.applyLeafModuleUpdatesChecked(updates, in: model)
    }

    private func embedding(
        _ path: String, entry: LAMQEmbeddingBucketEntry, arrays: inout [String: MLXArray], components: inout Set<String>
    ) throws -> MLXArray {
        let limits = entry.bucketBoundaries
        guard manifest.embedBuckets, entry.shape.count == 2, arrays[path + ".weight"] == nil,
              limits.count == 4, limits.first == 0, limits.last == entry.shape[0],
              entry.bucketBits == [8, 4, 2], entry.shape[1] > 0, entry.shape[1].isMultiple(of: 8),
              entry.groupSize == LAMQNestedMultiRateWeights.bestRHTBlock(for: entry.shape[1]) else {
            throw BasaltError.weightsCorrupted(path: path, reason: "invalid nested4 embedding metadata")
        }
        let width = entry.shape[1]
        var slices: [MLXArray] = []
        for (index, bits) in entry.bucketBits.enumerated() {
            let base = path + ".lamq_bucket_\(index)"
            guard limits[index + 1] > limits[index], limits[index + 1] <= entry.shape[0],
                  let codes = arrays.removeValue(forKey: base + "_codes"), codes.dtype == .uint8,
                  let scales = arrays.removeValue(forKey: base + "_scales"), scales.dtype == .float16,
                  codes.shape == [limits[index + 1] - limits[index], width / 8, bits],
                  scales.shape == [codes.dim(0), width / entry.groupSize] else {
                throw BasaltError.weightsCorrupted(path: path, reason: "invalid nested4 embedding bucket")
            }
            components.remove(base + "_codes")
            components.remove(base + "_scales")
            slices.append(LAMQCodebooks.decodeLloydMax(
                codes: codes, scales: scales, shape: [codes.dim(0), width], bits: bits, groupSize: entry.groupSize, dtype: dtype))
        }
        return concatenated(slices, axis: 0)
    }
}
