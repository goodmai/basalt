import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct LAMQPackedLoader {
    let manifest: LAMQPackedManifest
    let dtype: DType

    static func metadata(_ fields: [String: Any]) -> [String: Any]? {
        guard let meta = fields[LAMQUniversalConverter.configKey] as? [String: Any],
              meta["format"] as? String == LAMQUniversalConverter.formatIdentifier,
              let target = meta["target"] as? String,
              let parsed = try? QuantizationTarget.parse(target),
              let spec = try? LAMQUniversalConverter.targetSpec(for: parsed),
              spec.targetString == target else { return nil }
        return meta
    }

    init?(_ fields: [String: Any], data: Data?) throws {
        guard let rawMeta = fields[LAMQUniversalConverter.configKey], !(rawMeta is NSNull) else { return nil }
        let name = LAMQUniversalConverter.manifestFileName
        guard let meta = Self.metadata(fields) else {
            throw BasaltError.modelConfigurationInvalid(path: name, reason: "unsupported or corrupt LAMQ configuration")
        }
        guard fields["quantization"] == nil, fields["quantization_config"] == nil,
              meta["manifest"] as? String == name, let data else {
            throw BasaltError.modelConfigurationInvalid(path: name, reason: "missing or conflicting LAMQ configuration")
        }
        let decoded = try LAMQUniversalConverter.packedManifest(data, path: name)
        guard Self.matchesMetadata(decoded, meta: meta) else {
            throw BasaltError.modelConfigurationInvalid(path: name, reason: "inconsistent LAMQ manifest")
        }
        manifest = decoded
        dtype = HFBlockFP8NativeLoader.resolveTargetDType(from: fields)
    }

    private static func matchesMetadata(_ decoded: LAMQPackedManifest, meta: [String: Any]) -> Bool {
        decoded.format == meta["format"] as? String
            && decoded.target == meta["target"] as? String
            && decoded.method == meta["method"] as? String
            && decoded.bits == meta["bits"] as? Int
            && decoded.embedBuckets == meta["embed_buckets"] as? Bool
            && decoded.groupSize == 64
            && decoded.quantPlan == meta["quant_plan"] as? String
            && !decoded.layers.isEmpty
    }

    static func manifestURL(in directory: URL, fields: [String: Any]) -> URL? {
        guard metadata(fields) != nil else { return nil }
        return directory.appending(component: LAMQUniversalConverter.manifestFileName)
    }

    func prepare(
        _ raw: [String: MLXArray], metadata: [String: String], model: any LanguageModel, headersOnly: Bool
    ) throws -> [String: MLXArray] {
        var unpacked = raw
        var components = Set(raw.keys.filter { $0.contains(".lamq_") })
        for (path, entry) in manifest.layers {
            let (codes, scales) = try validate(path, entry: entry, raw: raw)
            components.remove(path + ".lamq_codes")
            components.remove(path + ".lamq_scales")
            unpacked.removeValue(forKey: path + ".lamq_codes")
            unpacked.removeValue(forKey: path + ".lamq_scales")
            let key = path + ".weight"
            if !Self.usesPackedLinear(entry, path: path, model: model) {
                let dense: MLXArray
                if headersOnly {
                    dense = MLXArray.zeros(entry.shape, dtype: dtype)
                } else {
                    dense = try LAMQCodebooks.decodeLinear(codes: codes, scales: scales, entry: entry, dtype: dtype)
                    eval(dense)
                }
                unpacked[key] = dense
                continue
            }
            let trellis = entry.method == "rtr"
            let packed = trellis
                ? contiguous(codes).view(dtype: .uint32).reshaped([entry.shape[0], entry.shape[1] / 8])
                : LAMQPackedLinear.packPlanes(codes)
            let groups = scales.asType(.float32).reshaped([entry.shape[0], -1])
            let signs = LAMQCodebooks.rhtSigns(length: entry.shape[1], seed: entry.seed)
            if !headersOnly { eval(packed, groups, signs) }
            unpacked[key] = packed
            unpacked[path + ".lamq_scales"] = groups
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

    private static func usesPackedLinear(_ entry: LAMQLayerEntry, path: String, model: any LanguageModel) -> Bool {
        guard entry.shape.count == 2,
              entry.bits == 4,
              entry.method == "nested4" || entry.method == "rtr",
              let columns = entry.shape.last,
              entry.rhtBlock == LAMQNestedMultiRateWeights.bestRHTBlock(for: columns),
              entry.method == "nested4" || entry.groupSize == entry.rhtBlock else { return false }
        return !HFBlockFP8NativeLoader.usesRawLinearWeight(path: path, model: model)
    }

    private func validate(
        _ path: String, entry: LAMQLayerEntry, raw: [String: MLXArray]
    ) throws -> (MLXArray, MLXArray) {
        let bias = raw[path + ".bias"]
        let biasShapeValid = bias.map { $0.shape == Array(entry.shape.dropLast()) } ?? true
        guard entry.hasBias == (bias != nil), biasShapeValid,
              raw[path + ".weight"] == nil, raw[path + ".lamq_signs"] == nil,
              let codes = raw[path + ".lamq_codes"], let scales = raw[path + ".lamq_scales"],
              entry.matches(codes: codes, scales: scales) else {
            throw BasaltError.weightsCorrupted(path: path, reason: "invalid LAMQ projection or packed layout")
        }
        return (codes, scales)
    }

    private func install(_ weights: [String: MLXArray], in model: any LanguageModel) throws {
        let leaves = Dictionary(model.leafModules().flattened(), uniquingKeysWith: { first, _ in first })
        var updates: [(String, Module)] = []
        for key in weights.keys.sorted() where key.hasSuffix(".lamq_signs") {
            let path = String(key.dropLast(".lamq_signs".count))
            let trellis = manifest.method == "rtr"
            guard let linear = leaves[path] as? Linear,
                  let codes = weights[path + ".weight"], codes.dtype == .uint32,
                  let scales = weights[path + ".lamq_scales"], let signs = weights[key],
                  linear.shape.1.isMultiple(of: 8), codes.shape == [linear.shape.0, linear.shape.1 / 8],
                  signs.shape == [linear.shape.1] else {
                throw BasaltError.weightsCorrupted(path: path, reason: "LAMQ layer does not match model")
            }
            let block = LAMQNestedMultiRateWeights.bestRHTBlock(for: linear.shape.1)
            guard scales.shape == [linear.shape.0, trellis ? linear.shape.1 / block : 1] else {
                throw BasaltError.weightsCorrupted(path: path, reason: "LAMQ group scales do not match model")
            }
            updates.append((path, LAMQPackedLinear(
                weight: codes, scales: scales, signs: signs, block: block, bias: linear.bias, trellis: trellis)))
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
            throw BasaltError.weightsCorrupted(path: path, reason: "invalid LAMQ embedding metadata")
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
                throw BasaltError.weightsCorrupted(path: path, reason: "invalid LAMQ embedding bucket")
            }
            components.remove(base + "_codes")
            components.remove(base + "_scales")
            slices.append(LAMQCodebooks.decodeLloydMax(
                codes: codes, scales: scales, shape: [codes.dim(0), width], bits: bits, groupSize: entry.groupSize, dtype: dtype))
        }
        return concatenated(slices, axis: 0)
    }
}
