import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension MACaQLayerSpec {
    package init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        bits = try c.decode(Int.self, forKey: .bits)
        groupSize = try c.decode(Int.self, forKey: .groupSize)
        mode = try c.decode(String.self, forKey: .mode)
        hadamardBlock = try c.decode(Int.self, forKey: .hadamardBlock)
        perExpertPreScale = try c.decodeIfPresent(Bool.self, forKey: .perExpertPreScale)
        scaleDType = try c.decodeIfPresent(String.self, forKey: .scaleDType)
        hasBias = try c.decodeIfPresent(Bool.self, forKey: .hasBias)
        levels = try c.decodeIfPresent(Bool.self, forKey: .levels)
        perExpertLevels = try c.decodeIfPresent(Bool.self, forKey: .perExpertLevels)
        codebookSize = try c.decodeIfPresent(Int.self, forKey: .codebookSize)
        perExpertCodebook = try c.decodeIfPresent(Bool.self, forKey: .perExpertCodebook)
        try MACaQV1Codebook.validateLayout(decoder, hasTable: codebookSize != nil)
        try MACaQNativeLoader.validateSpec(self, path: decoder.codingPath.last?.stringValue ?? "MACaQ")
    }

    static func validateMode(_ mode: String, bits: Int, groupSize: Int, path: String) throws(BasaltError) {
        guard mode == QuantizationMode.affine.rawValue
            || (mode == QuantizationMode.mxfp4.rawValue && bits == 4 && groupSize == 32) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported MACaQ mode '\(mode)' for \(bits) bits and group \(groupSize)")
        }
    }

    static func validateModes(_ modules: [String: [String: Any]]) throws(BasaltError) {
        for (name, spec) in modules {
            guard let raw = spec["mode"] else { continue }
            guard let mode = raw as? String,
                  let bits = (spec["bits"] ?? 4) as? Int,
                  let group = (spec["group_size"] ?? 32) as? Int else {
                throw .modelConfigurationInvalid(path: name, reason: "invalid MACaQ mode")
            }
            try validateMode(mode, bits: bits, groupSize: group, path: name)
        }
    }
}

extension MACaQNativeLoader.Manifest {
    package init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        version = try c.decode(Int.self, forKey: .version)
        alpha = try c.decode(Float.self, forKey: .alpha)
        moeBPW = try c.decodeIfPresent(Double.self, forKey: .moeBPW)
        modules = try c.decode([String: MACaQLayerSpec].self, forKey: .modules)
        try MACaQV1Codebook.validateLayout(decoder, hasTable: modules.values.contains { $0.codebookSize != nil })
    }

    var codebooks: [String: MACaQLayerSpec] {
        modules.filter { $0.value.codebookSize != nil }
    }
}

enum MACaQV1Codebook {
    typealias Tensor = ModelInspector.Tensor

    private enum Field: String, CodingKey, CaseIterable {
        case layout = "vq_layout"
        case dimension = "vector_dim"
        case count = "num_codebooks"
    }

    static func validateLayout(_ decoder: any Decoder, hasTable: Bool) throws {
        let c = try decoder.container(keyedBy: Field.self)
        for key in c.allKeys {
            let valid = switch key {
            case .layout: try c.decode(String.self, forKey: key) == "single_u16"
            case .dimension: try c.decode(Int.self, forKey: key) == VectorCodebookMetal.vectorDim
            case .count: try c.decode(Int.self, forKey: key) == 1
            }
            guard valid, hasTable else {
                throw DecodingError.dataCorruptedError(forKey: key, in: c, debugDescription: "Unsupported MACaQ v1 \(key.stringValue)")
            }
        }
    }

    private static func tagged(_ fields: [String: Any]) -> Bool {
        Field.allCases.contains { fields[$0.rawValue] != nil }
    }

    static func detect(
        _ raw: [String: Any], at directory: URL?, bytes: Int64
    ) throws(BasaltError) -> DetectedSourceCheckpoint? {
        let modules = raw["modules"] as? [String: Any] ?? [:]
        let hasVQ = modules.values.contains { value in
            guard let fields = value as? [String: Any] else { return false }
            return tagged(fields) || fields["codebook_size"] != nil || fields["per_expert_codebook"] != nil
        }
        guard hasVQ || tagged(raw) else { return nil }
        guard let data = try? JSONSerialization.data(withJSONObject: raw),
              let manifest = try? JSONDecoder().decode(MACaQNativeLoader.Manifest.self, from: data),
              manifest.version == 1 else {
            throw .modelConfigurationInvalid(path: MACaQNativeLoader.configKey, reason: "invalid MACaQ v1 codebook metadata")
        }
        let vq = manifest.codebooks
        guard let layer = vq.values.max(by: { ($0.codebookSize ?? 0, $0.groupSize) < ($1.codebookSize ?? 0, $1.groupSize) }),
              let size = layer.codebookSize else { return nil }
        let target = QuantizationTarget.macaqVectorCodebook(codebookSize: size, groupSize: layer.groupSize)
        let measured = if let directory { try measure(vq, in: directory) } else { nil as Double? }
        return DetectedSourceCheckpoint(
            format: target.specString, effectiveBPW: measured ?? target.effectiveBitsPerWeight,
            totalBytes: bytes, requiresCanonicalDecode: true)
    }

    static func measure(
        _ modules: [String: MACaQLayerSpec], in directory: URL
    ) throws(BasaltError) -> Double? {
        guard !modules.isEmpty else { return nil }
        let selected = BaseConfiguration.PerLayerQuantization.selectedWeightShardURLs(in: directory)
        guard selected.unsafeIndexed.isEmpty else {
            throw .modelConfigurationInvalid(path: directory.path, reason: "unsafe MACaQ shard path")
        }
        guard !selected.urls.isEmpty else { return nil }
        var tensors: [String: Tensor] = [:]
        for shard in selected.urls {
            let url = shard.resolvingSymlinksInPath()
            let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? 0
            guard case .success(let header) = ModelInspector.readSafetensors(at: url, fileSize: size) else {
                throw .modelConfigurationInvalid(path: shard.path, reason: "unreadable MACaQ shard header")
            }
            for (key, tensor) in header.tensors {
                guard tensors.updateValue(tensor, forKey: key) == nil else {
                    throw .modelConfigurationInvalid(path: shard.path, reason: "duplicate tensor \(key)")
                }
            }
        }
        return try bitsPerWeight(modules, tensors: tensors)
    }

    static func bitsPerWeight(
        _ modules: [String: MACaQLayerSpec], tensors: [String: Tensor]
    ) throws(BasaltError) -> Double {
        var seen = Set<String>()
        var bytes = 0
        var count = 0
        for (name, spec) in modules {
            let matches = LayerPathCandidates.candidates(for: name).filter { tensors[$0 + ".weight"] != nil }
            guard !name.isEmpty, matches.count == 1, let path = matches.first, seen.insert(path).inserted else {
                throw BasaltError.modelConfigurationInvalid(path: name, reason: "missing or ambiguous MACaQ code tensor")
            }
            let layer = try Storage(path: path, spec: spec, tensors: tensors)
            let (newBytes, overBytes) = bytes.addingReportingOverflow(layer.bytes)
            let (newCount, overCount) = count.addingReportingOverflow(layer.count)
            guard !overBytes, !overCount else {
                throw .modelConfigurationInvalid(path: path, reason: "MACaQ VQ storage overflow")
            }
            bytes = newBytes
            count = newCount
        }
        guard count > 0 else {
            throw .modelConfigurationInvalid(path: MACaQNativeLoader.configKey, reason: "empty VQ module set")
        }
        return Double(bytes) * 8 / Double(count)
    }
}

extension MACaQV1Codebook {
    struct Storage {
        let count: Int
        private(set) var bytes = 0

        init(path: String, spec: MACaQLayerSpec, tensors: [String: Tensor]) throws(BasaltError) {
            try MACaQNativeLoader.validateSpec(spec, path: path)
            guard let entries = spec.codebookSize, let weight = tensors[path + ".weight"],
                  let words = weight.shape.last, (2...3).contains(weight.shape.count),
                  weight.shape.allSatisfy({ $0 > 0 && $0 <= Int(Int32.max) }) else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid MACaQ VQ weight dimensions")
            }
            let columns = words * (2 * VectorCodebookMetal.vectorDim)
            guard columns <= Int(Int32.max), columns.isMultiple(of: spec.groupSize),
                  columns.isMultiple(of: spec.hadamardBlock) else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid MACaQ VQ input width")
            }
            let leading = Array(weight.shape.dropLast())
            let expertShape = Array(leading.dropLast())
            guard !expertShape.isEmpty || (spec.perExpertPreScale != true && spec.perExpertCodebook != true) else {
                throw .modelConfigurationInvalid(path: path, reason: "per-expert tensors require expert weights")
            }
            count = try Self.product(leading + [columns], path: path)
            try add(tensors, path + ".weight", shape: weight.shape, codes: true)
            try add(tensors, path + ".scales", shape: leading + [columns / spec.groupSize])
            let tables = spec.perExpertCodebook == true ? expertShape : []
            try add(tensors, path + ".codebook", shape: tables + [entries, VectorCodebookMetal.vectorDim])
            let pre = spec.perExpertPreScale == true ? expertShape : []
            try add(tensors, path + ".pre_scale", shape: pre + [columns])
            try Self.validateFlags(spec, path: path, tensors: tensors)
            for suffix in [".bias", ".row_scale"] where tensors[path + suffix] != nil {
                try add(tensors, path + suffix, shape: leading)
            }
        }

        private static func validateFlags(
            _ spec: MACaQLayerSpec, path: String, tensors: [String: Tensor]
        ) throws(BasaltError) {
            let hasBias = tensors[path + ".bias"] != nil
            guard (spec.hasBias ?? hasBias) == hasBias, tensors[path + ".biases"] == nil, tensors[path + ".levels"] == nil,
                  tensors[path + ".row_scale"] == nil || tensors[path + ".weight"]?.shape.count == 2 else {
                throw .modelConfigurationInvalid(path: path, reason: "incompatible MACaQ VQ side tensors")
            }
            if let declared = spec.scaleDType {
                let types: [String: DType] = ["BF16": .bfloat16, "F16": .float16, "F32": .float32]
                guard let dtype = tensors[path + ".scales"]?.dtype, let type = types[dtype], declared == "\(type)" else {
                    throw .modelConfigurationInvalid(path: path, reason: "inconsistent MACaQ VQ scale_dtype")
                }
            }
        }

        private static func product(_ shape: [Int], path: String) throws(BasaltError) -> Int {
            var elements = 1
            for dimension in shape {
                let (next, overflow) = elements.multipliedReportingOverflow(by: dimension)
                guard !overflow, next > 0 else {
                    throw .modelConfigurationInvalid(path: path, reason: "MACaQ VQ element count overflow")
                }
                elements = next
            }
            return elements
        }

        private mutating func add(
            _ tensors: [String: Tensor], _ name: String, shape: [Int], codes: Bool = false
        ) throws(BasaltError) {
            guard let tensor = tensors[name], tensor.shape == shape, tensor.begin >= 0, tensor.end >= tensor.begin,
                  codes ? tensor.dtype == "U32" : ["BF16", "F16", "F32"].contains(tensor.dtype) else {
                throw .modelConfigurationInvalid(path: name, reason: "missing or incompatible MACaQ VQ tensor")
            }
            let width = codes || tensor.dtype == "F32" ? 4 : 2
            let expected = try Self.product(shape + [width], path: name)
            let (total, overflow) = bytes.addingReportingOverflow(expected)
            guard !overflow, tensor.byteSpan == expected else {
                throw .modelConfigurationInvalid(path: name, reason: "incorrect MACaQ VQ byte count")
            }
            bytes = total
        }
    }
}
