import BasaltCore
import Foundation
import MLX
import MLXLMCommon

extension MACaQLayerSpec {
    private static let knownKeys = Set(CodingKeys.allCases.map(\.rawValue))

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
        let vq = try MACaQV1Codebook.decodeVQFields(decoder, allowedKeys: Self.knownKeys)
        vqLayout = vq.layout
        vectorDim = vq.vectorDim
        numCodebooks = vq.numCodebooks
        vqSignBits = vq.signBits
        let path = decoder.codingPath.last?.stringValue ?? "MACaQ"
        let inManifestModules = decoder.codingPath.contains { $0.stringValue == "modules" }
        if codebookSize != nil, vqLayout == nil, inManifestModules {
            try MACaQNativeLoader.validateBaseSpec(self, path: path)
        } else {
            try MACaQNativeLoader.validateSpec(self, path: path)
        }
    }

    package func placeholderWeightWords(columns: Int) -> Int {
        guard codebookSize != nil else { return (columns * bits) / 32 }
        return (try? resolvedVQLayout.physicalWordsPerRow(columns: columns)) ?? ((columns * bits) / 32)
    }

    package func placeholderCodebook(experts: Int? = nil) -> MLXArray? {
        guard let entries = codebookSize else { return nil }
        let shape = resolvedVQLayout.codebookShape(
            entries: entries,
            experts: perExpertCodebook == true ? experts : nil)
        return MLXArray.zeros(shape, dtype: .bfloat16)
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
    private static let knownKeys = Set(CodingKeys.allCases.map(\.rawValue))

    package init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        version = try c.decode(Int.self, forKey: .version)
        alpha = try c.decode(Float.self, forKey: .alpha)
        moeBPW = try c.decodeIfPresent(Double.self, forKey: .moeBPW)
        let topVQ = try MACaQV1Codebook.decodeVQFields(decoder, allowedKeys: Self.knownKeys)
        var decoded = try c.decode([String: MACaQLayerSpec].self, forKey: .modules)
        try MACaQV1Codebook.applyTopLevelVQ(topVQ, to: &decoded)
        vqLayout = topVQ.layout
        vectorDim = topVQ.vectorDim
        numCodebooks = topVQ.numCodebooks
        vqSignBits = topVQ.signBits
        modules = decoded
    }

    var codebooks: [String: MACaQLayerSpec] {
        modules.filter { $0.value.codebookSize != nil }
    }
}

extension MACaQNativeLoader {
    static func validateBaseSpec(_ spec: MACaQLayerSpec, path: String) throws(BasaltError) {
        try MACaQLayerSpec.validateMode(spec.mode, bits: spec.bits, groupSize: spec.groupSize, path: path)
        guard spec.hadamardBlock > 0, (spec.hadamardBlock & (spec.hadamardBlock - 1)) == 0,
              [2, 3, 4, 8].contains(spec.bits), [32, 64, 128].contains(spec.groupSize) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "invalid MACaQ spec (block=\(spec.hadamardBlock), bits=\(spec.bits), group=\(spec.groupSize))")
        }
        let hasLevels = spec.levels == true || spec.perExpertLevels == true
        if hasLevels {
            guard spec.bits == 4, spec.quantizationMode == .affine, spec.codebookSize == nil else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "invalid MACaQ learned-levels spec (bits=\(spec.bits), mode=\(spec.mode))")
            }
        }
    }

    static func validateSpec(_ spec: MACaQLayerSpec, path: String) throws(BasaltError) {
        try validateBaseSpec(spec, path: path)
        if let cbSize = spec.codebookSize {
            let layout = spec.resolvedVQLayout
            guard spec.mode == QuantizationMode.affine.rawValue, isValidVQBits(spec.bits, for: layout) else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "invalid MACaQ vector codebook spec (layout=\(layout.rawValue), codebook_size=\(cbSize), bits=\(spec.bits), mode=\(spec.mode))")
            }
            try layout.validateManifestFields(
                vectorDim: spec.vectorDim,
                numCodebooks: spec.numCodebooks,
                signBits: spec.vqSignBits,
                codebookSize: cbSize,
                path: path)
        } else {
            guard spec.perExpertCodebook != true,
                  spec.vqLayout == nil, spec.vectorDim == nil,
                  spec.numCodebooks == nil, spec.vqSignBits == nil else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "MACaQ VQ metadata requires codebook_size")
            }
        }
    }

    private static func isValidVQBits(_ bits: Int, for layout: MACaQVQLayout) -> Bool {
        switch layout {
        case .singleU16, .residual2x8, .dim2U8: bits == 4
        case .singleU8: bits == 2 || bits == 4
        case .sign4U8, .sign4U9: bits == 3 || bits == 4
        }
    }
}

enum MACaQV1Codebook {
    typealias Tensor = ModelInspector.Tensor

    struct VQFields {
        let layout: MACaQVQLayout?
        let vectorDim: Int?
        let numCodebooks: Int?
        let signBits: Int?

        var hasAnyField: Bool {
            layout != nil || vectorDim != nil || numCodebooks != nil || signBits != nil
        }
    }

    private struct DynamicKey: CodingKey {
        var stringValue: String
        var intValue: Int?

        init?(stringValue: String) {
            self.stringValue = stringValue
        }

        init?(intValue: Int) {
            self.stringValue = "\(intValue)"
            self.intValue = intValue
        }
    }

    private enum Field: String, CodingKey, CaseIterable {
        case layout = "vq_layout"
        case dimension = "vector_dim"
        case count = "num_codebooks"
        case signBits = "vq_sign_bits"
    }

    static func isVQTag(_ key: String) -> Bool {
        let lower = key.lowercased()
        return lower == "vq" || lower.hasPrefix("vq_") || lower.hasSuffix("_vq")
            || lower.contains("codebook") || lower.contains("vector_dim") || lower.contains("sign_bit")
    }

    static func decodeVQFields(_ decoder: any Decoder, allowedKeys: Set<String>) throws -> VQFields {
        let raw = try decoder.container(keyedBy: DynamicKey.self)
        for key in raw.allKeys where !allowedKeys.contains(key.stringValue) && isVQTag(key.stringValue) {
            throw BasaltError.modelConfigurationInvalid(
                path: key.stringValue,
                reason: "unknown MACaQ VQ metadata tag '\(key.stringValue)'")
        }
        let c = try decoder.container(keyedBy: Field.self)
        var layout: MACaQVQLayout?
        if c.contains(.layout) {
            let text = try c.decode(String.self, forKey: .layout)
            guard let parsed = MACaQVQLayout(rawValue: text) else {
                throw BasaltError.modelConfigurationInvalid(
                    path: Field.layout.rawValue,
                    reason: "unsupported MACaQ vq_layout '\(text)'")
            }
            layout = parsed
        }
        let dim = c.contains(.dimension) ? try c.decode(Int.self, forKey: .dimension) : nil
        let count = c.contains(.count) ? try c.decode(Int.self, forKey: .count) : nil
        let sign = c.contains(.signBits) ? try c.decode(Int.self, forKey: .signBits) : nil
        return VQFields(layout: layout, vectorDim: dim, numCodebooks: count, signBits: sign)
    }

    static func applyTopLevelVQ(
        _ top: VQFields,
        to modules: inout [String: MACaQLayerSpec]
    ) throws(BasaltError) {
        let hasVQ = modules.values.contains { $0.codebookSize != nil }
        if top.hasAnyField {
            guard hasVQ else {
                throw .modelConfigurationInvalid(
                    path: MACaQNativeLoader.configKey,
                    reason: "top-level VQ metadata requires at least one VQ module")
            }
            let topLayout = top.layout ?? .singleU16
            let checkSign = topLayout.isSigned ? (top.signBits ?? topLayout.signBits) : top.signBits
            try topLayout.validateManifestFields(
                vectorDim: top.vectorDim,
                numCodebooks: top.numCodebooks,
                signBits: checkSign,
                codebookSize: nil,
                path: MACaQNativeLoader.configKey)
        }
        for (name, existing) in modules where existing.codebookSize != nil {
            var spec = existing
            spec.vqLayout = try mergeField(top.layout, existing.vqLayout, field: "vq_layout", path: name)
            spec.vectorDim = try mergeField(top.vectorDim, existing.vectorDim, field: "vector_dim", path: name)
            spec.numCodebooks = try mergeField(top.numCodebooks, existing.numCodebooks, field: "num_codebooks", path: name)
            spec.vqSignBits = try mergeField(top.signBits, existing.vqSignBits, field: "vq_sign_bits", path: name)
            try MACaQNativeLoader.validateSpec(spec, path: name)
            modules[name] = spec
        }
    }

    private static func mergeField<T: Equatable>(
        _ top: T?, _ module: T?, field: String, path: String
    ) throws(BasaltError) -> T? {
        if let top, let module, top != module {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "conflicting top-level and module \(field) (\(top) vs \(module))")
        }
        return module ?? top
    }
}

extension MACaQV1Codebook {
    private static func tagged(_ fields: [String: Any]) -> Bool {
        fields.keys.contains(where: isVQTag)
    }

    static func detect(
        _ raw: [String: Any], at directory: URL?, bytes: Int64
    ) throws(BasaltError) -> DetectedSourceCheckpoint? {
        let modules = raw["modules"] as? [String: Any] ?? [:]
        let hasVQ = modules.values.contains { value in
            guard let fields = value as? [String: Any] else { return false }
            return tagged(fields)
        }
        guard hasVQ || tagged(raw) else { return nil }
        guard let data = try? JSONSerialization.data(withJSONObject: raw),
              let manifest = try? JSONDecoder().decode(MACaQNativeLoader.Manifest.self, from: data),
              manifest.version == 1 else {
            throw .modelConfigurationInvalid(path: MACaQNativeLoader.configKey, reason: "invalid MACaQ codebook metadata")
        }
        let vq = manifest.codebooks
        guard let layer = vq.values.max(by: { lhs, rhs in
            let lKey = (lhs.resolvedVQLayout == .singleU16 ? 0 : 1, lhs.codebookSize ?? 0, lhs.groupSize, lhs.resolvedVQLayout.rawValue)
            let rKey = (rhs.resolvedVQLayout == .singleU16 ? 0 : 1, rhs.codebookSize ?? 0, rhs.groupSize, rhs.resolvedVQLayout.rawValue)
            return lKey < rKey
        }), let size = layer.codebookSize else { return nil }
        let measured = if let directory { try measure(vq, in: directory) } else { nil as Double? }
        let layout = layer.resolvedVQLayout
        if layout == .singleU16 {
            let target = QuantizationTarget.macaqVectorCodebook(codebookSize: size, groupSize: layer.groupSize)
            return DetectedSourceCheckpoint(
                format: target.specString, effectiveBPW: measured ?? target.effectiveBitsPerWeight,
                totalBytes: bytes, requiresCanonicalDecode: true)
        }
        let target = QuantizationTarget.macaqVectorCodebookV2(layout: layout, groupSize: layer.groupSize)
        return DetectedSourceCheckpoint(
            format: target.specString,
            effectiveBPW: measured ?? target.effectiveBitsPerWeight,
            totalBytes: bytes,
            requiresCanonicalDecode: true)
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
        var bytes: UInt64 = 0
        var count: UInt64 = 0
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
        return Double(bytes) * 8.0 / Double(count)
    }
}

extension MACaQV1Codebook {
    struct Storage {
        let count: UInt64
        private(set) var bytes: UInt64 = 0

        init(path: String, spec: MACaQLayerSpec, tensors: [String: Tensor]) throws(BasaltError) {
            try MACaQNativeLoader.validateSpec(spec, path: path)
            let layout = spec.resolvedVQLayout
            let dims = try Self.resolveDimensions(path: path, spec: spec, layout: layout, tensors: tensors)
            let expertShape = Array(dims.leading.dropLast())
            guard !expertShape.isEmpty || (spec.perExpertPreScale != true && spec.perExpertCodebook != true) else {
                throw .modelConfigurationInvalid(path: path, reason: "per-expert tensors require expert weights")
            }
            count = try Self.productU64(dims.leading + [dims.columns], path: path)
            try addCodes(tensors, path + ".weight", leading: dims.leading, columns: dims.columns, layout: layout)
            try add(tensors, path + ".scales", shape: dims.leading + [dims.numGroups])
            let cbShape = layout.codebookShape(entries: dims.entries, experts: spec.perExpertCodebook == true ? expertShape.first : nil)
            try add(tensors, path + ".codebook", shape: cbShape)
            let pre = spec.perExpertPreScale == true ? expertShape : []
            try add(tensors, path + ".pre_scale", shape: pre + [dims.columns])
            try Self.validateFlags(spec, path: path, tensors: tensors)
            for suffix in [".bias", ".row_scale"] where tensors[path + suffix] != nil {
                try add(tensors, path + suffix, shape: dims.leading)
            }
        }

        private static func resolveDimensions(
            path: String, spec: MACaQLayerSpec, layout: MACaQVQLayout, tensors: [String: Tensor]
        ) throws(BasaltError) -> (leading: [Int], columns: Int, numGroups: Int, entries: Int) {
            guard let entries = spec.codebookSize,
                  let weight = tensors[path + ".weight"],
                  let scales = tensors[path + ".scales"],
                  let preScale = tensors[path + ".pre_scale"],
                  (2 ... 3).contains(weight.shape.count),
                  scales.shape.count == weight.shape.count,
                  weight.shape.allSatisfy({ $0 > 0 && $0 <= Int(Int32.max) }),
                  scales.shape.allSatisfy({ $0 > 0 && $0 <= Int(Int32.max) }) else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid MACaQ VQ tensor dimensions")
            }
            let leading = Array(weight.shape.dropLast())
            guard Array(scales.shape.dropLast()) == leading, let numGroups = scales.shape.last else {
                throw .modelConfigurationInvalid(path: path, reason: "MACaQ VQ scales leading shape mismatch")
            }
            let (columns, colOv) = numGroups.multipliedReportingOverflow(by: spec.groupSize)
            guard !colOv, columns > 0, columns <= Int(Int32.max),
                  columns.isMultiple(of: layout.vectorDim),
                  columns.isMultiple(of: spec.hadamardBlock),
                  preScale.shape.last == columns else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid MACaQ VQ input width")
            }
            let expectedWords = try layout.physicalWordsPerRow(columns: columns)
            guard weight.shape.last == expectedWords else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "MACaQ VQ weight words \(weight.shape.last ?? 0) != expected \(expectedWords) for \(layout.rawValue)")
            }
            return (leading, columns, numGroups, entries)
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

        private static func productU64(_ shape: [Int], path: String) throws(BasaltError) -> UInt64 {
            var elements: UInt64 = 1
            for dimension in shape {
                guard dimension > 0 else {
                    throw .modelConfigurationInvalid(path: path, reason: "MACaQ VQ non-positive dimension")
                }
                let (next, overflow) = elements.multipliedReportingOverflow(by: UInt64(dimension))
                guard !overflow, next > 0 else {
                    throw .modelConfigurationInvalid(path: path, reason: "MACaQ VQ element count overflow")
                }
                elements = next
            }
            return elements
        }

        private mutating func addCodes(
            _ tensors: [String: Tensor], _ name: String, leading: [Int], columns: Int, layout: MACaQVQLayout
        ) throws(BasaltError) {
            guard let tensor = tensors[name], tensor.dtype == "U32",
                  tensor.begin >= 0, tensor.end >= tensor.begin else {
                throw .modelConfigurationInvalid(path: name, reason: "missing or incompatible MACaQ VQ code tensor")
            }
            let expected = try layout.checkedCodeBytes(leadingShape: leading, columns: columns)
            let (total, overflow) = bytes.addingReportingOverflow(expected)
            guard !overflow, UInt64(tensor.byteSpan) == expected else {
                throw .modelConfigurationInvalid(path: name, reason: "incorrect MACaQ VQ code byte count")
            }
            bytes = total
        }

        private mutating func add(
            _ tensors: [String: Tensor], _ name: String, shape: [Int]
        ) throws(BasaltError) {
            guard let tensor = tensors[name], tensor.shape == shape, tensor.begin >= 0, tensor.end >= tensor.begin,
                  ["BF16", "F16", "F32"].contains(tensor.dtype) else {
                throw .modelConfigurationInvalid(path: name, reason: "missing or incompatible MACaQ VQ tensor")
            }
            let width = tensor.dtype == "F32" ? 4 : 2
            let expected = try Self.productU64(shape + [width], path: name)
            let (total, overflow) = bytes.addingReportingOverflow(expected)
            guard !overflow, UInt64(tensor.byteSpan) == expected else {
                throw .modelConfigurationInvalid(path: name, reason: "incorrect MACaQ VQ byte count")
            }
            bytes = total
        }
    }
}
