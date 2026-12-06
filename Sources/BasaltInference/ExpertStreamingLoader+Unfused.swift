import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

struct RenamedPlaceholder: Sendable {
    let newKey: String
    let itemSize: Int
}

extension ExpertPlan {
    struct RawContext {
        let shards: [SafetensorsShard]
        let rawIndex: [String: (shard: Int, key: String)]
        let rawWeights: [String: MLXArray]
    }

    mutating func addUnfused(
        _ path: String,
        experts: Int,
        context: RawContext,
        quantization: LayerQuant?
    ) throws(BasaltError) {
        guard let candidate = Qwen35MoEUnfusedLoader.candidateUnfusedPrefixes(for: path),
              let prefix = candidate.prefixes.first(where: {
                  context.rawIndex["\($0).experts.0.\(candidate.projection).weight"] != nil
              }) else {
            throw .inferenceError(
                "expert streaming: \(path).weight is rewritten by the model's sanitize, so it cannot be read in place; convert the checkpoint with mlx-lm first")
        }
        let proj = candidate.projection
        guard let weight = try unfusedTensor(
            path: path, prefix: prefix, projection: proj, suffix: "weight", experts: experts, context: context) else {
            throw .inferenceError("expert streaming: the checkpoint has no unfused expert weight for \(path)")
        }
        var layout = ExpertLayout(path: path, numExperts: experts, weight: weight)
        layout.scales = try unfusedTensor(
            path: path, prefix: prefix, projection: proj, suffix: "scales", experts: experts, context: context)
        layout.biases = try unfusedTensor(
            path: path, prefix: prefix, projection: proj, suffix: "biases", experts: experts, context: context)
        layout.bias = try unfusedTensor(
            path: path, prefix: prefix, projection: proj, suffix: "bias", experts: experts, context: context)
        layout.globalScales = try unfusedGlobalScales(
            path: path, prefix: prefix, projection: proj, experts: experts, context: context)
        if layout.scales != nil {
            guard let config = quantization else {
                throw .inferenceError("expert streaming: \(path) is quantized without a quantization config this build can stream")
            }
            if layout.globalScales != nil && config.mode != .nvfp4 {
                throw .inferenceError("expert streaming: \(path).global_scale is only supported for nvfp4 mode")
            }
            layout.quantization = config
        }
        layouts.append(layout)
    }

    private mutating func unfusedTensor(
        path: String,
        prefix: String,
        projection: String,
        suffix: String,
        experts: Int,
        context: RawContext
    ) throws(BasaltError) -> ExpertTensor? {
        guard context.rawIndex["\(prefix).experts.0.\(projection).\(suffix)"] != nil else { return nil }
        var slices: [ExpertSlice] = []
        slices.reserveCapacity(experts)
        var expectedBytes: Int?
        var expectedShape: [Int]?
        var expectedDType: DType?
        for idx in 0 ..< experts {
            let key = "\(prefix).experts.\(idx).\(projection).\(suffix)"
            guard let loc = context.rawIndex[key],
                  let arr = context.rawWeights[key],
                  let span = context.shards[loc.shard].span(of: loc.key),
                  span.length == Int64(arr.nbytes) else {
                throw .inferenceError("expert streaming: \(key) is missing or disagrees with its safetensors header")
            }
            if let expectedBytes, arr.nbytes != expectedBytes || arr.shape != expectedShape || arr.dtype != expectedDType {
                throw .inferenceError("expert streaming: \(key) has inconsistent expert geometry for \(path)")
            }
            expectedBytes = arr.nbytes
            expectedShape = arr.shape
            expectedDType = arr.dtype
            slices.append(ExpertSlice(file: loc.shard, offset: span.offset))
            if suffix == "weight", idx == 0 {
                renamedPlaceholders[loc.shard, default: [:]][loc.key] = RenamedPlaceholder(
                    newKey: "\(path).weight", itemSize: arr.itemSize)
            } else {
                dropped[loc.shard, default: []].insert(loc.key)
            }
        }
        guard let first = slices.first, let bytes = expectedBytes, let shape = expectedShape, let dtype = expectedDType else {
            return nil
        }
        return ExpertTensor(file: first.file, offset: first.offset, expertBytes: bytes, shape: shape, dtype: dtype, slices: slices)
    }

    private mutating func unfusedGlobalScales(
        path: String,
        prefix: String,
        projection: String,
        experts: Int,
        context: RawContext
    ) throws(BasaltError) -> [Float]? {
        guard context.rawIndex["\(prefix).experts.0.\(projection).global_scale"] != nil else { return nil }
        var tensors: [MLXArray] = []
        tensors.reserveCapacity(experts)
        for idx in 0 ..< experts {
            let key = "\(prefix).experts.\(idx).\(projection).global_scale"
            guard let loc = context.rawIndex[key], let arr = context.rawWeights[key] else {
                throw .inferenceError("expert streaming: \(key) is missing for \(path)")
            }
            dropped[loc.shard, default: []].insert(loc.key)
            let scalar = arr.ndim == 1 && arr.dim(0) == 1 ? arr.reshaped([]) : arr
            tensors.append(scalar.asType(.float32))
        }
        let stackedScales = MLX.stacked(tensors, axis: 0)
        eval(stackedScales)
        return stackedScales.asArray(Float.self)
    }
}

extension SafetensorsShard {
    func rewrittenEntries(
        placeholders: [String: Int],
        renamed: [String: RenamedPlaceholder],
        dropping dropped: Set<String>
    ) -> [String: Any] {
        var result = entries.filter { !dropped.contains($0.key) }
        for (key, itemSize) in placeholders {
            guard var entry = result[key] as? [String: Any],
                  let begin = (entry["data_offsets"] as? [Int])?.first else { continue }
            entry["shape"] = [1]
            entry["data_offsets"] = [begin, begin + itemSize]
            result[key] = entry
        }
        for (oldKey, spec) in renamed {
            guard var entry = result.removeValue(forKey: oldKey) as? [String: Any],
                  let begin = (entry["data_offsets"] as? [Int])?.first else { continue }
            entry["shape"] = [1]
            entry["data_offsets"] = [begin, begin + spec.itemSize]
            result[spec.newKey] = entry
        }
        return result
    }

    func hasRetainedTensors(
        placeholders: [String: Int],
        renamed: [String: RenamedPlaceholder],
        dropping dropped: Set<String>
    ) -> Bool {
        rewrittenEntries(placeholders: placeholders, renamed: renamed, dropping: dropped)
            .keys.contains { $0 != "__metadata__" }
    }

    func writeResidentCopy(
        from source: URL,
        to target: URL,
        placeholders: [String: Int],
        renamed: [String: RenamedPlaceholder],
        dropping dropped: Set<String>
    ) throws {
        let updated = rewrittenEntries(placeholders: placeholders, renamed: renamed, dropping: dropped)
        guard let encoded = try? JSONSerialization.data(
            withJSONObject: updated, options: [.sortedKeys, .withoutEscapingSlashes]) else {
            throw BasaltError.inferenceError("expert streaming: could not encode resident header for \(url.lastPathComponent)")
        }
        let fm = FileManager.default
        let resolvedSource = source.resolvingSymlinksInPath()
        if encoded.count <= headerLength {
            try fm.copyItem(at: resolvedSource, to: target)
            try fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: target.path)
            let handle = try FileHandle(forWritingTo: target)
            defer { try? handle.close() }
            try handle.seek(toOffset: 8)
            try handle.write(contentsOf: encoded + Data(repeating: 0x20, count: headerLength - encoded.count))
            return
        }
        try writeCompactedShard(from: resolvedSource, to: target, entries: updated)
    }

    private func writeCompactedShard(from source: URL, to target: URL, entries: [String: Any]) throws {
        let reader = try FileHandle(forReadingFrom: source)
        defer { try? reader.close() }
        var compacted: [String: Any] = [:]
        if let meta = entries["__metadata__"] { compacted["__metadata__"] = meta }
        var payloads: [Data] = []
        var cursor = 0
        for key in entries.keys.sorted() where key != "__metadata__" {
            guard var entry = entries[key] as? [String: Any],
                  let offsets = entry["data_offsets"] as? [Int], offsets.count == 2,
                  offsets[0] >= 0, offsets[0] <= offsets[1] else { continue }
            let length = offsets[1] - offsets[0]
            try reader.seek(toOffset: UInt64(8 + headerLength + offsets[0]))
            let bytes = try reader.read(upToCount: length) ?? Data()
            guard bytes.count == length else {
                throw BasaltError.inferenceError("expert streaming: truncated payload while compacting \(url.lastPathComponent)")
            }
            entry["data_offsets"] = [cursor, cursor + length]
            compacted[key] = entry
            payloads.append(bytes)
            cursor += length
        }
        let headerData = try JSONSerialization.data(
            withJSONObject: compacted, options: [.sortedKeys, .withoutEscapingSlashes])
        var lengthLE = UInt64(headerData.count).littleEndian
        var fileData = Data(bytes: &lengthLE, count: 8)
        fileData.append(headerData)
        for chunk in payloads { fileData.append(chunk) }
        try fileData.write(to: target)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: target.path)
    }
}

extension ExpertStreamingLoader {
    static func writeFilteredIndex(from source: URL, to target: URL, droppedShards: Set<String>) throws {
        guard let data = try? Data(contentsOf: source),
              var json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let map = json["weight_map"] as? [String: String] else {
            try FileManager.default.createSymbolicLink(at: target, withDestinationURL: source)
            return
        }
        json["weight_map"] = map.filter { !droppedShards.contains($0.value) }
        let encoded = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys, .withoutEscapingSlashes])
        try encoded.write(to: target)
        try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: target.path)
    }
}
