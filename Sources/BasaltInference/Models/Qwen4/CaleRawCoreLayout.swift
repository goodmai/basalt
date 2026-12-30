import BasaltCore
import Foundation

public struct CaleRawCoreLayout: Sendable, Equatable {
    public struct Layer: Sendable, Equatable {
        public let localExperts: Int
        public let expertWidth: Int
        public let denseWidth: Int
        public let residualRank: Int
        public let originalToLocal: [Int]
    }

    public let compactToOriginal: [Int]
    public let layers: [Layer]
    public let topK: Int

    var matches3B: Bool {
        func digest(_ values: [Int]) -> String {
            CanonicalManifestDigest.sha256Hex(of: Data(values.map(String.init).joined(separator: ",").utf8))
        }
        return layers.allSatisfy { $0.denseWidth == 768 && $0.residualRank == 192 }
            && digest(compactToOriginal) == "efe723dd65c54341b8349eb68916245488f6441143e4a6ee3604af2fd0c8a422"
            && digest(layers.flatMap(\.originalToLocal)) == "c9787164a6be940905bc0806aa8370387a126162f1631b521727a9eb83d4e9d3"
            && digest(layers.flatMap { [$0.localExperts, $0.expertWidth] }) == "a8abd257b2d5d126d7ff2e4b969e09f95672651d5b97d1b84f973fc8e9bfe310"
    }

    static func inspect(
        manifest: CaleCheckpointManifest?, shard: SafetensorsShard, handle: FileHandle
    ) throws(BasaltError) -> Self? {
        guard let manifest, let spec = manifest.rawCore else {
            if shard.entries.keys.contains(where: isRawTensor) {
                throw .modelConfigurationInvalid(path: shard.url.path, reason: "Raw Cale core requires a matching standalone manifest and runtime adapter")
            }
            return nil
        }
        let topology = manifest.topology
        guard let hidden = topology.hiddenSize, let experts = topology.numExperts, spec.parameters.count == topology.numHiddenLayers else {
            throw .modelConfigurationInvalid(path: shard.url.path, reason: "Invalid raw Cale dimensions")
        }
        let reader = Reader(shard: shard, handle: handle, hidden: hidden, experts: experts)
        try reader.checkInventory(spec)
        let ids = try reader.vocabulary(spec)
        var layers: [Layer] = []
        for index in 0 ..< topology.numHiddenLayers {
            layers.append(try reader.layer(index, expected: spec.parameters[index]))
        }
        return Self(compactToOriginal: ids, layers: layers, topK: spec.topK)
    }

    private static func isRawTensor(_ key: String) -> Bool {
        if key.hasPrefix("embed_corebpe_raw.") || key.hasPrefix("lm_head_corebpe_raw.") { return true }
        guard key.hasPrefix("core_ops.L") else { return false }
        let parts = key.split(separator: ".", maxSplits: 2)
        guard parts.count == 3 else { return false }
        switch parts[2] {
        case "orig_to_local", "gate_up", "down", "sh_gate", "sh_up", "sh_down", "w0_A", "w0_B": return true
        default: return false
        }
    }
}

private extension CaleRawCoreLayout {
    struct Reader {
        let shard: SafetensorsShard
        let handle: FileHandle
        let hidden: Int
        let experts: Int

        func corrupt(_ key: String) -> BasaltError {
            .weightsCorrupted(path: shard.url.path, reason: "Invalid or missing raw Cale tensor '\(key)'")
        }

        func checkInventory(_ spec: CaleRawCoreSpec) throws(BasaltError) {
            let count = shard.entries.keys.count(where: {
                $0.hasPrefix("core_ops.") || $0.hasPrefix("embed_corebpe_raw.") || $0.hasPrefix("lm_head_corebpe_raw.")
            })
            guard count == spec.parameters.count * 8 + 4 else { throw corrupt("core or vocabulary inventory") }
            if let expected = spec.vocabParams, expected != UInt64(2 * hidden * spec.compactSize) { throw corrupt("vocab_params") }
            if let expected = spec.coreParams {
                var remaining = expected
                for value in spec.parameters {
                    guard value <= remaining else { throw corrupt("core_mlp_params") }
                    remaining -= value
                }
                guard remaining == 0 else { throw corrupt("core_mlp_params") }
            }
        }

        func dimension(_ key: String, rank: Int, axis: Int, limit: Int) throws(BasaltError) -> Int {
            guard let entry = shard.entries[key] as? [String: Any], let shape = entry["shape"] as? [Int],
                  shape.count == rank, (1 ... limit).contains(shape[axis]) else { throw corrupt(key) }
            return shape[axis]
        }

        func tensor(_ key: String, _ shape: [Int], dtype: String = "BF16", bytes: Int = 2) throws(BasaltError) -> UInt64 {
            guard let entry = shard.entries[key] as? [String: Any], entry["dtype"] as? String == dtype,
                  entry["shape"] as? [Int] == shape, let span = shard.span(of: key),
                  span.length == shape.reduce(bytes, *) else { throw corrupt(key) }
            return UInt64(span.offset)
        }

        func map<T: FixedWidthInteger & SignedInteger & BitwiseCopyable>(_ key: String, count: Int, as type: T.Type) throws(BasaltError) -> [Int] {
            let width = MemoryLayout<T>.size, bytes = count * width
            let offset = try tensor(key, [count], dtype: "I\(T.bitWidth)", bytes: width)
            let data: Data
            do {
                try handle.seek(toOffset: offset)
                guard let buffer = try handle.read(upToCount: bytes), buffer.count == bytes else { throw corrupt(key) }
                data = buffer
            } catch { throw corrupt(key) }
            let raw = data.bytes
            return (0 ..< count).map { Int(T(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: $0 * width, as: type))) }
        }

        func vocabulary(_ spec: CaleRawCoreSpec) throws(BasaltError) -> [Int] {
            let rows = spec.compactSize
            _ = try tensor("embed_corebpe_raw.weight", [rows, hidden])
            _ = try tensor("lm_head_corebpe_raw.weight", [rows, hidden])
            let ids = try map("embed_corebpe_raw.sub_to_orig", count: rows, as: Int64.self)
            let output = try map("lm_head_corebpe_raw.sub_to_orig", count: rows, as: Int64.self)
            guard ids == output, ids.allSatisfy({ (0 ..< spec.vocabSize).contains($0) }),
                  Set(ids).count == rows, ids.contains(spec.eos) else { throw corrupt("sub_to_orig") }
            return ids
        }

        func layer(_ index: Int, expected: UInt64) throws(BasaltError) -> Layer {
            let prefix = "core_ops.\(CaleRawCoreSpec.layerKey(index))."
            let limit = CaleCheckpointManifestCore.maxBucketWidth
            let local = try dimension(prefix + "down", rank: 3, axis: 0, limit: experts)
            let width = try dimension(prefix + "down", rank: 3, axis: 2, limit: limit)
            let dense = try dimension(prefix + "sh_gate", rank: 2, axis: 0, limit: limit)
            let rank = try dimension(prefix + "w0_A", rank: 2, axis: 0, limit: limit)
            _ = try tensor("model.language_model.layers.\(index).mlp.gate.weight", [experts, hidden])
            let shapes = ["gate_up": [local, 2 * width, hidden], "down": [local, hidden, width],
                          "sh_gate": [dense, hidden], "sh_up": [dense, hidden], "sh_down": [hidden, dense],
                          "w0_A": [rank, hidden], "w0_B": [hidden, rank]]
            var total = 0
            for (name, shape) in shapes.sorted(by: { $0.key < $1.key }) {
                _ = try tensor(prefix + name, shape)
                total += shape.reduce(1, *)
            }
            guard total == expected else { throw corrupt(prefix + "core_layer_params") }
            let remap = try map(prefix + "orig_to_local", count: experts, as: Int32.self)
            let active = remap.filter { $0 != -1 }
            guard active.count == local, Set(active) == Set(0 ..< local) else { throw corrupt(prefix + "orig_to_local") }
            return Layer(localExperts: local, expertWidth: width, denseWidth: dense, residualRank: rank, originalToLocal: remap)
        }
    }
}
