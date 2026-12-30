import BasaltCore
import Foundation
import MLX

package struct NemoChonkExpertSource: Sendable {
    private let directory: URL
    private let stamps: [String: StreamingShardStamp]
    private let tensors: [String: TensorDescriptor]
    private let stacked: NemoChonkStackedExperts?
    let layout: NemoChonkExpertLayout

    init(directory: URL, sample: NemoChonkExpertLayout? = nil) throws(BasaltError) {
        let scanned = try StreamingShardStamp.scan(directory: directory)
        self.directory = directory
        stamps = scanned.stamps
        if sample == nil, scanned.topology.config?.modelType == "mistral_large5" {
            stacked = try NemoChonkStackedExperts(scanned.topology)
            tensors = [:]
            layout = .mxFP4
            return
        }
        stacked = nil
        let encoding: NemoChonkExpertLayout
        if let sample {
            encoding = sample
        } else {
            encoding = try NemoChonkExpertLayout.inspect(scanned.topology)
        }
        var entries: [String: TensorDescriptor] = [:]
        for item in scanned.topology.allTensors where item.name.contains(".experts.") {
            if sample != nil { try encoding.validate(item) }
            entries[item.name] = item
        }
        tensors = entries
        layout = encoding
    }

    private func items(
        layer: NemoChonkExpertStream.Layer, id: Int
    ) throws(BasaltError) -> [TensorDescriptor] {
        if let stacked { return try stacked.items(group: layer.path, id: id) }
        var result: [TensorDescriptor] = []
        for projection in ["w1", "w2"] {
            let key = "\(layer.path).experts.\(id).\(projection)."
            for suffix in layout.suffixes {
                guard let entry = tensors[key + suffix] else {
                    throw .weightsCorrupted(path: directory.path, reason: "Missing \(key)\(suffix)")
                }
                result.append(entry)
            }
        }
        return result
    }

    @concurrent
    func load(
        _ layer: NemoChonkExpertStream.Layer, ids: Set<Int>, missing: Set<Int>
    ) async throws(BasaltError) -> [Int: NemoChonkExpertStream.Expert] {
        var pending: [Int: [TensorDescriptor]] = [:]
        var shards: [String: [TensorDescriptor]] = [:]
        for id in ids {
            let entries = try items(layer: layer, id: id)
            if missing.contains(id) { pending[id] = entries }
            for item in entries {
                if missing.contains(id) {
                    shards[item.shardID, default: []].append(item)
                } else if shards[item.shardID] == nil {
                    shards[item.shardID] = []
                }
            }
        }
        var slices: [String: LazyTensorSlice] = [:]
        for (name, descriptors) in shards {
            try read(name, descriptors: descriptors, into: &slices)
        }
        var result: [Int: NemoChonkExpertStream.Expert] = [:]
        for (id, entries) in pending {
            let data = entries.compactMap { slices[$0.name] }
            guard data.count == entries.count else { throw .modelNotLoaded }
            result[id] = .init(id: id, tensors: data)
        }
        return result
    }

    private func read(
        _ name: String,
        descriptors: [TensorDescriptor], into slices: inout [String: LazyTensorSlice]
    ) throws(BasaltError) {
        let file = try StreamingShardStamp.open(name, in: directory)
        let initial = try StreamingShardStamp(file.rawValue)
        guard initial == stamps[name] else {
            throw .weightsCorrupted(path: name, reason: "Nano shard changed since validation")
        }
        for item in descriptors.sorted(by: { $0.byteOffset < $1.byteOffset }) {
            if Task.isCancelled { throw .cancelled }
            var data = Data(count: Int(item.byteLength))
            let count = data.withUnsafeMutableBytes { bytes in
                ExpertReader.pread(file.rawValue, into: bytes, at: item.byteOffset)
            }
            guard count == item.byteLength else {
                throw .weightsCorrupted(path: name, reason: "Incomplete Nano tensor \(item.name)")
            }
            let dtype: DType = switch item.dtype {
            case "U8": .uint8
            case "U32": .uint32
            case "BF16": .bfloat16
            default: throw .weightsCorrupted(path: name, reason: "Unsupported Nano tensor \(item.name)")
            }
            slices[item.name] = LazyTensorSlice(name: item.name, shape: item.shape, dtype: dtype, data: data)
        }
        guard try StreamingShardStamp(file.rawValue) == initial else {
            throw .weightsCorrupted(path: name, reason: "Nano shard changed during read")
        }
    }
}
