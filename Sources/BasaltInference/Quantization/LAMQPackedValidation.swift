import BasaltCore
import Foundation
import MLX

extension LAMQUniversalConverter {
    static func packedManifest(_ data: Data, path: String) throws(BasaltError) -> LAMQPackedManifest {
        let manifest: LAMQPackedManifest
        do {
            manifest = try JSONDecoder().decode(LAMQPackedManifest.self, from: data)
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "Invalid \(manifestFileName) \(error.localizedDescription)")
        }
        let spec = try targetSpec(for: QuantizationTarget.parse(manifest.target))
        guard manifest.format == formatIdentifier, manifest.method == spec.method, manifest.bits == spec.bits else {
            throw .modelConfigurationInvalid(path: path, reason: "Inconsistent LAMQ format or target")
        }
        for (base, layer) in manifest.layers {
            guard !base.isEmpty, !base.contains(".lamq_bucket_"), layer.isValid(for: spec) else {
                throw .modelConfigurationInvalid(path: path, reason: "Invalid LAMQ layer \(base)")
            }
        }
        for (base, bucket) in manifest.embeddingBuckets ?? [:] {
            guard manifest.embedBuckets, !base.isEmpty, manifest.layers[base] == nil, bucket.isValid else {
                throw .modelConfigurationInvalid(path: path, reason: "Invalid LAMQ embedding \(base)")
            }
        }
        return manifest
    }
}

private func validPackedShape(_ shape: [Int], groupSize: Int, elementsPerIndex: Int) -> Bool {
    guard (2 ... 3).contains(shape.count), let width = shape.last, groupSize > 0,
          width.isMultiple(of: 8), width.isMultiple(of: groupSize),
          shape.allSatisfy({ $0 > 0 && $0 <= Int(Int32.max) }) else { return false }
    var budget = Int(Int32.max) / (width / elementsPerIndex)
    for dim in shape.dropLast() { budget /= dim }
    return budget > 0
}

extension LAMQLayerEntry {
    fileprivate func isValid(for spec: LAMQUniversalConverter.TargetSpec) -> Bool {
        let packedStride = switch method {
        case "lm", "nested4": 1
        case "rtr0p5": 2
        default: 8
        }
        guard method == spec.method, validPackedShape(shape, groupSize: groupSize, elementsPerIndex: packedStride),
              let width = shape.last else { return false }
        if method != "lm" {
            guard rhtBlock > 0, rhtBlock.nonzeroBitCount == 1, width.isMultiple(of: rhtBlock) else { return false }
        }
        if method == "nested4" { return (2 ... 4).contains(bits) }
        if method == "rtr0p5" && !width.isMultiple(of: 64) { return false }
        return spec.allowedBits.contains(bits)
    }

    func matches(codes: MLXArray, scales: MLXArray) -> Bool {
        guard let width = shape.last, groupSize > 0, scales.dtype == .float16 else { return false }
        let prefix = Array(shape.dropLast())
        switch method {
        case "rtr0p5":
            return codes.dtype == .uint32 && codes.shape == prefix + [width / 64] && scales.shape == prefix
        case "nested4":
            return codes.dtype == .uint8 && codes.shape == prefix + [4, width / 8] && scales.shape == prefix
        default:
            return codes.dtype == .uint8 && codes.shape == prefix + [width / 8, bits]
                && scales.shape == prefix + [width / groupSize]
        }
    }
}

extension LAMQEmbeddingBucketEntry {
    fileprivate var isValid: Bool {
        guard shape.count == 2, validPackedShape(shape, groupSize: groupSize, elementsPerIndex: 8),
              !bucketBits.isEmpty, bucketBits.allSatisfy({ (2 ... 8).contains($0) }),
              bucketBoundaries.count == bucketBits.count + 1,
              bucketBoundaries.first == 0, bucketBoundaries.last == shape.first else { return false }
        guard zip(bucketBoundaries, bucketBoundaries.dropFirst()).allSatisfy({ $0 < $1 }) else { return false }
        let maxRows = Int(Int32.max) / shape[1]
        return bucketBits.indices.allSatisfy { bucketBoundaries[$0 + 1] - bucketBoundaries[$0] <= maxRows }
    }
}

struct LAMQPackedInventory {
    private var missing: Set<String> = []
    private let destinations: Set<String>

    init(_ manifest: LAMQPackedManifest) {
        var dense = Set<String>()
        for base in manifest.layers.keys {
            missing.insert(base + ".lamq_codes")
            missing.insert(base + ".lamq_scales")
            dense.insert(base + ".weight")
        }
        for (base, entry) in manifest.embeddingBuckets ?? [:] {
            dense.insert(base + ".weight")
            for idx in entry.bucketBits.indices {
                missing.insert("\(base).lamq_bucket_\(idx)_codes")
                missing.insert("\(base).lamq_bucket_\(idx)_scales")
            }
        }
        destinations = dense
    }

    mutating func accept(_ keys: some Sequence<String>, path: String) throws(BasaltError) {
        for key in keys {
            if destinations.contains(key) {
                throw .weightsCorrupted(path: path, reason: "Conflicting dense LAMQ target \(key)")
            }
            if key.hasSuffix(".lamq_codes") || key.hasSuffix(".lamq_scales") || key.contains(".lamq_bucket_") {
                guard missing.remove(key) != nil else {
                    throw .weightsCorrupted(path: path, reason: "Unexpected or repeated LAMQ component \(key)")
                }
            }
        }
    }

    func finish(path: String) throws(BasaltError) {
        if let key = missing.min() {
            throw .weightsCorrupted(path: path, reason: "Missing LAMQ component \(key)")
        }
    }
}
