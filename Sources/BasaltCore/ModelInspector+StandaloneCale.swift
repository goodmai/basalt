import Darwin
import Foundation

extension ModelInspector {
    static func inspectRawCale(in root: URL, modelId: String, scan: ShardScan) -> Report? {
        guard scan.errors.isEmpty, scan.shards.count == 1, !scan.floating.conflict,
              root.appending(component: "config.json").path.withCString({ path in
                  var info = Darwin.stat()
                  return Darwin.lstat(path, &info) != 0 && errno == ENOENT
              }),
              let source = try? CaleCheckpointManifestCore.loadSource(from: root),
              source.manifest.format == .coldStandaloneRCMBF16v2, source.manifest.layers.isEmpty
        else { return nil }
        var errors: [String] = []
        do throws(BasaltError) {
            let raw = try CaleRawManifest.decode(source.data, path: root.path)
            try scan.validateCale(source.manifest, raw: raw, path: root.path)
        } catch {
            errors.append(error.localizedDescription)
        }
        return Report(
            modelId: modelId, path: root.path, intact: errors.isEmpty, totalShards: 1,
            totalSizeBytes: scan.totalSizeBytes, totalSizeFormatted: formatBytes(scan.totalSizeBytes),
            detectedBitWidth: errors.isEmpty ? 16 : 0,
            bitWidthDescription: errors.isEmpty ? "16-bit BF16 (CALE raw RCM)" : "Invalid CALE raw core",
            quantizationMode: nil, groupSize: nil, tensorDtype: scan.dtypes.sorted().joined(separator: ", "),
            shardFiles: scan.shards, errors: errors
        )
    }
}

extension ModelInspector.ShardScan {
    fileprivate func validateCale(
        _ manifest: CaleCheckpointManifest, raw: CaleRawManifest, path: String
    ) throws(BasaltError) {
        guard !manifest.pleEnabled, let hidden = manifest.topology.hiddenSize, hidden > 0,
              manifest.weightFiles == shards.map(\.name),
              manifest.expectedFileByteSize.map({ $0 == UInt64(totalSizeBytes) }) ?? true,
              validCaleOffsets(manifest.tensorByteOffsets),
              validCaleVocabulary(rows: raw.vSub, hidden: hidden)
        else { throw .weightsCorrupted(path: path, reason: "invalid CALE shard, offsets or compact vocabulary") }
        var counts: [String: Int] = [:]
        for (name, tensor) in tensors {
            guard let count = tensor.caleParameterCount, counts["", default: 0] <= Int.max - count else {
                throw .weightsCorrupted(path: path, reason: "invalid CALE tensor geometry for \(name)")
            }
            counts["", default: 0] += count
            let key = name.split(separator: ".", maxSplits: 2)
            if key.count == 3 && key[0] == "core_ops" {
                counts["core_ops.\(key[1]).", default: 0] += count
            }
        }
        try raw.validateInventory(
            count: manifest.topology.numHiddenLayers, surviving: manifest.topology.keptOrigLayers, path: path
        ) { counts[$0] }
    }

    private func validCaleOffsets(_ offsets: [String: UInt64]) -> Bool {
        guard !offsets.isEmpty else { return true }
        guard let last = tensors.values.lazy.map(\.end).max(), last <= totalSizeBytes else { return false }
        let headerSize = UInt64(totalSizeBytes) - UInt64(last)
        return [0, headerSize].contains { base in
            offsets.allSatisfy { name, declared in
                guard let tensor = tensors[name] else { return false }
                return declared == base + UInt64(tensor.begin)
            }
        }
    }

    private func validCaleVocabulary(rows: Int, hidden: Int) -> Bool {
        for name in ["embed_corebpe_raw", "lm_head_corebpe_raw"] {
            guard let weights = tensors[name + ".weight"], weights.dtype == "BF16", weights.shape == [rows, hidden],
                  let ids = tensors[name + ".sub_to_orig"], ids.dtype == "I64", ids.shape == [rows] else { return false }
        }
        return true
    }
}

extension ModelInspector.Tensor {
    fileprivate var caleParameterCount: Int? {
        let bytes: Int
        switch dtype {
        case "BF16": bytes = 2
        case "F32", "I32": bytes = 4
        case "I64": bytes = 8
        default: return nil
        }
        let span = end - begin
        guard span > 0, span % bytes == 0 else { return nil }
        let count = span / bytes
        var remaining = count
        for axis in shape {
            guard axis > 0 && remaining % axis == 0 else { return nil }
            remaining /= axis
        }
        guard remaining == 1 else { return nil }
        return dtype == "BF16" || dtype == "F32" ? count : 0
    }
}
