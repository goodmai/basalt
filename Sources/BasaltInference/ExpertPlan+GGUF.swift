import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN

public enum GGUFShardResolver {
    public static func resolveSplitShards(from shardURL: URL) -> [URL] {
        (try? resolveSplitShardsChecked(from: shardURL)) ?? [shardURL]
    }

    public static func resolveSplitShardsChecked(from shardURL: URL) throws(BasaltError) -> [URL] {
        let filename = shardURL.lastPathComponent
        guard let pattern = try? Regex(#"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$"#).ignoresCase(),
              let match = filename.wholeMatch(of: pattern),
              let prefixSub = match.output[1].substring,
              let totalSub = match.output[3].substring,
              let extSub = match.output[4].substring,
              let total = Int(totalSub),
              total >= 1, total <= 512
        else {
            return [shardURL]
        }
        let dir = shardURL.deletingLastPathComponent()
        var urls: [URL] = []
        urls.reserveCapacity(total)
        for index in 1 ... total {
            let shardName = String(format: "%@-%05d-of-%05d%@", String(prefixSub), index, total, String(extSub))
            let candidate = dir.appending(component: shardName)
            guard FileManager.default.fileExists(atPath: candidate.path) else {
                throw .modelConfigurationInvalid(
                    path: candidate.path,
                    reason: "missing split GGUF shard \(shardName) (\(index) of \(total))"
                )
            }
            urls.append(candidate)
        }
        return urls
    }
}

extension ExpertPlan {
    init(model: any LanguageModel, ggufURLs: [URL], modelType: String) throws(BasaltError) {
        let resolvedURLs: [URL] = if ggufURLs.count == 1 {
            try GGUFShardResolver.resolveSplitShardsChecked(from: ggufURLs[0])
        } else {
            ggufURLs
        }
        var tensorsByTarget: [String: (fileIndex: Int, tensor: GGUFRawTensorInfo)] = [:]
        let prefix = model is Qwen4MoeVLModel ? "model.language_model." : "model."
        let layout: any GGUFTensorLayout = GGUFQwen3NextLayout.matches(architecture: modelType)
            ? GGUFQwen3NextLayout(keyHeads: 1, valueHeads: 1, keyHeadDim: 1, valueHeadDim: 1, prefix: prefix)
            : GGUFQwen4ExpLayout(prefix: prefix)
        for (idx, url) in resolvedURLs.enumerated() {
            let (header, _) = try GGUFHeaderInfo.read(from: url)
            for raw in header.tensors {
                let probeType = raw.ggmlType ?? .f32
                let probe = GGUFTensor(name: raw.name, type: probeType, dims: raw.dims, offset: 0)
                if let planned = layout.plan(probe) {
                    tensorsByTarget[planned.target] = (idx, raw)
                }
            }
        }
        for (path, module) in model.namedModules() where module is SwitchLinear {
            let key = "\(path).weight"
            guard let found = tensorsByTarget[key], found.tensor.dims.count == 3 else {
                throw .inferenceError("expert streaming gguf: missing 3D expert tensor for \(key)")
            }
            let raw = found.tensor
            guard let ggmlType = raw.ggmlType, GSQRCOExpertMetal.supports(ggmlType) else {
                let typeLabel = raw.ggmlType?.name
                    ?? GGUFLegacyOrTernaryType(rawValue: raw.rawType)?.name
                    ?? "raw_\(raw.rawType)"
                throw .inferenceError("expert streaming gguf: layer \(key) has unsupported expert quant type \(typeLabel)")
            }
            let experts = raw.dims[2]
            let outDim = raw.dims[1]
            let rowLen = raw.dims.first ?? 0
            let (be, bb) = ggmlType.block
            guard be > 0, rowLen.isMultiple(of: be) else {
                throw .inferenceError("expert streaming gguf: layer \(key) row length \(rowLen) not divisible by \(be)")
            }
            let rowBytes = (rowLen / be) * bb
            let expertBytes = outDim * rowBytes
            let weightTensor = ExpertTensor(
                file: found.fileIndex,
                offset: raw.byteOffset,
                expertBytes: expertBytes,
                shape: [outDim, rowBytes],
                dtype: .uint8
            )
            var layoutEntry = ExpertLayout(path: path, numExperts: experts, weight: weightTensor)
            layoutEntry.ggmlType = ggmlType
            layouts.append(layoutEntry)
        }
    }
}
