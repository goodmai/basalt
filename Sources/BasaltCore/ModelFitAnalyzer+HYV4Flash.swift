import Foundation

extension ModelFitAnalyzer {
    private struct HyStreamingBytes {
        var dense: Int128 = 0
        var experts: Int128 = 0
        var largestDown: Int128 = 0
        var largestScale: Int128 = 0
        var engram = false

        mutating func count(_ key: String, dtype: String, bytes: Int128) {
            if hyV4FlashEngramLayer(for: key) != nil {
                engram = true
            } else if HYV4FlashStackedExpertRole.allCases.contains(where: {
                key.hasSuffix(".mlp." + $0.packedKeySuffix) || key.hasSuffix(".mlp." + $0.scaleKeySuffix)
            }) {
                experts += bytes
                if key.hasSuffix(".experts.down_proj_packed") { largestDown = max(largestDown, bytes) }
                if key.hasSuffix(".experts.down_proj_scale") { largestScale = max(largestScale, bytes) }
            } else {
                dense += bytes
                if dtype == "F8_E4M3" || (key.contains(".logit_correction.") && key.hasSuffix(".weight_scale"))
                    || (dtype == "BF16" && (key == "lm_head.weight" || key == "language_model.lm_head.weight")) {
                    dense += bytes
                }
            }
        }
    }

    package static func hyV4FlashStreamingFootprint(
        in directory: URL, streaming: ExpertStreaming?, kv: ByteCount, host: ExpertArenaHost
    ) -> ExpertStreamingFootprint? {
        guard var streaming, let config = ModelCache.config(at: directory), let type = config["model_type"] as? String,
              HYV4FlashConfiguration.supportedModelTypes.contains(type),
              let quant = config["quantization_config"] as? [String: Any],
              quant["quant_method"] as? String == "compressed-tensors", quant["format"] as? String == "mixed-precision",
              let counts = hyStreamingBytes(in: directory), counts.engram, counts.largestDown > 0,
              let expertSize = Int64(exactly: counts.experts), let denseSize = Int64(exactly: counts.dense) else { return nil }
        let experts = ByteCount(expertSize)
        let scratch = ExpertStreaming.derivedScratchBytes(denseWeights: ByteCount(denseSize), expertBytes: experts, host: host)
        let reserve = max(Int128(scratch.rawValue), (counts.largestDown + counts.largestScale) * 3)
        let rowCache = streaming.ngramRowCacheBytes ?? defaultNGramRowCacheBytes
        let fixed = counts.dense + reserve + Int128(rowCache.rawValue) + Int128(streaming.ramTierBytes?.rawValue ?? 0)
        guard fixed >= 0, fixed + counts.experts + Int128(kv.rawValue) <= Int64.max else { return nil }
        streaming.cacheBytes = min(experts, max(.zero, streaming.cache(forExperts: experts)))
        return ExpertStreamingFootprint(residentWeights: ByteCount(Int64(fixed)), expertBytes: experts, kv: kv, streaming: streaming)
    }

    private static func hyStreamingBytes(in directory: URL) -> HyStreamingBytes? {
        guard let manifest = try? SafetensorsIndexResolver.resolve(in: directory) else { return nil }
        var counts = HyStreamingBytes()
        for url in manifest.shardURLs {
            guard let header = readShardHeader(at: url) else { return nil }
            let keys = manifest.allowedKeys(forShard: url.lastPathComponent) ?? Set(header.entries.keys)
            for key in keys where key != "__metadata__" {
                guard let entry = header.entries[key] as? [String: Any], let dtype = entry["dtype"] as? String,
                      let span = CheckedOffset64.parseDataOffsets(from: entry, headerBytes: UInt64(header.headerLength),
                                                                  fileSize: UInt64(header.fileSize)) else { return nil }
                counts.count(key, dtype: dtype, bytes: Int128(span.length))
            }
        }
        return counts
    }
}
