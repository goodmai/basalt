import Foundation
import BasaltCore
import MLXLMCommon

extension MLXInferenceEngine {
    func probeAttentionCaches(directory: URL, epoch: ModelEpoch) async {
        await probeQuest()
        await probeKEqVRow(config: ModelCache.config(at: directory))
        await probePagedKV()
        await probeRingAttention()
    }

    var kvRowRequested: Bool { configuration.kvSharedRow || configuration.kvUnrotatedKey }

    var kvSharedRowApplies: Bool { kvRowRequested && modelFacts.kEqVRow != nil }

    public var sharedKVRowLayout: KEqVRowLayout? { kvSharedRowApplies ? modelFacts.kEqVRow : nil }

    func probeKEqVRow(config: [String: Any]?) async {
        guard kvRowRequested, let container = warmingContainer else { return }
        let epoch = modelEpoch
        let flag = configuration.kvUnrotatedKey ? "--experimental-kv-unrotated-key" : "--experimental-kv-shared-row"
        guard var layout = config.flatMap(KEqVRowLayout.init(config:)) else {
            return logger.warn("\(flag) does not apply: the model's config has no attention_k_eq_v with partial RoPE on its global layers (Gemma 4 12B, 26B-A4B and 31B have it); the KV cache stays stock")
        }
        layout.unrotatedKey = configuration.kvUnrotatedKey
        let probed = layout
        do {
            guard try await container.perform({ try KEqVRowKVCache.modelAttendsThroughCache($0.model, layout: probed) }) else {
                return logger.warn("\(flag) does not apply: the global layers did not attend through the row cache; the KV cache stays stock")
            }
        } catch {
            return logger.warn("\(flag) probe failed (\(error.localizedDescription)); the KV cache stays stock")
        }
        record(.learned(epoch) { $0.kEqVRow = probed })
        let bytes = layout.globalBytesPerToken()
        let quantized = layout.quantizedGroupSize.map { "; uniform --kv-bits quantizes the row in groups of \($0)" } ?? "; --kv-bits keeps the stock cache"
        logger.info("KV shared row (experimental, #645, #938): \(layout.globalLayers) global layers store one \(layout.storedWidth)-value row per KV head instead of \(2 * layout.headDim) values, \(bytes.stock) → \(bytes.row) bytes per token at fp16\(quantized); the in-memory prompt cache keeps fp16 rows, the disk prompt cache is skipped")
    }
}
