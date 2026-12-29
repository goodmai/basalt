import BasaltCore
import Foundation
import MLXLMCommon

extension NGramRowStore {
    static func requiresDiskEngram(in directory: URL) -> Bool {
        guard let type = ModelCache.config(at: directory)?["model_type"] as? String else { return false }
        return HYV4FlashModel.supportedModelTypes.contains(type)
    }

    static func canStreamPLE(_ model: any LanguageModel) -> Bool {
        model is any Qwen4PLEHost || model is HYV4FlashModel
    }

    static func attachedTable(_ model: any LanguageModel) -> String? {
        if let hy = model as? HYV4FlashModel {
            let layers = hy.model.layers.compactMap(\.engramLayer)
            guard !layers.isEmpty, layers.allSatisfy({ $0.rowStore?.isClosed == false && $0.multiHeadEmbedding == nil }) else {
                return nil
            }
            return "engram_layer.multi_head_embedding"
        }
        return (model as? any Qwen4PLEHost)?.hasAttachedNGramRowStore == true ? "ngram_embedding" : nil
    }
}

extension NGramRowStore.DiskPLESetup {
    func attachEngramTables(to model: any LanguageModel) {
        guard let hy = model as? HYV4FlashModel else { return }
        for store in stores {
            hy.model.layers[store.layerID].engramLayer?.attachRowStore(store)
        }
    }
}

extension HYV4FlashModel {
    private struct TableSource {
        let url: URL
        let prefix: String
    }

    private func tableSources(
        _ shards: [SafetensorsShard], allowedKeysByShard: [String: Set<String>]?
    ) throws -> [Int: TableSource] {
        var tables: [Int: TableSource] = [:]
        for shard in shards {
            for key in shard.entries.keys {
                guard let layer = ModelFitAnalyzer.hyV4FlashEngramLayer(for: key) else { continue }
                if let allowedKeysByShard, allowedKeysByShard[shard.url.lastPathComponent]?.contains(key) != true {
                    throw BasaltError.inferenceError("Engram table outside the checkpoint index at layer \(layer)")
                }
                guard tables[layer] == nil else {
                    throw BasaltError.inferenceError("Duplicate Engram tables at layer \(layer)")
                }
                tables[layer] = TableSource(url: shard.url, prefix: String(key.dropLast(".weight".count)))
            }
        }
        return tables
    }

    func prepareDiskEngram(
        shards: [SafetensorsShard], allowedKeysByShard: [String: Set<String>]?,
        maxCacheBytes: ByteCount, bypassOSPageCache: Bool
    ) throws -> NGramRowStore.DiskPLESetup? {
        let tables = try tableSources(shards, allowedKeysByShard: allowedKeysByShard)
        let layers = model.layers.compactMap(\.engramLayer)
        if tables.isEmpty && layers.isEmpty { return nil }
        guard !layers.isEmpty, Set(tables.keys) == Set(layers.map(\.layerZeroBasedIndex)) else {
            throw BasaltError.inferenceError("Engram checkpoint tables do not match configured layer IDs")
        }
        let cacheShare = ByteCount(maxCacheBytes.rawValue / Int64(layers.count))
        var stores: [NGramRowStore] = []
        do {
            for layer in layers {
                let index = layer.layerZeroBasedIndex
                guard let source = tables[index], layer.rowStore == nil else {
                    throw BasaltError.inferenceError("Missing or previously attached Engram table at layer \(index)")
                }
                let config = NGramRowStoreConfig(
                    tablePrefix: source.prefix, maxCacheBytes: cacheShare,
                    layerID: index, bypassOSPageCache: bypassOSPageCache
                )
                let store = try NGramRowStore(shards: [source.url], config: config)
                stores.append(store)
                guard store.index.quantization == nil, store.index.totalRows == layer.hashSpec.totalRows,
                      store.index.embedDim == layer.headDim else {
                    throw BasaltError.inferenceError("Engram table shape mismatch at layer \(index)")
                }
            }
        } catch {
            for store in stores { store.close() }
            throw error
        }
        return NGramRowStore.DiskPLESetup(stores: stores, placeholders: [:])
    }
}
