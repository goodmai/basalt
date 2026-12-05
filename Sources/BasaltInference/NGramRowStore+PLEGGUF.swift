import BasaltCore
import Foundation
import MLX

extension NGramRowStore {
    public convenience init(
        directory: URL,
        config: NGramRowStoreConfig = NGramRowStoreConfig()
    ) throws(BasaltError) {
        let urls = ModelFitAnalyzer.safetensorsShards(in: directory)
        guard !urls.isEmpty else {
            throw .inferenceError("ngram row store: no safetensors shards in \(directory.lastPathComponent)")
        }
        try self.init(shards: urls, config: config)
    }

    public convenience init(
        shards urls: [URL],
        config: NGramRowStoreConfig = NGramRowStoreConfig()
    ) throws(BasaltError) {
        if urls.count == 1, urls[0].pathExtension.lowercased() == "gguf" {
            try self.init(pleGGUF: urls[0], config: config)
            return
        }
        guard !urls.isEmpty else {
            throw .inferenceError("ngram row store: shard list is empty")
        }
        var parsedShards: [SafetensorsShard] = []
        parsedShards.reserveCapacity(urls.count)
        for url in urls {
            parsedShards.append(try SafetensorsShard(url: url))
        }
        let tableIndex = try Self.buildIndex(from: parsedShards, config: config)
        try self.init(preindexed: tableIndex, urls: urls, config: config)
    }

    public convenience init(
        pleGGUF url: URL,
        config: NGramRowStoreConfig = NGramRowStoreConfig()
    ) throws(BasaltError) {
        let header: Edge0PLEGGUFHeader
        do {
            header = try Edge0PLEGGUFHeader.read(from: url)
        } catch {
            throw .inferenceError("ngram row store: \(error.localizedDescription)")
        }
        let span = NGramShardSpan(
            logicalShard: 0,
            rowStart: 0,
            rowCount: header.totalRows,
            weightFileIndex: 0,
            weightOffset: header.dataOffset,
            scalesFileIndex: nil,
            scalesOffset: nil,
            biasesFileIndex: nil,
            biasesOffset: nil
        )
        let tableIndex = NGramTableIndex(
            tablePrefix: Edge0PLEGGUFHeader.tensorName,
            totalRows: header.totalRows,
            embedDim: header.embedDim,
            weightCols: header.embedDim,
            groupCount: 1,
            weightDType: .uint8,
            scalesDType: nil,
            biasesDType: nil,
            quantization: nil,
            rowWeightBytes: header.embedDim,
            rowScalesBytes: 0,
            rowBiasesBytes: 0,
            shards: [span],
            fp8Scale: header.scale
        )
        try self.init(preindexed: tableIndex, urls: [url], config: config)
    }

    package static func decodeFP8Batch(
        scratch: [UInt8],
        weightBytes: Int,
        uniqueCount: Int,
        index: NGramTableIndex,
        fp8Scale: Float
    ) -> MLXArray {
        let scales = [Float](repeating: fp8Scale, count: uniqueCount)
        return FP8NGramRowCodec.decodeRows(
            bytes: scratch.span.extracting(0 ..< weightBytes),
            rowCount: uniqueCount,
            rowWidth: index.embedDim,
            scales: scales,
            blockSize: index.embedDim,
            outputDType: index.outputDType
        )
    }
}
