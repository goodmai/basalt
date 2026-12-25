import Foundation

extension TFQ6ParsedShard {
    private struct PendingTensor {
        let input: TFQ6ShardTensorInput
        let scOff: UInt32
        let suOff: UInt32
        let svOff: UInt32
        let wordOff: UInt64
        let rbIdx: Int?
    }

    private struct ShardBuffers {
        var scales = [UInt16]()
        var suSv = [UInt16]()
        var words = [UInt32]()
        var bmetaBlobs = [Data]()
        var pending = [PendingTensor]()
    }

    public static func encodeShard(
        tensors: [TFQ6ShardTensorInput],
        headerFlags: UInt32 = 0
    ) throws(TFQ6FormatError) -> Data {
        guard (headerFlags & ~TFQ6Constants.validHeaderFlags) == 0 else { throw .invalidFlags(headerFlags) }
        guard let tensorCountU32 = UInt32(exactly: tensors.count) else {
            throw .overlapOrOverflow(section: "header.numTensors")
        }
        let buf = try packShardBuffers(tensors)
        let offMeta = UInt64(TFQ6Constants.headerBytes)
        let metaBytes = try checkedMulU64(UInt64(tensors.count), UInt64(TFQ6Constants.metaBytes), section: "meta")
        let offScales = TFQ6Constants.alignUp16K(try checkedAddU64(offMeta, metaBytes, section: "offScales"))
        let scaleBytes = try checkedMulU64(UInt64(buf.scales.count), 2, section: "scales")
        let offSuSv = TFQ6Constants.alignUp16K(try checkedAddU64(offScales, scaleBytes, section: "offSuSv"))
        let suSvBytes = try checkedMulU64(UInt64(buf.suSv.count), 2, section: "suSv")
        let bmetaStart = TFQ6Constants.alignUp8(try checkedAddU64(offSuSv, suSvBytes, section: "bmetaStart"))
        let (bmetaOffs, offWeights) = try computeBlockMetaLayout(buf.bmetaBlobs, start: bmetaStart)
        let wordBytes = try checkedMulU64(UInt64(buf.words.count), 4, section: "weights")
        let totalSize = TFQ6Constants.alignUp16K(try checkedAddU64(offWeights, wordBytes, section: "totalSize"))
        var out = Data(capacity: Int(totalSize))
        out.append(TFQ6ShardHeader(
            numTensors: tensorCountU32, flags: headerFlags,
            offsets: .init(meta: offMeta, scales: offScales, suSv: offSuSv, weights: offWeights),
            counts: .init(scaleHalfs: UInt64(buf.scales.count), weightWords: UInt64(buf.words.count))
        ).encode())
        for item in buf.pending { out.append(try encodeMeta(item, bmetaOffs: bmetaOffs)) }
        padZeros(&out, to: Int(offScales))
        for s in buf.scales { appendLE16(&out, s) }
        padZeros(&out, to: Int(offSuSv))
        for v in buf.suSv { appendLE16(&out, v) }
        for (idx, blob) in buf.bmetaBlobs.enumerated() {
            padZeros(&out, to: Int(bmetaOffs[idx])); out.append(blob)
        }
        padZeros(&out, to: Int(offWeights))
        for w in buf.words { appendLE32(&out, w) }
        padZeros(&out, to: Int(totalSize))
        return out
    }

    private static func packShardBuffers(_ tensors: [TFQ6ShardTensorInput]) throws(TFQ6FormatError) -> ShardBuffers {
        var buf = ShardBuffers()
        var seenNames = Set<String>()
        for (idx, t) in tensors.enumerated() {
            try validateEncodeInput(t, index: idx, seenNames: &seenNames)
            guard let scOff = UInt32(exactly: buf.scales.count),
                  buf.scales.count + t.scales.count <= Int(UInt32.max) else {
                throw .overlapOrOverflow(section: "\(t.name).scales")
            }
            buf.scales.append(contentsOf: t.scales)
            let suOff = try appendSuSv(t.su, into: &buf.suSv, section: "\(t.name).su")
            let svOff = try appendSuSv(t.sv, into: &buf.suSv, section: "\(t.name).sv")
            let wordOff = UInt64(buf.words.count)
            buf.words.append(contentsOf: t.words)
            var rbIdx: Int?
            if let rbRates = t.rowBlockRates {
                let nbc = UInt64(t.cols / 128)
                var offs: [UInt64] = [0]
                var cur: UInt64 = 0
                for r in rbRates {
                    let delta = try checkedMulU64(try checkedMulU64(nbc, 256, section: "\(t.name).rb"), UInt64(r), section: "\(t.name).rb")
                    cur = try checkedAddU64(cur, delta, section: "\(t.name).rb")
                    offs.append(cur)
                }
                rbIdx = buf.bmetaBlobs.count
                buf.bmetaBlobs.append(TFQ6RowBlockMeta(rates: rbRates, wordOffs: offs).encode())
            }
            buf.pending.append(PendingTensor(input: t, scOff: scOff, suOff: suOff, svOff: svOff, wordOff: wordOff, rbIdx: rbIdx))
        }
        return buf
    }

    private static func appendSuSv(_ vec: [UInt16]?, into pool: inout [UInt16], section: String) throws(TFQ6FormatError) -> UInt32 {
        guard let vec else { return TFQ6Constants.noVec }
        guard let off = UInt32(exactly: pool.count), off < TFQ6Constants.noVec,
              let end = UInt32(exactly: pool.count + vec.count), end < TFQ6Constants.noVec else {
            throw .overlapOrOverflow(section: section)
        }
        pool.append(contentsOf: vec)
        return off
    }

    private static func computeBlockMetaLayout(_ blobs: [Data], start: UInt64) throws(TFQ6FormatError) -> ([UInt64], UInt64) {
        var cursor = start
        var offs = [UInt64]()
        for blob in blobs {
            offs.append(cursor)
            cursor = TFQ6Constants.alignUp8(try checkedAddU64(cursor, UInt64(blob.count), section: "block_meta"))
        }
        return (offs, TFQ6Constants.alignUp16K(cursor))
    }

    private static func encodeMeta(_ item: PendingTensor, bmetaOffs: [UInt64]) throws(TFQ6FormatError) -> Data {
        var flags: UInt32 = 0
        if item.input.su != nil { flags |= TFQ6Constants.flagHasSU }
        if item.input.sv != nil { flags |= TFQ6Constants.flagHasSV }
        if item.rbIdx != nil { flags |= TFQ6Constants.flagPerRowBlkRate }
        if item.input.a8Hadamard { flags |= TFQ6Constants.flagA8Hadamard }
        let meta = TFQ6TensorMeta(
            name: item.input.name,
            geometry: .init(rows: UInt32(item.input.rows), cols: UInt32(item.input.cols),
                            origRows: UInt32(item.input.origRows), origCols: UInt32(item.input.origCols)),
            encoding: .init(rateX2: item.rbIdx == nil ? UInt32(item.input.rateX2) : 0, flags: flags, snrDB: item.input.snrDB),
            offsets: .init(sc: item.scOff, su: item.suOff, sv: item.svOff),
            stream: .init(wordOff: item.wordOff, wordCount: UInt64(item.input.words.count),
                          weightXXH64: TFQ6XXH64.hashWords(item.input.words, seed: 0),
                          blockMetaOff: item.rbIdx.map { bmetaOffs[$0] } ?? 0)
        )
        return try meta.encode()
    }

    private static func padZeros(_ out: inout Data, to target: Int) {
        if out.count < target { out.append(contentsOf: repeatElement(UInt8(0), count: target - out.count)) }
    }
}
