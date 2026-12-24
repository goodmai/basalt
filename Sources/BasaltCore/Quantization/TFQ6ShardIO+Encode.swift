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
        let buf = packShardBuffers(tensors)
        let offMeta = UInt64(TFQ6Constants.headerBytes)
        let offScales = TFQ6Constants.alignUp16K(offMeta + UInt64(tensors.count * TFQ6Constants.metaBytes))
        let offSuSv = TFQ6Constants.alignUp16K(offScales + UInt64(buf.scales.count * 2))
        let (bmetaOffs, offWeights) = computeBlockMetaLayout(
            buf.bmetaBlobs, start: TFQ6Constants.alignUp8(offSuSv + UInt64(buf.suSv.count * 2)))
        let totalSize = TFQ6Constants.alignUp16K(offWeights + UInt64(buf.words.count * 4))
        var out = Data(capacity: Int(totalSize))
        out.append(TFQ6ShardHeader(
            numTensors: UInt32(tensors.count), flags: headerFlags,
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

    private static func packShardBuffers(_ tensors: [TFQ6ShardTensorInput]) -> ShardBuffers {
        var buf = ShardBuffers()
        for t in tensors {
            let scOff = UInt32(buf.scales.count); buf.scales.append(contentsOf: t.scales)
            let suOff = t.su.map { let o = UInt32(buf.suSv.count); buf.suSv.append(contentsOf: $0); return o } ?? TFQ6Constants.noVec
            let svOff = t.sv.map { let o = UInt32(buf.suSv.count); buf.suSv.append(contentsOf: $0); return o } ?? TFQ6Constants.noVec
            let wordOff = UInt64(buf.words.count); buf.words.append(contentsOf: t.words)
            var rbIdx: Int?
            if let rbRates = t.rowBlockRates {
                let nbc = t.cols / 128
                var offs: [UInt64] = [0]; var cur: UInt64 = 0
                for r in rbRates { cur &+= UInt64(nbc) * 256 * UInt64(r); offs.append(cur) }
                rbIdx = buf.bmetaBlobs.count
                buf.bmetaBlobs.append(TFQ6RowBlockMeta(rates: rbRates, wordOffs: offs).encode())
            }
            buf.pending.append(PendingTensor(input: t, scOff: scOff, suOff: suOff, svOff: svOff, wordOff: wordOff, rbIdx: rbIdx))
        }
        return buf
    }

    private static func computeBlockMetaLayout(_ blobs: [Data], start: UInt64) -> ([UInt64], UInt64) {
        var cursor = start
        var offs = [UInt64]()
        for blob in blobs { offs.append(cursor); cursor = TFQ6Constants.alignUp8(cursor + UInt64(blob.count)) }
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
