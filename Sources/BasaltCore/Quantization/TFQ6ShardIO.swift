import Foundation

public struct TFQ6ShardTensorInput: Sendable {
    public let name: String
    public let rows: Int
    public let cols: Int
    public let origRows: Int
    public let origCols: Int
    public let rateX2: Int
    public let a8Hadamard: Bool
    public let snrDB: Float
    public let scales: [UInt16]
    public let su: [UInt16]?
    public let sv: [UInt16]?
    public let words: [UInt32]
    public let rowBlockRates: [UInt8]?

    public init(
        name: String,
        rows: Int,
        cols: Int,
        origRows: Int = 0,
        origCols: Int = 0,
        rateX2: Int,
        a8Hadamard: Bool = false,
        snrDB: Float = 0,
        scales: [UInt16],
        su: [UInt16]? = nil,
        sv: [UInt16]? = nil,
        words: [UInt32],
        rowBlockRates: [UInt8]? = nil
    ) {
        self.name = name
        self.rows = rows
        self.cols = cols
        self.origRows = origRows
        self.origCols = origCols
        self.rateX2 = rateX2
        self.a8Hadamard = a8Hadamard
        self.snrDB = snrDB
        self.scales = scales
        self.su = su
        self.sv = sv
        self.words = words
        self.rowBlockRates = rowBlockRates
    }
}

public struct TFQ6ParsedShard: Sendable {
    public let header: TFQ6ShardHeader
    public let metas: [TFQ6TensorMeta]
    public let rowBlockMetas: [Int: TFQ6RowBlockMeta]
    public let scales: [UInt16]
    public let suSv: [UInt16]
    public let words: [UInt32]

    public static func parse(data: Data, verifyChecksums: Bool = true) throws(TFQ6FormatError) -> TFQ6ParsedShard {
        let result: Result<TFQ6ParsedShard, TFQ6FormatError> = data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            do throws(TFQ6FormatError) {
                let header = try TFQ6ShardHeader.parse(from: raw)
                let suSvCap = Int((header.offWeights - header.offSuSv) / 2)
                var metas: [TFQ6TensorMeta] = []
                var seenNames = Set<String>()
                var rowBlockMetas: [Int: TFQ6RowBlockMeta] = [:]
                metas.reserveCapacity(Int(header.numTensors))
                for idx in 0 ..< Int(header.numTensors) {
                    let metaOff = Int(header.offMeta) + idx * TFQ6Constants.metaBytes
                    let meta = try TFQ6TensorMeta.parse(from: raw, offset: metaOff, index: idx)
                    guard seenNames.insert(meta.name).inserted else {
                        throw .invalidName(index: idx, reason: "duplicate tensor name \(meta.name)")
                    }
                    if let rb = try validateMeta(meta, header: header, raw: raw, suSvCap: suSvCap, verifyChecksums: verifyChecksums) {
                        rowBlockMetas[idx] = rb
                    }
                    metas.append(meta)
                }
                let scales = readU16Array(raw, offset: Int(header.offScales), count: Int(header.totalScaleHalfs))
                let suSv = readU16Array(raw, offset: Int(header.offSuSv), count: suSvCap)
                let words = readU32Array(raw, offset: Int(header.offWeights), count: Int(header.totalWeightWords))
                return .success(TFQ6ParsedShard(
                    header: header, metas: metas, rowBlockMetas: rowBlockMetas,
                    scales: scales, suSv: suSv, words: words
                ))
            } catch {
                return .failure(error)
            }
        }
        return try result.get()
    }

    private static func validateMeta(
        _ meta: TFQ6TensorMeta,
        header: TFQ6ShardHeader,
        raw: UnsafeRawBufferPointer,
        suSvCap: Int,
        verifyChecksums: Bool
    ) throws(TFQ6FormatError) -> TFQ6RowBlockMeta? {
        try validateMetaShapeAndFlags(meta)
        try validateMetaBounds(meta, header: header, suSvCap: suSvCap)
        let rb = try validateMetaRateAndRowBlocks(meta, header: header, raw: raw)
        if verifyChecksums {
            let start = Int(header.offWeights + meta.wordOff * 4)
            let len = Int(meta.wordCount * 4)
            let slice = UnsafeRawBufferPointer(rebasing: raw[start ..< (start + len)])
            let digest = TFQ6XXH64.hash(slice, seed: 0)
            guard digest == meta.weightXXH64 else {
                throw .checksumMismatch(name: meta.name, expected: meta.weightXXH64, actual: digest)
            }
        }
        return rb
    }

    private static func validateMetaShapeAndFlags(_ meta: TFQ6TensorMeta) throws(TFQ6FormatError) {
        guard meta.rows > 0, meta.cols > 0, meta.rows.isMultiple(of: 128), meta.cols.isMultiple(of: 128) else {
            throw .invalidDimensions(name: meta.name, rows: meta.rows, cols: meta.cols)
        }
        if meta.origRows != 0 {
            guard meta.origRows <= meta.rows, meta.rows - meta.origRows < 128 else {
                throw .invalidDimensions(name: meta.name, rows: meta.origRows, cols: meta.origCols)
            }
        }
        if meta.origCols != 0 {
            guard meta.origCols <= meta.cols, meta.cols - meta.origCols < 128 else {
                throw .invalidDimensions(name: meta.name, rows: meta.origRows, cols: meta.origCols)
            }
        }
        guard meta.snrDB.isFinite else {
            throw .invalidMetadata(name: meta.name, reason: "non-finite snr_db")
        }
        guard (meta.flags & ~TFQ6Constants.validMetaFlags) == 0 else {
            throw .invalidFlags(meta.flags)
        }
    }

    private static func validateMetaBounds(
        _ meta: TFQ6TensorMeta,
        header: TFQ6ShardHeader,
        suSvCap: Int
    ) throws(TFQ6FormatError) {
        let blocks = UInt64(meta.rows / 128) * UInt64(meta.cols / 128)
        guard UInt64(meta.scOff) &+ blocks <= header.totalScaleHalfs else {
            throw .overlapOrOverflow(section: "\(meta.name).scales")
        }
        if meta.hasSU {
            guard meta.suOff != TFQ6Constants.noVec, UInt64(meta.suOff) &+ UInt64(meta.cols) <= UInt64(suSvCap) else {
                throw .overlapOrOverflow(section: "\(meta.name).su")
            }
        }
        if meta.hasSV {
            guard meta.svOff != TFQ6Constants.noVec, UInt64(meta.svOff) &+ UInt64(meta.rows) <= UInt64(suSvCap) else {
                throw .overlapOrOverflow(section: "\(meta.name).sv")
            }
        }
        let (wEnd, ov) = meta.wordOff.addingReportingOverflow(meta.wordCount)
        guard !ov, wEnd <= header.totalWeightWords else {
            throw .overlapOrOverflow(section: "\(meta.name).weights")
        }
    }

    private static func validateMetaRateAndRowBlocks(
        _ meta: TFQ6TensorMeta,
        header: TFQ6ShardHeader,
        raw: UnsafeRawBufferPointer
    ) throws(TFQ6FormatError) -> TFQ6RowBlockMeta? {
        let nbr = Int(meta.rows / 128)
        let nbc = Int(meta.cols / 128)
        if meta.isMixed {
            guard meta.rateX2 == 0 else {
                throw .invalidMetadata(name: meta.name, reason: "mixed tensor must have rate_x2 == 0")
            }
            guard meta.blockMetaOff.isMultiple(of: 8),
                  meta.blockMetaOff >= header.offSuSv,
                  meta.blockMetaOff < header.offWeights else {
                throw .misaligned(section: "\(meta.name).block_meta", offset: meta.blockMetaOff)
            }
            let rbEnd = meta.blockMetaOff + UInt64(TFQ6RowBlockMeta.byteCount(nbr: nbr))
            guard rbEnd <= header.offWeights else {
                throw .overlapOrOverflow(section: "\(meta.name).block_meta")
            }
            return try TFQ6RowBlockMeta.parse(
                from: raw, offset: Int(meta.blockMetaOff), nbr: nbr, nbc: nbc, expectedWordCount: meta.wordCount)
        }
        let r = Int(meta.rateX2)
        guard TFQ6Constants.validRatesX2.contains(r) else { throw .invalidRate(r) }
        guard meta.blockMetaOff == 0 else {
            throw .invalidMetadata(name: meta.name, reason: "uniform tensor must have block_meta_off == 0")
        }
        let expected = UInt64(nbr) * UInt64(nbc) * 256 * UInt64(r)
        guard meta.wordCount == expected else {
            throw .invalidMetadata(name: meta.name, reason: "word_count \(meta.wordCount) != expected \(expected)")
        }
        return nil
    }

    private static func readU16Array(_ raw: UnsafeRawBufferPointer, offset: Int, count: Int) -> [UInt16] {
        var out = [UInt16]()
        out.reserveCapacity(count)
        for i in 0 ..< count { out.append(readLE16(raw, offset + i * 2)) }
        return out
    }

    private static func readU32Array(_ raw: UnsafeRawBufferPointer, offset: Int, count: Int) -> [UInt32] {
        var out = [UInt32]()
        out.reserveCapacity(count)
        for i in 0 ..< count { out.append(readLE32(raw, offset + i * 4)) }
        return out
    }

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
        let (bmetaOffs, offWeights) = computeBlockMetaLayout(buf.bmetaBlobs, start: TFQ6Constants.alignUp8(offSuSv + UInt64(buf.suSv.count * 2)))
        let totalSize = TFQ6Constants.alignUp16K(offWeights + UInt64(buf.words.count * 4))
        var out = Data(capacity: Int(totalSize))
        out.append(TFQ6ShardHeader(
            numTensors: UInt32(tensors.count), flags: headerFlags, offMeta: offMeta,
            offScales: offScales, offSuSv: offSuSv, offWeights: offWeights,
            totalScaleHalfs: UInt64(buf.scales.count), totalWeightWords: UInt64(buf.words.count)
        ).encode())
        for item in buf.pending {
            out.append(try encodeMeta(item, bmetaOffs: bmetaOffs))
        }
        padZeros(&out, to: Int(offScales))
        for s in buf.scales { appendLE16(&out, s) }
        padZeros(&out, to: Int(offSuSv))
        for v in buf.suSv { appendLE16(&out, v) }
        for (idx, blob) in buf.bmetaBlobs.enumerated() {
            padZeros(&out, to: Int(bmetaOffs[idx]))
            out.append(blob)
        }
        padZeros(&out, to: Int(offWeights))
        for w in buf.words { appendLE32(&out, w) }
        padZeros(&out, to: Int(totalSize))
        return out
    }

    private static func packShardBuffers(_ tensors: [TFQ6ShardTensorInput]) -> ShardBuffers {
        var buf = ShardBuffers()
        for t in tensors {
            let scOff = UInt32(buf.scales.count)
            buf.scales.append(contentsOf: t.scales)
            let suOff = t.su.map { let o = UInt32(buf.suSv.count); buf.suSv.append(contentsOf: $0); return o } ?? TFQ6Constants.noVec
            let svOff = t.sv.map { let o = UInt32(buf.suSv.count); buf.suSv.append(contentsOf: $0); return o } ?? TFQ6Constants.noVec
            let wordOff = UInt64(buf.words.count)
            buf.words.append(contentsOf: t.words)
            var rbIdx: Int?
            if let rbRates = t.rowBlockRates {
                let nbc = t.cols / 128
                var offs: [UInt64] = [0]
                var cur: UInt64 = 0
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
        for blob in blobs {
            offs.append(cursor)
            cursor = TFQ6Constants.alignUp8(cursor + UInt64(blob.count))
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
            name: item.input.name, rows: UInt32(item.input.rows), cols: UInt32(item.input.cols),
            origRows: UInt32(item.input.origRows), origCols: UInt32(item.input.origCols),
            rateX2: item.rbIdx == nil ? UInt32(item.input.rateX2) : 0, flags: flags,
            scOff: item.scOff, suOff: item.suOff, svOff: item.svOff, snrDB: item.input.snrDB,
            wordOff: item.wordOff, wordCount: UInt64(item.input.words.count),
            weightXXH64: TFQ6XXH64.hashWords(item.input.words, seed: 0),
            blockMetaOff: item.rbIdx.map { bmetaOffs[$0] } ?? 0
        )
        return try meta.encode()
    }

    private static func padZeros(_ out: inout Data, to target: Int) {
        if out.count < target {
            out.append(contentsOf: repeatElement(UInt8(0), count: target - out.count))
        }
    }
}
