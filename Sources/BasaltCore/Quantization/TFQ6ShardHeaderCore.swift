import Foundation

public struct TFQ6ShardHeader: Sendable, Equatable {
    public struct LayoutOffsets: Sendable, Equatable {
        public let meta: UInt64
        public let scales: UInt64
        public let suSv: UInt64
        public let weights: UInt64
        public init(meta: UInt64 = UInt64(TFQ6Constants.headerBytes), scales: UInt64, suSv: UInt64, weights: UInt64) {
            self.meta = meta; self.scales = scales; self.suSv = suSv; self.weights = weights
        }
    }

    public struct Identity: Sendable, Equatable {
        public let magic: UInt32
        public let version: UInt32
        public static let current = Identity(magic: TFQ6Constants.magicTFP6, version: TFQ6Constants.formatVersion)
        public init(magic: UInt32, version: UInt32) { self.magic = magic; self.version = version }
    }

    public struct Counts: Sendable, Equatable {
        public let scaleHalfs: UInt64
        public let weightWords: UInt64
        public init(scaleHalfs: UInt64, weightWords: UInt64) { self.scaleHalfs = scaleHalfs; self.weightWords = weightWords }
    }

    public let magic: UInt32
    public let version: UInt32
    public let numTensors: UInt32
    public let flags: UInt32
    public let offMeta: UInt64
    public let offScales: UInt64
    public let offSuSv: UInt64
    public let offWeights: UInt64
    public let totalScaleHalfs: UInt64
    public let totalWeightWords: UInt64

    public init(
        header: Identity = .current,
        numTensors: UInt32,
        flags: UInt32 = 0,
        offsets: LayoutOffsets,
        counts: Counts
    ) {
        self.magic = header.magic
        self.version = header.version
        self.numTensors = numTensors
        self.flags = flags
        self.offMeta = offsets.meta
        self.offScales = offsets.scales
        self.offSuSv = offsets.suSv
        self.offWeights = offsets.weights
        self.totalScaleHalfs = counts.scaleHalfs
        self.totalWeightWords = counts.weightWords
    }

    public static func parse(from raw: UnsafeRawBufferPointer) throws(TFQ6FormatError) -> TFQ6ShardHeader {
        try parse(prefix: raw, fileSize: UInt64(raw.count))
    }

    static func parse(prefix raw: UnsafeRawBufferPointer, fileSize: UInt64) throws(TFQ6FormatError) -> TFQ6ShardHeader {
        guard raw.count >= TFQ6Constants.headerBytes else {
            throw .truncated(expected: TFQ6Constants.headerBytes, actual: raw.count)
        }
        let header = TFQ6ShardHeader(
            header: Identity(magic: readLE32(raw, 0), version: readLE32(raw, 4)),
            numTensors: readLE32(raw, 8),
            flags: readLE32(raw, 12),
            offsets: LayoutOffsets(
                meta: readLE64(raw, 16), scales: readLE64(raw, 24),
                suSv: readLE64(raw, 32), weights: readLE64(raw, 40)
            ),
            counts: Counts(scaleHalfs: readLE64(raw, 48), weightWords: readLE64(raw, 56))
        )
        try header.validate(fileSize: fileSize)
        return header
    }

    public func validate(fileSize: UInt64) throws(TFQ6FormatError) {
        guard magic == TFQ6Constants.magicTFP6 else { throw .invalidMagic(magic) }
        guard version == TFQ6Constants.formatVersion else { throw .invalidVersion(version) }
        guard (flags & ~TFQ6Constants.validHeaderFlags) == 0 else { throw .invalidFlags(flags) }
        guard fileSize % TFQ6Constants.align16K == 0 else { throw .misaligned(section: "file", offset: fileSize) }
        guard offScales % TFQ6Constants.align16K == 0 else { throw .misaligned(section: "scales", offset: offScales) }
        guard offSuSv % TFQ6Constants.align16K == 0 else { throw .misaligned(section: "su_sv", offset: offSuSv) }
        guard offWeights % TFQ6Constants.align16K == 0 else { throw .misaligned(section: "weights", offset: offWeights) }
        let (metaBytes, mOv) = UInt64(numTensors).multipliedReportingOverflow(by: UInt64(TFQ6Constants.metaBytes))
        let (metaEnd, meOv) = offMeta.addingReportingOverflow(metaBytes)
        let (scaleBytes, sOv) = totalScaleHalfs.multipliedReportingOverflow(by: 2)
        let (scalesEnd, seOv) = offScales.addingReportingOverflow(scaleBytes)
        let (weightBytes, wOv) = totalWeightWords.multipliedReportingOverflow(by: 4)
        let (weightsEnd, weOv) = offWeights.addingReportingOverflow(weightBytes)
        guard !mOv, !meOv, !sOv, !seOv, !wOv, !weOv,
              offMeta >= UInt64(TFQ6Constants.headerBytes),
              metaEnd <= offScales, scalesEnd <= offSuSv,
              offSuSv <= offWeights, weightsEnd <= fileSize else {
            throw .overlapOrOverflow(section: "header")
        }
    }

    public func encode() -> Data {
        var out = Data(capacity: TFQ6Constants.headerBytes)
        appendLE32(&out, magic); appendLE32(&out, version)
        appendLE32(&out, numTensors); appendLE32(&out, flags)
        appendLE64(&out, offMeta); appendLE64(&out, offScales)
        appendLE64(&out, offSuSv); appendLE64(&out, offWeights)
        appendLE64(&out, totalScaleHalfs); appendLE64(&out, totalWeightWords)
        return out
    }
}

public struct TFQ6TensorMeta: Sendable, Equatable {
    public struct Geometry: Sendable, Equatable {
        public let rows: UInt32
        public let cols: UInt32
        public let origRows: UInt32
        public let origCols: UInt32
        public init(rows: UInt32, cols: UInt32, origRows: UInt32 = 0, origCols: UInt32 = 0) {
            self.rows = rows; self.cols = cols; self.origRows = origRows; self.origCols = origCols
        }
    }

    public struct Stream: Sendable, Equatable {
        public let wordOff: UInt64
        public let wordCount: UInt64
        public let weightXXH64: UInt64
        public let blockMetaOff: UInt64
        public init(wordOff: UInt64, wordCount: UInt64, weightXXH64: UInt64, blockMetaOff: UInt64 = 0) {
            self.wordOff = wordOff; self.wordCount = wordCount
            self.weightXXH64 = weightXXH64; self.blockMetaOff = blockMetaOff
        }
    }

    public let name: String
    public let rows: UInt32
    public let cols: UInt32
    public let origRows: UInt32
    public let origCols: UInt32
    public let rateX2: UInt32
    public let flags: UInt32
    public let scOff: UInt32
    public let suOff: UInt32
    public let svOff: UInt32
    public let snrDB: Float
    public let wordOff: UInt64
    public let wordCount: UInt64
    public let weightXXH64: UInt64
    public let blockMetaOff: UInt64

    public var effectiveOrigRows: Int { Int(origRows == 0 ? rows : origRows) }
    public var effectiveOrigCols: Int { Int(origCols == 0 ? cols : origCols) }
    public var hasSU: Bool { (flags & TFQ6Constants.flagHasSU) != 0 }
    public var hasSV: Bool { (flags & TFQ6Constants.flagHasSV) != 0 }
    public var isMixed: Bool { (flags & TFQ6Constants.flagPerRowBlkRate) != 0 }
    public var hasA8: Bool { (flags & TFQ6Constants.flagA8Hadamard) != 0 }

    public struct Encoding: Sendable, Equatable {
        public let rateX2: UInt32
        public let flags: UInt32
        public let snrDB: Float
        public init(rateX2: UInt32, flags: UInt32, snrDB: Float) {
            self.rateX2 = rateX2; self.flags = flags; self.snrDB = snrDB
        }
    }

    public struct Offsets: Sendable, Equatable {
        public let sc: UInt32
        public let su: UInt32
        public let sv: UInt32
        public init(sc: UInt32, su: UInt32, sv: UInt32) {
            self.sc = sc; self.su = su; self.sv = sv
        }
    }

    public init(
        name: String,
        geometry: Geometry,
        encoding: Encoding,
        offsets: Offsets,
        stream: Stream
    ) {
        self.name = name
        self.rows = geometry.rows; self.cols = geometry.cols
        self.origRows = geometry.origRows; self.origCols = geometry.origCols
        self.rateX2 = encoding.rateX2; self.flags = encoding.flags; self.snrDB = encoding.snrDB
        self.scOff = offsets.sc; self.suOff = offsets.su; self.svOff = offsets.sv
        self.wordOff = stream.wordOff; self.wordCount = stream.wordCount
        self.weightXXH64 = stream.weightXXH64; self.blockMetaOff = stream.blockMetaOff
    }

    public static func parse(from raw: UnsafeRawBufferPointer, offset: Int, index: Int) throws(TFQ6FormatError) -> TFQ6TensorMeta {
        guard offset + TFQ6Constants.metaBytes <= raw.count else {
            throw .truncated(expected: offset + TFQ6Constants.metaBytes, actual: raw.count)
        }
        var nameBytes = [UInt8]()
        var nulFound = false
        for i in 0 ..< 56 {
            let byte = raw[offset + i]
            if byte == 0 { nulFound = true; break }
            nameBytes.append(byte)
        }
        guard nulFound, !nameBytes.isEmpty, let decodedName = String(bytes: nameBytes, encoding: .utf8) else {
            throw .invalidName(index: index, reason: "must be 1..55 UTF-8 bytes and NUL-terminated")
        }
        return TFQ6TensorMeta(
            name: decodedName,
            geometry: Geometry(rows: readLE32(raw, offset + 56), cols: readLE32(raw, offset + 60),
                               origRows: readLE32(raw, offset + 64), origCols: readLE32(raw, offset + 68)),
            encoding: Encoding(rateX2: readLE32(raw, offset + 72), flags: readLE32(raw, offset + 76), snrDB: Float(bitPattern: readLE32(raw, offset + 92))),
            offsets: Offsets(sc: readLE32(raw, offset + 80), su: readLE32(raw, offset + 84), sv: readLE32(raw, offset + 88)),
            stream: Stream(wordOff: readLE64(raw, offset + 96), wordCount: readLE64(raw, offset + 104),
                           weightXXH64: readLE64(raw, offset + 112), blockMetaOff: readLE64(raw, offset + 120))
        )
    }

    public func encode() throws(TFQ6FormatError) -> Data {
        let utf8 = Array(name.utf8)
        guard !utf8.isEmpty, utf8.count <= 55, !utf8.contains(0) else {
            throw .invalidName(index: 0, reason: "name length must be 1..55 bytes")
        }
        var out = Data(capacity: TFQ6Constants.metaBytes)
        out.append(contentsOf: utf8)
        out.append(contentsOf: repeatElement(UInt8(0), count: 56 - utf8.count))
        appendLE32(&out, rows); appendLE32(&out, cols); appendLE32(&out, origRows); appendLE32(&out, origCols)
        appendLE32(&out, rateX2); appendLE32(&out, flags)
        appendLE32(&out, scOff); appendLE32(&out, suOff); appendLE32(&out, svOff); appendLE32(&out, snrDB.bitPattern)
        appendLE64(&out, wordOff); appendLE64(&out, wordCount); appendLE64(&out, weightXXH64); appendLE64(&out, blockMetaOff)
        return out
    }
}

public struct TFQ6RowBlockMeta: Sendable, Equatable {
    public let rates: [UInt8]
    public let wordOffs: [UInt64]

    public static func byteCount(nbr: Int) -> Int {
        ((nbr + 7) & ~7) + (nbr + 1) * 8
    }

    public static func parse(
        from raw: UnsafeRawBufferPointer, offset: Int, nbr: Int, nbc: Int, expectedWordCount: UInt64
    ) throws(TFQ6FormatError) -> TFQ6RowBlockMeta {
        let need = byteCount(nbr: nbr)
        guard nbr > 0, nbc > 0, offset >= 0, offset + need <= raw.count else {
            throw .truncated(expected: offset + need, actual: raw.count)
        }
        let pad = (8 - (nbr & 7)) & 7
        for i in 0 ..< pad where raw[offset + nbr + i] != 0 {
            throw .invalidMetadata(name: "rowblk_meta", reason: "non-zero padding byte")
        }
        var rates: [UInt8] = []
        rates.reserveCapacity(nbr)
        for br in 0 ..< nbr { rates.append(raw[offset + br]) }
        var offs: [UInt64] = []
        offs.reserveCapacity(nbr + 1)
        let offsBase = offset + nbr + pad
        for br in 0 ... nbr { offs.append(readLE64(raw, offsBase + br * 8)) }
        guard offs[0] == 0 else {
            throw .invalidMetadata(name: "rowblk_meta", reason: "word_offs[0] must be 0")
        }
        var cur: UInt64 = 0
        for br in 0 ..< nbr {
            let r = Int(rates[br])
            guard TFQ6Constants.validRatesX2.contains(r) else { throw .invalidRate(r) }
            guard offs[br] == cur else { throw .invalidMetadata(name: "rowblk_meta", reason: "word_offs mismatch at block \(br)") }
            cur &+= UInt64(nbc) &* 256 &* UInt64(r)
            guard offs[br + 1] == cur else { throw .invalidMetadata(name: "rowblk_meta", reason: "word_offs end mismatch at block \(br)") }
        }
        guard cur == expectedWordCount else { throw .invalidMetadata(name: "rowblk_meta", reason: "total word count mismatch") }
        return TFQ6RowBlockMeta(rates: rates, wordOffs: offs)
    }

    public func encode() -> Data {
        let nbr = rates.count
        let pad = (8 - (nbr & 7)) & 7
        var out = Data(capacity: Self.byteCount(nbr: nbr))
        out.append(contentsOf: rates)
        out.append(contentsOf: repeatElement(UInt8(0), count: pad))
        for off in wordOffs { appendLE64(&out, off) }
        return out
    }
}
