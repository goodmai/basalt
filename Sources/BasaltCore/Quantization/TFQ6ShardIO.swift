import Darwin
import Foundation

public struct TFQ6ShardTensorInput: Sendable {
    public struct Geometry: Sendable {
        public let rows: Int
        public let cols: Int
        public let origRows: Int
        public let origCols: Int
        public init(rows: Int, cols: Int, origRows: Int = 0, origCols: Int = 0) {
            self.rows = rows; self.cols = cols; self.origRows = origRows; self.origCols = origCols
        }
    }

    public struct Payload: Sendable {
        public let scales: [UInt16]
        public let su: [UInt16]?
        public let sv: [UInt16]?
        public let words: [UInt32]
        public let rowBlockRates: [UInt8]?
        public init(scales: [UInt16], su: [UInt16]? = nil, sv: [UInt16]? = nil, words: [UInt32], rowBlockRates: [UInt8]? = nil) {
            self.scales = scales; self.su = su; self.sv = sv; self.words = words; self.rowBlockRates = rowBlockRates
        }
    }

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
        geometry: Geometry,
        encoding: (rateX2: Int, a8Hadamard: Bool, snrDB: Float),
        payload: Payload
    ) {
        self.name = name
        self.rows = geometry.rows; self.cols = geometry.cols
        self.origRows = geometry.origRows; self.origCols = geometry.origCols
        self.rateX2 = encoding.rateX2; self.a8Hadamard = encoding.a8Hadamard; self.snrDB = encoding.snrDB
        self.scales = payload.scales; self.su = payload.su; self.sv = payload.sv
        self.words = payload.words; self.rowBlockRates = payload.rowBlockRates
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
                let firstBlock = metas.lazy.filter(\.isMixed).map(\.blockMetaOff).min() ?? header.offWeights
                let vectors = suSv.prefix(Int((firstBlock - header.offSuSv) / 2))
                for meta in metas {
                    try validatePayload(meta, scales: scales, vectors: vectors)
                }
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

    static func validateFinite(
        _ values: ArraySlice<UInt16>, name: String, field: String
    ) throws(TFQ6FormatError) {
        guard values.allSatisfy({ Float16(bitPattern: $0).isFinite }) else {
            throw .invalidMetadata(name: name, reason: "non-finite \(field)")
        }
    }

    private static func validatePayload(
        _ meta: TFQ6TensorMeta, scales: [UInt16], vectors: ArraySlice<UInt16>
    ) throws(TFQ6FormatError) {
        let start = Int(meta.scOff)
        let count = Int(meta.rows / 128) * Int(meta.cols / 128)
        try validateFinite(scales[start ..< (start + count)], name: meta.name, field: "scales")
        if meta.hasSU {
            let end = Int(meta.suOff) + Int(meta.cols)
            guard end <= vectors.endIndex else { throw .overlapOrOverflow(section: "\(meta.name).su") }
            try validateFinite(vectors[Int(meta.suOff) ..< end], name: meta.name, field: "su")
        }
        if meta.hasSV {
            let end = Int(meta.svOff) + Int(meta.rows)
            guard end <= vectors.endIndex else { throw .overlapOrOverflow(section: "\(meta.name).sv") }
            try validateFinite(vectors[Int(meta.svOff) ..< end], name: meta.name, field: "sv")
        }
    }

    private static func validateMeta(
        _ meta: TFQ6TensorMeta, header: TFQ6ShardHeader, raw: UnsafeRawBufferPointer,
        suSvCap: Int, verifyChecksums: Bool
    ) throws(TFQ6FormatError) -> TFQ6RowBlockMeta? {
        try validateMetaShapeAndFlags(meta)
        try validateMetaBounds(meta, header: header, suSvCap: suSvCap)
        let rb: TFQ6RowBlockMeta?
        if try validatedBlockByteCount(meta, header: header) != nil {
            rb = try parseBlocks(meta, from: raw, offset: Int(meta.blockMetaOff))
        } else {
            rb = nil
        }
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
        guard meta.snrDB.isFinite else { throw .invalidMetadata(name: meta.name, reason: "non-finite snr_db") }
        guard (meta.flags & ~TFQ6Constants.validMetaFlags) == 0 else { throw .invalidFlags(meta.flags) }
    }

    private static func validateMetaBounds(_ meta: TFQ6TensorMeta, header: TFQ6ShardHeader, suSvCap: Int) throws(TFQ6FormatError) {
        let blocks = UInt64(meta.rows / 128) * UInt64(meta.cols / 128)
        guard UInt64(meta.scOff) &+ blocks <= header.totalScaleHalfs else { throw .overlapOrOverflow(section: "\(meta.name).scales") }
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
        guard !ov, wEnd <= header.totalWeightWords else { throw .overlapOrOverflow(section: "\(meta.name).weights") }
    }

    private static func validatedBlockByteCount(
        _ meta: TFQ6TensorMeta, header: TFQ6ShardHeader
    ) throws(TFQ6FormatError) -> Int? {
        let (nbr, nbc) = (Int(meta.rows / 128), Int(meta.cols / 128))
        if meta.isMixed {
            guard meta.rateX2 == 0 else { throw .invalidMetadata(name: meta.name, reason: "mixed tensor must have rate_x2 == 0") }
            guard meta.blockMetaOff.isMultiple(of: 8), meta.blockMetaOff >= header.offSuSv, meta.blockMetaOff < header.offWeights else {
                throw .misaligned(section: "\(meta.name).block_meta", offset: meta.blockMetaOff)
            }
            guard meta.blockMetaOff + UInt64(TFQ6RowBlockMeta.byteCount(nbr: nbr)) <= header.offWeights else {
                throw .overlapOrOverflow(section: "\(meta.name).block_meta")
            }
            return TFQ6RowBlockMeta.byteCount(nbr: nbr)
        }
        let r = Int(meta.rateX2)
        guard TFQ6Constants.validRatesX2.contains(r) else { throw .invalidRate(r) }
        guard meta.blockMetaOff == 0 else { throw .invalidMetadata(name: meta.name, reason: "uniform tensor must have block_meta_off == 0") }
        let expected = UInt64(nbr) * UInt64(nbc) * 256 * UInt64(r)
        guard meta.wordCount == expected else { throw .invalidMetadata(name: meta.name, reason: "word_count \(meta.wordCount) != expected \(expected)") }
        return nil
    }

    private static func readU16Array(_ raw: UnsafeRawBufferPointer, offset: Int, count: Int) -> [UInt16] {
        var out = [UInt16](); out.reserveCapacity(count)
        for i in 0 ..< count { out.append(readLE16(raw, offset + i * 2)) }
        return out
    }

    private static func readU32Array(_ raw: UnsafeRawBufferPointer, offset: Int, count: Int) -> [UInt32] {
        var out = [UInt32](); out.reserveCapacity(count)
        for i in 0 ..< count { out.append(readLE32(raw, offset + i * 4)) }
        return out
    }
}

extension TFQ6ParsedShard {
    package static func read(from file: URL, under directory: URL) throws -> Self {
        guard HubPathContainment.isContainedOrHubBlob(file, under: directory),
              let path = HubPathContainment.canonicalPath(file.path) else {
            throw BasaltError.modelConfigurationInvalid(path: file.path, reason: "TFQ6 shard escapes the model directory")
        }
        let descriptor = try PosixIO.openRegularReadOnly(path: path)
        let size = try descriptor.stat().st_size
        guard let count = Int(exactly: size), count >= TFQ6Constants.headerBytes else {
            throw BasaltError.weightsCorrupted(path: file.path, reason: "TFQ6 shard has a truncated header")
        }
        let mapping = Darwin.mmap(nil, count, PROT_READ, MAP_PRIVATE, descriptor.rawValue, 0)
        guard let mapping, mapping != MAP_FAILED else {
            throw BasaltError.weightsCorrupted(path: file.path, reason: "TFQ6 shard mapping failed")
        }
        let data = Data(bytesNoCopy: mapping, count: count, deallocator: .unmap)
        return try parse(data: data, verifyChecksums: true)
    }
}

extension TFQ6ParsedShard {
    private static func parseBlocks(
        _ meta: TFQ6TensorMeta, from raw: UnsafeRawBufferPointer, offset: Int
    ) throws(TFQ6FormatError) -> TFQ6RowBlockMeta {
        try TFQ6RowBlockMeta.parse(
            from: raw, offset: offset, nbr: Int(meta.rows / 128), nbc: Int(meta.cols / 128),
            expectedWordCount: meta.wordCount)
    }

    static func inspectedRates(header: TFQ6ShardHeader, file: FileHandle) throws -> Set<Int> {
        var names = Set<String>()
        var rates = Set<Int>()
        let suSvCap = Int((header.offWeights - header.offSuSv) / 2)
        for index in 0 ..< Int(header.numTensors) {
            try file.seek(toOffset: header.offMeta + UInt64(index) * UInt64(TFQ6Constants.metaBytes))
            let data = try file.read(upToCount: TFQ6Constants.metaBytes) ?? Data()
            let meta = try data.withUnsafeBytes { try TFQ6TensorMeta.parse(from: $0, offset: 0, index: index) }
            guard names.insert(meta.name).inserted else {
                throw TFQ6FormatError.invalidName(index: index, reason: "duplicate tensor name")
            }
            try validateMetaShapeAndFlags(meta)
            try validateMetaBounds(meta, header: header, suSvCap: suSvCap)
            if let count = try validatedBlockByteCount(meta, header: header) {
                try file.seek(toOffset: meta.blockMetaOff)
                let block = try file.read(upToCount: count) ?? Data()
                let parsed = try block.withUnsafeBytes { try parseBlocks(meta, from: $0, offset: 0) }
                rates.formUnion(parsed.rates.lazy.map(Int.init))
            } else {
                rates.insert(Int(meta.rateX2))
            }
        }
        return rates
    }
}
