import BasaltCore
import Foundation
import MLX

public enum PLEGGUFFormat: String, Sendable, Equatable, CaseIterable {
    case iq4NL = "IQ4_NL"
    case q5_0 = "Q5_0"
    case f8E4M3 = "F8_E4M3"
    case q5_1 = "Q5_1"
    case q8_0 = "Q8_0"
    case q4_0 = "Q4_0"
    case bf16 = "BF16"
    case nvfp4 = "NVFP4"
}

public struct PLEFormatInfo: Sendable, Equatable {
    public let format: PLEGGUFFormat
    public let ggufRawType: UInt32
    public let blockElements: Int
    public let blockBytes: Int
    public let needsScale: Bool

    public func rowBytes(embedDim: Int) -> Int {
        switch format {
        case .nvfp4: embedDim / 2 + embedDim / 16
        default: (embedDim / blockElements) * blockBytes
        }
    }

    public func embedDim(fromTensorFirstDim dim0: Int) -> Int? {
        switch format {
        case .nvfp4:
            guard dim0 > 0, (dim0 * 16).isMultiple(of: 9) else { return nil }
            let dim = (dim0 * 16) / 9
            return dim.isMultiple(of: 16) ? dim : nil
        default:
            guard dim0 > 0, dim0.isMultiple(of: blockElements) else { return nil }
            return dim0
        }
    }

    public static let allFormats: [PLEFormatInfo] = [
        PLEFormatInfo(format: .iq4NL, ggufRawType: 20, blockElements: 32, blockBytes: 18, needsScale: false),
        PLEFormatInfo(format: .q5_0, ggufRawType: 6, blockElements: 32, blockBytes: 22, needsScale: false),
        PLEFormatInfo(format: .f8E4M3, ggufRawType: 24, blockElements: 1, blockBytes: 1, needsScale: true),
        PLEFormatInfo(format: .q5_1, ggufRawType: 7, blockElements: 32, blockBytes: 24, needsScale: false),
        PLEFormatInfo(format: .q8_0, ggufRawType: 8, blockElements: 32, blockBytes: 34, needsScale: false),
        PLEFormatInfo(format: .q4_0, ggufRawType: 2, blockElements: 32, blockBytes: 18, needsScale: false),
        PLEFormatInfo(format: .bf16, ggufRawType: 30, blockElements: 1, blockBytes: 2, needsScale: false),
        PLEFormatInfo(format: .nvfp4, ggufRawType: 24, blockElements: 16, blockBytes: 9, needsScale: true),
    ]

    public static func info(for format: PLEGGUFFormat) -> PLEFormatInfo {
        allFormats.first { $0.format == format }!
    }

    public static func resolve(rawType: UInt32, metadata: [String: GGUFValue]) -> PLEFormatInfo? {
        if rawType == 24 {
            if case .string(let tag) = metadata["strata.ple.format"],
               tag.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().hasPrefix("nvfp4") {
                return info(for: .nvfp4)
            }
            return info(for: .f8E4M3)
        }
        return allFormats.first { $0.ggufRawType == rawType }
    }

    public static var supportedFormatListText: String {
        allFormats.map(\.format.rawValue).joined(separator: ", ")
    }
}

public struct PLEDecodeSpec: Sendable, Equatable {
    public let format: PLEGGUFFormat
    public let scale: Float

    public init(format: PLEGGUFFormat, scale: Float = 1.0) {
        self.format = format
        self.scale = scale
    }
}

public enum PLEQ4Dequant {
    private static let e2m1Magnitudes: [Float] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

    public static func e4m3ToFloat(_ code: UInt8) -> Float {
        let sign = (code >> 7) != 0
        let exp = Int((code >> 3) & 15)
        let mant = Int(code & 7)
        let mag: Float
        if exp == 15 && mant == 7 {
            mag = 0.0
        } else if exp == 0 {
            mag = scalbn(Float(mant) / 8.0, -6)
        } else {
            mag = scalbn(1.0 + Float(mant) / 8.0, exp - 7)
        }
        return sign ? -mag : mag
    }

    public static func decodeRows(
        scratch: [UInt8],
        weightBytes: Int,
        uniqueCount: Int,
        embedDim: Int,
        spec: PLEDecodeSpec,
        outputDType: DType
    ) -> MLXArray {
        guard uniqueCount > 0, embedDim > 0 else {
            return MLXArray.zeros([0, embedDim], dtype: outputDType)
        }
        let raw = scratch.span.extracting(0 ..< weightBytes)
        let floats = decodeFloats(raw: raw, uniqueCount: uniqueCount, embedDim: embedDim, format: spec.format, scale: spec.scale)
        return MLXArray(floats, [uniqueCount, embedDim]).asType(outputDType)
    }

    public static func decodeFloats(
        raw: Span<UInt8>,
        uniqueCount: Int,
        embedDim: Int,
        format: PLEGGUFFormat,
        scale: Float
    ) -> [Float] {
        let rawBytes = raw.bytes
        switch format {
        case .iq4NL:
            return GGUFDequant.floats(rawBytes, type: .iq4NL, count: uniqueCount * embedDim)
        case .q4_0:
            return GGUFDequant.floats(rawBytes, type: .q4_0, count: uniqueCount * embedDim)
        case .q8_0:
            return GGUFDequant.floats(rawBytes, type: .q8_0, count: uniqueCount * embedDim)
        case .bf16:
            return GGUFDequant.floats(rawBytes, type: .bf16, count: uniqueCount * embedDim)
        case .q5_0:
            return decodeQ5_0(raw: raw, count: uniqueCount * embedDim)
        case .q5_1:
            return decodeQ5_1(raw: raw, count: uniqueCount * embedDim)
        case .f8E4M3:
            return decodeF8E4M3(raw: raw, count: uniqueCount * embedDim, scale: scale)
        case .nvfp4:
            return decodeNVFP4(raw: raw, uniqueCount: uniqueCount, embedDim: embedDim, scale: scale)
        }
    }

    private static func decodeQ5_0(raw: Span<UInt8>, count: Int) -> [Float] {
        let rawBytes = raw.bytes
        let blocks = count / 32
        var out = [Float](repeating: 0, count: count)
        for blk in 0 ..< blocks {
            let base = blk * 22
            let d = Float(Float16(bitPattern: UInt16(littleEndian: rawBytes.unsafeLoadUnaligned(fromByteOffset: base, as: UInt16.self))))
            let qh = UInt32(littleEndian: rawBytes.unsafeLoadUnaligned(fromByteOffset: base + 2, as: UInt32.self))
            for j in 0 ..< 16 {
                let byte = raw[base + 6 + j]
                let lo = Int(byte & 0x0f) | (Int((qh >> j) & 1) << 4)
                let hi = Int(byte >> 4) | (Int((qh >> (j + 16)) & 1) << 4)
                out[blk * 32 + j] = Float(lo - 16) * d
                out[blk * 32 + j + 16] = Float(hi - 16) * d
            }
        }
        return out
    }

    private static func decodeQ5_1(raw: Span<UInt8>, count: Int) -> [Float] {
        let rawBytes = raw.bytes
        let blocks = count / 32
        var out = [Float](repeating: 0, count: count)
        for blk in 0 ..< blocks {
            let base = blk * 24
            let d = Float(Float16(bitPattern: UInt16(littleEndian: rawBytes.unsafeLoadUnaligned(fromByteOffset: base, as: UInt16.self))))
            let m = Float(Float16(bitPattern: UInt16(littleEndian: rawBytes.unsafeLoadUnaligned(fromByteOffset: base + 2, as: UInt16.self))))
            let qh = UInt32(littleEndian: rawBytes.unsafeLoadUnaligned(fromByteOffset: base + 4, as: UInt32.self))
            for j in 0 ..< 16 {
                let byte = raw[base + 8 + j]
                let lo = Int(byte & 0x0f) | (Int((qh >> j) & 1) << 4)
                let hi = Int(byte >> 4) | (Int((qh >> (j + 16)) & 1) << 4)
                out[blk * 32 + j] = Float(lo) * d + m
                out[blk * 32 + j + 16] = Float(hi) * d + m
            }
        }
        return out
    }

    private static func decodeF8E4M3(raw: Span<UInt8>, count: Int, scale: Float) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        for idx in 0 ..< count {
            out[idx] = e4m3ToFloat(raw[idx]) * scale
        }
        return out
    }

    private static func decodeNVFP4(raw: Span<UInt8>, uniqueCount: Int, embedDim: Int, scale: Float) -> [Float] {
        let packedBytes = embedDim / 2
        let rowBytes = packedBytes + embedDim / 16
        var out = [Float](repeating: 0, count: uniqueCount * embedDim)
        for r in 0 ..< uniqueCount {
            let rowBase = r * rowBytes
            for j in 0 ..< embedDim {
                let packed = raw[rowBase + (j >> 1)]
                let code = (j & 1) == 0 ? (packed & 0x0f) : (packed >> 4)
                let mag = e2m1Magnitudes[Int(code & 7)]
                let signed = (code & 8) != 0 ? -mag : mag
                let blkScale = e4m3ToFloat(raw[rowBase + packedBytes + (j >> 4)])
                out[r * embedDim + j] = signed * blkScale * scale
            }
        }
        return out
    }
}

extension NGramRowStore {
    public static func isPLETableOnlyGGUF(url: URL) throws(BasaltError) -> Bool {
        let (header, _) = try GGUFHeaderInfo.read(from: url)
        if case .string(let arch) = header.metadata["general.architecture"],
           arch.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == "strata-ple" {
            return true
        }
        if case .string = header.metadata["strata.ple.format"], header.tensors.count == 1 {
            return true
        }
        return header.tensors.count == 1 && (
            header.tensors[0].name == Edge0PLEGGUFHeader.tensorName
                || header.tensors[0].name == "blk.0.engram.table.weight"
        )
    }

    public convenience init(
        pleQ4GGUF url: URL,
        config: NGramRowStoreConfig = NGramRowStoreConfig()
    ) throws(BasaltError) {
        let resolved = try Self.makePLEQ4Index(url: url)
        try self.init(preindexed: resolved.index, urls: [url], config: config)
    }

    public static func makePLEQ4Index(
        url: URL
    ) throws(BasaltError) -> (index: NGramTableIndex, format: PLEFormatInfo, scale: Float) {
        let (header, fileSize) = try GGUFHeaderInfo.read(from: url)
        let candidate = header.tensor(Edge0PLEGGUFHeader.tensorName)
            ?? header.tensors.first(where: { $0.dims.count == 2 && PLEFormatInfo.resolve(rawType: $0.rawType, metadata: header.metadata) != nil })
        guard let tensor = candidate,
              tensor.dims.count == 2,
              let fmt = PLEFormatInfo.resolve(rawType: tensor.rawType, metadata: header.metadata) else {
            throw .inferenceError(
                "ngram row store: \(url.lastPathComponent) has no 2D PLE tensor in supported formats (\(PLEFormatInfo.supportedFormatListText))"
            )
        }
        guard let embedDim = fmt.embedDim(fromTensorFirstDim: tensor.dims[0]), tensor.dims[1] > 0 else {
            throw .inferenceError("ngram row store: invalid \(fmt.format.rawValue) PLE dimensions \(tensor.dims)")
        }
        let totalRows = tensor.dims[1]
        let rowBytes = fmt.rowBytes(embedDim: embedDim)
        let totalBytes = try checkedByteSpan(rowCount: totalRows, rowBytes: rowBytes, offset: tensor.byteOffset, fileSize: fileSize, name: tensor.name)
        let scale = resolvePLEScale(fmt: fmt, metadata: header.metadata)
        let span = NGramShardSpan(
            logicalShard: 0,
            rowStart: 0,
            rowCount: totalRows,
            weightFileIndex: 0,
            weightOffset: tensor.byteOffset,
            scalesFileIndex: nil,
            scalesOffset: nil,
            biasesFileIndex: nil,
            biasesOffset: nil
        )
        let index = NGramTableIndex(
            tablePrefix: tensor.name,
            totalRows: totalRows,
            embedDim: embedDim,
            weightCols: rowBytes,
            groupCount: 1,
            weightDType: .uint8,
            scalesDType: nil,
            biasesDType: nil,
            quantization: nil,
            rowWeightBytes: rowBytes,
            rowScalesBytes: 0,
            rowBiasesBytes: 0,
            shards: [span],
            fp8Scale: fmt.format == .f8E4M3 ? scale : nil,
            ggmlType: nil,
            pleFormatTag: "\(fmt.format.rawValue)|\(scale.bitPattern)"
        )
        _ = totalBytes
        return (index, fmt, scale)
    }

    package static func decodePLEQ4Batch(
        scratch: [UInt8],
        weightBytes: Int,
        uniqueCount: Int,
        index: NGramTableIndex,
        tag: String
    ) -> MLXArray {
        let parts = tag.split(separator: "|", maxSplits: 1)
        let fmt = parts.first.flatMap { PLEGGUFFormat(rawValue: String($0)) } ?? .iq4NL
        let scale: Float = (parts.count == 2 ? UInt32(parts[1]).map(Float.init(bitPattern:)) : nil) ?? 1.0
        return PLEQ4Dequant.decodeRows(
            scratch: scratch,
            weightBytes: weightBytes,
            uniqueCount: uniqueCount,
            embedDim: index.embedDim,
            spec: PLEDecodeSpec(format: fmt, scale: scale),
            outputDType: index.outputDType
        )
    }

    public static func auditPLETable(url: URL, sampleRows: [Int]) throws(BasaltError) -> Bool {
        let store = try NGramRowStore(pleQ4GGUF: url)
        defer { store.close() }
        let bounded = sampleRows.filter { $0 >= 0 && $0 < store.index.totalRows }
        guard !bounded.isEmpty else { return true }
        let tensor = try store.lookup(bounded)
        eval(tensor)
        return all(isFinite(tensor)).item(Bool.self)
    }

    private static func checkedByteSpan(
        rowCount: Int,
        rowBytes: Int,
        offset: Int64,
        fileSize: Int64,
        name: String
    ) throws(BasaltError) -> Int64 {
        let (bytes, ov1) = Int64(rowCount).multipliedReportingOverflow(by: Int64(rowBytes))
        let (end, ov2) = offset.addingReportingOverflow(bytes)
        guard !ov1, !ov2, bytes > 0, offset >= 0, end <= fileSize else {
            throw .inferenceError("ngram row store: PLE tensor '\(name)' byte span overflows EOF (\(fileSize))")
        }
        return bytes
    }

    private static func resolvePLEScale(fmt: PLEFormatInfo, metadata: [String: GGUFValue]) -> Float {
        guard fmt.needsScale else { return 1.0 }
        if case .float(let val) = metadata["strata.ple.scale"] { return Float(val) }
        if case .float(let val) = metadata["edge0.ple.scale"] { return Float(val) }
        return 1.0
    }
}
