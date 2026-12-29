import Foundation

public enum MACaQVQLayout: String, Codable, Sendable, Equatable, CaseIterable {
    case singleU16 = "single_u16"
    case singleU8 = "single_u8"
    case residual2x8 = "residual_2x8"
    case dim2U8 = "dim2_u8"
    case sign4U8 = "sign4_u8"
    case sign4U9 = "sign4_u9"

    public var vectorDim: Int { self == .dim2U8 ? 2 : 4 }
    public var numCodebooks: Int { self == .residual2x8 ? 2 : 1 }
    public var signBits: Int { isSigned ? 4 : 0 }
    public var isSigned: Bool { self == .sign4U8 || self == .sign4U9 }

    public var magnitudeBits: Int {
        switch self {
        case .singleU16: 16
        case .singleU8, .dim2U8, .sign4U8: 8
        case .residual2x8: 16
        case .sign4U9: 9
        }
    }

    public var bitsPerCodeWord: Int {
        switch self {
        case .singleU16, .residual2x8: 16
        case .singleU8, .dim2U8: 8
        case .sign4U8: 12
        case .sign4U9: 13
        }
    }

    public var expectedCodebookEntries: ClosedRange<Int> {
        switch self {
        case .singleU16: 1 ... 65_536
        case .singleU8, .residual2x8, .dim2U8, .sign4U8: 256 ... 256
        case .sign4U9: 512 ... 512
        }
    }

    package var indexBitWidth: Int { bitsPerCodeWord / vectorDim }

    package func acceptsIndexBitWidth(_ bits: Int) -> Bool {
        bits == indexBitWidth || bits == 4
    }

    public var idealIndexBitsPerWeight: Double {
        Double(bitsPerCodeWord) / Double(vectorDim)
    }

    public var defaultCodebookSize: Int {
        expectedCodebookEntries.upperBound
    }

    public var shortAlias: String {
        switch self {
        case .singleU16: "u16"
        case .singleU8: "u8"
        case .residual2x8: "r2"
        case .dim2U8: "d2"
        case .sign4U8: "s8"
        case .sign4U9: "s9"
        }
    }

    public static func parseAlias(_ raw: String) -> MACaQVQLayout? {
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let exact = MACaQVQLayout(rawValue: normalized) { return exact }
        switch normalized {
        case "u16": return .singleU16
        case "u8": return .singleU8
        case "r2": return .residual2x8
        case "d2": return .dim2U8
        case "s8": return .sign4U8
        case "s9": return .sign4U9
        default: return nil
        }
    }

    public func physicalWordsPerRow(columns: Int) throws(BasaltError) -> Int {
        guard columns > 0, columns.isMultiple(of: vectorDim) else {
            throw .modelConfigurationInvalid(
                path: rawValue,
                reason: "columns \(columns) must be positive and divisible by vectorDim \(vectorDim)")
        }
        let numVecs = UInt64(columns / vectorDim)
        let (totalBits, ov) = numVecs.multipliedReportingOverflow(by: UInt64(bitsPerCodeWord))
        guard !ov else {
            throw .modelConfigurationInvalid(path: rawValue, reason: "bit count overflow for columns \(columns)")
        }
        let (padded, padOv) = totalBits.addingReportingOverflow(31)
        guard !padOv else {
            throw .modelConfigurationInvalid(path: rawValue, reason: "bit count overflow for columns \(columns)")
        }
        let words64 = padded / 32
        guard let words = Int(exactly: words64), words <= Int(Int32.max) else {
            throw .modelConfigurationInvalid(path: rawValue, reason: "word count exceeds Int32 for columns \(columns)")
        }
        return words
    }

    public func physicalIndexBPW(columns: Int) throws(BasaltError) -> Double {
        let words = try physicalWordsPerRow(columns: columns)
        return Double(UInt64(words) * 32) / Double(columns)
    }

    public func checkedCodeBytes(leadingShape: [Int], columns: Int) throws(BasaltError) -> UInt64 {
        let words = try physicalWordsPerRow(columns: columns)
        var count = UInt64(words)
        for dim in leadingShape {
            guard dim > 0 else {
                throw .modelConfigurationInvalid(path: rawValue, reason: "non-positive shape dim \(dim)")
            }
            let (next, ov) = count.multipliedReportingOverflow(by: UInt64(dim))
            guard !ov else {
                throw .modelConfigurationInvalid(path: rawValue, reason: "code byte overflow")
            }
            count = next
        }
        let (bytes, byteOv) = count.multipliedReportingOverflow(by: 4)
        guard !byteOv else {
            throw .modelConfigurationInvalid(path: rawValue, reason: "code byte overflow")
        }
        return bytes
    }

    public func codebookShape(entries: Int, experts: Int? = nil) -> [Int] {
        var shape: [Int] = []
        if let experts { shape.append(experts) }
        if numCodebooks > 1 { shape.append(numCodebooks) }
        shape.append(entries)
        shape.append(vectorDim)
        return shape
    }

    public func validateManifestFields(
        vectorDim: Int?,
        numCodebooks: Int?,
        signBits: Int?,
        codebookSize: Int?,
        path: String
    ) throws(BasaltError) {
        if let vectorDim, vectorDim != self.vectorDim {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "vq_layout \(rawValue) requires vector_dim \(self.vectorDim), got \(vectorDim)")
        }
        if let numCodebooks, numCodebooks != self.numCodebooks {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "vq_layout \(rawValue) requires num_codebooks \(self.numCodebooks), got \(numCodebooks)")
        }
        if isSigned {
            guard signBits == self.signBits else {
                throw .modelConfigurationInvalid(
                    path: path,
                    reason: "vq_layout \(rawValue) requires vq_sign_bits \(self.signBits), got \(signBits.map(String.init) ?? "nil")")
            }
        } else if let signBits {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "unsigned vq_layout \(rawValue) must not specify vq_sign_bits (\(signBits))")
        }
        if let codebookSize, !expectedCodebookEntries.contains(codebookSize) {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "vq_layout \(rawValue) requires codebook_size in \(expectedCodebookEntries), got \(codebookSize)")
        }
    }
}
