import Foundation

public struct GGUFQuantTypeEntry: Codable, Sendable, Equatable {
    public let typeName: String
    public let tensorCount: Int
    public let elementCount: Int64
    public let byteCount: Int64
    public let bitsPerWeight: Double

    enum CodingKeys: String, CodingKey {
        case typeName = "type_name"
        case tensorCount = "tensor_count"
        case elementCount = "element_count"
        case byteCount = "byte_count"
        case bitsPerWeight = "bits_per_weight"
    }
}

public struct GGUFQuantBreakdown: Codable, Sendable, Equatable {
    public let generalFileType: UInt32?
    public let claimedTypeName: String?
    public let dominantQuantType: String?
    public let isMixedQuant: Bool
    public let effectiveBitsPerWeight: Double
    public let entries: [GGUFQuantTypeEntry]
    public let mismatchReason: String?

    enum CodingKeys: String, CodingKey {
        case entries
        case generalFileType = "general_file_type"
        case claimedTypeName = "claimed_type_name"
        case dominantQuantType = "dominant_quant_type"
        case isMixedQuant = "is_mixed_quant"
        case effectiveBitsPerWeight = "effective_bits_per_weight"
        case mismatchReason = "mismatch_reason"
    }
}

extension GGUFHeaderInfo {
    public func quantBreakdown() -> GGUFQuantBreakdown {
        var counts: [String: (tensors: Int, elements: Int64, bytes: Int64, bpw: Double)] = [:]
        var totalElements: Int64 = 0
        var totalBits: Double = 0
        for tensor in tensors {
            let elems = Self.saturatingElements(dims: tensor.dims)
            let typeName = tensor.ggmlType?.name ?? "raw_\(tensor.rawType)"
            let bpw = tensor.ggmlType?.bitsPerWeight ?? 0
            let byteSize = Self.tensorByteSize(elements: elems, ggml: tensor.ggmlType)
            var bucket = counts[typeName, default: (0, 0, 0, bpw)]
            bucket.tensors += 1
            bucket.elements = Self.saturatingAdd(bucket.elements, elems)
            bucket.bytes = Self.saturatingAdd(bucket.bytes, byteSize)
            counts[typeName] = bucket
            totalElements = Self.saturatingAdd(totalElements, elems)
            totalBits += Double(elems) * bpw
        }
        let entries = counts.keys.sorted().map { key in
            let bucket = counts[key]!
            return GGUFQuantTypeEntry(
                typeName: key,
                tensorCount: bucket.tensors,
                elementCount: bucket.elements,
                byteCount: bucket.bytes,
                bitsPerWeight: bucket.bpw
            )
        }
        let quantEntries = entries.filter { !Self.isUnquantizedType($0.typeName) }
        let dominant = (quantEntries.isEmpty ? entries : quantEntries)
            .max { ($0.elementCount, $0.typeName) < ($1.elementCount, $1.typeName) }?
            .typeName
        let isMixed = quantEntries.count > 1
        let fileType = Self.parseFileType(metadata["general.file_type"])
        let claimed = fileType.flatMap(Self.expectedTypeName(forFileType:))
        let mismatch = Self.detectMismatch(
            fileType: fileType,
            claimed: claimed,
            dominant: dominant,
            isMixed: isMixed,
            quantEntries: quantEntries
        )
        let effectiveBPW = totalElements > 0 ? totalBits / Double(totalElements) : 0
        return GGUFQuantBreakdown(
            generalFileType: fileType,
            claimedTypeName: claimed,
            dominantQuantType: dominant,
            isMixedQuant: isMixed,
            effectiveBitsPerWeight: effectiveBPW,
            entries: entries,
            mismatchReason: mismatch
        )
    }

    private static func isUnquantizedType(_ name: String) -> Bool {
        name == "f32" || name == "f16" || name == "bf16"
    }

    private static func parseFileType(_ value: GGUFValue?) -> UInt32? {
        switch value {
        case .uint(let raw): UInt32(exactly: raw)
        case .int(let raw): raw >= 0 ? UInt32(exactly: raw) : nil
        default: nil
        }
    }

    private static let fileTypeTable: [UInt32: String] = [
        0: "f32", 1: "f16", 2: "q4_0", 7: "q8_0", 10: "q2K",
        11: "q3K", 12: "q3K", 13: "q3K", 14: "q4K", 15: "q4K",
        16: "q5K", 17: "q5K", 18: "q6K", 19: "iq2XXS", 20: "iq2XS",
        22: "iq3XXS", 24: "iq4NL", 25: "iq3S", 26: "iq2S", 27: "iq4XS",
        32: "bf16", 36: "mxfp4",
    ]

    private static func saturatingElements(dims: [Int]) -> Int64 {
        dims.reduce(Int64(1)) { acc, dim in
            let (product, overflow) = acc.multipliedReportingOverflow(by: Int64(max(1, dim)))
            return overflow ? Int64.max : product
        }
    }

    private static func saturatingAdd(_ lhs: Int64, _ rhs: Int64) -> Int64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? Int64.max : sum
    }

    private static func tensorByteSize(elements: Int64, ggml: GGMLType?) -> Int64 {
        guard let ggml else { return 0 }
        let block = ggml.block
        let blockCount = elements / Int64(max(1, block.elements))
        let (product, overflow) = blockCount.multipliedReportingOverflow(by: Int64(block.bytes))
        return overflow ? Int64.max : product
    }

    private static func expectedTypeName(forFileType ftype: UInt32) -> String? {
        fileTypeTable[ftype]
    }

    private static func detectMismatch(
        fileType: UInt32?,
        claimed: String?,
        dominant: String?,
        isMixed: Bool,
        quantEntries: [GGUFQuantTypeEntry]
    ) -> String? {
        guard let fileType else { return nil }
        if isMixed, let claimed, isUnquantizedType(claimed) {
            return "general.file_type (\(fileType): \(claimed)) mismatches mixed-quant tensors (\(quantEntries.map(\.typeName).joined(separator: "/")))"
        }
        if let claimed, let dominant, claimed != dominant {
            return "general.file_type (\(fileType): \(claimed)) mismatches dominant tensor type \(dominant)"
        }
        return nil
    }
}
