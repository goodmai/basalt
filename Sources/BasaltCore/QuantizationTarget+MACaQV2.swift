import Foundation

extension MACaQVQLayout {
    public static var v2Cases: [MACaQVQLayout] {
        [.singleU8, .residual2x8, .dim2U8, .sign4U8, .sign4U9]
    }

    public var isV2: Bool {
        self != .singleU16
    }

    public func estimatedBPW(groupSize: Int) -> Double {
        idealIndexBitsPerWeight + 16.0 / Double(groupSize) + 0.04
    }

    public func suggestedTag(groupSize: Int) -> String {
        let slug = rawValue.replacingOccurrences(of: "_", with: "-")
        return "MACaQ-VQ-\(slug)-g\(groupSize)"
    }

    public var pickerTitle: String {
        switch self {
        case .singleU16: "Legacy 16-bit (single_u16)"
        case .singleU8: "Single U8 · 2.3 bpw (single_u8)"
        case .residual2x8: "Residual 2×8 · 4.3 bpw (residual_2x8)"
        case .dim2U8: "2D U8 · 4.3 bpw (dim2_u8)"
        case .sign4U8: "Sign4 U8 · 3.3 bpw (sign4_u8)"
        case .sign4U9: "Sign4 U9 · 3.5 bpw (sign4_u9)"
        }
    }

    public var summaryCaption: String {
        switch self {
        case .singleU16:
            "4D 16-bit vector codebook (up to 65,536 centroids, 4.3 bpw with FP16 group scales)."
        case .singleU8:
            "4D 256-entry LUT in threadgroup SRAM (2 KB, 1 byte/vector, ~2.3 bpw with FP16 group scales)."
        case .residual2x8:
            "2-stage 4D residual VQ (2×256 LUTs summed before group scale, 4 KB SRAM, ~4.3 bpw)."
        case .dim2U8:
            "2D 256-entry VQ codebook (1 byte per 2 weights, 1 KB SRAM, ~4.3 bpw)."
        case .sign4U8:
            "Orthant-folded 4D VQ with 4 sign bits + 256 unsigned centroids (12 bits/vector, ~3.3 bpw)."
        case .sign4U9:
            "Orthant-folded 4D VQ with 4 sign bits + 512 unsigned centroids (13 bits/vector, ~3.5 bpw)."
        }
    }
}

extension QuantizationTarget {
    package static let macaqVQValidGroupSizes: Set<Int> = [32, 64, 128]

    public var isMACaQ: Bool {
        switch self {
        case .macaqAffine, .macaqLearnedLevels, .macaqVectorCodebook, .macaqVectorCodebookV2, .macaqMXFP4, .macaqMoEBudget:
            true
        default:
            false
        }
    }

    public var isMACaQVQV2: Bool {
        if case .macaqVectorCodebookV2 = self { return true }
        return false
    }

    public var estimatedBPW: Double {
        effectiveBitsPerWeight
    }

    public var displayName: String {
        switch self {
        case .macaqVectorCodebookV2(let layout, let g):
            "MACaQ-VQ \(layout.rawValue) (g\(g))"
        case .macaqVectorCodebook(let cb, let g):
            "MACaQ-VQ \(cb) (g\(g))"
        default:
            suggestedTag
        }
    }

    public static var supportedTargetSpecs: [String] {
        standardCatalogSpecs
    }

    public static var macaqV2CatalogSpecs: [String] {
        MACaQVQLayout.v2Cases.map { "macaq-vq:\($0.rawValue):64" }
    }

    package func validateMACaQV2() throws(BasaltError) {
        guard case .macaqVectorCodebookV2(let layout, let groupSize) = self else { return }
        guard layout.isV2 else {
            throw .invalidRequestStructure(
                details: "convert: macaq-vq v2 rejects legacy layout '\(layout.rawValue)'; use macaq-vq:65536:\(groupSize)")
        }
        guard Self.macaqVQValidGroupSizes.contains(groupSize) else {
            throw .invalidRequestStructure(
                details: "convert: macaq-vq v2 group_size must be 32, 64, or 128, got \(groupSize)")
        }
    }

    package static func parseMACaQTarget(parts: [String]) -> QuantizationTarget? {
        if parts.count == 2, parts[1] == "mxfp4" { return .macaqMXFP4 }
        if parts.count >= 2, parts[1] == "vq" {
            return parseMACaQVectorCodebookSpec(parts: ["macaq-vq"] + parts.dropFirst(2))
        }
        if parts.count == 3, parts[1] == "moe",
           let bpw = Double(parts[2]), bpw.isFinite, (2.0 ... 4.5).contains(bpw) {
            return .macaqMoEBudget(bpw: bpw)
        }
        guard parts.count == 4, parts[1] == "affine",
              let b = Int(parts[2]), let g = Int(parts[3]),
              [2, 3, 4].contains(b), macaqVQValidGroupSizes.contains(g) else { return nil }
        return .macaqAffine(bits: b, groupSize: g)
    }

    package static func parseMACaQVectorCodebookSpec(parts: [String]) -> QuantizationTarget? {
        if parts.count == 1 { return .macaqVectorCodebook(codebookSize: 65_536, groupSize: 64) }
        if parts.count == 2 {
            return parseVQLayoutOrLegacy(token: parts[1], groupSize: nil)
        }
        if parts.count == 3, let g = Int(parts[2]), macaqVQValidGroupSizes.contains(g) {
            return parseVQLayoutOrLegacy(token: parts[1], groupSize: g)
        }
        return nil
    }

    package static func parseExperimentalMACaQVQ(_ raw: String) throws(BasaltError) -> QuantizationTarget? {
        let parts = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().split(separator: ":").map(String.init)
        let tail: ArraySlice<String>
        if parts.first == "vq" || parts.first == "macaq-vq" {
            tail = parts.dropFirst()
        } else if parts.count >= 2, parts[0] == "macaq", parts[1] == "vq" {
            tail = parts.dropFirst(2)
        } else {
            return nil
        }
        guard let layoutToken = tail.first, let layout = MACaQVQLayout.parseAlias(layoutToken) else {
            return nil
        }
        guard tail.count <= 2 else {
            throw .invalidRequestStructure(details: "convert: invalid MACaQ-VQ layout spec '\(raw)'")
        }
        let groupSize: Int
        if tail.count == 2 {
            guard let parsed = Int(tail[tail.index(after: tail.startIndex)]),
                  macaqVQValidGroupSizes.contains(parsed) else {
                throw .invalidRequestStructure(details: "convert: MACaQ-VQ group_size must be 32, 64, or 128 in '\(raw)'")
            }
            groupSize = parsed
        } else {
            groupSize = 64
        }
        return layout.isV2
            ? .macaqVectorCodebookV2(layout: layout, groupSize: groupSize)
            : .macaqVectorCodebook(codebookSize: 65_536, groupSize: groupSize)
    }

    private static func parseVQLayoutOrLegacy(token: String, groupSize: Int?) -> QuantizationTarget? {
        if let layout = MACaQVQLayout.parseAlias(token) {
            let resolvedGroup = groupSize ?? 64
            return layout.isV2
                ? .macaqVectorCodebookV2(layout: layout, groupSize: resolvedGroup)
                : .macaqVectorCodebook(codebookSize: 65_536, groupSize: resolvedGroup)
        }
        guard let val = Int(token) else { return nil }
        if let g = groupSize {
            guard (16 ... 65_536).contains(val) else { return nil }
            return .macaqVectorCodebook(codebookSize: val, groupSize: g)
        }
        if macaqVQValidGroupSizes.contains(val) {
            return .macaqVectorCodebook(codebookSize: 65_536, groupSize: val)
        }
        guard (16 ... 65_536).contains(val) else { return nil }
        return .macaqVectorCodebook(codebookSize: val, groupSize: 64)
    }
}
