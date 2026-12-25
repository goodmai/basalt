import Foundation

public struct HFWeightBlockSize: Sendable, Codable, Equatable, Hashable {
    public let rows: Int
    public let cols: Int

    public init(rows: Int, cols: Int) {
        self.rows = max(1, rows)
        self.cols = max(1, cols)
    }
}

public enum HFFP8ScalingGranularity: Sendable, Equatable, Hashable {
    case tensor
    case channel
    case block(rows: Int, cols: Int)
}

public struct HFStandaloneFP8Config: Sendable, Codable, Equatable {
    public let fmt: String
    public let activationScheme: String
    public let weightBlockSize: HFWeightBlockSize?
    public let ignoredModules: [String]

    public init(
        fmt: String = "e4m3",
        activationScheme: String = "dynamic",
        weightBlockSize: HFWeightBlockSize? = nil,
        ignoredModules: [String] = []
    ) {
        self.fmt = fmt
        self.activationScheme = activationScheme
        self.weightBlockSize = weightBlockSize
        self.ignoredModules = ignoredModules
    }

    public var defaultGranularity: HFFP8ScalingGranularity {
        if let weightBlockSize {
            return .block(rows: weightBlockSize.rows, cols: weightBlockSize.cols)
        }
        return .tensor
    }

    public func isIgnored(_ stem: String) -> Bool {
        HFExternalQuantMatch.matchesAny(ignoredModules, stem: stem)
    }
}

public enum HFExternalInt4Method: String, Sendable, Codable, Equatable, CaseIterable {
    case awq = "awq"
    case gptq = "gptq"
    case compressedTensors = "compressed-tensors"
    case autoRound = "autoround"
}

public enum HFInt4PackOrder: String, Sendable, Codable, Equatable, CaseIterable {
    case sequential
    case awqOrder

    public static let sequentialOrder: [Int] = [0, 1, 2, 3, 4, 5, 6, 7]
    public static let awqPackOrder: [Int] = [0, 2, 4, 6, 1, 3, 5, 7]
    public static let awqUnpackOrder: [Int] = [0, 4, 1, 5, 2, 6, 3, 7]

    public var packPermutation: [Int] {
        switch self {
        case .sequential: Self.sequentialOrder
        case .awqOrder: Self.awqPackOrder
        }
    }

    public var unpackPermutation: [Int] {
        switch self {
        case .sequential: Self.sequentialOrder
        case .awqOrder: Self.awqUnpackOrder
        }
    }

    public static func packWord(_ values: [UInt8], order: HFInt4PackOrder) -> UInt32 {
        let perm = order.packPermutation
        var word: UInt32 = 0
        for nibbleIndex in 0 ..< 8 {
            let srcIndex = perm[nibbleIndex]
            let value = srcIndex < values.count ? UInt32(values[srcIndex] & 0x0F) : 0
            word |= value << (4 * nibbleIndex)
        }
        return word
    }

    public static func unpackWord(_ word: UInt32, order: HFInt4PackOrder) -> [UInt8] {
        let perm = order.unpackPermutation
        var out = [UInt8](repeating: 0, count: 8)
        for index in 0 ..< 8 {
            out[index] = UInt8((word >> (4 * perm[index])) & 0x0F)
        }
        return out
    }
}

public enum HFInt4PackingAxis: String, Sendable, Codable, Equatable {
    case inputRows
    case outputColumns
    case compressedRowPacked
}

public struct HFInt4UnpackGeometry: Sendable, Equatable {
    public let outFeatures: Int
    public let inFeatures: Int
    public let groupSize: Int
    public let numGroups: Int
    public let qweightShape: [Int]
    public let scalesShape: [Int]
    public let qzerosShape: [Int]
}

public struct HFInt4LayoutDescriptor: Sendable, Codable, Equatable {
    public let packOrder: HFInt4PackOrder
    public let packingAxis: HFInt4PackingAxis
    public let zeroPointOffset: Int
    public let ignoredModules: [String]
    public let version: String?
    public let packingFormat: String?

    public init(
        packOrder: HFInt4PackOrder,
        packingAxis: HFInt4PackingAxis,
        zeroPointOffset: Int,
        ignoredModules: [String] = [],
        version: String? = nil,
        packingFormat: String? = nil
    ) {
        self.packOrder = packOrder
        self.packingAxis = packingAxis
        self.zeroPointOffset = zeroPointOffset
        self.ignoredModules = ignoredModules
        self.version = version
        self.packingFormat = packingFormat
    }

    public static func resolve(
        method: HFExternalInt4Method,
        version: String? = nil,
        packingFormat: String? = nil,
        ignoredModules: [String] = []
    ) -> HFInt4LayoutDescriptor {
        HFInt4LayoutDescriptor(
            packOrder: defaultPackOrder(for: method, version: version, packingFormat: packingFormat),
            packingAxis: defaultPackingAxis(for: method, packingFormat: packingFormat),
            zeroPointOffset: defaultZeroPointOffset(for: method, version: version, packingFormat: packingFormat),
            ignoredModules: ignoredModules,
            version: version,
            packingFormat: packingFormat
        )
    }

    private static func defaultPackOrder(
        for method: HFExternalInt4Method,
        version: String?,
        packingFormat: String?
    ) -> HFInt4PackOrder {
        switch method {
        case .awq:
            return version?.lowercased() == "gemv" ? .sequential : .awqOrder
        case .autoRound:
            return packingFormat?.lowercased().contains("awq") == true ? .awqOrder : .sequential
        case .gptq, .compressedTensors:
            return .sequential
        }
    }

    private static func defaultPackingAxis(
        for method: HFExternalInt4Method,
        packingFormat: String?
    ) -> HFInt4PackingAxis {
        switch method {
        case .awq:
            return .outputColumns
        case .gptq:
            return .inputRows
        case .compressedTensors:
            return packingFormat?.lowercased() == "gptq" ? .inputRows : .compressedRowPacked
        case .autoRound:
            let fmt = packingFormat?.lowercased() ?? "auto_round:gptq"
            if fmt.contains("awq") { return .outputColumns }
            if fmt.contains("compressed") || fmt.contains("llm_compressor") { return .compressedRowPacked }
            return .inputRows
        }
    }

    private static func defaultZeroPointOffset(
        for method: HFExternalInt4Method,
        version: String?,
        packingFormat: String?
    ) -> Int {
        switch method {
        case .awq, .compressedTensors:
            return 0
        case .gptq:
            return version?.lowercased() == "gptq_v2" ? 0 : 1
        case .autoRound:
            let fmt = packingFormat?.lowercased() ?? "auto_round:gptq"
            if fmt.contains("awq") || fmt.contains("gptq_v2") || fmt.contains("gptq_zp") || fmt.contains("compressed") || fmt.contains("llm_compressor") {
                return 0
            }
            return 1
        }
    }
}

public struct HFPackedInt4Config: Sendable, Codable, Equatable {
    public let method: HFExternalInt4Method
    public let bits: Int
    public let groupSize: Int
    public let symmetric: Bool
    public let activationOrder: Bool
    public let layout: HFInt4LayoutDescriptor

    public var packOrder: HFInt4PackOrder { layout.packOrder }
    public var packingAxis: HFInt4PackingAxis { layout.packingAxis }
    public var zeroPointOffset: Int { layout.zeroPointOffset }
    public var ignoredModules: [String] { layout.ignoredModules }
    public var version: String? { layout.version }
    public var packingFormat: String? { layout.packingFormat }

    public init(
        method: HFExternalInt4Method,
        bits: Int = 4,
        groupSize: Int = 128,
        symmetric: Bool = false,
        activationOrder: Bool = false,
        layout: HFInt4LayoutDescriptor? = nil
    ) {
        self.method = method
        self.bits = bits
        self.groupSize = groupSize
        self.symmetric = symmetric
        self.activationOrder = activationOrder
        self.layout = layout ?? HFInt4LayoutDescriptor.resolve(method: method)
    }

    public var effectiveBPW: Double {
        let g = groupSize > 0 ? groupSize : 128
        let zpBits = symmetric ? 0.0 : Double(bits) / Double(g)
        return Double(bits) + 16.0 / Double(g) + zpBits
    }

    public var detectedFormatLabel: String {
        "hf:\(method.rawValue):\(bits):\(groupSize)"
    }

    public func isIgnored(_ stem: String) -> Bool {
        HFExternalQuantMatch.matchesAny(ignoredModules, stem: stem)
    }

    public func geometry(outFeatures: Int, inFeatures: Int) throws(BasaltError) -> HFInt4UnpackGeometry {
        guard bits == 4 else {
            throw .modelConfigurationInvalid(path: detectedFormatLabel, reason: "unsupported \(method.rawValue) bit width \(bits); expected 4")
        }
        guard outFeatures > 0, inFeatures > 0 else {
            throw .modelConfigurationInvalid(path: detectedFormatLabel, reason: "dimensions must be positive (\(outFeatures)x\(inFeatures))")
        }
        let effectiveGroup = groupSize > 0 ? groupSize : inFeatures
        guard inFeatures.isMultiple(of: effectiveGroup) else {
            throw .modelConfigurationInvalid(path: detectedFormatLabel, reason: "inFeatures \(inFeatures) is not divisible by groupSize \(effectiveGroup)")
        }
        let groups = inFeatures / effectiveGroup
        switch packingAxis {
        case .outputColumns:
            guard outFeatures.isMultiple(of: 8) else {
                throw .modelConfigurationInvalid(path: detectedFormatLabel, reason: "outFeatures \(outFeatures) must be divisible by 8 for \(method.rawValue)")
            }
            return HFInt4UnpackGeometry(
                outFeatures: outFeatures,
                inFeatures: inFeatures,
                groupSize: effectiveGroup,
                numGroups: groups,
                qweightShape: [inFeatures, outFeatures / 8],
                scalesShape: [groups, outFeatures],
                qzerosShape: [groups, outFeatures / 8]
            )
        case .inputRows:
            guard inFeatures.isMultiple(of: 8), outFeatures.isMultiple(of: 8) else {
                throw .modelConfigurationInvalid(path: detectedFormatLabel, reason: "dimensions \(outFeatures)x\(inFeatures) must be divisible by 8 for \(method.rawValue)")
            }
            return HFInt4UnpackGeometry(
                outFeatures: outFeatures,
                inFeatures: inFeatures,
                groupSize: effectiveGroup,
                numGroups: groups,
                qweightShape: [inFeatures / 8, outFeatures],
                scalesShape: [groups, outFeatures],
                qzerosShape: [groups, outFeatures / 8]
            )
        case .compressedRowPacked:
            guard inFeatures.isMultiple(of: 8) else {
                throw .modelConfigurationInvalid(path: detectedFormatLabel, reason: "inFeatures \(inFeatures) must be divisible by 8 for compressed-tensors")
            }
            return HFInt4UnpackGeometry(
                outFeatures: outFeatures,
                inFeatures: inFeatures,
                groupSize: effectiveGroup,
                numGroups: groups,
                qweightShape: [outFeatures, inFeatures / 8],
                scalesShape: [outFeatures, groups],
                qzerosShape: symmetric ? [] : [outFeatures, groups]
            )
        }
    }
}

public enum HFExternalQuantFormat: Sendable, Equatable {
    case standaloneFP8(HFStandaloneFP8Config)
    case packedInt4(HFPackedInt4Config)
    case multiBit(HFMultiBitConfig)
    case bitsAndBytes(BitsAndBytesConfig)
    case marlin(MarlinConfig)
    case bitnet(HFBitNetConfig)
    case hqq(HFHQQConfig)
    case extended(ExtendedExternalQuantFormat)

    public var detectedFormatLabel: String {
        switch self {
        case .standaloneFP8(let config):
            config.fmt.lowercased().contains("e5m2") ? "hf:fp8:e5m2" : "hf:fp8"
        case .packedInt4(let config): config.detectedFormatLabel
        case .multiBit(let config): config.detectedFormatLabel
        case .bitsAndBytes(let config): config.detectedFormatLabel
        case .marlin(let config): config.detectedFormatLabel
        case .bitnet(let config): config.detectedFormatLabel
        case .hqq(let config): config.detectedFormatLabel
        case .extended(let config): config.detectedFormatLabel
        }
    }

    public var effectiveBPW: Double {
        switch self {
        case .standaloneFP8: 8.0
        case .packedInt4(let config): config.effectiveBPW
        case .multiBit(let config): config.effectiveBPW
        case .bitsAndBytes(let config): config.effectiveBPW
        case .marlin(let config): config.effectiveBPW
        case .bitnet(let config): config.effectiveBPW
        case .hqq(let config): config.effectiveBPW
        case .extended(let config):
            switch config {
            case .exl2(let c): c.bits
            case .exl3(let c): c.bits
            case .torchAO(let c): c.variant == .int4WeightOnly ? 4.0 + 32.0 / Double(max(1, c.groupSize)) : 8.0
            case .smoothQuant(let c): Double(c.bits)
            case .fbgemmFP8: 8.0
            }
        }
    }
}

public enum HFExternalQuantParser {
    public static func parse(configData: Data, path: String = "config.json") throws(BasaltError) -> HFExternalQuantFormat? {
        guard let json = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid JSON in config.json")
        }
        let textCfg = json["text_config"] as? [String: Any]
        guard let quant = (json["quantization_config"] as? [String: Any])
            ?? (json["quantization"] as? [String: Any])
            ?? (textCfg?["quantization_config"] as? [String: Any]) else {
            return nil
        }
        return try parse(quantizationConfig: quant, path: path)
    }

    public static func parse(
        quantizationConfig quant: [String: Any],
        path: String = "config.json"
    ) throws(BasaltError) -> HFExternalQuantFormat? {
        if let marlin = try MarlinConfig.parse(quantizationConfig: quant, path: path) {
            return .marlin(marlin)
        }
        let method = ((quant["quant_method"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        switch method {
        case "fp8":
            return .standaloneFP8(try parseStandaloneFP8(quant, path: path))
        case "bitsandbytes":
            return (try BitsAndBytesParser.parse(quantizationConfig: quant, path: path)).map(HFExternalQuantFormat.bitsAndBytes)
        case "bitnet":
            return (try HFBitNetConfig.parse(quantizationConfig: quant, path: path)).map(HFExternalQuantFormat.bitnet)
        case "hqq":
            return (try HFHQQConfig.parse(quantizationConfig: quant, path: path)).map(HFExternalQuantFormat.hqq)
        case "awq":
            if (parseInt(quant["bits"] ?? quant["w_bit"]) ?? 4) != 4,
               let mb = try HFMultiBitConfigParser.parse(quantizationConfig: quant, path: path) { return .multiBit(mb) }
            return .packedInt4(try parseAWQ(quant, path: path))
        case "gptq":
            if (parseInt(quant["bits"]) ?? 4) != 4,
               let mb = try HFMultiBitConfigParser.parse(quantizationConfig: quant, path: path) { return .multiBit(mb) }
            return .packedInt4(try parseGPTQ(quant, path: path))
        case "compressed-tensors":
            let w = extractCompressedWeightsConfig(quant)
            if (parseInt(w?["num_bits"] ?? quant["bits"]) ?? 4) != 4,
               let mb = try HFMultiBitConfigParser.parse(quantizationConfig: quant, path: path) { return .multiBit(mb) }
            return .packedInt4(try parseCompressedTensors(quant, path: path))
        case "autoround", "auto-round", "auto_round":
            if (parseInt(quant["bits"]) ?? 4) != 4,
               let mb = try HFMultiBitConfigParser.parse(quantizationConfig: quant, path: path) { return .multiBit(mb) }
            return .packedInt4(try parseAutoRound(quant, path: path))
        default:
            return (try ExtendedExternalQuantDetector.detect(json: ["quantization_config": quant], path: path))
                .map(HFExternalQuantFormat.extended)
        }
    }

    private static func parseStandaloneFP8(_ quant: [String: Any], path: String) throws(BasaltError) -> HFStandaloneFP8Config {
        let fmt = (quant["fmt"] as? String)?.lowercased() ?? "e4m3"
        let scheme = (quant["activation_scheme"] as? String)?.lowercased() ?? "dynamic"
        let blockSize = try parseStrictBlockSize(quant["weight_block_size"], path: path)
        let ignored = parseIgnoredModules(quant)
        return HFStandaloneFP8Config(
            fmt: fmt,
            activationScheme: scheme,
            weightBlockSize: blockSize,
            ignoredModules: ignored
        )
    }

    private static func parseAWQ(_ quant: [String: Any], path: String) throws(BasaltError) -> HFPackedInt4Config {
        let bits = parseInt(quant["bits"] ?? quant["w_bit"]) ?? 4
        try validateFourBit(bits, method: "awq", path: path)
        let groupSize = parseInt(quant["group_size"] ?? quant["q_group_size"]) ?? 128
        let hasZeroPoint = parseBool(quant["zero_point"]) ?? true
        let version = (quant["version"] as? String)?.lowercased() ?? "gemm"
        return HFPackedInt4Config(
            method: .awq,
            bits: bits,
            groupSize: groupSize,
            symmetric: !hasZeroPoint,
            activationOrder: false,
            layout: HFInt4LayoutDescriptor.resolve(
                method: .awq,
                version: version,
                ignoredModules: parseIgnoredModules(quant)
            )
        )
    }

    private static func parseGPTQ(_ quant: [String: Any], path: String) throws(BasaltError) -> HFPackedInt4Config {
        let bits = parseInt(quant["bits"]) ?? 4
        try validateFourBit(bits, method: "gptq", path: path)
        let groupSize = parseInt(quant["group_size"]) ?? 128
        let symmetric = parseBool(quant["sym"]) ?? false
        let activationOrder = parseBool(quant["desc_act"]) ?? false
        let checkpointFormat = (quant["checkpoint_format"] as? String)?.lowercased() ?? "gptq"
        return HFPackedInt4Config(
            method: .gptq,
            bits: bits,
            groupSize: groupSize,
            symmetric: symmetric,
            activationOrder: activationOrder,
            layout: HFInt4LayoutDescriptor.resolve(
                method: .gptq,
                version: checkpointFormat,
                ignoredModules: parseIgnoredModules(quant)
            )
        )
    }

    private static func parseCompressedTensors(_ quant: [String: Any], path: String) throws(BasaltError) -> HFPackedInt4Config {
        let format = (quant["format"] as? String)?.lowercased() ?? "pack-quantized"
        let weights = extractCompressedWeightsConfig(quant)
        let bits = parseInt(weights?["num_bits"] ?? quant["bits"]) ?? 4
        try validateFourBit(bits, method: "compressed-tensors", path: path)
        let symmetric = parseBool(weights?["symmetric"]) ?? true
        let strategy = (weights?["strategy"] as? String)?.lowercased() ?? "group"
        let rawGroup = parseInt(weights?["group_size"] ?? quant["group_size"]) ?? 128
        let groupSize = (strategy == "channel" || strategy == "tensor") ? -1 : rawGroup
        return HFPackedInt4Config(
            method: .compressedTensors,
            bits: bits,
            groupSize: groupSize,
            symmetric: symmetric,
            activationOrder: false,
            layout: HFInt4LayoutDescriptor.resolve(
                method: .compressedTensors,
                packingFormat: format,
                ignoredModules: parseIgnoredModules(quant)
            )
        )
    }

    private static func parseAutoRound(_ quant: [String: Any], path: String) throws(BasaltError) -> HFPackedInt4Config {
        let bits = parseInt(quant["bits"]) ?? 4
        try validateFourBit(bits, method: "autoround", path: path)
        let groupSize = parseInt(quant["group_size"]) ?? 128
        let symmetric = parseBool(quant["sym"]) ?? true
        let packingFormat = (quant["packing_format"] as? String)?.lowercased() ?? "auto_round:gptq"
        let activationOrder = parseBool(quant["desc_act"]) ?? false
        return HFPackedInt4Config(
            method: .autoRound,
            bits: bits,
            groupSize: groupSize,
            symmetric: symmetric,
            activationOrder: activationOrder,
            layout: HFInt4LayoutDescriptor.resolve(
                method: .autoRound,
                packingFormat: packingFormat,
                ignoredModules: parseIgnoredModules(quant)
            )
        )
    }

    private static func extractCompressedWeightsConfig(_ quant: [String: Any]) -> [String: Any]? {
        guard let groups = quant["config_groups"] as? [String: Any] else { return nil }
        for key in groups.keys.sorted() {
            if let group = groups[key] as? [String: Any], let weights = group["weights"] as? [String: Any] {
                return weights
            }
        }
        return nil
    }

    private static func validateFourBit(_ bits: Int, method: String, path: String) throws(BasaltError) {
        guard bits == 4 else {
            throw .modelConfigurationInvalid(path: path, reason: "\(method) bits=\(bits) is unsupported; only 4-bit packed int4 is supported")
        }
    }

    package static func parseStrictBlockSize(_ raw: Any?, path: String) throws(BasaltError) -> HFWeightBlockSize? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard let arr = raw as? [Any], arr.count == 2,
              let rows = parsePositiveExactInt(arr[0]),
              let cols = parsePositiveExactInt(arr[1]) else {
            throw .modelConfigurationInvalid(path: path, reason: "FP8 weight_block_size must contain 2 positive integers")
        }
        return HFWeightBlockSize(rows: rows, cols: cols)
    }

    private static func parsePositiveExactInt(_ raw: Any) -> Int? {
        if let n = raw as? NSNumber {
            if CFGetTypeID(n) == CFBooleanGetTypeID() || CFNumberIsFloatType(n) { return nil }
            if let dec = n as? NSDecimalNumber {
                let i = dec.int64Value
                guard i > 0, i <= Int64(Int.max), dec.compare(NSDecimalNumber(value: i)) == .orderedSame else { return nil }
                return Int(i)
            }
            let i = n.int64Value
            return (i > 0 && i <= Int64(Int.max)) ? Int(i) : nil
        }
        return (raw as? Int).flatMap { $0 > 0 ? $0 : nil }
    }

    private static func parseIgnoredModules(_ quant: [String: Any]) -> [String] {
        for key in ["modules_to_not_convert", "ignore", "ignored_layers", "exclude_modules"] {
            if let list = quant[key] as? [String] { return list }
        }
        return []
    }

    private static func parseInt(_ raw: Any?) -> Int? {
        if let v = raw as? Int { return v }
        if let v = raw as? NSNumber { return v.intValue }
        return nil
    }

    private static func parseBool(_ raw: Any?) -> Bool? {
        if let v = raw as? Bool { return v }
        if let v = raw as? NSNumber { return v.boolValue }
        return nil
    }
}

package enum HFExternalQuantMatch {
    package static func matchesAny(_ patterns: [String], stem: String) -> Bool {
        patterns.contains { matches($0, stem: stem) }
    }

    package static func matches(_ pattern: String, stem: String) -> Bool {
        let trimmed = pattern.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        if trimmed.hasSuffix("*") {
            return stem.hasPrefix(String(trimmed.dropLast()))
        }
        if trimmed.hasPrefix("*") {
            return stem.hasSuffix(String(trimmed.dropFirst()))
        }
        return stem == trimmed || stem.hasSuffix(".\(trimmed)") || stem.hasPrefix("\(trimmed).")
    }
}
