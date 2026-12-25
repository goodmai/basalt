import Foundation

public enum FP6Format: String, Sendable, Codable, Equatable, CaseIterable {
    case e3m2 = "e3m2"
    case e2m3 = "e2m3"

    public var expBits: Int {
        switch self {
        case .e3m2: 3
        case .e2m3: 2
        }
    }

    public var mantBits: Int {
        switch self {
        case .e3m2: 2
        case .e2m3: 3
        }
    }

    public var bias: Int {
        switch self {
        case .e3m2: 3
        case .e2m3: 1
        }
    }

    public var maxFinite: Float {
        switch self {
        case .e3m2: 28.0
        case .e2m3: 7.5
        }
    }

    public static let e3m2LUT: [Float] = (0 ..< 64).map { computeValue(code: UInt8($0), format: .e3m2) }
    public static let e2m3LUT: [Float] = (0 ..< 64).map { computeValue(code: UInt8($0), format: .e2m3) }

    public var lut: [Float] {
        switch self {
        case .e3m2: Self.e3m2LUT
        case .e2m3: Self.e2m3LUT
        }
    }

    public func decode(_ code: UInt8) -> Float {
        lut[Int(code & 0x3F)]
    }

    public func encode(_ value: Float) -> UInt8 {
        if value.isNaN { return 0 }
        let signBit: UInt8 = value.sign == .minus ? 0x20 : 0x00
        let mag = abs(value)
        if mag == 0 { return signBit }
        if mag >= maxFinite { return signBit | 0x1F }
        let table = lut
        for code in 1 ..< 32 {
            let hi = table[code]
            if mag <= hi {
                let lo = table[code - 1]
                let diffLo = mag - lo
                let diffHi = hi - mag
                if diffLo < diffHi { return signBit | UInt8(code - 1) }
                if diffHi < diffLo { return signBit | UInt8(code) }
                let picked = ((code - 1) & 1 == 0) ? (code - 1) : code
                return signBit | UInt8(picked)
            }
        }
        return signBit | 0x1F
    }

    private static func computeValue(code: UInt8, format: FP6Format) -> Float {
        let sign: Float = (code & 0x20) != 0 ? -1.0 : 1.0
        let expMask = UInt8((1 << format.expBits) - 1)
        let mantMask = UInt8((1 << format.mantBits) - 1)
        let exp = Int((code >> format.mantBits) & expMask)
        let mant = Int(code & mantMask)
        let mantScale = Float(1 << format.mantBits)
        if exp == 0 {
            return sign * scalbn(Float(mant) / mantScale, 1 - format.bias)
        }
        return sign * scalbn(1.0 + Float(mant) / mantScale, exp - format.bias)
    }
}

public enum FP6PackingLayout: String, Sendable, Codable, Equatable, CaseIterable {
    case packed4To3 = "packed4to3"
    case split1_1_4 = "split1_1_4"
    case split2_4 = "split2_4"
}

public struct FP6LLMConfig: Sendable, Codable, Equatable {
    public let format: FP6Format
    public let bits: Int
    public let layout: FP6PackingLayout
    public let ignoredModules: [String]

    public init(
        format: FP6Format = .e3m2,
        bits: Int = 6,
        layout: FP6PackingLayout = .packed4To3,
        ignoredModules: [String] = []
    ) {
        self.format = format
        self.bits = bits
        self.layout = layout
        self.ignoredModules = ignoredModules
    }

    public var detectedFormatLabel: String {
        "hf:fp6_llm:\(format.rawValue)"
    }

    public var effectiveBPW: Double { 6.0 }

    public func isIgnored(_ stem: String) -> Bool {
        HFExternalQuantMatch.matchesAny(ignoredModules, stem: stem)
    }
}

public enum FP6LLMParser {
    private static let supportedMethods: Set<String> = [
        "fp6_llm", "fp6-llm", "fp6", "tc_fpx", "tc-fpx",
    ]

    public static func parse(configData: Data, path: String = "config.json") throws(BasaltError) -> FP6LLMConfig? {
        guard let quant = try QuantJSONHelpers.extractQuantConfig(configData: configData, path: path) else {
            return nil
        }
        return try parse(quantizationConfig: quant, path: path)
    }

    public static func parse(
        quantizationConfig quant: [String: Any],
        path: String = "config.json"
    ) throws(BasaltError) -> FP6LLMConfig? {
        let method = QuantJSONHelpers.normalizedMethod(quant)
        guard supportedMethods.contains(method) else { return nil }
        let bits = QuantJSONHelpers.parseInt(quant["bits"] ?? quant["w_bit"]) ?? 6
        guard bits == 6 else {
            throw .modelConfigurationInvalid(path: path, reason: "\(method) bits=\(bits) is unsupported; expected 6")
        }
        let format = try parseFormat(quant, path: path)
        let layout = try parseLayout(quant, path: path)
        return FP6LLMConfig(
            format: format,
            bits: bits,
            layout: layout,
            ignoredModules: QuantJSONHelpers.parseIgnoredModules(quant)
        )
    }

    private static func parseFormat(_ quant: [String: Any], path: String) throws(BasaltError) -> FP6Format {
        guard let raw = (quant["fmt"] as? String)
            ?? (quant["fp6_format"] as? String)
            ?? (quant["format"] as? String) else {
            return .e3m2
        }
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            .replacingOccurrences(of: "fp6_", with: "")
            .replacingOccurrences(of: "fp6-", with: "")
        guard let format = FP6Format(rawValue: normalized) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported fp6 format '\(raw)'; expected e3m2 or e2m3")
        }
        return format
    }

    private static func parseLayout(_ quant: [String: Any], path: String) throws(BasaltError) -> FP6PackingLayout {
        guard let raw = (quant["packing_layout"] as? String) ?? (quant["layout"] as? String) else {
            return .packed4To3
        }
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        switch normalized {
        case "packed4to3", "packed_4_to_3", "dense", "4to3":
            return .packed4To3
        case "split1_1_4", "1+1+4", "1b+1b+4b", "tc_fpx_3plane":
            return .split1_1_4
        case "split2_4", "2+4", "2b+4b", "tc_fpx_2plane":
            return .split2_4
        default:
            throw .modelConfigurationInvalid(path: path, reason: "unsupported fp6 packing layout '\(raw)'")
        }
    }
}

public enum FP6LLMCodec {
    public static func packCodes(_ codes: [UInt8]) throws(BasaltError) -> [UInt8] {
        guard codes.count.isMultiple(of: 4) else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "FP6 code count \(codes.count) must be a multiple of 4")
        }
        var out = [UInt8]()
        out.reserveCapacity((codes.count / 4) * 3)
        var i = 0
        while i < codes.count {
            let (c0, c1, c2, c3) = (codes[i], codes[i + 1], codes[i + 2], codes[i + 3])
            guard c0 < 64, c1 < 64, c2 < 64, c3 < 64 else {
                throw .modelConfigurationInvalid(path: "fp6_llm", reason: "FP6 code exceeds 6-bit range (0...63)")
            }
            let word = UInt32(c0) | (UInt32(c1) << 6) | (UInt32(c2) << 12) | (UInt32(c3) << 18)
            out.append(UInt8(word & 0xFF))
            out.append(UInt8((word >> 8) & 0xFF))
            out.append(UInt8((word >> 16) & 0xFF))
            i += 4
        }
        return out
    }

    public static func unpackCodes(_ bytes: [UInt8]) throws(BasaltError) -> [UInt8] {
        guard bytes.count.isMultiple(of: 3) else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "FP6 packed byte count \(bytes.count) must be a multiple of 3")
        }
        var out = [UInt8]()
        out.reserveCapacity((bytes.count / 3) * 4)
        var i = 0
        while i < bytes.count {
            let word = UInt32(bytes[i]) | (UInt32(bytes[i + 1]) << 8) | (UInt32(bytes[i + 2]) << 16)
            out.append(UInt8(word & 0x3F))
            out.append(UInt8((word >> 6) & 0x3F))
            out.append(UInt8((word >> 12) & 0x3F))
            out.append(UInt8((word >> 18) & 0x3F))
            i += 3
        }
        return out
    }

    public static func splitThreePlane(codes: [UInt8]) throws(BasaltError) -> (high: [UInt8], mid: [UInt8], low: [UInt8]) {
        guard codes.count.isMultiple(of: 8) else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "TC-FPx 1b+1b+4b code count \(codes.count) must be a multiple of 8")
        }
        var high = [UInt8](repeating: 0, count: codes.count / 8)
        var mid = [UInt8](repeating: 0, count: codes.count / 8)
        var low = [UInt8](repeating: 0, count: codes.count / 2)
        for i in 0 ..< codes.count {
            let c = codes[i]
            guard c < 64 else {
                throw .modelConfigurationInvalid(path: "fp6_llm", reason: "FP6 code exceeds 6-bit range (0...63)")
            }
            high[i >> 3] |= ((c >> 5) & 0x01) << (i & 7)
            mid[i >> 3] |= ((c >> 4) & 0x01) << (i & 7)
            low[i >> 1] |= (c & 0x0F) << ((i & 1) * 4)
        }
        return (high, mid, low)
    }

    public static func decodeThreePlane(
        high: [UInt8],
        mid: [UInt8],
        low: [UInt8],
        elementCount: Int
    ) throws(BasaltError) -> [UInt8] {
        guard elementCount >= 0, elementCount.isMultiple(of: 8) else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "TC-FPx 1b+1b+4b element count \(elementCount) must be non-negative multiple of 8")
        }
        guard high.count == elementCount / 8, mid.count == elementCount / 8, low.count == elementCount / 2 else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "TC-FPx 1b+1b+4b plane byte lengths do not match \(elementCount) elements")
        }
        var out = [UInt8](repeating: 0, count: elementCount)
        for i in 0 ..< elementCount {
            let hi = (high[i >> 3] >> (i & 7)) & 0x01
            let md = (mid[i >> 3] >> (i & 7)) & 0x01
            let lo = (low[i >> 1] >> ((i & 1) * 4)) & 0x0F
            out[i] = (hi << 5) | (md << 4) | lo
        }
        return out
    }

    public static func splitTwoPlane(codes: [UInt8]) throws(BasaltError) -> (high: [UInt8], low: [UInt8]) {
        guard codes.count.isMultiple(of: 4) else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "TC-FPx 2b+4b code count \(codes.count) must be a multiple of 4")
        }
        var high = [UInt8](repeating: 0, count: codes.count / 4)
        var low = [UInt8](repeating: 0, count: codes.count / 2)
        for i in 0 ..< codes.count {
            let c = codes[i]
            guard c < 64 else {
                throw .modelConfigurationInvalid(path: "fp6_llm", reason: "FP6 code exceeds 6-bit range (0...63)")
            }
            high[i >> 2] |= ((c >> 4) & 0x03) << ((i & 3) * 2)
            low[i >> 1] |= (c & 0x0F) << ((i & 1) * 4)
        }
        return (high, low)
    }

    public static func decodeTwoPlane(
        high: [UInt8],
        low: [UInt8],
        elementCount: Int
    ) throws(BasaltError) -> [UInt8] {
        guard elementCount >= 0, elementCount.isMultiple(of: 4) else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "TC-FPx 2b+4b element count \(elementCount) must be non-negative multiple of 4")
        }
        guard high.count == elementCount / 4, low.count == elementCount / 2 else {
            throw .modelConfigurationInvalid(path: "fp6_llm", reason: "TC-FPx 2b+4b plane byte lengths do not match \(elementCount) elements")
        }
        var out = [UInt8](repeating: 0, count: elementCount)
        for i in 0 ..< elementCount {
            let hi = (high[i >> 2] >> ((i & 3) * 2)) & 0x03
            let lo = (low[i >> 1] >> ((i & 1) * 4)) & 0x0F
            out[i] = (hi << 4) | lo
        }
        return out
    }

    public static func dequantizePerRow(
        codes: [UInt8],
        scales: [Float],
        rows: Int,
        cols: Int,
        format: FP6Format
    ) throws(BasaltError) -> [Float] {
        let count = try QuantJSONHelpers.validateMatrixShape(
            path: "fp6_llm", elementCount: codes.count, scaleCount: scales.count, rows: rows, cols: cols
        )
        let lut = format.lut
        var out = [Float](repeating: 0, count: count)
        for r in 0 ..< rows {
            let scale = scales[r]
            guard scale.isFinite else {
                throw .modelConfigurationInvalid(path: "fp6_llm", reason: "non-finite per-row scale at row \(r)")
            }
            let base = r * cols
            for c in 0 ..< cols {
                let code = codes[base + c]
                guard code < 64 else {
                    throw .modelConfigurationInvalid(path: "fp6_llm", reason: "FP6 code \(code) exceeds 6-bit range at [\(r), \(c)]")
                }
                let product = lut[Int(code)] * scale
                guard product.isFinite else {
                    throw .modelConfigurationInvalid(path: "fp6_llm", reason: "dequantized FP6 overflow at [\(r), \(c)]")
                }
                out[base + c] = product
            }
        }
        return out
    }

    public static func dequantizePerRowFP16(
        codes: [UInt8],
        scalesFP16Bits: [UInt16],
        rows: Int,
        cols: Int,
        format: FP6Format
    ) throws(BasaltError) -> [Float] {
        let scales = scalesFP16Bits.map { Float(Float16(bitPattern: $0)) }
        return try dequantizePerRow(codes: codes, scales: scales, rows: rows, cols: cols, format: format)
    }
}

public struct EETQConfig: Sendable, Codable, Equatable {
    public let bits: Int
    public let ignoredModules: [String]

    public init(bits: Int = 8, ignoredModules: [String] = []) {
        self.bits = bits
        self.ignoredModules = ignoredModules
    }

    public var detectedFormatLabel: String { "hf:eetq:\(bits)" }
    public var effectiveBPW: Double { 8.0 }

    public func isIgnored(_ stem: String) -> Bool {
        HFExternalQuantMatch.matchesAny(ignoredModules, stem: stem)
    }
}

public enum EETQParser {
    public static func parse(configData: Data, path: String = "config.json") throws(BasaltError) -> EETQConfig? {
        guard let quant = try QuantJSONHelpers.extractQuantConfig(configData: configData, path: path) else {
            return nil
        }
        return try parse(quantizationConfig: quant, path: path)
    }

    public static func parse(
        quantizationConfig quant: [String: Any],
        path: String = "config.json"
    ) throws(BasaltError) -> EETQConfig? {
        guard QuantJSONHelpers.normalizedMethod(quant) == "eetq" else { return nil }
        let bits = QuantJSONHelpers.parseInt(quant["bits"] ?? quant["w_bit"]) ?? 8
        guard bits == 8 else {
            throw .modelConfigurationInvalid(path: path, reason: "eetq bits=\(bits) is unsupported; expected 8")
        }
        return EETQConfig(bits: bits, ignoredModules: QuantJSONHelpers.parseIgnoredModules(quant))
    }
}

public enum EETQCodec {
    public static func dequantizeSignedInt8(
        weights: [Int8],
        scales: [Float],
        rows: Int,
        cols: Int
    ) throws(BasaltError) -> [Float] {
        let count = try QuantJSONHelpers.validateMatrixShape(
            path: "eetq", elementCount: weights.count, scaleCount: scales.count, rows: rows, cols: cols
        )
        var out = [Float](repeating: 0, count: count)
        for r in 0 ..< rows {
            let scale = scales[r]
            guard scale.isFinite else {
                throw .modelConfigurationInvalid(path: "eetq", reason: "non-finite per-channel scale at row \(r)")
            }
            let base = r * cols
            for c in 0 ..< cols {
                let product = Float(weights[base + c]) * scale
                guard product.isFinite else {
                    throw .modelConfigurationInvalid(path: "eetq", reason: "dequantized EETQ overflow at [\(r), \(c)]")
                }
                out[base + c] = product
            }
        }
        return out
    }

    public static func dequantizeOffset128UInt8(
        weights: [UInt8],
        scales: [Float],
        rows: Int,
        cols: Int
    ) throws(BasaltError) -> [Float] {
        let count = try QuantJSONHelpers.validateMatrixShape(
            path: "eetq", elementCount: weights.count, scaleCount: scales.count, rows: rows, cols: cols
        )
        var out = [Float](repeating: 0, count: count)
        for r in 0 ..< rows {
            let scale = scales[r]
            guard scale.isFinite else {
                throw .modelConfigurationInvalid(path: "eetq", reason: "non-finite per-channel scale at row \(r)")
            }
            let base = r * cols
            for c in 0 ..< cols {
                let product = Float(Int(weights[base + c]) - 128) * scale
                guard product.isFinite else {
                    throw .modelConfigurationInvalid(path: "eetq", reason: "dequantized EETQ overflow at [\(r), \(c)]")
                }
                out[base + c] = product
            }
        }
        return out
    }
}

private enum QuantJSONHelpers {
    static func extractQuantConfig(configData: Data, path: String) throws(BasaltError) -> [String: Any]? {
        guard let json = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid JSON in config.json")
        }
        let textCfg = json["text_config"] as? [String: Any]
        return (json["quantization_config"] as? [String: Any])
            ?? (json["quantization"] as? [String: Any])
            ?? (textCfg?["quantization_config"] as? [String: Any])
    }

    static func normalizedMethod(_ quant: [String: Any]) -> String {
        ((quant["quant_method"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
    }

    static func parseInt(_ raw: Any?) -> Int? {
        if let v = raw as? Int { return v }
        if let v = raw as? NSNumber { return v.intValue }
        return nil
    }

    static func parseIgnoredModules(_ quant: [String: Any]) -> [String] {
        for key in ["modules_to_not_convert", "ignore", "ignored_layers", "exclude_modules"] {
            if let list = quant[key] as? [String] { return list }
        }
        return []
    }

    static func validateMatrixShape(
        path: String,
        elementCount: Int,
        scaleCount: Int,
        rows: Int,
        cols: Int
    ) throws(BasaltError) -> Int {
        guard rows > 0, cols > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "dimensions must be positive (\(rows)x\(cols))")
        }
        let (expected, overflow) = rows.multipliedReportingOverflow(by: cols)
        guard !overflow else {
            throw .modelConfigurationInvalid(path: path, reason: "dimension overflow for \(rows)x\(cols)")
        }
        guard elementCount == expected else {
            throw .modelConfigurationInvalid(path: path, reason: "element count \(elementCount) does not match \(rows)x\(cols)")
        }
        guard scaleCount == rows else {
            throw .modelConfigurationInvalid(path: path, reason: "scale count \(scaleCount) does not match rows \(rows)")
        }
        return expected
    }
}
