import Foundation

public enum AMDQuarkDType: String, Sendable, Codable, Equatable, CaseIterable {
    case fp8E4M3 = "fp8_e4m3"
    case fp8E5M2 = "fp8_e5m2"
    case mxfp4 = "mxfp4"
    case mxfp6E3M2 = "mxfp6_e3m2"
    case mxfp6E2M3 = "mxfp6_e2m3"
    case int4 = "int4"
    case uint4 = "uint4"
    case int8 = "int8"
    case uint8 = "uint8"

    public var bitWidth: Int {
        switch self {
        case .fp8E4M3, .fp8E5M2, .int8, .uint8: 8
        case .mxfp6E3M2, .mxfp6E2M3: 6
        case .mxfp4, .int4, .uint4: 4
        }
    }

    public var isMX: Bool {
        switch self {
        case .mxfp4, .mxfp6E3M2, .mxfp6E2M3: true
        case .fp8E4M3, .fp8E5M2, .int4, .uint4, .int8, .uint8: false
        }
    }

    public var isFloatingPoint: Bool {
        switch self {
        case .fp8E4M3, .fp8E5M2, .mxfp4, .mxfp6E3M2, .mxfp6E2M3: true
        case .int4, .uint4, .int8, .uint8: false
        }
    }

    public var isSigned: Bool {
        switch self {
        case .uint4, .uint8: false
        case .fp8E4M3, .fp8E5M2, .mxfp4, .mxfp6E3M2, .mxfp6E2M3, .int4, .int8: true
        }
    }
}

public enum AMDQuarkQScheme: String, Sendable, Codable, Equatable {
    case perTensor = "per_tensor"
    case perChannel = "per_channel"
    case perGroup = "per_group"
}

public struct AMDQuarkResolvedLayout: Sendable, Equatable {
    public let logicalShape: [Int]
    public let scaleShape: [Int]
    public let zeroPointShape: [Int]?
    public let numGroups: Int
    public let groupSize: Int
}

public struct AMDQuarkTensorSpec: Sendable, Codable, Equatable {
    public let dtype: AMDQuarkDType
    public let qscheme: AMDQuarkQScheme
    public let chAxis: Int
    public let groupSize: Int?
    public let symmetric: Bool
    public let isE8M0Scale: Bool

    public init(
        dtype: AMDQuarkDType,
        qscheme: AMDQuarkQScheme,
        chAxis: Int = 0,
        groupSize: Int? = nil,
        symmetric: Bool = true,
        isE8M0Scale: Bool = false
    ) {
        self.dtype = dtype
        self.qscheme = qscheme
        self.chAxis = chAxis
        self.groupSize = groupSize
        self.symmetric = symmetric
        self.isE8M0Scale = isE8M0Scale
    }

    public var effectiveBPW: Double {
        guard qscheme == .perGroup else { return Double(dtype.bitWidth) }
        let g = max(1, groupSize ?? (dtype.isMX ? 32 : 128))
        let scaleBits = isE8M0Scale ? 8.0 : 16.0
        let zpBits = symmetric ? 0.0 : Double(dtype.bitWidth)
        return Double(dtype.bitWidth) + (scaleBits + zpBits) / Double(g)
    }

    public func validateGeometry(
        logicalShape: [Int],
        scaleShape: [Int],
        zeroPointShape: [Int]? = nil,
        path: String = "quark"
    ) throws(BasaltError) -> AMDQuarkResolvedLayout {
        try Self.requirePositiveDims(logicalShape, label: "weight", path: path)
        let lastDim = logicalShape[logicalShape.count - 1]
        let (numGroups, resolvedGroup) = try validateScaleShape(
            logicalShape: logicalShape,
            scaleShape: scaleShape,
            path: path
        )
        if let zeroPointShape {
            try validateZeroPointShape(
                logicalShape: logicalShape,
                scaleShape: scaleShape,
                zeroPointShape: zeroPointShape,
                path: path
            )
        }
        return AMDQuarkResolvedLayout(
            logicalShape: logicalShape,
            scaleShape: scaleShape,
            zeroPointShape: zeroPointShape,
            numGroups: numGroups,
            groupSize: resolvedGroup > 0 ? resolvedGroup : lastDim
        )
    }

    private func validateScaleShape(
        logicalShape: [Int],
        scaleShape: [Int],
        path: String
    ) throws(BasaltError) -> (numGroups: Int, groupSize: Int) {
        switch qscheme {
        case .perTensor:
            guard Self.elementCount(scaleShape) == 1 else {
                throw .modelConfigurationInvalid(path: path, reason: "per_tensor scale shape \(scaleShape) must have exactly 1 element")
            }
            return (1, logicalShape[logicalShape.count - 1])
        case .perChannel:
            guard Self.matchesPerChannel(scaleShape, logicalShape: logicalShape, axis: chAxis) else {
                throw .modelConfigurationInvalid(path: path, reason: "per_channel scale shape \(scaleShape) incompatible with weight \(logicalShape) on axis \(chAxis)")
            }
            return (1, logicalShape[logicalShape.count - 1])
        case .perGroup:
            guard logicalShape.count >= 2 else {
                throw .modelConfigurationInvalid(path: path, reason: "per_group weight must be at least 2D, got \(logicalShape)")
            }
            let cols = logicalShape[logicalShape.count - 1]
            let g = groupSize ?? (dtype.isMX ? 32 : 0)
            guard g > 0, cols.isMultiple(of: g) else {
                throw .modelConfigurationInvalid(path: path, reason: "weight last dim \(cols) is not divisible by group_size \(g)")
            }
            let groups = cols / g
            let expected = Array(logicalShape.dropLast()) + [groups]
            guard scaleShape == expected else {
                throw .modelConfigurationInvalid(path: path, reason: "per_group scale shape \(scaleShape) does not match expected \(expected)")
            }
            return (groups, g)
        }
    }

    private func validateZeroPointShape(
        logicalShape: [Int],
        scaleShape: [Int],
        zeroPointShape: [Int],
        path: String
    ) throws(BasaltError) {
        if Self.elementCount(zeroPointShape) == 1 || zeroPointShape == scaleShape {
            return
        }
        if qscheme == .perChannel && Self.matchesPerChannel(zeroPointShape, logicalShape: logicalShape, axis: chAxis) {
            return
        }
        throw .modelConfigurationInvalid(path: path, reason: "zero_point shape \(zeroPointShape) incompatible with scale shape \(scaleShape)")
    }

    static func requirePositiveDims(_ shape: [Int], label: String, path: String) throws(BasaltError) {
        guard !shape.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "\(label) shape must not be empty")
        }
        for dim in shape where dim <= 0 {
            throw .modelConfigurationInvalid(path: path, reason: "\(label) shape \(shape) must have positive dimensions")
        }
    }

    private static func elementCount(_ shape: [Int]) -> Int {
        var total = 1
        for dim in shape {
            guard dim > 0 else { return 0 }
            total *= dim
        }
        return total
    }

    private static func matchesPerChannel(_ shape: [Int], logicalShape: [Int], axis: Int) -> Bool {
        guard logicalShape.count >= 2, axis >= 0, axis < logicalShape.count else { return false }
        let expected = logicalShape[axis]
        if shape == [expected] { return true }
        guard shape.count == logicalShape.count else { return false }
        for idx in 0 ..< shape.count {
            let want = idx == axis ? expected : 1
            if shape[idx] != want { return false }
        }
        return true
    }
}

public struct AMDQuarkConfig: Sendable, Codable, Equatable {
    public let globalWeight: AMDQuarkTensorSpec?
    public let layerWeights: [String: AMDQuarkTensorSpec]
    public let exclude: [String]

    public init(
        globalWeight: AMDQuarkTensorSpec? = nil,
        layerWeights: [String: AMDQuarkTensorSpec] = [:],
        exclude: [String] = []
    ) {
        self.globalWeight = globalWeight
        self.layerWeights = layerWeights
        self.exclude = exclude
    }

    public func isExcluded(_ stem: String) -> Bool {
        HFExternalQuantMatch.matchesAny(exclude, stem: stem)
    }

    public func spec(for stem: String) -> AMDQuarkTensorSpec? {
        guard !isExcluded(stem) else { return nil }
        if let exact = layerWeights[stem] { return exact }
        let patterns = layerWeights.keys.sorted {
            $0.count > $1.count || ($0.count == $1.count && $0 < $1)
        }
        for pattern in patterns where HFExternalQuantMatch.matches(pattern, stem: stem) {
            return layerWeights[pattern]
        }
        return globalWeight
    }

    public var detectedFormatLabel: String {
        if let globalWeight, layerWeights.isEmpty {
            return "hf:quark:\(globalWeight.dtype.rawValue)"
        }
        var dtypes = Set<AMDQuarkDType>()
        if let globalWeight { dtypes.insert(globalWeight.dtype) }
        for spec in layerWeights.values { dtypes.insert(spec.dtype) }
        if dtypes.count == 1, let only = dtypes.first {
            return "hf:quark:\(only.rawValue)"
        }
        return "hf:quark:mixed"
    }

    public var effectiveBPW: Double {
        if let globalWeight, layerWeights.isEmpty {
            return globalWeight.effectiveBPW
        }
        var total = globalWeight?.effectiveBPW ?? 0.0
        var count = globalWeight == nil ? 0 : 1
        for spec in layerWeights.values {
            total += spec.effectiveBPW
            count += 1
        }
        return count > 0 ? total / Double(count) : 8.0
    }
}

public enum AMDQuarkParser {
    public static func parse(configData: Data, path: String = "config.json") throws(BasaltError) -> AMDQuarkConfig? {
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
    ) throws(BasaltError) -> AMDQuarkConfig? {
        let method = ((quant["quant_method"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        guard method == "quark" else { return nil }
        let globalWeight = try parseOptionalSectionWeight(quant["global_quant_config"], section: "global_quant_config", path: path)
        let layerWeights = try parseLayerWeights(quant["layer_quant_config"], path: path)
        let exclude = try parseExclude(quant["exclude"], path: path)
        guard globalWeight != nil || !layerWeights.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "quark config requires global_quant_config.weight or layer_quant_config")
        }
        return AMDQuarkConfig(globalWeight: globalWeight, layerWeights: layerWeights, exclude: exclude)
    }

    private static func parseOptionalSectionWeight(
        _ raw: Any?,
        section: String,
        path: String
    ) throws(BasaltError) -> AMDQuarkTensorSpec? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard let dict = raw as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "quark \(section) must be a JSON object")
        }
        guard let rawWeight = dict["weight"], !(rawWeight is NSNull) else { return nil }
        guard let weightDict = rawWeight as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "quark \(section).weight must be a JSON object")
        }
        return try parseWeightSpec(weightDict, path: path)
    }

    private static func parseLayerWeights(
        _ raw: Any?,
        path: String
    ) throws(BasaltError) -> [String: AMDQuarkTensorSpec] {
        guard let raw, !(raw is NSNull) else { return [:] }
        guard let map = raw as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "quark layer_quant_config must be a JSON object")
        }
        var result: [String: AMDQuarkTensorSpec] = [:]
        for key in map.keys.sorted() {
            if let spec = try parseOptionalSectionWeight(map[key], section: "layer_quant_config.\(key)", path: path) {
                result[key] = spec
            }
        }
        return result
    }

    private static func parseWeightSpec(
        _ dict: [String: Any],
        path: String
    ) throws(BasaltError) -> AMDQuarkTensorSpec {
        let scaleFormat = ((dict["scale_format"] as? String) ?? (dict["scale_type"] as? String) ?? "").lowercased()
        let rawDType = ((dict["dtype"] as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let dtype = try parseDType(rawDType, scaleFormat: scaleFormat, path: path)
        let qscheme = try parseQScheme(dict["qscheme"], dtype: dtype, path: path)
        let chAxis = try parseChAxis(dict["ch_axis"], qscheme: qscheme, path: path)
        let groupSize = try parseGroupSize(dict["group_size"], qscheme: qscheme, dtype: dtype, path: path)
        let symmetric = try parseSymmetric(dict["symmetric"], path: path)
        let isE8M0 = dtype.isMX || scaleFormat == "e8m0"
        return AMDQuarkTensorSpec(
            dtype: dtype,
            qscheme: qscheme,
            chAxis: chAxis,
            groupSize: groupSize,
            symmetric: symmetric,
            isE8M0Scale: isE8M0
        )
    }

    private static func parseDType(
        _ raw: String,
        scaleFormat: String,
        path: String
    ) throws(BasaltError) -> AMDQuarkDType {
        switch raw {
        case "fp8_e4m3", "fp8_e4m3fn": return .fp8E4M3
        case "fp8_e5m2": return .fp8E5M2
        case "mxfp4": return .mxfp4
        case "mxfp6_e3m2": return .mxfp6E3M2
        case "mxfp6_e2m3": return .mxfp6E2M3
        case "int4": return .int4
        case "uint4": return .uint4
        case "int8": return .int8
        case "uint8": return .uint8
        case "fp4" where scaleFormat == "e8m0": return .mxfp4
        case "fp6_e3m2" where scaleFormat == "e8m0": return .mxfp6E3M2
        case "fp6_e2m3" where scaleFormat == "e8m0": return .mxfp6E2M3
        default:
            throw .modelConfigurationInvalid(path: path, reason: "unsupported quark weight dtype '\(raw)'")
        }
    }

    private static func parseQScheme(
        _ raw: Any?,
        dtype: AMDQuarkDType,
        path: String
    ) throws(BasaltError) -> AMDQuarkQScheme {
        guard let raw, !(raw is NSNull) else {
            return dtype.isMX ? .perGroup : .perTensor
        }
        guard let text = raw as? String else {
            throw .modelConfigurationInvalid(path: path, reason: "quark qscheme must be a string")
        }
        let normalized = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let scheme = AMDQuarkQScheme(rawValue: normalized) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported quark qscheme '\(text)'")
        }
        return scheme
    }

    private static func parseChAxis(_ raw: Any?, qscheme: AMDQuarkQScheme, path: String) throws(BasaltError) -> Int {
        guard let raw, !(raw is NSNull) else { return 0 }
        let axis = try parseStrictInt(raw, field: "ch_axis", path: path)
        if qscheme == .perChannel {
            guard axis == 0 || axis == 1 else {
                throw .modelConfigurationInvalid(path: path, reason: "quark per_channel ch_axis \(axis) must be 0 or 1")
            }
        }
        return axis
    }

    private static func parseGroupSize(
        _ raw: Any?,
        qscheme: AMDQuarkQScheme,
        dtype: AMDQuarkDType,
        path: String
    ) throws(BasaltError) -> Int? {
        guard let raw, !(raw is NSNull) else {
            if qscheme == .perGroup {
                if dtype.isMX { return 32 }
                throw .modelConfigurationInvalid(path: path, reason: "quark per_group requires a positive group_size")
            }
            return nil
        }
        let value = try parseStrictInt(raw, field: "group_size", path: path)
        guard value > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "quark group_size \(value) must be positive")
        }
        return value
    }

    private static func parseSymmetric(_ raw: Any?, path: String) throws(BasaltError) -> Bool {
        guard let raw, !(raw is NSNull) else { return true }
        guard let num = raw as? NSNumber, CFGetTypeID(num) == CFBooleanGetTypeID() else {
            throw .modelConfigurationInvalid(path: path, reason: "quark symmetric must be a boolean")
        }
        return num.boolValue
    }

    private static func parseExclude(_ raw: Any?, path: String) throws(BasaltError) -> [String] {
        guard let raw, !(raw is NSNull) else { return [] }
        guard let list = raw as? [Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "quark exclude must be an array of strings")
        }
        var out: [String] = []
        out.reserveCapacity(list.count)
        for item in list {
            guard let text = item as? String else {
                throw .modelConfigurationInvalid(path: path, reason: "quark exclude entries must be strings")
            }
            out.append(text)
        }
        return out
    }

    private static func parseStrictInt(_ raw: Any, field: String, path: String) throws(BasaltError) -> Int {
        guard let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else {
            throw .modelConfigurationInvalid(path: path, reason: "quark \(field) must be an integer")
        }
        let d = num.doubleValue
        guard d.isFinite, d.rounded() == d, d >= Double(Int.min), d <= Double(Int.max) else {
            throw .modelConfigurationInvalid(path: path, reason: "quark \(field) must be an exact integer")
        }
        return Int(d)
    }
}

public enum AMDQuarkMicro {
    public static let e8m0LUT: [Float] = (0 ..< 256).map { e8m0Value(forByte: UInt8($0)) }
    public static let e4m3LUT: [Float] = (0 ..< 256).map { e4m3Value(forByte: UInt8($0)) }
    public static let e5m2LUT: [Float] = (0 ..< 256).map { e5m2Value(forByte: UInt8($0)) }
    public static let fp4E2M1LUT: [Float] = (0 ..< 16).map { fp4E2M1Value(forNibble: UInt8($0)) }
    public static let fp6E3M2LUT: [Float] = (0 ..< 64).map { fp6E3M2Value(forCode: UInt8($0)) }
    public static let fp6E2M3LUT: [Float] = (0 ..< 64).map { fp6E2M3Value(forCode: UInt8($0)) }

    public static func e8m0Value(forByte byte: UInt8) -> Float {
        byte == 0xFF ? .nan : scalbn(1.0, Int(byte) - 127)
    }

    public static func e4m3Value(forByte byte: UInt8) -> Float {
        let sign: Float = (byte & 0x80) != 0 ? -1.0 : 1.0
        let exp = Int((byte >> 3) & 0x0F)
        let mant = Int(byte & 0x07)
        if exp == 15 && mant == 7 { return .nan }
        if exp == 0 { return sign * (Float(mant) / 512.0) }
        return sign * scalbn(1.0 + Float(mant) / 8.0, exp - 7)
    }

    public static func e5m2Value(forByte byte: UInt8) -> Float {
        let sign: Float = (byte & 0x80) != 0 ? -1.0 : 1.0
        let exp = Int((byte >> 2) & 0x1F)
        let mant = Int(byte & 0x03)
        if exp == 31 { return mant == 0 ? sign * .infinity : .nan }
        if exp == 0 { return sign * (Float(mant) / 65536.0) }
        return sign * scalbn(1.0 + Float(mant) / 4.0, exp - 15)
    }

    public static func fp4E2M1Value(forNibble nibble: UInt8) -> Float {
        let code = nibble & 0x0F
        let sign: Float = (code & 0x08) != 0 ? -1.0 : 1.0
        let magnitudes: [Float] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        return sign * magnitudes[Int(code & 0x07)]
    }

    public static func fp6E3M2Value(forCode code: UInt8) -> Float {
        let masked = code & 0x3F
        let sign: Float = (masked & 0x20) != 0 ? -1.0 : 1.0
        let exp = Int((masked >> 2) & 0x07)
        let mant = Int(masked & 0x03)
        if exp == 0 { return sign * scalbn(Float(mant) / 4.0, -2) }
        return sign * scalbn(1.0 + Float(mant) / 4.0, exp - 3)
    }

    public static func fp6E2M3Value(forCode code: UInt8) -> Float {
        let masked = code & 0x3F
        let sign: Float = (masked & 0x20) != 0 ? -1.0 : 1.0
        let exp = Int((masked >> 3) & 0x03)
        let mant = Int(masked & 0x07)
        if exp == 0 { return sign * (Float(mant) / 8.0) }
        return sign * scalbn(1.0 + Float(mant) / 8.0, exp - 1)
    }

    public static func packMXFP6Codes(_ codes: [UInt8], path: String = "quark") throws(BasaltError) -> [UInt8] {
        guard codes.count.isMultiple(of: 4) else {
            throw .modelConfigurationInvalid(path: path, reason: "mxfp6 code count \(codes.count) must be divisible by 4")
        }
        var out: [UInt8] = []
        out.reserveCapacity((codes.count / 4) * 3)
        var i = 0
        while i < codes.count {
            let c0 = codes[i] & 0x3F
            let c1 = codes[i + 1] & 0x3F
            let c2 = codes[i + 2] & 0x3F
            let c3 = codes[i + 3] & 0x3F
            out.append(c0 | (c1 << 6))
            out.append((c1 >> 2) | (c2 << 4))
            out.append((c2 >> 4) | (c3 << 2))
            i += 4
        }
        return out
    }

    public static func unpackMXFP6Bytes(
        _ packed: [UInt8],
        elementCount: Int,
        path: String = "quark"
    ) throws(BasaltError) -> [UInt8] {
        guard elementCount >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "mxfp6 elementCount must be non-negative")
        }
        let requiredBytes = (elementCount * 3 + 3) / 4
        guard packed.count >= requiredBytes else {
            throw .modelConfigurationInvalid(path: path, reason: "mxfp6 buffer too short: \(packed.count) bytes for \(elementCount) elements")
        }
        var out: [UInt8] = []
        out.reserveCapacity(elementCount)
        var byteIdx = 0
        while out.count < elementCount {
            let b0 = packed[byteIdx]
            let b1 = byteIdx + 1 < packed.count ? packed[byteIdx + 1] : 0
            let b2 = byteIdx + 2 < packed.count ? packed[byteIdx + 2] : 0
            out.append(b0 & 0x3F)
            if out.count < elementCount { out.append(((b0 >> 6) | (b1 << 2)) & 0x3F) }
            if out.count < elementCount { out.append(((b1 >> 4) | (b2 << 4)) & 0x3F) }
            if out.count < elementCount { out.append((b2 >> 2) & 0x3F) }
            byteIdx += 3
        }
        return out
    }
}
