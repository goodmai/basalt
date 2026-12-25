import Foundation

public struct EXL2Config: Sendable, Codable, Equatable {
    public let bits: Double
    public let headBits: Int?
    public let ignoredModules: [String]

    public init(bits: Double = 4.0, headBits: Int? = nil, ignoredModules: [String] = []) {
        self.bits = bits
        self.headBits = headBits
        self.ignoredModules = ignoredModules
    }
}

public struct EXL2GroupSpec: Sendable, Equatable {
    public let bits: Int
    public let rowStart: Int
    public let rowCount: Int

    public init(bits: Int, rowStart: Int, rowCount: Int) {
        self.bits = bits
        self.rowStart = rowStart
        self.rowCount = rowCount
    }
}

public enum EXL2ScaleTable: Sendable, Equatable {
    case quadraticNibble([UInt32])
    case linearFloat([Float])
}

public struct EXL2MatrixShape: Sendable, Equatable {
    public let inFeatures: Int
    public let outFeatures: Int

    public init(inFeatures: Int, outFeatures: Int) {
        self.inFeatures = inFeatures
        self.outFeatures = outFeatures
    }
}

public struct EXL2DecodeInput: Sendable, Equatable {
    public let qWeight: [UInt32]
    public let groups: [EXL2GroupSpec]
    public let scales: EXL2ScaleTable
    public let qScaleMax: [Float]
    public let qInvPerm: [Int32]?
    public let inFeatures: Int
    public let outFeatures: Int

    public init(
        qWeight: [UInt32],
        groups: [EXL2GroupSpec],
        scales: EXL2ScaleTable,
        qScaleMax: [Float],
        qInvPerm: [Int32]? = nil,
        shape: EXL2MatrixShape
    ) {
        self.qWeight = qWeight
        self.groups = groups
        self.scales = scales
        self.qScaleMax = qScaleMax
        self.qInvPerm = qInvPerm
        self.inFeatures = shape.inFeatures
        self.outFeatures = shape.outFeatures
    }
}

public struct EXL3Config: Sendable, Codable, Equatable {
    public let bits: Double
    public let headBits: Int?
    public let codebook: String
    public let hadamardBlockSize: Int
    public let ignoredModules: [String]

    public init(bits: Double = 4.0, headBits: Int? = nil, codebook: String = "mcg", hadamardBlockSize: Int = 128, ignoredModules: [String] = []) {
        self.bits = bits
        self.headBits = headBits
        self.codebook = codebook
        self.hadamardBlockSize = hadamardBlockSize
        self.ignoredModules = ignoredModules
    }
}

public enum TorchAOQuantVariant: String, Sendable, Codable, Equatable, CaseIterable {
    case int4WeightOnly = "int4_weight_only"
    case int8WeightOnly = "int8_weight_only"
    case int8DynamicActivationInt8Weight = "int8_dynamic_activation_int8_weight"
    case float8WeightOnly = "float8_weight_only"
}

public struct TorchAOQuantConfig: Sendable, Codable, Equatable {
    public let variant: TorchAOQuantVariant
    public let groupSize: Int
    public let zeroPointDomain: String?
    public let ignoredModules: [String]

    public init(variant: TorchAOQuantVariant, groupSize: Int = 128, zeroPointDomain: String? = nil, ignoredModules: [String] = []) {
        self.variant = variant
        self.groupSize = groupSize
        self.zeroPointDomain = zeroPointDomain
        self.ignoredModules = ignoredModules
    }
}

public struct SmoothQuantConfig: Sendable, Codable, Equatable {
    public let bits: Int
    public let perChannel: Bool
    public let activationDynamic: Bool
    public let alpha: Double?
    public let ignoredModules: [String]

    public init(bits: Int = 8, perChannel: Bool = true, activationDynamic: Bool = true, alpha: Double? = nil, ignoredModules: [String] = []) {
        self.bits = bits
        self.perChannel = perChannel
        self.activationDynamic = activationDynamic
        self.alpha = alpha
        self.ignoredModules = ignoredModules
    }
}

public struct FBGEMMFP8Config: Sendable, Codable, Equatable {
    public let fmt: String
    public let activationScaleUbound: Double?
    public let ignoredModules: [String]

    public init(fmt: String = "e4m3", activationScaleUbound: Double? = nil, ignoredModules: [String] = []) {
        self.fmt = fmt
        self.activationScaleUbound = activationScaleUbound
        self.ignoredModules = ignoredModules
    }
}

public enum ExtendedExternalQuantFormat: Sendable, Equatable {
    case exl2(EXL2Config)
    case exl3(EXL3Config)
    case torchAO(TorchAOQuantConfig)
    case smoothQuant(SmoothQuantConfig)
    case fbgemmFP8(FBGEMMFP8Config)

    public var detectedFormatLabel: String {
        switch self {
        case .exl2(let cfg): "exl2:\(cfg.bits)"
        case .exl3(let cfg): "exl3:\(cfg.bits)"
        case .torchAO(let cfg): "torchao:\(cfg.variant.rawValue)"
        case .smoothQuant(let cfg): "smoothquant:w\(cfg.bits)a8"
        case .fbgemmFP8(let cfg): "fbgemm_fp8:\(cfg.fmt)"
        }
    }
}

public enum ExtendedExternalQuantDetector {
    public static func detect(configData: Data, tensorNames: [String] = [], path: String = "config.json") throws(BasaltError) -> ExtendedExternalQuantFormat? {
        guard let json = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid JSON in config.json")
        }
        return try detect(json: json, tensorNames: tensorNames, path: path)
    }

    public static func detect(json: [String: Any], tensorNames: [String] = [], path: String = "config.json") throws(BasaltError) -> ExtendedExternalQuantFormat? {
        let textCfg = json["text_config"] as? [String: Any]
        if let quant = (json["quantization_config"] as? [String: Any])
            ?? (json["quantization"] as? [String: Any])
            ?? (textCfg?["quantization_config"] as? [String: Any]),
           let parsed = try parseQuantConfig(quant, path: path) {
            return parsed
        }
        return detectFromTensorNames(tensorNames)
    }

    private static func parseQuantConfig(_ quant: [String: Any], path: String) throws(BasaltError) -> ExtendedExternalQuantFormat? {
        switch normalizedString(quant["quant_method"]) {
        case "exl2", "exllamav2":
            return .exl2(EXL2Config(bits: (try parseStrictDouble(quant["bits"] ?? quant["bpw"], key: "bits", path: path)) ?? 4.0, headBits: try parseStrictInt(quant["head_bits"], key: "head_bits", path: path), ignoredModules: parseIgnored(quant)))
        case "exl3", "exllamav3":
            return .exl3(try parseEXL3(quant, path: path))
        case "torchao":
            return .torchAO(try parseTorchAO(quant, path: path))
        case "smoothquant", "smooth_quant", "w8a8":
            return .smoothQuant(try parseSmoothQuant(quant, path: path))
        case "fbgemm_fp8", "fbgemm-fp8":
            let fmt = normalizedString(quant["fmt"])
            return .fbgemmFP8(FBGEMMFP8Config(fmt: fmt.isEmpty ? "e4m3" : fmt, activationScaleUbound: try parseStrictDouble(quant["activation_scale_ub"], key: "activation_scale_ub", path: path), ignoredModules: parseIgnored(quant)))
        case "compressed-tensors":
            return try parseCompressedSmoothQuant(quant, path: path)
        default:
            let quantType = normalizedString(quant["quant_type"] ?? quant["_type"])
            guard let variant = matchTorchAOVariant(quantType) else { return nil }
            return .torchAO(try buildTorchAOConfig(variant: variant, quant: quant, path: path))
        }
    }

    private static func detectFromTensorNames(_ names: [String]) -> ExtendedExternalQuantFormat? {
        if names.contains(where: { $0.hasSuffix(".trellis") }), names.contains(where: { $0.hasSuffix(".suh") || $0.hasSuffix(".svh") }) {
            return .exl3(EXL3Config())
        }
        if names.contains(where: { $0.hasSuffix(".q_weight") }), names.contains(where: { $0.hasSuffix(".q_groups") }), names.contains(where: { $0.hasSuffix(".q_scale") }) {
            return .exl2(EXL2Config())
        }
        return nil
    }

    private static func parseEXL3(_ quant: [String: Any], path: String) throws(BasaltError) -> EXL3Config {
        let blockSize = (try parseStrictInt(quant["hadamard_block_size"] ?? quant["block_size"], key: "hadamard_block_size", path: path)) ?? 128
        guard EXL3HadamardCore.isPowerOfTwo(blockSize) else {
            throw .modelConfigurationInvalid(path: path, reason: "exl3 hadamard_block_size must be a power of two, got \(blockSize)")
        }
        let cb = normalizedString(quant["codebook"])
        return EXL3Config(bits: (try parseStrictDouble(quant["bits"] ?? quant["bpw"] ?? quant["quant_bits"], key: "bits", path: path)) ?? 4.0, headBits: try parseStrictInt(quant["head_bits"], key: "head_bits", path: path), codebook: cb.isEmpty ? "mcg" : cb, hadamardBlockSize: blockSize, ignoredModules: parseIgnored(quant))
    }

    private static func parseTorchAO(_ quant: [String: Any], path: String) throws(BasaltError) -> TorchAOQuantConfig {
        let nested = quant["quant_type"] as? [String: Any]
        let rawType = normalizedString(nested?["_type"] ?? nested?["type"] ?? quant["quant_type"] ?? quant["quant_config"] ?? quant["_type"])
        guard let variant = matchTorchAOVariant(rawType) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported torchao variant '\(rawType)'")
        }
        return try buildTorchAOConfig(variant: variant, quant: nested ?? quant, path: path)
    }

    private static func buildTorchAOConfig(variant: TorchAOQuantVariant, quant: [String: Any], path: String) throws(BasaltError) -> TorchAOQuantConfig {
        TorchAOQuantConfig(
            variant: variant,
            groupSize: (try parseStrictInt(quant["group_size"], key: "group_size", path: path)) ?? (variant == .int4WeightOnly ? 128 : -1),
            zeroPointDomain: (quant["zero_point_domain"] as? String)?.lowercased(),
            ignoredModules: parseIgnored(quant)
        )
    }

    private static func matchTorchAOVariant(_ raw: String) -> TorchAOQuantVariant? {
        if raw.contains("int4_weight_only") || raw.contains("int4wo") || raw.contains("int4weightonly") { return .int4WeightOnly }
        if raw.contains("int8_dynamic_activation_int8_weight") || raw.contains("int8da8w") || raw.contains("int8dynamicactivationint8weight") { return .int8DynamicActivationInt8Weight }
        if raw.contains("int8_weight_only") || raw.contains("int8wo") || raw.contains("int8weightonly") { return .int8WeightOnly }
        if raw.contains("float8_weight_only") || raw.contains("fp8wo") || raw.contains("float8weightonly") { return .float8WeightOnly }
        return nil
    }

    private static func parseSmoothQuant(_ quant: [String: Any], path: String) throws(BasaltError) -> SmoothQuantConfig {
        let bits = (try parseStrictInt(quant["bits"], key: "bits", path: path)) ?? 8
        guard bits == 8 else {
            throw .modelConfigurationInvalid(path: path, reason: "smoothquant only supports 8-bit W8A8, got bits=\(bits)")
        }
        return SmoothQuantConfig(
            bits: bits,
            perChannel: (try parseStrictBool(quant["per_channel"] ?? quant["weight_per_channel"], key: "per_channel", path: path)) ?? true,
            activationDynamic: (try parseStrictBool(quant["activation_dynamic"] ?? quant["dynamic"], key: "activation_dynamic", path: path)) ?? true,
            alpha: try parseStrictDouble(quant["alpha"], key: "alpha", path: path),
            ignoredModules: parseIgnored(quant)
        )
    }

    private static func parseCompressedSmoothQuant(_ quant: [String: Any], path: String) throws(BasaltError) -> ExtendedExternalQuantFormat? {
        guard let groups = quant["config_groups"] as? [String: Any] else { return nil }
        for key in groups.keys.sorted() {
            guard let group = groups[key] as? [String: Any],
                  let weights = group["weights"] as? [String: Any],
                  (try parseStrictInt(weights["num_bits"], key: "num_bits", path: path)) == 8,
                  normalizedString(weights["type"]) == "int" else { continue }
            return .smoothQuant(SmoothQuantConfig(bits: 8, perChannel: normalizedString(weights["strategy"]) != "tensor", ignoredModules: parseIgnored(quant)))
        }
        return nil
    }

    private static func normalizedString(_ raw: Any?) -> String {
        ((raw as? String) ?? "").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    }

    private static func parseIgnored(_ quant: [String: Any]) -> [String] {
        for key in ["modules_to_not_convert", "ignore", "ignored_layers", "exclude_modules"] {
            if let list = quant[key] as? [String] { return list }
        }
        return []
    }

}

public enum EXL2DecoderCore {
    public static let supportedBits: Set<Int> = [2, 3, 4, 5, 6, 8]

    private struct BitCursor {
        let baseRow: Int
        let outFeatures: Int
        let bits: Int
        let mask: UInt32
    }

    public static func parseGroupSpecs(qGroups: [Int32], packedRows: Int) throws(BasaltError) -> (groups: [EXL2GroupSpec], inFeatures: Int) {
        guard packedRows > 0, !qGroups.isEmpty, qGroups.count.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: "exl2:q_groups", reason: "q_groups must be non-empty even-length pairs for packedRows=\(packedRows)")
        }
        let count = qGroups.count / 2
        var specs: [EXL2GroupSpec] = []
        specs.reserveCapacity(count)
        var logicalRow = 0
        for index in 0 ..< count {
            let bits = Int(qGroups[index * 2])
            let packedStart = Int(qGroups[index * 2 + 1])
            let packedEnd = index + 1 < count ? Int(qGroups[(index + 1) * 2 + 1]) : packedRows
            guard supportedBits.contains(bits) else {
                throw .modelConfigurationInvalid(path: "exl2:q_groups", reason: "unsupported EXL2 bit width \(bits)")
            }
            if index == 0 && packedStart != 0 {
                throw .modelConfigurationInvalid(path: "exl2:q_groups", reason: "first group must start at packed row 0, got \(packedStart)")
            }
            let deltaPacked = packedEnd - packedStart
            let (scaled, overflow) = deltaPacked.multipliedReportingOverflow(by: 32)
            guard deltaPacked > 0, packedEnd <= packedRows, !overflow, scaled.isMultiple(of: bits) else {
                throw .modelConfigurationInvalid(path: "exl2:q_groups", reason: "invalid EXL2 packed group \(packedStart)..<\(packedEnd) at \(bits)b")
            }
            let rowCount = scaled / bits
            specs.append(EXL2GroupSpec(bits: bits, rowStart: logicalRow, rowCount: rowCount))
            logicalRow += rowCount
        }
        return (specs, logicalRow)
    }

    public static func validateInvPerm(_ invPerm: [Int32], inFeatures: Int) throws(BasaltError) {
        guard invPerm.count == inFeatures else {
            throw .modelConfigurationInvalid(path: "exl2:q_invperm", reason: "q_invperm count \(invPerm.count) != inFeatures \(inFeatures)")
        }
        var seen = [Bool](repeating: false, count: inFeatures)
        for entry in invPerm {
            let idx = Int(entry)
            guard idx >= 0, idx < inFeatures, !seen[idx] else {
                throw .modelConfigurationInvalid(path: "exl2:q_invperm", reason: "q_invperm is not a valid bijection over 0..<\(inFeatures)")
            }
            seen[idx] = true
        }
    }

    public static func dequantize(_ input: EXL2DecodeInput) throws(BasaltError) -> [Float] {
        guard input.inFeatures > 0, input.outFeatures > 0, !input.groups.isEmpty else {
            throw .modelConfigurationInvalid(path: "exl2", reason: "EXL2 shape and groups must be non-empty")
        }
        try validateGroupsAndWeights(input)
        let scales = try decodeScales(input)
        if let perm = input.qInvPerm { try validateInvPerm(perm, inFeatures: input.inFeatures) }
        var permuted = [Float](repeating: 0, count: input.inFeatures * input.outFeatures)
        var packedRowOffset = 0
        for (groupIdx, group) in input.groups.enumerated() {
            let cursor = BitCursor(baseRow: packedRowOffset, outFeatures: input.outFeatures, bits: group.bits, mask: UInt32((1 << group.bits) - 1))
            let zero = Float(1 << (group.bits - 1))
            let scaleBase = groupIdx * input.outFeatures
            for col in 0 ..< input.outFeatures {
                let scale = scales[scaleBase + col]
                for localRow in 0 ..< group.rowCount {
                    let qVal = readBits(words: input.qWeight, cursor: cursor, col: col, bitOffset: localRow * group.bits)
                    permuted[(group.rowStart + localRow) * input.outFeatures + col] = (Float(qVal) - zero) * scale
                }
            }
            packedRowOffset += (group.rowCount * group.bits) / 32
        }
        return transposeWithOptionalInvPerm(permuted, inFeatures: input.inFeatures, outFeatures: input.outFeatures, invPerm: input.qInvPerm)
    }

    private static func validateGroupsAndWeights(_ input: EXL2DecodeInput) throws(BasaltError) {
        var expectedRow = 0
        var totalPackedRows = 0
        for group in input.groups {
            guard supportedBits.contains(group.bits), group.rowCount > 0, group.rowStart == expectedRow, (group.rowCount * group.bits).isMultiple(of: 32) else {
                throw .modelConfigurationInvalid(path: "exl2", reason: "invalid EXL2 group \(group)")
            }
            expectedRow += group.rowCount
            totalPackedRows += (group.rowCount * group.bits) / 32
        }
        guard expectedRow == input.inFeatures, input.qWeight.count == totalPackedRows * input.outFeatures else {
            throw .modelConfigurationInvalid(path: "exl2:q_weight", reason: "EXL2 group/weight shape mismatch for [\(input.inFeatures), \(input.outFeatures)]")
        }
    }

    private static func decodeScales(_ input: EXL2DecodeInput) throws(BasaltError) -> [Float] {
        let numGroups = input.groups.count
        guard input.qScaleMax.count == numGroups || input.qScaleMax.count == 1 else {
            throw .modelConfigurationInvalid(path: "exl2:q_scale_max", reason: "q_scale_max count \(input.qScaleMax.count) invalid for \(numGroups) groups")
        }
        var out = [Float](repeating: 0, count: numGroups * input.outFeatures)
        switch input.scales {
        case .linearFloat(let values):
            guard values.count == numGroups * input.outFeatures else {
                throw .modelConfigurationInvalid(path: "exl2:q_scale", reason: "float q_scale count mismatch")
            }
            for g in 0 ..< numGroups {
                let sMax = input.qScaleMax.count == 1 ? input.qScaleMax[0] : input.qScaleMax[g]
                for c in 0 ..< input.outFeatures { out[g * input.outFeatures + c] = values[g * input.outFeatures + c] * sMax }
            }
        case .quadraticNibble(let words):
            guard input.outFeatures.isMultiple(of: 8), words.count == numGroups * (input.outFeatures / 8) else {
                throw .modelConfigurationInvalid(path: "exl2:q_scale", reason: "packed q_scale count mismatch for [\(numGroups), \(input.outFeatures)]")
            }
            let colsPacked = input.outFeatures / 8
            for g in 0 ..< numGroups {
                let sMax = input.qScaleMax.count == 1 ? input.qScaleMax[0] : input.qScaleMax[g]
                for cp in 0 ..< colsPacked {
                    let word = words[g * colsPacked + cp]
                    for lane in 0 ..< 8 {
                        let q = Float(((word >> (lane * 4)) & 0x0F) + 1) / 16.0
                        out[g * input.outFeatures + cp * 8 + lane] = q * q * sMax
                    }
                }
            }
        }
        return out
    }

    private static func readBits(words: [UInt32], cursor: BitCursor, col: Int, bitOffset: Int) -> UInt32 {
        let wordIdx = bitOffset >> 5
        let shift = bitOffset & 31
        var value = words[(cursor.baseRow + wordIdx) * cursor.outFeatures + col] >> shift
        if shift + cursor.bits > 32 {
            value |= words[(cursor.baseRow + wordIdx + 1) * cursor.outFeatures + col] << (32 - shift)
        }
        return value & cursor.mask
    }

    private static func transposeWithOptionalInvPerm(_ permuted: [Float], inFeatures: Int, outFeatures: Int, invPerm: [Int32]?) -> [Float] {
        var output = [Float](repeating: 0, count: outFeatures * inFeatures)
        for origRow in 0 ..< inFeatures {
            let srcBase = (invPerm.map { Int($0[origRow]) } ?? origRow) * outFeatures
            for col in 0 ..< outFeatures { output[col * inFeatures + origRow] = permuted[srcBase + col] }
        }
        return output
    }
}

public enum EXL3HadamardCore {
    public static func isPowerOfTwo(_ value: Int) -> Bool {
        value >= 1 && (value & (value - 1)) == 0
    }

    public static func fwhtInPlace(_ buffer: inout [Float], offset: Int, blockSize: Int) throws(BasaltError) {
        guard isPowerOfTwo(blockSize), offset >= 0, offset + blockSize <= buffer.count else {
            throw .modelConfigurationInvalid(path: "exl3:fwht", reason: "invalid FWHT block \(blockSize) at offset \(offset)")
        }
        var strideLen = 1
        while strideLen < blockSize {
            let step = strideLen << 1
            for base in stride(from: offset, to: offset + blockSize, by: step) {
                for j in 0 ..< strideLen {
                    let a = buffer[base + j]
                    let b = buffer[base + j + strideLen]
                    buffer[base + j] = a + b
                    buffer[base + j + strideLen] = a - b
                }
            }
            strideLen = step
        }
        let invSqrt = 1.0 / Float(blockSize).squareRoot()
        for i in offset ..< (offset + blockSize) { buffer[i] *= invSqrt }
    }

    public static func forward2D(_ weights: [Float], rows: Int, cols: Int, suh: [Float], svh: [Float], blockSize: Int) throws(BasaltError) -> [Float] {
        try validate2D(weights, rows: rows, cols: cols, suh: suh, svh: svh, blockSize: blockSize)
        var out = weights
        for r in 0 ..< rows {
            let rowBase = r * cols
            let rowSign = svh[r]
            for c in 0 ..< cols { out[rowBase + c] *= suh[c] * rowSign }
            for start in stride(from: 0, to: cols, by: blockSize) { try fwhtInPlace(&out, offset: rowBase + start, blockSize: blockSize) }
        }
        try transformColumns(&out, rows: rows, cols: cols, blockSize: blockSize)
        return out
    }

    public static func inverse2D(_ rotated: [Float], rows: Int, cols: Int, suh: [Float], svh: [Float], blockSize: Int) throws(BasaltError) -> [Float] {
        try validate2D(rotated, rows: rows, cols: cols, suh: suh, svh: svh, blockSize: blockSize)
        var out = rotated
        try transformColumns(&out, rows: rows, cols: cols, blockSize: blockSize)
        for r in 0 ..< rows {
            let rowBase = r * cols
            for start in stride(from: 0, to: cols, by: blockSize) { try fwhtInPlace(&out, offset: rowBase + start, blockSize: blockSize) }
            let invRowSign = 1.0 / svh[r]
            for c in 0 ..< cols { out[rowBase + c] *= (1.0 / suh[c]) * invRowSign }
        }
        return out
    }

    private static func transformColumns(_ matrix: inout [Float], rows: Int, cols: Int, blockSize: Int) throws(BasaltError) {
        var colBuffer = [Float](repeating: 0, count: rows)
        for c in 0 ..< cols {
            for r in 0 ..< rows { colBuffer[r] = matrix[r * cols + c] }
            for start in stride(from: 0, to: rows, by: blockSize) { try fwhtInPlace(&colBuffer, offset: start, blockSize: blockSize) }
            for r in 0 ..< rows { matrix[r * cols + c] = colBuffer[r] }
        }
    }

    private static func validate2D(_ values: [Float], rows: Int, cols: Int, suh: [Float], svh: [Float], blockSize: Int) throws(BasaltError) {
        guard rows > 0, cols > 0, values.count == rows * cols else {
            throw .modelConfigurationInvalid(path: "exl3", reason: "weight count \(values.count) != \(rows)x\(cols)")
        }
        guard isPowerOfTwo(blockSize), rows.isMultiple(of: blockSize), cols.isMultiple(of: blockSize) else {
            throw .modelConfigurationInvalid(path: "exl3", reason: "shape \(rows)x\(cols) incompatible with power-of-two blockSize \(blockSize)")
        }
        guard suh.count == cols, svh.count == rows, suh.allSatisfy({ $0.isFinite && $0 != 0 }), svh.allSatisfy({ $0.isFinite && $0 != 0 }) else {
            throw .modelConfigurationInvalid(path: "exl3", reason: "suh/svh must match shape and contain finite non-zero values")
        }
    }
}

public enum TorchAODecoderCore {
    public static func e4m3fnValue(forByte byte: UInt8) -> Float {
        let sign: Float = (byte & 0x80) != 0 ? -1.0 : 1.0
        let exp = Int((byte >> 3) & 0x0F)
        let mant = Int(byte & 0x07)
        if exp == 15 && mant == 7 { return .nan }
        if exp == 0 { return sign * (Float(mant) / 512.0) }
        return sign * scalbn(1.0 + Float(mant) / 8.0, exp - 7)
    }

    public static func decodeInt4WeightOnly(packed: [UInt8], scales: [Float], zeroPoints: [Float]?, rows: Int, cols: Int, groupSize: Int) throws(BasaltError) -> [Float] {
        guard rows > 0, cols > 0, cols.isMultiple(of: 2), groupSize > 0, cols.isMultiple(of: groupSize) else {
            throw .modelConfigurationInvalid(path: "torchao:int4", reason: "invalid shape \(rows)x\(cols) or groupSize \(groupSize)")
        }
        let numGroups = cols / groupSize
        guard packed.count == rows * (cols / 2), scales.count == rows * numGroups else {
            throw .modelConfigurationInvalid(path: "torchao:int4", reason: "packed/scale count mismatch for [\(rows), \(cols)] g=\(groupSize)")
        }
        if let zeroPoints, zeroPoints.count != rows * numGroups {
            throw .modelConfigurationInvalid(path: "torchao:int4", reason: "zeroPoints count \(zeroPoints.count) != \(rows * numGroups)")
        }
        var out = [Float](repeating: 0, count: rows * cols)
        let packedCols = cols / 2
        for r in 0 ..< rows {
            for pc in 0 ..< packedCols {
                let byte = packed[r * packedCols + pc]
                let c0 = pc * 2
                let g0 = r * numGroups + (c0 / groupSize)
                let g1 = r * numGroups + ((c0 + 1) / groupSize)
                out[r * cols + c0] = (Float(byte & 0x0F) - (zeroPoints?[g0] ?? 8.0)) * scales[g0]
                out[r * cols + c0 + 1] = (Float(byte >> 4) - (zeroPoints?[g1] ?? 8.0)) * scales[g1]
            }
        }
        return out
    }

    public static func decodeInt8(weights: [Int8], scales: [Float], rows: Int, cols: Int) throws(BasaltError) -> [Float] {
        guard rows > 0, cols > 0, weights.count == rows * cols, scales.count == 1 || scales.count == rows else {
            throw .modelConfigurationInvalid(path: "torchao:int8", reason: "weight/scale mismatch for \(rows)x\(cols)")
        }
        var out = [Float](repeating: 0, count: rows * cols)
        let perRow = scales.count == rows
        for r in 0 ..< rows {
            let scale = perRow ? scales[r] : scales[0]
            let base = r * cols
            for c in 0 ..< cols { out[base + c] = Float(weights[base + c]) * scale }
        }
        return out
    }

    public static func decodeFloat8WeightOnly(bytes: [UInt8], scales: [Float], rows: Int, cols: Int, sanitizeNonFinite: Bool = false) throws(BasaltError) -> [Float] {
        guard rows > 0, cols > 0, bytes.count == rows * cols, scales.count == 1 || scales.count == rows else {
            throw .modelConfigurationInvalid(path: "torchao:fp8", reason: "byte/scale mismatch for \(rows)x\(cols)")
        }
        var out = [Float](repeating: 0, count: rows * cols)
        let perRow = scales.count == rows
        for r in 0 ..< rows {
            let scale = perRow ? scales[r] : scales[0]
            let base = r * cols
            for c in 0 ..< cols {
                let value = e4m3fnValue(forByte: bytes[base + c]) * scale
                out[base + c] = (sanitizeNonFinite && !value.isFinite) ? 0 : value
            }
        }
        return out
    }
}

public enum SmoothQuantFBGEMMCore {
    public static func dequantizeInt8W8A8(weights: [Int8], scales: [Float], rows: Int, cols: Int, perChannel: Bool) throws(BasaltError) -> [Float] {
        let expected = perChannel ? rows : 1
        guard scales.count == expected else {
            throw .modelConfigurationInvalid(path: "smoothquant", reason: "scale count \(scales.count) != \(expected)")
        }
        return try TorchAODecoderCore.decodeInt8(weights: weights, scales: scales, rows: rows, cols: cols)
    }

    public static func dequantizeFBGEMMFP8(bytes: [UInt8], weightScale: [Float], rows: Int, cols: Int, sanitizeNonFinite: Bool = false) throws(BasaltError) -> [Float] {
        try TorchAODecoderCore.decodeFloat8WeightOnly(bytes: bytes, scales: weightScale, rows: rows, cols: cols, sanitizeNonFinite: sanitizeNonFinite)
    }
}
