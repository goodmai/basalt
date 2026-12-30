import Foundation

public struct HFMultiBitGeometry: Sendable, Equatable {
    public let bits: Int
    public let outFeatures: Int
    public let inFeatures: Int
    public let groupSize: Int
    public let numGroups: Int
    public let qweightShape: [Int]
    public let scalesShape: [Int]
    public let qzerosShape: [Int]
}

public struct HFMultiBitConfig: Sendable, Codable, Equatable {
    public let method: HFExternalInt4Method
    public let bits: Int
    public let groupSize: Int
    public let symmetric: Bool
    public let activationOrder: Bool
    public var zeroPointSigned: Bool
    public let layout: HFInt4LayoutDescriptor

    public var packOrder: HFInt4PackOrder { layout.packOrder }
    public var packingAxis: HFInt4PackingAxis { layout.packingAxis }
    public var zeroPointOffset: Int { layout.zeroPointOffset }
    public var ignoredModules: [String] { layout.ignoredModules }
    public var version: String? { layout.version }
    public var packingFormat: String? { layout.packingFormat }

    public init(
        method: HFExternalInt4Method,
        bits: Int,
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
        self.zeroPointSigned = false
        self.layout = layout ?? HFInt4LayoutDescriptor.resolve(method: method)
    }

    public func withZeroPointSigned(_ signed: Bool) -> HFMultiBitConfig {
        var copy = self
        copy.zeroPointSigned = signed
        return copy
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

    public func geometry(outFeatures: Int, inFeatures: Int) throws(BasaltError) -> HFMultiBitGeometry {
        try HFMultiBitUnpackCore.geometry(for: self, outFeatures: outFeatures, inFeatures: inFeatures)
    }
}

public enum HFMultiBitUnpackCore {
    public static let supportedBits: Set<Int> = [2, 3, 4, 8]

    public static func validateBits(_ bits: Int, path: String = "quantization_config") throws(BasaltError) {
        guard supportedBits.contains(bits) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "unsupported bit width \(bits); expected one of 2, 3, 4, 8"
            )
        }
    }

    public static func blockValues(for bits: Int) -> Int {
        switch bits {
        case 2: 16
        case 3: 32
        case 4: 8
        case 8: 4
        default: 0
        }
    }

    public static func blockWords(for bits: Int) -> Int {
        bits == 3 ? 3 : 1
    }

    public static func valueMask(for bits: Int) -> UInt32 {
        (UInt32(1) << bits) - 1
    }

    public static func defaultUnsignedZeroPoint(for bits: Int) -> Int {
        1 << (bits - 1)
    }

    public static func signExtend(_ value: UInt8, bits: Int) -> Int32 {
        let mask = Int32((1 << bits) - 1)
        let masked = Int32(value) & mask
        let signBit = Int32(1 << (bits - 1))
        return masked >= signBit ? masked - (1 << bits) : masked
    }

    public static func checkedProduct(
        _ lhs: Int,
        _ rhs: Int,
        path: String = "quantization_config"
    ) throws(BasaltError) -> Int {
        guard lhs >= 0, rhs >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "negative dimension in product \(lhs) x \(rhs)")
        }
        let (product, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else {
            throw .modelConfigurationInvalid(path: path, reason: "integer overflow computing \(lhs) x \(rhs)")
        }
        return product
    }

    public static func packedLength(
        logicalLength: Int,
        bits: Int,
        path: String = "quantization_config"
    ) throws(BasaltError) -> Int {
        try validateBits(bits, path: path)
        let vals = blockValues(for: bits)
        guard logicalLength > 0, logicalLength.isMultiple(of: vals) else {
            throw .modelConfigurationInvalid(
                path: path,
                reason: "dimension \(logicalLength) must be positive and divisible by \(vals) for \(bits)-bit packing"
            )
        }
        let blocks = logicalLength / vals
        return try checkedProduct(blocks, blockWords(for: bits), path: path)
    }

    public static func packPermutation(bits: Int, order: HFInt4PackOrder) throws(BasaltError) -> [Int] {
        try validateBits(bits)
        let count = blockValues(for: bits)
        guard order == .awqOrder else { return Array(0 ..< count) }
        let half = count / 2
        var perm = [Int](repeating: 0, count: count)
        for index in 0 ..< half {
            perm[index] = index * 2
            perm[half + index] = index * 2 + 1
        }
        return perm
    }

    public static func unpackPermutation(bits: Int, order: HFInt4PackOrder) throws(BasaltError) -> [Int] {
        try validateBits(bits)
        let count = blockValues(for: bits)
        guard order == .awqOrder else { return Array(0 ..< count) }
        let half = count / 2
        var perm = [Int](repeating: 0, count: count)
        for index in 0 ..< count {
            perm[index] = index.isMultiple(of: 2) ? index / 2 : half + index / 2
        }
        return perm
    }

    public static func packBlock(
        _ values: [UInt8],
        bits: Int,
        order: HFInt4PackOrder = .sequential
    ) throws(BasaltError) -> [UInt32] {
        try validateBits(bits)
        let count = blockValues(for: bits)
        guard values.count == count else {
            throw .modelConfigurationInvalid(
                path: "packBlock",
                reason: "expected \(count) values for \(bits)-bit block, got \(values.count)"
            )
        }
        let perm = try packPermutation(bits: bits, order: order)
        let mask = valueMask(for: bits)
        var words = [UInt32](repeating: 0, count: blockWords(for: bits))
        for slot in 0 ..< count {
            let v = UInt32(values[perm[slot]]) & mask
            let bitOffset = slot * bits
            let wordIdx = bitOffset / 32
            let shift = bitOffset % 32
            words[wordIdx] |= v << shift
            if shift + bits > 32 {
                words[wordIdx + 1] |= v >> (32 - shift)
            }
        }
        return words
    }

    public static func unpackBlock(
        _ words: [UInt32],
        bits: Int,
        order: HFInt4PackOrder = .sequential
    ) throws(BasaltError) -> [UInt8] {
        try validateBits(bits)
        let expectedWords = blockWords(for: bits)
        guard words.count == expectedWords else {
            throw .modelConfigurationInvalid(
                path: "unpackBlock",
                reason: "expected \(expectedWords) uint32 word(s) for \(bits)-bit block, got \(words.count)"
            )
        }
        let count = blockValues(for: bits)
        let mask = valueMask(for: bits)
        var raw = [UInt8](repeating: 0, count: count)
        for slot in 0 ..< count {
            let bitOffset = slot * bits
            let wordIdx = bitOffset / 32
            let shift = bitOffset % 32
            var value = (words[wordIdx] >> shift) & mask
            if shift + bits > 32 {
                value |= (words[wordIdx + 1] << (32 - shift)) & mask
            }
            raw[slot] = UInt8(value)
        }
        guard order == .awqOrder else { return raw }
        let perm = try unpackPermutation(bits: bits, order: order)
        var out = [UInt8](repeating: 0, count: count)
        for index in 0 ..< count { out[index] = raw[perm[index]] }
        return out
    }
}

extension HFMultiBitUnpackCore {
    public static func geometry(
        for config: HFMultiBitConfig,
        outFeatures: Int,
        inFeatures: Int
    ) throws(BasaltError) -> HFMultiBitGeometry {
        let label = config.detectedFormatLabel
        try validateBits(config.bits, path: label)
        guard outFeatures > 0, inFeatures > 0 else {
            throw .modelConfigurationInvalid(path: label, reason: "dimensions must be positive (\(outFeatures)x\(inFeatures))")
        }
        let effectiveGroup = config.groupSize > 0 ? config.groupSize : inFeatures
        guard inFeatures.isMultiple(of: effectiveGroup) else {
            throw .modelConfigurationInvalid(path: label, reason: "inFeatures \(inFeatures) not divisible by groupSize \(effectiveGroup)")
        }
        let groups = inFeatures / effectiveGroup
        switch config.packingAxis {
        case .outputColumns:
            let packedOut = try packedLength(logicalLength: outFeatures, bits: config.bits, path: label)
            return HFMultiBitGeometry(
                bits: config.bits, outFeatures: outFeatures, inFeatures: inFeatures,
                groupSize: effectiveGroup, numGroups: groups,
                qweightShape: [inFeatures, packedOut],
                scalesShape: [groups, outFeatures],
                qzerosShape: config.symmetric ? [] : [groups, packedOut]
            )
        case .inputRows:
            let packedIn = try packedLength(logicalLength: inFeatures, bits: config.bits, path: label)
            let packedOut = try packedLength(logicalLength: outFeatures, bits: config.bits, path: label)
            return HFMultiBitGeometry(
                bits: config.bits, outFeatures: outFeatures, inFeatures: inFeatures,
                groupSize: effectiveGroup, numGroups: groups,
                qweightShape: [packedIn, outFeatures],
                scalesShape: [groups, outFeatures],
                qzerosShape: config.symmetric ? [] : [groups, packedOut]
            )
        case .compressedRowPacked:
            let packedIn = try packedLength(logicalLength: inFeatures, bits: config.bits, path: label)
            return HFMultiBitGeometry(
                bits: config.bits, outFeatures: outFeatures, inFeatures: inFeatures,
                groupSize: effectiveGroup, numGroups: groups,
                qweightShape: [outFeatures, packedIn],
                scalesShape: [outFeatures, groups],
                qzerosShape: config.symmetric ? [] : [outFeatures, groups]
            )
        }
    }

    public static func validateGroupIndices(
        _ gIdx: [Int32],
        inFeatures: Int,
        numGroups: Int,
        path: String = "g_idx"
    ) throws(BasaltError) {
        guard numGroups > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "numGroups must be positive, got \(numGroups)")
        }
        guard gIdx.count == inFeatures else {
            throw .modelConfigurationInvalid(path: path, reason: "g_idx length \(gIdx.count) does not match inFeatures \(inFeatures)")
        }
        for index in 0 ..< gIdx.count {
            let group = Int(gIdx[index])
            guard group >= 0 && group < numGroups else {
                throw .modelConfigurationInvalid(path: path, reason: "g_idx[\(index)]=\(group) out of range 0..<\(numGroups)")
            }
        }
    }

    public static func inverseColumnOrder(
        gIdx: [Int32],
        numGroups: Int,
        path: String = "g_idx"
    ) throws(BasaltError) -> [Int] {
        try validateGroupIndices(gIdx, inFeatures: gIdx.count, numGroups: numGroups, path: path)
        var counts = [Int](repeating: 0, count: numGroups)
        for g in gIdx { counts[Int(g)] += 1 }
        var offsets = [Int](repeating: 0, count: numGroups)
        var running = 0
        for g in 0 ..< numGroups {
            offsets[g] = running
            running += counts[g]
        }
        var permutation = [Int](repeating: 0, count: gIdx.count)
        for col in 0 ..< gIdx.count {
            let g = Int(gIdx[col])
            permutation[offsets[g]] = col
            offsets[g] += 1
        }
        return permutation
    }
}

extension HFMultiBitUnpackCore {
    public static func dequantizeInt8Reference(
        weights: [Int8],
        scale: [Float],
        rows: Int,
        cols: Int,
        zeroPoint: [Float]? = nil
    ) throws(BasaltError) -> [Float] {
        let (total, groups) = try validateInt8Reference(
            weights: weights, scale: scale, rows: rows, cols: cols, zeroPoint: zeroPoint
        )
        let groupSize = cols / groups
        var out = [Float](repeating: 0, count: total)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                let g = c / groupSize
                let s = scale.count == 1 ? scale[0] : scale[r * groups + g]
                let zp = resolveRefZeroPoint(zeroPoint, row: r, group: g, rows: rows, groups: groups)
                out[r * cols + c] = (Float(weights[r * cols + c]) - zp) * s
            }
        }
        return out
    }

    private static func validateInt8Reference(
        weights: [Int8],
        scale: [Float],
        rows: Int,
        cols: Int,
        zeroPoint: [Float]?
    ) throws(BasaltError) -> (total: Int, groups: Int) {
        let total = try checkedProduct(rows, cols, path: "int8_weight")
        guard rows > 0, cols > 0, weights.count == total else {
            throw .modelConfigurationInvalid(path: "int8_weight", reason: "weight count \(weights.count) does not match [\(rows), \(cols)]")
        }
        guard scale.count == 1 || scale.count == rows || (scale.count > rows && scale.count.isMultiple(of: rows)) else {
            throw .modelConfigurationInvalid(path: "weight_scale", reason: "incompatible scale count \(scale.count) for [\(rows), \(cols)]")
        }
        for s in scale where !s.isFinite {
            throw .modelConfigurationInvalid(path: "weight_scale", reason: "non-finite INT8 weight_scale value")
        }
        let groups = scale.count == 1 ? 1 : scale.count / rows
        guard cols.isMultiple(of: groups) else {
            throw .modelConfigurationInvalid(path: "weight_scale", reason: "cols \(cols) not divisible by scale groups \(groups)")
        }
        if let zeroPoint, zeroPoint.count != 1 && zeroPoint.count != rows && zeroPoint.count != scale.count {
            throw .modelConfigurationInvalid(path: "weight_zero_point", reason: "incompatible zero-point count \(zeroPoint.count) for [\(rows), \(cols)]")
        }
        return (total, groups)
    }

    private static func resolveRefZeroPoint(
        _ zeroPoint: [Float]?,
        row: Int,
        group: Int,
        rows: Int,
        groups: Int
    ) -> Float {
        guard let zeroPoint else { return 0 }
        if zeroPoint.count == 1 { return zeroPoint[0] }
        if zeroPoint.count == rows { return zeroPoint[row] }
        return zeroPoint[row * groups + group]
    }
}

public enum HFMultiBitConfigParser {
    public static func parse(configData: Data, path: String = "config.json") throws(BasaltError) -> HFMultiBitConfig? {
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
    ) throws(BasaltError) -> HFMultiBitConfig? {
        let method = ((quant["quant_method"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        switch method {
        case "awq": return try parseAWQ(quant, path: path)
        case "gptq": return try parseGPTQ(quant, path: path)
        case "compressed-tensors": return try parseCompressedTensors(quant, path: path)
        case "autoround", "auto-round", "auto_round": return try parseAutoRound(quant, path: path)
        default: return nil
        }
    }

    private static func parseAWQ(_ quant: [String: Any], path: String) throws(BasaltError) -> HFMultiBitConfig {
        let bits = parseInt(quant["bits"] ?? quant["w_bit"]) ?? 4
        try HFMultiBitUnpackCore.validateBits(bits, path: path)
        let version = (quant["version"] as? String)?.lowercased() ?? "gemm"
        let hasZeroPoint = parseBool(quant["zero_point"]) ?? true
        return HFMultiBitConfig(
            method: .awq,
            bits: bits,
            groupSize: parseInt(quant["group_size"] ?? quant["q_group_size"]) ?? 128,
            symmetric: !hasZeroPoint,
            activationOrder: false,
            layout: HFInt4LayoutDescriptor.resolve(method: .awq, version: version, ignoredModules: parseIgnored(quant))
        ).withZeroPointSigned(parseBool(quant["zero_point_signed"] ?? quant["signed_zp"]) ?? false)
    }

    private static func parseGPTQ(_ quant: [String: Any], path: String) throws(BasaltError) -> HFMultiBitConfig {
        let bits = parseInt(quant["bits"]) ?? 4
        try HFMultiBitUnpackCore.validateBits(bits, path: path)
        let version = (quant["checkpoint_format"] as? String)?.lowercased() ?? "gptq"
        return HFMultiBitConfig(
            method: .gptq,
            bits: bits,
            groupSize: parseInt(quant["group_size"]) ?? 128,
            symmetric: parseBool(quant["sym"]) ?? false,
            activationOrder: parseBool(quant["desc_act"]) ?? false,
            layout: HFInt4LayoutDescriptor.resolve(method: .gptq, version: version, ignoredModules: parseIgnored(quant))
        ).withZeroPointSigned(parseBool(quant["zero_point_signed"] ?? quant["signed_zp"]) ?? false)
    }

    private static func parseCompressedTensors(_ quant: [String: Any], path: String) throws(BasaltError) -> HFMultiBitConfig {
        let format = (quant["format"] as? String)?.lowercased() ?? "pack-quantized"
        let weights = try compressedWeights(quant, path: path)
        let bits = parseInt(weights?["num_bits"] ?? quant["bits"]) ?? 4
        try HFMultiBitUnpackCore.validateBits(bits, path: path)
        let strategy = (weights?["strategy"] as? String)?.lowercased() ?? "group"
        let rawGroup = parseInt(weights?["group_size"] ?? quant["group_size"]) ?? 128
        let groupSize = (strategy == "channel" || strategy == "tensor") ? -1 : rawGroup
        return HFMultiBitConfig(
            method: .compressedTensors,
            bits: bits,
            groupSize: groupSize,
            symmetric: parseBool(weights?["symmetric"]) ?? true,
            activationOrder: false,
            layout: HFInt4LayoutDescriptor.resolve(method: .compressedTensors, packingFormat: format, ignoredModules: parseIgnored(quant))
        ).withZeroPointSigned(parseBool(weights?["zero_point_signed"] ?? quant["signed_zp"]) ?? false)
    }

    private static func parseAutoRound(_ quant: [String: Any], path: String) throws(BasaltError) -> HFMultiBitConfig {
        let bits = parseInt(quant["bits"]) ?? 4
        try HFMultiBitUnpackCore.validateBits(bits, path: path)
        let packingFormat = (quant["packing_format"] as? String)?.lowercased() ?? "auto_round:gptq"
        return HFMultiBitConfig(
            method: .autoRound,
            bits: bits,
            groupSize: parseInt(quant["group_size"]) ?? 128,
            symmetric: parseBool(quant["sym"]) ?? true,
            activationOrder: parseBool(quant["desc_act"]) ?? false,
            layout: HFInt4LayoutDescriptor.resolve(method: .autoRound, packingFormat: packingFormat, ignoredModules: parseIgnored(quant))
        ).withZeroPointSigned(parseBool(quant["zero_point_signed"] ?? quant["signed_zp"]) ?? false)
    }

    static func compressedWeights(_ quant: [String: Any], path: String) throws(BasaltError) -> [String: Any]? {
        let format = (quant["format"] as? String)?.lowercased() ?? "pack-quantized"
        guard ["pack-quantized", "int-quantized", "gptq"].contains(format) else {
            throw .modelConfigurationInvalid(path: path, reason: "Unsupported compressed-tensors format requires per-group decoding; expected an integer layout")
        }
        guard let raw = quant["config_groups"] else { return nil }
        guard let groups = raw as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "Invalid compressed-tensors config_groups")
        }
        var first: [String: Any]?
        var layout: CompressedLayout?
        for key in groups.keys.sorted() {
            guard let group = groups[key] as? [String: Any] else {
                throw .modelConfigurationInvalid(path: path, reason: "Invalid compressed-tensors group")
            }
            guard let entry = try compressedGroup(group, format: format, quant: quant, path: path) else { continue }
            if let current = layout {
                guard current == entry.layout else {
                    throw .modelConfigurationInvalid(path: path, reason: "Mixed compressed-tensors weight layouts require per-group decoding")
                }
            } else {
                layout = entry.layout
                first = entry.weights
            }
        }
        return first
    }

    private static func compressedGroup(
        _ group: [String: Any], format: String, quant: [String: Any], path: String
    ) throws(BasaltError) -> (weights: [String: Any], layout: CompressedLayout)? {
        guard group["config_groups"] == nil,
              !group.values.contains(where: { ($0 as? [String: Any])?["weights"] != nil }) else {
            throw .modelConfigurationInvalid(path: path, reason: "Invalid or nested compressed-tensors group requires per-group decoding")
        }
        guard let value = group["weights"], !(value is NSNull) else { return nil }
        guard let weights = value as? [String: Any],
              ((group["format"] as? String)?.lowercased() ?? format) == format else {
            throw .modelConfigurationInvalid(path: path, reason: "Invalid compressed-tensors weights or packing format")
        }
        return (weights, try compressedLayout(weights, quant: quant, path: path))
    }

    private struct CompressedLayout: Equatable {
        let bits: Int
        let strategy: String
        let groupSize: Int
        let symmetric: Bool
        let signedZeroPoint: Bool
    }

    private static func compressedLayout(
        _ weights: [String: Any], quant: [String: Any], path: String
    ) throws(BasaltError) -> CompressedLayout {
        let strategy = (weights["strategy"] as? String)?.lowercased() ?? "group"
        guard weights["type"] == nil || (weights["type"] as? String)?.lowercased() == "int",
              ["group", "channel", "tensor"].contains(strategy),
              weights["block_structure"] == nil || weights["block_structure"] is NSNull else {
            throw .modelConfigurationInvalid(path: path, reason: "Expected integer compressed-tensors weights without block scaling")
        }
        return CompressedLayout(
            bits: parseInt(weights["num_bits"] ?? quant["bits"]) ?? 4,
            strategy: strategy,
            groupSize: parseInt(weights["group_size"] ?? quant["group_size"]) ?? 128,
            symmetric: parseBool(weights["symmetric"]) ?? true,
            signedZeroPoint: parseBool(weights["zero_point_signed"] ?? quant["signed_zp"]) ?? false
        )
    }

    private static func parseIgnored(_ quant: [String: Any]) -> [String] {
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
