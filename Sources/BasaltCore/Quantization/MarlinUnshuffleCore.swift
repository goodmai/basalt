import Foundation

public enum MarlinMethod: String, Sendable, Codable, Equatable, CaseIterable {
    case gptq = "gptq"
    case awq = "awq"
}

public enum MarlinBitWidth: Int, Sendable, Codable, Equatable, CaseIterable {
    case int4 = 4
    case int8 = 8

    public var packFactor: Int {
        32 / rawValue
    }

    public var mask: UInt32 {
        (UInt32(1) << UInt32(rawValue)) - 1
    }

    public var symmetricZeroPoint: UInt8 {
        UInt8(1 << (rawValue - 1))
    }

    public var interleave: [Int] {
        switch self {
        case .int4: [0, 2, 4, 6, 1, 3, 5, 7]
        case .int8: [0, 2, 1, 3]
        }
    }
}

public struct MarlinConfig: Sendable, Codable, Equatable {
    public let method: MarlinMethod
    public let bits: MarlinBitWidth
    public let groupSize: Int
    public let symmetric: Bool
    public let activationOrder: Bool
    public let ignoredModules: [String]

    public init(
        method: MarlinMethod,
        bits: MarlinBitWidth = .int4,
        groupSize: Int = 128,
        symmetric: Bool = true,
        activationOrder: Bool = false,
        ignoredModules: [String] = []
    ) {
        self.method = method
        self.bits = bits
        self.groupSize = groupSize
        self.symmetric = symmetric
        self.activationOrder = activationOrder
        self.ignoredModules = ignoredModules
    }

    public var detectedFormatLabel: String {
        "hf:\(method.rawValue)-marlin:\(bits.rawValue):\(groupSize)"
    }

    public var effectiveBPW: Double {
        let g = groupSize > 0 ? groupSize : 128
        let zpBits = symmetric ? 0.0 : Double(bits.rawValue) / Double(g)
        return Double(bits.rawValue) + 16.0 / Double(g) + zpBits
    }

    public func isIgnored(_ stem: String) -> Bool {
        HFExternalQuantMatch.matchesAny(ignoredModules, stem: stem)
    }

    public static func parse(configData: Data, path: String = "config.json") throws(BasaltError) -> MarlinConfig? {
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
    ) throws(BasaltError) -> MarlinConfig? {
        let rawMethod = ((quant["quant_method"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let checkpointFormat = ((quant["checkpoint_format"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let version = ((quant["version"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        guard let method = resolveMethod(rawMethod, checkpointFormat: checkpointFormat, version: version) else {
            return nil
        }
        let explicitBits = try ExtendedExternalQuantDetector.parseStrictInt(quant["bits"], key: "bits", path: path)
        let rawBits: Int
        if let explicitBits {
            rawBits = explicitBits
        } else {
            rawBits = try ExtendedExternalQuantDetector.parseStrictInt(quant["w_bit"], key: "w_bit", path: path) ?? 4
        }
        guard let bits = MarlinBitWidth(rawValue: rawBits) else {
            throw .modelConfigurationInvalid(path: path, reason: "marlin bits=\(rawBits) is unsupported; expected 4 or 8")
        }
        let explicitGroup = try ExtendedExternalQuantDetector.parseStrictInt(quant["group_size"], key: "group_size", path: path)
        let groupSize: Int
        if let explicitGroup {
            groupSize = explicitGroup
        } else {
            groupSize = try ExtendedExternalQuantDetector.parseStrictInt(quant["q_group_size"], key: "q_group_size", path: path) ?? 128
        }
        guard groupSize == -1 || groupSize > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "marlin group_size=\(groupSize) must be -1 or positive")
        }
        let symmetric = resolveSymmetric(quant, method: method)
        let activationOrder = parseBool(quant["desc_act"]) ?? false
        return MarlinConfig(
            method: method,
            bits: bits,
            groupSize: groupSize,
            symmetric: symmetric,
            activationOrder: activationOrder,
            ignoredModules: parseIgnoredModules(quant)
        )
    }

    private static func resolveMethod(_ rawMethod: String, checkpointFormat: String, version: String) -> MarlinMethod? {
        let isMarlin = checkpointFormat == "marlin" || version == "marlin"
        switch rawMethod {
        case "gptq_marlin", "gptq-marlin": return .gptq
        case "awq_marlin", "awq-marlin": return .awq
        case "gptq": return isMarlin ? .gptq : nil
        case "awq": return isMarlin ? .awq : nil
        default: return nil
        }
    }

    private static func resolveSymmetric(_ quant: [String: Any], method: MarlinMethod) -> Bool {
        if let sym = parseBool(quant["sym"]) { return sym }
        if let hasZP = parseBool(quant["zero_point"]) { return !hasZP }
        return method == .gptq
    }

    private static func parseIgnoredModules(_ quant: [String: Any]) -> [String] {
        for key in ["modules_to_not_convert", "ignore", "ignored_layers", "exclude_modules"] {
            if let list = quant[key] as? [String] { return list }
        }
        return []
    }

    private static func parseBool(_ raw: Any?) -> Bool? {
        if let v = raw as? Bool { return v }
        if let v = raw as? NSNumber { return v.boolValue }
        return nil
    }
}

public struct MarlinGeometry: Sendable, Equatable {
    public let inFeatures: Int
    public let outFeatures: Int
    public let bits: MarlinBitWidth
    public let groupSize: Int
    public let effectiveGroupSize: Int
    public let numGroups: Int
    public let isChannelWise: Bool
    public let kTiles: Int
    public let nTiles: Int
    public let qweightShape: [Int]
    public let scalesShape: [Int]
    public let qzerosShape: [Int]

    public static func resolve(
        inFeatures: Int,
        outFeatures: Int,
        bits: MarlinBitWidth,
        groupSize: Int,
        path: String = "marlin"
    ) throws(BasaltError) -> MarlinGeometry {
        guard inFeatures > 0, outFeatures > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "marlin dimensions must be positive (\(inFeatures)x\(outFeatures))")
        }
        guard inFeatures.isMultiple(of: MarlinUnshuffleCore.tileK) else {
            throw .modelConfigurationInvalid(path: path, reason: "marlin inFeatures \(inFeatures) must be divisible by \(MarlinUnshuffleCore.tileK)")
        }
        guard outFeatures.isMultiple(of: MarlinUnshuffleCore.tileN) else {
            throw .modelConfigurationInvalid(path: path, reason: "marlin outFeatures \(outFeatures) must be divisible by \(MarlinUnshuffleCore.tileN)")
        }
        guard groupSize == -1 || groupSize > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "marlin groupSize \(groupSize) must be -1 or positive")
        }
        let isChannelWise = groupSize == -1 || groupSize == inFeatures
        let effectiveGroupSize = isChannelWise ? inFeatures : groupSize
        guard inFeatures.isMultiple(of: effectiveGroupSize) else {
            throw .modelConfigurationInvalid(path: path, reason: "marlin inFeatures \(inFeatures) is not divisible by groupSize \(effectiveGroupSize)")
        }
        let numGroups = inFeatures / effectiveGroupSize
        let packFactor = bits.packFactor
        let (outTimesK, outOv) = outFeatures.multipliedReportingOverflow(by: MarlinUnshuffleCore.tileK)
        let (_, elemOv) = inFeatures.multipliedReportingOverflow(by: outFeatures)
        let (_, scaleOv) = numGroups.multipliedReportingOverflow(by: outFeatures)
        let qCols = outTimesK / packFactor
        guard !outOv, !elemOv, !scaleOv,
              inFeatures <= Int(Int32.max),
              outFeatures <= Int(Int32.max),
              qCols <= Int(Int32.max) else {
            throw .modelConfigurationInvalid(path: path, reason: "marlin dimensions overflow Int32 bounds (\(inFeatures)x\(outFeatures))")
        }
        return MarlinGeometry(
            inFeatures: inFeatures,
            outFeatures: outFeatures,
            bits: bits,
            groupSize: groupSize,
            effectiveGroupSize: effectiveGroupSize,
            numGroups: numGroups,
            isChannelWise: isChannelWise,
            kTiles: inFeatures / MarlinUnshuffleCore.tileK,
            nTiles: outFeatures / MarlinUnshuffleCore.tileN,
            qweightShape: [inFeatures / MarlinUnshuffleCore.tileK, qCols],
            scalesShape: [numGroups, outFeatures],
            qzerosShape: [numGroups, outFeatures / packFactor]
        )
    }

    public static func infer(
        qweightShape: [Int],
        bits: MarlinBitWidth,
        groupSize: Int,
        path: String = "marlin"
    ) throws(BasaltError) -> MarlinGeometry {
        guard qweightShape.count == 2, qweightShape[0] > 0, qweightShape[1] > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "marlin qweight must be a positive 2D tensor, got \(qweightShape)")
        }
        let (numerator, numOv) = qweightShape[1].multipliedReportingOverflow(by: bits.packFactor)
        let (inFeatures, inOv) = qweightShape[0].multipliedReportingOverflow(by: MarlinUnshuffleCore.tileK)
        guard !numOv, !inOv, numerator.isMultiple(of: MarlinUnshuffleCore.tileK) else {
            throw .modelConfigurationInvalid(path: path, reason: "marlin qweight shape \(qweightShape) is incompatible with \(bits.rawValue)-bit tile packing")
        }
        let outFeatures = numerator / MarlinUnshuffleCore.tileK
        return try resolve(inFeatures: inFeatures, outFeatures: outFeatures, bits: bits, groupSize: groupSize, path: path)
    }
}

public struct MarlinIndexArrays: Sendable, Equatable {
    public let gIdx: [Int32]?
    public let perm: [Int32]?

    public static let none = MarlinIndexArrays(gIdx: nil, perm: nil)

    public init(gIdx: [Int32]? = nil, perm: [Int32]? = nil) {
        self.gIdx = gIdx
        self.perm = perm
    }
}

public enum MarlinUnshuffleCore {
    public static let tileK = 16
    public static let tileN = 64
    public static let subtileSize = 256
    public static let tileElements = 1024

    public static let scalePerm: [Int] = {
        var result: [Int] = []
        result.reserveCapacity(64)
        for i in 0 ..< 8 {
            for j in 0 ..< 8 {
                result.append(i + 8 * j)
            }
        }
        return result
    }()

    public static let scalePermSingle: [Int] = {
        var result: [Int] = []
        result.reserveCapacity(32)
        let offsets = [0, 1, 8, 9, 16, 17, 24, 25]
        for i in 0 ..< 4 {
            for offset in offsets {
                result.append(2 * i + offset)
            }
        }
        return result
    }()

    public static func weightPermutation(bits: MarlinBitWidth) -> [Int] {
        var raw: [Int] = []
        raw.reserveCapacity(tileElements)
        for lane in 0 ..< 32 {
            let col = lane / 4
            let r = lane % 4
            let rows = [2 * r, 2 * r + 1, 2 * (r + 4), 2 * (r + 4) + 1]
            var laneSubtile: [Int] = []
            laneSubtile.reserveCapacity(8)
            for block in 0 ..< 2 {
                for row in rows {
                    laneSubtile.append(16 * row + col + 8 * block)
                }
            }
            for subtile in 0 ..< 4 {
                for entry in laneSubtile {
                    raw.append(entry + subtileSize * subtile)
                }
            }
        }
        return applyInterleave(raw, pattern: bits.interleave)
    }

    public static func inverseWeightPermutation(bits: MarlinBitWidth) -> [Int] {
        let perm = weightPermutation(bits: bits)
        var inverse = [Int](repeating: 0, count: tileElements)
        for (packedIndex, logicalIndex) in perm.enumerated() {
            inverse[logicalIndex] = packedIndex
        }
        return inverse
    }

    public static func unshuffleWeights(
        packed: [UInt32],
        geometry: MarlinGeometry,
        path: String = "marlin"
    ) throws(BasaltError) -> [UInt8] {
        let expected = geometry.qweightShape[0] * geometry.qweightShape[1]
        guard packed.count == expected else {
            throw .modelConfigurationInvalid(path: path, reason: "marlin qweight count \(packed.count) does not match expected \(expected)")
        }
        let perm = weightPermutation(bits: geometry.bits)
        let packFactor = geometry.bits.packFactor
        let bitWidth = UInt32(geometry.bits.rawValue)
        let mask = geometry.bits.mask
        let wordsPerTile = tileElements / packFactor
        var output = [UInt8](repeating: 0, count: geometry.inFeatures * geometry.outFeatures)
        for kt in 0 ..< geometry.kTiles {
            for nt in 0 ..< geometry.nTiles {
                let baseWord = (kt * geometry.nTiles + nt) * wordsPerTile
                for w in 0 ..< wordsPerTile {
                    scatterPackedWord(
                        packed[baseWord + w],
                        wordIndex: w,
                        tileOrigin: (kt, nt),
                        params: ScatterParams(perm: perm, packFactor: packFactor, bitWidth: bitWidth, mask: mask, outFeatures: geometry.outFeatures),
                        output: &output
                    )
                }
            }
        }
        return output
    }
}

extension MarlinUnshuffleCore {
    public static func unshuffleScales(
        packed: [Float],
        geometry: MarlinGeometry,
        path: String = "marlin"
    ) throws(BasaltError) -> [Float] {
        let expected = geometry.numGroups * geometry.outFeatures
        guard packed.count == expected else {
            throw .modelConfigurationInvalid(path: path, reason: "marlin scales count \(packed.count) does not match expected \(expected)")
        }
        let table = geometry.isChannelWise ? scalePermSingle : scalePerm
        let width = table.count
        var output = [Float](repeating: 0, count: expected)
        for chunk in stride(from: 0, to: expected, by: width) {
            for offset in 0 ..< width {
                output[chunk + table[offset]] = packed[chunk + offset]
            }
        }
        return output
    }

    public static func unshuffleZeroPoints(
        packed: [UInt32],
        geometry: MarlinGeometry,
        path: String = "marlin"
    ) throws(BasaltError) -> [UInt8] {
        let expectedWords = geometry.numGroups * (geometry.outFeatures / geometry.bits.packFactor)
        guard packed.count == expectedWords else {
            throw .modelConfigurationInvalid(path: path, reason: "marlin qzeros count \(packed.count) does not match expected \(expectedWords)")
        }
        let packFactor = geometry.bits.packFactor
        let bitWidth = UInt32(geometry.bits.rawValue)
        let mask = geometry.bits.mask
        let interleave = geometry.bits.interleave
        let totalValues = geometry.numGroups * geometry.outFeatures
        var permuted = [UInt8](repeating: 0, count: totalValues)
        for w in 0 ..< expectedWords {
            let word = packed[w]
            let base = w * packFactor
            for b in 0 ..< packFactor {
                let value = UInt8((word >> (UInt32(b) * bitWidth)) & mask)
                permuted[base + interleave[b]] = value
            }
        }
        var output = [UInt8](repeating: 0, count: totalValues)
        for chunk in stride(from: 0, to: totalValues, by: scalePerm.count) {
            for offset in 0 ..< scalePerm.count {
                output[chunk + scalePerm[offset]] = permuted[chunk + offset]
            }
        }
        return output
    }

    public static func validateRowIndices(
        _ indices: [Int32],
        expectedCount: Int,
        upperBound: Int,
        label: String,
        requireBijection: Bool = false
    ) throws(BasaltError) -> [Int] {
        guard indices.count == expectedCount else {
            throw .modelConfigurationInvalid(path: label, reason: "expected \(expectedCount) indices, got \(indices.count)")
        }
        var result = [Int]()
        result.reserveCapacity(expectedCount)
        var seen = requireBijection ? [Bool](repeating: false, count: upperBound) : []
        for raw in indices {
            let value = Int(raw)
            guard value >= 0, value < upperBound else {
                throw .modelConfigurationInvalid(path: label, reason: "index \(value) out of bounds [0, \(upperBound))")
            }
            if requireBijection {
                guard !seen[value] else {
                    throw .modelConfigurationInvalid(path: label, reason: "duplicate permutation index \(value)")
                }
                seen[value] = true
            }
            result.append(value)
        }
        return result
    }

    public static func dequantizeToOutputMajor(
        qweight: [UInt32],
        scales: [Float],
        qzeros: [UInt32]?,
        indices: MarlinIndexArrays = .none,
        geometry: MarlinGeometry,
        path: String = "marlin"
    ) throws(BasaltError) -> [Float] {
        let logicalQ = try unshuffleWeights(packed: qweight, geometry: geometry, path: path)
        let logicalS = try unshuffleScales(packed: scales, geometry: geometry, path: path)
        let logicalZP: [UInt8]
        if let qzeros {
            logicalZP = try unshuffleZeroPoints(packed: qzeros, geometry: geometry, path: path)
        } else {
            logicalZP = [UInt8](repeating: geometry.bits.symmetricZeroPoint, count: geometry.numGroups * geometry.outFeatures)
        }
        var perm: [Int]?
        if let rawPerm = indices.perm {
            perm = try validateRowIndices(
                rawPerm,
                expectedCount: geometry.inFeatures,
                upperBound: geometry.inFeatures,
                label: "\(path).perm",
                requireBijection: true
            )
        }
        var gIdx: [Int]?
        if let rawGIdx = indices.gIdx {
            gIdx = try validateRowIndices(
                rawGIdx,
                expectedCount: geometry.inFeatures,
                upperBound: geometry.numGroups,
                label: "\(path).g_idx"
            )
        }
        let k = geometry.inFeatures
        let n = geometry.outFeatures
        var output = [Float](repeating: 0, count: n * k)
        for row in 0 ..< k {
            let origRow = perm?[row] ?? row
            let group = gIdx?[origRow] ?? (row / geometry.effectiveGroupSize)
            let qBase = row * n
            let gsBase = group * n
            for col in 0 ..< n {
                let q = Float(logicalQ[qBase + col])
                let zp = Float(logicalZP[gsBase + col])
                output[col * k + origRow] = (q - zp) * logicalS[gsBase + col]
            }
        }
        return output
    }
}

extension MarlinUnshuffleCore {
    private struct ScatterParams {
        let perm: [Int]
        let packFactor: Int
        let bitWidth: UInt32
        let mask: UInt32
        let outFeatures: Int
    }

    private static func scatterPackedWord(
        _ word: UInt32,
        wordIndex: Int,
        tileOrigin: (kt: Int, nt: Int),
        params: ScatterParams,
        output: inout [UInt8]
    ) {
        let basePerm = wordIndex * params.packFactor
        let rowOffset = tileOrigin.kt * tileK
        let colOffset = tileOrigin.nt * tileN
        for b in 0 ..< params.packFactor {
            let value = UInt8((word >> (UInt32(b) * params.bitWidth)) & params.mask)
            let p = params.perm[basePerm + b]
            let subtile = p >> 8
            let inSub = p & 0xFF
            let row = rowOffset + (inSub >> 4)
            let col = colOffset + (subtile << 4) + (inSub & 0x0F)
            output[row * params.outFeatures + col] = value
        }
    }

    private static func applyInterleave(_ values: [Int], pattern: [Int]) -> [Int] {
        let width = pattern.count
        var result = [Int](repeating: 0, count: values.count)
        for chunk in stride(from: 0, to: values.count, by: width) {
            for offset in 0 ..< width {
                result[chunk + offset] = values[chunk + pattern[offset]]
            }
        }
        return result
    }
}
