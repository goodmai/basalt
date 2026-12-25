import Foundation

public enum BitsAndBytesQuantType: String, Sendable, Codable, Equatable, CaseIterable {
    case nf4
    case fp4

    public static let nf4LUT: [Float] = [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ]

    public static let fp4LUT: [Float] = [
        0.0,
        0.005208333333333333,
        0.6666666666666666,
        1.0,
        0.3333333333333333,
        0.5,
        0.16666666666666666,
        0.25,
        -0.0,
        -0.005208333333333333,
        -0.6666666666666666,
        -1.0,
        -0.3333333333333333,
        -0.5,
        -0.16666666666666666,
        -0.25,
    ]

    public var lut: [Float] {
        switch self {
        case .nf4: Self.nf4LUT
        case .fp4: Self.fp4LUT
        }
    }
}

public enum BitsAndBytesMode: String, Sendable, Codable, Equatable {
    case fourBit = "4bit"
    case int8 = "int8"
}

public struct BitsAndBytesBlockLayout: Sendable, Codable, Equatable {
    public let blockSize: Int
    public let nestedBlockSize: Int

    public init(blockSize: Int = 64, nestedBlockSize: Int = 256) {
        self.blockSize = blockSize
        self.nestedBlockSize = nestedBlockSize
    }
}

public struct BitsAndBytesConfig: Sendable, Codable, Equatable {
    public let mode: BitsAndBytesMode
    public let quantType: BitsAndBytesQuantType
    public let useDoubleQuant: Bool
    public let blockLayout: BitsAndBytesBlockLayout
    public let llmInt8Threshold: Double
    public let ignoredModules: [String]

    public var blockSize: Int { blockLayout.blockSize }
    public var nestedBlockSize: Int { blockLayout.nestedBlockSize }

    public init(
        mode: BitsAndBytesMode = .fourBit,
        quantType: BitsAndBytesQuantType = .nf4,
        useDoubleQuant: Bool = false,
        blockLayout: BitsAndBytesBlockLayout = BitsAndBytesBlockLayout(),
        llmInt8Threshold: Double = 6.0,
        ignoredModules: [String] = []
    ) {
        self.mode = mode
        self.quantType = quantType
        self.useDoubleQuant = useDoubleQuant
        self.blockLayout = blockLayout
        self.llmInt8Threshold = llmInt8Threshold
        self.ignoredModules = ignoredModules
    }

    public var detectedFormatLabel: String {
        switch mode {
        case .int8:
            "hf:bnb:int8"
        case .fourBit:
            useDoubleQuant ? "hf:bnb:\(quantType.rawValue):dq" : "hf:bnb:\(quantType.rawValue)"
        }
    }

    public var effectiveBPW: Double {
        switch mode {
        case .int8:
            return 8.0
        case .fourBit:
            let bs = Double(max(1, blockSize))
            if useDoubleQuant {
                let nbs = Double(max(1, nestedBlockSize))
                return 4.0 + 8.0 / bs + 32.0 / (bs * nbs)
            }
            return 4.0 + 32.0 / bs
        }
    }

    public func isIgnored(_ stem: String) -> Bool {
        HFExternalQuantMatch.matchesAny(ignoredModules, stem: stem)
    }
}

public struct BitsAndBytesQuantState: Sendable, Codable, Equatable {
    public let quantType: BitsAndBytesQuantType
    public let shape: [Int]
    public let blockSize: Int
    public let nestedBlockSize: Int
    public let nestedOffset: Float?
    public let dtypeName: String?

    public init(
        quantType: BitsAndBytesQuantType,
        shape: [Int],
        blockSize: Int = 64,
        nestedBlockSize: Int = 256,
        nestedOffset: Float? = nil,
        dtypeName: String? = nil
    ) {
        self.quantType = quantType
        self.shape = shape
        self.blockSize = blockSize
        self.nestedBlockSize = nestedBlockSize
        self.nestedOffset = nestedOffset
        self.dtypeName = dtypeName
    }

    public static func parse(bytes: [UInt8], path: String = "quant_state") throws(BasaltError) -> BitsAndBytesQuantState {
        guard !bytes.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "empty bitsandbytes quant_state payload")
        }
        return try parse(jsonData: Data(bytes), path: path)
    }

    public static func parse(jsonData: Data, path: String = "quant_state") throws(BasaltError) -> BitsAndBytesQuantState {
        guard let json = (try? JSONSerialization.jsonObject(with: jsonData)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "bitsandbytes quant_state is not valid UTF-8 JSON")
        }
        let rawType = ((json["quant_type"] as? String) ?? "nf4").trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let quantType = BitsAndBytesQuantType(rawValue: rawType) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported bitsandbytes quant_type '\(rawType)'")
        }
        let shape = try parseShape(json["shape"], path: path)
        _ = try BitsAndBytesDecoder.checkedElementCount(shape: shape, path: path)
        let blockSize = parseInt(json["blocksize"]) ?? 64
        guard blockSize > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "bitsandbytes blocksize must be positive, got \(blockSize)")
        }
        let nestedBlockSize = parseInt(json["nested_blocksize"]) ?? 256
        guard nestedBlockSize > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "bitsandbytes nested_blocksize must be positive, got \(nestedBlockSize)")
        }
        let nestedOffset = try parseFiniteOptionalFloat(json["nested_offset"], field: "nested_offset", path: path)
        return BitsAndBytesQuantState(
            quantType: quantType,
            shape: shape,
            blockSize: blockSize,
            nestedBlockSize: nestedBlockSize,
            nestedOffset: nestedOffset,
            dtypeName: json["dtype"] as? String
        )
    }

    private static func parseShape(_ raw: Any?, path: String) throws(BasaltError) -> [Int] {
        guard let list = raw as? [Any], !list.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "bitsandbytes quant_state missing non-empty shape")
        }
        var dims: [Int] = []
        dims.reserveCapacity(list.count)
        for item in list {
            guard let dim = parseInt(item), dim > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "bitsandbytes quant_state shape contains non-positive or invalid dimension")
            }
            dims.append(dim)
        }
        return dims
    }

    private static func parseFiniteOptionalFloat(_ raw: Any?, field: String, path: String) throws(BasaltError) -> Float? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard let number = raw as? NSNumber else {
            throw .modelConfigurationInvalid(path: path, reason: "bitsandbytes \(field) must be numeric")
        }
        let value = number.floatValue
        guard value.isFinite else {
            throw .modelConfigurationInvalid(path: path, reason: "bitsandbytes \(field) must be finite")
        }
        return value
    }

    private static func parseInt(_ raw: Any?) -> Int? {
        if let v = raw as? Int { return v }
        if let v = raw as? NSNumber {
            let d = v.doubleValue
            guard d.isFinite, d.rounded() == d, let exact = Int(exactly: d) else { return nil }
            return exact
        }
        return nil
    }
}

public struct BitsAndBytesNestedAbsmax: Sendable, Equatable {
    public let quantized: [UInt8]
    public let nestedAbsmax: [Float]
    public let nestedOffset: Float
    public let nestedBlockSize: Int
    public let nestedQuantMap: [Float]?

    public init(
        quantized: [UInt8],
        nestedAbsmax: [Float],
        nestedOffset: Float,
        nestedBlockSize: Int = 256,
        nestedQuantMap: [Float]? = nil
    ) {
        self.quantized = quantized
        self.nestedAbsmax = nestedAbsmax
        self.nestedOffset = nestedOffset
        self.nestedBlockSize = nestedBlockSize
        self.nestedQuantMap = nestedQuantMap
    }
}

public enum BitsAndBytesParser {
    public static func parse(configData: Data, path: String = "config.json") throws(BasaltError) -> BitsAndBytesConfig? {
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
    ) throws(BasaltError) -> BitsAndBytesConfig? {
        let method = ((quant["quant_method"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        guard method == "bitsandbytes" else { return nil }
        let load4 = parseBool(quant["load_in_4bit"]) ?? false
        let load8 = parseBool(quant["load_in_8bit"]) ?? false
        if load4 && load8 {
            throw .modelConfigurationInvalid(path: path, reason: "bitsandbytes config cannot set both load_in_4bit and load_in_8bit")
        }
        let mode: BitsAndBytesMode = load8 ? .int8 : .fourBit
        let rawType = ((quant["bnb_4bit_quant_type"] as? String) ?? "nf4")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        guard let quantType = BitsAndBytesQuantType(rawValue: rawType) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported bnb_4bit_quant_type '\(rawType)'; expected nf4 or fp4")
        }
        let blockSize = parseInt(quant["blocksize"] ?? quant["bnb_4bit_blocksize"]) ?? 64
        let nestedBlockSize = parseInt(quant["nested_blocksize"]) ?? 256
        guard blockSize > 0, nestedBlockSize > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "bitsandbytes blocksize and nested_blocksize must be positive")
        }
        let threshold = (quant["llm_int8_threshold"] as? NSNumber)?.doubleValue ?? 6.0
        guard threshold.isFinite, threshold >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "bitsandbytes llm_int8_threshold must be finite and non-negative")
        }
        return BitsAndBytesConfig(
            mode: mode,
            quantType: quantType,
            useDoubleQuant: parseBool(quant["bnb_4bit_use_double_quant"]) ?? false,
            blockLayout: BitsAndBytesBlockLayout(blockSize: blockSize, nestedBlockSize: nestedBlockSize),
            llmInt8Threshold: threshold,
            ignoredModules: parseIgnoredModules(quant)
        )
    }

    private static func parseIgnoredModules(_ quant: [String: Any]) -> [String] {
        for key in ["llm_int8_skip_modules", "modules_to_not_convert", "ignore", "ignored_layers", "exclude_modules"] {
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

public enum BitsAndBytesDecoder {
    public static let defaultDynamicInt8Map: [Float] = makeDynamicSignedMap()

    public static func checkedElementCount(shape: [Int], path: String = "weight") throws(BasaltError) -> Int {
        guard !shape.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "shape cannot be empty")
        }
        var total = 1
        for dim in shape {
            guard dim > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "shape dimension must be positive, got \(dim)")
            }
            let (product, overflow) = total.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw .modelConfigurationInvalid(path: path, reason: "shape \(shape) overflows Int")
            }
            total = product
        }
        return total
    }

    public static func unpackNibbles(_ packed: [UInt8], elementCount: Int, path: String = "weight") throws(BasaltError) -> [UInt8] {
        guard elementCount > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "elementCount must be positive")
        }
        let requiredBytes = (elementCount + 1) / 2
        guard packed.count == requiredBytes else {
            throw .modelConfigurationInvalid(path: path, reason: "expected \(requiredBytes) packed bytes for \(elementCount) elements, got \(packed.count)")
        }
        var out = [UInt8](repeating: 0, count: elementCount)
        for index in 0 ..< packed.count {
            let byte = packed[index]
            let evenIndex = index * 2
            out[evenIndex] = (byte >> 4) & 0x0F
            let oddIndex = evenIndex + 1
            if oddIndex < elementCount {
                out[oddIndex] = byte & 0x0F
            }
        }
        return out
    }

    public static func decodeDoubleQuantAbsmax(_ payload: BitsAndBytesNestedAbsmax, path: String = "absmax") throws(BasaltError) -> [Float] {
        let count = payload.quantized.count
        guard count > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "quantized absmax payload is empty")
        }
        guard payload.nestedBlockSize > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "nestedBlockSize must be positive, got \(payload.nestedBlockSize)")
        }
        guard payload.nestedOffset.isFinite else {
            throw .modelConfigurationInvalid(path: path, reason: "nestedOffset must be finite")
        }
        let map = payload.nestedQuantMap ?? defaultDynamicInt8Map
        guard map.count == 256 else {
            throw .modelConfigurationInvalid(path: path, reason: "nested_quant_map must contain 256 entries, got \(map.count)")
        }
        let expectedNested = ceilDiv(count, by: payload.nestedBlockSize)
        guard payload.nestedAbsmax.count == expectedNested else {
            throw .modelConfigurationInvalid(path: path, reason: "expected \(expectedNested) nested_absmax values, got \(payload.nestedAbsmax.count)")
        }
        for scale in payload.nestedAbsmax where !scale.isFinite {
            throw .modelConfigurationInvalid(path: path, reason: "nested_absmax contains non-finite value")
        }
        var out = [Float](repeating: 0, count: count)
        for index in 0 ..< count {
            let value = map[Int(payload.quantized[index])] * payload.nestedAbsmax[index / payload.nestedBlockSize] + payload.nestedOffset
            guard value.isFinite else {
                throw .modelConfigurationInvalid(path: path, reason: "decoded absmax at \(index) is non-finite")
            }
            out[index] = value
        }
        return out
    }

    public static func dequantize4Bit(
        packed: [UInt8],
        absmax: [Float],
        shape: [Int],
        blockSize: Int,
        quantType: BitsAndBytesQuantType,
        quantMap: [Float]? = nil
    ) throws(BasaltError) -> [Float] {
        let elementCount = try checkedElementCount(shape: shape, path: "weight")
        guard blockSize > 0 else {
            throw .modelConfigurationInvalid(path: "weight", reason: "blockSize must be positive, got \(blockSize)")
        }
        let expectedBlocks = ceilDiv(elementCount, by: blockSize)
        guard absmax.count == expectedBlocks else {
            throw .modelConfigurationInvalid(path: "absmax", reason: "expected \(expectedBlocks) absmax values for \(elementCount) elements, got \(absmax.count)")
        }
        for scale in absmax where !scale.isFinite {
            throw .modelConfigurationInvalid(path: "absmax", reason: "absmax contains non-finite value")
        }
        let lut = quantMap ?? quantType.lut
        guard lut.count == 16 else {
            throw .modelConfigurationInvalid(path: "quant_map", reason: "4-bit quant_map must contain 16 entries, got \(lut.count)")
        }
        let codes = try unpackNibbles(packed, elementCount: elementCount, path: "weight")
        var out = [Float](repeating: 0, count: elementCount)
        for index in 0 ..< elementCount {
            let value = lut[Int(codes[index])] * absmax[index / blockSize]
            guard value.isFinite else {
                throw .modelConfigurationInvalid(path: "weight", reason: "dequantized 4-bit weight at \(index) is non-finite")
            }
            out[index] = value
        }
        return out
    }

    public static func dequantizeInt8SCB(
        weight: [Int8],
        scb: [Float],
        outFeatures: Int,
        inFeatures: Int,
        path: String = "weight"
    ) throws(BasaltError) -> [Float] {
        let expected = try checkedElementCount(shape: [outFeatures, inFeatures], path: path)
        guard weight.count == expected else {
            throw .modelConfigurationInvalid(path: path, reason: "expected \(expected) int8 weight elements, got \(weight.count)")
        }
        guard scb.count == outFeatures else {
            throw .modelConfigurationInvalid(path: path, reason: "expected \(outFeatures) SCB row scales, got \(scb.count)")
        }
        var out = [Float](repeating: 0, count: expected)
        for row in 0 ..< outFeatures {
            let rawScale = scb[row]
            guard rawScale.isFinite else {
                throw .modelConfigurationInvalid(path: path, reason: "SCB scale at row \(row) is non-finite")
            }
            let factor = rawScale / 127.0
            let rowStart = row * inFeatures
            for col in 0 ..< inFeatures {
                let value = Float(weight[rowStart + col]) * factor
                guard value.isFinite else {
                    throw .modelConfigurationInvalid(path: path, reason: "dequantized int8 weight at (\(row), \(col)) is non-finite")
                }
                out[rowStart + col] = value
            }
        }
        return out
    }

    private static func makeDynamicSignedMap() -> [Float] {
        var positive: [Float] = []
        positive.reserveCapacity(128)
        for expIndex in 0 ..< 7 {
            let steps = 1 << expIndex
            let scale = powf(10.0, Float(expIndex - 6))
            for step in 0 ..< steps {
                let frac = Float(0.1) + Float(0.9) * (Float(step) / Float(steps))
                positive.append(frac * scale)
            }
        }
        var values: [Float] = []
        values.reserveCapacity(256)
        for value in positive.reversed() {
            values.append(-value)
        }
        values.append(0.0)
        values.append(contentsOf: positive)
        values.append(1.0)
        return values
    }

    private static func ceilDiv(_ count: Int, by divisor: Int) -> Int {
        let (quotient, remainder) = count.quotientAndRemainder(dividingBy: divisor)
        return quotient + (remainder > 0 ? 1 : 0)
    }
}
