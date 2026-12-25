import Foundation

public struct HFBitNetConfig: Sendable, Codable, Equatable {
    public let linearClass: String
    public let weightBits: Int
    public let ignoredModules: [String]

    public init(
        linearClass: String = "autobitlinear",
        weightBits: Int = 2,
        ignoredModules: [String] = []
    ) {
        self.linearClass = linearClass
        self.weightBits = weightBits
        self.ignoredModules = ignoredModules
    }

    public var detectedFormatLabel: String {
        "hf:bitnet"
    }

    public var effectiveBPW: Double {
        Double(weightBits)
    }

    public func isIgnored(_ stem: String) -> Bool {
        HFExternalQuantMatch.matchesAny(ignoredModules, stem: stem)
    }

    public static func parse(configData: Data, path: String = "config.json") throws(BasaltError) -> HFBitNetConfig? {
        guard let quant = try HFQuantConfigJSON.extract(configData: configData, path: path) else {
            return nil
        }
        return try parse(quantizationConfig: quant, path: path)
    }

    public static func parse(quantizationConfig quant: [String: Any], path: String = "config.json") throws(BasaltError) -> HFBitNetConfig? {
        guard HFQuantConfigJSON.method(quant) == "bitnet" else {
            return nil
        }
        let bits = HFQuantConfigJSON.int(quant["weight_bits"] ?? quant["bits"]) ?? 2
        guard bits == 2 else {
            throw .modelConfigurationInvalid(path: path, reason: "bitnet weight_bits=\(bits) is unsupported; expected 2")
        }
        let linearClass = (quant["linear_class"] as? String)?.lowercased() ?? "autobitlinear"
        return HFBitNetConfig(
            linearClass: linearClass,
            weightBits: bits,
            ignoredModules: HFQuantConfigJSON.ignoredModules(quant)
        )
    }
}

public enum BitNetPackingCore {
    public static let valuesPerByte = 4

    public static func pack(ternary: [Int8], rows: Int, cols: Int) throws(BasaltError) -> [UInt8] {
        guard rows > 0, cols > 0, rows.isMultiple(of: valuesPerByte) else {
            throw .modelConfigurationInvalid(path: "hf:bitnet", reason: "BitNet rows \(rows) must be positive and divisible by 4; cols \(cols) must be positive")
        }
        guard ternary.count == rows * cols else {
            throw .modelConfigurationInvalid(path: "hf:bitnet", reason: "BitNet weight count \(ternary.count) does not match [\(rows), \(cols)]")
        }
        let packedRows = rows / valuesPerByte
        var out = [UInt8](repeating: 0, count: packedRows * cols)
        for r in 0 ..< packedRows {
            for c in 0 ..< cols {
                var byte: UInt8 = 0
                for lane in 0 ..< valuesPerByte {
                    let v = ternary[(lane * packedRows + r) * cols + c]
                    guard v == -1 || v == 0 || v == 1 else {
                        throw .modelConfigurationInvalid(path: "hf:bitnet", reason: "BitNet ternary value \(v) out of {-1, 0, +1}")
                    }
                    byte |= UInt8(bitPattern: v + 1) << (2 * lane)
                }
                out[r * cols + c] = byte
            }
        }
        return out
    }

    public static func unpack(packed: [UInt8], packedRows: Int, cols: Int) throws(BasaltError) -> [Int8] {
        guard packedRows > 0, cols > 0, packed.count == packedRows * cols else {
            throw .modelConfigurationInvalid(path: "hf:bitnet", reason: "BitNet packed shape [\(packedRows), \(cols)] does not match byte count \(packed.count)")
        }
        let outRows = packedRows * valuesPerByte
        var out = [Int8](repeating: 0, count: outRows * cols)
        for r in 0 ..< packedRows {
            for c in 0 ..< cols {
                let byte = packed[r * cols + c]
                for lane in 0 ..< valuesPerByte {
                    let code = (byte >> (2 * lane)) & 0x03
                    guard code <= 2 else {
                        throw .modelConfigurationInvalid(path: "hf:bitnet", reason: "invalid BitNet 2-bit ternary code 3 at packed (\(r), \(c)) lane \(lane)")
                    }
                    out[(lane * packedRows + r) * cols + c] = Int8(code) - 1
                }
            }
        }
        return out
    }

    public static func dequantize(
        packed: [UInt8],
        packedRows: Int,
        cols: Int,
        weightScale: [Float]
    ) throws(BasaltError) -> [Float] {
        let trits = try unpack(packed: packed, packedRows: packedRows, cols: cols)
        let outRows = packedRows * valuesPerByte
        guard !weightScale.isEmpty else {
            throw .modelConfigurationInvalid(path: "hf:bitnet", reason: "BitNet weight_scale is empty")
        }
        for s in weightScale {
            guard s.isFinite else {
                throw .modelConfigurationInvalid(path: "hf:bitnet", reason: "BitNet weight_scale contains non-finite value")
            }
        }
        var out = [Float](repeating: 0, count: trits.count)
        if weightScale.count == 1 {
            let s = weightScale[0]
            for i in 0 ..< trits.count { out[i] = Float(trits[i]) * s }
            return out
        }
        if weightScale.count == outRows {
            for r in 0 ..< outRows {
                let s = weightScale[r]
                let base = r * cols
                for c in 0 ..< cols { out[base + c] = Float(trits[base + c]) * s }
            }
            return out
        }
        if weightScale.count == cols {
            for r in 0 ..< outRows {
                let base = r * cols
                for c in 0 ..< cols { out[base + c] = Float(trits[base + c]) * weightScale[c] }
            }
            return out
        }
        throw .modelConfigurationInvalid(path: "hf:bitnet", reason: "BitNet weight_scale count \(weightScale.count) incompatible with [\(outRows), \(cols)]")
    }
}

public struct HFHQQConfig: Sendable, Codable, Equatable {
    public let bits: Int
    public let groupSize: Int
    public let axis: Int
    public let inverseScale: Bool
    public let ignoredModules: [String]

    public init(
        bits: Int,
        groupSize: Int = 64,
        axis: Int = 1,
        inverseScale: Bool = true,
        ignoredModules: [String] = []
    ) {
        self.bits = bits
        self.groupSize = groupSize
        self.axis = axis
        self.inverseScale = inverseScale
        self.ignoredModules = ignoredModules
    }

    public var detectedFormatLabel: String {
        "hf:hqq:\(bits):\(groupSize)"
    }

    public var effectiveBPW: Double {
        let g = groupSize > 0 ? groupSize : 64
        return Double(bits) + 32.0 / Double(g)
    }

    public func isIgnored(_ stem: String) -> Bool {
        HFExternalQuantMatch.matchesAny(ignoredModules, stem: stem)
    }

    public static func parse(configData: Data, path: String = "config.json") throws(BasaltError) -> HFHQQConfig? {
        guard let quant = try HFQuantConfigJSON.extract(configData: configData, path: path) else {
            return nil
        }
        return try parse(quantizationConfig: quant, path: path)
    }

    public static func parse(quantizationConfig quant: [String: Any], path: String = "config.json") throws(BasaltError) -> HFHQQConfig? {
        guard HFQuantConfigJSON.method(quant) == "hqq" else {
            return nil
        }
        let nested = (quant["quant_config"] as? [String: Any])?["weight_quant_params"] as? [String: Any]
        let source = nested ?? quant
        let bits = HFQuantConfigJSON.int(source["nbits"] ?? source["bits"] ?? quant["nbits"] ?? quant["bits"]) ?? 4
        guard HQQBitPackCore.supportedBits.contains(bits) else {
            throw .modelConfigurationInvalid(path: path, reason: "HQQ bits=\(bits) is unsupported; expected one of 1, 2, 3, 4, 8")
        }
        let groupSize = HFQuantConfigJSON.int(source["group_size"] ?? quant["group_size"]) ?? -1
        let axis = HFQuantConfigJSON.int(source["axis"] ?? quant["axis"]) ?? 1
        guard axis == 0 || axis == 1 else {
            throw .modelConfigurationInvalid(path: path, reason: "HQQ axis=\(axis) must be 0 or 1")
        }
        let inverseScale = HFQuantConfigJSON.bool(source["inverse_scale"] ?? quant["inverse_scale"]) ?? true
        return HFHQQConfig(
            bits: bits,
            groupSize: groupSize,
            axis: axis,
            inverseScale: inverseScale,
            ignoredModules: HFQuantConfigJSON.ignoredModules(quant)
        )
    }
}

public enum HQQBitPackCore {
    public static let supportedBits: [Int] = [1, 2, 3, 4, 8]

    public static func valuesPerContainer(bits: Int) throws(BasaltError) -> Int {
        switch bits {
        case 1: 8
        case 2: 4
        case 3: 10
        case 4: 2
        case 8: 1
        default:
            throw .modelConfigurationInvalid(path: "hf:hqq", reason: "unsupported HQQ bit width \(bits)")
        }
    }

    public static func packedCount(elementCount: Int, bits: Int) throws(BasaltError) -> Int {
        let per = try valuesPerContainer(bits: bits)
        guard elementCount >= 0 else {
            throw .modelConfigurationInvalid(path: "hf:hqq", reason: "negative element count \(elementCount)")
        }
        return (elementCount + per - 1) / per
    }

    public static func packUInt8(codes: [UInt8], bits: Int) throws(BasaltError) -> [UInt8] {
        guard bits == 1 || bits == 2 || bits == 4 || bits == 8 else {
            throw .modelConfigurationInvalid(path: "hf:hqq", reason: "packUInt8 supports 1/2/4/8-bit HQQ weights, got \(bits)")
        }
        let maxCode = UInt8((1 << bits) - 1)
        for code in codes where code > maxCode {
            throw .modelConfigurationInvalid(path: "hf:hqq", reason: "HQQ \(bits)-bit code \(code) exceeds max \(maxCode)")
        }
        if bits == 8 { return codes }
        let per = 8 / bits
        let step = (codes.count + per - 1) / per
        var out = [UInt8](repeating: 0, count: step)
        for r in 0 ..< step {
            var byte: UInt8 = 0
            for lane in 0 ..< per {
                let idx = lane * step + r
                if idx < codes.count {
                    byte |= (codes[idx] & maxCode) << (8 - bits * (lane + 1))
                }
            }
            out[r] = byte
        }
        return out
    }

    public static func unpackUInt8(packed: [UInt8], bits: Int, count: Int) throws(BasaltError) -> [UInt8] {
        guard bits == 1 || bits == 2 || bits == 4 || bits == 8 else {
            throw .modelConfigurationInvalid(path: "hf:hqq", reason: "unpackUInt8 supports 1/2/4/8-bit HQQ weights, got \(bits)")
        }
        let expected = try packedCount(elementCount: count, bits: bits)
        guard packed.count == expected else {
            throw .modelConfigurationInvalid(path: "hf:hqq", reason: "HQQ packed byte count \(packed.count) does not match expected \(expected) for \(count) \(bits)-bit elements")
        }
        if bits == 8 { return packed }
        let per = 8 / bits
        let mask = UInt8((1 << bits) - 1)
        var out = [UInt8](repeating: 0, count: count)
        for r in 0 ..< expected {
            let byte = packed[r]
            for lane in 0 ..< per {
                let idx = lane * expected + r
                if idx < count {
                    out[idx] = (byte >> (8 - bits * (lane + 1))) & mask
                }
            }
        }
        return out
    }

    public static func pack3BitUInt32(codes: [UInt8]) throws(BasaltError) -> [UInt32] {
        for code in codes where code > 7 {
            throw .modelConfigurationInvalid(path: "hf:hqq", reason: "HQQ 3-bit code \(code) exceeds max 7")
        }
        let step = (codes.count + 9) / 10
        var out = [UInt32](repeating: 0, count: step)
        for r in 0 ..< step {
            var word: UInt32 = 0
            for lane in 0 ..< 10 {
                let idx = lane * step + r
                if idx < codes.count {
                    word |= UInt32(codes[idx] & 0x07) << (27 - 3 * lane)
                }
            }
            out[r] = word
        }
        return out
    }

    public static func unpack3BitUInt32(packed: [UInt32], count: Int) throws(BasaltError) -> [UInt8] {
        let expected = try packedCount(elementCount: count, bits: 3)
        guard packed.count == expected else {
            throw .modelConfigurationInvalid(path: "hf:hqq", reason: "HQQ 3-bit packed word count \(packed.count) does not match expected \(expected) for \(count) elements")
        }
        var out = [UInt8](repeating: 0, count: count)
        for r in 0 ..< expected {
            let word = packed[r]
            for lane in 0 ..< 10 {
                let idx = lane * expected + r
                if idx < count {
                    out[idx] = UInt8((word >> (27 - 3 * lane)) & 0x07)
                }
            }
        }
        return out
    }

    public static func dequantize(
        codes: [UInt8],
        scale: [Float],
        zero: [Float],
        config: HFHQQConfig,
        rows: Int,
        cols: Int
    ) throws(BasaltError) -> [Float] {
        guard rows > 0, cols > 0, codes.count == rows * cols else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "HQQ codes count \(codes.count) does not match [\(rows), \(cols)]")
        }
        guard !scale.isEmpty, scale.count == zero.count else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "HQQ scale count \(scale.count) does not match zero count \(zero.count)")
        }
        if config.axis == 0 {
            return try dequantizeAxis0(codes: codes, scale: scale, zero: zero, config: config, rows: rows, cols: cols)
        }
        return try dequantizeAxis1(codes: codes, scale: scale, zero: zero, config: config, rows: rows, cols: cols)
    }

    private static func dequantizeAxis1(
        codes: [UInt8], scale: [Float], zero: [Float], config: HFHQQConfig, rows: Int, cols: Int
    ) throws(BasaltError) -> [Float] {
        let groupSize = config.groupSize > 0 ? config.groupSize : cols
        guard codes.count.isMultiple(of: groupSize), scale.count == codes.count / groupSize else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "HQQ axis=1 group_size \(groupSize) incompatible with \(codes.count) elements and \(scale.count) scales")
        }
        var out = [Float](repeating: 0, count: codes.count)
        for i in 0 ..< codes.count {
            let g = i / groupSize
            out[i] = try applyScaleZero(code: codes[i], scale: scale[g], zero: zero[g], inverseScale: config.inverseScale)
        }
        return out
    }

    private static func dequantizeAxis0(
        codes: [UInt8], scale: [Float], zero: [Float], config: HFHQQConfig, rows: Int, cols: Int
    ) throws(BasaltError) -> [Float] {
        let groupSize = config.groupSize > 0 ? config.groupSize : rows
        guard rows.isMultiple(of: groupSize), scale.count == (rows / groupSize) * cols else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "HQQ axis=0 group_size \(groupSize) incompatible with [\(rows), \(cols)] and \(scale.count) scales")
        }
        var out = [Float](repeating: 0, count: codes.count)
        for r in 0 ..< rows {
            let gRow = (r / groupSize) * cols
            let base = r * cols
            for c in 0 ..< cols {
                out[base + c] = try applyScaleZero(code: codes[base + c], scale: scale[gRow + c], zero: zero[gRow + c], inverseScale: config.inverseScale)
            }
        }
        return out
    }

    private static func applyScaleZero(code: UInt8, scale: Float, zero: Float, inverseScale: Bool) throws(BasaltError) -> Float {
        guard scale.isFinite, zero.isFinite else {
            throw .modelConfigurationInvalid(path: "hf:hqq", reason: "HQQ scale or zero is non-finite")
        }
        if inverseScale {
            guard scale != 0 else {
                throw .modelConfigurationInvalid(path: "hf:hqq", reason: "HQQ inverse scale cannot be zero")
            }
            return (Float(code) - zero) / scale
        }
        return (Float(code) - zero) * scale
    }
}

public struct HQQProximalOptions: Sendable, Codable, Equatable {
    public let bits: Int
    public let lpNorm: Float
    public let beta: Float
    public let kappa: Float
    public let iterations: Int

    public init(
        bits: Int = 4,
        lpNorm: Float = 0.7,
        beta: Float = 1.0,
        kappa: Float = 1.01,
        iterations: Int = 20
    ) {
        self.bits = bits
        self.lpNorm = lpNorm
        self.beta = beta
        self.kappa = kappa
        self.iterations = iterations
    }
}

public struct HQQQuantizedGroup: Sendable, Equatable {
    public let codes: [UInt8]
    public let scale: Float
    public let zero: Float
    public let lpError: Float
}

public enum HQQProximalSolver {
    public static func quantizeRTN(weights: [Float], bits: Int, lpNorm: Float = 0.7) throws(BasaltError) -> HQQQuantizedGroup {
        try validateInputs(weights: weights, bits: bits, lpNorm: lpNorm, beta: 1.0, kappa: 1.0)
        let (scale, zero) = minMaxParameters(weights: weights, bits: bits)
        return buildGroup(weights: weights, bits: bits, scale: scale, zero: zero, lpNorm: lpNorm)
    }

    public static func optimizeGroup(weights: [Float], options: HQQProximalOptions = HQQProximalOptions()) throws(BasaltError) -> HQQQuantizedGroup {
        try validateInputs(weights: weights, bits: options.bits, lpNorm: options.lpNorm, beta: options.beta, kappa: options.kappa)
        let (s0, z0) = minMaxParameters(weights: weights, bits: options.bits)
        var best = buildGroup(weights: weights, bits: options.bits, scale: s0, zero: z0, lpNorm: options.lpNorm)
        if best.lpError == 0 || options.iterations <= 0 {
            return best
        }
        var scale = s0
        var zero = z0
        var beta = options.beta
        for _ in 0 ..< options.iterations {
            let next = step(weights: weights, scale: scale, zero: zero, beta: beta, options: options)
            scale = next.0
            zero = next.1
            let candidate = buildGroup(weights: weights, bits: options.bits, scale: scale, zero: zero, lpNorm: options.lpNorm)
            if candidate.lpError < best.lpError {
                best = candidate
            }
            beta *= options.kappa
        }
        return best
    }

    public static func lpError(original: [Float], reconstructed: [Float], lpNorm: Float) -> Float {
        var total: Double = 0
        for i in 0 ..< original.count {
            let diff = abs(Double(original[i] - reconstructed[i]))
            if diff > 0 {
                total += pow(diff, Double(lpNorm))
            }
        }
        return Float(total)
    }

    public static func shrinkLp(_ value: Float, beta: Float, lpNorm: Float) -> Float {
        let magnitude = abs(value)
        guard magnitude > 1e-12 else { return 0 }
        let threshold = lpNorm == 1.0 ? (1.0 / beta) : (1.0 / beta) * pow(magnitude, lpNorm - 1.0)
        let shrunk = magnitude - threshold
        guard shrunk > 0 else { return 0 }
        return value > 0 ? shrunk : -shrunk
    }

    private static func step(
        weights: [Float], scale: Float, zero: Float, beta: Float, options: HQQProximalOptions
    ) -> (Float, Float) {
        let maxCode = Float((1 << options.bits) - 1)
        let count = weights.count
        var q = [Float](repeating: 0, count: count)
        var target = [Float](repeating: 0, count: count)
        var zeroSum: Double = 0
        for i in 0 ..< count {
            let wi = weights[i]
            let qi = min(max((wi * scale + zero).rounded(), 0), maxCode)
            let wr = (qi - zero) / scale
            let we = wi - shrinkLp(wi - wr, beta: beta, lpNorm: options.lpNorm)
            q[i] = qi
            target[i] = we
            zeroSum += Double(qi - we * scale)
        }
        let nextZero = Float(zeroSum / Double(count))
        var num: Double = 0
        var den: Double = 0
        for i in 0 ..< count {
            let u = Double(q[i] - nextZero)
            num += u * u
            den += u * Double(target[i])
        }
        var nextScale = scale
        if num > 1e-12 && den > 1e-12 {
            let candidate = Float(num / den)
            if candidate.isFinite && candidate > 1e-6 {
                nextScale = candidate
            }
        }
        return (nextScale, nextZero)
    }

    private static func minMaxParameters(weights: [Float], bits: Int) -> (Float, Float) {
        var wMin = weights[0]
        var wMax = weights[0]
        for w in weights {
            if w < wMin { wMin = w }
            if w > wMax { wMax = w }
        }
        let span = wMax - wMin
        if span <= 1e-12 {
            return (1.0, -wMin)
        }
        let maxCode = Float((1 << bits) - 1)
        let scale = maxCode / span
        return (scale, -wMin * scale)
    }

    private static func buildGroup(
        weights: [Float], bits: Int, scale: Float, zero: Float, lpNorm: Float
    ) -> HQQQuantizedGroup {
        let maxCode = Float((1 << bits) - 1)
        var codes = [UInt8](repeating: 0, count: weights.count)
        var err: Double = 0
        for i in 0 ..< weights.count {
            let qi = min(max((weights[i] * scale + zero).rounded(), 0), maxCode)
            codes[i] = UInt8(qi)
            let diff = abs(Double(weights[i] - (qi - zero) / scale))
            if diff > 0 {
                err += pow(diff, Double(lpNorm))
            }
        }
        return HQQQuantizedGroup(codes: codes, scale: scale, zero: zero, lpError: Float(err))
    }

    private static func validateInputs(
        weights: [Float], bits: Int, lpNorm: Float, beta: Float, kappa: Float
    ) throws(BasaltError) {
        guard !weights.isEmpty else {
            throw .modelConfigurationInvalid(path: "hqq-solver", reason: "weight group cannot be empty")
        }
        guard HQQBitPackCore.supportedBits.contains(bits) else {
            throw .modelConfigurationInvalid(path: "hqq-solver", reason: "unsupported HQQ bits \(bits)")
        }
        guard lpNorm > 0 && lpNorm <= 2 && beta > 0 && kappa >= 1 else {
            throw .modelConfigurationInvalid(path: "hqq-solver", reason: "invalid HQQ proximal hyperparameters")
        }
        for w in weights where !w.isFinite {
            throw .modelConfigurationInvalid(path: "hqq-solver", reason: "weight group contains non-finite value")
        }
    }
}

enum HFQuantConfigJSON {
    static func extract(configData: Data, path: String) throws(BasaltError) -> [String: Any]? {
        guard let json = (try? JSONSerialization.jsonObject(with: configData)) as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid JSON in config.json")
        }
        let textCfg = json["text_config"] as? [String: Any]
        return (json["quantization_config"] as? [String: Any])
            ?? (json["quantization"] as? [String: Any])
            ?? (textCfg?["quantization_config"] as? [String: Any])
    }

    static func method(_ quant: [String: Any]) -> String {
        ((quant["quant_method"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
    }

    static func ignoredModules(_ quant: [String: Any]) -> [String] {
        for key in ["modules_to_not_convert", "ignore", "ignored_layers", "exclude_modules"] {
            if let list = quant[key] as? [String] { return list }
        }
        return []
    }

    static func int(_ raw: Any?) -> Int? {
        if let v = raw as? Int { return v }
        if let v = raw as? NSNumber { return v.intValue }
        return nil
    }

    static func bool(_ raw: Any?) -> Bool? {
        if let v = raw as? Bool { return v }
        if let v = raw as? NSNumber { return v.boolValue }
        return nil
    }
}
