import Foundation

public enum OptimumQuantoWeightType: String, Sendable, Codable, Equatable, CaseIterable {
    case qint4 = "int4"
    case qint8 = "int8"
    case qfloat8E4M3FN = "float8"
    case qfloat8E5M2 = "float8_e5m2"

    public var bits: Int {
        switch self {
        case .qint4: 4
        case .qint8, .qfloat8E4M3FN, .qfloat8E5M2: 8
        }
    }

    public var isFloatingPoint: Bool {
        switch self {
        case .qint4, .qint8: false
        case .qfloat8E4M3FN, .qfloat8E5M2: true
        }
    }

    public static func parse(_ raw: String) -> OptimumQuantoWeightType? {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "int4", "qint4":
            return .qint4
        case "int8", "qint8":
            return .qint8
        case "float8", "qfloat8", "float8_e4m3fn", "qfloat8_e4m3fn", "e4m3fn", "e4m3":
            return .qfloat8E4M3FN
        case "float8_e5m2", "qfloat8_e5m2", "e5m2":
            return .qfloat8E5M2
        default:
            return nil
        }
    }
}

public struct OptimumQuantoConfig: Sendable, Codable, Equatable {
    public let weights: OptimumQuantoWeightType
    public let activations: String?
    public let axis: Int
    public let groupSize: Int?
    public let modulesToNotConvert: [String]

    public init(
        weights: OptimumQuantoWeightType,
        activations: String? = nil,
        axis: Int = 0,
        groupSize: Int? = nil,
        modulesToNotConvert: [String] = []
    ) {
        self.weights = weights
        self.activations = activations
        self.axis = axis
        self.groupSize = groupSize
        self.modulesToNotConvert = modulesToNotConvert
    }

    public var detectedFormatLabel: String {
        if let groupSize {
            return "hf:quanto:\(weights.rawValue):g\(groupSize)"
        }
        return "hf:quanto:\(weights.rawValue)"
    }

    public var effectiveBPW: Double {
        switch weights {
        case .qint4:
            if let groupSize, groupSize > 0 {
                return 4.0 + 32.0 / Double(groupSize)
            }
            return 4.0
        case .qint8, .qfloat8E4M3FN, .qfloat8E5M2:
            return 8.0
        }
    }

    public func isIgnored(_ stem: String) -> Bool {
        HFExternalQuantMatch.matchesAny(modulesToNotConvert, stem: stem)
    }
}

public struct OptimumQuantoFloatParam: Sendable, Equatable {
    public let values: [Float]
    public let shape: [Int]

    public init(values: [Float], shape: [Int]) {
        self.values = values
        self.shape = shape
    }
}

public struct OptimumQuantoBroadcastPlan: Sendable, Equatable {
    public let weightShape: [Int]
    public let reshapedParamShape: [Int]
    public let groupSplitShape: [Int]?
}

public enum OptimumQuantoFormatParser {
    public static func parse(
        configData: Data,
        path: String = "config.json"
    ) throws(BasaltError) -> OptimumQuantoConfig? {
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
    ) throws(BasaltError) -> OptimumQuantoConfig? {
        let method = ((quant["quant_method"] as? String) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        guard method == "quanto" else { return nil }
        guard let rawWeights = quant["weights"] as? String,
              let weights = OptimumQuantoWeightType.parse(rawWeights) else {
            let found = String(describing: quant["weights"] ?? "nil")
            throw .modelConfigurationInvalid(path: path, reason: "unsupported quanto weights dtype \(found)")
        }
        let axis = try parseAxis(quant["axis"], path: path)
        let groupSize = try parseGroupSize(quant["group_size"], path: path)
        let activations = (quant["activations"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let ignored = parseIgnoredModules(quant)
        return OptimumQuantoConfig(
            weights: weights,
            activations: activations,
            axis: axis,
            groupSize: groupSize,
            modulesToNotConvert: ignored
        )
    }

    private static func parseAxis(_ raw: Any?, path: String) throws(BasaltError) -> Int {
        guard let raw, !(raw is NSNull) else { return 0 }
        guard let axis = parseInt(raw), axis >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "quanto axis must be a non-negative integer")
        }
        return axis
    }

    private static func parseGroupSize(_ raw: Any?, path: String) throws(BasaltError) -> Int? {
        guard let raw, !(raw is NSNull) else { return nil }
        guard let value = parseInt(raw) else {
            throw .modelConfigurationInvalid(path: path, reason: "quanto group_size must be an integer")
        }
        if value == -1 { return nil }
        guard value > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "quanto group_size must be positive or -1, got \(value)")
        }
        return value
    }

    private static func parseIgnoredModules(_ quant: [String: Any]) -> [String] {
        for key in ["modules_to_not_convert", "ignore", "ignored_layers", "exclude_modules"] {
            if let list = quant[key] as? [String] { return list }
        }
        return []
    }

    private static func parseInt(_ raw: Any) -> Int? {
        if let v = raw as? Int { return v }
        if let v = raw as? NSNumber {
            if CFGetTypeID(v) == CFBooleanGetTypeID() { return nil }
            let d = v.doubleValue
            guard d.isFinite, d.rounded() == d,
                  d >= Double(Int.min), d <= Double(Int.max) else {
                return nil
            }
            return v.intValue
        }
        return nil
    }
}

public enum OptimumQuantoFormatCore {
    public static let e4m3fnLUT: [Float] = (0 ..< 256).map { decodeE4M3FN(UInt8($0)) }
    public static let e5m2LUT: [Float] = (0 ..< 256).map { decodeE5M2(UInt8($0)) }

    public static func decodeE4M3FN(_ byte: UInt8) -> Float {
        let sign: Float = (byte & 0x80) != 0 ? -1.0 : 1.0
        let exp = Int((byte >> 3) & 0x0F)
        let mant = Int(byte & 0x07)
        if exp == 15 && mant == 7 { return .nan }
        if exp == 0 { return sign * (Float(mant) / 512.0) }
        return sign * scalbn(1.0 + Float(mant) / 8.0, exp - 7)
    }

    public static func decodeE5M2(_ byte: UInt8) -> Float {
        let sign: Float = (byte & 0x80) != 0 ? -1.0 : 1.0
        let exp = Int((byte >> 2) & 0x1F)
        let mant = Int(byte & 0x03)
        if exp == 31 {
            return mant == 0 ? sign * Float.infinity : .nan
        }
        if exp == 0 { return sign * (Float(mant) / 65536.0) }
        return sign * scalbn(1.0 + Float(mant) / 4.0, exp - 15)
    }

    public static func elementCount(of shape: [Int], label: String = "quanto") throws(BasaltError) -> Int {
        guard !shape.isEmpty else {
            throw .modelConfigurationInvalid(path: label, reason: "shape must not be empty")
        }
        var total = 1
        for dim in shape {
            guard dim > 0 else {
                throw .modelConfigurationInvalid(path: label, reason: "shape dimensions must be positive, got \(shape)")
            }
            let (next, overflow) = total.multipliedReportingOverflow(by: dim)
            guard !overflow else {
                throw .modelConfigurationInvalid(path: label, reason: "shape element count overflow for \(shape)")
            }
            total = next
        }
        return total
    }

    public static func unpackQInt4(
        packed: [UInt8],
        expectedCount: Int? = nil,
        label: String = "qint4"
    ) throws(BasaltError) -> [UInt8] {
        let (capacity, overflow) = packed.count.multipliedReportingOverflow(by: 2)
        guard !overflow else {
            throw .modelConfigurationInvalid(path: label, reason: "packed qint4 byte count overflow")
        }
        let target = expectedCount ?? capacity
        guard target >= 0 else {
            throw .modelConfigurationInvalid(path: label, reason: "expected element count must be non-negative, got \(target)")
        }
        guard target <= capacity, target >= capacity - 1 else {
            throw .modelConfigurationInvalid(path: label, reason: "packed qint4 length \(packed.count) incompatible with \(target) elements")
        }
        var out = [UInt8]()
        out.reserveCapacity(target)
        for byte in packed {
            out.append(byte & 0x0F)
            if out.count < target {
                out.append((byte >> 4) & 0x0F)
            }
        }
        return out
    }

    public static func unpackQInt4(
        packed: [UInt8],
        logicalShape: [Int],
        packAxis: Int? = nil,
        label: String = "qint4"
    ) throws(BasaltError) -> [UInt8] {
        let total = try elementCount(of: logicalShape, label: label)
        let axis = packAxis ?? (logicalShape.count - 1)
        guard axis >= 0, axis < logicalShape.count else {
            throw .modelConfigurationInvalid(path: label, reason: "packAxis \(axis) out of range for shape \(logicalShape)")
        }
        let axisDim = logicalShape[axis]
        let packedAxisDim = (axisDim + 1) / 2
        var packedShape = logicalShape
        packedShape[axis] = packedAxisDim
        let expectedBytes = try elementCount(of: packedShape, label: label)
        guard packed.count == expectedBytes else {
            throw .modelConfigurationInvalid(path: label, reason: "packed qint4 byte count \(packed.count) does not match expected \(expectedBytes) for \(logicalShape)")
        }
        if axis == logicalShape.count - 1 && axisDim.isMultiple(of: 2) {
            return try unpackQInt4(packed: packed, expectedCount: total, label: label)
        }
        let outer = logicalShape.prefix(axis).reduce(1, *)
        let inner = logicalShape.dropFirst(axis + 1).reduce(1, *)
        var out = [UInt8](repeating: 0, count: total)
        for o in 0 ..< outer {
            for p in 0 ..< packedAxisDim {
                let d0 = p * 2
                let d1 = d0 + 1
                for i in 0 ..< inner {
                    let byte = packed[(o * packedAxisDim + p) * inner + i]
                    out[(o * axisDim + d0) * inner + i] = byte & 0x0F
                    if d1 < axisDim {
                        out[(o * axisDim + d1) * inner + i] = (byte >> 4) & 0x0F
                    }
                }
            }
        }
        return out
    }
}

extension OptimumQuantoFormatCore {
    public static func resolveBroadcastPlan(
        weightShape: [Int],
        paramShape: [Int],
        axis: Int = 0,
        groupSize: Int? = nil,
        label: String = "quanto"
    ) throws(BasaltError) -> OptimumQuantoBroadcastPlan {
        _ = try elementCount(of: weightShape, label: label)
        let rank = weightShape.count
        if paramShape.isEmpty || paramShape == [1] {
            return .init(weightShape: weightShape, reshapedParamShape: Array(repeating: 1, count: rank), groupSplitShape: nil)
        }
        _ = try elementCount(of: paramShape, label: label)
        if paramShape == weightShape {
            return .init(weightShape: weightShape, reshapedParamShape: weightShape, groupSplitShape: nil)
        }
        if let groupSize, let grouped = try resolveGroupedBroadcast(
            weightShape: weightShape, paramShape: paramShape, groupSize: groupSize, label: label
        ) {
            return grouped
        }
        if paramShape.count == 1 {
            return try resolve1DBroadcast(weightShape: weightShape, dim: paramShape[0], axis: axis, label: label)
        }
        return try resolveRankMatchedBroadcast(weightShape: weightShape, paramShape: paramShape, label: label)
    }

    private static func resolve1DBroadcast(
        weightShape: [Int], dim: Int, axis: Int, label: String
    ) throws(BasaltError) -> OptimumQuantoBroadcastPlan {
        guard axis >= 0, axis < weightShape.count, dim == weightShape[axis] else {
            throw .modelConfigurationInvalid(path: label, reason: "1D quanto parameter [\(dim)] incompatible with weight \(weightShape) at axis \(axis)")
        }
        var reshaped = Array(repeating: 1, count: weightShape.count)
        reshaped[axis] = dim
        return .init(weightShape: weightShape, reshapedParamShape: reshaped, groupSplitShape: nil)
    }

    private static func resolveRankMatchedBroadcast(
        weightShape: [Int], paramShape: [Int], label: String
    ) throws(BasaltError) -> OptimumQuantoBroadcastPlan {
        guard paramShape.count == weightShape.count else {
            throw .modelConfigurationInvalid(path: label, reason: "quanto parameter shape \(paramShape) incompatible with weight shape \(weightShape)")
        }
        for (p, w) in zip(paramShape, weightShape) where p != 1 && p != w {
            throw .modelConfigurationInvalid(path: label, reason: "quanto parameter shape \(paramShape) cannot broadcast to \(weightShape)")
        }
        return .init(weightShape: weightShape, reshapedParamShape: paramShape, groupSplitShape: nil)
    }

    public static func dequantizeQInt4(
        packed: [UInt8],
        shape: [Int],
        scale: OptimumQuantoFloatParam,
        shift: OptimumQuantoFloatParam? = nil,
        config: OptimumQuantoConfig = OptimumQuantoConfig(weights: .qint4)
    ) throws(BasaltError) -> [Float] {
        guard config.weights == .qint4 else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "expected int4 quanto config, got \(config.weights.rawValue)")
        }
        let unpacked = try unpackQInt4(packed: packed, logicalShape: shape, label: config.detectedFormatLabel)
        return try applyAffineDequant(
            values: unpacked.map(Float.init), shape: shape, scale: scale, shift: shift, defaultShift: 8.0, config: config
        )
    }

    public static func dequantizeQInt8(
        signedData: [Int8],
        shape: [Int],
        scale: OptimumQuantoFloatParam,
        shift: OptimumQuantoFloatParam? = nil,
        config: OptimumQuantoConfig = OptimumQuantoConfig(weights: .qint8)
    ) throws(BasaltError) -> [Float] {
        guard config.weights == .qint8 else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "expected int8 quanto config, got \(config.weights.rawValue)")
        }
        let total = try elementCount(of: shape, label: config.detectedFormatLabel)
        guard signedData.count == total else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "qint8 length \(signedData.count) does not match shape \(shape)")
        }
        return try applyAffineDequant(
            values: signedData.map(Float.init), shape: shape, scale: scale, shift: shift, defaultShift: 0.0, config: config
        )
    }

    public static func dequantizeQInt8(
        unsignedData: [UInt8],
        shape: [Int],
        scale: OptimumQuantoFloatParam,
        shift: OptimumQuantoFloatParam,
        config: OptimumQuantoConfig = OptimumQuantoConfig(weights: .qint8)
    ) throws(BasaltError) -> [Float] {
        guard config.weights == .qint8 else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "expected int8 quanto config, got \(config.weights.rawValue)")
        }
        let total = try elementCount(of: shape, label: config.detectedFormatLabel)
        guard unsignedData.count == total else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "unsigned qint8 length \(unsignedData.count) does not match shape \(shape)")
        }
        return try applyAffineDequant(
            values: unsignedData.map(Float.init), shape: shape, scale: scale, shift: shift, defaultShift: 0.0, config: config
        )
    }

    public static func dequantizeQFloat8(
        bytes: [UInt8],
        shape: [Int],
        scale: OptimumQuantoFloatParam,
        shift: OptimumQuantoFloatParam? = nil,
        config: OptimumQuantoConfig = OptimumQuantoConfig(weights: .qfloat8E4M3FN)
    ) throws(BasaltError) -> [Float] {
        guard config.weights.isFloatingPoint else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "expected float8 quanto config, got \(config.weights.rawValue)")
        }
        let total = try elementCount(of: shape, label: config.detectedFormatLabel)
        guard bytes.count == total else {
            throw .modelConfigurationInvalid(path: config.detectedFormatLabel, reason: "qfloat8 length \(bytes.count) does not match shape \(shape)")
        }
        let lut = config.weights == .qfloat8E5M2 ? e5m2LUT : e4m3fnLUT
        let values = bytes.map { lut[Int($0)] }
        return try applyAffineDequant(
            values: values, shape: shape, scale: scale, shift: shift, defaultShift: 0.0, config: config
        )
    }
}

extension OptimumQuantoFormatCore {
    private static func resolveGroupedBroadcast(
        weightShape: [Int],
        paramShape: [Int],
        groupSize: Int,
        label: String
    ) throws(BasaltError) -> OptimumQuantoBroadcastPlan? {
        guard groupSize > 0 else {
            throw .modelConfigurationInvalid(path: label, reason: "groupSize must be positive, got \(groupSize)")
        }
        guard let lastDim = weightShape.last, lastDim.isMultiple(of: groupSize) else {
            return nil
        }
        let groups = lastDim / groupSize
        let lead = Array(weightShape.dropLast())
        let split = lead + [groups, groupSize]
        let paramReshaped = lead + [groups, 1]
        if paramShape == lead + [groups] || paramShape == paramReshaped {
            return .init(weightShape: weightShape, reshapedParamShape: paramReshaped, groupSplitShape: split)
        }
        if lead.count == 1 {
            let (flatGroups, overflow) = lead[0].multipliedReportingOverflow(by: groups)
            guard !overflow else {
                throw .modelConfigurationInvalid(path: label, reason: "grouped parameter size overflow")
            }
            if paramShape == [flatGroups] || paramShape == [flatGroups, 1] {
                return .init(weightShape: weightShape, reshapedParamShape: paramReshaped, groupSplitShape: split)
            }
        }
        return nil
    }

    private static func applyAffineDequant(
        values: [Float],
        shape: [Int],
        scale: OptimumQuantoFloatParam,
        shift: OptimumQuantoFloatParam?,
        defaultShift: Float,
        config: OptimumQuantoConfig
    ) throws(BasaltError) -> [Float] {
        let label = config.detectedFormatLabel
        let scalePlan = try validateFloatParam(scale, weightShape: shape, config: config, name: "_scale")
        let scaleTargetShape = scalePlan.groupSplitShape ?? shape
        let scaleStrides = broadcastStrides(from: scalePlan.reshapedParamShape, to: scaleTargetShape)
        let shiftTargetShape: [Int]
        let shiftStrides: [Int]?
        let shiftValues: [Float]?
        if let shift {
            let shiftPlan = try validateFloatParam(shift, weightShape: shape, config: config, name: "_shift")
            shiftTargetShape = shiftPlan.groupSplitShape ?? shape
            shiftStrides = broadcastStrides(from: shiftPlan.reshapedParamShape, to: shiftTargetShape)
            shiftValues = shift.values
        } else {
            shiftTargetShape = shape
            shiftStrides = nil
            shiftValues = nil
        }
        return try computeAffineOutput(
            values: values,
            scale: scale.values,
            scaleStrides: scaleStrides,
            shift: shiftValues,
            shiftStrides: shiftStrides,
            specs: AffineShapeSpecs(
                scaleShape: scaleTargetShape,
                shiftShape: shiftTargetShape,
                defaultShift: defaultShift,
                label: label
            )
        )
    }
}

extension OptimumQuantoFormatCore {
    private static func validateFloatParam(
        _ param: OptimumQuantoFloatParam,
        weightShape: [Int],
        config: OptimumQuantoConfig,
        name: String
    ) throws(BasaltError) -> OptimumQuantoBroadcastPlan {
        let label = "\(config.detectedFormatLabel).\(name)"
        let plan = try resolveBroadcastPlan(
            weightShape: weightShape,
            paramShape: param.shape,
            axis: config.axis,
            groupSize: config.groupSize,
            label: label
        )
        let expected = param.shape.isEmpty ? 1 : try elementCount(of: param.shape, label: label)
        guard param.values.count == expected else {
            throw .modelConfigurationInvalid(path: label, reason: "parameter value count \(param.values.count) does not match shape \(param.shape)")
        }
        guard param.values.allSatisfy(\.isFinite) else {
            throw .modelConfigurationInvalid(path: label, reason: "parameter contains non-finite value")
        }
        return plan
    }

    private struct AffineShapeSpecs {
        let scaleShape: [Int]
        let shiftShape: [Int]
        let defaultShift: Float
        let label: String
    }

    private static func computeAffineOutput(
        values: [Float],
        scale: [Float],
        scaleStrides: [Int],
        shift: [Float]?,
        shiftStrides: [Int]?,
        specs: AffineShapeSpecs
    ) throws(BasaltError) -> [Float] {
        var out = [Float]()
        out.reserveCapacity(values.count)
        for index in 0 ..< values.count {
            let sIdx = linearIndex(index, shape: specs.scaleShape, strides: scaleStrides)
            let z: Float
            if let shift, let shiftStrides {
                let zIdx = linearIndex(index, shape: specs.shiftShape, strides: shiftStrides)
                z = shift[zIdx]
            } else {
                z = specs.defaultShift
            }
            let v = values[index]
            let result = (v - z) * scale[sIdx]
            if v.isFinite && !result.isFinite {
                throw .modelConfigurationInvalid(path: specs.label, reason: "dequantization overflow at element \(index)")
            }
            out.append(result)
        }
        return out
    }

    private static func broadcastStrides(from paramShape: [Int], to targetShape: [Int]) -> [Int] {
        var denseStrides = Array(repeating: 1, count: paramShape.count)
        if paramShape.count >= 2 {
            for index in stride(from: paramShape.count - 2, through: 0, by: -1) {
                denseStrides[index] = denseStrides[index + 1] * paramShape[index + 1]
            }
        }
        var out = Array(repeating: 0, count: targetShape.count)
        for index in 0 ..< targetShape.count {
            out[index] = paramShape[index] == 1 ? 0 : denseStrides[index]
        }
        return out
    }

    private static func linearIndex(_ flat: Int, shape: [Int], strides: [Int]) -> Int {
        var remaining = flat
        var offset = 0
        for index in stride(from: shape.count - 1, through: 0, by: -1) {
            let dim = shape[index]
            let coord = remaining % dim
            remaining /= dim
            offset += coord * strides[index]
        }
        return offset
    }
}
