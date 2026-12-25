import Foundation

public enum ComfyUIDiTGGUFFamily: String, Sendable, Codable, Equatable, CaseIterable {
    case flux
    case wan
    case ltx
    case qwenImage = "qwen_image"

    public var architectureName: String {
        switch self {
        case .flux: "FluxTransformer2DModel"
        case .wan: "WanTransformer3DModel"
        case .ltx: "LTXVideoTransformer3DModel"
        case .qwenImage: "QwenImageTransformer2DModel"
        }
    }
}

public struct ComfyUIDiTGGUFSummary: Sendable, Equatable {
    public let family: ComfyUIDiTGGUFFamily
    public let architecture: String?
    public let version: UInt32
    public let tensorCount: Int
    public let effectiveBitsPerWeight: Double
    public let dominantQuantType: String?
    public let isMixedQuant: Bool
    public let unsupportedRawTypes: [UInt32]
    public let totalElements: Int64
    public let dataStartOffset: Int64

    public var hasSupportedTypes: Bool { unsupportedRawTypes.isEmpty }
}

public enum ComfyUIDiTGGUF {
    public static func classifyFamily(
        tensorNames: [String],
        metadata: [String: GGUFValue] = [:]
    ) -> ComfyUIDiTGGUFFamily? {
        if let fromMeta = architectureFamily(metadata["general.architecture"]) {
            return fromMeta
        }
        return scoreTensorNames(tensorNames)
    }

    public static func summarize(header: GGUFHeaderInfo) -> ComfyUIDiTGGUFSummary? {
        var names: [String] = []
        names.reserveCapacity(header.tensors.count)
        var totalElements: Int64 = 0
        var unsupported: Set<UInt32> = []
        for tensor in header.tensors {
            names.append(tensor.name)
            totalElements = saturatingAdd(totalElements, saturatingElements(dims: tensor.dims))
            if tensor.ggmlType == nil && tensor.gyroTrellisType == nil {
                unsupported.insert(tensor.rawType)
            }
        }
        guard let family = classifyFamily(tensorNames: names, metadata: header.metadata) else {
            return nil
        }
        let breakdown = header.quantBreakdown()
        let arch: String?
        if case .string(let value) = header.metadata["general.architecture"], !value.isEmpty {
            arch = value
        } else {
            arch = nil
        }
        return ComfyUIDiTGGUFSummary(
            family: family,
            architecture: arch,
            version: header.version,
            tensorCount: header.tensors.count,
            effectiveBitsPerWeight: breakdown.effectiveBitsPerWeight,
            dominantQuantType: breakdown.dominantQuantType,
            isMixedQuant: breakdown.isMixedQuant,
            unsupportedRawTypes: unsupported.sorted(),
            totalElements: totalElements,
            dataStartOffset: header.dataStartOffset
        )
    }

    public static func validate(
        header: GGUFHeaderInfo,
        fileSize: Int64? = nil,
        path: String = "<gguf>"
    ) throws(BasaltError) -> ComfyUIDiTGGUFSummary {
        guard let summary = summarize(header: header) else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF does not match a supported ComfyUI DiT family (flux, wan, ltx, qwen_image)")
        }
        guard !header.tensors.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "ComfyUI DiT GGUF contains no tensors")
        }
        guard summary.hasSupportedTypes else {
            throw .modelConfigurationInvalid(path: path, reason: "ComfyUI DiT GGUF uses unsupported GGML raw type(s): \(summary.unsupportedRawTypes)")
        }
        var hasMatrix = false
        for tensor in header.tensors {
            try validateTensor(tensor, fileSize: fileSize, path: path)
            if tensor.dims.count >= 2 { hasMatrix = true }
        }
        guard hasMatrix else {
            throw .modelConfigurationInvalid(path: path, reason: "ComfyUI DiT GGUF must contain at least one 2D or higher-rank weight tensor")
        }
        return summary
    }

    private static func validateTensor(_ tensor: GGUFRawTensorInfo, fileSize: Int64?, path: String) throws(BasaltError) {
        guard !tensor.name.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "GGUF contains a tensor with an empty name")
        }
        let block: (elements: Int, bytes: Int)
        if let ggml = tensor.ggmlType {
            block = ggml.block
        } else if let gyro = tensor.gyroTrellisType {
            block = gyro.block
        } else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported GGML type \(tensor.rawType) for \(tensor.name)")
        }
        guard let fileSize else {
            guard validatedElementCount(dims: tensor.dims, blockElements: block.elements) != nil else {
                throw .modelConfigurationInvalid(path: path, reason: "tensor \(tensor.name) has invalid dims or block alignment")
            }
            return
        }
        guard let offset = Int(exactly: tensor.byteOffset),
              let sizeInt = Int(exactly: fileSize),
              GGUFTensor.validatedEnd(dims: tensor.dims, offset: offset, block: block, in: sizeInt) != nil else {
            throw .modelConfigurationInvalid(path: path, reason: "tensor \(tensor.name) exceeds file bounds or block alignment")
        }
    }

    private static func validatedElementCount(dims: [Int], blockElements: Int) -> Int64? {
        guard !dims.isEmpty else { return nil }
        var total: Int64 = 1
        for dim in dims {
            guard dim > 0 else { return nil }
            let (prod, overflow) = total.multipliedReportingOverflow(by: Int64(dim))
            guard !overflow else { return nil }
            total = prod
        }
        guard total % Int64(blockElements) == 0 else { return nil }
        return total
    }

    private static func saturatingElements(dims: [Int]) -> Int64 {
        var total: Int64 = 1
        for dim in dims {
            let (prod, overflow) = total.multipliedReportingOverflow(by: Int64(max(1, dim)))
            total = overflow ? Int64.max : prod
        }
        return total
    }

    private static func saturatingAdd(_ lhs: Int64, _ rhs: Int64) -> Int64 {
        let (sum, overflow) = lhs.addingReportingOverflow(rhs)
        return overflow ? Int64.max : sum
    }
}

extension ComfyUIDiTGGUF {
    private static func architectureFamily(_ raw: GGUFValue?) -> ComfyUIDiTGGUFFamily? {
        guard case .string(let value) = raw else { return nil }
        let lower = value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let containsRules: [(String, ComfyUIDiTGGUFFamily)] = [
            ("qwen_image", .qwenImage), ("qwenimage", .qwenImage), ("qwen-image", .qwenImage),
            ("flux", .flux),
        ]
        for (token, family) in containsRules where lower.contains(token) { return family }
        let prefixRules: [(String, ComfyUIDiTGGUFFamily)] = [
            ("wan_", .wan), ("wan2", .wan), ("wan-", .wan),
            ("ltxv", .ltx), ("ltx_", .ltx), ("ltx-", .ltx), ("ltx2", .ltx),
        ]
        if lower == "wan" { return .wan }
        if lower == "ltx" { return .ltx }
        for (prefix, family) in prefixRules where lower.hasPrefix(prefix) { return family }
        return nil
    }

    private struct TensorMarkerRule: Sendable {
        let family: ComfyUIDiTGGUFFamily
        let token: String
        let weight: Int
        let requiresPrefix: Bool
    }

    private static let markerRules: [TensorMarkerRule] = [
        .init(family: .flux, token: "double_blocks.", weight: 3, requiresPrefix: false),
        .init(family: .flux, token: "single_blocks.", weight: 3, requiresPrefix: false),
        .init(family: .flux, token: "guidance_in.", weight: 3, requiresPrefix: true),
        .init(family: .flux, token: "img_in.", weight: 1, requiresPrefix: true),
        .init(family: .flux, token: "txt_in.", weight: 1, requiresPrefix: true),
        .init(family: .flux, token: "vector_in.", weight: 1, requiresPrefix: true),
        .init(family: .wan, token: "cross_attn.k_img", weight: 3, requiresPrefix: false),
        .init(family: .wan, token: "cross_attn.v_img", weight: 3, requiresPrefix: false),
        .init(family: .wan, token: "patch_embedding.", weight: 3, requiresPrefix: true),
        .init(family: .wan, token: "text_embedding.", weight: 3, requiresPrefix: true),
        .init(family: .qwenImage, token: "img_mod.", weight: 3, requiresPrefix: false),
        .init(family: .qwenImage, token: "txt_mod.", weight: 3, requiresPrefix: false),
        .init(family: .qwenImage, token: "img_mlp.", weight: 3, requiresPrefix: false),
        .init(family: .qwenImage, token: "txt_mlp.", weight: 3, requiresPrefix: false),
        .init(family: .qwenImage, token: "attn.add_q_proj.", weight: 3, requiresPrefix: false),
        .init(family: .qwenImage, token: "txt_norm.", weight: 3, requiresPrefix: true),
        .init(family: .ltx, token: "adaln_single.", weight: 3, requiresPrefix: false),
        .init(family: .ltx, token: "caption_projection.", weight: 3, requiresPrefix: false),
        .init(family: .ltx, token: "audio_transformer_blocks.", weight: 3, requiresPrefix: false),
    ]

    private static func scoreTensorNames(_ names: [String]) -> ComfyUIDiTGGUFFamily? {
        var scores: [ComfyUIDiTGGUFFamily: Int] = [:]
        for rawName in names {
            let name = rawName.lowercased()
            for rule in markerRules {
                let matched = rule.requiresPrefix ? name.hasPrefix(rule.token) : name.contains(rule.token)
                if matched { scores[rule.family, default: 0] += rule.weight }
            }
            if name.hasPrefix("blocks."), name.contains("self_attn.norm_q") || name.contains("modulation") {
                scores[.wan, default: 0] += 2
            }
            if name.contains("transformer_blocks."), name.contains("scale_shift_table") {
                scores[.ltx, default: 0] += 3
            }
        }
        var best: (family: ComfyUIDiTGGUFFamily, score: Int)?
        for family in ComfyUIDiTGGUFFamily.allCases {
            let score = scores[family] ?? 0
            if score >= 3, best == nil || score > best!.score { best = (family, score) }
        }
        return best?.family
    }
}

public enum SVDQuantWeightFormat: String, Sendable, Codable, Equatable, CaseIterable {
    case w4a4Int4 = "w4a4_int4"
    case w4a4FP4 = "w4a4_fp4"
}

public struct SVDQuantConfig: Sendable, Codable, Equatable {
    public let method: String
    public let weightFormat: SVDQuantWeightFormat
    public let rank: Int
    public let groupSize: Int
    public let bits: Int

    public init(
        method: String = "svdquant",
        weightFormat: SVDQuantWeightFormat = .w4a4Int4,
        rank: Int = 32,
        groupSize: Int? = nil,
        bits: Int = 4
    ) {
        self.method = method
        self.weightFormat = weightFormat
        self.rank = rank
        self.groupSize = groupSize ?? (weightFormat == .w4a4FP4 ? 16 : 64)
        self.bits = bits
    }

    public var detectedFormatLabel: String {
        "\(method):\(weightFormat.rawValue):r\(rank)"
    }

    public var effectiveBPW: Double {
        4.0 + 16.0 / Double(max(1, groupSize))
    }
}

public struct SVDQuantLayerLayout: Sendable, Equatable {
    public let outFeatures: Int
    public let inFeatures: Int
    public let packedByteCount: Int
    public let scaleCount: Int
    public let loraDownShape: [Int]?
    public let loraUpShape: [Int]?

    public init(
        outFeatures: Int,
        inFeatures: Int,
        packedByteCount: Int,
        scaleCount: Int,
        loraDownShape: [Int]? = nil,
        loraUpShape: [Int]? = nil
    ) {
        self.outFeatures = outFeatures
        self.inFeatures = inFeatures
        self.packedByteCount = packedByteCount
        self.scaleCount = scaleCount
        self.loraDownShape = loraDownShape
        self.loraUpShape = loraUpShape
    }
}

public struct SVDQuantLoRABranch: Sendable, Equatable {
    public let down: [Float]
    public let up: [Float]
    public let rank: Int
    public let scale: Float

    public init(down: [Float], up: [Float], rank: Int, scale: Float = 1.0) {
        self.down = down
        self.up = up
        self.rank = rank
        self.scale = scale
    }
}

public enum SVDQuantCore {
    public static let supportedMethods: Set<String> = ["svdquant", "nunchaku"]
    public static let maxRank = 4096
    public static let maxGroupSize = 65_536

    public static func unpackInt4Nibbles(packed: [UInt8], signed: Bool = true) -> [Float] {
        var out: [Float] = []
        out.reserveCapacity(packed.count * 2)
        for byte in packed {
            let low = byte & 0x0F
            let high = byte >> 4
            out.append(signed ? decodeSignedInt4(low) : Float(low))
            out.append(signed ? decodeSignedInt4(high) : Float(high))
        }
        return out
    }

    public static func unpackFP4E2M1Nibbles(packed: [UInt8]) -> [Float] {
        var out: [Float] = []
        out.reserveCapacity(packed.count * 2)
        for byte in packed {
            out.append(CHALICEQuantizerCore.decodeE2M1Code(byte & 0x0F))
            out.append(CHALICEQuantizerCore.decodeE2M1Code(byte >> 4))
        }
        return out
    }

    public static func packInt4Nibbles(_ values: [Int8], signed: Bool = true) throws(BasaltError) -> [UInt8] {
        guard values.count.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: "svdquant", reason: "INT4 value count \(values.count) must be even")
        }
        var packed: [UInt8] = []
        packed.reserveCapacity(values.count / 2)
        var index = 0
        while index < values.count {
            let lo = try encodeInt4Nibble(values[index], signed: signed)
            let hi = try encodeInt4Nibble(values[index + 1], signed: signed)
            packed.append(lo | (hi << 4))
            index += 2
        }
        return packed
    }

    public static func validateLayout(
        _ layout: SVDQuantLayerLayout,
        config: SVDQuantConfig,
        path: String = "<svdquant>"
    ) throws(BasaltError) {
        try validateConfigFields(config, path: path)
        guard layout.outFeatures > 0, layout.inFeatures > 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "SVDQuant layer dimensions must be positive: [\(layout.outFeatures), \(layout.inFeatures)]")
        }
        guard layout.inFeatures.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: path, reason: "SVDQuant inFeatures \(layout.inFeatures) must be even")
        }
        guard layout.inFeatures.isMultiple(of: config.groupSize) else {
            throw .modelConfigurationInvalid(path: path, reason: "SVDQuant inFeatures \(layout.inFeatures) must be divisible by group_size \(config.groupSize)")
        }
        let (totalElems, elemOverflow) = layout.outFeatures.multipliedReportingOverflow(by: layout.inFeatures)
        guard !elemOverflow else {
            throw .modelConfigurationInvalid(path: path, reason: "SVDQuant layer element count overflows")
        }
        let expectedPacked = totalElems / 2
        guard layout.packedByteCount == expectedPacked else {
            throw .modelConfigurationInvalid(path: path, reason: "SVDQuant packed byte count \(layout.packedByteCount) != expected \(expectedPacked)")
        }
        let groups = layout.inFeatures / config.groupSize
        let (expectedScales, scaleOverflow) = layout.outFeatures.multipliedReportingOverflow(by: groups)
        guard !scaleOverflow, layout.scaleCount == expectedScales else {
            throw .modelConfigurationInvalid(path: path, reason: "SVDQuant scale count \(layout.scaleCount) != expected \(expectedScales)")
        }
        try validateLoRAShapes(layout: layout, config: config, path: path)
    }

    public static func dequantizeAndFold(
        qweight: [UInt8],
        scales: [Float],
        outFeatures: Int,
        inFeatures: Int,
        config: SVDQuantConfig,
        lora: SVDQuantLoRABranch? = nil
    ) throws(BasaltError) -> [Float] {
        let downShape = lora.map { [$0.rank, inFeatures] }
        let upShape = lora.map { [outFeatures, $0.rank] }
        let layout = SVDQuantLayerLayout(
            outFeatures: outFeatures,
            inFeatures: inFeatures,
            packedByteCount: qweight.count,
            scaleCount: scales.count,
            loraDownShape: downShape,
            loraUpShape: upShape
        )
        try validateLayout(layout, config: config)
        var dense = config.weightFormat == .w4a4FP4
            ? unpackFP4E2M1Nibbles(packed: qweight)
            : unpackInt4Nibbles(packed: qweight, signed: true)
        let groups = inFeatures / config.groupSize
        for scale in scales where !scale.isFinite {
            throw .modelConfigurationInvalid(path: "svdquant", reason: "SVDQuant scale contains non-finite value")
        }
        for row in 0 ..< outFeatures {
            let rowBase = row * inFeatures
            let scaleBase = row * groups
            for col in 0 ..< inFeatures {
                dense[rowBase + col] *= scales[scaleBase + col / config.groupSize]
            }
        }
        if let lora {
            try foldLoRA(into: &dense, lora: lora, outFeatures: outFeatures, inFeatures: inFeatures)
        }
        return dense
    }

    private static func decodeSignedInt4(_ nibble: UInt8) -> Float {
        nibble >= 8 ? Float(Int(nibble) - 16) : Float(nibble)
    }

    private static func encodeInt4Nibble(_ value: Int8, signed: Bool) throws(BasaltError) -> UInt8 {
        if signed {
            guard (-8 ... 7).contains(value) else {
                throw .modelConfigurationInvalid(path: "svdquant", reason: "signed INT4 value \(value) out of range -8...7")
            }
            return UInt8(bitPattern: value) & 0x0F
        }
        guard (0 ... 15).contains(value) else {
            throw .modelConfigurationInvalid(path: "svdquant", reason: "unsigned INT4 value \(value) out of range 0...15")
        }
        return UInt8(value)
    }
}

extension SVDQuantCore {
    public static func parseConfig(
        data: Data,
        path: String = "<config.json>"
    ) throws(BasaltError) -> SVDQuantConfig? {
        let json: [String: Any]
        do {
            guard let parsed = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw BasaltError.modelConfigurationInvalid(path: path, reason: "config.json root must be an object")
            }
            json = parsed
        } catch let err as BasaltError {
            throw err
        } catch {
            throw .modelConfigurationInvalid(path: path, reason: "invalid JSON: \(error.localizedDescription)")
        }
        return try parseConfig(jsonObject: json, path: path)
    }

    public static func parseConfig(
        jsonObject: [String: Any],
        path: String = "<config.json>"
    ) throws(BasaltError) -> SVDQuantConfig? {
        let container = (jsonObject["quantization_config"] as? [String: Any])
            ?? (jsonObject["quantization"] as? [String: Any])
            ?? jsonObject
        guard let rawMethod = container["quant_method"] as? String else { return nil }
        let method = rawMethod.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard supportedMethods.contains(method) else { return nil }
        if let rawBits = container["bits"] {
            guard let bits = exactInt(rawBits), bits == 4 else {
                throw .modelConfigurationInvalid(path: path, reason: "SVDQuant only supports 4-bit weights")
            }
        }
        let weightFormat = try parseWeightFormat(container, path: path)
        let rank: Int
        if let rawRank = container["rank"] {
            guard let parsedRank = exactInt(rawRank), parsedRank > 0, parsedRank <= maxRank else {
                throw .modelConfigurationInvalid(path: path, reason: "SVDQuant rank must be an integer in 1...\(maxRank)")
            }
            rank = parsedRank
        } else {
            rank = 32
        }
        let groupSize: Int
        if let rawGroup = container["group_size"] {
            guard let parsedGroup = exactInt(rawGroup),
                  parsedGroup > 0,
                  parsedGroup <= maxGroupSize,
                  parsedGroup.isMultiple(of: 2) else {
                throw .modelConfigurationInvalid(path: path, reason: "SVDQuant group_size must be an even integer in 2...\(maxGroupSize)")
            }
            groupSize = parsedGroup
        } else {
            groupSize = weightFormat == .w4a4FP4 ? 16 : 64
        }
        return SVDQuantConfig(method: method, weightFormat: weightFormat, rank: rank, groupSize: groupSize, bits: 4)
    }

    private static func parseWeightFormat(
        _ container: [String: Any],
        path: String
    ) throws(BasaltError) -> SVDQuantWeightFormat {
        let raw = (container["weight_format"] as? String)
            ?? (container["precision"] as? String)
            ?? (container["mode"] as? String)
            ?? (container["dtype"] as? String)
        guard let raw else { return .w4a4Int4 }
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "w4a4_int4", "int4", "sint4": return .w4a4Int4
        case "w4a4_fp4", "fp4", "nvfp4", "e2m1": return .w4a4FP4
        default:
            throw .modelConfigurationInvalid(path: path, reason: "unsupported SVDQuant weight format '\(raw)'")
        }
    }

    private static func exactInt(_ raw: Any) -> Int? {
        guard let num = raw as? NSNumber, CFGetTypeID(num) != CFBooleanGetTypeID() else { return nil }
        let dbl = num.doubleValue
        guard dbl.isFinite, dbl.rounded() == dbl else { return nil }
        return Int(exactly: dbl)
    }
}

extension SVDQuantCore {
    private static func validateConfigFields(_ config: SVDQuantConfig, path: String) throws(BasaltError) {
        guard supportedMethods.contains(config.method.lowercased()) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported SVDQuant method '\(config.method)'")
        }
        guard config.bits == 4 else {
            throw .modelConfigurationInvalid(path: path, reason: "SVDQuant bits must be 4, got \(config.bits)")
        }
        guard config.rank > 0 && config.rank <= maxRank else {
            throw .modelConfigurationInvalid(path: path, reason: "SVDQuant rank \(config.rank) out of range 1...\(maxRank)")
        }
        guard config.groupSize > 0 && config.groupSize <= maxGroupSize && config.groupSize.isMultiple(of: 2) else {
            throw .modelConfigurationInvalid(path: path, reason: "SVDQuant groupSize \(config.groupSize) must be even and in 2...\(maxGroupSize)")
        }
    }

    private static func validateLoRAShapes(
        layout: SVDQuantLayerLayout,
        config: SVDQuantConfig,
        path: String
    ) throws(BasaltError) {
        if layout.loraDownShape == nil && layout.loraUpShape == nil { return }
        guard let down = layout.loraDownShape, let up = layout.loraUpShape else {
            throw .modelConfigurationInvalid(path: path, reason: "SVDQuant LoRA branch must provide both lora_down and lora_up")
        }
        guard down.count == 2, up.count == 2 else {
            throw .modelConfigurationInvalid(path: path, reason: "SVDQuant LoRA tensors must be 2D: down \(down), up \(up)")
        }
        guard down[0] == config.rank, up[1] == config.rank else {
            throw .modelConfigurationInvalid(path: path, reason: "SVDQuant LoRA rank mismatch: expected \(config.rank), got down \(down[0]) and up \(up[1])")
        }
        guard down[1] == layout.inFeatures, up[0] == layout.outFeatures else {
            throw .modelConfigurationInvalid(path: path, reason: "SVDQuant LoRA shape mismatch for [\(layout.outFeatures), \(layout.inFeatures)]: down \(down), up \(up)")
        }
    }

    private static func foldLoRA(
        into dense: inout [Float],
        lora: SVDQuantLoRABranch,
        outFeatures: Int,
        inFeatures: Int
    ) throws(BasaltError) {
        guard lora.scale.isFinite else {
            throw .modelConfigurationInvalid(path: "svdquant", reason: "SVDQuant lora_scale must be finite")
        }
        let (downCount, downOverflow) = lora.rank.multipliedReportingOverflow(by: inFeatures)
        let (upCount, upOverflow) = outFeatures.multipliedReportingOverflow(by: lora.rank)
        guard !downOverflow, !upOverflow, lora.down.count == downCount, lora.up.count == upCount else {
            throw .modelConfigurationInvalid(path: "svdquant", reason: "SVDQuant LoRA buffer count mismatch for rank \(lora.rank)")
        }
        for value in lora.down where !value.isFinite {
            throw .modelConfigurationInvalid(path: "svdquant", reason: "SVDQuant lora_down contains non-finite value")
        }
        for value in lora.up where !value.isFinite {
            throw .modelConfigurationInvalid(path: "svdquant", reason: "SVDQuant lora_up contains non-finite value")
        }
        for row in 0 ..< outFeatures {
            let denseBase = row * inFeatures
            let upBase = row * lora.rank
            for k in 0 ..< lora.rank {
                let u = lora.up[upBase + k] * lora.scale
                if u == 0 { continue }
                let downBase = k * inFeatures
                for col in 0 ..< inFeatures {
                    dense[denseBase + col] += u * lora.down[downBase + col]
                }
            }
        }
    }
}
