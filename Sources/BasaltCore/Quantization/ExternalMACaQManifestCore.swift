import Foundation

public struct StandardMLXMXFP4Config: Sendable, Codable, Equatable {
    public let bits: Int
    public let groupSize: Int
    public let mode: String
    public var requiresOnlineHadamard: Bool { false }

    enum CodingKeys: String, CodingKey {
        case bits, mode
        case groupSize = "group_size"
    }

    public init(bits: Int = 4, groupSize: Int = 32, mode: String = "mxfp4") {
        self.bits = bits
        self.groupSize = groupSize
        self.mode = mode
    }
}

public struct HermitdaveMACaQModuleSpec: Sendable, Codable, Equatable {
    public let block: Int
    public let hasT: Bool
    public let rotate: Bool
    public var effectiveHadamardBlock: Int { rotate ? block : 1 }

    enum CodingKeys: String, CodingKey {
        case block, rotate
        case hasT = "has_t"
    }

    public init(block: Int, hasT: Bool, rotate: Bool) {
        self.block = block
        self.hasT = hasT
        self.rotate = rotate
    }
}

public struct HermitdaveMACaQManifest: Sendable, Codable, Equatable {
    public static let configKey = "macaq"
    public static let formatIdentifier = "macaq-hadamard-mxfp4-w4a16"
    public static let supportedVersion = 1

    public let format: String
    public let formatVersion: Int
    public let block: Int
    public let alpha: Double?
    public let flips: Int?
    public let modules: [String: HermitdaveMACaQModuleSpec]

    enum CodingKeys: String, CodingKey {
        case format, block, alpha, flips, modules
        case formatVersion = "format_version"
    }

    public init(
        format: String = HermitdaveMACaQManifest.formatIdentifier,
        formatVersion: Int = HermitdaveMACaQManifest.supportedVersion,
        block: Int = 32,
        alpha: Double? = nil,
        flips: Int? = nil,
        modules: [String: HermitdaveMACaQModuleSpec]
    ) {
        self.format = format
        self.formatVersion = formatVersion
        self.block = block
        self.alpha = alpha
        self.flips = flips
        self.modules = modules
    }
}

public enum HuaweiDiffusersTransformerClass: String, Sendable, Codable, Equatable, CaseIterable {
    case zImage = "ZImageTransformer2DModel"
    case wan = "WanTransformer3DModel"
    case flux2 = "Flux2Transformer2DModel"
    case stableAudio = "StableAudioDiTModel"
}

public struct HuaweiDiffusersLayerSpec: Sendable, Codable, Equatable {
    public let inFeatures: Int
    public let outFeatures: Int
    public let bias: Bool
    public let svdRank: Int
    public let blockSize: Int

    enum CodingKeys: String, CodingKey {
        case bias
        case inFeatures = "in_features"
        case outFeatures = "out_features"
        case svdRank = "svd_rank"
        case blockSize = "block_size"
    }

    public init(
        inFeatures: Int,
        outFeatures: Int,
        bias: Bool,
        svdRank: Int,
        blockSize: Int = HuaweiDiffusersMACaQManifest.defaultBlockSize
    ) {
        self.inFeatures = inFeatures
        self.outFeatures = outFeatures
        self.bias = bias
        self.svdRank = svdRank
        self.blockSize = blockSize
    }
}

public struct HuaweiDiffusersMACaQManifest: Sendable, Codable, Equatable {
    public static let manifestFileName = "macaq.json"
    public static let formatIdentifier = "macaq-diffusers-v1"
    public static let supportedVersion = 1
    public static let defaultBlockSize = 32

    public let format: String
    public let formatVersion: Int
    public let transformerClass: HuaweiDiffusersTransformerClass
    public let configSHA256: String
    public let blockSize: Int
    public let layers: [String: HuaweiDiffusersLayerSpec]

    enum CodingKeys: String, CodingKey {
        case format, layers
        case formatVersion = "format_version"
        case transformerClass = "transformer_class"
        case configSHA256 = "config_sha256"
        case blockSize = "block_size"
    }

    public init(
        format: String = HuaweiDiffusersMACaQManifest.formatIdentifier,
        formatVersion: Int = HuaweiDiffusersMACaQManifest.supportedVersion,
        transformerClass: HuaweiDiffusersTransformerClass,
        configSHA256: String,
        blockSize: Int = HuaweiDiffusersMACaQManifest.defaultBlockSize,
        layers: [String: HuaweiDiffusersLayerSpec]
    ) {
        self.format = format
        self.formatVersion = formatVersion
        self.transformerClass = transformerClass
        self.configSHA256 = configSHA256
        self.blockSize = blockSize
        self.layers = layers
    }
}

public enum MACaQExternalFormat: Sendable, Equatable {
    case hermitdaveHadamardMXFP4(HermitdaveMACaQManifest)
    case huaweiDiffusers(HuaweiDiffusersMACaQManifest)
    case standardMLXMXFP4(StandardMLXMXFP4Config)
    case none

    public var requiresOnlineHadamard: Bool {
        switch self {
        case .hermitdaveHadamardMXFP4(let manifest): manifest.modules.values.contains { $0.rotate }
        case .huaweiDiffusers, .standardMLXMXFP4, .none: false
        }
    }
}

public struct ExternalMACaQTensorShape: Sendable, Equatable {
    public let shape: [Int]
    public let dtype: String

    public init(shape: [Int], dtype: String) {
        self.shape = shape
        self.dtype = dtype
    }
}

public enum ExternalMACaQManifestParser {
    public static let mxfp4GroupSize = 32
    public static let maxBlockSize = 128

    private struct RawHermitdaveModule: Decodable {
        let block: Int?
        let hasT: Bool?
        let rotate: Bool?
        enum CodingKeys: String, CodingKey { case block, rotate; case hasT = "has_t" }
    }

    private struct RawHermitdaveManifest: Decodable {
        let format: String
        let formatVersion: Int
        let block: Int
        let alpha: Double?
        let flips: Int?
        let modules: [String: RawHermitdaveModule]
        enum CodingKeys: String, CodingKey { case format, block, alpha, flips, modules; case formatVersion = "format_version" }
    }

    private struct RawHermitdaveWrapper: Decodable { let macaq: RawHermitdaveManifest? }

    private struct RawDiffusersLayer: Decodable {
        let inFeatures: Int
        let outFeatures: Int
        let bias: Bool
        let svdRank: Int
        let blockSize: Int?
        let block: Int?
        enum CodingKeys: String, CodingKey {
            case bias, block
            case inFeatures = "in_features"
            case outFeatures = "out_features"
            case svdRank = "svd_rank"
            case blockSize = "block_size"
        }
    }

    private struct RawDiffusersManifest: Decodable {
        let format: String
        let formatVersion: Int?
        let transformerClass: String
        let configSHA256: String
        let blockSize: Int?
        let block: Int?
        let layers: [String: RawDiffusersLayer]
        enum CodingKeys: String, CodingKey {
            case format, layers, block
            case formatVersion = "format_version"
            case transformerClass = "transformer_class"
            case configSHA256 = "config_sha256"
            case blockSize = "block_size"
        }
    }

    public static func detectFormat(
        configData: Data?,
        macaqJSONData: Data?,
        directoryPath: String = "."
    ) throws(BasaltError) -> MACaQExternalFormat {
        let configPath = "\(directoryPath)/config.json"
        let macaqPath = "\(directoryPath)/\(HuaweiDiffusersMACaQManifest.manifestFileName)"
        let hermitdave: HermitdaveMACaQManifest? = if let configData {
            try parseHermitdaveConfig(data: configData, path: configPath)
        } else {
            nil
        }
        if let macaqJSONData {
            if hermitdave != nil {
                throw .modelConfigurationInvalid(path: directoryPath, reason: "conflicting config.json[macaq] and macaq.json")
            }
            return .huaweiDiffusers(try parseHuaweiDiffusers(data: macaqJSONData, path: macaqPath))
        }
        if let hermitdave { return .hermitdaveHadamardMXFP4(hermitdave) }
        if let configData, let std = try parseStandardMLXMXFP4(data: configData, path: configPath) {
            return .standardMLXMXFP4(std)
        }
        return .none
    }

    public static func detectFormat(in directory: URL) throws(BasaltError) -> MACaQExternalFormat {
        let fm = FileManager.default
        let configData = try readOptionalFile(at: directory.appending(component: "config.json"), fileManager: fm)
        let macaqData = try readOptionalFile(at: directory.appending(component: HuaweiDiffusersMACaQManifest.manifestFileName), fileManager: fm)
        return try detectFormat(configData: configData, macaqJSONData: macaqData, directoryPath: directory.path)
    }

    private static func readOptionalFile(at url: URL, fileManager: FileManager) throws(BasaltError) -> Data? {
        guard fileManager.fileExists(atPath: url.path) else { return nil }
        do { return try Data(contentsOf: url) }
        catch { throw .modelConfigurationInvalid(path: url.path, reason: "unable to read manifest: \(error.localizedDescription)") }
    }

    static func isValidBlockSize(_ block: Int) -> Bool {
        block >= 2 && block <= maxBlockSize && (block & (block - 1)) == 0
    }

    static func isValidSHA256Hex(_ value: String) -> Bool {
        value.count == 64 && value.unicodeScalars.allSatisfy { s in
            (48 ... 57).contains(s.value) || (65 ... 70).contains(s.value) || (97 ... 102).contains(s.value)
        }
    }

    static func decodeTopLevelJSONObject(_ data: Data, path: String) throws(BasaltError) -> [String: Any] {
        guard let object = try? JSONSerialization.jsonObject(with: data),
              let dict = object as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "manifest root must be a valid JSON object")
        }
        return dict
    }
}

extension ExternalMACaQManifestParser {
    public static func parseHermitdaveConfig(
        data: Data,
        path: String = "config.json"
    ) throws(BasaltError) -> HermitdaveMACaQManifest? {
        let root = try decodeTopLevelJSONObject(data, path: path)
        guard let rawMacaq = root[HermitdaveMACaQManifest.configKey] else { return nil }
        guard !(rawMacaq is NSNull), rawMacaq is [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "macaq entry must be a JSON object")
        }
        let decoded: RawHermitdaveManifest
        do {
            guard let manifest = try JSONDecoder().decode(RawHermitdaveWrapper.self, from: data).macaq else {
                throw BasaltError.modelConfigurationInvalid(path: path, reason: "missing macaq manifest")
            }
            decoded = manifest
        } catch let err as BasaltError { throw err }
        catch { throw .modelConfigurationInvalid(path: path, reason: "invalid macaq JSON: \(error.localizedDescription)") }
        return try validateHermitdave(decoded, path: path)
    }

    private static func validateHermitdave(_ raw: RawHermitdaveManifest, path: String) throws(BasaltError) -> HermitdaveMACaQManifest {
        guard raw.format == HermitdaveMACaQManifest.formatIdentifier else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported macaq format '\(raw.format)'")
        }
        guard raw.formatVersion == HermitdaveMACaQManifest.supportedVersion else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported macaq format_version \(raw.formatVersion)")
        }
        guard isValidBlockSize(raw.block) else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid macaq block size \(raw.block)")
        }
        if let alpha = raw.alpha, !alpha.isFinite || alpha < 0 {
            throw .modelConfigurationInvalid(path: path, reason: "invalid macaq alpha \(alpha)")
        }
        if let flips = raw.flips, flips < 0 {
            throw .modelConfigurationInvalid(path: path, reason: "invalid macaq flips \(flips)")
        }
        guard !raw.modules.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "macaq modules map must not be empty")
        }
        var modules: [String: HermitdaveMACaQModuleSpec] = [:]
        modules.reserveCapacity(raw.modules.count)
        for (key, entry) in raw.modules {
            let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
            let block = entry.block ?? raw.block
            let rotate = entry.rotate ?? true
            let validBlock = rotate ? isValidBlockSize(block) : (block >= 1 && block <= maxBlockSize && (block & (block - 1)) == 0)
            guard !trimmed.isEmpty, trimmed == key, validBlock else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid macaq module '\(key)' block \(block)")
            }
            modules[key] = HermitdaveMACaQModuleSpec(block: block, hasT: entry.hasT ?? false, rotate: rotate)
        }
        return HermitdaveMACaQManifest(
            format: raw.format, formatVersion: raw.formatVersion, block: raw.block,
            alpha: raw.alpha, flips: raw.flips, modules: modules)
    }

    public static func parseStandardMLXMXFP4(
        data: Data,
        path: String = "config.json"
    ) throws(BasaltError) -> StandardMLXMXFP4Config? {
        let root = try decodeTopLevelJSONObject(data, path: path)
        if root[HermitdaveMACaQManifest.configKey] != nil || root["macaq_quantization"] != nil { return nil }
        guard let rawQuant = root["quantization"] as? [String: Any],
              let mode = rawQuant["mode"] as? String,
              mode == "mxfp4" else { return nil }
        guard let bits = rawQuant["bits"] as? Int,
              let groupSize = rawQuant["group_size"] as? Int,
              bits == 4, groupSize == mxfp4GroupSize else {
            throw .modelConfigurationInvalid(path: path, reason: "standard MLX mxfp4 requires bits=4 and group_size=32")
        }
        return StandardMLXMXFP4Config(bits: bits, groupSize: groupSize, mode: mode)
    }
}

extension ExternalMACaQManifestParser {
    public static func parseHuaweiDiffusers(
        data: Data,
        path: String = HuaweiDiffusersMACaQManifest.manifestFileName
    ) throws(BasaltError) -> HuaweiDiffusersMACaQManifest {
        let root = try decodeTopLevelJSONObject(data, path: path)
        if let rawVer = root["format_version"], rawVer is NSNull {
            throw .modelConfigurationInvalid(path: path, reason: "format_version must be an integer")
        }
        let raw: RawDiffusersManifest
        do { raw = try JSONDecoder().decode(RawDiffusersManifest.self, from: data) }
        catch { throw .modelConfigurationInvalid(path: path, reason: "invalid macaq.json: \(error.localizedDescription)") }
        guard raw.format == HuaweiDiffusersMACaQManifest.formatIdentifier else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported diffusers format '\(raw.format)'")
        }
        let version = raw.formatVersion ?? HuaweiDiffusersMACaQManifest.supportedVersion
        guard version == HuaweiDiffusersMACaQManifest.supportedVersion else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported macaq-diffusers format_version \(version)")
        }
        guard let transformerClass = HuaweiDiffusersTransformerClass(rawValue: raw.transformerClass) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported transformer_class '\(raw.transformerClass)'")
        }
        let defaultBlock = raw.blockSize ?? raw.block ?? HuaweiDiffusersMACaQManifest.defaultBlockSize
        guard isValidSHA256Hex(raw.configSHA256), isValidBlockSize(defaultBlock), !raw.layers.isEmpty else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid config_sha256, block_size, or empty layers")
        }
        var layers: [String: HuaweiDiffusersLayerSpec] = [:]
        layers.reserveCapacity(raw.layers.count)
        for (layerPath, spec) in raw.layers {
            let trimmed = layerPath.trimmingCharacters(in: .whitespacesAndNewlines)
            let block = spec.blockSize ?? spec.block ?? defaultBlock
            guard !trimmed.isEmpty, trimmed == layerPath, isValidBlockSize(block),
                  spec.inFeatures > 0, spec.outFeatures > 0, spec.svdRank >= 0,
                  spec.inFeatures.isMultiple(of: mxfp4GroupSize), spec.inFeatures.isMultiple(of: block) else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid diffusers layer '\(layerPath)' geometry")
            }
            layers[layerPath] = HuaweiDiffusersLayerSpec(
                inFeatures: spec.inFeatures, outFeatures: spec.outFeatures,
                bias: spec.bias, svdRank: spec.svdRank, blockSize: block)
        }
        return HuaweiDiffusersMACaQManifest(
            format: raw.format, formatVersion: version, transformerClass: transformerClass,
            configSHA256: raw.configSHA256, blockSize: defaultBlock, layers: layers)
    }
}

public enum ExternalMACaQKeyRemapper {
    public static func remapHermitdaveKey(_ key: String, manifest: HermitdaveMACaQManifest) -> String {
        guard key.hasSuffix(".t") else { return key }
        let stem = String(key.dropLast(2))
        let matches = manifest.modules[stem] != nil
            || LayerPathCandidates.candidates(for: stem).contains { manifest.modules[$0] != nil }
        return matches ? "\(stem).pre_scale" : key
    }

    public static func remapHermitdaveKeys(
        _ keys: [String],
        manifest: HermitdaveMACaQManifest,
        path: String = "model.safetensors"
    ) throws(BasaltError) -> [String: String] {
        var mapping: [String: String] = [:]
        var destinations: Set<String> = []
        mapping.reserveCapacity(keys.count)
        for key in keys {
            let dest = remapHermitdaveKey(key, manifest: manifest)
            guard destinations.insert(dest).inserted else {
                throw .modelConfigurationInvalid(path: path, reason: "colliding remapped tensor key '\(dest)'")
            }
            mapping[key] = dest
        }
        let keySet = Set(keys)
        for (modulePath, spec) in manifest.modules.sorted(by: { $0.key < $1.key }) {
            let candidates = LayerPathCandidates.candidates(for: modulePath)
            guard let base = candidates.first(where: { keySet.contains("\($0).weight") }),
                  keySet.contains("\(base).scales") else {
                throw .modelConfigurationInvalid(path: path, reason: "missing weight or scales for '\(modulePath)'")
            }
            let hasPreScale = keySet.contains("\(base).t") || keySet.contains("\(base).pre_scale")
            if spec.hasT && !hasPreScale {
                throw .modelConfigurationInvalid(path: path, reason: "missing '\(modulePath).t' required by has_t=true")
            }
            if !spec.hasT && keySet.contains("\(base).t") {
                throw .modelConfigurationInvalid(path: path, reason: "unexpected '\(modulePath).t' when has_t=false")
            }
        }
        return mapping
    }

    public static func validateHermitdaveTensors(
        _ tensors: [String: ExternalMACaQTensorShape],
        manifest: HermitdaveMACaQManifest,
        path: String = "model.safetensors"
    ) throws(BasaltError) {
        _ = try remapHermitdaveKeys(Array(tensors.keys), manifest: manifest, path: path)
        for (modulePath, spec) in manifest.modules.sorted(by: { $0.key < $1.key }) {
            let base = LayerPathCandidates.candidates(for: modulePath).first { tensors["\($0).weight"] != nil } ?? modulePath
            guard let weight = tensors["\(base).weight"], let scales = tensors["\(base).scales"],
                  weight.shape.count == 2, scales.shape.count == 2 else {
                throw .modelConfigurationInvalid(path: path, reason: "weight/scales for '\(modulePath)' must be 2D")
            }
            let outDim = weight.shape[0]
            let inDim = weight.shape[1] * 8
            guard isUInt32DType(weight.dtype), isUInt8DType(scales.dtype),
                  outDim > 0, inDim > 0,
                  inDim.isMultiple(of: ExternalMACaQManifestParser.mxfp4GroupSize),
                  inDim.isMultiple(of: spec.effectiveHadamardBlock),
                  scales.shape == [outDim, inDim / ExternalMACaQManifestParser.mxfp4GroupSize] else {
                throw .modelConfigurationInvalid(path: path, reason: "incompatible MXFP4 shape or dtype for '\(modulePath)'")
            }
            if spec.hasT {
                let pre = tensors["\(base).t"] ?? tensors["\(base).pre_scale"]
                guard let pre, pre.shape == [inDim] else {
                    throw .modelConfigurationInvalid(path: path, reason: "missing or invalid '\(modulePath).t'")
                }
            }
        }
    }

    public static func validateHuaweiDiffusersTensors(
        _ tensors: [String: ExternalMACaQTensorShape],
        manifest: HuaweiDiffusersMACaQManifest,
        path: String = "model.safetensors"
    ) throws(BasaltError) {
        for (layerPath, spec) in manifest.layers.sorted(by: { $0.key < $1.key }) {
            guard let packed = tensors["\(layerPath).W_packed"],
                  isUInt8DType(packed.dtype), packed.shape == [spec.outFeatures, spec.inFeatures / 2],
                  let scales = tensors["\(layerPath).W_scales"],
                  isUInt8DType(scales.dtype), scales.shape == [spec.outFeatures, spec.inFeatures / ExternalMACaQManifestParser.mxfp4GroupSize],
                  let preScale = tensors["\(layerPath).pre_scale"], preScale.shape == [spec.inFeatures],
                  let bInvT = tensors["\(layerPath).B_inv_T"], bInvT.shape == [spec.blockSize, spec.blockSize] else {
                throw .modelConfigurationInvalid(path: path, reason: "missing or malformed tensors for '\(layerPath)'")
            }
            if spec.bias {
                guard let bias = tensors["\(layerPath).bias"], bias.shape == [spec.outFeatures] else {
                    throw .modelConfigurationInvalid(path: path, reason: "missing or malformed bias for '\(layerPath)'")
                }
            } else if tensors["\(layerPath).bias"] != nil {
                throw .modelConfigurationInvalid(path: path, reason: "unexpected bias tensor for '\(layerPath)'")
            }
            let down = tensors["\(layerPath).svd_down"]
            let up = tensors["\(layerPath).svd_up"]
            if spec.svdRank > 0 {
                guard let down, let up,
                      down.shape == [spec.svdRank, spec.inFeatures],
                      up.shape == [spec.outFeatures, spec.svdRank] else {
                    throw .modelConfigurationInvalid(path: path, reason: "missing or malformed SVD tensors for '\(layerPath)'")
                }
            } else if down != nil || up != nil {
                throw .modelConfigurationInvalid(path: path, reason: "unexpected SVD tensors for '\(layerPath)'")
            }
        }
    }

    private static func isUInt8DType(_ dtype: String) -> Bool {
        let norm = dtype.uppercased()
        return norm == "U8" || norm == "UINT8"
    }

    private static func isUInt32DType(_ dtype: String) -> Bool {
        let norm = dtype.uppercased()
        return norm == "U32" || norm == "UINT32"
    }
}

public enum ExternalMACaQNibbleRepack {
    public static func repackUInt8ToUInt32LittleEndian(
        _ bytes: Span<UInt8>,
        rows: Int,
        byteCols: Int
    ) throws(BasaltError) -> [UInt32] {
        guard rows > 0, byteCols > 0, byteCols.isMultiple(of: 4) else {
            throw .modelConfigurationInvalid(path: "W_packed", reason: "invalid packed byte geometry \(rows)x\(byteCols)")
        }
        let expected = rows.multipliedReportingOverflow(by: byteCols)
        guard !expected.overflow, bytes.count == expected.partialValue else {
            throw .modelConfigurationInvalid(path: "W_packed", reason: "W_packed count \(bytes.count) != \(rows)x\(byteCols)")
        }
        var words: [UInt32] = []
        words.reserveCapacity(bytes.count / 4)
        var i = 0
        while i < bytes.count {
            words.append(
                UInt32(bytes[i])
                    | (UInt32(bytes[i + 1]) << 8)
                    | (UInt32(bytes[i + 2]) << 16)
                    | (UInt32(bytes[i + 3]) << 24))
            i += 4
        }
        return words
    }

    public static func repackUInt8ToUInt32LittleEndian(
        _ bytes: [UInt8],
        rows: Int,
        byteCols: Int
    ) throws(BasaltError) -> [UInt32] {
        try repackUInt8ToUInt32LittleEndian(bytes.span, rows: rows, byteCols: byteCols)
    }

    public static func unpackUInt32ToUInt8LittleEndian(
        _ words: Span<UInt32>,
        rows: Int,
        wordCols: Int
    ) throws(BasaltError) -> [UInt8] {
        guard rows > 0, wordCols > 0 else {
            throw .modelConfigurationInvalid(path: "W_packed", reason: "invalid packed word geometry \(rows)x\(wordCols)")
        }
        let expected = rows.multipliedReportingOverflow(by: wordCols)
        guard !expected.overflow, words.count == expected.partialValue else {
            throw .modelConfigurationInvalid(path: "W_packed", reason: "packed U32 count \(words.count) != \(rows)x\(wordCols)")
        }
        var bytes: [UInt8] = []
        bytes.reserveCapacity(words.count * 4)
        var i = 0
        while i < words.count {
            let w = words[i]
            bytes.append(UInt8(truncatingIfNeeded: w))
            bytes.append(UInt8(truncatingIfNeeded: w >> 8))
            bytes.append(UInt8(truncatingIfNeeded: w >> 16))
            bytes.append(UInt8(truncatingIfNeeded: w >> 24))
            i += 1
        }
        return bytes
    }

    public static func unpackUInt32ToUInt8LittleEndian(
        _ words: [UInt32],
        rows: Int,
        wordCols: Int
    ) throws(BasaltError) -> [UInt8] {
        try unpackUInt32ToUInt8LittleEndian(words.span, rows: rows, wordCols: wordCols)
    }
}
