import Foundation

public struct LAMQMatrixDescriptor: Sendable, Codable, Equatable {
    public let bits: Int
    public let shape: [Int]
    public let outRot: Bool
    public let inSeed: Int
    public let family: String?

    enum CodingKeys: String, CodingKey { case bits, shape, family; case outRot = "out_rot", inSeed = "in_seed" }

    public init(bits: Int, shape: [Int], outRot: Bool, inSeed: Int, family: String? = nil) {
        (self.bits, self.shape, self.outRot, self.inSeed, self.family) = (bits, shape, outRot, inSeed, family)
    }

    public var isTrellis: Bool { family == "tr" }
    public var rows: Int { shape.count == 2 ? shape[0] : 0 }
    public var columns: Int { shape.count == 2 ? shape[1] : 0 }
    public var wordsPerRow: Int { ((columns + 31) / 32) * bits }
}

public struct LAMQTableBucketDescriptor: Sendable, Codable, Equatable {
    public var program: String
    public var kind: String
    public var rows: Int
    public var bits: Int?
    public var slices: Int?
    public var family: String?

    public init(program: String, kind: String, rows: Int, bits: Int? = nil, slices: Int? = nil, family: String? = nil) {
        (self.program, self.kind, self.rows, self.bits, self.slices, self.family) = (program, kind, rows, bits, slices, family)
    }

    public var isTrellis: Bool { family == "tr" }
}

public struct LAMQTableDescriptor: Sendable, Codable, Equatable {
    public let shape: [Int]
    public let block: Int
    public let buckets: [LAMQTableBucketDescriptor]

    public init(shape: [Int], block: Int, buckets: [LAMQTableBucketDescriptor]) {
        (self.shape, self.block, self.buckets) = (shape, block, buckets)
    }
}

public struct LAMQManifest: Sendable, Codable, Equatable {
    public static let manifestFileName = "lamq.json"
    public static let formatIdentifier = "lamq-1"

    public let format: String
    public let matrices: [String: LAMQMatrixDescriptor]
    public let tables: [String: LAMQTableDescriptor]
    public let denseWeights: Int?

    enum CodingKeys: String, CodingKey { case format, matrices, tables; case denseWeights = "dense weights" }

    public init(
        format: String = LAMQManifest.formatIdentifier,
        matrices: [String: LAMQMatrixDescriptor],
        tables: [String: LAMQTableDescriptor] = [:],
        denseWeights: Int? = nil
    ) {
        (self.format, self.matrices, self.tables, self.denseWeights) = (format, matrices, tables, denseWeights)
    }
}

public enum OpGraphTensorDType: String, Sendable, Codable, Equatable, CaseIterable {
    case f64 = "F64"
    case f32 = "F32"
    case f16 = "F16"
    case bf16 = "BF16"
    case u32 = "U32"
    case i32 = "I32"
    case i64 = "I64"
    case i16 = "I16"
    case u16 = "U16"
    case i8 = "I8"
    case u8 = "U8"
    case bool = "BOOL"

    public var byteWidth: Int {
        switch self {
        case .f64, .i64: 8
        case .f32, .u32, .i32: 4
        case .f16, .bf16, .i16, .u16: 2
        case .i8, .u8, .bool: 1
        }
    }
}

public struct OpGraphTensorSpec: Sendable, Codable, Equatable {
    public var dtype: OpGraphTensorDType
    public var shape: [Int]
    public var nbytes: Int
    public var offset: Int
    public var sha256: String
    public var aliasOf: String?

    enum CodingKeys: String, CodingKey { case dtype, shape, nbytes, offset, sha256; case aliasOf = "alias_of" }

    public init(dtype: OpGraphTensorDType, shape: [Int], nbytes: Int, offset: Int, sha256: String, aliasOf: String? = nil) {
        (self.dtype, self.shape, self.nbytes, self.offset, self.sha256, self.aliasOf) = (dtype, shape, nbytes, offset, sha256, aliasOf)
    }
}

public struct OpGraphGroupSpec: Sendable, Codable, Equatable {
    public var key: String
    public var kind: String
    public var bits: Int
    public var rows: Int
    public var columns: Int
    public var paddedColumns: Int
    public var stateBits: Int?
    public var startState: Int?

    enum CodingKeys: String, CodingKey {
        case key, kind, bits, rows, columns
        case paddedColumns = "padded_columns", stateBits = "state_bits", startState = "start_state"
    }

    public init(key: String, kind: String, bits: Int, rows: Int, columns: Int) {
        (self.key, self.kind, self.bits, self.rows, self.columns) = (key, kind, bits, rows, columns)
        self.paddedColumns = ((columns + 31) / 32) * 32
        self.stateBits = kind == "trellis" ? OpGraphPackedManifest.stateBits : nil
        self.startState = kind == "trellis" ? 0 : nil
    }
}

public struct OpGraphGroupedMatrixSpec: Sendable, Codable, Equatable {
    public var kind: String
    public var shape: [Int]
    public var signs: String
    public var groups: [OpGraphGroupSpec]

    public init(kind: String = "grouped", shape: [Int], signs: String, groups: [OpGraphGroupSpec]) {
        (self.kind, self.shape, self.signs, self.groups) = (kind, shape, signs, groups)
    }
}

public struct OpGraphMatrixBucket: Sendable, Codable, Equatable {
    public var rows: String
    public var matrix: OpGraphGroupedMatrixSpec?
    public var dense: String?

    public init(rows: String, matrix: OpGraphGroupedMatrixSpec? = nil, dense: String? = nil) {
        (self.rows, self.matrix, self.dense) = (rows, matrix, dense)
    }
}

public struct OpGraphMatrixSpec: Sendable, Codable, Equatable {
    public var kind: String
    public var shape: [Int]
    public var signs: String?
    public var groups: [OpGraphGroupSpec]?
    public var buckets: [OpGraphMatrixBucket]?

    public init(
        kind: String, shape: [Int], signs: String? = nil, groups: [OpGraphGroupSpec]? = nil, buckets: [OpGraphMatrixBucket]? = nil
    ) {
        (self.kind, self.shape, self.signs, self.groups, self.buckets) = (kind, shape, signs, groups, buckets)
    }
}

public struct OpGraphAssetSpec: Sendable, Codable, Equatable {
    public var bytes: Int
    public var sha256: String

    public init(bytes: Int, sha256: String) { (self.bytes, self.sha256) = (bytes, sha256) }
}

public struct OpGraphPackedManifest: Sendable, Codable, Equatable {
    public static let manifestFileName = "artifact.json"
    public static let blobFileName = "weights.bin"
    public static let formatIdentifier = "opgraph-packed-1"
    public static let stateBits = 12
    public static let tableEntries = 1 << 12

    public var format: String
    public var blob: String
    public var blobBytes: Int
    public var tensors: [String: OpGraphTensorSpec]
    public var matrices: [String: OpGraphMatrixSpec]?
    public var dense: [String]?
    public var aliases: [String: String]?
    public var selfContainedWeights: Bool?
    public var sourceModel: String?
    public var scalePrecision: String?
    public var assets: [String: OpGraphAssetSpec]?

    enum CodingKeys: String, CodingKey {
        case format, blob, tensors, matrices, dense, aliases, assets
        case blobBytes = "blob_bytes"
        case selfContainedWeights = "self_contained_weights"
        case sourceModel = "source_model"
        case scalePrecision = "scale_precision"
    }

    public init(
        blobBytes: Int,
        tensors: [String: OpGraphTensorSpec],
        matrices: [String: OpGraphMatrixSpec]? = nil,
        dense: [String]? = nil,
        aliases: [String: String]? = nil,
        assets: [String: OpGraphAssetSpec]? = nil
    ) {
        self.format = Self.formatIdentifier
        self.blob = Self.blobFileName
        self.blobBytes = blobBytes
        self.tensors = tensors
        self.matrices = matrices
        self.dense = dense
        self.aliases = aliases
        self.assets = assets
    }
}

public struct Inkling2PackedManifest: Sendable, Codable, Equatable {
    public static let manifestFileName = "manifest.json"
    public static let formatPrefix = "inkling2-packed"

    public var format: String
    public var packedTextGB: Double?
    public var fmtIds: [String: Int]?
    public var luts: [String]?

    enum CodingKeys: String, CodingKey {
        case format, luts
        case packedTextGB = "packed_text_gb"
        case fmtIds = "fmt_ids"
    }

    public init(format: String, packedTextGB: Double? = nil, fmtIds: [String: Int]? = nil, luts: [String]? = nil) {
        self.format = format
        self.packedTextGB = packedTextGB
        self.fmtIds = fmtIds
        self.luts = luts
    }
}

public struct Turbo4MTPDrafterSpec: Sendable, Codable, Equatable {
    public var file: String
    public var prefix: String

    public init(file: String, prefix: String) {
        self.file = file
        self.prefix = prefix
    }
}

public struct Turbo4LayerSpec: Sendable, Codable, Equatable {
    public var idx: Int
    public var isFA: Bool
    public var dnNormEps: Double?

    enum CodingKeys: String, CodingKey {
        case idx
        case isFA = "is_fa"
        case dnNormEps = "dn_norm_eps"
    }

    public init(idx: Int, isFA: Bool, dnNormEps: Double? = nil) {
        self.idx = idx
        self.isFA = isFA
        self.dnNormEps = dnNormEps
    }
}

public struct Turbo4PackedManifest: Sendable, Codable, Equatable {
    public static let manifestFileName = "manifest.json"
    public static let fallbackManifestFileName = "meta.json"
    public static let formatIdentifier = "turbo4-packed-1"

    public var format: String
    public var baseModel: String?
    public var bitsPerWeight: Double?
    public var groupSize: Int?
    public var vocabSize: Int?
    public var hiddenSize: Int?
    public var numHiddenLayers: Int?
    public var weightsFile: String?
    public var embedFile: String?
    public var ropeScale: Double?
    public var maxPositionEmbeddings: Int?
    public var defaultMtpMlx: String?
    public var defaultMtpCuda: String?
    public var defaultModeMlx: String?
    public var defaultModeCuda: String?
    public var mtpDrafters: [String: Turbo4MTPDrafterSpec]?
    public var layers: [Turbo4LayerSpec]?
    public var sha256: [String: String]?

    enum CodingKeys: String, CodingKey {
        case format, layers, sha256
        case baseModel = "base_model"
        case bitsPerWeight = "bits_per_weight"
        case groupSize = "group_size"
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers"
        case weightsFile = "weights_file"
        case embedFile = "embed_file"
        case ropeScale = "rope_scale"
        case maxPositionEmbeddings = "max_position_embeddings"
        case defaultMtpMlx = "default_mtp_mlx"
        case defaultMtpCuda = "default_mtp_cuda"
        case defaultModeMlx = "default_mode_mlx"
        case defaultModeCuda = "default_mode_cuda"
        case mtpDrafters = "mtp_drafters"
    }

    public init(
        format: String = Turbo4PackedManifest.formatIdentifier,
        baseModel: String? = nil,
        bitsPerWeight: Double? = nil,
        vocabSize: Int? = nil,
        mtpDrafters: [String: Turbo4MTPDrafterSpec]? = nil,
        layers: [Turbo4LayerSpec]? = nil
    ) {
        self.format = format
        self.baseModel = baseModel
        self.bitsPerWeight = bitsPerWeight
        self.vocabSize = vocabSize
        self.mtpDrafters = mtpDrafters
        self.layers = layers
    }
}

public enum LAMQExternalFormat: Sendable, Equatable {
    case lamq1(LAMQManifest)
    case opgraphPacked1(OpGraphPackedManifest)
    case inkling2Packed(Inkling2PackedManifest)
    case inkling2SplitV2(manifest: Inkling2PackedManifest?, split: LAMQFlashSplitManifest)
    case turbo4Packed1(Turbo4PackedManifest)
    case none

    public var formatLabel: String? {
        switch self {
        case .lamq1(let m): m.format
        case .opgraphPacked1(let m): m.format
        case .inkling2Packed(let m): m.format
        case .inkling2SplitV2(_, let s): s.format ?? LAMQFlashSplitManifest.v2FormatIdentifier
        case .turbo4Packed1(let m): m.format
        case .none: nil
        }
    }
}

public enum LAMQFormatDetector {
    public static func detectFormat(in directory: URL) throws(BasaltError) -> LAMQExternalFormat {
        let artifactData = try readOptionalContainedFile(directory.appending(component: OpGraphPackedManifest.manifestFileName), under: directory)
        var manifestData = try readOptionalContainedFile(directory.appending(component: Inkling2PackedManifest.manifestFileName), under: directory)
        if manifestData == nil {
            manifestData = try readOptionalContainedFile(directory.appending(component: Turbo4PackedManifest.fallbackManifestFileName), under: directory)
        }
        let splitData = try readOptionalContainedFile(directory.appending(component: LAMQFlashSplitManifest.manifestFileName), under: directory)
        let lamqData = try readOptionalContainedFile(directory.appending(component: LAMQManifest.manifestFileName), under: directory)
        return try detectFormat(
            artifactData: artifactData, manifestData: manifestData, splitData: splitData, lamqData: lamqData, directoryPath: directory.path
        )
    }

    public static func detectFormat(
        artifactData: Data?,
        manifestData: Data?,
        splitData: Data?,
        lamqData: Data?,
        directoryPath: String = "."
    ) throws(BasaltError) -> LAMQExternalFormat {
        if let artifactData {
            return .opgraphPacked1(try parseOpGraphManifest(data: artifactData, path: "\(directoryPath)/\(OpGraphPackedManifest.manifestFileName)"))
        }
        if let splitData {
            let split = try LAMQFlashSplitManifest.parse(data: splitData, path: "\(directoryPath)/\(LAMQFlashSplitManifest.manifestFileName)")
            var packed: Inkling2PackedManifest?
            if let manifestData {
                packed = try parseOptionalInkling2Packed(data: manifestData, path: "\(directoryPath)/\(Inkling2PackedManifest.manifestFileName)")
            }
            return .inkling2SplitV2(manifest: packed, split: split)
        }
        if let manifestData, let detected = try parseManifestFormat(data: manifestData, path: "\(directoryPath)/\(Inkling2PackedManifest.manifestFileName)") {
            return detected
        }
        if let lamqData {
            return .lamq1(try parseLAMQManifest(data: lamqData, path: "\(directoryPath)/\(LAMQManifest.manifestFileName)"))
        }
        return .none
    }

    private static func readOptionalContainedFile(_ fileURL: URL, under directory: URL) throws(BasaltError) -> Data? {
        guard FileManager.default.fileExists(atPath: fileURL.path) else { return nil }
        return try HubPathContainment.readContainedFile(fileURL, under: directory)
    }
}

extension LAMQFormatDetector {
    public static func parseLAMQManifest(data: Data, path: String = LAMQManifest.manifestFileName) throws(BasaltError) -> LAMQManifest {
        _ = try decodeJSONObject(data, path: path)
        let decoded: LAMQManifest
        do { decoded = try JSONDecoder().decode(LAMQManifest.self, from: data) }
        catch { throw .modelConfigurationInvalid(path: path, reason: "invalid lamq.json: \(error.localizedDescription)") }
        guard decoded.format == LAMQManifest.formatIdentifier else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported lamq format '\(decoded.format)'")
        }
        try validateLAMQEntries(decoded, path: path)
        return decoded
    }

    private static func validateLAMQEntries(_ decoded: LAMQManifest, path: String) throws(BasaltError) {
        for (name, spec) in decoded.matrices {
            guard (1 ... 8).contains(spec.bits), spec.shape.count == 2, spec.rows > 0, spec.columns > 0,
                  spec.family == nil || spec.family == "lm" || spec.family == "tr" else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid matrix spec '\(name)' in lamq.json")
            }
        }
        for (name, table) in decoded.tables {
            guard table.shape.count == 2, table.shape[0] > 0, table.shape[1] > 0, table.block > 0 else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid table spec '\(name)' in lamq.json")
            }
            for bucket in table.buckets {
                let validKind = bucket.kind == "dense" || (bucket.kind == "lm" && (1 ... 8).contains(bucket.bits ?? 0) && (bucket.slices ?? 1) > 0)
                guard bucket.rows >= 0, validKind else {
                    throw .modelConfigurationInvalid(path: path, reason: "invalid table bucket in '\(name)'")
                }
            }
        }
    }

    public static func parseOpGraphManifest(data: Data, path: String = OpGraphPackedManifest.manifestFileName) throws(BasaltError) -> OpGraphPackedManifest {
        let root = try decodeJSONObject(data, path: path)
        guard let fmt = root["format"] as? String, fmt == OpGraphPackedManifest.formatIdentifier else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported opgraph artifact format")
        }
        let decoded: OpGraphPackedManifest
        do { decoded = try JSONDecoder().decode(OpGraphPackedManifest.self, from: data) }
        catch { throw .modelConfigurationInvalid(path: path, reason: "invalid artifact.json: \(error.localizedDescription)") }
        _ = try decoded.validateLayout(path: path)
        return decoded
    }

    public static func parseTurbo4Manifest(data: Data, path: String = Turbo4PackedManifest.manifestFileName) throws(BasaltError) -> Turbo4PackedManifest {
        _ = try decodeJSONObject(data, path: path)
        let decoded: Turbo4PackedManifest
        do { decoded = try JSONDecoder().decode(Turbo4PackedManifest.self, from: data) }
        catch { throw .modelConfigurationInvalid(path: path, reason: "invalid turbo4 manifest: \(error.localizedDescription)") }
        guard decoded.format == Turbo4PackedManifest.formatIdentifier else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported turbo4 format '\(decoded.format)'")
        }
        if let embedFile = decoded.embedFile, !isSafeRelativeFilename(embedFile) {
            throw .modelConfigurationInvalid(path: path, reason: "unsafe turbo4 embed_file '\(embedFile)'")
        }
        if let drafters = decoded.mtpDrafters {
            for (name, spec) in drafters where !isSafeRelativeFilename(spec.file) {
                throw .modelConfigurationInvalid(path: path, reason: "unsafe drafter file '\(spec.file)' for '\(name)'")
            }
        }
        return decoded
    }

    public static func parseInkling2PackedManifest(data: Data, path: String = Inkling2PackedManifest.manifestFileName) throws(BasaltError) -> Inkling2PackedManifest {
        _ = try decodeJSONObject(data, path: path)
        let decoded: Inkling2PackedManifest
        do { decoded = try JSONDecoder().decode(Inkling2PackedManifest.self, from: data) }
        catch { throw .modelConfigurationInvalid(path: path, reason: "invalid inkling2-packed manifest: \(error.localizedDescription)") }
        guard decoded.format.hasPrefix(Inkling2PackedManifest.formatPrefix) else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported inkling2-packed format '\(decoded.format)'")
        }
        return decoded
    }

    private static func parseOptionalInkling2Packed(data: Data, path: String) throws(BasaltError) -> Inkling2PackedManifest? {
        let root = try decodeJSONObject(data, path: path)
        guard let fmt = root["format"] as? String, fmt.hasPrefix(Inkling2PackedManifest.formatPrefix) else { return nil }
        return try parseInkling2PackedManifest(data: data, path: path)
    }

    private static func parseManifestFormat(data: Data, path: String) throws(BasaltError) -> LAMQExternalFormat? {
        let root = try decodeJSONObject(data, path: path)
        guard let fmt = root["format"] as? String else { return nil }
        if fmt.hasPrefix(Inkling2PackedManifest.formatPrefix) {
            return .inkling2Packed(try parseInkling2PackedManifest(data: data, path: path))
        }
        if fmt.hasPrefix("turbo4-packed") {
            return .turbo4Packed1(try parseTurbo4Manifest(data: data, path: path))
        }
        return nil
    }

    static func decodeJSONObject(_ data: Data, path: String) throws(BasaltError) -> [String: Any] {
        guard let object = try? JSONSerialization.jsonObject(with: data), let dict = object as? [String: Any] else {
            throw .modelConfigurationInvalid(path: path, reason: "manifest root must be a valid JSON object")
        }
        return dict
    }

    static func isSafeRelativeFilename(_ name: String) -> Bool {
        !name.isEmpty && !name.contains("/") && !name.contains("\\") && !name.contains("\0") && name != "." && name != ".."
    }

    static func isValidLowerHexSHA256(_ value: String) -> Bool {
        value.count == 64 && value.unicodeScalars.allSatisfy { (48 ... 57).contains($0.value) || (97 ... 102).contains($0.value) }
    }
}

extension OpGraphPackedManifest {
    public func tableTensorNames() -> Set<String> {
        var names: Set<String> = []
        guard let matrices else { return names }
        for matrix in matrices.values {
            if matrix.kind == "grouped", let groups = matrix.groups {
                for group in groups { names.insert(group.key + ".table") }
            } else if matrix.kind == "table", let buckets = matrix.buckets {
                for bucket in buckets {
                    for group in bucket.matrix?.groups ?? [] { names.insert(group.key + ".table") }
                }
            }
        }
        return names
    }

    public func validateLayout(path: String = OpGraphPackedManifest.manifestFileName) throws(BasaltError) -> [String: String] {
        guard format == Self.formatIdentifier, blob == Self.blobFileName, blobBytes >= 0 else {
            throw .modelConfigurationInvalid(path: path, reason: "unsupported opgraph artifact header")
        }
        let tables = tableTensorNames()
        var owners: [String: String] = [:]
        var cursor = 0
        for name in tensors.keys.sorted() {
            guard let spec = tensors[name] else { continue }
            let expectedBytes = try checkedTensorBytes(spec: spec, name: name, path: path)
            guard expectedBytes == spec.nbytes, spec.offset >= 0, LAMQFormatDetector.isValidLowerHexSHA256(spec.sha256) else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid tensor descriptor '\(name)'")
            }
            if let owner = spec.aliasOf {
                try validateAlias(name: name, owner: owner, spec: spec, tables: tables, owners: owners, path: path)
                owners[name] = owner
            } else {
                guard spec.offset == cursor else {
                    throw .modelConfigurationInvalid(path: path, reason: "tensor '\(name)' offset \(spec.offset) != \(cursor)")
                }
                let (nextCursor, overflow) = cursor.addingReportingOverflow(spec.nbytes)
                guard !overflow else { throw .modelConfigurationInvalid(path: path, reason: "blob offset overflow at '\(name)'") }
                owners[name] = name
                cursor = nextCursor
            }
        }
        guard cursor == blobBytes else {
            throw .modelConfigurationInvalid(path: path, reason: "unaccounted blob bytes \(cursor) != \(blobBytes)")
        }
        try validateAssets(path: path)
        return owners
    }

    private func validateAlias(
        name: String, owner: String, spec: OpGraphTensorSpec, tables: Set<String>, owners: [String: String], path: String
    ) throws(BasaltError) {
        guard (matrices == nil || (tables.contains(name) && tables.contains(owner))),
              owners[owner] == owner,
              let anchor = tensors[owner],
              spec.dtype == anchor.dtype, spec.shape == anchor.shape,
              spec.nbytes == anchor.nbytes, spec.sha256 == anchor.sha256, spec.offset == anchor.offset else {
            throw .modelConfigurationInvalid(path: path, reason: "invalid table alias '\(name)' -> '\(owner)'")
        }
    }

    private func validateAssets(path: String) throws(BasaltError) {
        guard let assets else { return }
        for (assetName, asset) in assets {
            guard LAMQFormatDetector.isSafeRelativeFilename(assetName),
                  assetName != Self.manifestFileName, assetName != Self.blobFileName,
                  asset.bytes >= 0, LAMQFormatDetector.isValidLowerHexSHA256(asset.sha256) else {
                throw .modelConfigurationInvalid(path: path, reason: "invalid asset descriptor '\(assetName)'")
            }
        }
    }

    private func checkedTensorBytes(spec: OpGraphTensorSpec, name: String, path: String) throws(BasaltError) -> Int {
        var elements = 1
        for dim in spec.shape {
            guard dim >= 0 else { throw .modelConfigurationInvalid(path: path, reason: "negative shape dim in '\(name)'") }
            let (prod, ov) = elements.multipliedReportingOverflow(by: dim)
            guard !ov else { throw .modelConfigurationInvalid(path: path, reason: "shape overflow in '\(name)'") }
            elements = prod
        }
        let (bytes, ov) = elements.multipliedReportingOverflow(by: spec.dtype.byteWidth)
        guard !ov else { throw .modelConfigurationInvalid(path: path, reason: "byte size overflow in '\(name)'") }
        return bytes
    }
}
