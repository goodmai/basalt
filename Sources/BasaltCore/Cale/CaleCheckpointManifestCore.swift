import Darwin
import Foundation

public enum CaleFormatKind: String, Sendable, Codable, Equatable, CaseIterable {
    case cartridgeMLXv1 = "cale_cartridge_mlx_v1"
    case coldStandaloneRCMBF16v2 = "cale_cold_standalone_rcm_bf16_v2"
    public static func resolve(_ raw: String) -> CaleFormatKind? {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines) {
        case "cale_cartridge_mlx_v1", "cale_standalone_mlx_v1": .cartridgeMLXv1
        case "cale_cold_standalone_rcm_bf16_v2": .coldStandaloneRCMBF16v2
        default: nil
        }
    }
}

public struct CaleManifestValidationIssue: Sendable, Codable, Equatable {
    public enum Code: String, Sendable, Codable, Equatable, CaseIterable {
        case unsupportedFormat, invalidJSON, emptyWeightFiles, pathTraversal, symlinkEscape
        case missingFile, invalidLayerCount, invalidLayerType, invalidDropLayers, pleForbidden
        case invalidPLEStore, invalidBucketWidths, invalidBucketExpertCounts
        case invalidRemapIndex, invalidActiveMaskShape, invalidQuantFormat, offsetOverflow, duplicateLayerIndex
    }
    public let code: Code
    public let field, message: String
    public init(code: Code, field: String, message: String) { self.code = code; self.field = field; self.message = message }
}

public enum CaleManifestError: Error, LocalizedError, Sendable, Equatable {
    case invalidJSON(String)
    case validationFailed([CaleManifestValidationIssue])
    case ioError(String)
    public var errorDescription: String? {
        switch self {
        case .invalidJSON(let reason): "Cale manifest JSON is invalid: \(reason)."
        case .validationFailed(let issues): "Cale manifest validation failed: \(issues.map { "\($0.code.rawValue)[\($0.field)]: \($0.message)" }.joined(separator: "; "))."
        case .ioError(let reason): "Cale manifest I/O error: \(reason)."
        }
    }
}

public struct CaleQuantFormat: Sendable, Codable, Equatable {
    private static let fixedBits: [String: Int] = ["mxfp4": 4, "mxfp8": 8, "nvfp4": 4, "bf16": 16, "fp16": 16, "fp32": 32]
    private static let fixedGroup: [String: Int] = ["mxfp4": 32, "mxfp8": 32, "nvfp4": 16]
    public let mode: String
    public let bits, groupSize: Int?
    enum CodingKeys: String, CodingKey { case mode, bits, groupSize = "group_size" }
    public init(mode: String, bits: Int? = nil, groupSize: Int? = nil) { self.mode = mode.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(); self.bits = bits; self.groupSize = groupSize }
    public static func parse(_ spec: String) -> CaleQuantFormat? {
        let parts = spec.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().split(separator: ":", omittingEmptySubsequences: false).map(String.init)
        if parts.count == 1, let b = fixedBits[parts[0]] { return CaleQuantFormat(mode: parts[0], bits: b, groupSize: fixedGroup[parts[0]]) }
        guard parts.count == 3, let b = Int(parts[1]), let g = Int(parts[2]) else { return nil }
        let fmt = CaleQuantFormat(mode: parts[0], bits: b, groupSize: g)
        return fmt.isValid ? fmt : nil
    }
    public var isValid: Bool {
        if mode == "affine" { return bits.map { [2, 3, 4, 5, 6, 8].contains($0) } == true && groupSize.map { [32, 64, 128].contains($0) } == true }
        guard let b = Self.fixedBits[mode] else { return false }
        return (bits ?? b) == b && groupSize == Self.fixedGroup[mode]
    }
    public var canonicalSpec: String { if let bits, let groupSize { "\(mode):\(bits):\(groupSize)" } else { mode } }
    public init(from decoder: Decoder) throws {
        if let single = try? decoder.singleValueContainer(), let raw = try? single.decode(String.self) { self = Self.parse(raw) ?? CaleQuantFormat(mode: raw); return }
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self = CaleQuantFormat(mode: try c.decode(String.self, forKey: .mode), bits: try c.decodeIfPresent(Int.self, forKey: .bits), groupSize: try c.decodeIfPresent(Int.self, forKey: .groupSize))
    }
}

public struct CaleLayerBucketSpec: Sendable, Codable, Equatable {
    public let layerIndex: Int
    public let bucketWidths, bucketExpertCounts: [Int]
    public let guFormat, dnFormat: CaleQuantFormat
    public var remap, activeMaskShapes: [[Int]]?
    public var declaredBucketCount, numExperts: Int?
    public var layerKey: String { CaleRawCoreSpec.layerKey(layerIndex) }
    public init(layerIndex: Int, bucketWidths: [Int], bucketExpertCounts: [Int], guFormat: CaleQuantFormat, dnFormat: CaleQuantFormat, remap: [[Int]]? = nil) { self.layerIndex = layerIndex; self.bucketWidths = bucketWidths; self.bucketExpertCounts = bucketExpertCounts; self.guFormat = guFormat; self.dnFormat = dnFormat; self.remap = remap }
}

public struct CaleTensorRange: Sendable, Codable, Equatable {
    private static let dtypeWidths: [String: UInt64] = ["U8": 1, "I8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2, "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8]
    public let file, dtype: String
    public let offset: UInt64
    public let shape: [Int]
    public init(file: String, offset: UInt64, dtype: String, shape: [Int]) { self.file = file; self.offset = offset; self.dtype = dtype; self.shape = shape }
    public var byteLength: UInt64? {
        guard !shape.isEmpty, var total = Self.dtypeWidths[dtype.uppercased()] else { return nil }
        for dim in shape { guard dim > 0 else { return nil }; let (next, ov) = total.multipliedReportingOverflow(by: UInt64(dim)); if ov { return nil }; total = next }
        return total
    }
    public var endOffset: UInt64? { byteLength.flatMap { let (end, ov) = offset.addingReportingOverflow($0); return ov ? nil : end } }
}

public struct CalePLEShardRange: Sendable, Codable, Equatable {
    public let rowStart, rowCount: UInt64
    public let weight: CaleTensorRange
    public let scales, biases: CaleTensorRange?
    enum CodingKeys: String, CodingKey { case rowStart = "row_start", rowCount = "row_count", weight, scales, biases }
    public init(rowStart: UInt64, rowCount: UInt64, weight: CaleTensorRange, scales: CaleTensorRange? = nil, biases: CaleTensorRange? = nil) { self.rowStart = rowStart; self.rowCount = rowCount; self.weight = weight; self.scales = scales; self.biases = biases }
}

public struct CalePLEStoreSpec: Sendable, Codable, Equatable {
    public let version, rowWidth: Int
    public let sourceRoot: String
    public var layout: String
    public let rowCount: UInt64
    public let quantization: CaleQuantFormat?
    public let shards: [CalePLEShardRange]
    enum CodingKeys: String, CodingKey { case version, layout, quantization, shards, sourceRoot = "source_root", rowWidth = "row_width", rowCount = "row_count" }
    public init(version: Int = 2, sourceRoot: String = ".", rowWidth: Int, rowCount: UInt64, quantization: CaleQuantFormat? = nil, shards: [CalePLEShardRange]) { self.version = version; self.sourceRoot = sourceRoot; self.layout = "safetensors_ranges"; self.rowWidth = rowWidth; self.rowCount = rowCount; self.quantization = quantization; self.shards = shards }
}

public struct CaleModelTopology: Sendable, Codable, Equatable {
    public let numHiddenLayers: Int
    public let numExperts, hiddenSize: Int?
    public let layerTypes: [String]
    public let keptOrigLayers, dropLayers: [Int]
    public init(numHiddenLayers: Int, numExperts: Int? = nil, hiddenSize: Int? = nil, layerTypes: [String] = [], keptOrigLayers: [Int] = [], dropLayers: [Int] = []) { self.numHiddenLayers = numHiddenLayers; self.numExperts = numExperts; self.hiddenSize = hiddenSize; self.layerTypes = layerTypes; self.keptOrigLayers = keptOrigLayers; self.dropLayers = dropLayers }
}

public struct CaleCheckpointManifest: Sendable, Codable, Equatable {
    public let format: CaleFormatKind
    public var rawFormat: String
    public var alias: String?
    public let weightFiles: [String]
    public let topology: CaleModelTopology
    public let pleEnabled: Bool
    public let pleStore: CalePLEStoreSpec?
    public let layers: [CaleLayerBucketSpec]
    public var tensorByteOffsets: [String: UInt64]
    public var expectedFileByteSize: UInt64?
    package var rawCore: CaleRawCoreSpec?
    package var microJev: MicroJevCartridge?
    public init(format: CaleFormatKind, weightFiles: [String], topology: CaleModelTopology, pleEnabled: Bool = false, pleStore: CalePLEStoreSpec? = nil, layers: [CaleLayerBucketSpec] = []) { self.format = format; self.rawFormat = format.rawValue; self.weightFiles = weightFiles; self.topology = topology; self.pleEnabled = pleEnabled; self.pleStore = pleStore; self.layers = layers; self.tensorByteOffsets = [:] }
}

public enum CaleCheckpointManifestCore: Sendable {
    public static let maxManifestBytes = 16 * 1024 * 1024, maxPLEStoreBytes = 32 * 1024 * 1024
    public static let maxBucketsPerLayer = 64, maxBucketWidth = 16_384, maxExpertsPerLayer = 4_096, maxLayerCount = 512, maxPLERowWidth = 16_384
    public static let allowedLayerTypes: Set<String> = ["linear_attention", "full_attention", "indexed_attention"]
    public static func parse(manifestData: Data, pleStoreData: Data? = nil, checkpointRoot: URL? = nil, requireExistingFiles: Bool = false) throws(CaleManifestError) -> CaleCheckpointManifest {
        guard manifestData.count <= maxManifestBytes else { throw .invalidJSON("manifest exceeds \(maxManifestBytes) byte cap") }
        let pleStore = try decodePLEStore(pleStoreData)
        let (manifest, decodeIssues) = try decodeRawManifest(manifestData, pleStore: pleStore)
        let issues = decodeIssues + validate(manifest, checkpointRoot: checkpointRoot, requireExistingFiles: requireExistingFiles)
        if !issues.isEmpty { throw .validationFailed(issues) }
        return manifest
    }
    public static func load(from checkpointRoot: URL) throws(CaleManifestError) -> CaleCheckpointManifest {
        try loadSource(from: checkpointRoot).manifest
    }

    static func loadSource(
        from checkpointRoot: URL
    ) throws(CaleManifestError) -> (manifest: CaleCheckpointManifest, data: Data) {
        guard let rootCan = PosixIO.realpath(checkpointRoot.path), PosixIO.isDirectory(path: rootCan) else { throw .ioError("checkpoint root is not an accessible directory") }
        let entries: [String]
        do { entries = try FileManager.default.contentsOfDirectory(atPath: rootCan).sorted() }
        catch { throw .ioError("failed to list checkpoint root: \(error.localizedDescription)") }
        let manifestName = try discoverManifestName(in: entries)
        let manifestData = try readContainedFile(relativePath: manifestName, under: checkpointRoot, maxBytes: maxManifestBytes)
        var pleData: Data?
        if entries.contains("ple-store.json") { pleData = try readContainedFile(relativePath: "ple-store.json", under: checkpointRoot, maxBytes: maxPLEStoreBytes) }
        let manifest = try parse(manifestData: manifestData, pleStoreData: pleData, checkpointRoot: checkpointRoot, requireExistingFiles: true)
        return (manifest, manifestData)
    }
    public static func validate(_ manifest: CaleCheckpointManifest, checkpointRoot: URL? = nil, requireExistingFiles: Bool = false) -> [CaleManifestValidationIssue] {
        var issues: [CaleManifestValidationIssue] = []
        let scope = PathScope(root: checkpointRoot, requireExisting: requireExistingFiles)
        validateHeader(manifest, scope: scope, issues: &issues)
        validateTopology(manifest, issues: &issues)
        validateLayers(manifest, issues: &issues)
        validatePLE(manifest, scope: scope, issues: &issues)
        return issues
    }
    public static func isSafeRelativePath(_ path: String, allowCurrentDirectory: Bool = false) -> Bool {
        if allowCurrentDirectory && path == "." { return true }
        guard !path.isEmpty, !path.hasPrefix("/"), !path.hasPrefix("~"), !path.contains("\\"),
              !path.unicodeScalars.contains(where: { $0.value < 0x20 || $0.value == 0x7F }) else { return false }
        let parts = path.split(separator: "/", omittingEmptySubsequences: false)
        return !parts.isEmpty && parts.allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
    }
    public static func validateContainedPath(_ relativePath: String, under checkpointRoot: URL, requireRegularFile: Bool = true, requireExisting: Bool = false, allowCurrentDirectory: Bool = false) -> CaleManifestValidationIssue? {
        guard isSafeRelativePath(relativePath, allowCurrentDirectory: allowCurrentDirectory) else { return CaleManifestValidationIssue(code: .pathTraversal, field: relativePath, message: "unsafe relative path") }
        guard let rootCan = PosixIO.realpath(checkpointRoot.path), PosixIO.isDirectory(path: rootCan) else { return CaleManifestValidationIssue(code: .pathTraversal, field: relativePath, message: "unresolvable checkpoint root") }
        return (allowCurrentDirectory && relativePath == ".") ? nil : walkContained(relativePath, rootCanonical: rootCan, requireRegularFile: requireRegularFile, requireExisting: requireExisting)
    }
}

extension CaleCheckpointManifestCore {
    private struct PathScope: Sendable { let root: URL?; let requireExisting: Bool }
    private static func emit(_ cond: Bool, _ code: CaleManifestValidationIssue.Code, _ field: String, _ message: String, _ issues: inout [CaleManifestValidationIssue]) { if cond { issues.append(CaleManifestValidationIssue(code: code, field: field, message: message)) } }
    private static func walkContained(_ relativePath: String, rootCanonical: String, requireRegularFile: Bool, requireExisting: Bool) -> CaleManifestValidationIssue? {
        let prefix = rootCanonical.hasSuffix("/") ? rootCanonical : rootCanonical + "/", parts = relativePath.split(separator: "/").map(String.init)
        var cursor = URL(fileURLWithPath: rootCanonical)
        for (index, part) in parts.enumerated() {
            cursor = cursor.appending(component: part)
            var st = Darwin.stat()
            if Darwin.lstat(cursor.path, &st) != 0 { return (errno == ENOENT && !requireExisting) ? nil : CaleManifestValidationIssue(code: errno == ENOENT ? .missingFile : .pathTraversal, field: relativePath, message: "inaccessible path") }
            let kind = st.st_mode & S_IFMT
            if kind == S_IFLNK { return CaleManifestValidationIssue(code: .symlinkEscape, field: relativePath, message: "symlinks forbidden") }
            if kind != ((index == parts.count - 1 && requireRegularFile) ? S_IFREG : S_IFDIR) { return CaleManifestValidationIssue(code: .pathTraversal, field: relativePath, message: "non-regular entry") }
        }
        guard let resolved = PosixIO.realpath(cursor.path), resolved.hasPrefix(prefix) else { return CaleManifestValidationIssue(code: .symlinkEscape, field: relativePath, message: "path escapes root") }
        return nil
    }
    private static func checkPath(_ path: String, field: String, scope: PathScope, allowDot: Bool = false, issues: inout [CaleManifestValidationIssue]) {
        if let root = scope.root {
            if let hit = validateContainedPath(path, under: root, requireRegularFile: !allowDot, requireExisting: scope.requireExisting, allowCurrentDirectory: allowDot) {
                issues.append(CaleManifestValidationIssue(code: hit.code, field: field, message: hit.message))
            }
        } else { emit(!isSafeRelativePath(path, allowCurrentDirectory: allowDot), .pathTraversal, field, "unsafe relative path '\(path)'", &issues) }
    }
    private static func validateHeader(_ manifest: CaleCheckpointManifest, scope: PathScope, issues: inout [CaleManifestValidationIssue]) {
        emit(manifest.weightFiles.isEmpty, .emptyWeightFiles, "weight_files", "at least one weight file required", &issues)
        emit(manifest.format == .coldStandaloneRCMBF16v2 && manifest.weightFiles.count > 1, .emptyWeightFiles, "file", "rcm_bf16_v2 requires one safetensors file", &issues)
        for (i, path) in manifest.weightFiles.enumerated() { checkPath(path, field: "weight_files[\(i)]", scope: scope, issues: &issues) }
        guard let limit = manifest.expectedFileByteSize else { return }
        for key in manifest.tensorByteOffsets.keys.sorted() { emit((manifest.tensorByteOffsets[key] ?? 0) > limit, .offsetOverflow, "tensor_byte_offsets.\(key)", "offset exceeds file size \(limit)", &issues) }
    }
    private static func validateTopology(_ manifest: CaleCheckpointManifest, issues: inout [CaleManifestValidationIssue]) {
        let count = manifest.topology.numHiddenLayers, types = manifest.topology.layerTypes
        emit(count <= 0 || count > maxLayerCount, .invalidLayerCount, "num_hidden_layers", "layer count \(count) out of range", &issues)
        if let n = manifest.topology.numExperts {
            emit(!(1 ... maxExpertsPerLayer).contains(n), .invalidBucketExpertCounts, "num_experts", "expert count out of range", &issues)
        }
        if manifest.format == .coldStandaloneRCMBF16v2 || !types.isEmpty {
            emit(types.count != count, .invalidLayerType, "layer_types", "layer_types count != num_hidden_layers", &issues)
            for (i, kind) in types.enumerated() where !allowedLayerTypes.contains(kind) { emit(true, .invalidLayerType, "layer_types[\(i)]", "unsupported layer type '\(kind)'", &issues) }
        }
        validateDropSchedule(manifest.topology, count: count, issues: &issues)
    }
    private static func validateDropSchedule(_ topology: CaleModelTopology, count: Int, issues: inout [CaleManifestValidationIssue]) {
        var dropped: Set<Int> = []
        for idx in topology.dropLayers where !(0 ..< maxLayerCount).contains(idx) || !dropped.insert(idx).inserted { emit(true, .invalidDropLayers, "drop_layers", "invalid or duplicate drop layer \(idx)", &issues); break }
        let kept = topology.keptOrigLayers
        guard !kept.isEmpty else { return }
        emit(kept.count != count, .invalidDropLayers, "kept_orig_layers", "kept_orig_layers count != num_hidden_layers", &issues)
        for i in kept.indices where !(0 ..< maxLayerCount).contains(kept[i]) || (i > 0 && kept[i] <= kept[i - 1]) || dropped.contains(kept[i]) { emit(true, .invalidDropLayers, "kept_orig_layers[\(i)]", "kept_orig_layers invalid or overlaps drop_layers", &issues); break }
    }
    private static func validateLayers(_ manifest: CaleCheckpointManifest, issues: inout [CaleManifestValidationIssue]) {
        if manifest.format == .cartridgeMLXv1 && manifest.layers.allSatisfy({ $0.bucketWidths.isEmpty }) { emit(true, .invalidLayerCount, "layers", "cale_cartridge_mlx_v1 requires layer bucket specs", &issues); return }
        var seen: Set<Int> = []
        for spec in manifest.layers {
            emit(spec.layerIndex < 0 || !seen.insert(spec.layerIndex).inserted, .duplicateLayerIndex, spec.layerKey, "negative or duplicate layer index", &issues)
            emit(manifest.topology.numHiddenLayers > 0 && spec.layerIndex >= manifest.topology.numHiddenLayers, .invalidLayerCount, spec.layerKey, "layer index exceeds num_hidden_layers", &issues)
            validateLayerWidths(spec, format: manifest.format, issues: &issues)
            validateLayerCountsAndFormats(spec, manifest: manifest, issues: &issues)
            validateLayerRemap(spec, manifestExperts: manifest.topology.numExperts, issues: &issues)
            validateLayerMasks(spec, issues: &issues)
        }
    }
    private static func validateLayerWidths(_ spec: CaleLayerBucketSpec, format: CaleFormatKind, issues: inout [CaleManifestValidationIssue]) {
        let key = spec.layerKey, widths = spec.bucketWidths
        let explicitEmpty = format == .cartridgeMLXv1 && spec.declaredBucketCount == 0
        emit((widths.isEmpty && !explicitEmpty) || widths.count > maxBucketsPerLayer, .invalidBucketWidths, "\(key).bucket_widths", "bucket count out of range", &issues)
        if let declared = spec.declaredBucketCount { emit(declared != widths.count, .invalidBucketWidths, "\(key).n_buckets", "n_buckets != bucket_widths count", &issues) }
        for i in widths.indices where widths[i] <= 0 || widths[i] > maxBucketWidth || (i > 0 && widths[i] <= widths[i - 1]) {
            emit(true, .invalidBucketWidths, "\(key).bucket_widths[\(i)]", "widths must be > 0, <= \(maxBucketWidth), strictly ascending", &issues); break
        }
    }
    private static func validateLayerCountsAndFormats(_ spec: CaleLayerBucketSpec, manifest: CaleCheckpointManifest, issues: inout [CaleManifestValidationIssue]) {
        let key = spec.layerKey, cap = spec.numExperts ?? manifest.topology.numExperts ?? maxExpertsPerLayer
        let counts = spec.bucketExpertCounts
        let countsBad = counts.count != spec.bucketWidths.count || counts.count > maxBucketsPerLayer
            || !(1 ... maxExpertsPerLayer).contains(cap) || counts.contains { !(0 ... maxExpertsPerLayer).contains($0) }
            || counts.reduce(0, +) > cap
        emit(countsBad, .invalidBucketExpertCounts, "\(key).bucket_experts", "bucket expert counts out of bounds", &issues)
        let needBF16 = manifest.format == .coldStandaloneRCMBF16v2
        emit(!spec.guFormat.isValid || (needBF16 && spec.guFormat.mode != "bf16"), .invalidQuantFormat, "\(key).gu_fmt", "invalid gu_fmt '\(spec.guFormat.canonicalSpec)'", &issues)
        emit(!spec.dnFormat.isValid || (needBF16 && spec.dnFormat.mode != "bf16"), .invalidQuantFormat, "\(key).dn_fmt", "invalid dn_fmt '\(spec.dnFormat.canonicalSpec)'", &issues)
    }
    private static func validateLayerRemap(_ spec: CaleLayerBucketSpec, manifestExperts: Int?, issues: inout [CaleManifestValidationIssue]) {
        guard let remap = spec.remap else { return }
        guard remap.count == spec.bucketWidths.count else { emit(true, .invalidRemapIndex, "\(spec.layerKey).remap", "remap bucket count mismatch", &issues); return }
        let expectedLen = spec.numExperts ?? manifestExperts ?? remap.first?.count ?? 0
        var assigned: Set<Int> = []
        for b in remap.indices {
            let count = b < spec.bucketExpertCounts.count ? spec.bucketExpertCounts[b] : -1
            let row = remap[b]
            guard (1 ... maxExpertsPerLayer).contains(expectedLen), row.count == expectedLen,
                  registerRoutes(row, count: count, assigned: &assigned) else {
                emit(true, .invalidRemapIndex, "\(spec.layerKey).remap[\(b)]", "inconsistent or ambiguous expert routes", &issues)
                return
            }
        }
    }

    private static func registerRoutes(_ row: [Int], count: Int, assigned: inout Set<Int>) -> Bool {
        var local: Set<Int> = []
        for (donor, slot) in row.enumerated() where slot != -1 {
            guard slot >= 0, slot < count, assigned.insert(donor).inserted, local.insert(slot).inserted else { return false }
        }
        return local.count == count
    }
    private static func validateLayerMasks(_ spec: CaleLayerBucketSpec, issues: inout [CaleManifestValidationIssue]) {
        guard let shapes = spec.activeMaskShapes else { return }
        guard shapes.count == spec.bucketWidths.count else { emit(true, .invalidActiveMaskShape, "\(spec.layerKey).active", "active mask bucket count mismatch", &issues); return }
        for b in shapes.indices {
            let shape = shapes[b], count = b < spec.bucketExpertCounts.count ? spec.bucketExpertCounts[b] : -1
            let ok = (0 ... maxExpertsPerLayer).contains(count) && shape.count == 2
                && (shape[0] == count || shape[0] == count + 1) && shape[1] == spec.bucketWidths[b]
            emit(!ok, .invalidActiveMaskShape, "\(spec.layerKey).active[\(b)]", "active shape \(shape) mismatches width \(spec.bucketWidths[b])", &issues)
        }
    }
}

extension CaleCheckpointManifestCore {
    static func validatePackedPLE(_ manifest: CaleCheckpointManifest, under root: URL) throws(CaleManifestError) {
        var issues = [CaleManifestValidationIssue]()
        validatePLE(manifest, scope: PathScope(root: root, requireExisting: true), issues: &issues)
        if !issues.isEmpty { throw .validationFailed(issues) }
    }

    private static func validatePLE(_ manifest: CaleCheckpointManifest, scope: PathScope, issues: inout [CaleManifestValidationIssue]) {
        if manifest.format == .coldStandaloneRCMBF16v2 { emit(manifest.pleEnabled || manifest.pleStore != nil, .pleForbidden, "ple_enabled", "rcm_bf16_v2 requires PLE=OFF", &issues); return }
        guard let ple = manifest.pleStore else { return }
        emit(ple.version < 1 || ple.version > 2 || ple.layout != "safetensors_ranges", .invalidPLEStore, "ple.layout", "unsupported PLE version/layout", &issues)
        emit(ple.rowWidth <= 0 || ple.rowWidth > maxPLERowWidth || ple.rowCount == 0 || ple.shards.isEmpty, .invalidPLEStore, "ple.geometry", "invalid PLE dimensions", &issues)
        checkPath(ple.sourceRoot, field: "ple.source_root", scope: scope, allowDot: true, issues: &issues)
        if let quant = ple.quantization { emit(!quant.isValid, .invalidQuantFormat, "ple.quantization", "invalid PLE quantization", &issues) }
        validatePLEShards(ple, scope: scope, issues: &issues)
    }
    private static func validatePLEShards(_ ple: CalePLEStoreSpec, scope: PathScope, issues: inout [CaleManifestValidationIssue]) {
        var cursor: UInt64 = 0
        for (i, shard) in ple.shards.enumerated() {
            let (next, overflow) = shard.rowStart.addingReportingOverflow(shard.rowCount)
            if shard.rowCount == 0 || shard.rowStart != cursor || overflow { emit(true, .invalidPLEStore, "ple.shards[\(i)]", "non-contiguous or overflowing shard", &issues); break }
            cursor = next
            validatePLEShard(shard, index: i, ple: ple, scope: scope, issues: &issues)
        }
        emit(cursor != ple.rowCount, .invalidPLEStore, "ple.row_count", "shards cover \(cursor) rows != \(ple.rowCount)", &issues)
    }
    private static func validatePLEShard(_ shard: CalePLEShardRange, index: Int, ple: CalePLEStoreSpec, scope: PathScope, issues: inout [CaleManifestValidationIssue]) {
        let prefix = "ple.shards[\(index)]", rows = Int(exactly: shard.rowCount) ?? -1
        let wCols = expectedPLEWeightCols(rowWidth: ple.rowWidth, quant: ple.quantization, dtype: shard.weight.dtype)
        validateTensorRange(shard.weight, field: "\(prefix).weight", expectedShape: [rows, wCols ?? -1], pleRoot: ple.sourceRoot, scope: scope, issues: &issues)
        guard let quant = ple.quantization, let gs = quant.groupSize else { return }
        guard gs > 0, ple.rowWidth.isMultiple(of: gs) else { emit(true, .invalidPLEStore, "\(prefix).quantization", "row_width not divisible by group_size", &issues); return }
        let gCols = ple.rowWidth / gs
        if let s = shard.scales { validateTensorRange(s, field: "\(prefix).scales", expectedShape: [rows, gCols], pleRoot: ple.sourceRoot, scope: scope, issues: &issues) }
        else { emit(true, .invalidPLEStore, "\(prefix).scales", "missing scales", &issues) }
        if quant.mode == "affine" {
            if let b = shard.biases { validateTensorRange(b, field: "\(prefix).biases", expectedShape: [rows, gCols], pleRoot: ple.sourceRoot, scope: scope, issues: &issues) }
            else { emit(true, .invalidPLEStore, "\(prefix).biases", "missing biases", &issues) }
        }
    }
    private static func expectedPLEWeightCols(rowWidth: Int, quant: CaleQuantFormat?, dtype: String) -> Int? {
        guard (1 ... maxPLERowWidth).contains(rowWidth), quant?.isValid != false else { return nil }
        guard let quant, let bits = quant.bits, quant.groupSize != nil else { return rowWidth }
        let elemBits = dtype.uppercased() == "U32" ? 32 : (dtype.uppercased() == "U8" ? 8 : 0)
        return (elemBits > 0 && (rowWidth * bits).isMultiple(of: elemBits)) ? (rowWidth * bits) / elemBits : nil
    }
    private static func validateTensorRange(_ range: CaleTensorRange, field: String, expectedShape: [Int], pleRoot: String, scope: PathScope, issues: inout [CaleManifestValidationIssue]) {
        let before = issues.count
        let rel = (pleRoot == "." || !isSafeRelativePath(pleRoot)) ? range.file : "\(pleRoot)/\(range.file)"
        checkPath(range.file, field: "\(field).file", scope: PathScope(root: nil, requireExisting: false), issues: &issues)
        if scope.root != nil { checkPath(rel, field: "\(field).file", scope: scope, issues: &issues) }
        emit(range.shape != expectedShape || expectedShape.contains(where: { $0 <= 0 }), .invalidPLEStore, "\(field).shape", "shape \(range.shape) != \(expectedShape)", &issues)
        guard let end = range.endOffset else { emit(true, .offsetOverflow, "\(field).offset", "64-bit byte range overflow or unknown dtype", &issues); return }
        guard issues.count == before, isSafeRelativePath(pleRoot, allowCurrentDirectory: true) else { return }
        if let root = scope.root, scope.requireExisting, let rootCan = PosixIO.realpath(root.path) {
            var st = Darwin.stat()
            let full = rootCan + (rootCan.hasSuffix("/") ? "" : "/") + rel
            if Darwin.lstat(full, &st) == 0, (st.st_mode & S_IFMT) == S_IFREG, st.st_size >= 0, end > UInt64(st.st_size) {
                emit(true, .offsetOverflow, "\(field).offset", "end \(end) > file size \(st.st_size)", &issues)
            }
        }
    }
}

extension CaleCheckpointManifestCore {
    private struct RawManifest: Decodable {
        struct Spec: Decodable { let dropLayers: [Int]?; enum CodingKeys: String, CodingKey { case dropLayers = "drop_layers" } }
        struct TextConfig: Decodable {
            let numHiddenLayers, numExperts, hiddenSize: Int?; let layerTypes: [String]?; let keptOrigLayers, dropLayers: [Int]?
            enum CodingKeys: String, CodingKey { case numHiddenLayers = "num_hidden_layers", numExperts = "num_experts", hiddenSize = "hidden_size", layerTypes = "layer_types", keptOrigLayers = "kept_orig_layers", dropLayers = "drop_layers" }
        }
        struct Layer: Decodable {
            struct Stats: Decodable { let nBuckets: Int?; let bucketWidths, bucketExperts: [Int]?; enum CodingKeys: String, CodingKey { case nBuckets = "n_buckets", bucketWidths = "bucket_widths", bucketExperts = "bucket_experts" } }
            enum Remap: Decodable {
                case nested([[Int]]), flat([Int])
                init(from decoder: Decoder) throws {
                    let c = try decoder.singleValueContainer()
                    if let v = try? c.decode([[Int]].self) { self = .nested(v) } else { self = .flat(try c.decode([Int].self)) }
                }
                var rows: [[Int]] { switch self {
                case .nested(let v): v
                case .flat(let v): [v]
                } }
            }
            let nBuckets, numExperts: Int?; let guFmt, dnFmt: CaleQuantFormat?; let bucketWidths, bucketExperts: [Int]?
            let stats: Stats?; let remap: Remap?; let activeMaskShapes, activeShapes: [[Int]]?; let active: [[[Bool]]]?
            enum CodingKeys: String, CodingKey { case nBuckets = "n_buckets", guFmt = "gu_fmt", dnFmt = "dn_fmt", stats, remap, active, bucketWidths = "bucket_widths", bucketExperts = "bucket_experts", activeMaskShapes = "active_mask_shapes", activeShapes = "active_shapes", numExperts = "num_experts" }
        }
        let kind: String?
        let jev: MicroJevCartridge?
        let format, alias, file, quantization: String?; let moeShards, layerTypes: [String]?; let expectedFileByteSize: UInt64?; let pleEnabled: Bool?
        let numHiddenLayers, numExperts, hiddenSize: Int?; let keptOrigLayers, dropLayers: [Int]?; let spec: Spec?; let textConfig: TextConfig?
        let layers: [String: Layer]?; let coreKinds: [String: String]?; let coreLayerParams, tensorByteOffsets: [String: UInt64]?
        enum CodingKeys: String, CodingKey {
            case kind, jev
            case format, alias, file, quantization, spec, layers, moeShards = "moe_shards", pleEnabled = "ple_enabled", expectedFileByteSize = "expected_file_bytes"
            case numHiddenLayers = "num_hidden_layers", numExperts = "num_experts", hiddenSize = "hidden_size", layerTypes = "layer_types", keptOrigLayers = "kept_orig_layers", dropLayers = "drop_layers", textConfig = "text_config", coreKinds = "core_kinds", coreLayerParams = "core_layer_params", tensorByteOffsets = "tensor_byte_offsets"
        }
    }
    private static func decodePLEStore(_ data: Data?) throws(CaleManifestError) -> CalePLEStoreSpec? {
        guard let data else { return nil }
        guard data.count <= maxPLEStoreBytes else { throw .invalidJSON("ple-store.json exceeds \(maxPLEStoreBytes) byte cap") }
        do { return try JSONDecoder().decode(CalePLEStoreSpec.self, from: data) } catch { throw .invalidJSON("ple-store.json: \(error.localizedDescription)") }
    }
    private static func decodeRawManifest(_ data: Data, pleStore: CalePLEStoreSpec?) throws(CaleManifestError) -> (CaleCheckpointManifest, [CaleManifestValidationIssue]) {
        let raw: RawManifest
        do { raw = try JSONDecoder().decode(RawManifest.self, from: data) } catch { throw .invalidJSON(error.localizedDescription) }
        let rawFormat = raw.format ?? ""
        guard let format = CaleFormatKind.resolve(rawFormat) else { throw .validationFailed([CaleManifestValidationIssue(code: .unsupportedFormat, field: "format", message: "unsupported format '\(rawFormat)'")]) }
        var issues: [CaleManifestValidationIssue] = []
        let layers = decodeLayers(raw.layers, format: format, issues: &issues)
        let kept = raw.textConfig?.keptOrigLayers ?? raw.keptOrigLayers ?? []
        let drop = raw.dropLayers ?? raw.textConfig?.dropLayers ?? raw.spec?.dropLayers ?? inferDropLayers(from: kept)
        let numLayers = raw.textConfig?.numHiddenLayers ?? raw.numHiddenLayers ?? layers.count
        validateRawMetadata(raw, format: format, numLayers: numLayers, issues: &issues)
        let files = format == .coldStandaloneRCMBF16v2 ? (raw.file.map { [$0] } ?? []) : (raw.moeShards ?? [])
        let topology = CaleModelTopology(numHiddenLayers: numLayers, numExperts: raw.textConfig?.numExperts ?? raw.numExperts, hiddenSize: raw.textConfig?.hiddenSize ?? raw.hiddenSize, layerTypes: raw.textConfig?.layerTypes ?? raw.layerTypes ?? [], keptOrigLayers: kept, dropLayers: drop)
        var manifest = CaleCheckpointManifest(format: format, weightFiles: files, topology: topology, pleEnabled: raw.pleEnabled ?? (pleStore != nil), pleStore: pleStore, layers: layers)
        if let jev = raw.jev {
            guard raw.kind == "micro_jev", format == .cartridgeMLXv1 else {
                throw .invalidJSON("Micro-Jev requires a cartridge with kind micro_jev and jev metadata")
            }
            manifest.microJev = jev
        }
        manifest.rawFormat = rawFormat; manifest.alias = raw.alias; manifest.tensorByteOffsets = raw.tensorByteOffsets ?? [:]; manifest.expectedFileByteSize = raw.expectedFileByteSize
        if format == .coldStandaloneRCMBF16v2 {
            manifest.rawCore = try CaleRawCoreSpec.parse(data, topology: topology, kinds: raw.coreKinds, counts: raw.coreLayerParams, bucketed: raw.layers != nil)
        }
        return (manifest, issues)
    }
    private static func decodeLayers(_ rawLayers: [String: RawManifest.Layer]?, format: CaleFormatKind, issues: inout [CaleManifestValidationIssue]) -> [CaleLayerBucketSpec] {
        guard let rawLayers else { return [] }
        let fallback = format == .coldStandaloneRCMBF16v2 ? CaleQuantFormat(mode: "bf16", bits: 16) : CaleQuantFormat(mode: "")
        var specs: [CaleLayerBucketSpec] = []
        for key in rawLayers.keys.sorted() {
            guard let layer = rawLayers[key] else { continue }
            guard let idx = parseLayerKey(key) else { emit(true, .invalidLayerCount, "layers.\(key)", "invalid layer key '\(key)'", &issues); continue }
            let widths = layer.bucketWidths ?? layer.stats?.bucketWidths
            let counts = layer.bucketExperts ?? layer.stats?.bucketExperts
            if (layer.nBuckets ?? layer.stats?.nBuckets) == 0 && (widths == nil || counts == nil) {
                emit(true, .invalidBucketWidths, key, "zero buckets require explicit widths and counts", &issues)
            }
            var spec = CaleLayerBucketSpec(layerIndex: idx, bucketWidths: widths ?? [], bucketExpertCounts: counts ?? [], guFormat: layer.guFmt ?? fallback, dnFormat: layer.dnFmt ?? fallback, remap: layer.remap?.rows)
            spec.activeMaskShapes = layer.activeMaskShapes ?? layer.activeShapes ?? layer.active?.map { rows in guard let w = rows.first?.count else { return [0, 0] }; return rows.allSatisfy({ $0.count == w }) ? [rows.count, w] : [rows.count, -1] }
            spec.declaredBucketCount = layer.nBuckets ?? layer.stats?.nBuckets; spec.numExperts = layer.numExperts
            specs.append(spec)
        }
        specs.sort { $0.layerIndex < $1.layerIndex }
        return specs
    }
    private static func validateRawMetadata(_ raw: RawManifest, format: CaleFormatKind, numLayers: Int, issues: inout [CaleManifestValidationIssue]) {
        if format == .coldStandaloneRCMBF16v2, let quant = raw.quantization {
            let norm = quant.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            emit(norm != "none_pure_bf16" && norm != "bf16", .invalidQuantFormat, "quantization", "rcm_bf16_v2 requires pure bf16", &issues)
        }
        for key in (raw.coreKinds?.keys.sorted() ?? []) + (raw.coreLayerParams?.keys.sorted() ?? []) {
            guard let idx = parseLayerKey(key), idx < numLayers else { emit(true, .invalidLayerCount, key, "layer metadata key out of range", &issues); break }
        }
    }
    private static func parseLayerKey(_ key: String) -> Int? {
        guard key.hasPrefix("L"), key.count >= 2 else { return nil }
        let suffix = key.dropFirst()
        return (suffix.allSatisfy({ $0.isASCII && $0.isNumber }) ? Int(suffix) : nil).flatMap { $0 >= 0 ? $0 : nil }
    }
    private static func inferDropLayers(from kept: [Int]) -> [Int] {
        guard let maxIdx = kept.last, kept.count <= maxLayerCount, (0 ..< maxLayerCount).contains(maxIdx) else { return [] }
        for i in kept.indices where kept[i] < 0 || (i > 0 && kept[i] <= kept[i - 1]) { return [] }
        let keptSet = Set(kept)
        return (0 ... maxIdx).filter { !keptSet.contains($0) }
    }
    private static func discoverManifestName(in entries: [String]) throws(CaleManifestError) -> String {
        if entries.contains("core_meta.json") { return "core_meta.json" }
        if entries.contains("cartridge_meta.json") { return "cartridge_meta.json" }
        let manifests = entries.filter { $0.hasSuffix(".manifest.json") }
        if manifests.count == 1 { return manifests[0] }
        throw .validationFailed([CaleManifestValidationIssue(code: manifests.isEmpty ? .missingFile : .invalidJSON, field: "manifest", message: "expected one Cale manifest file")])
    }
    private static func readContainedFile(relativePath: String, under checkpointRoot: URL, maxBytes: Int) throws(CaleManifestError) -> Data {
        if let issue = validateContainedPath(relativePath, under: checkpointRoot, requireRegularFile: true, requireExisting: true) { throw .validationFailed([issue]) }
        guard let rootCan = PosixIO.realpath(checkpointRoot.path) else { throw .ioError("cannot canonicalize checkpoint root") }
        do throws(BasaltError) {
            var current = try PosixIO.openDirectory(path: rootCan, allowSymlinks: false)
            let parts = relativePath.split(separator: "/").map(String.init)
            for (i, part) in parts.enumerated() {
                let flags = i == parts.count - 1 ? (O_RDONLY | O_NONBLOCK) : (O_RDONLY | O_DIRECTORY | O_NONBLOCK)
                let next = try PosixIO.openAt(directory: current, name: part, flags: flags)
                current = next
            }
            return try current.readAll(maxBytes: maxBytes, path: relativePath)
        } catch { throw .ioError(error.localizedDescription) }
    }
}
