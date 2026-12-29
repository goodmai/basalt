import BasaltCore
import Darwin
import Foundation
import MLX

public struct CalePLETensorFormat: Sendable, Codable, Equatable {
    public let bits: Int
    public let mode: QuantizationMode
    public let weightDType: String
    public let scalesDType: String
    public let biasesDType: String?

    public static let packedU32BF16 = CalePLETensorFormat()

    public init(
        bits: Int = 4, mode: QuantizationMode = .affine,
        weightDType: String = "U32", scalesDType: String = "BF16", biasesDType: String? = "BF16"
    ) {
        self.bits = bits; self.mode = mode; self.weightDType = weightDType
        self.scalesDType = scalesDType; self.biasesDType = biasesDType
    }
}

public struct CalePLEStoreMetadata: Sendable, Codable, Equatable {
    public let tablePrefix: String?
    public let layerID: Int?
    public let shardRowCounts: [Int]?

    public init(tablePrefix: String? = nil, layerID: Int? = nil, shardRowCounts: [Int]? = nil) {
        self.tablePrefix = tablePrefix; self.layerID = layerID; self.shardRowCounts = shardRowCounts
    }
}

public struct CalePLEStoreDescriptor: Sendable, Codable, Equatable {
    public static let defaultFilename = "ple-store.json"
    public static let maxDescriptorBytes = 16 * 1_048_576

    public let shards: [String]
    public let rowCount: Int
    public let packedWidth: Int
    public let groupSize: Int
    public let format: CalePLETensorFormat
    public let metadata: CalePLEStoreMetadata

    public var bits: Int { format.bits }
    public var mode: QuantizationMode { format.mode }
    public var weightDType: String { format.weightDType }
    public var scalesDType: String { format.scalesDType }
    public var biasesDType: String? { format.biasesDType }
    public var tablePrefix: String? { metadata.tablePrefix }
    public var layerID: Int? { metadata.layerID }
    public var shardRowCounts: [Int]? { metadata.shardRowCounts }

    public var embedDim: Int {
        guard bits > 0 else { return 0 }
        let (totalBits, overflow) = packedWidth.multipliedReportingOverflow(by: 32)
        return (!overflow && totalBits > 0 && totalBits.isMultiple(of: bits)) ? (totalBits / bits) : 0
    }

    public var groupCount: Int {
        let dim = embedDim
        return (dim > 0 && groupSize > 0 && dim.isMultiple(of: groupSize)) ? (dim / groupSize) : 0
    }

    public var quantization: NGramQuantization { NGramQuantization(groupSize: groupSize, bits: bits, mode: mode) }

    public var rowWeightBytes: Int {
        guard packedWidth > 0 else { return 0 }
        let (bytes, overflow) = packedWidth.multipliedReportingOverflow(by: DType.uint32.size)
        return overflow ? 0 : bytes
    }

    public var rowScalesBytes: Int {
        let count = groupCount
        guard count > 0, let dtype = Self.parseDType(scalesDType) else { return 0 }
        let (bytes, overflow) = count.multipliedReportingOverflow(by: dtype.size)
        return overflow ? 0 : bytes
    }

    public var rowBiasesBytes: Int {
        let count = groupCount
        guard count > 0, let dtype = biasesDType.flatMap(Self.parseDType) else { return 0 }
        let (bytes, overflow) = count.multipliedReportingOverflow(by: dtype.size)
        return overflow ? 0 : bytes
    }

    public var rowTotalBytes: Int {
        let (ws, ov1) = rowWeightBytes.addingReportingOverflow(rowScalesBytes)
        let (all, ov2) = ws.addingReportingOverflow(rowBiasesBytes)
        return (ov1 || ov2) ? 0 : all
    }

    public init(
        shards: [String], rowCount: Int, packedWidth: Int, groupSize: Int,
        format: CalePLETensorFormat = .packedU32BF16, metadata: CalePLEStoreMetadata = CalePLEStoreMetadata()
    ) {
        self.shards = shards; self.rowCount = rowCount; self.packedWidth = packedWidth
        self.groupSize = groupSize; self.format = format; self.metadata = metadata
    }

    enum CodingKeys: String, CodingKey {
        case shards, shardFiles = "shard_files", rowCount = "row_count", totalRows = "total_rows"
        case packedWidth = "packed_width", packedU32Width = "packed_u32_width", groupSize = "group_size"
        case bits, mode, weightDType = "weight_dtype", scalesDType = "scales_dtype", biasesDType = "biases_dtype"
        case tablePrefix = "table_prefix", layerID = "layer_id", shardRowCounts = "shard_row_counts"
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        shards = try Self.decodeRequired([String].self, primary: .shards, fallback: .shardFiles, in: c)
        rowCount = try Self.decodeRequired(Int.self, primary: .rowCount, fallback: .totalRows, in: c)
        packedWidth = try Self.decodeRequired(Int.self, primary: .packedWidth, fallback: .packedU32Width, in: c)
        groupSize = try c.decode(Int.self, forKey: .groupSize)
        format = try Self.decodeFormat(from: c)
        metadata = CalePLEStoreMetadata(
            tablePrefix: try c.decodeIfPresent(String.self, forKey: .tablePrefix),
            layerID: try c.decodeIfPresent(Int.self, forKey: .layerID),
            shardRowCounts: try c.decodeIfPresent([Int].self, forKey: .shardRowCounts)
        )
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(shards, forKey: .shards); try c.encode(rowCount, forKey: .rowCount)
        try c.encode(packedWidth, forKey: .packedWidth); try c.encode(groupSize, forKey: .groupSize)
        try c.encode(bits, forKey: .bits); try c.encode(mode.rawValue, forKey: .mode)
        try c.encode(weightDType, forKey: .weightDType); try c.encode(scalesDType, forKey: .scalesDType)
        try c.encode(biasesDType, forKey: .biasesDType); try c.encodeIfPresent(tablePrefix, forKey: .tablePrefix)
        try c.encodeIfPresent(layerID, forKey: .layerID); try c.encodeIfPresent(shardRowCounts, forKey: .shardRowCounts)
    }
}

extension CalePLEStoreDescriptor {
    private static func decodeRequired<T: Decodable>(
        _ type: T.Type, primary: CodingKeys, fallback: CodingKeys, in c: KeyedDecodingContainer<CodingKeys>
    ) throws -> T {
        if let value = try c.decodeIfPresent(type, forKey: primary) { return value }
        if let value = try c.decodeIfPresent(type, forKey: fallback) { return value }
        let context = DecodingError.Context(codingPath: c.codingPath, debugDescription: "missing '\(primary.stringValue)'")
        throw DecodingError.keyNotFound(primary, context)
    }

    private static func decodeFormat(from c: KeyedDecodingContainer<CodingKeys>) throws -> CalePLETensorFormat {
        let rawMode = (try c.decodeIfPresent(String.self, forKey: .mode) ?? "affine").lowercased()
        guard let mode = QuantizationMode(rawValue: rawMode) else {
            throw DecodingError.dataCorruptedError(forKey: .mode, in: c, debugDescription: "unsupported mode '\(rawMode)'")
        }
        let defaultBits = mode == .mxfp8 ? 8 : 4
        let bits = try c.decodeIfPresent(Int.self, forKey: .bits) ?? defaultBits
        let weightDType = try c.decodeIfPresent(String.self, forKey: .weightDType) ?? "U32"
        let scalesDType = try c.decodeIfPresent(String.self, forKey: .scalesDType) ?? (mode == .affine ? "BF16" : "U8")
        let biasesDType: String?
        if c.contains(.biasesDType) { biasesDType = try c.decodeIfPresent(String.self, forKey: .biasesDType) }
        else { biasesDType = mode == .affine ? scalesDType : nil }
        return CalePLETensorFormat(bits: bits, mode: mode, weightDType: weightDType, scalesDType: scalesDType, biasesDType: biasesDType)
    }

    public static func decode(from data: Data, path: String = defaultFilename) throws(BasaltError) -> CalePLEStoreDescriptor {
        let decoded: CalePLEStoreDescriptor
        do { decoded = try JSONDecoder().decode(CalePLEStoreDescriptor.self, from: data) } catch {
            throw invalid("invalid ple-store.json: \(error.localizedDescription)", path: path)
        }
        return try decoded.validated()
    }

    public static func load(from directory: URL, filename: String = defaultFilename) throws(BasaltError) -> CalePLEStoreDescriptor {
        guard HubPathContainment.isSafePathComponent(filename) else { throw invalid("descriptor filename escapes root", path: filename) }
        let canonicalRoot = try canonicalRootDirectory(directory)
        let prefix = canonicalRoot.path.hasSuffix("/") ? canonicalRoot.path : canonicalRoot.path + "/"
        let fileURL = try resolveStrictContainedRegularFile(relativePath: filename, under: canonicalRoot, rootPrefix: prefix)
        let data: Data
        do throws(BasaltError) {
            data = try PosixIO.readRegularFile(path: fileURL.path, maxBytes: maxDescriptorBytes, allowSymlinks: false)
        } catch { throw invalid(error.localizedDescription, path: fileURL.path) }
        return try decode(from: data, path: fileURL.path)
    }

    public func validated() throws(BasaltError) -> CalePLEStoreDescriptor {
        try validateShardList(); try validateGeometryAndTypes(); return self
    }

    public func validateRowIndex(_ row: Int) throws(BasaltError) {
        guard row >= 0, row < rowCount else { throw .inferenceError("cale ple store: row \(row) out of bounds 0..<\(rowCount)") }
    }

    public func validateRowIndices(_ indices: [Int]) throws(BasaltError) { for row in indices { try validateRowIndex(row) } }

    public func resolveContainedShardURLs(in rootDirectory: URL) throws(BasaltError) -> [URL] {
        _ = try validated()
        let canonicalRoot = try Self.canonicalRootDirectory(rootDirectory)
        let prefix = canonicalRoot.path.hasSuffix("/") ? canonicalRoot.path : canonicalRoot.path + "/"
        var urls: [URL] = []
        urls.reserveCapacity(shards.count)
        for relativePath in shards {
            urls.append(try Self.resolveStrictContainedRegularFile(relativePath: relativePath, under: canonicalRoot, rootPrefix: prefix))
        }
        return urls
    }

    public func openRowStore(in rootDirectory: URL, config: NGramRowStoreConfig? = nil) throws(BasaltError) -> NGramRowStore {
        try NGramRowStore(calePLEStore: self, rootDirectory: rootDirectory, config: config)
    }
}

extension CalePLEStoreDescriptor {
    fileprivate static func invalid(_ reason: String, path: String = defaultFilename) -> BasaltError {
        .modelConfigurationInvalid(path: path, reason: reason)
    }

    private func validateShardList() throws(BasaltError) {
        guard !shards.isEmpty else { throw Self.invalid("shard list is empty") }
        var seen: Set<String> = []
        for shard in shards {
            try Self.validateRelativeShardPath(shard)
            guard seen.insert(shard).inserted else { throw Self.invalid("duplicate shard '\(shard)'", path: shard) }
        }
        guard let counts = shardRowCounts else { return }
        guard counts.count == shards.count else { throw Self.invalid("shard_row_counts count mismatch") }
        var sum = 0
        for count in counts {
            guard count > 0 else { throw Self.invalid("shard row count must be positive") }
            let (next, ov) = sum.addingReportingOverflow(count)
            guard !ov else { throw Self.invalid("shard row count overflow") }
            sum = next
        }
        guard sum == rowCount else { throw Self.invalid("shard_row_counts sum mismatch") }
    }

    private func validateModeQuantization() throws(BasaltError) {
        switch mode {
        case .affine:
            let validBits: Set<Int> = [2, 3, 4, 6, 8]
            let validGroups: Set<Int> = [32, 64, 128]
            guard validBits.contains(bits), validGroups.contains(groupSize) else {
                throw Self.invalid("affine requires bits in [2,3,4,6,8] and group_size in [32,64,128]")
            }
        case .mxfp4:
            guard bits == 4, groupSize == 32 else {
                throw Self.invalid("mxfp4 requires bits == 4 and group_size == 32")
            }
        case .mxfp8:
            guard bits == 8, groupSize == 32 else {
                throw Self.invalid("mxfp8 requires bits == 8 and group_size == 32")
            }
        case .nvfp4:
            throw Self.invalid("nvfp4 mode unsupported for CALE PLE store")
        }
    }

    private func validateGeometryAndTypes() throws(BasaltError) {
        guard rowCount > 0, packedWidth > 0, groupSize > 0, bits > 0, bits <= 8, (layerID ?? 0) >= 0 else {
            throw Self.invalid("invalid row_count, packed_width, group_size, bits, or layer_id")
        }
        try validateModeQuantization()
        guard Self.parseDType(weightDType) == .uint32 else { throw Self.invalid("requires U32 weights") }
        let scalesDT = try resolvedScalesDType()
        let biasesDT = try resolvedBiasesDType()
        let (totalBits, ovBits) = packedWidth.multipliedReportingOverflow(by: 32)
        guard !ovBits, totalBits > 0, totalBits.isMultiple(of: bits) else { throw Self.invalid("packed_width misaligned with \(bits)-bit rows") }
        let dim = totalBits / bits
        guard dim > 0, dim.isMultiple(of: groupSize) else { throw Self.invalid("embed_dim \(dim) not divisible by group_size \(groupSize)") }
        let groups = dim / groupSize
        let (wB, ovW) = packedWidth.multipliedReportingOverflow(by: DType.uint32.size)
        let (sB, ovS) = groups.multipliedReportingOverflow(by: scalesDT.size)
        let bP = biasesDT.map { groups.multipliedReportingOverflow(by: $0.size) } ?? (partialValue: 0, overflow: false)
        let (ws, ovWS) = wB.addingReportingOverflow(sB)
        let (_, ovAll) = ws.addingReportingOverflow(bP.partialValue)
        guard !ovW, !ovS, !bP.overflow, !ovWS, !ovAll else { throw Self.invalid("row byte stride overflow") }
    }

    func resolvedScalesDType() throws(BasaltError) -> DType {
        guard let dtype = Self.parseDType(scalesDType) else { throw Self.invalid("unsupported scales_dtype '\(scalesDType)'") }
        let valid = mode == .affine ? (dtype == .bfloat16 || dtype == .float16 || dtype == .float32) : (dtype == .uint8)
        guard valid else { throw Self.invalid("incompatible scales_dtype '\(scalesDType)'") }
        return dtype
    }

    func resolvedBiasesDType() throws(BasaltError) -> DType? {
        if mode == .affine {
            guard let biasesDType, let dtype = Self.parseDType(biasesDType), dtype == Self.parseDType(scalesDType) else {
                throw Self.invalid("affine biases_dtype must match scales_dtype")
            }
            return dtype
        }
        guard biasesDType == nil else { throw Self.invalid("\(mode.rawValue) must not declare biases_dtype") }
        return nil
    }

    static func validateRelativeShardPath(_ rawPath: String) throws(BasaltError) {
        guard !rawPath.isEmpty, !rawPath.hasPrefix("/"), !rawPath.hasSuffix("/"),
              !rawPath.hasPrefix("~"), !rawPath.contains("\\"), !rawPath.contains("\0") else {
            throw invalid("shard path must be a clean relative path", path: rawPath)
        }
        let segments = rawPath.split(separator: "/", omittingEmptySubsequences: false)
        for segment in segments where !HubPathContainment.isSafePathComponent(String(segment)) {
            throw invalid("shard path contains unsafe segment", path: rawPath)
        }
        let leaf = String(segments.last ?? "")
        guard leaf.lowercased().hasSuffix(".safetensors"), leaf.count > ".safetensors".count else {
            throw invalid("shard must be a .safetensors file", path: rawPath)
        }
    }

    static func canonicalRootDirectory(_ directory: URL) throws(BasaltError) -> URL {
        guard directory.isFileURL, let canonical = HubPathContainment.canonicalPath(directory.path),
              PosixIO.isDirectory(path: canonical) else { throw invalid("root directory missing or invalid", path: directory.path) }
        return URL(fileURLWithPath: canonical, isDirectory: true)
    }

    static func resolveStrictContainedRegularFile(relativePath: String, under canonicalRoot: URL, rootPrefix: String) throws(BasaltError) -> URL {
        var candidate = canonicalRoot
        for segment in relativePath.split(separator: "/", omittingEmptySubsequences: false) {
            candidate = candidate.appending(component: String(segment))
        }
        guard HubPathContainment.hasRealIntermediateDirectories(candidate, under: canonicalRoot),
              let info = PosixIO.lstat(path: candidate.path), (info.st_mode & S_IFMT) == S_IFREG,
              let canonicalFile = HubPathContainment.canonicalPath(candidate.path), canonicalFile.hasPrefix(rootPrefix) else {
            throw invalid("file '\(relativePath)' missing or escapes root", path: relativePath)
        }
        return URL(fileURLWithPath: canonicalFile)
    }

    static func parseDType(_ name: String) -> DType? {
        switch name.uppercased() {
        case "U32": .uint32
        case "U8": .uint8
        case "BF16": .bfloat16
        case "F16": .float16
        case "F32": .float32
        default: nil
        }
    }
}

extension NGramRowStore {
    private struct CaleFlatKeys {
        let weight: String, scales: String, biases: String, globalScale: String
        let expectedScalesDT: DType
        let expectedBiasesDT: DType?
    }

    private static func normalizedTablePrefix(_ raw: String) -> String {
        raw.hasSuffix(".") ? String(raw.dropLast()) : raw
    }

    private static func resolveCaleConfig(
        _ config: NGramRowStoreConfig?, descriptor: CalePLEStoreDescriptor, root: URL
    ) throws(BasaltError) -> NGramRowStoreConfig {
        guard var resolved = config else {
            return NGramRowStoreConfig(tablePrefix: descriptor.tablePrefix, quantization: descriptor.quantization, layerID: descriptor.layerID ?? 2)
        }
        if let requested = resolved.quantization, requested != descriptor.quantization {
            throw .modelConfigurationInvalid(path: root.path, reason: "config quantization disagrees with ple-store.json")
        }
        if let descPrefix = descriptor.tablePrefix, let reqPrefix = resolved.tablePrefix,
           normalizedTablePrefix(reqPrefix) != normalizedTablePrefix(descPrefix)
        {
            throw .modelConfigurationInvalid(path: root.path, reason: "config tablePrefix disagrees with ple-store.json")
        }
        resolved.quantization = descriptor.quantization
        if resolved.tablePrefix == nil { resolved.tablePrefix = descriptor.tablePrefix }
        return resolved
    }

    private static func openContainedSafetensorsShard(at url: URL) throws(BasaltError) -> SafetensorsShard {
        let fd = try PosixIO.openRegularReadOnly(path: url.path, allowSymlinks: false)
        let size = try fd.stat().st_size
        let shard = try SafetensorsShard(url: url, handle: FileHandle(fileDescriptor: fd.rawValue, closeOnDealloc: false), size: size, checkPayload: true)
        fd.close()
        return shard
    }

    private static func detectFlatCaleWeightKey(in shards: [SafetensorsShard], explicitPrefix: String?) -> String? {
        guard let first = shards.first else { return nil }
        if let explicitPrefix, !explicitPrefix.isEmpty {
            let trimmed = explicitPrefix.hasSuffix(".") ? String(explicitPrefix.dropLast()) : explicitPrefix
            let candidate = "\(trimmed).weight"
            return shards.allSatisfy { $0.entries[candidate] != nil } ? candidate : nil
        }
        if shards.allSatisfy({ $0.entries["weight"] != nil }) { return "weight" }
        let firstWeights = first.entries.keys.filter { $0.hasSuffix(".weight") }
        guard firstWeights.count == 1, let candidate = firstWeights.first, shards.allSatisfy({ $0.entries[candidate] != nil }) else { return nil }
        return (shards.count > 1 || !ModelFitAnalyzer.isSSDResidentPLEKey(candidate)) ? candidate : nil
    }

    private static func buildFlatCaleIndex(
        shards: [SafetensorsShard], weightKey: String, descriptor: CalePLEStoreDescriptor
    ) throws(BasaltError) -> NGramTableIndex {
        let base = weightKey == "weight" ? "" : String(weightKey.dropLast(".weight".count))
        let keys = CaleFlatKeys(
            weight: weightKey, scales: base.isEmpty ? "scales" : "\(base).scales",
            biases: base.isEmpty ? "biases" : "\(base).biases", globalScale: base.isEmpty ? "global_scale" : "\(base).global_scale",
            expectedScalesDT: try descriptor.resolvedScalesDType(), expectedBiasesDT: try descriptor.resolvedBiasesDType()
        )
        var spans: [NGramShardSpan] = []
        spans.reserveCapacity(shards.count)
        var runningRows = 0
        for (fileIndex, shard) in shards.enumerated() {
            let span = try parseFlatShardSpan(shard: shard, fileIndex: fileIndex, rowStart: runningRows, keys: keys, descriptor: descriptor)
            let (nextRows, ov) = runningRows.addingReportingOverflow(span.rowCount)
            guard !ov else { throw .inferenceError("cale ple store: row count overflow") }
            spans.append(span); runningRows = nextRows
        }
        return NGramTableIndex(
            tablePrefix: base.isEmpty ? "cale_ple" : base, totalRows: runningRows, embedDim: descriptor.embedDim,
            weightCols: descriptor.packedWidth, groupCount: descriptor.groupCount,
            weightDType: .uint32, scalesDType: keys.expectedScalesDT, biasesDType: keys.expectedBiasesDT,
            quantization: descriptor.quantization, rowWeightBytes: descriptor.rowWeightBytes,
            rowScalesBytes: descriptor.rowScalesBytes, rowBiasesBytes: descriptor.rowBiasesBytes, shards: spans
        )
    }

    private static func parseFlatShardSpan(
        shard: SafetensorsShard, fileIndex: Int, rowStart: Int, keys: CaleFlatKeys, descriptor: CalePLEStoreDescriptor
    ) throws(BasaltError) -> NGramShardSpan {
        guard shard.entries[keys.globalScale] == nil else { throw .inferenceError("cale ple store: global_scale unsupported") }
        let weight = try parseCaleTensor2D(shard: shard, key: keys.weight)
        let scales = try parseCaleTensor2D(shard: shard, key: keys.scales)
        guard weight.dtype == .uint32, weight.cols == descriptor.packedWidth,
              scales.dtype == keys.expectedScalesDT, scales.rows == weight.rows, scales.cols == descriptor.groupCount else {
            throw .inferenceError("cale ple store: tensor shape/dtype mismatch")
        }
        var biasesOffset: Int64?
        if let expectedBiasesDT = keys.expectedBiasesDT {
            let biases = try parseCaleTensor2D(shard: shard, key: keys.biases)
            guard biases.dtype == expectedBiasesDT, biases.rows == weight.rows, biases.cols == descriptor.groupCount else {
                throw .inferenceError("cale ple store: biases mismatch")
            }
            biasesOffset = biases.offset
        } else if shard.entries[keys.biases] != nil { throw .inferenceError("cale ple store: unexpected biases tensor") }
        return NGramShardSpan(
            logicalShard: fileIndex, rowStart: rowStart, rowCount: weight.rows,
            weightFileIndex: fileIndex, weightOffset: weight.offset, scalesFileIndex: fileIndex, scalesOffset: scales.offset,
            biasesFileIndex: biasesOffset == nil ? nil : fileIndex, biasesOffset: biasesOffset
        )
    }

    private static func parseCaleTensor2D(shard: SafetensorsShard, key: String) throws(BasaltError) -> (rows: Int, cols: Int, dtype: DType, offset: Int64) {
        guard let entry = shard.entries[key] as? [String: Any],
              let dtypeName = entry["dtype"] as? String, let dtype = CalePLEStoreDescriptor.parseDType(dtypeName),
              let shape = entry["shape"] as? [Int], shape.count == 2, shape[0] > 0, shape[1] > 0,
              let span = shard.span(of: key) else { throw .inferenceError("cale ple store: invalid 2D tensor '\(key)'") }
        let (elements, ov1) = Int64(shape[0]).multipliedReportingOverflow(by: Int64(shape[1]))
        let (expectedBytes, ov2) = elements.multipliedReportingOverflow(by: Int64(dtype.size))
        guard !ov1, !ov2, span.length == expectedBytes else { throw .inferenceError("cale ple store: byte length mismatch for '\(key)'") }
        return (shape[0], shape[1], dtype, span.offset)
    }
}

extension NGramRowStore {
    private static func validateCaleTableIndex(_ index: NGramTableIndex, against descriptor: CalePLEStoreDescriptor, shardCount: Int) throws(BasaltError) {
        let expectedScales = try descriptor.resolvedScalesDType()
        let expectedBiases = try descriptor.resolvedBiasesDType()
        guard index.totalRows == descriptor.rowCount, index.weightCols == descriptor.packedWidth,
              index.weightDType == .uint32, index.groupCount == descriptor.groupCount,
              index.embedDim == descriptor.embedDim, index.scalesDType == expectedScales,
              index.biasesDType == expectedBiases, index.quantization == descriptor.quantization else {
            throw .inferenceError("cale ple store: shard index disagrees with ple-store.json")
        }
        if let expectedRows = descriptor.shardRowCounts {
            guard index.shards.count == expectedRows.count, zip(index.shards, expectedRows).allSatisfy({ $0.rowCount == $1 }) else {
                throw .inferenceError("cale ple store: shard row counts disagree with ple-store.json")
            }
        }
        var cursor = 0
        for span in index.shards {
            let validFiles = span.weightFileIndex >= 0 && span.weightFileIndex < shardCount
                && (span.scalesFileIndex.map { $0 >= 0 && $0 < shardCount } ?? true)
                && (span.biasesFileIndex.map { $0 >= 0 && $0 < shardCount } ?? true)
            let (next, ov) = cursor.addingReportingOverflow(span.rowCount)
            guard !ov, span.rowStart == cursor, span.rowCount > 0, validFiles else {
                throw .inferenceError("cale ple store: invalid shard span")
            }
            cursor = next
        }
        guard cursor == descriptor.rowCount else { throw .inferenceError("cale ple store: total span rows mismatch") }
    }

    public convenience init(calePLEStore descriptor: CalePLEStoreDescriptor, rootDirectory: URL, config: NGramRowStoreConfig? = nil) throws(BasaltError) {
        let validated = try descriptor.validated()
        let effectiveConfig = try Self.resolveCaleConfig(config, descriptor: validated, root: rootDirectory)
        let resolvedURLs = try validated.resolveContainedShardURLs(in: rootDirectory)
        var parsedShards: [SafetensorsShard] = []
        parsedShards.reserveCapacity(resolvedURLs.count)
        for url in resolvedURLs { parsedShards.append(try Self.openContainedSafetensorsShard(at: url)) }
        let tableIndex: NGramTableIndex
        if let flatKey = Self.detectFlatCaleWeightKey(in: parsedShards, explicitPrefix: effectiveConfig.tablePrefix) {
            tableIndex = try Self.buildFlatCaleIndex(shards: parsedShards, weightKey: flatKey, descriptor: validated)
        } else {
            tableIndex = try Self.buildIndex(from: parsedShards, config: effectiveConfig)
        }
        try Self.validateCaleTableIndex(tableIndex, against: validated, shardCount: resolvedURLs.count)
        try self.init(preindexed: tableIndex, urls: resolvedURLs, config: effectiveConfig)
    }

    public convenience init(
        calePLEStoreDirectory directory: URL,
        descriptorFilename: String = CalePLEStoreDescriptor.defaultFilename,
        config: NGramRowStoreConfig? = nil
    ) throws(BasaltError) {
        let descriptor = try CalePLEStoreDescriptor.load(from: directory, filename: descriptorFilename)
        try self.init(calePLEStore: descriptor, rootDirectory: directory, config: config)
    }
}
