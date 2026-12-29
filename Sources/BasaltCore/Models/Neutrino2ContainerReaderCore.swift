import CryptoKit
import Darwin
import Foundation

public enum Neutrino2ContainerKind: String, Sendable, Codable, Equatable, CaseIterable {
    case fv51Mac1 = "FV51MAC1", feag3M01 = "FEAG3M01"
    public static let magicByteCount = 8
    public var magicBytes: [UInt8] { Array(rawValue.utf8) }
    public var supportedVersions: ClosedRange<UInt32> { self == .fv51Mac1 ? (1 ... 1) : (1 ... 2) }

    public init?(magicBytes: [UInt8]) {
        guard magicBytes.count == Self.magicByteCount,
              let text = String(bytes: magicBytes, encoding: .ascii),
              let matched = Self(rawValue: text) else { return nil }
        self = matched
    }
}

public enum Neutrino2ContainerError: Error, Sendable, Equatable, CustomStringConvertible {
    case truncated(expected: UInt64, actual: UInt64), invalidMagic(String)
    case unsupportedVersion(kind: Neutrino2ContainerKind, version: UInt32)
    case headerTooLarge(length: UInt64, limit: UInt64), malformedHeader(String), duplicateKey(String)
    case duplicateTensor(name: String), invalidTensorDescriptor(name: String, reason: String), offsetOverflow(name: String)
    case tensorOutOfBounds(name: String, offset: UInt64, end: UInt64, fileSize: UInt64)
    case missingTensor(String), tensorTooLarge(name: String, nbytes: UInt64, limit: UInt64)
    case pathTraversal(String), symlinkRejected(String), notRegularFile(String), ioFailure(name: String, reason: String)
    case invalidManifest(String), checksumMismatch(filename: String, expected: String, actual: String), invalidBudget(String)

    public var description: String { containerText ?? ioAndManifestText ?? "Neutrino-2 container error" }

    private var containerText: String? {
        switch self {
        case .truncated(let e, let a): "Neutrino-2 truncated: expected >= \(e) bytes, got \(a)"
        case .invalidMagic(let found): "Neutrino-2 invalid magic '\(found)'"
        case .unsupportedVersion(let k, let v): "Neutrino-2 \(k.rawValue) unsupported version \(v)"
        case .headerTooLarge(let l, let lim): "Neutrino-2 JSON header length \(l) exceeds \(lim) byte cap"
        case .malformedHeader(let r): "Neutrino-2 malformed header: \(r)"
        case .duplicateKey(let k): "Neutrino-2 JSON contains duplicate key '\(k)'"
        case .duplicateTensor(let n): "Neutrino-2 duplicate tensor '\(n)'"
        case .invalidTensorDescriptor(let n, let r): "Neutrino-2 tensor '\(n)' invalid: \(r)"
        case .offsetOverflow(let n): "Neutrino-2 tensor '\(n)' offset + nbytes overflows UInt64"
        case .tensorOutOfBounds(let n, let o, let e, let s): "Neutrino-2 tensor '\(n)' \(o)..<\(e) exceeds file size \(s)"
        default: nil
        }
    }

    private var ioAndManifestText: String? {
        switch self {
        case .missingTensor(let n): "Neutrino-2 missing tensor '\(n)'"
        case .tensorTooLarge(let n, let b, let l): "Neutrino-2 tensor '\(n)' size \(b) exceeds \(l) byte cap"
        case .pathTraversal(let p): "Neutrino-2 rejected path traversal '\(p)'"
        case .symlinkRejected(let p): "Neutrino-2 rejected symbolic link '\(p)'"
        case .notRegularFile(let p): "Neutrino-2 rejected non-regular file '\(p)'"
        case .ioFailure(let n, let r): "Neutrino-2 I/O failure on '\(n)': \(r)"
        case .invalidManifest(let r): "Neutrino-2 WEIGHTS_MANIFEST.json invalid: \(r)"
        case .checksumMismatch(let f, let e, let a): "Neutrino-2 SHA-256 mismatch on '\(f)': expected \(e), got \(a)"
        case .invalidBudget(let r): "Neutrino-2 budget invalid: \(r)"
        default: nil
        }
    }
}

public struct Neutrino2TensorDescriptor: Sendable, Codable, Equatable {
    public let name: String, dtype: String, shape: [Int], offset: UInt64, nbytes: UInt64
    public init(name: String, dtype: String, shape: [Int], offset: UInt64, nbytes: UInt64) {
        (self.name, self.dtype, self.shape, self.offset, self.nbytes) = (name, dtype, shape, offset, nbytes)
    }
    public func checkedEndOffset() throws(Neutrino2ContainerError) -> UInt64 {
        let (end, overflow) = offset.addingReportingOverflow(nbytes)
        guard !overflow else { throw .offsetOverflow(name: name) }
        return end
    }
}

public struct Neutrino2ContainerPrefix: Sendable, Codable, Equatable {
    public let kind: Neutrino2ContainerKind, version: UInt32, headerLength: UInt64, headerEndOffset: UInt64
    public init(kind: Neutrino2ContainerKind, version: UInt32, headerLength: UInt64, headerEndOffset: UInt64) {
        (self.kind, self.version, self.headerLength, self.headerEndOffset) = (kind, version, headerLength, headerEndOffset)
    }
}

public struct Neutrino2ContainerHeader: Sendable, Codable, Equatable {
    enum CodingKeys: String, CodingKey { case prefix, fileSize, tensors }
    public let prefix: Neutrino2ContainerPrefix, fileSize: UInt64, tensors: [Neutrino2TensorDescriptor]
    public var kind: Neutrino2ContainerKind { prefix.kind }
    public var version: UInt32 { prefix.version }
    public var headerLength: UInt64 { prefix.headerLength }
    public var headerEndOffset: UInt64 { prefix.headerEndOffset }
    public var tensorsByName: [String: Neutrino2TensorDescriptor] {
        Dictionary(tensors.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
    }

    public init(prefix: Neutrino2ContainerPrefix, fileSize: UInt64, tensors: [Neutrino2TensorDescriptor]) { (self.prefix, self.fileSize, self.tensors) = (prefix, fileSize, tensors) }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let (prefix, fileSize, tensors) = (
            try c.decode(Neutrino2ContainerPrefix.self, forKey: .prefix),
            try c.decode(UInt64.self, forKey: .fileSize),
            try c.decode([Neutrino2TensorDescriptor].self, forKey: .tensors)
        )
        var seen: Set<String> = []
        for entry in tensors where !seen.insert(entry.name).inserted {
            throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "duplicate tensor '\(entry.name)'"))
        }
        self.init(prefix: prefix, fileSize: fileSize, tensors: tensors)
    }

    public func tensor(named name: String) throws(Neutrino2ContainerError) -> Neutrino2TensorDescriptor {
        guard let entry = tensors.first(where: { $0.name == name }) else { throw .missingTensor(name) }
        return entry
    }

    public func readTensorBytes(named name: String, at fileURL: URL, under directory: URL? = nil, maxTensorBytes: UInt64 = Neutrino2ContainerReader.maxTensorReadByteLimit) throws(Neutrino2ContainerError) -> Data {
        try Neutrino2ContainerReader.readSlice(entry: try tensor(named: name), at: fileURL, under: directory, maxTensorBytes: maxTensorBytes)
    }
}

public enum Neutrino2ContainerReader: Sendable {
    public static let prefixByteCount: UInt64 = 20
    public static let maxHeaderByteLimit: UInt64 = 64 * 1024 * 1024
    public static let maxTensorReadByteLimit: UInt64 = 512 * 1024 * 1024

    public static func parsePrefix(
        _ raw: RawSpan, fileSize: UInt64, maxHeaderBytes: UInt64 = maxHeaderByteLimit
    ) throws(Neutrino2ContainerError) -> Neutrino2ContainerPrefix {
        let (cap, available) = (min(maxHeaderBytes, maxHeaderByteLimit), min(UInt64(raw.byteCount), fileSize))
        guard cap > 0 else { throw .headerTooLarge(length: 1, limit: 0) }
        guard available >= prefixByteCount else { throw .truncated(expected: prefixByteCount, actual: available) }
        let magic = (0 ..< Neutrino2ContainerKind.magicByteCount).map { raw.unsafeLoadUnaligned(fromByteOffset: $0, as: UInt8.self) }
        guard let kind = Neutrino2ContainerKind(magicBytes: magic) else { throw .invalidMagic(formatMagicBytes(magic)) }
        let version = UInt32(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: 8, as: UInt32.self))
        guard kind.supportedVersions.contains(version) else { throw .unsupportedVersion(kind: kind, version: version) }
        let headerLength = UInt64(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: 12, as: UInt64.self))
        guard headerLength > 0 else { throw .malformedHeader("JSON header length must be positive") }
        guard headerLength <= cap else { throw .headerTooLarge(length: headerLength, limit: cap) }
        let (headerEnd, overflow) = prefixByteCount.addingReportingOverflow(headerLength)
        guard !overflow else { throw .headerTooLarge(length: headerLength, limit: cap) }
        guard headerEnd <= fileSize else { throw .truncated(expected: headerEnd, actual: fileSize) }
        return Neutrino2ContainerPrefix(kind: kind, version: version, headerLength: headerLength, headerEndOffset: headerEnd)
    }

    public static func parseHeader(
        prefix rawPrefix: RawSpan, headerJSON: Data, fileSize: UInt64, maxHeaderBytes: UInt64 = maxHeaderByteLimit
    ) throws(Neutrino2ContainerError) -> Neutrino2ContainerHeader {
        let prefix = try parsePrefix(rawPrefix, fileSize: fileSize, maxHeaderBytes: maxHeaderBytes)
        guard UInt64(headerJSON.count) == prefix.headerLength else {
            throw .truncated(expected: prefix.headerEndOffset, actual: prefixByteCount + UInt64(headerJSON.count))
        }
        let tensors = try parseTensorDirectory(from: headerJSON, headerEndOffset: prefix.headerEndOffset, fileSize: fileSize)
        return Neutrino2ContainerHeader(prefix: prefix, fileSize: fileSize, tensors: tensors)
    }

    public static func readHeader(at fileURL: URL, under directory: URL? = nil, maxHeaderBytes: UInt64 = maxHeaderByteLimit) throws(Neutrino2ContainerError) -> Neutrino2ContainerHeader {
        let (parentDir, filename) = try splitContainedFileURL(fileURL, under: directory)
        return try readHeader(filename: filename, in: parentDir, maxHeaderBytes: maxHeaderBytes)
    }

    public static func readHeader(filename: String, in directory: URL, maxHeaderBytes: UInt64 = maxHeaderByteLimit) throws(Neutrino2ContainerError) -> Neutrino2ContainerHeader {
        let descriptor = try openRegularFile(filename: filename, in: directory)
        let (fileSize, _) = try statRegularFile(descriptor, filename: filename)
        guard fileSize >= prefixByteCount else { throw .truncated(expected: prefixByteCount, actual: fileSize) }
        let prefixBytes = try preadExact(from: descriptor, offset: 0, count: Int(prefixByteCount), filename: filename)
        let prefix = try parsePrefix(prefixBytes.span.bytes, fileSize: fileSize, maxHeaderBytes: maxHeaderBytes)
        guard let headerCount = Int(exactly: prefix.headerLength) else { throw .headerTooLarge(length: prefix.headerLength, limit: min(maxHeaderBytes, maxHeaderByteLimit)) }
        let jsonBytes = try preadExact(from: descriptor, offset: prefixByteCount, count: headerCount, filename: filename)
        let tensors = try parseTensorDirectory(from: Data(jsonBytes), headerEndOffset: prefix.headerEndOffset, fileSize: fileSize)
        return Neutrino2ContainerHeader(prefix: prefix, fileSize: fileSize, tensors: tensors)
    }

    public static func readTensorBytes(named name: String, at fileURL: URL, under directory: URL? = nil, maxHeaderBytes: UInt64 = maxHeaderByteLimit, maxTensorBytes: UInt64 = maxTensorReadByteLimit) throws(Neutrino2ContainerError) -> Data {
        try readHeader(at: fileURL, under: directory, maxHeaderBytes: maxHeaderBytes).readTensorBytes(named: name, at: fileURL, under: directory, maxTensorBytes: maxTensorBytes)
    }
}

extension Neutrino2ContainerReader {
    static func readSlice(
        entry: Neutrino2TensorDescriptor, at fileURL: URL, under directory: URL?, maxTensorBytes: UInt64
    ) throws(Neutrino2ContainerError) -> Data {
        let (parentDir, filename) = try splitContainedFileURL(fileURL, under: directory)
        let descriptor = try openRegularFile(filename: filename, in: parentDir)
        let (liveSize, _) = try statRegularFile(descriptor, filename: filename)
        let end = try entry.checkedEndOffset()
        guard end <= liveSize else { throw .tensorOutOfBounds(name: entry.name, offset: entry.offset, end: end, fileSize: liveSize) }
        guard entry.nbytes <= maxTensorBytes, let count = Int(exactly: entry.nbytes) else {
            throw .tensorTooLarge(name: entry.name, nbytes: entry.nbytes, limit: maxTensorBytes)
        }
        return count == 0 ? Data() : Data(try preadExact(from: descriptor, offset: entry.offset, count: count, filename: filename))
    }

    static func splitContainedFileURL(_ fileURL: URL, under directory: URL?) throws(Neutrino2ContainerError) -> (URL, String) {
        let (rawPath, filename, parentURL) = (fileURL.path, fileURL.lastPathComponent, fileURL.deletingLastPathComponent())
        guard !rawPath.isEmpty, !rawPath.contains("\0"), HubPathContainment.isSafePathComponent(filename),
              !rawPath.split(separator: "/", omittingEmptySubsequences: false).contains("..") else { throw .pathTraversal(rawPath) }
        if let directory {
            guard HubPathContainment.hasRealIntermediateDirectories(fileURL, under: directory),
                  let parentCan = HubPathContainment.canonicalPath(parentURL.path),
                  let rootCan = HubPathContainment.canonicalPath(directory.path) else { throw .pathTraversal(rawPath) }
            let prefix = rootCan.hasSuffix("/") ? rootCan : rootCan + "/"
            guard parentCan == rootCan || parentCan.hasPrefix(prefix) else { throw .pathTraversal(rawPath) }
        }
        return (parentURL, filename)
    }

    static func openRegularFile(filename: String, in directory: URL) throws(Neutrino2ContainerError) -> PosixFileDescriptor {
        let dirFD = try openDirectoryNoFollow(directory)
        return try openRegularFile(filename: filename, inDirectory: dirFD)
    }

    static func openRegularFile(
        filename: String, inDirectory dirFD: borrowing PosixFileDescriptor
    ) throws(Neutrino2ContainerError) -> PosixFileDescriptor {
        guard HubPathContainment.isSafePathComponent(filename) else { throw .pathTraversal(filename) }
        let fileFD: PosixFileDescriptor
        do throws(BasaltError) {
            fileFD = try PosixIO.openAt(directory: dirFD, name: filename, flags: O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        } catch { throw mapPosixOpenError(error, name: filename) }
        _ = try statRegularFile(fileFD, filename: filename)
        return fileFD
    }

    static func statRegularFile(
        _ descriptor: borrowing PosixFileDescriptor, filename: String
    ) throws(Neutrino2ContainerError) -> (fileSize: UInt64, info: Darwin.stat) {
        let info: Darwin.stat
        do throws(BasaltError) { info = try descriptor.stat() } catch { throw .ioFailure(name: filename, reason: error.localizedDescription) }
        guard (info.st_mode & S_IFMT) == S_IFREG else { throw .notRegularFile(filename) }
        guard info.st_size >= 0 else { throw .ioFailure(name: filename, reason: "negative file size") }
        return (UInt64(info.st_size), info)
    }

    static func openDirectoryNoFollow(_ directory: URL) throws(Neutrino2ContainerError) -> PosixFileDescriptor {
        let path = directory.path
        guard !path.isEmpty, !path.contains("\0"),
              !path.split(separator: "/", omittingEmptySubsequences: false).contains("..") else { throw .pathTraversal(path) }
        do throws(BasaltError) { return try PosixIO.openDirectory(path: path, allowSymlinks: false) }
        catch { throw mapPosixOpenError(error, name: path) }
    }

    static func preadExact(
        from descriptor: borrowing PosixFileDescriptor, offset: UInt64, count: Int, filename: String
    ) throws(Neutrino2ContainerError) -> [UInt8] {
        guard count > 0 else { return [] }
        guard let startOffset = Int64(exactly: offset) else { throw .ioFailure(name: filename, reason: "offset exceeds off_t") }
        let rawFD = descriptor.rawValue
        var (buffer, completed) = ([UInt8](repeating: 0, count: count), 0)
        while completed < count {
            let (currentOff, ov) = startOffset.addingReportingOverflow(Int64(completed))
            guard !ov else { throw .ioFailure(name: filename, reason: "pread offset overflow") }
            let n = buffer.withUnsafeMutableBytes { raw -> Int in
                raw.baseAddress.map { Darwin.pread(rawFD, $0.advanced(by: completed), count - completed, off_t(currentOff)) } ?? -1
            }
            if n < 0, errno == EINTR { continue }
            guard n > 0 else { throw .truncated(expected: offset + UInt64(count), actual: offset + UInt64(completed)) }
            completed += n
        }
        return buffer
    }

    private static func mapPosixOpenError(_ error: BasaltError, name: String) -> Neutrino2ContainerError {
        if case .invalidRequestStructure(let details) = error {
            return details.contains(PosixIO.errnoMessage(ELOOP)) ? .symlinkRejected(name) : .ioFailure(name: name, reason: details)
        }
        return .ioFailure(name: name, reason: error.localizedDescription)
    }

    private static func formatMagicBytes(_ bytes: [UInt8]) -> String {
        if bytes.allSatisfy({ (0x20 ... 0x7E).contains($0) }), let text = String(bytes: bytes, encoding: .ascii) { return text }
        return bytes.map { String(format: "%02x", $0) }.joined()
    }
}

extension Neutrino2ContainerReader {
    static func parseStrictJSONObject(_ data: Data) throws(Neutrino2ContainerError) -> [OrderedJSON.Member] {
        let span = data.span
        guard !JSONNesting.containsZero(span), JSONNesting.depth(of: span) <= JSONSchemaGate.depthLimit,
              let parsed = OrderedJSON.parse(span), case .object(let members) = parsed
        else { throw .malformedHeader("JSON payload must be a valid UTF-8 JSON object") }
        return members
    }

    static func parseUniqueFields(
        _ members: [OrderedJSON.Member], skippingChildCheckFor skipKey: String? = nil
    ) throws(Neutrino2ContainerError) -> [String: OrderedJSON] {
        var fields: [String: OrderedJSON] = [:]
        for member in members {
            guard fields[member.key] == nil else { throw .duplicateKey(member.key) }
            if member.key != skipKey { try rejectDuplicateKeys(in: member.value) }
            fields[member.key] = member.value
        }
        return fields
    }

    static func decodeJSONString(_ node: OrderedJSON, label: String) throws(Neutrino2ContainerError) -> String {
        guard case .scalar(let raw) = node, raw.hasPrefix("\"") else { throw .malformedHeader("expected string for '\(label)'") }
        let utf8 = raw.utf8Span
        do { return try OrderedJSON.unescapeQuoted(utf8.span) }
        catch { throw .malformedHeader("invalid escaped string for '\(label)'") }
    }

    static func decodeJSONUInt64(_ node: OrderedJSON, label: String) throws(Neutrino2ContainerError) -> UInt64 {
        guard case .scalar(let raw) = node, !raw.hasPrefix("\""), let value = UInt64(raw) else {
            throw .malformedHeader("expected unsigned 64-bit integer for '\(label)'")
        }
        return value
    }

    static func rejectDuplicateKeys(in node: OrderedJSON) throws(Neutrino2ContainerError) {
        switch node {
        case .scalar: return
        case .array(let items): for item in items { try rejectDuplicateKeys(in: item) }
        case .object(let members): _ = try parseUniqueFields(members)
        }
    }

    private static func parseTensorDirectory(
        from jsonData: Data, headerEndOffset: UInt64, fileSize: UInt64
    ) throws(Neutrino2ContainerError) -> [Neutrino2TensorDescriptor] {
        let fields = try parseUniqueFields(try parseStrictJSONObject(jsonData), skippingChildCheckFor: "tensors")
        guard let tensorsNode = fields["tensors"] else { throw .malformedHeader("missing required 'tensors' directory") }
        return try parseTensorsNode(tensorsNode, headerEndOffset: headerEndOffset, fileSize: fileSize)
    }

    private static func parseTensorsNode(
        _ node: OrderedJSON, headerEndOffset: UInt64, fileSize: UInt64
    ) throws(Neutrino2ContainerError) -> [Neutrino2TensorDescriptor] {
        var (entries, seenNames) = ([Neutrino2TensorDescriptor](), Set<String>())
        switch node {
        case .object(let members):
            for member in members {
                guard seenNames.insert(member.key).inserted else { throw .duplicateTensor(name: member.key) }
                entries.append(try parseTensorObject(member.value, explicitName: member.key, headerEndOffset: headerEndOffset, fileSize: fileSize))
            }
        case .array(let items):
            for item in items {
                let desc = try parseTensorObject(item, explicitName: nil, headerEndOffset: headerEndOffset, fileSize: fileSize)
                guard seenNames.insert(desc.name).inserted else { throw .duplicateTensor(name: desc.name) }
                entries.append(desc)
            }
        case .scalar: throw .malformedHeader("'tensors' must be a JSON array or object")
        }
        return entries
    }

    private static func parseTensorObject(
        _ node: OrderedJSON, explicitName: String?, headerEndOffset: UInt64, fileSize: UInt64
    ) throws(Neutrino2ContainerError) -> Neutrino2TensorDescriptor {
        guard case .object(let members) = node else { throw .malformedHeader("tensor entry must be a JSON object") }
        let fields = try parseUniqueFields(members)
        let name: String
        if let explicitName { name = explicitName }
        else if let n = fields["name"] { name = try decodeJSONString(n, label: "name") }
        else { throw .malformedHeader("tensor entry missing 'name'") }
        guard !name.isEmpty, name == name.trimmingCharacters(in: .whitespacesAndNewlines), !name.contains("\0"), !name.contains("..") else {
            throw .invalidTensorDescriptor(name: name, reason: "invalid tensor name")
        }
        guard let dt = fields["dtype"], let sh = fields["shape"], let off = fields["offset"], let nb = fields["nbytes"] else {
            throw .invalidTensorDescriptor(name: name, reason: "missing dtype, shape, offset, or nbytes")
        }
        let dtype = try decodeJSONString(dt, label: "dtype")
        guard !dtype.isEmpty, dtype == dtype.trimmingCharacters(in: .whitespacesAndNewlines), !dtype.contains("\0") else {
            throw .invalidTensorDescriptor(name: name, reason: "invalid dtype '\(dtype)'")
        }
        let entry = Neutrino2TensorDescriptor(
            name: name, dtype: dtype, shape: try decodeJSONShape(sh, name: name),
            offset: try decodeJSONUInt64(off, label: "offset"), nbytes: try decodeJSONUInt64(nb, label: "nbytes")
        )
        let end = try entry.checkedEndOffset()
        guard entry.offset >= headerEndOffset, end <= fileSize else {
            throw .tensorOutOfBounds(name: name, offset: entry.offset, end: end, fileSize: fileSize)
        }
        return entry
    }

    private static func decodeJSONShape(_ node: OrderedJSON, name: String) throws(Neutrino2ContainerError) -> [Int] {
        guard case .array(let elements) = node, !elements.isEmpty else {
            throw .invalidTensorDescriptor(name: name, reason: "shape must be a non-empty integer array")
        }
        var dims: [Int] = []
        for element in elements {
            guard case .scalar(let raw) = element, !raw.hasPrefix("\""), let dim = Int(raw), dim > 0, dim <= Int(Int32.max) else {
                throw .invalidTensorDescriptor(name: name, reason: "invalid shape dimension")
            }
            dims.append(dim)
        }
        return dims
    }
}

public struct Neutrino2ManifestEntry: Sendable, Codable, Equatable {
    public let filename: String, expectedSHA256: String
    public init(filename: String, expectedSHA256: String) { (self.filename, self.expectedSHA256) = (filename, expectedSHA256) }
}

public struct Neutrino2ManifestVerificationReport: Sendable, Codable, Equatable {
    public let verifiedFiles: [String: String], totalBytesHashed: UInt64
    public init(verifiedFiles: [String: String], totalBytesHashed: UInt64) { (self.verifiedFiles, self.totalBytesHashed) = (verifiedFiles, totalBytesHashed) }
}

public enum Neutrino2ManifestVerifier: Sendable {
    public static let manifestFilename = "WEIGHTS_MANIFEST.json", maxManifestBytes = 4 * 1024 * 1024, defaultChunkBytes = 262_144
    public static func sha256Hex(of data: Data) -> String { formatDigest(SHA256.hash(data: data)) }

    public static func parseManifest(_ data: Data) throws(Neutrino2ContainerError) -> [Neutrino2ManifestEntry] {
        let members = try Neutrino2ContainerReader.parseStrictJSONObject(data)
        let topFields = try Neutrino2ContainerReader.parseUniqueFields(members, skippingChildCheckFor: "files")
        let pairs: [(String, OrderedJSON)]
        if let filesNode = topFields["files"] {
            guard case .object(let fileMembers) = filesNode else { throw .invalidManifest("'files' must be a JSON object") }
            pairs = fileMembers.map { ($0.key, $0.value) }
        } else { pairs = members.map { ($0.key, $0.value) } }
        var (entries, seenFiles) = ([Neutrino2ManifestEntry](), Set<String>())
        for (filename, valueNode) in pairs {
            guard HubPathContainment.isSafePathComponent(filename),
                  filename == filename.trimmingCharacters(in: .whitespacesAndNewlines) else { throw .pathTraversal(filename) }
            guard seenFiles.insert(filename).inserted else { throw .duplicateKey(filename) }
            entries.append(Neutrino2ManifestEntry(filename: filename, expectedSHA256: try extractExpectedDigest(from: valueNode, filename: filename)))
        }
        guard !entries.isEmpty else { throw .invalidManifest("manifest contains no file checksums") }
        return entries.sorted { $0.filename < $1.filename }
    }

    public static func verify(
        in directory: URL, manifestFilename: String = manifestFilename, chunkSize: Int = defaultChunkBytes
    ) throws(Neutrino2ContainerError) -> Neutrino2ManifestVerificationReport {
        guard HubPathContainment.isSafePathComponent(manifestFilename) else { throw .pathTraversal(manifestFilename) }
        guard chunkSize > 0 else { throw .invalidManifest("chunkSize must be positive") }
        let dirFD = try Neutrino2ContainerReader.openDirectoryNoFollow(directory)
        let manifestFD = try Neutrino2ContainerReader.openRegularFile(filename: manifestFilename, inDirectory: dirFD)
        let (manifestSize, _) = try Neutrino2ContainerReader.statRegularFile(manifestFD, filename: manifestFilename)
        guard manifestSize <= UInt64(maxManifestBytes), let count = Int(exactly: manifestSize) else {
            throw .invalidManifest("manifest exceeds byte cap")
        }
        let manifestData = Data(try Neutrino2ContainerReader.preadExact(from: manifestFD, offset: 0, count: count, filename: manifestFilename))
        var (verified, totalHashed) = ([String: String](), UInt64(0))
        for entry in try parseManifest(manifestData) {
            let (actual, bytesRead) = try streamingSHA256(filename: entry.filename, inDirectory: dirFD, chunkSize: chunkSize)
            guard actual == entry.expectedSHA256 else { throw .checksumMismatch(filename: entry.filename, expected: entry.expectedSHA256, actual: actual) }
            verified[entry.filename] = actual
            let (nextTotal, ov) = totalHashed.addingReportingOverflow(bytesRead)
            guard !ov else { throw .ioFailure(name: entry.filename, reason: "hashed byte total overflow") }
            totalHashed = nextTotal
        }
        return Neutrino2ManifestVerificationReport(verifiedFiles: verified, totalBytesHashed: totalHashed)
    }

    public static func streamingSHA256Hex(filename: String, in directory: URL, chunkSize: Int = defaultChunkBytes) throws(Neutrino2ContainerError) -> (sha256: String, bytesHashed: UInt64) {
        guard HubPathContainment.isSafePathComponent(filename) else { throw .pathTraversal(filename) }
        guard chunkSize > 0 else { throw .invalidManifest("chunkSize must be positive") }
        let dirFD = try Neutrino2ContainerReader.openDirectoryNoFollow(directory)
        return try streamingSHA256(filename: filename, inDirectory: dirFD, chunkSize: chunkSize)
    }

    private static func streamingSHA256(filename: String, inDirectory dirFD: borrowing PosixFileDescriptor, chunkSize: Int) throws(Neutrino2ContainerError) -> (sha256: String, bytesHashed: UInt64) {
        let fd = try Neutrino2ContainerReader.openRegularFile(filename: filename, inDirectory: dirFD)
        let (fileSize, before) = try Neutrino2ContainerReader.statRegularFile(fd, filename: filename)
        let rawFD = fd.rawValue
        let capacity = min(chunkSize, Int(clamping: fileSize), 4 * 1024 * 1024)
        var (hasher, buffer, totalRead) = (SHA256(), [UInt8](repeating: 0, count: capacity), UInt64(0))
        while totalRead < fileSize {
            guard let fileOffset = Int64(exactly: totalRead) else { throw .ioFailure(name: filename, reason: "offset exceeds off_t") }
            let toRead = Int(min(UInt64(buffer.count), fileSize - totalRead))
            let n = buffer.withUnsafeMutableBytes { $0.baseAddress.map { Darwin.pread(rawFD, $0, toRead, off_t(fileOffset)) } ?? -1 }
            if n < 0, errno == EINTR { continue }
            guard n > 0 else { throw .truncated(expected: fileSize, actual: totalRead) }
            buffer.withUnsafeBytes { if let b = $0.baseAddress { hasher.update(bufferPointer: UnsafeRawBufferPointer(start: b, count: n)) } }
            totalRead += UInt64(n)
        }
        let (_, after) = try Neutrino2ContainerReader.statRegularFile(fd, filename: filename)
        guard after.st_size == before.st_size, after.st_ino == before.st_ino,
              after.st_mtimespec.tv_sec == before.st_mtimespec.tv_sec, after.st_mtimespec.tv_nsec == before.st_mtimespec.tv_nsec else {
            throw .ioFailure(name: filename, reason: "file modified while streaming SHA-256")
        }
        return (formatDigest(hasher.finalize()), totalRead)
    }

    private static func extractExpectedDigest(from node: OrderedJSON, filename: String) throws(Neutrino2ContainerError) -> String {
        let rawDigest: String
        switch node {
        case .scalar: rawDigest = try Neutrino2ContainerReader.decodeJSONString(node, label: filename)
        case .object(let members):
            let fields = try Neutrino2ContainerReader.parseUniqueFields(members)
            guard let found = fields["sha256"] else { throw .invalidManifest("entry '\(filename)' missing 'sha256'") }
            rawDigest = try Neutrino2ContainerReader.decodeJSONString(found, label: "\(filename).sha256")
        case .array: throw .invalidManifest("entry '\(filename)' must map to a SHA-256 string or object")
        }
        let normalized = rawDigest.lowercased()
        guard normalized.utf8.count == 64, normalized.utf8.allSatisfy({
            ($0 >= UInt8(ascii: "0") && $0 <= UInt8(ascii: "9")) || ($0 >= UInt8(ascii: "a") && $0 <= UInt8(ascii: "f"))
        }) else { throw .invalidManifest("invalid SHA-256 hex digest for '\(filename)'") }
        return normalized
    }

    private static func formatDigest(_ digest: SHA256.Digest) -> String { digest.map { String(format: "%02x", $0) }.joined() }
}

public struct Neutrino2LicenseProvenance: Sendable, Codable, Equatable {
    public static let fermionCommunityLicense11 = "Fermion Community License 1.1"
    public static let defaultNotice = "Neutrino-2 weights are governed by Fermion Community License 1.1 (non-Apache-2.0); Basalt provides a clean-room binary reader only and never redistributes weights."
    public let licenseName: String, isApache2Compatible: Bool, redistributesWeights: Bool, cleanRoomReaderOnly: Bool, notice: String
    public init(
        licenseName: String = Self.fermionCommunityLicense11, isApache2Compatible: Bool = false,
        redistributesWeights: Bool = false, cleanRoomReaderOnly: Bool = true, notice: String = Self.defaultNotice
    ) {
        (self.licenseName, self.isApache2Compatible, self.redistributesWeights) = (licenseName, isApache2Compatible, redistributesWeights)
        (self.cleanRoomReaderOnly, self.notice) = (cleanRoomReaderOnly, notice)
    }
    public static let neutrino2 = Neutrino2LicenseProvenance()
}

public enum Neutrino2DraftCutoffReason: String, Sendable, Codable, Equatable, CaseIterable {
    case draftHeadMissing = "draft_head_missing", incompatibleContainerKind = "incompatible_container_kind"
    case invalidContextTokens = "invalid_context_tokens", invalidRequestedDraftTokens = "invalid_requested_draft_tokens"
    case contextExceedsCutoff = "context_exceeds_cutoff"
}

public struct Neutrino2DraftCompatibility: Sendable, Codable, Equatable {
    public let isCompatible: Bool, autoCutoffTriggered: Bool, cutoffTokens: Int, remainingHeadroomTokens: Int
    public let reason: Neutrino2DraftCutoffReason?
    public init(isCompatible: Bool, autoCutoffTriggered: Bool, cutoffTokens: Int, remainingHeadroomTokens: Int, reason: Neutrino2DraftCutoffReason?) {
        (self.isCompatible, self.autoCutoffTriggered, self.cutoffTokens) = (isCompatible, autoCutoffTriggered, cutoffTokens)
        (self.remainingHeadroomTokens, self.reason) = (remainingHeadroomTokens, reason)
    }
}

public struct Neutrino2ResidentRAMBudget: Sendable, Codable, Equatable {
    public let estimate: FermionKVBudgetEstimate, draftCompatibility: Neutrino2DraftCompatibility
    public init(estimate: FermionKVBudgetEstimate, draftCompatibility: Neutrino2DraftCompatibility) {
        (self.estimate, self.draftCompatibility) = (estimate, draftCompatibility)
    }
    public var contextTokens: Int { estimate.contextTokens }
    public var weightBytes: Int64 { estimate.weightBytes }
    public var draftWeightBytes: Int64 { estimate.draftHeadBytes }
    public var globalKVBytes: Int64 { estimate.globalKVBytes }
    public var localSWAKVBytes: Int64 { estimate.localKVBytes }
    public var totalKVBytes: Int64 { estimate.totalKVBytes }
    public var totalResidentBytes: Int64 { estimate.totalBytes }
    public var fitsBudgetCeiling: Bool { estimate.fitsEnvelope }
    public var fits16GBMac: Bool { estimate.fits16GBMacEnvelope }
}

public enum Neutrino2ModelMetadataCore: Sendable {
    public static let swaLayerCount = 20, globalLayerCount = 4, slidingWindowTokens = 1024, draftContextCutoffTokens = 32_768
    public static let targetContextTokens = FermionKVMemoryBudgetCore.neutrino2TargetContextTokens
    public static let defaultWeightBytes: Int64 = FermionKVMemoryBudgetCore.neutrino2WeightBytes
    public static let defaultDraftHeadBytes: Int64 = FermionKVMemoryBudgetCore.neutrino2DraftHeadBytes
    public static let residentBudgetCeilingBytes: Int64 = 6_500_000_000, mac16GBBytes: Int64 = FermionKVMemoryBudgetCore.mac16GBBytes
    public static let provenance: Neutrino2LicenseProvenance = .neutrino2

    public static func checkDraftCompatibility(
        contextTokens: Int, draftHeadPresent: Bool = true,
        draftContainerKind: Neutrino2ContainerKind? = .feag3M01, requestedDraftTokens: Int = 0
    ) -> Neutrino2DraftCompatibility {
        guard draftHeadPresent else { return incompatible(.draftHeadMissing, autoCutoff: false) }
        if let draftContainerKind, draftContainerKind != .feag3M01 { return incompatible(.incompatibleContainerKind, autoCutoff: false) }
        guard contextTokens >= 0 else { return incompatible(.invalidContextTokens, autoCutoff: false) }
        guard requestedDraftTokens >= 0 else { return incompatible(.invalidRequestedDraftTokens, autoCutoff: false) }
        let (projected, overflow) = contextTokens.addingReportingOverflow(requestedDraftTokens)
        guard !overflow, projected <= draftContextCutoffTokens else { return incompatible(.contextExceedsCutoff, autoCutoff: true) }
        return Neutrino2DraftCompatibility(
            isCompatible: true, autoCutoffTriggered: false, cutoffTokens: draftContextCutoffTokens,
            remainingHeadroomTokens: draftContextCutoffTokens - projected, reason: nil
        )
    }

    public static func estimateResidentBudget(
        contextTokens: Int = targetContextTokens, weightBytes: Int64 = defaultWeightBytes,
        includeDraftHead: Bool = true, localSWABits: Int = 4, groupSize: Int = 64,
        budgetCeilingBytes: Int64 = residentBudgetCeilingBytes
    ) throws(Neutrino2ContainerError) -> Neutrino2ResidentRAMBudget {
        let draft = checkDraftCompatibility(contextTokens: contextTokens, draftHeadPresent: includeDraftHead)
        do throws(FermionKVBudgetError) {
            let quant = try FermionKVQuantizationSpec(globalBits: 4, localBits: localSWABits, groupSize: groupSize)
            let limits = try FermionKVFootprintLimits(
                weightBytes: weightBytes, draftHeadBytes: defaultDraftHeadBytes,
                fixedConvStateBytes: FermionKVMemoryBudgetCore.neutrino2ShortConvFixedStateBytes,
                envelopeBytes: budgetCeilingBytes, physicalRAMBytes: mac16GBBytes
            )
            let config = try FermionKVBudgetConfig(
                architecture: .neutrino2, quantization: quant, footprint: limits,
                maxContextTokens: max(targetContextTokens, max(1, contextTokens))
            )
            let est = try FermionKVMemoryBudgetCore.estimate(contextTokens: contextTokens, config: config, includeDraftHead: draft.isCompatible)
            return Neutrino2ResidentRAMBudget(estimate: est, draftCompatibility: draft)
        } catch { throw .invalidBudget(error.description) }
    }

    private static func incompatible(_ reason: Neutrino2DraftCutoffReason, autoCutoff: Bool) -> Neutrino2DraftCompatibility {
        Neutrino2DraftCompatibility(isCompatible: false, autoCutoffTriggered: autoCutoff, cutoffTokens: draftContextCutoffTokens, remainingHeadroomTokens: 0, reason: reason)
    }
}
