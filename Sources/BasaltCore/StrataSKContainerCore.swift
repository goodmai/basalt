import CryptoKit
import Foundation

public struct StrataSKSectionEntry: Sendable, Equatable {
    public let fileOffset: UInt64
    public let byteLength: UInt64
    public let sha256: Data
    public let sectionID: UInt32
    public let flags: UInt32
    public let reserved: UInt64

    public init(
        fileOffset: UInt64,
        byteLength: UInt64,
        sha256: Data,
        sectionID: UInt32,
        flags: UInt32 = 0,
        reserved: UInt64 = 0
    ) {
        self.fileOffset = fileOffset
        self.byteLength = byteLength
        self.sha256 = sha256
        self.sectionID = sectionID
        self.flags = flags
        self.reserved = reserved
    }
}

public struct StrataSKExpertEntry: Sendable, Equatable {
    public let expertID: UInt16
    public let guCode: UInt8
    public let dnCode: UInt8
    public var classID: UInt16 = 0
    public var flags: UInt16 = 0
    public let bodyOffset: UInt64
    public let bodyBytes: UInt32
    public let dnOffset: UInt32
    public var aux0: UInt32 = 0
    public var aux1: UInt32 = 0

    public init(
        expertID: UInt16,
        guCode: UInt8,
        dnCode: UInt8,
        bodyOffset: UInt64,
        bodyBytes: UInt32,
        dnOffset: UInt32
    ) {
        self.expertID = expertID
        self.guCode = guCode
        self.dnCode = dnCode
        self.bodyOffset = bodyOffset
        self.bodyBytes = bodyBytes
        self.dnOffset = dnOffset
    }
}

public struct StrataSKTrunkTensorDescriptor: Sendable, Codable, Equatable {
    public let name: String
    public let format: String
    public let shape: [Int]
    public let offset: Int
    public let bytes: Int
    public let rotated: Bool?

    public init(
        name: String,
        format: String,
        shape: [Int],
        offset: Int,
        bytes: Int,
        rotated: Bool? = nil
    ) {
        self.name = name
        self.format = format
        self.shape = shape
        self.offset = offset
        self.bytes = bytes
        self.rotated = rotated
    }
}

public struct StrataSKManifest: Sendable, Codable, Equatable {
    public let formatVersion: Int
    public let architecture: String?
    public let targetBPW: Double?
    public let hasSxd: Bool?
    public let denseRot: Bool?
    public let trunkTensors: [StrataSKTrunkTensorDescriptor]
    public let sidecars: [String: String]?

    enum CodingKeys: String, CodingKey {
        case formatVersion = "format_version"
        case architecture
        case targetBPW = "target_bpw"
        case hasSxd = "has_sxd"
        case denseRot = "dense_rot"
        case trunkTensors = "trunk_tensors"
        case sidecars
    }

    public init(
        architecture: String? = nil,
        targetBPW: Double? = nil,
        hasSxd: Bool? = nil,
        denseRot: Bool? = nil,
        trunkTensors: [StrataSKTrunkTensorDescriptor],
        sidecars: [String: String]? = nil
    ) {
        self.formatVersion = 1
        self.architecture = architecture
        self.targetBPW = targetBPW
        self.hasSxd = hasSxd
        self.denseRot = denseRot
        self.trunkTensors = trunkTensors
        self.sidecars = sidecars
    }
}

package struct StrataSKContainerIndex: Sendable {
    package static let magicBytes: [UInt8] = Array("STRATA\u{00}\u{01}".utf8)
    package static let headerFrameBytes = 4096

    package let flags: UInt32
    package let profile: UInt16
    package let sections: [StrataSKSectionEntry]
    package let manifest: StrataSKManifest
    package let expertDirectory: [StrataSKExpertEntry]

    package static func read(data: Data, url: URL) throws(BasaltError) -> Self {
        guard data.count >= headerFrameBytes,
              Array(data.prefix(8)) == magicBytes
        else {
            throw .weightsCorrupted(path: url.path, reason: "Not a valid .strata v1.1 container")
        }
        let flags = readLE(data, at: 8, as: UInt32.self)
        let profile = readLE(data, at: 12, as: UInt16.self)
        let nsec = Int(readLE(data, at: 14, as: UInt16.self))
        guard nsec >= 6, 32 + nsec * 64 <= headerFrameBytes else {
            throw .weightsCorrupted(path: url.path, reason: "Invalid .strata section count \(nsec)")
        }
        let probe = readLE(data, at: 0x10, as: UInt64.self)
        let tableOffset = probe < UInt64(headerFrameBytes) ? 0x20 : 0x10
        let sections = try parseSections(data: data, count: nsec, tableOffset: tableOffset)
        let s0 = sliceSection(sections[0], from: data)
        let manifest = try parseManifest(section0: s0, fileURL: url)
        try manifest.validateTrunk(bytes: Int(sections[1].byteLength))
        let directory = try parseExpertDirectory(sliceSection(sections[3], from: data))
        return Self(flags: flags, profile: profile, sections: sections, manifest: manifest, expertDirectory: directory)
    }
}

extension StrataSKContainerIndex {
    private static func parseSections(data: Data, count: Int, tableOffset: Int) throws(BasaltError) -> [StrataSKSectionEntry] {
        var list: [StrataSKSectionEntry] = []
        list.reserveCapacity(count)
        for i in 0 ..< count {
            let base = tableOffset + i * 64
            let fileOffset = readLE(data, at: base, as: UInt64.self)
            let byteLength = readLE(data, at: base + 8, as: UInt64.self)
            let sha = Data(data[(base + 16) ..< (base + 48)])
            let sectionID = readLE(data, at: base + 48, as: UInt32.self)
            let flags = readLE(data, at: base + 52, as: UInt32.self)
            let reserved = readLE(data, at: base + 56, as: UInt64.self)
            guard fileOffset <= UInt64(data.count),
                  byteLength <= UInt64(data.count) - fileOffset
            else {
                throw .weightsCorrupted(path: "section_\(i)", reason: "Corrupt .strata section bounds")
            }
            list.append(StrataSKSectionEntry(
                fileOffset: fileOffset,
                byteLength: byteLength,
                sha256: sha,
                sectionID: sectionID,
                flags: flags,
                reserved: reserved
            ))
        }
        let sorted = list.sorted { $0.sectionID < $1.sectionID }
        guard Set(sorted.map(\.sectionID)).count == count,
              sorted.prefix(6).map(\.sectionID) == Array<UInt32>(0 ..< 6)
        else { throw .weightsCorrupted(path: "sections", reason: "Invalid .strata section IDs") }
        try verifySections(sorted, data: data)
        return sorted
    }

    private static func verifySections(_ sections: [StrataSKSectionEntry], data: Data) throws(BasaltError) {
        var end = UInt64(headerFrameBytes)
        for section in sections.sorted(by: { $0.fileOffset < $1.fileOffset }) where section.byteLength > 0 {
            guard section.fileOffset >= end else {
                throw .weightsCorrupted(path: "sections", reason: "Overlapping .strata section")
            }
            end = section.fileOffset + section.byteLength
            if section.sha256.contains(where: { $0 != 0 }) {
                let actual = Data(SHA256.hash(data: data[Int(section.fileOffset) ..< Int(end)]))
                guard actual == section.sha256 else {
                    throw .weightsCorrupted(path: "section_\(section.sectionID)", reason: "SHA-256 mismatch on .strata section")
                }
            }
        }
    }

    package static func sliceSection(_ entry: StrataSKSectionEntry, from data: Data) -> Data {
        guard entry.byteLength > 0 else { return Data() }
        return Data(data[Int(entry.fileOffset) ..< Int(entry.fileOffset + entry.byteLength)])
    }

    private static func readLE<T: FixedWidthInteger>(_ data: Data, at offset: Int, as type: T.Type) -> T {
        var value: T = 0
        let size = MemoryLayout<T>.size
        for i in 0 ..< size { value |= T(data[offset + i]) << (i * 8) }
        return value
    }
}

extension StrataSKContainerIndex {
    package static func mappedFile(_ file: URL, under root: URL) throws(BasaltError) -> Data {
        guard HubPathContainment.isSafePathComponent(file.lastPathComponent),
              HubPathContainment.isContainedOrHubBlob(file, under: root),
              let path = HubPathContainment.canonicalPath(file.path)
        else { throw .weightsCorrupted(path: file.path, reason: "Invalid .strata file path") }
        let url = URL(fileURLWithPath: path)
        guard (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true,
              let data = try? Data(contentsOf: url, options: .alwaysMapped)
        else { throw .weightsCorrupted(path: file.path, reason: "Unreadable .strata file") }
        return data
    }

    private static func parseManifest(section0: Data, fileURL: URL) throws(BasaltError) -> StrataSKManifest {
        let jsonData: Data
        if let firstNonWS = section0.first(where: { $0 != 0x20 && $0 != 0x0A && $0 != 0x0D && $0 != 0x09 }),
           firstNonWS == UInt8(ascii: "{") {
            jsonData = section0
        } else {
            let sidecarURL = URL(fileURLWithPath: fileURL.path + ".manifest.json")
            jsonData = try mappedFile(sidecarURL, under: fileURL.deletingLastPathComponent())
        }
        do {
            return try JSONDecoder().decode(StrataSKManifest.self, from: jsonData)
        } catch {
            throw .weightsCorrupted(path: fileURL.path, reason: "Malformed .strata manifest JSON: \(error.localizedDescription)")
        }
    }

    private static func parseExpertDirectory(_ data: Data) throws(BasaltError) -> [StrataSKExpertEntry] {
        guard data.count.isMultiple(of: 32) else {
            throw .weightsCorrupted(path: "S3", reason: "Corrupt .strata S3 expert directory size \(data.count)")
        }
        let count = data.count / 32
        var entries: [StrataSKExpertEntry] = []
        entries.reserveCapacity(count)
        for i in 0 ..< count {
            let b = i * 32
            var entry = StrataSKExpertEntry(
                expertID: readLE(data, at: b, as: UInt16.self),
                guCode: data[b + 2],
                dnCode: data[b + 3],
                bodyOffset: readLE(data, at: b + 8, as: UInt64.self),
                bodyBytes: readLE(data, at: b + 16, as: UInt32.self),
                dnOffset: readLE(data, at: b + 20, as: UInt32.self)
            )
            entry.classID = readLE(data, at: b + 4, as: UInt16.self)
            entry.flags = readLE(data, at: b + 6, as: UInt16.self)
            entry.aux0 = readLE(data, at: b + 24, as: UInt32.self)
            entry.aux1 = readLE(data, at: b + 28, as: UInt32.self)
            entries.append(entry)
        }
        return entries
    }
}

extension StrataSKTrunkTensorDescriptor {
    package var packedFormat: StrataSKSuperblockFormat? {
        let tag = format.uppercased()
        return StrataSKSuperblockFormat.allCases.first {
            $0.rawValue == tag || $0.rawValue.replacingOccurrences(of: "_", with: "") == tag
        }
    }

    package func validatedCount(limit: Int) throws(BasaltError) -> Int {
        guard !name.isEmpty, offset >= 0, offset <= limit, bytes > 0, bytes <= limit - offset else {
            throw .weightsCorrupted(path: name, reason: "Out-of-bounds .strata trunk slice")
        }
        var count = 1
        for dim in shape {
            guard dim > 0, dim <= Int32.max, count <= Int.max / dim else {
                throw .weightsCorrupted(path: name, reason: "Invalid .strata tensor shape")
            }
            count *= dim
        }
        if rotated == true, !(shape.count == 2 && shape[1].isMultiple(of: 128)) {
            throw .weightsCorrupted(path: name, reason: "Invalid rotated .strata matrix")
        }
        guard validByteCount(for: count) else {
            throw .weightsCorrupted(path: name, reason: "Invalid .strata geometry or format \(format)")
        }
        return count
    }

    private func validByteCount(for count: Int) -> Bool {
        if let packed = packedFormat {
            let block = StrataSKSuperblockFormat.superblockElements
            return shape.count == 2 && shape[1].isMultiple(of: block)
                && bytes.isMultiple(of: packed.superblockBytes)
                && bytes / packed.superblockBytes == count / block
        }
        let stride = switch format.uppercased() {
        case "U8": 1
        case "U16", "BF16", "F16": 2
        case "U32", "I32", "F32": 4
        default: 0
        }
        return stride > 0 && bytes.isMultiple(of: stride) && bytes / stride == count
    }
}

extension StrataSKManifest {
    package func validateTrunk(bytes: Int) throws(BasaltError) {
        guard formatVersion == 1 else {
            throw .weightsCorrupted(path: "S0", reason: "Unsupported .strata manifest version")
        }
        var end = 0
        var names = Set<String>()
        for item in trunkTensors.sorted(by: { $0.offset < $1.offset }) {
            _ = try item.validatedCount(limit: bytes)
            guard names.insert(item.name).inserted, item.offset >= end else {
                throw .weightsCorrupted(path: item.name, reason: "Duplicate or overlapping .strata tensor")
            }
            end = item.offset + item.bytes
        }
    }
}
