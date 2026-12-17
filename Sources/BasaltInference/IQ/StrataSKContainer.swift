import BasaltCore
import CryptoKit
import Foundation
import MLX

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

    public var skDescriptor: SKExpertDescriptor? {
        guard let gu = SKCode(rawValue: Int32(guCode)),
              let dn = SKCode(rawValue: Int32(dnCode))
        else { return nil }
        return SKExpertDescriptor(
            offsetBytes: bodyOffset,
            guCode: gu,
            dnCode: dn,
            dnOffsetBytes: dnOffset,
            bodyBytes: bodyBytes
        )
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

public struct StrataSKContainerFile: Sendable {
    public static let magicBytes: [UInt8] = Array("STRATA\u{00}\u{01}".utf8)
    public static let headerFrameBytes = 4096

    public let flags: UInt32
    public let profile: UInt16
    public let sections: [StrataSKSectionEntry]
    public let manifest: StrataSKManifest
    public let expertDirectory: [StrataSKExpertEntry]
    public let trunkData: Data
    public let preKnowingData: Data
    public let expertBodyData: Data
    public let selfCheckData: Data
}

extension StrataSKContainerFile {
    public static func selectSKCode(forBPW targetBPW: Double) -> SKCode {
        let candidates: [SKCode] = [.s1_5, .s2K, .s3K, .s4K, .s5K, .s6K, .s8K]
        return candidates.min {
            abs($0.bitsPerWeightApprox - targetBPW) < abs($1.bitsPerWeightApprox - targetBPW)
        } ?? .s3K
    }

    public static func selectPerExpertCodes(
        expertCount: Int,
        targetBPW: Double,
        importanceScores: [Double]? = nil
    ) -> [SKCode] {
        guard expertCount > 0 else { return [] }
        let ordered: [SKCode] = [.s1_5, .s2K, .s3K, .s4K, .s5K, .s6K, .s8K]
        if expertCount == 1 { return [selectSKCode(forBPW: targetBPW)] }
        let lower = ordered.last { $0.bitsPerWeightApprox <= targetBPW } ?? .s1_5
        let upper = ordered.first { $0.bitsPerWeightApprox >= targetBPW } ?? .s8K
        if lower == upper { return Array(repeating: lower, count: expertCount) }
        let span = max(upper.bitsPerWeightApprox - lower.bitsPerWeightApprox, 1e-6)
        let frac = min(1.0, max(0.0, (targetBPW - lower.bitsPerWeightApprox) / span))
        let highCount = Int((frac * Double(expertCount)).rounded())
        let ranked = (0 ..< expertCount).sorted { lhs, rhs in
            let lScore = importanceScores.flatMap { lhs < $0.count ? $0[lhs] : nil } ?? Double(lhs)
            let rScore = importanceScores.flatMap { rhs < $0.count ? $0[rhs] : nil } ?? Double(rhs)
            return lScore > rScore
        }
        var result = Array(repeating: lower, count: expertCount)
        for idx in ranked.prefix(highCount) { result[idx] = upper }
        return result
    }

    public static func skCode(forFormatName format: String) -> SKCode? {
        switch format.uppercased() {
        case "S1.5": .s1_5
        case "S2_K", "S2K": .s2K
        case "S3_K", "S3K": .s3K
        case "S4_K", "S4K": .s4K
        case "S5_K", "S5K": .s5K
        case "S6_K", "S6K": .s6K
        case "S2_E8P", "S2E8P": .s2E8P
        case "S8_K", "S8K": .s8K
        default: nil
        }
    }

    public static func formatName(for code: SKCode) -> String {
        switch code {
        case .s1_5: "S1.5"
        case .s2K: "S2_K"
        case .s3K: "S3_K"
        case .s4K: "S4_K"
        case .s5K: "S5_K"
        case .s6K: "S6_K"
        case .s2E8P: "S2_E8P"
        case .s8K: "S8_K"
        }
    }
}

extension StrataSKContainerFile {
    public static func read(from url: URL) throws(BasaltError) -> StrataSKContainerFile {
        let data: Data
        do {
            data = try Data(contentsOf: url, options: [.mappedIfSafe])
        } catch {
            throw .weightsCorrupted(path: url.path, reason: error.localizedDescription)
        }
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
        let s1 = sliceSection(sections[1], from: data)
        let s2 = sliceSection(sections[2], from: data)
        let s3 = sliceSection(sections[3], from: data)
        let s4 = sliceSection(sections[4], from: data)
        let s5 = sliceSection(sections[5], from: data)
        let dir = try parseExpertDirectory(s3)
        return StrataSKContainerFile(
            flags: flags,
            profile: profile,
            sections: sections,
            manifest: manifest,
            expertDirectory: dir,
            trunkData: s1,
            preKnowingData: s2,
            expertBodyData: s4,
            selfCheckData: s5
        )
    }

    public struct WriteOptions: Sendable {
        public var preKnowingData: Data
        public var expertDirectory: [StrataSKExpertEntry]
        public var expertBodyData: Data
        public var selfCheckData: Data
        public var flags: UInt32
        public var profile: UInt16

        public init(
            preKnowingData: Data = Data(),
            expertDirectory: [StrataSKExpertEntry] = [],
            expertBodyData: Data = Data(),
            selfCheckData: Data = Data(),
            flags: UInt32 = 0,
            profile: UInt16 = 1
        ) {
            self.preKnowingData = preKnowingData
            self.expertDirectory = expertDirectory
            self.expertBodyData = expertBodyData
            self.selfCheckData = selfCheckData
            self.flags = flags
            self.profile = profile
        }
    }

    public static func write(
        manifest: StrataSKManifest,
        trunkData: Data,
        to url: URL,
        options: WriteOptions = .init()
    ) throws(BasaltError) {
        let s0Data: Data
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            s0Data = try encoder.encode(manifest)
        } catch {
            throw .invalidRequestStructure(details: "Failed to encode .strata manifest: \(error.localizedDescription)")
        }
        let s3Data = serializeExpertDirectory(options.expertDirectory)
        let payloads = [trunkData, options.preKnowingData, s3Data, options.expertBodyData, options.selfCheckData, s0Data]
        let (flags, profile) = (options.flags, options.profile)
        let sectionIDs: [UInt32] = [1, 2, 3, 4, 5, 0]
        var cursor = UInt64(headerFrameBytes)
        var byID: [UInt32: (StrataSKSectionEntry, Data)] = [:]
        for (idx, payload) in payloads.enumerated() {
            let sid = sectionIDs[idx]
            let digest = Data(SHA256.hash(data: payload))
            let entry = StrataSKSectionEntry(
                fileOffset: cursor,
                byteLength: UInt64(payload.count),
                sha256: digest,
                sectionID: sid
            )
            byID[sid] = (entry, payload)
            cursor += UInt64(payload.count)
        }
        var output = Data(count: headerFrameBytes)
        output.replaceSubrange(0 ..< 8, with: magicBytes)
        writeLE(flags, to: &output, at: 8)
        writeLE(profile, to: &output, at: 12)
        writeLE(UInt16(6), to: &output, at: 14)
        for sid in UInt32(0) ..< 6 {
            guard let (entry, _) = byID[sid] else { continue }
            writeSectionEntry(entry, to: &output, at: 0x20 + Int(sid) * 64)
        }
        for sid in sectionIDs {
            if let (_, payload) = byID[sid] { output.append(payload) }
        }
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try output.write(to: url, options: [.atomic])
        } catch {
            throw .weightsCorrupted(path: url.path, reason: error.localizedDescription)
        }
    }
}

extension StrataSKContainerFile {
    public func decodeTrunkFloats(named name: String, useMetal: Bool = true) throws(BasaltError) -> [Float] {
        guard let desc = manifest.trunkTensors.first(where: { $0.name == name }) else {
            throw .weightsCorrupted(path: name, reason: "Missing trunk tensor in .strata manifest")
        }
        let end = desc.offset + desc.bytes
        guard desc.offset >= 0, desc.bytes >= 0, end <= trunkData.count else {
            throw .weightsCorrupted(path: name, reason: "Out-of-bounds trunk slice")
        }
        let slice = Data(trunkData[desc.offset ..< end])
        var floats = try decodeTensorSlice(slice, descriptor: desc)
        let shouldUnrotate = desc.rotated ?? (manifest.denseRot == true && desc.shape.count == 2 && (desc.shape.last ?? 0).isMultiple(of: 128))
        if shouldUnrotate, desc.shape.count == 2, (desc.shape[1]).isMultiple(of: 128) {
            let mat = MLXArray(floats, desc.shape)
            let unrot = StrataSKMetalKernels.unrotateDense(mat, useMetal: useMetal).asType(.float32)
            eval(unrot)
            floats = unrot.asArray(Float.self)
        }
        return floats
    }

    public func decodeTrunkArray(named name: String, useMetal: Bool = true) throws(BasaltError) -> MLXArray {
        guard let desc = manifest.trunkTensors.first(where: { $0.name == name }) else {
            throw .weightsCorrupted(path: name, reason: "Missing trunk tensor in .strata manifest")
        }
        let end = desc.offset + desc.bytes
        guard desc.offset >= 0, desc.bytes >= 0, end <= trunkData.count else {
            throw .weightsCorrupted(path: name, reason: "Out-of-bounds trunk slice")
        }
        let slice = Data(trunkData[desc.offset ..< end])
        let shape = desc.shape
        let count = shape.reduce(1, *)
        let fmt = desc.format.uppercased()
        if fmt == "U32" {
            let vals = (0 ..< count).map { i in Self.readLE(slice, at: i * 4, as: UInt32.self) }
            return MLXArray(vals, shape)
        }
        if fmt == "I32" {
            let vals = (0 ..< count).map { i in Int32(bitPattern: Self.readLE(slice, at: i * 4, as: UInt32.self)) }
            return MLXArray(vals, shape)
        }
        if fmt == "U8" {
            return MLXArray(Array(slice.prefix(count)), shape)
        }
        let floats = try decodeTrunkFloats(named: name, useMetal: useMetal)
        let targetDType: DType = fmt == "F32" ? .float32 : (fmt == "F16" ? .float16 : .bfloat16)
        return MLXArray(floats, shape).asType(targetDType)
    }
}

extension StrataSKContainerFile {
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
            if byteLength > 0, sha.contains(where: { $0 != 0 }) {
                let actual = Data(SHA256.hash(data: data[Int(fileOffset) ..< Int(fileOffset + byteLength)]))
                guard actual == sha else {
                    throw .weightsCorrupted(path: "section_\(sectionID)", reason: "SHA-256 mismatch on .strata section \(sectionID)")
                }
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
        return list.sorted { $0.sectionID < $1.sectionID }
    }

    private static func sliceSection(_ entry: StrataSKSectionEntry, from data: Data) -> Data {
        guard entry.byteLength > 0 else { return Data() }
        return Data(data[Int(entry.fileOffset) ..< Int(entry.fileOffset + entry.byteLength)])
    }

    private static func parseManifest(section0: Data, fileURL: URL) throws(BasaltError) -> StrataSKManifest {
        let jsonData: Data
        if let firstNonWS = section0.first(where: { $0 != 0x20 && $0 != 0x0A && $0 != 0x0D && $0 != 0x09 }),
           firstNonWS == UInt8(ascii: "{") {
            jsonData = section0
        } else {
            let sidecarURL = URL(fileURLWithPath: fileURL.path + ".manifest.json")
            guard let sidecar = try? Data(contentsOf: sidecarURL) else {
                throw .weightsCorrupted(path: sidecarURL.path, reason: "Compressed .strata S0 requires .manifest.json sidecar")
            }
            jsonData = sidecar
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

    private static func serializeExpertDirectory(_ entries: [StrataSKExpertEntry]) -> Data {
        var data = Data(count: entries.count * 32)
        for (i, e) in entries.enumerated() {
            let b = i * 32
            writeLE(e.expertID, to: &data, at: b)
            data[b + 2] = e.guCode
            data[b + 3] = e.dnCode
            writeLE(e.classID, to: &data, at: b + 4)
            writeLE(e.flags, to: &data, at: b + 6)
            writeLE(e.bodyOffset, to: &data, at: b + 8)
            writeLE(e.bodyBytes, to: &data, at: b + 16)
            writeLE(e.dnOffset, to: &data, at: b + 20)
            writeLE(e.aux0, to: &data, at: b + 24)
            writeLE(e.aux1, to: &data, at: b + 28)
        }
        return data
    }

    private func decodeTensorSlice(_ data: Data, descriptor: StrataSKTrunkTensorDescriptor) throws(BasaltError) -> [Float] {
        let count = descriptor.shape.reduce(1, *)
        let fmt = descriptor.format.uppercased()
        if fmt == "F32" {
            return (0 ..< count).map { i in Float(bitPattern: Self.readLE(data, at: i * 4, as: UInt32.self)) }
        }
        if fmt == "F16" {
            return (0 ..< count).map { i in Float(Float16(bitPattern: Self.readLE(data, at: i * 2, as: UInt16.self))) }
        }
        if fmt == "BF16" {
            return (0 ..< count).map { i in
                let raw16 = UInt32(Self.readLE(data, at: i * 2, as: UInt16.self))
                return Float(bitPattern: raw16 << 16)
            }
        }
        if let code = Self.skCode(forFormatName: fmt), descriptor.shape.count == 2 {
            return SKSuperblockCodec.dequantizeMatrix(Array(data), rows: descriptor.shape[0], cols: descriptor.shape[1], code: code)
        }
        throw .weightsCorrupted(path: descriptor.name, reason: "Unsupported .strata trunk tensor format '\(descriptor.format)'")
    }

    private static func writeSectionEntry(_ entry: StrataSKSectionEntry, to data: inout Data, at off: Int) {
        writeLE(entry.fileOffset, to: &data, at: off)
        writeLE(entry.byteLength, to: &data, at: off + 8)
        let shaPrefix = entry.sha256.prefix(32)
        data.replaceSubrange((off + 16) ..< (off + 16 + shaPrefix.count), with: shaPrefix)
        writeLE(entry.sectionID, to: &data, at: off + 48)
        writeLE(entry.flags, to: &data, at: off + 52)
        writeLE(entry.reserved, to: &data, at: off + 56)
    }

    private static func readLE<T: FixedWidthInteger>(_ data: Data, at offset: Int, as type: T.Type) -> T {
        var value: T = 0
        let size = MemoryLayout<T>.size
        for i in 0 ..< size { value |= T(data[offset + i]) << (i * 8) }
        return value
    }

    private static func writeLE<T: FixedWidthInteger>(_ value: T, to data: inout Data, at offset: Int) {
        let size = MemoryLayout<T>.size
        for i in 0 ..< size { data[offset + i] = UInt8((value >> (i * 8)) & 0xFF) }
    }
}
