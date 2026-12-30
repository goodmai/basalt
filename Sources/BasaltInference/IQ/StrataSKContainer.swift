import BasaltCore
import CryptoKit
import Foundation
import MLX

public typealias StrataSKSectionEntry = BasaltCore::StrataSKSectionEntry
public typealias StrataSKExpertEntry = BasaltCore::StrataSKExpertEntry
public typealias StrataSKTrunkTensorDescriptor = BasaltCore::StrataSKTrunkTensorDescriptor
public typealias StrataSKManifest = BasaltCore::StrataSKManifest

extension StrataSKExpertEntry {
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

public struct StrataSKContainerFile: Sendable {
    public static let magicBytes = StrataSKContainerIndex.magicBytes
    public static let headerFrameBytes = StrataSKContainerIndex.headerFrameBytes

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
        let index = try StrataSKContainerIndex.read(data: data, url: url)
        return StrataSKContainerFile(
            flags: index.flags,
            profile: index.profile,
            sections: index.sections,
            manifest: index.manifest,
            expertDirectory: index.expertDirectory,
            trunkData: StrataSKContainerIndex.sliceSection(index.sections[1], from: data),
            preKnowingData: StrataSKContainerIndex.sliceSection(index.sections[2], from: data),
            expertBodyData: StrataSKContainerIndex.sliceSection(index.sections[4], from: data),
            selfCheckData: StrataSKContainerIndex.sliceSection(index.sections[5], from: data)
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
        let count = try desc.validatedCount(limit: trunkData.count)
        let slice = Data(trunkData[desc.offset ..< desc.offset + desc.bytes])
        var floats = try decodeTensorSlice(slice, descriptor: desc, count: count)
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
        let shape = desc.shape
        let fmt = desc.format.uppercased()
        if !["U8", "U16", "I32", "U32"].contains(fmt) {
            let floats = try decodeTrunkFloats(named: name, useMetal: useMetal)
            let targetDType: DType = fmt == "F32" ? .float32 : (fmt == "F16" ? .float16 : .bfloat16)
            return MLXArray(floats, shape).asType(targetDType)
        }
        let count = try desc.validatedCount(limit: trunkData.count)
        let slice = Data(trunkData[desc.offset ..< desc.offset + desc.bytes])
        if fmt == "U32" {
            let vals = (0 ..< count).map { i in Self.readLE(slice, at: i * 4, as: UInt32.self) }
            return MLXArray(vals, shape)
        }
        if fmt == "I32" {
            let vals = (0 ..< count).map { i in Int32(bitPattern: Self.readLE(slice, at: i * 4, as: UInt32.self)) }
            return MLXArray(vals, shape)
        }
        if fmt == "U16" {
            let vals = (0 ..< count).map { i in Self.readLE(slice, at: i * 2, as: UInt16.self) }
            return MLXArray(vals, shape)
        }
        return MLXArray(Array(slice.prefix(count)), shape)
    }
}

extension StrataSKContainerFile {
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

    private func decodeTensorSlice(_ data: Data, descriptor: StrataSKTrunkTensorDescriptor, count: Int) throws(BasaltError) -> [Float] {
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
