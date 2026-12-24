import BasaltEnvs
import Foundation

public enum DraughtsEndgameWDL: UInt8, Sendable, Codable, Equatable {
    case win = 1
    case draw = 2
    case loss = 3
}

public struct DraughtsEndgameProbe: Sendable, Equatable {
    public let wdl: DraughtsEndgameWDL
    public let dtc: Int

    public init(wdl: DraughtsEndgameWDL, dtc: Int) {
        self.wdl = wdl
        self.dtc = max(0, dtc)
    }
}

public struct DraughtsMaterialSignature: Hashable, Sendable, Equatable {
    public let ownMen: Int
    public let ownKings: Int
    public let opponentMen: Int
    public let opponentKings: Int

    public var checkedTotalPieces: Int? {
        guard ownMen >= 0, ownKings >= 0, opponentMen >= 0, opponentKings >= 0 else { return nil }
        let (own, o1) = ownMen.addingReportingOverflow(ownKings)
        let (opp, o2) = opponentMen.addingReportingOverflow(opponentKings)
        let (total, o3) = own.addingReportingOverflow(opp)
        return (o1 || o2 || o3) ? nil : total
    }

    public var totalPieces: Int { checkedTotalPieces ?? Int.max }
    public var flipped: DraughtsMaterialSignature {
        DraughtsMaterialSignature(ownMen: opponentMen, ownKings: opponentKings, opponentMen: ownMen, opponentKings: ownKings)
    }

    public static let kkVsK = DraughtsMaterialSignature(ownMen: 0, ownKings: 2, opponentMen: 0, opponentKings: 1)
    public static let kmVsK = DraughtsMaterialSignature(ownMen: 1, ownKings: 1, opponentMen: 0, opponentKings: 1)
    public static let mmVsK = DraughtsMaterialSignature(ownMen: 2, ownKings: 0, opponentMen: 0, opponentKings: 1)
    public static let kkVsM = DraughtsMaterialSignature(ownMen: 0, ownKings: 2, opponentMen: 1, opponentKings: 0)
    public static let kmVsM = DraughtsMaterialSignature(ownMen: 1, ownKings: 1, opponentMen: 1, opponentKings: 0)
    public static let mmVsM = DraughtsMaterialSignature(ownMen: 2, ownKings: 0, opponentMen: 1, opponentKings: 0)

    public init(ownMen: Int, ownKings: Int, opponentMen: Int, opponentKings: Int) {
        self.ownMen = ownMen
        self.ownKings = ownKings
        self.opponentMen = opponentMen
        self.opponentKings = opponentKings
    }
}

public enum DraughtsBitbaseError: Error, Sendable, Equatable, CustomStringConvertible {
    case invalidMagic
    case unsupportedVersion(Int)
    case invalidVariant(String)
    case variantMismatch(expected: DraughtsBoardVariant, actual: DraughtsBoardVariant)
    case invalidMaxPieces(Int)
    case truncatedData(expected: Int, actual: Int)
    case lengthMismatch(expected: Int, actual: Int)
    case checksumMismatch(expected: UInt64, actual: UInt64)
    case corruptEntry(String)
    case malformedJSON(String)
    case positionBudgetExceeded(limit: Int)

    public var description: String {
        switch self {
        case .invalidMagic: "Invalid draughts bitbase magic header"
        case .unsupportedVersion(let v): "Unsupported draughts bitbase version \(v)"
        case .invalidVariant(let v): "Invalid draughts bitbase variant '\(v)'"
        case .variantMismatch(let e, let a): "Bitbase variant mismatch: expected \(e.rawValue), got \(a.rawValue)"
        case .invalidMaxPieces(let p): "Bitbase maxPieces \(p) must be in 2...4"
        case .truncatedData(let e, let a): "Truncated bitbase data: expected \(e) bytes, got \(a)"
        case .lengthMismatch(let e, let a): "Bitbase byte length mismatch: expected \(e), got \(a)"
        case .checksumMismatch(let e, let a): "Bitbase checksum mismatch: expected \(e), got \(a)"
        case .corruptEntry(let detail): "Corrupt bitbase entry: \(detail)"
        case .malformedJSON(let detail): "Malformed bitbase JSON: \(detail)"
        case .positionBudgetExceeded(let limit): "Bitbase generation exceeded position budget \(limit)"
        }
    }
}

struct DraughtsBitbaseKey: Hashable, Sendable, Comparable {
    let ownMen: UInt64
    let ownKings: UInt64
    let opponentMen: UInt64
    let opponentKings: UInt64

    static func < (lhs: DraughtsBitbaseKey, rhs: DraughtsBitbaseKey) -> Bool {
        (lhs.ownMen, lhs.ownKings, lhs.opponentMen, lhs.opponentKings)
            < (rhs.ownMen, rhs.ownKings, rhs.opponentMen, rhs.opponentKings)
    }
}

public struct DraughtsEndgameBitbase: Sendable, Equatable {
    public static let formatMagic = "BDBB"
    public static let formatVersion = 1
    public static let defaultMaxPositions = 500_000

    public let variant: DraughtsBoardVariant
    public let maxPieces: Int
    let table: [DraughtsBitbaseKey: UInt32]

    public var entryCount: Int { table.count }

    public static func generate(
        variant: DraughtsBoardVariant,
        maxPieces: Int = 2,
        materialSlices: Set<DraughtsMaterialSignature>? = nil,
        maxPositions: Int = defaultMaxPositions
    ) throws(DraughtsBitbaseError) -> DraughtsEndgameBitbase {
        guard (2 ... 4).contains(maxPieces) else { throw .invalidMaxPieces(maxPieces) }
        guard maxPositions >= 1, maxPositions <= Int(Int32.max) else { throw .positionBudgetExceeded(limit: maxPositions) }
        let slices = DraughtsBitbaseGenerator.closedSlices(maxPieces: maxPieces, requested: materialSlices)
        let table: [DraughtsBitbaseKey: UInt32]
        switch variant {
        case .draughts100: table = try DraughtsBitbaseGenerator.buildDraughts100(slices: slices, maxPositions: maxPositions)
        case .checkers: table = try DraughtsBitbaseGenerator.buildCheckers(slices: slices, maxPositions: maxPositions)
        }
        return DraughtsEndgameBitbase(variant: variant, maxPieces: maxPieces, table: table)
    }

    public func probe(_ position: Draughts100) -> DraughtsEndgameProbe? {
        guard variant == .draughts100, !position.isMidCaptureChain else { return nil }
        let count = position.ownMen.nonzeroBitCount + position.ownKings.nonzeroBitCount
            + position.opponentMen.nonzeroBitCount + position.opponentKings.nonzeroBitCount
        guard count <= maxPieces else { return nil }
        if position.outcome == .sideToMoveLost { return DraughtsEndgameProbe(wdl: .loss, dtc: 0) }
        if position.outcome == .draw { return DraughtsEndgameProbe(wdl: .draw, dtc: 0) }
        let key = DraughtsBitbaseKey(ownMen: position.ownMen, ownKings: position.ownKings, opponentMen: position.opponentMen, opponentKings: position.opponentKings)
        return decodePacked(table[key])
    }

    public func probe(_ position: Checkers) -> DraughtsEndgameProbe? {
        guard variant == .checkers, !position.isMidCaptureChain else { return nil }
        let count = position.ownMen.nonzeroBitCount + position.ownKings.nonzeroBitCount
            + position.opponentMen.nonzeroBitCount + position.opponentKings.nonzeroBitCount
        guard count <= maxPieces else { return nil }
        if position.outcome == .sideToMoveLost { return DraughtsEndgameProbe(wdl: .loss, dtc: 0) }
        if position.outcome == .draw { return DraughtsEndgameProbe(wdl: .draw, dtc: 0) }
        let key = DraughtsBitbaseKey(ownMen: UInt64(position.ownMen), ownKings: UInt64(position.ownKings), opponentMen: UInt64(position.opponentMen), opponentKings: UInt64(position.opponentKings))
        return decodePacked(table[key])
    }

    public func encodeBinary() -> Data { DraughtsBitbaseBinaryCodec.encode(self) }

    public static func decodeBinary(_ data: Data, expectedVariant: DraughtsBoardVariant? = nil) throws(DraughtsBitbaseError) -> DraughtsEndgameBitbase {
        try DraughtsBitbaseBinaryCodec.decode(data, expectedVariant: expectedVariant)
    }

    public func encodeJSON() throws(DraughtsBitbaseError) -> Data { try DraughtsBitbaseJSONCodec.encode(self) }

    public static func decodeJSON(_ data: Data, expectedVariant: DraughtsBoardVariant? = nil) throws(DraughtsBitbaseError) -> DraughtsEndgameBitbase {
        try DraughtsBitbaseJSONCodec.decode(data, expectedVariant: expectedVariant)
    }

    static func pack(wdl: DraughtsEndgameWDL, dtc: Int) -> UInt32 {
        (UInt32(wdl.rawValue) << 16) | UInt32(min(max(dtc, 0), Int(UInt16.max)))
    }

    private func decodePacked(_ raw: UInt32?) -> DraughtsEndgameProbe? {
        guard let raw, let wdl = DraughtsEndgameWDL(rawValue: UInt8(raw >> 16)) else { return nil }
        return DraughtsEndgameProbe(wdl: wdl, dtc: Int(raw & 0xFFFF))
    }
}

private struct BitbaseHeader {
    let variant: DraughtsBoardVariant
    let maxPieces: Int
    let entryCount: Int
    let checksum: UInt64
}

private enum DraughtsBitbaseBinaryCodec {
    static let magicBytes: [UInt8] = [0x42, 0x44, 0x42, 0x42]
    static let headerSize = 20
    static let maxAllowedEntries = 4_000_000

    static func recordSize(for variant: DraughtsBoardVariant) -> Int { variant == .draughts100 ? 36 : 20 }

    static func encode(_ bitbase: DraughtsEndgameBitbase) -> Data {
        let sorted = bitbase.table.sorted { $0.key < $1.key }
        let payload = encodePayload(sorted: sorted, variant: bitbase.variant)
        var bytes: [UInt8] = []
        bytes.reserveCapacity(headerSize + payload.count)
        bytes.append(contentsOf: magicBytes)
        appendLE(UInt16(DraughtsEndgameBitbase.formatVersion), into: &bytes)
        bytes.append(bitbase.variant == .draughts100 ? 0 : 1)
        bytes.append(UInt8(bitbase.maxPieces))
        appendLE(UInt32(sorted.count), into: &bytes)
        appendLE(Draughts100.fnv1aHash(payload), into: &bytes)
        bytes.append(contentsOf: payload)
        return Data(bytes)
    }

    static func decode(_ data: Data, expectedVariant: DraughtsBoardVariant?) throws(DraughtsBitbaseError) -> DraughtsEndgameBitbase {
        let headerBytes = Array(data.prefix(headerSize))
        let header = try parseHeader(headerBytes, totalBytes: data.count, expectedVariant: expectedVariant)
        let expectedBytes = headerSize + header.entryCount * recordSize(for: header.variant)
        guard data.count >= expectedBytes else { throw .truncatedData(expected: expectedBytes, actual: data.count) }
        guard data.count == expectedBytes else { throw .lengthMismatch(expected: expectedBytes, actual: data.count) }
        let payload = Array(data.dropFirst(headerSize))
        let actualChecksum = Draughts100.fnv1aHash(payload)
        guard actualChecksum == header.checksum else { throw .checksumMismatch(expected: header.checksum, actual: actualChecksum) }
        let table = try decodePayload(payload, header: header)
        return DraughtsEndgameBitbase(variant: header.variant, maxPieces: header.maxPieces, table: table)
    }

    private static func parseHeader(_ bytes: [UInt8], totalBytes: Int, expectedVariant: DraughtsBoardVariant?) throws(DraughtsBitbaseError) -> BitbaseHeader {
        guard bytes.count >= headerSize else { throw .truncatedData(expected: headerSize, actual: totalBytes) }
        guard Array(bytes[0 ..< 4]) == magicBytes else { throw .invalidMagic }
        let version = Int(readLE(bytes, at: 4, as: UInt16.self))
        guard version == DraughtsEndgameBitbase.formatVersion else { throw .unsupportedVersion(version) }
        let variant: DraughtsBoardVariant
        switch bytes[6] {
        case 0: variant = .draughts100
        case 1: variant = .checkers
        default: throw .invalidVariant("\(bytes[6])")
        }
        if let expectedVariant, variant != expectedVariant { throw .variantMismatch(expected: expectedVariant, actual: variant) }
        let maxPieces = Int(bytes[7])
        guard (2 ... 4).contains(maxPieces) else { throw .invalidMaxPieces(maxPieces) }
        let entryCount = Int(readLE(bytes, at: 8, as: UInt32.self))
        guard entryCount <= maxAllowedEntries else { throw .corruptEntry("entryCount \(entryCount) exceeds cap") }
        return BitbaseHeader(variant: variant, maxPieces: maxPieces, entryCount: entryCount, checksum: readLE(bytes, at: 12, as: UInt64.self))
    }

    static func encodePayload(sorted: [(key: DraughtsBitbaseKey, value: UInt32)], variant: DraughtsBoardVariant) -> [UInt8] {
        var out: [UInt8] = []
        out.reserveCapacity(sorted.count * recordSize(for: variant))
        for (key, packed) in sorted {
            if variant == .draughts100 {
                appendLE(key.ownMen, into: &out); appendLE(key.ownKings, into: &out)
                appendLE(key.opponentMen, into: &out); appendLE(key.opponentKings, into: &out)
            } else {
                appendLE(UInt32(truncatingIfNeeded: key.ownMen), into: &out); appendLE(UInt32(truncatingIfNeeded: key.ownKings), into: &out)
                appendLE(UInt32(truncatingIfNeeded: key.opponentMen), into: &out); appendLE(UInt32(truncatingIfNeeded: key.opponentKings), into: &out)
            }
            out.append(UInt8(packed >> 16))
            appendLE(UInt16(packed & 0xFFFF), into: &out)
            out.append(0)
        }
        return out
    }

    private static func decodePayload(_ payload: [UInt8], header: BitbaseHeader) throws(DraughtsBitbaseError) -> [DraughtsBitbaseKey: UInt32] {
        var table: [DraughtsBitbaseKey: UInt32] = [:]
        table.reserveCapacity(header.entryCount)
        let stride = recordSize(for: header.variant)
        for idx in 0 ..< header.entryCount {
            let b = idx * stride
            let key: DraughtsBitbaseKey
            let meta: Int
            if header.variant == .draughts100 {
                key = DraughtsBitbaseKey(ownMen: readLE(payload, at: b, as: UInt64.self), ownKings: readLE(payload, at: b + 8, as: UInt64.self), opponentMen: readLE(payload, at: b + 16, as: UInt64.self), opponentKings: readLE(payload, at: b + 24, as: UInt64.self))
                meta = b + 32
            } else {
                key = DraughtsBitbaseKey(ownMen: UInt64(readLE(payload, at: b, as: UInt32.self)), ownKings: UInt64(readLE(payload, at: b + 4, as: UInt32.self)), opponentMen: UInt64(readLE(payload, at: b + 8, as: UInt32.self)), opponentKings: UInt64(readLE(payload, at: b + 12, as: UInt32.self)))
                meta = b + 16
            }
            guard payload[meta + 3] == 0 else { throw .corruptEntry("Non-zero record padding at \(idx)") }
            try insertValidated(key: key, wdlRaw: payload[meta], dtc: Int(readLE(payload, at: meta + 1, as: UInt16.self)), variant: header.variant, maxPieces: header.maxPieces, into: &table)
        }
        return table
    }

    static func insertValidated(key: DraughtsBitbaseKey, wdlRaw: UInt8, dtc: Int, variant: DraughtsBoardVariant, maxPieces: Int, into table: inout [DraughtsBitbaseKey: UInt32]) throws(DraughtsBitbaseError) {
        let boardMask: UInt64 = variant == .draughts100 ? Draughts100Geometry.boardMask : 0xFFFF_FFFF
        let ownPromo: UInt64 = variant == .draughts100 ? Draughts100Geometry.backRankMask : 0xF000_0000
        let oppPromo: UInt64 = variant == .draughts100 ? 0b11111 : 0x0000_000F
        let union = key.ownMen | key.ownKings | key.opponentMen | key.opponentKings
        guard (union & ~boardMask) == 0 else { throw .corruptEntry("Out-of-bounds piece square") }
        let ownCount = key.ownMen.nonzeroBitCount + key.ownKings.nonzeroBitCount
        let oppCount = key.opponentMen.nonzeroBitCount + key.opponentKings.nonzeroBitCount
        guard ownCount + oppCount == union.nonzeroBitCount else { throw .corruptEntry("Overlapping pieces") }
        guard ownCount >= 1, oppCount >= 1, ownCount + oppCount <= maxPieces else { throw .corruptEntry("Invalid piece count") }
        guard (key.ownMen & ownPromo) == 0, (key.opponentMen & oppPromo) == 0 else { throw .corruptEntry("Unpromoted man on promotion rank") }
        guard let wdl = DraughtsEndgameWDL(rawValue: wdlRaw) else { throw .corruptEntry("Invalid WDL byte \(wdlRaw)") }
        guard (0 ... Int(UInt16.max)).contains(dtc) else { throw .corruptEntry("Invalid DTC \(dtc)") }
        guard table[key] == nil else { throw .corruptEntry("Duplicate bitbase key") }
        table[key] = DraughtsEndgameBitbase.pack(wdl: wdl, dtc: dtc)
    }

    private static func appendLE<T: FixedWidthInteger>(_ value: T, into out: inout [UInt8]) {
        for idx in 0 ..< (T.bitWidth / 8) { out.append(UInt8(truncatingIfNeeded: value >> (idx * 8))) }
    }

    private static func readLE<T: FixedWidthInteger>(_ bytes: [UInt8], at offset: Int, as _: T.Type) -> T {
        var value: T = 0
        for idx in 0 ..< (T.bitWidth / 8) { value |= T(bytes[offset + idx]) << (idx * 8) }
        return value
    }
}

private enum DraughtsBitbaseJSONCodec {
    private struct Entry: Codable { let om, ok, pm, pk: UInt64; let wdl: UInt8; let dtc: Int }
    private struct Envelope: Codable { let magic: String; let version: Int; let variant: String; let maxPieces, entryCount: Int; let checksum: String; let entries: [Entry] }

    static func encode(_ bitbase: DraughtsEndgameBitbase) throws(DraughtsBitbaseError) -> Data {
        let sorted = bitbase.table.sorted { $0.key < $1.key }
        let checksum = String(Draughts100.fnv1aHash(DraughtsBitbaseBinaryCodec.encodePayload(sorted: sorted, variant: bitbase.variant)), radix: 16)
        let entries = sorted.map { Entry(om: $0.key.ownMen, ok: $0.key.ownKings, pm: $0.key.opponentMen, pk: $0.key.opponentKings, wdl: UInt8($0.value >> 16), dtc: Int($0.value & 0xFFFF)) }
        let env = Envelope(magic: DraughtsEndgameBitbase.formatMagic, version: DraughtsEndgameBitbase.formatVersion, variant: bitbase.variant.rawValue, maxPieces: bitbase.maxPieces, entryCount: entries.count, checksum: checksum, entries: entries)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        do { return try encoder.encode(env) } catch { throw .malformedJSON(error.localizedDescription) }
    }

    private static let maxJSONBytes = 16 * 1024 * 1024

    static func decode(_ data: Data, expectedVariant: DraughtsBoardVariant?) throws(DraughtsBitbaseError) -> DraughtsEndgameBitbase {
        guard data.count <= maxJSONBytes else { throw .corruptEntry("JSON size \(data.count) exceeds 16 MiB cap") }
        let env: Envelope
        do { env = try JSONDecoder().decode(Envelope.self, from: data) } catch { throw .malformedJSON(error.localizedDescription) }
        guard env.magic == DraughtsEndgameBitbase.formatMagic else { throw .invalidMagic }
        guard env.version == DraughtsEndgameBitbase.formatVersion else { throw .unsupportedVersion(env.version) }
        guard let variant = DraughtsBoardVariant(rawValue: env.variant) else { throw .invalidVariant(env.variant) }
        if let expectedVariant, variant != expectedVariant { throw .variantMismatch(expected: expectedVariant, actual: variant) }
        guard (2 ... 4).contains(env.maxPieces) else { throw .invalidMaxPieces(env.maxPieces) }
        guard env.entries.count == env.entryCount, env.entryCount <= DraughtsBitbaseBinaryCodec.maxAllowedEntries else { throw .corruptEntry("JSON entryCount mismatch") }
        guard let expectedChecksum = UInt64(env.checksum, radix: 16) else { throw .malformedJSON("Invalid hex checksum") }
        var table: [DraughtsBitbaseKey: UInt32] = [:]
        table.reserveCapacity(env.entryCount)
        for item in env.entries {
            let key = DraughtsBitbaseKey(ownMen: item.om, ownKings: item.ok, opponentMen: item.pm, opponentKings: item.pk)
            try DraughtsBitbaseBinaryCodec.insertValidated(key: key, wdlRaw: item.wdl, dtc: item.dtc, variant: variant, maxPieces: env.maxPieces, into: &table)
        }
        let sorted = table.sorted { $0.key < $1.key }
        let actual = Draughts100.fnv1aHash(DraughtsBitbaseBinaryCodec.encodePayload(sorted: sorted, variant: variant))
        guard actual == expectedChecksum else { throw .checksumMismatch(expected: expectedChecksum, actual: actual) }
        return DraughtsEndgameBitbase(variant: variant, maxPieces: env.maxPieces, table: table)
    }
}

private struct PlacementEnumerator {
    let squareCount: Int
    let promoLen: Int
    let maxPositions: Int
    var keys: [DraughtsBitbaseKey] = []
    var index: [DraughtsBitbaseKey: Int32] = [:]
    var counts: [Int] = [0, 0, 0, 0]
    var boards: [UInt64] = [0, 0, 0, 0]

    mutating func enumerate(_ sig: DraughtsMaterialSignature) throws(DraughtsBitbaseError) {
        counts = [sig.ownMen, sig.ownKings, sig.opponentMen, sig.opponentKings]
        boards = [0, 0, 0, 0]
        try place(group: 0, start: 0)
    }

    private mutating func place(group: Int, start: Int) throws(DraughtsBitbaseError) {
        if group == 4 {
            guard keys.count < maxPositions else { throw .positionBudgetExceeded(limit: maxPositions) }
            let k = DraughtsBitbaseKey(ownMen: boards[0], ownKings: boards[1], opponentMen: boards[2], opponentKings: boards[3])
            if index[k] == nil {
                index[k] = Int32(keys.count)
                keys.append(k)
            }
            return
        }
        if counts[group] == 0 {
            try place(group: group + 1, start: 0)
            return
        }
        let occ = boards[0] | boards[1] | boards[2] | boards[3]
        let lo = group == 2 ? max(start, promoLen) : start
        let hi = group == 0 ? (squareCount - promoLen) : squareCount
        guard lo < hi else { return }
        for sq in lo ..< hi {
            let bit = UInt64(1) << UInt64(sq)
            if (occ & bit) != 0 { continue }
            counts[group] -= 1
            boards[group] |= bit
            try place(group: group, start: sq + 1)
            boards[group] &= ~bit
            counts[group] += 1
        }
    }
}

private enum DraughtsBitbaseGenerator {
    static func closedSlices(maxPieces: Int, requested: Set<DraughtsMaterialSignature>?) -> [DraughtsMaterialSignature] {
        var stack = seedSignatures(maxPieces: maxPieces, requested: requested)
        var closed: Set<DraughtsMaterialSignature> = []
        while let s = stack.popLast() {
            guard closed.insert(s).inserted else { continue }
            stack.append(s.flipped)
            if s.ownMen > 0 { stack.append(DraughtsMaterialSignature(ownMen: s.ownMen - 1, ownKings: s.ownKings + 1, opponentMen: s.opponentMen, opponentKings: s.opponentKings)) }
            if s.opponentMen > 0, s.opponentMen + s.opponentKings > 1 { stack.append(DraughtsMaterialSignature(ownMen: s.ownMen, ownKings: s.ownKings, opponentMen: s.opponentMen - 1, opponentKings: s.opponentKings)) }
            if s.opponentKings > 0, s.opponentMen + s.opponentKings > 1 { stack.append(DraughtsMaterialSignature(ownMen: s.ownMen, ownKings: s.ownKings, opponentMen: s.opponentMen, opponentKings: s.opponentKings - 1)) }
        }
        return closed.sorted { lhs, rhs in
            if lhs.totalPieces != rhs.totalPieces { return lhs.totalPieces < rhs.totalPieces }
            return (lhs.ownMen, lhs.ownKings, lhs.opponentMen, lhs.opponentKings) < (rhs.ownMen, rhs.ownKings, rhs.opponentMen, rhs.opponentKings)
        }
    }

    private static func seedSignatures(maxPieces: Int, requested: Set<DraughtsMaterialSignature>?) -> [DraughtsMaterialSignature] {
        if let requested { return requested.filter { isValidSeed($0, maxPieces: maxPieces) } }
        var out: [DraughtsMaterialSignature] = []
        for total in 2 ... maxPieces {
            for own in 1 ..< total {
                for ok in 0 ... own {
                    for pk in 0 ... (total - own) {
                        out.append(DraughtsMaterialSignature(ownMen: own - ok, ownKings: ok, opponentMen: total - own - pk, opponentKings: pk))
                    }
                }
            }
        }
        return out
    }

    private static func isValidSeed(_ s: DraughtsMaterialSignature, maxPieces: Int) -> Bool {
        guard maxPieces >= 2 else { return false }
        let range = 0 ... maxPieces
        guard range.contains(s.ownMen), range.contains(s.ownKings),
              range.contains(s.opponentMen), range.contains(s.opponentKings) else {
            return false
        }
        let (own, o1) = s.ownMen.addingReportingOverflow(s.ownKings)
        let (opp, o2) = s.opponentMen.addingReportingOverflow(s.opponentKings)
        let (total, o3) = own.addingReportingOverflow(opp)
        return !o1 && !o2 && !o3 && own >= 1 && opp >= 1 && total <= maxPieces
    }

    static func buildDraughts100(slices: [DraughtsMaterialSignature], maxPositions: Int) throws(DraughtsBitbaseError) -> [DraughtsBitbaseKey: UInt32] {
        var enumerator = PlacementEnumerator(squareCount: 50, promoLen: 5, maxPositions: maxPositions)
        for s in slices { try enumerator.enumerate(s) }
        return DraughtsRetrogradeSolver.solve(keys: enumerator.keys, index: enumerator.index) { k in
            let p = Draughts100(ownMen: k.ownMen, ownKings: k.ownKings, opponentMen: k.opponentMen, opponentKings: k.opponentKings)
            return DraughtsRetrogradeSolver.collectTurns(p, lost: { $0.outcome == .sideToMoveLost }) {
                DraughtsBitbaseKey(ownMen: $0.ownMen, ownKings: $0.ownKings, opponentMen: $0.opponentMen, opponentKings: $0.opponentKings)
            }
        }
    }

    static func buildCheckers(slices: [DraughtsMaterialSignature], maxPositions: Int) throws(DraughtsBitbaseError) -> [DraughtsBitbaseKey: UInt32] {
        var enumerator = PlacementEnumerator(squareCount: 32, promoLen: 4, maxPositions: maxPositions)
        for s in slices { try enumerator.enumerate(s) }
        return DraughtsRetrogradeSolver.solve(keys: enumerator.keys, index: enumerator.index) { k in
            let p = Checkers(ownMen: UInt32(k.ownMen), ownKings: UInt32(k.ownKings), opponentMen: UInt32(k.opponentMen), opponentKings: UInt32(k.opponentKings))
            return DraughtsRetrogradeSolver.collectTurns(p, lost: { $0.outcome == .sideToMoveLost }) {
                DraughtsBitbaseKey(ownMen: UInt64($0.ownMen), ownKings: UInt64($0.ownKings), opponentMen: UInt64($0.opponentMen), opponentKings: UInt64($0.opponentKings))
            }
        }
    }
}

private enum DraughtsRetrogradeSolver {
    typealias Expansion = (isLost: Bool, immediateWin: Bool, nextKeys: Set<DraughtsBitbaseKey>)

    static func collectTurns<B: TaskEnvironment>(_ pos: B, lost: (B) -> Bool, keyOf: (B) -> DraughtsBitbaseKey) -> Expansion {
        if lost(pos) { return (true, false, []) }
        var out: Set<DraughtsBitbaseKey> = []
        var win = false
        var stack: [B] = [pos]
        while let cur = stack.popLast() {
            var actions: [Int] = []
            cur.legalMask.forEach { actions.append($0) }
            for act in actions {
                var nxt = cur
                guard let step = try? nxt.step(act) else { continue }
                if !step.sideToMoveChanged { stack.append(nxt) } else if lost(nxt) { win = true } else { out.insert(keyOf(nxt)) }
            }
        }
        return (false, win, out)
    }

    static func solve(keys: [DraughtsBitbaseKey], index: [DraughtsBitbaseKey: Int32], expand: (DraughtsBitbaseKey) -> Expansion) -> [DraughtsBitbaseKey: UInt32] {
        let n = keys.count
        var wdl = [UInt8](repeating: 0, count: n)
        var dtc = [UInt16](repeating: 0, count: n)
        var remaining = [UInt16](repeating: 0, count: n)
        var preds = [[Int32]](repeating: [], count: n)
        var lossFrontier: [Int32] = []
        var winFrontier: [Int32] = []
        for i in 0 ..< n {
            let info = expand(keys[i])
            if info.isLost || (!info.immediateWin && info.nextKeys.isEmpty) {
                wdl[i] = DraughtsEndgameWDL.loss.rawValue
                lossFrontier.append(Int32(i))
            } else if info.immediateWin {
                wdl[i] = DraughtsEndgameWDL.win.rawValue
                dtc[i] = 1
                winFrontier.append(Int32(i))
            } else {
                var known = 0
                var incomplete = false
                for nk in info.nextKeys {
                    if let j = index[nk] { preds[Int(j)].append(Int32(i)); known += 1 } else { incomplete = true }
                }
                remaining[i] = incomplete ? UInt16.max : UInt16(clamping: known)
            }
        }
        propagate(preds: preds, wdl: &wdl, dtc: &dtc, remaining: &remaining, lossFrontier: &lossFrontier, winFrontier: &winFrontier)
        var table: [DraughtsBitbaseKey: UInt32] = [:]
        table.reserveCapacity(n)
        for i in 0 ..< n { table[keys[i]] = DraughtsEndgameBitbase.pack(wdl: DraughtsEndgameWDL(rawValue: wdl[i]) ?? .draw, dtc: Int(dtc[i])) }
        return table
    }

    private static func propagate(preds: [[Int32]], wdl: inout [UInt8], dtc: inout [UInt16], remaining: inout [UInt16], lossFrontier: inout [Int32], winFrontier: inout [Int32]) {
        var depth = 1
        while true {
            var nextLosses: [Int32] = []
            for u in lossFrontier {
                for p in preds[Int(u)] where wdl[Int(p)] == 0 {
                    wdl[Int(p)] = DraughtsEndgameWDL.win.rawValue
                    dtc[Int(p)] = UInt16(clamping: depth)
                    winFrontier.append(p)
                }
            }
            lossFrontier.removeAll(keepingCapacity: true)
            if winFrontier.isEmpty { break }
            depth += 1
            for u in winFrontier {
                for p in preds[Int(u)] {
                    let pi = Int(p)
                    if wdl[pi] != 0 || remaining[pi] == UInt16.max { continue }
                    remaining[pi] -= 1
                    if remaining[pi] == 0 {
                        wdl[pi] = DraughtsEndgameWDL.loss.rawValue
                        dtc[pi] = UInt16(clamping: depth)
                        nextLosses.append(p)
                    }
                }
            }
            winFrontier.removeAll(keepingCapacity: true)
            if nextLosses.isEmpty { break }
            lossFrontier = nextLosses
            depth += 1
        }
    }
}
