import BasaltCore
import Foundation
import Testing

@Suite("TFQ6 binary16 payload validation")
struct TFQ6PayloadTests {
    enum Field: String, CaseIterable {
        case scales, su, sv
    }

    private static func matrix(
        _ name: String, mixed: Bool = false, change: Field? = nil, bits: UInt16 = 0
    ) -> TFQ6ShardTensorInput {
        var su = [UInt16](repeating: 0xbc00, count: 128)
        var sv = [UInt16](repeating: 0x3c00, count: 128)
        su[127] = change == .su ? bits : 0x0001
        sv[127] = change == .sv ? bits : 0xfbff
        return TFQ6ShardTensorInput(
            name: name,
            geometry: .init(rows: 128, cols: 128),
            encoding: (rateX2: mixed ? 0 : 4, a8Hadamard: false, snrDB: 20),
            payload: .init(
                scales: [change == .scales ? bits : 0x8000], su: su, sv: sv,
                words: .init(repeating: 0, count: 1024), rowBlockRates: mixed ? [4] : nil
            )
        )
    }

    private static func writeHalf(_ bits: UInt16, to data: inout Data, at byte: Int) {
        data[byte] = UInt8(truncatingIfNeeded: bits)
        data[byte + 1] = UInt8(bits >> 8)
    }

    @Test("Reject nonfinite input and decoded halves even when word checks are skipped",
          arguments: Field.allCases, [UInt16(0x7c00), 0xfc00, 0x7e01, 0xfc01])
    func nonfinite(_ field: Field, _ bits: UInt16) throws {
        let invalid = Self.matrix("second", change: field, bits: bits)
        let expected = TFQ6FormatError.invalidMetadata(name: "second", reason: "non-finite \(field.rawValue)")
        #expect(throws: expected) { try TFQ6ParsedShard.encodeShard(tensors: [invalid]) }
        var data = try TFQ6ParsedShard.encodeShard(tensors: [Self.matrix("first", mixed: true), Self.matrix("second")])
        let shard = try TFQ6ParsedShard.parse(data: data)
        let second = try #require(shard.metas.last)
        let byte = switch field {
        case .scales: Int(shard.header.offScales) + 2 * Int(second.scOff)
        case .su: Int(shard.header.offSuSv) + 2 * (Int(second.suOff) + 127)
        case .sv: Int(shard.header.offSuSv) + 2 * (Int(second.svOff) + 127)
        }
        Self.writeHalf(bits, to: &data, at: byte)
        for verify in [true, false] {
            #expect(throws: expected) { try TFQ6ParsedShard.parse(data: data, verifyChecksums: verify) }
        }
    }

    @Test("A later vector cannot overlap the first tensor's row-block metadata", arguments: [84, 88])
    func mixedVectorOverlap(field: Int) throws {
        var data = try TFQ6ParsedShard.encodeShard(tensors: [Self.matrix("mixed", mixed: true), Self.matrix("last")])
        let shard = try TFQ6ParsedShard.parse(data: data)
        let mixed = try #require(shard.metas.first)
        let halfCount = try #require(UInt16(exactly: (mixed.blockMetaOff - shard.header.offSuSv) / 2))
        try #require(halfCount >= 128)
        let fieldOffset = TFQ6Constants.headerBytes + TFQ6Constants.metaBytes + field
        Self.writeHalf(halfCount - 127, to: &data, at: fieldOffset)
        let section = field == 84 ? "last.su" : "last.sv"
        #expect(throws: TFQ6FormatError.overlapOrOverflow(section: section)) {
            try TFQ6ParsedShard.parse(data: data)
        }
    }
}
