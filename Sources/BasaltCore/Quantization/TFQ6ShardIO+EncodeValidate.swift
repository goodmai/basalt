import Foundation

extension TFQ6ParsedShard {
    static func validateEncodeInput(
        _ t: TFQ6ShardTensorInput, index: Int, seenNames: inout Set<String>
    ) throws(TFQ6FormatError) {
        let utf8 = t.name.utf8
        guard !utf8.isEmpty, utf8.count <= 55, !utf8.contains(0) else {
            throw .invalidName(index: index, reason: "name must be 1...55 UTF-8 bytes without NUL")
        }
        guard seenNames.insert(t.name).inserted else {
            throw .invalidName(index: index, reason: "duplicate tensor name \(t.name)")
        }
        guard t.rows > 0, t.cols > 0, t.rows.isMultiple(of: 128), t.cols.isMultiple(of: 128),
              let rowsU32 = UInt32(exactly: t.rows), let colsU32 = UInt32(exactly: t.cols) else {
            throw .invalidMetadata(name: t.name, reason: "invalid padded dimensions \(t.rows)x\(t.cols)")
        }
        try validateOrigDim(t.origRows, padded: t.rows, name: t.name, axis: "rows")
        try validateOrigDim(t.origCols, padded: t.cols, name: t.name, axis: "cols")
        guard t.snrDB.isFinite else { throw .invalidMetadata(name: t.name, reason: "non-finite snr_db") }
        let (nbr, nbc) = (Int(rowsU32 / 128), Int(colsU32 / 128))
        try validateScales(t.scales, su: t.su, sv: t.sv, rows: t.rows, cols: t.cols, name: t.name)
        try validateEncodeWords(t, nbr: nbr, nbc: nbc)
    }

    static func validateScales(
        _ scales: [UInt16], su: [UInt16]?, sv: [UInt16]?, rows: Int, cols: Int, name: String
    ) throws(TFQ6FormatError) {
        let expectedScales = try checkedMulU64(UInt64(rows / 128), UInt64(cols / 128), section: "\(name).scales")
        guard UInt64(scales.count) == expectedScales else {
            throw .invalidMetadata(name: name, reason: "scales count \(scales.count) != \(expectedScales)")
        }
        if let su, su.count != cols {
            throw .invalidMetadata(name: name, reason: "su count \(su.count) != \(cols)")
        }
        if let sv, sv.count != rows {
            throw .invalidMetadata(name: name, reason: "sv count \(sv.count) != \(rows)")
        }
        try validateFinite(scales[...], name: name, field: "scales")
        if let su { try validateFinite(su[...], name: name, field: "su") }
        if let sv { try validateFinite(sv[...], name: name, field: "sv") }
    }

    static func validateOrigDim(_ orig: Int, padded: Int, name: String, axis: String) throws(TFQ6FormatError) {
        guard orig >= 0, UInt32(exactly: orig) != nil else {
            throw .invalidMetadata(name: name, reason: "negative or overflowing orig \(axis): \(orig)")
        }
        if orig > 0, orig > padded || padded - orig >= 128 {
            throw .invalidMetadata(name: name, reason: "orig \(axis) \(orig) incompatible with padded \(padded)")
        }
    }

    static func validateEncodeWords(_ t: TFQ6ShardTensorInput, nbr: Int, nbc: Int) throws(TFQ6FormatError) {
        let blockStride = try checkedMulU64(UInt64(nbc), 256, section: "\(t.name).words")
        let expectedWords: UInt64
        if let rbRates = t.rowBlockRates {
            guard rbRates.count == nbr else {
                throw .invalidMetadata(name: t.name, reason: "rowBlockRates count \(rbRates.count) != \(nbr)")
            }
            var sum: UInt64 = 0
            for r in rbRates {
                guard TFQ6Constants.validRatesX2.contains(Int(r)) else { throw .invalidRate(Int(r)) }
                let rowW = try checkedMulU64(blockStride, UInt64(r), section: "\(t.name).words")
                sum = try checkedAddU64(sum, rowW, section: "\(t.name).words")
            }
            expectedWords = sum
        } else {
            guard TFQ6Constants.validRatesX2.contains(t.rateX2) else { throw .invalidRate(t.rateX2) }
            let totalTiles = try checkedMulU64(UInt64(nbr), blockStride, section: "\(t.name).words")
            expectedWords = try checkedMulU64(totalTiles, UInt64(t.rateX2), section: "\(t.name).words")
        }
        guard UInt64(t.words.count) == expectedWords else {
            throw .invalidMetadata(name: t.name, reason: "words count \(t.words.count) != \(expectedWords)")
        }
    }

    static func checkedMulU64(_ a: UInt64, _ b: UInt64, section: String) throws(TFQ6FormatError) -> UInt64 {
        let (val, ov) = a.multipliedReportingOverflow(by: b)
        guard !ov else { throw .overlapOrOverflow(section: section) }
        return val
    }

    static func checkedAddU64(_ a: UInt64, _ b: UInt64, section: String) throws(TFQ6FormatError) -> UInt64 {
        let (val, ov) = a.addingReportingOverflow(b)
        guard !ov else { throw .overlapOrOverflow(section: section) }
        return val
    }
}
