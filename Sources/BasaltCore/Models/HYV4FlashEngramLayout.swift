import Foundation

extension HYV4FlashEngramConfig {
    mutating func readLayerWidths(_ map: [String: [[Int]]], path: [any CodingKey]) throws {
        for id in rawLayerIDs {
            guard maxNgramSize >= 2, let orders = map[String(id)], orders.count == maxNgramSize - 1,
                  orders.allSatisfy({ $0.count == nHeadPerNgram }) else {
                throw DecodingError.dataCorrupted(.init(codingPath: path, debugDescription: "Invalid Engram head layout at layer \(id)"))
            }
            for widths in orders { vocabSizesPerHead.append(contentsOf: widths) }
        }
    }

    package func widths(forZeroBasedLayer layer: Int) -> [Int] {
        guard maxNgramSize >= 2, nHeadPerNgram > 0 else { return [] }
        let orders = maxNgramSize - 1
        let (width, overflow) = orders.multipliedReportingOverflow(by: nHeadPerNgram)
        guard !overflow, width <= Int32.max else { return [] }
        if vocabSizesPerHead.count == orders {
            return vocabSizesPerHead.flatMap { repeatElement($0, count: nHeadPerNgram) }
        }
        if vocabSizesPerHead.count == width { return vocabSizesPerHead }
        let (raw, invalid) = layer.addingReportingOverflow(oneBasedLayerIDs ? 1 : 0)
        guard !invalid, let index = rawLayerIDs.firstIndex(of: raw),
              vocabSizesPerHead.count / width > index else { return [] }
        let start = index * width
        return Array(vocabSizesPerHead[start ..< start + width])
    }

    func validLayout(layerCount: Int) -> Bool {
        let ids = zeroBasedLayerIDs
        guard ids.count == rawLayerIDs.count, ids.allSatisfy({ (0 ..< layerCount).contains($0) }),
              maxNgramSize >= 2, nHeadPerNgram > 0, nEmbedPerNgram > 0, hcMult > 0,
              nEmbedPerNgram.isMultiple(of: nHeadPerNgram),
              padTokenID >= 0, Int(padTokenID) < lookupTableSize, lookupTableSize <= Int32.max else { return false }
        let orders = maxNgramSize - 1
        let heads = Int128(orders) * Int128(nHeadPerNgram)
        guard heads <= Int32.max, Int128(orders) * Int128(nEmbedPerNgram) <= Int32.max,
              vocabSizesPerHead.allSatisfy({ $0 > 0 && $0 <= Int32.max }) else { return false }
        let count = vocabSizesPerHead.count
        if count == 0 { return heads * 257 <= Int32.max }
        if count == orders {
            return vocabSizesPerHead.reduce(Int128(0)) { $0 + Int128($1) } * Int128(nHeadPerNgram) <= Int32.max
        }
        guard count == heads || Int128(count) == heads * Int128(ids.count) else { return false }
        var rows: Int64 = 0
        for (index, size) in vocabSizesPerHead.enumerated() {
            if index.isMultiple(of: Int(heads)) { rows = 0 }
            rows += Int64(size)
            if rows > Int32.max { return false }
        }
        return true
    }
}
