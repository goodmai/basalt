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

    func residentRows() -> Int64 {
        let ids = zeroBasedLayerIDs
        guard !ids.isEmpty else { return 0 }
        guard nHeadPerNgram > 0, maxNgramSize >= 2 else { return .max }
        let orders = maxNgramSize - 1
        let heads = Int128(orders) * Int128(nHeadPerNgram)
        if vocabSizesPerHead.isEmpty {
            guard heads <= Int32.max else { return .max }
            return HYV4FlashEngramLayout.defaultRows(heads: Int(heads), layers: ids)
        }
        let widths = vocabSizesPerHead
        let sum = Int64(clamping: widths.reduce(Int128(0)) { $0 + Int128(max(0, $1)) })
        let perLayer = widths.count == orders ? Int64(clamping: Int128(sum) * Int128(nHeadPerNgram)) : sum
        guard widths.count == orders || widths.count == heads else { return sum }
        return Int64(clamping: Int128(perLayer) * Int128(ids.count))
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
        if count == 0 { return heads * Int128(HYV4FlashEngramLayout.defaultPrimeBase) <= Int32.max }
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

package enum HYV4FlashEngramLayout {
    package static let defaultPrimeBase = 257

    static func defaultRows(heads: Int, layers: Set<Int>) -> Int64 {
        var total: Int128 = 0
        for layer in layers {
            let count = Int128(heads)
            let minimumRows = count * (Int128(defaultPrimeBase) + count - 1 + 2 * Int128(layer) * count)
            guard (0 ..< KVCacheGeometry.maxDimension).contains(layer), minimumRows <= Int32.max else { return .max }
            let widths = defaultHeadVocabSizes(totalHeads: heads, layerZeroBasedIndex: layer)
            total += widths.reduce(Int128(0)) { $0 + Int128($1) }
        }
        return Int64(clamping: total)
    }

    package static func isPrime(_ value: Int) -> Bool {
        if value < 2 { return false }
        if value % 2 == 0 { return value == 2 }
        var divisor = 3
        while divisor <= value / divisor {
            if value % divisor == 0 { return false }
            divisor += 2
        }
        return true
    }

    package static func nextPrime(atOrAbove start: Int) -> Int {
        var candidate = max(2, start)
        if candidate > 2 && candidate % 2 == 0 {
            candidate += 1
        }
        while !isPrime(candidate) {
            candidate += candidate == 2 ? 1 : 2
        }
        return candidate
    }

    package static func defaultHeadVocabSizes(
        totalHeads: Int,
        layerZeroBasedIndex: Int,
        baseSize: Int = defaultPrimeBase
    ) -> [Int] {
        guard totalHeads > 0 else { return [] }
        let skipCount = max(0, layerZeroBasedIndex) * totalHeads
        var current = max(2, baseSize)
        for _ in 0 ..< skipCount {
            current = nextPrime(atOrAbove: current) + 1
        }
        var sizes: [Int] = []
        sizes.reserveCapacity(totalHeads)
        for _ in 0 ..< totalHeads {
            let prime = nextPrime(atOrAbove: current)
            sizes.append(prime)
            current = prime + 1
        }
        return sizes
    }
}
