import Foundation

public struct ALiBiConfiguration: Sendable, Codable, Equatable {
    public static let maxSupportedHeads = 16_384

    public let numHeads: Int

    enum CodingKeys: String, CodingKey {
        case numHeads = "num_heads"
    }

    public init(numHeads: Int) {
        self.numHeads = numHeads
    }

    @discardableResult
    public func validated(path: String = "config.json") throws(BasaltError) -> Self {
        guard numHeads > 0, numHeads <= Self.maxSupportedHeads else {
            throw BasaltError.modelConfigurationInvalid(
                path: path,
                reason: "ALiBi numHeads must be in 1...\(Self.maxSupportedHeads), got \(numHeads)"
            )
        }
        return self
    }

    public func slopes() throws(BasaltError) -> [Float] {
        try validated()
        return ALiBiCore.slopes(numHeads: numHeads)
    }

    public static func slopes(numHeads: Int) -> [Float] {
        ALiBiCore.slopes(numHeads: numHeads)
    }
}

public enum ALiBiCore: Sendable {
    public static func slopes(numHeads: Int) -> [Float] {
        guard numHeads > 0 else { return [] }
        let closestPower = 1 << (Int.bitWidth - 1 - numHeads.leadingZeroBitCount)
        var result: [Float] = []
        result.reserveCapacity(numHeads)
        let baseStep = 8.0 / Double(closestPower)
        for index in 1 ... closestPower {
            result.append(Float(Foundation.pow(2.0, -baseStep * Double(index))))
        }
        let extraCount = numHeads - closestPower
        if extraCount > 0 {
            let extraStep = 4.0 / Double(closestPower)
            for index in 0 ..< extraCount {
                result.append(Float(Foundation.pow(2.0, -extraStep * Double(2 * index + 1))))
            }
        }
        return result
    }

    public static func relativeDistanceMatrix(
        queryLength: Int,
        keyLength: Int,
        offset: Int = 0
    ) -> [[Int]] {
        guard queryLength > 0, keyLength > 0 else { return [] }
        let start = max(0, offset)
        var matrix: [[Int]] = []
        matrix.reserveCapacity(queryLength)
        for queryIndex in 0 ..< queryLength {
            let queryPosition = start + queryIndex
            var row: [Int] = []
            row.reserveCapacity(keyLength)
            for keyPosition in 0 ..< keyLength {
                row.append(keyPosition - queryPosition)
            }
            matrix.append(row)
        }
        return matrix
    }
}
