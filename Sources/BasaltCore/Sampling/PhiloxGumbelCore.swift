import Foundation

public enum SelectionDomain: UInt32, Sendable, Equatable, Codable, CaseIterable {
    case target = 0
    case draft = 1
    case verify = 2
    case xtc = 3
}

public struct PhiloxCounterKey: Sendable, Equatable, Hashable {
    public let vocabID: UInt32
    public let requestSeed: UInt64
    public let position: UInt32
    public let domain: SelectionDomain

    public init(vocabID: UInt32, requestSeed: UInt64, position: UInt32, domain: SelectionDomain = .target) {
        self.vocabID = vocabID
        self.requestSeed = requestSeed
        self.position = position
        self.domain = domain
    }
}

public enum Philox4x32_10 {
    public static let m0: UInt32 = 0xD251_1F53
    public static let m1: UInt32 = 0xCD9E_8D57
    public static let w0: UInt32 = 0x9E37_79B9
    public static let w1: UInt32 = 0xBB67_AE85

    @inline(__always)
    public static func block(
        counter: (UInt32, UInt32, UInt32, UInt32),
        key: (UInt32, UInt32)
    ) -> (UInt32, UInt32, UInt32, UInt32) {
        var c0 = counter.0
        var c1 = counter.1
        var c2 = counter.2
        var c3 = counter.3
        var k0 = key.0
        var k1 = key.1
        for _ in 0 ..< 10 {
            let p0 = UInt64(c0) &* UInt64(m0)
            let p1 = UInt64(c2) &* UInt64(m1)
            let hi0 = UInt32(truncatingIfNeeded: p0 >> 32)
            let lo0 = UInt32(truncatingIfNeeded: p0)
            let hi1 = UInt32(truncatingIfNeeded: p1 >> 32)
            let lo1 = UInt32(truncatingIfNeeded: p1)
            c0 = hi1 ^ c1 ^ k0
            c1 = lo1
            c2 = hi0 ^ c3 ^ k1
            c3 = lo0
            k0 &+= w0
            k1 &+= w1
        }
        return (c0, c1, c2, c3)
    }

    @inline(__always)
    public static func drawWord(_ address: PhiloxCounterKey) -> UInt32 {
        let k0 = UInt32(truncatingIfNeeded: address.requestSeed)
        let k1 = UInt32(truncatingIfNeeded: address.requestSeed >> 32)
        return block(
            counter: (address.vocabID, address.position, address.domain.rawValue, 0),
            key: (k0, k1)
        ).0
    }

    @inline(__always)
    public static func uniform01(_ address: PhiloxCounterKey) -> Float {
        let word = drawWord(address)
        let mantissa = Float(word >> 8) + 0.5
        return mantissa * Float(1.0 / 16_777_216.0)
    }

    @inline(__always)
    public static func gumbel(_ address: PhiloxCounterKey) -> Float {
        let u = uniform01(address)
        return -Foundation.log(-Foundation.log(u))
    }

    public static func validateRow(_ logits: [Float]) throws(BasaltError) {
        guard !logits.isEmpty else {
            throw .inferenceError("empty logits row in Philox4x32_10 sampler")
        }
        var hasFinite = false
        for value in logits {
            if value.isNaN || (value.isInfinite && value > 0) {
                throw .inferenceError("non-finite logit detected in Philox4x32_10 row check")
            }
            if value.isFinite {
                hasFinite = true
            }
        }
        guard hasFinite else {
            throw .inferenceError("all logits masked to -inf in Philox4x32_10 row check")
        }
    }

    public static func gumbelArgmax(
        logits: [Float],
        vocabIDs: [UInt32]? = nil,
        requestSeed: UInt64,
        position: UInt32,
        domain: SelectionDomain = .target,
        temperature: Float = 1.0
    ) throws(BasaltError) -> Int {
        try validateRow(logits)
        if let vocabIDs, vocabIDs.count != logits.count {
            throw .inferenceError("vocabIDs count \(vocabIDs.count) != logits count \(logits.count)")
        }
        let useGreedy = !temperature.isFinite || temperature <= 0
        var bestIndex = -1
        var bestScore = -Float.infinity
        for idx in logits.indices {
            let raw = logits[idx]
            if raw == -Float.infinity { continue }
            let score: Float
            if useGreedy {
                score = raw
            } else {
                let vid = vocabIDs?[idx] ?? UInt32(truncatingIfNeeded: idx)
                let key = PhiloxCounterKey(vocabID: vid, requestSeed: requestSeed, position: position, domain: domain)
                score = raw / temperature + gumbel(key)
            }
            if bestIndex < 0 || score > bestScore {
                bestScore = score
                bestIndex = idx
            }
        }
        return max(0, bestIndex)
    }
}
