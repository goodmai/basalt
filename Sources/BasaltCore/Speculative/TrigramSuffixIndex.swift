import Foundation

public struct TrigramSuffixIndex: Sendable, Equatable {
    public static let ways = 4

    private struct Slot: Sendable, Equatable {
        var key: UInt64 = 0
        var count: UInt8 = 0
        var pos0: UInt32 = 0
        var pos1: UInt32 = 0
        var pos2: UInt32 = 0
        var pos3: UInt32 = 0

        mutating func push(_ position: UInt32) {
            pos3 = pos2
            pos2 = pos1
            pos1 = pos0
            pos0 = position
            if count < UInt8(TrigramSuffixIndex.ways) {
                count += 1
            }
        }

        func position(at index: Int) -> UInt32 {
            switch index {
            case 0: pos0
            case 1: pos1
            case 2: pos2
            default: pos3
            }
        }
    }

    public let minMatch: Int
    public let maxMatch: Int
    private let mask: Int
    private var table: [Slot]
    private var history: [Int32]
    public private(set) var lastMatchLength: Int = 0

    public init(minMatch: Int = 3, maxMatch: Int = 64, capacityTokens: Int = 16_384) {
        let clampedMin = max(3, minMatch)
        let clampedMax = max(clampedMin, maxMatch)
        let minCap = max(8, capacityTokens * 2)
        var cap = 1
        while cap < minCap {
            cap <<= 1
        }
        self.minMatch = clampedMin
        self.maxMatch = clampedMax
        self.mask = cap - 1
        self.table = Array(repeating: Slot(), count: cap)
        self.history = []
        self.history.reserveCapacity(max(64, capacityTokens))
    }

    public var tokenCount: Int { history.count }

    public mutating func reset() {
        history.removeAll(keepingCapacity: true)
        for index in table.indices {
            table[index] = Slot()
        }
        lastMatchLength = 0
    }

    public mutating func append(_ tokens: [Int32]) {
        for token in tokens {
            history.append(token)
            let end = history.count - 1
            guard end >= 2 else { continue }
            let key = Self.trigramKey(history[end - 2], history[end - 1], history[end])
            insert(key: key, position: UInt32(end))
        }
    }

    public mutating func append(_ tokens: [Int]) {
        append(tokens.map(Int32.init))
    }

    public mutating func propose(maxCount: Int) -> [Int32] {
        let result = findProposal(extra: [], maxCount: maxCount)
        lastMatchLength = result.matchLength
        return result.tokens
    }

    public func proposeAfter(_ extra: [Int32], maxCount: Int) -> (tokens: [Int32], matchLength: Int) {
        findProposal(extra: extra, maxCount: maxCount)
    }

    public func proposeAfter(_ extra: [Int], maxCount: Int) -> (tokens: [Int], matchLength: Int) {
        let result = findProposal(extra: extra.map(Int32.init), maxCount: maxCount)
        return (result.tokens.map(Int.init), result.matchLength)
    }

    private func findProposal(extra: [Int32], maxCount: Int) -> (tokens: [Int32], matchLength: Int) {
        let total = history.count + extra.count
        guard total >= 4, maxCount > 0 else { return ([], 0) }
        let cur = total - 1
        let a = token(at: cur - 2, extra: extra)
        let b = token(at: cur - 1, extra: extra)
        let c = token(at: cur, extra: extra)
        guard let slotIndex = lookupSlot(key: Self.trigramKey(a, b, c)) else {
            return ([], 0)
        }
        let slot = table[slotIndex]
        var bestEnd = 0
        var bestLen = 0
        for way in 0 ..< Int(slot.count) {
            let candidate = Int(slot.position(at: way))
            if candidate >= cur { continue }
            var matched = 0
            while matched < maxMatch,
                  matched <= candidate,
                  history[candidate - matched] == token(at: cur - matched, extra: extra) {
                matched += 1
            }
            if matched > bestLen {
                bestLen = matched
                bestEnd = candidate
            }
        }
        guard bestLen >= minMatch else { return ([], 0) }
        var output: [Int32] = []
        output.reserveCapacity(min(maxCount, cur - bestEnd))
        var q = bestEnd + 1
        while q <= cur, output.count < maxCount {
            output.append(token(at: q, extra: extra))
            q += 1
        }
        return (output, bestLen)
    }

    private func token(at index: Int, extra: [Int32]) -> Int32 {
        let base = history.count
        return index < base ? history[index] : extra[index - base]
    }

    private static func trigramKey(_ a: Int32, _ b: Int32, _ c: Int32) -> UInt64 {
        let ua = UInt64(UInt32(bitPattern: a))
        let ub = UInt64(UInt32(bitPattern: b))
        let uc = UInt64(UInt32(bitPattern: c))
        return mix(ua &* 0x9E37_79B9_7F4A_7C15 ^ mix(ub &+ 0x632B_E59B_D9B4_E019) ^ (uc << 1)) | 1
    }

    private static func mix(_ value: UInt64) -> UInt64 {
        var x = value
        x ^= x >> 33
        x &*= 0xff51_afd7_ed55_8ccd
        x ^= x >> 33
        x &*= 0xc4ce_b9fe_1a85_ec53
        return x ^ (x >> 33)
    }

    private func lookupSlot(key: UInt64) -> Int? {
        var idx = Int(key & UInt64(mask))
        for _ in 0 ... mask {
            let slot = table[idx]
            if slot.key == key { return idx }
            if slot.key == 0 { return nil }
            idx = (idx + 1) & mask
        }
        return nil
    }

    private mutating func insert(key: UInt64, position: UInt32) {
        var idx = Int(key & UInt64(mask))
        for _ in 0 ... mask {
            if table[idx].key == key {
                table[idx].push(position)
                return
            }
            if table[idx].key == 0 {
                table[idx].key = key
                table[idx].push(position)
                return
            }
            idx = (idx + 1) & mask
        }
    }
}
