struct HYV4FlashEngramSequence {
    private static let multiplier = UInt128(2_549_297_995_355_413_924) << 64 | 4_865_540_595_714_422_341
    private let increment: UInt128
    private var state: UInt128
    private var spare: UInt32?

    init(seed: UInt64, layerZeroBasedIndex: Int) {
        let layer = UInt128(max(0, layerZeroBasedIndex)) + 1
        let words = Self.seedWords(UInt128(seed) + 10_007 * layer)
        let initial = UInt128(words[0]) << 64 | UInt128(words[1])
        let sequence = UInt128(words[2]) << 64 | UInt128(words[3])
        increment = sequence << 1 | 1
        state = (initial &+ increment) &* Self.multiplier &+ increment
    }

    private static func seedWords(_ entropy: UInt128) -> [UInt64] {
        var key: UInt32 = 0x43b0_d7e5
        func scramble(_ value: UInt32, factor: UInt32) -> UInt32 {
            let input = key ^ value
            key &*= factor
            let product = input &* key
            return product ^ (product >> 16)
        }
        let factor: UInt32 = 0x931e_8875
        var pool = (0 ..< 4).map { scramble(UInt32(truncatingIfNeeded: entropy >> (32 * $0)), factor: factor) }
        for source in pool.indices {
            for target in pool.indices where target != source {
                let mixed = 0xca01_f9dd &* pool[target] &- 0x4973_f715 &* scramble(pool[source], factor: factor)
                pool[target] = mixed ^ (mixed >> 16)
            }
        }
        key = 0x8b51_f9dd
        return (0 ..< 4).map { index in
            let offset = index * 2 % 4
            let low = scramble(pool[offset], factor: 0x58f3_8ded)
            let high = scramble(pool[offset + 1], factor: 0x58f3_8ded)
            return UInt64(high) << 32 | UInt64(low)
        }
    }

    private mutating func nextWord() -> UInt64 {
        state = state &* Self.multiplier &+ increment
        let value = UInt64(truncatingIfNeeded: state ^ (state >> 64))
        let rotation = Int(state >> 122)
        return value >> rotation | value << (64 - rotation)
    }

    private mutating func nextHalfWord() -> UInt32 {
        if let spare {
            self.spare = nil
            return spare
        }
        let value = nextWord()
        spare = UInt32(value >> 32)
        return UInt32(truncatingIfNeeded: value)
    }

    mutating func oddMultiplier(vocabularySize: Int) -> UInt64 {
        let limit = UInt64(max(1, Int64.max / Int64(max(vocabularySize, 1)) / 2))
        if limit <= 1 << 32 {
            let threshold = (1 << 32) % limit
            while true {
                let product = UInt64(nextHalfWord()) * limit
                if product & 0xffff_ffff >= threshold { return (product >> 32) * 2 + 1 }
            }
        }
        let threshold = (0 &- limit) % limit
        while true {
            let product = nextWord().multipliedFullWidth(by: limit)
            if product.low >= threshold { return product.high * 2 + 1 }
        }
    }
}
