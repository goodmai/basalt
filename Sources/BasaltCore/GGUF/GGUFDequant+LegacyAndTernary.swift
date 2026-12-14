import Foundation

public enum GGUFLegacyOrTernaryType: UInt32, Sendable, Equatable, CaseIterable {
    case q4_1 = 3
    case q5_0 = 6
    case q5_1 = 7
    case tq1_0 = 34
    case tq2_0 = 35

    public var block: (elements: Int, bytes: Int) {
        switch self {
        case .q4_1: (32, 20)
        case .q5_0: (32, 22)
        case .q5_1: (32, 24)
        case .tq1_0: (256, 54)
        case .tq2_0: (256, 66)
        }
    }

    public var bitsPerWeight: Double {
        Double(block.bytes * 8) / Double(block.elements)
    }

    public var name: String { String(describing: self) }

    public init?(name: String) {
        let lower = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard let match = Self.allCases.first(where: { $0.name.lowercased() == lower }) else { return nil }
        self = match
    }
}

extension GGUFDequant {
    package static func halfToFloat(_ bits: UInt16) -> Float {
        Float(Float16(bitPattern: bits))
    }

    package static func floats(_ raw: RawSpan, legacyOrTernary type: GGUFLegacyOrTernaryType, count: Int) -> [Float] {
        let (elements, bytes) = type.block
        precondition(count >= 0 && count.isMultiple(of: elements) && raw.byteCount == (count / elements) * bytes)
        return [Float](capacity: count) { out in
            var block = InlineArray<256, Float>(repeating: 0)
            for index in 0 ..< count / elements {
                let source = raw.extracting(index * bytes ..< (index + 1) * bytes)
                var target = block.mutableSpan
                decode(source, legacyOrTernary: type, into: &target)
                for offset in 0 ..< elements { out.append(block[offset]) }
            }
        }
    }

    package static func floats(_ data: Data, legacyOrTernary type: GGUFLegacyOrTernaryType, count: Int) -> [Float] {
        floats(data.bytes, legacyOrTernary: type, count: count)
    }

    package static func q4_1Floats(_ raw: RawSpan, count: Int) -> [Float] {
        floats(raw, legacyOrTernary: .q4_1, count: count)
    }

    package static func q5_0Floats(_ raw: RawSpan, count: Int) -> [Float] {
        floats(raw, legacyOrTernary: .q5_0, count: count)
    }

    package static func q5_1Floats(_ raw: RawSpan, count: Int) -> [Float] {
        floats(raw, legacyOrTernary: .q5_1, count: count)
    }

    package static func tq1_0Floats(_ raw: RawSpan, count: Int) -> [Float] {
        floats(raw, legacyOrTernary: .tq1_0, count: count)
    }

    package static func tq2_0Floats(_ raw: RawSpan, count: Int) -> [Float] {
        floats(raw, legacyOrTernary: .tq2_0, count: count)
    }

    static func decode(_ b: RawSpan, legacyOrTernary type: GGUFLegacyOrTernaryType, into y: inout MutableSpan<Float>) {
        switch type {
        case .q4_1: q4_1(b, &y)
        case .q5_0: q5_0(b, &y)
        case .q5_1: q5_1(b, &y)
        case .tq1_0: tq1_0(b, &y)
        case .tq2_0: tq2_0(b, &y)
        }
    }

    static func q4_1(_ b: RawSpan, _ y: inout MutableSpan<Float>) {
        let d = half(b, 0)
        let m = half(b, 2)
        for j in 0 ..< 16 {
            let q = Int(b[4 + j])
            y[j] = d * Float(q & 0x0F) + m
            y[j + 16] = d * Float(q >> 4) + m
        }
    }

    static func q5_0(_ b: RawSpan, _ y: inout MutableSpan<Float>) {
        let d = half(b, 0)
        let qh = u32(b, 2)
        for j in 0 ..< 16 {
            let q = Int(b[6 + j])
            let xh0 = Int(((qh >> j) & 1) << 4)
            let xh1 = Int(((qh >> (j + 16)) & 1) << 4)
            y[j] = d * Float(((q & 0x0F) | xh0) - 16)
            y[j + 16] = d * Float(((q >> 4) | xh1) - 16)
        }
    }

    static func q5_1(_ b: RawSpan, _ y: inout MutableSpan<Float>) {
        let d = half(b, 0)
        let m = half(b, 2)
        let qh = u32(b, 4)
        for j in 0 ..< 16 {
            let q = Int(b[8 + j])
            let xh0 = Int(((qh >> j) & 1) << 4)
            let xh1 = Int(((qh >> (j + 16)) & 1) << 4)
            y[j] = d * Float((q & 0x0F) | xh0) + m
            y[j + 16] = d * Float((q >> 4) | xh1) + m
        }
    }

    static func tq1_0(_ b: RawSpan, _ y: inout MutableSpan<Float>) {
        let d = half(b, 52)
        let pow3: InlineArray<5, UInt8> = [1, 3, 9, 27, 81]
        for n in 0 ..< 5 {
            let factor = pow3[n]
            for m in 0 ..< 32 {
                let q = b[m] &* factor
                let xi = (Int(q) * 3) >> 8
                y[n * 32 + m] = Float(xi - 1) * d
            }
        }
        for n in 0 ..< 5 {
            let factor = pow3[n]
            for m in 0 ..< 16 {
                let q = b[32 + m] &* factor
                let xi = (Int(q) * 3) >> 8
                y[160 + n * 16 + m] = Float(xi - 1) * d
            }
        }
        for n in 0 ..< 4 {
            let factor = pow3[n]
            for m in 0 ..< 4 {
                let q = b[48 + m] &* factor
                let xi = (Int(q) * 3) >> 8
                y[240 + n * 4 + m] = Float(xi - 1) * d
            }
        }
    }

    static func tq2_0(_ b: RawSpan, _ y: inout MutableSpan<Float>) {
        let d = half(b, 64)
        for chunk in 0 ..< 2 {
            let qsOffset = chunk * 32
            let outOffset = chunk * 128
            for l in 0 ..< 4 {
                let shift = l * 2
                for m in 0 ..< 32 {
                    let q = (Int(b[qsOffset + m]) >> shift) & 3
                    y[outOffset + l * 32 + m] = Float(q - 1) * d
                }
            }
        }
    }
}
