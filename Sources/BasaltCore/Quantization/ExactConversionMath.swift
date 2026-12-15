import Foundation

public enum ExactConversionRoundingMode: String, Sendable, Codable, Equatable, CaseIterable {
    case bankers
    case plain
    case down
    case up

    var nsMode: NSDecimalNumber.RoundingMode {
        switch self {
        case .bankers: .bankers
        case .plain: .plain
        case .down: .down
        case .up: .up
        }
    }
}

public enum ExactConversionMath {
    private static let ln2Decimal = Decimal(string: "0.69314718055994530941723212145817656808")!
    private static let sqrt2Decimal = Decimal(string: "1.41421356237309504880168872420969807857")!
    private static let invSqrt2Decimal = Decimal(string: "0.70710678118654752440084436210484903928")!
    private static let halfDecimal = Decimal(string: "0.5")!

    public static func roundDecimal(
        _ value: Decimal,
        scale: Int,
        mode: ExactConversionRoundingMode = .bankers
    ) -> Decimal {
        var source = value
        var rounded = Decimal()
        NSDecimalRound(&rounded, &source, scale, mode.nsMode)
        return rounded
    }

    public static func negativeExpF32(_ x: Float) -> Float {
        if x.isNaN { return .nan }
        if x == .infinity { return 0 }
        if x == -.infinity { return .infinity }
        return expF32(-x)
    }

    public static func expF32(_ x: Float) -> Float {
        if x.isNaN { return .nan }
        if x == .infinity { return .infinity }
        if x == -.infinity { return 0 }
        if x == 0 { return 1 }
        if x > 89 { return .infinity }
        if x < -104 { return 0 }
        let xDec = Decimal(Double(x))
        let k = Int((Double(x) / 0.6931471805599453).rounded())
        let mantissa = taylorExp(subtract(xDec, multiply(Decimal(k), ln2Decimal)))
        return roundToFloat(mantissa, binaryScale: k, mode: .bankers)
    }

    public static func ropeInvFreqF32(
        headDim: Int,
        theta: Decimal = Decimal(10_000)
    ) -> [Float] {
        guard headDim >= 2, let lnTheta = lnDecimal(theta) else { return [] }
        let pairs = headDim / 2
        let dimDec = Decimal(headDim)
        var freqs: [Float] = []
        freqs.reserveCapacity(pairs)
        for index in 0 ..< pairs {
            let exponent = divide(multiply(Decimal(-2 * index), lnTheta), dimDec)
            let k = Int((NSDecimalNumber(decimal: exponent).doubleValue / 0.6931471805599453).rounded())
            let mantissa = taylorExp(subtract(exponent, multiply(Decimal(k), ln2Decimal)))
            freqs.append(roundToFloat(mantissa, binaryScale: k, mode: .bankers))
        }
        return freqs
    }

    public static func quantizationScaleF32(
        maxAbs: Decimal,
        maxQuantLevel: Decimal,
        mode: ExactConversionRoundingMode = .bankers
    ) -> Float {
        guard !maxAbs.isNaN, !maxQuantLevel.isNaN, maxQuantLevel > 0, maxAbs >= 0 else { return 0 }
        let ratio = divide(maxAbs, maxQuantLevel, mode: mode)
        return roundToFloat(ratio, binaryScale: 0, mode: mode)
    }

    public static func lnDecimal(_ value: Decimal) -> Decimal? {
        guard value > 0 else { return nil }
        if value == 1 { return 0 }
        var mag = value
        var k = 0
        let two = Decimal(2)
        while mag > sqrt2Decimal {
            mag = divide(mag, two)
            k += 1
        }
        while mag < invSqrt2Decimal {
            mag = multiply(mag, two)
            k -= 1
        }
        let y = divide(subtract(mag, 1), add(mag, 1))
        let y2 = multiply(y, y)
        var term = y
        var sum = y
        for n in 1 ... 24 {
            term = multiply(term, y2)
            let step = divide(term, Decimal(2 * n + 1))
            let next = add(sum, step)
            if next == sum { break }
            sum = next
        }
        let lnM = multiply(two, sum)
        return add(lnM, multiply(Decimal(k), ln2Decimal))
    }

    public static func roundToFloat(
        _ value: Decimal,
        binaryScale: Int = 0,
        mode: ExactConversionRoundingMode = .bankers
    ) -> Float {
        if value.isNaN { return .nan }
        if value.isZero { return 0 }
        let negative = value < 0
        let (mag, exp2) = normalizeBinary(negative ? -value : value, initialScale: binaryScale)
        if exp2 > 127 { return overflowFloat(negative: negative, mode: mode) }
        if exp2 < -150 { return underflowFloat(negative: negative, mode: mode) }
        let shiftBits = exp2 >= -126 ? 23 : (23 + (exp2 + 126))
        let scaled = shiftDecimalByPow2(mag, shiftBits: shiftBits)
        var floored = Decimal()
        var mutableScaled = scaled
        NSDecimalRound(&floored, &mutableScaled, 0, .down)
        var significand = NSDecimalNumber(decimal: floored).uint64Value
        let frac = subtract(scaled, floored)
        if shouldRoundUp(frac: frac, significand: significand, negative: negative, mode: mode) {
            significand += 1
        }
        return assembleFloat32(significand: significand, exp2: exp2, negative: negative, mode: mode)
    }

    private static func overflowFloat(negative: Bool, mode: ExactConversionRoundingMode) -> Float {
        let clampFinite = (mode == .down && !negative) || (mode == .up && negative)
        let mag: Float = clampFinite ? .greatestFiniteMagnitude : .infinity
        return negative ? -mag : mag
    }

    private static func underflowFloat(negative: Bool, mode: ExactConversionRoundingMode) -> Float {
        let roundAwayFromZero = (mode == .up && !negative) || (mode == .down && negative)
        let mag: Float = roundAwayFromZero ? .leastNonzeroMagnitude : 0.0
        return negative ? -mag : mag
    }

    private static func normalizeBinary(_ value: Decimal, initialScale: Int) -> (Decimal, Int) {
        var mag = value
        var exp2 = initialScale
        let two = Decimal(2)
        let pow2_16 = Decimal(65_536)
        let invPow2_16 = divide(Decimal(1), pow2_16)
        while mag >= pow2_16 {
            mag = multiply(mag, invPow2_16)
            exp2 += 16
        }
        while mag < invPow2_16 {
            mag = multiply(mag, pow2_16)
            exp2 -= 16
        }
        while mag >= two {
            mag = divide(mag, two)
            exp2 += 1
        }
        while mag < 1 {
            mag = multiply(mag, two)
            exp2 -= 1
        }
        return (mag, exp2)
    }

    private static func shiftDecimalByPow2(_ value: Decimal, shiftBits: Int) -> Decimal {
        if shiftBits > 0 {
            return multiply(value, Decimal(Int64(1) << shiftBits))
        }
        if shiftBits < 0 {
            return divide(value, Decimal(Int64(1) << (-shiftBits)))
        }
        return value
    }

    private static func shouldRoundUp(
        frac: Decimal,
        significand: UInt64,
        negative: Bool,
        mode: ExactConversionRoundingMode
    ) -> Bool {
        switch mode {
        case .bankers:
            return frac > halfDecimal || (frac == halfDecimal && (significand & 1) == 1)
        case .plain:
            return frac >= halfDecimal
        case .down:
            return negative && !frac.isZero
        case .up:
            return !negative && !frac.isZero
        }
    }

    private static func assembleFloat32(
        significand: UInt64,
        exp2: Int,
        negative: Bool,
        mode: ExactConversionRoundingMode
    ) -> Float {
        var q = significand
        var bits: UInt32
        if exp2 >= -126 {
            var biased = exp2 + 127
            if q >= (1 << 24) {
                q >>= 1
                biased += 1
            }
            if biased >= 255 {
                return overflowFloat(negative: negative, mode: mode)
            }
            bits = (UInt32(biased) << 23) | UInt32(q & 0x7F_FFFF)
        } else if q >= (1 << 23) {
            bits = (1 << 23) | UInt32(q & 0x7F_FFFF)
        } else {
            bits = UInt32(q)
        }
        if negative { bits |= 0x8000_0000 }
        return Float(bitPattern: bits)
    }
}

extension ExactConversionMath {
    private static func taylorExp(_ r: Decimal) -> Decimal {
        var sum = Decimal(1)
        var term = Decimal(1)
        for n in 1 ... 32 {
            term = divide(multiply(term, r), Decimal(n))
            let next = add(sum, term)
            if next == sum { break }
            sum = next
        }
        return sum
    }

    private static func add(_ a: Decimal, _ b: Decimal, mode: ExactConversionRoundingMode = .bankers) -> Decimal {
        var lhs = a, rhs = b, out = Decimal()
        _ = NSDecimalAdd(&out, &lhs, &rhs, mode.nsMode)
        return out
    }

    private static func subtract(_ a: Decimal, _ b: Decimal, mode: ExactConversionRoundingMode = .bankers) -> Decimal {
        var lhs = a, rhs = b, out = Decimal()
        _ = NSDecimalSubtract(&out, &lhs, &rhs, mode.nsMode)
        return out
    }

    private static func multiply(_ a: Decimal, _ b: Decimal, mode: ExactConversionRoundingMode = .bankers) -> Decimal {
        var lhs = a, rhs = b, out = Decimal()
        _ = NSDecimalMultiply(&out, &lhs, &rhs, mode.nsMode)
        return out
    }

    private static func divide(_ a: Decimal, _ b: Decimal, mode: ExactConversionRoundingMode = .bankers) -> Decimal {
        var lhs = a, rhs = b, out = Decimal()
        _ = NSDecimalDivide(&out, &lhs, &rhs, mode.nsMode)
        return out
    }
}
