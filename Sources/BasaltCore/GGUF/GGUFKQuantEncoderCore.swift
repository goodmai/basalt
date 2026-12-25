import Foundation

public enum GGUFKQuantProfile: String, Sendable, Equatable, CaseIterable {
    case q8_0 = "Q8_0"
    case q4_K = "Q4_K"
    case q4_K_M = "Q4_K_M"
    case q5_K = "Q5_K"
    case q5_K_M = "Q5_K_M"
    case q6_K = "Q6_K"
    case iq4_XS = "IQ4_XS"

    public var primaryType: GGMLType {
        switch self {
        case .q8_0: .q8_0
        case .q4_K, .q4_K_M: .q4K
        case .q5_K, .q5_K_M: .q5K
        case .q6_K: .q6K
        case .iq4_XS: .iq4XS
        }
    }

    public func tensorType(forName name: String) -> GGMLType {
        switch self {
        case .q4_K_M, .q5_K_M:
            let lower = name.lowercased()
            let promoted = lower.contains("token_embd")
                || lower.contains("output.weight")
                || lower.contains("lm_head")
                || lower.contains("attn_v")
                || lower.contains("v_proj")
                || lower.contains("ffn_down")
                || lower.contains("down_proj")
            return promoted ? .q6K : primaryType
        default:
            return primaryType
        }
    }
}

public enum GGUFKQuantEncoderCore {
    public static let q8_0BlockElements = 32
    public static let q8_0BlockBytes = 34
    public static let kQuantBlockElements = 256
    public static let q4_KBlockBytes = 144
    public static let q5_KBlockBytes = 176
    public static let q6_KBlockBytes = 210
    public static let iq4_XSBlockBytes = 136

    public static func encode(_ values: [Float], as type: GGMLType) throws(BasaltError) -> Data {
        switch type {
        case .q8_0: try encodeQ8_0(values.span)
        case .q4K: try encodeQ4_K(values.span)
        case .q5K: try encodeQ5_K(values.span)
        case .q6K: try encodeQ6_K(values.span)
        case .iq4XS: try encodeIQ4_XS(values.span)
        default:
            throw .invalidRequestStructure(details: "GGUFKQuantEncoderCore does not support \(type.name)")
        }
    }

    public static func encodeQ8_0(_ values: [Float]) throws(BasaltError) -> Data {
        try encodeQ8_0(values.span)
    }

    public static func encodeQ8_0(_ values: Span<Float>) throws(BasaltError) -> Data {
        let blocks = try GGUFKQuantBlockHelpers.validatedBlocks(count: values.count, elements: q8_0BlockElements, label: "Q8_0")
        try GGUFKQuantBlockHelpers.validateFinite(values, label: "Q8_0")
        var out = [UInt8](repeating: 0, count: blocks * q8_0BlockBytes)
        for block in 0 ..< blocks {
            try encodeQ8_0Block(values, inBase: block * q8_0BlockElements, into: &out, outBase: block * q8_0BlockBytes)
        }
        return Data(out)
    }

    public static func encodeQ4_K(_ values: [Float]) throws(BasaltError) -> Data {
        try encodeQ4_K(values.span)
    }

    public static func encodeQ4_K(_ values: Span<Float>) throws(BasaltError) -> Data {
        let blocks = try GGUFKQuantBlockHelpers.validatedBlocks(count: values.count, elements: kQuantBlockElements, label: "Q4_K")
        try GGUFKQuantBlockHelpers.validateFinite(values, label: "Q4_K")
        var out = [UInt8](repeating: 0, count: blocks * q4_KBlockBytes)
        for block in 0 ..< blocks {
            try encodeQ4_KBlock(values, inBase: block * kQuantBlockElements, into: &out, outBase: block * q4_KBlockBytes)
        }
        return Data(out)
    }

    public static func encodeQ5_K(_ values: [Float]) throws(BasaltError) -> Data {
        try encodeQ5_K(values.span)
    }

    public static func encodeQ5_K(_ values: Span<Float>) throws(BasaltError) -> Data {
        let blocks = try GGUFKQuantBlockHelpers.validatedBlocks(count: values.count, elements: kQuantBlockElements, label: "Q5_K")
        try GGUFKQuantBlockHelpers.validateFinite(values, label: "Q5_K")
        var out = [UInt8](repeating: 0, count: blocks * q5_KBlockBytes)
        for block in 0 ..< blocks {
            try encodeQ5_KBlock(values, inBase: block * kQuantBlockElements, into: &out, outBase: block * q5_KBlockBytes)
        }
        return Data(out)
    }

    private static func encodeQ8_0Block(_ values: Span<Float>, inBase: Int, into out: inout [UInt8], outBase: Int) throws(BasaltError) {
        var amax: Float = 0
        for j in 0 ..< q8_0BlockElements {
            let magnitude = abs(values[inBase + j])
            if magnitude > amax { amax = magnitude }
        }
        let dHalf = Float16(amax / 127.0)
        guard amax.isFinite, dHalf.isFinite else {
            throw .invalidRequestStructure(details: "Q8_0 block scale exceeds Float16 range")
        }
        let dEff = Float(dHalf)
        let invD: Float = (dEff > 0 && dEff.isFinite) ? (1.0 / dEff) : 0
        GGUFKQuantBlockHelpers.writeU16LE(dHalf.bitPattern, into: &out, at: outBase)
        for j in 0 ..< q8_0BlockElements {
            let q = max(-127, min(127, Int((values[inBase + j] * invD).rounded())))
            out[outBase + 2 + j] = UInt8(bitPattern: Int8(q))
        }
    }

    private static func encodeQ4_KBlock(_ values: Span<Float>, inBase: Int, into out: inout [UInt8], outBase: Int) throws(BasaltError) {
        let plan = try GGUFKQuantBlockHelpers.buildScaleMinPlan(values, inBase: inBase, maxQ: 15, label: "Q4_K")
        GGUFKQuantBlockHelpers.writeU16LE(plan.dHalf.bitPattern, into: &out, at: outBase)
        GGUFKQuantBlockHelpers.writeU16LE(plan.dminHalf.bitPattern, into: &out, at: outBase + 2)
        GGUFKQuantBlockHelpers.packScaleMin12(scales: plan.scales, mins: plan.mins, into: &out, at: outBase + 4)
        for group in 0 ..< 4 {
            let loBase = (2 * group) * 32
            let hiBase = (2 * group + 1) * 32
            for l in 0 ..< 32 {
                let qLo = Int(plan.quants[loBase + l])
                let qHi = Int(plan.quants[hiBase + l])
                out[outBase + 16 + group * 32 + l] = UInt8(qLo | (qHi << 4))
            }
        }
    }

    private static func encodeQ5_KBlock(_ values: Span<Float>, inBase: Int, into out: inout [UInt8], outBase: Int) throws(BasaltError) {
        let plan = try GGUFKQuantBlockHelpers.buildScaleMinPlan(values, inBase: inBase, maxQ: 31, label: "Q5_K")
        GGUFKQuantBlockHelpers.writeU16LE(plan.dHalf.bitPattern, into: &out, at: outBase)
        GGUFKQuantBlockHelpers.writeU16LE(plan.dminHalf.bitPattern, into: &out, at: outBase + 2)
        GGUFKQuantBlockHelpers.packScaleMin12(scales: plan.scales, mins: plan.mins, into: &out, at: outBase + 4)
        for g in 0 ..< 8 {
            let shift = 4 * (g & 1)
            let qsBase = outBase + 48 + (g / 2) * 32
            let bit = UInt8(1 << g)
            for l in 0 ..< 32 {
                let q = Int(plan.quants[g * 32 + l])
                out[qsBase + l] |= UInt8((q & 0x0F) << shift)
                if (q & 0x10) != 0 {
                    out[outBase + 16 + l] |= bit
                }
            }
        }
    }
}

extension GGUFKQuantEncoderCore {
    public static func encodeQ6_K(_ values: [Float]) throws(BasaltError) -> Data {
        try encodeQ6_K(values.span)
    }

    public static func encodeQ6_K(_ values: Span<Float>) throws(BasaltError) -> Data {
        let blocks = try GGUFKQuantBlockHelpers.validatedBlocks(count: values.count, elements: kQuantBlockElements, label: "Q6_K")
        try GGUFKQuantBlockHelpers.validateFinite(values, label: "Q6_K")
        var out = [UInt8](repeating: 0, count: blocks * q6_KBlockBytes)
        for block in 0 ..< blocks {
            try encodeQ6_KBlock(values, inBase: block * kQuantBlockElements, into: &out, outBase: block * q6_KBlockBytes)
        }
        return Data(out)
    }

    public static func encodeIQ4_XS(_ values: [Float]) throws(BasaltError) -> Data {
        try encodeIQ4_XS(values.span)
    }

    public static func encodeIQ4_XS(_ values: Span<Float>) throws(BasaltError) -> Data {
        let blocks = try GGUFKQuantBlockHelpers.validatedBlocks(count: values.count, elements: kQuantBlockElements, label: "IQ4_XS")
        try GGUFKQuantBlockHelpers.validateFinite(values, label: "IQ4_XS")
        var out = [UInt8](repeating: 0, count: blocks * iq4_XSBlockBytes)
        for block in 0 ..< blocks {
            try encodeIQ4_XSBlock(values, inBase: block * kQuantBlockElements, into: &out, outBase: block * iq4_XSBlockBytes)
        }
        return Data(out)
    }

    private static func encodeQ6_KBlock(_ values: Span<Float>, inBase: Int, into out: inout [UInt8], outBase: Int) throws(BasaltError) {
        var subScales = InlineArray<16, Float>(repeating: 0)
        var maxScale: Float = 0
        for sb in 0 ..< 16 {
            var amax: Float = 0
            for l in 0 ..< 16 {
                let magnitude = abs(values[inBase + sb * 16 + l])
                if magnitude > amax { amax = magnitude }
            }
            let scale = amax / 31.0
            subScales[sb] = scale
            if scale > maxScale { maxScale = scale }
        }
        let dHalf = Float16(maxScale > 0 ? maxScale / 127.0 : 0)
        guard maxScale.isFinite, dHalf.isFinite else {
            throw .invalidRequestStructure(details: "Q6_K block scale exceeds Float16 range")
        }
        let dEff = Float(dHalf)
        var quants = InlineArray<256, UInt8>(repeating: 0)
        for sb in 0 ..< 16 {
            let sc = (dEff > 0 && dEff.isFinite) ? max(-128, min(127, Int((subScales[sb] / dEff).rounded()))) : 0
            out[outBase + 192 + sb] = UInt8(bitPattern: Int8(sc))
            let dl = dEff * Float(sc)
            let invDL: Float = (dl > 0 && dl.isFinite) ? (1.0 / dl) : 0
            for l in 0 ..< 16 {
                let q = max(-32, min(31, Int((values[inBase + sb * 16 + l] * invDL).rounded())))
                quants[sb * 16 + l] = UInt8(q + 32)
            }
        }
        packQ6_KQuants(quants, into: &out, outBase: outBase)
        GGUFKQuantBlockHelpers.writeU16LE(dHalf.bitPattern, into: &out, at: outBase + 208)
    }

    private static func packQ6_KQuants(_ quants: borrowing InlineArray<256, UInt8>, into out: inout [UInt8], outBase: Int) {
        for chunk in 0 ..< 2 {
            let qlBase = outBase + chunk * 64
            let qhBase = outBase + 128 + chunk * 32
            let yBase = chunk * 128
            for l in 0 ..< 32 {
                let u0 = Int(quants[yBase + l])
                let u1 = Int(quants[yBase + l + 32])
                let u2 = Int(quants[yBase + l + 64])
                let u3 = Int(quants[yBase + l + 96])
                out[qlBase + l] = UInt8((u0 & 0x0F) | ((u2 & 0x0F) << 4))
                out[qlBase + l + 32] = UInt8((u1 & 0x0F) | ((u3 & 0x0F) << 4))
                let top = ((u0 >> 4) & 3) | (((u1 >> 4) & 3) << 2) | (((u2 >> 4) & 3) << 4) | (((u3 >> 4) & 3) << 6)
                out[qhBase + l] = UInt8(top)
            }
        }
    }

    private static func encodeIQ4_XSBlock(_ values: Span<Float>, inBase: Int, into out: inout [UInt8], outBase: Int) throws(BasaltError) {
        var subScales = InlineArray<8, Float>(repeating: 0)
        var maxScale: Float = 0
        for ib in 0 ..< 8 {
            var amax: Float = 0
            for j in 0 ..< 32 {
                let magnitude = abs(values[inBase + ib * 32 + j])
                if magnitude > amax { amax = magnitude }
            }
            let scale = amax / 127.0
            subScales[ib] = scale
            if scale > maxScale { maxScale = scale }
        }
        let dHalf = Float16(maxScale > 0 ? maxScale / 31.0 : 0)
        guard maxScale.isFinite, dHalf.isFinite else {
            throw .invalidRequestStructure(details: "IQ4_XS block scale exceeds Float16 range")
        }
        let dEff = Float(dHalf)
        GGUFKQuantBlockHelpers.writeU16LE(dHalf.bitPattern, into: &out, at: outBase)
        var high: UInt16 = 0
        for ib in 0 ..< 8 {
            let qScale = (dEff > 0 && dEff.isFinite) ? max(-32, min(31, Int((subScales[ib] / dEff).rounded()))) : 0
            let ls = qScale + 32
            out[outBase + 4 + ib / 2] |= UInt8((ls & 0x0F) << (4 * (ib % 2)))
            high |= UInt16((ls >> 4) & 3) << UInt16(2 * ib)
            let dl = dEff * Float(ls - 32)
            for j in 0 ..< 16 {
                let qLo = nearestIQ4NLIndex(values[inBase + ib * 32 + j], scale: dl)
                let qHi = nearestIQ4NLIndex(values[inBase + ib * 32 + j + 16], scale: dl)
                out[outBase + 8 + ib * 16 + j] = UInt8(qLo | (qHi << 4))
            }
        }
        GGUFKQuantBlockHelpers.writeU16LE(high, into: &out, at: outBase + 2)
    }

    private static func nearestIQ4NLIndex(_ value: Float, scale: Float) -> Int {
        guard scale != 0, scale.isFinite else { return 8 }
        var bestIndex = 0
        var bestError = abs(value - scale * Float(ggmlValuesIQ4NL[0]))
        for index in 1 ..< 16 {
            let error = abs(value - scale * Float(ggmlValuesIQ4NL[index]))
            if error < bestError {
                bestError = error
                bestIndex = index
            }
        }
        return bestIndex
    }
}

private enum GGUFKQuantBlockHelpers {
    struct ScaleMinPlan {
        let dHalf: Float16
        let dminHalf: Float16
        let scales: InlineArray<8, Int>
        let mins: InlineArray<8, Int>
        let quants: InlineArray<256, UInt8>
    }

    struct SubBlockRanges {
        let scales: InlineArray<8, Float>
        let mins: InlineArray<8, Float>
        let maxScale: Float
        let maxMin: Float
    }

    static func computeSubBlockRanges(_ values: Span<Float>, inBase: Int, maxQ: Int) -> SubBlockRanges {
        var subScales = InlineArray<8, Float>(repeating: 0)
        var subMins = InlineArray<8, Float>(repeating: 0)
        var maxScale: Float = 0
        var maxMin: Float = 0
        for g in 0 ..< 8 {
            var lo: Float = 0
            var hi = values[inBase + g * 32]
            for l in 0 ..< 32 {
                let v = values[inBase + g * 32 + l]
                if v < lo { lo = v }
                if v > hi { hi = v }
            }
            let scale = (hi - lo) / Float(maxQ)
            let negMin = -lo
            subScales[g] = scale
            subMins[g] = negMin
            if scale > maxScale { maxScale = scale }
            if negMin > maxMin { maxMin = negMin }
        }
        return SubBlockRanges(scales: subScales, mins: subMins, maxScale: maxScale, maxMin: maxMin)
    }

    static func buildScaleMinPlan(_ values: Span<Float>, inBase: Int, maxQ: Int, label: String) throws(BasaltError) -> ScaleMinPlan {
        let ranges = computeSubBlockRanges(values, inBase: inBase, maxQ: maxQ)
        guard ranges.maxScale.isFinite, ranges.maxMin.isFinite else {
            throw .invalidRequestStructure(details: "\(label) block range overflows Float")
        }
        let dHalf = Float16(ranges.maxScale > 0 ? ranges.maxScale / 63.0 : 0)
        let dminHalf = Float16(ranges.maxMin > 0 ? ranges.maxMin / 63.0 : 0)
        guard dHalf.isFinite, dminHalf.isFinite else {
            throw .invalidRequestStructure(details: "\(label) block scale/min exceeds Float16 range")
        }
        let (dEff, dminEff) = (Float(dHalf), Float(dminHalf))
        var scales = InlineArray<8, Int>(repeating: 0)
        var mins = InlineArray<8, Int>(repeating: 0)
        var quants = InlineArray<256, UInt8>(repeating: 0)
        for g in 0 ..< 8 {
            let sc = clampScale6(ranges.scales[g], step: dEff)
            let mn = clampScale6(ranges.mins[g], step: dminEff)
            scales[g] = sc
            mins[g] = mn
            let params = SubBlockQuantParams(scale: dEff * Float(sc), minVal: dminEff * Float(mn), maxQ: maxQ)
            quantizeSubBlock(values, offset: inBase + g * 32, params: params, into: &quants, outOffset: g * 32)
        }
        return ScaleMinPlan(dHalf: dHalf, dminHalf: dminHalf, scales: scales, mins: mins, quants: quants)
    }

    static func clampScale6(_ value: Float, step: Float) -> Int {
        guard step > 0, step.isFinite else { return 0 }
        return max(0, min(63, Int((value / step).rounded())))
    }

    struct SubBlockQuantParams {
        let scale: Float
        let minVal: Float
        let maxQ: Int
    }

    static func quantizeSubBlock(
        _ values: Span<Float>,
        offset: Int,
        params: SubBlockQuantParams,
        into quants: inout InlineArray<256, UInt8>,
        outOffset: Int
    ) {
        let invScale: Float = (params.scale > 0 && params.scale.isFinite) ? (1.0 / params.scale) : 0
        for l in 0 ..< 32 {
            let q = max(0, min(params.maxQ, Int(((values[offset + l] + params.minVal) * invScale).rounded())))
            quants[outOffset + l] = UInt8(q)
        }
    }

    static func packScaleMin12(scales: borrowing InlineArray<8, Int>, mins: borrowing InlineArray<8, Int>, into out: inout [UInt8], at base: Int) {
        for j in 0 ..< 4 {
            out[base + j] = UInt8((scales[j] & 63) | ((scales[j + 4] >> 4) << 6))
            out[base + j + 4] = UInt8((mins[j] & 63) | ((mins[j + 4] >> 4) << 6))
            out[base + j + 8] = UInt8((scales[j + 4] & 0x0F) | ((mins[j + 4] & 0x0F) << 4))
        }
    }

    static func validatedBlocks(count: Int, elements: Int, label: String) throws(BasaltError) -> Int {
        guard count > 0, count.isMultiple(of: elements) else {
            throw .invalidRequestStructure(details: "\(label) encode requires positive count multiple of \(elements), got \(count)")
        }
        return count / elements
    }

    static func validateFinite(_ values: Span<Float>, label: String) throws(BasaltError) {
        for index in 0 ..< values.count where !values[index].isFinite {
            throw .invalidRequestStructure(details: "\(label) encode requires finite values; index \(index) is non-finite")
        }
    }

    static func writeU16LE(_ value: UInt16, into out: inout [UInt8], at offset: Int) {
        let le = value.littleEndian
        out[offset] = UInt8(truncatingIfNeeded: le)
        out[offset + 1] = UInt8(truncatingIfNeeded: le >> 8)
    }
}
