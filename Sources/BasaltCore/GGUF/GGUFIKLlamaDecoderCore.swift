import Foundation

public enum GGUFIKLlamaDecoderCore {
    public static let q8_1BlockElements = 32
    public static let q8_1BlockBytes = 36
    public static let q8_KBlockElements = 256
    public static let q8_KBlockBytes = 292
    public static let i2_SBlockElements = 128
    public static let i2_SPackedBlockBytes = 32
    public static let i2_STrailingScaleBytes = 4
    public static let iq1_BNBlockElements = 64
    public static let iq1_BNBlockBytes = 16
    public static let iq2_BNBlockElements = 64
    public static let iq2_BNBlockBytes = 18
    public static let iq4_KBlockElements = 256
    public static let iq4_K144BBlockBytes = 144

    public static func i2_STensorBytes(elementCount: Int) -> Int {
        guard elementCount >= 0, elementCount.isMultiple(of: i2_SBlockElements) else { return -1 }
        return (elementCount / i2_SBlockElements) * i2_SPackedBlockBytes + i2_STrailingScaleBytes
    }

    public static func decodeQ8_1(_ raw: RawSpan, count: Int) throws(BasaltError) -> [Float] {
        try decodeQ8_1WithBlockSums(raw, count: count).values
    }

    public static func decodeQ8_1WithBlockSums(_ raw: RawSpan, count: Int) throws(BasaltError) -> (values: [Float], sums: [Float]) {
        let blocks = try validatedBlocks(
            count: count, elements: q8_1BlockElements, blockBytes: q8_1BlockBytes, actualBytes: raw.byteCount, label: "Q8_1"
        )
        var values = [Float](repeating: 0, count: count)
        var sums = [Float](repeating: 0, count: blocks)
        for block in 0 ..< blocks {
            let base = block * q8_1BlockBytes
            let d = GGUFDequant.half(raw, base)
            sums[block] = GGUFDequant.half(raw, base + 2)
            let outBase = block * q8_1BlockElements
            for j in 0 ..< q8_1BlockElements {
                values[outBase + j] = d * Float(Int8(bitPattern: raw[base + 4 + j]))
            }
        }
        return (values, sums)
    }

    public static func decodeQ8_K(_ raw: RawSpan, count: Int) throws(BasaltError) -> [Float] {
        try decodeQ8_KWithBlockSums(raw, count: count).values
    }

    public static func decodeQ8_KWithBlockSums(_ raw: RawSpan, count: Int) throws(BasaltError) -> (values: [Float], blockSums: [Int16]) {
        let blocks = try validatedBlocks(
            count: count, elements: q8_KBlockElements, blockBytes: q8_KBlockBytes, actualBytes: raw.byteCount, label: "Q8_K"
        )
        var values = [Float](repeating: 0, count: count)
        var blockSums = [Int16](repeating: 0, count: blocks * 16)
        for block in 0 ..< blocks {
            let base = block * q8_KBlockBytes
            let d = Float(bitPattern: GGUFDequant.u32(raw, base))
            let outBase = block * q8_KBlockElements
            for j in 0 ..< q8_KBlockElements {
                values[outBase + j] = d * Float(Int8(bitPattern: raw[base + 4 + j]))
            }
            for s in 0 ..< 16 {
                let rawSum = UInt16(GGUFDequant.u16(raw, base + 260 + 2 * s))
                blockSums[block * 16 + s] = Int16(bitPattern: rawSum)
            }
        }
        return (values, blockSums)
    }

    public static func decodeI2_S(_ raw: RawSpan, count: Int) throws(BasaltError) -> [Float] {
        guard count > 0, count.isMultiple(of: i2_SBlockElements) else {
            throw .invalidRequestStructure(details: "I2_S requires positive count multiple of \(i2_SBlockElements), got \(count)")
        }
        let blocks = count / i2_SBlockElements
        let (packedBytes, packOverflow) = blocks.multipliedReportingOverflow(by: i2_SPackedBlockBytes)
        guard !packOverflow else {
            throw .invalidRequestStructure(details: "I2_S byte size overflows for count \(count)")
        }
        let (expectedBytes, addOverflow) = packedBytes.addingReportingOverflow(i2_STrailingScaleBytes)
        guard !addOverflow, raw.byteCount == expectedBytes else {
            throw .invalidRequestStructure(details: "I2_S byte count mismatch: got \(raw.byteCount), expected \(expectedBytes)")
        }
        let scale = Float(bitPattern: GGUFDequant.u32(raw, packedBytes))
        var values = [Float](repeating: 0, count: count)
        for block in 0 ..< blocks {
            let srcBase = block * i2_SPackedBlockBytes
            let dstBase = block * i2_SBlockElements
            for gp in 0 ..< 32 {
                let packed = Int(raw[srcBase + gp])
                for group in 0 ..< 4 {
                    let code = (packed >> (6 - 2 * group)) & 3
                    let ternary: Float = code == 1 ? 1 : (code == 2 ? -1 : 0)
                    values[dstBase + group * 32 + gp] = ternary * scale
                }
            }
        }
        return values
    }

    public static func decodeIQ1_BN16B(_ raw: RawSpan, count: Int) throws(BasaltError) -> [Float] {
        let blocks = try validatedBlocks(
            count: count, elements: iq1_BNBlockElements, blockBytes: iq1_BNBlockBytes, actualBytes: raw.byteCount, label: "IQ1_BN(16B)"
        )
        let pow3: InlineArray<5, Int> = [1, 3, 9, 27, 81]
        var values = [Float](repeating: 0, count: count)
        for block in 0 ..< blocks {
            let base = block * iq1_BNBlockBytes
            let d = GGUFDequant.half(raw, base + 14)
            let outBase = block * iq1_BNBlockElements
            for byteIndex in 0 ..< 12 {
                let packed = Int(raw[base + byteIndex])
                for digit in 0 ..< 5 {
                    let trit = (packed / pow3[digit]) % 3
                    values[outBase + byteIndex * 5 + digit] = d * Float(trit - 1)
                }
            }
            let tail = Int(raw[base + 12])
            for digit in 0 ..< 4 {
                let trit = (tail / pow3[digit]) % 3
                values[outBase + 60 + digit] = d * Float(trit - 1)
            }
        }
        return values
    }

    public static func decodeIQ2_BN18B(_ raw: RawSpan, count: Int) throws(BasaltError) -> [Float] {
        let blocks = try validatedBlocks(
            count: count, elements: iq2_BNBlockElements, blockBytes: iq2_BNBlockBytes, actualBytes: raw.byteCount, label: "IQ2_BN(18B)"
        )
        var values = [Float](repeating: 0, count: count)
        for block in 0 ..< blocks {
            let base = block * iq2_BNBlockBytes
            let d = GGUFDequant.half(raw, base)
            let outBase = block * iq2_BNBlockElements
            for j in 0 ..< 16 {
                let packed = Int(raw[base + 2 + j])
                values[outBase + j * 4] = d * Float((packed & 3) - 1)
                values[outBase + j * 4 + 1] = d * Float(((packed >> 2) & 3) - 1)
                values[outBase + j * 4 + 2] = d * Float(((packed >> 4) & 3) - 1)
                values[outBase + j * 4 + 3] = d * Float(((packed >> 6) & 3) - 1)
            }
        }
        return values
    }

    public static func decodeIQ4_K144B(_ raw: RawSpan, count: Int) throws(BasaltError) -> [Float] {
        let blocks = try validatedBlocks(
            count: count, elements: iq4_KBlockElements, blockBytes: iq4_K144BBlockBytes, actualBytes: raw.byteCount, label: "IQ4_K(144B)"
        )
        var values = [Float](repeating: 0, count: count)
        for block in 0 ..< blocks {
            decodeIQ4_K144BBlock(raw, base: block * iq4_K144BBlockBytes, into: &values, outBase: block * iq4_KBlockElements)
        }
        return values
    }

    private static func decodeIQ4_K144BBlock(_ raw: RawSpan, base: Int, into values: inout [Float], outBase: Int) {
        let d = GGUFDequant.half(raw, base)
        let extra = GGUFDequant.u16(raw, base + 2)
        for chunk in 0 ..< 8 {
            let loSub = 2 * chunk
            let hiSub = loSub + 1
            let dlLo = iq4KSubScale(raw, base: base, subBlock: loSub, d: d, extra: extra)
            let dlHi = iq4KSubScale(raw, base: base, subBlock: hiSub, d: d, extra: extra)
            let qsBase = base + 16 + chunk * 16
            let dstBase = outBase + chunk * 32
            for j in 0 ..< 16 {
                let packed = Int(raw[qsBase + j])
                values[dstBase + j] = dlLo * Float(ggmlValuesIQ4NL[packed & 0x0F])
                values[dstBase + j + 16] = dlHi * Float(ggmlValuesIQ4NL[packed >> 4])
            }
        }
    }

    private static func iq4KSubScale(_ raw: RawSpan, base: Int, subBlock: Int, d: Float, extra: Int) -> Float {
        let low4 = (Int(raw[base + 8 + subBlock / 2]) >> (4 * (subBlock & 1))) & 0x0F
        let high2 = (Int(raw[base + 4 + subBlock / 4]) >> (2 * (subBlock & 3))) & 0x03
        let ls = low4 | (high2 << 4)
        let sign: Float = (extra & (1 << subBlock)) != 0 ? -1 : 1
        return d * Float(ls - 32) * sign
    }

    private static func validatedBlocks(count: Int, elements: Int, blockBytes: Int, actualBytes: Int, label: String) throws(BasaltError) -> Int {
        guard count > 0, count.isMultiple(of: elements) else {
            throw .invalidRequestStructure(details: "\(label) requires positive count multiple of \(elements), got \(count)")
        }
        let blocks = count / elements
        let (expectedBytes, overflow) = blocks.multipliedReportingOverflow(by: blockBytes)
        guard !overflow, actualBytes == expectedBytes else {
            throw .invalidRequestStructure(details: "\(label) byte count mismatch: got \(actualBytes), expected \(expectedBytes)")
        }
        return blocks
    }
}
