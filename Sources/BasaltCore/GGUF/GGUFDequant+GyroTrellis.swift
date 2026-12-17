import Foundation

extension GGUFDequant {
    package static let gyroTrellisLUTU32: [UInt32] = gyroTrellisLUTLo + gyroTrellisLUTHi

    package static let gyroTrellisLUTF32: [Float] = {
        var out = [Float](repeating: 0, count: 4096)
        for i in 0 ..< 2048 {
            let word = gyroTrellisLUTU32[i]
            out[2 * i] = Float(Float16(bitPattern: UInt16(word & 0xFFFF)))
            out[2 * i + 1] = Float(Float16(bitPattern: UInt16(word >> 16)))
        }
        return out
    }()

    package static let gyroTrellisLUTI8: [Int8] = {
        let inv: Float = 1.0 / gyroCodebookI8Scale
        return gyroTrellisLUTF32.map { val in
            let q = Int((val * inv).rounded(.toNearestOrEven))
            return Int8(max(-127, min(127, q)))
        }
    }()

    package static func floats(_ raw: RawSpan, gyroTrellis type: GGUFGyroTrellisType, count: Int) -> [Float] {
        let (elements, bytes) = type.block
        precondition(count >= 0 && count.isMultiple(of: elements) && raw.byteCount == (count / elements) * bytes)
        return [Float](capacity: count) { out in
            var block = InlineArray<128, Float>(repeating: 0)
            for index in 0 ..< count / elements {
                let source = raw.extracting(index * bytes ..< (index + 1) * bytes)
                var target = block.mutableSpan
                decode(source, gyroTrellis: type, into: &target)
                for offset in 0 ..< elements { out.append(block[offset]) }
            }
        }
    }

    package static func floats(_ data: Data, gyroTrellis type: GGUFGyroTrellisType, count: Int) -> [Float] {
        floats(data.bytes, gyroTrellis: type, count: count)
    }

    package static func tq2TFloats(_ raw: RawSpan, count: Int) -> [Float] {
        floats(raw, gyroTrellis: .tq2T, count: count)
    }

    package static func tqk6Floats(_ raw: RawSpan, count: Int) -> [Float] {
        floats(raw, gyroTrellis: .tqk6, count: count)
    }

    package static func tqk7Floats(_ raw: RawSpan, count: Int) -> [Float] {
        floats(raw, gyroTrellis: .tqk7, count: count)
    }

    package static func tqp5Floats(_ raw: RawSpan, count: Int) -> [Float] {
        floats(raw, gyroTrellis: .tqp5, count: count)
    }

    package static func tqp6Floats(_ raw: RawSpan, count: Int) -> [Float] {
        floats(raw, gyroTrellis: .tqp6, count: count)
    }

    package static func tqp7Floats(_ raw: RawSpan, count: Int) -> [Float] {
        floats(raw, gyroTrellis: .tqp7, count: count)
    }

    static func decode(_ b: RawSpan, gyroTrellis type: GGUFGyroTrellisType, into y: inout MutableSpan<Float>) {
        if type.isPairTrellis {
            deqTQP(kBits: type.kBits, b, &y)
        } else {
            deqTQ(kBits: type.kBits, b, &y)
        }
    }

    private static func deqTQ(kBits: Int, _ b: RawSpan, _ y: inout MutableSpan<Float>) {
        let d = half(b, 0)
        let lut = gyroTrellisLUTF32
        let nb = 4 * kBits
        let wrap: UInt64 = kBits == 8 ? 0 : (UInt64(u32(b, 2 + nb - 4)) | (UInt64(u32(b, 2)) << 32))
        for t in 0 ..< 32 {
            let state: UInt32
            if kBits == 8 {
                let prev = UInt32(b[2 + ((t + 31) & 31)])
                let curr = UInt32(b[2 + t])
                state = ((prev << 8) | curr) & 0x7FFF
            } else {
                let off = (31 - t) * kBits
                let byteIdx = off >> 3
                let v: UInt32 = byteIdx + 4 <= nb
                    ? (u32(b, 2 + byteIdx) >> UInt32(off & 7))
                    : UInt32(truncatingIfNeeded: wrap >> UInt64(off - 8 * (nb - 4)))
                state = v & 0x7FFF
            }
            let x = state &* 0x9E37_79B1
            let pa = Int(x >> 21)
            let pb = Int((x >> 10) & 2047)
            y[4 * t] = lut[2 * pa] * d
            y[4 * t + 1] = lut[2 * pa + 1] * d
            y[4 * t + 2] = lut[2 * pb] * d
            y[4 * t + 3] = lut[2 * pb + 1] * d
        }
    }

    private static func deqTQP(kBits: Int, _ b: RawSpan, _ y: inout MutableSpan<Float>) {
        let d = half(b, 0)
        let lut = gyroTrellisLUTF32
        let nbytes = 8 * kBits
        for t in 0 ..< 64 {
            let off = (63 - t) * kBits
            let i0 = off >> 3
            let w = UInt32(b[2 + i0])
                | (UInt32(b[2 + (i0 + 1) % nbytes]) << 8)
                | (UInt32(b[2 + (i0 + 2) % nbytes]) << 16)
            let s = (w >> UInt32(off & 7)) & 0x7FFF
            let p = Int((s &* 0x9E37_79B1) >> 21)
            y[2 * t] = lut[2 * p] * d
            y[2 * t + 1] = lut[2 * p + 1] * d
        }
    }

    package static func gyroHadamardRotate128(_ values: [Float], signs: [Float]? = nil) -> [Float] {
        precondition(values.count.isMultiple(of: 128), "gyroHadamardRotate128 requires length multiple of 128")
        var out = values
        let invSqrt128: Float = 1.0 / Float(128.0).squareRoot()
        for blk in stride(from: 0, to: out.count, by: 128) {
            if let signs {
                for i in 0 ..< 128 { out[blk + i] *= signs[blk + i] }
            }
            var h = 1
            while h < 128 {
                for i in stride(from: 0, to: 128, by: h * 2) {
                    for j in 0 ..< h {
                        let a = out[blk + i + j]
                        let c = out[blk + i + j + h]
                        out[blk + i + j] = a + c
                        out[blk + i + j + h] = a - c
                    }
                }
                h <<= 1
            }
            for i in 0 ..< 128 { out[blk + i] *= invSqrt128 }
        }
        return out
    }
}
