import Foundation
import MLX

package enum TrellisSRAMMetalKernels {
    package static let fibonacciHashMultiplier: UInt32 = 0x9E37_79B1
    package static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    package static let simdgroups = 8
    package static let rowsPerHalfWarp = 4
    package static let maxThreadgroups = 160
    package static let tileBytes = 64 << 20

    private struct DispatchSpec {
        let matvec: MLXFast.MLXFastKernel
        let denseBt: MLXFast.MLXFastKernel
        let template: [(String, any KernelTemplateArg)]
        let meta: MLXArray?
    }

    package static func chunkWidth(inFeatures: Int, groupSize: Int) -> Int {
        (inFeatures.isMultiple(of: 256) && 16.isMultiple(of: groupSize)) ? 16 : 8
    }

    package static func supports(format: LAMQFormat, inFeatures: Int, outFeatures: Int) -> Bool {
        guard inFeatures > 0, outFeatures > 0 else { return false }
        let ch = chunkWidth(inFeatures: inFeatures, groupSize: format.groupSize)
        guard inFeatures.isMultiple(of: ch), ch.isMultiple(of: format.groupSize) else { return false }
        return format.isTrellis
            ? (inFeatures * format.bitsPerWeight).isMultiple(of: 32)
            : (inFeatures * format.bitsPerWeight).isMultiple(of: 8)
    }

    static func cleanFloat(_ array: MLXArray) -> MLXArray {
        supportedDTypes.contains(array.dtype)
            ? array
            : array.asType(.float32, stream: array.dtype == .float64 ? .cpu : .default)
    }

    static func onCPUIfFloat64(_ dtypes: [DType?], _ body: () -> MLXArray) -> MLXArray {
        if Device.defaultDevice() == .gpu, dtypes.contains(.float64) {
            return Device.withDefaultDevice(.cpu, body)
        }
        return body()
    }

    static func threadgroupCount(blocks: Int) -> Int {
        let halfWarpsPerTG = simdgroups * 2
        return max(1, min(maxThreadgroups, (blocks + halfWarpsPerTG - 1) / halfWarpsPerTG))
    }

    private static func dispatchHalfWarpMatmul(
        x: MLXArray, codes: MLXArray, scales: MLXArray, table: MLXArray, spec: DispatchSpec
    ) -> MLXArray {
        let (inFeatures, outFeatures, leading) = (x.dim(-1), codes.dim(0), Array(x.shape.dropLast()))
        let tokens = x.size / inFeatures
        let outType = supportedDTypes.contains(x.dtype) ? x.dtype : .float32
        let xClean = contiguous(x.dtype == outType ? x : x.asType(outType)).reshaped(tokens, inFeatures)
        let (scalesClean, tableClean) = (contiguous(cleanFloat(scales).reshaped(outFeatures)), contiguous(cleanFloat(table).reshaped(-1)))
        let codesClean = contiguous(codes.reshaped(-1))
        let baseTemplate: [(String, any KernelTemplateArg)] =
            [("T", outType), ("TS", scalesClean.dtype), ("TL", tableClean.dtype)] + spec.template
        if tokens == 1 {
            let ntg = threadgroupCount(blocks: (outFeatures + rowsPerHalfWarp - 1) / rowsPerHalfWarp)
            let mArr = spec.meta.flatMap { $0.size >= 8 ? $0 : nil } ?? MLXArray([UInt32(outFeatures), UInt32(ntg), 0, 0, 0, 0, 0, 0])
            let out = spec.matvec(
                [xClean.reshaped(-1), codesClean, scalesClean, tableClean, mArr],
                template: baseTemplate + [("RPS", rowsPerHalfWarp)],
                grid: (ntg * simdgroups * 32, 1, 1), threadGroup: (simdgroups * 32, 1, 1),
                outputShapes: [[1, outFeatures]], outputDTypes: [outType]
            )[0]
            return (out.dtype == x.dtype ? out : out.asType(x.dtype)).reshaped(leading + [outFeatures])
        }
        let ntg = threadgroupCount(blocks: outFeatures)
        let mArr = spec.meta.flatMap { $0.size >= 8 ? $0 : nil } ?? MLXArray([UInt32(outFeatures), UInt32(ntg), 0, 0, 0, 0, 0, 0])
        var parts: [MLXArray] = []
        for t0 in stride(from: 0, to: tokens, by: 8) {
            let tb = min(8, tokens - t0)
            let slice = contiguous(xClean[t0 ..< (t0 + tb)]).reshaped(-1)
            let out = spec.denseBt(
                [slice, codesClean, scalesClean, tableClean, mArr],
                template: baseTemplate + [("TBLK", tb)],
                grid: (ntg * simdgroups * 32, 1, 1), threadGroup: (simdgroups * 32, 1, 1),
                outputShapes: [[tb, outFeatures]], outputDTypes: [outType]
            )[0]
            parts.append(out)
        }
        let combined = parts.count == 1 ? parts[0] : concatenated(parts, axis: 0)
        return (combined.dtype == x.dtype ? combined : combined.asType(x.dtype)).reshaped(leading + [outFeatures])
    }

    private static func chunkedMatmul(
        _ x: MLXArray, outFeatures: Int, decodeChunk: (Int, Int, DType) -> MLXArray
    ) -> MLXArray {
        let inFeatures = x.dim(-1)
        let outType = supportedDTypes.contains(x.dtype) ? x.dtype : .float32
        let xCompute = x.dtype == outType ? x : x.asType(outType)
        let rowsPerChunk = max(1, tileBytes / max(1, inFeatures * outType.size))
        var parts: [MLXArray] = []
        for start in stride(from: 0, to: outFeatures, by: rowsPerChunk) {
            parts.append(matmul(xCompute, decodeChunk(start, min(outFeatures, start + rowsPerChunk), outType).T))
        }
        let out = parts.count == 1 ? parts[0] : concatenated(parts, axis: -1)
        return out.dtype == x.dtype ? out : out.asType(x.dtype)
    }
}

extension TrellisSRAMMetalKernels {
    package static func dequantizeTrellis(
        codes: MLXArray, scales: MLXArray, lut: MLXArray,
        format: LAMQFormat, inFeatures: Int, dtype: DType = .float32
    ) -> MLXArray {
        precondition(format.isTrellis && codes.ndim >= 2, "dequantizeTrellis requires trellis format and 2D codes")
        let outFeatures = codes.dim(0)
        guard outFeatures > 0, inFeatures > 0 else {
            return MLXArray.zeros([max(0, outFeatures), max(0, inFeatures)], dtype: dtype)
        }
        return onCPUIfFloat64([codes.dtype, scales.dtype, lut.dtype, dtype]) {
            let outType = supportedDTypes.contains(dtype) ? dtype : .float32
            let wpr = (inFeatures * format.bitsPerWeight) / 32
            precondition(codes.size == outFeatures * wpr && scales.size == outFeatures)
            precondition(lut.size == format.lutEntries * format.groupSize)
            guard Device.defaultDevice() == .gpu, codes.dtype == .uint32,
                  supports(format: format, inFeatures: inFeatures, outFeatures: outFeatures)
            else {
                return cpuDequantizeTrellis(
                    codes: codes, scales: scales, lut: lut, format: format, inFeatures: inFeatures, dtype: dtype)
            }
            let ch = chunkWidth(inFeatures: inFeatures, groupSize: format.groupSize)
            let ntg = threadgroupCount(blocks: outFeatures)
            let scalesClean = contiguous(cleanFloat(scales).reshaped(outFeatures))
            let lutClean = contiguous(cleanFloat(lut).reshaped(-1))
            let out = trellisDecodeKernel(
                [contiguous(codes.reshaped(-1)), scalesClean, lutClean, MLXArray([UInt32(outFeatures), UInt32(ntg), 0, 0, 0, 0, 0, 0])],
                template: [
                    ("T", outType), ("TS", scalesClean.dtype), ("TL", lutClean.dtype),
                    ("K", format.bitsPerWeight), ("G", format.groupSize), ("N", inFeatures),
                    ("CH", ch), ("LUT_K", format.lutEntries), ("SHIFT", format.lutShift),
                    ("USE_HASH", format.hashMultiplier != 0), ("SG", simdgroups)
                ],
                grid: (ntg * simdgroups * 32, 1, 1), threadGroup: (simdgroups * 32, 1, 1),
                outputShapes: [[outFeatures, inFeatures]], outputDTypes: [outType]
            )[0]
            return out.dtype == dtype ? out : out.asType(dtype)
        }
    }

    package static func cpuDequantizeTrellis(
        codes: MLXArray, scales: MLXArray, lut: MLXArray,
        format: LAMQFormat, inFeatures: Int, dtype: DType = .float32
    ) -> MLXArray {
        let outFeatures = codes.dim(0)
        guard outFeatures > 0, inFeatures > 0 else {
            return MLXArray.zeros([max(0, outFeatures), max(0, inFeatures)], dtype: dtype)
        }
        let wpr = (inFeatures * format.bitsPerWeight) / 32
        let codesU32 = codes.asType(.uint32).reshaped(outFeatures, wpr)
        let scalesF32 = scales.asType(.float32).reshaped(outFeatures)
        let lutF16 = lut.asType(.float16).asType(.float32).reshaped(-1)
        eval(codesU32, scalesF32, lutF16)
        let (words, scaleHost, lutHost) = (codesU32.asArray(UInt32.self), scalesF32.asArray(Float.self), lutF16.asArray(Float.self))
        let (g, k, useHash, shift) = (format.groupSize, format.bitsPerWeight, format.hashMultiplier != 0, UInt32(format.lutShift))
        var out = [Float](repeating: 0, count: outFeatures * inFeatures)
        for row in 0 ..< outFeatures {
            let (rowWords, rowOut, sc) = (row * wpr, row * inFeatures, scaleHost[row])
            for col in stride(from: 0, to: inFeatures, by: g) {
                let bp = (inFeatures - 1 - (col + g - 1)) * k
                let (wi, off) = (bp >> 5, bp & 31)
                let lo = UInt64(words[rowWords + wi])
                let hi = (wi + 1 < wpr) ? UInt64(words[rowWords + wi + 1]) : 0
                let s = UInt32(((lo | (hi << 32)) >> UInt64(off)) & 0xFFF)
                let idx = Int(useHash ? ((s &* fibonacciHashMultiplier) >> shift) : s)
                for u in 0 ..< g { out[rowOut + col + u] = lutHost[idx * g + u] * sc }
            }
        }
        return MLXArray(out, [outFeatures, inFeatures]).asType(dtype)
    }

    package static func trellisMatvec(
        _ x: MLXArray, codes: MLXArray, scales: MLXArray, lut: MLXArray,
        format: LAMQFormat, meta: MLXArray? = nil
    ) -> MLXArray {
        precondition(x.ndim >= 1 && x.dim(-1) > 0 && x.size / x.dim(-1) == 1, "trellisMatvec requires M == 1")
        return trellisMatmul(x, codes: codes, scales: scales, lut: lut, format: format, meta: meta)
    }

    package static func trellisMatmul(
        _ x: MLXArray, codes: MLXArray, scales: MLXArray, lut: MLXArray,
        format: LAMQFormat, meta: MLXArray? = nil
    ) -> MLXArray {
        precondition(format.isTrellis && x.ndim >= 1 && codes.ndim >= 2)
        let (outFeatures, inFeatures) = (codes.dim(0), x.dim(-1))
        let wpr = (inFeatures * format.bitsPerWeight) / 32
        precondition(codes.size == outFeatures * wpr && scales.size == outFeatures)
        precondition(lut.size == format.lutEntries * format.groupSize)
        return onCPUIfFloat64([x.dtype, codes.dtype, scales.dtype, lut.dtype]) {
            let (inFeatures, outFeatures, leading) = (x.dim(-1), codes.dim(0), Array(x.shape.dropLast()))
            let tokens = inFeatures > 0 ? x.size / inFeatures : 0
            guard tokens > 0, outFeatures > 0, inFeatures > 0 else {
                return MLXArray.zeros(leading + [max(0, outFeatures)], dtype: x.dtype)
            }
            guard Device.defaultDevice() == .gpu, codes.dtype == .uint32,
                  supports(format: format, inFeatures: inFeatures, outFeatures: outFeatures)
            else {
                return chunkedMatmul(x, outFeatures: outFeatures) { start, end, outType in
                    dequantizeTrellis(
                        codes: codes[start ..< end], scales: scales[start ..< end],
                        lut: lut, format: format, inFeatures: inFeatures, dtype: outType)
                }
            }
            if tokens > 32, x.dtype == .float16 || x.dtype == .bfloat16 {
                if inFeatures.isMultiple(of: 32) {
                    return dispatchTrellisGemmSimd(x: x, codes: codes, scales: scales, lut: lut, format: format)
                }
                return chunkedMatmul(x, outFeatures: outFeatures) { start, end, outType in
                    dequantizeTrellis(
                        codes: codes[start ..< end], scales: scales[start ..< end],
                        lut: lut, format: format, inFeatures: inFeatures, dtype: outType)
                }
            }
            let ch = chunkWidth(inFeatures: inFeatures, groupSize: format.groupSize)
            let template: [(String, any KernelTemplateArg)] = [
                ("K", format.bitsPerWeight), ("G", format.groupSize), ("N", inFeatures),
                ("CH", ch), ("LUT_K", format.lutEntries), ("SHIFT", format.lutShift),
                ("USE_HASH", format.hashMultiplier != 0), ("SG", simdgroups)
            ]
            return dispatchHalfWarpMatmul(
                x: x, codes: codes, scales: scales, table: lut,
                spec: DispatchSpec(matvec: trellisMatvecKernel, denseBt: trellisDenseBtKernel, template: template, meta: meta))
        }
    }
}

extension TrellisSRAMMetalKernels {
    package static func packLloydMaxCodes(_ indices: MLXArray, bits: Int) -> MLXArray {
        precondition((4 ... 8).contains(bits) && indices.ndim == 2)
        let (rows, cols) = (indices.dim(0), indices.dim(1))
        precondition((cols * bits).isMultiple(of: 8))
        if bits == 8 { return indices.asType(.uint8) }
        let bpr = (cols * bits) / 8
        let idxU8 = indices.asType(.uint8)
        eval(idxU8)
        let host = idxU8.asArray(UInt8.self)
        var packed = [UInt8](repeating: 0, count: rows * bpr)
        let mask = UInt16((1 << bits) - 1)
        for row in 0 ..< rows {
            for col in 0 ..< cols {
                let (bitPos, val) = (col * bits, UInt16(host[row * cols + col]) & mask)
                let (byteIdx, shift) = (row * bpr + (bitPos >> 3), bitPos & 7)
                packed[byteIdx] |= UInt8(truncatingIfNeeded: val << shift)
                if shift + bits > 8 { packed[byteIdx + 1] |= UInt8(truncatingIfNeeded: val >> (8 - shift)) }
            }
        }
        return MLXArray(packed, [rows, bpr])
    }

    package static func unpackLloydMaxCodes(_ packed: MLXArray, bits: Int, inFeatures: Int) -> MLXArray {
        precondition((4 ... 8).contains(bits) && packed.ndim == 2)
        let (rows, bpr) = (packed.dim(0), (inFeatures * bits) / 8)
        precondition(packed.dim(1) == bpr)
        if bits == 8 { return packed.asType(.uint8) }
        let packedU8 = packed.asType(.uint8)
        eval(packedU8)
        let host = packedU8.asArray(UInt8.self)
        var out = [UInt8](repeating: 0, count: rows * inFeatures)
        let mask = UInt16((1 << bits) - 1)
        for row in 0 ..< rows {
            for col in 0 ..< inFeatures {
                let bitPos = col * bits
                let (byteIdx, shift) = (row * bpr + (bitPos >> 3), bitPos & 7)
                let lo = UInt16(host[byteIdx])
                let hi = (shift + bits > 8) ? UInt16(host[byteIdx + 1]) : 0
                out[row * inFeatures + col] = UInt8(((lo | (hi << 8)) >> shift) & mask)
            }
        }
        return MLXArray(out, [rows, inFeatures])
    }

    package static func dequantizeLloydMax(
        codes: MLXArray, scales: MLXArray, levels: MLXArray,
        bits: Int, inFeatures: Int, dtype: DType = .float32
    ) -> MLXArray {
        precondition((4 ... 8).contains(bits) && codes.ndim >= 2)
        let outFeatures = codes.dim(0)
        guard outFeatures > 0, inFeatures > 0 else {
            return MLXArray.zeros([max(0, outFeatures), max(0, inFeatures)], dtype: dtype)
        }
        return onCPUIfFloat64([codes.dtype, scales.dtype, levels.dtype, dtype]) {
            let outType = supportedDTypes.contains(dtype) ? dtype : .float32
            let ch = chunkWidth(inFeatures: inFeatures, groupSize: 1)
            guard Device.defaultDevice() == .gpu, codes.dtype == .uint8,
                  inFeatures.isMultiple(of: ch), (inFeatures * bits).isMultiple(of: 8)
            else {
                return cpuDequantizeLloydMax(
                    codes: codes, scales: scales, levels: levels, bits: bits, inFeatures: inFeatures, dtype: dtype)
            }
            let ntg = threadgroupCount(blocks: outFeatures)
            let scalesClean = contiguous(cleanFloat(scales).reshaped(outFeatures))
            let levelsClean = contiguous(cleanFloat(levels).reshaped(1 << bits))
            let meta = MLXArray([UInt32(outFeatures), UInt32(ntg), 0, 0, 0, 0, 0, 0])
            let out = lmDecodeKernel(
                [contiguous(codes.reshaped(-1)), scalesClean, levelsClean, meta],
                template: [
                    ("T", outType), ("TS", scalesClean.dtype), ("TL", levelsClean.dtype),
                    ("K", bits), ("N", inFeatures), ("CH", ch), ("LUT_K", 1 << bits), ("SG", simdgroups)
                ],
                grid: (ntg * simdgroups * 32, 1, 1), threadGroup: (simdgroups * 32, 1, 1),
                outputShapes: [[outFeatures, inFeatures]], outputDTypes: [outType]
            )[0]
            return out.dtype == dtype ? out : out.asType(dtype)
        }
    }

    package static func cpuDequantizeLloydMax(
        codes: MLXArray, scales: MLXArray, levels: MLXArray,
        bits: Int, inFeatures: Int, dtype: DType = .float32
    ) -> MLXArray {
        let unpacked = unpackLloydMaxCodes(codes, bits: bits, inFeatures: inFeatures).asType(.int32)
        let scaled = levels.asType(.float32).take(unpacked) * scales.asType(.float32).reshaped(codes.dim(0), 1)
        return scaled.asType(dtype)
    }

    package static func lloydMaxMatvec(
        _ x: MLXArray, codes: MLXArray, scales: MLXArray, levels: MLXArray,
        bits: Int, meta: MLXArray? = nil
    ) -> MLXArray {
        precondition(x.ndim >= 1 && x.dim(-1) > 0 && x.size / x.dim(-1) == 1, "lloydMaxMatvec requires M == 1")
        return lloydMaxMatmul(x, codes: codes, scales: scales, levels: levels, bits: bits, meta: meta)
    }

    package static func lloydMaxMatmul(
        _ x: MLXArray, codes: MLXArray, scales: MLXArray, levels: MLXArray,
        bits: Int, meta: MLXArray? = nil
    ) -> MLXArray {
        precondition((4 ... 8).contains(bits) && x.ndim >= 1 && codes.ndim >= 2)
        return onCPUIfFloat64([x.dtype, codes.dtype, scales.dtype, levels.dtype]) {
            let (inFeatures, outFeatures, leading) = (x.dim(-1), codes.dim(0), Array(x.shape.dropLast()))
            let tokens = inFeatures > 0 ? x.size / inFeatures : 0
            guard tokens > 0, outFeatures > 0, inFeatures > 0 else {
                return MLXArray.zeros(leading + [max(0, outFeatures)], dtype: x.dtype)
            }
            let ch = chunkWidth(inFeatures: inFeatures, groupSize: 1)
            guard Device.defaultDevice() == .gpu, codes.dtype == .uint8,
                  inFeatures.isMultiple(of: ch), (inFeatures * bits).isMultiple(of: 8), tokens <= 32
            else {
                return chunkedMatmul(x, outFeatures: outFeatures) { start, end, outType in
                    dequantizeLloydMax(
                        codes: codes[start ..< end], scales: scales[start ..< end],
                        levels: levels, bits: bits, inFeatures: inFeatures, dtype: outType)
                }
            }
            let template: [(String, any KernelTemplateArg)] = [
                ("K", bits), ("N", inFeatures), ("CH", ch), ("LUT_K", 1 << bits), ("SG", simdgroups)
            ]
            return dispatchHalfWarpMatmul(
                x: x, codes: codes, scales: scales, table: levels,
                spec: DispatchSpec(matvec: lmMatvecKernel, denseBt: lmDenseBtKernel, template: template, meta: meta))
        }
    }
}

enum TrellisSRAMMetalSource {
    static let sharedHelpers = """
        #include <metal_simdgroup>
        inline float hw_sum(float v) {
            v += simd_shuffle_xor(v, ushort(8)); v += simd_shuffle_xor(v, ushort(4));
            v += simd_shuffle_xor(v, ushort(2)); return v + simd_shuffle_xor(v, ushort(1));
        }
        """

    static let trellisHeader = sharedHelpers + """
        template <int K, int G, int CH, int SHIFT, bool USE_HASH>
        inline uint trellis_lut_idx(thread const uint* w, uint o, uint i) {
            const uint bit = o + (uint(CH) - uint(G) - i) * uint(K), wi = bit >> 5u, off = bit & 31u;
            const uint s = ((w[wi] >> off) | (off == 0u ? 0u : (w[wi + 1u] << (32u - off)))) & 4095u;
            return USE_HASH ? ((s * 0x9E3779B1u) >> uint(SHIFT)) : s;
        }
        template <int K, int N, int CH, typename P>
        inline void trellis_load_words(P codes, ulong row_base, uint c, thread uint* w, thread uint& o) {
            const uint wpr = (uint(N) * uint(K)) >> 5u, B = (uint(N) - uint(CH) * (c + 1u)) * uint(K);
            const uint word_base = B >> 5u;
            o = B & 31u;
            for (uint u = 0u; u < 4u; ++u) { w[u] = (word_base + u < wpr) ? codes[row_base + word_base + u] : 0u; }
        }
        """

    static let lmHeader = sharedHelpers + """
        template <int K, typename P>
        inline uint lm_extract_code(P codes, ulong row_base, uint byte_base, uint i) {
            const uint bit_off = i * uint(K), byte_idx = byte_base + (bit_off >> 3u), sh = bit_off & 7u;
            const uint lo = uint(codes[row_base + byte_idx]);
            const uint hi = (sh + uint(K) > 8u) ? uint(codes[row_base + byte_idx + 1u]) : 0u;
            return ((lo | (hi << 8u)) >> sh) & ((1u << uint(K)) - 1u);
        }
        """

    static let preamble = """
        const uint tg = threadgroup_position_in_grid.x;
        const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
        const uint hw = lane >> 4, hl = lane & 15u, tid = simd * 32u + lane;
        const uint m_rows = meta[0], ntg = meta[1], chunks = uint(N) / uint(CH), iters = (chunks + 15u) >> 4u;
        """

    static let trellisDecodeSource = preamble + """
        const uint wpr = (uint(N) * uint(K)) >> 5u;
        threadgroup half tg_lut[LUT_K * G];
        for (uint idx = tid; idx < uint(LUT_K * G); idx += uint(SG * 32)) { tg_lut[idx] = half(float(lut[idx])); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rb = tg; rb * uint(SG * 2) < m_rows; rb += ntg) {
            const uint row = rb * uint(SG * 2) + simd * 2u + hw;
            if (row >= m_rows) { continue; }
            const float sc = float(scales[row]);
            const ulong code_base = ulong(row) * ulong(wpr), out_base = ulong(row) * ulong(N);
            for (uint it = 0u; it < iters; ++it) {
                const uint c = hl + 16u * it;
                if (c >= chunks) { continue; }
                uint w[4], o;
                trellis_load_words<K, N, CH>(codes, code_base, c, w, o);
                for (uint i = 0u; i < uint(CH); i += uint(G)) {
                    const uint idx = trellis_lut_idx<K, G, CH, SHIFT, USE_HASH>(w, o, i);
                    for (uint u = 0u; u < uint(G); ++u) {
                        out[out_base + ulong(c * uint(CH) + i + u)] = static_cast<T>(float(tg_lut[idx * uint(G) + u]) * sc);
                    }
                }
            }
        }
        """

    static let trellisMatvecSource = preamble + """
        const uint wpr = (uint(N) * uint(K)) >> 5u, blocks = (m_rows + uint(RPS) - 1u) / uint(RPS);
        threadgroup half tg_lut[LUT_K * G];
        for (uint idx = tid; idx < uint(LUT_K * G); idx += uint(SG * 32)) { tg_lut[idx] = half(float(lut[idx])); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rb = tg; rb * uint(SG * 2) < blocks; rb += ntg) {
            const uint gb = rb * uint(SG * 2) + simd * 2u + hw;
            if (gb >= blocks) { continue; }
            const uint r0 = gb * uint(RPS);
            float acc[RPS];
            for (uint r = 0u; r < uint(RPS); ++r) { acc[r] = 0.0f; }
            for (uint it = 0u; it < iters; ++it) {
                const uint c = hl + 16u * it;
                if (c >= chunks) { continue; }
                float xr[CH];
                for (uint u = 0u; u < uint(CH); ++u) { xr[u] = float(x[c * uint(CH) + u]); }
                for (uint r = 0u; r < uint(RPS); ++r) {
                    const uint row = min(r0 + r, m_rows - 1u);
                    uint w[4], o;
                    trellis_load_words<K, N, CH>(codes, ulong(row) * ulong(wpr), c, w, o);
                    float a_val = 0.0f;
                    for (uint i = 0u; i < uint(CH); i += uint(G)) {
                        const uint idx = trellis_lut_idx<K, G, CH, SHIFT, USE_HASH>(w, o, i);
                        for (uint u = 0u; u < uint(G); ++u) { a_val = fma(float(tg_lut[idx * uint(G) + u]), xr[i + u], a_val); }
                    }
                    acc[r] += a_val;
                }
            }
            for (uint r = 0u; r < uint(RPS); ++r) {
                const float s = hw_sum(acc[r]);
                if (hl == 0u && r0 + r < m_rows) { y[r0 + r] = static_cast<T>(s * float(scales[r0 + r])); }
            }
        }
        """

    static let trellisDenseBtSource = preamble + """
        const uint wpr = (uint(N) * uint(K)) >> 5u;
        threadgroup half tg_lut[LUT_K * G];
        for (uint idx = tid; idx < uint(LUT_K * G); idx += uint(SG * 32)) { tg_lut[idx] = half(float(lut[idx])); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rb = tg; rb * uint(SG * 2) < m_rows; rb += ntg) {
            const uint row = rb * uint(SG * 2) + simd * 2u + hw;
            if (row >= m_rows) { continue; }
            float acc[TBLK];
            for (uint t = 0u; t < uint(TBLK); ++t) { acc[t] = 0.0f; }
            const ulong code_base = ulong(row) * ulong(wpr);
            for (uint it = 0u; it < iters; ++it) {
                const uint c = hl + 16u * it;
                if (c >= chunks) { continue; }
                const uint col0 = c * uint(CH);
                uint w[4], o;
                trellis_load_words<K, N, CH>(codes, code_base, c, w, o);
                for (uint i = 0u; i < uint(CH); i += uint(G)) {
                    const uint idx = trellis_lut_idx<K, G, CH, SHIFT, USE_HASH>(w, o, i);
                    float vf[G];
                    for (uint u = 0u; u < uint(G); ++u) { vf[u] = float(tg_lut[idx * uint(G) + u]); }
                    for (uint t = 0u; t < uint(TBLK); ++t) {
                        const ulong xb = ulong(t) * ulong(N) + ulong(col0 + i);
                        for (uint u = 0u; u < uint(G); ++u) { acc[t] = fma(vf[u], float(x[xb + u]), acc[t]); }
                    }
                }
            }
            const float sc = float(scales[row]);
            for (uint t = 0u; t < uint(TBLK); ++t) {
                const float s = hw_sum(acc[t]);
                if (hl == 0u) { y[ulong(t) * ulong(m_rows) + ulong(row)] = static_cast<T>(s * sc); }
            }
        }
        """

    static let lmDecodeSource = preamble + """
        const uint bpr = (uint(N) * uint(K)) >> 3u;
        threadgroup float tg_lut[LUT_K];
        for (uint idx = tid; idx < uint(LUT_K); idx += uint(SG * 32)) { tg_lut[idx] = float(levels[idx]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rb = tg; rb * uint(SG * 2) < m_rows; rb += ntg) {
            const uint row = rb * uint(SG * 2) + simd * 2u + hw;
            if (row >= m_rows) { continue; }
            const float sc = float(scales[row]);
            const ulong code_base = ulong(row) * ulong(bpr), out_base = ulong(row) * ulong(N);
            for (uint it = 0u; it < iters; ++it) {
                const uint c = hl + 16u * it;
                if (c >= chunks) { continue; }
                const uint byte_base = (c * uint(CH) * uint(K)) >> 3u;
                for (uint i = 0u; i < uint(CH); ++i) {
                    out[out_base + ulong(c * uint(CH) + i)] = static_cast<T>(tg_lut[lm_extract_code<K>(codes, code_base, byte_base, i)] * sc);
                }
            }
        }
        """

    static let lmMatvecSource = preamble + """
        const uint bpr = (uint(N) * uint(K)) >> 3u, blocks = (m_rows + uint(RPS) - 1u) / uint(RPS);
        threadgroup float tg_lut[LUT_K];
        for (uint idx = tid; idx < uint(LUT_K); idx += uint(SG * 32)) { tg_lut[idx] = float(levels[idx]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rb = tg; rb * uint(SG * 2) < blocks; rb += ntg) {
            const uint gb = rb * uint(SG * 2) + simd * 2u + hw;
            if (gb >= blocks) { continue; }
            const uint r0 = gb * uint(RPS);
            float acc[RPS];
            for (uint r = 0u; r < uint(RPS); ++r) { acc[r] = 0.0f; }
            for (uint it = 0u; it < iters; ++it) {
                const uint c = hl + 16u * it;
                if (c >= chunks) { continue; }
                const uint byte_base = (c * uint(CH) * uint(K)) >> 3u;
                float xr[CH];
                for (uint i = 0u; i < uint(CH); ++i) { xr[i] = float(x[c * uint(CH) + i]); }
                for (uint r = 0u; r < uint(RPS); ++r) {
                    const uint row = min(r0 + r, m_rows - 1u);
                    const ulong row_base = ulong(row) * ulong(bpr);
                    float a_val = 0.0f;
                    for (uint i = 0u; i < uint(CH); ++i) { a_val = fma(tg_lut[lm_extract_code<K>(codes, row_base, byte_base, i)], xr[i], a_val); }
                    acc[r] += a_val;
                }
            }
            for (uint r = 0u; r < uint(RPS); ++r) {
                const float s = hw_sum(acc[r]);
                if (hl == 0u && r0 + r < m_rows) { y[r0 + r] = static_cast<T>(s * float(scales[r0 + r])); }
            }
        }
        """

    static let lmDenseBtSource = preamble + """
        const uint bpr = (uint(N) * uint(K)) >> 3u;
        threadgroup float tg_lut[LUT_K];
        for (uint idx = tid; idx < uint(LUT_K); idx += uint(SG * 32)) { tg_lut[idx] = float(levels[idx]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rb = tg; rb * uint(SG * 2) < m_rows; rb += ntg) {
            const uint row = rb * uint(SG * 2) + simd * 2u + hw;
            if (row >= m_rows) { continue; }
            float acc[TBLK];
            for (uint t = 0u; t < uint(TBLK); ++t) { acc[t] = 0.0f; }
            const ulong row_base = ulong(row) * ulong(bpr);
            for (uint it = 0u; it < iters; ++it) {
                const uint c = hl + 16u * it;
                if (c >= chunks) { continue; }
                const uint col0 = c * uint(CH), byte_base = (col0 * uint(K)) >> 3u;
                for (uint i = 0u; i < uint(CH); ++i) {
                    const float w = tg_lut[lm_extract_code<K>(codes, row_base, byte_base, i)];
                    for (uint t = 0u; t < uint(TBLK); ++t) { acc[t] = fma(w, float(x[ulong(t) * ulong(N) + ulong(col0 + i)]), acc[t]); }
                }
            }
            const float sc = float(scales[row]);
            for (uint t = 0u; t < uint(TBLK); ++t) {
                const float s = hw_sum(acc[t]);
                if (hl == 0u) { y[ulong(t) * ulong(m_rows) + ulong(row)] = static_cast<T>(s * sc); }
            }
        }
        """
}

private let trellisDecodeKernel = MLXFast.metalKernel(
    name: "lamq_trellis_sram_decode", inputNames: ["codes", "scales", "lut", "meta"],
    outputNames: ["out"], source: TrellisSRAMMetalSource.trellisDecodeSource, header: TrellisSRAMMetalSource.trellisHeader)
private let trellisMatvecKernel = MLXFast.metalKernel(
    name: "lamq_trellis_sram_matvec", inputNames: ["x", "codes", "scales", "lut", "meta"],
    outputNames: ["y"], source: TrellisSRAMMetalSource.trellisMatvecSource, header: TrellisSRAMMetalSource.trellisHeader)
private let trellisDenseBtKernel = MLXFast.metalKernel(
    name: "lamq_trellis_sram_dense_bt", inputNames: ["x", "codes", "scales", "lut", "meta"],
    outputNames: ["y"], source: TrellisSRAMMetalSource.trellisDenseBtSource, header: TrellisSRAMMetalSource.trellisHeader)
private let lmDecodeKernel = MLXFast.metalKernel(
    name: "lamq_lm_sram_decode", inputNames: ["codes", "scales", "levels", "meta"],
    outputNames: ["out"], source: TrellisSRAMMetalSource.lmDecodeSource, header: TrellisSRAMMetalSource.lmHeader)
private let lmMatvecKernel = MLXFast.metalKernel(
    name: "lamq_lm_sram_matvec", inputNames: ["x", "codes", "scales", "levels", "meta"],
    outputNames: ["y"], source: TrellisSRAMMetalSource.lmMatvecSource, header: TrellisSRAMMetalSource.lmHeader)
private let lmDenseBtKernel = MLXFast.metalKernel(
    name: "lamq_lm_sram_dense_bt", inputNames: ["x", "codes", "scales", "levels", "meta"],
    outputNames: ["y"], source: TrellisSRAMMetalSource.lmDenseBtSource, header: TrellisSRAMMetalSource.lmHeader)
