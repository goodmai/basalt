import BasaltCore
import Foundation
import MLX

public struct DFlash2FragmentMatrix {
    public enum Kind: String, Sendable {
        case q4_0
        case q8_0
    }

    public let kind: Kind
    public let rows: Int
    public let k: Int
    public let words: MLXArray
    public let scales: MLXArray

    public init(kind: Kind, rows: Int, k: Int, words: MLXArray, scales: MLXArray) {
        self.kind = kind
        self.rows = rows
        self.k = k
        self.words = words
        self.scales = scales
    }
}

public enum DFlash2FragmentRepacker {
    public static func repackQ4_0(_ rawBlocks: Data, rows: Int, k: Int) throws(BasaltError) -> DFlash2FragmentMatrix {
        guard rows > 0, rows.isMultiple(of: 8), k > 0, k.isMultiple(of: 32) else {
            throw .invalidRequestStructure(details: "Q4_0 fragment repack requires rows%8==0 and k%32==0")
        }
        let nb = k / 32
        let nrt = rows / 8
        let expected = rows * nb * 18
        guard rawBlocks.count == expected else {
            throw .invalidRequestStructure(details: "Q4_0 fragment repack expected \(expected) bytes, got \(rawBlocks.count)")
        }
        var words = [UInt32](repeating: 0, count: nrt * nb * 32)
        var scales = [Float16](repeating: 0, count: nrt * nb * 8)
        let raw = rawBlocks.bytes
        for rt in 0 ..< nrt {
            for b in 0 ..< nb {
                for r8 in 0 ..< 8 {
                    let srcOff = ((rt * 8 + r8) * nb + b) * 18
                    let bits = UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: srcOff, as: UInt16.self))
                    scales[(rt * nb + b) * 8 + r8] = Float16(bitPattern: bits)
                }
                for lane in 0 ..< 32 {
                    let qid = lane >> 2
                    let fm = (qid & 4) + ((lane >> 1) & 3)
                    let fn = (qid & 2) * 2 + (lane & 1) * 2
                    let r = rt * 8 + fm
                    let blkOff = (r * nb + b) * 18
                    var w: UInt32 = 0
                    for s2 in 0 ..< 4 {
                        for e in 0 ..< 2 {
                            let j = 8 * s2 + fn + e
                            let code = j < 16 ? UInt32(raw[blkOff + 2 + j] & 15) : UInt32(raw[blkOff + 2 + j - 16] >> 4)
                            w |= code << (4 * (2 * s2 + e))
                        }
                    }
                    words[(rt * nb + b) * 32 + lane] = w
                }
            }
        }
        let wArr = MLXArray(words, [nrt, nb, 32])
        let sArr = MLXArray(scales, [nrt, nb, 8])
        eval(wArr, sArr)
        return DFlash2FragmentMatrix(kind: .q4_0, rows: rows, k: k, words: wArr, scales: sArr)
    }

    public static func repackQ8_0(_ rawBlocks: Data, rows: Int, k: Int) throws(BasaltError) -> DFlash2FragmentMatrix {
        guard rows > 0, rows.isMultiple(of: 8), k > 0, k.isMultiple(of: 32) else {
            throw .invalidRequestStructure(details: "Q8_0 fragment repack requires rows%8==0 and k%32==0")
        }
        let nb = k / 32
        let nrt = rows / 8
        let expected = rows * nb * 34
        guard rawBlocks.count == expected else {
            throw .invalidRequestStructure(details: "Q8_0 fragment repack expected \(expected) bytes, got \(rawBlocks.count)")
        }
        var words = [UInt32](repeating: 0, count: nrt * nb * 64)
        var scales = [Float16](repeating: 0, count: nrt * nb * 8)
        let raw = rawBlocks.bytes
        for rt in 0 ..< nrt {
            for b in 0 ..< nb {
                for r8 in 0 ..< 8 {
                    let srcOff = ((rt * 8 + r8) * nb + b) * 34
                    let bits = UInt16(littleEndian: raw.unsafeLoadUnaligned(fromByteOffset: srcOff, as: UInt16.self))
                    scales[(rt * nb + b) * 8 + r8] = Float16(bitPattern: bits)
                }
                for lane in 0 ..< 32 {
                    let qid = lane >> 2
                    let fm = (qid & 4) + ((lane >> 1) & 3)
                    let fn = (qid & 2) * 2 + (lane & 1) * 2
                    let r = rt * 8 + fm
                    let blkOff = (r * nb + b) * 34 + 2
                    var w0: UInt32 = 0
                    var w1: UInt32 = 0
                    for s2 in 0 ..< 4 {
                        for e in 0 ..< 2 {
                            let idx = 2 * s2 + e
                            let byte = UInt32(raw[blkOff + 8 * s2 + fn + e])
                            if idx < 4 {
                                w0 |= byte << (8 * idx)
                            } else {
                                w1 |= byte << (8 * (idx - 4))
                            }
                        }
                    }
                    let dst = ((rt * nb + b) * 32 + lane) * 2
                    words[dst] = w0
                    words[dst + 1] = w1
                }
            }
        }
        let wArr = MLXArray(words, [nrt, nb, 32, 2])
        let sArr = MLXArray(scales, [nrt, nb, 8])
        eval(wArr, sArr)
        return DFlash2FragmentMatrix(kind: .q8_0, rows: rows, k: k, words: wArr, scales: sArr)
    }

    public static func quantizeAndRepackQ8_0(_ weight: MLXArray) throws(BasaltError) -> DFlash2FragmentMatrix {
        guard weight.ndim == 2 else {
            throw .invalidRequestStructure(details: "Q8_0 fragment repack expects a 2D weight matrix")
        }
        let rows = weight.dim(0)
        let k = weight.dim(1)
        let f32 = weight.asType(.float32)
        eval(f32)
        let host = f32.asArray(Float.self)
        let encoded = GSQRCOBlockEncoder.encodeMatrix(host, rows: rows, columns: k, type: .q8_0)
        return try repackQ8_0(Data(encoded), rows: rows, k: k)
    }
}

package enum DFlash2MMAKernels {
    private static let mma4sSource = """
        threadgroup float part[SG][RT][2][32];
        const uint sgi = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint K = basalt_load_u32(meta, 0ul);
        const uint rows = basalt_load_u32(meta, 1ul);
        const uint y_stride = basalt_load_u32(meta, 2ul);
        const uint x_stride = basalt_load_u32(meta, 3ul);
        const uint nb = K / 32u;
        const uint nrt_total = (rows + 7u) / 8u;
        const uint rt0 = threadgroup_position_in_grid.x * uint(RT);
        if (rt0 >= nrt_total) { return; }
        const uint qid = uint(lane) >> 2u;
        const uint fm = (qid & 4u) + ((uint(lane) >> 1u) & 3u);
        const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
        const uint b0 = nb * uint(sgi) / uint(SG);
        const uint b1 = nb * (uint(sgi) + 1u) / uint(SG);
        float acc0[RT];
        float acc1[RT];
        for (int r = 0; r < RT; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
        for (uint b = b0; b < b1; b += 2u) {
            const bool two = b + 1u < b1;
            uint w0[RT], w1[RT];
            half d0[RT], d1[RT];
            for (int r = 0; r < RT; ++r) {
                const uint rt = metal::min(rt0 + uint(r), nrt_total - 1u);
                const ulong w_off0 = (ulong(rt) * ulong(nb) + ulong(b)) * 32ul + ulong(lane);
                const ulong s_off0 = (ulong(rt) * ulong(nb) + ulong(b)) * 8ul + ulong(fm);
                w0[r] = qw[w_off0];
                d0[r] = sc[s_off0];
                w1[r] = two ? qw[w_off0 + 32ul] : 0u;
                d1[r] = two ? sc[s_off0 + 8ul] : half(0);
            }
            for (int h = 0; h < (two ? 2 : 1); ++h) {
                const uint bb = b + uint(h);
                simdgroup_half8x8 B0, B1, B2, B3;
                simdgroup_load(B0, xh + bb * 32u + 0u, x_stride, ulong2(0, 0), true);
                simdgroup_load(B1, xh + bb * 32u + 8u, x_stride, ulong2(0, 0), true);
                simdgroup_load(B2, xh + bb * 32u + 16u, x_stride, ulong2(0, 0), true);
                simdgroup_load(B3, xh + bb * 32u + 24u, x_stride, ulong2(0, 0), true);
                for (int r = 0; r < RT; ++r) {
                    const uint w = (h == 0) ? w0[r] : w1[r];
                    simdgroup_half8x8 A0, A1, A2, A3;
                    A0.thread_elements()[0] = half(int((w >> 0) & 15u) - 8);
                    A0.thread_elements()[1] = half(int((w >> 4) & 15u) - 8);
                    A1.thread_elements()[0] = half(int((w >> 8) & 15u) - 8);
                    A1.thread_elements()[1] = half(int((w >> 12) & 15u) - 8);
                    A2.thread_elements()[0] = half(int((w >> 16) & 15u) - 8);
                    A2.thread_elements()[1] = half(int((w >> 20) & 15u) - 8);
                    A3.thread_elements()[0] = half(int((w >> 24) & 15u) - 8);
                    A3.thread_elements()[1] = half(int((w >> 28) & 15u) - 8);
                    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_multiply_accumulate(C, A0, B0, C);
                    simdgroup_multiply_accumulate(C, A1, B1, C);
                    simdgroup_multiply_accumulate(C, A2, B2, C);
                    simdgroup_multiply_accumulate(C, A3, B3, C);
                    const float d = float(h == 0 ? d0[r] : d1[r]);
                    acc0[r] = fma(d, C.thread_elements()[0], acc0[r]);
                    acc1[r] = fma(d, C.thread_elements()[1], acc1[r]);
                }
            }
        }
        for (int r = 0; r < RT; ++r) {
            part[sgi][r][0][lane] = acc0[r];
            part[sgi][r][1][lane] = acc1[r];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            for (int r = 0; r < RT; ++r) {
                float t0 = 0.0f;
                float t1 = 0.0f;
                for (int g = 0; g < SG; ++g) {
                    t0 += part[g][r][0][lane];
                    t1 += part[g][r][1][lane];
                }
                const uint row = (rt0 + uint(r)) * 8u + fm;
                if (rt0 + uint(r) < nrt_total && row < rows) {
                    y[ulong(fn) * ulong(y_stride) + ulong(row)] = t0;
                    y[ulong(fn + 1u) * ulong(y_stride) + ulong(row)] = t1;
                }
            }
        }
        """

    private static let mma8Source = """
        const uint sgi = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint K = basalt_load_u32(meta, 0ul);
        const uint rows = basalt_load_u32(meta, 1ul);
        const uint y_stride = basalt_load_u32(meta, 2ul);
        const uint x_stride = basalt_load_u32(meta, 3ul);
        const uint nb = K / 32u;
        const uint nrt_total = (rows + 7u) / 8u;
        const uint rt0 = (threadgroup_position_in_grid.x * uint(SG) + uint(sgi)) * uint(RT);
        if (rt0 >= nrt_total) { return; }
        const uint qid = uint(lane) >> 2u;
        const uint fm = (qid & 4u) + ((uint(lane) >> 1u) & 3u);
        const uint fn = (qid & 2u) * 2u + (uint(lane) & 1u) * 2u;
        float acc0[RT];
        float acc1[RT];
        for (int r = 0; r < RT; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
        for (uint b = 0u; b < nb; ++b) {
            simdgroup_half8x8 B0, B1, B2, B3;
            simdgroup_load(B0, xh + b * 32u + 0u, x_stride, ulong2(0, 0), true);
            simdgroup_load(B1, xh + b * 32u + 8u, x_stride, ulong2(0, 0), true);
            simdgroup_load(B2, xh + b * 32u + 16u, x_stride, ulong2(0, 0), true);
            simdgroup_load(B3, xh + b * 32u + 24u, x_stride, ulong2(0, 0), true);
            for (int r = 0; r < RT; ++r) {
                const uint rt = metal::min(rt0 + uint(r), nrt_total - 1u);
                const ulong w_off = ((ulong(rt) * ulong(nb) + ulong(b)) * 32ul + ulong(lane)) * 2ul;
                const ulong s_off = (ulong(rt) * ulong(nb) + ulong(b)) * 8ul + ulong(fm);
                const char4 c0 = as_type<char4>(qw[w_off]);
                const char4 c1 = as_type<char4>(qw[w_off + 1ul]);
                simdgroup_half8x8 A0, A1, A2, A3;
                A0.thread_elements()[0] = half(c0.x); A0.thread_elements()[1] = half(c0.y);
                A1.thread_elements()[0] = half(c0.z); A1.thread_elements()[1] = half(c0.w);
                A2.thread_elements()[0] = half(c1.x); A2.thread_elements()[1] = half(c1.y);
                A3.thread_elements()[0] = half(c1.z); A3.thread_elements()[1] = half(c1.w);
                simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_multiply_accumulate(C, A0, B0, C);
                simdgroup_multiply_accumulate(C, A1, B1, C);
                simdgroup_multiply_accumulate(C, A2, B2, C);
                simdgroup_multiply_accumulate(C, A3, B3, C);
                const float d = float(sc[s_off]);
                acc0[r] = fma(d, C.thread_elements()[0], acc0[r]);
                acc1[r] = fma(d, C.thread_elements()[1], acc1[r]);
            }
        }
        for (int r = 0; r < RT; ++r) {
            const uint row = (rt0 + uint(r)) * 8u + fm;
            if (rt0 + uint(r) < nrt_total && row < rows) {
                y[ulong(fn) * ulong(y_stride) + ulong(row)] = acc0[r];
                y[ulong(fn + 1u) * ulong(y_stride) + ulong(row)] = acc1[r];
            }
        }
        """

    private static let mma4sKernel = MLXFast.metalKernel(
        name: "df2_mma4s",
        inputNames: ["qw", "sc", "xh", "meta"],
        outputNames: ["y"],
        source: mma4sSource,
        header: DFlash2MetalMSL.simdMatrixHeader
    )

    private static let mma8Kernel = MLXFast.metalKernel(
        name: "df2_mma8",
        inputNames: ["qw", "sc", "xh", "meta"],
        outputNames: ["y"],
        source: mma8Source,
        header: DFlash2MetalMSL.simdMatrixHeader
    )

    package static func matmul(matrix: DFlash2FragmentMatrix, xHalf: MLXArray) -> MLXArray? {
        guard Device.defaultDevice() == .gpu else { return nil }
        let mRows = xHalf.ndim >= 2 ? xHalf.dim(-2) : 1
        let k = xHalf.dim(-1)
        guard mRows > 0, mRows <= 8, k == matrix.k else { return nil }
        let x2d = xHalf.asType(.float16).reshaped(mRows, k)
        let xPadded: MLXArray = mRows == 8 ? x2d : concatenated(
            [x2d, MLXArray.zeros([8 - mRows, k], dtype: .float16)],
            axis: 0
        )
        let meta = MLXArray([UInt32(k), UInt32(matrix.rows), UInt32(matrix.rows), UInt32(k), 0, 0, 0, 0])
        let nrt = (matrix.rows + 7) / 8
        let rawY: MLXArray
        switch matrix.kind {
        case .q4_0:
            let rt = nrt >= 2 ? 2 : 1
            let sg = 8
            let ntg = (nrt + rt - 1) / rt
            rawY = mma4sKernel(
                [contiguous(matrix.words), contiguous(matrix.scales), contiguous(xPadded), meta],
                template: [("RT", rt), ("SG", sg)],
                grid: (ntg * sg * 32, 1, 1),
                threadGroup: (sg * 32, 1, 1),
                outputShapes: [[8, matrix.rows]],
                outputDTypes: [.float32],
                initValue: 0
            )[0]
        case .q8_0:
            let rt = nrt >= 2 ? 2 : 1
            let sg = 4
            let ntg = (nrt + rt * sg - 1) / (rt * sg)
            rawY = mma8Kernel(
                [contiguous(matrix.words), contiguous(matrix.scales), contiguous(xPadded), meta],
                template: [("RT", rt), ("SG", sg)],
                grid: (ntg * sg * 32, 1, 1),
                threadGroup: (sg * 32, 1, 1),
                outputShapes: [[8, matrix.rows]],
                outputDTypes: [.float32],
                initValue: 0
            )[0]
        }
        return mRows == 8 ? rawY : rawY[0 ..< mRows, 0...]
    }
}
