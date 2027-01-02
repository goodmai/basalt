import BasaltCore
import Foundation
import MLX

package struct RTR05MatvecParams: Sendable {
    package let outFeatures: Int
    package let sharedInput: Bool
    package let xDiv: Int?

    package init(outFeatures: Int, sharedInput: Bool = false, xDiv: Int? = nil) {
        self.outFeatures = outFeatures
        self.sharedInput = sharedInput
        self.xDiv = xDiv
    }
}

package enum LAMQRowTrellis05Bit {
    package static let bitsPerWeight: Double = 0.5
    package static let lutEntries: Int = 1024
    package static let sentinelExpertID: UInt32 = 0xFFFF_FFFF
    package static let simdgroups: Int = 8
    package static let rowsPerHalfWarp: Int = 4
    package static let maxThreadgroups: Int = 160

    package static func defaultLUT(seed: UInt64 = 0) -> MLXArray {
        var state = seed ^ (UInt64(lutEntries) &* 0x9E37_79B9_7F4A_7C15)
        var values = [Float16](repeating: 0, count: lutEntries * 2)
        for idx in 0 ..< lutEntries {
            let (z0, z1) = boxMullerPair(&state)
            values[2 * idx] = Float16(z0)
            values[2 * idx + 1] = Float16(z1)
        }
        return MLXArray(values, [lutEntries, 2])
    }

    package static func packRTR05(_ states: MLXArray) throws(BasaltError) -> MLXArray {
        try validatePackInput(states)
        let rows = states.dim(0)
        let pairs = states.dim(1)
        let wpr = pairs / 32
        let s16 = states.asType(.uint16)
        eval(s16)
        let host = s16.asArray(UInt16.self)
        var words = [UInt32](repeating: 0, count: rows * wpr)
        for row in 0 ..< rows {
            let rowBase = row * pairs
            let wordBase = row * wpr
            guard host[rowBase] <= 1 else {
                throw .invalidRequestStructure(details: "rtr0p5: nonzero initial state at row \(row)")
            }
            for t in 0 ..< pairs {
                let st = host[rowBase + t]
                if t > 0, (st >> 1) != (host[rowBase + t - 1] & 511) {
                    throw .invalidRequestStructure(details: "rtr0p5: invalid 10-bit path at row \(row), pair \(t)")
                }
                let revBit = pairs - 1 - t
                words[wordBase + (revBit >> 5)] |= UInt32(st & 1) << UInt32(revBit & 31)
            }
        }
        return MLXArray(words, [rows, wpr])
    }

    package static func unpackRTR05(_ codes: MLXArray, columns: Int) throws(BasaltError) -> MLXArray {
        guard columns > 0, columns.isMultiple(of: 64) else {
            throw .invalidRequestStructure(details: "rtr0p5: columns must be positive and divisible by 64, got \(columns)")
        }
        let wpr = columns / 64
        guard codes.ndim == 2, codes.dim(0) > 0, codes.dim(1) == wpr, codes.dtype == .uint32 else {
            throw .invalidRequestStructure(details: "rtr0p5: expected [rows, \(wpr)] uint32 codes")
        }
        let rows = codes.dim(0)
        let pairs = columns / 2
        let codesContig = contiguous(codes)
        eval(codesContig)
        let words = codesContig.asArray(UInt32.self)
        var states = [UInt16](repeating: 0, count: rows * pairs)
        for row in 0 ..< rows {
            let wordBase = row * wpr
            let stateBase = row * pairs
            var state: UInt16 = 0
            for t in 0 ..< pairs {
                let revBit = pairs - 1 - t
                let bit = UInt16((words[wordBase + (revBit >> 5)] >> UInt32(revBit & 31)) & 1)
                state = ((state & 511) << 1) | bit
                states[stateBase + t] = state
            }
        }
        return MLXArray(states, [rows, pairs])
    }

    package static func quantize(_ weight: MLXArray, lut: MLXArray) throws(BasaltError) -> (codes: MLXArray, scales: MLXArray) {
        guard (2 ... 3).contains(weight.ndim),
              weight.dim(0) > 0,
              (weight.ndim == 2 || weight.dim(1) > 0),
              weight.dim(-1) > 0,
              weight.dim(-1).isMultiple(of: 64),
              lut.size == lutEntries * 2 else {
            throw .invalidRequestStructure(details: "rtr0p5: quantize requires [..., n] weight with n % 64 == 0 and 2048-entry LUT")
        }
        let nCols = weight.dim(-1)
        let leadShape = Array(weight.shape.dropLast())
        let rows = weight.size / nCols
        let wf = weight.asType(.float32).reshaped([rows, nCols])
        let scalesF16 = maximum(sqrt(mean(square(wf), axis: -1)), Float(1e-6)).asType(.float16)
        let z = wf / scalesF16.asType(.float32).reshaped([rows, 1])
        let lutF32 = lut.asType(.float16).asType(.float32).reshaped([lutEntries, 2])
        let states = try encodeViterbiStates(z: z, lut: lutF32, rows: rows, pairs: nCols / 2)
        let packed = try packRTR05(states).reshaped(leadShape + [nCols / 64])
        eval(packed, scalesF16)
        return (packed, scalesF16.reshaped(leadShape))
    }

    package static func dequantize(
        codes: MLXArray,
        scales: MLXArray,
        lut: MLXArray,
        columns: Int,
        dtype: DType = .float32
    ) throws(BasaltError) -> MLXArray {
        guard (2 ... 3).contains(codes.ndim),
              codes.dim(0) > 0,
              (codes.ndim == 2 || codes.dim(1) > 0),
              columns > 0,
              columns.isMultiple(of: 64),
              codes.dim(-1) == columns / 64,
              lut.size == lutEntries * 2 else {
            throw .invalidRequestStructure(details: "rtr0p5: invalid dequantize shape or LUT")
        }
        let leadShape = Array(codes.shape.dropLast())
        let rows = codes.size / (columns / 64)
        guard scales.size == rows else {
            throw .invalidRequestStructure(details: "rtr0p5: scales size \(scales.size) does not match rows \(rows)")
        }
        let states = try unpackRTR05(codes.reshaped([rows, columns / 64]), columns: columns)
        let lutTable = lut.asType(.float16).asType(.float32).reshaped([lutEntries, 2])
        let pairs = lutTable.take(states.asType(.int32).reshaped([-1]), axis: 0).reshaped([rows, columns])
        let scaled = pairs * scales.asType(.float32).reshaped([rows, 1])
        return scaled.reshaped(leadShape + [columns]).asType(dtype)
    }

    package static func matvec(
        xRotated: MLXArray,
        codes: MLXArray,
        scales: MLXArray,
        lut: MLXArray,
        expertIDs: MLXArray,
        params: RTR05MatvecParams
    ) throws(BasaltError) -> MLXArray {
        let m = params.outFeatures
        let slots = expertIDs.size
        guard m >= 1 else {
            throw .invalidRequestStructure(details: "rtr0p5: outFeatures must be >= 1")
        }
        if slots == 0 {
            return MLXArray.zeros([0, m], dtype: .float32)
        }
        let div = params.xDiv ?? (params.sharedInput ? slots : 1)
        let bufs = MatvecBuffers(x: xRotated, codes: codes, scales: scales, lut: lut, expertIDs: expertIDs)
        let n = try validateMatvecInputs(bufs, m: m, div: div)
        let numExperts = scales.size / m
        let flat = MatvecBuffers(
            x: contiguous(xRotated.asType(.float32, stream: xRotated.dtype == .float64 ? .cpu : .default).reshaped(-1)),
            codes: contiguous(codes.reshaped(-1)),
            scales: contiguous(scales.reshaped(-1)),
            lut: contiguous(lut.reshaped(-1)),
            expertIDs: sanitizeExpertIDs(expertIDs, numExperts: numExperts)
        )
        guard Device.defaultDevice() == .gpu else {
            return try cpuMatvec(flat, m: m, n: n, div: div)
        }
        let pairs = n / 2
        let chunk = pairs.isMultiple(of: 128) ? 8 : (pairs.isMultiple(of: 64) ? 4 : 2)
        let blocks = slots * ((m + rowsPerHalfWarp - 1) / rowsPerHalfWarp)
        let ntg = max(1, min(maxThreadgroups, (blocks + 2 * simdgroups - 1) / (2 * simdgroups)))
        let meta = MLXArray([UInt32(m), UInt32(slots), UInt32(div), UInt32(ntg), UInt32(numExperts), 0, 0, 0])
        return rtr0p5HalfWarpMatvecKernel(
            [flat.x, flat.codes, flat.scales, flat.lut, flat.expertIDs, meta],
            template: [
                ("N", n), ("PAIRS", pairs), ("CHUNK", chunk),
                ("WORDS", pairs / 32), ("ITERS", pairs / (16 * chunk)),
                ("SG", simdgroups), ("RPS", rowsPerHalfWarp),
            ],
            grid: (ntg * simdgroups * 32, 1, 1),
            threadGroup: (simdgroups * 32, 1, 1),
            outputShapes: [[slots, m]],
            outputDTypes: [.float32]
        )[0]
    }
}

extension LAMQRowTrellis05Bit {
    private struct MatvecBuffers {
        let x: MLXArray
        let codes: MLXArray
        let scales: MLXArray
        let lut: MLXArray
        let expertIDs: MLXArray
    }

    private static let integerDTypes: Set<DType> = [
        .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64,
    ]

    private static func validatePackInput(_ states: MLXArray) throws(BasaltError) {
        guard states.ndim == 2,
              states.dim(0) > 0,
              states.dim(1) > 0,
              states.dim(1).isMultiple(of: 32),
              integerDTypes.contains(states.dtype) else {
            throw .invalidRequestStructure(details: "rtr0p5: states must be [rows, pairs] integer tensor with pairs % 32 == 0")
        }
        let outOfRange: MLXArray
        if states.dtype == .uint64 {
            outOfRange = any(states .>= UInt64(lutEntries))
        } else {
            let s64 = states.asType(.int64)
            outOfRange = any((s64 .< 0) .|| (s64 .>= Int64(lutEntries)))
        }
        eval(outOfRange)
        if outOfRange.item(Bool.self) {
            throw .invalidRequestStructure(details: "rtr0p5: state values must lie in 0..<1024")
        }
    }

    private static func validateMatvecInputs(_ bufs: MatvecBuffers, m: Int, div: Int) throws(BasaltError) -> Int {
        guard bufs.x.ndim >= 1 else {
            throw .invalidRequestStructure(details: "rtr0p5: xRotated must have at least 1 dimension")
        }
        let n = bufs.x.dim(-1)
        let slots = bufs.expertIDs.size
        guard n > 0, n.isMultiple(of: 64), div >= 1, (slots - 1) / div < bufs.x.size / n else {
            throw .invalidRequestStructure(details: "rtr0p5: invalid input stride or shape")
        }
        guard bufs.codes.dtype == .uint32,
              bufs.scales.dtype == .float16,
              bufs.lut.dtype == .float16,
              bufs.lut.size == lutEntries * 2,
              bufs.codes.size == bufs.scales.size * (n / 64),
              bufs.scales.size > 0,
              bufs.scales.size.isMultiple(of: m) else {
            throw .invalidRequestStructure(details: "rtr0p5: invalid rtr0p5 slab or LUT")
        }
        return n
    }

    private static func sanitizeExpertIDs(_ expertIDs: MLXArray, numExperts: Int) -> MLXArray {
        if expertIDs.dtype == .int32 || expertIDs.dtype == .uint32 {
            return contiguous(expertIDs.asType(.uint32).reshaped(-1))
        }
        let sentinel = MLXArray(sentinelExpertID)
        let valid: MLXArray
        if expertIDs.dtype == .uint64 {
            valid = expertIDs .< MLXArray(UInt64(max(0, numExperts)))
        } else {
            let i64 = expertIDs.asType(.int64)
            valid = (i64 .>= Int64(0)) .&& (i64 .< Int64(max(0, numExperts)))
        }
        return contiguous(which(valid, expertIDs.asType(.uint32), sentinel).reshaped(-1))
    }

    private static func cpuMatvec(_ bufs: MatvecBuffers, m: Int, n: Int, div: Int) throws(BasaltError) -> MLXArray {
        let numExperts = bufs.scales.size / m
        let slots = bufs.expertIDs.size
        let weights = try dequantize(
            codes: bufs.codes.reshaped([numExperts, m, n / 64]),
            scales: bufs.scales.reshaped([numExperts, m]),
            lut: bufs.lut,
            columns: n,
            dtype: .float32
        )
        let xMat = bufs.x.reshaped([-1, n])
        eval(bufs.expertIDs)
        let eids = bufs.expertIDs.asArray(UInt32.self)
        var outRows: [MLXArray] = []
        outRows.reserveCapacity(slots)
        for slot in 0 ..< slots {
            let eid = eids[slot]
            if eid == sentinelExpertID || Int(eid) >= numExperts {
                outRows.append(MLXArray.zeros([1, m], dtype: .float32))
                continue
            }
            let xRow = xMat[slot / div].reshaped([1, n])
            outRows.append(matmul(xRow, weights[Int(eid)].T))
        }
        return outRows.count == 1 ? outRows[0] : concatenated(outRows, axis: 0)
    }
}

extension LAMQRowTrellis05Bit {
    private static func encodeViterbiStates(
        z: MLXArray,
        lut: MLXArray,
        rows: Int,
        pairs: Int
    ) throws(BasaltError) -> MLXArray {
        let lutHalfNorm = 0.5 * sum(square(lut), axis: -1)
        var initMaskArr = [Float](repeating: 1e30, count: lutEntries)
        initMaskArr[0] = 0
        initMaskArr[1] = 0
        let initMask = MLXArray(initMaskArr, [1, lutEntries])
        let chunkRows = max(1, min(rows, 16_384 / max(1, pairs)))
        var stateChunks: [MLXArray] = []
        for r0 in stride(from: 0, to: rows, by: chunkRows) {
            let count = min(chunkRows, rows - r0)
            let zChunk = z[r0 ..< (r0 + count)].reshaped([count * pairs, 2])
            let stepErr = (lutHalfNorm - matmul(zChunk, lut.T)).reshaped([count, pairs, lutEntries])
            let states = runViterbiChunk(
                stepErr: stepErr, initMask: initMask, count: count, pairs: pairs)
            stateChunks.append(states)
        }
        return stateChunks.count == 1 ? stateChunks[0] : concatenated(stateChunks, axis: 0)
    }

    private static func runViterbiChunk(
        stepErr: MLXArray,
        initMask: MLXArray,
        count: Int,
        pairs: Int
    ) -> MLXArray {
        var dpCost = broadcast(initMask, to: [count, lutEntries]) + stepErr[0..., 0, 0...]
        var backPtrs: [MLXArray] = []
        backPtrs.reserveCapacity(max(0, pairs - 1))
        for t in 1 ..< pairs {
            let pairCost = dpCost.reshaped([count, 2, 512])
            let bestPrev = min(pairCost, axis: 1)
            backPtrs.append(argMin(pairCost, axis: 1).asType(.uint8))
            let errT = stepErr[0..., t, 0...].reshaped([count, 512, 2])
            dpCost = (bestPrev.expandedDimensions(axis: -1) + errT).reshaped([count, lutEntries])
        }
        let endStates = argMin(dpCost, axis: -1).asType(.int32)
        eval(endStates)
        var endHost = endStates.asArray(Int32.self).map(Int.init)
        var backHosts: [[UInt8]] = []
        backHosts.reserveCapacity(backPtrs.count)
        if !backPtrs.isEmpty {
            let stackedBack = stacked(backPtrs, axis: 0)
            eval(stackedBack)
            let flatBack = stackedBack.asArray(UInt8.self)
            let stride = count * 512
            for t in 0 ..< (pairs - 1) {
                backHosts.append(Array(flatBack[(t * stride) ..< ((t + 1) * stride)]))
            }
        }
        return backtrackStates(endStates: &endHost, backHosts: backHosts, count: count, pairs: pairs)
    }

    private static func backtrackStates(
        endStates: inout [Int],
        backHosts: [[UInt8]],
        count: Int,
        pairs: Int
    ) -> MLXArray {
        var out = [UInt16](repeating: 0, count: count * pairs)
        for r in 0 ..< count {
            var cur = endStates[r]
            let base = r * pairs
            for t in stride(from: pairs - 1, through: 1, by: -1) {
                out[base + t] = UInt16(cur)
                let prefix = cur >> 1
                let topBit = Int(backHosts[t - 1][r * 512 + prefix])
                cur = (topBit << 9) | prefix
            }
            out[base] = UInt16(cur)
        }
        return MLXArray(out, [count, pairs])
    }

    private static func boxMullerPair(_ state: inout UInt64) -> (Double, Double) {
        let u1 = max(1e-7, nextUniform(&state))
        let u2 = nextUniform(&state)
        let r = (-2.0 * Foundation.log(u1)).squareRoot()
        let theta = 2.0 * Double.pi * u2
        return (r * Foundation.cos(theta), r * Foundation.sin(theta))
    }

    private static func nextUniform(_ state: inout UInt64) -> Double {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z ^= (z >> 31)
        return Double(z >> 11) * (1.0 / 9_007_199_254_740_992.0)
    }
}

private let rtr0p5HalfWarpMatvecSource = """
    constexpr uint R = uint(RPS), C = uint(CHUNK), W = uint(WORDS);
    constexpr uint blocks = uint(SG) * 2u;
    const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint hl = lane & 15u, tid = simd * 32u + lane;
    threadgroup half2 tg_lut[1024];
    for (uint i = tid; i < 1024u; i += uint(SG) * 32u) {
        tg_lut[i] = half2(lut[2u * i], lut[2u * i + 1u]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m = meta[0], slots = meta[1], x_div = meta[2], ntg = meta[3], num_experts = meta[4];
    const uint bps = (m + R - 1u) / R;
    const uint start = threadgroup_position_in_grid.x * blocks + simd * 2u + (lane >> 4);
    const ulong total_blocks = ulong(slots) * ulong(bps);
    for (ulong b = ulong(start); b < total_blocks; b += ulong(ntg) * ulong(blocks)) {
        const uint slot = uint(b / ulong(bps));
        const uint r0 = uint(b % ulong(bps)) * R;
        const uint eid = expert_ids[slot];
        const ulong dst = ulong(slot) * ulong(m) + ulong(r0);
        if (eid == 0xffffffffu || eid >= num_experts) {
            if (hl == 0u) {
                for (uint r = 0u; r < R && r0 + r < m; ++r) {
                    y[dst + ulong(r)] = 0.0f;
                }
            }
            continue;
        }
        const ulong xs_base = ulong(slot / x_div) * ulong(N);
        const ulong row0 = ulong(eid) * ulong(m) + ulong(r0);
        float acc[RPS];
        for (uint r = 0u; r < R; ++r) { acc[r] = 0.0f; }
        for (uint it = 0u; it < uint(ITERS); ++it) {
            const uint c = hl + 16u * it;
            float xr[2 * CHUNK];
            for (uint i = 0u; i < 2u * C; ++i) {
                xr[i] = float(x[xs_base + ulong(c * (2u * C) + i)]);
            }
            const uint B = uint(PAIRS) - C * (c + 1u), w0 = B >> 5u, o = B & 31u;
            for (uint r = 0u; r < R; ++r) {
                const ulong code_row = row0 + ulong(min(r, m - r0 - 1u));
                const ulong code_idx = code_row * ulong(W) + ulong(w0);
                const uint p0 = codes[code_idx];
                const uint hi = (w0 + 1u < W) ? codes[code_idx + ulong(1)] : 0u;
                const uint window = (p0 >> o) | (o == 0u ? 0u : (hi << (32u - o)));
                float sum = 0.0f;
                for (uint i = 0u; i < C; ++i) {
                    const uint s = (window >> (C - 1u - i)) & 1023u;
                    const half2 v = tg_lut[s];
                    sum += float(v.x) * xr[2u * i] + float(v.y) * xr[2u * i + 1u];
                }
                acc[r] += sum;
            }
        }
        for (uint r = 0u; r < R; ++r) {
            float s = acc[r];
            s += simd_shuffle_xor(s, ushort(8));
            s += simd_shuffle_xor(s, ushort(4));
            s += simd_shuffle_xor(s, ushort(2));
            s += simd_shuffle_xor(s, ushort(1));
            if (hl == 0u && r0 + r < m) {
                y[dst + ulong(r)] = s * float(scales[row0 + ulong(r)]);
            }
        }
    }
    """

private let rtr0p5HalfWarpMatvecKernel = MLXFast.metalKernel(
    name: "lamq_rtr0p5_halfwarp_matvec",
    inputNames: ["x", "codes", "scales", "lut", "expert_ids", "meta"],
    outputNames: ["y"],
    source: rtr0p5HalfWarpMatvecSource,
    header: "#include <metal_simdgroup>\n"
)
