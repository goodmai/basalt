import Foundation
import MLX
import MLXNN

public enum LAMQVocabBucketQuantKind: Sendable, Equatable {
    case codebook
    case affine
}

public struct LAMQVocabBucketLayout: Sendable, Equatable {
    public let bits, inFeatures, groupSize: Int
    public let startRow: Int?
    public init(bits: Int, inFeatures: Int, groupSize: Int? = nil, startRow: Int? = nil) {
        (self.bits, self.inFeatures, self.groupSize, self.startRow) = (bits, inFeatures, groupSize ?? inFeatures, startRow)
    }
}

public struct LAMQVocabBucket {
    public let kind: LAMQVocabBucketQuantKind
    public let codes, scales: MLXArray
    public let zeroBiases, levels, rowBias, rowIds: MLXArray?
    public let layout: LAMQVocabBucketLayout

    public var bits: Int { layout.bits }
    public var inFeatures: Int { layout.inFeatures }
    public var groupSize: Int { layout.groupSize }
    public var startRow: Int? { layout.startRow }
    public var rows: Int { codes.ndim > 0 ? codes.dim(0) : 0 }

    public static func codebook(
        codes: MLXArray, scales: MLXArray, levels: MLXArray,
        layout: LAMQVocabBucketLayout, rowBias: MLXArray? = nil, rowIds: MLXArray? = nil
    ) -> LAMQVocabBucket {
        LAMQVocabBucket(kind: .codebook, codes: codes, scales: scales, zeroBiases: nil, levels: levels, rowBias: rowBias, rowIds: rowIds, layout: layout)
    }

    public static func affine(
        codes: MLXArray, scales: MLXArray, zeroBiases: MLXArray,
        layout: LAMQVocabBucketLayout, rowBias: MLXArray? = nil, rowIds: MLXArray? = nil
    ) -> LAMQVocabBucket {
        LAMQVocabBucket(kind: .affine, codes: codes, scales: scales, zeroBiases: zeroBiases, levels: nil, rowBias: rowBias, rowIds: rowIds, layout: layout)
    }

    public static func fromAffineWeights(
        _ weights: AffineQuantizedWeights, inFeatures: Int, startRow: Int? = nil, rowIds: MLXArray? = nil
    ) -> LAMQVocabBucket? {
        guard weights.mode == .affine, weights.globalScale == nil, let biases = weights.biases else { return nil }
        let layout = LAMQVocabBucketLayout(bits: weights.bits, inFeatures: inFeatures, groupSize: weights.groupSize, startRow: startRow)
        return .affine(codes: weights.weight, scales: weights.scales, zeroBiases: biases, layout: layout, rowBias: weights.bias, rowIds: rowIds)
    }
}

public struct LAMQTop2Result {
    public let scores: MLXArray
    public let ids: MLXArray
    public var top1Score: MLXArray { scores[.ellipsis, 0] }
    public var top2Score: MLXArray { scores[.ellipsis, 1] }
    public var top1Id: MLXArray { ids[.ellipsis, 0] }
    public var top2Id: MLXArray { ids[.ellipsis, 1] }
}

public enum LAMQFusedTop2ArgmaxKernel {
    public static let supportedBits: Set<Int> = [4, 5, 6, 8]
    public static let supportedDTypes: Set<DType> = [.float32, .float16, .bfloat16]
    private static let simdgroups = 8
    private static let rowsPerSimdgroup = 4

    private static let stage1Kernel = MLXFast.metalKernel(
        name: "lamq_fused_top2_stage1",
        inputNames: ["x", "codes", "scales", "zero_biases", "tables", "row_bias", "row_ids", "dims", "group_of"],
        outputNames: ["stage_scores", "stage_ids"],
        source: LAMQFusedTop2MSL.stage1Source,
        header: LAMQFusedTop2MSL.header,
        ensureRowContiguous: true
    )

    private static let finishKernel = MLXFast.metalKernel(
        name: "lamq_fused_top2_finish",
        inputNames: ["stage_scores", "stage_ids", "meta"],
        outputNames: ["out_scores", "out_ids"],
        source: LAMQFusedTop2MSL.finishSource,
        header: LAMQFusedTop2MSL.header,
        ensureRowContiguous: true
    )

    public static func isEligible(x: MLXArray, buckets: [LAMQVocabBucket], splitK: Int? = nil) -> Bool {
        guard Device.defaultDevice() == .gpu, x.ndim >= 1, x.size > 0,
              supportedDTypes.contains(x.dtype), !buckets.isEmpty
        else { return false }
        if let splitK, !(splitK >= 1 && simdgroups.isMultiple(of: splitK)) { return false }
        let k = x.dim(-1)
        let totalRows = buckets.reduce(0) { $0 + max(0, $1.rows) }
        return k > 0 && UInt64(totalRows) < UInt64(UInt32.max) && buckets.allSatisfy { isValidBucket($0, inFeatures: k) }
    }

    public static func top2(
        _ x: MLXArray, buckets: [LAMQVocabBucket], splitK: Int? = nil, useMetal: Bool = true
    ) -> LAMQTop2Result {
        let leading = Array(x.shape.dropLast())
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let rows = k > 0 ? x.size / k : 0
        let totalVocab = buckets.reduce(0) { $0 + max(0, $1.rows) }
        guard rows > 0, k > 0, totalVocab > 0 else { return emptyResult(leading: leading) }
        guard useMetal, isEligible(x: x, buckets: buckets, splitK: splitK) else {
            return referenceTop2(x, buckets: buckets)
        }
        return dispatchMetal(x: x.reshaped(rows, k), leading: leading, rows: rows, inFeatures: k, buckets: buckets, splitK: splitK)
    }
    public static func top2(_ x: MLXArray, weights: AffineQuantizedWeights, splitK: Int? = nil, useMetal: Bool = true) -> LAMQTop2Result {
        let k = x.ndim > 0 ? x.dim(-1) : 0
        if let bucket = LAMQVocabBucket.fromAffineWeights(weights, inFeatures: k), useMetal, isEligible(x: x, buckets: [bucket], splitK: splitK) {
            return top2(x, buckets: [bucket], splitK: splitK, useMetal: true)
        }
        return referenceTop2(x, weights: weights)
    }
    public static func top2(_ x: MLXArray, linear: QuantizedLinear, splitK: Int? = nil, useMetal: Bool = true) -> LAMQTop2Result {
        top2(x, weights: AffineQuantizedWeights(linear), splitK: splitK, useMetal: useMetal)
    }
}

extension LAMQFusedTop2ArgmaxKernel {
    private struct BucketSchedule {
        let ntgPerBucket: [Int]
        let groupOf: [UInt32]
        let totalGroups: Int
    }

    private struct PackedBuckets {
        let codes, scales, zeroBiases, tables, rowBias, rowIds, dims, groupOf: MLXArray
        let totalGroups: Int
    }

    private struct PackAccumulator {
        var codes: [MLXArray] = [], scales: [MLXArray] = [], zeros: [MLXArray] = []
        var tables: [MLXArray] = [], biases: [MLXArray] = [], ids: [MLXArray] = []
        var dims: [UInt32] = []
        var offsets: (c: UInt64, s: UInt64, t: UInt64, b: UInt64, i: UInt64) = (0, 0, 0, 0, 0)
        var runningRow: Int = 0
    }

    private static func emptyResult(leading: [Int]) -> LAMQTop2Result {
        LAMQTop2Result(
            scores: MLXArray.full(leading + [2], values: MLXArray(-Float.infinity)),
            ids: MLXArray.full(leading + [2], values: MLXArray(UInt32.max))
        )
    }

    private static func isValidBucket(_ bucket: LAMQVocabBucket, inFeatures k: Int) -> Bool {
        guard supportedBits.contains(bucket.bits), bucket.inFeatures == k,
              bucket.rows > 0, bucket.groupSize >= 1, hasValidScaleAndCodeShapes(bucket, inFeatures: k)
        else { return false }
        if let start = bucket.startRow,
           start < 0 || UInt64(start) + UInt64(bucket.rows) >= UInt64(UInt32.max) { return false }
        if let rids = bucket.rowIds,
           rids.size != bucket.rows || (rids.dtype != .uint32 && rids.dtype != .int32) { return false }
        if let rb = bucket.rowBias, rb.size != bucket.rows || !supportedDTypes.contains(rb.dtype) { return false }
        return true
    }

    private static func hasValidScaleAndCodeShapes(_ bucket: LAMQVocabBucket, inFeatures k: Int) -> Bool {
        let groupsPerRow = (k + bucket.groupSize - 1) / bucket.groupSize
        guard bucket.scales.size == bucket.rows * groupsPerRow, supportedDTypes.contains(bucket.scales.dtype) else {
            return false
        }
        if bucket.kind == .affine {
            guard let zb = bucket.zeroBiases, zb.size == bucket.rows * groupsPerRow,
                  supportedDTypes.contains(zb.dtype) else { return false }
        } else {
            guard let lv = bucket.levels, lv.size == (1 << bucket.bits),
                  supportedDTypes.contains(lv.dtype) else { return false }
        }
        if bucket.codes.dtype == .uint32 {
            return bucket.codes.ndim == 2 && bucket.codes.dim(1) == (k * bucket.bits + 31) / 32
        }
        if bucket.codes.dtype == .uint8 {
            let bpr = (k * bucket.bits + 7) / 8
            return (bucket.codes.ndim == 2 && bucket.codes.dim(1) == bpr)
                || (bucket.codes.ndim == 3 && bucket.codes.dim(1) * 8 == k && bucket.codes.dim(2) == bucket.bits)
        }
        return false
    }

    private static func chooseSplitK(totalRows: Int, inFeatures: Int, requested: Int?) -> Int {
        if let requested { return requested }
        let chunks = (inFeatures + 7) / 8
        if totalRows <= 128 && chunks >= 128 { return 8 }
        if totalRows <= 512 && chunks >= 64 { return 4 }
        if totalRows <= 2048 && chunks >= 32 { return 2 }
        return 1
    }

    private static func buildSchedule(buckets: [LAMQVocabBucket], cs: Int) -> BucketSchedule {
        let rowsPerStep = (simdgroups / cs) * rowsPerSimdgroup
        let totalRows = buckets.reduce(0) { $0 + $1.rows }
        let targetTG = min(160, max(buckets.count, (totalRows + rowsPerStep - 1) / rowsPerStep))
        var ntgPerBucket: [Int] = []
        var groupOf: [UInt32] = []
        for (idx, bucket) in buckets.enumerated() {
            let maxUseful = max(1, (bucket.rows + rowsPerStep - 1) / rowsPerStep)
            let share = Int((Double(targetTG) * Double(bucket.rows) / Double(max(1, totalRows))).rounded())
            let ntg = max(1, min(maxUseful, share))
            ntgPerBucket.append(ntg)
            for local in 0 ..< ntg { groupOf.append(contentsOf: [UInt32(idx), UInt32(local)]) }
        }
        let totalGroups = ntgPerBucket.reduce(0, +)
        while groupOf.count < 8 { groupOf.append(0) }
        return BucketSchedule(ntgPerBucket: ntgPerBucket, groupOf: groupOf, totalGroups: totalGroups)
    }

    private static func normalizeCodes(_ bucket: LAMQVocabBucket, inFeatures k: Int) -> (MLXArray, Int) {
        let rows = bucket.rows
        if bucket.codes.dtype == .uint32 {
            let wpr = (k * bucket.bits + 31) / 32
            return (contiguous(bucket.codes.reshaped(rows, wpr)).reshaped(-1), wpr)
        }
        let bpr = (k * bucket.bits + 7) / 8
        let flat = contiguous(bucket.codes).reshaped(rows, bpr)
        let wpr = (bpr + 3) / 4
        let padBytes = wpr * 4 - bpr
        if padBytes == 0 { return (flat.view(dtype: .uint32).reshaped(-1), wpr) }
        let padded = concatenated([flat, MLXArray.zeros([rows, padBytes], dtype: .uint8)], axis: 1)
        return (padded.view(dtype: .uint32).reshaped(-1), wpr)
    }
}

extension LAMQFusedTop2ArgmaxKernel {
    private static func packBuckets(
        _ buckets: [LAMQVocabBucket], batchRows: Int, inFeatures k: Int, schedule: BucketSchedule
    ) -> PackedBuckets {
        var acc = PackAccumulator()
        for (idx, bucket) in buckets.enumerated() {
            appendBucket(bucket, ntg: schedule.ntgPerBucket[idx], batchRows: batchRows, inFeatures: k, into: &acc)
        }
        return PackedBuckets(
            codes: concatPad(acc.codes, dtype: .uint32, trailingZeros: 4),
            scales: concatPad(acc.scales, dtype: .float32),
            zeroBiases: concatPad(acc.zeros, dtype: .float32),
            tables: concatPad(acc.tables, dtype: .float32),
            rowBias: concatPad(acc.biases, dtype: .float32),
            rowIds: concatPad(acc.ids, dtype: .uint32),
            dims: MLXArray(acc.dims, [acc.dims.count]),
            groupOf: MLXArray(schedule.groupOf, [schedule.groupOf.count]),
            totalGroups: schedule.totalGroups
        )
    }

    private static func appendBucket(
        _ bucket: LAMQVocabBucket, ntg: Int, batchRows: Int, inFeatures k: Int, into acc: inout PackAccumulator
    ) {
        let (normCodes, wpr) = normalizeCodes(bucket, inFeatures: k)
        let groupsPerRow = (k + bucket.groupSize - 1) / bucket.groupSize
        let scaleArr = contiguous(bucket.scales.asType(.float32)).reshaped(-1)
        let zeroArr = bucket.zeroBiases.map { contiguous($0.asType(.float32)).reshaped(-1) }
            ?? MLXArray.zeros([scaleArr.size], dtype: .float32)
        acc.codes.append(normCodes)
        acc.scales.append(scaleArr)
        acc.zeros.append(zeroArr)
        let thisTOff = appendOptional(bucket.kind == .codebook ? bucket.levels : nil, dtype: .float32, into: &acc.tables, counter: &acc.offsets.t)
        let thisBOff = appendOptional(bucket.rowBias, dtype: .float32, into: &acc.biases, counter: &acc.offsets.b)
        let thisIOff = appendOptional(bucket.rowIds, dtype: .uint32, into: &acc.ids, counter: &acc.offsets.i)
        let vocabStart = bucket.startRow ?? acc.runningRow
        acc.runningRow = vocabStart + bucket.rows
        let flags: UInt32 = (bucket.kind == .affine ? 1 : 0) | (bucket.rowBias != nil ? 2 : 0) | (bucket.rowIds != nil ? 4 : 0)
        acc.dims.append(contentsOf: [UInt32(ntg), UInt32(bucket.rows), UInt32(wpr), UInt32(bucket.bits), UInt32(bucket.groupSize), UInt32(groupsPerRow), flags, UInt32(vocabStart)])
        for off in [acc.offsets.c, acc.offsets.s, thisTOff, thisBOff, thisIOff] {
            acc.dims.append(contentsOf: [UInt32(truncatingIfNeeded: off), UInt32(truncatingIfNeeded: off >> 32)])
        }
        acc.dims.append(contentsOf: [UInt32(k), UInt32(batchRows)])
        acc.offsets.c += UInt64(normCodes.size)
        acc.offsets.s += UInt64(scaleArr.size)
    }

    private static func appendOptional(
        _ array: MLXArray?, dtype: DType, into list: inout [MLXArray], counter: inout UInt64
    ) -> UInt64 {
        let start = counter
        if let array {
            let flat = contiguous(array.asType(dtype)).reshaped(-1)
            list.append(flat)
            counter += UInt64(flat.size)
        }
        return start
    }

    private static func concatPad(_ parts: [MLXArray], dtype: DType, trailingZeros: Int = 0, minLength: Int = 8) -> MLXArray {
        var all = parts
        if trailingZeros > 0 { all.append(MLXArray.zeros([trailingZeros], dtype: dtype)) }
        let joined = all.isEmpty ? MLXArray.zeros([minLength], dtype: dtype)
            : (all.count == 1 ? all[0] : concatenated(all, axis: 0))
        if joined.size >= minLength { return joined }
        return concatenated([joined, MLXArray.zeros([minLength - joined.size], dtype: dtype)], axis: 0)
    }

    private static func dispatchMetal(
        x: MLXArray, leading: [Int], rows: Int, inFeatures: Int, buckets: [LAMQVocabBucket], splitK: Int?
    ) -> LAMQTop2Result {
        let totalRows = buckets.reduce(0) { $0 + $1.rows }
        let cs = chooseSplitK(totalRows: totalRows, inFeatures: inFeatures, requested: splitK)
        let mb = rows <= 1 ? 1 : (rows <= 4 ? 4 : 8)
        let schedule = buildSchedule(buckets: buckets, cs: cs)
        let packed = packBuckets(buckets, batchRows: rows, inFeatures: inFeatures, schedule: schedule)
        let stageOut = stage1Kernel(
            [contiguous(x).reshaped(-1), packed.codes, packed.scales, packed.zeroBiases, packed.tables,
             packed.rowBias, packed.rowIds, packed.dims, packed.groupOf],
            template: [("T", x.dtype), ("SG", simdgroups), ("CS", cs),
                       ("RPS", rowsPerSimdgroup), ("MB", mb), ("GROUPS", packed.totalGroups)],
            grid: (packed.totalGroups * simdgroups * 32, (rows + mb - 1) / mb, 1),
            threadGroup: (simdgroups * 32, 1, 1),
            outputShapes: [[rows, packed.totalGroups, 2], [rows, packed.totalGroups, 2]],
            outputDTypes: [.float32, .uint32]
        )
        if packed.totalGroups == 1 {
            return LAMQTop2Result(scores: stageOut[0].reshaped(leading + [2]), ids: stageOut[1].reshaped(leading + [2]))
        }
        let meta = MLXArray([UInt32(rows), UInt32(packed.totalGroups), 0, 0, 0, 0, 0, 0])
        let finalOut = finishKernel(
            [stageOut[0], stageOut[1], meta], template: [],
            grid: (32, rows, 1), threadGroup: (32, 1, 1),
            outputShapes: [[rows, 2], [rows, 2]], outputDTypes: [.float32, .uint32]
        )
        return LAMQTop2Result(scores: finalOut[0].reshaped(leading + [2]), ids: finalOut[1].reshaped(leading + [2]))
    }
}

extension LAMQFusedTop2ArgmaxKernel {
    public static func referenceTop2(_ x: MLXArray, buckets: [LAMQVocabBucket]) -> LAMQTop2Result {
        let leading = Array(x.shape.dropLast())
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let batchRows = k > 0 ? x.size / k : 0
        guard batchRows > 0, k > 0, !buckets.isEmpty else { return emptyResult(leading: leading) }
        let xF32 = x.asType(.float32).reshaped(batchRows, k)
        var logitParts: [MLXArray] = []
        var allRowIds: [UInt32] = []
        var runningRow = 0
        for bucket in buckets {
            var part = matmul(xF32, dequantizeBucket(bucket, dtype: .float32).T)
            if let rb = bucket.rowBias { part = part + rb.asType(.float32).reshaped(1, bucket.rows) }
            logitParts.append(part)
            let start = bucket.startRow ?? runningRow
            runningRow = start + bucket.rows
            if let rids = bucket.rowIds {
                let arr = rids.asType(.uint32).reshaped(-1)
                eval(arr)
                allRowIds.append(contentsOf: arr.asArray(UInt32.self))
            } else {
                for r in 0 ..< bucket.rows { allRowIds.append(UInt32(start + r)) }
            }
        }
        let logits = logitParts.count == 1 ? logitParts[0] : concatenated(logitParts, axis: -1)
        return top2FromLogits(logits, rowIds: allRowIds, leading: leading)
    }

    public static func referenceTop2(_ x: MLXArray, weights: AffineQuantizedWeights) -> LAMQTop2Result {
        let leading = Array(x.shape.dropLast())
        let k = x.ndim > 0 ? x.dim(-1) : 0
        let batchRows = k > 0 ? x.size / k : 0
        guard batchRows > 0, k > 0 else { return emptyResult(leading: leading) }
        let logits = FusedTransformerKernels.stockMatmul(x.reshaped(batchRows, k), weights: weights).asType(.float32)
        return top2FromLogits(logits, rowIds: (0 ..< logits.dim(-1)).map { UInt32($0) }, leading: leading)
    }

    package static func dequantizeBucket(_ bucket: LAMQVocabBucket, dtype: DType = .float32) -> MLXArray {
        let (rows, k, bits, g) = (bucket.rows, bucket.inFeatures, bucket.bits, bucket.groupSize)
        let groupsPerRow = (k + g - 1) / g
        let (normCodes, wpr) = normalizeCodes(bucket, inFeatures: k)
        let scalesF32 = bucket.scales.asType(.float32).reshaped(-1), zerosF32 = bucket.zeroBiases?.asType(.float32).reshaped(-1), levelsF32 = bucket.levels?.asType(.float32).reshaped(-1)
        eval(normCodes, scalesF32)
        if let zerosF32 { eval(zerosF32) }
        if let levelsF32 { eval(levelsF32) }
        let (codesHost, scalesHost) = (normCodes.asArray(UInt32.self), scalesF32.asArray(Float.self))
        let (zerosHost, levelsHost) = (zerosF32?.asArray(Float.self) ?? [], levelsF32?.asArray(Float.self) ?? [])
        let mask = UInt64((1 << bits) - 1)
        var out = [Float](repeating: 0, count: rows * k)
        for row in 0 ..< rows {
            for col in 0 ..< k {
                let (wIdx, bitOff) = ((col * bits) >> 5, (col * bits) & 31)
                let w0 = UInt64(codesHost[row * wpr + wIdx])
                let w1 = (wIdx + 1 < wpr) ? UInt64(codesHost[row * wpr + wIdx + 1]) : 0
                let code = Int(((w0 | (w1 << 32)) >> UInt64(bitOff)) & mask)
                let sIdx = row * groupsPerRow + (col / g)
                out[row * k + col] = bucket.kind == .affine
                    ? (Float(code) * scalesHost[sIdx] + zerosHost[sIdx])
                    : (levelsHost[code] * scalesHost[sIdx])
            }
        }
        return MLXArray(out, [rows, k]).asType(dtype)
    }

    private static func top2FromLogits(_ logits: MLXArray, rowIds: [UInt32], leading: [Int]) -> LAMQTop2Result {
        let (rows, vocab) = (logits.dim(0), logits.dim(1))
        eval(logits)
        let host = logits.asType(.float32).asArray(Float.self)
        var outScores = [Float](repeating: -Float.infinity, count: rows * 2)
        var outIds = [UInt32](repeating: UInt32.max, count: rows * 2)
        for r in 0 ..< rows {
            let base = r * vocab
            var (b0, b1, i0, i1) = (-Float.infinity, -Float.infinity, UInt32.max, UInt32.max)
            for c in 0 ..< vocab {
                let (v, id) = (host[base + c], rowIds[c])
                if v.isNaN || id == UInt32.max || id == i0 || id == i1 { continue }
                if v > b0 || (v == b0 && id < i0) {
                    (b1, i1, b0, i0) = (b0, i0, v, id)
                } else if v > b1 || (v == b1 && id < i1) {
                    (b1, i1) = (v, id)
                }
            }
            (outScores[r * 2], outScores[r * 2 + 1]) = (b0, b1)
            (outIds[r * 2], outIds[r * 2 + 1]) = (i0, i1)
        }
        return LAMQTop2Result(scores: MLXArray(outScores, leading + [2]), ids: MLXArray(outIds, leading + [2]))
    }
}

private enum LAMQFusedTop2MSL {
    static let header = """
        #include <metal_math>
        #include <metal_simdgroup>
        template <typename P> inline float lft_load_f(P ptr, ulong idx) { return float(ptr[idx]); }
        template <typename P> inline uint lft_load_u32(P ptr, ulong idx) { return uint(ptr[idx]); }
        inline void lft_keep_top2(thread float2& best, thread uint2& ids, float value, uint id) {
            if (id == 0xffffffffu || id == ids.x || id == ids.y) { return; }
            if (value > best.x || (value == best.x && id < ids.x)) {
                best = float2(value, best.x); ids = uint2(id, ids.x);
            } else if (value > best.y || (value == best.y && id < ids.y)) {
                best.y = value; ids.y = id;
            }
        }
        inline void lft_reduce_top2(thread float2& best, thread uint2& ids) {
            const float best_score = simd_max(best.x);
            const uint best_id = simd_min(best.x == best_score ? ids.x : 0xffffffffu);
            const float next = (ids.x == best_id) ? best.y : best.x;
            const uint next_id = (ids.x == best_id) ? ids.y : ids.x;
            const float second_score = simd_max(next);
            const uint second_id = simd_min(next == second_score ? next_id : 0xffffffffu);
            best = float2(best_score, second_score); ids = uint2(best_id, second_id);
        }
        """

    static let stage1Source = """
        constexpr uint RS_COUNT = uint(SG) / uint(CS), RED_LEN = (CS > 1) ? uint(SG * RPS * MB) : 1u;
        const uint tg = threadgroup_position_in_grid.x, t_chunk = threadgroup_position_in_grid.y;
        const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, tid = simd * 32u + lane;
        const uint bi = lft_load_u32(group_of, ulong(tg) * 2ul), tgl = lft_load_u32(group_of, ulong(tg) * 2ul + 1ul);
        const ulong d_base = ulong(bi) * 20ul;
        const uint ntg = lft_load_u32(dims, d_base), rows = lft_load_u32(dims, d_base + 1ul), wpr = lft_load_u32(dims, d_base + 2ul);
        const uint bits = lft_load_u32(dims, d_base + 3ul), group_size = lft_load_u32(dims, d_base + 4ul), groups_per_row = lft_load_u32(dims, d_base + 5ul);
        const uint flags = lft_load_u32(dims, d_base + 6ul), vocab_row_off = lft_load_u32(dims, d_base + 7ul);
        const ulong codes_off = ulong(lft_load_u32(dims, d_base + 8ul)) | (ulong(lft_load_u32(dims, d_base + 9ul)) << 32ul);
        const ulong scales_off = ulong(lft_load_u32(dims, d_base + 10ul)) | (ulong(lft_load_u32(dims, d_base + 11ul)) << 32ul);
        const ulong table_off = ulong(lft_load_u32(dims, d_base + 12ul)) | (ulong(lft_load_u32(dims, d_base + 13ul)) << 32ul);
        const ulong row_bias_off = ulong(lft_load_u32(dims, d_base + 14ul)) | (ulong(lft_load_u32(dims, d_base + 15ul)) << 32ul);
        const ulong row_ids_off = ulong(lft_load_u32(dims, d_base + 16ul)) | (ulong(lft_load_u32(dims, d_base + 17ul)) << 32ul);
        const uint K = lft_load_u32(dims, d_base + 18ul), B = lft_load_u32(dims, d_base + 19ul);
        const bool is_affine = (flags & 1u) != 0u, has_row_bias = (flags & 2u) != 0u, has_row_ids = (flags & 4u) != 0u;
        const uint mask = (1u << bits) - 1u, m_base = t_chunk * uint(MB);
        const uint m_count = (m_base < B) ? min(uint(MB), B - m_base) : 0u;
        if (m_count == 0u) { return; }
        threadgroup float tg_table[256];
        if (!is_affine) {
            const uint table_len = 1u << bits;
            for (uint idx = tid; idx < table_len; idx += uint(SG * 32)) { tg_table[idx] = lft_load_f(tables, table_off + ulong(idx)); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float red[RED_LEN]; threadgroup float2 tg_scores[MB * SG]; threadgroup uint2 tg_ids[MB * SG];
        float2 best[MB]; uint2 ids[MB];
        for (uint m = 0u; m < uint(MB); ++m) { best[m] = float2(-INFINITY, -INFINITY); ids[m] = uint2(0xffffffffu, 0xffffffffu); }
        const uint cp = simd % uint(CS), rs = simd / uint(CS), num_chunks = (K + 7u) / 8u;
        const uint chunks_per_part = (num_chunks + uint(CS) - 1u) / uint(CS);
        const uint c_start = cp * chunks_per_part, c_end = min(num_chunks, c_start + chunks_per_part);
        for (uint rb = tgl; rb * RS_COUNT * uint(RPS) < rows; rb += ntg) {
            const uint rbase = (rb * RS_COUNT + rs) * uint(RPS);
            float acc[RPS][MB];
            for (uint r = 0u; r < uint(RPS); ++r) { for (uint m = 0u; m < uint(MB); ++m) { acc[r][m] = 0.0f; } }
            if (rbase < rows) {
                for (uint c_base = c_start; c_base < c_end; c_base += 32u) {
                    const uint c = c_base + lane;
                    if (c >= c_end) { continue; }
                    const uint col0 = c * 8u, valid_cols = min(8u, K - col0);
                    float xv[MB][8];
                    for (uint m = 0u; m < m_count; ++m) {
                        const ulong x_row = ulong(m_base + m) * ulong(K) + ulong(col0);
                        for (uint j = 0u; j < 8u; ++j) { xv[m][j] = (j < valid_cols) ? lft_load_f(x, x_row + ulong(j)) : 0.0f; }
                    }
                    const ulong start_bit = ulong(col0) * ulong(bits), w_idx = start_bit >> 5ul;
                    const uint bit_off = uint(start_bit & 31ul);
                    const bool single_group = (col0 / group_size) == ((col0 + valid_cols - 1u) / group_size);
                    for (uint r = 0u; r < uint(RPS); ++r) {
                        const uint row = rbase + r;
                        if (row >= rows) { continue; }
                        const ulong row_word_base = codes_off + ulong(row) * ulong(wpr);
                        const uint w0 = (w_idx < ulong(wpr)) ? lft_load_u32(codes, row_word_base + w_idx) : 0u;
                        const uint w1 = (w_idx + 1ul < ulong(wpr)) ? lft_load_u32(codes, row_word_base + w_idx + 1ul) : 0u;
                        const ulong win = (ulong(w0) | (ulong(w1) << 32ul)) >> bit_off;
                        if (single_group) {
                            const ulong s_idx = scales_off + ulong(row) * ulong(groups_per_row) + ulong(col0 / group_size);
                            const float sc = lft_load_f(scales, s_idx), zb = is_affine ? lft_load_f(zero_biases, s_idx) : 0.0f;
                            float dots[MB], xsum[MB];
                            for (uint m = 0u; m < m_count; ++m) { dots[m] = 0.0f; xsum[m] = 0.0f; }
                            for (uint j = 0u; j < valid_cols; ++j) {
                                const uint code = uint(win >> (j * bits)) & mask;
                                const float w = is_affine ? float(code) : tg_table[code];
                                for (uint m = 0u; m < m_count; ++m) { dots[m] = fma(w, xv[m][j], dots[m]); xsum[m] += xv[m][j]; }
                            }
                            for (uint m = 0u; m < m_count; ++m) { acc[r][m] = fma(dots[m], sc, is_affine ? fma(xsum[m], zb, acc[r][m]) : acc[r][m]); }
                        } else {
                            for (uint j = 0u; j < valid_cols; ++j) {
                                const uint code = uint(win >> (j * bits)) & mask;
                                const ulong s_idx = scales_off + ulong(row) * ulong(groups_per_row) + ulong((col0 + j) / group_size);
                                const float sc = lft_load_f(scales, s_idx);
                                const float w = is_affine ? fma(float(code), sc, lft_load_f(zero_biases, s_idx)) : (tg_table[code] * sc);
                                for (uint m = 0u; m < m_count; ++m) { acc[r][m] = fma(w, xv[m][j], acc[r][m]); }
                            }
                        }
                    }
                }
            }
            for (uint r = 0u; r < uint(RPS); ++r) { for (uint m = 0u; m < m_count; ++m) { acc[r][m] = simd_sum(acc[r][m]); } }
            if (CS > 1) {
                if (lane == 0u) {
                    for (uint r = 0u; r < uint(RPS); ++r) {
                        const uint red_base = ((rs * uint(CS) + cp) * uint(RPS) + r) * uint(MB);
                        for (uint m = 0u; m < m_count; ++m) { red[red_base + m] = acc[r][m]; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (cp == 0u && lane < uint(RPS)) {
                    const uint local_row = rbase + lane;
                    if (local_row < rows) {
                        const uint gid = has_row_ids ? lft_load_u32(row_ids, row_ids_off + ulong(local_row)) : (vocab_row_off + local_row);
                        const float rbias = has_row_bias ? lft_load_f(row_bias, row_bias_off + ulong(local_row)) : 0.0f;
                        for (uint m = 0u; m < m_count; ++m) {
                            float total = 0.0f;
                            for (uint c = 0u; c < uint(CS); ++c) { total += red[((rs * uint(CS) + c) * uint(RPS) + lane) * uint(MB) + m]; }
                            lft_keep_top2(best[m], ids[m], total + rbias, gid);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                if (lane == 0u) {
                    for (uint r = 0u; r < uint(RPS); ++r) {
                        const uint local_row = rbase + r;
                        if (local_row < rows) {
                            const uint gid = has_row_ids ? lft_load_u32(row_ids, row_ids_off + ulong(local_row)) : (vocab_row_off + local_row);
                            const float rbias = has_row_bias ? lft_load_f(row_bias, row_bias_off + ulong(local_row)) : 0.0f;
                            for (uint m = 0u; m < m_count; ++m) { lft_keep_top2(best[m], ids[m], acc[r][m] + rbias, gid); }
                        }
                    }
                }
            }
        }
        for (uint m = 0u; m < m_count; ++m) {
            float2 sg_best = best[m]; uint2 sg_ids = ids[m]; lft_reduce_top2(sg_best, sg_ids);
            if (lane == 0u) { tg_scores[m * uint(SG) + simd] = sg_best; tg_ids[m * uint(SG) + simd] = sg_ids; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m = simd; m < m_count; m += uint(SG)) {
            float2 score = (lane < uint(SG)) ? tg_scores[m * uint(SG) + lane] : float2(-INFINITY, -INFINITY);
            uint2 id = (lane < uint(SG)) ? tg_ids[m * uint(SG) + lane] : uint2(0xffffffffu, 0xffffffffu);
            lft_reduce_top2(score, id);
            if (lane == 0u) {
                const ulong out_idx = (ulong(m_base + m) * ulong(GROUPS) + ulong(tg)) * 2ul;
                stage_scores[out_idx] = score.x; stage_scores[out_idx + 1ul] = score.y;
                stage_ids[out_idx] = id.x; stage_ids[out_idx + 1ul] = id.y;
            }
        }
        """

    static let finishSource = """
        const ulong pos = ulong(threadgroup_position_in_grid.y);
        const uint lane = thread_index_in_simdgroup, b_count = lft_load_u32(meta, 0ul), groups = lft_load_u32(meta, 1ul);
        if (pos >= ulong(b_count)) { return; }
        float2 best = float2(-INFINITY, -INFINITY); uint2 ids = uint2(0xffffffffu, 0xffffffffu);
        const ulong base = pos * ulong(groups) * 2ul;
        for (uint g = lane; g < groups; g += 32u) {
            const ulong idx = base + ulong(g) * 2ul;
            lft_keep_top2(best, ids, lft_load_f(stage_scores, idx), lft_load_u32(stage_ids, idx));
            lft_keep_top2(best, ids, lft_load_f(stage_scores, idx + 1ul), lft_load_u32(stage_ids, idx + 1ul));
        }
        lft_reduce_top2(best, ids);
        if (lane == 0u) {
            const ulong out_idx = pos * 2ul;
            out_scores[out_idx] = best.x; out_scores[out_idx + 1ul] = best.y;
            out_ids[out_idx] = ids.x; out_ids[out_idx + 1ul] = ids.y;
        }
        """
}
