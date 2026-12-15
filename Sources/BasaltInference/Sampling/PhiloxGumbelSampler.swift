import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import Synchronization

public final class PhiloxGumbelSampler: LogitSampler, Sendable {
    public let requestSeed: UInt64
    public let temperature: Float
    public let topP: Float
    public let topK: Int
    public let minP: Float
    public let domain: SelectionDomain
    private let positionCounter: Mutex<UInt32>

    public init(
        requestSeed: UInt64,
        temperature: Float = 1.0,
        topP: Float = 1.0,
        topK: Int = 0,
        minP: Float = 0.0,
        domain: SelectionDomain = .target
    ) {
        self.requestSeed = requestSeed
        self.temperature = temperature
        self.topP = topP
        self.topK = max(0, topK)
        self.minP = max(0, minP)
        self.domain = domain
        self.positionCounter = Mutex(0)
    }

    public var currentPosition: UInt32 {
        positionCounter.withLock { $0 }
    }

    public func resetPosition(_ position: UInt32 = 0) {
        positionCounter.withLock { $0 = position }
    }

    public func consumePosition() -> UInt32 {
        positionCounter.withLock { current in
            let next = current
            current &+= 1
            return next
        }
    }

    public func sample(logits: MLXArray) -> MLXArray {
        let pos = consumePosition()
        return (try? sample(logits: logits, position: pos, domain: domain, vocabIDs: nil))
            ?? argMax(logits, axis: -1)
    }

    public func sample(
        logits: MLXArray,
        position: UInt32,
        domain: SelectionDomain? = nil,
        vocabIDs: MLXArray? = nil,
        useMetal: Bool = true
    ) throws(BasaltError) -> MLXArray {
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        let rows = vocab > 0 ? logits.size / vocab : 0
        let leading = Array(logits.shape.dropLast())
        guard rows > 0, vocab > 0 else {
            return MLXArray.zeros(leading, type: Int32.self)
        }
        let seeds = MLXArray([UInt64](repeating: requestSeed, count: rows))
        let positions = MLXArray([UInt32](repeating: position, count: rows))
        let tokens = try sampleBatch(
            logits: logits,
            seeds: seeds,
            positions: positions,
            domain: domain ?? self.domain,
            vocabIDs: vocabIDs,
            useMetal: useMetal
        )
        return tokens.reshaped(leading)
    }

    public func sampleBatch(
        logits: MLXArray,
        seeds: MLXArray,
        positions: MLXArray,
        domain: SelectionDomain = .target,
        vocabIDs: MLXArray? = nil,
        useMetal: Bool = true
    ) throws(BasaltError) -> MLXArray {
        let vocab = logits.ndim > 0 ? logits.dim(-1) : 0
        let rows = vocab > 0 ? logits.size / vocab : 0
        let leading = Array(logits.shape.dropLast())
        guard rows > 0, vocab > 0 else {
            return MLXArray.zeros(leading, type: Int32.self)
        }
        guard seeds.size == rows else {
            throw .inferenceError("PhiloxGumbelSampler seeds count \(seeds.size) != rows \(rows)")
        }
        guard positions.size == rows else {
            throw .inferenceError("PhiloxGumbelSampler positions count \(positions.size) != rows \(rows)")
        }
        if let vocabIDs, vocabIDs.size != vocab {
            throw .inferenceError("PhiloxGumbelSampler vocabIDs count \(vocabIDs.size) != vocab \(vocab)")
        }
        let (filtered, effectiveTemp) = prepareFilteredLogits(logits.reshaped(rows, vocab))
        if useMetal, Device.defaultDevice() == .gpu {
            return try Self.dispatchMetal(
                logits: filtered,
                seeds: seeds,
                positions: positions,
                domain: domain,
                temperature: effectiveTemp,
                vocabIDs: vocabIDs
            ).reshaped(leading)
        }
        return try Self.cpuSampleBatch(
            logits: filtered,
            seeds: seeds,
            positions: positions,
            domain: domain,
            temperature: effectiveTemp,
            vocabIDs: vocabIDs
        ).reshaped(leading)
    }

    private func prepareFilteredLogits(_ flatLogits: MLXArray) -> (MLXArray, Float) {
        let hasFilters = (topP > 0 && topP < 1) || topK > 0 || minP > 0
        let f32 = flatLogits.dtype == .float32 ? flatLogits : flatLogits.asType(.float32)
        guard temperature > 0, hasFilters else {
            return (f32, temperature)
        }
        var logprobs = f32 - logSumExp(f32, axis: -1, keepDims: true)
        let negInf = MLXArray(-Float.infinity)
        if topP > 0 && topP < 1 {
            let sortedIdx = argSort(logprobs, axis: -1)
            let sortedLogprobs = takeAlong(logprobs, sortedIdx, axis: -1)
            let cumProbs = cumsum(exp(sortedLogprobs), axis: -1)
            let tailCount = sortedLogprobs.dim(-1) - 1
            var keepMask = cumProbs .> (1 - MLXArray(topP))
            if tailCount >= 0 {
                let colIndices = MLXArray(0 ..< sortedLogprobs.dim(-1))
                keepMask = keepMask .|| (colIndices .== tailCount)
            }
            let masked = MLX.where(keepMask, sortedLogprobs, negInf)
            logprobs = putAlong(logprobs, sortedIdx, values: masked, axis: -1)
        }
        if minP > 0 {
            let threshold = logprobs.max(axis: -1, keepDims: true) + MLX.log(MLXArray(minP))
            logprobs = MLX.where(logprobs .>= threshold, logprobs, negInf)
        }
        if topK > 0, topK < logprobs.dim(-1) {
            let maskIdx = argPartition(-logprobs, kth: topK - 1, axis: -1)[0..., topK...]
            logprobs = putAlong(logprobs, maskIdx, values: negInf, axis: -1)
        }
        return (logprobs, temperature)
    }
}

extension PhiloxGumbelSampler {
    private static func padMin8U32(_ array: MLXArray) -> MLXArray {
        let flat = contiguous(array.dtype == .uint32 ? array : array.asType(.uint32)).reshaped(-1)
        guard flat.size < 8 else { return flat }
        let pad = MLXArray.zeros([8 - flat.size], type: UInt32.self)
        return flat.size == 0 ? pad : concatenated([flat, pad], axis: 0)
    }

    private static func dispatchMetal(
        logits: MLXArray,
        seeds: MLXArray,
        positions: MLXArray,
        domain: SelectionDomain,
        temperature: Float,
        vocabIDs: MLXArray?
    ) throws(BasaltError) -> MLXArray {
        let (rows, vocab) = (logits.dim(0), logits.dim(1))
        guard positions.size == rows else {
            throw .inferenceError("PhiloxGumbelSampler positions count \(positions.size) != rows \(rows)")
        }
        if let vocabIDs, vocabIDs.size != vocab {
            throw .inferenceError("PhiloxGumbelSampler vocabIDs count \(vocabIDs.size) != vocab \(vocab)")
        }
        let hasVocabIDs = vocabIDs != nil
        let idsArg = vocabIDs.map(padMin8U32) ?? MLXArray([UInt32](repeating: 0, count: 8))
        let seedsU64 = seeds.asType(.uint64).reshaped(rows)
        let seedLo = padMin8U32((seedsU64 & UInt64(0xFFFF_FFFF)).asType(.uint32))
        let seedHi = padMin8U32((seedsU64 >> UInt64(32)).asType(.uint32))
        let posU32 = padMin8U32(positions)
        let meta = MLXArray([
            UInt32(rows), UInt32(vocab), domain.rawValue, temperature.bitPattern,
            hasVocabIDs ? 1 : 0, 0, 0, 0,
        ])
        let outputs = philoxGumbelKernel(
            [contiguous(logits), idsArg, seedLo, seedHi, posU32, meta],
            template: [("HAS_VIDS", hasVocabIDs)],
            grid: (256, rows, 1),
            threadGroup: (256, 1, 1),
            outputShapes: [[rows], [rows]],
            outputDTypes: [.int32, .uint32]
        )
        let invalid = outputs[1]
        eval(invalid)
        if invalid.asArray(UInt32.self).contains(where: { $0 != 0 }) {
            throw .inferenceError("non-finite or all-masked logits in PhiloxGumbelSampler")
        }
        return outputs[0]
    }

    private static func cpuSampleBatch(
        logits: MLXArray,
        seeds: MLXArray,
        positions: MLXArray,
        domain: SelectionDomain,
        temperature: Float,
        vocabIDs: MLXArray?
    ) throws(BasaltError) -> MLXArray {
        let (rows, vocab) = (logits.dim(0), logits.dim(1))
        let f32 = logits.dtype == .float32 ? logits : logits.asType(.float32)
        let seedsArr = seeds.asType(.uint64).reshaped(rows)
        let posArr = positions.asType(.uint32).reshaped(rows)
        let idsArr = vocabIDs?.asType(.uint32).reshaped(vocab)
        if let idsArr {
            eval(f32, seedsArr, posArr, idsArr)
        } else {
            eval(f32, seedsArr, posArr)
        }
        let flatLogits = f32.asArray(Float.self)
        let hostSeeds = seedsArr.asArray(UInt64.self)
        let hostPos = posArr.asArray(UInt32.self)
        let hostIDs = idsArr?.asArray(UInt32.self)
        var picked = [Int32](repeating: 0, count: rows)
        for row in 0 ..< rows {
            let start = row * vocab
            let slice = Array(flatLogits[start ..< (start + vocab)])
            picked[row] = Int32(try Philox4x32_10.gumbelArgmax(
                logits: slice,
                vocabIDs: hostIDs,
                requestSeed: hostSeeds[row],
                position: hostPos[row],
                domain: domain,
                temperature: temperature
            ))
        }
        return MLXArray(picked, [rows])
    }
}

private let philoxGumbelKernel = MLXFast.metalKernel(
    name: "basalt_philox4x32_10_gumbel_argmax",
    inputNames: ["logits", "vocab_ids", "seed_lo", "seed_hi", "positions", "meta"],
    outputNames: ["tokens", "invalid"],
    source: """
        const uint row = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint rows = meta[0], vocab = meta[1], domain = meta[2];
        if (row >= rows) { return; }
        const float temp = as_type<float>(meta[3]);
        const bool greedy = !isfinite(temp) || temp <= 0.0f;
        const uint k0_init = seed_lo[row], k1_init = seed_hi[row], pos = positions[row];

        float best_score = -INFINITY;
        int best_idx = -1;
        uint has_invalid = 0u;
        uint has_finite = 0u;
        const ulong row_base = ulong(row) * ulong(vocab);

        for (uint col = tid; col < vocab; col += 256u) {
            const float raw = logits[row_base + ulong(col)];
            if (isnan(raw) || (isinf(raw) && raw > 0.0f)) {
                has_invalid = 1u;
                continue;
            }
            if (raw == -INFINITY) { continue; }
            has_finite = 1u;
            float score = raw;
            if (!greedy) {
                const uint vid = HAS_VIDS ? vocab_ids[col] : col;
                uint c0 = vid, c1 = pos, c2 = domain, c3 = 0u;
                uint k0 = k0_init, k1 = k1_init;
                for (uint r = 0u; r < 10u; ++r) {
                    const uint lo0 = c0 * 0xD2511F53u;
                    const uint hi0 = mulhi(c0, 0xD2511F53u);
                    const uint lo1 = c2 * 0xCD9E8D57u;
                    const uint hi1 = mulhi(c2, 0xCD9E8D57u);
                    c0 = hi1 ^ c1 ^ k0;
                    c1 = lo1;
                    c2 = hi0 ^ c3 ^ k1;
                    c3 = lo0;
                    k0 += 0x9E3779B9u;
                    k1 += 0xBB67AE85u;
                }
                const float u = (float(c0 >> 8u) + 0.5f) * (1.0f / 16777216.0f);
                const float g = -log(-log(u));
                score = raw / temp + g;
            }
            if (best_idx < 0 || score > best_score || (score == best_score && int(col) < best_idx)) {
                best_score = score;
                best_idx = int(col);
            }
        }

        for (ushort d = 16u; d > 0u; d >>= 1u) {
            const float o_score = simd_shuffle_xor(best_score, d);
            const int o_idx = simd_shuffle_xor(best_idx, d);
            if (o_idx >= 0 && (best_idx < 0 || o_score > best_score || (o_score == best_score && o_idx < best_idx))) {
                best_score = o_score;
                best_idx = o_idx;
            }
        }
        has_invalid = simd_max(has_invalid);
        has_finite = simd_max(has_finite);

        threadgroup float sg_scores[8];
        threadgroup int sg_indices[8];
        threadgroup uint sg_invalid[8];
        threadgroup uint sg_finite[8];
        if (lane == 0u) {
            sg_scores[sg] = best_score;
            sg_indices[sg] = best_idx;
            sg_invalid[sg] = has_invalid;
            sg_finite[sg] = has_finite;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float f_score = sg_scores[0];
            int f_idx = sg_indices[0];
            uint f_inv = sg_invalid[0];
            uint f_fin = sg_finite[0];
            for (uint s = 1u; s < 8u; ++s) {
                const int s_idx = sg_indices[s];
                if (s_idx >= 0 && (f_idx < 0 || sg_scores[s] > f_score || (sg_scores[s] == f_score && s_idx < f_idx))) {
                    f_score = sg_scores[s];
                    f_idx = s_idx;
                }
                f_inv |= sg_invalid[s];
                f_fin |= sg_finite[s];
            }
            tokens[row] = f_idx;
            invalid[row] = (f_inv != 0u || f_fin == 0u) ? 1u : 0u;
        }
        """,
    header: BasaltMetalPrelude.header(features: [.math, .simdgroup])
)
