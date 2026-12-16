import BasaltCore
import Foundation
import MLX

package enum LAMQPlanner {
    package struct Plan: Sendable {
        package var layers: [String: LAMQLayerEntry]
        package var embeddingBuckets: [String: LAMQEmbeddingBucketEntry]
    }

    private struct Candidate {
        let base: String
        let shape: [Int]
        let elements: Int
        let importance: Double
        let hasBias: Bool
        let groupSize: Int
        let rhtBlock: Int
        let seed: UInt64
    }

    package static func buildPlan(
        sourceURL: URL,
        shards: [String],
        spec: LAMQUniversalConverter.TargetSpec,
        options: LAMQConversionOptions
    ) throws -> Plan {
        var candidates: [Candidate] = []
        var embedBuckets: [String: LAMQEmbeddingBucketEntry] = [:]
        var allKeys: Set<String> = []
        var candidateWeights: [(String, [Int], Double)] = []
        for shardName in shards {
            let arrays = try loadArrays(url: sourceURL.appending(component: shardName))
            for key in arrays.keys { allKeys.insert(key) }
            for key in arrays.keys.sorted() where key.hasSuffix(".weight") {
                guard let tensor = arrays[key] else { continue }
                let base = String(key.dropLast(".weight".count))
                if isQuantizableLinear(key: key, tensor: tensor, minAlignment: spec.method == "rtr0p5" ? 64 : 8) {
                    candidateWeights.append((base, tensor.shape, importanceScore(key: key, tensor: tensor)))
                } else if options.embedBuckets, isBucketableEmbedding(key: key, tensor: tensor) {
                    embedBuckets[base] = makeEmbeddingBucketEntry(shape: tensor.shape)
                }
            }
        }
        for (base, shape, score) in candidateWeights {
            let inDim = shape.last ?? 0
            candidates.append(Candidate(
                base: base,
                shape: shape,
                elements: max(1, shape.reduce(1, *)),
                importance: score,
                hasBias: allKeys.contains(base + ".bias"),
                groupSize: bestDivisor(inDim, among: [64, 32, 16, 8]),
                rhtBlock: bestDivisor(inDim, among: [64, 32, 16, 8]),
                seed: fnv1a64(base)
            ))
        }
        let allocated = allocateBits(candidates: candidates, targetBits: spec.bits, allowedBits: spec.allowedBits, plan: options.quantPlan)
        let hotSet = hotTierBases(candidates: candidates, hotFraction: options.flashSplitHotFraction)
        var layerMap: [String: LAMQLayerEntry] = [:]
        for item in candidates {
            let assignedBits = allocated[item.base] ?? spec.bits
            let tier = hotSet.contains(item.base) ? "hot" : "cold"
            layerMap[item.base] = LAMQLayerEntry(
                shape: item.shape,
                method: spec.method,
                bits: assignedBits,
                groupSize: item.groupSize,
                rhtBlock: item.rhtBlock,
                seed: item.seed,
                hasBias: item.hasBias,
                tier: tier,
                importanceScore: item.importance
            )
        }
        return Plan(layers: layerMap, embeddingBuckets: embedBuckets)
    }

    private static func isQuantizableLinear(key: String, tensor: MLXArray, minAlignment: Int) -> Bool {
        (2 ... 3).contains(tensor.ndim)
            && WeightConverter.isLinearPath(key, allowBareExperts: true)
            && tensor.dim(-1) >= minAlignment
            && tensor.dim(-1).isMultiple(of: minAlignment)
    }

    private static func isBucketableEmbedding(key: String, tensor: MLXArray) -> Bool {
        let lower = key.lowercased()
        let isEmbed = lower.contains("embed_tokens") || lower.contains("lm_head") || lower.contains("tok_embeddings")
        return isEmbed && tensor.ndim == 2 && tensor.dim(0) >= 24 && tensor.dim(1).isMultiple(of: 8)
    }

    private static func makeEmbeddingBucketEntry(shape: [Int]) -> LAMQEmbeddingBucketEntry {
        let vocab = shape[0]
        let headEnd = min(vocab - 2, max(1, vocab / 8))
        let midEnd = min(vocab - 1, max(headEnd + 1, headEnd + max(1, vocab / 4)))
        return LAMQEmbeddingBucketEntry(
            shape: shape,
            bucketBoundaries: [0, headEnd, midEnd, vocab],
            bucketBits: [8, 4, 2],
            groupSize: bestDivisor(shape[1], among: [64, 32, 16, 8])
        )
    }

    private static func bestDivisor(_ dim: Int, among options: [Int]) -> Int {
        options.first { dim.isMultiple(of: $0) } ?? 8
    }

    private static func importanceScore(key: String, tensor: MLXArray) -> Double {
        let wf = tensor.asType(.float32)
        let rms = sqrt(mean(square(wf)))
        let maxAbs = max(abs(wf))
        eval(rms, maxAbs)
        let rmsVal = max(Double(rms.item(Float.self)), 1e-6)
        let peakRatio = min(20.0, Double(maxAbs.item(Float.self)) / rmsVal)
        return roleSensitivityWeight(key: key) * rmsVal * (1.0 + 0.1 * peakRatio)
    }

    private static func roleSensitivityWeight(key: String) -> Double {
        let lower = key.lowercased()
        if lower.contains("o_proj") || lower.contains("down_proj") || lower.contains("v_proj") { return 1.35 }
        if lower.contains("q_proj") || lower.contains("k_proj") || lower.contains("layers.0.") { return 1.2 }
        return lower.contains("experts") ? 0.9 : 1.0
    }
}

extension LAMQPlanner {
    package static func buildSplitManifest(
        hotFraction: Double,
        plan: Plan,
        layerBytes: [String: Int64]
    ) -> LAMQSplitManifest {
        var hotTensors: [String] = []
        var coldTensors: [String] = []
        var hotBytes: Int64 = 0
        var coldBytes: Int64 = 0
        for base in layerBytes.keys.sorted() {
            let bytes = layerBytes[base] ?? 0
            if let entry = plan.layers[base], entry.tier == "cold" {
                coldTensors.append(base)
                coldBytes += bytes
            } else {
                hotTensors.append(base)
                hotBytes += bytes
            }
        }
        return LAMQSplitManifest(
            version: 1,
            hotFraction: hotFraction,
            hotTensors: hotTensors,
            coldTensors: coldTensors,
            hotBytes: hotBytes,
            coldBytes: coldBytes
        )
    }

    private static func allocateBits(
        candidates: [Candidate],
        targetBits: Int,
        allowedBits: [Int],
        plan: LAMQQuantPlan
    ) -> [String: Int] {
        var result = Dictionary(uniqueKeysWithValues: candidates.map { ($0.base, targetBits) })
        guard plan != .uniform, allowedBits.count > 1, candidates.count >= 2 else {
            return result
        }
        let sorted = candidates.sorted {
            $0.importance == $1.importance ? ($0.base < $1.base) : ($0.importance > $1.importance)
        }
        if plan == .accuracyFirst {
            let protectCount = max(1, sorted.count / 3)
            let highBits = allowedBits.first { $0 > targetBits } ?? targetBits
            for item in sorted.prefix(protectCount) { result[item.base] = highBits }
            return result
        }
        applyKnapsackReallocation(sorted: sorted, targetBits: targetBits, allowedBits: allowedBits, into: &result)
        return result
    }

    private static func applyKnapsackReallocation(
        sorted: [Candidate],
        targetBits: Int,
        allowedBits: [Int],
        into result: inout [String: Int]
    ) {
        let budget = sorted.reduce(0) { $0 + $1.elements * targetBits }
        var used = budget
        var loIdx = sorted.count - 1
        var hiIdx = 0
        while hiIdx < loIdx {
            let hi = sorted[hiIdx]
            let lo = sorted[loIdx]
            guard let nextUp = allowedBits.first(where: { $0 > (result[hi.base] ?? targetBits) }),
                  let nextDown = allowedBits.last(where: { $0 < (result[lo.base] ?? targetBits) }) else {
                hiIdx += 1
                loIdx -= 1
                continue
            }
            let curHi = result[hi.base] ?? targetBits
            let curLo = result[lo.base] ?? targetBits
            let delta = hi.elements * (nextUp - curHi) - lo.elements * (curLo - nextDown)
            if used + delta <= budget {
                result[hi.base] = nextUp
                result[lo.base] = nextDown
                used += delta
            }
            hiIdx += 1
            loIdx -= 1
        }
    }

    private static func hotTierBases(candidates: [Candidate], hotFraction: Double?) -> Set<String> {
        guard let hotFraction, !candidates.isEmpty else {
            return Set(candidates.map(\.base))
        }
        let sorted = candidates.sorted {
            $0.importance == $1.importance ? ($0.base < $1.base) : ($0.importance > $1.importance)
        }
        let hotCount = min(sorted.count, max(1, Int((Double(sorted.count) * hotFraction).rounded(.up))))
        return Set(sorted.prefix(hotCount).map(\.base))
    }

    private static func fnv1a64(_ text: String) -> UInt64 {
        var hash: UInt64 = 14_695_981_039_346_656_037
        for byte in text.utf8 {
            hash ^= UInt64(byte)
            hash &*= 1_099_511_628_211
        }
        return hash
    }
}

package enum LAMQCodebooks {
    private static let centroidCache: [Int: [Float]] = [
        4: computeGaussianLloydMax(count: 4),
        16: computeGaussianLloydMax(count: 16),
        32: computeGaussianLloydMax(count: 32),
        64: computeGaussianLloydMax(count: 64),
        128: computeGaussianLloydMax(count: 128),
        256: computeGaussianLloydMax(count: 256),
    ]

    package static func gaussianCentroids(count: Int) -> [Float] {
        centroidCache[count] ?? computeGaussianLloydMax(count: count)
    }

    private static func computeGaussianLloydMax(count: Int) -> [Float] {
        let gridN = 2048
        let zMin: Double = -4.8
        let zMax: Double = 4.8
        let step = (zMax - zMin) / Double(gridN - 1)
        var gridZ = [Double](repeating: 0, count: gridN)
        var gridP = [Double](repeating: 0, count: gridN)
        for i in 0 ..< gridN {
            let z = zMin + Double(i) * step
            gridZ[i] = z
            gridP[i] = exp(-0.5 * z * z)
        }
        var centers = (0 ..< count).map { idx -> Double in
            let frac = (Double(idx) + 0.5) / Double(count)
            return -3.2 + 6.4 * frac
        }
        for _ in 0 ..< 30 {
            var sums = [Double](repeating: 0, count: count)
            var weights = [Double](repeating: 0, count: count)
            var k = 0
            for i in 0 ..< gridN {
                let z = gridZ[i]
                while k + 1 < count, abs(z - centers[k + 1]) < abs(z - centers[k]) {
                    k += 1
                }
                let p = gridP[i]
                sums[k] += z * p
                weights[k] += p
            }
            for idx in 0 ..< count where weights[idx] > 1e-12 {
                centers[idx] = sums[idx] / weights[idx]
            }
        }
        return centers.map { Float($0) }
    }

    package static func rhtSigns(length: Int, seed: UInt64) -> MLXArray {
        var state = seed ^ 0x9E37_79B9_7F4A_7C15
        var vals = [Float](repeating: 1, count: length)
        for i in 0 ..< length {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= (z >> 31)
            vals[i] = (z & 1) == 0 ? 1.0 : -1.0
        }
        return MLXArray(vals, [length])
    }

    private static func trellisEdgeLUT(method: String, bits: Int, seed: UInt64) -> MLXArray {
        let fanout = 1 << bits
        let edgeCount = 16 * fanout
        let lmBase = gaussianCentroids(count: fanout)
        let fineBase = gaussianCentroids(count: edgeCount)
        let seedMix = UInt32(truncatingIfNeeded: seed ^ (seed >> 32))
        var vals = [Float](repeating: 0, count: edgeCount)
        for s in 0 ..< 16 {
            let subIndex: Int
            if method == "ht" {
                let h = ((UInt32(s) &* 0x9E37_79B1) ^ seedMix) >> 28
                subIndex = Int(h & 15)
            } else {
                subIndex = ((s &* 5) ^ (s >> 2)) & 15
            }
            for c in 0 ..< fanout {
                let edge = (s << bits) | c
                let fine = fineBase[c * 16 + ((subIndex + c * 5) & 15)]
                vals[edge] = 0.65 * lmBase[c] + 0.35 * fine
            }
        }
        return MLXArray(vals, [edgeCount])
    }
}

extension LAMQCodebooks {
    package static func encodeLinear(base: String, weight: MLXArray, entry: LAMQLayerEntry) throws(BasaltError) -> [String: MLXArray] {
        let wf = weight.asType(.float32)
        if entry.method == "lm" {
            let (codes, scales) = encodeLloydMax(wf, bits: entry.bits, groupSize: entry.groupSize)
            eval(codes, scales)
            return ["\(base).lamq_codes": codes, "\(base).lamq_scales": scales]
        }
        if entry.method == "nested4" {
            return try encodeNestedLinear(base: base, weight: wf, entry: entry)
        }
        let signs = rhtSigns(length: wf.dim(-1), seed: entry.seed)
        let rotated = MACaQFusedKernels.blockHadamard(wf, scaleVector: signs, blockSize: entry.rhtBlock, isInverse: false)
        let (codes, scales): (MLXArray, MLXArray)
        if entry.method == "rtr0p5" {
            (codes, scales) = try LAMQRowTrellis05Bit.quantize(
                rotated, lut: LAMQRowTrellis05Bit.defaultLUT(seed: entry.seed))
        } else {
            (codes, scales) = encodeTrellis(
                rotated, method: entry.method, bits: entry.bits, groupSize: entry.groupSize, seed: entry.seed)
        }
        eval(codes, scales)
        return ["\(base).lamq_codes": codes, "\(base).lamq_scales": scales]
    }

    package static func decodeLinear(codes: MLXArray, scales: MLXArray, entry: LAMQLayerEntry, dtype: DType) throws(BasaltError) -> MLXArray {
        if entry.method == "lm" {
            return decodeLloydMax(codes: codes, scales: scales, shape: entry.shape, bits: entry.bits, groupSize: entry.groupSize, dtype: dtype)
        }
        if entry.method == "nested4" {
            return try decodeNestedLinear(codes: codes, scales: scales, entry: entry, dtype: dtype)
        }
        let inDim = entry.shape.last ?? 1
        let rotated: MLXArray = if entry.method == "rtr0p5" {
            try LAMQRowTrellis05Bit.dequantize(
                codes: codes, scales: scales, lut: LAMQRowTrellis05Bit.defaultLUT(seed: entry.seed),
                columns: inDim, dtype: .float32)
        } else {
            decodeTrellis(codes: codes, scales: scales, entry: entry)
        }
        let signs = rhtSigns(length: inDim, seed: entry.seed)
        let dense = MACaQFusedKernels.blockHadamard(rotated, scaleVector: signs, blockSize: entry.rhtBlock, isInverse: true)
        return dense.asType(dtype)
    }

    package static func encodeEmbeddingBuckets(base: String, weight: MLXArray, entry: LAMQEmbeddingBucketEntry) -> [String: MLXArray] {
        let wf = weight.asType(.float32)
        var out: [String: MLXArray] = [:]
        for idx in 0 ..< entry.bucketBits.count {
            let slice = wf[entry.bucketBoundaries[idx] ..< entry.bucketBoundaries[idx + 1], 0...]
            let (codes, scales) = encodeLloydMax(slice, bits: entry.bucketBits[idx], groupSize: entry.groupSize)
            eval(codes, scales)
            out["\(base).lamq_bucket_\(idx)_codes"] = codes
            out["\(base).lamq_bucket_\(idx)_scales"] = scales
        }
        return out
    }

    package static func encodeLloydMax(_ weight: MLXArray, bits: Int, groupSize: Int) -> (MLXArray, MLXArray) {
        let inDim = weight.dim(-1)
        let groups = inDim / groupSize
        let leadShape = Array(weight.shape.dropLast())
        let rows = max(1, weight.size / inDim)
        let flat = weight.reshaped([rows, groups, groupSize])
        let scales = clip(sqrt(mean(square(flat), axis: -1, keepDims: true)), min: Float(1e-6), max: Float(Float16.greatestFiniteMagnitude)).asType(.float16)
        let z = flat / scales.asType(.float32)
        let levels = MLXArray(gaussianCentroids(count: 1 << bits))
        var codeParts: [MLXArray] = []
        let step = 128
        for start in stride(from: 0, to: rows, by: step) {
            let end = min(rows, start + step)
            let diff = abs(z[start ..< end].expandedDimensions(axis: -1) - levels)
            codeParts.append(argMin(diff, axis: -1).asType(.uint8))
        }
        let codes = (codeParts.count == 1 ? codeParts[0] : concatenated(codeParts, axis: 0)).reshaped(leadShape + [inDim])
        let packed = packBits(codes, bits: bits)
        return (packed, scales.reshaped(leadShape + [groups]))
    }

    package static func decodeLloydMax(
        codes: MLXArray,
        scales: MLXArray,
        shape: [Int],
        bits: Int,
        groupSize: Int,
        dtype: DType
    ) -> MLXArray {
        let inDim = shape.last ?? groupSize
        let groups = inDim / groupSize
        let leadShape = Array(shape.dropLast())
        let unpacked = unpackBits(codes, bits: bits, width: inDim)
        let levels = MLXArray(gaussianCentroids(count: 1 << bits))
        let zHat = levels.take(unpacked.reshaped([-1])).reshaped(leadShape + [groups, groupSize])
        let scaled = zHat * scales.asType(.float32).reshaped(leadShape + [groups, 1])
        return scaled.reshaped(shape).asType(dtype)
    }
}

extension LAMQCodebooks {
    private static func trellisPredecessorTables(bits: Int) -> (predState: MLXArray, predCode: MLXArray, predEdge: MLXArray) {
        let fanout = 1 << bits
        var states = [Int32](repeating: 0, count: 16 * fanout)
        var codes = [Int32](repeating: 0, count: 16 * fanout)
        var edges = [Int32](repeating: 0, count: 16 * fanout)
        var counts = [Int](repeating: 0, count: 16)
        for s in 0 ..< 16 {
            for c in 0 ..< fanout {
                let edge = (s << bits) | c
                let nextS = edge & 15
                let slot = counts[nextS]
                let idx = nextS * fanout + slot
                states[idx] = Int32(s)
                codes[idx] = Int32(c)
                edges[idx] = Int32(edge)
                counts[nextS] = slot + 1
            }
        }
        return (
            MLXArray(states, [16, fanout]),
            MLXArray(codes, [16, fanout]),
            MLXArray(edges, [16, fanout])
        )
    }

    private static func encodeTrellis(
        _ weight: MLXArray,
        method: String,
        bits: Int,
        groupSize: Int,
        seed: UInt64
    ) -> (MLXArray, MLXArray) {
        let inDim = weight.dim(-1)
        let groups = inDim / groupSize
        let leadShape = Array(weight.shape.dropLast())
        let rows = max(1, weight.size / inDim)
        let flat = weight.reshaped([rows, groups, groupSize])
        let scales = clip(sqrt(mean(square(flat), axis: -1, keepDims: true)), min: Float(1e-6), max: Float(Float16.greatestFiniteMagnitude)).asType(.float16)
        let zChunks = (flat / scales.asType(.float32)).reshaped([-1, 8])
        let edgeLUT = trellisEdgeLUT(method: method, bits: bits, seed: seed)
        let tables = trellisPredecessorTables(bits: bits)
        let predEdgeVals = edgeLUT.take(tables.predEdge.reshaped([-1])).reshaped([16, 1 << bits])
        let totalChunks = zChunks.dim(0)
        var codeParts: [MLXArray] = []
        for start in stride(from: 0, to: totalChunks, by: 4096) {
            let end = min(totalChunks, start + 4096)
            codeParts.append(viterbiEncodeChunk(
                zChunks[start ..< end], fanout: 1 << bits, tables: tables, predEdgeVals: predEdgeVals))
        }
        let rawCodes = (codeParts.count == 1 ? codeParts[0] : concatenated(codeParts, axis: 0)).reshaped(leadShape + [inDim])
        let packed = packBits(rawCodes, bits: bits)
        return (packed, scales.reshaped(leadShape + [groups]))
    }

    private static func viterbiEncodeChunk(
        _ zChunk: MLXArray,
        fanout: Int,
        tables: (predState: MLXArray, predCode: MLXArray, predEdge: MLXArray),
        predEdgeVals: MLXArray
    ) -> MLXArray {
        let count = zChunk.dim(0)
        var initCosts = [Float](repeating: 1e9, count: 16)
        initCosts[0] = 0
        var dpCost = broadcast(MLXArray(initCosts, [1, 16]), to: [count, 16])
        let predStateFlat = tables.predState.reshaped([-1])
        let predCodeFlat = tables.predCode.reshaped([-1])
        var backPtrs: [MLXArray] = []
        for t in 0 ..< 8 {
            let zt = zChunk[0..., t].reshaped([count, 1, 1])
            let err = square(zt - predEdgeVals.expandedDimensions(axis: 0))
            let prev = dpCost.take(predStateFlat, axis: 1).reshaped([count, 16, fanout])
            let cand = prev + err
            backPtrs.append(argMin(cand, axis: -1).asType(.int32))
            dpCost = min(cand, axis: -1)
        }
        var curState = argMin(dpCost, axis: -1).asType(.int32)
        let rowOffsets = MLXArray(0 ..< Int32(count)) * Int32(16)
        var stepCodes = Array(repeating: MLXArray.zeros([count], dtype: .uint8), count: 8)
        for t in stride(from: 7, through: 0, by: -1) {
            let choice = backPtrs[t].reshaped([-1]).take(rowOffsets + curState)
            let tableIdx = curState * Int32(fanout) + choice
            stepCodes[t] = predCodeFlat.take(tableIdx).asType(.uint8)
            curState = predStateFlat.take(tableIdx)
        }
        return stacked(stepCodes, axis: -1)
    }

    private static func decodeTrellis(
        codes: MLXArray,
        scales: MLXArray,
        entry: LAMQLayerEntry
    ) -> MLXArray {
        let shape = entry.shape
        let groupSize = entry.groupSize
        let bits = entry.bits
        let inDim = shape.last ?? groupSize
        let groups = inDim / groupSize
        let leadShape = Array(shape.dropLast())
        let unpacked = unpackBits(codes, bits: bits, width: inDim).reshaped([-1, 8])
        let edgeLUT = trellisEdgeLUT(method: entry.method, bits: bits, seed: entry.seed)
        let totalChunks = unpacked.dim(0)
        var outParts: [MLXArray] = []
        for start in stride(from: 0, to: totalChunks, by: 16_384) {
            let end = min(totalChunks, start + 16_384)
            let slice = unpacked[start ..< end]
            var state = MLXArray.zeros([slice.dim(0)], dtype: .int32)
            var cols: [MLXArray] = []
            for t in 0 ..< 8 {
                let edge = (state << Int32(bits)) + slice[0..., t]
                cols.append(edgeLUT.take(edge))
                state = edge & Int32(15)
            }
            outParts.append(stacked(cols, axis: -1))
        }
        let zHat = (outParts.count == 1 ? outParts[0] : concatenated(outParts, axis: 0))
            .reshaped(leadShape + [groups, groupSize])
        let scaled = zHat * scales.asType(.float32).reshaped(leadShape + [groups, 1])
        return scaled.reshaped(shape)
    }
}

extension LAMQCodebooks {
    package static func packBits(_ codes: MLXArray, bits: Int) -> MLXArray {
        let width = codes.dim(-1)
        let prefix = Array(codes.shape.dropLast())
        let chunks = max(1, codes.size / 8)
        let c32 = codes.reshaped([chunks, 8]).asType(.uint32)
        var lo32 = MLXArray.zeros([chunks], dtype: .uint32)
        var hi32 = MLXArray.zeros([chunks], dtype: .uint32)
        for i in 0 ..< 8 {
            let col = c32[0..., i]
            let off = i * bits
            if off + bits <= 32 {
                lo32 = lo32 | (col << UInt32(off))
            } else if off >= 32 {
                hi32 = hi32 | (col << UInt32(off - 32))
            } else {
                lo32 = lo32 | (col << UInt32(off))
                hi32 = hi32 | (col >> UInt32(32 - off))
            }
        }
        let bytes = (0 ..< bits).map { j -> MLXArray in
            let word = j < 4 ? lo32 : hi32
            let shift = UInt32((j % 4) * 8)
            return ((word >> shift) & UInt32(0xFF)).asType(.uint8)
        }
        return stacked(bytes, axis: -1).reshaped(prefix + [width / 8, bits])
    }

    package static func unpackBits(_ packed: MLXArray, bits: Int, width: Int) -> MLXArray {
        let prefix = Array(packed.shape.dropLast(2))
        let chunks = max(1, packed.size / bits)
        let p32 = packed.reshaped([chunks, bits]).asType(.uint32)
        var lo32 = MLXArray.zeros([chunks], dtype: .uint32)
        var hi32 = MLXArray.zeros([chunks], dtype: .uint32)
        for j in 0 ..< bits {
            let word = p32[0..., j]
            if j < 4 {
                lo32 = lo32 | (word << UInt32(j * 8))
            } else {
                hi32 = hi32 | (word << UInt32((j - 4) * 8))
            }
        }
        let mask = UInt32((1 << bits) - 1)
        let cols = (0 ..< 8).map { i -> MLXArray in
            let off = i * bits
            if off + bits <= 32 {
                return (lo32 >> UInt32(off)) & mask
            } else if off >= 32 {
                return (hi32 >> UInt32(off - 32)) & mask
            } else {
                return ((lo32 >> UInt32(off)) | (hi32 << UInt32(32 - off))) & mask
            }
        }
        return stacked(cols, axis: -1).reshaped(prefix + [width]).asType(.int32)
    }
}
