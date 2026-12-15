import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public struct K2V1Q8Tensor {
    public let codes, scales: MLXArray
    public init(codes: MLXArray, scales: MLXArray) { self.codes = codes; self.scales = scales }
}

public struct K2V1CompressedTensor {
    public let k2Codes, k2Scales, v1Codes, v1Scales: MLXArray
    public init(k2Codes: MLXArray, k2Scales: MLXArray, v1Codes: MLXArray, v1Scales: MLXArray) {
        self.k2Codes = k2Codes; self.k2Scales = k2Scales; self.v1Codes = v1Codes; self.v1Scales = v1Scales
    }
}

public struct K2V1AttentionOptions: Sendable {
    public let kvLength, kvCapacity: Int
    public let scale: Float
    public let causal: Bool
    public init(kvLength: Int, kvCapacity: Int, scale: Float, causal: Bool) {
        self.kvLength = kvLength; self.kvCapacity = kvCapacity; self.scale = scale; self.causal = causal
    }
}

public struct K2V1LRUBuffers {
    public let kCodes, kScales, vCodes, vScales, positions, posToLRU: MLXArray
    public let usedCount, capacity: Int
}

public struct K2V1TwoTierAttendRequest {
    public let queries: MLXArray
    public let compressed: K2V1CompressedTensor
    public let q8Keys, q8Values: K2V1Q8Tensor
    public let options: K2V1AttentionOptions
    public let config: K2V1Config
    public init(queries: MLXArray, compressed: K2V1CompressedTensor, q8Keys: K2V1Q8Tensor, q8Values: K2V1Q8Tensor, options: K2V1AttentionOptions, config: K2V1Config = .defaultUnified) {
        self.queries = queries; self.compressed = compressed; self.q8Keys = q8Keys; self.q8Values = q8Values; self.options = options; self.config = config
    }
}

public struct K2V1LRUAttentionRequest {
    public let queries: MLXArray
    public let compressed: K2V1CompressedTensor
    public let lru: K2V1LRUBuffers
    public let options: K2V1AttentionOptions
    public init(queries: MLXArray, compressed: K2V1CompressedTensor, lru: K2V1LRUBuffers, options: K2V1AttentionOptions) {
        self.queries = queries; self.compressed = compressed; self.lru = lru; self.options = options
    }
}

public enum K2V1MetalKernels {
    public static let maxHeadDim = 512
    public static let maxQueryRows = 8
    public static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]
    static let lloydMax2Bit: [Float] = [-1.5104176, -0.4527800, 0.4527800, 1.5104176]
    static let lloydMid2Bit: [Float] = [-0.9815988, 0.0, 0.9815988]
    static let rht32Masks: [UInt32] = [0x3C620098, 0xDAF192B1, 0xF8CAA079, 0x447A5DC5]

    public static func q8Quantize(_ tensor: MLXArray) -> K2V1Q8Tensor {
        let headDim = tensor.dim(-1)
        precondition(headDim > 0 && headDim.isMultiple(of: 32))
        let (prefix, groups, totalBlocks) = (Array(tensor.shape.dropLast()), headDim / 32, tensor.size / 32)
        guard totalBlocks > 0 else {
            return K2V1Q8Tensor(codes: MLXArray.zeros(prefix + [headDim], dtype: .int8), scales: MLXArray.zeros(prefix + [groups], dtype: .float16))
        }
        guard Device.defaultDevice() == .gpu, supportedDTypes.contains(tensor.dtype) else { return cpuQ8Quantize(tensor) }
        let ct = contiguous(tensor)
        let meta = MLXArray([UInt32(totalBlocks), 0, 0, 0, 0, 0, 0, 0])
        let outs = q8QuantizeKernel(
            [ct.reshaped([-1]), meta], template: [("T", ct.dtype)],
            grid: (32, min(totalBlocks, 65535), (totalBlocks + 65534) / 65535), threadGroup: (32, 1, 1),
            outputShapes: [prefix + [headDim], prefix + [groups]], outputDTypes: [.int8, .float16]
        )
        return K2V1Q8Tensor(codes: outs[0], scales: outs[1])
    }

    public static func q8Dequantize(_ quantized: K2V1Q8Tensor, dtype: DType = .float16) -> MLXArray {
        let headDim = quantized.codes.dim(-1)
        precondition(headDim > 0 && headDim.isMultiple(of: 32))
        let totalBlocks = quantized.codes.size / 32
        guard totalBlocks > 0 else { return MLXArray.zeros(quantized.codes.shape, dtype: dtype) }
        guard Device.defaultDevice() == .gpu, supportedDTypes.contains(dtype) else { return cpuQ8Dequantize(quantized, dtype: dtype) }
        let (qCodes, qScales) = (contiguous(quantized.codes.asType(.int8)), contiguous(quantized.scales.asType(.float16)))
        let meta = MLXArray([UInt32(totalBlocks), 0, 0, 0, 0, 0, 0, 0])
        return q8DequantizeKernel(
            [qCodes.reshaped([-1]), qScales.reshaped([-1]), meta], template: [("T", dtype)],
            grid: (32, min(totalBlocks, 65535), (totalBlocks + 65534) / 65535), threadGroup: (32, 1, 1),
            outputShapes: [qCodes.shape], outputDTypes: [dtype]
        )[0]
    }

    public static func quantizeK2V1(keys: MLXArray, values: MLXArray) -> K2V1CompressedTensor {
        let headDim = keys.dim(-1)
        precondition(headDim > 0 && headDim.isMultiple(of: 32) && keys.shape == values.shape)
        let (prefix, blocks, totalHeads) = (Array(keys.shape.dropLast()), headDim / 32, keys.size / headDim)
        guard totalHeads > 0 else {
            return K2V1CompressedTensor(
                k2Codes: MLXArray.zeros(prefix + [blocks * 2], dtype: .uint32), k2Scales: MLXArray.zeros(prefix, dtype: .float16),
                v1Codes: MLXArray.zeros(prefix + [blocks], dtype: .uint32), v1Scales: MLXArray.zeros(prefix, dtype: .float16)
            )
        }
        guard Device.defaultDevice() == .gpu, headDim <= maxHeadDim, supportedDTypes.contains(keys.dtype) else {
            return cpuQuantizeK2V1(keys: keys, values: values)
        }
        let (kc, vc) = (contiguous(keys), contiguous(values.asType(keys.dtype)))
        let meta = MLXArray([UInt32(totalHeads), UInt32(blocks), 0, 0, 0, 0, 0, 0])
        let outs = k2v1QuantizeKernel(
            [kc.reshaped([-1]), vc.reshaped([-1]), meta], template: [("T", kc.dtype), ("BLOCKS", blocks)],
            grid: (32, min(totalHeads, 65535), (totalHeads + 65534) / 65535), threadGroup: (32, 1, 1),
            outputShapes: [prefix + [blocks * 2], prefix, prefix + [blocks], prefix], outputDTypes: [.uint32, .float16, .uint32, .float16]
        )
        return K2V1CompressedTensor(k2Codes: outs[0], k2Scales: outs[1], v1Codes: outs[2], v1Scales: outs[3])
    }

    public static func dequantizeK2(_ compressed: K2V1CompressedTensor, headDim: Int, dtype: DType = .float32) -> MLXArray {
        cpuDequantizeRHT32(words: compressed.k2Codes, scales: compressed.k2Scales, headDim: headDim, isTwoBit: true, dtype: dtype)
    }

    public static func dequantizeV1(_ compressed: K2V1CompressedTensor, headDim: Int, dtype: DType = .float32) -> MLXArray {
        cpuDequantizeRHT32(words: compressed.v1Codes, scales: compressed.v1Scales, headDim: headDim, isTwoBit: false, dtype: dtype)
    }

    public static func twoTierAttend(_ request: K2V1TwoTierAttendRequest) -> MLXArray {
        guard request.options.kvLength > 0 else { return MLXArray.zeros(request.queries.shape, dtype: request.queries.dtype) }
        let threshold = max(request.config.exactThresholdTokens, request.config.sinkTokens + request.config.recentProtectTokens + 16)
        if request.options.kvLength <= threshold || request.queries.dim(2) > maxQueryRows { return exactQ8Attention(request) }
        guard canRunMetalTwoTier(request.queries, compressed: request.compressed) else { return cpuTwoTierAttend(request) }
        return runMetalTwoTierAttend(request)
    }

    public static func attendWithLRU(_ request: K2V1LRUAttentionRequest) -> MLXArray {
        guard request.options.kvLength > 0 else { return MLXArray.zeros(request.queries.shape, dtype: request.queries.dtype) }
        guard canRunMetalTwoTier(request.queries, compressed: request.compressed), request.queries.dim(2) <= maxQueryRows else {
            return cpuAttendWithLRU(request)
        }
        return runMetalLRUAttend(request)
    }

    public static func k2LookaheadTopPositions(queries: MLXArray, compressed: K2V1CompressedTensor, options: K2V1AttentionOptions, topK: Int) -> [Int32] {
        guard options.kvLength > 0, topK > 0 else { return [] }
        let kLimit = min(topK, options.kvLength)
        if kLimit == options.kvLength { return (0 ..< options.kvLength).map(Int32.init) }
        let scores = k2LookaheadScores(queries: queries, compressed: compressed, options: options)
        let probs = softmax(scores, axis: -1, precise: true).max(axis: 0)
        let ranked = argSort(-probs, axis: 0)[0 ..< kLimit].asType(.int32)
        eval(ranked)
        return ranked.asArray(Int32.self)
    }

    public static func k2LookaheadScores(queries: MLXArray, compressed: K2V1CompressedTensor, options: K2V1AttentionOptions) -> MLXArray {
        guard options.kvLength > 0 else { return MLXArray.zeros([queries.dim(1), 0], dtype: .float32) }
        guard Device.defaultDevice() == .gpu, queries.ndim == 4, queries.dim(0) == 1,
              supportedDTypes.contains(queries.dtype), queries.dim(3) <= maxHeadDim, queries.dim(3).isMultiple(of: 32)
        else { return cpuK2LookaheadScores(queries: queries, compressed: compressed, options: options) }
        let (hQ, hKV) = (queries.dim(1), compressed.k2Codes.dim(1))
        let qStep = contiguous(queries[0..., 0..., (queries.dim(2) - 1) ..< queries.dim(2), 0...])
        let meta = MLXArray([UInt32(hQ), UInt32(hKV), UInt32(options.kvLength), UInt32(options.kvCapacity), 0, 0, 0, 0])
        return k2LookaheadScoreKernel(
            [qStep.reshaped([-1]), compressed.k2Codes.reshaped([-1]), compressed.k2Scales.reshaped([-1]), meta, MLXArray([options.scale, 0, 0, 0, 0, 0, 0, 0])],
            template: [("T", qStep.dtype), ("BLOCKS", queries.dim(3) / 32)],
            grid: (32, options.kvLength, hQ), threadGroup: (32, 1, 1),
            outputShapes: [[hQ, options.kvLength]], outputDTypes: [.float32]
        )[0]
    }
}

extension K2V1MetalKernels {
    private static func canRunMetalTwoTier(_ queries: MLXArray, compressed: K2V1CompressedTensor) -> Bool {
        guard Device.defaultDevice() == .gpu, queries.ndim == 4, queries.dim(0) == 1, supportedDTypes.contains(queries.dtype) else { return false }
        let (d, hQ, hKV) = (queries.dim(3), queries.dim(1), compressed.k2Codes.dim(1))
        return d > 0 && d <= maxHeadDim && d.isMultiple(of: 32) && hKV > 0 && hQ.isMultiple(of: hKV)
    }

    private static func splitPlan(span: Int, topK: Int) -> (nSplits: Int, kBuf: Int) {
        let target = max(1, min(topK, span))
        if target <= 32 { return (1, target) }
        return (min(64, max(1, (target + 15) / 16)), 16)
    }

    private static func exactQ8Attention(_ request: K2V1TwoTierAttendRequest) -> MLXArray {
        let (dtype, kvLen, qLen) = (request.queries.dtype, request.options.kvLength, request.queries.dim(2))
        let sliceK = K2V1Q8Tensor(codes: request.q8Keys.codes[0..., 0..., 0 ..< kvLen, 0...], scales: request.q8Keys.scales[0..., 0..., 0 ..< kvLen, 0...])
        let sliceV = K2V1Q8Tensor(codes: request.q8Values.codes[0..., 0..., 0 ..< kvLen, 0...], scales: request.q8Values.scales[0..., 0..., 0 ..< kvLen, 0...])
        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = (request.options.causal && qLen > 1)
            ? .array(createCausalMask(n: qLen, offset: max(0, kvLen - qLen), windowSize: nil)) : .none
        return MLXFast.scaledDotProductAttention(queries: request.queries, keys: q8Dequantize(sliceK, dtype: dtype), values: q8Dequantize(sliceV, dtype: dtype), scale: request.options.scale, mask: maskMode)
    }

    private static func runMetalTwoTierAttend(_ request: K2V1TwoTierAttendRequest) -> MLXArray {
        let q = contiguous(request.queries)
        let (hQ, qLen, headDim, hKV) = (q.dim(1), q.dim(2), q.dim(3), request.compressed.k2Codes.dim(1))
        let scanLo = min(request.config.sinkTokens, request.options.kvLength)
        let scanHi = max(scanLo, request.options.kvLength - max(request.config.recentProtectTokens, qLen))
        let span = scanHi - scanLo
        guard span > 0 else { return exactQ8Attention(request) }
        let plan = splitPlan(span: span, topK: request.config.topKRefinement)
        let meta = MLXArray([
            UInt32(hQ), UInt32(hKV), UInt32(qLen), UInt32(request.options.kvLength), UInt32(request.options.kvCapacity),
            UInt32(scanLo), UInt32(scanHi), UInt32(plan.nSplits), UInt32(plan.kBuf), UInt32(request.options.causal ? 1 : 0),
        ])
        let params = MLXArray([request.options.scale, 0, 0, 0, 0, 0, 0, 0])
        let scanOut = k2v1ScanTopKKernel(
            [q.reshaped([-1]), contiguous(request.compressed.k2Codes).reshaped([-1]), contiguous(request.compressed.k2Scales).reshaped([-1]), contiguous(request.compressed.v1Codes).reshaped([-1]), contiguous(request.compressed.v1Scales).reshaped([-1]), meta, params],
            template: [("T", q.dtype), ("BLOCKS", headDim / 32)], grid: (32, qLen * hQ * plan.nSplits, 1), threadGroup: (32, 1, 1),
            outputShapes: [[plan.nSplits, qLen, hQ], [plan.nSplits, qLen, hQ], [plan.nSplits, qLen, hQ, headDim], [plan.nSplits, qLen, hQ, plan.kBuf]],
            outputDTypes: [.float32, .float32, .float32, .uint32])
        return k2v1RefineQ8Kernel(
            [q.reshaped([-1]), contiguous(request.q8Keys.codes).reshaped([-1]), contiguous(request.q8Keys.scales).reshaped([-1]), contiguous(request.q8Values.codes).reshaped([-1]), contiguous(request.q8Values.scales).reshaped([-1]), scanOut[0].reshaped([-1]), scanOut[1].reshaped([-1]), scanOut[2].reshaped([-1]), scanOut[3].reshaped([-1]), meta, params],
            template: [("T", q.dtype), ("BLOCKS", headDim / 32)], grid: (32, qLen * hQ, 1), threadGroup: (32, 1, 1), outputShapes: [[1, hQ, qLen, headDim]], outputDTypes: [q.dtype])[0]
    }

    private static func runMetalLRUAttend(_ request: K2V1LRUAttentionRequest) -> MLXArray {
        let q = contiguous(request.queries)
        let (hQ, qLen, headDim, hKV, kvLen) = (q.dim(1), q.dim(2), q.dim(3), request.compressed.k2Codes.dim(1), request.options.kvLength)
        let nSplits = kvLen < 4096 ? 4 : (kvLen < 16384 ? 16 : 32)
        let params = MLXArray([request.options.scale, 0, 0, 0, 0, 0, 0, 0])
        let tailMeta = MLXArray([UInt32(hQ), UInt32(hKV), UInt32(qLen), UInt32(kvLen), UInt32(request.options.kvCapacity), UInt32(nSplits), UInt32(request.options.causal ? 1 : 0), UInt32(request.lru.posToLRU.dim(0))])
        let tailOut = k2v1LRUTailScanKernel(
            [q.reshaped([-1]), contiguous(request.compressed.k2Codes).reshaped([-1]), contiguous(request.compressed.k2Scales).reshaped([-1]), contiguous(request.compressed.v1Codes).reshaped([-1]), contiguous(request.compressed.v1Scales).reshaped([-1]), contiguous(request.lru.posToLRU).reshaped([-1]), tailMeta, params],
            template: [("T", q.dtype), ("BLOCKS", headDim / 32)], grid: (32, qLen * hQ * nSplits, 1), threadGroup: (32, 1, 1),
            outputShapes: [[nSplits, qLen, hQ], [nSplits, qLen, hQ], [nSplits, qLen, hQ, headDim]], outputDTypes: [.float32, .float32, .float32])
        let mergeMeta = MLXArray([UInt32(hQ), UInt32(hKV), UInt32(qLen), UInt32(kvLen), UInt32(request.lru.usedCount), UInt32(request.lru.capacity), UInt32(nSplits), UInt32(request.options.causal ? 1 : 0)])
        return k2v1LRUMergeKernel(
            [q.reshaped([-1]), contiguous(request.lru.kCodes).reshaped([-1]), contiguous(request.lru.kScales).reshaped([-1]), contiguous(request.lru.vCodes).reshaped([-1]), contiguous(request.lru.vScales).reshaped([-1]), contiguous(request.lru.positions).reshaped([-1]), tailOut[0].reshaped([-1]), tailOut[1].reshaped([-1]), tailOut[2].reshaped([-1]), mergeMeta, params],
            template: [("T", q.dtype), ("BLOCKS", headDim / 32)], grid: (32, qLen * hQ, 1), threadGroup: (32, 1, 1), outputShapes: [[1, hQ, qLen, headDim]], outputDTypes: [q.dtype])[0]
    }
}

extension K2V1MetalKernels {
    private static func cpuQ8Quantize(_ tensor: MLXArray) -> K2V1Q8Tensor {
        let (headDim, prefix) = (tensor.dim(-1), Array(tensor.shape.dropLast()))
        let groups = headDim / 32
        let reshaped = tensor.asType(.float32).reshaped([-1, groups, 32])
        let scales = clip(abs(reshaped).max(axis: -1, keepDims: true) / Float(127.0), min: Float(1e-6), max: Float(Float16.greatestFiniteMagnitude)).asType(.float16)
        let q = clip(round(reshaped / scales.asType(.float32)), min: Float(-127.0), max: Float(127.0)).asType(.int8)
        return K2V1Q8Tensor(codes: q.reshaped(prefix + [headDim]), scales: scales.reshaped(prefix + [groups]))
    }

    private static func cpuQ8Dequantize(_ quantized: K2V1Q8Tensor, dtype: DType) -> MLXArray {
        let groups = quantized.codes.dim(-1) / 32
        return (quantized.codes.asType(.float32).reshaped([-1, groups, 32]) * quantized.scales.asType(.float32).reshaped([-1, groups, 1])).reshaped(quantized.codes.shape).asType(dtype)
    }

    private static func rht32Host(_ vec: [Float], inverse: Bool) -> [Float] {
        let blocks = vec.count / 32
        var out = [Float](repeating: 0, count: vec.count)
        let ones = [Float](repeating: 1.0, count: 32)
        for b in 0 ..< blocks {
            let mask = rht32Masks[b & 3] ^ UInt32(truncatingIfNeeded: b &* 0x9E3779B9)
            let slice = (0 ..< 32).map { (!inverse && ((mask >> $0) & 1) != 0) ? -vec[b * 32 + $0] : vec[b * 32 + $0] }
            let transformed = BasaltMetalSubstrate.cpuHadamardBlock(slice, scale: ones, blockSize: 32)
            for lane in 0 ..< 32 { out[b * 32 + lane] = (inverse && ((mask >> lane) & 1) != 0) ? -transformed[lane] : transformed[lane] }
        }
        return out
    }

    private static func cpuQuantizeK2V1(keys: MLXArray, values: MLXArray) -> K2V1CompressedTensor {
        let (headDim, prefix, blocks) = (keys.dim(-1), Array(keys.shape.dropLast()), keys.dim(-1) / 32)
        let totalHeads = keys.size / headDim
        let (kHost, vHost) = (keys.asType(.float32).asArray(Float.self), values.asType(.float32).asArray(Float.self))
        var (k2W, k2S, v1W, v1S) = ([UInt32](repeating: 0, count: totalHeads * blocks * 2), [Float16](repeating: 1, count: totalHeads), [UInt32](repeating: 0, count: totalHeads * blocks), [Float16](repeating: 1, count: totalHeads))
        for h in 0 ..< totalHeads {
            let base = h * headDim
            let (kRot, vRot) = (rht32Host(Array(kHost[base ..< (base + headDim)]), inverse: false), rht32Host(Array(vHost[base ..< (base + headDim)]), inverse: false))
            k2S[h] = Float16(min(max((kRot.reduce(0) { $0 + $1 * $1 } / Float(headDim)).squareRoot(), 1e-6), Float(Float16.greatestFiniteMagnitude)))
            v1S[h] = Float16(min(max(vRot.reduce(0) { $0 + abs($1) } / Float(headDim), 1e-6), Float(Float16.greatestFiniteMagnitude)))
            let (kf, vf) = (Float(k2S[h]), Float(v1S[h]))
            for b in 0 ..< blocks {
                var (w0, w1, vw) = (UInt32(0), UInt32(0), UInt32(0))
                for lane in 0 ..< 32 {
                    let z = kRot[b * 32 + lane] / kf
                    let code = UInt32((z >= lloydMid2Bit[0] ? 1 : 0) + (z >= lloydMid2Bit[1] ? 1 : 0) + (z >= lloydMid2Bit[2] ? 1 : 0))
                    if lane < 16 { w0 |= code << UInt32(lane * 2) } else { w1 |= code << UInt32((lane - 16) * 2) }
                    if vRot[b * 32 + lane] / vf >= 0 { vw |= UInt32(1) << UInt32(lane) }
                }
                (k2W[h * blocks * 2 + b * 2], k2W[h * blocks * 2 + b * 2 + 1], v1W[h * blocks + b]) = (w0, w1, vw)
            }
        }
        return K2V1CompressedTensor(k2Codes: MLXArray(k2W, prefix + [blocks * 2]), k2Scales: MLXArray(k2S, prefix), v1Codes: MLXArray(v1W, prefix + [blocks]), v1Scales: MLXArray(v1S, prefix))
    }

    private static func cpuDequantizeRHT32(words: MLXArray, scales: MLXArray, headDim: Int, isTwoBit: Bool, dtype: DType) -> MLXArray {
        let (blocks, prefix, totalHeads) = (headDim / 32, Array(words.shape.dropLast()), scales.size)
        let (wordArr, scArr) = (words.asArray(UInt32.self), scales.asType(.float32).asArray(Float.self))
        var out = [Float](repeating: 0, count: totalHeads * headDim)
        for h in 0 ..< totalHeads {
            var rot = [Float](repeating: 0, count: headDim)
            for b in 0 ..< blocks {
                if isTwoBit {
                    let (w0, w1) = (wordArr[h * blocks * 2 + b * 2], wordArr[h * blocks * 2 + b * 2 + 1])
                    for lane in 0 ..< 32 {
                        rot[b * 32 + lane] = lloydMax2Bit[lane < 16 ? Int((w0 >> UInt32(lane * 2)) & 3) : Int((w1 >> UInt32((lane - 16) * 2)) & 3)] * scArr[h]
                    }
                } else {
                    let vw = wordArr[h * blocks + b]
                    for lane in 0 ..< 32 { rot[b * 32 + lane] = ((vw >> UInt32(lane)) & 1) != 0 ? scArr[h] : -scArr[h] }
                }
            }
            out.replaceSubrange((h * headDim) ..< ((h + 1) * headDim), with: rht32Host(rot, inverse: true))
        }
        return MLXArray(out, prefix + [headDim]).asType(dtype)
    }
}

extension K2V1MetalKernels {
    private static func cpuTwoTierAttend(_ request: K2V1TwoTierAttendRequest) -> MLXArray {
        let (kvLen, headDim, qLen, hKV) = (request.options.kvLength, request.queries.dim(3), request.queries.dim(2), request.compressed.k2Codes.dim(1))
        let (k2, v1) = (dequantizeK2(request.compressed, headDim: headDim)[0..., 0..., 0 ..< kvLen, 0...], dequantizeV1(request.compressed, headDim: headDim)[0..., 0..., 0 ..< kvLen, 0...])
        let q8K = cpuQ8Dequantize(K2V1Q8Tensor(codes: request.q8Keys.codes[0..., 0..., 0 ..< kvLen, 0...], scales: request.q8Keys.scales[0..., 0..., 0 ..< kvLen, 0...]), dtype: .float32)
        let q8V = cpuQ8Dequantize(K2V1Q8Tensor(codes: request.q8Values.codes[0..., 0..., 0 ..< kvLen, 0...], scales: request.q8Values.scales[0..., 0..., 0 ..< kvLen, 0...]), dtype: .float32)
        let scanLo = min(request.config.sinkTokens, kvLen)
        let scanHi = max(scanLo, kvLen - max(request.config.recentProtectTokens, qLen))
        let qGrouped = request.queries.asType(.float32).reshaped(1, hKV, -1, qLen, headDim)
        let scoresK2 = (matmul(qGrouped, k2.expandedDimensions(axis: 2).swappedAxes(-1, -2)) * request.options.scale).reshaped(request.queries.dim(1), qLen, kvLen)
        let scoresQ8 = (matmul(qGrouped, q8K.expandedDimensions(axis: 2).swappedAxes(-1, -2)) * request.options.scale).reshaped(request.queries.dim(1), qLen, kvLen)
        let maskHost = cpuExactMask(scoresK2: scoresK2, scanLo: scanLo, scanHi: scanHi, topK: request.config.topKRefinement)
        let effScores = MLX.where(maskHost, scoresQ8, scoresK2)
        let finalScores: MLXArray = (request.options.causal && qLen > 1) ? effScores + createCausalMask(n: qLen, offset: max(0, kvLen - qLen), windowSize: nil)[0].asType(.float32) : effScores
        let weights = softmax(finalScores, axis: -1, precise: true)
        let exactOut = matmul(MLX.where(maskHost, weights, Float(0)).reshaped(1, hKV, -1, qLen, kvLen), q8V.expandedDimensions(axis: 2))
        let tailOut = matmul(MLX.where(maskHost, Float(0), weights).reshaped(1, hKV, -1, qLen, kvLen), v1.expandedDimensions(axis: 2))
        return (exactOut + tailOut).reshaped(request.queries.shape).asType(request.queries.dtype)
    }

    private static func cpuExactMask(scoresK2: MLXArray, scanLo: Int, scanHi: Int, topK: Int) -> MLXArray {
        let (hQ, qLen, kvLen, host) = (scoresK2.dim(0), scoresK2.dim(1), scoresK2.dim(2), scoresK2.asArray(Float.self))
        var mask = [Bool](repeating: false, count: hQ * qLen * kvLen)
        for h in 0 ..< hQ {
            for t in 0 ..< qLen {
                let rowBase = (h * qLen + t) * kvLen
                for j in 0 ..< scanLo { mask[rowBase + j] = true }
                for j in scanHi ..< kvLen { mask[rowBase + j] = true }
                for j in (scanLo ..< scanHi).sorted(by: { host[rowBase + $0] > host[rowBase + $1] }).prefix(topK) { mask[rowBase + j] = true }
            }
        }
        return MLXArray(mask, [hQ, qLen, kvLen])
    }

    private static func cpuAttendWithLRU(_ request: K2V1LRUAttentionRequest) -> MLXArray {
        let (kvLen, headDim, qLen, hKV) = (request.options.kvLength, request.queries.dim(3), request.queries.dim(2), request.compressed.k2Codes.dim(1))
        var fullK = dequantizeK2(request.compressed, headDim: headDim)[0..., 0..., 0 ..< kvLen, 0...].asArray(Float.self)
        var fullV = dequantizeV1(request.compressed, headDim: headDim)[0..., 0..., 0 ..< kvLen, 0...].asArray(Float.self)
        let lruK = cpuQ8Dequantize(K2V1Q8Tensor(codes: request.lru.kCodes, scales: request.lru.kScales), dtype: .float32).asArray(Float.self)
        let lruV = cpuQ8Dequantize(K2V1Q8Tensor(codes: request.lru.vCodes, scales: request.lru.vScales), dtype: .float32).asArray(Float.self)
        let posToLRU = request.lru.posToLRU.asArray(Int32.self)
        for h in 0 ..< hKV {
            for j in 0 ..< min(kvLen, posToLRU.count) where posToLRU[j] >= 0 {
                let (srcOff, dstOff) = ((h * request.lru.capacity + Int(posToLRU[j])) * headDim, (h * kvLen + j) * headDim)
                fullK.replaceSubrange(dstOff ..< (dstOff + headDim), with: lruK[srcOff ..< (srcOff + headDim)])
                fullV.replaceSubrange(dstOff ..< (dstOff + headDim), with: lruV[srcOff ..< (srcOff + headDim)])
            }
        }
        let maskMode: MLXFast.ScaledDotProductAttentionMaskMode = (request.options.causal && qLen > 1)
            ? .array(createCausalMask(n: qLen, offset: max(0, kvLen - qLen), windowSize: nil)) : .none
        return MLXFast.scaledDotProductAttention(
            queries: request.queries, keys: MLXArray(fullK, [1, hKV, kvLen, headDim]).asType(request.queries.dtype),
            values: MLXArray(fullV, [1, hKV, kvLen, headDim]).asType(request.queries.dtype), scale: request.options.scale, mask: maskMode
        )
    }

    private static func cpuK2LookaheadScores(queries: MLXArray, compressed: K2V1CompressedTensor, options: K2V1AttentionOptions) -> MLXArray {
        let (headDim, hQ, hKV) = (queries.dim(3), queries.dim(1), compressed.k2Codes.dim(1))
        let qLast = queries[0..., 0..., (queries.dim(2) - 1) ..< queries.dim(2), 0...].asType(.float32).reshaped(1, hKV, hQ / hKV, 1, headDim)
        let k2 = dequantizeK2(compressed, headDim: headDim)[0..., 0..., 0 ..< options.kvLength, 0...]
        return (matmul(qLast, k2.expandedDimensions(axis: 2).swappedAxes(-1, -2)) * options.scale).reshaped(hQ, options.kvLength)
    }
}

private let k2v1KernelHeader = "#include <metal_math>\n" + BasaltMetalSubstrate.combinedHeader + """
#define K2V1_LOG2E 1.4426950408889634f
constant uint K2V1_RHT32_MASKS[4] = {0x3C620098u, 0xDAF192B1u, 0xF8CAA079u, 0x447A5DC5u};
constant float K2V1_LM2_LUT[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
constant float K2V1_LM2_MID[3] = {-0.9815988f, 0.0f, 0.9815988f};
template <typename P> inline uint k2v1_load_u32(P ptr, uint idx) { return uint(ptr[idx]); }
template <typename P> inline float k2v1_load_f32(P ptr, uint idx) { return float(ptr[idx]); }
inline uint k2v1_valid_end(uint kvLen, uint qLen, uint t, uint causal) {
    if (!causal) { return kvLen; }
    return (kvLen + t + 1u > qLen) ? min(kvLen, kvLen + t + 1u - qLen) : 0u;
}
inline float k2v1_rht32_sign(uint b, uint lane) { return (((K2V1_RHT32_MASKS[b & 3u] ^ (b * 0x9E3779B9u)) >> lane) & 1u) ? -1.0f : 1.0f; }
inline float k2v1_rht32_fwd(float v, uint b, uint lane) { return basalt_wht32_simd(v * k2v1_rht32_sign(b, lane), int(lane)); }
inline float k2v1_rht32_inv(float v, uint b, uint lane) { return basalt_wht32_simd(v, int(lane)) * k2v1_rht32_sign(b, lane); }
inline uint k2v1_quant_b2(float v) { return uint(v >= K2V1_LM2_MID[0]) + uint(v >= K2V1_LM2_MID[1]) + uint(v >= K2V1_LM2_MID[2]); }
inline uint k2v1_quant_b1(float v) { return uint(v >= 0.0f); }
template <uint BLOCKS, typename PK, typename PS>
inline float k2v1_k2_dot(thread const float q_rot[BLOCKS], PK k2_codes, PS k2_scales, ulong k_tok, uint lane) {
    float dot_p = 0.0f;
    for (uint b = 0u; b < BLOCKS; ++b) {
        const uint kw = k2_codes[k_tok * ulong(BLOCKS * 2u) + ulong(b * 2u) + ulong(lane >> 4)];
        dot_p = fma(q_rot[b], K2V1_LM2_LUT[(kw >> ((lane & 15u) * 2u)) & 3u], dot_p);
    }
    return simd_sum(dot_p) * float(k2_scales[k_tok]);
}
template <uint BLOCKS, typename PV, typename PS>
inline void k2v1_v1_accum(thread float v_acc[BLOCKS], PV v1_codes, PS v1_scales, ulong v_tok, float score, thread float& m, thread float& l, uint lane) {
    const float m_new = max(m, score), alpha = (l > 0.0f) ? exp2(clamp(m - m_new, -80.0f, 0.0f)) : 0.0f, pw = exp2(clamp(score - m_new, -80.0f, 0.0f));
    l = l * alpha + pw; m = m_new;
    const float vsc = float(v1_scales[v_tok]);
    for (uint b = 0u; b < BLOCKS; ++b) {
        const uint vw = v1_codes[v_tok * ulong(BLOCKS) + ulong(b)];
        v_acc[b] = fma(v_acc[b], alpha, pw * (((vw >> lane) & 1u) ? vsc : -vsc));
    }
}
template <uint BLOCKS, typename PK, typename PKS, typename PV, typename PVS>
inline void k2v1_q8_step(thread const float qv[BLOCKS], thread float ae[BLOCKS], PK q8_k, PKS q8_ks, PV q8_v, PVS q8_vs, ulong tok_base, thread float& me, thread float& le, uint lane) {
    const ulong head_dim = ulong(BLOCKS) * 32ul;
    float dot_p = 0.0f;
    for (uint b = 0u; b < BLOCKS; ++b) { dot_p = fma(qv[b], float(q8_k[tok_base * head_dim + ulong(b) * 32ul + ulong(lane)]) * float(q8_ks[tok_base * ulong(BLOCKS) + ulong(b)]), dot_p); }
    const float score = simd_sum(dot_p), m_new = max(me, score), al = (le > 0.0f) ? exp2(clamp(me - m_new, -80.0f, 0.0f)) : 0.0f, pw = exp2(clamp(score - m_new, -80.0f, 0.0f));
    le = le * al + pw; me = m_new;
    for (uint b = 0u; b < BLOCKS; ++b) { ae[b] = fma(ae[b], al, pw * float(q8_v[tok_base * head_dim + ulong(b) * 32ul + ulong(lane)]) * float(q8_vs[tok_base * ulong(BLOCKS) + ulong(b)])); }
}
template <uint BLOCKS, typename PM, typename PL, typename PO>
inline void k2v1_merge_splits(PM part_m, PL part_l, PO part_o, uint nSplits, uint qLen, uint hQ, uint t, uint h, thread float& mt_all, thread float& lt_all, thread float at_rot[BLOCKS], uint lane) {
    const ulong head_dim = ulong(BLOCKS) * 32ul;
    mt_all = -INFINITY; lt_all = 0.0f;
    for (uint b = 0u; b < BLOCKS; ++b) { at_rot[b] = 0.0f; }
    for (uint sp = 0u; sp < nSplits; ++sp) {
        const ulong idx = (ulong(sp) * ulong(qLen) + ulong(t)) * ulong(hQ) + ulong(h);
        const float ms = part_m[idx], ls = part_l[idx];
        if (ls > 0.0f && isfinite(ms)) {
            const float m_new = max(mt_all, ms), al = (lt_all > 0.0f) ? exp2(clamp(mt_all - m_new, -80.0f, 0.0f)) : 0.0f, be = exp2(clamp(ms - m_new, -80.0f, 0.0f));
            lt_all = lt_all * al + ls * be; mt_all = m_new;
            for (uint b = 0u; b < BLOCKS; ++b) { at_rot[b] = fma(at_rot[b], al, part_o[idx * head_dim + ulong(b) * 32ul + ulong(lane)] * be); }
        }
    }
}
template <uint BLOCKS, typename T, typename POut>
inline void k2v1_finalize_out(POut out, ulong q_base, float mt_all, float lt_all, thread const float at_rot[BLOCKS], float me, float le, thread const float ae[BLOCKS], uint lane) {
    float m_all = -INFINITY;
    if (lt_all > 0.0f && isfinite(mt_all)) { m_all = max(m_all, mt_all); }
    if (le > 0.0f && isfinite(me)) { m_all = max(m_all, me); }
    const float sc_t = (lt_all > 0.0f && isfinite(mt_all)) ? exp2(clamp(mt_all - m_all, -80.0f, 0.0f)) : 0.0f;
    const float sc_e = (le > 0.0f && isfinite(me)) ? exp2(clamp(me - m_all, -80.0f, 0.0f)) : 0.0f;
    const float l_all = lt_all * sc_t + le * sc_e;
    for (uint b = 0u; b < BLOCKS; ++b) {
        const float combined = ((lt_all > 0.0f) ? k2v1_rht32_inv(at_rot[b], b, lane) : 0.0f) * sc_t + ae[b] * sc_e;
        out[q_base + ulong(b) * 32ul + ulong(lane)] = static_cast<T>((l_all > 0.0f) ? (combined / l_all) : 0.0f);
    }
}
"""

private let q8QuantizeSource = """
    const uint block = threadgroup_position_in_grid.z * 65535u + threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
    if (block >= k2v1_load_u32(meta, 0u)) { return; }
    const ulong idx = ulong(block) * 32ul + ulong(lane);
    const float v = float(x[idx]); float am = fabs(v);
    for (ushort off = 1u; off <= 16u; off <<= 1u) { am = max(am, simd_shuffle_xor(am, off)); }
    const half sc_h = half(clamp(am / 127.0f, 1e-6f, 65504.0f));
    q_out[idx] = int8_t(clamp(int(metal::rint(v / float(sc_h))), -127, 127));
    if (lane == 0u) { sc_out[block] = sc_h; }
    """

private let q8DequantizeSource = """
    const uint block = threadgroup_position_in_grid.z * 65535u + threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
    if (block >= k2v1_load_u32(meta, 0u)) { return; }
    const ulong idx = ulong(block) * 32ul + ulong(lane);
    out[idx] = static_cast<T>(float(q_in[idx]) * float(sc_in[block]));
    """

private let k2v1QuantizeSource = """
    const uint head_idx = threadgroup_position_in_grid.z * 65535u + threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
    if (head_idx >= k2v1_load_u32(meta, 0u)) { return; }
    const ulong base = ulong(head_idx) * ulong(BLOCKS) * 32ul;
    float k_rot[BLOCKS], v_rot[BLOCKS], k_sq = 0.0f, v_abs = 0.0f;
    for (uint b = 0u; b < uint(BLOCKS); ++b) {
        const ulong idx = base + ulong(b) * 32ul + ulong(lane);
        k_rot[b] = k2v1_rht32_fwd(float(k_in[idx]), b, lane); v_rot[b] = k2v1_rht32_fwd(float(v_in[idx]), b, lane);
        k_sq = fma(k_rot[b], k_rot[b], k_sq); v_abs += fabs(v_rot[b]);
    }
    const float d_f = float(BLOCKS * 32);
    const half ksc_h = half(clamp(metal::precise::sqrt(simd_sum(k_sq) / d_f), 1e-6f, 65504.0f)), vsc_h = half(clamp(simd_sum(v_abs) / d_f, 1e-6f, 65504.0f));
    if (lane == 0u) { k2_sc[head_idx] = ksc_h; v1_sc[head_idx] = vsc_h; }
    for (uint b = 0u; b < uint(BLOCKS); ++b) {
        uint kp = k2v1_quant_b2(k_rot[b] / float(ksc_h)) << ((lane & 15u) * 2u);
        for (ushort off = 1u; off <= 8u; off <<= 1u) { kp |= simd_shuffle_xor(kp, off); }
        if ((lane & 15u) == 0u) { k2_out[ulong(head_idx) * ulong(BLOCKS * 2) + ulong(b * 2u) + ulong(lane >> 4)] = kp; }
        uint vp = k2v1_quant_b1(v_rot[b] / float(vsc_h)) << lane;
        for (ushort off = 1u; off <= 16u; off <<= 1u) { vp |= simd_shuffle_xor(vp, off); }
        if (lane == 0u) { v1_out[ulong(head_idx) * ulong(BLOCKS) + ulong(b)] = vp; }
    }
    """

private let k2v1ScanTopKSource = """
    const uint tg_y = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
    const uint hQ = k2v1_load_u32(meta, 0u), hKV = k2v1_load_u32(meta, 1u), qLen = k2v1_load_u32(meta, 2u), kvLen = k2v1_load_u32(meta, 3u), kvCap = k2v1_load_u32(meta, 4u);
    const uint scanLo = k2v1_load_u32(meta, 5u), scanHi = k2v1_load_u32(meta, 6u), nSplits = k2v1_load_u32(meta, 7u), kBuf = k2v1_load_u32(meta, 8u), causal = k2v1_load_u32(meta, 9u);
    const float attnScale = k2v1_load_f32(params, 0u) * K2V1_LOG2E;
    const uint sp = tg_y % nSplits, qh = tg_y / nSplits, h = qh % hQ, t = qh / hQ;
    if (t >= qLen) { return; }
    const uint kvh = h / (hQ / hKV), headDim = uint(BLOCKS) * 32u, loopHi = min(scanHi, k2v1_valid_end(kvLen, qLen, t, causal));
    float q_rot[BLOCKS], v_acc[BLOCKS];
    const ulong q_base = (ulong(h) * ulong(qLen) + ulong(t)) * ulong(headDim);
    for (uint b = 0u; b < uint(BLOCKS); ++b) { q_rot[b] = k2v1_rht32_fwd(float(q[q_base + ulong(b) * 32ul + ulong(lane)]) * attnScale, b, lane); v_acc[b] = 0.0f; }
    uint slot_j = 0xFFFFFFFFu; float slot_sc = -INFINITY, m_loc = -INFINITY, l_loc = 0.0f;
    for (uint j = scanLo + sp; j < loopHi; j += nSplits) {
        const float score = k2v1_k2_dot<BLOCKS>(q_rot, k2_codes, k2_scales, ulong(kvh) * ulong(kvCap) + ulong(j), lane);
        float cand_sc = (lane < kBuf) ? slot_sc : INFINITY; uint cand_lane = lane;
        for (ushort off = 16u; off >= 1u; off >>= 1u) {
            const float o_sc = simd_shuffle_xor(cand_sc, off); const uint o_ln = simd_shuffle_xor(cand_lane, off);
            if (o_sc < cand_sc || (o_sc == cand_sc && o_ln < cand_lane)) { cand_sc = o_sc; cand_lane = o_ln; }
        }
        const uint ev_j = simd_shuffle(slot_j, ushort(cand_lane)); const float ev_s = simd_shuffle(slot_sc, ushort(cand_lane));
        const bool promote = (score > cand_sc);
        if (promote && lane == cand_lane) { slot_j = j; slot_sc = score; }
        const uint fold_j = promote ? ev_j : j; const float fold_s = promote ? ev_s : score;
        if (fold_j != 0xFFFFFFFFu && isfinite(fold_s)) { k2v1_v1_accum<BLOCKS>(v_acc, v1_codes, v1_scales, ulong(kvh) * ulong(kvCap) + ulong(fold_j), fold_s, m_loc, l_loc, lane); }
    }
    const ulong out_idx = (ulong(sp) * ulong(qLen) + ulong(t)) * ulong(hQ) + ulong(h);
    if (lane == 0u) { part_m[out_idx] = m_loc; part_l[out_idx] = l_loc; }
    for (uint b = 0u; b < uint(BLOCKS); ++b) { part_o[out_idx * ulong(headDim) + ulong(b) * 32ul + ulong(lane)] = v_acc[b]; }
    if (lane < kBuf) { hot_idx[out_idx * ulong(kBuf) + ulong(lane)] = slot_j; }
    """

private let k2v1RefineQ8Source = """
    const uint qh = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
    const uint hQ = k2v1_load_u32(meta, 0u), hKV = k2v1_load_u32(meta, 1u), qLen = k2v1_load_u32(meta, 2u), kvLen = k2v1_load_u32(meta, 3u), kvCap = k2v1_load_u32(meta, 4u);
    const uint scanLo = k2v1_load_u32(meta, 5u), scanHi = k2v1_load_u32(meta, 6u), nSplits = k2v1_load_u32(meta, 7u), kBuf = k2v1_load_u32(meta, 8u), causal = k2v1_load_u32(meta, 9u);
    const float attnScale = k2v1_load_f32(params, 0u) * K2V1_LOG2E;
    const uint h = qh % hQ, t = qh / hQ;
    if (t >= qLen) { return; }
    const uint kvh = h / (hQ / hKV), validEnd = k2v1_valid_end(kvLen, qLen, t, causal);
    float qv[BLOCKS], at_rot[BLOCKS], ae[BLOCKS];
    const ulong q_base = (ulong(h) * ulong(qLen) + ulong(t)) * ulong(BLOCKS) * 32ul;
    for (uint b = 0u; b < uint(BLOCKS); ++b) { qv[b] = float(q[q_base + ulong(b) * 32ul + ulong(lane)]) * attnScale; ae[b] = 0.0f; }
    float mt_all, lt_all, me = -INFINITY, le = 0.0f;
    k2v1_merge_splits<BLOCKS>(part_m, part_l, part_o, nSplits, qLen, hQ, t, h, mt_all, lt_all, at_rot, lane);
    for (uint j = 0u; j < min(scanLo, validEnd); ++j) { k2v1_q8_step<BLOCKS>(qv, ae, q8_k_codes, q8_k_scales, q8_v_codes, q8_v_scales, ulong(kvh) * ulong(kvCap) + ulong(j), me, le, lane); }
    for (uint sp = 0u; sp < nSplits; ++sp) {
        const ulong idx = (ulong(sp) * ulong(qLen) + ulong(t)) * ulong(hQ) + ulong(h);
        for (uint k = 0u; k < kBuf; ++k) {
            const uint j = hot_idx[idx * ulong(kBuf) + ulong(k)];
            if (j < validEnd) { k2v1_q8_step<BLOCKS>(qv, ae, q8_k_codes, q8_k_scales, q8_v_codes, q8_v_scales, ulong(kvh) * ulong(kvCap) + ulong(j), me, le, lane); }
        }
    }
    for (uint j = scanHi; j < validEnd; ++j) { k2v1_q8_step<BLOCKS>(qv, ae, q8_k_codes, q8_k_scales, q8_v_codes, q8_v_scales, ulong(kvh) * ulong(kvCap) + ulong(j), me, le, lane); }
    k2v1_finalize_out<BLOCKS, T>(out, q_base, mt_all, lt_all, at_rot, me, le, ae, lane);
    """

private let k2v1LRUTailScanSource = """
    const uint tg_y = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
    const uint hQ = k2v1_load_u32(meta, 0u), hKV = k2v1_load_u32(meta, 1u), qLen = k2v1_load_u32(meta, 2u), kvLen = k2v1_load_u32(meta, 3u), kvCap = k2v1_load_u32(meta, 4u), nSplits = k2v1_load_u32(meta, 5u), causal = k2v1_load_u32(meta, 6u), posToLRULen = k2v1_load_u32(meta, 7u);
    const float attnScale = k2v1_load_f32(params, 0u) * K2V1_LOG2E;
    const uint sp = tg_y % nSplits, qh = tg_y / nSplits, h = qh % hQ, t = qh / hQ;
    if (t >= qLen) { return; }
    const uint kvh = h / (hQ / hKV), headDim = uint(BLOCKS) * 32u, validEnd = k2v1_valid_end(kvLen, qLen, t, causal);
    float q_rot[BLOCKS], v_acc[BLOCKS];
    const ulong q_base = (ulong(h) * ulong(qLen) + ulong(t)) * ulong(headDim);
    for (uint b = 0u; b < uint(BLOCKS); ++b) { q_rot[b] = k2v1_rht32_fwd(float(q[q_base + ulong(b) * 32ul + ulong(lane)]) * attnScale, b, lane); v_acc[b] = 0.0f; }
    float m_loc = -INFINITY, l_loc = 0.0f;
    for (uint j = sp; j < validEnd; j += nSplits) {
        if (j < posToLRULen && pos_to_lru[j] >= 0) { continue; }
        const ulong k_tok = ulong(kvh) * ulong(kvCap) + ulong(j);
        k2v1_v1_accum<BLOCKS>(v_acc, v1_codes, v1_scales, k_tok, k2v1_k2_dot<BLOCKS>(q_rot, k2_codes, k2_scales, k_tok, lane), m_loc, l_loc, lane);
    }
    const ulong out_idx = (ulong(sp) * ulong(qLen) + ulong(t)) * ulong(hQ) + ulong(h);
    if (lane == 0u) { part_m[out_idx] = m_loc; part_l[out_idx] = l_loc; }
    for (uint b = 0u; b < uint(BLOCKS); ++b) { part_o[out_idx * ulong(headDim) + ulong(b) * 32ul + ulong(lane)] = v_acc[b]; }
    """

private let k2v1LRUMergeSource = """
    const uint qh = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
    const uint hQ = k2v1_load_u32(meta, 0u), hKV = k2v1_load_u32(meta, 1u), qLen = k2v1_load_u32(meta, 2u), kvLen = k2v1_load_u32(meta, 3u), nLRU = k2v1_load_u32(meta, 4u), lruCap = k2v1_load_u32(meta, 5u), nSplits = k2v1_load_u32(meta, 6u), causal = k2v1_load_u32(meta, 7u);
    const float attnScale = k2v1_load_f32(params, 0u) * K2V1_LOG2E;
    const uint h = qh % hQ, t = qh / hQ;
    if (t >= qLen) { return; }
    const uint kvh = h / (hQ / hKV), validEnd = k2v1_valid_end(kvLen, qLen, t, causal);
    float qv[BLOCKS], at_rot[BLOCKS], ae[BLOCKS];
    const ulong q_base = (ulong(h) * ulong(qLen) + ulong(t)) * ulong(BLOCKS) * 32ul;
    for (uint b = 0u; b < uint(BLOCKS); ++b) { qv[b] = float(q[q_base + ulong(b) * 32ul + ulong(lane)]) * attnScale; ae[b] = 0.0f; }
    float mt_all, lt_all, me = -INFINITY, le = 0.0f;
    k2v1_merge_splits<BLOCKS>(part_m, part_l, part_o, nSplits, qLen, hQ, t, h, mt_all, lt_all, at_rot, lane);
    for (uint s = 0u; s < nLRU; ++s) {
        const int pos = lru_pos[s];
        if (pos < 0 || uint(pos) >= validEnd) { continue; }
        k2v1_q8_step<BLOCKS>(qv, ae, lru_k_codes, lru_k_scales, lru_v_codes, lru_v_scales, ulong(kvh) * ulong(lruCap) + ulong(s), me, le, lane);
    }
    k2v1_finalize_out<BLOCKS, T>(out, q_base, mt_all, lt_all, at_rot, me, le, ae, lane);
    """

private let k2LookaheadScoreSource = """
    const uint j = threadgroup_position_in_grid.y, h = threadgroup_position_in_grid.z, lane = thread_index_in_simdgroup;
    const uint hQ = k2v1_load_u32(meta, 0u), hKV = k2v1_load_u32(meta, 1u), kvLen = k2v1_load_u32(meta, 2u), kvCap = k2v1_load_u32(meta, 3u);
    if (h >= hQ || j >= kvLen) { return; }
    float q_rot[BLOCKS];
    for (uint b = 0u; b < uint(BLOCKS); ++b) { q_rot[b] = k2v1_rht32_fwd(float(q[ulong(h) * ulong(BLOCKS) * 32ul + ulong(b) * 32ul + ulong(lane)]), b, lane); }
    const float score = k2v1_k2_dot<BLOCKS>(q_rot, k2_codes, k2_scales, ulong(h / (hQ / hKV)) * ulong(kvCap) + ulong(j), lane) * k2v1_load_f32(params, 0u);
    if (lane == 0u) { out_scores[ulong(h) * ulong(kvLen) + ulong(j)] = score; }
    """

private let q8QuantizeKernel = MLXFast.metalKernel(name: "basalt_k2v1_q8_quantize", inputNames: ["x", "meta"], outputNames: ["q_out", "sc_out"], source: q8QuantizeSource, header: k2v1KernelHeader)
private let q8DequantizeKernel = MLXFast.metalKernel(name: "basalt_k2v1_q8_dequantize", inputNames: ["q_in", "sc_in", "meta"], outputNames: ["out"], source: q8DequantizeSource, header: k2v1KernelHeader)
private let k2v1QuantizeKernel = MLXFast.metalKernel(name: "basalt_k2v1_rht32_quantize", inputNames: ["k_in", "v_in", "meta"], outputNames: ["k2_out", "k2_sc", "v1_out", "v1_sc"], source: k2v1QuantizeSource, header: k2v1KernelHeader)
private let k2v1ScanTopKKernel = MLXFast.metalKernel(name: "basalt_k2v1_scan_topk", inputNames: ["q", "k2_codes", "k2_scales", "v1_codes", "v1_scales", "meta", "params"], outputNames: ["part_m", "part_l", "part_o", "hot_idx"], source: k2v1ScanTopKSource, header: k2v1KernelHeader)
private let k2v1RefineQ8Kernel = MLXFast.metalKernel(name: "basalt_k2v1_refine_q8", inputNames: ["q", "q8_k_codes", "q8_k_scales", "q8_v_codes", "q8_v_scales", "part_m", "part_l", "part_o", "hot_idx", "meta", "params"], outputNames: ["out"], source: k2v1RefineQ8Source, header: k2v1KernelHeader)
private let k2v1LRUTailScanKernel = MLXFast.metalKernel(name: "basalt_k2v1_lru_tail_scan", inputNames: ["q", "k2_codes", "k2_scales", "v1_codes", "v1_scales", "pos_to_lru", "meta", "params"], outputNames: ["part_m", "part_l", "part_o"], source: k2v1LRUTailScanSource, header: k2v1KernelHeader)
private let k2v1LRUMergeKernel = MLXFast.metalKernel(name: "basalt_k2v1_lru_exact_merge", inputNames: ["q", "lru_k_codes", "lru_k_scales", "lru_v_codes", "lru_v_scales", "lru_pos", "part_m", "part_l", "part_o", "meta", "params"], outputNames: ["out"], source: k2v1LRUMergeSource, header: k2v1KernelHeader)
private let k2LookaheadScoreKernel = MLXFast.metalKernel(name: "basalt_k2v1_lookahead_score", inputNames: ["q", "k2_codes", "k2_scales", "meta", "params"], outputNames: ["out_scores"], source: k2LookaheadScoreSource, header: k2v1KernelHeader)
