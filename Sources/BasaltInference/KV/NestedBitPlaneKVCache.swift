import BasaltCore
import Foundation
import MLX
import MLXLMCommon

public enum NestedBitWidth: Int, Sendable, Codable, CaseIterable, Equatable, Comparable {
    case bit2 = 2
    case bit3 = 3
    case bit4 = 4

    public static func < (lhs: Self, rhs: Self) -> Bool { lhs.rawValue < rhs.rawValue }

    public var bitsPerValue: Double {
        switch self {
        case .bit2: 2.125
        case .bit3: 3.125
        case .bit4: 4.125
        }
    }
}

public struct NestedBitPlaneQuantized {
    public let base: MLXArray
    public let scales: MLXArray
    public var p2: MLXArray?
    public var p3: MLXArray?

    public init(base: MLXArray, scales: MLXArray, p2: MLXArray?, p3: MLXArray?) {
        precondition(p2 != nil || p3 == nil, "p3 bit-plane requires p2 bit-plane")
        self.base = base; self.scales = scales; self.p2 = p2; self.p3 = p3
    }

    public var activeBits: NestedBitWidth {
        if p2 != nil && p3 != nil { return .bit4 }
        if p2 != nil { return .bit3 }
        return .bit2
    }

    public var bitsPerValue: Double { activeBits.bitsPerValue }
    public mutating func dropTo3Bit() { p3 = nil }
    public mutating func dropTo2Bit() { p3 = nil; p2 = nil }
}

public struct NestedPagedPool {
    public var base, scales: MLXArray
    public var p2, p3: MLXArray?
    public init(base: MLXArray, scales: MLXArray, p2: MLXArray? = nil, p3: MLXArray? = nil) {
        self.base = base; self.scales = scales; self.p2 = p2; self.p3 = p3
    }
}

public struct NestedPagedLayout {
    public var blockTable, blockP2, blockP3, seqLens, qPos0: MLXArray
    public var activeBlockMask: MLXArray?
    public init(blockTable: MLXArray, blockP2: MLXArray, blockP3: MLXArray, seqLens: MLXArray, qPos0: MLXArray, activeBlockMask: MLXArray? = nil) {
        self.blockTable = blockTable; self.blockP2 = blockP2; self.blockP3 = blockP3
        self.seqLens = seqLens; self.qPos0 = qPos0; self.activeBlockMask = activeBlockMask
    }
}

public struct NestedAttentionOptions: Sendable {
    public var scale: Float
    public var causal: Bool
    public var windowSize: Int
    public var maxBits: NestedBitWidth
    public init(scale: Float, causal: Bool = true, windowSize: Int = 0, maxBits: NestedBitWidth = .bit4) {
        self.scale = scale; self.causal = causal; self.windowSize = windowSize; self.maxBits = maxBits
    }
}

public struct NestedPagedAttentionRequest {
    public var queries: MLXArray
    public var pool: NestedPagedPool
    public var layout: NestedPagedLayout
    public var options: NestedAttentionOptions
    public init(queries: MLXArray, pool: NestedPagedPool, layout: NestedPagedLayout, options: NestedAttentionOptions) {
        self.queries = queries; self.pool = pool; self.layout = layout; self.options = options
    }
}

public struct NestedCoarseScoreRequest {
    public var queries, blockTable, seqLens, qPos0: MLXArray
    public var pool: NestedPagedPool
    public var options: NestedAttentionOptions
    public init(queries: MLXArray, pool: NestedPagedPool, blockTable: MLXArray, seqLens: MLXArray, qPos0: MLXArray, options: NestedAttentionOptions) {
        self.queries = queries; self.pool = pool; self.blockTable = blockTable
        self.seqLens = seqLens; self.qPos0 = qPos0; self.options = options
    }
}

public enum NestedBitPlaneMetalKernels {
    public static let blockTokens = 64
    public static let headDim = 128
    public static let companderAlpha: Float = 0.4
    public static let supportedDTypes: Set<DType> = [.bfloat16, .float16, .float32]
    public static let rht128Masks: [UInt32] = [0xc8c7c6f6, 0x22a48a8b, 0x2e85fe47, 0x41b92d24]

    public static let nested4Bounds: [Float] = [
        -2.4256576, -1.8188621, -1.4027019, -1.0664619, -0.7728234, -0.5038131, -0.2487300, 0.0,
        0.2487300, 0.5038131, 0.7728234, 1.0664619, 1.4027019, 1.8188621, 2.4256576,
    ]
    public static let nested4LUT: [Float] = [
        -2.7551373, -2.0596104, -1.5878378, -1.2230271, -0.9130617, -0.6344800, -0.3742360, -0.1237252,
        0.1237252, 0.3742360, 0.6344800, 0.9130617, 1.2230271, 1.5878378, 2.0596104, 2.7551373,
    ]
    public static let nested3LUT: [Float] = [
        -2.2137920, -1.3771117, -0.7647075, -0.2466245, 0.2466245, 0.7647075, 1.3771117, 2.2137920,
    ]
    public static let nested2LUT: [Float] = [-1.5786192, -0.4848241, 0.4848241, 1.5786192]

    public static let rht128Signs: [Float] = (0 ..< 128).map { i in
        var h = UInt32(i) ^ 0xA5A5A5A5
        h = (h ^ (h >> 16)) &* 0x85EBCA6B
        h = (h ^ (h >> 13)) &* 0xC2B2AE35
        return ((h >> 31) & 1) != 0 ? -1.0 : 1.0
    }

    public static func rht128Rows(_ x: MLXArray) -> MLXArray {
        precondition(x.dim(-1) == headDim)
        guard x.size / headDim > 0 else { return x }
        guard Device.defaultDevice() == .gpu, supportedDTypes.contains(x.dtype) else { return cpuRHT128(x) }
        return gpuRHT128(x)
    }

    public static func quantize(_ x: MLXArray) -> NestedBitPlaneQuantized {
        precondition(x.dim(-1) == headDim)
        let (prefix, nRows) = (Array(x.shape.dropLast()), x.size / headDim)
        guard nRows > 0 else {
            return NestedBitPlaneQuantized(
                base: MLXArray.zeros(prefix + [2, 4], dtype: .uint32), scales: MLXArray.zeros(prefix, dtype: .float16),
                p2: MLXArray.zeros(prefix + [4], dtype: .uint32), p3: MLXArray.zeros(prefix + [4], dtype: .uint32)
            )
        }
        guard Device.defaultDevice() == .gpu, supportedDTypes.contains(x.dtype) else { return cpuQuantize(x) }
        return gpuQuantize(x, prefix: prefix, nRows: nRows)
    }

    public static func dequantize(_ q: NestedBitPlaneQuantized, dtype: DType = .float32) -> MLXArray {
        precondition(q.base.ndim >= 2 && q.base.shape.suffix(2) == [2, 4])
        let (prefix, nRows) = (Array(q.base.shape.dropLast(2)), q.scales.size)
        guard nRows > 0 else { return MLXArray.zeros(prefix + [headDim], dtype: dtype) }
        guard Device.defaultDevice() == .gpu, supportedDTypes.contains(dtype) else { return cpuDequantize(q, dtype: dtype) }
        return gpuDequantize(q, prefix: prefix, nRows: nRows, dtype: dtype)
    }

    public static func pagedNestedSDPA(_ request: NestedPagedAttentionRequest) -> MLXArray {
        let (b, hQ, seqT, d) = (request.queries.dim(0), request.queries.dim(1), request.queries.dim(2), request.queries.dim(3))
        let (hKV, maxBlocks) = (request.pool.base.dim(3), request.layout.blockTable.dim(1))
        guard b > 0, seqT > 0, d == headDim, hKV > 0, hQ.isMultiple(of: hKV), maxBlocks > 0, request.pool.base.dim(0) > 0 else {
            return MLXArray.zeros(request.queries.shape, dtype: request.queries.dtype)
        }
        guard Device.defaultDevice() == .gpu, supportedDTypes.contains(request.queries.dtype) else { return cpuPagedNestedSDPA(request) }
        return gpuPagedNestedSDPA(request)
    }

    public static func coarseScoreColdBlocks(_ request: NestedCoarseScoreRequest, reduceQ: Bool = false) -> MLXArray {
        let (b, hQ, seqT, d) = (request.queries.dim(0), request.queries.dim(1), request.queries.dim(2), request.queries.dim(3))
        let (hKV, maxBlocks) = (request.pool.base.dim(3), request.blockTable.dim(1))
        let outShape = reduceQ ? [b, hKV, maxBlocks] : [b, seqT, hKV, maxBlocks]
        guard b > 0, seqT > 0, d == headDim, hKV > 0, hQ.isMultiple(of: hKV), maxBlocks > 0, request.pool.base.dim(0) > 0 else {
            return MLXArray.zeros(outShape, dtype: .float32)
        }
        guard Device.defaultDevice() == .gpu, supportedDTypes.contains(request.queries.dtype) else { return cpuCoarseScoreColdBlocks(request, reduceQ: reduceQ) }
        if reduceQ && seqT <= 4 { return coarseScoreColdBlocks(request, reduceQ: false).max(axis: 1) }
        return gpuCoarseScore(request, reduceQ: reduceQ)
    }
}

extension NestedBitPlaneMetalKernels {
    private static func rht128RowHost(_ row: ArraySlice<Float>) -> [Float] {
        let ones = [Float](repeating: 1.0, count: headDim)
        let transformed = BasaltMetalSubstrate.cpuHadamardBlock(zip(row, rht128Signs).map(*), scale: ones, blockSize: headDim)
        return zip(transformed, rht128Signs).map(*)
    }

    private static func cpuRHT128(_ x: MLXArray) -> MLXArray {
        let host = x.asType(.float32).asArray(Float.self)
        var out = [Float](repeating: 0, count: host.count)
        for r in 0 ..< (host.count / headDim) {
            let start = r * headDim
            out.replaceSubrange(start ..< (start + headDim), with: rht128RowHost(host[start ..< (start + headDim)]))
        }
        return MLXArray(out, x.shape).asType(x.dtype)
    }

    private static func nested4CodeHost(_ z: Float) -> UInt32 {
        var q: UInt32 = (z >= nested4Bounds[7]) ? 8 : 0
        if z >= nested4Bounds[Int(q) + 3] { q |= 4 }
        if z >= nested4Bounds[Int(q) + 1] { q |= 2 }
        if z >= nested4Bounds[Int(q)] { q |= 1 }
        return q
    }

    private static func cpuQuantize(_ x: MLXArray) -> NestedBitPlaneQuantized {
        let (prefix, host) = (Array(x.shape.dropLast()), x.asType(.float32).asArray(Float.self))
        let nRows = host.count / headDim
        var base = [UInt32](repeating: 0, count: nRows * 8), scales = [Float16](repeating: 1, count: nRows)
        var p2 = [UInt32](repeating: 0, count: nRows * 4), p3 = [UInt32](repeating: 0, count: nRows * 4)
        for r in 0 ..< nRows {
            let hv = rht128RowHost(host[(r * headDim) ..< ((r + 1) * headDim)])
            let scH = Float16(min(max((hv.reduce(0) { $0 + $1 * $1 } / Float(headDim)).squareRoot(), 1e-6), 65504.0))
            scales[r] = scH
            let scF = Float(scH)
            for i in 0 ..< headDim {
                let (q, c, lane) = (nested4CodeHost(hv[i] / scF), i & 3, UInt32(i >> 2))
                base[r * 8 + c] |= ((q >> 3) & 1) << lane
                base[r * 8 + 4 + c] |= ((q >> 2) & 1) << lane
                p2[r * 4 + c] |= ((q >> 1) & 1) << lane
                p3[r * 4 + c] |= (q & 1) << lane
            }
        }
        return NestedBitPlaneQuantized(base: MLXArray(base, prefix + [2, 4]), scales: MLXArray(scales, prefix), p2: MLXArray(p2, prefix + [4]), p3: MLXArray(p3, prefix + [4]))
    }

    private static func cpuDequantize(_ q: NestedBitPlaneQuantized, dtype: DType) -> MLXArray {
        let (prefix, nRows) = (Array(q.base.shape.dropLast(2)), q.scales.size)
        let (baseArr, scArr) = (q.base.asType(.uint32).asArray(UInt32.self), q.scales.asType(.float32).asArray(Float.self))
        let (p2Arr, p3Arr) = (q.p2?.asType(.uint32).asArray(UInt32.self), q.p3?.asType(.uint32).asArray(UInt32.self))
        let lut: [Float] = switch q.activeBits {
        case .bit4: nested4LUT
        case .bit3: nested3LUT
        case .bit2: nested2LUT
        }
        var out = [Float](repeating: 0, count: nRows * headDim)
        for r in 0 ..< nRows {
            var hv = [Float](repeating: 0, count: headDim)
            for i in 0 ..< headDim {
                let (c, lane) = (i & 3, UInt32(i >> 2))
                var idx = (Int((baseArr[r * 8 + c] >> lane) & 1) << 1) | Int((baseArr[r * 8 + 4 + c] >> lane) & 1)
                if let p2Arr { idx = (idx << 1) | Int((p2Arr[r * 4 + c] >> lane) & 1) }
                if let p3Arr { idx = (idx << 1) | Int((p3Arr[r * 4 + c] >> lane) & 1) }
                hv[i] = lut[idx] * scArr[r]
            }
            out.replaceSubrange((r * headDim) ..< ((r + 1) * headDim), with: rht128RowHost(hv[0 ..< headDim]))
        }
        return MLXArray(out, prefix + [headDim]).asType(dtype)
    }
}

extension NestedBitPlaneMetalKernels {
    private static func dequantizePoolForCPU(_ request: NestedPagedAttentionRequest) -> [Float] {
        let (numBlocks, pool) = (request.pool.base.dim(0), request.pool)
        let (p2Ids, p3Ids) = (request.layout.blockP2.asType(.int32).asArray(Int32.self), request.layout.blockP3.asType(.int32).asArray(Int32.self))
        let k2 = cpuDequantize(NestedBitPlaneQuantized(base: pool.base, scales: pool.scales, p2: nil, p3: nil), dtype: .float32).asArray(Float.self)
        let k3 = request.options.maxBits >= .bit3 ? pool.p2.map {
            cpuDequantize(NestedBitPlaneQuantized(base: pool.base, scales: pool.scales, p2: $0, p3: nil), dtype: .float32).asArray(Float.self)
        } : nil
        let k4 = (request.options.maxBits == .bit4 && pool.p2 != nil && pool.p3 != nil) ? cpuDequantize(
            NestedBitPlaneQuantized(base: pool.base, scales: pool.scales, p2: pool.p2, p3: pool.p3), dtype: .float32
        ).asArray(Float.self) : nil
        let stride = k2.count / max(1, numBlocks)
        var out = k2
        for blk in 0 ..< numBlocks {
            let (lo, hi) = (blk * stride, (blk + 1) * stride)
            if let k4, p3Ids[blk] >= 0, p2Ids[blk] >= 0 { out.replaceSubrange(lo ..< hi, with: k4[lo ..< hi]) }
            else if let k3, p2Ids[blk] >= 0 { out.replaceSubrange(lo ..< hi, with: k3[lo ..< hi]) }
        }
        return out
    }

    private static func cpuPagedNestedSDPA(_ request: NestedPagedAttentionRequest) -> MLXArray {
        let (bCount, hQ, seqT) = (request.queries.dim(0), request.queries.dim(1), request.queries.dim(2))
        let (hKV, maxBlocks) = (request.pool.base.dim(3), request.layout.blockTable.dim(1))
        let (qHost, kvHost) = (request.queries.asType(.float32).asArray(Float.self), dequantizePoolForCPU(request))
        let (bt, maskArr) = (request.layout.blockTable.asType(.uint32).asArray(UInt32.self), request.layout.activeBlockMask?.asType(.uint32).asArray(UInt32.self))
        let (seqLens, qPos0, gqa) = (request.layout.seqLens.asType(.uint32).asArray(UInt32.self), request.layout.qPos0.asType(.uint32).asArray(UInt32.self), hQ / hKV)
        var out = [Float](repeating: 0, count: qHost.count)
        for b in 0 ..< bCount {
            let kvLen = Int(seqLens[b])
            for lt in 0 ..< seqT {
                let qp = Int(qPos0[b]) + lt
                let jHi = request.options.causal ? min(kvLen, qp + 1) : kvLen
                let jLo = request.options.windowSize > 0 ? max(0, qp + 1 - request.options.windowSize) : 0
                for h in 0 ..< hQ {
                    let (kvh, qOff) = (h / gqa, ((b * hQ + h) * seqT + lt) * headDim)
                    var scores = [(j: Int, s: Float)]()
                    for j in jLo ..< jHi {
                        let btIdx = b * maxBlocks + (j >> 6)
                        if let maskArr, maskArr[btIdx] == 0 { continue }
                        let kOff = ((Int(bt[btIdx]) * blockTokens + (j & 63)) * 2 * hKV + kvh) * headDim
                        var dot: Float = 0
                        for d in 0 ..< headDim { dot += qHost[qOff + d] * kvHost[kOff + d] }
                        scores.append((j, dot * request.options.scale))
                    }
                    guard let mMax = scores.map(\.s).max() else { continue }
                    let exps = scores.map { exp($0.s - mMax) }
                    let lSum = exps.reduce(0, +)
                    guard lSum > 0 else { continue }
                    for (idx, item) in scores.enumerated() {
                        let w = exps[idx] / lSum
                        let vOff = ((Int(bt[b * maxBlocks + (item.j >> 6)]) * blockTokens + (item.j & 63)) * 2 * hKV + (hKV + kvh)) * headDim
                        for d in 0 ..< headDim { out[qOff + d] += w * kvHost[vOff + d] }
                    }
                }
            }
        }
        return MLXArray(out, request.queries.shape).asType(request.queries.dtype)
    }

    private static func cpuCoarseScoreColdBlocks(_ request: NestedCoarseScoreRequest, reduceQ: Bool) -> MLXArray {
        let (bCount, hQ, seqT) = (request.queries.dim(0), request.queries.dim(1), request.queries.dim(2))
        let (hKV, maxBlocks) = (request.pool.base.dim(3), request.blockTable.dim(1))
        let qHost = request.queries.asType(.float32).asArray(Float.self)
        let k2Host = cpuDequantize(NestedBitPlaneQuantized(base: request.pool.base, scales: request.pool.scales, p2: nil, p3: nil), dtype: .float32).asArray(Float.self)
        let (bt, seqLens, qPos0) = (request.blockTable.asType(.uint32).asArray(UInt32.self), request.seqLens.asType(.uint32).asArray(UInt32.self), request.qPos0.asType(.uint32).asArray(UInt32.self))
        let gqa = hQ / hKV
        var perQ = [Float](repeating: -1e30, count: bCount * seqT * hKV * maxBlocks)
        for b in 0 ..< bCount {
            let kvLen = Int(seqLens[b])
            for lt in 0 ..< seqT {
                let qp = Int(qPos0[b]) + lt
                let jHi = request.options.causal ? min(kvLen, qp + 1) : kvLen
                let jLo = request.options.windowSize > 0 ? max(0, qp + 1 - request.options.windowSize) : 0
                for kvh in 0 ..< hKV {
                    for blkIdx in 0 ..< maxBlocks {
                        let (k0, k1) = (max(jLo, blkIdx * blockTokens), min(jHi, (blkIdx + 1) * blockTokens))
                        guard k0 < k1 else { continue }
                        let gBlk = Int(bt[b * maxBlocks + blkIdx])
                        var best: Float = -1e30
                        for g in 0 ..< gqa {
                            let qOff = ((b * hQ + kvh * gqa + g) * seqT + lt) * headDim
                            for j in k0 ..< k1 {
                                let kOff = ((gBlk * blockTokens + (j & 63)) * 2 * hKV + kvh) * headDim
                                var dot: Float = 0
                                for d in 0 ..< headDim { dot += qHost[qOff + d] * k2Host[kOff + d] }
                                best = max(best, dot * request.options.scale)
                            }
                        }
                        perQ[((b * seqT + lt) * hKV + kvh) * maxBlocks + blkIdx] = best
                    }
                }
            }
        }
        let arr = MLXArray(perQ, [bCount, seqT, hKV, maxBlocks])
        return reduceQ ? arr.max(axis: 1) : arr
    }
}

public final class NestedBitPlaneKVCache: KVCacheAttentionProtocol {
    public let initialBits: NestedBitWidth
    public let requiresAttentionThroughCache = true
    public private(set) var maxResidentBits: NestedBitWidth
    public private(set) var nestedAttentionSteps = 0
    public private(set) var materializedForCaller = false

    private var basePool, scalePool, p2Pool, p3Pool, fallbackKeys, fallbackValues: MLXArray?
    private var blockP2: [Int32] = [], blockP3: [Int32] = []
    private var tokenCount = 0, capacityBlocks = 0, kvHeads = 0, headDim = 0
    private var storedDType: DType = .float16

    public init(initialBits: NestedBitWidth = .bit4) { self.initialBits = initialBits; self.maxResidentBits = initialBits }

    public static func replacingFullAttention(_ caches: [any KVCache], initialBits: NestedBitWidth = .bit4) -> [any KVCache] {
        caches.map { type(of: $0) == KVCacheSimple.self ? NestedBitPlaneKVCache(initialBits: initialBits) : $0 }
    }

    public static func modelAttendsThroughCache(_ model: any LanguageModel, initialBits: NestedBitWidth = .bit4) throws -> Bool {
        let caches = replacingFullAttention(try model.newCache(parameters: nil), initialBits: initialBits)
        let probes = caches.compactMap { $0 as? NestedBitPlaneKVCache }
        guard !probes.isEmpty, !model.usesLatentMLACache, LeJEPABackbone.ownsAllLayerCaches(model, caches: caches) else { return false }
        _ = model(LMInput.Text(tokens: MLXArray([Int32(0)]).reshaped(1, 1)), cache: caches, state: nil)
        return probes.allSatisfy { !$0.materializedForCaller }
    }

    public var offset: Int { tokenCount }
    public var maxSize: Int? { nil }
    public var isTrimmable: Bool { true }
    public var blockCount: Int { (tokenCount + NestedBitPlaneMetalKernels.blockTokens - 1) / NestedBitPlaneMetalKernels.blockTokens }
    public var hasResidentP2: Bool { p2Pool != nil && maxResidentBits >= .bit3 }
    public var hasResidentP3: Bool { p3Pool != nil && maxResidentBits == .bit4 }

    public func dropTo3Bit() { p3Pool = nil; if maxResidentBits == .bit4 { maxResidentBits = .bit3 } }
    public func dropTo2Bit() { p3Pool = nil; p2Pool = nil; maxResidentBits = .bit2 }

    public func demoteBlocks(_ blockIndices: [Int], to bits: NestedBitWidth) {
        for blk in blockIndices where blk >= 0 && blk < capacityBlocks {
            if bits <= .bit3 { blockP3[blk] = -1 }
            if bits == .bit2 { blockP2[blk] = -1 }
        }
    }

    public func promoteBlocks(_ blockIndices: [Int], to bits: NestedBitWidth) {
        for blk in blockIndices where blk >= 0 && blk < capacityBlocks {
            if bits >= .bit3 && hasResidentP2 { blockP2[blk] = Int32(blk) }
            if bits == .bit4 && hasResidentP3 { blockP3[blk] = Int32(blk) }
        }
    }

    public func residentBits(atBlock blockIndex: Int) -> NestedBitWidth {
        guard blockIndex >= 0 && blockIndex < capacityBlocks else { return .bit2 }
        if hasResidentP3 && blockP3[blockIndex] >= 0 && hasResidentP2 && blockP2[blockIndex] >= 0 { return .bit4 }
        if hasResidentP2 && blockP2[blockIndex] >= 0 { return .bit3 }
        return .bit2
    }

    public func innerState() -> [MLXArray] { [basePool, scalePool, p2Pool, p3Pool, fallbackKeys, fallbackValues].compactMap { $0 } }

    public var state: [MLXArray] {
        get { materializedKV(dtype: storedDType).map { [$0.0, $0.1] } ?? [] }
        set { resetStorage(); if newValue.count == 2, newValue[0].dim(2) > 0 { appendTokens(keys: newValue[0], values: newValue[1]) } }
    }

    public var metaState: [String] {
        get { [String(maxResidentBits.rawValue), String(offset)] }
        set {
            guard let raw = newValue.first.flatMap(Int.init), let bits = NestedBitWidth(rawValue: raw), bits < maxResidentBits else { return }
            if bits == .bit3 { dropTo3Bit() } else if bits == .bit2 { dropTo2Bit() }
        }
    }

    @discardableResult
    public func trim(_ n: Int) -> Int {
        guard n > 0, tokenCount > 0 else { return 0 }
        let removed = min(n, tokenCount)
        tokenCount -= removed
        if let fk = fallbackKeys, let fv = fallbackValues {
            fallbackKeys = tokenCount == 0 ? nil : fk[0..., 0..., 0 ..< tokenCount, 0...]
            fallbackValues = tokenCount == 0 ? nil : fv[0..., 0..., 0 ..< tokenCount, 0...]
        }
        return removed
    }

    public func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
        guard n > 1 else { return .none }
        if returnArray || (windowSize.map { n > $0 } ?? false) { return .array(createCausalMask(n: n, offset: offset, windowSize: windowSize)) }
        return .causal
    }

    public func copy() -> any KVCache {
        let copied = NestedBitPlaneKVCache(initialBits: initialBits)
        copied.maxResidentBits = maxResidentBits
        let blocks = blockCount
        if blocks > 0, basePool != nil {
            let sliceBlock: (MLXArray?) -> MLXArray? = { $0.map { stopGradient(contiguous($0[0 ..< blocks])) } }
            copied.basePool = sliceBlock(basePool); copied.scalePool = sliceBlock(scalePool)
            copied.p2Pool = sliceBlock(p2Pool); copied.p3Pool = sliceBlock(p3Pool)
            copied.blockP2 = Array(blockP2.prefix(blocks)); copied.blockP3 = Array(blockP3.prefix(blocks))
            copied.capacityBlocks = blocks
        }
        copied.fallbackKeys = fallbackKeys.map { stopGradient(contiguous($0)) }
        copied.fallbackValues = fallbackValues.map { stopGradient(contiguous($0)) }
        copied.tokenCount = tokenCount; copied.kvHeads = kvHeads; copied.headDim = headDim
        copied.storedDType = storedDType; copied.nestedAttentionSteps = nestedAttentionSteps; copied.materializedForCaller = materializedForCaller
        return copied
    }

    public func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        materializedForCaller = true
        appendTokens(keys: keys, values: values)
        return materializedKV(dtype: keys.dtype) ?? (keys, values)
    }

    public func updateAndAttend(
        queries: MLXArray, keys: MLXArray, values: MLXArray, scale: Float,
        mask: MLXFast.ScaledDotProductAttentionMaskMode
    ) -> MLXArray {
        appendTokens(keys: keys, values: values)
        if let fk = fallbackKeys, let fv = fallbackValues {
            return MLXFast.scaledDotProductAttention(queries: queries, keys: fk, values: fv, scale: scale, mask: mask)
        }
        let isArrayMask: Bool = if case .array = mask { true } else { false }
        guard !isArrayMask, queries.dim(0) == 1, let bp = basePool, let sp = scalePool, tokenCount > 0 else {
            let (fullK, fullV) = materializedKV(dtype: queries.dtype) ?? (keys, values)
            return MLXFast.scaledDotProductAttention(queries: queries, keys: fullK, values: fullV, scale: scale, mask: mask)
        }
        nestedAttentionSteps += 1
        let qLen = queries.dim(2)
        let causal: Bool = if case .causal = mask { true } else { qLen > 1 }
        return NestedBitPlaneMetalKernels.pagedNestedSDPA(NestedPagedAttentionRequest(
            queries: queries, pool: NestedPagedPool(base: bp, scales: sp, p2: p2Pool, p3: p3Pool),
            layout: NestedPagedLayout(
                blockTable: MLXArray((0 ..< blockCount).map(UInt32.init), [1, blockCount]),
                blockP2: MLXArray(blockP2), blockP3: MLXArray(blockP3),
                seqLens: MLXArray([UInt32(tokenCount)]), qPos0: MLXArray([UInt32(max(0, tokenCount - qLen))])
            ),
            options: NestedAttentionOptions(scale: scale, causal: causal, maxBits: maxResidentBits)
        ))
    }
}

extension NestedBitPlaneKVCache {
    public func quantizedBlock(at blockIndex: Int) -> NestedBitPlaneQuantized? {
        guard blockIndex >= 0, blockIndex < blockCount, let bp = basePool, let sp = scalePool else { return nil }
        let valid = min(NestedBitPlaneMetalKernels.blockTokens, tokenCount - blockIndex * NestedBitPlaneMetalKernels.blockTokens)
        guard valid > 0 else { return nil }
        let bits = residentBits(atBlock: blockIndex)
        return NestedBitPlaneQuantized(
            base: bp[blockIndex, 0 ..< valid, 0..., 0..., 0..., 0...],
            scales: sp[blockIndex, 0 ..< valid, 0..., 0...],
            p2: (bits >= .bit3) ? p2Pool?[blockIndex, 0 ..< valid, 0..., 0..., 0...] : nil,
            p3: (bits == .bit4) ? p3Pool?[blockIndex, 0 ..< valid, 0..., 0..., 0...] : nil
        )
    }

    public func dequantize(dtype: DType = .float32) -> (keys: MLXArray, values: MLXArray)? { materializedKV(dtype: dtype) }

    public func coarseScoreColdBlocks(
        queries: MLXArray, scale: Float, causal: Bool = false, windowSize: Int = 0, reduceQ: Bool = false
    ) -> MLXArray {
        guard let bp = basePool, let sp = scalePool, tokenCount > 0, blockCount > 0 else {
            let (b, hKV) = (queries.dim(0), max(1, kvHeads))
            return MLXArray.zeros(reduceQ ? [b, hKV, 0] : [b, queries.dim(2), hKV, 0], dtype: .float32)
        }
        return NestedBitPlaneMetalKernels.coarseScoreColdBlocks(NestedCoarseScoreRequest(
            queries: queries, pool: NestedPagedPool(base: bp, scales: sp),
            blockTable: MLXArray((0 ..< blockCount).map(UInt32.init), [1, blockCount]),
            seqLens: MLXArray([UInt32(tokenCount)]), qPos0: MLXArray([UInt32(max(0, tokenCount - queries.dim(2)))]),
            options: NestedAttentionOptions(scale: scale, causal: causal, windowSize: windowSize)
        ), reduceQ: reduceQ)
    }

    public func topColdBlocks(queries: MLXArray, scale: Float, coldBlocks: [Int], topK: Int) -> [Int] {
        guard topK > 0, !coldBlocks.isEmpty, tokenCount > 0 else { return [] }
        let scores = coarseScoreColdBlocks(queries: queries, scale: scale, causal: false, reduceQ: true)
        let perBlock = scores.max(axis: 1)[0].asArray(Float.self)
        let ranked = coldBlocks.filter { $0 >= 0 && $0 < perBlock.count }.sorted {
            perBlock[$0] != perBlock[$1] ? perBlock[$0] > perBlock[$1] : $0 < $1
        }
        return Array(ranked.prefix(topK))
    }

    private func resetStorage() {
        basePool = nil; scalePool = nil; p2Pool = nil; p3Pool = nil
        blockP2 = []; blockP3 = []; fallbackKeys = nil; fallbackValues = nil
        tokenCount = 0; capacityBlocks = 0; maxResidentBits = initialBits
    }

    private func appendTokens(keys: MLXArray, values: MLXArray) {
        let added = keys.dim(2)
        guard added > 0 else { return }
        storedDType = keys.dtype
        guard keys.dim(0) == 1, keys.dim(3) == NestedBitPlaneMetalKernels.headDim,
              values.shape == keys.shape, NestedBitPlaneMetalKernels.supportedDTypes.contains(keys.dtype)
        else { appendFallback(keys: keys, values: values); return }
        kvHeads = keys.dim(1); headDim = keys.dim(3)
        let start = tokenCount, needed = start + added
        let bt = NestedBitPlaneMetalKernels.blockTokens
        ensureCapacity((needed + bt - 1) / bt)
        let kvStacked = stacked([keys.transposed(0, 2, 1, 3), values.transposed(0, 2, 1, 3)], axis: 2)[0]
        writeQuantizedSlice(NestedBitPlaneMetalKernels.quantize(kvStacked), start: start, count: added)
        tokenCount = needed
    }

    private func writeQuantizedSlice(_ q: NestedBitPlaneQuantized, start: Int, count: Int) {
        let (bp, sp, p2p, p3p) = (basePool, scalePool, p2Pool, p3Pool)
        (basePool, scalePool, p2Pool, p3Pool) = (nil, nil, nil, nil)
        var written = 0
        while written < count {
            let pos = start + written, bt = NestedBitPlaneMetalKernels.blockTokens
            let blk = pos / bt, slot = pos % bt, take = min(count - written, bt - slot)
            let src = written ..< (written + take), dst = slot ..< (slot + take)
            bp?[blk, dst, 0..., 0..., 0..., 0...] = q.base[src, 0..., 0..., 0..., 0...]
            sp?[blk, dst, 0..., 0...] = q.scales[src, 0..., 0...]
            if maxResidentBits >= .bit3, let p2 = q.p2 { p2p?[blk, dst, 0..., 0..., 0...] = p2[src, 0..., 0..., 0...] }
            if maxResidentBits == .bit4, let p3 = q.p3 { p3p?[blk, dst, 0..., 0..., 0...] = p3[src, 0..., 0..., 0...] }
            written += take
        }
        (basePool, scalePool, p2Pool, p3Pool) = (bp, sp, p2p, p3p)
    }

    private func appendFallback(keys: MLXArray, values: MLXArray) {
        if let fk = fallbackKeys, let fv = fallbackValues {
            fallbackKeys = concatenated([fk, keys], axis: 2); fallbackValues = concatenated([fv, values], axis: 2)
        } else { fallbackKeys = keys; fallbackValues = values }
        tokenCount += keys.dim(2)
    }

    private func ensureCapacity(_ neededBlocks: Int) {
        guard neededBlocks > capacityBlocks else { return }
        let nextCap = max(neededBlocks, max(4, capacityBlocks * 2)), bt = NestedBitPlaneMetalKernels.blockTokens
        basePool = growArray(basePool, shape: [nextCap, bt, 2, kvHeads, 2, 4], dtype: .uint32)
        scalePool = growArray(scalePool, shape: [nextCap, bt, 2, kvHeads], dtype: .float16)
        if maxResidentBits >= .bit3 { p2Pool = growArray(p2Pool, shape: [nextCap, bt, 2, kvHeads, 4], dtype: .uint32) }
        if maxResidentBits == .bit4 { p3Pool = growArray(p3Pool, shape: [nextCap, bt, 2, kvHeads, 4], dtype: .uint32) }
        for blk in capacityBlocks ..< nextCap {
            blockP2.append(maxResidentBits >= .bit3 ? Int32(blk) : -1)
            blockP3.append(maxResidentBits == .bit4 ? Int32(blk) : -1)
        }
        capacityBlocks = nextCap
    }

    private func growArray(_ existing: MLXArray?, shape: [Int], dtype: DType) -> MLXArray {
        let fresh = MLXArray.zeros(shape, dtype: dtype)
        guard let existing, capacityBlocks > 0 else { return fresh }
        fresh[0 ..< capacityBlocks] = existing[0 ..< capacityBlocks]
        return fresh
    }

    private func materializedKV(dtype: DType) -> (MLXArray, MLXArray)? {
        guard tokenCount > 0 else { return nil }
        if let fk = fallbackKeys, let fv = fallbackValues { return (fk.asType(dtype), fv.asType(dtype)) }
        let decoded = (0 ..< blockCount).compactMap { quantizedBlock(at: $0) }.map { NestedBitPlaneMetalKernels.dequantize($0, dtype: dtype) }
        guard !decoded.isEmpty else { return nil }
        let merged = decoded.count == 1 ? decoded[0] : concatenated(decoded, axis: 0)
        let (k, v) = (merged[0..., 0, 0..., 0...].transposed(1, 0, 2).expandedDimensions(axis: 0), merged[0..., 1, 0..., 0...].transposed(1, 0, 2).expandedDimensions(axis: 0))
        return (k, v)
    }
}
