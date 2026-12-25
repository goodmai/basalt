import Foundation

public enum KIVIScalePrecision: String, Sendable, Codable, Equatable {
    case fp16
    case fp32
    var bytesPerValue: Int { self == .fp16 ? 2 : 4 }
}

public struct KIVI2BitConfig: Sendable, Codable, Equatable {
    public let precision: KIVIScalePrecision
    public let residualWindowSize: Int
    public init(precision: KIVIScalePrecision = .fp16, residualWindowSize: Int = 0) {
        self.precision = precision
        self.residualWindowSize = residualWindowSize
    }
}

public struct KIVILayout: Sendable, Equatable {
    public let quantizedTokens: Int
    public let residualTokens: Int
    public let headDim: Int
    public let precision: KIVIScalePrecision
    public let perChannel: Bool
    public var totalTokens: Int { quantizedTokens + residualTokens }
    public init(quantizedTokens: Int, residualTokens: Int, headDim: Int, precision: KIVIScalePrecision, perChannel: Bool) {
        self.quantizedTokens = quantizedTokens
        self.residualTokens = residualTokens
        self.headDim = headDim
        self.precision = precision
        self.perChannel = perChannel
    }
}

public struct KIVIQuantizedTensor: Sendable, Equatable {
    public let packed: [UInt8]
    public let mins: [Float]
    public let scales: [Float]
    public let residual: [Float]
    public let layout: KIVILayout
    public var quantizedTokens: Int { layout.quantizedTokens }
    public var residualTokens: Int { layout.residualTokens }
    public var headDim: Int { layout.headDim }
    public var precision: KIVIScalePrecision { layout.precision }
    public var perChannel: Bool { layout.perChannel }
    public var totalTokens: Int { layout.totalTokens }
    public var estimatedBytes: Int { packed.count + (mins.count + scales.count + residual.count) * precision.bytesPerValue }
    public init(packed: [UInt8], mins: [Float], scales: [Float], residual: [Float], layout: KIVILayout) {
        self.packed = packed
        self.mins = mins
        self.scales = scales
        self.residual = residual
        self.layout = layout
    }
}

public enum KIVI2BitKVCodec {
    public static func pack2Bit(_ codes: [UInt8]) -> [UInt8] {
        var packed = [UInt8](repeating: 0, count: (codes.count + 3) / 4)
        for idx in 0 ..< codes.count { packed[idx >> 2] |= (codes[idx] & 0x03) << ((idx & 3) * 2) }
        return packed
    }

    public static func unpack2Bit(_ packed: [UInt8], count: Int) -> [UInt8] {
        (0 ..< count).map { (packed[$0 >> 2] >> (($0 & 3) * 2)) & 0x03 }
    }

    public static func encodeKeys(_ keys: [Float], seqLen: Int, headDim: Int, config: KIVI2BitConfig = KIVI2BitConfig()) throws(BasaltError) -> KIVIQuantizedTensor {
        try encode(keys, seqLen: seqLen, headDim: headDim, config: config, perChannel: true)
    }

    public static func encodeValues(_ values: [Float], seqLen: Int, headDim: Int, config: KIVI2BitConfig = KIVI2BitConfig()) throws(BasaltError) -> KIVIQuantizedTensor {
        try encode(values, seqLen: seqLen, headDim: headDim, config: config, perChannel: false)
    }

    public static func decodeKeys(_ encoded: KIVIQuantizedTensor) -> [Float] { decode(encoded) }
    public static func decodeValues(_ encoded: KIVIQuantizedTensor) -> [Float] { decode(encoded) }

    public static func compressionRatio(encoded: KIVIQuantizedTensor, baselineBytesPerElement: Int = 2) -> Double {
        let baseBytes = encoded.totalTokens * encoded.headDim * baselineBytesPerElement
        return baseBytes > 0 ? Double(encoded.estimatedBytes) / Double(baseBytes) : 0
    }

    public static func computeSNRDB(original: [Float], reconstructed: [Float]) -> Double {
        guard original.count == reconstructed.count, !original.isEmpty else { return 0 }
        var signal: Double = 0
        var noise: Double = 0
        for idx in 0 ..< original.count {
            let orig = Double(original[idx])
            let diff = orig - Double(reconstructed[idx])
            signal += orig * orig
            noise += diff * diff
        }
        return noise == 0 ? (signal == 0 ? 0 : .infinity) : 10.0 * log10(signal / noise)
    }

    private static func encode(_ data: [Float], seqLen: Int, headDim: Int, config: KIVI2BitConfig, perChannel: Bool) throws(BasaltError) -> KIVIQuantizedTensor {
        guard seqLen >= 0, headDim >= 0, config.residualWindowSize >= 0 else {
            throw .modelConfigurationInvalid(path: "kivi", reason: "KIVI dimensions and residual window must be non-negative")
        }
        let (expected, overflow) = seqLen.multipliedReportingOverflow(by: headDim)
        guard !overflow, data.count == expected else {
            throw .modelConfigurationInvalid(path: "kivi", reason: "KIVI element count \(data.count) does not match \(seqLen)x\(headDim)")
        }
        guard data.allSatisfy({ $0.isFinite }) else {
            throw .modelConfigurationInvalid(path: "kivi", reason: "KIVI input contains non-finite values")
        }
        let qTokens = max(0, seqLen - config.residualWindowSize)
        let (outer, inner) = perChannel ? (headDim, qTokens) : (qTokens, headDim)
        let hasQuant = qTokens > 0 && headDim > 0
        var mins = [Float](repeating: 0, count: hasQuant ? outer : 0)
        var scales = [Float](repeating: 0, count: hasQuant ? outer : 0)
        var codes = [UInt8](repeating: 0, count: hasQuant ? qTokens * headDim : 0)
        if hasQuant {
            var lane = [Float](repeating: 0, count: inner)
            for o in 0 ..< outer {
                for i in 0 ..< inner { lane[i] = data[perChannel ? (i * headDim + o) : (o * headDim + i)] }
                let q = try quantizeLane(lane, precision: config.precision)
                (mins[o], scales[o]) = (q.minVal, q.scale)
                for i in 0 ..< inner { codes[o * inner + i] = q.codes[i] }
            }
        }
        let layout = KIVILayout(quantizedTokens: qTokens, residualTokens: seqLen - qTokens, headDim: headDim, precision: config.precision, perChannel: perChannel)
        return KIVIQuantizedTensor(packed: pack2Bit(codes), mins: mins, scales: scales, residual: Array(data[(qTokens * headDim) ..< data.count]), layout: layout)
    }

    private static func decode(_ encoded: KIVIQuantizedTensor) -> [Float] {
        let (qTokens, headDim) = (encoded.quantizedTokens, encoded.headDim)
        var out = [Float](repeating: 0, count: encoded.totalTokens * headDim)
        if qTokens > 0 && headDim > 0 {
            let codes = unpack2Bit(encoded.packed, count: qTokens * headDim)
            let (outer, inner) = encoded.perChannel ? (headDim, qTokens) : (qTokens, headDim)
            for o in 0 ..< outer {
                let (minVal, scale, base) = (encoded.mins[o], encoded.scales[o], o * inner)
                for i in 0 ..< inner {
                    out[encoded.perChannel ? (i * headDim + o) : (o * headDim + i)] = minVal + Float(codes[base + i]) * scale
                }
            }
        }
        let resStart = qTokens * headDim
        for idx in 0 ..< encoded.residual.count { out[resStart + idx] = encoded.residual[idx] }
        return out
    }

    private static func quantizeLane(_ values: [Float], precision: KIVIScalePrecision) throws(BasaltError) -> (codes: [UInt8], minVal: Float, scale: Float) {
        var (lo, hi) = (values[0], values[0])
        for v in values {
            if v < lo { lo = v }
            if v > hi { hi = v }
        }
        let minMeta = precision == .fp16 ? Float(Float16(lo)) : lo
        let rawScale = (hi - lo) / 3.0
        let scaleMeta = precision == .fp16 ? Float(Float16(rawScale)) : rawScale
        guard minMeta.isFinite && scaleMeta.isFinite else {
            throw .modelConfigurationInvalid(path: "kivi", reason: "KIVI metadata overflowed \(precision.rawValue)")
        }
        var codes = [UInt8](repeating: 0, count: values.count)
        guard scaleMeta > 0 else { return (codes, minMeta, 0) }
        for idx in 0 ..< values.count {
            let q = ((values[idx] - minMeta) / scaleMeta).rounded()
            guard q.isFinite else {
                throw .modelConfigurationInvalid(path: "kivi", reason: "KIVI quantization produced non-finite code")
            }
            codes[idx] = UInt8(min(max(q, 0), 3))
        }
        return (codes, minMeta, scaleMeta)
    }
}

public struct PTQGroupParams: Sendable, Equatable {
    public let bits: Int
    public let groupSize: Int
    public let iterations: Int
    public let learningRate: Float
    public let minClipFactor: Float
    public init(bits: Int = 4, groupSize: Int = 64, iterations: Int = 40, learningRate: Float = 0.05, minClipFactor: Float = 0.25) {
        self.bits = bits
        self.groupSize = groupSize
        self.iterations = iterations
        self.learningRate = learningRate
        self.minClipFactor = minClipFactor
    }
}

public struct PTQGroupBounds: Sendable, Equatable {
    public let scales: [Float]
    public let zeroPoints: [Float]
    public let lower: [Float]
    public let upper: [Float]
    public init(scales: [Float], zeroPoints: [Float], lower: [Float], upper: [Float]) {
        self.scales = scales
        self.zeroPoints = zeroPoints
        self.lower = lower
        self.upper = upper
    }
}

public struct PTQQuantizationResult: Sendable, Equatable {
    public let quantized: [Float]
    public let bounds: PTQGroupBounds
    public let mse: Float
    public let baselineMSE: Float
    public var scales: [Float] { bounds.scales }
    public var zeroPoints: [Float] { bounds.zeroPoints }
    public init(quantized: [Float], bounds: PTQGroupBounds, mse: Float, baselineMSE: Float) {
        self.quantized = quantized
        self.bounds = bounds
        self.mse = mse
        self.baselineMSE = baselineMSE
    }
}

private struct GroupRange {
    let mid: Float
    let rLo: Float
    let rHi: Float
    let isConstant: Bool
    init(_ values: [Float]) {
        var (lo, hi) = (values[0], values[0])
        for v in values {
            if v < lo { lo = v }
            if v > hi { hi = v }
        }
        let midpoint = 0.5 * (lo + hi)
        self.mid = midpoint
        self.rLo = lo - midpoint
        self.rHi = hi - midpoint
        self.isConstant = (hi - lo) <= 1e-12
    }
}

private struct ClipPair { let alpha: Float; let beta: Float }
private struct GroupEval { var quantized: [Float]; var mse: Double; var scale: Float; var lo: Float; var hi: Float }
private struct GroupSolveInput { let slice: [Float]; let qMax: Float; let colStart: Int }
private struct ClipSearchCtx {
    let values: [Float]; let range: GroupRange; let qMax: Float
    let minClip: Float; let offsets: [Float]?; let diagWeights: [Float]?
}

private enum PTQGroupMath {
    static func checkedProduct(_ lhs: Int, _ rhs: Int) -> Int? {
        guard lhs >= 0, rhs >= 0 else { return nil }
        let (product, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        return overflow ? nil : product
    }

    static func validateMatrix(weightsCount: Int, rows: Int, cols: Int, params: PTQGroupParams) throws(BasaltError) {
        guard rows > 0, cols > 0, let expected = checkedProduct(rows, cols), weightsCount == expected else {
            throw .modelConfigurationInvalid(path: "ptq", reason: "Weight count \(weightsCount) does not match \(rows)x\(cols)")
        }
        guard (2 ... 8).contains(params.bits), params.groupSize > 0, params.iterations >= 0 else {
            throw .modelConfigurationInvalid(path: "ptq", reason: "Invalid PTQ bits, groupSize, or iterations")
        }
    }

    static func evaluate(values: [Float], range: GroupRange, clip: ClipPair, qMax: Float, offsets: [Float]?) -> GroupEval {
        let lo = range.mid + clip.beta * range.rLo
        let hi = range.mid + clip.alpha * range.rHi
        let scale = (hi - lo) > 1e-12 ? (hi - lo) / qMax : 0
        var qOut = [Float](repeating: 0, count: values.count)
        var errSum: Double = 0
        for idx in 0 ..< values.count {
            let dq = scale > 0 ? lo + min(max(((values[idx] - lo) / scale + (offsets?[idx] ?? 0)).rounded(), 0), qMax) * scale : lo
            qOut[idx] = dq
            let d = Double(dq - values[idx])
            errSum += d * d
        }
        return GroupEval(quantized: qOut, mse: errSum, scale: scale, lo: lo, hi: hi)
    }

    static func weightedMSE(_ original: [Float], _ candidate: [Float], diag: [Float]?) -> Double {
        var total: Double = 0
        for idx in 0 ..< original.count {
            let err = Double(candidate[idx] - original[idx])
            total += Double(diag?[idx] ?? 1.0) * err * err
        }
        return total
    }

    static func meanSquaredError(_ a: [Float], _ b: [Float]) -> Float {
        a.isEmpty ? 0 : Float(weightedMSE(a, b, diag: nil) / Double(a.count))
    }

    static func runGroups(weights: [Float], rows: Int, cols: Int, params: PTQGroupParams, solver: (GroupSolveInput) -> (GroupEval, GroupEval)) -> PTQQuantizationResult {
        let qMax = Float((1 << params.bits) - 1)
        let gSize = min(params.groupSize, cols)
        var baseline = [Float](repeating: 0, count: weights.count)
        var quantized = [Float](repeating: 0, count: weights.count)
        var groups: [GroupEval] = []
        for r in 0 ..< rows {
            let rowStart = r * cols
            var cStart = 0
            while cStart < cols {
                let cEnd = min(cStart + gSize, cols)
                let slice = Array(weights[(rowStart + cStart) ..< (rowStart + cEnd)])
                let (baseG, optG) = solver(GroupSolveInput(slice: slice, qMax: qMax, colStart: cStart))
                for i in 0 ..< slice.count {
                    baseline[rowStart + cStart + i] = baseG.quantized[i]
                    quantized[rowStart + cStart + i] = optG.quantized[i]
                }
                groups.append(optG)
                cStart = cEnd
            }
        }
        let bounds = PTQGroupBounds(scales: groups.map(\.scale), zeroPoints: groups.map { $0.scale > 0 ? (-$0.lo / $0.scale) : 0 }, lower: groups.map(\.lo), upper: groups.map(\.hi))
        return PTQQuantizationResult(quantized: quantized, bounds: bounds, mse: meanSquaredError(weights, quantized), baselineMSE: meanSquaredError(weights, baseline))
    }
}

public enum AutoRoundRecipeCore {
    public static func optimize(weights: [Float], rows: Int, cols: Int, params: PTQGroupParams = PTQGroupParams(), calibrationInputs: [Float]? = nil) throws(BasaltError) -> PTQQuantizationResult {
        try PTQGroupMath.validateMatrix(weightsCount: weights.count, rows: rows, cols: cols, params: params)
        let diag = try activationDiagonal(calibrationInputs, cols: cols)
        return PTQGroupMath.runGroups(weights: weights, rows: rows, cols: cols, params: params) { input in
            let subDiag = diag.map { Array($0[input.colStart ..< (input.colStart + input.slice.count)]) }
            return optimizeGroup(input.slice, qMax: input.qMax, params: params, diag: subDiag)
        }
    }

    private static func activationDiagonal(_ inputs: [Float]?, cols: Int) throws(BasaltError) -> [Float]? {
        guard let inputs else { return nil }
        guard !inputs.isEmpty, inputs.count.isMultiple(of: cols) else {
            throw .modelConfigurationInvalid(path: "autoround", reason: "Calibration inputs must be non-empty multiple of cols")
        }
        let samples = inputs.count / cols
        var diag = [Float](repeating: 0, count: cols)
        for s in 0 ..< samples {
            for c in 0 ..< cols { let v = inputs[s * cols + c]; diag[c] += v * v }
        }
        let inv = 1.0 / Float(samples)
        for c in 0 ..< cols { diag[c] *= inv }
        return diag
    }

    private static func optimizeGroup(_ values: [Float], qMax: Float, params: PTQGroupParams, diag: [Float]?) -> (GroupEval, GroupEval) {
        let range = GroupRange(values)
        var base = PTQGroupMath.evaluate(values: values, range: range, clip: ClipPair(alpha: 1, beta: 1), qMax: qMax, offsets: nil)
        base.mse = PTQGroupMath.weightedMSE(values, base.quantized, diag: diag)
        guard !range.isConstant, params.iterations > 0 else { return (base, base) }
        var best = base
        var (alpha, beta): (Float, Float) = (1.0, 1.0)
        var offsets = [Float](repeating: 0, count: values.count)
        let minClip = min(max(params.minClipFactor, 0.05), 1.0)
        for step in 0 ..< params.iterations {
            let lr = params.learningRate * Float(params.iterations - step) / Float(params.iterations)
            let cur = PTQGroupMath.evaluate(values: values, range: range, clip: ClipPair(alpha: alpha, beta: beta), qMax: qMax, offsets: offsets)
            let curMSE = PTQGroupMath.weightedMSE(values, cur.quantized, diag: diag)
            if curMSE < best.mse { best = GroupEval(quantized: cur.quantized, mse: curMSE, scale: cur.scale, lo: cur.lo, hi: cur.hi) }
            for i in 0 ..< values.count {
                let g = (cur.quantized[i] - values[i]) * (diag?[i] ?? 1.0) * cur.scale
                if g > 0 { offsets[i] = max(offsets[i] - lr, -0.5) }
                else if g < 0 { offsets[i] = min(offsets[i] + lr, 0.5) }
            }
            let ctx = ClipSearchCtx(values: values, range: range, qMax: qMax, minClip: minClip, offsets: offsets, diagWeights: diag)
            alpha = stepClip(ctx: ctx, clip: ClipPair(alpha: alpha, beta: beta), isAlpha: true, stepSize: lr)
            beta = stepClip(ctx: ctx, clip: ClipPair(alpha: alpha, beta: beta), isAlpha: false, stepSize: lr)
        }
        return (base, best)
    }

    private static func stepClip(ctx: ClipSearchCtx, clip: ClipPair, isAlpha: Bool, stepSize: Float) -> Float {
        let cur = isAlpha ? clip.alpha : clip.beta
        let (down, up) = (max(cur - stepSize, ctx.minClip), min(cur + stepSize, 1.0))
        let dClip = isAlpha ? ClipPair(alpha: down, beta: clip.beta) : ClipPair(alpha: clip.alpha, beta: down)
        let uClip = isAlpha ? ClipPair(alpha: up, beta: clip.beta) : ClipPair(alpha: clip.alpha, beta: up)
        let dEval = PTQGroupMath.evaluate(values: ctx.values, range: ctx.range, clip: dClip, qMax: ctx.qMax, offsets: ctx.offsets)
        let uEval = PTQGroupMath.evaluate(values: ctx.values, range: ctx.range, clip: uClip, qMax: ctx.qMax, offsets: ctx.offsets)
        return PTQGroupMath.weightedMSE(ctx.values, dEval.quantized, diag: ctx.diagWeights) <= PTQGroupMath.weightedMSE(ctx.values, uEval.quantized, diag: ctx.diagWeights) ? down : up
    }
}

public enum OmniQuantRecipeCore {
    public static func optimizeLWC(weights: [Float], rows: Int, cols: Int, params: PTQGroupParams = PTQGroupParams()) throws(BasaltError) -> PTQQuantizationResult {
        try PTQGroupMath.validateMatrix(weightsCount: weights.count, rows: rows, cols: cols, params: params)
        return PTQGroupMath.runGroups(weights: weights, rows: rows, cols: cols, params: params) { input in
            optimizeGroupLWC(input.slice, qMax: input.qMax, params: params)
        }
    }

    private static func sigmoid(_ x: Float) -> Float { 1.0 / (1.0 + expf(-max(min(x, 20), -20))) }

    private static func optimizeGroupLWC(_ values: [Float], qMax: Float, params: PTQGroupParams) -> (GroupEval, GroupEval) {
        let range = GroupRange(values)
        let base = PTQGroupMath.evaluate(values: values, range: range, clip: ClipPair(alpha: 1, beta: 1), qMax: qMax, offsets: nil)
        guard !range.isConstant, params.iterations > 0 else { return (base, base) }
        var best = base
        let minClip = min(max(params.minClipFactor, 0.05), 1.0)
        var (gamma, zeta): (Float, Float) = (4.0, 4.0)
        for step in 0 ..< params.iterations {
            let delta = max(0.01, params.learningRate * Float(params.iterations - step) / Float(params.iterations))
            let pair = ClipPair(alpha: max(minClip, sigmoid(gamma)), beta: max(minClip, sigmoid(zeta)))
            let cur = PTQGroupMath.evaluate(values: values, range: range, clip: pair, qMax: qMax, offsets: nil)
            if cur.mse < best.mse { best = cur }
            let ctx = ClipSearchCtx(values: values, range: range, qMax: qMax, minClip: minClip, offsets: nil, diagWeights: nil)
            gamma = updateLogit(ctx: ctx, current: pair, logit: gamma, delta: delta, isAlpha: true)
            zeta = updateLogit(ctx: ctx, current: pair, logit: zeta, delta: delta, isAlpha: false)
        }
        return (base, best)
    }

    private static func updateLogit(ctx: ClipSearchCtx, current: ClipPair, logit: Float, delta: Float, isAlpha: Bool) -> Float {
        let probe = max(delta * 4.0, 0.08)
        let (loC, hiC) = (max(ctx.minClip, sigmoid(logit - probe)), max(ctx.minClip, sigmoid(logit + probe)))
        let loP = isAlpha ? ClipPair(alpha: loC, beta: current.beta) : ClipPair(alpha: current.alpha, beta: loC)
        let hiP = isAlpha ? ClipPair(alpha: hiC, beta: current.beta) : ClipPair(alpha: current.alpha, beta: hiC)
        let loE = PTQGroupMath.evaluate(values: ctx.values, range: ctx.range, clip: loP, qMax: ctx.qMax, offsets: nil)
        let hiE = PTQGroupMath.evaluate(values: ctx.values, range: ctx.range, clip: hiP, qMax: ctx.qMax, offsets: nil)
        return max(min(loE.mse < hiE.mse ? (logit - probe * 0.5) : (logit + probe * 0.5), 8.0), -4.0)
    }
}

private enum CayleyLinearAlgebra {
    static func identity(_ dim: Int) -> [Double] {
        var mat = [Double](repeating: 0, count: dim * dim)
        for i in 0 ..< dim { mat[i * dim + i] = 1.0 }
        return mat
    }

    static func cayley(skewA: [Double], dim: Int) throws(BasaltError) -> [Double] {
        var lhs = [Double](repeating: 0, count: dim * dim)
        var rhs = [Double](repeating: 0, count: dim * dim)
        for i in 0 ..< dim {
            for j in 0 ..< dim {
                let eye = i == j ? 1.0 : 0.0
                (lhs[i * dim + j], rhs[i * dim + j]) = (eye + skewA[i * dim + j], eye - skewA[i * dim + j])
            }
        }
        return try solve(&lhs, &rhs, dim: dim)
    }

    static func solve(_ lhs: inout [Double], _ rhs: inout [Double], dim: Int) throws(BasaltError) -> [Double] {
        for col in 0 ..< dim {
            var (pRow, pMag) = (col, abs(lhs[col * dim + col]))
            for row in (col + 1) ..< dim where abs(lhs[row * dim + col]) > pMag {
                (pMag, pRow) = (abs(lhs[row * dim + col]), row)
            }
            guard pMag > 1e-14 else {
                throw .modelConfigurationInvalid(path: "spinquant", reason: "Singular matrix in Cayley transform")
            }
            if pRow != col {
                for k in 0 ..< dim {
                    lhs.swapAt(col * dim + k, pRow * dim + k)
                    rhs.swapAt(col * dim + k, pRow * dim + k)
                }
            }
            let inv = 1.0 / lhs[col * dim + col]
            for k in col ..< dim { lhs[col * dim + k] *= inv }
            for k in 0 ..< dim { rhs[col * dim + k] *= inv }
            for row in 0 ..< dim where row != col && lhs[row * dim + col] != 0 {
                let factor = lhs[row * dim + col]
                for k in col ..< dim { lhs[row * dim + k] -= factor * lhs[col * dim + k] }
                for k in 0 ..< dim { rhs[row * dim + k] -= factor * rhs[col * dim + k] }
            }
        }
        return rhs
    }

    static func matmul(_ a: [Double], _ b: [Double], dim: Int) -> [Double] {
        var out = [Double](repeating: 0, count: dim * dim)
        for i in 0 ..< dim {
            for k in 0 ..< dim {
                let aik = a[i * dim + k]
                for j in 0 ..< dim { out[i * dim + j] += aik * b[k * dim + j] }
            }
        }
        return out
    }

    static func matmulRight(_ w: [Float], rows: Int, cols: Int, rhs: [Double]) -> [Double] {
        var out = [Double](repeating: 0, count: rows * cols)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                var sum: Double = 0
                for k in 0 ..< cols { sum += Double(w[r * cols + k]) * rhs[k * cols + c] }
                out[r * cols + c] = sum
            }
        }
        return out
    }

    static func quarticLoss(_ values: [Double]) -> Double { values.reduce(0.0) { $0 + ($1 * $1) * ($1 * $1) } }
}

public enum SpinQuantRecipeCore {
    public static func skewSymmetricMatrix(dim: Int, seed: UInt64, scale: Double = 1.0) throws(BasaltError) -> [Double] {
        guard dim > 0 else {
            throw .modelConfigurationInvalid(path: "spinquant", reason: "Rotation dimension must be positive")
        }
        var state = seed
        func nextDouble() -> Double {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return Double((z ^ (z >> 31)) >> 11) * (2.0 / 9_007_199_254_740_992.0) - 1.0
        }
        guard let dimSq = checkedProduct(dim, dim) else {
            throw .modelConfigurationInvalid(path: "spinquant", reason: "Overflow computing matrix size for dim \(dim)")
        }
        let raw = (0 ..< dimSq).map { _ in nextDouble() }
        var skew = [Double](repeating: 0, count: dimSq)
        for i in 0 ..< dim {
            for j in (i + 1) ..< dim {
                let v = 0.5 * scale * (raw[i * dim + j] - raw[j * dim + i])
                (skew[i * dim + j], skew[j * dim + i]) = (v, -v)
            }
        }
        return skew
    }

    public static func cayleyOrthogonalMatrix(skewA: [Double], dim: Int) throws(BasaltError) -> [Float] {
        guard dim > 0, let dimSq = checkedProduct(dim, dim), skewA.count == dimSq else {
            throw .modelConfigurationInvalid(path: "spinquant", reason: "Invalid skew-symmetric matrix shape for dim \(dim)")
        }
        return try CayleyLinearAlgebra.cayley(skewA: skewA, dim: dim).map(Float.init)
    }

    public static func deterministicRotation(dim: Int, seed: UInt64, scale: Double = 1.0) throws(BasaltError) -> [Float] {
        try cayleyOrthogonalMatrix(skewA: try skewSymmetricMatrix(dim: dim, seed: seed, scale: scale), dim: dim)
    }

    public static func rotateWeights(weights: [Float], rows: Int, cols: Int, rotation: [Float]) throws(BasaltError) -> [Float] {
        guard rows > 0, cols > 0,
              let weightCount = checkedProduct(rows, cols),
              let rotCount = checkedProduct(cols, cols),
              weights.count == weightCount, rotation.count == rotCount else {
            throw .modelConfigurationInvalid(path: "spinquant", reason: "Invalid shapes for weight rotation")
        }
        return CayleyLinearAlgebra.matmulRight(weights, rows: rows, cols: cols, rhs: rotation.map(Double.init)).map(Float.init)
    }

    public static func orthogonalityError(_ rotation: [Float], dim: Int) -> Float {
        guard dim > 0, let dimSq = checkedProduct(dim, dim), rotation.count == dimSq else { return .infinity }
        var maxErr: Double = 0
        for i in 0 ..< dim {
            for j in 0 ..< dim {
                var dot: Double = 0
                for k in 0 ..< dim { dot += Double(rotation[k * dim + i]) * Double(rotation[k * dim + j]) }
                maxErr = max(maxErr, abs(dot - (i == j ? 1.0 : 0.0)))
            }
        }
        return Float(maxErr)
    }

    public static func optimizeCayleyRotation(weights: [Float], rows: Int, cols: Int, steps: Int = 12, learningRate: Double = 0.25) throws(BasaltError) -> [Float] {
        guard rows > 0, cols > 0, let weightCount = checkedProduct(rows, cols), weights.count == weightCount, steps >= 0 else {
            throw .modelConfigurationInvalid(path: "spinquant", reason: "Invalid parameters for Cayley rotation optimization")
        }
        var rot = CayleyLinearAlgebra.identity(cols)
        var rotated = CayleyLinearAlgebra.matmulRight(weights, rows: rows, cols: cols, rhs: rot)
        var bestLoss = CayleyLinearAlgebra.quarticLoss(rotated)
        for _ in 0 ..< steps {
            let grad = skewGradient(weights: weights, rotated: rotated, rot: rot, rows: rows, cols: cols)
            guard !grad.isEmpty else { break }
            var stepSize = learningRate
            var improved = false
            for _ in 0 ..< 6 {
                let deltaR = try CayleyLinearAlgebra.cayley(skewA: grad.map { $0 * stepSize }, dim: cols)
                let candR = CayleyLinearAlgebra.matmul(rot, deltaR, dim: cols)
                let candW = CayleyLinearAlgebra.matmulRight(weights, rows: rows, cols: cols, rhs: candR)
                let loss = CayleyLinearAlgebra.quarticLoss(candW)
                if loss < bestLoss { (rot, rotated, bestLoss, improved) = (candR, candW, loss, true); break }
                stepSize *= 0.5
            }
            if !improved { break }
        }
        return rot.map(Float.init)
    }

    private static func checkedProduct(_ lhs: Int, _ rhs: Int) -> Int? {
        PTQGroupMath.checkedProduct(lhs, rhs)
    }

    private static func skewGradient(weights: [Float], rotated: [Double], rot: [Double], rows: Int, cols: Int) -> [Double] {
        var gradW = [Double](repeating: 0, count: cols * cols)
        for r in 0 ..< rows {
            let base = r * cols
            for k in 0 ..< cols {
                let wk = Double(weights[base + k])
                for c in 0 ..< cols {
                    let y = rotated[base + c]
                    gradW[k * cols + c] += wk * (4.0 * y * y * y)
                }
            }
        }
        var skew = [Double](repeating: 0, count: cols * cols)
        var normSq: Double = 0
        for i in 0 ..< cols {
            for j in (i + 1) ..< cols {
                var diff: Double = 0
                for k in 0 ..< cols { diff += rot[k * cols + i] * gradW[k * cols + j] - rot[k * cols + j] * gradW[k * cols + i] }
                (skew[i * cols + j], skew[j * cols + i]) = (diff, -diff)
                normSq += 2.0 * diff * diff
            }
        }
        let norm = sqrt(normSq)
        return norm > 1e-14 ? skew.map { $0 / norm } : []
    }
}
