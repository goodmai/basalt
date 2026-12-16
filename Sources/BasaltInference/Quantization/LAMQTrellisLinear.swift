import BasaltCore
import Foundation
import MLX
import MLXNN

package enum LAMQFormat: String, CaseIterable, Codable, Sendable {
    case ht1, ht2, ht3
    case rtr1, rtr2, rtr3, rtr4
    case lm4, lm5, lm6, lm7, lm8

    package static let trellisFormats: [LAMQFormat] = [.ht1, .ht2, .ht3, .rtr1, .rtr2, .rtr3, .rtr4]
    package static let lloydMaxFormats: [LAMQFormat] = [.lm4, .lm5, .lm6, .lm7, .lm8]

    package var bitsPerWeight: Int {
        switch self {
        case .ht1, .rtr1: 1
        case .ht2, .rtr2: 2
        case .ht3, .rtr3: 3
        case .rtr4, .lm4: 4
        case .lm5: 5
        case .lm6: 6
        case .lm7: 7
        case .lm8: 8
        }
    }

    package var groupSize: Int {
        switch self {
        case .ht1, .ht2: 4
        case .ht3: 2
        default: 1
        }
    }

    package var lutEntries: Int {
        switch self {
        case .ht1, .ht2: 512
        case .ht3: 1024
        case .rtr1, .rtr2, .rtr3, .rtr4: 4096
        default: 1 << bitsPerWeight
        }
    }

    package var hashMultiplier: UInt32 {
        switch self {
        case .ht1, .ht2, .ht3: TrellisSRAMMetalKernels.fibonacciHashMultiplier
        default: 0
        }
    }

    package var isLloydMax: Bool {
        switch self {
        case .lm4, .lm5, .lm6, .lm7, .lm8: true
        default: false
        }
    }

    package var isTrellis: Bool { !isLloydMax }

    package var lutShift: Int {
        switch lutEntries {
        case 512: 23
        case 1024: 22
        case 4096: 20
        default: 32 - (lutEntries.bitWidth - 1)
        }
    }

    package var sramBytes: Int {
        isTrellis ? (lutEntries * groupSize * 2) : (lutEntries * 4)
    }
}

package struct LAMQTrellisLayerSpec {
    package let format: LAMQFormat
    package let inFeatures: Int
    package let outFeatures: Int
    package let signsIn: MLXArray
    package let signsOut: MLXArray?

    package init(
        format: LAMQFormat,
        inFeatures: Int,
        outFeatures: Int,
        signsIn: MLXArray,
        signsOut: MLXArray? = nil
    ) {
        self.format = format
        self.inFeatures = inFeatures
        self.outFeatures = outFeatures
        self.signsIn = signsIn
        self.signsOut = signsOut
    }
}

package struct LAMQTrellisPackedWeights {
    package let codes: MLXArray
    package let scales: MLXArray
    package let lut: MLXArray
    package let bias: MLXArray?

    package init(codes: MLXArray, scales: MLXArray, lut: MLXArray, bias: MLXArray? = nil) {
        self.codes = codes
        self.scales = scales
        self.lut = lut
        self.bias = bias
    }
}

package final class LAMQTrellisLinear: Linear, Quantized {
    package let format: LAMQFormat
    package let outFeatures: Int
    package let inFeatures: Int
    package private(set) var inFactors: SylvesterPaleyRHTFactors
    package private(set) var outFactors: SylvesterPaleyRHTFactors?
    package var useMetalKernel: Bool = true
    private let matvecMeta: MLXArray
    private let denseMeta: MLXArray
    @ParameterInfo(key: "scales") package var scales: MLXArray
    @ParameterInfo(key: "lut") package var lut: MLXArray
    @ParameterInfo(key: "signs_in") package var signsIn: MLXArray
    @ParameterInfo(key: "signs_out") package var signsOut: MLXArray?

    public var groupSize: Int { format.groupSize }
    public var bits: Int { format.bitsPerWeight }
    public var mode: QuantizationMode { .affine }
    public override var shape: (Int, Int) { (outFeatures, inFeatures) }

    package init(packed: LAMQTrellisPackedWeights, spec: LAMQTrellisLayerSpec) {
        let inFact = SylvesterPaleyRHT.factors(dimension: spec.inFeatures, signs: spec.signsIn)
        precondition(inFact != nil, "LAMQTrellisLinear unsupported input dimension \(spec.inFeatures)")
        let outFact = spec.signsOut.flatMap { SylvesterPaleyRHT.factors(dimension: spec.outFeatures, signs: $0) }
        if spec.signsOut != nil {
            precondition(outFact != nil, "LAMQTrellisLinear unsupported output dimension \(spec.outFeatures)")
        }
        self.format = spec.format
        self.inFeatures = spec.inFeatures
        self.outFeatures = spec.outFeatures
        self.inFactors = inFact!
        self.outFactors = outFact
        let mvBlocks = (spec.outFeatures + TrellisSRAMMetalKernels.rowsPerHalfWarp - 1)
            / TrellisSRAMMetalKernels.rowsPerHalfWarp
        let mvNtg = TrellisSRAMMetalKernels.threadgroupCount(blocks: mvBlocks)
        let dnNtg = TrellisSRAMMetalKernels.threadgroupCount(blocks: spec.outFeatures)
        self.matvecMeta = MLXArray([UInt32(spec.outFeatures), UInt32(mvNtg), 0, 0, 0, 0, 0, 0])
        self.denseMeta = MLXArray([UInt32(spec.outFeatures), UInt32(dnNtg), 0, 0, 0, 0, 0, 0])
        self._scales.wrappedValue = packed.scales
        self._lut.wrappedValue = packed.lut
        self._signsIn.wrappedValue = inFact!.signs
        self._signsOut.wrappedValue = outFact?.signs
        super.init(weight: packed.codes, bias: packed.bias)
        eval(matvecMeta, denseMeta)
        freeze()
        train(false)
    }

    @discardableResult
    public override func update(
        parameters: ModuleParameters,
        verify: VerifyUpdate,
        path: [String] = [],
        modulePath: [String] = []
    ) throws -> Self {
        try super.update(parameters: parameters, verify: verify, path: path, modulePath: modulePath)
        if let updatedIn = SylvesterPaleyRHT.factors(dimension: inFeatures, signs: signsIn) {
            inFactors = updatedIn
        }
        if let signsOut, let updatedOut = SylvesterPaleyRHT.factors(dimension: outFeatures, signs: signsOut) {
            outFactors = updatedOut
        }
        return self
    }

    override package func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xRot = rotateInput(x)
        var y = matmulRotated(xRot)
        if let outFactors {
            y = SylvesterPaleyRHT.inverse(y, factors: outFactors, bias: bias, outputDType: x.dtype)
        } else if let bias {
            y = (y.asType(.float32) + bias.asType(.float32)).asType(x.dtype)
        }
        return y.dtype == x.dtype ? y : y.asType(x.dtype)
    }
}

extension LAMQTrellisLinear {
    package static func quantize(
        _ linear: Linear,
        format: LAMQFormat,
        seed: UInt64 = 0,
        outRot: Bool = false
    ) -> LAMQTrellisLinear {
        quantize(weight: linear.weight, bias: linear.bias, format: format, seed: seed, outRot: outRot)
    }

    package static func quantize(
        weight: MLXArray,
        bias: MLXArray? = nil,
        format: LAMQFormat,
        seed: UInt64 = 0,
        outRot: Bool = false
    ) -> LAMQTrellisLinear {
        precondition(weight.ndim == 2)
        let (outFeatures, inFeatures) = (weight.dim(0), weight.dim(1))
        let inFact = SylvesterPaleyRHT.factors(dimension: inFeatures, seed: seed)
        precondition(inFact != nil, "LAMQTrellisLinear unsupported input dimension \(inFeatures)")
        let outFact = outRot ? SylvesterPaleyRHT.factors(dimension: outFeatures, seed: seed ^ 0x517C_C1B7_2722_0A95) : nil
        let rotated = SylvesterPaleyRHT.rotateWeight(weight, inFactors: inFact!, outFactors: outFact)
        let lut: MLXArray
        let codes: MLXArray
        let scales: MLXArray
        if format.isTrellis {
            lut = LAMQCodebook.defaultEMeansLUT(format: format, seed: seed)
            (codes, scales) = LAMQCodebook.quantizeTrellis(rotated, format: format, lut: lut)
        } else {
            lut = MLXArray(LAMQCodebook.defaultLloydMaxLevels(bits: format.bitsPerWeight))
            (codes, scales) = LAMQCodebook.quantizeLloydMax(rotated, bits: format.bitsPerWeight, levels: lut)
        }
        let spec = LAMQTrellisLayerSpec(
            format: format, inFeatures: inFeatures, outFeatures: outFeatures,
            signsIn: inFact!.signs, signsOut: outFact?.signs)
        let packed = LAMQTrellisPackedWeights(codes: codes, scales: scales, lut: lut, bias: bias)
        return LAMQTrellisLinear(packed: packed, spec: spec)
    }

    package func decodedRotatedWeight(dtype: DType = .float32) -> MLXArray {
        if format.isTrellis {
            return TrellisSRAMMetalKernels.dequantizeTrellis(
                codes: weight, scales: scales, lut: lut, format: format, inFeatures: inFeatures, dtype: dtype)
        }
        return TrellisSRAMMetalKernels.dequantizeLloydMax(
            codes: weight, scales: scales, levels: lut, bits: format.bitsPerWeight, inFeatures: inFeatures, dtype: dtype)
    }

    package func decodedWeight(dtype: DType = .float32) -> MLXArray {
        let wRot = decodedRotatedWeight(dtype: .float32)
        return SylvesterPaleyRHT.unrotateWeight(wRot, inFactors: inFactors, outFactors: outFactors, dtype: dtype)
    }

    package func rotateInput(_ x: MLXArray) -> MLXArray {
        precondition(x.ndim > 0 && x.dim(-1) == inFeatures, "LAMQTrellisLinear input shape mismatch")
        return SylvesterPaleyRHT.forward(x, factors: inFactors, outputDType: x.dtype)
    }

    package func matmulRotated(_ xRot: MLXArray) -> MLXArray {
        let tokens = xRot.size / max(1, inFeatures)
        let meta = tokens == 1 ? matvecMeta : denseMeta
        if !useMetalKernel {
            let wRot = format.isTrellis
                ? TrellisSRAMMetalKernels.cpuDequantizeTrellis(
                    codes: weight, scales: scales, lut: lut, format: format, inFeatures: inFeatures, dtype: .float32)
                : TrellisSRAMMetalKernels.cpuDequantizeLloydMax(
                    codes: weight, scales: scales, levels: lut, bits: format.bitsPerWeight, inFeatures: inFeatures, dtype: .float32)
            return matmul(xRot.asType(.float32), wRot.T).asType(xRot.dtype)
        }
        if format.isTrellis {
            return TrellisSRAMMetalKernels.trellisMatmul(
                xRot, codes: weight, scales: scales, lut: lut, format: format, meta: meta)
        }
        return TrellisSRAMMetalKernels.lloydMaxMatmul(
            xRot, codes: weight, scales: scales, levels: lut, bits: format.bitsPerWeight, meta: meta)
    }
}

package enum LAMQCodebook {
    package static func defaultEMeansLUT(format: LAMQFormat, seed: UInt64 = 0) -> MLXArray {
        precondition(format.isTrellis)
        let entries = format.lutEntries
        let g = format.groupSize
        if g == 1 {
            let values = normalQuantiles(count: entries).map(Float16.init)
            return MLXArray(values, [entries])
        }
        var state = seed ^ (UInt64(entries) &* 0x9E37_79B9_7F4A_7C15)
        var flat = [Float16](repeating: 0, count: entries * g)
        for idx in stride(from: 0, to: flat.count, by: 2) {
            let (z0, z1) = boxMullerPair(&state)
            flat[idx] = Float16(z0)
            if idx + 1 < flat.count { flat[idx + 1] = Float16(z1) }
        }
        return MLXArray(flat, [entries, g])
    }

    package static func defaultLloydMaxLevels(bits: Int) -> [Float] {
        precondition((4 ... 8).contains(bits))
        let k = 1 << bits
        let samples = normalQuantiles(count: 4096)
        var centroids = (0 ..< k).map { idx in
            samples[min(samples.count - 1, (idx * samples.count + samples.count / 2) / k)]
        }
        for _ in 0 ..< 24 {
            var sums = [Double](repeating: 0, count: k)
            var counts = [Int](repeating: 0, count: k)
            var cIdx = 0
            for s in samples {
                while cIdx + 1 < k, abs(s - centroids[cIdx + 1]) < abs(s - centroids[cIdx]) {
                    cIdx += 1
                }
                sums[cIdx] += s
                counts[cIdx] += 1
            }
            for i in 0 ..< k where counts[i] > 0 {
                centroids[i] = sums[i] / Double(counts[i])
            }
        }
        return centroids.map(Float.init)
    }

    package static func quantizeLloydMax(
        _ weight: MLXArray,
        bits: Int,
        levels: MLXArray
    ) -> (codes: MLXArray, scales: MLXArray) {
        precondition((4 ... 8).contains(bits) && weight.ndim == 2)
        let wf = weight.asType(.float32)
        let scalesF32 = maximum(sqrt(mean(wf * wf, axis: -1, keepDims: true)), Float(1e-6))
        let scalesF16 = scalesF32.asType(.float16).squeezed(axis: -1)
        let normalized = wf / scalesF16.asType(.float32).expandedDimensions(axis: -1)
        let lv = levels.asType(.float32).reshaped(1, 1, 1 << bits)
        let dist = abs(normalized.expandedDimensions(axis: -1) - lv)
        let indices = argMin(dist, axis: -1)
        let packed = TrellisSRAMMetalKernels.packLloydMaxCodes(indices, bits: bits)
        eval(packed, scalesF16)
        return (packed, scalesF16)
    }

    package static func quantizeTrellis(
        _ weight: MLXArray,
        format: LAMQFormat,
        lut: MLXArray
    ) -> (codes: MLXArray, scales: MLXArray) {
        precondition(format.isTrellis && weight.ndim == 2)
        let (rows, cols) = (weight.dim(0), weight.dim(1))
        let wf = weight.asType(.float32)
        let scalesF16 = maximum(sqrt(mean(wf * wf, axis: -1)), Float(1e-6)).asType(.float16)
        let lutF16 = lut.asType(.float16).asType(.float32).reshaped(-1)
        eval(wf, scalesF16, lutF16)
        let wHost = wf.asArray(Float.self)
        let scaleHost = scalesF16.asType(.float32).asArray(Float.self)
        let lutHost = lutF16.asArray(Float.self)
        let table = decodedStateTable(format: format, lutHost: lutHost)
        let wpr = (cols * format.bitsPerWeight) / 32
        var allWords = [UInt32](repeating: 0, count: rows * wpr)
        for row in 0 ..< rows {
            let invSc = 1.0 / max(1e-6, scaleHost[row])
            let rowNorm = (0 ..< cols).map { wHost[row * cols + $0] * invSc }
            let rowWords = encodeTrellisRow(rowNorm, format: format, table: table, wpr: wpr)
            allWords.replaceSubrange((row * wpr) ..< ((row + 1) * wpr), with: rowWords)
        }
        return (MLXArray(allWords, [rows, wpr]), scalesF16)
    }
}

private struct TrellisBeamState {
    let rowNorm: [Float]
    let table: [Float]
    let b: Int
    let g: Int
    let steps: Int
    let totalBits: Int
    var cost: [Float]
    var nextCost: [Float]
    var backptr: [UInt16]
    var active: [Int]
    var nextActive: [Int]

    init(rowNorm: [Float], format: LAMQFormat, table: [Float]) {
        let g = format.groupSize
        let k = format.bitsPerWeight
        let n = rowNorm.count
        self.rowNorm = rowNorm
        self.table = table
        self.b = g * k
        self.g = g
        self.steps = n / g
        self.totalBits = n * k
        self.cost = [Float](repeating: .infinity, count: 4096)
        self.nextCost = [Float](repeating: .infinity, count: 4096)
        self.backptr = [UInt16](repeating: 0, count: (n / g) * 4096)
        self.active = Array(0 ..< 4096)
        self.nextActive = []
        self.nextActive.reserveCapacity(1024)
        let initCol = n - g
        for s in 0 ..< 4096 {
            self.cost[s] = LAMQCodebook.groupSquaredError(rowNorm, col: initCol, state: s, g: g, table: table)
        }
    }

    mutating func advance(step: Int, maxPrefixes: Int) {
        let col = rowNorm.count - (step + 1) * g
        let validTopBits = max(0, min(b, totalBits - (step * b + 12 - b)))
        let candidates = LAMQCodebook.bestPrefixStates(active: active, cost: cost, b: b, limit: maxPrefixes)
        nextActive.removeAll(keepingCapacity: true)
        let shift = 12 - b
        let rowOffset = step * 4096
        for sPrev in candidates {
            let prevCost = cost[sPrev]
            let baseNext = sPrev >> b
            for nb in 0 ..< (1 << validTopBits) {
                let sNext = baseNext | (nb << shift)
                let cand = prevCost + LAMQCodebook.groupSquaredError(rowNorm, col: col, state: sNext, g: g, table: table)
                if cand < nextCost[sNext] {
                    if nextCost[sNext].isInfinite { nextActive.append(sNext) }
                    nextCost[sNext] = cand
                    backptr[rowOffset + sNext] = UInt16(sPrev)
                }
            }
        }
        for idx in active { cost[idx] = .infinity }
        swap(&cost, &nextCost)
        swap(&active, &nextActive)
    }
}

private extension LAMQCodebook {
    static func decodedStateTable(format: LAMQFormat, lutHost: [Float]) -> [Float] {
        let g = format.groupSize
        let useHash = format.hashMultiplier != 0
        let shift = UInt32(format.lutShift)
        var table = [Float](repeating: 0, count: 4096 * g)
        for s in 0 ..< 4096 {
            let idx = Int(useHash ? ((UInt32(s) &* TrellisSRAMMetalKernels.fibonacciHashMultiplier) >> shift) : UInt32(s))
            for u in 0 ..< g {
                table[s * g + u] = lutHost[idx * g + u]
            }
        }
        return table
    }

    static func encodeTrellisRow(
        _ rowNorm: [Float],
        format: LAMQFormat,
        table: [Float],
        wpr: Int
    ) -> [UInt32] {
        var state = TrellisBeamState(rowNorm: rowNorm, format: format, table: table)
        let maxPrefixes = state.b >= 6 ? 8 : (state.b >= 3 ? 16 : 32)
        for step in 1 ..< state.steps {
            state.advance(step: step, maxPrefixes: maxPrefixes)
        }
        return packViterbiPath(
            cost: state.cost, backptr: state.backptr, steps: state.steps, bitsPerStep: state.b, wpr: wpr)
    }

    static func groupSquaredError(
        _ rowNorm: [Float],
        col: Int,
        state: Int,
        g: Int,
        table: [Float]
    ) -> Float {
        if g == 1 {
            let diff = rowNorm[col] - table[state]
            return diff * diff
        }
        var err: Float = 0
        for u in 0 ..< g {
            let diff = rowNorm[col + u] - table[state * g + u]
            err += diff * diff
        }
        return err
    }

    static func bestPrefixStates(active: [Int], cost: [Float], b: Int, limit: Int) -> [Int] {
        let prefixCount = 1 << max(0, 12 - b)
        var bestState = [Int](repeating: -1, count: prefixCount)
        var usedPrefixes: [Int] = []
        usedPrefixes.reserveCapacity(min(prefixCount, active.count))
        for sPrev in active {
            let c = cost[sPrev]
            guard c.isFinite else { continue }
            let prefix = sPrev >> b
            let cur = bestState[prefix]
            if cur < 0 {
                usedPrefixes.append(prefix)
                bestState[prefix] = sPrev
            } else if c < cost[cur] {
                bestState[prefix] = sPrev
            }
        }
        var states = usedPrefixes.map { bestState[$0] }
        if states.count <= limit { return states }
        states.sort { cost[$0] < cost[$1] }
        return Array(states.prefix(limit))
    }

    static func packViterbiPath(
        cost: [Float],
        backptr: [UInt16],
        steps: Int,
        bitsPerStep: Int,
        wpr: Int
    ) -> [UInt32] {
        let tailBits = min(12, bitsPerStep)
        var cur = 0
        for s in 1 ..< (1 << tailBits) where cost[s] < cost[cur] {
            cur = s
        }
        var words = [UInt32](repeating: 0, count: wpr)
        let mask = UInt32((1 << bitsPerStep) - 1)
        for step in stride(from: steps - 1, through: 0, by: -1) {
            let digit = UInt32(cur) & mask
            let bitPos = step * bitsPerStep
            let wi = bitPos >> 5
            let off = bitPos & 31
            words[wi] |= digit << UInt32(off)
            if off + bitsPerStep > 32, wi + 1 < wpr {
                words[wi + 1] |= digit >> UInt32(32 - off)
            }
            if step > 0 {
                cur = Int(backptr[step * 4096 + cur])
            }
        }
        return words
    }
}

private extension LAMQCodebook {
    static func normalQuantiles(count: Int) -> [Double] {
        (0 ..< count).map { idx in
            inverseNormalCDF((Double(idx) + 0.5) / Double(count))
        }
    }

    static func inverseNormalCDF(_ p: Double) -> Double {
        let a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
        let b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                 6.680131188771972e+01, -1.328068155288572e+01]
        let c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                 -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
        let d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
        let pLow = 0.02425
        if p < pLow {
            let q = (-2.0 * Foundation.log(p)).squareRoot()
            return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
                / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
        }
        if p <= 1.0 - pLow {
            let q = p - 0.5
            let r = q * q
            return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
                / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        }
        let q = (-2.0 * Foundation.log(1.0 - p)).squareRoot()
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
            / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    }

    static func boxMullerPair(_ state: inout UInt64) -> (Double, Double) {
        let u1 = max(1e-7, nextUniform(&state))
        let u2 = nextUniform(&state)
        let r = (-2.0 * Foundation.log(u1)).squareRoot()
        let theta = 2.0 * Double.pi * u2
        return (r * Foundation.cos(theta), r * Foundation.sin(theta))
    }

    static func nextUniform(_ state: inout UInt64) -> Double {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z ^= (z >> 31)
        return Double(z >> 11) * (1.0 / 9_007_199_254_740_992.0)
    }
}
