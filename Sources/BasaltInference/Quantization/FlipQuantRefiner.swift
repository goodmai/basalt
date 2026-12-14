import Foundation
import MLX

public enum FlipQuantFormat: String, Sendable, Equatable, Codable, CaseIterable {
    case affine4, mxfp4, nvfp4

    public static let e2m1SortedLevels: [Float] = [
        -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    ]
    public static let e2m1SortedToNibble: [UInt8] = [15, 14, 13, 12, 11, 10, 9, 0, 1, 2, 3, 4, 5, 6, 7]
    public static let e2m1NibbleToSorted: [UInt8] = [7, 8, 9, 10, 11, 12, 13, 14, 7, 6, 5, 4, 3, 2, 1, 0]
    public static let affine4SortedLevels: [Float] = (0 ..< 16).map(Float.init)

    public var defaultGroupSize: Int { self == .affine4 ? 64 : (self == .mxfp4 ? 32 : 16) }
    public var sortedLevels: [Float] { self == .affine4 ? Self.affine4SortedLevels : Self.e2m1SortedLevels }
    public var usesBias: Bool { self == .affine4 }
    public var maxSortedIndex: Int { self == .affine4 ? 15 : 14 }

    public func decodeSortedIndex(_ index: UInt8) -> Float { sortedLevels[Swift.min(Int(index), sortedLevels.count - 1)] }
    public func decodeNibble(_ nibble: UInt8) -> Float { decodeSortedIndex(sortedIndex(fromNibble: nibble)) }
    public func nibble(fromSortedIndex index: UInt8) -> UInt8 {
        self == .affine4 ? (index & 0x0F) : Self.e2m1SortedToNibble[Swift.min(Int(index), 14)]
    }
    public func sortedIndex(fromNibble nibble: UInt8) -> UInt8 {
        self == .affine4 ? (nibble & 0x0F) : Self.e2m1NibbleToSorted[Int(nibble & 0x0F)]
    }
    public func nearestSortedIndex(for scaledValue: Float) -> UInt8 {
        let safe = scaledValue.isFinite ? scaledValue : 0
        if self == .affine4 { return UInt8(Swift.min(Swift.max(safe.rounded(), 0), 15)) }
        let magIdx = Self.e2m1MagnitudeIndex(Swift.abs(safe))
        return magIdx == 0 ? 7 : (safe < 0 ? UInt8(7 - magIdx) : UInt8(7 + magIdx))
    }
    public func quantizeScale(_ rawScale: Float) -> Float {
        let clamped = Swift.max(rawScale.isFinite ? rawScale : 1e-6, 1e-6)
        if self == .affine4 { return clamped }
        let expVal = Swift.min(Swift.max(Foundation::log2(Double(clamped)).rounded(.down), -126.0), 127.0)
        let pow2 = Foundation::pow(2.0, expVal)
        if self == .mxfp4 { return Float(pow2) }
        let mantissa = Swift.min(Swift.max(((Double(clamped) / pow2 - 1.0) * 8.0).rounded(), 0.0), 7.0)
        return Float(pow2 * (1.0 + mantissa / 8.0))
    }
    public func candidateScales(around rawScale: Float) -> [Float] {
        let center = quantizeScale(rawScale)
        guard self != .affine4 else { return [center] }
        let step: Float = self == .mxfp4 ? 2.0 : 1.125
        var out = [center]
        for q in [quantizeScale(rawScale * step), quantizeScale(rawScale / step)] where !out.contains(q) { out.append(q) }
        return out
    }
    private static func e2m1MagnitudeIndex(_ mag: Float) -> Int {
        (mag > 0.25 ? 1 : 0) + (mag >= 0.75 ? 1 : 0) + (mag > 1.25 ? 1 : 0) + (mag >= 1.75 ? 1 : 0)
            + (mag > 2.5 ? 1 : 0) + (mag >= 3.5 ? 1 : 0) + (mag > 5.0 ? 1 : 0)
    }
}

public struct FlipQuantConfig: Sendable, Equatable, Codable {
    public let groupSize, maxPasses: Int
    public let damping: Float
    public let format: FlipQuantFormat
    public let polishScales, alignScalesToFormat: Bool

    public init(
        groupSize: Int? = nil, maxPasses: Int = 8, damping: Float = 1e-4,
        format: FlipQuantFormat = .affine4, polishScales: Bool = true, alignScalesToFormat: Bool = true
    ) {
        self.format = format
        (self.groupSize, self.maxPasses) = (Swift.max(1, groupSize ?? format.defaultGroupSize), Swift.max(1, maxPasses))
        self.damping = damping.isFinite && damping >= 0 ? damping : 1e-4
        (self.polishScales, self.alignScalesToFormat) = (polishScales, alignScalesToFormat)
    }
}

public struct FlipQuantReport: Sendable, Equatable, Codable {
    public let initialMSE, finalMSE, initialSQNRdB, finalSQNRdB: Float
    public let acceptedFlips, passesRun: Int
    static let empty = FlipQuantReport(initialMSE: 0, finalMSE: 0, initialSQNRdB: 0, finalSQNRdB: 0, acceptedFlips: 0, passesRun: 0)

    public init(initialMSE: Float, finalMSE: Float, initialSQNRdB: Float, finalSQNRdB: Float, acceptedFlips: Int, passesRun: Int) {
        (self.initialMSE, self.finalMSE, self.initialSQNRdB, self.finalSQNRdB) = (initialMSE, finalMSE, initialSQNRdB, finalSQNRdB)
        (self.acceptedFlips, self.passesRun) = (acceptedFlips, passesRun)
    }
}

public struct FlipQuantQuantizedState: Sendable, Equatable {
    public var codes: [UInt8]
    public var scales, zeros: [Float]
    public let outDim, inDim: Int
    public var groupCount: Int { outDim > 0 ? scales.count / outDim : 0 }
    public init(codes: [UInt8], scales: [Float], zeros: [Float], outDim: Int, inDim: Int) {
        (self.codes, self.scales, self.zeros, self.outDim, self.inDim) = (codes, scales, zeros, outDim, inDim)
    }
}

public struct FlipQuantBlockResult: Sendable, Equatable {
    public let codes: [UInt8]
    public let scales, zeros, dequantized: [Float]
    public let report: FlipQuantReport
    public init(codes: [UInt8], scales: [Float], zeros: [Float], dequantized: [Float], report: FlipQuantReport) {
        (self.codes, self.scales, self.zeros, self.dequantized, self.report) = (codes, scales, zeros, dequantized, report)
    }
}

public struct FlipQuantWeightResult {
    public let refinedWeight, codes, scales: MLXArray
    public let zeros: MLXArray?
    public let report: FlipQuantReport
    public init(refinedWeight: MLXArray, codes: MLXArray, scales: MLXArray, zeros: MLXArray?, report: FlipQuantReport) {
        (self.refinedWeight, self.codes, self.scales, self.zeros, self.report) = (refinedWeight, codes, scales, zeros, report)
    }
}

public enum FlipQuantHessian: Sendable, Equatable {
    case identity(dimension: Int)
    case diagonal([Float])
    case dense(dimension: Int, values: [Float])
    case blockCholesky(dimension: Int, blockSize: Int, lowerFactors: [[Float]])

    public var dimension: Int {
        switch self {
        case .identity(let dim), .dense(let dim, _), .blockCholesky(let dim, _, _): dim
        case .diagonal(let diag): diag.count
        }
    }

    public static func fromActivations(_ activations: [Float], samples: Int, inDim: Int, damping: Float = 1e-4) -> FlipQuantHessian {
        guard samples > 0, inDim > 0, activations.count >= samples * inDim else { return .identity(dimension: Swift.max(0, inDim)) }
        let damp = Double(Swift.max(damping.isFinite ? damping : 0, 0))
        let gram = empiricalBlock(activations, samples: samples, inDim: inDim, start: 0, bDim: inDim, damp: damp)
        var values = gram.map { Float($0 / Double(samples)) }
        for i in 0 ..< inDim { values[i * inDim + i] = Swift.max(values[i * inDim + i], 1e-12) }
        return .dense(dimension: inDim, values: values)
    }

    public static func blockCholeskyFromActivations(
        _ activations: [Float], samples: Int, inDim: Int, blockSize: Int, damping: Float = 1e-4
    ) -> FlipQuantHessian {
        let clampedBlock = Swift.max(1, blockSize)
        guard samples > 0, inDim > 0, activations.count >= samples * inDim else { return .identity(dimension: Swift.max(0, inDim)) }
        let (damp, invN) = (Double(Swift.max(damping.isFinite ? damping : 0, 0)), 1.0 / Double(samples))
        var (factors, start) = ([[Float]](), 0)
        while start < inDim {
            let bDim = Swift.min(clampedBlock, inDim - start)
            let block = empiricalBlock(activations, samples: samples, inDim: inDim, start: start, bDim: bDim, damp: damp)
            factors.append(choleskyLower(matrix: block.map { Float($0 * invN) }, dim: bDim))
            start += bDim
        }
        return .blockCholesky(dimension: inDim, blockSize: clampedBlock, lowerFactors: factors)
    }

    public static func choleskyLower(matrix: [Float], dim: Int) -> [Float] {
        guard dim > 0, matrix.count == dim * dim else { return [] }
        for jitter in [0.0, 1e-6, 1e-4, 1e-2, 1.0] {
            if let lower = attemptCholesky(matrix: matrix, dim: dim, jitter: jitter) { return lower }
        }
        return (0 ..< dim * dim).map { $0 % (dim + 1) == 0 ? 1.0 : 0.0 }
    }

    private static func empiricalBlock(_ activations: [Float], samples: Int, inDim: Int, start: Int, bDim: Int, damp: Double) -> [Double] {
        var gram = [Double](repeating: 0, count: bDim * bDim)
        for t in 0 ..< samples {
            let base = t * inDim + start
            for i in 0 ..< bDim where activations[base + i].isFinite && activations[base + i] != 0 {
                let xi = Double(activations[base + i])
                for j in i ..< bDim where activations[base + j].isFinite { gram[i * bDim + j] += xi * Double(activations[base + j]) }
            }
        }
        for i in 0 ..< bDim {
            gram[i * bDim + i] += damp * Double(samples)
            for j in (i + 1) ..< bDim { gram[j * bDim + i] = gram[i * bDim + j] }
        }
        return gram
    }

    private static func attemptCholesky(matrix: [Float], dim: Int, jitter: Double) -> [Float]? {
        var lower = [Double](repeating: 0, count: dim * dim)
        for i in 0 ..< dim {
            for j in 0 ... i {
                let sum = (0 ..< j).reduce(0.0) { $0 + lower[i * dim + $1] * lower[j * dim + $1] }
                let sym = 0.5 * (Double(matrix[i * dim + j]) + Double(matrix[j * dim + i]))
                if i == j {
                    guard sym + jitter - sum > 1e-12 else { return nil }
                    lower[i * dim + j] = (sym + jitter - sum).squareRoot()
                } else {
                    lower[i * dim + j] = (sym - sum) / lower[j * dim + j]
                }
            }
        }
        return lower.map(Float.init)
    }
}

private struct PreparedHessian {
    enum Storage { case diagonal, dense([Double]), blockDiagonal(blockSize: Int, blocks: [[Double]]) }
    let dim: Int
    let diag: [Double]
    let storage: Storage

    init(_ hessian: FlipQuantHessian, dim: Int) {
        self.dim = dim
        switch hessian {
        case .diagonal(let values):
            self.diag = (0 ..< dim).map { Swift.max($0 < values.count && values[$0].isFinite ? Double(values[$0]) : 1.0, 1e-12) }
            self.storage = .diagonal
        case .dense(let n, let values) where n == dim && values.count == dim * dim:
            let (d, sym) = Self.symmetrizeDense(values, dim: dim)
            (self.diag, self.storage) = (d, .dense(sym))
        case .blockCholesky(let n, let blockSize, let factors) where n == dim && blockSize > 0:
            let (d, blocks) = Self.reconstructBlocks(dim: dim, blockSize: blockSize, factors: factors)
            (self.diag, self.storage) = (d, .blockDiagonal(blockSize: blockSize, blocks: blocks))
        default:
            (self.diag, self.storage) = ([Double](repeating: 1.0, count: dim), .diagonal)
        }
    }

    private static func symmetrizeDense(_ values: [Float], dim: Int) -> ([Double], [Double]) {
        var (sym, d) = ([Double](repeating: 0, count: dim * dim), [Double](repeating: 1.0, count: dim))
        for i in 0 ..< dim {
            d[i] = Swift.max(values[i * dim + i].isFinite ? Double(values[i * dim + i]) : 1.0, 1e-12)
            sym[i * dim + i] = d[i]
            for j in (i + 1) ..< dim {
                let avg = 0.5 * (Double(values[i * dim + j]) + Double(values[j * dim + i]))
                let clean = avg.isFinite ? avg : 0
                (sym[i * dim + j], sym[j * dim + i]) = (clean, clean)
            }
        }
        return (d, sym)
    }

    private static func reconstructBlocks(dim: Int, blockSize: Int, factors: [[Float]]) -> ([Double], [[Double]]) {
        var (diag, blocks, start, blockIdx) = ([Double](repeating: 1.0, count: dim), [[Double]](), 0, 0)
        while start < dim {
            let bDim = Swift.min(blockSize, dim - start)
            let block = multiplyLowerTranspose(factor: blockIdx < factors.count ? factors[blockIdx] : [], bDim: bDim)
            for r in 0 ..< bDim { diag[start + r] = block[r * bDim + r] }
            blocks.append(block)
            (start, blockIdx) = (start + bDim, blockIdx + 1)
        }
        return (diag, blocks)
    }

    private static func multiplyLowerTranspose(factor: [Float], bDim: Int) -> [Double] {
        guard factor.count == bDim * bDim else {
            return (0 ..< bDim * bDim).map { $0 % (bDim + 1) == 0 ? 1.0 : 0.0 }
        }
        var block = [Double](repeating: 0, count: bDim * bDim)
        for r in 0 ..< bDim {
            for c in 0 ... r {
                let sum = (0 ... c).reduce(0.0) { $0 + Double(factor[r * bDim + $1]) * Double(factor[c * bDim + $1]) }
                (block[r * bDim + c], block[c * bDim + r]) = (sum, sum)
            }
            block[r * bDim + r] = Swift.max(block[r * bDim + r], 1e-12)
        }
        return block
    }

    func multiply(_ vector: [Double], into out: inout [Double]) {
        switch storage {
        case .diagonal: for i in 0 ..< dim { out[i] = diag[i] * vector[i] }
        case .dense(let matrix):
            for i in 0 ..< dim { out[i] = (0 ..< dim).reduce(0.0) { $0 + matrix[i * dim + $1] * vector[$1] } }
        case .blockDiagonal(let blockSize, let blocks):
            for (bIdx, block) in blocks.enumerated() {
                let (start, bDim) = (bIdx * blockSize, Swift.min(blockSize, dim - bIdx * blockSize))
                for r in 0 ..< bDim {
                    out[start + r] = (0 ..< bDim).reduce(0.0) { $0 + block[r * bDim + $1] * vector[start + $1] }
                }
            }
        }
    }

    func addScaledColumn(index j: Int, delta: Double, into g: inout [Double]) {
        switch storage {
        case .diagonal: g[j] += delta * diag[j]
        case .dense(let matrix): for k in 0 ..< dim { g[k] += delta * matrix[j * dim + k] }
        case .blockDiagonal(let blockSize, let blocks):
            let (bIdx, start) = (j / blockSize, (j / blockSize) * blockSize)
            let bDim = Swift.min(blockSize, dim - start)
            for k in 0 ..< bDim { g[start + k] += delta * blocks[bIdx][(j - start) * bDim + k] }
        }
    }

    func entry(row i: Int, col j: Int) -> Double {
        switch storage {
        case .diagonal: return i == j ? diag[i] : 0.0
        case .dense(let matrix): return matrix[i * dim + j]
        case .blockDiagonal(let blockSize, let blocks):
            let bI = i / blockSize
            guard bI == j / blockSize else { return 0.0 }
            let (start, bDim) = (bI * blockSize, Swift.min(blockSize, dim - bI * blockSize))
            return blocks[bI][(i - start) * bDim + (j - start)]
        }
    }

    func quadraticForm(_ vector: [Double]) -> Double {
        var hv = [Double](repeating: 0, count: dim)
        multiply(vector, into: &hv)
        return Swift.max((0 ..< dim).reduce(0.0) { $0 + vector[$1] * hv[$1] }, 0.0)
    }
}

public enum FlipQuantRefiner {
    public static func quantizeInitial(weights: [Float], outDim: Int, inDim: Int, config: FlipQuantConfig = FlipQuantConfig()) -> FlipQuantQuantizedState {
        guard outDim > 0, inDim > 0, weights.count == outDim * inDim else {
            return FlipQuantQuantizedState(codes: [], scales: [], zeros: [], outDim: 0, inDim: 0)
        }
        let (groupSize, groupCount) = (config.groupSize, (inDim + config.groupSize - 1) / config.groupSize)
        var (codes, scales, zeros) = ([UInt8](repeating: 0, count: outDim * inDim), [Float](repeating: 1.0, count: outDim * groupCount), [Float](repeating: 0.0, count: outDim * groupCount))
        for row in 0 ..< outDim {
            let (rowBase, scaleBase) = (row * inDim, row * groupCount)
            for g in 0 ..< groupCount {
                let (start, end) = (g * groupSize, Swift.min(inDim, (g + 1) * groupSize))
                let pair = initialGroupParameters(weights: weights, range: (rowBase + start) ..< (rowBase + end), format: config.format)
                (scales[scaleBase + g], zeros[scaleBase + g]) = (pair.scale, pair.zero)
                for col in start ..< end {
                    let clean = weights[rowBase + col].isFinite ? weights[rowBase + col] : 0
                    codes[rowBase + col] = config.format.nibble(fromSortedIndex: config.format.nearestSortedIndex(for: (clean - pair.zero) / pair.scale))
                }
            }
        }
        return FlipQuantQuantizedState(codes: codes, scales: scales, zeros: zeros, outDim: outDim, inDim: inDim)
    }

    public static func dequantize(_ state: FlipQuantQuantizedState, config: FlipQuantConfig) -> [Float] {
        guard state.outDim > 0, state.inDim > 0, state.codes.count == state.outDim * state.inDim, state.groupCount > 0 else { return [] }
        var out = [Float](repeating: 0, count: state.outDim * state.inDim)
        for row in 0 ..< state.outDim {
            let (rowBase, scaleBase) = (row * state.inDim, row * state.groupCount)
            for col in 0 ..< state.inDim {
                let g = Swift.min(col / config.groupSize, state.groupCount - 1)
                let zero = config.format.usesBias ? state.zeros[scaleBase + g] : 0
                out[rowBase + col] = config.format.decodeNibble(state.codes[rowBase + col]) * state.scales[scaleBase + g] + zero
            }
        }
        return out
    }

    public static func refineBlock(weights: [Float], outDim: Int, inDim: Int, hessian: FlipQuantHessian? = nil, config: FlipQuantConfig = FlipQuantConfig()) -> FlipQuantBlockResult {
        refineBlock(weights: weights, initial: quantizeInitial(weights: weights, outDim: outDim, inDim: inDim, config: config), hessian: hessian, config: config)
    }

    public static func refineBlock(weights: [Float], initial: FlipQuantQuantizedState, hessian: FlipQuantHessian? = nil, config: FlipQuantConfig = FlipQuantConfig()) -> FlipQuantBlockResult {
        let (outDim, inDim) = (initial.outDim, initial.inDim)
        guard outDim > 0, inDim > 0, weights.count == outDim * inDim, initial.codes.count == outDim * inDim else {
            return FlipQuantBlockResult(codes: [], scales: [], zeros: [], dequantized: [], report: .empty)
        }
        let prepared = PreparedHessian(hessian ?? .identity(dimension: inDim), dim: inDim)
        let (initLoss, signalEnergy) = totalEnergy(weights: weights, quantized: dequantize(initial, config: config), outDim: outDim, prepared: prepared)
        var (state, totalFlips, maxPassesRun) = (initial, 0, 0)
        for row in 0 ..< outDim {
            let stats = refineRow(row: row, weights: weights, state: &state, prepared: prepared, config: config)
            (totalFlips, maxPassesRun) = (totalFlips + stats.flips, Swift.max(maxPassesRun, stats.passes))
        }
        let finalDeq = dequantize(state, config: config)
        let finalLoss = totalEnergy(weights: weights, quantized: finalDeq, outDim: outDim, prepared: prepared).noise
        let elemCount = Double(outDim * inDim)
        let report = FlipQuantReport(
            initialMSE: Float(initLoss / elemCount), finalMSE: Float(finalLoss / elemCount),
            initialSQNRdB: computeSQNRdB(signal: signalEnergy, noise: initLoss),
            finalSQNRdB: computeSQNRdB(signal: signalEnergy, noise: finalLoss),
            acceptedFlips: totalFlips, passesRun: maxPassesRun)
        return FlipQuantBlockResult(codes: state.codes, scales: state.scales, zeros: state.zeros, dequantized: finalDeq, report: report)
    }

    public static func refineWeight(_ weight: MLXArray, calibrationActivations: MLXArray? = nil, config: FlipQuantConfig = FlipQuantConfig()) -> FlipQuantWeightResult {
        guard weight.ndim == 2, weight.dim(0) > 0, weight.dim(1) > 0 else {
            let rows = Swift.max(1, weight.ndim > 0 ? weight.dim(0) : 1)
            return FlipQuantWeightResult(
                refinedWeight: weight, codes: MLXArray.zeros(weight.shape, dtype: .uint8),
                scales: MLXArray.zeros([rows, 1], dtype: .float32),
                zeros: config.format.usesBias ? MLXArray.zeros([rows, 1], dtype: .float32) : nil, report: .empty)
        }
        let (outDim, inDim) = (weight.dim(0), weight.dim(1))
        let wFlat = contiguous(weight.asType(.float32)).reshaped([-1])
        eval(wFlat)
        let hessian = buildMLXHessian(calibrationActivations, inDim: inDim, damping: config.damping)
        let block = refineBlock(weights: wFlat.asArray(Float.self), outDim: outDim, inDim: inDim, hessian: hessian, config: config)
        let groupCount = (inDim + config.groupSize - 1) / config.groupSize
        return FlipQuantWeightResult(
            refinedWeight: MLXArray(block.dequantized, [outDim, inDim]), codes: MLXArray(block.codes, [outDim, inDim]),
            scales: MLXArray(block.scales, [outDim, groupCount]),
            zeros: config.format.usesBias ? MLXArray(block.zeros, [outDim, groupCount]) : nil, report: block.report)
    }

    public static func weightedLoss(weights: [Float], quantized: [Float], outDim: Int, hessian: FlipQuantHessian) -> Float {
        Float(energyFor(weights: weights, quantized: quantized, outDim: outDim, hessian: hessian)?.noise ?? 0)
    }
    public static func sqnrDB(weights: [Float], quantized: [Float], outDim: Int, hessian: FlipQuantHessian) -> Float {
        guard let e = energyFor(weights: weights, quantized: quantized, outDim: outDim, hessian: hessian) else { return 0 }
        return computeSQNRdB(signal: e.signal, noise: e.noise)
    }
    public static func isValidCodebookRepresentation(dequantized: [Float], state: FlipQuantQuantizedState, config: FlipQuantConfig, tolerance: Float = 1e-5) -> Bool {
        let expected = dequantize(state, config: config)
        guard expected.count == dequantized.count, state.codes.count == dequantized.count else { return false }
        return dequantized.indices.allSatisfy { state.codes[$0] <= 15 && Swift.abs(dequantized[$0] - expected[$0]) <= tolerance }
    }
}

extension FlipQuantRefiner {
    private struct ScalePair { let scale, zero: Float }
    private struct RowWorkspace { var sortedCodes: [UInt8]; var r, g: [Double] }
    private struct RowContext { let scaleBase, groupCount: Int; let prepared: PreparedHessian; let config: FlipQuantConfig }

    private static func energyFor(weights: [Float], quantized: [Float], outDim: Int, hessian: FlipQuantHessian) -> (noise: Double, signal: Double)? {
        let inDim = hessian.dimension
        guard outDim > 0, inDim > 0, weights.count == outDim * inDim, quantized.count == outDim * inDim else { return nil }
        return totalEnergy(weights: weights, quantized: quantized, outDim: outDim, prepared: PreparedHessian(hessian, dim: inDim))
    }

    private static func initialGroupParameters(weights: [Float], range: Range<Int>, format: FlipQuantFormat) -> ScalePair {
        if format.usesBias {
            var (lo, hi) = (Float.infinity, -Float.infinity)
            for idx in range where weights[idx].isFinite { (lo, hi) = (Swift.min(lo, weights[idx]), Swift.max(hi, weights[idx])) }
            return ScalePair(scale: hi - lo > 1e-8 ? (hi - lo) / 15.0 : 1e-6, zero: lo.isFinite ? lo : 0)
        }
        let maxAbs = range.reduce(Float(0)) { Swift.max($0, weights[$1].isFinite ? Swift.abs(weights[$1]) : 0) }
        return ScalePair(scale: maxAbs > 0 ? format.quantizeScale(maxAbs / 6.0) : 1e-6, zero: 0)
    }

    private static func buildMLXHessian(_ activations: MLXArray?, inDim: Int, damping: Float) -> FlipQuantHessian {
        guard let activations, activations.ndim >= 1, activations.size > 0, activations.dim(-1) == inDim else { return .identity(dimension: inDim) }
        let flat = activations.asType(.float32).reshaped([-1, inDim])
        guard flat.dim(0) > 0 else { return .identity(dimension: inDim) }
        let gram = MLX.matmul(flat.transposed(), flat) * (Float(1.0) / Float(flat.dim(0)))
        let sym = Float(0.5) * (gram + gram.transposed()) + MLX.eye(inDim, dtype: .float32) * Swift.max(damping.isFinite ? damping : 0, 0)
        let packed = contiguous(sym).reshaped([-1])
        eval(packed)
        return .dense(dimension: inDim, values: packed.asArray(Float.self))
    }

    private static func totalEnergy(weights: [Float], quantized: [Float], outDim: Int, prepared: PreparedHessian) -> (noise: Double, signal: Double) {
        let inDim = prepared.dim
        var (noise, signal) = (0.0, 0.0)
        var (wRow, rRow) = ([Double](repeating: 0, count: inDim), [Double](repeating: 0, count: inDim))
        for row in 0 ..< outDim {
            let base = row * inDim
            for col in 0 ..< inDim {
                let (w, q) = (weights[base + col].isFinite ? Double(weights[base + col]) : 0, quantized[base + col].isFinite ? Double(quantized[base + col]) : 0)
                (wRow[col], rRow[col]) = (w, q - w)
            }
            (noise, signal) = (noise + prepared.quadraticForm(rRow), signal + prepared.quadraticForm(wRow))
        }
        return (noise, signal)
    }

    private static func computeSQNRdB(signal: Double, noise: Double) -> Float {
        signal.isFinite && signal > 0 ? Float(10.0 * Foundation::log10(signal / Swift.max(noise, 1e-20))) : 0
    }

    private static func refineRow(row: Int, weights: [Float], state: inout FlipQuantQuantizedState, prepared: PreparedHessian, config: FlipQuantConfig) -> (flips: Int, passes: Int) {
        let (inDim, rowBase, groupCount) = (state.inDim, row * state.inDim, state.groupCount)
        let ctx = RowContext(scaleBase: row * groupCount, groupCount: groupCount, prepared: prepared, config: config)
        var ws = makeRowWorkspace(rowBase: rowBase, weights: weights, state: state, ctx: ctx)
        var (totalFlips, passesRun) = (0, 0)
        for _ in 0 ..< config.maxPasses {
            passesRun += 1
            let flips = sweepCoordinates(scales: state.scales, ws: &ws, ctx: ctx)
            totalFlips += flips
            let polished = config.polishScales ? polishRowScales(state: &state, ws: &ws, ctx: ctx) : 0
            if flips == 0 && polished == 0 { break }
            prepared.multiply(ws.r, into: &ws.g)
        }
        for col in 0 ..< inDim { state.codes[rowBase + col] = config.format.nibble(fromSortedIndex: ws.sortedCodes[col]) }
        return (totalFlips, passesRun)
    }

    private static func makeRowWorkspace(rowBase: Int, weights: [Float], state: FlipQuantQuantizedState, ctx: RowContext) -> RowWorkspace {
        let inDim = state.inDim
        var (sortedCodes, r, g) = ([UInt8](repeating: 0, count: inDim), [Double](repeating: 0, count: inDim), [Double](repeating: 0, count: inDim))
        for col in 0 ..< inDim {
            let sIdx = ctx.config.format.sortedIndex(fromNibble: state.codes[rowBase + col])
            sortedCodes[col] = sIdx
            let gIdx = Swift.min(col / ctx.config.groupSize, ctx.groupCount - 1)
            let zero = ctx.config.format.usesBias ? state.zeros[ctx.scaleBase + gIdx] : 0
            let wHat = ctx.config.format.decodeSortedIndex(sIdx) * state.scales[ctx.scaleBase + gIdx] + zero
            r[col] = Double(wHat) - Double(weights[rowBase + col].isFinite ? weights[rowBase + col] : 0)
        }
        ctx.prepared.multiply(r, into: &g)
        return RowWorkspace(sortedCodes: sortedCodes, r: r, g: g)
    }

    private static func sweepCoordinates(scales: [Float], ws: inout RowWorkspace, ctx: RowContext) -> Int {
        let maxIdx = ctx.config.format.maxSortedIndex
        var flips = 0
        for col in 0 ..< ctx.prepared.dim {
            let curIdx = Int(ws.sortedCodes[col])
            let scale = Double(scales[ctx.scaleBase + Swift.min(col / ctx.config.groupSize, ctx.groupCount - 1)])
            let curVal = Double(ctx.config.format.decodeSortedIndex(UInt8(curIdx)))
            let (hjj, gj) = (ctx.prepared.diag[col], ws.g[col])
            var (bestIdx, bestDelta, bestDeltaJ) = (curIdx, 0.0, 0.0)
            for nextIdx in [curIdx - 1, curIdx + 1] where nextIdx >= 0 && nextIdx <= maxIdx {
                let d = (Double(ctx.config.format.decodeSortedIndex(UInt8(nextIdx))) - curVal) * scale
                let dj = hjj * d * d + 2.0 * d * gj
                if dj < bestDeltaJ { (bestIdx, bestDelta, bestDeltaJ) = (nextIdx, d, dj) }
            }
            if bestIdx != curIdx && bestDeltaJ < -1e-10 * Swift.max(1.0, Swift.abs(hjj * bestDelta * bestDelta)) {
                (ws.sortedCodes[col], ws.r[col]) = (UInt8(bestIdx), ws.r[col] + bestDelta)
                ctx.prepared.addScaledColumn(index: col, delta: bestDelta, into: &ws.g)
                flips += 1
            }
        }
        return flips
    }
}

extension FlipQuantRefiner {
    private static func polishRowScales(state: inout FlipQuantQuantizedState, ws: inout RowWorkspace, ctx: RowContext) -> Int {
        (0 ..< ctx.groupCount).reduce(0) { acc, gIdx in
            let range = (gIdx * ctx.config.groupSize) ..< Swift.min(state.inDim, (gIdx + 1) * ctx.config.groupSize)
            let slot = ctx.scaleBase + gIdx
            return acc + (ctx.config.format.usesBias
                ? applyAffinePolish(slot: slot, range: range, state: &state, ws: &ws, ctx: ctx)
                : applySymmetricPolish(slot: slot, range: range, state: &state, ws: &ws, ctx: ctx))
        }
    }

    private static func applyAffinePolish(slot: Int, range: Range<Int>, state: inout FlipQuantQuantizedState, ws: inout RowWorkspace, ctx: RowContext) -> Int {
        let (a11, a12, a22, b1, b2) = groupQuadraticTerms(range: range, ws: ws, ctx: ctx)
        let det = a11 * a22 - a12 * a12
        var (dS, dZ) = (0.0, 0.0)
        if det > 1e-18 * Swift.max(1.0, a11 * a22) {
            (dS, dZ) = ((-a22 * b1 + a12 * b2) / det, (a12 * b1 - a11 * b2) / det)
        } else if a22 > 1e-18 { dZ = -b2 / a22 } else { return 0 }
        let (oldScale, oldZero) = (state.scales[slot], state.zeros[slot])
        let rawScale = Double(oldScale) + dS
        let cand = rawScale < 1e-6
            ? ScalePair(scale: 1e-6, zero: Float(Double(oldZero) + (a22 > 1e-18 ? -(b2 + a12 * (1e-6 - Double(oldScale))) / a22 : 0)))
            : ScalePair(scale: Float(rawScale), zero: Float(Double(oldZero) + dZ))
        return commitScale(slot: slot, range: range, candidate: cand, state: &state, ws: &ws, ctx: ctx)
    }

    private static func applySymmetricPolish(slot: Int, range: Range<Int>, state: inout FlipQuantQuantizedState, ws: inout RowWorkspace, ctx: RowContext) -> Int {
        let (a11, _, _, b1, _) = groupQuadraticTerms(range: range, ws: ws, ctx: ctx)
        guard a11 > 1e-18 else { return 0 }
        let oldScale = state.scales[slot]
        let optimal = Float(Swift.max(Double(oldScale) - b1 / a11, 1e-6))
        let candidates = ctx.config.alignScalesToFormat ? ctx.config.format.candidateScales(around: optimal) : [optimal]
        var (bestScale, bestDeltaJ) = (oldScale, 0.0)
        for cand in candidates where cand != oldScale {
            let dj = evaluateGroupCandidate(range: range, oldPair: ScalePair(scale: oldScale, zero: 0), newPair: ScalePair(scale: cand, zero: 0), ws: ws, ctx: ctx).deltaJ
            if dj < bestDeltaJ { (bestScale, bestDeltaJ) = (cand, dj) }
        }
        guard bestScale != oldScale, bestDeltaJ < -1e-10 else { return 0 }
        return commitScale(slot: slot, range: range, candidate: ScalePair(scale: bestScale, zero: 0), state: &state, ws: &ws, ctx: ctx)
    }

    private static func groupQuadraticTerms(range: Range<Int>, ws: RowWorkspace, ctx: RowContext) -> (Double, Double, Double, Double, Double) {
        let (start, len) = (range.lowerBound, range.count)
        let u = (0 ..< len).map { Double(ctx.config.format.decodeSortedIndex(ws.sortedCodes[start + $0])) }
        var (b1, b2, a11, a12, a22) = (0.0, 0.0, 0.0, 0.0, 0.0)
        for i in 0 ..< len {
            (b1, b2) = (b1 + u[i] * ws.g[start + i], b2 + ws.g[start + i])
            for j in 0 ..< len {
                let h = ctx.prepared.entry(row: start + i, col: start + j)
                (a11, a12, a22) = (a11 + u[i] * u[j] * h, a12 + u[i] * h, a22 + h)
            }
        }
        return (a11, a12, a22, b1, b2)
    }

    private static func evaluateGroupCandidate(range: Range<Int>, oldPair: ScalePair, newPair: ScalePair, ws: RowWorkspace, ctx: RowContext) -> (deltas: [Double], deltaJ: Double) {
        let (start, len) = (range.lowerBound, range.count)
        var (deltas, linear, quad) = ([Double](repeating: 0, count: len), 0.0, 0.0)
        for i in 0 ..< len {
            let level = ctx.config.format.decodeSortedIndex(ws.sortedCodes[start + i])
            deltas[i] = Double(level * newPair.scale + newPair.zero) - Double(level * oldPair.scale + oldPair.zero)
            linear += deltas[i] * ws.g[start + i]
        }
        for i in 0 ..< len where deltas[i] != 0 {
            for j in 0 ..< len where deltas[j] != 0 { quad += deltas[i] * deltas[j] * ctx.prepared.entry(row: start + i, col: start + j) }
        }
        return (deltas, quad + 2.0 * linear)
    }

    private static func commitScale(slot: Int, range: Range<Int>, candidate: ScalePair, state: inout FlipQuantQuantizedState, ws: inout RowWorkspace, ctx: RowContext) -> Int {
        guard candidate.scale.isFinite, candidate.scale > 0, candidate.zero.isFinite else { return 0 }
        let oldPair = ScalePair(scale: state.scales[slot], zero: ctx.config.format.usesBias ? state.zeros[slot] : 0)
        let (deltas, deltaJ) = evaluateGroupCandidate(range: range, oldPair: oldPair, newPair: candidate, ws: ws, ctx: ctx)
        guard deltaJ < -1e-10 else { return 0 }
        state.scales[slot] = candidate.scale
        if ctx.config.format.usesBias { state.zeros[slot] = candidate.zero }
        for i in 0 ..< deltas.count where deltas[i] != 0 {
            ws.r[range.lowerBound + i] += deltas[i]
            ctx.prepared.addScaledColumn(index: range.lowerBound + i, delta: deltas[i], into: &ws.g)
        }
        return 1
    }
}
