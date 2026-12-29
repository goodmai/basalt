import Foundation

public enum ScaleQ158Error: Error, Sendable, Equatable, LocalizedError {
    case invalidConfig(String)
    case invalidDimensions(rows: Int, cols: Int, groupSize: Int)
    case invalidTritValue(Int8)
    case invalidPackedByte(UInt8, index: Int)
    case invalidLength(expected: Int, actual: Int)
    case nonFiniteValue(String)

    public var errorDescription: String? {
        switch self {
        case .invalidConfig(let reason): "ScaleQ-1.58 invalid configuration: \(reason)"
        case .invalidDimensions(let r, let c, let g): "ScaleQ-1.58 invalid dimensions [\(r), \(c)] for groupSize \(g)"
        case .invalidTritValue(let v): "ScaleQ-1.58 trit value \(v) out of {-1, 0, +1}"
        case .invalidPackedByte(let b, let i): "ScaleQ-1.58 packed byte \(b) at index \(i) exceeds 242"
        case .invalidLength(let expected, let actual): "ScaleQ-1.58 expected length \(expected), got \(actual)"
        case .nonFiniteValue(let label): "ScaleQ-1.58 encountered non-finite value in \(label)"
        }
    }
}

public enum AYOTSegment: String, Sendable, Codable, Equatable, CaseIterable {
    case chainOfThought
    case answer
}

public struct AYOTCalibrationSample: Sendable, Codable, Equatable {
    public let channelEnergies: [Double]
    public let segment: AYOTSegment
    public let tokenCount: Int

    public init(channelEnergies: [Double], segment: AYOTSegment, tokenCount: Int = 1) {
        self.channelEnergies = channelEnergies
        self.segment = segment
        self.tokenCount = tokenCount
    }
}

public struct ScaleQ158Config: Sendable, Codable, Equatable {
    public let groupSize: Int
    public let minGroupSize: Int
    public let cotWeight: Double
    public let answerWeight: Double
    public let thresholdRatio: Double
    public let scaleFloor: Double

    public static let standard = ScaleQ158Config(unchecked: (128, 16, 1.0, 2.0, 0.5, 1e-8))

    private init(unchecked values: (Int, Int, Double, Double, Double, Double)) {
        self.groupSize = values.0
        self.minGroupSize = values.1
        self.cotWeight = values.2
        self.answerWeight = values.3
        self.thresholdRatio = values.4
        self.scaleFloor = values.5
    }

    public init(
        groupSize: Int = 128,
        minGroupSize: Int = 16,
        cotWeight: Double = 1.0,
        answerWeight: Double = 2.0,
        thresholdRatio: Double = 0.5,
        scaleFloor: Double = 1e-8
    ) throws(ScaleQ158Error) {
        self.groupSize = groupSize
        self.minGroupSize = minGroupSize
        self.cotWeight = cotWeight
        self.answerWeight = answerWeight
        self.thresholdRatio = thresholdRatio
        self.scaleFloor = scaleFloor
        try validate()
    }

    public func validate() throws(ScaleQ158Error) {
        guard minGroupSize >= 1, groupSize >= minGroupSize else {
            throw .invalidConfig("groupSize \(groupSize) must satisfy groupSize >= minGroupSize \(minGroupSize) >= 1")
        }
        guard cotWeight.isFinite, cotWeight >= 0, answerWeight.isFinite, answerWeight >= 0, cotWeight + answerWeight > 0 else {
            throw .invalidConfig("cotWeight \(cotWeight) and answerWeight \(answerWeight) must be finite, >= 0, with positive sum")
        }
        guard thresholdRatio.isFinite, thresholdRatio > 0, thresholdRatio < 1 else {
            throw .invalidConfig("thresholdRatio \(thresholdRatio) must be in (0, 1)")
        }
        guard scaleFloor.isFinite, scaleFloor > 0 else {
            throw .invalidConfig("scaleFloor \(scaleFloor) must be finite and > 0")
        }
    }
}

public enum RelaxQATScheduleKind: String, Sendable, Codable, Equatable, CaseIterable {
    case cosine
    case linear
}

public struct RelaxQATStepState: Sendable, Codable, Equatable {
    public let step: Int
    public let tau: Double
    public let alpha: Double
    public let isHard: Bool

    public init(step: Int, tau: Double, alpha: Double, isHard: Bool) {
        self.step = step
        self.tau = tau
        self.alpha = alpha
        self.isHard = isHard
    }
}

public struct RelaxQATSchedule: Sendable, Codable, Equatable {
    public let totalSteps: Int
    public let warmupSteps: Int
    public let initialTau: Double
    public let finalTau: Double
    public let kind: RelaxQATScheduleKind

    public static let standard = RelaxQATSchedule(unchecked: (1000, 0, 1.0, 0.0, .cosine))

    private init(unchecked values: (Int, Int, Double, Double, RelaxQATScheduleKind)) {
        self.totalSteps = values.0
        self.warmupSteps = values.1
        self.initialTau = values.2
        self.finalTau = values.3
        self.kind = values.4
    }

    public init(
        totalSteps: Int = 1000,
        warmupSteps: Int = 0,
        initialTau: Double = 1.0,
        finalTau: Double = 0.0,
        kind: RelaxQATScheduleKind = .cosine
    ) throws(ScaleQ158Error) {
        self.totalSteps = totalSteps
        self.warmupSteps = warmupSteps
        self.initialTau = initialTau
        self.finalTau = finalTau
        self.kind = kind
        try validate()
    }

    public func validate() throws(ScaleQ158Error) {
        guard totalSteps >= 1, warmupSteps >= 0, warmupSteps < totalSteps else {
            throw .invalidConfig("warmupSteps \(warmupSteps) and totalSteps \(totalSteps) must satisfy 0 <= warmup < total")
        }
        guard initialTau.isFinite, initialTau > 0 else {
            throw .invalidConfig("initialTau must be finite and > 0, got \(initialTau)")
        }
        guard finalTau.isFinite, finalTau >= 0, finalTau < initialTau else {
            throw .invalidConfig("finalTau \(finalTau) must be finite and in [0, initialTau \(initialTau))")
        }
    }

    public func state(at step: Int) -> RelaxQATStepState {
        if step <= 0 { return RelaxQATStepState(step: 0, tau: initialTau, alpha: 0.0, isHard: false) }
        if step <= warmupSteps { return RelaxQATStepState(step: step, tau: initialTau, alpha: 0.0, isHard: false) }
        if step >= totalSteps { return RelaxQATStepState(step: step, tau: finalTau, alpha: 1.0, isHard: true) }
        let progress = Double(step - warmupSteps) / Double(totalSteps - warmupSteps)
        let blend: Double = switch kind {
        case .cosine: 0.5 * (1.0 - Foundation.cos(Double.pi * progress))
        case .linear: progress
        }
        return RelaxQATStepState(step: step, tau: initialTau + (finalTau - initialTau) * blend, alpha: blend, isHard: false)
    }

    public func tau(at step: Int) -> Double { state(at: step).tau }
    public func alpha(at step: Int) -> Double { state(at: step).alpha }
    public func isHard(at step: Int) -> Bool { state(at: step).isHard }
}

public struct ScaleQ158PackingPlan: Sendable, Codable, Equatable {
    public let rows: Int
    public let cols: Int
    public let groupSize: Int
    public let groupsPerRow: Int
    public let packedBytesPerRow: Int
    public let totalPackedBytes: Int
    public let totalScaleCount: Int
    public let tritBitsPerWeight: Double
    public let effectiveBitsPerWeight: Double
}

public struct ScaleQ158GroupEstimate: Sendable, Codable, Equatable {
    public let scale: Float
    public let threshold: Float
    public let trits: [Int8]
    public let weightedMSE: Double
}

public struct ScaleQ158PackedMatrix: Sendable, Codable, Equatable {
    public let rows: Int
    public let cols: Int
    public let groupSize: Int
    public let packedBytesPerRow: Int
    public let packedTrits: [UInt8]
    public let scales: [Float]
    public let bias: [Float]?

    public var groupsPerRow: Int { groupSize > 0 ? cols / groupSize : 0 }

    public func dequantizeWeights() throws(ScaleQ158Error) -> [Float] {
        let layout = try ScaleQ158TernaryCore.validateMatrixLayout(rows: rows, cols: cols, groupSize: groupSize)
        guard packedBytesPerRow == layout.packedBytesPerRow else {
            throw .invalidLength(expected: layout.packedBytesPerRow, actual: packedBytesPerRow)
        }
        guard packedTrits.count == layout.totalPackedBytes else {
            throw .invalidLength(expected: layout.totalPackedBytes, actual: packedTrits.count)
        }
        guard scales.count == layout.totalScaleCount else {
            throw .invalidLength(expected: layout.totalScaleCount, actual: scales.count)
        }
        try ScaleQ158TernaryCore.validateFiniteScales(scales)
        if let bias { try ScaleQ158TernaryCore.validateBias(bias, rows: rows) }
        var weights = [Float]()
        weights.reserveCapacity(layout.totalElements)
        for row in 0 ..< rows {
            let start = row * packedBytesPerRow
            let rowTrits = try ScaleQ158TernaryCore.decodeTritsSlice(packedTrits[start ..< (start + packedBytesPerRow)], count: cols)
            let scaleOffset = row * layout.groupsPerRow
            for col in 0 ..< cols {
                weights.append(Float(rowTrits[col]) * scales[scaleOffset + col / groupSize])
            }
        }
        return weights
    }
}

public enum ScaleQ158TernaryCore: Sendable {
    public static let tritsPerByte = 5
    public static let maxValidPackedByte: UInt8 = 242
    public static let nominalTritBitsPerWeight = 1.6

    private struct WeightedMagnitude {
        let magnitude: Double
        let weight: Double
    }

    struct MatrixLayout {
        let totalElements: Int
        let groupsPerRow: Int
        let packedBytesPerRow: Int
        let totalPackedBytes: Int
        let totalScaleCount: Int
    }

    public static func packedByteCount(forTritCount count: Int) throws(ScaleQ158Error) -> Int {
        guard count >= 0 else { throw .invalidLength(expected: 0, actual: count) }
        if count == 0 { return 0 }
        let (sum, overflow) = count.addingReportingOverflow(tritsPerByte - 1)
        guard !overflow else { throw .invalidLength(expected: Int.max - tritsPerByte + 1, actual: count) }
        return sum / tritsPerByte
    }

    public static func planPacking(
        rows: Int,
        cols: Int,
        groupSize: Int,
        minGroupSize: Int = 16,
        scaleBits: Int = 16
    ) throws(ScaleQ158Error) -> ScaleQ158PackingPlan {
        guard minGroupSize >= 1, groupSize >= minGroupSize else {
            throw .invalidConfig("groupSize \(groupSize) must be >= minGroupSize \(minGroupSize) >= 1")
        }
        guard scaleBits > 0 else { throw .invalidConfig("scaleBits must be > 0, got \(scaleBits)") }
        let layout = try validateMatrixLayout(rows: rows, cols: cols, groupSize: groupSize)
        let denom = Double(layout.totalElements)
        let tritBits = Double(layout.totalPackedBytes) * 8.0 / denom
        let totalBits = Double(layout.totalPackedBytes) * 8.0 + Double(layout.totalScaleCount) * Double(scaleBits)
        return ScaleQ158PackingPlan(
            rows: rows, cols: cols, groupSize: groupSize, groupsPerRow: layout.groupsPerRow,
            packedBytesPerRow: layout.packedBytesPerRow, totalPackedBytes: layout.totalPackedBytes,
            totalScaleCount: layout.totalScaleCount, tritBitsPerWeight: tritBits,
            effectiveBitsPerWeight: totalBits / denom
        )
    }

    public static func encodeTrits(_ trits: [Int8]) throws(ScaleQ158Error) -> [UInt8] {
        let byteCount = try packedByteCount(forTritCount: trits.count)
        var out = [UInt8]()
        out.reserveCapacity(byteCount)
        for byteIndex in 0 ..< byteCount {
            let base = byteIndex * tritsPerByte
            var acc = 0
            var radix = 1
            for lane in 0 ..< tritsPerByte {
                let idx = base + lane
                let trit: Int8 = idx < trits.count ? trits[idx] : 0
                guard trit >= -1, trit <= 1 else { throw .invalidTritValue(trit) }
                acc += (Int(trit) + 1) * radix
                radix *= 3
            }
            out.append(UInt8(acc))
        }
        return out
    }

    public static func decodeTrits(_ packed: [UInt8], count: Int) throws(ScaleQ158Error) -> [Int8] {
        try decodeTritsSlice(packed[...], count: count)
    }

    static func decodeTritsSlice(_ packed: ArraySlice<UInt8>, count: Int) throws(ScaleQ158Error) -> [Int8] {
        let expectedBytes = try packedByteCount(forTritCount: count)
        guard packed.count == expectedBytes else {
            throw .invalidLength(expected: expectedBytes, actual: packed.count)
        }
        var out = [Int8]()
        out.reserveCapacity(count)
        for (byteIndex, byte) in packed.enumerated() {
            guard byte <= maxValidPackedByte else { throw .invalidPackedByte(byte, index: byteIndex) }
            var value = Int(byte)
            let lanes = min(tritsPerByte, count - byteIndex * tritsPerByte)
            for _ in 0 ..< lanes {
                out.append(Int8((value % 3) - 1))
                value /= 3
            }
        }
        return out
    }

    public static func computeAYOTChannelWeights(
        samples: [AYOTCalibrationSample],
        cols: Int,
        config: ScaleQ158Config = .standard
    ) throws(ScaleQ158Error) -> [Double] {
        try config.validate()
        guard cols > 0 else { throw .invalidDimensions(rows: 1, cols: cols, groupSize: config.groupSize) }
        if samples.isEmpty { return [Double](repeating: 1.0, count: cols) }
        var acc = [Double](repeating: 0.0, count: cols)
        var totalWeight = 0.0
        for sample in samples {
            let weight = try validatedSampleWeight(sample, cols: cols, config: config)
            for j in 0 ..< cols { acc[j] += weight * sample.channelEnergies[j] }
            totalWeight += weight
        }
        guard totalWeight > 0, totalWeight.isFinite else {
            throw .invalidConfig("AYOT calibration samples produced zero or non-finite total weight")
        }
        return acc.map { max($0 / totalWeight, config.scaleFloor) }
    }
}

extension ScaleQ158TernaryCore {
    public static func estimateGroup(
        weights: [Float],
        channelWeights: [Double]? = nil,
        config: ScaleQ158Config = .standard
    ) throws(ScaleQ158Error) -> ScaleQ158GroupEstimate {
        try config.validate()
        return try estimateGroupSlice(weights[...], channelWeights: channelWeights.map { $0[...] }, config: config)
    }

    private static func estimateGroupSlice(
        _ weights: ArraySlice<Float>,
        channelWeights: ArraySlice<Double>?,
        config: ScaleQ158Config
    ) throws(ScaleQ158Error) -> ScaleQ158GroupEstimate {
        guard weights.count >= config.minGroupSize else {
            throw .invalidDimensions(rows: 1, cols: weights.count, groupSize: config.minGroupSize)
        }
        let prepared = try prepareWeightedMagnitudes(weights: weights, channelWeights: channelWeights)
        guard prepared.maxAbs > config.scaleFloor, prepared.totalWeight > 0, !prepared.pairs.isEmpty else {
            return zeroEstimate(count: weights.count)
        }
        let scaleF = Float(sweepOptimalScale(pairs: prepared.pairs))
        guard scaleF.isFinite, Double(scaleF) > config.scaleFloor else { return zeroEstimate(count: weights.count) }
        let thresholdF = scaleF * Float(config.thresholdRatio)
        var trits = [Int8]()
        trits.reserveCapacity(weights.count)
        var sse = 0.0
        let hStart = channelWeights?.startIndex ?? 0
        for (offset, w) in weights.enumerated() {
            let trit = quantizeTrit(w, threshold: thresholdF)
            trits.append(trit)
            let h = channelWeights.map { $0[hStart + offset] } ?? 1.0
            let diff = Double(w) - Double(trit) * Double(scaleF)
            sse += h * diff * diff
        }
        return ScaleQ158GroupEstimate(scale: scaleF, threshold: thresholdF, trits: trits, weightedMSE: sse / prepared.totalWeight)
    }

    public static func quantizeMatrix(
        weights: [Float],
        rows: Int,
        cols: Int,
        bias: [Float]? = nil,
        channelWeights: [Double]? = nil,
        config: ScaleQ158Config = .standard
    ) throws(ScaleQ158Error) -> ScaleQ158PackedMatrix {
        try config.validate()
        let layout = try validateMatrixLayout(rows: rows, cols: cols, groupSize: config.groupSize)
        guard weights.count == layout.totalElements else { throw .invalidLength(expected: layout.totalElements, actual: weights.count) }
        if let bias { try validateBias(bias, rows: rows) }
        if let channelWeights { try validateChannelWeights(channelWeights[...], expectedCount: cols) }
        var packedTrits = [UInt8]()
        packedTrits.reserveCapacity(layout.totalPackedBytes)
        var scales = [Float]()
        scales.reserveCapacity(layout.totalScaleCount)
        for row in 0 ..< rows {
            var rowTrits = [Int8]()
            rowTrits.reserveCapacity(cols)
            let base = row * cols
            for group in 0 ..< layout.groupsPerRow {
                let colStart = group * config.groupSize
                let colEnd = colStart + config.groupSize
                let est = try estimateGroupSlice(
                    weights[(base + colStart) ..< (base + colEnd)],
                    channelWeights: channelWeights.map { $0[colStart ..< colEnd] },
                    config: config
                )
                scales.append(est.scale)
                rowTrits.append(contentsOf: est.trits)
            }
            packedTrits.append(contentsOf: try encodeTrits(rowTrits))
        }
        return ScaleQ158PackedMatrix(
            rows: rows, cols: cols, groupSize: config.groupSize,
            packedBytesPerRow: layout.packedBytesPerRow, packedTrits: packedTrits, scales: scales, bias: bias
        )
    }

    public static func packWithScales(
        weights: [Float],
        scales: [Float],
        rows: Int,
        cols: Int,
        bias: [Float]? = nil,
        config: ScaleQ158Config = .standard
    ) throws(ScaleQ158Error) -> ScaleQ158PackedMatrix {
        try config.validate()
        let layout = try validateMatrixLayout(rows: rows, cols: cols, groupSize: config.groupSize)
        guard weights.count == layout.totalElements else { throw .invalidLength(expected: layout.totalElements, actual: weights.count) }
        guard scales.count == layout.totalScaleCount else { throw .invalidLength(expected: layout.totalScaleCount, actual: scales.count) }
        try validateFiniteWeights(weights[...])
        try validateFiniteScales(scales)
        if let bias { try validateBias(bias, rows: rows) }
        let clampedScales = scales.map { max($0, Float(0.0)) }
        let ratio = Float(config.thresholdRatio)
        let floor = Float(config.scaleFloor)
        var packedTrits = [UInt8]()
        packedTrits.reserveCapacity(layout.totalPackedBytes)
        for row in 0 ..< rows {
            var rowTrits = [Int8]()
            rowTrits.reserveCapacity(cols)
            let rowOffset = row * cols
            let scaleOffset = row * layout.groupsPerRow
            for col in 0 ..< cols {
                let s = clampedScales[scaleOffset + col / config.groupSize]
                rowTrits.append(s > floor ? quantizeTrit(weights[rowOffset + col], threshold: s * ratio) : 0)
            }
            packedTrits.append(contentsOf: try encodeTrits(rowTrits))
        }
        return ScaleQ158PackedMatrix(
            rows: rows, cols: cols, groupSize: config.groupSize,
            packedBytesPerRow: layout.packedBytesPerRow, packedTrits: packedTrits, scales: clampedScales, bias: bias
        )
    }
}

extension ScaleQ158TernaryCore {
    static func validateMatrixLayout(rows: Int, cols: Int, groupSize: Int) throws(ScaleQ158Error) -> MatrixLayout {
        guard rows > 0, cols > 0, groupSize > 0, cols.isMultiple(of: groupSize) else {
            throw .invalidDimensions(rows: rows, cols: cols, groupSize: groupSize)
        }
        let (totalElements, elemOverflow) = rows.multipliedReportingOverflow(by: cols)
        let groupsPerRow = cols / groupSize
        let packedBytesPerRow = try packedByteCount(forTritCount: cols)
        let (totalPackedBytes, byteOverflow) = rows.multipliedReportingOverflow(by: packedBytesPerRow)
        let (totalScaleCount, scaleOverflow) = rows.multipliedReportingOverflow(by: groupsPerRow)
        guard !elemOverflow, !byteOverflow, !scaleOverflow else {
            throw .invalidDimensions(rows: rows, cols: cols, groupSize: groupSize)
        }
        return MatrixLayout(
            totalElements: totalElements, groupsPerRow: groupsPerRow, packedBytesPerRow: packedBytesPerRow,
            totalPackedBytes: totalPackedBytes, totalScaleCount: totalScaleCount
        )
    }

    static func validateFiniteWeights(_ weights: ArraySlice<Float>) throws(ScaleQ158Error) {
        for value in weights where !value.isFinite { throw .nonFiniteValue("weights") }
    }

    static func validateFiniteScales(_ scales: [Float]) throws(ScaleQ158Error) {
        for value in scales {
            guard value.isFinite else { throw .nonFiniteValue("scales") }
            guard value >= 0 else { throw .invalidConfig("scales must be non-negative, got \(value)") }
        }
    }

    static func validateBias(_ bias: [Float], rows: Int) throws(ScaleQ158Error) {
        guard bias.count == rows else { throw .invalidLength(expected: rows, actual: bias.count) }
        for value in bias where !value.isFinite { throw .nonFiniteValue("bias") }
    }

    private static func validateChannelWeights(_ weights: ArraySlice<Double>, expectedCount: Int) throws(ScaleQ158Error) {
        guard weights.count == expectedCount else { throw .invalidLength(expected: expectedCount, actual: weights.count) }
        for value in weights {
            guard value.isFinite else { throw .nonFiniteValue("channelWeights") }
            guard value >= 0 else { throw .invalidConfig("channelWeights must be >= 0, got \(value)") }
        }
    }

    private static func validatedSampleWeight(
        _ sample: AYOTCalibrationSample,
        cols: Int,
        config: ScaleQ158Config
    ) throws(ScaleQ158Error) -> Double {
        guard sample.tokenCount >= 1 else {
            throw .invalidConfig("AYOT sample tokenCount must be >= 1, got \(sample.tokenCount)")
        }
        guard sample.channelEnergies.count == cols else {
            throw .invalidLength(expected: cols, actual: sample.channelEnergies.count)
        }
        for energy in sample.channelEnergies {
            guard energy.isFinite else { throw .nonFiniteValue("AYOT channelEnergies") }
            guard energy >= 0 else { throw .invalidConfig("AYOT channelEnergies must be >= 0, got \(energy)") }
        }
        return (sample.segment == .chainOfThought ? config.cotWeight : config.answerWeight) * Double(sample.tokenCount)
    }

    private static func prepareWeightedMagnitudes(
        weights: ArraySlice<Float>,
        channelWeights: ArraySlice<Double>?
    ) throws(ScaleQ158Error) -> (pairs: [WeightedMagnitude], totalWeight: Double, maxAbs: Double) {
        try validateFiniteWeights(weights)
        if let channelWeights { try validateChannelWeights(channelWeights, expectedCount: weights.count) }
        var pairs = [WeightedMagnitude]()
        pairs.reserveCapacity(weights.count)
        var totalWeight = 0.0
        var maxAbs = 0.0
        let hStart = channelWeights?.startIndex ?? 0
        for (offset, w) in weights.enumerated() {
            let mag = abs(Double(w))
            let h = channelWeights.map { $0[hStart + offset] } ?? 1.0
            totalWeight += h
            if mag > maxAbs { maxAbs = mag }
            if mag > 0, h > 0 { pairs.append(WeightedMagnitude(magnitude: mag, weight: h)) }
        }
        pairs.sort { $0.magnitude > $1.magnitude }
        return (pairs, totalWeight, maxAbs)
    }

    private static func sweepOptimalScale(pairs: [WeightedMagnitude]) -> Double {
        var num = 0.0
        var den = 0.0
        var bestGain = -1.0
        var bestScale = 0.0
        for i in 0 ..< pairs.count {
            num += pairs[i].weight * pairs[i].magnitude
            den += pairs[i].weight
            if i + 1 < pairs.count && pairs[i + 1].magnitude == pairs[i].magnitude { continue }
            let gain = (num * num) / den
            if gain > bestGain {
                bestGain = gain
                bestScale = num / den
            }
        }
        return bestScale
    }

    private static func quantizeTrit(_ value: Float, threshold: Float) -> Int8 {
        if value > threshold { return 1 }
        if value < -threshold { return -1 }
        return 0
    }

    private static func zeroEstimate(count: Int) -> ScaleQ158GroupEstimate {
        ScaleQ158GroupEstimate(scale: 0, threshold: 0, trits: [Int8](repeating: 0, count: count), weightedMSE: 0)
    }
}
