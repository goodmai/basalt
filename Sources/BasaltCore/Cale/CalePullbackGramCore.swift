import Foundation

public enum CaleGramMode: String, Sendable, Codable, Equatable, CaseIterable {
    case diagonal, full
}

public enum CalePullbackGramError: Error, Sendable, Equatable, LocalizedError {
    case invalidDimension(Int)
    case dimensionMismatch(expected: Int, actual: Int)
    case modeMismatch(expected: CaleGramMode, actual: CaleGramMode)
    case nonFiniteValue(label: String, index: Int)
    case negativeValue(label: String, index: Int, value: Double)
    case invalidRankingBounds(floor: Int, maxKeep: Int?)
    case indexOutOfBounds(index: Int, channelCount: Int)
    case duplicateIndex(Int)
    case numericalOverflow(label: String)

    public var errorDescription: String? {
        switch self {
        case .invalidDimension(let dimension): return "CALE pullback Gram dimension \(dimension) is invalid."
        case .dimensionMismatch(let expected, let actual): return "CALE pullback Gram dimension mismatch: expected \(expected), got \(actual)."
        case .modeMismatch(let expected, let actual): return "CALE pullback Gram mode mismatch: expected \(expected.rawValue), got \(actual.rawValue)."
        case .nonFiniteValue(let label, let index): return "CALE pullback Gram received non-finite value in \(label) at index \(index)."
        case .negativeValue(let label, let index, let value): return "CALE pullback Gram received negative value \(value) in \(label) at index \(index)."
        case .invalidRankingBounds(let floor, let maxKeep): return "CALE channel ranking bounds are invalid: floor=\(floor), maxKeep=\(maxKeep.map(String.init) ?? "nil")."
        case .indexOutOfBounds(let index, let channelCount): return "CALE selected channel index \(index) is outside 0..<\(channelCount)."
        case .duplicateIndex(let index): return "CALE selected channel indices contain duplicate index \(index)."
        case .numericalOverflow(let label): return "CALE pullback Gram numerical overflow while computing \(label)."
        }
    }
}

public struct CaleGramAccumulator: Sendable, Equatable {
    public static let maxFullDimension = 8_192
    public static let maxDiagonalDimension = maxFullDimension * maxFullDimension
    private static let safeExponentLimit = 900

    public let dimension: Int
    public let mode: CaleGramMode
    public private(set) var sampleCount: Int
    public private(set) var totalWeight: Double
    public private(set) var scaleExponent: Int
    private var scaledDiagonal: [Double]
    private var scaledMatrix: [Double]

    public var isEmpty: Bool { sampleCount == 0 }
    public var scaledDiagonalValues: [Double] { scaledDiagonal }

    public init(dimension: Int, mode: CaleGramMode = .diagonal) throws(CalePullbackGramError) {
        guard dimension > 0, dimension <= Self.maxDiagonalDimension else { throw .invalidDimension(dimension) }
        let matrixCount: Int
        switch mode {
        case .diagonal:
            matrixCount = 0
        case .full:
            guard dimension <= Self.maxFullDimension else { throw .invalidDimension(dimension) }
            let (cells, overflow) = dimension.multipliedReportingOverflow(by: dimension)
            guard !overflow else { throw .invalidDimension(dimension) }
            matrixCount = cells
        }
        self.dimension = dimension
        self.mode = mode
        self.sampleCount = 0
        self.totalWeight = 0.0
        self.scaleExponent = 0
        self.scaledDiagonal = Array(repeating: 0.0, count: dimension)
        self.scaledMatrix = matrixCount > 0 ? Array(repeating: 0.0, count: matrixCount) : []
    }

    public mutating func accumulate(_ activation: [Double], weight: Double = 1.0) throws(CalePullbackGramError) {
        try CalePullbackGramCore.validateNonNegativeFiniteScalar(weight, label: "weight", index: 0)
        let maxAbs = try Self.validateActivation(activation, expectedDimension: dimension)
        let (_, countOverflow) = sampleCount.addingReportingOverflow(1)
        guard !countOverflow else { throw .numericalOverflow(label: "sampleCount") }
        guard (totalWeight + weight).isFinite else { throw .numericalOverflow(label: "totalWeight") }
        applyValidatedSample(activation, weight: weight, maxAbs: maxAbs)
    }

    public mutating func accumulate(_ activation: [Float], weight: Double = 1.0) throws(CalePullbackGramError) {
        let converted = try Self.convertFloatActivation(activation, expectedDimension: dimension)
        try accumulate(converted, weight: weight)
    }

    public mutating func accumulateBatch(_ batch: [[Double]], weights: [Double]? = nil) throws(CalePullbackGramError) {
        if let weights, weights.count != batch.count {
            throw .dimensionMismatch(expected: batch.count, actual: weights.count)
        }
        let (_, countOverflow) = sampleCount.addingReportingOverflow(batch.count)
        guard !countOverflow else { throw .numericalOverflow(label: "sampleCount") }
        var maxAbsValues: [Double] = []
        maxAbsValues.reserveCapacity(batch.count)
        var projectedTotalWeight = totalWeight
        for idx in batch.indices {
            let w = weights?[idx] ?? 1.0
            try CalePullbackGramCore.validateNonNegativeFiniteScalar(w, label: "weight", index: idx)
            projectedTotalWeight += w
            guard projectedTotalWeight.isFinite else { throw .numericalOverflow(label: "totalWeight") }
            maxAbsValues.append(try Self.validateActivation(batch[idx], expectedDimension: dimension))
        }
        for idx in batch.indices {
            applyValidatedSample(batch[idx], weight: weights?[idx] ?? 1.0, maxAbs: maxAbsValues[idx])
        }
    }

    public mutating func accumulateBatch(_ batch: [[Float]], weights: [Double]? = nil) throws(CalePullbackGramError) {
        if let weights, weights.count != batch.count {
            throw .dimensionMismatch(expected: batch.count, actual: weights.count)
        }
        var converted: [[Double]] = []
        converted.reserveCapacity(batch.count)
        for sample in batch {
            converted.append(try Self.convertFloatActivation(sample, expectedDimension: dimension))
        }
        try accumulateBatch(converted, weights: weights)
    }

    public mutating func merge(_ other: CaleGramAccumulator) throws(CalePullbackGramError) {
        guard other.dimension == dimension else { throw .dimensionMismatch(expected: dimension, actual: other.dimension) }
        guard other.mode == mode else { throw .modeMismatch(expected: mode, actual: other.mode) }
        let (nextCount, countOverflow) = sampleCount.addingReportingOverflow(other.sampleCount)
        guard !countOverflow else { throw .numericalOverflow(label: "sampleCount") }
        let nextTotalWeight = totalWeight + other.totalWeight
        guard nextTotalWeight.isFinite else { throw .numericalOverflow(label: "totalWeight") }
        if other.sampleCount == 0 { return }
        if sampleCount == 0 {
            self = other
            return
        }
        mergeEnergy(from: other, nextCount: nextCount, nextTotalWeight: nextTotalWeight)
    }

    public func diagonal() throws(CalePullbackGramError) -> [Double] {
        var result: [Double] = []
        result.reserveCapacity(dimension)
        for value in scaledDiagonal {
            result.append(try unscale(value, label: "diagonal"))
        }
        return result
    }

    public func fullMatrix() throws(CalePullbackGramError) -> [[Double]] {
        guard mode == .full else { throw .modeMismatch(expected: .full, actual: mode) }
        var matrix: [[Double]] = []
        matrix.reserveCapacity(dimension)
        for rowIndex in 0 ..< dimension {
            var row: [Double] = []
            row.reserveCapacity(dimension)
            let base = rowIndex * dimension
            for colIndex in 0 ..< dimension {
                row.append(try unscale(scaledMatrix[base + colIndex], label: "fullMatrix"))
            }
            matrix.append(row)
        }
        return matrix
    }

    public func normalizedDiagonal() -> [Double] {
        let maxScaled = scaledDiagonal.max() ?? 0.0
        guard maxScaled > 0.0 else { return Array(repeating: 0.0, count: dimension) }
        let shift = -maxScaled.exponent
        let total = scaledDiagonalSum(shift: shift)
        guard total > 0.0, total.isFinite else { return Array(repeating: 0.0, count: dimension) }
        var normalized: [Double] = []
        normalized.reserveCapacity(dimension)
        for value in scaledDiagonal {
            let fraction = CalePullbackGramCore.scaleByPowerOfTwo(value, exponent: shift) / total
            normalized.append(fraction == 0.0 ? 0.0 : min(1.0, max(0.0, fraction)))
        }
        return normalized
    }

    public func trace() throws(CalePullbackGramError) -> Double {
        let maxScaled = scaledDiagonal.max() ?? 0.0
        guard maxScaled > 0.0 else { return 0.0 }
        let scaledTotal = scaledDiagonalSum(shift: -maxScaled.exponent)
        let unscaled = CalePullbackGramCore.scaleByPowerOfTwo(scaledTotal, exponent: scaleExponent + maxScaled.exponent)
        guard unscaled.isFinite else { throw .numericalOverflow(label: "trace") }
        return unscaled == 0.0 ? 0.0 : unscaled
    }
}

extension CaleGramAccumulator {
    private static func validateActivation(_ activation: [Double], expectedDimension: Int) throws(CalePullbackGramError) -> Double {
        guard activation.count == expectedDimension else {
            throw .dimensionMismatch(expected: expectedDimension, actual: activation.count)
        }
        var maxAbs = 0.0
        for idx in activation.indices {
            let value = activation[idx]
            guard value.isFinite else { throw .nonFiniteValue(label: "activation", index: idx) }
            let magnitude = abs(value)
            if magnitude > maxAbs { maxAbs = magnitude }
        }
        return maxAbs
    }

    private static func convertFloatActivation(_ activation: [Float], expectedDimension: Int) throws(CalePullbackGramError) -> [Double] {
        guard activation.count == expectedDimension else {
            throw .dimensionMismatch(expected: expectedDimension, actual: activation.count)
        }
        var converted: [Double] = []
        converted.reserveCapacity(expectedDimension)
        for idx in activation.indices {
            let value = activation[idx]
            guard value.isFinite else { throw .nonFiniteValue(label: "activation", index: idx) }
            converted.append(Double(value))
        }
        return converted
    }

    private func unscale(_ value: Double, label: String) throws(CalePullbackGramError) -> Double {
        let unscaled = CalePullbackGramCore.scaleByPowerOfTwo(value, exponent: scaleExponent)
        guard unscaled.isFinite else { throw .numericalOverflow(label: label) }
        return unscaled == 0.0 ? 0.0 : unscaled
    }

    private func scaledDiagonalSum(shift: Int) -> Double {
        var sum = 0.0, compensation = 0.0
        for value in scaledDiagonal {
            let shifted = CalePullbackGramCore.scaleByPowerOfTwo(value, exponent: shift)
            CalePullbackGramCore.neumaierAdd(shifted, sum: &sum, compensation: &compensation)
        }
        return max(0.0, sum + compensation)
    }

    private mutating func ensureScaleForSample(sampleMaxExp: Int) {
        let currentPeak = scaledDiagonal.max() ?? 0.0
        if currentPeak == 0.0 {
            let extreme = sampleMaxExp > Self.safeExponentLimit || sampleMaxExp < -Self.safeExponentLimit
            scaleExponent = extreme ? sampleMaxExp : 0
            return
        }
        let postTrueExp = max(scaleExponent + currentPeak.exponent, sampleMaxExp) + 1
        guard postTrueExp - scaleExponent > Self.safeExponentLimit else { return }
        let snapZero = scaleExponent < 0 && (-Self.safeExponentLimit ... Self.safeExponentLimit).contains(postTrueExp)
        rescale(to: snapZero ? 0 : postTrueExp)
    }

    private mutating func rescale(to targetExp: Int) {
        let delta = scaleExponent - targetExp
        if delta == 0 { return }
        for i in scaledDiagonal.indices {
            scaledDiagonal[i] = CalePullbackGramCore.scaleByPowerOfTwo(scaledDiagonal[i], exponent: delta)
        }
        for i in scaledMatrix.indices {
            scaledMatrix[i] = CalePullbackGramCore.scaleByPowerOfTwo(scaledMatrix[i], exponent: delta)
        }
        scaleExponent = targetExp
    }
}

extension CaleGramAccumulator {
    private mutating func applyValidatedSample(_ activation: [Double], weight: Double, maxAbs: Double) {
        sampleCount += 1
        let updatedWeight = totalWeight + weight
        totalWeight = updatedWeight == 0.0 ? 0.0 : updatedWeight
        guard weight > 0.0, maxAbs > 0.0 else { return }
        let xShift = maxAbs.exponent
        ensureScaleForSample(sampleMaxExp: weight.exponent + 2 * xShift + 2)
        let scaledWeight = CalePullbackGramCore.scaleByPowerOfTwo(weight, exponent: 2 * xShift - scaleExponent)
        guard scaledWeight > 0.0 else { return }
        switch mode {
        case .diagonal:
            for i in 0 ..< dimension {
                let sxi = CalePullbackGramCore.scaleByPowerOfTwo(activation[i], exponent: -xShift)
                scaledDiagonal[i] += scaledWeight * (sxi * sxi)
            }
        case .full:
            accumulateFullScaled(activation, xShift: xShift, scaledWeight: scaledWeight)
        }
    }

    private mutating func accumulateFullScaled(_ activation: [Double], xShift: Int, scaledWeight: Double) {
        var scaledVec: [Double] = []
        scaledVec.reserveCapacity(dimension)
        for i in 0 ..< dimension {
            scaledVec.append(CalePullbackGramCore.scaleByPowerOfTwo(activation[i], exponent: -xShift))
        }
        for i in 0 ..< dimension {
            let sxi = scaledVec[i]
            let rowOffset = i * dimension
            let diag = scaledDiagonal[i] + scaledWeight * (sxi * sxi)
            scaledDiagonal[i] = diag
            scaledMatrix[rowOffset + i] = diag
            let wi = scaledWeight * sxi
            if wi == 0.0 { continue }
            for j in (i + 1) ..< dimension {
                let updated = scaledMatrix[rowOffset + j] + wi * scaledVec[j]
                scaledMatrix[rowOffset + j] = updated
                scaledMatrix[j * dimension + i] = updated
            }
        }
    }

    private mutating func mergeEnergy(from other: CaleGramAccumulator, nextCount: Int, nextTotalWeight: Double) {
        let selfPeak = scaledDiagonal.max() ?? 0.0
        let otherPeak = other.scaledDiagonal.max() ?? 0.0
        sampleCount = nextCount
        totalWeight = nextTotalWeight == 0.0 ? 0.0 : nextTotalWeight
        if otherPeak == 0.0 { return }
        if selfPeak == 0.0 {
            (scaleExponent, scaledDiagonal, scaledMatrix) = (other.scaleExponent, other.scaledDiagonal, other.scaledMatrix)
            return
        }
        let postTrueExp = max(scaleExponent + selfPeak.exponent, other.scaleExponent + otherPeak.exponent) + 1
        let baseExp = max(scaleExponent, other.scaleExponent)
        let targetExp = postTrueExp - baseExp <= Self.safeExponentLimit
            ? baseExp
            : ((-Self.safeExponentLimit ... Self.safeExponentLimit).contains(postTrueExp) ? 0 : postTrueExp)
        rescale(to: targetExp)
        let otherDelta = other.scaleExponent - targetExp
        for i in scaledDiagonal.indices {
            scaledDiagonal[i] += CalePullbackGramCore.scaleByPowerOfTwo(other.scaledDiagonal[i], exponent: otherDelta)
        }
        for i in scaledMatrix.indices {
            scaledMatrix[i] += CalePullbackGramCore.scaleByPowerOfTwo(other.scaledMatrix[i], exponent: otherDelta)
        }
    }
}

public enum CalePullbackGramCore: Sendable {
    public static let defaultChannelFloor = 2
    public static let recommendedChannelFloorRange: ClosedRange<Int> = 2 ... 4

    public static func combine(
        vaultEnergy: [Double],
        recoveryEnergy: [Double],
        alpha: Double
    ) throws(CalePullbackGramError) -> [Double] {
        try validateNonNegativeFiniteScalar(alpha, label: "alpha", index: 0)
        guard vaultEnergy.count == recoveryEnergy.count else {
            throw .dimensionMismatch(expected: vaultEnergy.count, actual: recoveryEnergy.count)
        }
        var scores: [Double] = []
        scores.reserveCapacity(vaultEnergy.count)
        for idx in vaultEnergy.indices {
            let vault = vaultEnergy[idx]
            let recovery = recoveryEnergy[idx]
            try validateNonNegativeFiniteScalar(vault, label: "vaultEnergy", index: idx)
            try validateNonNegativeFiniteScalar(recovery, label: "recoveryEnergy", index: idx)
            let weightedRecovery = alpha == 0.0 ? 0.0 : alpha * recovery
            guard weightedRecovery.isFinite else { throw .numericalOverflow(label: "combine") }
            let combined = vault + weightedRecovery
            guard combined.isFinite else { throw .numericalOverflow(label: "combine") }
            scores.append(combined == 0.0 ? 0.0 : combined)
        }
        return scores
    }

    public static func combine(
        vault: CaleGramAccumulator,
        recovery: CaleGramAccumulator,
        alpha: Double
    ) throws(CalePullbackGramError) -> [Double] {
        guard vault.dimension == recovery.dimension else {
            throw .dimensionMismatch(expected: vault.dimension, actual: recovery.dimension)
        }
        let vaultEnergy = try vault.diagonal()
        let recoveryEnergy = try recovery.diagonal()
        return try combine(vaultEnergy: vaultEnergy, recoveryEnergy: recoveryEnergy, alpha: alpha)
    }

    public static func rankChannels(
        scores: [Double],
        floor: Int = defaultChannelFloor,
        maxKeep: Int? = nil
    ) throws(CalePullbackGramError) -> [Int] {
        guard !scores.isEmpty else { throw .invalidDimension(0) }
        guard floor >= 0 else { throw .invalidRankingBounds(floor: floor, maxKeep: maxKeep) }
        if let maxKeep, maxKeep < 0 { throw .invalidRankingBounds(floor: floor, maxKeep: maxKeep) }
        _ = try validateNonNegativeFiniteVector(scores, label: "scores")
        let keepCount = min(scores.count, max(floor, maxKeep ?? scores.count))
        var indices = Array(0 ..< scores.count)
        indices.sort { lhs, rhs in
            if scores[lhs] != scores[rhs] { return scores[lhs] > scores[rhs] }
            return lhs < rhs
        }
        return Array(indices.prefix(keepCount))
    }

    public static func computeEnergyRetention(scores: [Double], selectedIndices: [Int]) throws(CalePullbackGramError) -> Double {
        let maxScore = try validateNonNegativeFiniteVector(scores, label: "scores")
        let selectedMask = try buildSelectionMask(selectedIndices: selectedIndices, channelCount: scores.count)
        if scores.isEmpty { return 0.0 }
        if maxScore == 0.0 { return selectedIndices.isEmpty ? 0.0 : 1.0 }
        let shift = -maxScore.exponent
        var retainedSum = 0.0, retainedComp = 0.0, droppedSum = 0.0, droppedComp = 0.0
        for idx in scores.indices {
            let scaled = scaleByPowerOfTwo(scores[idx], exponent: shift)
            if selectedMask[idx] {
                neumaierAdd(scaled, sum: &retainedSum, compensation: &retainedComp)
            } else {
                neumaierAdd(scaled, sum: &droppedSum, compensation: &droppedComp)
            }
        }
        let retained = max(0.0, retainedSum + retainedComp)
        let dropped = max(0.0, droppedSum + droppedComp)
        let total = retained + dropped
        if total == 0.0 { return selectedIndices.isEmpty ? 0.0 : 1.0 }
        if dropped == 0.0 { return 1.0 }
        if retained == 0.0 { return 0.0 }
        return min(1.0, max(0.0, retained / total))
    }
}

extension CalePullbackGramCore {
    static func validateNonNegativeFiniteScalar(_ value: Double, label: String, index: Int) throws(CalePullbackGramError) {
        guard value.isFinite else { throw .nonFiniteValue(label: label, index: index) }
        guard value >= 0.0 else { throw .negativeValue(label: label, index: index, value: value) }
    }

    private static func validateNonNegativeFiniteVector(_ values: [Double], label: String) throws(CalePullbackGramError) -> Double {
        var maxVal = 0.0
        for idx in values.indices {
            let value = values[idx]
            try validateNonNegativeFiniteScalar(value, label: label, index: idx)
            if value > maxVal { maxVal = value }
        }
        return maxVal
    }

    private static func buildSelectionMask(selectedIndices: [Int], channelCount: Int) throws(CalePullbackGramError) -> [Bool] {
        var mask = Array(repeating: false, count: channelCount)
        for index in selectedIndices {
            guard index >= 0, index < channelCount else { throw .indexOutOfBounds(index: index, channelCount: channelCount) }
            guard !mask[index] else { throw .duplicateIndex(index) }
            mask[index] = true
        }
        return mask
    }

    static func neumaierAdd(_ value: Double, sum: inout Double, compensation: inout Double) {
        let next = sum + value
        compensation += abs(sum) >= abs(value) ? (sum - next) + value : (value - next) + sum
        sum = next
    }

    static func scaleByPowerOfTwo(_ value: Double, exponent: Int) -> Double {
        if value == 0.0 || exponent == 0 { return value }
        if exponent < -2_200 { return 0.0 }
        if exponent > 2_200 { return value.sign == .minus ? -.infinity : .infinity }
        return scalbn(value, exponent)
    }
}
