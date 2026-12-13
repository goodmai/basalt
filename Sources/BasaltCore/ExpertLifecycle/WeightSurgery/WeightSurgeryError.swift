import Foundation

public enum WeightSurgeryError: Error, Sendable, Equatable {
    case invalidMatrixShape(rows: Int, cols: Int)
    case columnsNotDivisibleByFour(cols: Int)
    case activationDimensionMismatch(expected: Int, actual: Int)
    case invalidRank(requested: Int, maxRank: Int)
    case nonPositiveDefiniteGram(detail: String)
    case nonFiniteMetric(name: String)
    case invalidQuantizationSpec(bits: Int, groupSize: Int)
    case invalidScorecardStage(detail: String)
    case serializationFailure(detail: String)
}
