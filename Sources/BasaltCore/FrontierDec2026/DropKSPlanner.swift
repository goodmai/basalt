import Foundation

public struct DropKSConfig: Sendable, Equatable {
    public let minTileDimension: Int
    public let maxRecursionDepth: Int
    public let peelOutlierRatio: Float
    public let maxPeelFraction: Float

    public init(
        minTileDimension: Int = 64,
        maxRecursionDepth: Int = 2,
        peelOutlierRatio: Float = 6.0,
        maxPeelFraction: Float = 0.25
    ) {
        self.minTileDimension = max(2, minTileDimension)
        self.maxRecursionDepth = max(0, min(maxRecursionDepth, 4))
        self.peelOutlierRatio = max(0, peelOutlierRatio)
        self.maxPeelFraction = min(max(0, maxPeelFraction), 0.5)
    }
}

public enum DropKSFallbackReason: Sendable, Equatable {
    case invalidDimensions
    case zeroRecursionDepth
    case belowMinTileDimension
    case indivisibleDimensions
    case excessiveOutlierPeeling
}

public struct DropKSTileGeometry: Sendable, Equatable {
    public let rows: Int
    public let inner: Int
    public let cols: Int

    public init(rows: Int, inner: Int, cols: Int) {
        self.rows = rows
        self.inner = inner
        self.cols = cols
    }
}

public enum DropKSPlan: Sendable, Equatable {
    case fallback(reason: DropKSFallbackReason)
    case strassenWinograd(depth: Int, leafTile: DropKSTileGeometry, estimatedFlopRatio: Double)
}

public struct DropKSPeelSelection: Sendable, Equatable {
    public let peeledRowIndices: [Int]
    public let threshold: Float
    public let shouldFallbackToDense: Bool

    public init(peeledRowIndices: [Int], threshold: Float, shouldFallbackToDense: Bool) {
        self.peeledRowIndices = peeledRowIndices
        self.threshold = threshold
        self.shouldFallbackToDense = shouldFallbackToDense
    }
}

public enum DropKSTilePlanner {
    public static func plan(
        rows: Int,
        inner: Int,
        cols: Int,
        config: DropKSConfig = DropKSConfig()
    ) -> DropKSPlan {
        guard rows > 0, inner > 0, cols > 0 else {
            return .fallback(reason: .invalidDimensions)
        }
        guard config.maxRecursionDepth > 0 else {
            return .fallback(reason: .zeroRecursionDepth)
        }
        let minDim = min(rows, min(inner, cols))
        guard minDim >= config.minTileDimension else {
            return .fallback(reason: .belowMinTileDimension)
        }
        let depth = achievableDepth(rows: rows, inner: inner, cols: cols, config: config)
        guard depth > 0 else {
            return .fallback(reason: .indivisibleDimensions)
        }
        let divisor = 1 << depth
        let leaf = DropKSTileGeometry(
            rows: rows / divisor,
            inner: inner / divisor,
            cols: cols / divisor
        )
        let ratio = pow(7.0 / 8.0, Double(depth))
        return .strassenWinograd(depth: depth, leafTile: leaf, estimatedFlopRatio: ratio)
    }

    public static func selectOutlierRows(
        rowMaxAbs: [Float],
        config: DropKSConfig = DropKSConfig()
    ) -> DropKSPeelSelection {
        guard !rowMaxAbs.isEmpty else {
            return DropKSPeelSelection(peeledRowIndices: [], threshold: 0, shouldFallbackToDense: false)
        }
        guard rowMaxAbs.allSatisfy(\.isFinite) else {
            return DropKSPeelSelection(peeledRowIndices: [], threshold: .infinity, shouldFallbackToDense: true)
        }
        guard config.peelOutlierRatio > 0 else {
            return DropKSPeelSelection(peeledRowIndices: [], threshold: .infinity, shouldFallbackToDense: false)
        }
        let sorted = rowMaxAbs.sorted()
        let mid = sorted.count / 2
        let median = sorted.count.isMultiple(of: 2)
            ? 0.5 * (sorted[mid - 1] + sorted[mid])
            : sorted[mid]
        let baseScale = max(median, 1e-6)
        let threshold = baseScale * config.peelOutlierRatio
        var peeled: [Int] = []
        for (index, value) in rowMaxAbs.enumerated() where value > threshold {
            peeled.append(index)
        }
        let maxAllowed = Int(Double(rowMaxAbs.count) * Double(config.maxPeelFraction))
        let exceed = peeled.count > maxAllowed && peeled.count > 0
        return DropKSPeelSelection(
            peeledRowIndices: peeled,
            threshold: threshold,
            shouldFallbackToDense: exceed
        )
    }

    private static func achievableDepth(
        rows: Int,
        inner: Int,
        cols: Int,
        config: DropKSConfig
    ) -> Int {
        var depth = 0
        var curM = rows
        var curK = inner
        var curN = cols
        while depth < config.maxRecursionDepth {
            guard curM.isMultiple(of: 2), curK.isMultiple(of: 2), curN.isMultiple(of: 2) else {
                break
            }
            let nextMin = min(curM / 2, min(curK / 2, curN / 2))
            if depth > 0, nextMin < max(2, config.minTileDimension / 2) {
                break
            }
            curM /= 2
            curK /= 2
            curN /= 2
            depth += 1
        }
        return depth
    }
}
