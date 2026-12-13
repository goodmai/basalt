import Foundation

public struct PyramidSparseAttentionConfig: Sendable, Equatable {
    public let sparsityRatio: Float
    public let blockSize: Int
    public let recentDenseTokens: Int
    public let pyramidPoolFactor: Int

    public init(
        sparsityRatio: Float = 0.0,
        blockSize: Int = 16,
        recentDenseTokens: Int = 32,
        pyramidPoolFactor: Int = 2
    ) {
        self.sparsityRatio = min(max(0.0, sparsityRatio), 0.95)
        self.blockSize = max(1, blockSize)
        self.recentDenseTokens = max(1, recentDenseTokens)
        self.pyramidPoolFactor = max(2, pyramidPoolFactor)
    }
}

public struct PyramidBlockRange: Sendable, Equatable {
    public let range: Range<Int>
    public let compressionFactor: Int

    public init(range: Range<Int>, compressionFactor: Int) {
        self.range = range
        self.compressionFactor = compressionFactor
    }
}

public struct PyramidRoutePlan: Sendable, Equatable {
    public let isDenseExact: Bool
    public let selectedFineBlocks: [Range<Int>]
    public let compressedPyramidBlocks: [PyramidBlockRange]
    public let activeKVTokenBudget: Int

    public init(
        isDenseExact: Bool,
        selectedFineBlocks: [Range<Int>],
        compressedPyramidBlocks: [PyramidBlockRange],
        activeKVTokenBudget: Int
    ) {
        self.isDenseExact = isDenseExact
        self.selectedFineBlocks = selectedFineBlocks
        self.compressedPyramidBlocks = compressedPyramidBlocks
        self.activeKVTokenBudget = activeKVTokenBudget
    }
}

public enum PyramidSparseAttentionPlanner {
    public static func plan(
        keyLength: Int,
        blockImportanceScores: [Float],
        config: PyramidSparseAttentionConfig = PyramidSparseAttentionConfig()
    ) -> PyramidRoutePlan {
        guard keyLength > 0 else {
            return PyramidRoutePlan(
                isDenseExact: true,
                selectedFineBlocks: [],
                compressedPyramidBlocks: [],
                activeKVTokenBudget: 0
            )
        }
        if config.sparsityRatio == 0.0 || keyLength <= config.recentDenseTokens {
            return PyramidRoutePlan(
                isDenseExact: true,
                selectedFineBlocks: [0 ..< keyLength],
                compressedPyramidBlocks: [],
                activeKVTokenBudget: keyLength
            )
        }
        let fineStart = max(0, keyLength - config.recentDenseTokens)
        let prefixBlocks = buildBlocks(limit: fineStart, blockSize: config.blockSize)
        let keepCount = max(
            1,
            Int(ceil(Double(prefixBlocks.count) * Double(1.0 - config.sparsityRatio)))
        )
        let rankedIndices = rankBlockIndices(count: prefixBlocks.count, scores: blockImportanceScores)
        let selectedSet = Set(rankedIndices.prefix(keepCount))
        var fine: [Range<Int>] = []
        var compressed: [PyramidBlockRange] = []
        for (index, range) in prefixBlocks.enumerated() {
            if selectedSet.contains(index) {
                fine.append(range)
            } else {
                compressed.append(PyramidBlockRange(range: range, compressionFactor: config.pyramidPoolFactor))
            }
        }
        if fineStart < keyLength {
            fine.append(fineStart ..< keyLength)
        }
        let fineTokens = fine.reduce(0) { $0 + $1.count }
        let compressedTokens = compressed.reduce(0) { total, item in
            total + max(1, (item.range.count + item.compressionFactor - 1) / item.compressionFactor)
        }
        return PyramidRoutePlan(
            isDenseExact: false,
            selectedFineBlocks: fine,
            compressedPyramidBlocks: compressed,
            activeKVTokenBudget: fineTokens + compressedTokens
        )
    }

    private static func buildBlocks(limit: Int, blockSize: Int) -> [Range<Int>] {
        var ranges: [Range<Int>] = []
        var start = 0
        while start < limit {
            let end = min(limit, start + blockSize)
            ranges.append(start ..< end)
            start = end
        }
        return ranges
    }

    private static func rankBlockIndices(count: Int, scores: [Float]) -> [Int] {
        var indexed: [(index: Int, score: Float)] = []
        indexed.reserveCapacity(count)
        for index in 0 ..< count {
            let raw = index < scores.count ? scores[index] : 0
            let sanitized = raw.isFinite ? raw : -Float.greatestFiniteMagnitude
            indexed.append((index, sanitized))
        }
        indexed.sort { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            return lhs.index < rhs.index
        }
        return indexed.map(\.index)
    }
}

public enum PSASpectralCore {
    public static func policyShiftWeights(
        expertLogProbs: [Double],
        baseLogProbs: [Double]
    ) -> [Double] {
        let count = min(expertLogProbs.count, baseLogProbs.count)
        guard count > 0 else { return [] }
        var weights: [Double] = []
        weights.reserveCapacity(count)
        for index in 0 ..< count {
            let a = expertLogProbs[index]
            let b = baseLogProbs[index]
            let shift = (a.isFinite && b.isFinite) ? abs(a - b) : 0.0
            weights.append(shift)
        }
        return weights
    }

    public static func polarOrthogonalize(
        matrix: [[Double]],
        iterations: Int = 8
    ) -> [[Double]] {
        guard let cols = matrix.first?.count, !matrix.isEmpty, cols > 0 else { return matrix }
        let frob = sqrt(matrix.reduce(0.0) { acc, row in
            acc + row.reduce(0.0) { $0 + ($1.isFinite ? $1 * $1 : 0.0) }
        })
        guard frob > 1e-12 else { return matrix }
        var cur = matrix.map { row in row.map { $0.isFinite ? $0 / frob : 0.0 } }
        let steps = max(1, min(iterations, 20))
        for _ in 0 ..< steps {
            let xtx = gramMatrix(cur)
            cur = newtonSchulzStep(x: cur, xtx: xtx)
        }
        return cur
    }

    private static func gramMatrix(_ x: [[Double]]) -> [[Double]] {
        let rows = x.count
        let cols = x[0].count
        var gram = Array(repeating: Array(repeating: 0.0, count: cols), count: cols)
        for r in 0 ..< rows {
            for i in 0 ..< cols {
                let xi = x[r][i]
                for j in 0 ..< cols {
                    gram[i][j] += xi * x[r][j]
                }
            }
        }
        return gram
    }

    private static func newtonSchulzStep(x: [[Double]], xtx: [[Double]]) -> [[Double]] {
        let rows = x.count
        let cols = x[0].count
        var out = Array(repeating: Array(repeating: 0.0, count: cols), count: rows)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                var prod = 0.0
                for k in 0 ..< cols {
                    prod += x[r][k] * xtx[k][c]
                }
                out[r][c] = 1.5 * x[r][c] - 0.5 * prod
            }
        }
        return out
    }
}
