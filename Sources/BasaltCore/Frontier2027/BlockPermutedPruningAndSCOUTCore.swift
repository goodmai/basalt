import Foundation

public enum PruningFrontierError: Error, Sendable, Equatable, LocalizedError {
    case emptyInput(label: String)
    case invalidMatrixShape(rows: Int, cols: Int)
    case invalidBlockSize(cols: Int, blockSize: Int)
    case columnsNotDivisibleByFour(cols: Int)
    case invalidPermutation(reason: String)
    case countMismatch(label: String, expected: Int, actual: Int)
    case nonFiniteValue(label: String, index: Int)
    case invalidConfig(reason: String)
    case unsupportedDType(detail: String)

    public var errorDescription: String? {
        switch self {
        case .emptyInput(let label):
            "Frontier2027 pruning: \(label) must not be empty"
        case .invalidMatrixShape(let rows, let cols):
            "Frontier2027 pruning: invalid matrix shape \(rows)x\(cols)"
        case .invalidBlockSize(let cols, let blockSize):
            "Frontier2027 pruning: invalid blockSize \(blockSize) for \(cols) columns"
        case .columnsNotDivisibleByFour(let cols):
            "Frontier2027 pruning: column count \(cols) must be divisible by 4"
        case .invalidPermutation(let reason):
            "Frontier2027 pruning: invalid permutation (\(reason))"
        case .countMismatch(let label, let expected, let actual):
            "Frontier2027 pruning: \(label) count mismatch (expected \(expected), got \(actual))"
        case .nonFiniteValue(let label, let index):
            "Frontier2027 pruning: non-finite value in \(label) at index \(index)"
        case .invalidConfig(let reason):
            "Frontier2027 pruning: invalid configuration (\(reason))"
        case .unsupportedDType(let detail):
            "Frontier2027 pruning: unsupported dtype (\(detail))"
        }
    }
}

public struct BlockPermutationPlan: Sendable, Codable, Equatable {
    public let cols: Int
    public let blockSize: Int
    public let perm: [Int]
    public let invPerm: [Int]

    public init(cols: Int, blockSize: Int, perm: [Int], invPerm: [Int]) {
        self.cols = cols
        self.blockSize = blockSize
        self.perm = perm
        self.invPerm = invPerm
    }
}

public struct BlockPermuted24Result: Sendable, Equatable {
    public let plan: BlockPermutationPlan
    public let prunedWeight: [Float]
    public let mask: [Bool]
    public let permutedPrunedWeight: [Float]
    public let permutedMask: [Bool]

    public init(
        plan: BlockPermutationPlan,
        prunedWeight: [Float],
        mask: [Bool],
        permutedPrunedWeight: [Float],
        permutedMask: [Bool]
    ) {
        self.plan = plan
        self.prunedWeight = prunedWeight
        self.mask = mask
        self.permutedPrunedWeight = permutedPrunedWeight
        self.permutedMask = permutedMask
    }
}

public enum BlockPermuted24Core {
    public static func validateShape(cols: Int, blockSize: Int) throws(PruningFrontierError) {
        guard cols > 0 else { throw .invalidMatrixShape(rows: 0, cols: cols) }
        guard cols.isMultiple(of: 4) else { throw .columnsNotDivisibleByFour(cols: cols) }
        guard blockSize > 0, blockSize.isMultiple(of: 4), cols.isMultiple(of: blockSize) else {
            throw .invalidBlockSize(cols: cols, blockSize: blockSize)
        }
    }

    public static func validatePermutation(_ plan: BlockPermutationPlan) throws(PruningFrontierError) {
        try validateShape(cols: plan.cols, blockSize: plan.blockSize)
        guard plan.perm.count == plan.cols, plan.invPerm.count == plan.cols else {
            throw .invalidPermutation(reason: "perm and invPerm length must equal cols")
        }
        var seen = [Bool](repeating: false, count: plan.cols)
        for newIdx in 0 ..< plan.cols {
            let origIdx = plan.perm[newIdx]
            guard origIdx >= 0, origIdx < plan.cols else {
                throw .invalidPermutation(reason: "perm index out of bounds at \(newIdx)")
            }
            guard !seen[origIdx] else {
                throw .invalidPermutation(reason: "duplicate perm index \(origIdx)")
            }
            seen[origIdx] = true
            guard plan.invPerm[origIdx] == newIdx else {
                throw .invalidPermutation(reason: "invPerm mismatch at \(origIdx)")
            }
        }
    }

    public static func computeBalancedPermutation(
        colImportance: [Float],
        blockSize: Int
    ) throws(PruningFrontierError) -> BlockPermutationPlan {
        if colImportance.isEmpty { throw .emptyInput(label: "colImportance") }
        let cols = colImportance.count
        try validateShape(cols: cols, blockSize: blockSize)
        try validateFiniteFloats(colImportance, label: "colImportance")
        let numQuads = blockSize / 4
        var perm = [Int](repeating: 0, count: cols)
        var invPerm = [Int](repeating: 0, count: cols)
        var blockStart = 0
        while blockStart < cols {
            var order = Array(blockStart ..< (blockStart + blockSize))
            order.sort { lhs, rhs in
                if colImportance[lhs] != colImportance[rhs] {
                    return colImportance[lhs] > colImportance[rhs]
                }
                return lhs < rhs
            }
            for rank in 0 ..< blockSize {
                let pass = rank / numQuads
                let slot = rank % numQuads
                let quad = (pass & 1) == 0 ? slot : (numQuads - 1 - slot)
                let newCol = blockStart + quad * 4 + pass
                let origCol = order[rank]
                perm[newCol] = origCol
                invPerm[origCol] = newCol
            }
            blockStart += blockSize
        }
        return BlockPermutationPlan(cols: cols, blockSize: blockSize, perm: perm, invPerm: invPerm)
    }

    public static func prunePermuted24(
        weights: [Float],
        colNorms: [Float],
        rows: Int,
        cols: Int,
        plan: BlockPermutationPlan
    ) throws(PruningFrontierError) -> BlockPermuted24Result {
        guard rows > 0, cols > 0 else { throw .invalidMatrixShape(rows: rows, cols: cols) }
        guard plan.cols == cols else {
            throw .invalidPermutation(reason: "plan cols \(plan.cols) does not match \(cols)")
        }
        try validatePermutation(plan)
        let (expectedCount, overflow) = rows.multipliedReportingOverflow(by: cols)
        guard !overflow, weights.count == expectedCount else {
            throw .countMismatch(label: "weights", expected: overflow ? -1 : expectedCount, actual: weights.count)
        }
        guard colNorms.count == cols else {
            throw .countMismatch(label: "colNorms", expected: cols, actual: colNorms.count)
        }
        try validateFiniteFloats(weights, label: "weights")
        try validateFiniteFloats(colNorms, label: "colNorms")
        for i in colNorms.indices where colNorms[i] < 0.0 {
            throw .invalidConfig(reason: "colNorms must be non-negative")
        }
        var permMask = [Bool](repeating: false, count: expectedCount)
        var permPruned = [Float](repeating: 0, count: expectedCount)
        var origMask = [Bool](repeating: false, count: expectedCount)
        var origPruned = [Float](repeating: 0, count: expectedCount)
        let blocksPerRow = cols / 4
        for row in 0 ..< rows {
            let rowBase = row * cols
            for block in 0 ..< blocksPerRow {
                let b = block * 4
                let s0 = Swift.abs(weights[rowBase + plan.perm[b]]) * colNorms[plan.perm[b]]
                let s1 = Swift.abs(weights[rowBase + plan.perm[b + 1]]) * colNorms[plan.perm[b + 1]]
                let s2 = Swift.abs(weights[rowBase + plan.perm[b + 2]]) * colNorms[plan.perm[b + 2]]
                let s3 = Swift.abs(weights[rowBase + plan.perm[b + 3]]) * colNorms[plan.perm[b + 3]]
                let (i0, i1) = topTwoInQuad(s0, s1, s2, s3)
                for off in [i0, i1] {
                    let pCol = b + off
                    let oCol = plan.perm[pCol]
                    let val = weights[rowBase + oCol]
                    permMask[rowBase + pCol] = true
                    permPruned[rowBase + pCol] = val
                    origMask[rowBase + oCol] = true
                    origPruned[rowBase + oCol] = val
                }
            }
        }
        return BlockPermuted24Result(
            plan: plan,
            prunedWeight: origPruned,
            mask: origMask,
            permutedPrunedWeight: permPruned,
            permutedMask: permMask
        )
    }

    private static func topTwoInQuad(_ s0: Float, _ s1: Float, _ s2: Float, _ s3: Float) -> (Int, Int) {
        let vals = (s0, s1, s2, s3)
        var bestIdx = 0
        var bestVal = vals.0
        var secondIdx = 1
        var secondVal = vals.1
        if secondVal > bestVal {
            swap(&bestIdx, &secondIdx)
            swap(&bestVal, &secondVal)
        }
        for (idx, val) in [(2, vals.2), (3, vals.3)] {
            if val > bestVal {
                secondIdx = bestIdx
                secondVal = bestVal
                bestIdx = idx
                bestVal = val
            } else if val > secondVal {
                secondIdx = idx
                secondVal = val
            }
        }
        return bestIdx < secondIdx ? (bestIdx, secondIdx) : (secondIdx, bestIdx)
    }

    fileprivate static func validateFiniteFloats(_ values: [Float], label: String) throws(PruningFrontierError) {
        for i in values.indices where !values[i].isFinite {
            throw .nonFiniteValue(label: label, index: i)
        }
    }
}

public struct SCOUTRadiusBounds: Sendable, Codable, Equatable {
    public var minRadius: Double
    public var maxRadius: Double
    public var maxStepNorm: Double

    public init(minRadius: Double = 1e-4, maxRadius: Double = 1.0, maxStepNorm: Double = 0.5) {
        self.minRadius = minRadius
        self.maxRadius = maxRadius
        self.maxStepNorm = maxStepNorm
    }
}

public struct SCOUTAdaptationFactors: Sendable, Codable, Equatable {
    public var shrink: Double
    public var expand: Double

    public init(shrink: Double = 0.5, expand: Double = 1.25) {
        self.shrink = shrink
        self.expand = expand
    }
}

public struct SCOUTConfig: Sendable, Codable, Equatable {
    public var targetKL: Double
    public var initialRadius: Double
    public var bounds: SCOUTRadiusBounds
    public var factors: SCOUTAdaptationFactors

    public init(
        targetKL: Double = 0.05,
        initialRadius: Double = 0.1,
        bounds: SCOUTRadiusBounds = .init(),
        factors: SCOUTAdaptationFactors = .init()
    ) {
        self.targetKL = targetKL
        self.initialRadius = initialRadius
        self.bounds = bounds
        self.factors = factors
    }

    public func validate() throws(PruningFrontierError) {
        guard targetKL.isFinite, targetKL > 0.0 else {
            throw .invalidConfig(reason: "targetKL must be finite and positive")
        }
        guard initialRadius.isFinite, initialRadius > 0.0 else {
            throw .invalidConfig(reason: "initialRadius must be finite and positive")
        }
        guard bounds.minRadius.isFinite, bounds.minRadius > 0.0,
              bounds.maxRadius.isFinite, bounds.maxRadius >= bounds.minRadius,
              bounds.maxStepNorm.isFinite, bounds.maxStepNorm > 0.0 else {
            throw .invalidConfig(reason: "radius bounds must be finite and ordered positive")
        }
        guard factors.shrink.isFinite, factors.shrink > 0.0, factors.shrink < 1.0,
              factors.expand.isFinite, factors.expand >= 1.0 else {
            throw .invalidConfig(reason: "adaptation factors must satisfy 0 < shrink < 1 <= expand")
        }
    }
}

public struct SCOUTStepDecision: Sendable, Equatable {
    public let accepted: Bool
    public let klDivergence: Double
    public let appliedStep: [Double]
    public let appliedStepNorm: Double
    public let nextRadius: Double

    public init(
        accepted: Bool,
        klDivergence: Double,
        appliedStep: [Double],
        appliedStepNorm: Double,
        nextRadius: Double
    ) {
        self.accepted = accepted
        self.klDivergence = klDivergence
        self.appliedStep = appliedStep
        self.appliedStepNorm = appliedStepNorm
        self.nextRadius = nextRadius
    }
}

public enum SCOUTCore {
    public static func computeKL(
        teacherLogits: [Double],
        studentLogits: [Double]
    ) throws(PruningFrontierError) -> Double {
        if teacherLogits.isEmpty { throw .emptyInput(label: "teacherLogits") }
        guard teacherLogits.count == studentLogits.count else {
            throw .countMismatch(label: "studentLogits", expected: teacherLogits.count, actual: studentLogits.count)
        }
        try validateFiniteDoubles(teacherLogits, label: "teacherLogits")
        try validateFiniteDoubles(studentLogits, label: "studentLogits")
        let tLSE = logSumExp(teacherLogits)
        let sLSE = logSumExp(studentLogits)
        guard tLSE.isFinite, sLSE.isFinite else {
            throw .nonFiniteValue(label: "logSumExp", index: 0)
        }
        var kl = 0.0
        for i in teacherLogits.indices {
            let tLogP = teacherLogits[i] - tLSE
            let sLogP = studentLogits[i] - sLSE
            let tProb = Foundation.exp(tLogP)
            if tProb == 0.0 { continue }
            kl += tProb * (tLogP - sLogP)
        }
        guard kl.isFinite else {
            throw .nonFiniteValue(label: "kl", index: 0)
        }
        return Swift.max(0.0, kl)
    }

    public static func trustRegionStep(
        gradient: [Double],
        klDivergence: Double,
        currentRadius: Double,
        config: SCOUTConfig = .init()
    ) throws(PruningFrontierError) -> SCOUTStepDecision {
        try config.validate()
        if gradient.isEmpty { throw .emptyInput(label: "gradient") }
        try validateFiniteDoubles(gradient, label: "gradient")
        let clampedRadius = safeRadius(currentRadius, config: config)
        let shrunkRadius = Swift.max(config.bounds.minRadius, clampedRadius * config.factors.shrink)
        guard klDivergence.isFinite, klDivergence >= 0.0 else {
            return rejectedDecision(count: gradient.count, kl: klDivergence, nextRadius: shrunkRadius)
        }
        var normSq = 0.0
        for g in gradient { normSq += g * g }
        let gradNorm = Foundation.sqrt(normSq)
        guard gradNorm.isFinite, gradNorm > 0.0 else {
            return rejectedDecision(count: gradient.count, kl: klDivergence, nextRadius: shrunkRadius)
        }
        if klDivergence > config.targetKL {
            return rejectedDecision(count: gradient.count, kl: klDivergence, nextRadius: shrunkRadius)
        }
        let maxNorm = Swift.min(clampedRadius, config.bounds.maxStepNorm)
        let scale = gradNorm > maxNorm ? (maxNorm / gradNorm) : 1.0
        var step = [Double](repeating: 0.0, count: gradient.count)
        var stepNormSq = 0.0
        for i in gradient.indices {
            let v = -gradient[i] * scale
            step[i] = v
            stepNormSq += v * v
        }
        let nextRadius = klDivergence <= config.targetKL * 0.5
            ? Swift.min(config.bounds.maxRadius, clampedRadius * config.factors.expand)
            : clampedRadius
        return SCOUTStepDecision(
            accepted: true,
            klDivergence: klDivergence,
            appliedStep: step,
            appliedStepNorm: Foundation.sqrt(stepNormSq),
            nextRadius: nextRadius
        )
    }

    private static func safeRadius(_ currentRadius: Double, config: SCOUTConfig) -> Double {
        guard currentRadius.isFinite, currentRadius > 0.0 else { return config.bounds.minRadius }
        return Swift.min(Swift.max(currentRadius, config.bounds.minRadius), config.bounds.maxRadius)
    }

    private static func rejectedDecision(count: Int, kl: Double, nextRadius: Double) -> SCOUTStepDecision {
        SCOUTStepDecision(
            accepted: false,
            klDivergence: kl,
            appliedStep: [Double](repeating: 0.0, count: count),
            appliedStepNorm: 0.0,
            nextRadius: nextRadius
        )
    }

    private static func logSumExp(_ values: [Double]) -> Double {
        var maxVal = values[0]
        for i in 1 ..< values.count where values[i] > maxVal {
            maxVal = values[i]
        }
        var sumExp = 0.0
        for v in values {
            sumExp += Foundation.exp(v - maxVal)
        }
        return maxVal + Foundation.log(sumExp)
    }

    private static func validateFiniteDoubles(_ values: [Double], label: String) throws(PruningFrontierError) {
        for i in values.indices where !values[i].isFinite {
            throw .nonFiniteValue(label: label, index: i)
        }
    }
}

public struct ProgPruneConfig: Sendable, Codable, Equatable {
    public var minKeepRatio: Double
    public var maxKeepRatio: Double
    public var minKeepTokens: Int
    public var scheduleExponent: Double

    public init(
        minKeepRatio: Double = 0.25,
        maxKeepRatio: Double = 1.0,
        minKeepTokens: Int = 1,
        scheduleExponent: Double = 1.0
    ) {
        self.minKeepRatio = minKeepRatio
        self.maxKeepRatio = maxKeepRatio
        self.minKeepTokens = minKeepTokens
        self.scheduleExponent = scheduleExponent
    }

    public func validate() throws(PruningFrontierError) {
        guard minKeepRatio.isFinite, maxKeepRatio.isFinite,
              minKeepRatio > 0.0, minKeepRatio <= maxKeepRatio, maxKeepRatio <= 1.0 else {
            throw .invalidConfig(reason: "keep ratios must satisfy 0 < minKeepRatio <= maxKeepRatio <= 1")
        }
        guard minKeepTokens >= 0 else {
            throw .invalidConfig(reason: "minKeepTokens must be non-negative")
        }
        guard scheduleExponent.isFinite, scheduleExponent > 0.0 else {
            throw .invalidConfig(reason: "scheduleExponent must be finite and positive")
        }
    }
}

public struct TokenPruneSelection: Sendable, Equatable {
    public let keptIndices: [Int]
    public let prunedIndices: [Int]
    public let clampedProgress: Double
    public let keepRatio: Double

    public init(keptIndices: [Int], prunedIndices: [Int], clampedProgress: Double, keepRatio: Double) {
        self.keptIndices = keptIndices
        self.prunedIndices = prunedIndices
        self.clampedProgress = clampedProgress
        self.keepRatio = keepRatio
    }
}

public enum ProgPruneCore {
    public static func keepRatio(
        progress: Double,
        config: ProgPruneConfig = .init()
    ) throws(PruningFrontierError) -> (clampedProgress: Double, ratio: Double) {
        try config.validate()
        guard !progress.isNaN else {
            throw .nonFiniteValue(label: "progress", index: 0)
        }
        let clamped: Double
        if !progress.isFinite {
            clamped = progress == .infinity ? 1.0 : 0.0
        } else {
            clamped = Swift.min(Swift.max(progress, 0.0), 1.0)
        }
        let decay = Foundation.pow(clamped, config.scheduleExponent)
        let ratio = config.maxKeepRatio - (config.maxKeepRatio - config.minKeepRatio) * decay
        return (clamped, ratio)
    }

    public static func selectTokens(
        scores: [Float],
        progress: Double,
        config: ProgPruneConfig = .init()
    ) throws(PruningFrontierError) -> TokenPruneSelection {
        let (clamped, ratio) = try keepRatio(progress: progress, config: config)
        if scores.isEmpty {
            return TokenPruneSelection(keptIndices: [], prunedIndices: [], clampedProgress: clamped, keepRatio: ratio)
        }
        try BlockPermuted24Core.validateFiniteFloats(scores, label: "scores")
        let rawKeep = Int(Foundation.ceil(Double(scores.count) * ratio))
        let keepCount = Swift.min(scores.count, Swift.max(Swift.min(config.minKeepTokens, scores.count), rawKeep))
        var order = Array(scores.indices)
        order.sort { lhs, rhs in
            if scores[lhs] != scores[rhs] { return scores[lhs] > scores[rhs] }
            return lhs < rhs
        }
        var keptSet = [Bool](repeating: false, count: scores.count)
        for i in 0 ..< keepCount {
            keptSet[order[i]] = true
        }
        var kept: [Int] = []
        var pruned: [Int] = []
        kept.reserveCapacity(keepCount)
        pruned.reserveCapacity(scores.count - keepCount)
        for idx in scores.indices {
            if keptSet[idx] { kept.append(idx) } else { pruned.append(idx) }
        }
        return TokenPruneSelection(keptIndices: kept, prunedIndices: pruned, clampedProgress: clamped, keepRatio: ratio)
    }
}

public struct EncodeMixReadConfig: Sendable, Codable, Equatable {
    public var mixStartLayer: Int
    public var pruneStartLayer: Int
    public var pruneConfig: ProgPruneConfig

    public init(mixStartLayer: Int, pruneStartLayer: Int, pruneConfig: ProgPruneConfig = .init()) {
        self.mixStartLayer = mixStartLayer
        self.pruneStartLayer = pruneStartLayer
        self.pruneConfig = pruneConfig
    }

    public func validate() throws(PruningFrontierError) {
        guard mixStartLayer >= 0, pruneStartLayer >= mixStartLayer else {
            throw .invalidConfig(reason: "require 0 <= mixStartLayer <= pruneStartLayer")
        }
        try pruneConfig.validate()
    }
}

public struct CrossModalPrunePlan: Sendable, Equatable {
    public let keptVisualIndices: [Int]
    public let keptTextIndices: [Int]
    public let didPrune: Bool

    public init(keptVisualIndices: [Int], keptTextIndices: [Int], didPrune: Bool) {
        self.keptVisualIndices = keptVisualIndices
        self.keptTextIndices = keptTextIndices
        self.didPrune = didPrune
    }
}

public enum EncodeMixReadCore {
    public static func shouldPrune(
        atLayer layer: Int,
        config: EncodeMixReadConfig
    ) throws(PruningFrontierError) -> Bool {
        try config.validate()
        guard layer >= 0 else {
            throw .invalidConfig(reason: "layer must be non-negative")
        }
        return layer >= config.pruneStartLayer
    }

    public static func planCrossModal(
        visualScores: [Float],
        textCount: Int,
        layer: Int,
        progress: Double,
        config: EncodeMixReadConfig
    ) throws(PruningFrontierError) -> CrossModalPrunePlan {
        guard textCount >= 0 else {
            throw .invalidConfig(reason: "textCount must be non-negative")
        }
        let pruneActive = try shouldPrune(atLayer: layer, config: config)
        let keptText = Array(0 ..< textCount)
        if visualScores.isEmpty {
            return CrossModalPrunePlan(keptVisualIndices: [], keptTextIndices: keptText, didPrune: false)
        }
        try BlockPermuted24Core.validateFiniteFloats(visualScores, label: "visualScores")
        if !pruneActive {
            return CrossModalPrunePlan(
                keptVisualIndices: Array(0 ..< visualScores.count),
                keptTextIndices: keptText,
                didPrune: false
            )
        }
        let selection = try ProgPruneCore.selectTokens(scores: visualScores, progress: progress, config: config.pruneConfig)
        return CrossModalPrunePlan(keptVisualIndices: selection.keptIndices, keptTextIndices: keptText, didPrune: true)
    }
}
