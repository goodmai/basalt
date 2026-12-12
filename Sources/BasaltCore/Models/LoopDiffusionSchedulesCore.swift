import Foundation

public enum DiscreteNoiseMode: Codable, Equatable, Sendable {
    case masked(maskTokenId: Int)
    case uniform(vocabularySize: Int)
}

public enum MaskScheduleShape: Codable, Equatable, Sendable {
    case linear
    case cosine
}

public enum LoopMDMScheduleError: Error, Equatable, Sendable {
    case invalidSequenceLength(Int)
    case invalidTotalSteps(Int)
    case invalidLoopDepthRange(min: Int, max: Int)
    case invalidRemaskRatio(Double)
    case invalidNoiseMode(DiscreteNoiseMode)
}

public struct LoopMDMStepPlan: Codable, Equatable, Sendable {
    public let step: Int
    public let targetUnmaskedCount: Int
    public let targetRemainingMasks: Int
    public let loopDepth: Int
    public let maxRemaskCount: Int
}

public struct LoopMDMLoopDepthConfig: Codable, Equatable, Sendable {
    public let minDepth: Int
    public let maxDepth: Int

    public init(minDepth: Int = 1, maxDepth: Int = 4) {
        self.minDepth = minDepth
        self.maxDepth = maxDepth
    }
}

public struct LoopMDMSchedule: Codable, Equatable, Sendable {
    public let sequenceLength: Int
    public let totalSteps: Int
    public let loopDepth: LoopMDMLoopDepthConfig
    public let remaskRatio: Double
    public let noiseMode: DiscreteNoiseMode
    public let scheduleShape: MaskScheduleShape

    public init(
        sequenceLength: Int,
        totalSteps: Int,
        loopDepth: LoopMDMLoopDepthConfig = LoopMDMLoopDepthConfig(),
        remaskRatio: Double = 0.0,
        noiseMode: DiscreteNoiseMode = .masked(maskTokenId: 0),
        scheduleShape: MaskScheduleShape = .cosine
    ) {
        self.sequenceLength = sequenceLength
        self.totalSteps = totalSteps
        self.loopDepth = loopDepth
        self.remaskRatio = remaskRatio
        self.noiseMode = noiseMode
        self.scheduleShape = scheduleShape
    }

    public func validated() throws(LoopMDMScheduleError) -> Self {
        guard sequenceLength >= 1 else { throw .invalidSequenceLength(sequenceLength) }
        guard totalSteps >= 1 else { throw .invalidTotalSteps(totalSteps) }
        guard loopDepth.minDepth >= 1, loopDepth.maxDepth >= loopDepth.minDepth else {
            throw .invalidLoopDepthRange(min: loopDepth.minDepth, max: loopDepth.maxDepth)
        }
        guard remaskRatio.isFinite, remaskRatio >= 0.0, remaskRatio < 1.0 else {
            throw .invalidRemaskRatio(remaskRatio)
        }
        switch noiseMode {
        case .masked(let maskTokenId):
            guard maskTokenId >= 0 else { throw .invalidNoiseMode(noiseMode) }
        case .uniform(let vocabularySize):
            guard vocabularySize >= 2 else { throw .invalidNoiseMode(noiseMode) }
        }
        return self
    }

    public func progressFraction(forStep step: Int) -> Double {
        let clampedStep = min(max(step, 0), max(totalSteps - 1, 0))
        let linearProgress = Double(clampedStep + 1) / Double(max(totalSteps, 1))
        switch scheduleShape {
        case .linear:
            return linearProgress
        case .cosine:
            return 1.0 - Foundation.cos(linearProgress * Double.pi * 0.5)
        }
    }

    public func loopDepthForMaskFraction(_ remainingMaskFraction: Double) -> Int {
        let clamped = min(max(remainingMaskFraction.isFinite ? remainingMaskFraction : 1.0, 0.0), 1.0)
        let ambiguity = 4.0 * clamped * (1.0 - clamped)
        let span = Double(loopDepth.maxDepth - loopDepth.minDepth)
        let scaled = Double(loopDepth.minDepth) + (span * max(ambiguity, clamped)).rounded()
        return min(max(Int(scaled), loopDepth.minDepth), loopDepth.maxDepth)
    }

    public func stepPlan(for step: Int) -> LoopMDMStepPlan {
        let clamped = min(max(step, 0), max(totalSteps - 1, 0))
        let progress = progressFraction(forStep: clamped)
        let isFinal = clamped >= totalSteps - 1
        let rawUnmasked = isFinal ? sequenceLength : Int((Double(sequenceLength) * progress).rounded(.up))
        let targetUnmasked = min(max(rawUnmasked, 1), sequenceLength)
        let targetRemaining = sequenceLength - targetUnmasked
        let priorMaskFraction = Double(sequenceLength - (clamped == 0 ? 0 : Int((Double(sequenceLength) * progressFraction(forStep: clamped - 1)).rounded(.up)))) / Double(max(sequenceLength, 1))
        let depth = loopDepthForMaskFraction(priorMaskFraction)
        let remaskLimit = isFinal ? 0 : Int((Double(targetUnmasked) * remaskRatio).rounded(.down))
        return LoopMDMStepPlan(
            step: clamped,
            targetUnmaskedCount: targetUnmasked,
            targetRemainingMasks: targetRemaining,
            loopDepth: depth,
            maxRemaskCount: max(0, remaskLimit)
        )
    }

    public func allStepPlans() -> [LoopMDMStepPlan] {
        var plans: [LoopMDMStepPlan] = []
        plans.reserveCapacity(totalSteps)
        var highestUnmasked = 0
        for step in 0 ..< totalSteps {
            let raw = stepPlan(for: step)
            let monotonicUnmasked = step == totalSteps - 1
                ? sequenceLength
                : min(sequenceLength, max(raw.targetUnmaskedCount, highestUnmasked))
            highestUnmasked = monotonicUnmasked
            let remaining = sequenceLength - monotonicUnmasked
            plans.append(
                LoopMDMStepPlan(
                    step: step,
                    targetUnmaskedCount: monotonicUnmasked,
                    targetRemainingMasks: remaining,
                    loopDepth: raw.loopDepth,
                    maxRemaskCount: step == totalSteps - 1 ? 0 : min(raw.maxRemaskCount, max(0, monotonicUnmasked - 1))
                )
            )
        }
        return plans
    }
}

public enum VARScaleScheduleError: Error, Equatable, Sendable {
    case emptyScales
    case nonPositiveScale(Int)
    case nonMonotonicScales(previous: Int, current: Int)
}

public struct VARScaleLevel: Codable, Equatable, Sendable {
    public let index: Int
    public let size: Int
    public let startOffset: Int
    public let endOffset: Int

    public var range: Range<Int> { startOffset ..< endOffset }
}

public struct VARScaleSchedule: Codable, Equatable, Sendable {
    public let scales: [Int]

    public init(scales: [Int]) {
        self.scales = scales
    }

    public func validated() throws(VARScaleScheduleError) -> Self {
        guard !scales.isEmpty else { throw .emptyScales }
        var previous = 0
        for size in scales {
            guard size >= 1 else { throw .nonPositiveScale(size) }
            if previous > 0, size <= previous {
                throw .nonMonotonicScales(previous: previous, current: size)
            }
            previous = size
        }
        return self
    }

    public var totalTokens: Int {
        scales.reduce(0, +)
    }

    public var finestScale: Int {
        scales.last ?? 0
    }

    public var levels: [VARScaleLevel] {
        var result: [VARScaleLevel] = []
        result.reserveCapacity(scales.count)
        var offset = 0
        for (index, size) in scales.enumerated() {
            let next = offset + size
            result.append(VARScaleLevel(index: index, size: size, startOffset: offset, endOffset: next))
            offset = next
        }
        return result
    }

    public func scaleIndex(forTokenOffset offset: Int) -> Int {
        var cursor = 0
        for (index, size) in scales.enumerated() {
            if offset < cursor + size {
                return index
            }
            cursor += size
        }
        return max(0, scales.count - 1)
    }

    public func blockCausalMask() -> [Float] {
        let total = totalTokens
        guard total > 0 else { return [] }
        var scaleByPosition: [Int] = []
        scaleByPosition.reserveCapacity(total)
        for (scaleIdx, size) in scales.enumerated() {
            for _ in 0 ..< size {
                scaleByPosition.append(scaleIdx)
            }
        }
        var matrix = [Float](repeating: -.infinity, count: total * total)
        for row in 0 ..< total {
            let rowScale = scaleByPosition[row]
            let rowBase = row * total
            for col in 0 ..< total where scaleByPosition[col] <= rowScale {
                matrix[rowBase + col] = 0.0
            }
        }
        return matrix
    }

    public func discreteDiffusionMask(atScale scaleIndex: Int) -> [Bool] {
        let clampedScale = max(0, scaleIndex)
        var mask: [Bool] = []
        mask.reserveCapacity(totalTokens)
        for (idx, size) in scales.enumerated() {
            let isMasked = idx >= clampedScale
            for _ in 0 ..< size {
                mask.append(isMasked)
            }
        }
        return mask
    }

    public func upsampleIndexMap(fromScale scaleIndex: Int, toSize targetSize: Int) -> [Int] {
        guard scaleIndex >= 0, scaleIndex < scales.count, targetSize >= 1 else { return [] }
        let sourceSize = scales[scaleIndex]
        var mapping: [Int] = []
        mapping.reserveCapacity(targetSize)
        for targetPos in 0 ..< targetSize {
            let mapped = min(sourceSize - 1, (targetPos * sourceSize) / targetSize)
            mapping.append(mapped)
        }
        return mapping
    }
}
