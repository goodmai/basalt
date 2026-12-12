import BasaltCore
import Foundation
import Testing

@Suite("Hourglass, Matryoshka, SafeBridge, LoopMDM, and VAR value-core invariants (#1295)")
struct LoopDiffusionCoreTests {
    @Test(
        "HourglassScalePlan causal right-shift guarantees no output position ever sees a future token",
        arguments: [(1, 1), (1, 3), (5, 2), (6, 2), (7, 3), (8, 4), (13, 3)]
    )
    func hourglassStrictCausalityProof(pair: (Int, Int)) throws {
        let (seqLen, factor) = pair
        let plan = try HourglassScalePlan(
            sequenceLength: seqLen,
            downsampleFactor: factor,
            outerWidth: 64,
            innerWidth: 32,
            outerHeads: 4,
            innerHeads: 2
        ).validated()
        #expect(plan.verifyStrictCausality())
        #expect(plan.rightShiftAmount == factor - 1)
        #expect(plan.paddedLength == plan.shortenedLength * factor)
        #expect(plan.paddedLength >= seqLen)
        #expect(seqLen + plan.rightShiftAmount >= plan.paddedLength)
        #expect(plan.innerAttentionFlopRatio > 0 && plan.innerAttentionFlopRatio <= 1.0)
        for pos in 0 ..< seqLen {
            let maxSeen = plan.maxInnerInputPosition(forOutputPosition: pos)
            #expect(maxSeen <= pos)
            #expect(plan.upsampleSourceGroup(forOutputPosition: pos) == pos / factor)
            #expect(plan.upsampleSubSlot(forOutputPosition: pos) == pos % factor)
        }
    }

    @Test("HourglassScalePlan rejects invalid sequence length, factor, widths, and head divisibility")
    func hourglassValidationRefusals() {
        #expect(throws: HourglassScaleError.invalidSequenceLength(0)) {
            _ = try HourglassScalePlan(sequenceLength: 0, downsampleFactor: 2, outerWidth: 32, innerWidth: 16, outerHeads: 4, innerHeads: 2).validated()
        }
        #expect(throws: HourglassScaleError.invalidDownsampleFactor(0)) {
            _ = try HourglassScalePlan(sequenceLength: 8, downsampleFactor: 0, outerWidth: 32, innerWidth: 16, outerHeads: 4, innerHeads: 2).validated()
        }
        #expect(throws: HourglassScaleError.invalidWidth(outer: 32, inner: 64)) {
            _ = try HourglassScalePlan(sequenceLength: 8, downsampleFactor: 2, outerWidth: 32, innerWidth: 64, outerHeads: 4, innerHeads: 4).validated()
        }
        #expect(throws: HourglassScaleError.invalidHeadConfiguration(width: 32, heads: 3)) {
            _ = try HourglassScalePlan(sequenceLength: 8, downsampleFactor: 2, outerWidth: 32, innerWidth: 16, outerHeads: 3, innerHeads: 2).validated()
        }
        #expect(throws: HourglassScaleError.invalidHeadConfiguration(width: 16, heads: 3)) {
            _ = try HourglassScalePlan(sequenceLength: 8, downsampleFactor: 2, outerWidth: 32, innerWidth: 16, outerHeads: 4, innerHeads: 3).validated()
        }
    }

    @Test("MatryoshkaSliceSpec validates bounds and computes monotonic parameter and KV savings")
    func matryoshkaValidationAndSavings() throws {
        let full = try MatryoshkaModelDimensions(
            hiddenSize: 64,
            heads: 4,
            kvHeads: 2,
            headDim: 16,
            intermediateSize: 128,
            layerCount: 4
        ).validated()
        let fullSlice = MatryoshkaSliceSpec(width: 64, heads: 4, kvHeads: 2, intermediateWidth: 128, depth: 4)
        let halfSlice = MatryoshkaSliceSpec(width: 32, heads: 2, kvHeads: 1, intermediateWidth: 64, depth: 2)

        let fullEst = try fullSlice.savingsEstimate(against: full)
        let halfEst = try halfSlice.savingsEstimate(against: full)
        #expect(abs(fullEst.parameterRetention - 1.0) < 1e-9)
        #expect(abs(fullEst.memorySavingsFraction) < 1e-9)
        #expect(halfEst.widthRetention == 0.5)
        #expect(halfEst.depthRetention == 0.5)
        #expect(halfEst.kvCacheRetention == 0.25)
        #expect(halfEst.parameterRetention < fullEst.parameterRetention)
        #expect(halfEst.memorySavingsFraction > 0.75)
        #expect(halfEst.flopSavingsFraction == halfEst.memorySavingsFraction)

        #expect(throws: MatryoshkaSliceError.invalidWidth(requested: 96, full: 64)) {
            _ = try MatryoshkaSliceSpec(width: 96, heads: 4, kvHeads: 2, intermediateWidth: 128, depth: 4).validated(against: full)
        }
        #expect(throws: MatryoshkaSliceError.invalidHeads(requested: 3, kvRequested: 2, fullHeads: 4, fullKVHeads: 2)) {
            _ = try MatryoshkaSliceSpec(width: 32, heads: 3, kvHeads: 2, intermediateWidth: 64, depth: 2).validated(against: full)
        }
        #expect(throws: MatryoshkaSliceError.invalidIntermediateWidth(requested: 256, full: 128)) {
            _ = try MatryoshkaSliceSpec(width: 32, heads: 2, kvHeads: 1, intermediateWidth: 256, depth: 2).validated(against: full)
        }
        #expect(throws: MatryoshkaSliceError.invalidDepth(requested: 5, full: 4)) {
            _ = try MatryoshkaSliceSpec(width: 32, heads: 2, kvHeads: 1, intermediateWidth: 64, depth: 5).validated(against: full)
        }
    }

    @Test("SafeBridgeLoopGuard detects convergence, norm explosion, oscillation, non-finite state, entropy, and refusal drift")
    func safeBridgeStateMachineTransitions() throws {
        var convergeGuard = try SafeBridgeLoopGuard(policy: SafeBridgeLoopPolicy(minLoops: 2, maxLoops: 5, convergenceTolerance: 0.05))
        #expect(convergeGuard.evaluate(SafeBridgeStepObservation(step: 0, hiddenNorm: 10.0, deltaNorm: 1.0)) == .continueLoop)
        let conv = convergeGuard.evaluate(SafeBridgeStepObservation(step: 1, hiddenNorm: 10.0, deltaNorm: 0.2))
        if case .converged(let step, let rel) = conv {
            #expect(step == 1)
            #expect(rel <= 0.05)
        } else {
            Issue.record("expected converged decision, got \(conv)")
        }
        #expect(convergeGuard.isTerminated)
        #expect(convergeGuard.evaluate(SafeBridgeStepObservation(step: 2, hiddenNorm: 10.0, deltaNorm: 0.1)) == conv)

        var nanGuard = try SafeBridgeLoopGuard(policy: SafeBridgeLoopPolicy())
        #expect(nanGuard.evaluate(SafeBridgeStepObservation(step: 0, hiddenNorm: .nan, deltaNorm: 0.1, nonFiniteCount: 1)) == .tripped(.nonFiniteState))

        var explodeGuard = try SafeBridgeLoopGuard(policy: SafeBridgeLoopPolicy(normBounds: SafeBridgeNormBounds(maxAbsolute: 100, maxGrowthRatio: 3.0, maxPerStepGrowthRatio: 2.0)))
        #expect(explodeGuard.evaluate(SafeBridgeStepObservation(step: 0, hiddenNorm: 10.0, deltaNorm: 1.0)) == .continueLoop)
        if case .tripped(.perStepGrowthExceeded) = explodeGuard.evaluate(SafeBridgeStepObservation(step: 1, hiddenNorm: 25.0, deltaNorm: 15.0)) {
        } else {
            Issue.record("expected perStepGrowthExceeded trip")
        }

        var oscGuard = try SafeBridgeLoopGuard(policy: SafeBridgeLoopPolicy(oscillationBounds: SafeBridgeOscillationBounds(cosineThreshold: -0.5, maxSignFlips: 2, twoStepCycleRatio: 0.2)))
        #expect(oscGuard.evaluate(SafeBridgeStepObservation(step: 0, hiddenNorm: 5.0, deltaNorm: 1.0, signals: SafeBridgeSignalMetrics(deltaCosine: -0.9))) == .continueLoop)
        #expect(oscGuard.evaluate(SafeBridgeStepObservation(step: 1, hiddenNorm: 5.0, deltaNorm: 1.0, signals: SafeBridgeSignalMetrics(deltaCosine: -0.9))) == .tripped(.oscillationDetected(signFlips: 2)))

        var safetyGuard = try SafeBridgeLoopGuard(
            policy: SafeBridgeLoopPolicy(safetyBounds: SafeBridgeSafetyBounds(minEntropy: 0.1, maxEntropy: 4.0, minRefusalAlignment: 0.4))
        )
        #expect(safetyGuard.evaluate(SafeBridgeStepObservation(step: 0, hiddenNorm: 5.0, deltaNorm: 0.5, signals: SafeBridgeSignalMetrics(entropy: 0.01, refusalAlignment: 0.8))) == .tripped(.entropyOutOfBounds(entropy: 0.01)))

        var refusalGuard = try SafeBridgeLoopGuard(
            policy: SafeBridgeLoopPolicy(safetyBounds: SafeBridgeSafetyBounds(minRefusalAlignment: 0.5))
        )
        #expect(refusalGuard.evaluate(SafeBridgeStepObservation(step: 0, hiddenNorm: 5.0, deltaNorm: 0.5, signals: SafeBridgeSignalMetrics(refusalAlignment: 0.2))) == .tripped(.refusalDriftExceeded(alignment: 0.2)))
    }

    @Test("SafeBridgeLoopPolicy rejects malformed bounds")
    func safeBridgePolicyValidationRefusals() {
        #expect(throws: SafeBridgePolicyError.invalidLoopRange(minLoops: 3, maxLoops: 2)) {
            _ = try SafeBridgeLoopPolicy(minLoops: 3, maxLoops: 2).validated()
        }
        #expect(throws: SafeBridgePolicyError.invalidTolerance(-0.1)) {
            _ = try SafeBridgeLoopPolicy(convergenceTolerance: -0.1).validated()
        }
        #expect(throws: SafeBridgePolicyError.invalidNormBound(0.5)) {
            _ = try SafeBridgeLoopPolicy(normBounds: SafeBridgeNormBounds(maxGrowthRatio: 0.5)).validated()
        }
        #expect(throws: SafeBridgePolicyError.invalidOscillationConfig) {
            _ = try SafeBridgeLoopPolicy(oscillationBounds: SafeBridgeOscillationBounds(maxSignFlips: 0)).validated()
        }
        #expect(throws: SafeBridgePolicyError.invalidEntropyBounds(min: 2.0, max: 1.0)) {
            _ = try SafeBridgeLoopPolicy(safetyBounds: SafeBridgeSafetyBounds(minEntropy: 2.0, maxEntropy: 1.0)).validated()
        }
        #expect(throws: SafeBridgePolicyError.invalidRefusalAlignment(1.5)) {
            _ = try SafeBridgeLoopPolicy(safetyBounds: SafeBridgeSafetyBounds(minRefusalAlignment: 1.5)).validated()
        }
    }

    @Test("LoopMDMSchedule produces monotonically decreasing mask counts ending at zero", arguments: [MaskScheduleShape.linear, MaskScheduleShape.cosine])
    func loopMDMScheduleMonotonicity(shape: MaskScheduleShape) throws {
        let schedule = try LoopMDMSchedule(
            sequenceLength: 16,
            totalSteps: 6,
            loopDepth: LoopMDMLoopDepthConfig(minDepth: 1, maxDepth: 4),
            remaskRatio: 0.15,
            noiseMode: .masked(maskTokenId: 255),
            scheduleShape: shape
        ).validated()
        let plans = schedule.allStepPlans()
        #expect(plans.count == 6)
        var prevMasks = 16
        for plan in plans {
            #expect(plan.targetRemainingMasks <= prevMasks)
            #expect(plan.targetUnmaskedCount + plan.targetRemainingMasks == 16)
            #expect((1 ... 4).contains(plan.loopDepth))
            prevMasks = plan.targetRemainingMasks
        }
        #expect(plans.last?.targetRemainingMasks == 0)
        #expect(plans.last?.maxRemaskCount == 0)
    }

    @Test("VARScaleSchedule validates monotonic scales, block-causal masks, upsample maps, and discrete diffusion isomorphism")
    func varScaleScheduleInvariants() throws {
        let schedule = try VARScaleSchedule(scales: [1, 2, 4]).validated()
        #expect(schedule.totalTokens == 7)
        #expect(schedule.finestScale == 4)
        #expect(schedule.levels.map(\.range) == [0 ..< 1, 1 ..< 3, 3 ..< 7])
        #expect(schedule.scaleIndex(forTokenOffset: 0) == 0)
        #expect(schedule.scaleIndex(forTokenOffset: 2) == 1)
        #expect(schedule.scaleIndex(forTokenOffset: 6) == 2)

        let mask = schedule.blockCausalMask()
        #expect(mask.count == 49)
        #expect(mask[0 * 7 + 0] == 0.0)
        #expect(mask[0 * 7 + 1] == -.infinity)
        #expect(mask[1 * 7 + 2] == 0.0)
        #expect(mask[2 * 7 + 1] == 0.0)
        #expect(mask[2 * 7 + 3] == -.infinity)
        #expect(mask[6 * 7 + 6] == 0.0)

        #expect(schedule.discreteDiffusionMask(atScale: 0) == [true, true, true, true, true, true, true])
        #expect(schedule.discreteDiffusionMask(atScale: 1) == [false, true, true, true, true, true, true])
        #expect(schedule.discreteDiffusionMask(atScale: 2) == [false, false, false, true, true, true, true])
        #expect(schedule.discreteDiffusionMask(atScale: 3) == [false, false, false, false, false, false, false])

        #expect(schedule.upsampleIndexMap(fromScale: 0, toSize: 4) == [0, 0, 0, 0])
        #expect(schedule.upsampleIndexMap(fromScale: 1, toSize: 4) == [0, 0, 1, 1])
        #expect(schedule.upsampleIndexMap(fromScale: 2, toSize: 4) == [0, 1, 2, 3])

        #expect(throws: VARScaleScheduleError.emptyScales) { _ = try VARScaleSchedule(scales: []).validated() }
        #expect(throws: VARScaleScheduleError.nonPositiveScale(0)) { _ = try VARScaleSchedule(scales: [0, 2]).validated() }
        #expect(throws: VARScaleScheduleError.nonMonotonicScales(previous: 2, current: 2)) {
            _ = try VARScaleSchedule(scales: [1, 2, 2]).validated()
        }
    }
}
