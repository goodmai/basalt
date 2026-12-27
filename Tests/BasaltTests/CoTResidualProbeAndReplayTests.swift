import BasaltCore
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltInference

private enum SimulatedTrialEvaluationError: Error, Equatable {
    case collapsedOutput
    case guardrailBreach
}

@Suite("CoT Residual Probe & Reversible Trial Replay Tests (#1778)", .serialized)
struct CoTResidualProbeAndReplayTests {
    private static func makeSpanActivations(
        hiddenSize: Int,
        samples: Int,
        activeStart: Int,
        retainStart: Int,
        seed: UInt64
    ) -> CoTSpanActivations {
        let state = MLXRandom.RandomState(seed: seed)
        return withRandomState(state) {
            var targetRows: [Float] = []
            var retainRows: [Float] = []
            targetRows.reserveCapacity(samples * hiddenSize)
            retainRows.reserveCapacity(samples * hiddenSize)
            for row in 0 ..< samples {
                let phase = Float(row) * 0.45
                for col in 0 ..< hiddenSize {
                    let baseRetain: Float = (col >= retainStart && col < retainStart + 4) ? 2.0 : 0.0
                    let noise = sin(Float(row * 17 + col * 7 + Int(seed % 19)) * 0.13) * 0.01
                    retainRows.append(baseRetain + noise)
                    var targetVal = baseRetain + noise
                    if col == activeStart {
                        targetVal += 4.0 + cos(phase) * 0.25
                    } else if col == activeStart + 1 {
                        targetVal += sin(phase) * 2.5
                    } else if col == activeStart + 2 {
                        targetVal += cos(phase * 1.7) * 1.8
                    }
                    targetRows.append(targetVal)
                }
            }
            let target = MLXArray(targetRows, [samples, hiddenSize])
            let retain = MLXArray(retainRows, [samples, hiddenSize])
            eval(target, retain)
            return CoTSpanActivations(target: target, retain: retain)
        }
    }

    private static func assertOrthonormalBasis(
        _ basis: CoTSpanDirectionBasis,
        expectedHidden: Int,
        expectedRank: Int
    ) {
        #expect(basis.hiddenSize == expectedHidden)
        #expect(basis.effectiveRank == expectedRank)
        #expect(basis.orthonormalBasis.shape == [expectedHidden, expectedRank])
        #expect(basis.meanDifference.shape == [expectedHidden])
        #expect(basis.singularValues.count == expectedRank)
        #expect(basis.singularValues.allSatisfy { $0.isFinite && $0 > 0 })
        #expect(basis.orthonormalityError < 1e-5)

        let q = basis.orthonormalBasis
        let gramErr = MLX.max(MLX.abs(MLX.matmul(q.T, q) - MLXArray.eye(expectedRank, dtype: .float32)))
        let meanNorm = MLX.sqrt(MLX.sum(basis.meanDifference * basis.meanDifference))
        let col0Align = MLX.sum(q[0..., 0] * basis.meanDifference)
        eval(gramErr, meanNorm, col0Align)
        #expect(gramErr.item(Float.self) < 1e-5)
        #expect(abs(meanNorm.item(Float.self) - 1.0) < 1e-5)
        #expect(col0Align.item(Float.self) > 1.0 - 1e-5)
    }

    @Test("CoTResidualProbeMLX extracts orthonormal rank-k bases and distinguishes thinking vs finalAnswer spans")
    func cotProbeOrthonormalRankKAndSpanSeparation() throws {
        let input = CoTResidualProbeInput(
            promptBoundary: Self.makeSpanActivations(hiddenSize: 32, samples: 24, activeStart: 0, retainStart: 24, seed: 17781),
            thinkingSpan: Self.makeSpanActivations(hiddenSize: 32, samples: 24, activeStart: 8, retainStart: 24, seed: 17782),
            finalAnswerSpan: Self.makeSpanActivations(hiddenSize: 32, samples: 24, activeStart: 16, retainStart: 24, seed: 17783)
        )
        let config = CoTResidualProbeConfig(rank: 3, winsorQuantile: 0.995, orthogonalizeAgainstRetainMean: true)
        let result = try CoTResidualProbeMLX.extract(input: input, config: config)

        for span in CoTResidualSpanKind.allCases {
            Self.assertOrthonormalBasis(result.basis(for: span), expectedHidden: 32, expectedRank: 3)
        }
        #expect(abs(result.cosineSimilarity(between: .thinkingSpan, and: .finalAnswerSpan)) < 1e-2)
        #expect(result.subspaceOverlap(between: .thinkingSpan, and: .finalAnswerSpan) < 1e-2)
        #expect(abs(result.cosineSimilarity(between: .promptBoundary, and: .thinkingSpan)) < 1e-2)
        #expect(abs(result.cosineSimilarity(between: .promptBoundary, and: .finalAnswerSpan)) < 1e-2)
        #expect(abs(result.cosineSimilarity(between: .thinkingSpan, and: .thinkingSpan) - 1.0) < 1e-5)
        #expect(abs(result.subspaceOverlap(between: .finalAnswerSpan, and: .finalAnswerSpan) - 1.0) < 1e-5)
    }

    @Test("CoTResidualProbeMLX collapses 4D and flattened multi-stream states and projects rank-k weights")
    func cotProbeMultiStreamCollapseAndRankKProjection() throws {
        let base = Self.makeSpanActivations(hiddenSize: 16, samples: 16, activeStart: 2, retainStart: 12, seed: 17784)
        let target4D = MLX.stacked([base.target, base.target * Float(1.5), base.target * Float(0.5), base.target], axis: 1)
            .reshaped([2, 8, 4, 16])
        let retain4D = MLX.stacked([base.retain, base.retain, base.retain, base.retain], axis: 1)
            .reshaped([2, 8, 4, 16])
        eval(target4D, retain4D)

        let cfg = CoTResidualProbeConfig(rank: 2, streamCount: 4)
        let from4D = try CoTResidualProbeMLX.extractSpanBasis(
            span: .thinkingSpan,
            activations: CoTSpanActivations(target: target4D, retain: retain4D),
            config: cfg
        )
        let fromFlat = try CoTResidualProbeMLX.extractSpanBasis(
            span: .thinkingSpan,
            activations: CoTSpanActivations(target: target4D.reshaped([2, 8, 64]), retain: retain4D.reshaped([2, 8, 64])),
            config: cfg
        )
        let dirDiff = MLX.max(MLX.abs(from4D.meanDifference - fromFlat.meanDifference))
        eval(dirDiff)
        #expect(from4D.effectiveRank == 2)
        #expect(from4D.orthonormalityError < 1e-5)
        #expect(dirDiff.item(Float.self) < 1e-5)
        try Self.assertRankKProjectionInvariants(basis: from4D.orthonormalBasis)
    }

    @Test("CoTResidualProbeMLX fails closed on non-finite tensors, invalid rank, and zero diff")
    func cotProbeValidationErrors() {
        let valid = Self.makeSpanActivations(hiddenSize: 8, samples: 6, activeStart: 0, retainStart: 4, seed: 17786)
        let nanTensor = MLXArray([Float.nan, 1, 2, 3, 4, 5, 6, 7], [1, 8])
        #expect(throws: HardExcisionError.nonFiniteTensor(name: "cot_thinkingSpan_target")) {
            _ = try CoTResidualProbeMLX.extractSpanBasis(
                span: .thinkingSpan,
                activations: CoTSpanActivations(target: nanTensor, retain: valid.retain)
            )
        }
        #expect(throws: HardExcisionError.shapeMismatch(expected: "rank in 1...8", actual: "12")) {
            _ = try CoTResidualProbeMLX.extractSpanBasis(
                span: .finalAnswerSpan,
                activations: valid,
                config: CoTResidualProbeConfig(rank: 12)
            )
        }
        #expect(throws: HardExcisionError.self) {
            _ = try CoTResidualProbeMLX.extractSpanBasis(
                span: .promptBoundary,
                activations: CoTSpanActivations(target: valid.retain, retain: valid.retain)
            )
        }
    }
}

extension CoTResidualProbeAndReplayTests {
    private static func assertRankKProjectionInvariants(basis: MLXArray) throws {
        let weight = withRandomState(MLXRandom.RandomState(seed: 17785)) {
            MLXRandom.normal([16, 16], dtype: .float32) * Float(0.5)
        }
        let ablatedWrite = try CoTResidualProbeMLX.projectWeight(
            weight: weight,
            basis: basis,
            alpha: 1.0,
            side: .write,
            preserveRowNorms: false
        )
        let writeResidual = MLX.max(MLX.abs(MLX.matmul(basis.T, ablatedWrite)))
        let ablatedNormPreserved = try CoTResidualProbeMLX.projectWeight(
            weight: weight,
            basis: basis,
            alpha: 0.75,
            side: .write,
            preserveRowNorms: true
        )
        let rowNormDiff = MLX.max(MLX.abs(
            MLX.sqrt(MLX.sum(weight * weight, axis: 1))
                - MLX.sqrt(MLX.sum(ablatedNormPreserved * ablatedNormPreserved, axis: 1))
        ))
        let ablatedRead = try CoTResidualProbeMLX.projectWeight(
            weight: weight,
            basis: basis,
            alpha: 1.0,
            side: .read,
            preserveRowNorms: false
        )
        let readResidual = MLX.max(MLX.abs(MLX.matmul(ablatedRead, basis)))
        eval(writeResidual, rowNormDiff, readResidual)
        #expect(writeResidual.item(Float.self) < 1e-5)
        #expect(rowNormDiff.item(Float.self) < 1e-5)
        #expect(readResidual.item(Float.self) < 1e-5)
    }

    private static func makeThreeCandidateTrials(
        oProjPath: String,
        downProjPath: String,
        snapshot: BaselineWeightSnapshot
    ) throws -> [[TrialWeightPatch]] {
        let probeStates = makeSpanActivations(hiddenSize: 64, samples: 20, activeStart: 4, retainStart: 48, seed: 17787)
        let spanBasis = try CoTResidualProbeMLX.extractSpanBasis(
            span: .finalAnswerSpan,
            activations: probeStates,
            config: CoTResidualProbeConfig(rank: 3)
        )
        let downEntry = try #require(snapshot.entry(for: downProjPath))
        let deltaTrial0 = MLXArray([Float](repeating: 0.15, count: downEntry.shape.reduce(1, *)), downEntry.shape)
        let replacementTrial1 = downEntry.materializeArray().asType(.float32) * Float(0.5)
        eval(deltaTrial0, replacementTrial1)
        return [
            [
                TrialWeightPatch(
                    path: oProjPath,
                    mutation: .multiRankProjection(basis: spanBasis.orthonormalBasis, alpha: 0.85, side: .write, preserveRowNorms: true)
                ),
                TrialWeightPatch(path: downProjPath, mutation: .additiveDelta(deltaTrial0)),
            ],
            [
                TrialWeightPatch(
                    path: oProjPath,
                    mutation: .multiRankProjection(basis: spanBasis.orthonormalBasis, alpha: 1.25, side: .write, preserveRowNorms: false)
                ),
                TrialWeightPatch(path: downProjPath, mutation: .replacement(replacementTrial1)),
            ],
            [
                TrialWeightPatch(
                    path: oProjPath,
                    mutation: .multiRankProjection(basis: spanBasis.orthonormalBasis, alpha: 0.45, side: .write, preserveRowNorms: true)
                ),
            ],
        ]
    }

    private static func assertThreeTrialOutcomes(_ report: ReversibleTrialBatchReport<Double>) {
        #expect(report.outcomes.count == 3)
        for outcome in report.outcomes {
            #expect(outcome.baselineBeforeTrial.allExact)
            #expect(outcome.baselineBeforeTrial.maxAbsDelta == 0.0)
            #expect(outcome.baselineAfterTrial.allExact)
            #expect(outcome.baselineAfterTrial.maxAbsDelta == 0.0)
            for check in outcome.baselineAfterTrial.checks {
                #expect(check.bitwiseEqual)
                #expect(check.maxAbsDelta == 0.0)
            }
        }
        if case .success(let shift0) = report.outcomes[0].result {
            #expect(shift0 > 0.0)
        } else {
            Issue.record("Expected trial 0 to succeed")
        }
        if case .failure(let error1) = report.outcomes[1].result {
            #expect((error1 as? SimulatedTrialEvaluationError) == .collapsedOutput)
        } else {
            Issue.record("Expected trial 1 to fail with SimulatedTrialEvaluationError.collapsedOutput")
        }
        if case .success(let shift2) = report.outcomes[2].result {
            #expect(shift2 > 0.0)
        } else {
            Issue.record("Expected trial 2 to succeed")
        }
        #expect(report.finalVerification.allExact)
        #expect(report.finalVerification.maxAbsDelta == 0.0)
    }

    @Test("ReversibleTrialReplayMLX restores exact 0.0 bitwise weights across 3 trials including a throwing trial on TinyModel")
    func reversibleReplayThreeTrialsIncludingThrowingTrialOnTinyModel() throws {
        let model = try TinyModel.make(.qwen3Small)
        let root: Module = model
        let oProjPath = "model.layers.0.self_attn.o_proj.weight"
        let downProjPath = "model.layers.0.mlp.down_proj.weight"
        let baselineSnapshot = try ReversibleTrialReplayMLX.captureSnapshot(of: root, paths: [oProjPath, downProjPath])
        let tokens = MLXArray([Int32(1), 5, 17, 42], [1, 4])
        let baseLogits = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits
        eval(baseLogits)
        let baseLogitsCopy = MLXArray(data: baseLogits.asData(access: .copy))
        let trials = try Self.makeThreeCandidateTrials(oProjPath: oProjPath, downProjPath: downProjPath, snapshot: baselineSnapshot)

        var observedMutationDeltas: [Double] = []
        let report = try ReversibleTrialReplayMLX.runTrials(on: root, trials: trials) { trialIndex, mod in
            let duringCheck = try ReversibleTrialReplayMLX.verifyExactBaselineRestored(of: mod, against: baselineSnapshot)
            observedMutationDeltas.append(duringCheck.maxAbsDelta)
            #expect(!duringCheck.allExact)
            #expect(duringCheck.maxAbsDelta > 1e-3)
            if trialIndex == 1 {
                throw SimulatedTrialEvaluationError.collapsedOutput
            }
            if trialIndex == 2 {
                let downCheck = try #require(duringCheck.checks.first { $0.path == downProjPath })
                #expect(downCheck.isExact)
                #expect(downCheck.maxAbsDelta == 0.0)
            }
            let trialLogits = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits
            let logitShift = MLX.max(MLX.abs(trialLogits - baseLogitsCopy))
            eval(logitShift)
            let shiftVal = Double(logitShift.item(Float.self))
            #expect(shiftVal.isFinite && shiftVal > 0.0)
            return shiftVal
        }

        #expect(observedMutationDeltas.count == 3)
        Self.assertThreeTrialOutcomes(report)
        let postCheck = try ReversibleTrialReplayMLX.verifyExactBaselineRestored(of: root, against: baselineSnapshot)
        #expect(postCheck.allExact)
        #expect(postCheck.maxAbsDelta == 0.0)
        let restoredLogits = model(LMInput.Text(tokens: tokens), cache: nil, state: nil).logits
        let logitDiff = MLX.max(MLX.abs(restoredLogits - baseLogitsCopy))
        eval(logitDiff)
        #expect(logitDiff.item(Float.self) == 0.0)
    }
}

extension CoTResidualProbeAndReplayTests {
    @Test("ReversibleTrialReplayMLX direct runTrial restores on throw and detects drift or invalid patches")
    func reversibleReplayDirectThrowDriftAndValidation() throws {
        let weight = MLXArray((0 ..< 32).map { Float($0 + 1) * 0.125 }, [4, 8])
        let bias = MLXArray([Float(0.25), -0.5, 0.75, -1.0], [4])
        eval(weight, bias)
        let linear = Linear(weight: weight, bias: bias)
        let snapshot = try ReversibleTrialReplayMLX.captureSnapshot(of: linear, paths: ["weight", "bias"])
        let delta = MLXArray([Float](repeating: 0.5, count: 32), [4, 8])

        #expect(throws: SimulatedTrialEvaluationError.guardrailBreach) {
            _ = try ReversibleTrialReplayMLX.runTrial(
                on: linear,
                patches: [TrialWeightPatch(path: "weight", mutation: .additiveDelta(delta))],
                snapshot: snapshot
            ) { mod in
                let mid = try ReversibleTrialReplayMLX.verifyExactBaselineRestored(of: mod, against: snapshot)
                #expect(!mid.allExact)
                #expect(abs(mid.maxAbsDelta - 0.5) < 1e-6)
                throw SimulatedTrialEvaluationError.guardrailBreach
            }
        }
        let afterThrow = try ReversibleTrialReplayMLX.verifyExactBaselineRestored(of: linear, against: snapshot)
        #expect(afterThrow.allExact)
        #expect(afterThrow.maxAbsDelta == 0.0)

        let nanDelta = MLXArray([Float](repeating: Float.nan, count: 32), [4, 8])
        #expect(throws: ReversibleTrialReplayError.nonFiniteWeight(path: "weight")) {
            _ = try ReversibleTrialReplayMLX.runTrial(
                on: linear,
                patches: [TrialWeightPatch(path: "weight", mutation: .additiveDelta(nanDelta))],
                snapshot: snapshot
            ) { _ in 0 }
        }
        #expect(try ReversibleTrialReplayMLX.verifyExactBaselineRestored(of: linear, against: snapshot).allExact)

        let driftedWeight = weight + MLXArray(Float(0.01), dtype: .float32)
        eval(driftedWeight)
        linear.update(parameters: ModuleParameters.unflattened([("weight", driftedWeight)]))
        let driftCheck = try ReversibleTrialReplayMLX.verifyExactBaselineRestored(of: linear, against: snapshot)
        #expect(!driftCheck.allExact)
        #expect(driftCheck.maxAbsDelta > 0.0)
        #expect(throws: ReversibleTrialReplayError.self) {
            _ = try ReversibleTrialReplayMLX.assertExactBaselineRestored(of: linear, against: snapshot)
        }
    }
}

extension CoTResidualProbeAndReplayTests {
    @Test func malformedSnapshotBytesFailBeforeMLX() throws {
        let maxDim = Int(Int32.max)
        for shape in [[1], [1, 2], [-1], [maxDim + 1], [maxDim, maxDim, maxDim]] {
            #expect(throws: ReversibleTrialReplayError.invalidSnapshot(path: "weight")) {
                try TensorBaselineEntry(path: "weight", shape: shape, dtype: .float32, bytes: Data())
            }
        }
        #expect(throws: ReversibleTrialReplayError.invalidSnapshot(path: "weight")) {
            try TensorBaselineEntry(path: "weight", shape: [1], dtype: .float32, bytes: Data(count: 5))
        }
        let empty = try TensorBaselineEntry(path: "a", shape: [0, 4], dtype: .uint8, bytes: Data())
        let scalar = try TensorBaselineEntry(path: "b", shape: [], dtype: .float32, bytes: Data(count: 4))
        #expect(BaselineWeightSnapshot(entries: [empty, scalar]).totalBytes == 4)
    }

    @Test func invalidSnapshotDoesNotPartiallyOverwriteModule() throws {
        let layer = Linear(weight: MLXArray([Float(7), 8], [1, 2]), bias: MLXArray([Float(9)]))
        let original = try ReversibleTrialReplayMLX.captureSnapshot(of: layer, paths: ["weight", "bias"])
        let replacement = try TensorBaselineEntry(path: "weight", shape: [1, 2], dtype: .float32, bytes: Data(count: 8))
        let invalid = [
            replacement,
            try TensorBaselineEntry(path: "other", shape: [1], dtype: .float32, bytes: Data(count: 4)),
            try TensorBaselineEntry(path: "bias", shape: [2], dtype: .float32, bytes: Data(count: 8)),
            try TensorBaselineEntry(path: "bias", shape: [1], dtype: .int32, bytes: Data(count: 4)),
        ]
        for entry in invalid {
            let snapshot = BaselineWeightSnapshot(entries: [replacement, entry])
            #expect(throws: ReversibleTrialReplayError.self) {
                try ReversibleTrialReplayMLX.restore(snapshot: snapshot, into: layer)
            }
            try ReversibleTrialReplayMLX.assertExactBaselineRestored(of: layer, against: original)
        }
        try ReversibleTrialReplayMLX.restore(snapshot: BaselineWeightSnapshot(entries: [replacement]), into: layer)
        #expect(layer.weight.asArray(Float.self) == [0, 0])
        try ReversibleTrialReplayMLX.restore(snapshot: original, into: layer)
        try ReversibleTrialReplayMLX.assertExactBaselineRestored(of: layer, against: original)
    }
}
