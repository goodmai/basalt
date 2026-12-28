import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

struct W42DepthTraceCase: Sendable, CustomTestStringConvertible {
    let label: String
    let proposed: [Int]
    let accepted: [Int]

    var testDescription: String { label }
}

private enum W42Q4KFixtureData {
    static let primaryRowCounts = [1, 2, 4, 8, 16, 32]
    static let oddRowCounts = [3, 7, 9, 17, 31]

    static func makeInput(rows: Int, columns: Int, dtype: DType, seed: Int = 1) -> MLXArray {
        let count = rows * columns
        let values = (0 ..< count).map { idx in
            let mixed = ((idx &* 19 &+ seed &* 43 &+ idx / 7) % 31) - 15
            return Float(mixed) / 128.0
        }
        return MLXArray(values, [rows, columns]).asType(dtype)
    }

    static func makeQ4KBlocks(outputs: Int, columns: Int, seed: UInt64, scale: Float16 = 0.004) -> [UInt8] {
        let blocksPerRow = columns / MuseGlimmerQ4KMatrixRowsMetal.blockElements
        return GGUFKernelTests.blocks(.q4K, count: outputs * blocksPerRow, seed: seed, scale: scale)
    }

    static func assertParity(actual: MLXArray, reference: MLXArray, maxTolerance: Float, label: String) {
        let lhs = actual.asType(.float32)
        let rhs = reference.asType(.float32)
        eval(lhs, rhs)
        #expect(isFinite(lhs).all().item(Bool.self), "\(label) produced NaN or Inf")
        let maxAbsError = abs(lhs - rhs).max().item(Float.self)
        #expect(maxAbsError <= maxTolerance, "\(label) maxAbsError=\(maxAbsError) > \(maxTolerance)")
    }
}

@Suite("Wave 42 Muse Glimmer Q4_K M=1..32 matrix_rows_qmm Metal kernel and adaptive DFlash-2 depth policy (#1790, #1784, #1780)", .serialized)
struct W42GlimmerQ4KQMMAndDepthTests {
    @Test("MuseGlimmerQ4KMatrixRowsMetal matches CPU Q4_K reference across M=1,2,4,8,16,32 in FP16 and BF16 with exact telemetry (#228)",
          arguments: [DType.float16, .bfloat16])
    func q4KMatrixRowsParityAcrossPrimaryRowCounts(dtype: DType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let outputs = 65
        let columns = 512
        let bytes = W42Q4KFixtureData.makeQ4KBlocks(outputs: outputs, columns: columns, seed: 421790)
        let packed2D = GGUFKernelTests.packed(bytes, rows: outputs)
        let registry = NativeKernelStatusRegistry()

        let (_, status) = try MuseGlimmerKernelTelemetry.withScope(registry: registry) {
            for m in W42Q4KFixtureData.primaryRowCounts {
                let x = W42Q4KFixtureData.makeInput(rows: m, columns: columns, dtype: dtype, seed: m)
                let ref = try #require(MuseGlimmerQ4KMatrixRowsMetal.referenceMatmul(x, packedWeights: packed2D))
                let out = try #require(
                    MuseGlimmerQ4KMatrixRowsMetal.dispatch(
                        x,
                        packedWeights: packed2D,
                        enableQ4KMatrixRowsQMM: true
                    )
                )
                #expect(out.shape == [m, outputs])
                #expect(out.dtype == dtype)
                W42Q4KFixtureData.assertParity(
                    actual: out,
                    reference: ref,
                    maxTolerance: 1e-2,
                    label: "Q4_K \(dtype) M=\(m) N=\(outputs) K=\(columns)"
                )
            }
        }

        let expectedHits = W42Q4KFixtureData.primaryRowCounts.count
        #expect(status.q4KMatrixRowsHits == expectedHits)
        #expect(status.fallbackHits == 0)
        let snapshot = registry.snapshot()
        #expect(snapshot.customKernelHits == UInt64(expectedHits))
        #expect(snapshot.customKernelFallbacks == 0)
        #expect(!snapshot.silentFallbackDetected)
        let gemvEntry = try #require(snapshot.kernels.first { $0.name == MuseGlimmerQ4KMatrixRowsMetal.gemvKernelStatusName })
        let qmmEntry = try #require(snapshot.kernels.first { $0.name == MuseGlimmerQ4KMatrixRowsMetal.kernelStatusName })
        #expect(gemvEntry.hitCount == 1 && gemvEntry.uses64BitOffsets && gemvEntry.category == "muse_glimmer")
        #expect(qmmEntry.hitCount == UInt64(expectedHits - 1) && qmmEntry.uses64BitOffsets && qmmEntry.category == "muse_glimmer")
    }

    @Test("MuseGlimmerQ4KMatrixRowsMetal handles odd M, odd N, 1D flat weights, 1-byte unaligned slices, and 3D inputs across f32/f16/bf16 (#228)",
          arguments: [DType.float32, .float16, .bfloat16])
    func q4KMatrixRowsOddShapesUnalignedAndFlatLayout(dtype: DType) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let tolerance: Float = dtype == .float32 ? 1e-4 : 1e-2
        for outputs in [1, 3, 7, 17, 33, 129] {
            let columns = 256
            let bytes = W42Q4KFixtureData.makeQ4KBlocks(outputs: outputs, columns: columns, seed: UInt64(4200 + outputs))
            let unaligned = MLXArray([UInt8(0)] + bytes)[1...]
            let packed2D = unaligned.reshaped(outputs, -1)
            for m in W42Q4KFixtureData.oddRowCounts {
                let x = W42Q4KFixtureData.makeInput(rows: m, columns: columns, dtype: dtype, seed: outputs + m)
                let ref = try #require(MuseGlimmerQ4KMatrixRowsMetal.referenceMatmul(x, packedWeights: packed2D))
                let out2D = try #require(
                    MuseGlimmerQ4KMatrixRowsMetal.dispatch(x, packedWeights: packed2D, enableQ4KMatrixRowsQMM: true)
                )
                W42Q4KFixtureData.assertParity(actual: out2D, reference: ref, maxTolerance: tolerance, label: "2D \(dtype) M=\(m) N=\(outputs)")

                let out1D = try #require(
                    MuseGlimmerQ4KMatrixRowsMetal.dispatch(
                        x,
                        packedWeights: unaligned,
                        outputs: outputs,
                        enableQ4KMatrixRowsQMM: true
                    )
                )
                W42Q4KFixtureData.assertParity(actual: out1D, reference: ref, maxTolerance: tolerance, label: "1D \(dtype) M=\(m) N=\(outputs)")
            }
        }

        let batchX = W42Q4KFixtureData.makeInput(rows: 12, columns: 256, dtype: dtype, seed: 99).reshaped(2, 6, 256)
        let bytes = W42Q4KFixtureData.makeQ4KBlocks(outputs: 19, columns: 256, seed: 4299)
        let packed = GGUFKernelTests.packed(bytes, rows: 19)
        let ref3D = try #require(MuseGlimmerQ4KMatrixRowsMetal.referenceMatmul(batchX, packedWeights: packed))
        let out3D = try #require(
            MuseGlimmerQ4KMatrixRowsMetal.dispatch(batchX, packedWeights: packed, enableQ4KMatrixRowsQMM: true)
        )
        #expect(out3D.shape == [2, 6, 19])
        W42Q4KFixtureData.assertParity(actual: out3D, reference: ref3D, maxTolerance: tolerance, label: "3D \(dtype)")
    }

    @Test("TinyModel museGlimmer30BScale Q4_K lmHead preserves logits and exact greedy token IDs for M=1..32 (#228)")
    func tinyMuseGlimmer30BScaleLMHeadParity() throws {
        guard Device.defaultDevice() == .gpu else { return }
        let model = try #require(try TinyModel.make(.museGlimmer30BScale) as? MuseGlimmerTextModel)
        model.train(false)
        let weight = try #require(model.lmHead?.weight)
        let outputs = weight.dim(0)
        let columns = weight.dim(1)
        let flatWeights = contiguous(weight.asType(.float32)).asArray(Float.self)
        let q4kBytes = [UInt8](try GGUFKQuantEncoderCore.encode(flatWeights, as: .q4K))
        let packed = GGUFKernelTests.packed(q4kBytes, rows: outputs)

        for m in W42Q4KFixtureData.primaryRowCounts {
            let hidden = W42Q4KFixtureData.makeInput(rows: m, columns: columns, dtype: .bfloat16, seed: 300 + m)
            let ref = try #require(MuseGlimmerQ4KMatrixRowsMetal.referenceMatmul(hidden, packedWeights: packed))
            let actual = try #require(
                MuseGlimmerQ4KMatrixRowsMetal.$enableQ4KMatrixRowsQMM.withValue(true) {
                    MuseGlimmerQ4KMatrixRowsMetal.dispatch(hidden, packedWeights: packed)
                }
            )
            W42Q4KFixtureData.assertParity(actual: actual, reference: ref, maxTolerance: 1e-2, label: "TinyGlimmer M=\(m)")
            let actualIds = actual.argMax(axis: -1)
            let refIds = ref.argMax(axis: -1)
            eval(actualIds, refIds)
            #expect((actualIds .== refIds).all().item(Bool.self))
        }
    }
}

extension W42GlimmerQ4KQMMAndDepthTests {
    @Test("MuseGlimmerQ4KMatrixRowsMetal defaults to opt-in disabled and records zero Metal hits until enabled")
    func optInGateDefaultsToDisabled() {
        let validBytes = W42Q4KFixtureData.makeQ4KBlocks(outputs: 8, columns: 256, seed: 77)
        let validPacked = GGUFKernelTests.packed(validBytes, rows: 8)
        let validX = W42Q4KFixtureData.makeInput(rows: 4, columns: 256, dtype: .float16)

        #expect(!MuseGlimmerQ4KMatrixRowsMetal.enableQ4KMatrixRowsQMM)
        #expect(!MuseGlimmerQ4KMatrixRowsConfig.standard.enableQ4KMatrixRowsQMM)
        #expect(MuseGlimmerQ4KMatrixRowsMetal.validate(validX, packedWeights: validPacked) == .failure(.disabledByGate))
        let (gatedOut, gatedStatus) = MuseGlimmerKernelTelemetry.withScope {
            MuseGlimmerQ4KMatrixRowsMetal.dispatch(validX, packedWeights: validPacked)
        }
        #expect(gatedOut == nil && gatedStatus.q4KMatrixRowsHits == 0 && gatedStatus.fallbackHits == 1)
    }

    @Test("MuseGlimmerQ4KMatrixRowsMetal rejects non-256 K, M=0, M=33, truncated weights, and unsupported dtypes before Metal dispatch")
    func boundsAndShapeRejectionsBeforeMetalDispatch() {
        guard Device.defaultDevice() == .gpu else { return }
        let validBytes = W42Q4KFixtureData.makeQ4KBlocks(outputs: 8, columns: 256, seed: 77)
        let validPacked = GGUFKernelTests.packed(validBytes, rows: 8)
        let validX = W42Q4KFixtureData.makeInput(rows: 4, columns: 256, dtype: .float16)
        let badKX = MLXArray.zeros([4, 128], dtype: .float16)
        let zeroRowsX = MLXArray.zeros([0, 256], dtype: .float16)
        let tooManyRowsX = MLXArray.zeros([33, 256], dtype: .float16)
        let truncated2D = MLXArray([UInt8](repeating: 0, count: 8 * 140), [8, 140])
        let truncated1D = MLXArray([UInt8](repeating: 0, count: 8 * 144 - 1))
        let wrongDTypeX = MLXArray.zeros([4, 256], dtype: .int32)

        #expect(MuseGlimmerQ4KMatrixRowsMetal.validate(badKX, packedWeights: validPacked, enableQ4KMatrixRowsQMM: true) == .failure(.invalidKDimension))
        #expect(MuseGlimmerQ4KMatrixRowsMetal.validate(zeroRowsX, packedWeights: validPacked, enableQ4KMatrixRowsQMM: true) == .failure(.rowsOutOfRange))
        #expect(MuseGlimmerQ4KMatrixRowsMetal.validate(tooManyRowsX, packedWeights: validPacked, enableQ4KMatrixRowsQMM: true) == .failure(.rowsOutOfRange))
        #expect(MuseGlimmerQ4KMatrixRowsMetal.validate(validX, packedWeights: truncated2D, enableQ4KMatrixRowsQMM: true) == .failure(.packedByteLengthMismatch))
        #expect(MuseGlimmerQ4KMatrixRowsMetal.validate(validX, packedWeights: truncated1D, outputs: 8, enableQ4KMatrixRowsQMM: true) == .failure(.packedByteLengthMismatch))
        #expect(MuseGlimmerQ4KMatrixRowsMetal.validate(wrongDTypeX, packedWeights: validPacked, enableQ4KMatrixRowsQMM: true) == .failure(.unsupportedDType))

        let (rejectedNil, rejectedStatus) = MuseGlimmerKernelTelemetry.withScope {
            [
                MuseGlimmerQ4KMatrixRowsMetal.dispatch(badKX, packedWeights: validPacked, enableQ4KMatrixRowsQMM: true),
                MuseGlimmerQ4KMatrixRowsMetal.dispatch(zeroRowsX, packedWeights: validPacked, enableQ4KMatrixRowsQMM: true),
                MuseGlimmerQ4KMatrixRowsMetal.dispatch(tooManyRowsX, packedWeights: validPacked, enableQ4KMatrixRowsQMM: true),
                MuseGlimmerQ4KMatrixRowsMetal.dispatch(validX, packedWeights: truncated2D, enableQ4KMatrixRowsQMM: true),
            ]
        }
        #expect(rejectedNil.allSatisfy { $0 == nil })
        #expect(rejectedStatus.q4KMatrixRowsHits == 0 && rejectedStatus.fallbackHits == 4)
    }

    @Test("Zero Q4_K weights with extreme FP16/BF16 activations remain finite zero and CPU linear fallback preserves parity")
    func zeroBlocksExtremeActivationsAndCPUFallback() throws {
        let outputs = 33
        let columns = 256
        let zeroPacked = MLXArray([UInt8](repeating: 0, count: outputs * 144), [outputs, 144])
        if Device.defaultDevice() == .gpu {
            for dtype in [DType.float16, .bfloat16] {
                let scale: Float = dtype == .float16 ? 65504.0 : 30000.0
                for m in [1, 8, 16, 32] {
                    let extreme = MLXArray([Float](repeating: scale, count: m * columns), [m, columns]).asType(dtype)
                    let out = try #require(
                        MuseGlimmerQ4KMatrixRowsMetal.dispatch(
                            extreme,
                            packedWeights: zeroPacked,
                            enableQ4KMatrixRowsQMM: true
                        )
                    )
                    let out32 = out.asType(.float32)
                    eval(out32)
                    #expect(isFinite(out32).all().item(Bool.self))
                    #expect(abs(out32).max().item(Float.self) == 0.0)
                }
            }
        }

        let bytes = W42Q4KFixtureData.makeQ4KBlocks(outputs: 17, columns: 256, seed: 4255)
        let packed = GGUFKernelTests.packed(bytes, rows: 17)
        let x = W42Q4KFixtureData.makeInput(rows: 8, columns: 256, dtype: .bfloat16, seed: 55)
        let ref = try #require(MuseGlimmerQ4KMatrixRowsMetal.referenceMatmul(x, packedWeights: packed))
        let (cpuResult, cpuStatus) = MuseGlimmerKernelTelemetry.withScope {
            Device.withDefaultDevice(.cpu) {
                let validation = MuseGlimmerQ4KMatrixRowsMetal.validate(
                    x,
                    packedWeights: packed,
                    enableQ4KMatrixRowsQMM: true
                )
                let fallback = MuseGlimmerQ4KMatrixRowsMetal.linear(
                    x,
                    packedWeights: packed,
                    enableQ4KMatrixRowsQMM: true
                )
                return (validation, fallback)
            }
        }
        #expect(cpuResult.0 == .failure(.nonGPUDevice))
        #expect(cpuStatus.q4KMatrixRowsHits == 0 && cpuStatus.fallbackHits == 1)
        let cpuOut = try #require(cpuResult.1)
        W42Q4KFixtureData.assertParity(actual: cpuOut, reference: ref, maxTolerance: 1e-2, label: "CPU fallback M=8")
    }
}

extension W42GlimmerQ4KQMMAndDepthTests {
    @Test("GlimmerAdaptiveDepthPolicyCore shrinks 16 -> 8 -> 4 -> 0 on Wave 40 low-acceptance 22/71 trace (#1784)",
          arguments: [
              W42DepthTraceCase(label: "wave40-short-uniform-22-of-71", proposed: [16, 16, 16, 16, 7], accepted: [5, 5, 5, 5, 2]),
              W42DepthTraceCase(label: "wave40-short-jitter-22-of-71", proposed: [16, 16, 16, 16, 7], accepted: [4, 5, 6, 5, 2]),
          ])
    func wave40LowAcceptTraceShrinksAndPauses(trace: W42DepthTraceCase) {
        #expect(trace.proposed.reduce(0, +) == 71 && trace.accepted.reduce(0, +) == 22)

        var state = GlimmerAdaptiveDepthPolicyState()
        #expect(state.draftBlockLength == 16 && !state.isPaused)

        var depths: [Int] = []
        var actions: [GlimmerDepthAction] = []
        for (proposed, accepted) in zip(trace.proposed, trace.accepted).prefix(4) {
            let decision = state.recordVerification(proposed: proposed, accepted: accepted)
            depths.append(decision.draftBlockLength)
            actions.append(decision.action)
            #expect(decision.draftBlockLength == state.draftBlockLength)
            #expect(decision.remainingCooldownSteps == state.remainingCooldownSteps)
            #expect(decision.consecutiveLowAcceptWindows == state.consecutiveLowAcceptWindows)
            #expect(decision.ewmaAcceptanceRate.isFinite)
        }
        #expect(depths == [16, 8, 4, 0])
        #expect(actions == [.sustain, .shrink, .shrink, .pause])
        #expect(state.isPaused)
        #expect(state.pauseCount == 1)
        #expect(state.remainingCooldownSteps == state.config.cooldownSteps)
        #expect(state.recommendedDraftLength(remainingTokens: 64) == 0)
    }

    @Test("GlimmerAdaptiveDepthPolicyCore sustains full 16-token depth on Wave 40 high-acceptance 108/166 code trace (#1784)",
          arguments: [
              W42DepthTraceCase(
                  label: "wave40-code-varied-108-of-166",
                  proposed: [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 6],
                  accepted: [11, 10, 12, 9, 11, 10, 12, 10, 9, 10, 4]
              ),
              W42DepthTraceCase(
                  label: "wave40-code-steady-108-of-166",
                  proposed: [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 6],
                  accepted: [10, 11, 11, 10, 11, 10, 11, 10, 10, 10, 4]
              ),
          ])
    func wave40HighAcceptCodeTraceSustainsMaxDepth(trace: W42DepthTraceCase) {
        #expect(trace.proposed.reduce(0, +) == 166 && trace.accepted.reduce(0, +) == 108)

        var state = GlimmerAdaptiveDepthPolicyState()
        for (proposed, accepted) in zip(trace.proposed, trace.accepted) {
            let decision = state.recordVerification(proposed: proposed, accepted: accepted)
            #expect(decision.draftBlockLength == 16)
            #expect(decision.shouldSpeculate)
            #expect(decision.action == .sustain)
            #expect(decision.consecutiveLowAcceptWindows == 0)
        }
        #expect(state.pauseCount == 0)
        #expect(state.totalProposedTokens == 166 && state.totalAcceptedTokens == 108)
        #expect(abs(state.cumulativeAcceptanceRate - (108.0 / 166.0)) < 1e-12)
    }

    @Test("GlimmerAdaptiveDepthPolicyCore counts down cooldownSteps, probes at 4, and recovers 4 -> 8 -> 16 or re-pauses cleanly",
          arguments: [1, 3, 6])
    func cooldownProbeRecoveryAndRePause(cooldownSteps: Int) {
        let config = GlimmerAdaptiveDepthPolicyConfig(cooldownSteps: cooldownSteps)
        var recovering = GlimmerAdaptiveDepthPolicyState(config: config)

        for _ in 0 ..< 4 {
            _ = recovering.recordVerification(proposed: recovering.draftBlockLength, accepted: 0)
        }
        #expect(recovering.isPaused && recovering.remainingCooldownSteps == cooldownSteps)

        for step in 1 ..< cooldownSteps {
            let cool = recovering.recordVerification(proposed: 0, accepted: 0)
            #expect(cool.action == .cooldown && cool.draftBlockLength == 0 && !cool.shouldSpeculate)
            #expect(cool.remainingCooldownSteps == cooldownSteps - step)
        }
        let probe = recovering.recordVerification(proposed: 0, accepted: 0)
        #expect(probe.action == .probe && probe.draftBlockLength == 4 && probe.shouldSpeculate)
        #expect(probe.remainingCooldownSteps == 0 && recovering.probeCount == 1)

        let p1 = recovering.recordVerification(proposed: 4, accepted: 3)
        #expect(p1.action == .sustain && p1.draftBlockLength == 4)
        let p2 = recovering.recordVerification(proposed: 4, accepted: 3)
        #expect(p2.action == .expand && p2.draftBlockLength == 8)
        let p3 = recovering.recordVerification(proposed: 8, accepted: 6)
        #expect(p3.action == .expand && p3.draftBlockLength == 16)
        let p4 = recovering.recordVerification(proposed: 16, accepted: 12)
        #expect(p4.action == .sustain && p4.draftBlockLength == 16)

        var stillLow = GlimmerAdaptiveDepthPolicyState(config: config)
        for _ in 0 ..< 4 {
            _ = stillLow.recordVerification(proposed: stillLow.draftBlockLength, accepted: 0)
        }
        for _ in 0 ..< cooldownSteps {
            _ = stillLow.recordCooldownStep()
        }
        #expect(stillLow.draftBlockLength == 4 && stillLow.probeCount == 1)
        #expect(stillLow.recordVerification(proposed: 4, accepted: 1).action == .sustain)
        let rePause = stillLow.recordVerification(proposed: 4, accepted: 1)
        #expect(rePause.action == .pause && rePause.draftBlockLength == 0 && stillLow.pauseCount == 2)
    }

    @Test("GlimmerAdaptiveDepthPolicyCore sanitizes non-finite inputs, bounds invalid values, preserves determinism and Codable round-trip (DJ-5)")
    func finiteGuardsSanitizationDeterminismAndCodable() throws {
        let badThresholds = GlimmerAdaptiveDepthThresholds(
            ewmaAlpha: .nan,
            lowAcceptRate: .infinity,
            highAcceptRate: -.infinity,
            lowAcceptWindows: 0,
            highAcceptWindows: -4
        )
        #expect(badThresholds.ewmaAlpha == 0.35)
        #expect(badThresholds.lowAcceptRate == 0.40)
        #expect(badThresholds.highAcceptRate == 0.58)
        #expect(badThresholds.lowAcceptWindows == 1 && badThresholds.highAcceptWindows == 1)

        let badConfig = GlimmerAdaptiveDepthPolicyConfig(
            depthLadder: [0, -8, -4],
            cooldownSteps: -3,
            probeDepth: 999,
            thresholds: badThresholds
        )
        #expect(badConfig.depthLadder == [16, 8, 4])
        #expect(badConfig.cooldownSteps == 1)
        #expect(badConfig.probeDepth == 16)

        var first = GlimmerAdaptiveDepthPolicyState()
        var second = GlimmerAdaptiveDepthPolicyState()
        let sequence = [(-5, -2), (16, 99), (16, 3), (16, 3), (8, 2), (4, 1), (0, 0), (0, 0)]
        for (proposed, accepted) in sequence {
            let a = first.recordVerification(proposed: proposed, accepted: accepted)
            let b = second.recordVerification(proposed: proposed, accepted: accepted)
            #expect(a == b)
            #expect(a.draftBlockLength == first.draftBlockLength)
            #expect(a.shouldSpeculate == !first.isPaused)
            #expect(a.ewmaAcceptanceRate.isFinite && (0.0 ... 1.0).contains(a.ewmaAcceptanceRate))
        }
        #expect(first == second)

        let encoded = try JSONEncoder().encode(first)
        let decoded = try JSONDecoder().decode(GlimmerAdaptiveDepthPolicyState.self, from: encoded)
        #expect(decoded == first)
    }
}
