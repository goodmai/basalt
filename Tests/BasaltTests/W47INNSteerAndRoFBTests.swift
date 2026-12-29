import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("W47INNSteerAndRoFBTests", .serialized)
struct W47INNSteerAndRoFBTests {
    @Test(
        "Multi-block INNSteerRectifier achieves exact analytical round-trip below 1e-5 across 1D, 2D and 3D tensors on odd and even hidden dims",
        arguments: [3, 7, 8, 15, 16, 33]
    )
    func multiBlockInvertibilityAcrossRanksAndParities(_ dim: Int) throws {
        let config = INNSteerConfig(
            hiddenDim: dim,
            couplingHiddenDim: Swift.max(6, dim),
            blockCount: 6,
            scaleClamp: 2.0,
            initScale: 0.15,
            seed: UInt64(100 + dim)
        )
        let rectifier = try INNSteerRectifier(config: config)
        let shapes: [[Int]] = [[dim], [4, dim], [2, 3, dim]]
        for (idx, shape) in shapes.enumerated() {
            let x = MLXRandom.normal(shape, dtype: .float32, key: MLXRandom.key(UInt64(500 + dim * 10 + idx)))
            let z = rectifier.forward(x)
            let recovered = rectifier.inverse(z)
            let rightRoundTrip = rectifier.forward(rectifier.inverse(z))
            let warpMagnitude = MLX.max(MLX.abs(z - x))
            let leftErr = MLX.max(MLX.abs(recovered - x))
            let rightErr = MLX.max(MLX.abs(rightRoundTrip - z))
            eval(z, recovered, warpMagnitude, leftErr, rightErr)
            #expect(z.shape == shape)
            #expect(recovered.shape == shape)
            #expect(recovered.dtype == .float32)
            #expect(warpMagnitude.item(Float.self) > 1e-3)
            #expect(leftErr.item(Float.self) < 1e-5)
            #expect(rightErr.item(Float.self) < 1e-5)
        }
    }

    @Test("INNSteerCouplingBlock preserves alternating conditioning halves and stays exact under clamped scales")
    func couplingBlockAlternatingHalvesAndScaleClamp() throws {
        let dim = 7
        let split = dim / 2
        let blockEven = try INNSteerCouplingBlock(
            hiddenDim: dim,
            couplingHiddenDim: 12,
            swapHalves: false,
            scaleClamp: 0.5,
            initScale: 0.6,
            seed: 71
        )
        let blockOdd = try INNSteerCouplingBlock(
            hiddenDim: dim,
            couplingHiddenDim: 12,
            swapHalves: true,
            scaleClamp: 2.0,
            initScale: 0.6,
            seed: 72
        )
        let x = MLXRandom.normal([3, dim], dtype: .float32, key: MLXRandom.key(73)) * Float(1.5)
        let yEven = blockEven(x)
        let yOdd = blockOdd.forward(x)
        let recEven = blockEven.inverse(yEven)
        let recOdd = blockOdd.inverse(yOdd)
        let evenPassiveDiff = MLX.max(MLX.abs(MLX.split(yEven, indices: [split], axis: -1)[0] - MLX.split(x, indices: [split], axis: -1)[0]))
        let oddPassiveDiff = MLX.max(MLX.abs(MLX.split(yOdd, indices: [split], axis: -1)[1] - MLX.split(x, indices: [split], axis: -1)[1]))
        let errEven = MLX.max(MLX.abs(recEven - x))
        let errOdd = MLX.max(MLX.abs(recOdd - x))
        let finiteEven = MLX.all(MLX.isFinite(yEven))
        let finiteOdd = MLX.all(MLX.isFinite(yOdd))
        eval(evenPassiveDiff, oddPassiveDiff, errEven, errOdd, finiteEven, finiteOdd)
        #expect(finiteEven.item(Bool.self))
        #expect(finiteOdd.item(Bool.self))
        #expect(evenPassiveDiff.item(Float.self) == 0.0)
        #expect(oddPassiveDiff.item(Float.self) == 0.0)
        #expect(errEven.item(Float.self) < 1e-5)
        #expect(errOdd.item(Float.self) < 1e-5)
    }

    @Test("INNSteerRectifier.steer is exact identity at zero delta and translates linearly in rectified coordinates")
    func steerIdentityAndRectifiedTranslation() throws {
        for dim in [11, 12] {
            let rectifier = try INNSteerRectifier(
                config: INNSteerConfig(hiddenDim: dim, blockCount: 4, scaleClamp: 2.0, initScale: 0.15, seed: UInt64(200 + dim))
            )
            let x = MLXRandom.normal([2, 4, dim], dtype: .float32, key: MLXRandom.key(UInt64(300 + dim)))
            let zero1D = MLXArray.zeros([dim], dtype: .float32)
            let zeroFull = MLXArray.zeros(like: x)
            let d1 = MLXRandom.normal([dim], dtype: .float32, scale: 0.25, key: MLXRandom.key(UInt64(400 + dim)))
            let d2 = MLXRandom.normal([2, 4, dim], dtype: .float32, scale: 0.2, key: MLXRandom.key(UInt64(450 + dim)))

            let id1D = rectifier.steer(x, latentDelta: zero1D)
            let idFull = rectifier.steer(x, latentDelta: zeroFull)
            let steered1 = rectifier.steer(x, latentDelta: d1)
            let steered12 = rectifier.steer(steered1, latentDelta: d2)
            let steeredSum = rectifier.steer(x, latentDelta: d1 + d2)
            let undone = rectifier.steer(steered1, latentDelta: -d1)

            let latentDiff = rectifier.forward(steered1) - (rectifier.forward(x) + d1)
            let errZero1D = MLX.max(MLX.abs(id1D - x))
            let errZeroFull = MLX.max(MLX.abs(idFull - x))
            let moveNorm = MLX.max(MLX.abs(steered1 - x))
            let errLatent = MLX.max(MLX.abs(latentDiff))
            let errGroup = MLX.max(MLX.abs(steered12 - steeredSum))
            let errUndo = MLX.max(MLX.abs(undone - x))
            eval(errZero1D, errZeroFull, moveNorm, errLatent, errGroup, errUndo)

            #expect(errZero1D.item(Float.self) < 1e-5)
            #expect(errZeroFull.item(Float.self) < 1e-5)
            #expect(moveNorm.item(Float.self) > 1e-2)
            #expect(errLatent.item(Float.self) < 1e-5)
            #expect(errGroup.item(Float.self) < 1e-5)
            #expect(errUndo.item(Float.self) < 1e-5)
        }
    }

    @Test("INNSteerConfig validates bounds, zero initScale is exact identity, empty batches pass safely and parameters never alias")
    func innConfigValidationEmptyBatchAndZeroAliasing() throws {
        #expect(throws: BasaltError.self) { _ = try INNSteerRectifier(config: INNSteerConfig(hiddenDim: 1)) }
        #expect(throws: BasaltError.self) { _ = try INNSteerRectifier(config: INNSteerConfig(hiddenDim: 4, couplingHiddenDim: 0)) }
        #expect(throws: BasaltError.self) { _ = try INNSteerRectifier(config: INNSteerConfig(hiddenDim: 4, blockCount: 0)) }
        #expect(throws: BasaltError.self) { _ = try INNSteerRectifier(config: INNSteerConfig(hiddenDim: 4, scaleClamp: -0.1)) }
        #expect(throws: BasaltError.self) { _ = try INNSteerRectifier(config: INNSteerConfig(hiddenDim: 4, scaleClamp: 12.0)) }
        #expect(throws: BasaltError.self) { _ = try INNSteerRectifier(config: INNSteerConfig(hiddenDim: 4, scaleClamp: .nan)) }
        #expect(throws: BasaltError.self) { _ = try INNSteerRectifier(config: INNSteerConfig(hiddenDim: 4, initScale: -1.0)) }

        let idRect = try INNSteerRectifier(config: INNSteerConfig(hiddenDim: 6, blockCount: 3, initScale: 0.0))
        let sample = MLXRandom.normal([2, 6], dtype: .float32, key: MLXRandom.key(99))
        let idDiff = MLX.max(MLX.abs(idRect(sample) - sample))
        eval(idDiff)
        #expect(idDiff.item(Float.self) == 0.0)

        let empty = MLXArray.zeros([0, 6], dtype: .float32)
        #expect(idRect.forward(empty).shape == [0, 6])
        #expect(idRect.inverse(empty).shape == [0, 6])
        #expect(idRect.steer(empty, latentDelta: MLXArray.zeros([6], dtype: .float32)).shape == [0, 6])

        let flat = idRect.parameters().flattened()
        let handles = Set(flat.map { UInt(bitPattern: $0.1.ctx.ctx) })
        #expect(flat.count == 18)
        #expect(handles.count == flat.count)
    }
}

extension W47INNSteerAndRoFBTests {
    @Test("RoFBClosedLoopController drives linear simulated readout monotonically toward targetReadout while strictly obeying maxNorm")
    func rofbLinearMonotonicConvergenceAndMaxNorm() throws {
        let maxNorm = 0.4
        let config = RoFBControllerConfig(
            targetReadout: 2.0,
            kP: 0.35,
            kI: 0.02,
            integralLeak: 0.5,
            maxNorm: maxNorm,
            convergenceTolerance: 0.02
        )
        var controller = try RoFBClosedLoopController(config: config)
        let rawDirection = MLXArray([Float(3.0), -4.0, 0.0, 0.0])
        let probe = rawDirection / Float(5.0)
        var hidden = MLXArray.zeros([4], dtype: .float32)
        var prevAbsError = Double.infinity

        for _ in 0 ..< 16 {
            let readoutScalar = MLX.sum(probe * hidden)
            eval(readoutScalar)
            let readout = Double(readoutScalar.item(Float.self))
            let result = controller.step(observedReadout: readout, direction: rawDirection)
            let updateNormScalar = MLX.sqrt(MLX.sum(MLX.square(result.steeringUpdate)))
            eval(updateNormScalar)
            let actualNorm = Double(updateNormScalar.item(Float.self))

            #expect(!result.failedClosed)
            #expect(actualNorm <= maxNorm + 1e-5)
            #expect(Swift.abs(actualNorm - result.updateNorm) < 1e-5)

            hidden = hidden + result.steeringUpdate
            let nextReadoutScalar = MLX.sum(probe * hidden)
            eval(nextReadoutScalar)
            let nextAbsError = Swift.abs(config.targetReadout - Double(nextReadoutScalar.item(Float.self)))
            #expect(nextAbsError < prevAbsError)
            prevAbsError = nextAbsError
        }

        let stats = controller.telemetry
        #expect(stats.totalSteps == 16)
        #expect(stats.finiteSteps == 16)
        #expect(stats.failClosedSteps == 0)
        #expect(stats.saturatedSteps >= 2)
        #expect(stats.isConverged)
        #expect(prevAbsError < 1e-2)
        #expect((stats.initialAbsError ?? 0.0) == 2.0)
        #expect((stats.minAbsError ?? 1.0) < 1e-2)
    }

    @Test("RoFBClosedLoopController leaky integral eliminates drift bias on noisy simulated readout and obeys maxNorm")
    func rofbNoisyDriftingReadoutBeatsProportionalOnly() throws {
        let maxNorm = 0.6
        let target = 1.5
        var piCtrl = try RoFBClosedLoopController(
            config: RoFBControllerConfig(targetReadout: target, kP: 0.4, kI: 0.2, integralLeak: 0.96, maxNorm: maxNorm)
        )
        var pOnlyCtrl = try RoFBClosedLoopController(
            config: RoFBControllerConfig(targetReadout: target, kP: 0.4, kI: 0.0, integralLeak: 0.96, maxNorm: maxNorm)
        )
        let direction = MLXArray([Float(0.0), 1.0, 0.0])
        let noise: [Double] = [-0.02, 0.015, -0.01, 0.02, -0.015, 0.01, -0.012, 0.018, -0.008, 0.012]
        var rPI = 0.0
        var rPOnly = 0.0
        var maxTailPIError = 0.0

        for step in 0 ..< 40 {
            let n = noise[step % noise.count]
            let piRes = piCtrl.step(observedReadout: rPI, direction: direction)
            let pRes = pOnlyCtrl.step(observedReadout: rPOnly, direction: direction)
            let piNorm = Double(MLX.sqrt(MLX.sum(MLX.square(piRes.steeringUpdate))).item(Float.self))
            #expect(piNorm <= maxNorm + 1e-5)
            #expect(!piRes.failedClosed)
            rPI = 0.85 * rPI + 0.15 * (-0.3) + piRes.appliedGain + n
            rPOnly = 0.85 * rPOnly + 0.15 * (-0.3) + pRes.appliedGain + n
            if step >= 25 {
                maxTailPIError = Swift.max(maxTailPIError, Swift.abs(target - rPI))
            }
        }

        #expect(maxTailPIError < 0.08)
        #expect(Swift.abs(target - rPI) < Swift.abs(target - rPOnly) * 0.25)
        #expect(piCtrl.telemetry.integralError > 0.5)
    }
}

extension W47INNSteerAndRoFBTests {
    @Test("RoFBClosedLoopController fails closed with zero gain and reset integral on NaN, Inf and degenerate directions then recovers")
    func rofbFailClosedNonFiniteAndRecovery() throws {
        var controller = try RoFBClosedLoopController(
            config: RoFBControllerConfig(targetReadout: 1.0, kP: 0.5, kI: 0.2, integralLeak: 0.9, maxNorm: 0.8)
        )
        let dir = MLXArray([Float(1.0), 0.0, 0.0])
        for _ in 0 ..< 3 {
            let warm = controller.step(observedReadout: 0.2, direction: dir)
            #expect(!warm.failedClosed)
        }
        #expect(controller.telemetry.integralError > 1.0)
        #expect(controller.telemetry.finiteSteps == 3)

        for badReadout in [Double.nan, Double.infinity, -Double.infinity] {
            let res = controller.step(observedReadout: badReadout, direction: dir)
            let maxAbs = MLX.max(MLX.abs(res.steeringUpdate))
            eval(maxAbs)
            #expect(res.failedClosed)
            #expect(res.error == nil)
            #expect(res.integralError == 0.0)
            #expect(res.rawGain == 0.0)
            #expect(res.appliedGain == 0.0)
            #expect(res.updateNorm == 0.0)
            #expect(maxAbs.item(Float.self) == 0.0)
            #expect(!controller.telemetry.isConverged)
        }

        let badDirs: [MLXArray] = [
            MLXArray([Float.nan, 1.0, 0.0]),
            MLXArray([Float.infinity, 0.0, 0.0]),
            MLXArray([Float(0.0), 0.0, 0.0]),
        ]
        for badDir in badDirs {
            let res = controller.step(observedReadout: 0.5, direction: badDir)
            let maxAbs = MLX.max(MLX.abs(res.steeringUpdate))
            eval(maxAbs)
            #expect(res.failedClosed)
            #expect(res.appliedGain == 0.0)
            #expect(maxAbs.item(Float.self) == 0.0)
        }

        #expect(controller.telemetry.failClosedSteps == 6)
        #expect(controller.telemetry.finiteSteps == 3)
        #expect(controller.telemetry.meanAbsError.isFinite)

        let recovered = controller.step(observedReadout: 0.5, direction: dir)
        #expect(!recovered.failedClosed)
        #expect(Swift.abs(recovered.integralError - 0.5) < 1e-12)
        #expect(Swift.abs(recovered.appliedGain - 0.35) < 1e-12)

        controller.reset()
        #expect(controller.telemetry.totalSteps == 0)
        #expect(controller.telemetry.integralError == 0.0)
        #expect(controller.telemetry.initialAbsError == nil)
    }

    @Test("RoFBControllerConfig rejects non-finite or out-of-range controller parameters")
    func rofbConfigValidationRejectsInvalidParameters() {
        #expect(throws: BasaltError.self) { _ = try RoFBClosedLoopController(config: RoFBControllerConfig(targetReadout: .nan)) }
        #expect(throws: BasaltError.self) { _ = try RoFBClosedLoopController(config: RoFBControllerConfig(targetReadout: 1.0, kP: -0.1)) }
        #expect(throws: BasaltError.self) { _ = try RoFBClosedLoopController(config: RoFBControllerConfig(targetReadout: 1.0, kI: -0.1)) }
        #expect(throws: BasaltError.self) { _ = try RoFBClosedLoopController(config: RoFBControllerConfig(targetReadout: 1.0, integralLeak: 1.1)) }
        #expect(throws: BasaltError.self) { _ = try RoFBClosedLoopController(config: RoFBControllerConfig(targetReadout: 1.0, maxNorm: -1.0)) }
        #expect(throws: BasaltError.self) { _ = try RoFBClosedLoopController(config: RoFBControllerConfig(targetReadout: 1.0, convergenceTolerance: 0.0)) }
    }

    @Test("Closed-loop RoFB controller composes cleanly with INNSteerRectifier on odd hidden dims and stays zero-intervention on NaN")
    func endToEndRectifiedClosedLoopSteering() throws {
        let dim = 9
        let rectifier = try INNSteerRectifier(
            config: INNSteerConfig(hiddenDim: dim, blockCount: 4, scaleClamp: 2.0, initScale: 0.12, seed: 808)
        )
        let probeRaw = MLXRandom.normal([dim], dtype: .float32, key: MLXRandom.key(809))
        let probeNorm = MLX.sqrt(MLX.sum(MLX.square(probeRaw)))
        let probe = probeRaw / probeNorm
        var hidden = MLXRandom.normal([dim], dtype: .float32, key: MLXRandom.key(810))
        eval(probe, hidden)

        let startReadout = Double(MLX.sum(probe * rectifier.forward(hidden)).item(Float.self))
        let targetReadout = startReadout + 2.0
        let maxNorm = 0.4
        var controller = try RoFBClosedLoopController(
            config: RoFBControllerConfig(
                targetReadout: targetReadout,
                kP: 0.35,
                kI: 0.02,
                integralLeak: 0.5,
                maxNorm: maxNorm,
                convergenceTolerance: 0.02
            )
        )
        var prevErr = Double.infinity

        for step in 0 ..< 14 {
            let z = rectifier.forward(hidden)
            let readout = Double(MLX.sum(probe * z).item(Float.self))
            let control = controller.step(observedReadout: readout, direction: probe)
            #expect(!control.failedClosed)
            #expect(control.updateNorm <= maxNorm + 1e-5)
            hidden = rectifier.steer(hidden, latentDelta: control.steeringUpdate)
            let nextReadout = Double(MLX.sum(probe * rectifier.forward(hidden)).item(Float.self))
            let nextErr = Swift.abs(targetReadout - nextReadout)
            if step < 12 {
                #expect(nextErr < prevErr)
            }
            prevErr = nextErr
        }

        #expect(prevErr < 0.01)
        #expect(controller.telemetry.isConverged)

        let badStep = controller.step(observedReadout: .nan, direction: probe)
        let unchanged = rectifier.steer(hidden, latentDelta: badStep.steeringUpdate)
        let diff = MLX.max(MLX.abs(unchanged - hidden))
        eval(diff)
        #expect(badStep.failedClosed)
        #expect(diff.item(Float.self) < 1e-5)
    }
}

extension W47INNSteerAndRoFBTests {
    @Test
    func castFailureRejectsGainWithoutCommittingTelemetry() throws {
        var controller = try RoFBClosedLoopController(
            config: RoFBControllerConfig(targetReadout: 70_000, kP: 1, kI: 0, maxNorm: 100_000)
        )
        let direction = MLXArray([Float(1)]).asType(.float16)
        let valid = controller.step(observedReadout: 69_999, direction: direction)
        #expect(!valid.failedClosed && valid.updateNorm == 1)
        let overflow = controller.step(observedReadout: 0, direction: direction)
        let integral = controller.step(observedReadout: 69_999.6, direction: MLXArray([Int32(1)]))
        for result in [overflow, integral] {
            #expect(result.failedClosed && result.appliedGain == 0 && result.updateNorm == 0)
            #expect(result.steeringUpdate.asType(.float32).item(Float.self) == 0)
        }
        let telemetry = controller.telemetry
        #expect(telemetry.finiteSteps == 1 && telemetry.failClosedSteps == 2 && telemetry.totalSteps == 3)
        #expect(telemetry.meanAbsError == 1 && telemetry.integralError == 0 && telemetry.lastAppliedGain == 0)
        let recovery = controller.step(observedReadout: 69_998, direction: direction)
        #expect(!recovery.failedClosed && recovery.updateNorm == 2)
    }

    @Test
    func dtypeRoundingRespectsActualNormCap() throws {
        for dtype: DType in [.bfloat16, .float16, .float32] {
            let cap = 0.6
            var controller = try RoFBClosedLoopController(
                config: RoFBControllerConfig(targetReadout: -2, kP: 1, kI: 0, maxNorm: cap)
            )
            let result = controller.step(observedReadout: 0, direction: MLXArray([Float(1)]).asType(dtype))
            let actual = Double(result.steeringUpdate.asType(.float32).item(Float.self))
            #expect(!result.failedClosed && result.wasClipped && result.steeringUpdate.dtype == dtype)
            #expect(actual < -0.58 && Swift.abs(actual) <= cap)
            #expect(result.updateNorm == Swift.abs(actual))
        }
    }

    @Test
    func meanErrorStaysFiniteForRepeatedLargeReadouts() throws {
        var controller = try RoFBClosedLoopController(
            config: RoFBControllerConfig(targetReadout: 1e308, kP: 0, kI: 0, integralLeak: 0)
        )
        for _ in 0 ..< 3 {
            let gain = controller.computeGain(observedReadout: 0)
            #expect(!gain.failedClosed)
        }
        #expect(controller.telemetry.meanAbsError == 1e308)
        controller.reset()
        #expect(controller.telemetry.meanAbsError == 0)
    }
}

extension W47INNSteerAndRoFBTests {
    @Test("INN rejects unrepresentable block storage before reserving or allocating projections")
    func boundsBeforeProjectionAllocation() throws {
        let dimension = Int(Int32.max)
        let candidates = [
            INNSteerConfig(hiddenDim: dimension + 1, couplingHiddenDim: 8),
            INNSteerConfig(hiddenDim: 8, couplingHiddenDim: .max),
            INNSteerConfig(hiddenDim: 8, blockCount: .max),
            INNSteerConfig(hiddenDim: dimension, couplingHiddenDim: dimension, blockCount: 1),
            INNSteerConfig(hiddenDim: 65536, blockCount: dimension),
        ]
        for config in candidates {
            #expect(throws: BasaltError.self) { try config.validate() }
        }
        try INNSteerConfig(hiddenDim: 4097, couplingHiddenDim: 2048, blockCount: 4).validate()
    }
}

extension W47INNSteerAndRoFBTests {
    @Test("INN and RoFB accept CPU Float64 directions with the default stream active")
    func doubleDirectionsAcrossStreams() throws {
        let input = MLXArray([Float(1), 0], [1, 2]).asType(.float64, stream: .cpu)
        let rectifier = try INNSteerRectifier(config: .init(hiddenDim: 2, blockCount: 1, initScale: 0))
        let restored = rectifier.inverse(rectifier(input))
        let shifted = rectifier.steer(input, latentDelta: input)
        var controller = try RoFBClosedLoopController(
            config: RoFBControllerConfig(targetReadout: 1, kP: 1, kI: 0, maxNorm: 1)
        )
        let update = controller.step(observedReadout: 0, direction: input)
        let rejected = controller.step(observedReadout: .nan, direction: input)
        #expect(!update.failedClosed && rejected.failedClosed)
        try #require(restored.dtype == .float64 && shifted.dtype == .float64)
        try #require(update.steeringUpdate.dtype == .float64 && rejected.steeringUpdate.dtype == .float64)
        #expect(restored.asArray(Double.self) == [1, 0])
        #expect(shifted.asArray(Double.self) == [2, 0])
        #expect(update.steeringUpdate.asArray(Double.self) == [1, 0])
        #expect(rejected.steeringUpdate.asArray(Double.self) == [0, 0])
    }
}
