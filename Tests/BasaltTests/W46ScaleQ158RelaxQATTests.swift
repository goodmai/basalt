import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

private enum W46RelaxQATTestSupport {
    static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = MLX.abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    static func deterministicMatrix(rows: Int, cols: Int, seed: Int) -> [Float] {
        var out = [Float]()
        out.reserveCapacity(rows * cols)
        for i in 0 ..< (rows * cols) {
            let mixed = ((i + 1) * 73 + seed * 31) % 211
            out.append(Float(mixed) / 53.0 - 1.97)
        }
        return out
    }

    static func stepGrads(
        for layer: RelaxQATLinear,
        x: MLXArray,
        target: MLXArray
    ) -> (params: ModuleParameters, map: [String: MLXArray]) {
        let wasTraining = layer.training
        layer.train(true)
        defer { layer.train(wasTraining) }
        eval(layer)
        let (_, grads) = valueAndGrad(model: layer) { (mod: RelaxQATLinear, arrays: [MLXArray]) -> [MLXArray] in
            let diff = mod(arrays[0]) - arrays[1]
            return [MLX.mean(diff * diff)]
        }(layer, [x, target])
        eval(grads)
        let map = Dictionary(grads.flattened(), uniquingKeysWith: { _, latest in latest })
        return (grads, map)
    }
}

@Suite("W46ScaleQ158RelaxQATTests", .serialized)
struct W46ScaleQ158RelaxQATTests {
    @Test("Bit-exact 5-trits-per-byte pack and unpack across all 243 combinations")
    func packUnpackAll243Combinations() throws {
        var seenBytes = Set<UInt8>()
        for a in Int8(-1) ... Int8(1) {
            for b in Int8(-1) ... Int8(1) {
                for c in Int8(-1) ... Int8(1) {
                    for d in Int8(-1) ... Int8(1) {
                        for e in Int8(-1) ... Int8(1) {
                            let trits: [Int8] = [a, b, c, d, e]
                            let packed = try ScaleQ158TernaryCore.encodeTrits(trits)
                            #expect(packed.count == 1)
                            seenBytes.insert(packed[0])
                            let decoded = try ScaleQ158TernaryCore.decodeTrits(packed, count: 5)
                            #expect(decoded == trits)
                        }
                    }
                }
            }
        }
        #expect(seenBytes.count == 243)
        #expect(seenBytes.min() == 0)
        #expect(seenBytes.max() == ScaleQ158TernaryCore.maxValidPackedByte)
    }

    @Test("Bit-exact 5-trits-per-byte packing handles non-multiple-of-5 tails and rejects invalid bytes or trits")
    func packUnpackNonMultipleOfFiveAndValidation() throws {
        let lengths = [0, 1, 2, 3, 4, 5, 6, 7, 13, 16, 32]
        for length in lengths {
            let trits: [Int8] = (0 ..< length).map { Int8(($0 * 7 + 1) % 3) - 1 }
            let packed = try ScaleQ158TernaryCore.encodeTrits(trits)
            let expectedBytes = try ScaleQ158TernaryCore.packedByteCount(forTritCount: length)
            #expect(packed.count == expectedBytes)
            let decoded = try ScaleQ158TernaryCore.decodeTrits(packed, count: length)
            #expect(decoded == trits)
            if length > 0 && !length.isMultiple(of: 5) {
                let paddedDecoded = try ScaleQ158TernaryCore.decodeTrits(packed, count: expectedBytes * 5)
                #expect(paddedDecoded[length...].allSatisfy { $0 == 0 })
            }
        }
        for invalidByte in UInt8(243) ... UInt8(255) {
            #expect(throws: ScaleQ158Error.invalidPackedByte(invalidByte, index: 0)) {
                _ = try ScaleQ158TernaryCore.decodeTrits([invalidByte], count: 5)
            }
        }
        #expect(throws: ScaleQ158Error.invalidTritValue(2)) { _ = try ScaleQ158TernaryCore.encodeTrits([0, 1, 2]) }
        #expect(throws: ScaleQ158Error.invalidTritValue(-2)) { _ = try ScaleQ158TernaryCore.encodeTrits([-2]) }
        let plan = try ScaleQ158TernaryCore.planPacking(rows: 8, cols: 128, groupSize: 32)
        #expect(plan.packedBytesPerRow == 26 && plan.groupsPerRow == 4)
        #expect(plan.tritBitsPerWeight > 1.59 && plan.tritBitsPerWeight < 1.65)
    }

    @Test("RelaxQATSchedule enforces step-0 guard, midpoint monotonicity, final hard mode, and rejects invalid configs")
    func scheduleMonotonicityAndValidation() throws {
        for kind in RelaxQATScheduleKind.allCases {
            let schedule = try RelaxQATSchedule(totalSteps: 100, warmupSteps: 0, initialTau: 1.0, finalTau: 0.0, kind: kind)
            let s0 = schedule.state(at: 0)
            let sNeg = schedule.state(at: -5)
            #expect(s0.tau == 1.0 && s0.alpha == 0.0 && !s0.isHard)
            #expect(sNeg.tau == 1.0 && sNeg.alpha == 0.0 && !sNeg.isHard)
            let sMid = schedule.state(at: 50)
            #expect(Swift.abs(sMid.tau - 0.5) < 1e-12 && Swift.abs(sMid.alpha - 0.5) < 1e-12 && !sMid.isHard)
            var prevTau = s0.tau
            var prevAlpha = s0.alpha
            for step in 1 ... 100 {
                let current = schedule.state(at: step)
                #expect(current.tau < prevTau && current.alpha > prevAlpha)
                prevTau = current.tau
                prevAlpha = current.alpha
            }
            let sEnd = schedule.state(at: 100)
            let sPast = schedule.state(at: 250)
            #expect(sEnd.tau == 0.0 && sEnd.alpha == 1.0 && sEnd.isHard)
            #expect(sPast.tau == 0.0 && sPast.alpha == 1.0 && sPast.isHard)
        }
        let warm = try RelaxQATSchedule(totalSteps: 20, warmupSteps: 5, initialTau: 0.8, finalTau: 0.1, kind: .cosine)
        #expect(warm.tau(at: 0) == 0.8 && warm.alpha(at: 5) == 0.0 && !warm.isHard(at: 5))
        #expect(warm.tau(at: 12) < 0.8 && warm.tau(at: 12) > 0.1)
        #expect(warm.tau(at: 20) == 0.1 && warm.alpha(at: 20) == 1.0 && warm.isHard(at: 20))
        #expect(throws: ScaleQ158Error.self) { _ = try RelaxQATSchedule(totalSteps: 0) }
        #expect(throws: ScaleQ158Error.self) { _ = try RelaxQATSchedule(totalSteps: 10, warmupSteps: 10) }
        #expect(throws: ScaleQ158Error.self) { _ = try RelaxQATSchedule(totalSteps: 10, warmupSteps: -1) }
        #expect(throws: ScaleQ158Error.self) { _ = try RelaxQATSchedule(totalSteps: 10, initialTau: 0.0) }
        #expect(throws: ScaleQ158Error.self) { _ = try RelaxQATSchedule(totalSteps: 10, initialTau: .nan) }
        #expect(throws: ScaleQ158Error.self) { _ = try RelaxQATSchedule(totalSteps: 10, initialTau: 0.5, finalTau: 0.5) }
        #expect(throws: ScaleQ158Error.self) { _ = try RelaxQATSchedule(totalSteps: 10, initialTau: 0.5, finalTau: -0.1) }
    }

    @Test("ScaleQ-1.58 estimator beats naive absmean on heavy-tailed groups and responds to AYOT answer weighting")
    func scaleQ158EstimatorAndAYOTWeighting() throws {
        let config = try ScaleQ158Config(groupSize: 16, minGroupSize: 16, cotWeight: 0.5, answerWeight: 8.0)
        var heavyTail = [Float](repeating: 0.02, count: 16)
        heavyTail[0] = 6.0
        heavyTail[1] = -6.0
        let est = try ScaleQ158TernaryCore.estimateGroup(weights: heavyTail, config: config)
        let absMean = heavyTail.map { Swift.abs(Double($0)) }.reduce(0.0, +) / Double(heavyTail.count)
        let absMeanMSE = heavyTail.reduce(0.0) { acc, w in
            let q: Double = Swift.abs(Double(w)) > 0.5 * absMean ? (w > 0 ? 1.0 : -1.0) : 0.0
            let diff = Double(w) - q * absMean
            return acc + diff * diff
        } / Double(heavyTail.count)
        #expect(est.scale > 5.0 && est.weightedMSE < absMeanMSE * 0.01)

        var mixedWeights = [Float](repeating: 0.4, count: 16)
        mixedWeights[0] = 1.0
        mixedWeights[1] = -1.0
        let cotSample = AYOTCalibrationSample(channelEnergies: [0.1, 0.1] + [Double](repeating: 1.0, count: 14), segment: .chainOfThought, tokenCount: 2)
        let ansSample = AYOTCalibrationSample(channelEnergies: [4.0, 4.0] + [Double](repeating: 0.05, count: 14), segment: .answer, tokenCount: 2)
        let ayotWeights = try ScaleQ158TernaryCore.computeAYOTChannelWeights(samples: [cotSample, ansSample], cols: 16, config: config)
        let uniformEst = try ScaleQ158TernaryCore.estimateGroup(weights: mixedWeights, config: config)
        let ayotEst = try ScaleQ158TernaryCore.estimateGroup(weights: mixedWeights, channelWeights: ayotWeights, config: config)
        #expect(uniformEst.scale < 0.6 && ayotEst.scale > 0.9 && ayotEst.scale > uniformEst.scale)

        #expect(throws: ScaleQ158Error.self) { _ = try ScaleQ158Config(groupSize: 8, minGroupSize: 16) }
        #expect(throws: ScaleQ158Error.self) { _ = try ScaleQ158Config(groupSize: 16, minGroupSize: 16, cotWeight: 0, answerWeight: 0) }
        let decoded = try JSONDecoder().decode(ScaleQ158Config.self, from: JSONEncoder().encode(config))
        #expect(decoded == config)
    }
}

extension W46ScaleQ158RelaxQATTests {
    @Test("RelaxQATLinear at alpha == 1.0 matches explicit ternary dequantized Linear with and without bias (#228)")
    func relaxQATLinearHardTernaryParity() throws {
        let rows = 8
        let cols = 32
        let config = try ScaleQ158Config(groupSize: 16, minGroupSize: 16)
        let schedule = try RelaxQATSchedule(totalSteps: 10, warmupSteps: 0, initialTau: 1.0, finalTau: 0.0)
        let wHost = W46RelaxQATTestSupport.deterministicMatrix(rows: rows, cols: cols, seed: 11)
        let bHost: [Float] = (0 ..< rows).map { Float($0) * 0.13 - 0.42 }
        let x32 = MLXArray(W46RelaxQATTestSupport.deterministicMatrix(rows: 4, cols: cols, seed: 29), [4, cols])

        for withBias in [false, true] {
            let denseLinear = Linear(weight: MLXArray(wHost, [rows, cols]), bias: withBias ? MLXArray(bHost, [rows]) : nil)
            let relax = try RelaxQATLinear(wrapping: denseLinear, config: config, schedule: schedule)

            relax.setStep(0)
            let softOut = relax(x32)
            relax.setStep(schedule.totalSteps)
            #expect(relax.currentAlpha == 1.0)
            let hardOut = relax(x32)
            eval(softOut, hardOut)
            #expect(W46RelaxQATTestSupport.maxAbsDiff(softOut, hardOut) > 1e-4)

            let packed = try relax.exportPackedTernary()
            #expect(packed.rows == rows && packed.cols == cols && packed.packedBytesPerRow == 7)
            #expect(packed.packedTrits.count == rows * 7 && packed.scales.count == rows * 2)
            #expect((packed.bias != nil) == withBias)
            let repacked = try JSONDecoder().decode(ScaleQ158PackedMatrix.self, from: JSONEncoder().encode(packed))
            #expect(repacked == packed)

            let dequantW = try packed.dequantizeWeights()
            let explicitLinear = Linear(
                weight: MLXArray(dequantW, [rows, cols]),
                bias: packed.bias.map { MLXArray($0, [rows]) }
            )
            let refOut = explicitLinear(x32)
            let exportedLinear = try relax.exportDequantizedLinear(dtype: .float32)
            let expOut = exportedLinear(x32)
            eval(refOut, expOut)
            #expect(W46RelaxQATTestSupport.maxAbsDiff(hardOut, refOut) < 1e-5)
            #expect(W46RelaxQATTestSupport.maxAbsDiff(hardOut, expOut) < 1e-5)

            for dtype in [DType.float16, .bfloat16] {
                let yCast = relax(x32.asType(dtype))
                eval(yCast)
                #expect(yCast.dtype == dtype && yCast.asType(.float32).asArray(Float.self).allSatisfy { $0.isFinite })
            }
        }
    }

    @Test("RelaxQATLinear valueAndGrad yields finite non-zero gradients in train(true) mode across soft and hard steps (DJ-3)")
    func relaxQATLinearGradientsAndZeroAliasing() throws {
        let rows = 6
        let cols = 32
        let config = try ScaleQ158Config(groupSize: 16, minGroupSize: 16)
        let schedule = try RelaxQATSchedule(totalSteps: 10, warmupSteps: 0, initialTau: 1.0, finalTau: 0.0)
        var wHost = W46RelaxQATTestSupport.deterministicMatrix(rows: rows, cols: cols, seed: 3)
        for c in 0 ..< 16 { wHost[c] = 0.0 }
        let srcWeight = MLXArray(wHost, [rows, cols])
        let srcBias = MLXArray((0 ..< rows).map { Float($0 + 1) * 0.07 }, [rows])
        eval(srcWeight, srcBias)
        let origWeightHost = srcWeight.asArray(Float.self)
        let origBiasHost = srcBias.asArray(Float.self)

        let x = MLXArray(W46RelaxQATTestSupport.deterministicMatrix(rows: 3, cols: cols, seed: 7), [3, cols])
        let target = MLXArray(W46RelaxQATTestSupport.deterministicMatrix(rows: 3, cols: rows, seed: 13), [3, rows])

        for withBias in [false, true] {
            let layer = try RelaxQATLinear(
                weight: srcWeight,
                bias: withBias ? srcBias : nil,
                config: config,
                schedule: schedule
            )
            let expectedKeys = withBias ? ["weight", "scales", "bias"] : ["weight", "scales"]
            for step in [0, 5, 10] {
                layer.setStep(step)
                let (_, gradMap) = W46RelaxQATTestSupport.stepGrads(for: layer, x: x, target: target)
                #expect(Set(gradMap.keys) == Set(expectedKeys))
                for key in expectedKeys {
                    let values = try #require(gradMap[key]).asType(.float32).asArray(Float.self)
                    #expect(!values.isEmpty && values.allSatisfy { $0.isFinite })
                    #expect((values.map { Swift.abs($0) }.max() ?? 0) > 0)
                }
            }
            if withBias {
                let optimizer = AdamW(learningRate: 1e-2, weightDecay: 0.0)
                layer.setStep(5)
                let (grads, _) = W46RelaxQATTestSupport.stepGrads(for: layer, x: x, target: target)
                optimizer.update(model: layer, gradients: grads)
                eval(layer, optimizer)
                eval(srcWeight, srcBias)
                #expect(srcWeight.asArray(Float.self) == origWeightHost)
                #expect(srcBias.asArray(Float.self) == origBiasHost)
                #expect(layer.weight.asArray(Float.self) != origWeightHost)
            }
        }
    }

    @Test("RelaxQATLinear rejects packed uint32, non-2D, unaligned, mismatched bias, and non-finite inputs")
    func relaxQATLinearRejectsInvalidInputs() throws {
        let config = try ScaleQ158Config(groupSize: 16, minGroupSize: 16)
        let schedule = try RelaxQATSchedule(totalSteps: 10)
        #expect(throws: ScaleQ158Error.self) {
            _ = try RelaxQATLinear(weight: MLXArray.zeros([4, 16], dtype: .uint32), config: config, schedule: schedule)
        }
        #expect(throws: ScaleQ158Error.self) {
            _ = try RelaxQATLinear(weight: MLXArray.zeros([16], dtype: .float32), config: config, schedule: schedule)
        }
        #expect(throws: ScaleQ158Error.self) {
            _ = try RelaxQATLinear(weight: MLXArray.zeros([4, 20], dtype: .float32), config: config, schedule: schedule)
        }
        #expect(throws: ScaleQ158Error.self) {
            _ = try RelaxQATLinear(
                weight: MLXArray.zeros([4, 16], dtype: .float32),
                bias: MLXArray.zeros([3], dtype: .float32),
                config: config,
                schedule: schedule
            )
        }
        #expect(throws: ScaleQ158Error.self) {
            _ = try RelaxQATLinear(
                weight: MLXArray([Float.nan] + [Float](repeating: 0.1, count: 15), [1, 16]),
                config: config,
                schedule: schedule
            )
        }
    }
}
