import Foundation
import MLX
import MLXNN
import MLXOptimizers
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("WaveNet autoregressive waveform model and RealNVP/WaveGlow invertible flows (#816)", .serialized)
struct WaveNetFlowWaveformTests {
    @Test("WaveNetConfig computes exact receptive field, guards against overflow, and rejects invalid configurations")
    func waveNetConfigValidationAndReceptiveField() throws {
        let singleCycle = try WaveNetConfig {
            $0.kernelSize = 2
            $0.layersPerCycle = 3
            $0.numCycles = 1
        }.validated()
        #expect(singleCycle.receptiveField == 8)
        #expect(try singleCycle.checkedReceptiveField() == 8)
        #expect(singleCycle.totalLayers == 3)

        let multiCycle = try WaveNetConfig {
            $0.kernelSize = 3
            $0.layersPerCycle = 4
            $0.numCycles = 2
            $0.conditionChannels = 8
        }.validated()
        #expect(multiCycle.receptiveField == 1 + 2 * 2 * 15)
        #expect(multiCycle.totalLayers == 8)

        let decoded = try JSONDecoder().decode(WaveNetConfig.self, from: JSONEncoder().encode(multiCycle))
        #expect(decoded == multiCycle)

        let invalidConfigs: [WaveNetConfig] = [
            WaveNetConfig { $0.quantizationChannels = 1 },
            WaveNetConfig { $0.residualChannels = 0 },
            WaveNetConfig { $0.dilationChannels = 0 },
            WaveNetConfig { $0.skipChannels = 0 },
            WaveNetConfig { $0.kernelSize = 1 },
            WaveNetConfig { $0.layersPerCycle = 0 },
            WaveNetConfig { $0.numCycles = 0 },
            WaveNetConfig { $0.conditionChannels = -1 },
            WaveNetConfig { $0.layersPerCycle = 63 },
            WaveNetConfig {
                $0.kernelSize = Int.max / 2
                $0.layersPerCycle = 10
                $0.numCycles = 4
            },
        ]
        for bad in invalidConfigs {
            #expect(throws: BasaltError.self) { try bad.validated() }
            #expect(throws: BasaltError.self) { _ = try WaveNetModel(config: bad) }
        }
    }

    @Test("WaveGlowFlowConfig validates even groupSize, positive flows/layers/channels, and finite positive logScaleClamp")
    func waveGlowFlowConfigValidation() throws {
        let valid = try WaveGlowFlowConfig(
            groupSize: 4,
            numFlows: 3,
            wnLayers: 2,
            wnChannels: 16,
            conditionChannels: 4,
            logScaleClamp: 2.0
        ).validated()
        let decoded = try JSONDecoder().decode(WaveGlowFlowConfig.self, from: JSONEncoder().encode(valid))
        #expect(decoded == valid)

        let badConfigs: [WaveGlowFlowConfig] = [
            WaveGlowFlowConfig(groupSize: 1),
            WaveGlowFlowConfig(groupSize: 3),
            WaveGlowFlowConfig(groupSize: 4, numFlows: 0),
            WaveGlowFlowConfig(groupSize: 4, wnLayers: 0),
            WaveGlowFlowConfig(groupSize: 4, wnLayers: 31),
            WaveGlowFlowConfig(groupSize: 4, wnChannels: 0),
            WaveGlowFlowConfig(groupSize: 4, conditionChannels: -1),
            WaveGlowFlowConfig(groupSize: 4, logScaleClamp: 0.0),
            WaveGlowFlowConfig(groupSize: 4, logScaleClamp: -1.0),
            WaveGlowFlowConfig(groupSize: 4, logScaleClamp: .nan),
            WaveGlowFlowConfig(groupSize: 4, logScaleClamp: .infinity),
        ]
        for bad in badConfigs {
            #expect(throws: BasaltError.self) { try bad.validated() }
            #expect(throws: BasaltError.self) { _ = try WaveGlowWaveformFlow(config: bad) }
        }
    }

    @Test("Mu-law companding encode/decode preserves endpoints, monotonicity, and round-trip accuracy within 0.02")
    func muLawCompandingRoundTripAccuracy() throws {
        var waveform: [Float] = [-1.0, -0.85, -0.5, -0.25, -0.05, 0.0, 0.05, 0.25, 0.5, 0.85, 1.0]
        for idx in 0 ..< 64 {
            waveform.append(0.85 * Foundation.sin(2.0 * Float.pi * Float(idx) / 64.0))
        }
        let codes = WaveNetFlowCore.muLawEncode(waveform, channels: 256)
        #expect(codes.count == waveform.count)
        #expect(codes.allSatisfy { $0 >= 0 && $0 < 256 })
        #expect(codes[0] == 0)
        #expect(codes[10] == 255)
        for idx in 0 ..< 10 {
            #expect(codes[idx] <= codes[idx + 1])
        }
        let decoded = WaveNetFlowCore.muLawDecode(codes, channels: 256)
        var maxError: Float = 0.0
        for idx in 0 ..< waveform.count {
            maxError = max(maxError, abs(decoded[idx] - waveform[idx]))
        }
        #expect(maxError <= 0.02)
        #expect(abs(decoded[0] + 1.0) < 1e-6)
        #expect(abs(decoded[10] - 1.0) < 1e-6)
        #expect(WaveNetFlowCore.muLawEncode(waveform, channels: 1).isEmpty)
        #expect(WaveNetFlowCore.muLawDecode(codes, channels: 1).isEmpty)
    }

    @Test("CPU reference helpers for affine coupling invertibility and Gaussian flow NLL are exact")
    func cpuReferenceAffineCouplingAndNLL() throws {
        let xA = [0.2, -0.7, 1.1, -0.3]
        let xB = [-0.5, 0.9, -1.2, 0.4]
        let logScale = [0.3, -0.4, 0.15, 0.25]
        let shift = [0.1, -0.2, 0.5, -0.3]

        let fwd = WaveNetFlowCore.affineCouplingForwardReference(xA: xA, xB: xB, logScale: logScale, shift: shift)
        #expect(abs(fwd.logDet - 0.3) < 1e-12)
        let inv = WaveNetFlowCore.affineCouplingInverseReference(yA: fwd.yA, yB: fwd.yB, logScale: logScale, shift: shift)
        for idx in 0 ..< xA.count {
            #expect(abs(inv.xA[idx] - xA[idx]) < 1e-12)
            #expect(abs(inv.xB[idx] - xB[idx]) < 1e-12)
        }
        let zeroNLL = WaveNetFlowCore.gaussianFlowNLLReference(z: [[0.0, 0.0, 0.0, 0.0]], logDetJacobian: [0.0], sigma: 1.0)
        #expect(abs(zeroNLL - 0.5 * Foundation.log(2.0 * Double.pi)) < 1e-12)
        #expect(WaveNetFlowCore.gaussianFlowNLLReference(z: [[1.0]], logDetJacobian: [], sigma: 1.0).isNaN)
        #expect(WaveNetFlowCore.gaussianFlowNLLReference(z: [[1.0]], logDetJacobian: [0.0], sigma: 0.0).isNaN)
    }
}

extension WaveNetFlowWaveformTests {
    @Test("WaveNet causal dilated convolutions have exact zero leakage from future positions t + 1")
    func waveNetStrictCausalityHasZeroFutureLeakage() throws {
        let cfg = try WaveNetConfig {
            $0.quantizationChannels = 32
            $0.residualChannels = 12
            $0.dilationChannels = 12
            $0.skipChannels = 12
            $0.kernelSize = 3
            $0.layersPerCycle = 3
            $0.numCycles = 2
            $0.conditionChannels = 4
        }.validated()
        let model = try withRandomState(MLXRandom.RandomState(seed: 101)) { try WaveNetModel(config: cfg) }
        let seqLen = 20
        let pivot = 10
        let baseTokens: [Int32] = (0 ..< seqLen).map { Int32(($0 * 5 + 3) % 32) }
        var mutatedTokens = baseTokens
        mutatedTokens[pivot + 1] = (mutatedTokens[pivot + 1] + 17) % 32

        let condBaseData: [Float] = (0 ..< (seqLen * 4)).map { Float($0 % 7) * 0.1 - 0.3 }
        var condMutatedData = condBaseData
        for c in 0 ..< 4 {
            condMutatedData[(pivot + 1) * 4 + c] += 3.5
        }
        let logitsA = try model(MLXArray(baseTokens, [1, seqLen]), condition: MLXArray(condBaseData, [1, seqLen, 4]))
        let logitsB = try model(MLXArray(mutatedTokens, [1, seqLen]), condition: MLXArray(condMutatedData, [1, seqLen, 4]))
        eval(logitsA, logitsB)

        let prefixDiff = abs(logitsA[0..., ...(pivot), 0...] - logitsB[0..., ...(pivot), 0...]).max().item(Float.self)
        #expect(prefixDiff == 0.0)
        let futureDiff = abs(logitsA[0..., (pivot + 1)..., 0...] - logitsB[0..., (pivot + 1)..., 0...]).max().item(Float.self)
        #expect(futureDiff > 1e-4)
    }

    @Test("WaveNet teacher-forced training decreases cross-entropy loss and autoregressive synthesis generates valid tokens")
    func waveNetTrainingAndAutoregressiveSynthesis() throws {
        let cfg = try WaveNetConfig {
            $0.quantizationChannels = 16
            $0.residualChannels = 16
            $0.dilationChannels = 16
            $0.skipChannels = 16
            $0.kernelSize = 2
            $0.layersPerCycle = 3
            $0.numCycles = 1
        }.validated()
        let model = try withRandomState(MLXRandom.RandomState(seed: 202)) { try WaveNetModel(config: cfg) }
        let pattern: [Int32] = (0 ..< 24).map { Int32(($0 * 3 + 1) % 16) }
        let batchTokens = MLXArray(pattern + pattern, [2, 24])
        let optimizer = Adam(learningRate: 1e-2)

        let initialReport = try WaveNetFlowTrainer.trainWaveNetStep(model: model, tokens: batchTokens, optimizer: optimizer)
        var latestReport = initialReport
        for _ in 0 ..< 50 {
            latestReport = try WaveNetFlowTrainer.trainWaveNetStep(model: model, tokens: batchTokens, optimizer: optimizer)
            #expect(latestReport.loss.isFinite)
        }
        #expect(latestReport.loss < initialReport.loss * 0.5)

        let seed = MLXArray(Array(pattern.prefix(4)), [1, 4])
        let greedy1 = try model.synthesize(seed: seed, steps: 8, temperature: 0.0)
        let greedy2 = try model.synthesize(seed: seed, steps: 8, temperature: 0.0)
        let sampled = try model.synthesize(seed: seed, steps: 8, temperature: 0.8, key: MLXRandom.key(77))
        eval(greedy1, greedy2, sampled)

        #expect(greedy1.shape == [1, 12])
        #expect(sampled.shape == [1, 12])
        let greedyVals = greedy1.asArray(Int32.self)
        #expect(greedyVals == greedy2.asArray(Int32.self))
        #expect(Array(greedyVals.prefix(4)) == Array(pattern.prefix(4)))
        #expect(greedyVals.allSatisfy { $0 >= 0 && $0 < 16 })
        #expect(sampled.asArray(Int32.self).allSatisfy { $0 >= 0 && $0 < 16 })
    }

    @Test("WaveNet and WaveGlow reject invalid tensor ranks, non-divisible lengths, and mismatched conditioning")
    func invalidTensorShapesAreRejected() throws {
        let wn = try WaveNetModel(config: WaveNetConfig { $0.quantizationChannels = 16; $0.conditionChannels = 2 })
        #expect(throws: BasaltError.self) { _ = try wn(MLXArray.zeros([8], dtype: .int32)) }
        #expect(throws: BasaltError.self) { _ = try wn(MLXArray.zeros([1, 4], dtype: .int32), condition: nil) }
        #expect(throws: BasaltError.self) { _ = try wn.teacherForcedLoss(tokens: MLXArray.zeros([1, 1], dtype: .int32), condition: MLXArray.zeros([1, 1, 2], dtype: .float32)) }
        #expect(throws: BasaltError.self) { _ = try wn.synthesize(seed: MLXArray.zeros([1, 2], dtype: .int32), steps: 0) }

        let flow = try WaveGlowWaveformFlow(config: WaveGlowFlowConfig(groupSize: 4, numFlows: 2, wnLayers: 1, wnChannels: 8, conditionChannels: 2))
        #expect(throws: BasaltError.self) { _ = try flow.squeeze(MLXArray.zeros([1, 6], dtype: .float32)) }
        #expect(throws: BasaltError.self) { _ = try flow.forward(MLXArray.zeros([1, 8], dtype: .float32), condition: nil) }
        #expect(throws: BasaltError.self) { _ = try flow.nllLoss(audio: MLXArray.zeros([1, 8], dtype: .float32), condition: MLXArray.zeros([1, 2, 2], dtype: .float32), sigma: 0.0) }
        #expect(throws: BasaltError.self) { _ = try Invertible1x1ConvFlow(channels: 1) }
    }
}

extension WaveNetFlowWaveformTests {
    @Test("WaveGlow flow invertibility reconstructs waveform within 1e-4 and invertible 1x1 conv logDet matches slogdet")
    func waveGlowExactInvertibilityAndConvLogDet() throws {
        let cfg = try WaveGlowFlowConfig(groupSize: 4, numFlows: 3, wnLayers: 2, wnChannels: 8, conditionChannels: 2).validated()
        let flow = try withRandomState(MLXRandom.RandomState(seed: 303)) { try WaveGlowWaveformFlow(config: cfg) }
        let audioLen = 12
        let frames = audioLen / cfg.groupSize
        let xVals: [Float] = (0 ..< audioLen).map { 0.4 * Foundation.sin(Float($0) * 0.8 + 0.2) }
        let condVals: [Float] = (0 ..< (frames * cfg.conditionChannels)).map { Float($0) * 0.15 - 0.2 }
        let audio = MLXArray(xVals, [1, audioLen])
        let cond = MLXArray(condVals, [1, frames, cfg.conditionChannels])

        let (z, logDet) = try flow.forward(audio, condition: cond)
        let reconstructed = try flow.inverse(z, condition: cond)
        let sampledAudio = try flow.sample(batchSize: 1, length: audioLen, condition: cond, sigma: 0.7, key: MLXRandom.key(808))
        eval(z, logDet, reconstructed, sampledAudio)

        #expect(z.shape == [1, frames, cfg.groupSize])
        #expect(reconstructed.shape == [1, audioLen])
        #expect(abs(reconstructed - audio).max().item(Float.self) <= 1e-4)
        #expect(sampledAudio.shape == [1, audioLen])
        #expect(sampledAudio.asArray(Float.self).allSatisfy { $0.isFinite })

        for invConv in flow.invConvs {
            let analyticLD = invConv.logDetPerStep()
            let (_, slogLD) = MLXLinalg.slogdet(invConv.effectiveWeight(), stream: .cpu)
            eval(analyticLD, slogLD)
            #expect(abs(analyticLD.item(Float.self) - slogLD.item(Float.self)) < 1e-5)
        }
    }

    @Test("WaveGlow analytical logDet matches central-difference numerical Jacobian within 1e-3 and NLL matches CPU reference")
    func waveGlowNumericalJacobianAndNLLReferenceParity() throws {
        let cfg = try WaveGlowFlowConfig(groupSize: 4, numFlows: 3, wnLayers: 2, wnChannels: 8, conditionChannels: 2).validated()
        let flow = try withRandomState(MLXRandom.RandomState(seed: 309)) { try WaveGlowWaveformFlow(config: cfg) }
        let audioLen = 8
        let frames = audioLen / cfg.groupSize
        let xVals: [Float] = (0 ..< audioLen).map { 0.35 * Foundation.cos(Float($0) * 0.7 + 0.1) }
        let cond = MLXArray((0 ..< (frames * 2)).map { Float($0) * 0.1 - 0.15 }, [1, frames, 2])
        let audio = MLXArray(xVals, [1, audioLen])

        let (z, logDet) = try flow.forward(audio, condition: cond)
        let mlxNLL = try flow.nllLoss(audio: audio, condition: cond, sigma: 0.7)
        eval(z, logDet, mlxNLL)

        let eps: Float = 1e-3
        var jacobianCols: [MLXArray] = []
        for dim in 0 ..< audioLen {
            var plusVals = xVals
            var minusVals = xVals
            plusVals[dim] += eps
            minusVals[dim] -= eps
            let zPlus = try flow.forward(MLXArray(plusVals, [1, audioLen]), condition: cond).z.reshaped([audioLen])
            let zMinus = try flow.forward(MLXArray(minusVals, [1, audioLen]), condition: cond).z.reshaped([audioLen])
            jacobianCols.append((zPlus - zMinus) / (2.0 * eps))
        }
        let (_, numericLogDet) = MLXLinalg.slogdet(stacked(jacobianCols, axis: 1), stream: .cpu)
        eval(numericLogDet)
        let analyticalLD = logDet.asArray(Float.self)[0]
        #expect(abs(analyticalLD - numericLogDet.item(Float.self)) <= 1e-3)

        let zRow = z.reshaped([audioLen]).asArray(Float.self).map(Double.init)
        let refNLL = WaveNetFlowCore.gaussianFlowNLLReference(z: [zRow], logDetJacobian: [Double(analyticalLD)], sigma: 0.7)
        #expect(abs(Double(mlxNLL.item(Float.self)) - refNLL) < 1e-5)
    }

    @Test("WaveGlow flow NLL training decreases loss with finite gradients")
    func waveGlowNLLTrainingDecreasesLoss() throws {
        let cfg = try WaveGlowFlowConfig(groupSize: 4, numFlows: 2, wnLayers: 2, wnChannels: 12, conditionChannels: 0).validated()
        let flow = try withRandomState(MLXRandom.RandomState(seed: 404)) { try WaveGlowWaveformFlow(config: cfg) }
        let batchAudioData: [Float] = (0 ..< 48).map { idx in
            0.25 * Foundation.sin(Float(idx % 12) * 0.5 + Float(idx / 12) * 0.1) + 0.1
        }
        let batchAudio = MLXArray(batchAudioData, [4, 12])
        let optimizer = Adam(learningRate: 2e-2)

        let first = try WaveNetFlowTrainer.trainFlowStep(model: flow, audio: batchAudio, sigma: 1.0, optimizer: optimizer)
        var latest = first
        for _ in 0 ..< 20 {
            latest = try WaveNetFlowTrainer.trainFlowStep(model: flow, audio: batchAudio, sigma: 1.0, optimizer: optimizer)
            #expect(latest.nll.isFinite)
            #expect(latest.meanLogDet.isFinite)
        }
        #expect(latest.nll < first.nll)
    }

    @Test("NaN inputs throw without mutating WaveGlow or WaveNet model parameters")
    func nanInputsLeaveModelParametersUntouched() throws {
        let flow = try WaveGlowWaveformFlow(config: WaveGlowFlowConfig(groupSize: 4, numFlows: 2, wnLayers: 1, wnChannels: 8))
        eval(flow)
        let flowBefore = flow.invConvs[0].logScale.asType(.float32).asArray(Float.self).map { $0.bitPattern }
        let nanAudio = MLXArray.full([2, 8], values: MLXArray(Float.nan, dtype: .float32))
        #expect(throws: BasaltError.self) {
            _ = try WaveNetFlowTrainer.trainFlowStep(model: flow, audio: nanAudio, optimizer: Adam(learningRate: 1e-2))
        }
        eval(flow.invConvs[0].logScale)
        #expect(flow.invConvs[0].logScale.asType(.float32).asArray(Float.self).map { $0.bitPattern } == flowBefore)

        let condCfg = try WaveNetConfig {
            $0.quantizationChannels = 8
            $0.residualChannels = 8
            $0.dilationChannels = 8
            $0.skipChannels = 8
            $0.kernelSize = 2
            $0.layersPerCycle = 2
            $0.numCycles = 1
            $0.conditionChannels = 2
        }.validated()
        let waveNet = try WaveNetModel(config: condCfg)
        eval(waveNet)
        let wnBefore = waveNet.inputConv.weight.asType(.float32).asArray(Float.self).map { $0.bitPattern }
        let tokens = MLXArray([0, 1, 2, 3, 4, 5] as [Int32], [1, 6])
        let nanCond = MLXArray.full([1, 6, 2], values: MLXArray(Float.nan, dtype: .float32))
        #expect(throws: BasaltError.self) {
            _ = try WaveNetFlowTrainer.trainWaveNetStep(model: waveNet, tokens: tokens, condition: nanCond, optimizer: Adam(learningRate: 1e-2))
        }
        eval(waveNet.inputConv.weight)
        #expect(waveNet.inputConv.weight.asType(.float32).asArray(Float.self).map { $0.bitPattern } == wnBefore)

        let overflowCfg = WaveNetConfig {
            $0.layersPerCycle = 2
            $0.numCycles = Int.max
        }
        #expect(overflowCfg.totalLayers == Int.max)
        #expect(throws: BasaltError.self) {
            _ = try overflowCfg.validated()
        }
    }
}
