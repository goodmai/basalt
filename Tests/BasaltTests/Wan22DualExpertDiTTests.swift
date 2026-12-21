import Foundation
import MLX
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("Wan 2.2 SNR-switched 2-expert Video DiT denoiser over Causal 3D VAE (#816)", .serialized)
struct Wan22DualExpertDiTTests {
    @Test("flowMatchingLogSNR is strictly decreasing in timestep, exact at 0.5 and 0.875, and clamps boundaries safely")
    func flowMatchingLogSNRMonotonicityAndBoundaries() {
        let grid: [Float] = [0.05, 0.25, 0.5, 0.75, 0.875, 0.95, 0.99]
        let logSNRs = grid.map(Wan22SNRRouterCore.flowMatchingLogSNR(timestep:))
        for idx in 1 ..< logSNRs.count {
            #expect(logSNRs[idx] < logSNRs[idx - 1])
        }
        #expect(Swift.abs(Wan22SNRRouterCore.flowMatchingLogSNR(timestep: 0.5)) < 1e-6)
        let expectedAtBoundary = Float(2.0 * Foundation.log(1.0 / 7.0))
        #expect(Swift.abs(Wan22SNRRouterCore.flowMatchingLogSNR(timestep: 0.875) - expectedAtBoundary) < 1e-5)

        let atZero = Wan22SNRRouterCore.flowMatchingLogSNR(timestep: 0.0)
        let atOne = Wan22SNRRouterCore.flowMatchingLogSNR(timestep: 1.0)
        #expect(atZero.isFinite && atOne.isFinite && atZero > 0 && atOne < 0)
        #expect(Wan22SNRRouterCore.flowMatchingLogSNR(timestep: .nan).isNaN)
    }

    @Test("shiftedFlowTimesteps is strictly decreasing in (0, 1], plans exact switch at t = 0.875, and rejects invalid configs")
    func shiftedTimestepsBoundarySwitchAndValidation() throws {
        let timesteps = try Wan22SNRRouterCore.shiftedFlowTimesteps(numSteps: 10, shift: 5.0)
        #expect(timesteps.count == 10)
        #expect(timesteps.first == 1.0)
        for idx in timesteps.indices {
            #expect(timesteps[idx] > 0 && timesteps[idx] <= 1.0)
            if idx > 0 {
                #expect(timesteps[idx] < timesteps[idx - 1])
            }
        }

        let defaultConfig = try Wan22SNRScheduleConfig().validated()
        let logSNRConfig = try Wan22SNRScheduleConfig(snrBoundaryTimestep: 0.875, useLogSNRThreshold: true).validated()
        for cfg in [defaultConfig, logSNRConfig] {
            #expect(Wan22SNRRouterCore.selectExpert(timestep: 0.875, config: cfg) == .highNoiseLayout)
            #expect(Wan22SNRRouterCore.selectExpert(timestep: 0.95, config: cfg) == .highNoiseLayout)
            #expect(Wan22SNRRouterCore.selectExpert(timestep: 0.8749, config: cfg) == .lowNoiseDetail)
            #expect(Wan22SNRRouterCore.selectExpert(timestep: 0.25, config: cfg) == .lowNoiseDetail)

            let schedule = try Wan22SNRRouterCore.planDenoisingSchedule(numSteps: 10, config: cfg)
            #expect(schedule.count == 10)
            #expect(schedule.highNoiseStepCount == 5)
            #expect(schedule.lowNoiseStepCount == 5)
            #expect(schedule.switchStepIndex == 5)
            #expect(schedule.filter { $0.isSwitchStep }.count == 1)
            let dtSum = schedule.reduce(Float(0)) { $0 + $1.dt }
            #expect(Swift.abs(dtSum - 1.0) < 1e-5)
        }

        let invalidBoundaries: [Float] = [.nan, .infinity, -.infinity, -0.25, 0.0, 1.0, 1.25]
        for badBoundary in invalidBoundaries {
            #expect(throws: BasaltError.self) {
                _ = try Wan22SNRScheduleConfig(snrBoundaryTimestep: badBoundary).validated()
            }
        }
        for badShift in [Float(0.0), -2.0, .nan, .infinity] {
            #expect(throws: BasaltError.self) {
                _ = try Wan22SNRScheduleConfig(shift: badShift).validated()
            }
            #expect(throws: BasaltError.self) {
                _ = try Wan22SNRRouterCore.shiftedFlowTimesteps(numSteps: 8, shift: badShift)
            }
        }
        #expect(throws: BasaltError.self) {
            _ = try Wan22SNRScheduleConfig(logSNRThreshold: .nan).validated()
        }
        #expect(throws: BasaltError.self) {
            _ = try Wan22SNRRouterCore.shiftedFlowTimesteps(numSteps: 0)
        }
    }

    @Test("Dual-expert tower isolation: mutating inactive expert weights changes predicted velocity by exact 0.0")
    func dualExpertTowerWeightIsolation() {
        let config = VideoDiTConfiguration(
            modelType: "wan_2_2",
            hiddenSize: 32,
            numHiddenLayers: 2,
            numAttentionHeads: 4,
            videoChannels: 8,
            snrBoundaryTimestep: 0.875
        )
        let model = withRandomState(MLXRandom.RandomState(seed: 816)) {
            Wan22DualExpertDiTModel(config)
        }
        eval(model)

        let latents3D = MLXRandom.normal([1, 12, 8], dtype: .float32, key: MLXRandom.key(817))
        let text = MLXRandom.normal([1, 4, 32], dtype: .float32, key: MLXRandom.key(818))

        let (highAt95Before, expertHigh95) = model.predictVelocity(videoLatents: latents3D, textTokens: text, timestep: 0.95)
        let (highAtBoundaryBefore, expertBoundary) = model.predictVelocity(videoLatents: latents3D, textTokens: text, timestep: 0.875)
        let (lowAt50Before, expertLow50) = model.predictVelocity(videoLatents: latents3D, textTokens: text, timestep: 0.50)
        eval(highAt95Before, highAtBoundaryBefore, lowAt50Before)

        #expect(expertHigh95 == .highNoiseLayout)
        #expect(expertBoundary == .highNoiseLayout)
        #expect(expertLow50 == .lowNoiseDetail)
        #expect(highAt95Before.shape == [1, 12, 8] && lowAt50Before.shape == [1, 12, 8])

        for block in model.lowNoiseBlocks {
            block.update(parameters: block.parameters().mapValues { $0 * Float(2.5) + Float(1.25) })
        }
        eval(model)

        let (highAt95AfterLowMut, _) = model.predictVelocity(videoLatents: latents3D, textTokens: text, timestep: 0.95)
        let (highAtBoundaryAfterLowMut, _) = model.predictVelocity(videoLatents: latents3D, textTokens: text, timestep: 0.875)
        let (lowAt50AfterLowMut, _) = model.predictVelocity(videoLatents: latents3D, textTokens: text, timestep: 0.50)
        eval(highAt95AfterLowMut, highAtBoundaryAfterLowMut, lowAt50AfterLowMut)

        #expect(Self.maxAbsDiff(highAt95AfterLowMut, highAt95Before) == 0.0)
        #expect(Self.maxAbsDiff(highAtBoundaryAfterLowMut, highAtBoundaryBefore) == 0.0)
        #expect(Self.maxAbsDiff(lowAt50AfterLowMut, lowAt50Before) > 1e-3)

        for block in model.highNoiseBlocks {
            block.update(parameters: block.parameters().mapValues { $0 * Float(-2.0) - Float(0.75) })
        }
        eval(model)

        let (highAt95AfterHighMut, _) = model.predictVelocity(videoLatents: latents3D, textTokens: text, timestep: 0.95)
        let (lowAt50AfterHighMut, _) = model.predictVelocity(videoLatents: latents3D, textTokens: text, timestep: 0.50)
        eval(highAt95AfterHighMut, lowAt50AfterHighMut)

        #expect(Self.maxAbsDiff(lowAt50AfterHighMut, lowAt50AfterLowMut) == 0.0)
        #expect(Self.maxAbsDiff(highAt95AfterHighMut, highAt95Before) > 1e-3)
    }

    @Test("denoiseAndDecode runs full SNR-switched Euler loop over Causal3DVAE(.tiny(.wan22VAE)) with single transition and deterministic output")
    func denoiseAndDecodeEndToEndOverWan22Causal3DVAE() throws {
        let config = VideoDiTConfiguration(
            modelType: "wan_2_2",
            hiddenSize: 32,
            numHiddenLayers: 1,
            numAttentionHeads: 4,
            videoChannels: 8,
            snrBoundaryTimestep: 0.875
        )
        let model = withRandomState(MLXRandom.RandomState(seed: 2026)) {
            Wan22DualExpertDiTModel(config)
        }
        let vae = withRandomState(MLXRandom.RandomState(seed: 2027)) {
            Causal3DVAE(.tiny(.wan22VAE))
        }
        eval(model, vae)

        let latents = MLXRandom.normal([1, 2, 4, 4, 8], dtype: .float32, key: MLXRandom.key(901))
        let text = MLXRandom.normal([1, 4, 32], dtype: .float32, key: MLXRandom.key(902))
        let planned = try Wan22SNRRouterCore.planDenoisingSchedule(numSteps: 6, config: model.snrConfig)

        let first = try model.denoiseAndDecode(initialLatents: latents, textTokens: text, numSteps: 6, vae: vae)
        let second = try model.denoiseAndDecode(initialLatents: latents, textTokens: text, numSteps: 6, vae: vae)

        #expect(first.decodedFrames.shape == [1, 5, 32, 32, 3])
        #expect(first.denoisedLatents.shape == [1, 2, 4, 4, 8])
        #expect(first.decodedFrames.asArray(Float.self).allSatisfy { $0.isFinite })
        #expect(first.denoisedLatents.asArray(Float.self).allSatisfy { $0.isFinite })

        #expect(first.trace.steps == planned)
        #expect(first.trace.highNoiseStepCount > 0 && first.trace.lowNoiseStepCount > 0)
        #expect(first.trace.highNoiseStepCount + first.trace.lowNoiseStepCount == 6)
        #expect(first.trace.transitionCount == 1)
        let switchIdx = try #require(first.trace.switchStepIndex)
        #expect(switchIdx == first.trace.highNoiseStepCount)
        #expect(first.trace.steps[0 ..< switchIdx].allSatisfy { $0.expert == .highNoiseLayout })
        #expect(first.trace.steps[switchIdx...].allSatisfy { $0.expert == .lowNoiseDetail })

        #expect(first.trace == second.trace)
        #expect(Self.maxAbsDiff(first.decodedFrames, second.decodedFrames) == 0.0)
        #expect(Self.maxAbsDiff(first.denoisedLatents, second.denoisedLatents) == 0.0)

        #expect(throws: BasaltError.self) {
            let badRank = MLXArray.zeros([1, 8, 8], dtype: .float32)
            _ = try model.denoiseAndDecode(initialLatents: badRank, textTokens: text, numSteps: 4, vae: vae)
        }
        #expect(throws: BasaltError.self) {
            let badChannels = MLXArray.zeros([1, 2, 4, 4, 4], dtype: .float32)
            _ = try model.denoiseAndDecode(initialLatents: badChannels, textTokens: text, numSteps: 4, vae: vae)
        }
        #expect(throws: BasaltError.self) {
            let badText = MLXArray.zeros([1, 4, 16], dtype: .float32)
            _ = try model.denoiseAndDecode(initialLatents: latents, textTokens: badText, numSteps: 4, vae: vae)
        }
    }

    @Test("VideoDiTConfiguration decodes optional boundary_ratio and snr_boundary_timestep backward-compatibly and PhasedVideoRunnerActor plans Wan 2.2 SNR schedules")
    func videoDiTConfigBackwardCompatAndRunnerSchedule() throws {
        let legacyJSON = Data(#"{"model_type": "ltx_2_5_av", "hidden_size": 64, "num_hidden_layers": 2}"#.utf8)
        let legacy = try JSONDecoder().decode(VideoDiTConfiguration.self, from: legacyJSON)
        #expect(legacy.snrBoundaryTimestep == nil)
        #expect(legacy.resolvedSNRBoundaryTimestep == 0.875)

        let boundaryRatioJSON = Data(#"{"model_type": "wan_2_2", "hidden_size": 64, "boundary_ratio": 0.9}"#.utf8)
        let fromRatio = try JSONDecoder().decode(VideoDiTConfiguration.self, from: boundaryRatioJSON)
        #expect(fromRatio.snrBoundaryTimestep == 0.9)
        #expect(fromRatio.resolvedSNRBoundaryTimestep == 0.9)

        let explicitJSON = Data(#"{"model_type": "wan_2_2", "snr_boundary_timestep": 0.8, "boundary_ratio": 0.9}"#.utf8)
        let explicit = try JSONDecoder().decode(VideoDiTConfiguration.self, from: explicitJSON)
        #expect(explicit.snrBoundaryTimestep == 0.8)

        let roundTripped = try JSONDecoder().decode(VideoDiTConfiguration.self, from: try JSONEncoder().encode(explicit))
        #expect(roundTripped.snrBoundaryTimestep == 0.8)

        let fromData = try Wan22DualExpertDiTModel(configurationData: explicitJSON)
        #expect(fromData.snrConfig.snrBoundaryTimestep == 0.8)

        let wanRunner = try PhasedVideoRunnerActor(identifier: "Wan-Video/Wan2.2-A14B")
        let plan = try #require(try wanRunner.planWan22SNRSchedule(steps: 10))
        #expect(plan.highNoiseStepCount == 5)
        #expect(plan.lowNoiseStepCount == 5)
        #expect(plan.switchStepIndex == 5)
        #expect(plan.decisions.count == 10)

        let ltxRunner = try PhasedVideoRunnerActor(identifier: "Lightricks/LTX-2.5-22B-Distilled")
        #expect(try ltxRunner.planWan22SNRSchedule(steps: 10) == nil)
    }

    @Test("Flow-matching timestep schedule stays finite in 0...1 for tiny shifts and rejects Int.max numSteps")
    func flowTimestepStabilityAndStepBound() throws {
        let tiny = try Wan22SNRRouterCore.shiftedFlowTimesteps(numSteps: 8, shift: 1e-20)
        #expect(tiny.count == 8)
        #expect(tiny.allSatisfy { $0.isFinite && $0 >= 0.0 && $0 <= 1.0 })
        #expect(tiny[0] == 1.0)
        #expect(throws: BasaltError.self) {
            _ = try Wan22SNRRouterCore.shiftedFlowTimesteps(numSteps: Int.max, shift: 5.0)
        }
    }

    private static func maxAbsDiff(_ a: MLXArray, _ b: MLXArray) -> Float {
        let diff = MLX.abs(a.asType(.float32) - b.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }
}
