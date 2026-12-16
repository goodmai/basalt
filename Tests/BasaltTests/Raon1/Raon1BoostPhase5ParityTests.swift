@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Raon-1 Phase 5: Default Flash MLA Prefill, Vec4 dk=128 RDA Prefill, and 512-Token Chunked Prefill (#228)", .serialized)
struct Raon1BoostPhase5ParityTests {
    @Test("Raon1MLA defaults to Flash SDPA prefill (useFusedPrefillKernel == false) and matches custom prefill kernel (#228)",
          arguments: [TinyModel.Family.raon1Nano, .raon1Mini])
    func defaultMLAPrefillMatchesFusedKernel(family: TinyModel.Family) throws {
        let defaultModel = try TinyModel.make(family)
        let kernelModel = try TinyModel.make(family)
        for (_, mod) in (defaultModel as Module).leafModules().flattened() {
            if let mla = mod as? Raon1MLA {
                #expect(!mla.useFusedPrefillKernel)
            }
        }
        for (_, mod) in (kernelModel as Module).leafModules().flattened() {
            if let mla = mod as? Raon1MLA {
                mla.useFusedPrefillKernel = true
            }
        }
        let prompt: [Int32] = (0 ..< 24).map { Int32(($0 * 13 + 5) % 256) }
        let (dLogits, dTokens) = try Raon1ParitySupport.runGreedyTrace(defaultModel, prompt: prompt, decodeSteps: 6)
        let (kLogits, kTokens) = try Raon1ParitySupport.runGreedyTrace(kernelModel, prompt: prompt, decodeSteps: 6)
        #expect(dTokens == kTokens)
        for (dl, kl) in zip(dLogits, kLogits) {
            #expect(Raon1ParitySupport.maxAbsDiff(dl, kl) < 2e-3)
        }
    }

    @Test("Raon1RDAChunkPrefillKernel routes dk=128 prefill through vec4 kernel and both vec4 and opt-in WY match reference (#228)")
    func rdaDk128PrefillVec4AndWYParity() {
        guard Device.defaultDevice() == .gpu else { return }
        let (b, steps, hk, hv, dk, dv) = (1, 37, 2, 2, 128, 32)
        let (q, k, v, logG, beta, initState) = withRandomState(MLXRandom.RandomState(seed: 15_101)) {
            (
                MLXRandom.normal([b, steps, hk, dk], dtype: .bfloat16) * 0.2,
                MLXRandom.normal([b, steps, hk, dk], dtype: .bfloat16) * 0.2,
                MLXRandom.normal([b, steps, hv, dv], dtype: .bfloat16) * 0.2,
                -Float(5.0) * sigmoid(MLXRandom.normal([b, steps, hv, dk], dtype: .float32)),
                sigmoid(MLXRandom.normal([b, steps, hv], dtype: .float32)),
                MLXRandom.normal([b, hv, dv, dk], dtype: .float32) * 0.1
            )
        }
        let inputs = Raon1RDAInputs(q: q, k: k, v: v, g: exp(logG), beta: beta, logG: logG)
        if !Raon1RDAChunkPrefillKernel.isWYEnabled {
            #expect(!Raon1RDAChunkPrefillKernel.canUseWY(inputs, mask: nil))
        }
        let (vec4Y, vec4S) = Raon1RDAKernel.run(inputs, state: initState)
        let (wyY, wyS) = Raon1RDAChunkPrefillKernel.runWY(inputs, state: initState)
        let (refY, refS) = Raon1RDAKernel.recurrentStepReference(inputs, state: initState)
        eval(vec4Y, vec4S, wyY, wyS, refY, refS)
        #expect(Raon1ParitySupport.maxAbsDiff(vec4Y, refY) < 3e-2)
        #expect(Raon1ParitySupport.maxAbsDiff(vec4S, refS) < 3e-2)
        #expect(Raon1ParitySupport.maxAbsDiff(wyY, refY) < 3e-2)
        #expect(Raon1ParitySupport.maxAbsDiff(wyS, refS) < 3e-2)
    }

    @Test("Raon1MiniModel prepareChunked matches 16-token chunking and single-chunk 512-token cap (#228)")
    func raon1MiniPrepareChunkedPrefillParity() throws {
        let modelA = try #require(try TinyModel.make(.raon1Mini) as? Raon1MiniModel)
        let modelB = try #require(try TinyModel.make(.raon1Mini) as? Raon1MiniModel)
        let tokens = MLXArray((0 ..< 48).map { Int32(($0 * 17 + 3) % 256) })
        let lmInput = LMInput(text: LMInput.Text(tokens: tokens))
        let cacheDefault = try modelA.newCache(parameters: nil)
        let cacheSmallStep = try modelB.newCache(parameters: nil)
        let resDefault = try modelA.prepare(lmInput, cache: cacheDefault)
        let resSmallStep = try modelB.prepare(
            lmInput,
            cache: cacheSmallStep,
            prefill: PrefillParameters(stepSize: 16)
        )
        let nextDefault: MLXArray
        switch resDefault {
        case .logits(let out):
            nextDefault = out.logits
        case .tokens(let rem):
            nextDefault = modelA(rem.tokens[.newAxis], cache: cacheDefault)[0..., (-1)..., 0...]
        }
        let nextSmallStep: MLXArray
        switch resSmallStep {
        case .logits(let out):
            nextSmallStep = out.logits
        case .tokens(let rem):
            nextSmallStep = modelB(rem.tokens[.newAxis], cache: cacheSmallStep)[0..., (-1)..., 0...]
        }
        eval(nextDefault, nextSmallStep)
        #expect(nextDefault.argMax(axis: -1).item(Int32.self) == nextSmallStep.argMax(axis: -1).item(Int32.self))
        #expect(Raon1ParitySupport.maxAbsDiff(nextDefault, nextSmallStep) < 2e-3)
    }
}
