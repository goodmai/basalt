@testable import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

@Suite("Raon-1 Boost Kernel & Fusion Parity (#1112, #228)", .serialized)
struct Raon1BoostParityTests {
    private static func referenceMLA(
        qAbs: MLXArray,
        qExtra: MLXArray,
        latent: MLXArray,
        extra: MLXArray,
        scale: Float
    ) -> MLXArray {
        let pe = matmul(qExtra.asType(.float32) * scale, extra.asType(.float32).swappedAxes(-1, -2))
        let lScores = matmul(qAbs.asType(.float32) * scale, latent.asType(.float32).swappedAxes(-1, -2))
        let probs = softmax(lScores + pe, axis: -1, precise: true)
        return matmul(probs, latent.asType(.float32)).asType(qAbs.dtype)
    }

    @Test("Raon1MLAKernel matches stock absorbed-MLA attention on tiny, real single-pass, and real split-K shapes (#228)",
          arguments: [(1, 4, 16, 8, 7), (1, 40, 512, 64, 1), (1, 40, 512, 64, 64), (1, 40, 512, 64, 600)])
    func fusedMLADecodeParity(batch: Int, heads: Int, dk: Int, dr: Int, kvLen: Int) throws {
        guard Device.defaultDevice() == .gpu else { return }
        let qAbs = MLXRandom.normal([batch, heads, 1, dk], dtype: .bfloat16) * 0.25
        let qExtra = MLXRandom.normal([batch, heads, 1, dr], dtype: .bfloat16) * 0.25
        let latent = MLXRandom.normal([batch, 1, kvLen, dk], dtype: .bfloat16) * 0.25
        let extra = MLXRandom.normal([batch, 1, kvLen, dr], dtype: .bfloat16) * 0.25
        let scale = pow(Float(dk + dr), -0.5)

        let actual = Raon1MLAKernel.run(qAbs: qAbs, qExtra: qExtra, latent: latent, extra: extra, scale: scale)
        let expected = Self.referenceMLA(qAbs: qAbs, qExtra: qExtra, latent: latent, extra: extra, scale: scale)
        eval(actual, expected)
        #expect(actual.shape == [batch, heads, 1, dk])
        #expect(Raon1ParitySupport.maxAbsDiff(actual, expected) < 2e-2)

        let fpActual = Raon1MLAKernel.run(
            qAbs: qAbs.asType(.float32),
            qExtra: qExtra.asType(.float32),
            latent: latent.asType(.float32),
            extra: extra.asType(.float32),
            scale: scale
        )
        let fpExpected = Self.referenceMLA(
            qAbs: qAbs.asType(.float32),
            qExtra: qExtra.asType(.float32),
            latent: latent.asType(.float32),
            extra: extra.asType(.float32),
            scale: scale
        )
        eval(fpActual, fpExpected)
        #expect(Raon1ParitySupport.maxAbsDiff(fpActual, fpExpected) < 1e-4)
    }

    @Test("Raon1MLA end-to-end greedy decode with fused kernel matches stock decode on nano and mini (#228)",
          arguments: [TinyModel.Family.raon1Nano, .raon1Mini])
    func endToEndFusedMLADecodeParity(family: TinyModel.Family) throws {
        let fusedModel = try TinyModel.make(family)
        let stockModel = try TinyModel.make(family)
        for (_, mod) in stockModel.leafModules().flattened() {
            if let mla = mod as? Raon1MLA {
                mla.useFusedDecodeKernel = false
            }
        }
        let prompt = [1, 7, 42, 13, 99, 5]
        let fusedTokens = try LookupFixture.baseline(fusedModel, prompt: prompt, maxTokens: 16)
        let stockTokens = try LookupFixture.baseline(stockModel, prompt: prompt, maxTokens: 16)
        expectTokenSequence(fusedTokens, stockTokens)

        let fusedCaches = try fusedModel.newCache(parameters: nil)
        let stockCaches = try stockModel.newCache(parameters: nil)
        let fusedPrefill = fusedModel(MLXArray(prompt.map(Int32.init)).reshaped(1, -1), cache: fusedCaches)
        let stockPrefill = stockModel(MLXArray(prompt.map(Int32.init)).reshaped(1, -1), cache: stockCaches)
        eval(fusedPrefill, stockPrefill)
        let stepToken = MLXArray([Int32(4)]).reshaped(1, 1)
        let fusedStep = fusedModel(stepToken, cache: fusedCaches)
        let stockStep = stockModel(stepToken, cache: stockCaches)
        eval(fusedStep, stockStep)
        #expect(Raon1ParitySupport.maxAbsDiff(fusedStep, stockStep) < 1e-4)
    }

    @Test("Compiled Raon1SiTU matches CPU double-precision formula with and without upBeta")
    func compiledSiTUParity() {
        let up = MLXArray([-2.0, -0.5, 0.0, 0.75, 3.5] as [Float]).reshaped(1, 5)
        let gate = MLXArray([-1.5, -0.25, 0.25, 1.0, 2.5] as [Float]).reshaped(1, 5)
        for upBeta in [Optional(Float(25.0)), nil] {
            let situ = Raon1SiTU(gateBeta: 4.0, upBeta: upBeta)
            let actual = situ(up: up, gate: gate).asArray(Float.self)
            let ups: [Float] = [-2.0, -0.5, 0.0, 0.75, 3.5]
            let gates: [Float] = [-1.5, -0.25, 0.25, 1.0, 2.5]
            for i in 0 ..< 5 {
                let g = Double(gates[i])
                let u = Double(ups[i])
                let gateAct = 4.0 * Foundation.tanh(g / 4.0) / (1.0 + Foundation.exp(-g))
                let upAct = upBeta.map { Double($0) * Foundation.tanh(u / Double($0)) } ?? u
                #expect(abs(Double(actual[i]) - gateAct * upAct) < 1e-5)
            }
        }
    }

    @Test("Raon1ShortConv single-step decode fast path matches multi-step conv1d and Raon1HelmertMHC invalidates cached phiT")
    func shortConvAndMHCInvalidationParity() throws {
        let conv = Raon1ShortConv(channels: 16, kernelSize: 4)
        conv.update(parameters: ModuleParameters.unflattened(["weight": MLXRandom.normal([16, 4, 1]) * 0.25]))
        let hist = MLXRandom.normal([1, 3, 16], dtype: .float32)
        let step = MLXRandom.normal([1, 1, 16], dtype: .float32)
        let (fastOut, fastNext) = conv(step, state: hist)
        let fullSignal = concatenated([hist, step], axis: 1)
        let refOut = silu(MLX.conv1d(fullSignal, conv.weight, groups: 16))
        eval(fastOut, fastNext, refOut)
        #expect(Raon1ParitySupport.maxAbsDiff(fastOut, refOut) < 1e-5)
        #expect(Raon1ParitySupport.maxAbsDiff(fastNext, concatenated([hist[0..., 1..., 0...], step], axis: 1)) < 1e-6)

        let cfg = try Raon1ParitySupport.decode(TinyModel.Family.raon1Nano.config)
        let cols = max(cfg.raonMhcStreams - 1, 1)
        let mhc = Raon1HelmertMHC(cfg)
        let streams = MLXRandom.normal([1, 1, cfg.raonMhcStreams, cfg.hiddenSize], dtype: .float32)
        let before = mhc.pre(streams).hRes
        mhc.update(
            parameters: ModuleParameters.unflattened([
                "res.phi_z": MLXArray.ones([cols * cols, cfg.raonMhcStreams * cfg.hiddenSize]) * 0.5
            ])
        )
        let after = mhc.pre(streams).hRes
        eval(before, after)
        #expect(Raon1ParitySupport.maxAbsDiff(before, after) > 1e-3)
    }

    @Test("Register-cached Raon1RDAKernel matches recurrentStepReference within 1e-4 (#228)")
    func rdaKernelParity() {
        let q = MLXRandom.normal([1, 5, 2, 32], dtype: .float32) * 0.25
        let k = MLXRandom.normal([1, 5, 2, 32], dtype: .float32) * 0.25
        let v = MLXRandom.normal([1, 5, 2, 32], dtype: .float32) * 0.25
        let g = exp(-abs(MLXRandom.normal([1, 5, 2, 32], dtype: .float32)) * 0.1)
        let beta = sigmoid(MLXRandom.normal([1, 5, 2], dtype: .float32))
        let inputs = Raon1RDAInputs(q: q, k: k, v: v, g: g, beta: beta)
        let (actualY, actualS) = Raon1RDAKernel.run(inputs)
        let (refY, refS) = Raon1RDAKernel.recurrentStepReference(inputs)
        eval(actualY, actualS, refY, refS)
        #expect(Raon1ParitySupport.maxAbsDiff(actualY, refY) < 1e-4)
        #expect(Raon1ParitySupport.maxAbsDiff(actualS, refS) < 1e-4)
    }
}
