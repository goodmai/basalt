import BasaltCore
@testable import BasaltInference
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing

private final class TriADUnsupportedQuantizedStub: Linear, Quantized {
    var groupSize: Int { 32 }
    var bits: Int { 4 }
    var mode: QuantizationMode { .affine }
}

@Suite("Frontier 2027 M8 TriAD Core Tests")
struct Frontier2027M8TriADCoreTests {
    @Test("Attention mask matrix matches AR, block-diffusion, and full-diffusion definitions with true diagonal")
    func attentionMaskExactMatchAndDiagonal() throws {
        let ar = try TriADModeSchedulerCore.attentionMaskMatrix(mode: .autoregressive, sequenceLength: 6, blockSize: 2)
        let block = try TriADModeSchedulerCore.attentionMaskMatrix(mode: .blockDiffusion, sequenceLength: 6, blockSize: 2)
        let full = try TriADModeSchedulerCore.attentionMaskMatrix(mode: .fullDiffusion, sequenceLength: 6, blockSize: 2)
        for row in 0 ..< 6 {
            #expect(ar[row][row])
            #expect(block[row][row])
            #expect(full[row][row])
            for col in 0 ..< 6 {
                #expect(ar[row][col] == (col <= row))
                #expect(block[row][col] == ((col / 2) <= (row / 2)))
                #expect(full[row][col] == true)
            }
        }
        #expect(try TriADModeSchedulerCore.attentionMaskMatrix(mode: .autoregressive, sequenceLength: 0, blockSize: 2).isEmpty)
        #expect(throws: TriADError.invalidSequenceLength(-1)) {
            try TriADModeSchedulerCore.attentionMaskMatrix(mode: .fullDiffusion, sequenceLength: -1, blockSize: 2)
        }
        #expect(throws: TriADError.self) {
            try TriADModeSchedulerCore.attentionMaskMatrix(mode: .blockDiffusion, sequenceLength: 4, blockSize: 0)
        }
    }

    @Test("Scheduler enforces dwell, hysteresis, epoch bump, and cache realignment on mode switches")
    func schedulerHysteresisDwellAndEpochRealign() throws {
        let cfg = TriADSchedulerConfig(
            initialMode: .autoregressive,
            blockSize: 4,
            confidenceBand: 0.55 ... 0.85,
            entropyBand: 0.25 ... 0.65,
            minDwellSteps: 2,
            hysteresisCount: 2
        )
        var state = TriADSchedulerState(initialMode: cfg.initialMode)
        let d0 = try TriADModeSchedulerCore.step(
            state: state,
            observation: TriADStepObservation(stepIndex: 0, meanConfidence: 0.72, normalizedEntropy: 0.40, remainingTokens: 8),
            config: cfg
        )
        state = d0.state
        #expect(d0.decision.selectedMode == .autoregressive)
        #expect(d0.decision.candidateMode == .blockDiffusion)
        #expect(!d0.decision.switched && !d0.decision.requiresCacheRealign)
        #expect(d0.decision.epoch == 0 && d0.decision.reason == "dwell_hold")

        let d1 = try TriADModeSchedulerCore.step(
            state: state,
            observation: TriADStepObservation(stepIndex: 1, meanConfidence: 0.74, normalizedEntropy: 0.35, remainingTokens: 7),
            config: cfg
        )
        state = d1.state
        #expect(d1.decision.selectedMode == .blockDiffusion)
        #expect(d1.decision.switched && d1.decision.requiresCacheRealign)
        #expect(d1.decision.epoch == 1 && d1.decision.effectiveBlockSize == 4)

        let d2 = try TriADModeSchedulerCore.step(
            state: state,
            observation: TriADStepObservation(stepIndex: 2, meanConfidence: 0.92, normalizedEntropy: 0.12, remainingTokens: 6),
            config: cfg
        )
        state = d2.state
        #expect(d2.decision.selectedMode == .blockDiffusion)
        #expect(d2.decision.candidateMode == .fullDiffusion)
        #expect(!d2.decision.switched && d2.decision.epoch == 1)

        let d3 = try TriADModeSchedulerCore.step(
            state: state,
            observation: TriADStepObservation(stepIndex: 3, meanConfidence: 0.95, normalizedEntropy: 0.10, remainingTokens: 6),
            config: cfg
        )
        #expect(d3.decision.selectedMode == .fullDiffusion)
        #expect(d3.decision.switched && d3.decision.requiresCacheRealign)
        #expect(d3.decision.epoch == 2 && d3.decision.effectiveBlockSize == 6)
    }

    @Test("Scheduler rejects non-monotonic step indices, invalid bands, and out-of-range observations")
    func schedulerValidationRejectsInvalidInputs() {
        let validCfg = TriADSchedulerConfig()
        let badCfg = TriADSchedulerConfig(confidenceBand: 0.8 ... 0.8)
        #expect(throws: TriADError.self) {
            try badCfg.validated()
        }
        #expect(throws: TriADError.invalidRank(0)) {
            try TriADModeSchedulerCore.evaluateSVDSpectrum(singularValues: [1.0], rank: 0)
        }
        #expect(throws: TriADError.self) {
            try TriADModeSchedulerCore.evaluateSVDSpectrum(singularValues: [-0.5], rank: 1)
        }
        let state = TriADSchedulerState(initialMode: .autoregressive)
        let badObs = TriADStepObservation(stepIndex: 0, meanConfidence: .nan, normalizedEntropy: 0.2)
        #expect(throws: TriADError.self) {
            try TriADModeSchedulerCore.step(state: state, observation: badObs, config: validCfg)
        }
        #expect(throws: TriADError.self) {
            let first = try TriADModeSchedulerCore.step(
                state: state,
                observation: TriADStepObservation(stepIndex: 3, meanConfidence: 0.5, normalizedEntropy: 0.5),
                config: validCfg
            )
            _ = try TriADModeSchedulerCore.step(
                state: first.state,
                observation: TriADStepObservation(stepIndex: 3, meanConfidence: 0.5, normalizedEntropy: 0.5),
                config: validCfg
            )
        }
    }

    @Test("evaluateSVDSpectrum handles empty and all-zero spectra cleanly without 0/0 NaN")
    func svdSpectrumZeroAndPartialRank() throws {
        let empty = try TriADModeSchedulerCore.evaluateSVDSpectrum(singularValues: [], rank: 3)
        #expect(empty.isZeroSpectrum && empty.retainedRank == 0)
        #expect(empty.explainedEnergyRatio == 1.0 && empty.relativeFrobeniusError == 0.0)

        let zeros = try TriADModeSchedulerCore.evaluateSVDSpectrum(singularValues: [0.0, 0.0, 0.0], rank: 2)
        #expect(zeros.isZeroSpectrum && zeros.totalEnergy == 0.0)
        #expect(zeros.explainedEnergyRatio.isFinite && zeros.relativeFrobeniusError.isFinite)

        let report = try TriADModeSchedulerCore.evaluateSVDSpectrum(singularValues: [3.0, 4.0], rank: 1)
        #expect(!report.isZeroSpectrum && report.retainedRank == 1)
        #expect(abs(report.totalEnergy - 25.0) < 1e-12)
        #expect(abs(report.explainedEnergyRatio - 0.64) < 1e-12)
        #expect(abs(report.relativeFrobeniusError - 0.6) < 1e-12)
    }
}

@Suite("Frontier 2027 M8 TriAD MLX Tests", .serialized)
struct Frontier2027M8TriADMLXTests {
    @Test("MLX attention mask tensors match TriAD core matrices across all three modes")
    func mlxAttentionMaskMatchesCoreAndLLaDA2() throws {
        for mode in TriADDecodingMode.allCases {
            let expected = try TriADModeSchedulerCore.attentionMaskMatrix(mode: mode, sequenceLength: 6, blockSize: 2)
            let tensor = try TriADUnifiedDecoderMLX.buildAttentionMask(mode: mode, sequenceLength: 6, blockSize: 2)
            eval(tensor)
            #expect(tensor.dtype == .bool && tensor.shape == [6, 6])
            let flat = tensor.asArray(Bool.self)
            for row in 0 ..< 6 {
                for col in 0 ..< 6 {
                    #expect(flat[row * 6 + col] == expected[row][col])
                }
            }
        }
        let llada2Mask = LLaDA2MoEModel.makeBlockDiffusionMask(seqLen: 6, blockSize: 2, dtype: .float32)
        let triadBlock = try TriADUnifiedDecoderMLX.buildAttentionMask(mode: .blockDiffusion, sequenceLength: 6, blockSize: 2)
        eval(llada2Mask, triadBlock)
        let additive = llada2Mask.asArray(Float.self)
        let triadFlat = triadBlock.asArray(Bool.self)
        for idx in triadFlat.indices {
            #expect(triadFlat[idx] == (additive[idx] == 0.0))
        }
    }

    @Test("compressModeDelta handles zero delta, tall/wide matrices, and rejects non-finite deltas")
    func compressModeDeltaZeroAndOriented() throws {
        let zero = MLXArray.zeros([8, 12], dtype: .float32)
        let zeroFactors = try TriADUnifiedDecoderMLX.compressModeDelta(zero, rank: 3)
        let zeroRecon = zeroFactors.reconstructedDelta()
        eval(zeroRecon)
        #expect(zeroFactors.quality.isZeroSpectrum && zeroFactors.quality.retainedRank == 0)
        #expect(zeroFactors.leftFactor.shape == [8, 3] && zeroFactors.rightFactor.shape == [3, 12])
        #expect(abs(zeroRecon).max().item(Float.self) == 0.0)

        let tall = MLXRandom.normal([16, 8], dtype: .float32, key: MLXRandom.key(901))
        let tallFactors = try TriADUnifiedDecoderMLX.compressModeDelta(tall, rank: 8, seed: 7)
        let tallRecon = tallFactors.reconstructedDelta()
        eval(tall, tallRecon)
        #expect(abs(tall - tallRecon).max().item(Float.self) < 1e-4)
        #expect(tallFactors.quality.relativeFrobeniusError < 1e-5)

        let wide = MLXRandom.normal([6, 14], dtype: .float32, key: MLXRandom.key(902))
        let wideFactors = try TriADUnifiedDecoderMLX.compressModeDelta(wide, rank: 6, seed: 9)
        let wideRecon = wideFactors.reconstructedDelta()
        eval(wide, wideRecon)
        #expect(abs(wide - wideRecon).max().item(Float.self) < 1e-4)

        let bad = MLXArray([Float.nan, 0, 0, 1], [2, 2])
        #expect(throws: TriADError.self) {
            _ = try TriADUnifiedDecoderMLX.compressModeDelta(bad, rank: 1)
        }
    }
}

extension Frontier2027M8TriADMLXTests {
    @Test("DJ-1 matrix checks non-mutating applyLowRankDelta across dense, biased quantized, NF4, and Raon1 layers")
    func dj1ApplyLowRankDeltaMatrix() throws {
        let wBase = MLXRandom.normal([16, 64], dtype: .float32, key: MLXRandom.key(910)) * 0.2
        let bBase = MLXRandom.normal([16], dtype: .float32, key: MLXRandom.key(911)) * 0.1
        let xBase = MLXRandom.normal([2, 64], dtype: .float32, key: MLXRandom.key(912)) * 0.5
        let delta = MLXRandom.normal([16, 64], dtype: .float32, key: MLXRandom.key(913)) * 0.05
        let factors = try TriADUnifiedDecoderMLX.compressModeDelta(delta, rank: 4, seed: 13)
        let nvPack = QuantAlignedQuantizer.repackNVFP4(wBase.asType(.bfloat16), dtype: .bfloat16, directGlobalScale: false)
        let rgsPack = QuantAlignedQuantizer.repackNVFP4(wBase.asType(.bfloat16), dtype: .bfloat16, directGlobalScale: true)
        let cases: [(name: String, layer: Linear, dtype: DType, tol: Float)] = [
            ("dense-fp32", Linear(weight: wBase, bias: bBase), .float32, 1e-4),
            ("dense-bf16", Linear(weight: wBase.asType(.bfloat16), bias: bBase.asType(.bfloat16)), .bfloat16, 3e-2),
            ("affine-f16", QuantizedLinear(weight: wBase.asType(.float16), bias: bBase.asType(.float16), groupSize: 64, bits: 4, mode: .affine), .float16, 0.35),
            ("affine-bf16", QuantizedLinear(weight: wBase.asType(.bfloat16), bias: bBase.asType(.bfloat16), groupSize: 64, bits: 4, mode: .affine), .bfloat16, 0.45),
            ("mxfp4", QuantizedLinear(weight: wBase.asType(.bfloat16), bias: bBase.asType(.bfloat16), groupSize: 32, bits: 4, mode: .mxfp4), .bfloat16, 0.45),
            ("mxfp8", QuantizedLinear(weight: wBase.asType(.bfloat16), bias: bBase.asType(.bfloat16), groupSize: 32, bits: 8, mode: .mxfp8), .bfloat16, 0.12),
            ("nvfp4", QuantizedLinear(weight: nvPack.wq, bias: bBase.asType(.bfloat16), scales: nvPack.scales, biases: nil, groupSize: 16, bits: 4, mode: .nvfp4, globalScale: nvPack.globalScale), .bfloat16, 0.45),
            ("nf4", NF4Linear(dense: wBase, bias: bBase, groupSize: 32), .float32, 0.45),
            ("raon1", Raon1GlobalScaledLinear(weight: rgsPack.wq, scales: rgsPack.scales, globalScale: rgsPack.globalScale, bias: bBase.asType(.bfloat16)), .bfloat16, 0.45)
        ]
        for entry in cases {
            try assertApplyDeltaCase(name: entry.name, layer: entry.layer, factors: factors, x: xBase.asType(entry.dtype), tol: entry.tol)
        }
        let stub = TriADUnsupportedQuantizedStub(weight: MLXArray.zeros([8, 8], dtype: .uint32))
        let tinyFactors = try TriADUnifiedDecoderMLX.compressModeDelta(MLXArray.zeros([8, 8], dtype: .float32), rank: 2)
        #expect(throws: TriADError.self) {
            _ = try TriADUnifiedDecoderMLX.applyLowRankDelta(to: stub, factors: tinyFactors)
        }
    }

    @Test("TinyModel parity holds for qwen3Small, llada, and llada2Moe across AR, block-diffusion, and full-diffusion")
    func tinyModelParityAcrossAllFamilies() throws {
        try assertFamilyParity(.qwen3Small, maskTokenId: 255)
        let llada = try TinyModel.make(.llada) as? LLaDAModel
        let lladaMask = try #require(llada?.maskTokenId)
        try assertFamilyParity(.llada, maskTokenId: lladaMask)
        let llada2 = try TinyModel.make(.llada2Moe) as? LLaDA2MoEModel
        let llada2Mask = try #require(llada2?.maskTokenId)
        try assertFamilyParity(.llada2Moe, maskTokenId: llada2Mask)
    }

    @Test("runScheduledDecode transitions modes, bumps epochs, and flags cache realignment across real tiny model")
    func scheduledDecodeTransitionsEndToEnd() throws {
        let model = try #require(try TinyModel.make(.llada) as? LLaDAModel)
        model.train(false)
        let blockCfg = BlockDiffusionConfig(blockSize: 2, confidenceThreshold: 0.9, maskTokenId: model.maskTokenId)
        let schedCfg = TriADSchedulerConfig(
            initialMode: .autoregressive,
            blockSize: 2,
            confidenceBand: 0.5 ... 0.85,
            entropyBand: 0.25 ... 0.65,
            minDwellSteps: 1,
            hysteresisCount: 1
        )
        let obs = [
            TriADStepObservation(stepIndex: 0, meanConfidence: 0.2, normalizedEntropy: 0.8, remainingTokens: 6),
            TriADStepObservation(stepIndex: 1, meanConfidence: 0.7, normalizedEntropy: 0.4, remainingTokens: 5),
            TriADStepObservation(stepIndex: 2, meanConfidence: 0.95, normalizedEntropy: 0.1, remainingTokens: 3)
        ]
        let request = TriADDecodeRequest(promptTokens: [1, 2, 3], maxNewTokens: 6, blockConfig: blockCfg)
        let result = try TriADUnifiedDecoderMLX.runScheduledDecode(
            model: model,
            initialState: TriADSchedulerState(initialMode: .autoregressive),
            observations: obs,
            request: request,
            config: schedCfg
        )
        #expect(result.decisions.map(\.selectedMode) == [.autoregressive, .blockDiffusion, .fullDiffusion])
        #expect(result.decisions.map(\.requiresCacheRealign) == [false, true, true])
        #expect(result.decisions.map(\.epoch) == [0, 1, 2])
        #expect(result.outputs.map(\.cacheRealigned) == [false, true, true])
        #expect(result.outputs.reduce(0) { $0 + $1.generatedTokens.count } == 6)
    }
}

extension Frontier2027M8TriADMLXTests {
    private func assertApplyDeltaCase(
        name: String,
        layer: Linear,
        factors: TriADSVDDeltaFactors,
        x: MLXArray,
        tol: Float
    ) throws {
        let scale: Float = 2.0
        let beforeOut = PALNGSupport.snapshot(layer(x))
        let expectedDelta = matmul(x.asType(.float32), factors.reconstructedDelta().T) * MLXArray(scale)
        let fused = try TriADUnifiedDecoderMLX.applyLowRankDelta(to: layer, factors: factors, scale: scale)
        let afterOriginal = PALNGSupport.snapshot(layer(x))
        let fusedOut = fused(x)
        eval(beforeOut, afterOriginal, fusedOut, expectedDelta)
        #expect(fusedOut.dtype == beforeOut.dtype, "dtype drift on \(name)")
        #expect(abs(beforeOut.asType(.float32) - afterOriginal.asType(.float32)).max().item(Float.self) == 0.0, "input mutated on \(name)")
        let expected = beforeOut.asType(.float32) + expectedDelta
        #expect(abs(fusedOut.asType(.float32) - expected).max().item(Float.self) < tol, "output mismatch on \(name)")
        assertLayerMetadataPreserved(name: name, original: layer, fused: fused)
    }

    private func assertLayerMetadataPreserved(name: String, original: Linear, fused: Linear) {
        if original is any Quantized {
            #expect(fused.trainableParameters().flattened().isEmpty, "fused \(name) must stay frozen")
        }
        #expect((fused.bias != nil) == (original.bias != nil), "bias presence mismatch on \(name)")
        if let origBias = original.bias, let fusedBias = fused.bias {
            eval(origBias, fusedBias)
            #expect(abs(origBias.asType(.float32) - fusedBias.asType(.float32)).max().item(Float.self) == 0.0, "bias changed on \(name)")
        }
        guard let origQL = original as? QuantizedLinear, let fusedQL = fused as? QuantizedLinear else { return }
        #expect(fusedQL.mode == origQL.mode && fusedQL.bits == origQL.bits && fusedQL.groupSize == origQL.groupSize)
        #expect(fusedQL.scales.dtype == origQL.scales.dtype, "scales dtype drift on \(name)")
        #expect(fusedQL.biases?.dtype == origQL.biases?.dtype, "biases dtype drift on \(name)")
        #expect((fusedQL.globalScale != nil) == (origQL.globalScale != nil), "globalScale mismatch on \(name)")
    }

    private func assertFamilyParity(_ family: TinyModel.Family, maskTokenId: Int) throws {
        let model = try TinyModel.make(family)
        model.train(false)
        let prompt = [1, 2, 3, 4]
        let maxNew = 4
        let blockCfg = BlockDiffusionConfig(blockSize: 2, confidenceThreshold: 0.9, maskTokenId: maskTokenId)
        let req = TriADDecodeRequest(promptTokens: prompt, maxNewTokens: maxNew, blockConfig: blockCfg)

        let arOut = try TriADUnifiedDecoderMLX.decodeStep(model: model, mode: .autoregressive, request: req)
        let refAR = try referenceAutoregressive(model: model, prompt: prompt, maxNew: maxNew)
        #expect(arOut.generatedTokens == refAR.tokens)
        let arLogits = try #require(arOut.lastLogits)
        eval(arLogits, refAR.lastLogits)
        #expect(abs(arLogits.asType(.float32) - refAR.lastLogits.asType(.float32)).max().item(Float.self) < 1e-5)

        let adapter = try LanguageModelBlockAdapter(model)
        let fastReq = FastDLLMRequest(promptTokens: prompt, maxNewTokens: maxNew)
        let bdOut = try TriADUnifiedDecoderMLX.decodeStep(model: model, mode: .blockDiffusion, request: req)
        let refBD = FastDLLMRunner.generate(model: adapter, request: fastReq, config: blockCfg)
        #expect(bdOut.generatedTokens == refBD.generatedTokens)

        let fdOut = try TriADUnifiedDecoderMLX.decodeStep(model: model, mode: .fullDiffusion, request: req)
        let fdCfg = TriADUnifiedDecoderMLX.fullDiffusionConfig(from: blockCfg, spanLength: maxNew)
        let refFD = FastDLLMRunner.generate(model: adapter, request: fastReq, config: fdCfg)
        #expect(fdOut.generatedTokens == refFD.generatedTokens)
    }

    private func referenceAutoregressive(
        model: any LanguageModel,
        prompt: [Int],
        maxNew: Int
    ) throws -> (tokens: [Int], lastLogits: MLXArray) {
        let caches = try model.newCache(parameters: nil)
        var current = MLXArray(prompt.map(Int32.init))[.newAxis, 0...]
        var state: LMOutput.State?
        var tokens: [Int] = []
        var lastLogits = MLXArray.zeros([1, 1, 1], dtype: .float32)
        for _ in 0 ..< maxNew {
            let out = model(LMInput.Text(tokens: current), cache: caches, state: state)
            state = out.state
            let len = out.logits.dim(1)
            lastLogits = out.logits[0..., (len - 1) ..< len, 0...]
            let next = Int(MLX.argMax(lastLogits[0, 0].asType(.float32), axis: -1).item(Int32.self))
            tokens.append(next)
            current = MLXArray([Int32(next)])[.newAxis, 0...]
        }
        return (tokens, lastLogits)
    }

    @Test("TriAD validates token budgets and IDs across modes and computes full Frobenius energy for randomized SVD")
    func triadBoundsAndRandomizedEnergy() throws {
        let model = try TinyModel.make(.qwen3Small)
        model.train(false)
        let badMaskCfg = BlockDiffusionConfig(blockSize: 2, confidenceThreshold: 0.9, maskTokenId: Int.max)
        for mode: TriADDecodingMode in [.autoregressive, .blockDiffusion, .fullDiffusion] {
            let hugeReq = TriADDecodeRequest(promptTokens: [1, 2], maxNewTokens: Int.max, blockConfig: BlockDiffusionConfig(blockSize: 2, maskTokenId: 0))
            #expect(throws: TriADError.self) { _ = try TriADUnifiedDecoderMLX.decodeStep(model: model, mode: mode, request: hugeReq) }
            let oobPrompt = TriADDecodeRequest(promptTokens: [1, 9999], maxNewTokens: 2, blockConfig: BlockDiffusionConfig(blockSize: 2, maskTokenId: 0))
            #expect(throws: TriADError.self) { _ = try TriADUnifiedDecoderMLX.decodeStep(model: model, mode: mode, request: oobPrompt) }
            if mode != .autoregressive {
                let badMaskReq = TriADDecodeRequest(promptTokens: [1, 2], maxNewTokens: 2, blockConfig: badMaskCfg)
                #expect(throws: TriADError.self) { _ = try TriADUnifiedDecoderMLX.decodeStep(model: model, mode: mode, request: badMaskReq) }
            }
        }
        let eye = MLXArray.eye(128, dtype: .float32)
        let factors = try TriADUnifiedDecoderMLX.compressModeDelta(eye, rank: 1, seed: 7)
        #expect(abs(factors.quality.totalEnergy - 128.0) < 1e-3)
        #expect(factors.quality.explainedEnergyRatio < 0.05)
        #expect(factors.quality.relativeFrobeniusError > 0.95)
        let maxBlockCfg = BlockDiffusionConfig(blockSize: Int.max, maskTokenId: 0, dualCacheEnabled: false)
        let maxBlockOut = try TriADUnifiedDecoderMLX.decodeStep(model: model, mode: .blockDiffusion, request: TriADDecodeRequest(promptTokens: [1], maxNewTokens: 1, blockConfig: maxBlockCfg))
        #expect(maxBlockOut.generatedTokens.count == 1)
        var negSuffixCfg = BlockDiffusionConfig(blockSize: 1, maskTokenId: 0, dualCacheEnabled: true)
        negSuffixCfg.maxSuffixLength = -1
        #expect(throws: TriADError.self) {
            _ = try TriADUnifiedDecoderMLX.decodeStep(model: model, mode: .blockDiffusion, request: TriADDecodeRequest(promptTokens: [1], maxNewTokens: 1, blockConfig: negSuffixCfg))
        }
        var maxSuffixCfg = BlockDiffusionConfig(blockSize: 1, maskTokenId: 0, dualCacheEnabled: true)
        maxSuffixCfg.maxSuffixLength = Int.max
        let maxSuffixOut = try TriADUnifiedDecoderMLX.decodeStep(model: model, mode: .blockDiffusion, request: TriADDecodeRequest(promptTokens: [1], maxNewTokens: 1, blockConfig: maxSuffixCfg))
        #expect(maxSuffixOut.generatedTokens.count == 1)
        var maxStepsCfg = BlockDiffusionConfig(blockSize: Int.max, maxStepsPerBlock: Int.max, maskTokenId: 0, dualCacheEnabled: true)
        maxStepsCfg.maxSuffixLength = Int.max
        let boundedBD = TriADUnifiedDecoderMLX.boundedDiffusionConfig(from: maxStepsCfg, maxNewTokens: 4)
        #expect(boundedBD.blockSize == 4 && boundedBD.maxStepsPerBlock == 4 && boundedBD.maxSuffixLength == nil)
        let boundedFD = TriADUnifiedDecoderMLX.fullDiffusionConfig(from: maxStepsCfg, spanLength: 4)
        #expect(boundedFD.blockSize == 4 && boundedFD.maxStepsPerBlock == 4 && boundedFD.maxSuffixLength == nil)
        var remaskCfg = BlockDiffusionConfig(blockSize: Int.max, maxStepsPerBlock: Int.max, maskTokenId: 0, remaskThreshold: 0.5, dualCacheEnabled: true)
        remaskCfg.maxSuffixLength = Int.max
        let boundedRemask = TriADUnifiedDecoderMLX.fullDiffusionConfig(from: remaskCfg, spanLength: 4)
        #expect(boundedRemask.maxStepsPerBlock == TriADUnifiedDecoderMLX.maxStepsPerBlockCap && boundedRemask.maxSuffixLength == nil)
        let rwkv = try TinyModel.make(.rwkv7)
        rwkv.train(false)
        let rwkvBad = TriADDecodeRequest(promptTokens: [1, 10_000], maxNewTokens: 1, blockConfig: BlockDiffusionConfig(blockSize: 2, maskTokenId: 0))
        #expect(throws: TriADError.self) { _ = try TriADUnifiedDecoderMLX.decodeStep(model: rwkv, mode: .autoregressive, request: rwkvBad) }
        let schedCfg = TriADSchedulerConfig(initialMode: .autoregressive, blockSize: 2, minDwellSteps: 2, hysteresisCount: 2)
        let arOnlyObs = [TriADStepObservation(stepIndex: 0, meanConfidence: 0.1, normalizedEntropy: 0.9, maskedFraction: 1.0, remainingTokens: 2)]
        let arOnlyReq = TriADDecodeRequest(promptTokens: [1, 2], maxNewTokens: 1, blockConfig: BlockDiffusionConfig(blockSize: 2, maskTokenId: 126_336))
        let arSched = try TriADUnifiedDecoderMLX.runScheduledDecode(model: model, initialState: TriADSchedulerState(initialMode: .autoregressive), observations: arOnlyObs, request: arOnlyReq, config: schedCfg)
        #expect(arSched.outputs.count == 1 && arSched.outputs[0].mode == .autoregressive)
        let diffObs = [TriADStepObservation(stepIndex: 0, meanConfidence: 0.7, normalizedEntropy: 0.4, maskedFraction: 1.0, remainingTokens: 2)]
        #expect(throws: TriADError.self) {
            _ = try TriADUnifiedDecoderMLX.runScheduledDecode(model: model, initialState: TriADSchedulerState(initialMode: .blockDiffusion), observations: diffObs, request: arOnlyReq, config: schedCfg)
        }
    }
}
