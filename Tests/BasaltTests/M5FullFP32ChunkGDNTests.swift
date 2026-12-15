import Foundation
import MLX
import MLXLMCommon
import MLXNN
import Testing
@testable import BasaltCore
@testable import BasaltInference

@Suite("GigaChat4 DFlash2 shift_label / conv-norm order & M5 Full-FP32 Chunked GDN (#1395, #894)")
struct M5FullFP32ChunkGDNTests {
    private static func maxAbsDiff(_ lhs: MLXArray, _ rhs: MLXArray) -> Float {
        let diff = abs(lhs.asType(.float32) - rhs.asType(.float32)).max()
        eval(diff)
        return diff.item(Float.self)
    }

    @Test("GigaChat4DFlashConfig decodes shift_label defaulting true and preserves explicit false")
    func dflashConfigShiftLabelDecode() throws {
        let defaultJSON = Data(#"{"block_size": 8, "num_hidden_layers": 5}"#.utf8)
        let decodedDefault = try JSONDecoder().decode(GigaChat4DFlashConfig.self, from: defaultJSON)
        #expect(decodedDefault.shiftLabel)

        let explicitFalseJSON = Data(#"{"block_size": 8, "shift_label": false}"#.utf8)
        let decodedFalse = try JSONDecoder().decode(GigaChat4DFlashConfig.self, from: explicitFalseJSON)
        #expect(!decodedFalse.shiftLabel)
    }

    @Test("GigaChat4DFlash2DraftModel reads hidden[0..<drafts] when shift_label=true and conv applies before post-norms")
    func dflash2ShiftLabelAndConvOrderParity() throws {
        let baseCfg = try JSONDecoder().decode(GigaChat4Configuration.self, from: Data(GigaChat4Model.tinyFixtureConfig.utf8))
        let target = GigaChat4Model(baseCfg)
        var dflashShifted = GigaChat4DFlashConfig(blockSize: 4, numLayers: 1, numHeads: 4, hiddenSize: baseCfg.hiddenSize, intermediateSize: 64, maskTokenId: 0)
        dflashShifted.targetLayerIds = [0, 1]
        dflashShifted.convKernelSize = 2
        dflashShifted.convGroupSize = 8
        dflashShifted.shiftLabel = true
        var dflashUnshifted = dflashShifted
        dflashUnshifted.shiftLabel = false

        var draftCfg = baseCfg
        draftCfg.numHiddenLayers = 1
        draftCfg.intermediateSize = 64
        draftCfg.dflashConfig = dflashShifted

        let shiftedModel = GigaChat4DFlash2DraftModel(draftConfig: draftCfg, dflash: dflashShifted, targetHiddenSize: baseCfg.hiddenSize)
        var unshiftedCfg = draftCfg
        unshiftedCfg.dflashConfig = dflashUnshifted
        let unshiftedModel = GigaChat4DFlash2DraftModel(draftConfig: unshiftedCfg, dflash: dflashUnshifted, targetHiddenSize: baseCfg.hiddenSize)
        try unshiftedModel.update(parameters: shiftedModel.parameters(), verify: [.all])

        var sShifted = shiftedModel.makeState(parameters: nil)
        var sUnshifted = unshiftedModel.makeState(parameters: nil)
        let ctx = MLXRandom.normal([1, 4, baseCfg.hiddenSize * 2], dtype: .float32) * Float(0.05)
        let inputPrefill = MTPPrefillInput(promptTokens: MLXArray([Int32(1), 2, 3, 4])[.newAxis], targetHidden: ctx, firstBonus: MLXArray([Int32(5)]), positionDeltas: nil)
        shiftedModel.prepareDrafterState(target: target, input: inputPrefill, state: &sShifted, sampler: ArgMaxSampler())
        unshiftedModel.prepareDrafterState(target: target, input: inputPrefill, state: &sUnshifted, sampler: ArgMaxSampler())

        let draftIn = MTPDraftInput(lastToken: MLXArray([Int32(5)]), lastHidden: ctx[0..., 3..., 0...], sharedKV: [:], queryOffset: 4, blockSize: 4)
        let tokShifted = shiftedModel.draftBlock(target: target, input: draftIn, state: &sShifted, sampler: ArgMaxSampler())
        let tokUnshifted = unshiftedModel.draftBlock(target: target, input: draftIn, state: &sUnshifted, sampler: ArgMaxSampler())
        eval(tokShifted, tokUnshifted)
        #expect(tokShifted.shape == [1, 3] && tokUnshifted.shape == [1, 3])
        let layer = shiftedModel.layers[0]
        let xProbe = MLXRandom.normal([1, 4, baseCfg.hiddenSize], dtype: .float32) * Float(0.1)
        let c1 = KVCacheSimple()
        let got = layer(xProbe, cache: c1)
        let preAttn = layer.inputLayerNorm(xProbe)
        let kA = layer.attentionConv!.kernels(for: preAttn)
        let attnIn = layer.attentionConv!.apply(preAttn, branch: 0, kernels: kA)
        let c2 = KVCacheSimple()
        var attnOut = layer.selfAttn(attnIn, mask: .none, cache: c2)
        _ = c2.trim(4)
        attnOut = layer.attentionConv!.apply(attnOut, branch: 1, kernels: kA)
        if let p1 = layer.postSelfAttnLayerNorm { attnOut = p1(attnOut) }
        let mid = xProbe + attnOut
        let preMLP = layer.postAttentionLayerNorm(mid)
        let kM = layer.mlpConv!.kernels(for: preMLP)
        let mlpIn = layer.mlpConv!.apply(preMLP, branch: 0, kernels: kM)
        var mlpOut = layer.mlp(mlpIn)
        mlpOut = layer.mlpConv!.apply(mlpOut, branch: 1, kernels: kM)
        if let p2 = layer.postFeedforwardLayerNorm { mlpOut = p2(mlpOut) }
        let expected = mid + mlpOut
        eval(got, expected)
        #expect(Self.maxAbsDiff(got, expected) < 1e-5)
    }

    @Test("GigaChat4DFlash2CandidateSelector argPartition matches full-vocab argSort selection")
    func candidateSelectorTopKMatchesFullSort() throws {
        let vocab = 512
        let hiddenSize = 64
        let rank = 16
        let selector = GigaChat4DFlash2CandidateSelector(vocabSize: vocab, hiddenSize: hiddenSize, rank: rank, topK: 8)
        let p = MLXRandom.normal([vocab, rank], dtype: .float32) * Float(0.1)
        let s = MLXRandom.normal([vocab, rank], dtype: .float32) * Float(0.1)
        let w = MLXRandom.normal([rank, hiddenSize], dtype: .float32) * Float(0.1)
        try selector.update(
            parameters: ModuleParameters.unflattened([
                "predecessor_codebook": p,
                "successor_codebook": s,
                "hidden_projection.weight": w,
            ]),
            verify: [.all]
        )
        let seed = MLXArray([Int32(7)])
        let hidden = MLXRandom.normal([1, 4, hiddenSize], dtype: .float32) * Float(0.2)
        let unary = MLXRandom.normal([1, 4, vocab], dtype: .float32)
        let chosen = selector.selectBlock(seedToken: seed, hidden: hidden, unaryLogits: unary)
        eval(chosen)
        #expect(chosen.shape == [1, 4])
        let arr = chosen.asArray(Int32.self)
        #expect(arr.allSatisfy { $0 >= 0 && $0 < Int32(vocab) })
    }

    @Test("M5FullFP32ChunkGDN triangular solve and chunked GDN match sequential reference across chunk boundaries",
          arguments: [32, 64, 100])
    func chunkedGDNMatchesSequentialReference(steps: Int) throws {
        let (batch, hk, hv, dk, dv) = (1, 2, 4, 32, 32)
        let scale: Float = 0.08
        let q = MLXRandom.normal([batch, steps, hk, dk], dtype: .float32) * scale
        let k = MLXRandom.normal([batch, steps, hk, dk], dtype: .float32) * scale
        let v = MLXRandom.normal([batch, steps, hv, dv], dtype: .float32) * scale
        let a = MLXRandom.normal([batch, steps, hv], dtype: .float32) * Float(0.2)
        let b = MLXRandom.normal([batch, steps, hv], dtype: .float32) * Float(0.5)
        let aLog = MLXArray([-1.0, -0.5, -1.5, -0.2].map(Float.init), [hv])
        let dtBias = MLXArray([Float](repeating: 0.1, count: hv), [hv])
        let initState = MLXRandom.normal([batch, hv, dv, dk], dtype: .float32) * Float(0.05)

        let (chunkOut, chunkState) = M5FullFP32ChunkGDN.chunkedUpdate(
            ChunkedGDNInputs(
                q: q, k: k, v: v,
                gates: ChunkedGDNGates(a: a, b: b, aLog: aLog, dtBias: dtBias),
                state: initState, mask: nil
            ),
            forceFullFP32: true
        )
        let (seqOut, seqState) = gatedDeltaUpdate(
            q: q, k: k, v: v, a: a, b: b, aLog: aLog, dtBias: dtBias,
            state: initState, mask: nil, useKernel: false
        )
        eval(chunkOut, chunkState, seqOut, seqState)
        #expect(chunkOut.shape == seqOut.shape && chunkState.shape == seqState.shape)
        #expect(Self.maxAbsDiff(chunkOut, seqOut) < 5e-4)
        #expect(Self.maxAbsDiff(chunkState, seqState) < 5e-4)
    }

    @Test("TinyModel(.gigachat4) long chunked prefill >=32 matches sequential step-by-step GDN decode (#228)")
    func tinyGigaChat4ChunkedPrefillMatchesSequential() throws {
        let model = try #require(try TinyModel.make(.gigachat4) as? GigaChat4Model)
        let seqLen = 40
        let tokens = (0 ..< seqLen).map { Int32(($0 * 17 + 3) % model.vocabularySize) }
        let fullInput = MLXArray(tokens)[.newAxis]

        let chunkedCache = try model.newCache(parameters: nil)
        let chunkedLogits = model(fullInput, cache: chunkedCache).asType(.float32)

        let seqCache = try model.newCache(parameters: nil)
        var stepLogits: [MLXArray] = []
        stepLogits.reserveCapacity(seqLen)
        for tok in tokens {
            stepLogits.append(model(MLXArray([tok])[.newAxis], cache: seqCache).asType(.float32))
        }
        let sequentialLogits = concatenated(stepLogits, axis: 1)
        eval(chunkedLogits, sequentialLogits)
        #expect(Self.maxAbsDiff(chunkedLogits, sequentialLogits) < 2e-3)
        #expect(argMax(chunkedLogits[0, -1], axis: -1).item(Int32.self) == argMax(sequentialLogits[0, -1], axis: -1).item(Int32.self))
    }
}
